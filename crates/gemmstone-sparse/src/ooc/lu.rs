//! Out-of-core BTF + panel-streamed Gilbert–Peierls sparse LU solver (`P_r A P_c = L U`)
//! backed by [`OocFactorStore`] with overlapped asynchronous prefetching.
#![forbid(unsafe_code)]

use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::lu::symbolic::BlockSymbolic;
use crate::lu::{NumericLuOptions, SymbolicLu, SymbolicLuOptions};
use crate::ooc::pager::{OocFactorStore, OocOptions, OocScalar, OocTelemetry, PinnedBlock};
use gemmstone_core::equilibrate::checked_div_field;
use gemmstone_core::{
    Arithmetic, ConjTrans, Executor, Float, KernelScalar, Magnitude, MatrixView, MatrixViewMut,
    MemBuffer, SolveError, StackReq, Zero,
};
use gemmstone_matrix::Mat;
use std::marker::PhantomData;
use std::path::Path;

const UNPIVOTED: usize = usize::MAX;
const ACTIVE_PANEL: usize = usize::MAX;

/// Maximum columns packed into a single out-of-core sparse LU column panel.
const MAX_LU_PANEL_COLS: usize = 128;

/// Maximum multi-RHS column batch width streamed in a single out-of-core LU solve sweep.
const OOC_LU_SOLVE_RHS_BLK: usize = 16;

#[derive(Clone, Copy, Debug)]
struct PanelMeta {
    block_id: usize,
    col_start: usize,
    col_end: usize,
}

#[derive(Clone, Debug)]
struct OocBlockMeta<T: KernelScalar> {
    offset: usize,
    size: usize,
    wide_idx: bool,
    row_perm: Vec<usize>,
    u_diag: Vec<T>,
    u_inv_diag: Vec<T>,
    l_panels: Vec<PanelMeta>,
    u_panels: Vec<PanelMeta>,
    nnz_l: usize,
    nnz_u: usize,
}

#[derive(Clone, Debug)]
enum OocLuBlock<T: KernelScalar> {
    Singleton { offset: usize, diag: T, inv_diag: T },
    Factor(OocBlockMeta<T>),
}

/// Out-of-core panel-streamed sparse LU factorization (`P_r A P_c = L U`) leveraging BTF
/// decomposition, fill-reducing ordering (`Ordering::MultilevelNd` by default), and
/// [`cauldrun_core::MemoryBudget`]-governed NVMe panel paging.
#[derive(Debug)]
pub struct OocLu<T: KernelScalar, I: SparseIndex = usize> {
    symbolic: SymbolicLu<I>,
    store: OocFactorStore,
    blocks: Vec<OocLuBlock<T>>,
    off_values: Vec<T>,
    nnz_l: usize,
    nnz_u: usize,
    options: OocOptions,
    _marker: PhantomData<T>,
}

impl<T: KernelScalar, I: SparseIndex> OocLu<T, I> {
    /// Analyze and factorize a square general sparse matrix `mat` out-of-core using BTF
    /// decomposition, `options.ordering`, and default [`NumericLuOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] on non-finite
    /// values, [`SolveError::Numeric`] if `mat` is singular or overflows,
    /// [`SolveError::InsufficientScratch`] if working buffers or a panel cannot fit within the
    /// RAM budget, [`SolveError::Cancelled`] if cancelled, or [`SolveError::Operator`] on disk
    /// I/O failure.
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        options: OocOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        Self::factor_with_options(mat, options, NumericLuOptions::default(), exec)
    }

    /// Analyze and factorize `mat` out-of-core with custom [`OocOptions`] and
    /// [`NumericLuOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` or `numeric_options` fails validation,
    /// or any [`SolveError`] from symbolic analysis or numeric factorization.
    pub fn factor_with_options(
        mat: CompressedView<'_, T, I>,
        options: OocOptions,
        numeric_options: NumericLuOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        numeric_options.validate()?;
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let pattern = mat.to_pattern();
        let sym_opts = SymbolicLuOptions {
            ordering: options.ordering,
            use_btf: true,
        };
        let symbolic = SymbolicLu::analyze(
            &pattern,
            sym_opts,
            exec,
            &mut MemBuffer::new(StackReq::EMPTY),
        )?;

        Self::factor_with_symbolic(mat, symbolic, options, numeric_options, exec)
    }

    /// Factorize `mat` out-of-core against a precomputed [`SymbolicLu`] plan.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if options fail validation,
    /// [`SolveError::SymbolicMismatch`] or [`SolveError::DimensionMismatch`] if `mat` does not
    /// match `symbolic`, [`SolveError::NonFinite`] on non-finite entries, [`SolveError::Numeric`]
    /// on singularity/overflow, [`SolveError::InsufficientScratch`] if working buffers or a panel
    /// exceed the RAM budget, [`SolveError::Cancelled`] if cancelled, or
    /// [`SolveError::Operator`] on disk I/O failure.
    pub fn factor_with_symbolic(
        mat: CompressedView<'_, T, I>,
        symbolic: SymbolicLu<I>,
        options: OocOptions,
        numeric_options: NumericLuOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        numeric_options.validate()?;
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if mat.nrows() != symbolic.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (symbolic.nrows(), symbolic.nrows()),
                actual: mat.shape(),
            });
        }

        mat.check_pattern(symbolic.pattern())?;

        let vals = mat.values();

        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let store = OocFactorStore::new(&options)?;
        let n = symbolic.nrows();

        if n == 0 {
            return Ok(Self {
                symbolic,
                store,
                blocks: Vec::new(),
                off_values: Vec::new(),
                nnz_l: 0,
                nnz_u: 0,
                options,
                _marker: PhantomData,
            });
        }

        let mut off_values = Vec::with_capacity(symbolic.off_src_indices.len());

        for &src in symbolic.off_src_indices.iter() {
            off_values.push(vals[src]);
        }

        let mut blocks = Vec::with_capacity(symbolic.blocks.len());
        let mut nnz_l = 0usize;
        let mut nnz_u = 0usize;

        for sb in symbolic.blocks.iter() {
            exec.check_cancelled()?;

            match sb {
                BlockSymbolic::Singleton { offset, diag_src } => {
                    let Some(src) = *diag_src else {
                        return Err(SolveError::singular(symbolic.row_perm()[*offset]));
                    };

                    let diag = vals[src];

                    if !diag.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    if diag == T::ZERO
                        || diag.abs() < T::Real::from_f64(numeric_options.min_pivot_abs)
                    {
                        return Err(SolveError::singular(symbolic.row_perm()[*offset]));
                    }

                    let inv_diag = safe_inv_diag(diag);
                    blocks.push(OocLuBlock::Singleton {
                        offset: *offset,
                        diag,
                        inv_diag,
                    });
                    nnz_u += 1;
                }
                BlockSymbolic::Block {
                    offset,
                    size,
                    col_ptrs,
                    local_rows,
                    src_indices,
                    ..
                } => {
                    let meta = factor_ooc_block(
                        *offset,
                        *size,
                        col_ptrs,
                        local_rows,
                        src_indices,
                        vals,
                        symbolic.row_perm(),
                        &store,
                        &options,
                        numeric_options,
                        exec,
                    )?;
                    nnz_l += meta.nnz_l;
                    nnz_u += meta.nnz_u;
                    blocks.push(OocLuBlock::Factor(meta));
                }
            }
        }

        Ok(Self {
            symbolic,
            store,
            blocks,
            off_values,
            nnz_l,
            nnz_u,
            options,
            _marker: PhantomData,
        })
    }

    /// Matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.nrows()
    }

    /// Total strict lower-triangular nonzeros stored across all `L` panels.
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.nnz_l
    }

    /// Total upper-triangular nonzeros stored across all `U` panels (including diagonals and
    /// BTF singletons).
    #[inline]
    pub fn nnz_u(&self) -> usize {
        self.nnz_u
    }

    /// Path to the active temporary scratch file on disk (deleted automatically on [`Drop`]).
    #[inline]
    pub fn scratch_path(&self) -> &Path {
        self.store.scratch_path()
    }

    /// Snapshot of out-of-core memory, disk I/O, eviction, and prefetch telemetry.
    #[inline]
    pub fn telemetry(&self) -> OocTelemetry {
        self.store.telemetry()
    }

    /// Immutable symbolic BTF analysis used for this factorization.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicLu<I> {
        &self.symbolic
    }

    /// Options governing this out-of-core factorization.
    #[inline]
    pub fn options(&self) -> &OocOptions {
        &self.options
    }

    /// Flush all pending asynchronous writes to the scratch file.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if a background disk write failed.
    #[inline]
    pub fn flush(&self) -> Result<(), SolveError> {
        self.store.flush()
    }

    /// Evict all unpinned cached factor panels to aligned NVMe scratch to free RAM inside a
    /// shared [`cauldrun_core::MemoryBudget`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if a disk write failed.
    #[inline]
    pub fn evict_cache(&self) -> Result<(), SolveError> {
        self.store.evict_unpinned()
    }

    /// Solve `A * X = rhs` streaming panels from NVMe scratch into a newly allocated [`Mat<T>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`, or any
    /// [`SolveError`] from [`Self::solve_in_place`].
    pub fn solve(&self, rhs: MatrixView<'_, T>, exec: Executor<'_>) -> Result<Mat<T>, SolveError> {
        self.solve_trans(rhs, ConjTrans::NoTrans, exec)
    }

    /// Solve `op(A) * X = rhs` (`NoTrans`, `Trans`, or `ConjTrans`) streaming panels from NVMe
    /// scratch into a newly allocated [`Mat<T>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`, or any
    /// [`SolveError`] from [`Self::solve_in_place`].
    pub fn solve_trans(
        &self,
        rhs: MatrixView<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<Mat<T>, SolveError> {
        let n = self.dim();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, rhs.ncols()),
                actual: rhs.shape(),
            });
        }

        let mut out = Mat::try_from_view(rhs)?;

        if out.is_empty() {
            return Ok(out);
        }

        self.solve_in_place(out.view_mut(), mode, exec)?;
        Ok(out)
    }

    /// Solve `A * x = rhs` for a single right-hand-side vector, returning the solution vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`, or any
    /// [`SolveError`] from [`Self::solve_in_place`].
    pub fn solve_vec(&self, rhs: &[T], exec: Executor<'_>) -> Result<Vec<T>, SolveError> {
        self.solve_vec_trans(rhs, ConjTrans::NoTrans, exec)
    }

    /// Solve `op(A) * x = rhs` (`NoTrans`, `Trans`, or `ConjTrans`) for a single right-hand-side
    /// vector, returning the solution vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`, or any
    /// [`SolveError`] from [`Self::solve_in_place`].
    pub fn solve_vec_trans(
        &self,
        rhs: &[T],
        mode: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<Vec<T>, SolveError> {
        let n = self.dim();

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        let mut out = rhs.to_vec();

        if n == 0 {
            return Ok(out);
        }

        let view = MatrixViewMut::from_col_major(&mut out, n, 1)?;
        self.solve_in_place(view, mode, exec)?;
        Ok(out)
    }

    /// Solve `op(A) * X = rhs` in place across single or multiple right-hand-side columns
    /// (`NoTrans`, `Trans`, or `ConjTrans`) by streaming `L` and `U` panels through
    /// [`OocFactorStore`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.nrows() != self.dim()`, [`SolveError::NonFinite`] if `rhs` contains non-finite values,
    /// [`SolveError::OutOfRange`] on numerical overflow, [`SolveError::InsufficientScratch`] if
    /// reloading a panel exceeds the RAM budget, or [`SolveError::Operator`] on disk I/O failure.
    pub fn solve_in_place(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.dim();
        let (m, nrhs) = rhs.shape();

        if m != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (m, nrhs),
            });
        }

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        for j in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let blk = nrhs.min(OOC_LU_SOLVE_RHS_BLK);
        let max_bs = self.symbolic.max_block_size();
        let mut work = vec![T::ZERO; n * blk];
        let mut local = vec![T::ZERO; max_bs * blk];

        let row_perm = self.symbolic.row_perm();
        let col_perm = self.symbolic.col_perm();
        let off_ptrs = &self.symbolic.off_ptrs;
        let off_rows = &self.symbolic.off_rows;
        let off_values = &self.off_values;
        let depth = self.options.prefetch_depth;

        for col0 in (0..nrhs).step_by(blk) {
            exec.check_cancelled()?;
            let bcols = blk.min(nrhs - col0);
            let work_slice = &mut work[..n * bcols];

            match mode {
                ConjTrans::NoTrans => {
                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let dst = &mut work_slice[k * bcols..(k + 1) * bcols];

                        for c in 0..bcols {
                            dst[c] = rhs[(orig_r, col0 + c)];
                        }
                    }

                    for nb in self.blocks.iter().rev() {
                        exec.check_cancelled()?;
                        let (start, end) = match nb {
                            OocLuBlock::Singleton {
                                offset,
                                diag,
                                inv_diag,
                            } => {
                                let row = &mut work_slice[*offset * bcols..(*offset + 1) * bcols];
                                div_row_cached(row, *diag, *inv_diag)?;
                                (*offset, *offset + 1)
                            }
                            OocLuBlock::Factor(meta) => {
                                solve_block_ooc(
                                    meta,
                                    &self.store,
                                    depth,
                                    &mut work_slice
                                        [meta.offset * bcols..(meta.offset + meta.size) * bcols],
                                    &mut local[..meta.size * bcols],
                                    bcols,
                                    ConjTrans::NoTrans,
                                    exec,
                                )?;
                                (meta.offset, meta.offset + meta.size)
                            }
                        };

                        for k in start..end {
                            let (head, tail) = work_slice.split_at_mut(k * bcols);
                            let row_k = &tail[..bcols];
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let neg_off = -ov;
                                let r = row_idx.to_usize();
                                let row_r = &mut head[r * bcols..(r + 1) * bcols];

                                for (dst, &xk) in row_r.iter_mut().zip(row_k.iter()) {
                                    *dst = Arithmetic::mul_add(neg_off, xk, *dst);
                                }
                            }
                        }
                    }

                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        let src = &work_slice[k * bcols..(k + 1) * bcols];
                        let oc = orig_c.to_usize();

                        for c in 0..bcols {
                            rhs[(oc, col0 + c)] = src[c];
                        }
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let conj = mode == ConjTrans::ConjTrans;

                    for (k, &orig_c) in col_perm.iter().enumerate() {
                        let dst = &mut work_slice[k * bcols..(k + 1) * bcols];
                        let oc = orig_c.to_usize();

                        for c in 0..bcols {
                            dst[c] = rhs[(oc, col0 + c)];
                        }
                    }

                    for nb in &self.blocks {
                        exec.check_cancelled()?;
                        let (start, end) = match nb {
                            OocLuBlock::Singleton { offset, .. } => (*offset, *offset + 1),
                            OocLuBlock::Factor(meta) => (meta.offset, meta.offset + meta.size),
                        };

                        for k in start..end {
                            let (head, tail) = work_slice.split_at_mut(k * bcols);
                            let row_k = &mut tail[..bcols];
                            let os = off_ptrs[k];
                            let oe = off_ptrs[k + 1];

                            for (&row_idx, &ov) in off_rows[os..oe].iter().zip(&off_values[os..oe])
                            {
                                let neg_v = if conj { -ov.conj() } else { -ov };
                                let r = row_idx.to_usize();
                                let row_r = &head[r * bcols..(r + 1) * bcols];

                                for (dst, &xr) in row_k.iter_mut().zip(row_r.iter()) {
                                    *dst = Arithmetic::mul_add(neg_v, xr, *dst);
                                }
                            }
                        }

                        match nb {
                            OocLuBlock::Singleton {
                                offset,
                                diag,
                                inv_diag,
                            } => {
                                let (d_op, inv_op) = if conj {
                                    (diag.conj(), inv_diag.conj())
                                } else {
                                    (*diag, *inv_diag)
                                };
                                let row = &mut work_slice[*offset * bcols..(*offset + 1) * bcols];
                                div_row_cached(row, d_op, inv_op)?;
                            }
                            OocLuBlock::Factor(meta) => {
                                solve_block_ooc(
                                    meta,
                                    &self.store,
                                    depth,
                                    &mut work_slice
                                        [meta.offset * bcols..(meta.offset + meta.size) * bcols],
                                    &mut local[..meta.size * bcols],
                                    bcols,
                                    mode,
                                    exec,
                                )?;
                            }
                        }
                    }

                    for (k, &orig_r) in row_perm.iter().enumerate() {
                        let src = &work_slice[k * bcols..(k + 1) * bcols];

                        for c in 0..bcols {
                            rhs[(orig_r, col0 + c)] = src[c];
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

#[inline]
fn div_with_inv<T: KernelScalar>(v: T, diag: T, inv_diag: T, use_mul: bool) -> T {
    if use_mul {
        let m = v * inv_diag;

        if m.is_finite() {
            m
        } else {
            KernelScalar::div_fast(v, diag)
        }
    } else {
        KernelScalar::div_fast(v, diag)
    }
}

#[inline]
fn safe_inv_diag_from<T: KernelScalar>(diag: T, inv_diag: T) -> T {
    if !inv_diag.is_finite() || inv_diag == T::ZERO {
        return T::ZERO;
    }

    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let diag_max = diag.real().abs().max(diag.imag().abs());
    let inv_max = inv_diag.real().abs().max(inv_diag.imag().abs());

    if diag_max >= min_norm && inv_max >= min_norm {
        inv_diag
    } else {
        T::ZERO
    }
}

#[inline]
fn safe_inv_diag<T: KernelScalar>(diag: T) -> T {
    safe_inv_diag_from(diag, KernelScalar::div_fast(T::ONE, diag))
}

#[inline]
fn div_row_cached<T: KernelScalar>(row: &mut [T], diag: T, inv_diag: T) -> Result<(), SolveError> {
    if inv_diag != T::ZERO {
        for v in row.iter_mut() {
            let orig = *v;
            let m = KernelScalar::mul_fast(orig, inv_diag);

            if m.is_finite() && (m != T::ZERO || orig == T::ZERO) {
                *v = m;
            } else {
                *v = checked_div_field(orig, diag)?;
            }
        }

        return Ok(());
    }

    for v in row.iter_mut() {
        *v = checked_div_field(*v, diag)?;
    }

    Ok(())
}

/// Active in-memory accumulator for a sparse column panel prior to sealing into [`OocFactorStore`].
struct ActivePanel<T: KernelScalar> {
    col_start: usize,
    wide_idx: bool,
    col_ptrs: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<T>,
}

impl<T: KernelScalar> ActivePanel<T> {
    fn new(col_start: usize, wide_idx: bool) -> Self {
        Self {
            col_start,
            wide_idx,
            col_ptrs: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    #[inline]
    fn num_cols(&self) -> usize {
        self.col_ptrs.len().saturating_sub(1)
    }

    #[inline]
    fn idx_byte_size(&self) -> usize {
        if self.wide_idx { 8 } else { 4 }
    }

    #[inline]
    fn serialized_bytes_with(&self, extra_cols: usize, extra_nnz: usize) -> u64 {
        let ncols = self.num_cols() + extra_cols;
        let nnz = self.indices.len() + extra_nnz;
        let header = 8u64 + ((ncols + 1) as u64) * 4;
        let idx_bytes = (nnz as u64).saturating_mul(self.idx_byte_size() as u64);
        let val_bytes = (nnz as u64).saturating_mul(T::BYTE_SIZE as u64);
        header.saturating_add(idx_bytes).saturating_add(val_bytes)
    }

    #[inline]
    fn push_col(&mut self, col_indices: &[usize], col_values: &[T]) {
        self.indices.extend_from_slice(col_indices);
        self.values.extend_from_slice(col_values);
        self.col_ptrs.push(self.indices.len());
    }

    #[inline]
    fn col_slice(&self, col: usize) -> (&[usize], &[T]) {
        let local = col - self.col_start;
        let s = self.col_ptrs[local];
        let e = self.col_ptrs[local + 1];
        (&self.indices[s..e], &self.values[s..e])
    }

    fn encode(&self) -> Result<Vec<u8>, SolveError> {
        let ncols = self.num_cols();
        let total_nnz = self.indices.len();
        let ncols_u32 = u32::try_from(ncols).map_err(|_| SolveError::OutOfRange)?;
        let nnz_u32 = u32::try_from(total_nnz).map_err(|_| SolveError::OutOfRange)?;
        let byte_len = self.serialized_bytes_with(0, 0) as usize;

        let mut buf = Vec::with_capacity(byte_len);
        buf.extend_from_slice(&ncols_u32.to_le_bytes());
        buf.extend_from_slice(&nnz_u32.to_le_bytes());

        for &ptr in &self.col_ptrs {
            let p_u32 = u32::try_from(ptr).map_err(|_| SolveError::OutOfRange)?;
            buf.extend_from_slice(&p_u32.to_le_bytes());
        }

        if self.wide_idx {
            for &idx in &self.indices {
                buf.extend_from_slice(&(idx as u64).to_le_bytes());
            }
        } else {
            for &idx in &self.indices {
                buf.extend_from_slice(&(idx as u32).to_le_bytes());
            }
        }

        for &v in &self.values {
            v.encode_one(&mut buf);
        }

        debug_assert_eq!(buf.len(), byte_len);
        Ok(buf)
    }

    fn reset(&mut self, new_col_start: usize) {
        self.col_start = new_col_start;
        self.col_ptrs.clear();
        self.col_ptrs.push(0);
        self.indices.clear();
        self.values.clear();
    }
}

/// Zero-copy, safe random-access view over a serialized sparse LU column panel in `&[u8]`.
struct PanelView<'a> {
    bytes: &'a [u8],
    num_cols: usize,
    wide_idx: bool,
    idx_base: usize,
    val_base: usize,
}

impl<'a> PanelView<'a> {
    fn parse<T: KernelScalar>(bytes: &'a [u8], wide_idx: bool) -> Result<Self, SolveError> {
        if bytes.len() < 8 {
            return Err(SolveError::InvalidFactorization);
        }

        let num_cols = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let total_nnz = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let idx_size = if wide_idx { 8usize } else { 4usize };
        let idx_base = 8usize
            .checked_add(num_cols.saturating_add(1).saturating_mul(4))
            .ok_or(SolveError::InvalidFactorization)?;
        let val_base = idx_base
            .checked_add(total_nnz.saturating_mul(idx_size))
            .ok_or(SolveError::InvalidFactorization)?;
        let expected_len = val_base
            .checked_add(total_nnz.saturating_mul(T::BYTE_SIZE))
            .ok_or(SolveError::InvalidFactorization)?;

        if bytes.len() != expected_len {
            return Err(SolveError::InvalidFactorization);
        }

        Ok(Self {
            bytes,
            num_cols,
            wide_idx,
            idx_base,
            val_base,
        })
    }

    #[inline]
    fn col_range(&self, local_col: usize) -> (usize, usize) {
        debug_assert!(local_col < self.num_cols);
        let o0 = 8 + local_col * 4;
        let o1 = o0 + 4;
        let start = u32::from_le_bytes([
            self.bytes[o0],
            self.bytes[o0 + 1],
            self.bytes[o0 + 2],
            self.bytes[o0 + 3],
        ]) as usize;
        let end = u32::from_le_bytes([
            self.bytes[o1],
            self.bytes[o1 + 1],
            self.bytes[o1 + 2],
            self.bytes[o1 + 3],
        ]) as usize;
        (start, end)
    }

    #[inline]
    fn index_at(&self, pos: usize) -> usize {
        if self.wide_idx {
            let off = self.idx_base + pos * 8;
            u64::from_le_bytes([
                self.bytes[off],
                self.bytes[off + 1],
                self.bytes[off + 2],
                self.bytes[off + 3],
                self.bytes[off + 4],
                self.bytes[off + 5],
                self.bytes[off + 6],
                self.bytes[off + 7],
            ]) as usize
        } else {
            let off = self.idx_base + pos * 4;
            u32::from_le_bytes([
                self.bytes[off],
                self.bytes[off + 1],
                self.bytes[off + 2],
                self.bytes[off + 3],
            ]) as usize
        }
    }

    #[inline]
    fn value_at<T: KernelScalar>(&self, pos: usize) -> T {
        let off = self.val_base + pos * T::BYTE_SIZE;
        T::decode_one(&self.bytes[off..off + T::BYTE_SIZE])
    }
}

#[allow(clippy::too_many_arguments)]
fn seal_panel<T: KernelScalar>(
    active: &mut ActivePanel<T>,
    panels: &mut Vec<PanelMeta>,
    col_to_panel: Option<&mut [usize]>,
    store: &OocFactorStore,
    next_col_start: usize,
    cold_async: bool,
) -> Result<(), SolveError> {
    if active.num_cols() == 0 {
        active.reset(next_col_start);
        return Ok(());
    }

    let col_start = active.col_start;
    let col_end = col_start + active.num_cols();
    let encoded = active.encode()?;
    let block_id = if cold_async {
        store.push_block_cold_async(encoded)?
    } else {
        store.push_block(encoded)?
    };
    let panel_idx = panels.len();

    panels.push(PanelMeta {
        block_id,
        col_start,
        col_end,
    });

    if let Some(map) = col_to_panel {
        for slot in &mut map[col_start..col_end] {
            *slot = panel_idx;
        }
    }

    active.reset(next_col_start);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn factor_ooc_block<T: KernelScalar, I: SparseIndex>(
    offset: usize,
    bs: usize,
    col_ptrs: &[usize],
    local_rows: &[I],
    src_indices: &[usize],
    mat_values: &[T],
    global_row_perm: &[usize],
    store: &OocFactorStore,
    options: &OocOptions,
    numeric_options: NumericLuOptions,
    exec: Executor<'_>,
) -> Result<OocBlockMeta<T>, SolveError> {
    let wide_idx = bs > u32::MAX as usize;
    let x_bytes = (bs as u64).saturating_mul(T::BYTE_SIZE as u64);
    let _x_guard = store.reserve_working_bytes(x_bytes)?;

    let budget_limit = store.budget().limit_bytes();
    let avail = budget_limit.saturating_sub(x_bytes);
    let target_panel_bytes = (avail / 16).clamp(1024, 64 * 1024).min((avail / 2).max(1));
    let depth = options.prefetch_depth;

    let mut x = vec![T::ZERO; bs];
    let mut mark = vec![UNPIVOTED; bs];
    let mut dfs_stack = vec![0usize; bs];
    let mut dfs_ptr = vec![0usize; bs];
    let mut dfs_end = vec![0usize; bs];
    let mut reach = vec![0usize; bs];
    let mut unpivoted_rows = vec![0usize; bs];
    let mut row_mark = vec![UNPIVOTED; bs];

    let mut row_perm = vec![0usize; bs];
    let mut inv_row_perm = vec![UNPIVOTED; bs];
    let mut u_diag = vec![T::ZERO; bs];
    let mut u_inv_diag = vec![T::ZERO; bs];

    let mut col_to_l_panel = vec![ACTIVE_PANEL; bs];
    let mut l_panels: Vec<PanelMeta> = Vec::new();
    let mut u_panels: Vec<PanelMeta> = Vec::new();
    let mut active_l = ActivePanel::<T>::new(0, wide_idx);
    let mut active_u = ActivePanel::<T>::new(0, wide_idx);

    let mut col_u_idx = Vec::new();
    let mut col_u_val = Vec::new();
    let mut col_l_idx = Vec::new();
    let mut col_l_val = Vec::new();
    let mut distinct_blocks = Vec::new();

    let mut nnz_l = 0usize;
    let mut nnz_u = bs;

    let piv_tol = T::Real::from_f64(numeric_options.pivot_tolerance);
    let min_piv = T::Real::from_f64(numeric_options.min_pivot_abs);

    for k in 0..bs {
        if k.is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        let c_start = col_ptrs[k];
        let c_end = col_ptrs[k + 1];

        // 1. Iterative DFS reachability across already-factored L[:, 0..k], pinning at most
        //    one evicted L panel at a time.
        let mut top = bs;
        {
            let mut dfs_pinned: Option<(usize, PinnedBlock<'_>)> = None;

            for pos in c_start..c_end {
                let v = mat_values[src_indices[pos]];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let orig_r = local_rows[pos].to_usize();
                let j_root = inv_row_perm[orig_r];

                if j_root != UNPIVOTED && mark[j_root] != k {
                    mark[j_root] = k;
                    dfs_stack[0] = j_root;
                    let (r0, r1) = l_col_bounds(
                        j_root,
                        &col_to_l_panel,
                        &l_panels,
                        &active_l,
                        store,
                        wide_idx,
                        &mut dfs_pinned,
                    )?;
                    dfs_ptr[0] = r0;
                    dfs_end[0] = r1;
                    let mut sp = 1usize;

                    while sp > 0 {
                        let u = dfs_stack[sp - 1];
                        let p = dfs_ptr[sp - 1];

                        if p < dfs_end[sp - 1] {
                            dfs_ptr[sp - 1] = p + 1;
                            let r_child = l_index_at(
                                u,
                                p,
                                &col_to_l_panel,
                                &l_panels,
                                &active_l,
                                store,
                                wide_idx,
                                &mut dfs_pinned,
                            )?;
                            let j_child = inv_row_perm[r_child];

                            if j_child != UNPIVOTED && mark[j_child] != k {
                                mark[j_child] = k;
                                dfs_stack[sp] = j_child;
                                let (c0, c1) = l_col_bounds(
                                    j_child,
                                    &col_to_l_panel,
                                    &l_panels,
                                    &active_l,
                                    store,
                                    wide_idx,
                                    &mut dfs_pinned,
                                )?;
                                dfs_ptr[sp] = c0;
                                dfs_end[sp] = c1;
                                sp += 1;
                            }
                        } else {
                            sp -= 1;
                            top -= 1;
                            reach[top] = u;
                        }
                    }
                }
            }
        }

        // 2. Sort reach in ascending column order: because L is strictly lower triangular in
        //    pivoted order (`inv_row_perm[r] > j`), ascending `j` is ALWAYS a valid topological
        //    order, groups all columns of each panel contiguously, and emits sorted U[:, k].
        let reach_slice = &mut reach[top..bs];
        reach_slice.sort_unstable();

        // Scatter input column k into dense accumulator `x`.
        let mut unpiv_count = 0usize;

        for pos in c_start..c_end {
            let orig_r = local_rows[pos].to_usize();
            x[orig_r] = mat_values[src_indices[pos]];

            if inv_row_perm[orig_r] == UNPIVOTED && row_mark[orig_r] != k {
                row_mark[orig_r] = k;
                unpivoted_rows[unpiv_count] = orig_r;
                unpiv_count += 1;
            }
        }

        // 3. Collect distinct sealed L panel IDs touched by `reach_slice` in ascending order and
        //    stream sparse triangular updates with overlapped lookahead prefetch.
        distinct_blocks.clear();

        for &j in reach_slice.iter() {
            let p_idx = col_to_l_panel[j];

            if p_idx != ACTIVE_PANEL {
                let blk_id = l_panels[p_idx].block_id;

                if distinct_blocks.last().copied() != Some(blk_id) {
                    distinct_blocks.push(blk_id);
                }
            }
        }

        if depth > 0 {
            for &blk_id in distinct_blocks.iter().take(depth) {
                store.prefetch_block(blk_id);
            }
        }

        col_u_idx.clear();
        col_u_val.clear();

        {
            let mut cur_pinned: Option<(usize, PinnedBlock<'_>)> = None;
            let mut next_blk_pos = 0usize;

            for &j in reach_slice.iter() {
                let piv_orig_r = row_perm[j];
                let xj = x[piv_orig_r];

                if !xj.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                x[piv_orig_r] = T::ZERO;
                col_u_idx.push(j);
                col_u_val.push(xj);

                let neg_xj = -xj;
                let p_idx = col_to_l_panel[j];

                if p_idx == ACTIVE_PANEL {
                    let (idxs, vals) = active_l.col_slice(j);

                    for (&r_child, &lv) in idxs.iter().zip(vals.iter()) {
                        let updated = Arithmetic::mul_add(lv, neg_xj, x[r_child]);

                        if !updated.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        x[r_child] = updated;

                        if inv_row_perm[r_child] == UNPIVOTED && row_mark[r_child] != k {
                            row_mark[r_child] = k;
                            unpivoted_rows[unpiv_count] = r_child;
                            unpiv_count += 1;
                        }
                    }
                } else {
                    let meta = l_panels[p_idx];

                    if cur_pinned.as_ref().map(|(id, _)| *id) != Some(meta.block_id) {
                        drop(cur_pinned.take());

                        if depth > 0
                            && let Some(&ahead_blk) = distinct_blocks.get(next_blk_pos + depth)
                        {
                            store.prefetch_block(ahead_blk);
                        }

                        next_blk_pos += 1;
                        cur_pinned = Some((meta.block_id, store.pin_block(meta.block_id)?));
                    }

                    let pinned = &cur_pinned.as_ref().expect("panel pinned above").1;
                    let view = PanelView::parse::<T>(pinned.as_bytes(), wide_idx)?;
                    let (s, e) = view.col_range(j - meta.col_start);

                    for pos in s..e {
                        let r_child = view.index_at(pos);
                        let lv = view.value_at::<T>(pos);
                        let updated = Arithmetic::mul_add(lv, neg_xj, x[r_child]);

                        if !updated.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        x[r_child] = updated;

                        if inv_row_perm[r_child] == UNPIVOTED && row_mark[r_child] != k {
                            row_mark[r_child] = k;
                            unpivoted_rows[unpiv_count] = r_child;
                            unpiv_count += 1;
                        }
                    }
                }
            }
        }

        // 4. Threshold partial pivoting with local diagonal preference.
        let mut max_abs = T::Real::ZERO;
        let mut best_row = UNPIVOTED;

        for &r in &unpivoted_rows[..unpiv_count] {
            let a = x[r].abs();

            if !a.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if a > max_abs {
                max_abs = a;
                best_row = r;
            }
        }

        if best_row == UNPIVOTED || max_abs == T::Real::ZERO || max_abs < min_piv {
            return Err(SolveError::singular(global_row_perm[offset + k]));
        }

        let piv_row = if inv_row_perm[k] == UNPIVOTED
            && row_mark[k] == k
            && x[k].abs() >= piv_tol * max_abs
            && x[k].abs() >= min_piv
            && x[k].abs() > T::Real::ZERO
        {
            k
        } else {
            best_row
        };

        let diag = x[piv_row];
        x[piv_row] = T::ZERO;

        if !diag.is_finite() || diag == T::ZERO {
            return Err(SolveError::singular(global_row_perm[offset + k]));
        }

        row_perm[k] = piv_row;
        inv_row_perm[piv_row] = k;
        u_diag[k] = diag;

        let inv_diag = KernelScalar::div_fast(T::ONE, diag);
        u_inv_diag[k] = safe_inv_diag_from(diag, inv_diag);
        let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

        // 5. Extract strictly-lower L[:, k] (keeping unpivoted local indices) and clear `x`.
        col_l_idx.clear();
        col_l_val.clear();

        for &r in &unpivoted_rows[..unpiv_count] {
            if r == piv_row {
                continue;
            }

            let xr = x[r];
            x[r] = T::ZERO;
            let val = div_with_inv(xr, diag, inv_diag, use_mul);

            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            col_l_idx.push(r);
            col_l_val.push(val);
        }

        nnz_l += col_l_idx.len();
        nnz_u += col_u_idx.len();

        // 6. Seal active panels before overflowing `target_panel_bytes` or `MAX_LU_PANEL_COLS`.
        let evict_cold_u = options.right_looking_target_caching;

        if active_l.num_cols() > 0
            && (active_l.num_cols() >= MAX_LU_PANEL_COLS
                || active_l.serialized_bytes_with(1, col_l_idx.len()) > target_panel_bytes)
        {
            seal_panel(
                &mut active_l,
                &mut l_panels,
                Some(&mut col_to_l_panel),
                store,
                k,
                false,
            )?;
        }

        active_l.push_col(&col_l_idx, &col_l_val);

        if active_l.serialized_bytes_with(0, 0) >= target_panel_bytes
            || active_l.num_cols() >= MAX_LU_PANEL_COLS
        {
            seal_panel(
                &mut active_l,
                &mut l_panels,
                Some(&mut col_to_l_panel),
                store,
                k + 1,
                false,
            )?;
        }

        if active_u.num_cols() > 0
            && (active_u.num_cols() >= MAX_LU_PANEL_COLS
                || active_u.serialized_bytes_with(1, col_u_idx.len()) > target_panel_bytes)
        {
            seal_panel(&mut active_u, &mut u_panels, None, store, k, evict_cold_u)?;
        }

        active_u.push_col(&col_u_idx, &col_u_val);

        if active_u.serialized_bytes_with(0, 0) >= target_panel_bytes
            || active_u.num_cols() >= MAX_LU_PANEL_COLS
        {
            seal_panel(
                &mut active_u,
                &mut u_panels,
                None,
                store,
                k + 1,
                evict_cold_u,
            )?;
        }
    }

    // Seal trailing partially filled L and U panels into `OocFactorStore`.
    let evict_cold_u = options.right_looking_target_caching;
    seal_panel(
        &mut active_l,
        &mut l_panels,
        Some(&mut col_to_l_panel),
        store,
        bs,
        false,
    )?;
    seal_panel(&mut active_u, &mut u_panels, None, store, bs, evict_cold_u)?;

    // Once this BTF diagonal block is completely factored, none of its L panels will be read
    // again by subsequent BTF blocks: immediately schedule overlapped async eviction so their
    // RAM budget is recycled for the next BTF block.
    if options.right_looking_target_caching {
        for pm in &l_panels {
            store.mark_block_final_consumed(pm.block_id)?;
        }
    }

    Ok(OocBlockMeta {
        offset,
        size: bs,
        wide_idx,
        row_perm,
        u_diag,
        u_inv_diag,
        l_panels,
        u_panels,
        nnz_l,
        nnz_u,
    })
}

#[allow(clippy::too_many_arguments)]
fn l_col_bounds<'a, T: KernelScalar>(
    col: usize,
    col_to_l_panel: &[usize],
    l_panels: &[PanelMeta],
    active_l: &ActivePanel<T>,
    store: &'a OocFactorStore,
    wide_idx: bool,
    pinned_cache: &mut Option<(usize, PinnedBlock<'a>)>,
) -> Result<(usize, usize), SolveError> {
    let p_idx = col_to_l_panel[col];

    if p_idx == ACTIVE_PANEL {
        let local = col - active_l.col_start;
        return Ok((active_l.col_ptrs[local], active_l.col_ptrs[local + 1]));
    }

    let meta = l_panels[p_idx];

    if pinned_cache.as_ref().map(|(id, _)| *id) != Some(meta.block_id) {
        drop(pinned_cache.take());
        *pinned_cache = Some((meta.block_id, store.pin_block(meta.block_id)?));
    }

    let pinned = &pinned_cache.as_ref().expect("panel pinned above").1;
    let view = PanelView::parse::<T>(pinned.as_bytes(), wide_idx)?;
    Ok(view.col_range(col - meta.col_start))
}

#[allow(clippy::too_many_arguments)]
fn l_index_at<'a, T: KernelScalar>(
    col: usize,
    pos: usize,
    col_to_l_panel: &[usize],
    l_panels: &[PanelMeta],
    active_l: &ActivePanel<T>,
    store: &'a OocFactorStore,
    wide_idx: bool,
    pinned_cache: &mut Option<(usize, PinnedBlock<'a>)>,
) -> Result<usize, SolveError> {
    let p_idx = col_to_l_panel[col];

    if p_idx == ACTIVE_PANEL {
        return Ok(active_l.indices[pos]);
    }

    let meta = l_panels[p_idx];

    if pinned_cache.as_ref().map(|(id, _)| *id) != Some(meta.block_id) {
        drop(pinned_cache.take());
        *pinned_cache = Some((meta.block_id, store.pin_block(meta.block_id)?));
    }

    let pinned = &pinned_cache.as_ref().expect("panel pinned above").1;
    let view = PanelView::parse::<T>(pinned.as_bytes(), wide_idx)?;
    Ok(view.index_at(pos))
}

#[allow(clippy::too_many_arguments)]
fn solve_block_ooc<T: KernelScalar>(
    meta: &OocBlockMeta<T>,
    store: &OocFactorStore,
    prefetch_depth: usize,
    rhs: &mut [T],
    local: &mut [T],
    bcols: usize,
    mode: ConjTrans,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = meta.size;
    let wide_idx = meta.wide_idx;

    match mode {
        ConjTrans::NoTrans => {
            // Forward solve `L * y = P_r * b` directly in unpivoted row coordinates `rhs`,
            // storing the pivoted solution `y[j]` into `local[j]`.
            let num_lp = meta.l_panels.len();

            if prefetch_depth > 0 {
                for pm in meta.l_panels.iter().take(prefetch_depth) {
                    store.prefetch_block(pm.block_id);
                }
            }

            for p in 0..num_lp {
                if prefetch_depth > 0 && p + prefetch_depth < num_lp {
                    store.prefetch_block(meta.l_panels[p + prefetch_depth].block_id);
                }

                let pm = meta.l_panels[p];
                let pinned = store.pin_block(pm.block_id)?;
                let view = PanelView::parse::<T>(pinned.as_bytes(), wide_idx)?;

                for j in pm.col_start..pm.col_end {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let piv_r = meta.row_perm[j];
                    let y_row = &mut local[j * bcols..(j + 1) * bcols];
                    y_row.copy_from_slice(&rhs[piv_r * bcols..(piv_r + 1) * bcols]);

                    let (s, e) = view.col_range(j - pm.col_start);

                    for pos in s..e {
                        let orig_r = view.index_at(pos);
                        let neg_l = -view.value_at::<T>(pos);
                        let dst_row = &mut rhs[orig_r * bcols..(orig_r + 1) * bcols];

                        for (dst, &yj) in dst_row.iter_mut().zip(y_row.iter()) {
                            *dst = Arithmetic::mul_add(neg_l, yj, *dst);
                        }
                    }
                }

                drop(pinned);
            }

            // Backward solve `U * x = y` in place on `local`, then copy `local` back into `rhs`.
            let num_up = meta.u_panels.len();

            if prefetch_depth > 0 {
                for pm in meta.u_panels.iter().rev().take(prefetch_depth) {
                    store.prefetch_block(pm.block_id);
                }
            }

            for p in (0..num_up).rev() {
                if prefetch_depth > 0 && p >= prefetch_depth {
                    store.prefetch_block(meta.u_panels[p - prefetch_depth].block_id);
                }

                let pm = meta.u_panels[p];
                let pinned = store.pin_block(pm.block_id)?;
                let view = PanelView::parse::<T>(pinned.as_bytes(), wide_idx)?;

                for j in (pm.col_start..pm.col_end).rev() {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    div_row_cached(row_j, meta.u_diag[j], meta.u_inv_diag[j])?;

                    let (s, e) = view.col_range(j - pm.col_start);

                    for pos in s..e {
                        let i = view.index_at(pos);
                        let neg_u = -view.value_at::<T>(pos);
                        let row_i = &mut head[i * bcols..(i + 1) * bcols];

                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = Arithmetic::mul_add(neg_u, zj, *dst);
                        }
                    }
                }

                drop(pinned);
            }

            rhs[..n * bcols].copy_from_slice(&local[..n * bcols]);
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let conj = mode == ConjTrans::ConjTrans;
            local[..n * bcols].copy_from_slice(&rhs[..n * bcols]);

            // Forward solve `op(U) * z = b` in place on `local`.
            let num_up = meta.u_panels.len();

            if prefetch_depth > 0 {
                for pm in meta.u_panels.iter().take(prefetch_depth) {
                    store.prefetch_block(pm.block_id);
                }
            }

            for p in 0..num_up {
                if prefetch_depth > 0 && p + prefetch_depth < num_up {
                    store.prefetch_block(meta.u_panels[p + prefetch_depth].block_id);
                }

                let pm = meta.u_panels[p];
                let pinned = store.pin_block(pm.block_id)?;
                let view = PanelView::parse::<T>(pinned.as_bytes(), wide_idx)?;

                for j in pm.col_start..pm.col_end {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = local.split_at_mut(j * bcols);
                    let row_j = &mut tail[..bcols];
                    let (s, e) = view.col_range(j - pm.col_start);

                    for pos in s..e {
                        let i = view.index_at(pos);
                        let uv = view.value_at::<T>(pos);
                        let neg_u = if conj { -uv.conj() } else { -uv };
                        let row_i = &head[i * bcols..(i + 1) * bcols];

                        for (dst, &zi) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = Arithmetic::mul_add(neg_u, zi, *dst);
                        }
                    }

                    let (d_op, inv_op) = if conj {
                        (meta.u_diag[j].conj(), meta.u_inv_diag[j].conj())
                    } else {
                        (meta.u_diag[j], meta.u_inv_diag[j])
                    };
                    div_row_cached(row_j, d_op, inv_op)?;
                }

                drop(pinned);
            }

            // Backward solve `op(L) * w = z`, writing directly into unpivoted `rhs[row_perm[j]]`.
            let num_lp = meta.l_panels.len();

            if prefetch_depth > 0 {
                for pm in meta.l_panels.iter().rev().take(prefetch_depth) {
                    store.prefetch_block(pm.block_id);
                }
            }

            for p in (0..num_lp).rev() {
                if prefetch_depth > 0 && p >= prefetch_depth {
                    store.prefetch_block(meta.l_panels[p - prefetch_depth].block_id);
                }

                let pm = meta.l_panels[p];
                let pinned = store.pin_block(pm.block_id)?;
                let view = PanelView::parse::<T>(pinned.as_bytes(), wide_idx)?;

                for j in (pm.col_start..pm.col_end).rev() {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let row_j = &mut local[j * bcols..(j + 1) * bcols];
                    let (s, e) = view.col_range(j - pm.col_start);

                    for pos in s..e {
                        let orig_r = view.index_at(pos);
                        let lv = view.value_at::<T>(pos);
                        let neg_l = if conj { -lv.conj() } else { -lv };
                        let row_r = &rhs[orig_r * bcols..(orig_r + 1) * bcols];

                        for (dst, &wr) in row_j.iter_mut().zip(row_r.iter()) {
                            *dst = Arithmetic::mul_add(neg_l, wr, *dst);
                        }
                    }

                    for &v in row_j.iter() {
                        if !v.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                    }

                    let piv_r = meta.row_perm[j];
                    rhs[piv_r * bcols..(piv_r + 1) * bcols].copy_from_slice(row_j);
                }

                drop(pinned);
            }
        }
    }

    Ok(())
}
