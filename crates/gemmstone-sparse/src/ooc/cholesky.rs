//! Out-of-core left-looking multifrontal supernodal (and simplicial fallback) sparse Cholesky
//! solver (`P A Pᵀ = L Lᴴ`) streamed over [`OocFactorStore`].
#![forbid(unsafe_code)]

use crate::cholesky::CholeskyOptions;
use crate::cholesky::symbolic::{
    LowerPanelEntry, NONE, PermutedUpperEntry, SupernodalSymbolic, SymbolicCholesky,
};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::ooc::pager::{OocFactorStore, OocOptions, OocScalar, OocTelemetry};
use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Diag, Elementary, Executor, Float, KernelPreference,
    KernelScalar, Magnitude, MatrixView, MatrixViewMut, MemBuffer, MemStack, One, OpSide, Side,
    SolveError, StackReq, Zero,
};
use gemmstone_kernels::{
    GemmBackendPolicy, GemmDispatchOptions, HerkTrans, gemm_conj_with_options, herk_with_options,
    panel::axpy_contiguous, potrf, trsm,
};
use gemmstone_matrix::Mat;
use std::marker::PhantomData;
use std::path::Path;

/// Maximum multi-RHS column batch width streamed in a single out-of-core factor pass.
const OOC_SOLVE_RHS_BLK: usize = 16;

#[derive(Clone, Debug)]
struct SimplicialLayout {
    block_col_ptrs: Vec<usize>,
    col_block_off: Vec<usize>,
    block_elem_lens: Vec<usize>,
}

#[derive(Clone, Debug)]
enum OocCholeskyMode {
    Empty,
    Supernodal { max_panel_elems: usize },
    Simplicial(SimplicialLayout),
}

/// Out-of-core left-looking supernodal sparse Cholesky factorization (`P A Pᵀ = L Lᴴ`) backed
/// by an aligned NVMe scratch [`OocFactorStore`] governed by [`cauldrun_core::MemoryBudget`].
///
/// Completed supernodal panels (or column chunks on low-fill/simplicial graphs) are spilled to
/// aligned temporary disk blocks whenever resident memory reaches the configured budget, and
/// reloaded on demand with overlapped asynchronous prefetching during both factorization and
/// forward/backward triangular solves.
#[derive(Debug)]
pub struct OocCholesky<T: KernelScalar, I: SparseIndex = usize> {
    symbolic: SymbolicCholesky<I>,
    store: OocFactorStore,
    mode: OocCholeskyMode,
    options: OocOptions,
    _marker: PhantomData<T>,
}

impl<T: KernelScalar, I: SparseIndex> OocCholesky<T, I> {
    /// Analyze and factorize a square symmetric/Hermitian positive-definite matrix `mat`
    /// out-of-core under the memory budget and ordering configured in `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NotHermitian`] if
    /// triangles disagree or diagonal entries are non-real, [`SolveError::NonFinite`] on non-finite
    /// input, [`SolveError::Numeric`] if `mat` is not positive definite,
    /// [`SolveError::InsufficientScratch`] if a single frontal panel exceeds the RAM budget,
    /// [`SolveError::Cancelled`] if cancelled, or [`SolveError::Operator`] on disk I/O failure.
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        options: OocOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        exec.check_cancelled()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        let pattern = mat.to_pattern();
        let chol_opts = CholeskyOptions {
            ordering: options.ordering,
        };
        let symbolic =
            SymbolicCholesky::analyze(&pattern, chol_opts, exec, MemStack::new(&mut []))?;

        Self::factor_with_symbolic(mat, symbolic, options, exec)
    }

    /// Factorize `mat` out-of-core against a precomputed [`SymbolicCholesky`] analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::SymbolicMismatch`] or [`SolveError::DimensionMismatch`] if `mat` does not
    /// match `symbolic`, [`SolveError::NotHermitian`] / [`SolveError::Numeric`] if `mat` is not
    /// Hermitian positive definite, [`SolveError::InsufficientScratch`] if a single panel cannot
    /// fit within the RAM budget, [`SolveError::Cancelled`] if cancelled, or
    /// [`SolveError::Operator`] on disk I/O failure.
    pub fn factor_with_symbolic(
        mat: CompressedView<'_, T, I>,
        symbolic: SymbolicCholesky<I>,
        options: OocOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        options.validate()?;
        exec.check_cancelled()?;
        validate_hermitian_input(mat, &symbolic)?;

        let vals = mat.values();

        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let n = symbolic.nrows();

        if n == 0 {
            let store = OocFactorStore::new(&options)?;

            return Ok(Self {
                symbolic,
                store,
                mode: OocCholeskyMode::Empty,
                options,
                _marker: PhantomData,
            });
        }

        let mut local_a_scale = vec![T::Real::ZERO; n];
        compute_local_a_scale(vals, &symbolic, &mut local_a_scale, exec)?;

        let imag_scale = T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
        let eps_imag_scale = T::Real::EPSILON * imag_scale;

        if let Some(sn) = symbolic.supernodal_data() {
            let (store, max_panel_elems) = factor_supernodal_ooc(
                vals,
                &symbolic,
                sn,
                &local_a_scale,
                eps_imag_scale,
                &options,
                exec,
            )?;

            return Ok(Self {
                symbolic,
                store,
                mode: OocCholeskyMode::Supernodal { max_panel_elems },
                options,
                _marker: PhantomData,
            });
        }

        let (store, layout) = factor_simplicial_ooc(
            vals,
            &symbolic,
            &local_a_scale,
            eps_imag_scale,
            &options,
            exec,
        )?;

        Ok(Self {
            symbolic,
            store,
            mode: OocCholeskyMode::Simplicial(layout),
            options,
            _marker: PhantomData,
        })
    }

    /// Matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.nrows()
    }

    /// Number of strict lower-triangular nonzeros in `L`.
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.symbolic.l_nnz()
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

    /// Immutable symbolic analysis used for this factorization.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicCholesky<I> {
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

    /// Evict all unpinned cached factor blocks to aligned NVMe scratch to free RAM inside a
    /// shared [`cauldrun_core::MemoryBudget`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if a disk write failed.
    #[inline]
    pub fn evict_cache(&self) -> Result<(), SolveError> {
        self.store.evict_unpinned()
    }

    /// Solve `A * X = rhs` streaming factors from NVMe scratch into a newly allocated [`Mat<T>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite values,
    /// [`SolveError::InsufficientScratch`] if reloading a panel exceeds the RAM budget,
    /// [`SolveError::Cancelled`] if cancelled, or [`SolveError::Operator`] on disk I/O failure.
    pub fn solve(&self, rhs: MatrixView<'_, T>, exec: Executor<'_>) -> Result<Mat<T>, SolveError> {
        self.solve_trans(rhs, ConjTrans::NoTrans, exec)
    }

    /// Solve `op(A) * X = rhs` streaming factors from NVMe scratch into a newly allocated [`Mat<T>`].
    ///
    /// Because `A = Aᴴ` is Hermitian, `ConjTrans::NoTrans` and `ConjTrans::ConjTrans` solve
    /// `A X = rhs`, while `ConjTrans::Trans` solves `Aᵀ X = conj(A) X = rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite values,
    /// [`SolveError::InsufficientScratch`] if reloading a panel exceeds the RAM budget,
    /// [`SolveError::Cancelled`] if cancelled, or [`SolveError::Operator`] on disk I/O failure.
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

    /// Solve `op(A) * x = rhs` for a single right-hand-side vector, returning the solution vector.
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

    /// Solve `op(A) * X = rhs` in place across single or multiple right-hand-side columns by
    /// streaming factor panels forward and backward through [`OocFactorStore`].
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

        let conjugate_rhs = matches!(mode, ConjTrans::Trans) && !T::IS_REAL;

        if conjugate_rhs {
            for j in 0..nrhs {
                for i in 0..n {
                    rhs[(i, j)] = rhs[(i, j)].conj();
                }
            }
        }

        let res = match &self.mode {
            OocCholeskyMode::Empty => Ok(()),
            OocCholeskyMode::Supernodal { max_panel_elems } => {
                let Some(sn) = self.symbolic.supernodal_data() else {
                    return Err(SolveError::InvalidFactorization);
                };

                solve_supernodal_ooc(
                    &self.symbolic,
                    sn,
                    &self.store,
                    *max_panel_elems,
                    self.options.prefetch_depth,
                    rhs.reborrow(),
                    exec,
                )
            }
            OocCholeskyMode::Simplicial(layout) => solve_simplicial_ooc(
                &self.symbolic,
                layout,
                &self.store,
                self.options.prefetch_depth,
                rhs.reborrow(),
                exec,
            ),
        };

        if conjugate_rhs {
            for j in 0..nrhs {
                for i in 0..n {
                    rhs[(i, j)] = rhs[(i, j)].conj();
                }
            }
        }

        res
    }
}

#[inline]
fn gather_entry_value<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    entry: &PermutedUpperEntry<I>,
) -> T {
    let raw = vals[entry.src_offset];
    let v0 = if entry.conj { raw.conj() } else { raw };

    if entry.mirror_offset != NONE {
        let m_conj = vals[entry.mirror_offset].conj();

        if v0 == m_conj {
            v0
        } else {
            let half = T::Real::from_f64(0.5);
            v0.scale(half) + m_conj.scale(half)
        }
    } else {
        v0
    }
}

#[inline]
pub(super) fn gather_lower_entry_value<T: KernelScalar>(vals: &[T], entry: &LowerPanelEntry) -> T {
    let raw = vals[entry.src_offset];
    let v0 = if entry.conj { raw.conj() } else { raw };

    let b_upper = if entry.mirror_offset != NONE {
        let m_conj = vals[entry.mirror_offset].conj();

        if v0 == m_conj {
            v0
        } else {
            let half = T::Real::from_f64(0.5);
            v0.scale(half) + m_conj.scale(half)
        }
    } else {
        v0
    };

    if entry.is_diag {
        b_upper
    } else {
        b_upper.conj()
    }
}

#[inline]
pub(super) fn deterministic_gemm_options(
    exec: Executor<'_>,
    allow_intra_par: bool,
) -> GemmDispatchOptions {
    let backend = match exec.kernel_preference() {
        KernelPreference::Scalar => GemmBackendPolicy::ForceScalar,
        KernelPreference::MatrixUnit => GemmBackendPolicy::ForceSme2,
        KernelPreference::Auto | KernelPreference::Vector => GemmBackendPolicy::ForceVector,
    };

    GemmDispatchOptions {
        backend,
        min_parallel_flops: None,
        max_parallel_lanes: if allow_intra_par { None } else { Some(1) },
    }
}

fn validate_hermitian_input<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    symbolic: &SymbolicCholesky<I>,
) -> Result<(), SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if mat.nrows() != symbolic.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.nrows(), symbolic.nrows()),
            actual: mat.shape(),
        });
    }

    if mat.major() != symbolic.major()
        || mat.nnz() != symbolic.nnz()
        || mat.pattern_hash() != symbolic.pattern_hash()
    {
        return Err(SolveError::SymbolicMismatch);
    }

    let values = mat.values();
    let tol_scale = T::Real::EPSILON * T::Real::from_f64(64.0);
    let quarter = T::Real::from_f64(0.25);
    let overflow_guard = T::Real::MAX * quarter;

    for &(upper, lower) in symbolic.mirrors.iter() {
        let a = values[upper];
        let b = values[lower].conj();

        if !a.is_finite() || !b.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if a != b {
            let a_abs = a.abs();
            let b_abs = b.abs();
            let exceeds = if a_abs > overflow_guard || b_abs > overflow_guard {
                let diff_q = (a.scale(quarter) - b.scale(quarter)).abs();
                let mag_q = a_abs * quarter + b_abs * quarter;
                !diff_q.is_finite() || diff_q > tol_scale * mag_q
            } else {
                let diff = (a - b).abs();
                let mag = a_abs + b_abs;
                !diff.is_finite() || diff > tol_scale * mag
            };

            if exceeds {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    Ok(())
}

fn compute_local_a_scale<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &mut [T::Real],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if T::IS_REAL {
        return Ok(());
    }

    let n = symbolic.nrows();

    for k in 0..n {
        if k.is_multiple_of(128) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];

        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);

            if row == k {
                let re_abs = v.real().abs();

                if re_abs > local_a_scale[k] {
                    local_a_scale[k] = re_abs;
                }
            } else {
                let mag = v.abs();

                if mag > local_a_scale[k] {
                    local_a_scale[k] = mag;
                }

                if mag > local_a_scale[row] {
                    local_a_scale[row] = mag;
                }
            }
        }
    }

    Ok(())
}

#[inline]
pub(super) fn map_sorted_subset(
    needle: &[usize],
    haystack: &[usize],
    offset: usize,
    out: &mut [usize],
) {
    if needle.len() == haystack.len() {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = offset + i;
        }
        return;
    }

    let mut pos = 0usize;
    let use_binary = haystack.len() > needle.len().saturating_mul(8);

    for (dst, &target) in out.iter_mut().zip(needle.iter()) {
        if use_binary {
            let rel = haystack[pos..]
                .binary_search(&target)
                .expect("supernodal inclusion guarantees target in haystack");
            pos += rel;
        } else {
            while haystack[pos] < target {
                pos += 1;
            }
            debug_assert_eq!(haystack[pos], target);
        }

        *dst = offset + pos;
        pos += 1;
    }
}

pub(super) fn snode_kernel_scratch_req<T: KernelScalar>(
    sn: &SupernodalSymbolic,
    exec: Executor<'_>,
) -> StackReq {
    let herk_req = gemmstone_kernels::herk_scratch_req::<T>(sn.max_upd_cols, sn.max_width, exec);
    let gemm_req = gemmstone_kernels::gemm_scratch_req::<T>(
        sn.max_panel_rows,
        sn.max_width,
        sn.max_upd_cols,
        exec,
    );
    let potrf_req = gemmstone_kernels::potrf::factor_scratch_req::<T>(sn.max_width, Executor::Seq);
    let trsm_req = gemmstone_kernels::trsm_scratch_req::<T>(
        OpSide::Right,
        sn.max_offdiag_rows,
        sn.max_width,
        Executor::Seq,
    );

    herk_req.or(gemm_req).or(potrf_req).or(trsm_req)
}

#[allow(clippy::too_many_arguments)]
fn factor_supernodal_ooc<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    sn: &SupernodalSymbolic,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    options: &OocOptions,
    exec: Executor<'_>,
) -> Result<(OocFactorStore, usize), SolveError> {
    let num_snodes = sn.num_supernodes();
    let mut max_panel_elems = 0usize;

    for s in 0..num_snodes {
        let elems = sn.val_ptrs[s + 1] - sn.val_ptrs[s];

        if elems > max_panel_elems {
            max_panel_elems = elems;
        }
    }

    let max_panel_bytes = (max_panel_elems as u64).saturating_mul(T::BYTE_SIZE as u64);
    let budget_limit = options.effective_budget_bytes();

    if max_panel_bytes > budget_limit {
        return Err(SolveError::InsufficientScratch {
            required_bytes: max_panel_bytes.min(usize::MAX as u64) as usize,
            available_bytes: budget_limit.min(usize::MAX as u64) as usize,
        });
    }

    if options.right_looking_target_caching
        && let Some(res) = super::cholesky_rl::try_factor_supernodal_ooc_right_looking(
            vals,
            symbolic,
            sn,
            local_a_scale,
            eps_imag_scale,
            options,
            exec,
        )?
    {
        return Ok(res);
    }

    let mut last_consumer = vec![NONE; num_snodes];

    for s in 0..num_snodes {
        for upd in &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]] {
            last_consumer[upd.src_snode] = s;
        }
    }

    let store = OocFactorStore::with_capacity(num_snodes, options)?;
    let gemm_opts = deterministic_gemm_options(exec, true);
    let depth = options.prefetch_depth;

    let mut panel_buf = vec![T::ZERO; max_panel_elems];
    let mut decode_buf = vec![T::ZERO; max_panel_elems];
    let mut upd_buf = vec![T::ZERO; sn.max_upd_elems];
    let mut rel_map = vec![0usize; sn.max_panel_rows];
    let mut kernel_buf = MemBuffer::new(snode_kernel_scratch_req::<T>(sn, exec));

    for s in 0..num_snodes {
        if s.is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let h = m - w;
        let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];
        let panel_bytes = (panel_len as u64).saturating_mul(T::BYTE_SIZE as u64);

        // 1. Reserve active panel RAM against `cauldrun_core::MemoryBudget` before writing.
        let panel_guard = store.reserve_working_bytes(panel_bytes)?;
        let panel_s = &mut panel_buf[..panel_len];
        panel_s.fill(T::ZERO);

        // 2. Scatter pre-resolved lower-triangle input entries of B = P A P^T into panel_s.
        for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
            panel_s[entry.panel_offset] = gather_lower_entry_value(vals, entry);
        }

        for c in 0..w {
            let global_k = c0 + c;
            let b_kk = panel_s[c * m + c];
            let b_re = b_kk.real();

            if b_re <= T::Real::ZERO {
                return Err(SolveError::not_positive_definite(symbolic.perm()[global_k]));
            }

            if b_kk.imag() != T::Real::ZERO {
                let local_scale = local_a_scale[global_k].max(b_re);
                let imag_tol = eps_imag_scale * local_scale;

                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }

            panel_s[c * m + c] = T::from_real(b_re);
        }

        // 3. Apply left-looking Hermitian rank-k updates from descendant supernodes k < s
        //    with overlapped asynchronous prefetching of upcoming descendants.
        let upds = &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]];

        if depth > 0 {
            for upd in upds.iter().take(depth) {
                store.prefetch_block(upd.src_snode);
            }
        }

        for (u_idx, upd) in upds.iter().enumerate() {
            if depth > 0
                && let Some(next_upd) = upds.get(u_idx + depth)
            {
                store.prefetch_block(next_upd.src_snode);
            }

            let k = upd.src_snode;
            let w_k = sn.col_ptrs[k + 1] - sn.col_ptrs[k];
            let k_rows = &sn.rows[sn.row_ptrs[k]..sn.row_ptrs[k + 1]];
            let m_k = k_rows.len();
            let p_start = upd.p_start;
            let p_end = upd.p_end;
            let r_top = p_end - p_start;
            let r_bot = m_k - p_end;
            let r_tot = m_k - p_start;
            let k_len = sn.val_ptrs[k + 1] - sn.val_ptrs[k];

            let pinned_k = store.pin_block(k)?;
            let panel_k = &mut decode_buf[..k_len];
            T::decode_into(pinned_k.as_bytes(), panel_k)?;

            let lk_view = MatrixView::from_col_major(panel_k, m_k, w_k)?;
            let a1 = lk_view.slice(p_start..p_end, 0..w_k)?;
            let kernel_stack = MemStack::new(&mut kernel_buf);

            if r_top == w {
                {
                    let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                    let (mut l11, mut l21) = panel_view.split_at_rows(w)?;

                    herk_with_options(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        a1,
                        l11.reborrow(),
                        Accum::Add,
                        -T::Real::ONE,
                        exec,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    if r_bot > 0 && r_bot == h {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            l21.reborrow(),
                            Accum::Add,
                            -T::ONE,
                            exec,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                if r_bot > 0 && r_bot < h {
                    let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                    let upd_bot_len = r_bot * w;
                    let upd_bot_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_bot_len], r_bot, w)?;
                    gemm_conj_with_options(
                        a2,
                        Conj::No,
                        a1.transpose(),
                        Conj::Yes,
                        upd_bot_view,
                        Accum::Replace,
                        T::ONE,
                        exec,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    map_sorted_subset(&k_rows[p_end..m_k], &s_rows[w..m], w, &mut rel_map[..r_bot]);

                    for j in 0..w {
                        let dst_col = &mut panel_s[j * m..(j + 1) * m];
                        let src_col = &upd_buf[j * r_bot..(j + 1) * r_bot];

                        for (i, &dst_r) in rel_map[..r_bot].iter().enumerate() {
                            dst_col[dst_r] -= src_col[i];
                        }
                    }
                }
            } else {
                let upd_len = r_tot * r_top;
                {
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    let (mut upd_top, mut upd_bot) = upd_view.split_at_rows(r_top)?;

                    herk_with_options(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        a1,
                        upd_top.reborrow(),
                        Accum::Replace,
                        T::Real::ONE,
                        exec,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    if r_bot > 0 {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            upd_bot.reborrow(),
                            Accum::Replace,
                            T::ONE,
                            exec,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                for (i, &r_global) in k_rows[p_start..p_end].iter().enumerate() {
                    rel_map[i] = r_global - c0;
                }

                if r_bot > 0 {
                    map_sorted_subset(
                        &k_rows[p_end..m_k],
                        &s_rows[w..m],
                        w,
                        &mut rel_map[r_top..r_tot],
                    );
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    dst_col[dst_col_idx] =
                        T::from_real(dst_col[dst_col_idx].real() - src_col[j].real());

                    for i in (j + 1)..r_tot {
                        dst_col[rel_map[i]] -= src_col[i];
                    }
                }
            }

            drop(pinned_k);

            if options.right_looking_target_caching && last_consumer[k] == s {
                store.mark_block_final_consumed(k)?;
            }
        }

        // Overlap the next supernode's first descendant prefetch with local `potrf` + `trsm`.
        if depth > 0 && s + 1 < num_snodes {
            let next_upds = &sn.upd_entries[sn.upd_ptrs[s + 1]..sn.upd_ptrs[s + 2]];

            for upd in next_upds.iter().take(depth) {
                store.prefetch_block(upd.src_snode);
            }
        }

        // 4. Factor diagonal block L_11 with potrf and solve off-diagonal panel L_21 with trsm.
        {
            let kernel_stack = MemStack::new(&mut kernel_buf);
            let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
            let (mut l11, l21) = panel_view.split_at_rows(w)?;

            potrf::factor_in_place_with_policy(
                l11.reborrow(),
                Side::Lower,
                potrf::HermitianDiagPolicy::ProjectReal,
                Executor::Seq,
                kernel_stack,
            )
            .map_err(|e| e.map_pivot(|local_i| symbolic.perm()[c0 + local_i]))?;

            if h > 0 {
                trsm(
                    OpSide::Right,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::ConjTrans,
                    l11.as_view(),
                    l21,
                    Executor::Seq,
                    kernel_stack,
                )?;
            }
        }

        // 5. Serialize and transfer the panel reservation into `OocFactorStore`.
        let mut encoded = Vec::with_capacity(panel_bytes as usize);
        T::encode_slice(panel_s, &mut encoded);
        store.store_block_with_guard(s, encoded, panel_guard)?;
    }

    Ok((store, max_panel_elems))
}

fn solve_supernodal_ooc<T: KernelScalar, I: SparseIndex>(
    symbolic: &SymbolicCholesky<I>,
    sn: &SupernodalSymbolic,
    store: &OocFactorStore,
    max_panel_elems: usize,
    prefetch_depth: usize,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = symbolic.nrows();
    let nrhs = rhs.ncols();
    let num_snodes = sn.num_supernodes();
    let perm = symbolic.perm();
    let blk = nrhs.min(OOC_SOLVE_RHS_BLK);

    let mut work = vec![T::ZERO; n * blk];
    let mut tmp = vec![T::ZERO; sn.max_offdiag_rows * blk];
    let mut decode_buf = vec![T::ZERO; max_panel_elems];

    let trsm_req =
        gemmstone_kernels::trsm_scratch_req::<T>(OpSide::Left, sn.max_width, blk, Executor::Seq);
    let gemm_req = if blk > 1 {
        gemmstone_kernels::gemm_scratch_req::<T>(
            sn.max_offdiag_rows,
            sn.max_width,
            blk,
            Executor::Seq,
        )
        .or(gemmstone_kernels::gemm_scratch_req::<T>(
            sn.max_width,
            sn.max_offdiag_rows,
            blk,
            Executor::Seq,
        ))
    } else {
        StackReq::EMPTY
    };
    let mut kernel_buf = MemBuffer::new(trsm_req.or(gemm_req));
    let gemm_opts = deterministic_gemm_options(exec, false);

    for col0 in (0..nrhs).step_by(blk) {
        exec.check_cancelled()?;
        let bcols = blk.min(nrhs - col0);
        let work_slice = &mut work[..n * bcols];

        for c in 0..bcols {
            let dst_col = &mut work_slice[c * n..(c + 1) * n];

            for (k, &orig) in perm.iter().enumerate() {
                dst_col[k] = rhs[(orig, col0 + c)];
            }
        }

        // 1. Streaming forward solve: L * Z = P * B with overlapped forward prefetch.
        if prefetch_depth > 0 {
            for p in 0..prefetch_depth.min(num_snodes) {
                store.prefetch_block(p);
            }
        }

        for s in 0..num_snodes {
            if s.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            if prefetch_depth > 0 && s + prefetch_depth < num_snodes {
                store.prefetch_block(s + prefetch_depth);
            }

            let c0 = sn.col_ptrs[s];
            let c1 = sn.col_ptrs[s + 1];
            let w = c1 - c0;
            let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
            let m = s_rows.len();
            let h = m - w;
            let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];

            let pinned = store.pin_block(s)?;
            let panel_s = &mut decode_buf[..panel_len];
            T::decode_into(pinned.as_bytes(), panel_s)?;

            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
            let (l11, l21) = panel_view.split_at_rows(w)?;
            let kernel_stack = MemStack::new(&mut kernel_buf);

            if bcols == 1 {
                let x_s = MatrixViewMut::from_col_major(&mut work_slice[c0..c1], w, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;

                if h > 0 {
                    let tmp_h = &mut tmp[..h];
                    tmp_h.fill(T::ZERO);

                    for c in 0..w {
                        let xc = work_slice[c0 + c];

                        if xc != T::ZERO {
                            let l21_col = &panel_s[c * m + w..(c + 1) * m];
                            axpy_contiguous(xc, l21_col, tmp_h)?;
                        }
                    }

                    for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                        let updated = work_slice[global_r] - tmp_h[i];

                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        work_slice[global_r] = updated;
                    }
                }
            } else {
                {
                    let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                        .into_slice(c0..c1, 0..bcols)?;
                    trsm(
                        OpSide::Left,
                        Side::Lower,
                        Diag::NonUnit,
                        ConjTrans::NoTrans,
                        l11,
                        x_s.reborrow(),
                        Executor::Seq,
                        kernel_stack,
                    )?;

                    if h > 0 {
                        let tmp_view =
                            MatrixViewMut::from_col_major(&mut tmp[..h * bcols], h, bcols)?;
                        gemm_conj_with_options(
                            l21,
                            Conj::No,
                            x_s.as_view(),
                            Conj::No,
                            tmp_view,
                            Accum::Replace,
                            T::ONE,
                            Executor::Seq,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                if h > 0 {
                    for c in 0..bcols {
                        let dst_col = &mut work_slice[c * n..(c + 1) * n];
                        let src_col = &tmp[c * h..(c + 1) * h];

                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            let updated = dst_col[global_r] - src_col[i];

                            if !updated.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }

                            dst_col[global_r] = updated;
                        }
                    }
                }
            }

            drop(pinned);
        }

        // 2. Streaming backward solve: L^H * U = Z with overlapped reverse prefetch.
        if prefetch_depth > 0 {
            let start_p = num_snodes.saturating_sub(prefetch_depth);

            for p in (start_p..num_snodes).rev() {
                store.prefetch_block(p);
            }
        }

        for s in (0..num_snodes).rev() {
            if s.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            if prefetch_depth > 0 && s >= prefetch_depth {
                store.prefetch_block(s - prefetch_depth);
            }

            let c0 = sn.col_ptrs[s];
            let c1 = sn.col_ptrs[s + 1];
            let w = c1 - c0;
            let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
            let m = s_rows.len();
            let h = m - w;
            let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];

            let pinned = store.pin_block(s)?;
            let panel_s = &mut decode_buf[..panel_len];
            T::decode_into(pinned.as_bytes(), panel_s)?;

            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
            let (l11, l21) = panel_view.split_at_rows(w)?;
            let kernel_stack = MemStack::new(&mut kernel_buf);

            if bcols == 1 {
                if h > 0 {
                    let tmp_h = &mut tmp[..h];

                    for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                        tmp_h[i] = work_slice[global_r];
                    }

                    for c in 0..w {
                        let l21_col = &panel_s[c * m + w..(c + 1) * m];
                        let mut sum = work_slice[c0 + c];

                        if T::IS_REAL {
                            for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                                sum = Arithmetic::mul_add(-lv, tv, sum);
                            }
                        } else {
                            for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                                sum = Arithmetic::mul_add(-lv.conj(), tv, sum);
                            }
                        }

                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        work_slice[c0 + c] = sum;
                    }
                }

                let x_s = MatrixViewMut::from_col_major(&mut work_slice[c0..c1], w, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::ConjTrans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;
            } else {
                if h > 0 {
                    for c in 0..bcols {
                        let src_col = &work_slice[c * n..(c + 1) * n];
                        let dst_col = &mut tmp[c * h..(c + 1) * h];

                        for (i, &global_r) in s_rows[w..m].iter().enumerate() {
                            dst_col[i] = src_col[global_r];
                        }
                    }
                }

                let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                    .into_slice(c0..c1, 0..bcols)?;

                if h > 0 {
                    let tmp_view = MatrixView::from_col_major(&tmp[..h * bcols], h, bcols)?;
                    gemm_conj_with_options(
                        l21.transpose(),
                        Conj::Yes,
                        tmp_view,
                        Conj::No,
                        x_s.reborrow(),
                        Accum::Add,
                        -T::ONE,
                        Executor::Seq,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    for c in 0..bcols {
                        for r in 0..w {
                            if !x_s[(r, c)].is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }

                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::ConjTrans,
                    l11,
                    x_s,
                    Executor::Seq,
                    kernel_stack,
                )?;
            }

            drop(pinned);
        }

        for c in 0..bcols {
            let src_col = &work_slice[c * n..(c + 1) * n];

            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col0 + c)] = src_col[k];
            }
        }
    }

    Ok(())
}

/// Left-looking column-chunked simplicial out-of-core Cholesky for small or 1D/tree graphs
/// where supernode amalgamation is not active.
fn factor_simplicial_ooc<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    options: &OocOptions,
    exec: Executor<'_>,
) -> Result<(OocFactorStore, SimplicialLayout), SolveError> {
    let n = symbolic.nrows();
    let l_ptrs = symbolic.l_col_ptrs();
    let l_rows = symbolic.l_row_indices();
    let budget_limit = options.effective_budget_bytes();
    let target_chunk_bytes = (budget_limit / 4).clamp(1024, 256 * 1024).min(budget_limit);

    // Partition columns `0..n` into contiguous byte-bounded column chunks.
    let mut block_col_ptrs = vec![0usize];
    let mut col_to_block = vec![0usize; n];
    let mut col_block_off = vec![0usize; n];
    let mut block_elem_lens = Vec::new();

    let mut cur_elems = 0usize;

    for col in 0..n {
        let col_elems = 1 + (l_ptrs[col + 1] - l_ptrs[col]);
        let col_bytes = (col_elems as u64).saturating_mul(T::BYTE_SIZE as u64);

        if col_bytes > budget_limit {
            return Err(SolveError::InsufficientScratch {
                required_bytes: col_bytes.min(usize::MAX as u64) as usize,
                available_bytes: budget_limit.min(usize::MAX as u64) as usize,
            });
        }

        let next_bytes = ((cur_elems + col_elems) as u64).saturating_mul(T::BYTE_SIZE as u64);

        if cur_elems > 0 && next_bytes > target_chunk_bytes {
            block_elem_lens.push(cur_elems);
            block_col_ptrs.push(col);
            cur_elems = 0;
        }

        let blk_id = block_elem_lens.len();
        col_to_block[col] = blk_id;
        col_block_off[col] = cur_elems;
        cur_elems += col_elems;
    }

    block_elem_lens.push(cur_elems);
    block_col_ptrs.push(n);

    let num_blocks = block_elem_lens.len();
    let store = OocFactorStore::with_capacity(num_blocks, options)?;

    // Build lower-triangle CSC of B = P A P^T from `symbolic.b_entries` (which stores upper B).
    let mut lower_counts = vec![0usize; n];

    for c in 0..n {
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[c]..symbolic.b_col_ptrs[c + 1]] {
            lower_counts[entry.row.to_usize()] += 1;
        }
    }

    let mut lower_ptrs = vec![0usize; n + 1];

    for c in 0..n {
        lower_ptrs[c + 1] = lower_ptrs[c] + lower_counts[c];
    }

    let mut lower_rows = vec![0usize; lower_ptrs[n]];
    let mut lower_vals = vec![T::ZERO; lower_ptrs[n]];
    let mut lower_fill = lower_ptrs[..n].to_vec();

    for c in 0..n {
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[c]..symbolic.b_col_ptrs[c + 1]] {
            let r = entry.row.to_usize();
            let v_upper = gather_entry_value(vals, entry);
            let dst = lower_fill[r];
            lower_rows[dst] = c;
            lower_vals[dst] = if r == c { v_upper } else { v_upper.conj() };
            lower_fill[r] = dst + 1;
        }
    }

    let mut acc = vec![T::ZERO; n];
    let mut col_head = vec![NONE; n];
    let mut col_next = vec![NONE; n];
    let mut col_pos: Vec<usize> = l_ptrs[..n].to_vec();
    let mut contrib_cols = Vec::new();
    let max_blk_elems = block_elem_lens.iter().copied().max().unwrap_or(0);
    let mut decode_buf = vec![T::ZERO; max_blk_elems];

    for b in 0..num_blocks {
        exec.check_cancelled()?;
        let c0 = block_col_ptrs[b];
        let c1 = block_col_ptrs[b + 1];
        let blk_elems = block_elem_lens[b];
        let blk_bytes = (blk_elems as u64).saturating_mul(T::BYTE_SIZE as u64);

        let chunk_guard = store.reserve_working_bytes(blk_bytes)?;
        let mut chunk_vals = vec![T::ZERO; blk_elems];

        for k in c0..c1 {
            if k.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let mut saw_diag = false;

            for pos in lower_ptrs[k]..lower_ptrs[k + 1] {
                let r = lower_rows[pos];
                acc[r] = lower_vals[pos];

                if r == k {
                    saw_diag = true;
                }
            }

            if !saw_diag {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }

            let b_kk = acc[k];
            let b_re = b_kk.real();

            if b_re <= T::Real::ZERO {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }

            if b_kk.imag() != T::Real::ZERO {
                let local_scale = local_a_scale[k].max(b_re);
                let imag_tol = eps_imag_scale * local_scale;

                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }

            acc[k] = T::from_real(b_re);

            // Collect and sort all contributing earlier columns j < k touching row k.
            contrib_cols.clear();
            let mut j = col_head[k];
            col_head[k] = NONE;

            while j != NONE {
                let next = col_next[j];
                col_next[j] = NONE;
                contrib_cols.push(j);
                j = next;
            }

            contrib_cols.sort_unstable();

            let mut cached_blk: Option<usize> = None;

            for &j in &contrib_cols {
                let bj = col_to_block[j];
                let pos_k = col_pos[j];
                let l_start = l_ptrs[j];
                let l_end = l_ptrs[j + 1];
                let rel_k = pos_k - l_start;
                let base_j = col_block_off[j] + 1;

                let src_slice: &[T] = if bj == b {
                    &chunk_vals
                } else {
                    if cached_blk != Some(bj) {
                        let pinned = store.pin_block(bj)?;
                        let len_j = block_elem_lens[bj];
                        T::decode_into(pinned.as_bytes(), &mut decode_buf[..len_j])?;
                        cached_blk = Some(bj);
                    }

                    &decode_buf[..block_elem_lens[bj]]
                };

                let l_kj = src_slice[base_j + rel_k];
                let neg_lkj_conj = -l_kj.conj();
                acc[k] = T::from_real(acc[k].real() - l_kj.abs_sq());

                for pos in (pos_k + 1)..l_end {
                    let r = l_rows[pos].to_usize();
                    let l_rj = src_slice[base_j + (pos - l_start)];
                    acc[r] = Arithmetic::mul_add(l_rj, neg_lkj_conj, acc[r]);
                }

                let next_pos = pos_k + 1;
                col_pos[j] = next_pos;

                if next_pos < l_end {
                    let next_r = l_rows[next_pos].to_usize();
                    col_next[j] = col_head[next_r];
                    col_head[next_r] = j;
                }
            }

            let d_k = acc[k].real();
            acc[k] = T::ZERO;

            if !d_k.is_finite() || d_k <= T::Real::ZERO {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }

            let l_kk = d_k.sqrt();

            if !l_kk.is_finite() || l_kk == T::Real::ZERO {
                return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
            }

            let l_kk_t = T::from_real(l_kk);
            let off_k = col_block_off[k];
            chunk_vals[off_k] = l_kk_t;

            let ls = l_ptrs[k];
            let le = l_ptrs[k + 1];

            for pos in ls..le {
                let r = l_rows[pos].to_usize();
                let v = acc[r];
                acc[r] = T::ZERO;
                let l_rk = KernelScalar::div_fast(v, l_kk_t);

                if !l_rk.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                chunk_vals[off_k + 1 + (pos - ls)] = l_rk;
            }

            if ls < le {
                let first_r = l_rows[ls].to_usize();
                col_next[k] = col_head[first_r];
                col_head[first_r] = k;
            }
        }

        let mut encoded = Vec::with_capacity(blk_bytes as usize);
        T::encode_slice(&chunk_vals, &mut encoded);
        store.store_block_with_guard(b, encoded, chunk_guard)?;
    }

    let layout = SimplicialLayout {
        block_col_ptrs,
        col_block_off,
        block_elem_lens,
    };

    Ok((store, layout))
}

fn solve_simplicial_ooc<T: KernelScalar, I: SparseIndex>(
    symbolic: &SymbolicCholesky<I>,
    layout: &SimplicialLayout,
    store: &OocFactorStore,
    prefetch_depth: usize,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = symbolic.nrows();
    let nrhs = rhs.ncols();
    let perm = symbolic.perm();
    let l_ptrs = symbolic.l_col_ptrs();
    let l_rows = symbolic.l_row_indices();
    let num_blocks = layout.block_elem_lens.len();
    let max_blk_elems = layout.block_elem_lens.iter().copied().max().unwrap_or(0);
    let blk = nrhs.min(OOC_SOLVE_RHS_BLK);

    let mut work = vec![T::ZERO; n * blk];
    let mut decode_buf = vec![T::ZERO; max_blk_elems];

    for col0 in (0..nrhs).step_by(blk) {
        exec.check_cancelled()?;
        let bcols = blk.min(nrhs - col0);
        let work_slice = &mut work[..n * bcols];

        for (k, &orig) in perm.iter().enumerate() {
            let dst = &mut work_slice[k * bcols..(k + 1) * bcols];

            for c in 0..bcols {
                dst[c] = rhs[(orig, col0 + c)];
            }
        }

        // Forward solve: L * Z = P * B.
        if prefetch_depth > 0 {
            for p in 0..prefetch_depth.min(num_blocks) {
                store.prefetch_block(p);
            }
        }

        for b in 0..num_blocks {
            if prefetch_depth > 0 && b + prefetch_depth < num_blocks {
                store.prefetch_block(b + prefetch_depth);
            }

            let pinned = store.pin_block(b)?;
            let blk_len = layout.block_elem_lens[b];
            let chunk = &mut decode_buf[..blk_len];
            T::decode_into(pinned.as_bytes(), chunk)?;

            let c0 = layout.block_col_ptrs[b];
            let c1 = layout.block_col_ptrs[b + 1];

            for j in c0..c1 {
                let off_j = layout.col_block_off[j];
                let dj_t = chunk[off_j];
                let (head, tail) = work_slice.split_at_mut((j + 1) * bcols);
                let row_j = &mut head[j * bcols..(j + 1) * bcols];

                for v in row_j.iter_mut() {
                    *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                }

                let ls = l_ptrs[j];
                let le = l_ptrs[j + 1];

                for pos in ls..le {
                    let i = l_rows[pos].to_usize();
                    let neg_lij = -chunk[off_j + 1 + (pos - ls)];
                    let off = (i - (j + 1)) * bcols;
                    let row_i = &mut tail[off..off + bcols];

                    for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                        *dst = Arithmetic::mul_add(neg_lij, zj, *dst);
                    }
                }
            }

            drop(pinned);
        }

        // Backward solve: L^H * U = Z.
        if prefetch_depth > 0 {
            let start_p = num_blocks.saturating_sub(prefetch_depth);

            for p in (start_p..num_blocks).rev() {
                store.prefetch_block(p);
            }
        }

        for b in (0..num_blocks).rev() {
            if prefetch_depth > 0 && b >= prefetch_depth {
                store.prefetch_block(b - prefetch_depth);
            }

            let pinned = store.pin_block(b)?;
            let blk_len = layout.block_elem_lens[b];
            let chunk = &mut decode_buf[..blk_len];
            T::decode_into(pinned.as_bytes(), chunk)?;

            let c0 = layout.block_col_ptrs[b];
            let c1 = layout.block_col_ptrs[b + 1];

            for j in (c0..c1).rev() {
                let off_j = layout.col_block_off[j];
                let dj_t = chunk[off_j];
                let (head, tail) = work_slice.split_at_mut((j + 1) * bcols);
                let row_j = &mut head[j * bcols..(j + 1) * bcols];

                let ls = l_ptrs[j];
                let le = l_ptrs[j + 1];

                for pos in ls..le {
                    let i = l_rows[pos].to_usize();
                    let neg_lij_conj = -chunk[off_j + 1 + (pos - ls)].conj();
                    let off = (i - (j + 1)) * bcols;
                    let row_i = &tail[off..off + bcols];

                    for (dst, &ui) in row_j.iter_mut().zip(row_i.iter()) {
                        *dst = Arithmetic::mul_add(neg_lij_conj, ui, *dst);
                    }
                }

                for v in row_j.iter_mut() {
                    *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                }
            }

            drop(pinned);
        }

        for (k, &orig) in perm.iter().enumerate() {
            let src = &work_slice[k * bcols..(k + 1) * bcols];

            for c in 0..bcols {
                rhs[(orig, col0 + c)] = src[c];
            }
        }
    }

    Ok(())
}
