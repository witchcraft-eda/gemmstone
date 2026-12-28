//! Stages 2–4 (`factor`, zero-allocation `refactor`, and single/multi-RHS `solve_in_place`)
//! for [`SparseCholesky`] (`P A Pᵀ = L Lᴴ`) and [`SparseLdlt`] (`P A Pᵀ = L D Lᴴ`).
use crate::cholesky::multifrontal_bk::{factor_multifrontal_bk_into, should_use_multifrontal_bk};
use crate::cholesky::symbolic::{
    EtreeTask, LazyLRowIndices, LowerPanelEntry, MAX_SUPERNODE_WIDTH, NONE, PermutedUpperEntry,
    SUPERNODAL_SOLVE_RHS_BLK, SnodeTask, SupernodalSymbolic, SymbolicCholesky, ereach_row,
    ereach_row_shifted,
};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::lu::ordering::amd_order_raw;
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::{
    Accum, Conj, ConjTrans, Diag, Elementary, Executor, Float, KernelPreference, KernelScalar,
    LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, One, OpSide, Side, SolveError, StackReq,
    VectorViewMut, Zero,
};
use gemmstone_kernels::{
    GemmBackendPolicy, GemmDispatchOptions, HerkTrans, gemm_conj_with_options, herk_with_options,
    panel::{axpy_contiguous, gemv},
    potrf, trsm_validated_with_options,
};
use std::sync::{Arc, OnceLock};

#[inline]
pub(super) fn gather_entry_value<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    entry: &PermutedUpperEntry<I>,
) -> T {
    let raw = vals[entry.src_offset];
    let v0 = if entry.conj { raw.conj() } else { raw };
    if entry.mirror_offset != NONE {
        // Direct unconjugated (`conj == false`) is always sorted ahead of mirror (`conj == true`),
        // so `v0` is `A[perm[row], perm[col]]` and `vals[mirror_offset].conj()` is its Hermitian mirror.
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

#[inline(always)]
fn gather_lower_entry_value<T: KernelScalar>(vals: &[T], entry: &LowerPanelEntry) -> T {
    let raw = vals[entry.src_offset];

    if T::IS_REAL {
        if entry.mirror_offset != NONE {
            let m = vals[entry.mirror_offset];

            if raw == m {
                raw
            } else {
                let half = T::Real::from_f64(0.5);
                raw.scale(half) + m.scale(half)
            }
        } else {
            raw
        }
    } else {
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
}

#[inline(always)]
fn safe_inv_real<R: gemmstone_core::KernelReal>(d: R) -> R {
    let inv = KernelScalar::div_fast(R::ONE, d);

    if !inv.is_finite() || inv == R::ZERO {
        return R::ZERO;
    }

    let min_norm = R::MIN_POSITIVE * R::from_f64(1024.0);

    if d.abs() >= min_norm && inv.abs() >= min_norm {
        inv
    } else {
        R::ZERO
    }
}

#[inline]
fn deterministic_gemm_options(exec: Executor<'_>, allow_intra_par: bool) -> GemmDispatchOptions {
    // Route `Auto` to per-core SIMD (`ForceVector`) by default so small supernodal tiles
    // avoid `smstart`/`smstop` overhead and concurrent subtree lanes stay bit-identical.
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

/// Deterministic shape-gated backend promotion: promotes `Auto` (mapped to `ForceVector`) to
/// `ForceSme2` on dense tiles (`m >= 16, n >= 8, k >= 16, m*n*k >= 8_192`) matching the native
/// `f64` SME2 microkernel's minimum dimensions where SME2 amortizes streaming-mode entry cleanly,
/// preserving `0 ULP` `Seq == Par` parity.
#[inline]
fn deterministic_gemm_options_for_shape(
    exec: Executor<'_>,
    base: GemmDispatchOptions,
    m: usize,
    n: usize,
    k: usize,
) -> GemmDispatchOptions {
    if exec.kernel_preference() == KernelPreference::Auto
        && m >= 16
        && n >= 8
        && k >= 16
        && m.saturating_mul(n).saturating_mul(k) >= 8_192
    {
        GemmDispatchOptions {
            backend: GemmBackendPolicy::ForceSme2,
            ..base
        }
    } else {
        base
    }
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

#[derive(Clone, Debug)]
struct FactorState {
    plan: Arc<()>,
    valid: bool,
}

impl FactorState {
    fn check_plan<I: SparseIndex>(&self, symbolic: &SymbolicCholesky<I>) -> Result<(), SolveError> {
        if !Arc::ptr_eq(&self.plan, &symbolic.plan) {
            return Err(SolveError::SymbolicMismatch);
        }
        Ok(())
    }

    fn check<I: SparseIndex>(&self, symbolic: &SymbolicCholesky<I>) -> Result<(), SolveError> {
        self.check_plan(symbolic)?;
        if !self.valid {
            return Err(SolveError::InvalidFactorization);
        }
        Ok(())
    }
}

/// Lightweight `Arc`-backed metadata enabling lazy on-demand CSC extraction from supernodal
/// panels without penalizing hot `refactor()` + `solve_in_place()` loops.
#[derive(Clone, Debug)]
struct CholCscCache<T: KernelScalar> {
    diag: Vec<T::Real>,
    values: Vec<T>,
}

#[derive(Clone, Debug)]
struct SupernodalCscLazy<I: SparseIndex, V> {
    l_col_ptrs: Arc<[usize]>,
    l_row_indices: LazyLRowIndices<I>,
    sn: Arc<SupernodalSymbolic>,
    cache: OnceLock<V>,
}

/// Branchless IEEE-754 sticky non-finite probe (`v - v` yields `0` for any finite `v` and
/// `NaN` for `±inf` or `NaN`).
#[inline(always)]
#[allow(clippy::eq_op)]
fn sticky_nan<T: KernelScalar>(v: T) -> T {
    v - v
}

/// Direct sparse symmetric/Hermitian positive-definite Cholesky factorization
/// `P A Pᵀ = L Lᴴ` with strictly positive real diagonal `l_diag` and strict lower
/// CSC factor `l_values` matching [`SymbolicCholesky`].
#[derive(Clone, Debug)]
pub struct SparseCholesky<T: KernelScalar, I: SparseIndex = usize> {
    state: FactorState,
    n: usize,
    l_nnz: usize,
    l_diag: Vec<T::Real>,
    l_values: Vec<T>,
    snode_vals: Vec<T>,
    snode_inv_diag: Vec<T::Real>,
    snode_csc: Option<Box<SupernodalCscLazy<I, CholCscCache<T>>>>,
    _marker: std::marker::PhantomData<I>,
}

/// Pre-resolved lower-triangle input scatter entry in Bunch–Kaufman elimination coordinates
/// mapping `mat.values()` directly to `A_bk[row, col]` (`row >= col`).
#[derive(Clone, Copy, Debug)]
pub(super) struct LowerBkEntry {
    pub(super) row: usize,
    pub(super) src_offset: usize,
    pub(super) mirror_offset: usize,
    pub(super) conj: bool,
    pub(super) transpose_conj: bool,
    pub(super) is_diag: bool,
}

#[inline]
fn gather_lower_bk_entry_value<T: KernelScalar>(vals: &[T], entry: &LowerBkEntry) -> T {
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

    if entry.transpose_conj {
        b_upper.conj()
    } else {
        b_upper
    }
}

/// Reusable workspace owned by [`DynamicBkFactor`] for zero-allocation fixed-pattern
/// Bunch–Kaufman left-looking refactorization.
#[derive(Clone, Debug)]
pub(super) struct BkRefactorScratch<T: KernelScalar> {
    acc0: Vec<T>,
    acc1: Vec<T>,
    touched0: Vec<usize>,
    touched1: Vec<usize>,
    touch_mark0: Vec<usize>,
    touch_mark1: Vec<usize>,
    col_head: Vec<usize>,
    col_next: Vec<usize>,
    col_cur: Vec<usize>,
    block_start: Vec<usize>,
    block_mark: Vec<usize>,
    contrib_blocks: Vec<usize>,
    l_at_k0: Vec<T>,
    l_at_k1: Vec<T>,
    col_start_after_k0: Vec<usize>,
    col_start_after_k1: Vec<usize>,
}

impl<T: KernelScalar> BkRefactorScratch<T> {
    fn new(n: usize) -> Self {
        Self {
            acc0: vec![T::ZERO; n],
            acc1: vec![T::ZERO; n],
            touched0: Vec::with_capacity(n),
            touched1: Vec::with_capacity(n),
            touch_mark0: vec![0; n],
            touch_mark1: vec![0; n],
            col_head: vec![NONE; n],
            col_next: vec![NONE; n],
            col_cur: vec![0; n],
            block_start: vec![0; n],
            block_mark: vec![NONE; n],
            contrib_blocks: Vec::with_capacity(n),
            l_at_k0: vec![T::ZERO; n],
            l_at_k1: vec![T::ZERO; n],
            col_start_after_k0: vec![0; n],
            col_start_after_k1: vec![0; n],
        }
    }

    pub(super) fn reset_for_pivot_sizes(&mut self, n: usize, pivot_size: &[u8]) {
        self.acc0.resize(n, T::ZERO);
        self.acc1.resize(n, T::ZERO);
        self.touch_mark0.resize(n, 0);
        self.touch_mark1.resize(n, 0);
        self.col_head.resize(n, NONE);
        self.col_next.resize(n, NONE);
        self.col_cur.resize(n, 0);
        self.block_start.resize(n, 0);
        self.block_mark.resize(n, NONE);
        self.l_at_k0.resize(n, T::ZERO);
        self.l_at_k1.resize(n, T::ZERO);
        self.col_start_after_k0.resize(n, 0);
        self.col_start_after_k1.resize(n, 0);

        let mut k = 0usize;
        while k < n {
            if pivot_size[k] == 2 {
                self.block_start[k] = k;
                self.block_start[k + 1] = k;
                k += 2;
            } else {
                self.block_start[k] = k;
                k += 1;
            }
        }
    }
}

/// Dynamic sparse symmetric/Hermitian Bunch–Kaufman `P A Pᵀ = L D Lᴴ` factor with
/// `1 × 1` and `2 × 2` Hermitian diagonal blocks, used automatically by [`SparseLdlt`]
/// whenever a zero or numerically unstable `1 × 1` pivot is encountered.
#[derive(Clone, Debug)]
pub(super) struct DynamicBkFactor<T: KernelScalar> {
    pub(super) perm: Vec<usize>,
    pub(super) l_col_ptrs: Vec<usize>,
    pub(super) l_row_indices: Vec<usize>,
    pub(super) l_values: Vec<T>,
    pub(super) d: Vec<T::Real>,
    pub(super) d_off: Vec<T>,
    pub(super) pivot_size: Vec<u8>,
    pub(super) num_2x2: usize,
    pub(super) a_lower_ptrs: Vec<usize>,
    pub(super) a_lower_entries: Vec<LowerBkEntry>,
    pub(super) scratch: BkRefactorScratch<T>,
}

impl<T: KernelScalar> DynamicBkFactor<T> {
    fn empty(n: usize) -> Self {
        Self {
            perm: Vec::with_capacity(n),
            l_col_ptrs: Vec::with_capacity(n + 1),
            l_row_indices: Vec::new(),
            l_values: Vec::new(),
            d: vec![T::Real::ZERO; n],
            d_off: vec![T::ZERO; n],
            pivot_size: vec![1u8; n],
            num_2x2: 0,
            a_lower_ptrs: Vec::with_capacity(n + 1),
            a_lower_entries: Vec::new(),
            scratch: BkRefactorScratch::new(n),
        }
    }
}

/// Direct sparse symmetric/Hermitian `P A Pᵀ = L D Lᴴ` factorization with unit
/// lower-triangular `L` and block-diagonal `D` (`1 × 1` real and `2 × 2` Hermitian blocks).
///
/// ## Static Fast Path vs. Dynamic `2 × 2` Bunch–Kaufman Pivoting
/// - On SPD/HPD, quasi-definite, and saddle-point systems whose static elimination produces
///   well-conditioned `1 × 1` pivots, `SparseLdlt` runs on the static [`SymbolicCholesky`]
///   CSC structure with **zero heap allocations** in `refactor` and `solve_in_place`.
/// - When a zero or numerically unstable `1 × 1` pivot is encountered (such as general
///   indefinite systems, `[[0, 1], [1, 0]]`, or KKT saddle-point systems with singular/zero
///   primal blocks), `SparseLdlt` automatically falls back to sparse threshold Bunch–Kaufman
///   pivoting with `1 × 1` and `2 × 2` Hermitian diagonal blocks, exact inertia reporting,
///   and zero-allocation `solve_in_place`.
#[derive(Clone, Debug)]
pub struct SparseLdlt<T: KernelScalar, I: SparseIndex = usize> {
    state: FactorState,
    n: usize,
    l_nnz: usize,
    d: Vec<T::Real>,
    l_values: Vec<T>,
    snode_vals: Vec<T>,
    snode_csc: Option<Box<SupernodalCscLazy<I, Vec<T>>>>,
    bk: Option<DynamicBkFactor<T>>,
    _marker: std::marker::PhantomData<I>,
}

impl<T: KernelScalar, I: SparseIndex> SparseCholesky<T, I> {
    /// Stage 2: Factorize `mat` into an owned [`SparseCholesky<T, I>`], returning
    /// [`SolveError::not_positive_definite`] if `mat` is not symmetric/Hermitian positive definite.
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let snode_csc = symbolic.supernodal_arc().map(|sn| {
            Box::new(SupernodalCscLazy {
                l_col_ptrs: Arc::clone(&symbolic.l_col_ptrs),
                l_row_indices: symbolic.l_row_indices.clone(),
                sn: Arc::clone(sn),
                cache: OnceLock::new(),
            })
        });
        let is_supernodal = snode_csc.is_some();

        let mut chol = Self {
            state: FactorState {
                plan: Arc::clone(&symbolic.plan),
                valid: true,
            },
            n: symbolic.nrows(),
            l_nnz: symbolic.l_nnz(),
            l_diag: if is_supernodal {
                Vec::new()
            } else {
                vec![T::Real::ZERO; symbolic.nrows()]
            },
            l_values: if is_supernodal {
                Vec::new()
            } else {
                vec![T::ZERO; symbolic.l_nnz()]
            },
            snode_vals: vec![T::ZERO; symbolic.supernode_panel_len()],
            snode_inv_diag: if is_supernodal {
                vec![T::Real::ZERO; symbolic.nrows()]
            } else {
                Vec::new()
            },
            snode_csc,
            _marker: std::marker::PhantomData,
        };
        chol.refactor(mat, symbolic, exec, stack)?;
        Ok(chol)
    }

    /// Stage 3: Recompute numeric `L * L^H` factors in place for a matrix sharing `symbolic`'s
    /// sparsity pattern with **zero heap allocations**.
    pub fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.state.check_plan(symbolic)?;
        validate_input(mat, symbolic)?;
        let n = self.n;
        if n == 0 {
            return Ok(());
        }

        let vals = mat.values();
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let imag_scale = T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
        let eps_imag_scale = T::Real::EPSILON * imag_scale;

        if let Some(sn) = symbolic.supernodal_data() {
            let scale_len = if T::IS_REAL { 0 } else { n };
            let (mut local_a_scale, stack) =
                stack.make_aligned_with::<T::Real>(scale_len, LANE_ALIGN, |_| T::Real::ZERO);
            compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

            self.state.valid = false;
            if let Some(lazy) = self.snode_csc.as_mut() {
                lazy.cache.take();
            }
            debug_assert_eq!(self.snode_vals.len(), sn.total_panel_len());
            debug_assert_eq!(self.snode_inv_diag.len(), n);

            let ctx = SnodeFactorCtx {
                vals,
                symbolic,
                sn,
                local_a_scale: &local_a_scale,
                eps_imag_scale,
                max_diag_abs: T::Real::ZERO,
                tiny_pivot_tol: T::Real::ZERO,
            };

            if exec.lanes() > 1 && sn.snode_plan.has_parallelism() {
                factor_snode_chol_node(
                    0,
                    0,
                    0,
                    &ctx,
                    &mut self.snode_vals,
                    &mut self.snode_inv_diag,
                    exec,
                    stack,
                )?;
            } else {
                factor_snode_chol_range(
                    0,
                    sn.num_supernodes(),
                    0,
                    &ctx,
                    &mut self.snode_vals,
                    &mut self.snode_inv_diag,
                    exec,
                    true,
                    stack,
                )?;
            }

            self.state.valid = true;
            return Ok(());
        }

        let (mut y, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut local_a_scale, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

        self.state.valid = false;

        if exec.lanes() > 1 && symbolic.etree_plan().has_parallelism() {
            factor_chol_node(
                0,
                0,
                vals,
                symbolic,
                &local_a_scale,
                eps_imag_scale,
                &mut self.l_diag,
                &mut self.l_values,
                &mut y,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
                &mut col_cursor,
                exec,
            )?;
        } else {
            factor_chol_range(
                0,
                n,
                0,
                vals,
                symbolic,
                &local_a_scale,
                eps_imag_scale,
                &mut self.l_diag,
                &mut self.l_values,
                &mut y,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
                &mut col_cursor,
                exec,
            )?;
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.state.valid = true;
        Ok(())
    }

    /// False after a failed destructive update until a successful refactor.
    /// While invalid, factor slices are empty and solves return InvalidFactorization.
    pub fn is_valid(&self) -> bool {
        self.state.valid
    }

    /// Number of strict lower-triangular nonzeros stored in `L` (`0` when invalid).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        if self.is_valid() { self.l_nnz } else { 0 }
    }

    fn ensure_snode_csc(&self) -> Option<&CholCscCache<T>> {
        let lazy = self.snode_csc.as_deref()?;
        Some(lazy.cache.get_or_init(|| {
            let mut diag = vec![T::Real::ZERO; self.n];
            let mut values = vec![T::ZERO; self.l_nnz];
            extract_csc_from_supernodes_raw(
                &lazy.l_col_ptrs,
                lazy.l_row_indices.get(),
                &lazy.sn,
                &self.snode_vals,
                Some(&mut diag),
                &mut values,
            );
            CholCscCache { diag, values }
        }))
    }

    /// Positive real diagonal entries of the Cholesky factor `L`.
    #[inline]
    pub fn l_diag(&self) -> &[T::Real] {
        if !self.is_valid() {
            return &[];
        }
        if let Some(csc) = self.ensure_snode_csc() {
            &csc.diag
        } else {
            &self.l_diag
        }
    }

    /// Strict lower-triangular CSC nonzero values of `L`.
    #[inline]
    pub fn l_values(&self) -> &[T] {
        if !self.is_valid() {
            return &[];
        }
        if let Some(csc) = self.ensure_snode_csc() {
            &csc.values
        } else {
            &self.l_values
        }
    }

    /// Stage 4: Solve `A * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    pub fn solve_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.n;
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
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

        if let Some(sn) = symbolic.supernodal_data() {
            return solve_supernodal_in_place(
                symbolic,
                sn,
                &self.snode_vals,
                Some(&self.snode_inv_diag),
                None,
                rhs,
                exec,
                stack,
            );
        }

        // Parallelize multi-RHS column batches across lanes when scratch permits.
        if nrhs >= 2
            && exec.lanes() > 1
            && stack.can_hold(StackReq::new_aligned::<T>(n.saturating_mul(2), LANE_ALIGN))
        {
            let mid = nrhs / 2;
            if let Ok((left_rhs, right_rhs)) = rhs.reborrow().split_at_columns(mid) {
                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| self.solve_in_place(symbolic, left_rhs, el, sl),
                    |er, sr| self.solve_in_place(symbolic, right_rhs, er, sr),
                );
                res_l?;
                res_r?;
                return Ok(());
            }
        }

        let perm = symbolic.perm();
        let l_ptrs = symbolic.l_col_ptrs();
        let l_rows = symbolic.l_row_indices();

        let blk = nrhs.min(16);
        if blk > 1 && stack.can_hold(StackReq::new_aligned::<T>(n * blk, LANE_ALIGN)) {
            let (mut work, _) = stack.make_aligned_with::<T>(n * blk, LANE_ALIGN, |_| T::ZERO);
            for col0 in (0..nrhs).step_by(blk) {
                exec.check_cancelled()?;
                let bcols = blk.min(nrhs - col0);
                for (k, &orig) in perm.iter().enumerate() {
                    let dst = &mut work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        dst[c] = rhs[(orig, col0 + c)];
                    }
                }
                // Forward solve: L * Z = P * B
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let dj_t = T::from_real(self.l_diag[j]);
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for v in row_j.iter_mut() {
                        *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                    }
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[off..off + bcols];
                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij, zj, *dst);
                        }
                    }
                }
                // Backward solve: L^H * U = Z
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let dj_t = T::from_real(self.l_diag[j]);
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij_conj = -self.l_values[pos].conj();
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &tail[off..off + bcols];
                        for (dst, &ui) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij_conj, ui, *dst);
                        }
                    }
                    for v in row_j.iter_mut() {
                        *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                    }
                }
                for (k, &orig) in perm.iter().enumerate() {
                    let src = &work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        rhs[(orig, col0 + c)] = src[c];
                    }
                }
            }
            return Ok(());
        }

        let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        for col in 0..nrhs {
            exec.check_cancelled()?;
            for (k, &orig) in perm.iter().enumerate() {
                work[k] = rhs[(orig, col)];
            }
            for j in 0..n {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let zj = gemmstone_core::checked_div_field(work[j], T::from_real(self.l_diag[j]))?;
                work[j] = zj;
                if zj != T::ZERO {
                    let neg_zj = -zj;
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        work[i] = gemmstone_core::Arithmetic::mul_add(
                            self.l_values[pos],
                            neg_zj,
                            work[i],
                        );
                    }
                }
            }
            for j in (0..n).rev() {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let mut sum = work[j];
                for pos in l_ptrs[j]..l_ptrs[j + 1] {
                    let i = l_rows[pos].to_usize();
                    sum = gemmstone_core::Arithmetic::mul_add(
                        -self.l_values[pos].conj(),
                        work[i],
                        sum,
                    );
                }
                let uj = gemmstone_core::checked_div_field(sum, T::from_real(self.l_diag[j]))?;
                work[j] = uj;
            }
            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[k];
            }
        }
        Ok(())
    }

    /// Single-vector solve `A * x = b` in place with **zero heap allocations**.
    #[inline]
    pub fn solve_vec_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_in_place(symbolic, rhs.into_matrix(), exec, stack)
    }

    /// Solve `op(A) * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    ///
    /// Because `A = Aᴴ` is Hermitian, `ConjTrans::NoTrans` and `ConjTrans::ConjTrans`
    /// solve `A X = B` directly, while `ConjTrans::Trans` solves
    /// `Aᵀ X = conj(A) X = B ⇔ A conj(X) = conj(B)` via in-place conjugation.
    pub fn solve_with_trans_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                self.solve_in_place(symbolic, rhs, exec, stack)
            }
            ConjTrans::Trans => {
                if T::IS_REAL {
                    return self.solve_in_place(symbolic, rhs, exec, stack);
                }

                let n = self.n;
                exec.check_cancelled()?;
                self.state.check(symbolic)?;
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
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                let res = self.solve_in_place(symbolic, rhs.reborrow(), exec, stack);
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                res
            }
        }
    }

    /// Estimate the 1-norm reciprocal condition number `rcond₁(A) ∈ [0, 1]`
    /// using Higham's Algorithm 4.1 (`<= 5` solves, **zero heap allocations**).
    pub fn estimate_rcond_1(
        &self,
        symbolic: &SymbolicCholesky<I>,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<T::Real, SolveError> {
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
        gemmstone_core::rcond::estimate_rcond_1_with(
            self.n,
            a_norm_1,
            stack,
            |_trans, v, sub_stack| self.solve_vec_in_place(symbolic, v, exec, sub_stack),
        )
    }
}

impl<T: KernelScalar, I: SparseIndex> SparseLdlt<T, I> {
    /// Stage 2: Factorize `mat` into an owned [`SparseLdlt<T, I>`] (`P A Pᵀ = L D Lᴴ`),
    /// supporting both SPD/HPD and indefinite symmetric/Hermitian quasi-definite systems.
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let snode_csc = symbolic.supernodal_arc().map(|sn| {
            Box::new(SupernodalCscLazy {
                l_col_ptrs: Arc::clone(&symbolic.l_col_ptrs),
                l_row_indices: symbolic.l_row_indices.clone(),
                sn: Arc::clone(sn),
                cache: OnceLock::new(),
            })
        });
        let is_supernodal = snode_csc.is_some();

        let mut ldlt = Self {
            state: FactorState {
                plan: Arc::clone(&symbolic.plan),
                valid: true,
            },
            n: symbolic.nrows(),
            l_nnz: symbolic.l_nnz(),
            d: vec![T::Real::ZERO; symbolic.nrows()],
            l_values: if is_supernodal {
                Vec::new()
            } else {
                vec![T::ZERO; symbolic.l_nnz()]
            },
            snode_vals: vec![T::ZERO; symbolic.supernode_panel_len()],
            snode_csc,
            bk: None,
            _marker: std::marker::PhantomData,
        };
        ldlt.refactor(mat, symbolic, exec, stack)?;
        Ok(ldlt)
    }

    /// Stage 3: Recompute numeric `L * D * L^H` factors in place for a matrix sharing
    /// `symbolic`'s sparsity pattern with **zero heap allocations**.
    pub fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.state.check_plan(symbolic)?;
        validate_input(mat, symbolic)?;
        let n = self.n;
        if n == 0 {
            return Ok(());
        }

        let vals = mat.values();
        let mut max_diag_abs = T::Real::ZERO;
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let a = v.abs();
            if a > max_diag_abs {
                max_diag_abs = a;
            }
        }
        if max_diag_abs == T::Real::ZERO {
            return Err(SolveError::singular(symbolic.perm()[0]));
        }

        let imag_scale = T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
        let eps_imag_scale = T::Real::EPSILON * imag_scale;
        let tiny_pivot_tol = T::Real::EPSILON * T::Real::from_f64(1e4);

        // When a previous factorization already established a Bunch–Kaufman pivot pattern,
        // attempt fast zero-allocation left-looking refactorization on that exact pattern first,
        // falling back to dynamic BK re-pivoting (reusing buffers) only if a pivot becomes unstable.
        if let Some(bk) = self.bk.as_mut() {
            self.state.valid = false;
            if refactor_bk_fixed_pattern(vals, bk, eps_imag_scale, exec)? {
                self.state.valid = true;
                return Ok(());
            }

            factor_sparse_bunch_kaufman_into(vals, symbolic, eps_imag_scale, exec, bk)?;
            self.state.valid = true;
            return Ok(());
        }

        // On first factorization (`self.bk` is `None`), scan permuted diagonals in O(n) with zero
        // heap allocations: if any column `k` of `P A Pᵀ` has a structurally absent or near-zero
        // diagonal (`|Re(b_kk)| <= tiny_pivot_tol * max_diag_abs`) while carrying off-diagonal
        // couplings (the exact signature of saddle-point KKT `[[H, Jᴴ], [J, 0]]` or zero-diagonal
        // indefinite systems), bypass the static supernodal/simplicial pass and route directly to
        // sparse Bunch–Kaufman (which also validates diagonal Hermiticity and exact singularity).
        let zero_diag_tol = tiny_pivot_tol * max_diag_abs;
        let mut has_zero_diag_kkt = false;

        for k in 0..n {
            if k.is_multiple_of(256) {
                exec.check_cancelled()?;
            }

            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let (diag_val, upper_offdiag_count) = match b_slice.last() {
                Some(entry) if entry.row.to_usize() == k => {
                    (gather_entry_value(vals, entry), b_slice.len() - 1)
                }
                _ => (T::ZERO, b_slice.len()),
            };

            let has_lower_coupling = symbolic.l_col_ptrs[k + 1] > symbolic.l_col_ptrs[k];
            let has_offdiag_coupling = upper_offdiag_count > 0 || has_lower_coupling;

            if has_offdiag_coupling && diag_val.real().abs() <= zero_diag_tol {
                has_zero_diag_kkt = true;
                break;
            }
        }

        if has_zero_diag_kkt {
            self.state.valid = false;
            self.bk = None;

            let bk = factor_sparse_bunch_kaufman(vals, symbolic, eps_imag_scale, exec)?;
            self.bk = Some(bk);
            self.state.valid = true;

            return Ok(());
        }

        if let Some(sn) = symbolic.supernodal_data() {
            let scale_len = if T::IS_REAL { 0 } else { n };
            let (mut local_a_scale, stack) =
                stack.make_aligned_with::<T::Real>(scale_len, LANE_ALIGN, |_| T::Real::ZERO);
            compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

            self.state.valid = false;
            if let Some(lazy) = self.snode_csc.as_mut() {
                lazy.cache.take();
            }
            self.bk = None;
            debug_assert_eq!(self.snode_vals.len(), sn.total_panel_len());

            let ctx = SnodeFactorCtx {
                vals,
                symbolic,
                sn,
                local_a_scale: &local_a_scale,
                eps_imag_scale,
                max_diag_abs,
                tiny_pivot_tol,
            };

            let static_ok = if exec.lanes() > 1 && sn.snode_plan.has_parallelism() {
                factor_snode_ldlt_node(
                    0,
                    0,
                    0,
                    &ctx,
                    &mut self.d,
                    &mut self.snode_vals,
                    exec,
                    stack,
                )?
            } else {
                factor_snode_ldlt_range(
                    0,
                    sn.num_supernodes(),
                    0,
                    &ctx,
                    &mut self.d,
                    &mut self.snode_vals,
                    exec,
                    true,
                    stack,
                )?
            };

            if !static_ok {
                let bk = factor_sparse_bunch_kaufman(vals, symbolic, eps_imag_scale, exec)?;
                self.bk = Some(bk);
                self.state.valid = true;
                return Ok(());
            }

            self.state.valid = true;
            return Ok(());
        }

        let (mut y, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut local_a_scale, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

        self.state.valid = false;
        self.bk = None;
        let mut needs_bk = false;

        'static_path: for k in 0..n {
            if k % 128 == 0 {
                exec.check_cancelled()?;
            }
            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let mut b_kk = T::ZERO;
            for entry in b_slice {
                let row = entry.row.to_usize();
                let v = gather_entry_value(vals, entry);
                if row == k {
                    b_kk = v;
                } else {
                    y[row] = v;
                }
            }

            let top = ereach_row(
                k,
                b_slice,
                symbolic.etree_raw(),
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            let l_rows = symbolic.l_row_indices();
            let mut d_k = b_kk.real();
            let mut schur_scale = T::Real::ZERO;
            for &j in &s_stack[top..n] {
                // Solve unit-lower L[0..k, 0..k] * w = B[0..k, k] where w_j = D_j * conj(L_{k, j}).
                let wj = y[j];
                y[j] = T::ZERO;

                let neg_wj = -wj;
                let col_end = col_cursor[j];
                for pos in symbolic.l_col_ptrs[j]..col_end {
                    let i = l_rows[pos].to_usize();
                    y[i] = gemmstone_core::Arithmetic::mul_add(self.l_values[pos], neg_wj, y[i]);
                }

                let dj = self.d[j];
                let l_kj = KernelScalar::div_fast(wj.conj(), T::from_real(dj));
                if !l_kj.is_finite() {
                    needs_bk = true;
                    break 'static_path;
                }
                self.l_values[col_end] = l_kj;
                col_cursor[j] = col_end + 1;

                // D_k -= L_{k, j} * D_j * conj(L_{k, j}) = Re(L_{k, j} * w_j).
                let upd_re = KernelScalar::mul_fast(l_kj, wj).real();
                let upd_abs = upd_re.abs();
                if upd_abs > schur_scale {
                    schur_scale = upd_abs;
                }
                d_k -= upd_re;
                if !d_k.is_finite() {
                    needs_bk = true;
                    break 'static_path;
                }
            }

            if b_kk.imag() != T::Real::ZERO {
                let local_scale = local_a_scale[k]
                    .max(schur_scale)
                    .max(d_k.abs())
                    .max(b_kk.real().abs());
                let imag_tol = eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }

            let has_lower_coupling = symbolic.l_col_ptrs[k + 1] > symbolic.l_col_ptrs[k];
            let unstable_1x1 = d_k == T::Real::ZERO
                || (has_lower_coupling
                    && d_k.abs() <= tiny_pivot_tol * schur_scale.max(max_diag_abs));
            if unstable_1x1 {
                needs_bk = true;
                break 'static_path;
            }
            self.d[k] = d_k;
        }

        if needs_bk {
            let bk = factor_sparse_bunch_kaufman(vals, symbolic, eps_imag_scale, exec)?;
            self.bk = Some(bk);
            self.state.valid = true;
            return Ok(());
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.state.valid = true;
        Ok(())
    }

    /// False after a failed destructive update until a successful refactor.
    /// While invalid, factor slices are empty and solves return InvalidFactorization.
    pub fn is_valid(&self) -> bool {
        self.state.valid
    }

    /// Number of strict lower-triangular nonzeros stored in `L` (`0` when invalid).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        if !self.is_valid() {
            return 0;
        }
        match &self.bk {
            Some(bk) => bk.l_values.len(),
            None => self.l_nnz,
        }
    }

    /// Whether the active factorization used the static supernodal path without dynamic BK fallback.
    #[inline]
    pub fn uses_supernodal(&self, symbolic: &SymbolicCholesky<I>) -> bool {
        self.is_valid() && self.bk.is_none() && symbolic.uses_supernodal()
    }

    /// Returns `true` if the current factorization used `2 × 2` Bunch–Kaufman pivots.
    #[inline]
    pub fn has_2x2_pivots(&self) -> bool {
        self.is_valid() && self.bk.as_ref().is_some_and(|bk| bk.num_2x2 > 0)
    }

    /// Number of `2 × 2` Hermitian diagonal pivot blocks in the current factorization.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        if !self.is_valid() {
            return 0;
        }
        self.bk.as_ref().map_or(0, |bk| bk.num_2x2)
    }

    /// Real diagonal pivots `D` of `P A Pᵀ = L D Lᴴ`.
    #[inline]
    pub fn d(&self) -> &[T::Real] {
        if !self.is_valid() {
            return &[];
        }
        match &self.bk {
            Some(bk) => &bk.d,
            None => &self.d,
        }
    }

    /// Strict lower-triangular CSC nonzero values of unit-diagonal `L`.
    #[inline]
    pub fn l_values(&self) -> &[T] {
        if !self.is_valid() {
            return &[];
        }
        if let Some(bk) = &self.bk {
            return &bk.l_values;
        }
        if let Some(lazy) = self.snode_csc.as_deref() {
            lazy.cache.get_or_init(|| {
                let mut l_values = vec![T::ZERO; self.l_nnz];
                extract_csc_from_supernodes_raw(
                    &lazy.l_col_ptrs,
                    lazy.l_row_indices.get(),
                    &lazy.sn,
                    &self.snode_vals,
                    None,
                    &mut l_values,
                );
                l_values
            })
        } else {
            &self.l_values
        }
    }

    /// Matrix inertia `(num_positive, num_negative, num_zero)` from Sylvester's law of inertia,
    /// accounting for both `1 × 1` and `2 × 2` Hermitian diagonal blocks.
    /// Counts are all zero when no valid pivots are available.
    pub fn inertia(&self) -> (usize, usize, usize) {
        if !self.is_valid() {
            return (0, 0, 0);
        }

        let mut pos = 0usize;
        let mut neg = 0usize;
        let mut zero = 0usize;

        if let Some(bk) = &self.bk {
            let mut k = 0usize;
            while k < self.n {
                if bk.pivot_size[k] == 2 {
                    let d0 = bk.d[k];
                    let d1 = bk.d[k + 1];
                    let e = bk.d_off[k];
                    let scale = d0.abs().max(d1.abs()).max(e.abs());
                    if scale == T::Real::ZERO {
                        zero += 2;
                    } else {
                        let inv = KernelScalar::div_fast(T::Real::ONE, scale);
                        let a = d0 * inv;
                        let b = d1 * inv;
                        let es = e.scale(inv);
                        let det = a * b - es.abs_sq();
                        let tr = a + b;
                        if det < T::Real::ZERO {
                            pos += 1;
                            neg += 1;
                        } else if det > T::Real::ZERO {
                            if tr > T::Real::ZERO {
                                pos += 2;
                            } else {
                                neg += 2;
                            }
                        } else {
                            zero += 1;
                            if tr > T::Real::ZERO {
                                pos += 1;
                            } else if tr < T::Real::ZERO {
                                neg += 1;
                            } else {
                                zero += 1;
                            }
                        }
                    }
                    k += 2;
                } else {
                    let di = bk.d[k];
                    if di > T::Real::ZERO {
                        pos += 1;
                    } else if di < T::Real::ZERO {
                        neg += 1;
                    } else {
                        zero += 1;
                    }
                    k += 1;
                }
            }
            return (pos, neg, zero);
        }

        for &di in &self.d {
            if di > T::Real::ZERO {
                pos += 1;
            } else if di < T::Real::ZERO {
                neg += 1;
            } else {
                zero += 1;
            }
        }
        (pos, neg, zero)
    }

    /// Return `true` if all eigenvalues of `D` are strictly positive.
    #[inline]
    pub fn is_positive_definite(&self) -> bool {
        self.is_valid() && self.inertia() == (self.n, 0, 0)
    }

    /// Stage 4: Solve `A * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    pub fn solve_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.n;
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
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

        if let Some(bk) = &self.bk {
            return solve_bk_in_place(bk, n, rhs, exec, stack);
        }

        if let Some(sn) = symbolic.supernodal_data() {
            return solve_supernodal_in_place(
                symbolic,
                sn,
                &self.snode_vals,
                None,
                Some(&self.d),
                rhs,
                exec,
                stack,
            );
        }

        // Parallelize multi-RHS column batches across lanes when scratch permits.
        if nrhs >= 2
            && exec.lanes() > 1
            && stack.can_hold(StackReq::new_aligned::<T>(n.saturating_mul(2), LANE_ALIGN))
        {
            let mid = nrhs / 2;
            if let Ok((left_rhs, right_rhs)) = rhs.reborrow().split_at_columns(mid) {
                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| self.solve_in_place(symbolic, left_rhs, el, sl),
                    |er, sr| self.solve_in_place(symbolic, right_rhs, er, sr),
                );
                res_l?;
                res_r?;
                return Ok(());
            }
        }

        let perm = symbolic.perm();
        let l_ptrs = symbolic.l_col_ptrs();
        let l_rows = symbolic.l_row_indices();

        let blk = nrhs.min(16);
        if blk > 1 && stack.can_hold(StackReq::new_aligned::<T>(n * blk, LANE_ALIGN)) {
            let (mut work, _) = stack.make_aligned_with::<T>(n * blk, LANE_ALIGN, |_| T::ZERO);
            for col0 in (0..nrhs).step_by(blk) {
                exec.check_cancelled()?;
                let bcols = blk.min(nrhs - col0);
                for (k, &orig) in perm.iter().enumerate() {
                    let dst = &mut work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        dst[c] = rhs[(orig, col0 + c)];
                    }
                }
                // 1. Unit-lower forward solve: L * Z = P * B
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &head[j * bcols..(j + 1) * bcols];
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[off..off + bcols];
                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij, zj, *dst);
                        }
                    }
                }
                // 2. Diagonal solve: D * Y = Z
                for j in 0..n {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let dj_t = T::from_real(self.d[j]);
                    for v in &mut work[j * bcols..(j + 1) * bcols] {
                        *v = gemmstone_core::checked_div_field(*v, dj_t)?;
                    }
                }
                // 3. Unit-upper backward solve: L^H * U = Y
                for j in (0..n).rev() {
                    if j % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij_conj = -self.l_values[pos].conj();
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &tail[off..off + bcols];
                        for (dst, &ui) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = gemmstone_core::Arithmetic::mul_add(neg_lij_conj, ui, *dst);
                            if !dst.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }
                for (k, &orig) in perm.iter().enumerate() {
                    let src = &work[k * bcols..(k + 1) * bcols];
                    for c in 0..bcols {
                        rhs[(orig, col0 + c)] = src[c];
                    }
                }
            }
            return Ok(());
        }

        let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        for col in 0..nrhs {
            exec.check_cancelled()?;
            for (k, &orig) in perm.iter().enumerate() {
                work[k] = rhs[(orig, col)];
            }
            for j in 0..n {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let zj = work[j];
                if zj != T::ZERO {
                    let neg_zj = -zj;
                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        work[i] = gemmstone_core::Arithmetic::mul_add(
                            self.l_values[pos],
                            neg_zj,
                            work[i],
                        );
                    }
                }
            }
            for j in 0..n {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let yj = gemmstone_core::checked_div_field(work[j], T::from_real(self.d[j]))?;
                work[j] = yj;
            }
            for j in (0..n).rev() {
                if j % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let mut sum = work[j];
                for pos in l_ptrs[j]..l_ptrs[j + 1] {
                    let i = l_rows[pos].to_usize();
                    sum = gemmstone_core::Arithmetic::mul_add(
                        -self.l_values[pos].conj(),
                        work[i],
                        sum,
                    );
                }
                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                work[j] = sum;
            }
            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[k];
            }
        }
        Ok(())
    }

    /// Single-vector solve `A * x = b` in place with **zero heap allocations**.
    #[inline]
    pub fn solve_vec_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_in_place(symbolic, rhs.into_matrix(), exec, stack)
    }

    /// Solve `op(A) * X = B` in place across single or multiple right-hand side columns
    /// with **zero heap allocations**.
    ///
    /// Because `A = Aᴴ` is Hermitian, `ConjTrans::NoTrans` and `ConjTrans::ConjTrans`
    /// solve `A X = B` directly, while `ConjTrans::Trans` solves
    /// `Aᵀ X = conj(A) X = B ⇔ A conj(X) = conj(B)` via in-place conjugation.
    pub fn solve_with_trans_in_place(
        &self,
        symbolic: &SymbolicCholesky<I>,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                self.solve_in_place(symbolic, rhs, exec, stack)
            }
            ConjTrans::Trans => {
                if T::IS_REAL {
                    return self.solve_in_place(symbolic, rhs, exec, stack);
                }

                let n = self.n;
                exec.check_cancelled()?;
                self.state.check(symbolic)?;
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
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                let res = self.solve_in_place(symbolic, rhs.reborrow(), exec, stack);
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }
                res
            }
        }
    }

    /// Estimate the 1-norm reciprocal condition number `rcond₁(A) ∈ [0, 1]`
    /// using Higham's Algorithm 4.1 (`<= 5` solves, **zero heap allocations**).
    pub fn estimate_rcond_1(
        &self,
        symbolic: &SymbolicCholesky<I>,
        a_norm_1: T::Real,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<T::Real, SolveError> {
        exec.check_cancelled()?;
        self.state.check(symbolic)?;
        gemmstone_core::rcond::estimate_rcond_1_with(
            self.n,
            a_norm_1,
            stack,
            |_trans, v, sub_stack| self.solve_vec_in_place(symbolic, v, exec, sub_stack),
        )
    }
}

/// Solve a `2 × 2` Hermitian block `[[d0, conj(e)], [e, d1]] [y0, y1]^T = [z0, z1]^T`
/// with scaling to avoid intermediate overflow.
#[inline]
fn solve_2x2_hermitian_block<T: KernelScalar>(
    d0: T::Real,
    d1: T::Real,
    e: T,
    z0: T,
    z1: T,
) -> Result<(T, T), SolveError> {
    let scale = d0.abs().max(d1.abs()).max(e.abs());
    if scale == T::Real::ZERO {
        return Err(SolveError::singular(0));
    }

    let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
    let a = d0 * inv_s;
    let b = d1 * inv_s;
    let es = e.scale(inv_s);
    let det = a * b - es.abs_sq();
    if det == T::Real::ZERO || !det.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let num0 = Arithmetic::mul_add(-es.conj(), z1, z0.scale(b));
    let num1 = Arithmetic::mul_add(-es, z0, z1.scale(a));
    let det_t = T::from_real(det);
    let scale_t = T::from_real(scale);

    let y0 = gemmstone_core::checked_div_field(
        gemmstone_core::checked_div_field(num0, det_t)?,
        scale_t,
    )?;
    let y1 = gemmstone_core::checked_div_field(
        gemmstone_core::checked_div_field(num1, det_t)?,
        scale_t,
    )?;

    Ok((y0, y1))
}

fn solve_bk_in_place<T: KernelScalar>(
    bk: &DynamicBkFactor<T>,
    n: usize,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let nrhs = rhs.ncols();
    let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    for col in 0..nrhs {
        exec.check_cancelled()?;
        for (k, &orig) in bk.perm.iter().enumerate() {
            work[k] = rhs[(orig, col)];
        }

        // 1. Forward solve: unit-lower L * Z = P * b.
        for j in 0..n {
            if j % 128 == 0 {
                exec.check_cancelled()?;
            }
            let zj = work[j];
            if zj != T::ZERO {
                let neg_zj = -zj;
                for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                    let i = bk.l_row_indices[pos];
                    work[i] = Arithmetic::mul_add(bk.l_values[pos], neg_zj, work[i]);
                }
            }
        }

        // 2. Block-diagonal solve: D * Y = Z (1x1 and 2x2 Hermitian blocks).
        let mut j = 0usize;
        while j < n {
            if j.is_multiple_of(128) {
                exec.check_cancelled()?;
            }
            if bk.pivot_size[j] == 2 {
                let (y0, y1) = solve_2x2_hermitian_block(
                    bk.d[j],
                    bk.d[j + 1],
                    bk.d_off[j],
                    work[j],
                    work[j + 1],
                )?;
                work[j] = y0;
                work[j + 1] = y1;
                j += 2;
            } else {
                work[j] = gemmstone_core::checked_div_field(work[j], T::from_real(bk.d[j]))?;
                j += 1;
            }
        }

        // 3. Backward solve: unit-upper L^H * U = Y.
        for j in (0..n).rev() {
            if j % 128 == 0 {
                exec.check_cancelled()?;
            }
            let mut sum = work[j];
            for pos in bk.l_col_ptrs[j]..bk.l_col_ptrs[j + 1] {
                let i = bk.l_row_indices[pos];
                sum = Arithmetic::mul_add(-bk.l_values[pos].conj(), work[i], sum);
            }
            if !sum.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            work[j] = sum;
        }

        for (k, &orig) in bk.perm.iter().enumerate() {
            rhs[(orig, col)] = work[k];
        }
    }

    Ok(())
}

/// Compact an active symmetric adjacency list in place, removing eliminated vertices while
/// preserving structural fill positions so fixed-pattern `refactor` stays structurally closed
/// even across exact numerical cancellations.
#[inline]
fn compact_adj_active<T: KernelScalar>(adj_u: &mut Vec<(usize, T)>, eliminated: &[bool]) {
    let mut write = 0usize;
    for read in 0..adj_u.len() {
        let entry = adj_u[read];
        if !eliminated[entry.0] {
            adj_u[write] = entry;
            write += 1;
        }
    }
    adj_u.truncate(write);
}

/// Exact Duff–Reid (1983) / HSL MA27 `2 × 2` Hermitian threshold stability test guaranteeing
/// `|L_{i, k}| <= 1 / u_thresh` and `|L_{i, k+1}| <= 1 / u_thresh` without determinant
/// cancellation or intermediate overflow.
#[inline]
pub(super) fn is_stable_2x2_duff_reid<R: Float>(
    d_u: R,
    d_r: R,
    e_abs: R,
    omega_u_ext: R,
    omega_r_ext: R,
    u_thresh: R,
    det_cancel_guard: R,
) -> bool {
    let scale = d_u.abs().max(d_r.abs()).max(e_abs);
    if scale == R::ZERO || !scale.is_finite() {
        return false;
    }

    let inv_s = R::ONE / scale;
    if !inv_s.is_finite() {
        return false;
    }

    let a_s = d_u * inv_s;
    let b_s = d_r * inv_s;
    let e_s = e_abs * inv_s;
    let ab_mag = a_s.abs() * b_s.abs();
    let e2 = e_s * e_s;
    let det_s = (a_s * b_s - e2).abs();
    if !det_s.is_finite() || det_s <= det_cancel_guard * ab_mag.max(e2) {
        return false;
    }

    let rhs = det_s * scale;
    let row0 = b_s.abs() * omega_u_ext + e_s * omega_r_ext;
    let row1 = e_s * omega_u_ext + a_s.abs() * omega_r_ext;
    let bound = row0.max(row1);

    bound.is_finite() && u_thresh * bound <= rhs
}

#[derive(Clone, Copy)]
enum RookPivot {
    One(usize),
    Two(usize, usize),
}

/// Ashcraft–Grimes–Lewis (1998) sparse Rook pivot search fallback.
///
/// Guaranteed to terminate on any finite active graph with either a `1 × 1` pivot (`|L| <= 1.56`)
/// or a mutual-maximum `2 × 2` pivot (`|L| <= 2.78`), or report exact singularity.
fn find_rook_pivot<T: KernelScalar>(
    seed: usize,
    diag: &[T::Real],
    adj: &mut [Vec<(usize, T)>],
    eliminated: &[bool],
    alpha_rook: T::Real,
    sym_perm: &[usize],
) -> Result<RookPivot, SolveError> {
    let mut cur = seed;
    compact_adj_active(&mut adj[cur], eliminated);

    let mut omega_cur = T::Real::ZERO;
    let mut r_best = NONE;
    for &(v, val) in &adj[cur] {
        let a = val.abs();
        if a > omega_cur {
            omega_cur = a;
            r_best = v;
        }
    }

    if diag[cur] == T::Real::ZERO && omega_cur == T::Real::ZERO {
        return Err(SolveError::singular(sym_perm[cur]));
    }
    if omega_cur == T::Real::ZERO || diag[cur].abs() >= alpha_rook * omega_cur {
        return Ok(RookPivot::One(cur));
    }

    let tie_tol = T::Real::ONE - T::Real::from_f64(1e-6);
    let max_steps = diag.len().saturating_add(1);

    for _ in 0..max_steps {
        compact_adj_active(&mut adj[r_best], eliminated);
        let mut omega_r = T::Real::ZERO;
        let mut s_best = NONE;
        for &(v, val) in &adj[r_best] {
            let a = val.abs();
            if a > omega_r {
                omega_r = a;
                s_best = v;
            }
        }

        if diag[r_best].abs() >= alpha_rook * omega_r {
            return Ok(RookPivot::One(r_best));
        }

        if omega_cur >= tie_tol * omega_r || s_best == NONE {
            return Ok(RookPivot::Two(cur, r_best));
        }

        cur = r_best;
        omega_cur = omega_r;
        r_best = s_best;
    }

    Ok(RookPivot::Two(cur, r_best))
}

#[inline]
fn clear_touched<T: KernelScalar>(acc: &mut [T], touched: &[usize]) {
    for &r in touched {
        acc[r] = T::ZERO;
    }
}

/// Fast zero-allocation left-looking `L D Lᴴ` refactorization reusing the exact `1 × 1` / `2 × 2`
/// pivot sequence and CSC sparsity pattern cached in `bk`.
///
/// Returns `Ok(true)` if refactorization succeeded within stability and structural-closure bounds,
/// `Ok(false)` to request full dynamic Bunch–Kaufman re-pivoting, or `Err(...)` on cancellation
/// or non-Hermitian diagonal entries.
fn refactor_bk_fixed_pattern<T: KernelScalar>(
    vals: &[T],
    bk: &mut DynamicBkFactor<T>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
) -> Result<bool, SolveError> {
    let n = bk.d.len();
    if n == 0 {
        return Ok(true);
    }

    let DynamicBkFactor {
        l_col_ptrs,
        l_row_indices,
        l_values,
        d,
        d_off,
        pivot_size,
        a_lower_ptrs,
        a_lower_entries,
        scratch,
        ..
    } = bk;

    let BkRefactorScratch {
        acc0,
        acc1,
        touched0,
        touched1,
        touch_mark0,
        touch_mark1,
        col_head,
        col_next,
        col_cur,
        block_start,
        block_mark,
        contrib_blocks,
        l_at_k0,
        l_at_k1,
        col_start_after_k0,
        col_start_after_k1,
    } = scratch;

    acc0.fill(T::ZERO);
    acc1.fill(T::ZERO);
    touch_mark0.fill(0);
    touch_mark1.fill(0);
    col_head.fill(NONE);
    col_next.fill(NONE);
    block_mark.fill(NONE);

    col_cur[..n].copy_from_slice(&l_col_ptrs[..n]);

    let inv_sqrt_eps = KernelScalar::div_fast(T::Real::ONE, T::Real::EPSILON.sqrt());
    let growth_cap = inv_sqrt_eps.min(T::Real::from_f64(1e4));
    let tiny_det_tol = T::Real::EPSILON * T::Real::from_f64(1e4);

    let mut stamp = 0usize;
    let mut k = 0usize;

    while k < n {
        if k.is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            touch_mark0.fill(0);
            touch_mark1.fill(0);
            stamp = 1;
        }
        touched0.clear();
        touched1.clear();
        contrib_blocks.clear();

        if pivot_size[k] == 1 {
            let mut diag_imag = T::Real::ZERO;
            let mut col_scale = T::Real::ZERO;

            for entry in &a_lower_entries[a_lower_ptrs[k]..a_lower_ptrs[k + 1]] {
                let v = gather_lower_bk_entry_value(vals, entry);
                let mag = v.abs();
                if mag > col_scale {
                    col_scale = mag;
                }
                if entry.is_diag {
                    diag_imag = v.imag();
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += T::from_real(v.real());
                } else if v != T::ZERO {
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += v;
                }
            }

            if diag_imag != T::Real::ZERO && diag_imag.abs() > eps_imag_scale * col_scale {
                clear_touched(acc0, touched0);
                return Err(SolveError::NotHermitian);
            }

            // Collect all previously factored pivot blocks contributing to row `k`.
            let mut j = col_head[k];
            col_head[k] = NONE;
            while j != NONE {
                let next_j = col_next[j];
                let pos = col_cur[j];
                debug_assert_eq!(l_row_indices[pos], k);

                let b = block_start[j];
                if block_mark[b] != k {
                    block_mark[b] = k;
                    contrib_blocks.push(b);
                    l_at_k0[b] = T::ZERO;
                    col_start_after_k0[b] = col_cur[b];
                    if pivot_size[b] == 2 {
                        l_at_k0[b + 1] = T::ZERO;
                        col_start_after_k0[b + 1] = col_cur[b + 1];
                    }
                }

                l_at_k0[j] = l_values[pos];
                col_start_after_k0[j] = pos;

                let next_pos = pos + 1;
                col_cur[j] = next_pos;
                if next_pos < l_col_ptrs[j + 1] {
                    let next_r = l_row_indices[next_pos];
                    col_next[j] = col_head[next_r];
                    col_head[next_r] = j;
                }

                j = next_j;
            }

            // Subtract left-looking updates `L[:, b] * D_b * L[k, b]^H` into `acc0`.
            for &b in contrib_blocks.iter() {
                if pivot_size[b] == 1 {
                    let neg_w0 = -l_at_k0[b].conj().scale(d[b]);
                    if neg_w0 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w0, acc0[r]);
                        }
                    }
                } else {
                    let c0 = l_at_k0[b].conj();
                    let c1 = l_at_k0[b + 1].conj();
                    let neg_w0 = -Arithmetic::mul_add(d_off[b].conj(), c1, c0.scale(d[b]));
                    let neg_w1 = -Arithmetic::mul_add(d_off[b], c0, c1.scale(d[b + 1]));

                    if neg_w0 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w0, acc0[r]);
                        }
                    }

                    if neg_w1 != T::ZERO {
                        for pos in col_start_after_k0[b + 1]..l_col_ptrs[b + 2] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w1, acc0[r]);
                        }
                    }
                }
            }

            let d_k = acc0[k].real();
            acc0[k] = T::ZERO;
            if d_k == T::Real::ZERO || !d_k.is_finite() {
                clear_touched(acc0, touched0);
                return Ok(false);
            }

            d[k] = d_k;
            d_off[k] = T::ZERO;
            let dk_t = T::from_real(d_k);

            let c_start = l_col_ptrs[k];
            let c_end = l_col_ptrs[k + 1];
            for pos in c_start..c_end {
                let r = l_row_indices[pos];
                let a_rk = acc0[r];
                acc0[r] = T::ZERO;
                let l_rk = KernelScalar::div_fast(a_rk, dk_t);
                if !l_rk.is_finite() || l_rk.abs() > growth_cap {
                    clear_touched(acc0, touched0);
                    return Ok(false);
                }
                l_values[pos] = l_rk;
            }

            // Ensure no fill occurred outside the cached CSC pattern of column `k`.
            for &r in touched0.iter() {
                if acc0[r] != T::ZERO {
                    clear_touched(acc0, touched0);
                    return Ok(false);
                }
            }

            if c_start < c_end {
                let r0 = l_row_indices[c_start];
                col_next[k] = col_head[r0];
                col_head[r0] = k;
            }

            k += 1;
        } else {
            // 2x2 Hermitian block at `(k, k + 1)`.
            let mut diag_imag0 = T::Real::ZERO;
            let mut diag_imag1 = T::Real::ZERO;
            let mut col_scale0 = T::Real::ZERO;
            let mut col_scale1 = T::Real::ZERO;

            for entry in &a_lower_entries[a_lower_ptrs[k]..a_lower_ptrs[k + 1]] {
                let v = gather_lower_bk_entry_value(vals, entry);
                let mag = v.abs();
                if mag > col_scale0 {
                    col_scale0 = mag;
                }
                if entry.is_diag {
                    diag_imag0 = v.imag();
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += T::from_real(v.real());
                } else if v != T::ZERO {
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += v;
                }
            }

            for entry in &a_lower_entries[a_lower_ptrs[k + 1]..a_lower_ptrs[k + 2]] {
                let v = gather_lower_bk_entry_value(vals, entry);
                let mag = v.abs();
                if mag > col_scale1 {
                    col_scale1 = mag;
                }
                if entry.is_diag {
                    diag_imag1 = v.imag();
                    let r = entry.row;
                    if touch_mark1[r] != stamp {
                        touch_mark1[r] = stamp;
                        touched1.push(r);
                    }
                    acc1[r] += T::from_real(v.real());
                } else if v != T::ZERO {
                    let r = entry.row;
                    if touch_mark1[r] != stamp {
                        touch_mark1[r] = stamp;
                        touched1.push(r);
                    }
                    acc1[r] += v;
                }
            }

            if (diag_imag0 != T::Real::ZERO && diag_imag0.abs() > eps_imag_scale * col_scale0)
                || (diag_imag1 != T::Real::ZERO && diag_imag1.abs() > eps_imag_scale * col_scale1)
            {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Err(SolveError::NotHermitian);
            }

            // 1. Pop all previously factored columns touching row `k`.
            let mut j = col_head[k];
            col_head[k] = NONE;
            while j != NONE {
                let next_j = col_next[j];
                let pos = col_cur[j];
                debug_assert_eq!(l_row_indices[pos], k);

                let b = block_start[j];
                if block_mark[b] != k {
                    block_mark[b] = k;
                    contrib_blocks.push(b);
                    l_at_k0[b] = T::ZERO;
                    l_at_k1[b] = T::ZERO;
                    col_start_after_k0[b] = col_cur[b];
                    if pivot_size[b] == 2 {
                        l_at_k0[b + 1] = T::ZERO;
                        l_at_k1[b + 1] = T::ZERO;
                        col_start_after_k0[b + 1] = col_cur[b + 1];
                    }
                }

                l_at_k0[j] = l_values[pos];
                col_start_after_k0[j] = pos;

                let next_pos = pos + 1;
                col_cur[j] = next_pos;
                if next_pos < l_col_ptrs[j + 1] {
                    let next_r = l_row_indices[next_pos];
                    col_next[j] = col_head[next_r];
                    col_head[next_r] = j;
                }

                j = next_j;
            }

            // Snapshot `col_start_after_k1` for blocks already marked at row `k`.
            for &b in contrib_blocks.iter() {
                col_start_after_k1[b] = col_cur[b];
                if pivot_size[b] == 2 {
                    col_start_after_k1[b + 1] = col_cur[b + 1];
                }
            }

            // 2. Pop all previously factored columns touching row `k + 1`.
            let mut j = col_head[k + 1];
            col_head[k + 1] = NONE;
            while j != NONE {
                let next_j = col_next[j];
                let pos = col_cur[j];
                debug_assert_eq!(l_row_indices[pos], k + 1);

                let b = block_start[j];
                if block_mark[b] != k {
                    block_mark[b] = k;
                    contrib_blocks.push(b);
                    l_at_k0[b] = T::ZERO;
                    l_at_k1[b] = T::ZERO;
                    col_start_after_k0[b] = col_cur[b];
                    col_start_after_k1[b] = col_cur[b];
                    if pivot_size[b] == 2 {
                        l_at_k0[b + 1] = T::ZERO;
                        l_at_k1[b + 1] = T::ZERO;
                        col_start_after_k0[b + 1] = col_cur[b + 1];
                        col_start_after_k1[b + 1] = col_cur[b + 1];
                    }
                }

                l_at_k1[j] = l_values[pos];
                col_start_after_k1[j] = pos;

                let next_pos = pos + 1;
                col_cur[j] = next_pos;
                if next_pos < l_col_ptrs[j + 1] {
                    let next_r = l_row_indices[next_pos];
                    col_next[j] = col_head[next_r];
                    col_head[next_r] = j;
                }

                j = next_j;
            }

            // Subtract left-looking updates into both `acc0` (col `k`) and `acc1` (col `k + 1`).
            for &b in contrib_blocks.iter() {
                if pivot_size[b] == 1 {
                    let db = d[b];
                    let neg_w0 = -l_at_k0[b].conj().scale(db);
                    if neg_w0 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w0, acc0[r]);
                        }
                    }

                    let neg_w1 = -l_at_k1[b].conj().scale(db);
                    if neg_w1 != T::ZERO {
                        for pos in col_start_after_k1[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark1[r] != stamp {
                                touch_mark1[r] = stamp;
                                touched1.push(r);
                            }
                            acc1[r] = Arithmetic::mul_add(l_values[pos], neg_w1, acc1[r]);
                        }
                    }
                } else {
                    let db0 = d[b];
                    let db1 = d[b + 1];
                    let eb = d_off[b];
                    let eb_c = eb.conj();

                    let c00 = l_at_k0[b].conj();
                    let c01 = l_at_k0[b + 1].conj();
                    let neg_w00 = -Arithmetic::mul_add(eb_c, c01, c00.scale(db0));
                    let neg_w01 = -Arithmetic::mul_add(eb, c00, c01.scale(db1));

                    if neg_w00 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w00, acc0[r]);
                        }
                    }
                    if neg_w01 != T::ZERO {
                        for pos in col_start_after_k0[b + 1]..l_col_ptrs[b + 2] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w01, acc0[r]);
                        }
                    }

                    let c10 = l_at_k1[b].conj();
                    let c11 = l_at_k1[b + 1].conj();
                    let neg_w10 = -Arithmetic::mul_add(eb_c, c11, c10.scale(db0));
                    let neg_w11 = -Arithmetic::mul_add(eb, c10, c11.scale(db1));

                    if neg_w10 != T::ZERO {
                        for pos in col_start_after_k1[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark1[r] != stamp {
                                touch_mark1[r] = stamp;
                                touched1.push(r);
                            }
                            acc1[r] = Arithmetic::mul_add(l_values[pos], neg_w10, acc1[r]);
                        }
                    }
                    if neg_w11 != T::ZERO {
                        for pos in col_start_after_k1[b + 1]..l_col_ptrs[b + 2] {
                            let r = l_row_indices[pos];
                            if touch_mark1[r] != stamp {
                                touch_mark1[r] = stamp;
                                touched1.push(r);
                            }
                            acc1[r] = Arithmetic::mul_add(l_values[pos], neg_w11, acc1[r]);
                        }
                    }
                }
            }

            let d0 = acc0[k].real();
            let e_wu = acc0[k + 1];
            let d1 = acc1[k + 1].real();
            acc0[k] = T::ZERO;
            acc0[k + 1] = T::ZERO;
            acc1[k + 1] = T::ZERO;

            let scale = d0.abs().max(d1.abs()).max(e_wu.abs());
            if scale == T::Real::ZERO || !scale.is_finite() {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Ok(false);
            }

            let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
            if !inv_s.is_finite() {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Ok(false);
            }

            let a_s = d0 * inv_s;
            let b_s = d1 * inv_s;
            let e_s = e_wu.scale(inv_s);
            let ab_mag = a_s.abs() * b_s.abs();
            let e2 = e_s.abs_sq();
            let det_s = a_s * b_s - e2;
            if !det_s.is_finite() || det_s.abs() <= tiny_det_tol * ab_mag.max(e2) {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Ok(false);
            }

            d[k] = d0;
            d[k + 1] = d1;
            d_off[k] = e_wu;
            d_off[k + 1] = T::ZERO;

            let det_t = T::from_real(det_s);
            let scale_t = T::from_real(scale);

            let c0_start = l_col_ptrs[k];
            let c0_end = l_col_ptrs[k + 1];
            let c1_start = l_col_ptrs[k + 1];
            let c1_end = l_col_ptrs[k + 2];

            let mut p0 = c0_start;
            let mut p1 = c1_start;

            while p0 < c0_end || p1 < c1_end {
                let r0 = if p0 < c0_end {
                    l_row_indices[p0]
                } else {
                    usize::MAX
                };
                let r1 = if p1 < c1_end {
                    l_row_indices[p1]
                } else {
                    usize::MAX
                };
                let r = r0.min(r1);
                let in0 = r0 == r;
                let in1 = r1 == r;

                let a0 = acc0[r];
                let a1 = acc1[r];
                acc0[r] = T::ZERO;
                acc1[r] = T::ZERO;

                let num0 = Arithmetic::mul_add(-e_s, a1, a0.scale(b_s));
                let num1 = Arithmetic::mul_add(-e_s.conj(), a0, a1.scale(a_s));
                let l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_t), scale_t);
                let l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_t), scale_t);

                if !l0.is_finite()
                    || !l1.is_finite()
                    || l0.abs() > growth_cap
                    || l1.abs() > growth_cap
                {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }

                if in0 {
                    l_values[p0] = l0;
                    p0 += 1;
                } else if l0 != T::ZERO {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }

                if in1 {
                    l_values[p1] = l1;
                    p1 += 1;
                } else if l1 != T::ZERO {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }
            }

            // Ensure no fill occurred outside the cached CSC patterns of columns `k` and `k + 1`.
            for &r in touched0.iter() {
                if acc0[r] != T::ZERO {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }
            }
            for &r in touched1.iter() {
                if acc1[r] != T::ZERO {
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }
            }

            if c0_start < c0_end {
                let r0 = l_row_indices[c0_start];
                col_next[k] = col_head[r0];
                col_head[r0] = k;
            }
            if c1_start < c1_end {
                let r1 = l_row_indices[c1_start];
                col_next[k + 1] = col_head[r1];
                col_head[r1] = k + 1;
            }

            k += 2;
        }
    }

    Ok(true)
}

/// Sparse symmetric/Hermitian threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᴴ`
/// returning a fresh [`DynamicBkFactor`].
fn factor_sparse_bunch_kaufman<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
) -> Result<DynamicBkFactor<T>, SolveError> {
    let mut bk = DynamicBkFactor::empty(symbolic.nrows());
    factor_sparse_bunch_kaufman_into(vals, symbolic, eps_imag_scale, exec, &mut bk)?;
    Ok(bk)
}

#[allow(clippy::too_many_arguments)]
fn bk_apply_1x1<T: KernelScalar>(
    piv_u: usize,
    k: usize,
    sym_perm: &[usize],
    diag: &mut [T::Real],
    adj: &mut [Vec<(usize, T)>],
    eliminated: &mut [bool],
    mark: &mut [usize],
    final_order: &mut Vec<usize>,
    inv_order: &mut [usize],
    front: &mut Vec<(usize, T, T)>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    eliminated[piv_u] = true;
    final_order.push(piv_u);
    inv_order[piv_u] = k;

    let du = diag[piv_u];
    if du == T::Real::ZERO || !du.is_finite() {
        return Err(SolveError::singular(sym_perm[piv_u]));
    }

    bk.d[k] = du;
    bk.d_off[k] = T::ZERO;
    bk.pivot_size[k] = 1;

    let col_entries = std::mem::take(&mut adj[piv_u]);
    front.clear();
    let du_t = T::from_real(du);

    for (v, a_vu) in col_entries {
        if eliminated[v] {
            continue;
        }
        let l_vu = KernelScalar::div_fast(a_vu, du_t);
        if !l_vu.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        bk.l_row_indices.push(v);
        bk.l_values.push(l_vu);
        front.push((v, a_vu, l_vu));
    }
    bk.l_col_ptrs.push(bk.l_values.len());

    // Rank-1 Hermitian Schur update: A[vi, vj] -= l_vi * conj(a_vj).
    for &(vi, a_vi, l_vi) in front.iter() {
        diag[vi] -= KernelScalar::mul_fast(l_vi, a_vi.conj()).real();
        if !diag[vi].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    for (j_idx, &(vj, a_vj, _)) in front.iter().enumerate() {
        let adj_vj = &mut adj[vj];
        let mut write = 0usize;
        for read in 0..adj_vj.len() {
            let entry = adj_vj[read];
            if !eliminated[entry.0] {
                adj_vj[write] = entry;
                mark[entry.0] = write;
                write += 1;
            }
        }
        adj_vj.truncate(write);

        let neg_a_vj_conj = -a_vj.conj();
        for (i_idx, &(vi, _, l_vi)) in front.iter().enumerate() {
            if i_idx == j_idx {
                continue;
            }
            let delta = KernelScalar::mul_fast(l_vi, neg_a_vj_conj);
            let slot = mark[vi];
            if slot != NONE {
                adj_vj[slot].1 += delta;
            } else {
                mark[vi] = adj_vj.len();
                adj_vj.push((vi, delta));
            }
        }

        for &(v, _) in adj_vj.iter() {
            mark[v] = NONE;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bk_apply_2x2<T: KernelScalar>(
    piv_u: usize,
    piv_w: usize,
    k: usize,
    sym_perm: &[usize],
    diag: &mut [T::Real],
    adj: &mut [Vec<(usize, T)>],
    eliminated: &mut [bool],
    mark: &mut [usize],
    final_order: &mut Vec<usize>,
    inv_order: &mut [usize],
    union_front: &mut Vec<(usize, bool, T, T, T, T)>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    eliminated[piv_u] = true;
    eliminated[piv_w] = true;
    final_order.push(piv_u);
    final_order.push(piv_w);
    inv_order[piv_u] = k;
    inv_order[piv_w] = k + 1;

    let d0 = diag[piv_u];
    let d1 = diag[piv_w];
    let mut e_wu = T::ZERO;
    let col_u = std::mem::take(&mut adj[piv_u]);
    let col_w = std::mem::take(&mut adj[piv_w]);

    for &(v, val) in &col_u {
        if v == piv_w {
            e_wu = val;
            break;
        }
    }

    let scale = d0.abs().max(d1.abs()).max(e_wu.abs());
    if scale == T::Real::ZERO {
        return Err(SolveError::singular(sym_perm[piv_u]));
    }

    let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
    let a_s = d0 * inv_s;
    let b_s = d1 * inv_s;
    let e_s = e_wu.scale(inv_s);
    let det_s = a_s * b_s - e_s.abs_sq();
    if det_s == T::Real::ZERO || !det_s.is_finite() {
        return Err(SolveError::singular(sym_perm[piv_u]));
    }

    bk.d[k] = d0;
    bk.d[k + 1] = d1;
    bk.d_off[k] = e_wu;
    bk.d_off[k + 1] = T::ZERO;
    bk.pivot_size[k] = 2;
    bk.pivot_size[k + 1] = 0;
    bk.num_2x2 += 1;

    // Collect union of active neighbors of `piv_u` and `piv_w` with `(in_u, a_vu, a_vw)`.
    union_front.clear();
    for (v, val) in col_u {
        if eliminated[v] {
            continue;
        }
        mark[v] = union_front.len();
        union_front.push((v, true, val, T::ZERO, T::ZERO, T::ZERO));
    }
    for (v, val) in col_w {
        if eliminated[v] {
            continue;
        }
        let slot = mark[v];
        if slot != NONE {
            union_front[slot].3 = val;
        } else {
            mark[v] = union_front.len();
            union_front.push((v, false, T::ZERO, val, T::ZERO, T::ZERO));
        }
    }
    for &(v, _, _, _, _, _) in union_front.iter() {
        mark[v] = NONE;
    }

    // Compute `[L_{v, k}, L_{v, k+1}] = [a_vu, a_vw] * D^{-1}` and store the shared union
    // row structure across both columns of the `2 × 2` block so fixed-pattern `refactor`
    // stays closed across interior-point diagonal updates.
    let det_t = T::from_real(det_s);
    let scale_t = T::from_real(scale);
    for &mut (_, _, a_vu, a_vw, ref mut l0, ref mut l1) in union_front.iter_mut() {
        let num0 = Arithmetic::mul_add(-e_s, a_vw, a_vu.scale(b_s));
        let num1 = Arithmetic::mul_add(-e_s.conj(), a_vu, a_vw.scale(a_s));
        *l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_t), scale_t);
        *l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_t), scale_t);
        if !l0.is_finite() || !l1.is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    for &(v, _, _, _, l0, _) in union_front.iter() {
        bk.l_row_indices.push(v);
        bk.l_values.push(l0);
    }
    bk.l_col_ptrs.push(bk.l_values.len());

    for &(v, _, _, _, _, l1) in union_front.iter() {
        bk.l_row_indices.push(v);
        bk.l_values.push(l1);
    }
    bk.l_col_ptrs.push(bk.l_values.len());

    // Rank-2 Hermitian Schur update: A[vi, vj] -= a_vi_u * conj(l_vj_0) + a_vi_w * conj(l_vj_1).
    for &(vi, _, a_vi_u, a_vi_w, l_vi_0, l_vi_1) in union_front.iter() {
        let upd = KernelScalar::mul_fast(a_vi_u, l_vi_0.conj()).real()
            + KernelScalar::mul_fast(a_vi_w, l_vi_1.conj()).real();
        diag[vi] -= upd;
        if !diag[vi].is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let has_d0 = d0 != T::Real::ZERO;
    for (j_idx, &(vj, vj_in_u, _, _, l_vj_0, l_vj_1)) in union_front.iter().enumerate() {
        let adj_vj = &mut adj[vj];
        let mut write = 0usize;
        for read in 0..adj_vj.len() {
            let entry = adj_vj[read];
            if !eliminated[entry.0] {
                adj_vj[write] = entry;
                mark[entry.0] = write;
                write += 1;
            }
        }
        adj_vj.truncate(write);

        let neg_l0_c = -l_vj_0.conj();
        let neg_l1_c = -l_vj_1.conj();
        for (i_idx, &(vi, vi_in_u, a_vi_u, a_vi_w, _, _)) in union_front.iter().enumerate() {
            if i_idx == j_idx {
                continue;
            }
            // Preserve exact structural fill: only `(vi, vj)` strictly outside `adj[piv_u]`
            // when `d0 == 0` are structurally zero for all numerical values.
            if !has_d0 && !vi_in_u && !vj_in_u {
                continue;
            }
            let delta =
                Arithmetic::mul_add(a_vi_u, neg_l0_c, KernelScalar::mul_fast(a_vi_w, neg_l1_c));
            let slot = mark[vi];
            if slot != NONE {
                adj_vj[slot].1 += delta;
            } else {
                mark[vi] = adj_vj.len();
                adj_vj.push((vi, delta));
            }
        }

        for &(v, _) in adj_vj.iter() {
            mark[v] = NONE;
        }
    }

    Ok(())
}

/// Sparse symmetric/Hermitian threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᴴ`
/// dispatching automatically to the BLAS-3 multifrontal supernodal engine on large supernodal
/// elimination trees and preserving the lightweight simplicial adjacency-list path on tiny
/// (`n < 64`) or tree-like graphs, writing into `bk` to reuse buffers.
fn factor_sparse_bunch_kaufman_into<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    if should_use_multifrontal_bk(symbolic) {
        return factor_multifrontal_bk_into(vals, symbolic, eps_imag_scale, exec, bk);
    }

    factor_simplicial_bunch_kaufman_into(vals, symbolic, eps_imag_scale, exec, bk)
}

/// Lightweight simplicial sparse symmetric/Hermitian threshold Bunch–Kaufman factorization
/// `P A Pᵀ = L D Lᴴ` with Duff–Reid local fill-minimizing `2 × 2` pairing, AMD-preserving
/// delayed queue, and exact Ashcraft–Grimes–Lewis Rook fallback.
fn factor_simplicial_bunch_kaufman_into<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    let n = symbolic.nrows();
    let sym_perm = symbolic.perm();

    let mut diag = vec![T::Real::ZERO; n];
    let mut diag_imag = vec![T::Real::ZERO; n];
    let mut local_scale = vec![T::Real::ZERO; n];
    let mut adj: Vec<Vec<(usize, T)>> = vec![Vec::new(); n];

    // Scatter upper-triangle entries of B = P_sym A P_sym^T into full symmetric active adjacency.
    for col in 0..n {
        if col % 128 == 0 {
            exec.check_cancelled()?;
        }
        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]];
        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);
            if row == col {
                diag[col] = v.real();
                diag_imag[col] = v.imag();
                local_scale[col] = local_scale[col].max(v.real().abs());
            } else {
                // B[row, col] = v (row < col) => A[col, row] = conj(v), A[row, col] = v.
                let mag = v.abs();
                local_scale[row] = local_scale[row].max(mag);
                local_scale[col] = local_scale[col].max(mag);
                if v != T::ZERO {
                    adj[row].push((col, v.conj()));
                    adj[col].push((row, v));
                }
            }
        }
    }

    for k in 0..n {
        if diag_imag[k] != T::Real::ZERO {
            let imag_tol = eps_imag_scale * local_scale[k].max(diag[k].abs());
            if diag_imag[k].abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    // If `symbolic` used partitioned primal-before-dual AMD on a large saddle-point system,
    // compute joint AMD over the full symmetric graph so zero-diagonal constraints pair locally
    // with adjacent primal variables rather than forming a dense trailing Schur complement.
    let initial_order: Vec<usize> = if symbolic.is_partitioned()
        && n >= 64
        && symbolic.dual_count() >= 16
        && symbolic.ordering() == Ordering::Amd
    {
        let mut g_ptrs = Vec::with_capacity(n + 1);
        let mut g_rows = Vec::new();
        g_ptrs.push(0usize);
        for adj_u in &adj {
            for &(v, _) in adj_u {
                g_rows.push(v);
            }
            g_ptrs.push(g_rows.len());
        }
        amd_order_raw(n, &g_ptrs, &g_rows)
    } else {
        (0..n).collect()
    };

    let mut initial_pos = vec![0usize; n];
    for (pos, &u) in initial_order.iter().enumerate() {
        initial_pos[u] = pos;
    }

    let mut final_order: Vec<usize> = Vec::with_capacity(n);
    let mut inv_order = vec![NONE; n];
    let mut eliminated = vec![false; n];
    let mut mark = vec![NONE; n];

    bk.l_col_ptrs.clear();
    bk.l_col_ptrs.reserve(n + 1);
    bk.l_col_ptrs.push(0usize);
    bk.l_row_indices.clear();
    bk.l_values.clear();
    bk.d.resize(n, T::Real::ZERO);
    bk.d.fill(T::Real::ZERO);
    bk.d_off.resize(n, T::ZERO);
    bk.d_off.fill(T::ZERO);
    bk.pivot_size.resize(n, 1u8);
    bk.pivot_size.fill(1u8);
    bk.num_2x2 = 0;

    let mut pass_queue = initial_order;
    let mut next_queue: Vec<usize> = Vec::with_capacity(n);
    let mut cand_buf: Vec<(usize, usize, usize, T)> = Vec::new();
    let mut front_1x1: Vec<(usize, T, T)> = Vec::new();
    let mut front_2x2: Vec<(usize, bool, T, T, T, T)> = Vec::new();

    // Threshold parameters:
    // - `u_thresh = 0.01` keeps fill-reducing AMD order while bounding `|L| <= 100`.
    // - `alpha_rook = (1 + sqrt(17)) / 8` guarantees Rook fallback terminates with `|L| <= 2.78`.
    let u_thresh = T::Real::from_f64(0.01);
    let partner_rel_min = T::Real::from_f64(0.1);
    let det_cancel_guard = T::Real::from_f64(0.1);
    let alpha_rook = T::Real::from_f64(0.640_388_203_202_207_6);

    let mut k = 0usize;
    while k < n {
        next_queue.clear();
        let k_start_of_pass = k;

        for &u in &pass_queue {
            if eliminated[u] {
                continue;
            }
            if k.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            compact_adj_active(&mut adj[u], &eliminated);

            let mut omega1 = T::Real::ZERO;
            let mut r_max = NONE;
            let mut e_max = T::ZERO;
            for &(v, val) in &adj[u] {
                let a = val.abs();
                if a > omega1 {
                    omega1 = a;
                    r_max = v;
                    e_max = val;
                }
            }

            let d_u = diag[u];
            if d_u == T::Real::ZERO && omega1 == T::Real::ZERO {
                return Err(SolveError::singular(sym_perm[u]));
            }

            // 1. Accept 1x1 threshold pivot `u` when well-conditioned.
            if omega1 == T::Real::ZERO || d_u.abs() >= u_thresh * omega1 {
                bk_apply_1x1(
                    u,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_1x1,
                    bk,
                )?;
                k += 1;
                continue;
            }

            // 2. Search strong local neighbors of `u` for a fill-minimizing Duff–Reid `2 × 2`
            //    pivot `(u, r)` that guarantees `|L| <= 1 / u_thresh`.
            let partner_min = omega1 * partner_rel_min;
            cand_buf.clear();
            for &(r, e_ru) in &adj[u] {
                if e_ru.abs() >= partner_min {
                    cand_buf.push((adj[r].len(), initial_pos[r], r, e_ru));
                }
            }
            cand_buf.sort_unstable_by_key(|&(deg, pos, _, _)| (deg, pos));

            let max_checks = cand_buf.len().min(12);
            let mut checked_r_max = false;
            let mut best_2x2: Option<(usize, usize, usize)> = None;

            for &(_, init_p, r, e_ru) in &cand_buf[..max_checks] {
                if r == r_max {
                    checked_r_max = true;
                }
                compact_adj_active(&mut adj[r], &eliminated);

                let mut omega_u_ext = T::Real::ZERO;
                for &(v, val) in &adj[u] {
                    if v != r {
                        let a = val.abs();
                        if a > omega_u_ext {
                            omega_u_ext = a;
                        }
                    }
                }
                let mut omega_r_ext = T::Real::ZERO;
                for &(v, val) in &adj[r] {
                    if v != u {
                        let a = val.abs();
                        if a > omega_r_ext {
                            omega_r_ext = a;
                        }
                    }
                }

                if is_stable_2x2_duff_reid(
                    d_u,
                    diag[r],
                    e_ru.abs(),
                    omega_u_ext,
                    omega_r_ext,
                    u_thresh,
                    det_cancel_guard,
                ) {
                    let key = (adj[r].len(), init_p, r);
                    if best_2x2.is_none_or(|b| (key.0, key.1) < (b.0, b.1)) {
                        best_2x2 = Some(key);
                    }
                }
            }

            if !checked_r_max && r_max != NONE {
                compact_adj_active(&mut adj[r_max], &eliminated);
                let mut omega_u_ext = T::Real::ZERO;
                for &(v, val) in &adj[u] {
                    if v != r_max {
                        let a = val.abs();
                        if a > omega_u_ext {
                            omega_u_ext = a;
                        }
                    }
                }
                let mut omega_r_ext = T::Real::ZERO;
                for &(v, val) in &adj[r_max] {
                    if v != u {
                        let a = val.abs();
                        if a > omega_r_ext {
                            omega_r_ext = a;
                        }
                    }
                }

                if is_stable_2x2_duff_reid(
                    d_u,
                    diag[r_max],
                    e_max.abs(),
                    omega_u_ext,
                    omega_r_ext,
                    u_thresh,
                    det_cancel_guard,
                ) {
                    let key = (adj[r_max].len(), initial_pos[r_max], r_max);
                    if best_2x2.is_none_or(|b| (key.0, key.1) < (b.0, b.1)) {
                        best_2x2 = Some(key);
                    }
                }
            }

            if let Some((_, _, piv_w)) = best_2x2 {
                bk_apply_2x2(
                    u,
                    piv_w,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_2x2,
                    bk,
                )?;
                k += 2;
                continue;
            }

            // 3. Delay `u` so neighboring primal variables can eliminate in their AMD order.
            next_queue.push(u);
        }

        if k == n {
            break;
        }

        if k > k_start_of_pass {
            std::mem::swap(&mut pass_queue, &mut next_queue);
            continue;
        }

        // 4. Stalled pass: invoke guaranteed Ashcraft–Grimes–Lewis Rook search from the
        //    lowest-degree active vertex.
        let mut seed = NONE;
        let mut seed_deg = usize::MAX;
        for &v in &next_queue {
            if !eliminated[v] {
                compact_adj_active(&mut adj[v], &eliminated);
                if adj[v].len() < seed_deg {
                    seed_deg = adj[v].len();
                    seed = v;
                }
            }
        }
        debug_assert_ne!(seed, NONE);

        match find_rook_pivot(seed, &diag, &mut adj, &eliminated, alpha_rook, sym_perm)? {
            RookPivot::One(piv_u) => {
                bk_apply_1x1(
                    piv_u,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_1x1,
                    bk,
                )?;
                k += 1;
            }
            RookPivot::Two(piv_u, piv_w) => {
                bk_apply_2x2(
                    piv_u,
                    piv_w,
                    k,
                    sym_perm,
                    &mut diag,
                    &mut adj,
                    &mut eliminated,
                    &mut mark,
                    &mut final_order,
                    &mut inv_order,
                    &mut front_2x2,
                    bk,
                )?;
                k += 2;
            }
        }

        std::mem::swap(&mut pass_queue, &mut next_queue);
    }

    // Finalize total permutation `perm[k] = sym_perm[final_order[k]]`.
    bk.perm.clear();
    bk.perm.reserve(n);
    for &v in &final_order {
        bk.perm.push(sym_perm[v]);
    }

    // Remap L row indices into finalized BK coordinates and sort each column in place.
    let mut sort_buf: Vec<(usize, T)> = Vec::new();
    for j in 0..n {
        let start = bk.l_col_ptrs[j];
        let end = bk.l_col_ptrs[j + 1];
        if start == end {
            continue;
        }
        sort_buf.clear();
        for pos in start..end {
            sort_buf.push((inv_order[bk.l_row_indices[pos]], bk.l_values[pos]));
        }
        sort_buf.sort_unstable_by_key(|&(row, _)| row);
        for (offset, &(row, val)) in sort_buf.iter().enumerate() {
            bk.l_row_indices[start + offset] = row;
            bk.l_values[start + offset] = val;
        }
    }

    // Build pre-resolved lower-triangle input gather table in BK coordinates so subsequent
    // `refactor` calls run left-looking `L D Lᴴ` with zero heap allocations.
    let mut lower_counts = vec![0usize; n];
    for col in 0..n {
        let bk_c = inv_order[col];
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let bk_r = inv_order[entry.row.to_usize()];
            let dst_col = bk_r.min(bk_c);
            lower_counts[dst_col] += 1;
        }
    }

    bk.a_lower_ptrs.clear();
    bk.a_lower_ptrs.reserve(n + 1);
    bk.a_lower_ptrs.push(0usize);
    let mut total_lower = 0usize;
    for &cnt in &lower_counts {
        total_lower += cnt;
        bk.a_lower_ptrs.push(total_lower);
    }

    bk.a_lower_entries.resize(
        total_lower,
        LowerBkEntry {
            row: 0,
            src_offset: 0,
            mirror_offset: NONE,
            conj: false,
            transpose_conj: false,
            is_diag: false,
        },
    );
    let mut lower_cur = bk.a_lower_ptrs[..n].to_vec();

    for col in 0..n {
        let bk_c = inv_order[col];
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let bk_r = inv_order[entry.row.to_usize()];
            let (dst_row, dst_col, transpose_conj, is_diag) = if bk_r == bk_c {
                (bk_r, bk_c, false, true)
            } else if bk_r > bk_c {
                (bk_r, bk_c, false, false)
            } else {
                (bk_c, bk_r, true, false)
            };

            let dst = lower_cur[dst_col];
            bk.a_lower_entries[dst] = LowerBkEntry {
                row: dst_row,
                src_offset: entry.src_offset,
                mirror_offset: entry.mirror_offset,
                conj: entry.conj,
                transpose_conj,
                is_diag,
            };
            lower_cur[dst_col] = dst + 1;
        }
    }
    debug_assert_eq!(lower_cur, bk.a_lower_ptrs[1..]);

    bk.scratch.reset_for_pivot_sizes(n, &bk.pivot_size);

    Ok(())
}

/// Factor a closed contiguous column range `[col_start..col_end)` of `SparseCholesky` inside
/// slices shifted by `base_col` (`base_col <= col_start`), preserving exact sequential reduction
/// order with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn factor_chol_range<T: KernelScalar, I: SparseIndex>(
    col_start: usize,
    col_end: usize,
    base_col: usize,
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    l_diag: &mut [T::Real],
    l_values: &mut [T],
    y: &mut [T],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
    col_cursor: &mut [usize],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let val_base = symbolic.l_col_ptrs[base_col];
    let slice_len = flag.len();
    let l_rows = symbolic.l_row_indices();

    for k in col_start..col_end {
        if k.is_multiple_of(128) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
        let mut b_kk = T::ZERO;
        let mut saw_diag = false;

        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);
            if row == k {
                b_kk = v;
                saw_diag = true;
            } else {
                y[row - base_col] = v;
            }
        }

        if !saw_diag {
            return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
        }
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

        let top = ereach_row_shifted(
            k,
            base_col,
            b_slice,
            symbolic.etree_raw(),
            flag,
            reach_tmp,
            s_stack,
        );

        let mut d_k = b_re;
        for &j in &s_stack[top..slice_len] {
            let j_loc = j - base_col;
            let yj = y[j_loc];
            y[j_loc] = T::ZERO;

            let dj = l_diag[j_loc];
            let l_kj_conj = KernelScalar::div_fast(yj, T::from_real(dj));
            if !l_kj_conj.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let neg_lkj_conj = -l_kj_conj;
            let col_end_pos = col_cursor[j_loc];
            for pos in symbolic.l_col_ptrs[j]..col_end_pos {
                let i = l_rows[pos].to_usize();
                y[i - base_col] =
                    Arithmetic::mul_add(l_values[pos - val_base], neg_lkj_conj, y[i - base_col]);
            }

            let l_kj = l_kj_conj.conj();
            l_values[col_end_pos - val_base] = l_kj;
            col_cursor[j_loc] = col_end_pos + 1;

            d_k -= l_kj.abs_sq();
            if !d_k.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        if d_k <= T::Real::ZERO {
            return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
        }
        let l_kk = d_k.sqrt();
        if !l_kk.is_finite() || l_kk == T::Real::ZERO {
            return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
        }
        l_diag[k - base_col] = l_kk;
    }

    Ok(())
}

/// Recursively execute an elimination-tree fork-join plan over disjoint slices of `l_diag`,
/// `l_values`, and scratch buffers using `Executor::join` under `#![forbid(unsafe_code)]`.
#[allow(clippy::too_many_arguments)]
fn factor_chol_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_col: usize,
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    l_diag: &mut [T::Real],
    l_values: &mut [T],
    y: &mut [T],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
    col_cursor: &mut [usize],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    match symbolic.etree_plan().nodes[node_idx] {
        EtreeTask::Seq { start, end } => factor_chol_range(
            start,
            end,
            base_col,
            vals,
            symbolic,
            local_a_scale,
            eps_imag_scale,
            l_diag,
            l_values,
            y,
            flag,
            reach_tmp,
            s_stack,
            col_cursor,
            exec,
        ),
        EtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                return factor_chol_range(
                    start,
                    end,
                    base_col,
                    vals,
                    symbolic,
                    local_a_scale,
                    eps_imag_scale,
                    l_diag,
                    l_values,
                    y,
                    flag,
                    reach_tmp,
                    s_stack,
                    col_cursor,
                    exec,
                );
            }

            debug_assert_eq!(start, base_col);
            let left_len = mid - start;
            let right_len = sep - mid;
            let val_base = symbolic.l_col_ptrs[start];
            let l_val_mid = symbolic.l_col_ptrs[mid] - val_base;
            let l_val_sep = symbolic.l_col_ptrs[sep] - val_base;

            {
                let (l_diag_l, rem) = l_diag.split_at_mut(left_len);
                let (l_diag_r, _) = rem.split_at_mut(right_len);

                let (l_val_l, rem) = l_values.split_at_mut(l_val_mid);
                let (l_val_r, _) = rem.split_at_mut(l_val_sep - l_val_mid);

                let (y_l, rem) = y.split_at_mut(left_len);
                let (y_r, _) = rem.split_at_mut(right_len);

                let (flag_l, rem) = flag.split_at_mut(left_len);
                let (flag_r, _) = rem.split_at_mut(right_len);

                let (reach_l, rem) = reach_tmp.split_at_mut(left_len);
                let (reach_r, _) = rem.split_at_mut(right_len);

                let (s_stack_l, rem) = s_stack.split_at_mut(left_len);
                let (s_stack_r, _) = rem.split_at_mut(right_len);

                let (cur_l, rem) = col_cursor.split_at_mut(left_len);
                let (cur_r, _) = rem.split_at_mut(right_len);

                let (res_l, res_r) = exec.join(
                    MemStack::new(&mut []),
                    |el, _| {
                        factor_chol_node(
                            left,
                            start,
                            vals,
                            symbolic,
                            local_a_scale,
                            eps_imag_scale,
                            l_diag_l,
                            l_val_l,
                            y_l,
                            flag_l,
                            reach_l,
                            s_stack_l,
                            cur_l,
                            el,
                        )
                    },
                    |er, _| {
                        factor_chol_node(
                            right,
                            mid,
                            vals,
                            symbolic,
                            local_a_scale,
                            eps_imag_scale,
                            l_diag_r,
                            l_val_r,
                            y_r,
                            flag_r,
                            reach_r,
                            s_stack_r,
                            cur_r,
                            er,
                        )
                    },
                );
                res_l?;
                res_r?;
            }

            if sep < end {
                factor_chol_range(
                    sep,
                    end,
                    base_col,
                    vals,
                    symbolic,
                    local_a_scale,
                    eps_imag_scale,
                    l_diag,
                    l_values,
                    y,
                    flag,
                    reach_tmp,
                    s_stack,
                    col_cursor,
                    exec,
                )?;
            }

            Ok(())
        }
    }
}

/// Shared read-only context passed across supernodal factorization tasks and parallel subtrees.
struct SnodeFactorCtx<'a, T: KernelScalar, I: SparseIndex> {
    vals: &'a [T],
    symbolic: &'a SymbolicCholesky<I>,
    sn: &'a SupernodalSymbolic,
    local_a_scale: &'a [T::Real],
    eps_imag_scale: T::Real,
    max_diag_abs: T::Real,
    tiny_pivot_tol: T::Real,
}

/// Extract CSC `l_diag` (for Cholesky) and strict-lower `l_values` from packed supernode panels
/// with zero heap allocations.
fn extract_csc_from_supernodes_raw<T: KernelScalar, I: SparseIndex>(
    l_ptrs: &[usize],
    l_rows: &[I],
    sn: &SupernodalSymbolic,
    snode_vals: &[T],
    mut l_diag: Option<&mut [T::Real]>,
    l_values: &mut [T],
) {
    let num_snodes = sn.num_supernodes();

    for s in 0..num_snodes {
        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];

        for c in 0..w {
            let col = c0 + c;
            let col_slice = &panel_s[c * m..(c + 1) * m];

            if let Some(diag) = l_diag.as_deref_mut() {
                diag[col] = col_slice[c].real();
            }

            let l_start = l_ptrs[col];
            let l_end = l_ptrs[col + 1];
            let nnz_col = l_end - l_start;
            if nnz_col == 0 {
                continue;
            }

            if nnz_col == m - c - 1 {
                l_values[l_start..l_end].copy_from_slice(&col_slice[c + 1..m]);
            } else {
                let mut r_pos = c + 1;
                for pos in l_start..l_end {
                    let target_r = l_rows[pos].to_usize();
                    while s_rows[r_pos] < target_r {
                        r_pos += 1;
                    }
                    debug_assert_eq!(s_rows[r_pos], target_r);
                    l_values[pos] = col_slice[r_pos];
                    r_pos += 1;
                }
            }
        }
    }
}

/// Factor a closed contiguous supernode range `[s_start..s_end)` of `SparseCholesky` via BLAS-3
/// left-looking `herk` + `gemm_conj` + `potrf` + `trsm` with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn factor_snode_chol_range<T: KernelScalar, I: SparseIndex>(
    s_start: usize,
    s_end: usize,
    base_s: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    snode_vals: &mut [T],
    snode_inv_diag: &mut [T::Real],
    exec: Executor<'_>,
    allow_intra_par: bool,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let sn = ctx.sn;
    let n = ctx.symbolic.nrows();
    let col_base = sn.col_ptrs[base_s];
    let val_base = sn.val_ptrs[base_s];
    let kernel_exec = if allow_intra_par { exec } else { Executor::Seq };
    let gemm_opts = deterministic_gemm_options(kernel_exec, allow_intra_par);

    let (mut row_map, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut rel_map, stack) = stack.make_with::<usize>(sn.max_panel_rows, |_| 0);
    let (mut upd_buf, kernel_stack) =
        stack.make_aligned_with::<T>(sn.max_upd_elems, LANE_ALIGN, |_| T::ZERO);

    for s in s_start..s_end {
        if s.is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let h = m - w;

        let panel_start = sn.val_ptrs[s] - val_base;
        let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];
        let (prev_vals, cur_and_after) = snode_vals.split_at_mut(panel_start);
        let panel_s = &mut cur_and_after[..panel_len];
        panel_s.fill(T::ZERO);

        // 1. Scatter pre-resolved lower-triangle input entries of B = P A P^T into panel_s.
        for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
            panel_s[entry.panel_offset] = gather_lower_entry_value(ctx.vals, entry);
        }

        for c in 0..w {
            let global_k = c0 + c;
            let b_kk = panel_s[c * m + c];
            let b_re = b_kk.real();
            if b_re <= T::Real::ZERO {
                return Err(SolveError::not_positive_definite(
                    ctx.symbolic.perm()[global_k],
                ));
            }
            if b_kk.imag() != T::Real::ZERO {
                let local_scale = ctx.local_a_scale[global_k].max(b_re);
                let imag_tol = ctx.eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }
            panel_s[c * m + c] = T::from_real(b_re);
        }

        // Populate O(1) CHOLMOD-style row map for off-diagonal rows of supernode `s`.
        let upds = &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]];
        if !upds.is_empty() && h > 0 {
            for (i, &r) in s_rows[w..m].iter().enumerate() {
                row_map[r] = w + i;
            }
        }

        // 2. Apply left-looking Hermitian rank-k updates from all descendant supernodes k < s.
        for upd in upds {
            let k = upd.src_snode;
            let w_k = sn.col_ptrs[k + 1] - sn.col_ptrs[k];
            let k_rows = &sn.rows[sn.row_ptrs[k]..sn.row_ptrs[k + 1]];
            let m_k = k_rows.len();
            let p_start = upd.p_start;
            let p_end = upd.p_end;
            let r_top = p_end - p_start;
            let r_bot = m_k - p_end;
            let r_tot = m_k - p_start;

            let k_start = sn.val_ptrs[k] - val_base;
            let k_end = sn.val_ptrs[k + 1] - val_base;
            let panel_k = &prev_vals[k_start..k_end];

            // Fast path for single-column updates (`r_top == 1`): bypass BLAS-3 dispatch/packing.
            if r_top == 1 {
                let dst_col_idx = k_rows[p_start] - c0;
                let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];

                let mut diag_sum = T::Real::ZERO;
                if T::IS_REAL {
                    for p in 0..w_k {
                        let v = panel_k[p * m_k + p_start].real();
                        diag_sum = Arithmetic::mul_add(v, v, diag_sum);
                    }
                } else {
                    for p in 0..w_k {
                        let v = panel_k[p * m_k + p_start];
                        diag_sum += v.abs_sq();
                    }
                }
                dst_col[dst_col_idx] = T::from_real(dst_col[dst_col_idx].real() - diag_sum);

                if r_bot > 0 {
                    if r_bot == h {
                        let dst_tail = &mut dst_col[w..m];
                        for p in 0..w_k {
                            let a1 = panel_k[p * m_k + p_start];
                            if a1 != T::ZERO {
                                let src_tail = &panel_k[p * m_k + p_end..(p + 1) * m_k];
                                axpy_contiguous(-a1.conj(), src_tail, dst_tail)?;
                            }
                        }
                    } else if w_k == 1 {
                        let a1 = panel_k[p_start];
                        if a1 != T::ZERO {
                            let neg_a1_conj = -a1.conj();
                            let src_tail = &panel_k[p_end..m_k];
                            for (&r_global, &v) in k_rows[p_end..m_k].iter().zip(src_tail.iter()) {
                                let dst_r = row_map[r_global];
                                dst_col[dst_r] =
                                    Arithmetic::mul_add(neg_a1_conj, v, dst_col[dst_r]);
                            }
                        }
                    } else {
                        let upd_tail = &mut upd_buf[..r_bot];
                        upd_tail.fill(T::ZERO);
                        for p in 0..w_k {
                            let a1 = panel_k[p * m_k + p_start];
                            if a1 != T::ZERO {
                                let src_tail = &panel_k[p * m_k + p_end..(p + 1) * m_k];
                                axpy_contiguous(a1.conj(), src_tail, upd_tail)?;
                            }
                        }
                        for (&r_global, &v) in k_rows[p_end..m_k].iter().zip(upd_tail.iter()) {
                            dst_col[row_map[r_global]] -= v;
                        }
                    }
                }

                continue;
            }

            let lk_view = MatrixView::from_col_major(panel_k, m_k, w_k)?;
            let a1 = lk_view.slice(p_start..p_end, 0..w_k)?;

            if r_top == w {
                if w <= 24 && r_bot > 0 && r_bot == h {
                    let a_all = lk_view.slice(p_start..m_k, 0..w_k)?;
                    let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                    let opts_u =
                        deterministic_gemm_options_for_shape(kernel_exec, gemm_opts, r_tot, w, w_k);
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1.transpose(),
                        Conj::Yes,
                        panel_view,
                        Accum::Add,
                        -T::ONE,
                        kernel_exec,
                        opts_u,
                        kernel_stack,
                    )?;
                } else {
                    {
                        let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                        let (mut l11, mut l21) = panel_view.split_at_rows(w)?;

                        let opts_h =
                            deterministic_gemm_options_for_shape(kernel_exec, gemm_opts, w, w, w_k);
                        herk_with_options(
                            Side::Lower,
                            HerkTrans::NoTrans,
                            a1,
                            l11.reborrow(),
                            Accum::Add,
                            -T::Real::ONE,
                            kernel_exec,
                            opts_h,
                            kernel_stack,
                        )?;

                        if r_bot > 0 && r_bot == h {
                            let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                            let opts_u = deterministic_gemm_options_for_shape(
                                kernel_exec,
                                gemm_opts,
                                r_bot,
                                w,
                                w_k,
                            );
                            gemm_conj_with_options(
                                a2,
                                Conj::No,
                                a1.transpose(),
                                Conj::Yes,
                                l21.reborrow(),
                                Accum::Add,
                                -T::ONE,
                                kernel_exec,
                                opts_u,
                                kernel_stack,
                            )?;
                        }
                    }

                    if r_bot > 0 && r_bot < h {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        let upd_bot_len = r_bot * w;
                        let upd_bot_view =
                            MatrixViewMut::from_col_major(&mut upd_buf[..upd_bot_len], r_bot, w)?;
                        let opts_u = deterministic_gemm_options_for_shape(
                            kernel_exec,
                            gemm_opts,
                            r_bot,
                            w,
                            w_k,
                        );
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            upd_bot_view,
                            Accum::Replace,
                            T::ONE,
                            kernel_exec,
                            opts_u,
                            kernel_stack,
                        )?;

                        for (dst, &r_global) in
                            rel_map[..r_bot].iter_mut().zip(k_rows[p_end..m_k].iter())
                        {
                            *dst = row_map[r_global];
                        }

                        for j in 0..w {
                            let dst_col = &mut panel_s[j * m..(j + 1) * m];
                            let src_col = &upd_buf[j * r_bot..(j + 1) * r_bot];
                            let (r_chunks, r_rem) = rel_map[..r_bot].as_chunks::<4>();
                            let (v_chunks, v_rem) = src_col.as_chunks::<4>();

                            for (&[r0, r1, r2, r3], &[v0, v1, v2, v3]) in
                                r_chunks.iter().zip(v_chunks.iter())
                            {
                                dst_col[r0] -= v0;
                                dst_col[r1] -= v1;
                                dst_col[r2] -= v2;
                                dst_col[r3] -= v3;
                            }

                            for (&dst_r, &v) in r_rem.iter().zip(v_rem.iter()) {
                                dst_col[dst_r] -= v;
                            }
                        }
                    }
                }
            } else {
                let upd_len = r_tot * r_top;
                if r_top <= 32 && (r_bot > 0 || r_top >= 8) {
                    let a_all = lk_view.slice(p_start..m_k, 0..w_k)?;
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    let opts_u = deterministic_gemm_options_for_shape(
                        kernel_exec,
                        gemm_opts,
                        r_tot,
                        r_top,
                        w_k,
                    );
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1.transpose(),
                        Conj::Yes,
                        upd_view,
                        Accum::Replace,
                        T::ONE,
                        kernel_exec,
                        opts_u,
                        kernel_stack,
                    )?;
                } else {
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    let (mut upd_top, mut upd_bot) = upd_view.split_at_rows(r_top)?;

                    let opts_h = deterministic_gemm_options_for_shape(
                        kernel_exec,
                        gemm_opts,
                        r_top,
                        r_top,
                        w_k,
                    );
                    herk_with_options(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        a1,
                        upd_top.reborrow(),
                        Accum::Replace,
                        T::Real::ONE,
                        kernel_exec,
                        opts_h,
                        kernel_stack,
                    )?;

                    if r_bot > 0 {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        let opts_u = deterministic_gemm_options_for_shape(
                            kernel_exec,
                            gemm_opts,
                            r_bot,
                            r_top,
                            w_k,
                        );
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            upd_bot.reborrow(),
                            Accum::Replace,
                            T::ONE,
                            kernel_exec,
                            opts_u,
                            kernel_stack,
                        )?;
                    }
                }

                for (dst, &r_global) in rel_map[..r_top]
                    .iter_mut()
                    .zip(k_rows[p_start..p_end].iter())
                {
                    *dst = r_global - c0;
                }
                if r_bot > 0 {
                    for (dst, &r_global) in rel_map[r_top..r_tot]
                        .iter_mut()
                        .zip(k_rows[p_end..m_k].iter())
                    {
                        *dst = row_map[r_global];
                    }
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    dst_col[dst_col_idx] =
                        T::from_real(dst_col[dst_col_idx].real() - src_col[j].real());

                    let (r_chunks, r_rem) = rel_map[(j + 1)..r_tot].as_chunks::<4>();
                    let (v_chunks, v_rem) = src_col[(j + 1)..r_tot].as_chunks::<4>();

                    for (&[r0, r1, r2, r3], &[v0, v1, v2, v3]) in
                        r_chunks.iter().zip(v_chunks.iter())
                    {
                        dst_col[r0] -= v0;
                        dst_col[r1] -= v1;
                        dst_col[r2] -= v2;
                        dst_col[r3] -= v3;
                    }

                    for (&dst_r, &v) in r_rem.iter().zip(v_rem.iter()) {
                        dst_col[dst_r] -= v;
                    }
                }
            }
        }

        // 3. Factor diagonal panel L_11 with potrf and solve off-diagonal panel L_21 with trsm.
        let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
        let (mut l11, l21) = panel_view.split_at_rows(w)?;

        let opts_p = deterministic_gemm_options_for_shape(exec, gemm_opts, w, w, w);
        potrf::factor_in_place_with_options(
            l11.reborrow(),
            Side::Lower,
            potrf::HermitianDiagPolicy::ProjectReal,
            Executor::Seq,
            opts_p,
            kernel_stack,
        )
        .map_err(|e| e.map_pivot(|local_i| ctx.symbolic.perm()[c0 + local_i]))?;

        if h > 0 {
            let opts_t = deterministic_gemm_options_for_shape(exec, gemm_opts, h, w, w);
            trsm_validated_with_options(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                l11.as_view(),
                l21,
                Executor::Seq,
                opts_t,
                kernel_stack,
            )?;
        }

        let inv_dst = &mut snode_inv_diag[c0 - col_base..c1 - col_base];
        for c in 0..w {
            inv_dst[c] = safe_inv_real(panel_s[c * m + c].real());
        }
    }

    Ok(())
}

/// Recursively execute the supernode parallel fork-join plan for `SparseCholesky`.
#[allow(clippy::too_many_arguments)]
fn factor_snode_chol_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_s: usize,
    depth: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    snode_vals: &mut [T],
    snode_inv_diag: &mut [T::Real],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    match ctx.sn.snode_plan.nodes[node_idx] {
        SnodeTask::Seq { s_start, s_end } => factor_snode_chol_range(
            s_start,
            s_end,
            base_s,
            ctx,
            snode_vals,
            snode_inv_diag,
            exec,
            depth == 0,
            stack,
        ),
        SnodeTask::Fork {
            left,
            right,
            s_start,
            s_mid,
            s_sep,
            s_end,
        } => {
            if exec.lanes() <= 1 {
                return factor_snode_chol_range(
                    s_start,
                    s_end,
                    base_s,
                    ctx,
                    snode_vals,
                    snode_inv_diag,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            debug_assert_eq!(s_start, base_s);
            let col_base = ctx.sn.col_ptrs[s_start];
            let col_mid = ctx.sn.col_ptrs[s_mid] - col_base;
            let col_sep = ctx.sn.col_ptrs[s_sep] - col_base;
            let val_base = ctx.sn.val_ptrs[s_start];
            let val_mid = ctx.sn.val_ptrs[s_mid] - val_base;
            let val_sep = ctx.sn.val_ptrs[s_sep] - val_base;

            {
                let (inv_l, inv_rem) = snode_inv_diag.split_at_mut(col_mid);
                let (inv_r, _) = inv_rem.split_at_mut(col_sep - col_mid);
                let (vals_l, rem) = snode_vals.split_at_mut(val_mid);
                let (vals_r, _) = rem.split_at_mut(val_sep - val_mid);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| {
                        factor_snode_chol_node(left, s_start, depth + 1, ctx, vals_l, inv_l, el, sl)
                    },
                    |er, sr| {
                        factor_snode_chol_node(right, s_mid, depth + 1, ctx, vals_r, inv_r, er, sr)
                    },
                );
                res_l?;
                res_r?;
            }

            if s_sep < s_end {
                factor_snode_chol_range(
                    s_sep,
                    s_end,
                    base_s,
                    ctx,
                    snode_vals,
                    snode_inv_diag,
                    exec,
                    depth == 0,
                    stack,
                )?;
            }

            Ok(())
        }
    }
}

/// Factor a closed contiguous supernode range `[s_start..s_end)` of static `SparseLdlt`
/// (`L D L^H` with `1 × 1` real pivots), returning `Ok(false)` to request dynamic `2 × 2`
/// Bunch–Kaufman fallback if any pivot is zero, tiny, or produces unstable growth.
#[allow(clippy::too_many_arguments)]
fn factor_snode_ldlt_range<T: KernelScalar, I: SparseIndex>(
    s_start: usize,
    s_end: usize,
    base_s: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    d: &mut [T::Real],
    snode_vals: &mut [T],
    exec: Executor<'_>,
    allow_intra_par: bool,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    let sn = ctx.sn;
    let n = ctx.symbolic.nrows();
    let col_base = sn.col_ptrs[base_s];
    let val_base = sn.val_ptrs[base_s];
    let kernel_exec = if allow_intra_par { exec } else { Executor::Seq };
    let gemm_opts = deterministic_gemm_options(kernel_exec, allow_intra_par);

    let (mut row_map, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut rel_map, stack) = stack.make_with::<usize>(sn.max_panel_rows, |_| 0);
    let (mut upd_buf, stack) =
        stack.make_aligned_with::<T>(sn.max_upd_elems, LANE_ALIGN, |_| T::ZERO);
    let (mut a1_scaled, kernel_stack) =
        stack.make_aligned_with::<T>(sn.max_upd_a1_elems, LANE_ALIGN, |_| T::ZERO);

    let inv_sqrt_eps = KernelScalar::div_fast(T::Real::ONE, T::Real::EPSILON.sqrt());
    let indef_growth_limit = inv_sqrt_eps.min(T::Real::from_f64(1e4));
    let general_growth_limit = inv_sqrt_eps;

    for s in s_start..s_end {
        if s.is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let c0 = sn.col_ptrs[s];
        let c1 = sn.col_ptrs[s + 1];
        let w = c1 - c0;
        let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
        let m = s_rows.len();
        let h = m - w;

        let panel_start = sn.val_ptrs[s] - val_base;
        let panel_len = sn.val_ptrs[s + 1] - sn.val_ptrs[s];
        let (prev_vals, cur_and_after) = snode_vals.split_at_mut(panel_start);
        let panel_s = &mut cur_and_after[..panel_len];
        panel_s.fill(T::ZERO);

        let (prev_d, cur_and_after_d) = d.split_at_mut(c0 - col_base);
        let d_s = &mut cur_and_after_d[..w];

        // 1. Scatter pre-resolved lower-triangle input entries and validate diagonal Hermiticity.
        for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
            panel_s[entry.panel_offset] = gather_lower_entry_value(ctx.vals, entry);
        }

        let mut diag_scale = [T::Real::ZERO; MAX_SUPERNODE_WIDTH];
        for c in 0..w {
            let global_k = c0 + c;
            let b_kk = panel_s[c * m + c];
            let b_re_abs = b_kk.real().abs();
            if b_kk.imag() != T::Real::ZERO {
                let local_scale = ctx.local_a_scale[global_k].max(b_re_abs);
                let imag_tol = ctx.eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }
            panel_s[c * m + c] = T::from_real(b_kk.real());
            diag_scale[c] = ctx.max_diag_abs.max(b_re_abs);
        }

        // Populate O(1) CHOLMOD-style row map for off-diagonal rows of supernode `s`.
        let upds = &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]];
        if !upds.is_empty() && h > 0 {
            for (i, &r) in s_rows[w..m].iter().enumerate() {
                row_map[r] = w + i;
            }
        }

        // 2. Apply left-looking indefinite-safe BLAS-3 updates `A_s -= L_k * D_k * L_k^H`.
        for upd in upds {
            let k = upd.src_snode;
            let k_c0 = sn.col_ptrs[k];
            let w_k = sn.col_ptrs[k + 1] - k_c0;
            let k_rows = &sn.rows[sn.row_ptrs[k]..sn.row_ptrs[k + 1]];
            let m_k = k_rows.len();
            let p_start = upd.p_start;
            let p_end = upd.p_end;
            let r_top = p_end - p_start;
            let r_bot = m_k - p_end;
            let r_tot = m_k - p_start;

            let panel_k = &prev_vals[sn.val_ptrs[k] - val_base..sn.val_ptrs[k + 1] - val_base];
            let d_k = &prev_d[k_c0 - col_base..k_c0 + w_k - col_base];

            let a1_len = r_top * w_k;
            for p in 0..w_k {
                let dp = d_k[p];
                let src = &panel_k[p * m_k + p_start..p * m_k + p_end];
                let dst = &mut a1_scaled[p * r_top..(p + 1) * r_top];
                for (out, &v) in dst.iter_mut().zip(src.iter()) {
                    *out = v.scale(dp);
                }
            }

            let lk_view = MatrixView::from_col_major(panel_k, m_k, w_k)?;
            let a_all = lk_view.slice(p_start..m_k, 0..w_k)?;
            let a1_sc_view = MatrixView::from_col_major(&a1_scaled[..a1_len], r_top, w_k)?;

            if r_top == w && r_tot == m {
                {
                    let mut panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1_sc_view.transpose(),
                        Conj::Yes,
                        panel_view.reborrow(),
                        Accum::Add,
                        -T::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for c in 0..w {
                    let diag_re = panel_s[c * m + c].real();
                    if !diag_re.is_finite() {
                        return Ok(false);
                    }
                    diag_scale[c] = diag_scale[c].max(diag_re.abs());
                    panel_s[c * m + c] = T::from_real(diag_re);
                }
            } else {
                let upd_len = r_tot * r_top;
                {
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    gemm_conj_with_options(
                        a_all,
                        Conj::No,
                        a1_sc_view.transpose(),
                        Conj::Yes,
                        upd_view,
                        Accum::Replace,
                        T::ONE,
                        kernel_exec,
                        gemm_opts,
                        kernel_stack,
                    )?;
                }

                for (dst, &r_global) in rel_map[..r_top]
                    .iter_mut()
                    .zip(k_rows[p_start..p_end].iter())
                {
                    *dst = r_global - c0;
                }
                if r_bot > 0 {
                    for (dst, &r_global) in rel_map[r_top..r_tot]
                        .iter_mut()
                        .zip(k_rows[p_end..m_k].iter())
                    {
                        *dst = row_map[r_global];
                    }
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_s[dst_col_idx * m..(dst_col_idx + 1) * m];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    let upd_re = src_col[j].real();
                    let new_diag = dst_col[dst_col_idx].real() - upd_re;
                    if !new_diag.is_finite() {
                        return Ok(false);
                    }
                    diag_scale[dst_col_idx] = diag_scale[dst_col_idx].max(upd_re.abs());
                    dst_col[dst_col_idx] = T::from_real(new_diag);

                    for i in (j + 1)..r_tot {
                        dst_col[rel_map[i]] -= src_col[i];
                    }
                }
            }
        }

        // 3. Factor diagonal block L_11 * D_11 * L_11^H in place.
        for j in 0..w {
            let global_k = c0 + j;
            let dj = panel_s[j * m + j].real();
            let has_lower_coupling =
                ctx.symbolic.l_col_ptrs[global_k + 1] > ctx.symbolic.l_col_ptrs[global_k];

            let unstable_1x1 = !dj.is_finite()
                || dj == T::Real::ZERO
                || (has_lower_coupling && dj.abs() <= ctx.tiny_pivot_tol * diag_scale[j]);
            if unstable_1x1 {
                return Ok(false);
            }

            d_s[j] = dj;
            panel_s[j * m + j] = T::ONE;

            let dj_t = T::from_real(dj);
            let growth_cap = if dj < T::Real::ZERO {
                indef_growth_limit
            } else {
                general_growth_limit
            };

            for v in &mut panel_s[j * m + j + 1..j * m + w] {
                let l_ij = KernelScalar::div_fast(*v, dj_t);
                if !l_ij.is_finite() || l_ij.abs() > growth_cap {
                    return Ok(false);
                }
                *v = l_ij;
            }

            let (left_cols, right_cols) = panel_s.split_at_mut((j + 1) * m);
            let col_j = &left_cols[j * m..(j + 1) * m];

            for c_rel in 0..(w - j - 1) {
                let col = j + 1 + c_rel;
                let l_col_j = col_j[col];
                if l_col_j == T::ZERO {
                    continue;
                }

                let dst_col = &mut right_cols[c_rel * m..(c_rel + 1) * m];
                let upd_re = dj * l_col_j.abs_sq();
                let new_diag = dst_col[col].real() - upd_re;
                if !new_diag.is_finite() {
                    return Ok(false);
                }
                diag_scale[col] = diag_scale[col].max(upd_re.abs());
                dst_col[col] = T::from_real(new_diag);

                if col + 1 < w {
                    let neg_w_conj = -(l_col_j.scale(dj)).conj();
                    axpy_contiguous(neg_w_conj, &col_j[col + 1..w], &mut dst_col[col + 1..w])?;
                }
            }
        }

        // 4. Solve off-diagonal panel L_21 * D_11 * L_11^H = A_21 via trsm + D_11^{-1}.
        if h > 0 {
            {
                let panel_view = MatrixViewMut::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;
                match trsm_validated_with_options(
                    OpSide::Right,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::ConjTrans,
                    l11.as_view(),
                    l21,
                    Executor::Seq,
                    gemm_opts,
                    kernel_stack,
                ) {
                    Ok(()) => {}
                    Err(SolveError::OutOfRange | SolveError::NonFinite) => return Ok(false),
                    Err(e) => return Err(e),
                }
            }

            for (c, &dc) in d_s.iter().enumerate() {
                let dc_t = T::from_real(dc);
                let growth_cap = if dc < T::Real::ZERO {
                    indef_growth_limit
                } else {
                    general_growth_limit
                };
                let off_col = &mut panel_s[c * m + w..(c + 1) * m];
                for v in off_col.iter_mut() {
                    if *v == T::ZERO {
                        continue;
                    }
                    let q = KernelScalar::div_fast(*v, dc_t);
                    if !q.is_finite() || q.abs() > growth_cap {
                        return Ok(false);
                    }
                    *v = q;
                }
            }
        }
    }

    Ok(true)
}

/// Recursively execute the supernode parallel fork-join plan for static `SparseLdlt`.
#[allow(clippy::too_many_arguments)]
fn factor_snode_ldlt_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_s: usize,
    depth: usize,
    ctx: &SnodeFactorCtx<'_, T, I>,
    d: &mut [T::Real],
    snode_vals: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<bool, SolveError> {
    match ctx.sn.snode_plan.nodes[node_idx] {
        SnodeTask::Seq { s_start, s_end } => factor_snode_ldlt_range(
            s_start,
            s_end,
            base_s,
            ctx,
            d,
            snode_vals,
            exec,
            depth == 0,
            stack,
        ),
        SnodeTask::Fork {
            left,
            right,
            s_start,
            s_mid,
            s_sep,
            s_end,
        } => {
            if exec.lanes() <= 1 {
                return factor_snode_ldlt_range(
                    s_start,
                    s_end,
                    base_s,
                    ctx,
                    d,
                    snode_vals,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            debug_assert_eq!(s_start, base_s);
            let col_base = ctx.sn.col_ptrs[s_start];
            let col_mid = ctx.sn.col_ptrs[s_mid] - col_base;
            let col_sep = ctx.sn.col_ptrs[s_sep] - col_base;

            let val_base = ctx.sn.val_ptrs[s_start];
            let val_mid = ctx.sn.val_ptrs[s_mid] - val_base;
            let val_sep = ctx.sn.val_ptrs[s_sep] - val_base;

            {
                let (d_l, d_rem) = d.split_at_mut(col_mid);
                let (d_r, _) = d_rem.split_at_mut(col_sep - col_mid);

                let (vals_l, v_rem) = snode_vals.split_at_mut(val_mid);
                let (vals_r, _) = v_rem.split_at_mut(val_sep - val_mid);

                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| {
                        factor_snode_ldlt_node(left, s_start, depth + 1, ctx, d_l, vals_l, el, sl)
                    },
                    |er, sr| {
                        factor_snode_ldlt_node(right, s_mid, depth + 1, ctx, d_r, vals_r, er, sr)
                    },
                );
                let ok_l = res_l?;
                let ok_r = res_r?;
                if !ok_l || !ok_r {
                    return Ok(false);
                }
            }

            if s_sep < s_end {
                return factor_snode_ldlt_range(
                    s_sep,
                    s_end,
                    base_s,
                    ctx,
                    d,
                    snode_vals,
                    exec,
                    depth == 0,
                    stack,
                );
            }

            Ok(true)
        }
    }
}

#[inline]
fn solve_diag_div<T: KernelScalar>(num: T, denom: T) -> Result<T, SolveError> {
    if num == T::ZERO {
        if denom == T::ZERO {
            return Err(SolveError::singular(0));
        }

        return Ok(T::ZERO);
    }

    let q = KernelScalar::div_fast(num, denom);

    if q.is_finite() && q != T::ZERO {
        Ok(q)
    } else {
        gemmstone_core::checked_div_field(num, denom)
    }
}

#[inline(always)]
fn solve_diag_with_inv<T: KernelScalar>(
    num: T,
    denom: T,
    inv_diag: Option<T::Real>,
) -> Result<T, SolveError> {
    if let Some(inv_d) = inv_diag
        && inv_d != T::Real::ZERO
    {
        let q = num.scale(inv_d);

        if q.is_finite() && (q != T::ZERO || num == T::ZERO) {
            return Ok(q);
        }
    }

    solve_diag_div(num, denom)
}

/// Shared BLAS-2/3 supernodal forward/diagonal/backward solve for both `SparseCholesky`
/// (`d_opt = None`, non-unit `L`) and static `SparseLdlt` (`d_opt = Some(d)`, unit `L`).
///
/// Uses deterministic fixed-width `SUPERNODAL_SOLVE_RHS_BLK` column tiles so parallel multi-RHS
/// solves match `Executor::Seq` bit-for-bit with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn solve_supernodal_in_place<T: KernelScalar, I: SparseIndex>(
    symbolic: &SymbolicCholesky<I>,
    sn: &SupernodalSymbolic,
    snode_vals: &[T],
    snode_inv_diag: Option<&[T::Real]>,
    d_opt: Option<&[T::Real]>,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = symbolic.nrows();
    let nrhs = rhs.ncols();

    if exec.lanes() > 1 && nrhs > SUPERNODAL_SOLVE_RHS_BLK {
        let per_lane = SymbolicCholesky::<I>::supernodal_solve_tile_scratch_req::<T>(
            n,
            sn,
            SUPERNODAL_SOLVE_RHS_BLK,
        );
        if stack.can_hold(exec.fission_scratch_req(per_lane)) {
            let ntiles = nrhs.div_ceil(SUPERNODAL_SOLVE_RHS_BLK);
            let mid_col = (ntiles / 2) * SUPERNODAL_SOLVE_RHS_BLK;
            let (left_rhs, right_rhs) = rhs.reborrow().split_at_columns(mid_col)?;
            let (res_l, res_r) = exec.join(
                stack,
                |el, sl| {
                    solve_supernodal_in_place(
                        symbolic,
                        sn,
                        snode_vals,
                        snode_inv_diag,
                        d_opt,
                        left_rhs,
                        el,
                        sl,
                    )
                },
                |er, sr| {
                    solve_supernodal_in_place(
                        symbolic,
                        sn,
                        snode_vals,
                        snode_inv_diag,
                        d_opt,
                        right_rhs,
                        er,
                        sr,
                    )
                },
            );
            res_l?;
            return res_r;
        }
    }

    let blk = nrhs.min(SUPERNODAL_SOLVE_RHS_BLK);
    let (mut work, stack) = stack.make_aligned_with::<T>(n * blk, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp, kernel_stack) =
        stack.make_aligned_with::<T>(sn.max_offdiag_rows * blk, LANE_ALIGN, |_| T::ZERO);

    let perm = symbolic.perm();
    let num_snodes = sn.num_supernodes();
    let diag_mode = if d_opt.is_some() {
        Diag::Unit
    } else {
        Diag::NonUnit
    };
    let gemm_opts = deterministic_gemm_options(exec, false);

    for col0 in (0..nrhs).step_by(blk) {
        exec.check_cancelled()?;
        let bcols = blk.min(nrhs - col0);
        let work_slice = &mut work[..n * bcols];

        let unit_row_stride = rhs.layout().row_stride() == 1;

        for c in 0..bcols {
            let dst_col = &mut work_slice[c * n..(c + 1) * n];

            if unit_row_stride {
                let col_view = rhs.as_view().column(col0 + c)?;
                let col_slice = col_view.as_slice().expect("unit row stride");

                for (dst, &orig) in dst_col.iter_mut().zip(perm.iter()) {
                    *dst = col_slice[orig];
                }
            } else {
                for (k, &orig) in perm.iter().enumerate() {
                    dst_col[k] = rhs[(orig, col0 + c)];
                }
            }
        }

        // 1. Forward solve: L * Z = P * B.
        if bcols == 1 {
            let mut nan_check = T::ZERO;

            for s in 0..num_snodes {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
                let use_gemv = h >= 8 && w >= 4;

                let tmp_h = &mut tmp[..h];
                if h > 0 && !use_gemv && w > 1 {
                    tmp_h.fill(T::ZERO);
                }

                let x_s = &mut work_slice[c0..c1];
                let mut any_nz = false;

                for c in 0..w {
                    let col = &panel_s[c * m..(c + 1) * m];

                    if diag_mode == Diag::NonUnit {
                        let inv_d = snode_inv_diag.map(|arr| arr[c0 + c]);
                        x_s[c] = solve_diag_with_inv(x_s[c], col[c], inv_d)?;
                    } else if !x_s[c].is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    let xc = x_s[c];
                    if xc == T::ZERO {
                        continue;
                    }
                    any_nz = true;

                    let neg_xc = -xc;
                    let l11_tail = &col[c + 1..w];
                    let x_tail = &mut x_s[c + 1..w];

                    if l11_tail.len() >= 16 {
                        axpy_contiguous(neg_xc, l11_tail, x_tail)?;
                    } else {
                        for (dst, &lv) in x_tail.iter_mut().zip(l11_tail) {
                            *dst = Arithmetic::mul_add(neg_xc, lv, *dst);
                        }
                    }

                    if h > 0 && !use_gemv && w > 1 {
                        let l21_col = &col[w..m];

                        if h >= 16 {
                            axpy_contiguous(xc, l21_col, tmp_h)?;
                        } else {
                            for (dst, &lv) in tmp_h.iter_mut().zip(l21_col) {
                                *dst = Arithmetic::mul_add(xc, lv, *dst);
                            }
                        }
                    }
                }

                if h > 0 && any_nz {
                    if w == 1 {
                        let neg_x0 = -work_slice[c0];
                        for (&global_r, &lv) in s_rows[w..m].iter().zip(&panel_s[w..m]) {
                            let updated = Arithmetic::mul_add(neg_x0, lv, work_slice[global_r]);
                            nan_check += sticky_nan(updated);
                            work_slice[global_r] = updated;
                        }
                    } else {
                        if use_gemv {
                            let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                            let (_, l21) = panel_view.split_at_rows(w)?;
                            gemv(
                                l21,
                                ConjTrans::NoTrans,
                                gemmstone_core::VectorView::from_slice(&work_slice[c0..c1]),
                                VectorViewMut::from_slice(tmp_h),
                                Accum::Replace,
                                T::ONE,
                            )?;
                        }

                        for (&global_r, &tv) in s_rows[w..m].iter().zip(tmp_h.iter()) {
                            let updated = work_slice[global_r] - tv;
                            nan_check += sticky_nan(updated);
                            work_slice[global_r] = updated;
                        }
                    }
                }
            }

            if !nan_check.is_finite() {
                return Err(SolveError::OutOfRange);
            }
        } else {
            for s in 0..num_snodes {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
                let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;

                {
                    let mut x_s = MatrixViewMut::from_col_major(work_slice, n, bcols)?
                        .into_slice(c0..c1, 0..bcols)?;
                    trsm_validated_with_options(
                        OpSide::Left,
                        Side::Lower,
                        diag_mode,
                        ConjTrans::NoTrans,
                        l11,
                        x_s.reborrow(),
                        Executor::Seq,
                        gemm_opts,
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
        }

        // 2. Diagonal solve: D * Y = Z (SparseLdlt only).
        if let Some(d) = d_opt {
            for c in 0..bcols {
                let col_slice = &mut work_slice[c * n..(c + 1) * n];
                for (j, &dj) in d.iter().enumerate() {
                    col_slice[j] = solve_diag_div(col_slice[j], T::from_real(dj))?;
                }
            }
        }

        // 3. Backward solve: L^H * U = Z (or Y).
        if bcols == 1 {
            let mut non_finite = false;

            for s in (0..num_snodes).rev() {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];

                let use_gemv = h >= 8 && w >= 4;

                if h > 0 && w == 1 {
                    let mut sum = work_slice[c0];

                    if T::IS_REAL {
                        for (&lv, &global_r) in panel_s[w..m].iter().zip(s_rows[w..m].iter()) {
                            sum = Arithmetic::mul_add(-lv, work_slice[global_r], sum);
                        }
                    } else {
                        for (&lv, &global_r) in panel_s[w..m].iter().zip(s_rows[w..m].iter()) {
                            sum = Arithmetic::mul_add(-lv.conj(), work_slice[global_r], sum);
                        }
                    }

                    if diag_mode == Diag::NonUnit {
                        let d = if T::IS_REAL {
                            panel_s[0]
                        } else {
                            panel_s[0].conj()
                        };
                        let inv_d = snode_inv_diag.map(|arr| arr[c0]);
                        work_slice[c0] = solve_diag_with_inv(sum, d, inv_d)?;
                    } else {
                        non_finite |= !sum.is_finite();
                        work_slice[c0] = sum;
                    }

                    continue;
                }

                if h > 0 {
                    let tmp_h = &mut tmp[..h];
                    for (dst, &global_r) in tmp_h.iter_mut().zip(s_rows[w..m].iter()) {
                        *dst = work_slice[global_r];
                    }

                    if use_gemv {
                        let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                        let (_, l21) = panel_view.split_at_rows(w)?;
                        gemv(
                            l21,
                            ConjTrans::ConjTrans,
                            gemmstone_core::VectorView::from_slice(tmp_h),
                            VectorViewMut::from_slice(&mut work_slice[c0..c1]),
                            Accum::Add,
                            -T::ONE,
                        )?;
                    }
                }

                let x_s = &mut work_slice[c0..c1];
                let tmp_h = &tmp[..h];

                for c in (0..w).rev() {
                    let col = &panel_s[c * m..(c + 1) * m];
                    let mut sum = x_s[c];

                    if h > 0 && !use_gemv {
                        let l21_col = &col[w..m];

                        if T::IS_REAL {
                            for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                                sum = Arithmetic::mul_add(-lv, tv, sum);
                            }
                        } else {
                            for (&lv, &tv) in l21_col.iter().zip(tmp_h.iter()) {
                                sum = Arithmetic::mul_add(-lv.conj(), tv, sum);
                            }
                        }
                    }

                    let l11_tail = &col[c + 1..w];
                    let x_tail = &x_s[c + 1..w];

                    if T::IS_REAL {
                        for (&lv, &xv) in l11_tail.iter().zip(x_tail.iter()) {
                            sum = Arithmetic::mul_add(-lv, xv, sum);
                        }
                    } else {
                        for (&lv, &xv) in l11_tail.iter().zip(x_tail.iter()) {
                            sum = Arithmetic::mul_add(-lv.conj(), xv, sum);
                        }
                    }

                    if diag_mode == Diag::NonUnit {
                        let d = if T::IS_REAL { col[c] } else { col[c].conj() };
                        let inv_d = snode_inv_diag.map(|arr| arr[c0 + c]);
                        x_s[c] = solve_diag_with_inv(sum, d, inv_d)?;
                    } else {
                        non_finite |= !sum.is_finite();
                        x_s[c] = sum;
                    }
                }
            }

            if non_finite {
                return Err(SolveError::OutOfRange);
            }
        } else {
            for s in (0..num_snodes).rev() {
                if s.is_multiple_of(64) {
                    exec.check_cancelled()?;
                }

                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
                let m = s_rows.len();
                let h = m - w;
                let panel_s = &snode_vals[sn.val_ptrs[s]..sn.val_ptrs[s + 1]];
                let panel_view = MatrixView::from_col_major(panel_s, m, w)?;
                let (l11, l21) = panel_view.split_at_rows(w)?;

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

                trsm_validated_with_options(
                    OpSide::Left,
                    Side::Lower,
                    diag_mode,
                    ConjTrans::ConjTrans,
                    l11,
                    x_s,
                    Executor::Seq,
                    gemm_opts,
                    kernel_stack,
                )?;
            }
        }

        for c in 0..bcols {
            let src_col = &work_slice[c * n..(c + 1) * n];

            if unit_row_stride {
                let mut col_view = rhs.column_mut(col0 + c)?;
                let col_slice = col_view.as_mut_slice().expect("unit row stride");

                for (&orig, &v) in perm.iter().zip(src_col.iter()) {
                    col_slice[orig] = v;
                }
            } else {
                for (k, &orig) in perm.iter().enumerate() {
                    rhs[(orig, col0 + c)] = src_col[k];
                }
            }
        }
    }

    Ok(())
}

fn validate_input<T: KernelScalar, I: SparseIndex>(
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
    // A single stored triangle is sufficient. When both entries exist, check
    // Hermitian mirror agreement (allowing small floating-point stamping rounding
    // up to `64 * EPSILON * (|a| + |b|)`) before touching the previous factors.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;
    use gemmstone_core::MemBuffer;

    #[test]
    fn cholesky_and_ldlt_reject_silent_solution_underflow_with_out_of_range() {
        // A = diag(1e200, 1.0), b = [1e-200, 1.0] -> true x[0] = 1e-400 underflows to 0.0.
        let mut coo = Coo::<f64>::new(2, 2);
        coo.push(0, 0, 1e200);
        coo.push(1, 1, 1.0);
        let mat = coo.compile_csc().unwrap().0;
        let sym = SymbolicCholesky::from_matrix(mat.as_view()).unwrap();

        let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let chol = SparseCholesky::<f64>::factor(
            mat.as_view(),
            &sym,
            Executor::Seq,
            MemStack::new(&mut fbuf),
        )
        .unwrap();

        let mut sbuf = MemBuffer::new(sym.solve_scratch_req::<f64>(1, Executor::Seq));
        let mut rhs1 = [1e-200_f64, 1.0];
        assert_eq!(
            chol.solve_vec_in_place(
                &sym,
                VectorViewMut::from_slice(&mut rhs1),
                Executor::Seq,
                MemStack::new(&mut sbuf),
            ),
            Err(SolveError::OutOfRange)
        );

        let ldlt =
            SparseLdlt::<f64>::factor(mat.as_view(), &sym, Executor::Seq, MemStack::new(&mut fbuf))
                .unwrap();
        let mut rhs2 = [1e-200_f64, 1.0];
        assert_eq!(
            ldlt.solve_vec_in_place(
                &sym,
                VectorViewMut::from_slice(&mut rhs2),
                Executor::Seq,
                MemStack::new(&mut sbuf),
            ),
            Err(SolveError::OutOfRange)
        );
    }

    #[test]
    fn bk_fixed_pattern_refactor_reuses_pivots_without_repivoting_on_stokes() {
        let make_stokes = |visc: f64, div: f64| {
            let (nx, ny) = (20usize, 10usize);
            let m = nx * ny;
            let n = 3 * m;
            let total = n + m;
            let mut coo = Coo::<f64>::new(total, total);

            for field in 0..3 {
                let base = field * m;
                let boost = [0.15, 0.2, 1.5][field];
                for py in 0..ny {
                    for px in 0..nx {
                        let u = base + py * nx + px;
                        coo.push(u, u, visc * (4.0 + boost));
                        if px + 1 < nx {
                            coo.push(u, u + 1, -visc);
                            coo.push(u + 1, u, -visc);
                        }
                        if py + 1 < ny {
                            coo.push(u, u + nx, -visc);
                            coo.push(u + nx, u, -visc);
                        }
                    }
                }
            }

            let couple = -0.1 * visc;
            for cell in 0..m {
                coo.push(cell, 2 * m + cell, couple);
                coo.push(2 * m + cell, cell, couple);
                coo.push(m + cell, 2 * m + cell, couple);
                coo.push(2 * m + cell, m + cell, couple);
            }

            for py in 0..ny {
                for px in 0..nx {
                    let p = py * nx + px;
                    let dp = n + p;
                    coo.push(dp, p, div);
                    coo.push(p, dp, div);
                    if px > 0 {
                        coo.push(dp, p - 1, -div);
                        coo.push(p - 1, dp, -div);
                    }
                    coo.push(dp, m + p, div);
                    coo.push(m + p, dp, div);
                    if py > 0 {
                        coo.push(dp, m + p - nx, -div);
                        coo.push(m + p - nx, dp, -div);
                    }
                    coo.push(dp, 2 * m + p, 0.5 * div);
                    coo.push(2 * m + p, dp, 0.5 * div);
                }
            }

            coo.compile_csc().unwrap().0
        };

        let k1 = make_stokes(1.25, 1.0);
        let k2 = make_stokes(2.75, 1.4);
        let sym = SymbolicCholesky::analyze_indefinite(
            k1.pattern(),
            crate::CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();

        let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let mut ldlt =
            SparseLdlt::<f64>::factor(k1.as_view(), &sym, Executor::Seq, MemStack::new(&mut fbuf))
                .unwrap();
        assert!(ldlt.bk.is_some());

        let bk = ldlt.bk.as_mut().unwrap();
        let eps_imag_scale = f64::EPSILON * ((k1.nrows() * 16) as f64);
        let reused =
            refactor_bk_fixed_pattern(k2.values(), bk, eps_imag_scale, Executor::Seq).unwrap();
        assert!(
            reused,
            "expected refactor_bk_fixed_pattern to reuse exact BK pattern on updated 600+200 Stokes values"
        );
    }

    #[test]
    fn multifrontal_bk_outperforms_simplicial_bk_on_large_stokes_and_3d_helmholtz() {
        use cauldrun_scheduler::ThreadPool;
        use gemmstone_core::Complex64;
        use std::time::Instant;

        let build_stokes = |nx: usize, ny: usize| {
            let m = nx * ny;
            let n = 3 * m;
            let total = n + m;
            let visc = 1.25_f64;
            let div = 1.0_f64;
            let mut coo = Coo::<f64>::with_capacity(total, total, 12 * total);

            for field in 0..3usize {
                let base = field * m;
                let boost = [0.15, 0.2, 1.5][field];

                for py in 0..ny {
                    for px in 0..nx {
                        let u = base + py * nx + px;
                        coo.push(u, u, visc * (4.0 + boost));
                        if px + 1 < nx {
                            coo.push(u, u + 1, -visc);
                            coo.push(u + 1, u, -visc);
                        }
                        if py + 1 < ny {
                            coo.push(u, u + nx, -visc);
                            coo.push(u + nx, u, -visc);
                        }
                    }
                }
            }

            let couple = -0.1 * visc;
            for cell in 0..m {
                coo.push(cell, 2 * m + cell, couple);
                coo.push(2 * m + cell, cell, couple);
                coo.push(m + cell, 2 * m + cell, couple);
                coo.push(2 * m + cell, m + cell, couple);
            }

            for py in 0..ny {
                for px in 0..nx {
                    let p = py * nx + px;
                    let dp = n + p;
                    coo.push(dp, p, div);
                    coo.push(p, dp, div);
                    if px > 0 {
                        coo.push(dp, p - 1, -div);
                        coo.push(p - 1, dp, -div);
                    }
                    coo.push(dp, m + p, div);
                    coo.push(m + p, dp, div);
                    if py > 0 {
                        coo.push(dp, m + p - nx, -div);
                        coo.push(m + p - nx, dp, -div);
                    }
                    coo.push(dp, 2 * m + p, 0.5 * div);
                    coo.push(2 * m + p, dp, 0.5 * div);
                }
            }

            coo.compile_csc().unwrap().0
        };

        let pool = ThreadPool::new(4);
        let par_exec = pool.executor();

        // Use full benchmark sizes in `--release` and fast-but-supernodal sizes in debug builds.
        let (stokes_side, helm_side, min_2x2) = if cfg!(debug_assertions) {
            (16usize, 8usize, 100usize)
        } else {
            (32usize, 14usize, 500usize)
        };

        // Compare simplicial adjacency-list BK vs multifrontal BK (Seq & 4-thread) on Stokes.
        let k32 = build_stokes(stokes_side, stokes_side);
        let n32 = k32.nrows();
        let sym32 = SymbolicCholesky::analyze_indefinite(
            k32.pattern(),
            crate::CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        let eps32 = f64::EPSILON * ((n32 * 16) as f64);

        let mut bk_simp = DynamicBkFactor::empty(n32);
        let t_simp = Instant::now();
        factor_simplicial_bunch_kaufman_into(
            k32.values(),
            &sym32,
            eps32,
            Executor::Seq,
            &mut bk_simp,
        )
        .unwrap();
        let simp_ms = t_simp.elapsed().as_secs_f64() * 1e3;

        let mut bk_mf_seq = DynamicBkFactor::empty(n32);
        let t_mf_seq = Instant::now();
        factor_multifrontal_bk_into(k32.values(), &sym32, eps32, Executor::Seq, &mut bk_mf_seq)
            .unwrap();
        let mf_seq_ms = t_mf_seq.elapsed().as_secs_f64() * 1e3;

        let mut bk_mf_par = DynamicBkFactor::empty(n32);
        let t_mf_par = Instant::now();
        factor_multifrontal_bk_into(k32.values(), &sym32, eps32, par_exec, &mut bk_mf_par).unwrap();
        let mf_par_ms = t_mf_par.elapsed().as_secs_f64() * 1e3;

        assert_eq!(bk_mf_seq.num_2x2, bk_mf_par.num_2x2);
        assert!(bk_mf_seq.num_2x2 > min_2x2);

        let rhs = (0..n32)
            .map(|i| ((i as f64) * 0.17).sin() + 0.25)
            .collect::<Vec<_>>();
        let mut x_simp = rhs.clone();
        let mut x_seq = rhs.clone();
        let mut x_par = rhs.clone();
        let mut sbuf = MemBuffer::new(sym32.solve_scratch_req::<f64>(1, Executor::Seq));

        solve_bk_in_place(
            &bk_simp,
            n32,
            MatrixViewMut::from_col_major(&mut x_simp, n32, 1).unwrap(),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();
        solve_bk_in_place(
            &bk_mf_seq,
            n32,
            MatrixViewMut::from_col_major(&mut x_seq, n32, 1).unwrap(),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();
        solve_bk_in_place(
            &bk_mf_par,
            n32,
            MatrixViewMut::from_col_major(&mut x_par, n32, 1).unwrap(),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

        let x_norm = x_seq.iter().map(|v| v * v).sum::<f64>().sqrt();
        let diff_seq_par = x_seq
            .iter()
            .zip(&x_par)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / x_norm;
        let diff_seq_simp = x_seq
            .iter()
            .zip(&x_simp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / x_norm;
        assert!(diff_seq_par < 1e-13, "seq vs par drift: {diff_seq_par:e}");
        assert!(diff_seq_simp < 1e-12, "mf vs simp drift: {diff_seq_simp:e}");

        // 3D Complex64 zero-diagonal indefinite Helmholtz.
        let side = helm_side;
        let nh = side * side * side;
        let mut h_coo = Coo::<Complex64>::with_capacity(nh, nh, 7 * nh);

        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let u = (z * side + y) * side + x;
                    if !u.is_multiple_of(3) {
                        let d = if u.is_multiple_of(2) { 1.75 } else { -1.35 };
                        h_coo.push(u, u, Complex64::new(d, 0.0));
                    }
                    if x + 1 < side {
                        let g = Complex64::new(-1.0, 0.25);
                        h_coo.push(u, u + 1, g);
                        h_coo.push(u + 1, u, g.conj());
                    }
                    if y + 1 < side {
                        let g = Complex64::new(-1.0, -0.2);
                        h_coo.push(u, u + side, g);
                        h_coo.push(u + side, u, g.conj());
                    }
                    if z + 1 < side {
                        let g = Complex64::new(-1.0, 0.15);
                        h_coo.push(u, u + side * side, g);
                        h_coo.push(u + side * side, u, g.conj());
                    }
                }
            }
        }

        let (h_mat, _) = h_coo.compile_csc().unwrap();
        let sym_h = SymbolicCholesky::analyze_indefinite(
            h_mat.pattern(),
            crate::CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        let eps_h = f64::EPSILON * ((nh * 16) as f64);

        let mut bk_h_simp = DynamicBkFactor::empty(nh);
        let t_hs = Instant::now();
        factor_simplicial_bunch_kaufman_into(
            h_mat.values(),
            &sym_h,
            eps_h,
            Executor::Seq,
            &mut bk_h_simp,
        )
        .unwrap();
        let hs_ms = t_hs.elapsed().as_secs_f64() * 1e3;

        let mut bk_h_seq = DynamicBkFactor::empty(nh);
        let t_hm = Instant::now();
        factor_multifrontal_bk_into(h_mat.values(), &sym_h, eps_h, Executor::Seq, &mut bk_h_seq)
            .unwrap();
        let hm_seq_ms = t_hm.elapsed().as_secs_f64() * 1e3;

        let mut bk_h_par = DynamicBkFactor::empty(nh);
        let t_hp = Instant::now();
        factor_multifrontal_bk_into(h_mat.values(), &sym_h, eps_h, par_exec, &mut bk_h_par)
            .unwrap();
        let hm_par_ms = t_hp.elapsed().as_secs_f64() * 1e3;

        let rhs_h: Vec<Complex64> = (0..nh)
            .map(|i| Complex64::new(((i as f64) * 0.23).sin(), ((i as f64) * 0.37).cos()))
            .collect();
        let mut xh_simp = rhs_h.clone();
        let mut xh_mf = rhs_h.clone();
        let mut hsbuf = MemBuffer::new(sym_h.solve_scratch_req::<Complex64>(1, Executor::Seq));
        solve_bk_in_place(
            &bk_h_simp,
            nh,
            MatrixViewMut::from_col_major(&mut xh_simp, nh, 1).unwrap(),
            Executor::Seq,
            MemStack::new(&mut hsbuf),
        )
        .unwrap();
        solve_bk_in_place(
            &bk_h_seq,
            nh,
            MatrixViewMut::from_col_major(&mut xh_mf, nh, 1).unwrap(),
            Executor::Seq,
            MemStack::new(&mut hsbuf),
        )
        .unwrap();
        let berr_h_simp = crate::sparse_componentwise_backward_error_trans(
            h_mat.as_view(),
            ConjTrans::NoTrans,
            gemmstone_core::VectorView::from_slice(&rhs_h),
            gemmstone_core::VectorView::from_slice(&xh_simp),
        )
        .unwrap();
        let berr_h_mf = crate::sparse_componentwise_backward_error_trans(
            h_mat.as_view(),
            ConjTrans::NoTrans,
            gemmstone_core::VectorView::from_slice(&rhs_h),
            gemmstone_core::VectorView::from_slice(&xh_mf),
        )
        .unwrap();

        eprintln!(
            "[Wave2A {stokes_side}x{stokes_side} Stokes n={n32}] simp={simp_ms:.2}ms (nnz_L={}, 2x2={}) | mf_seq={mf_seq_ms:.2}ms ({:.1}x) | mf_par4={mf_par_ms:.2}ms ({:.1}x) (nnz_L={}, 2x2={})",
            bk_simp.l_values.len(),
            bk_simp.num_2x2,
            simp_ms / mf_seq_ms,
            simp_ms / mf_par_ms,
            bk_mf_seq.l_values.len(),
            bk_mf_seq.num_2x2,
        );
        eprintln!(
            "[Wave2A {side}x{side}x{side} C64 Helmholtz n={nh}] simp={hs_ms:.2}ms (nnz_L={}, 2x2={}, berr={berr_h_simp:.2e}) | mf_seq={hm_seq_ms:.2}ms ({:.1}x, berr={berr_h_mf:.2e}) | mf_par4={hm_par_ms:.2}ms ({:.1}x) (nnz_L={}, 2x2={})",
            bk_h_simp.l_values.len(),
            bk_h_simp.num_2x2,
            hs_ms / hm_seq_ms,
            hs_ms / hm_par_ms,
            bk_h_seq.l_values.len(),
            bk_h_seq.num_2x2,
        );

        #[cfg(not(debug_assertions))]
        {
            // Also compare 40x40 Stokes (n = 6,400) simplicial vs multifrontal (AMD & NestedDissection).
            let k40 = build_stokes(40, 40);
            let n40 = k40.nrows();
            let eps40 = f64::EPSILON * ((n40 * 16) as f64);

            for ord in [Ordering::Amd, Ordering::NestedDissection] {
                let sym40 = SymbolicCholesky::analyze_indefinite(
                    k40.pattern(),
                    crate::CholeskyOptions { ordering: ord },
                    Executor::Seq,
                    MemStack::new(&mut []),
                )
                .unwrap();

                let mut bk40_simp = DynamicBkFactor::empty(n40);
                let t_s40 = Instant::now();
                factor_simplicial_bunch_kaufman_into(
                    k40.values(),
                    &sym40,
                    eps40,
                    Executor::Seq,
                    &mut bk40_simp,
                )
                .unwrap();
                let s40_ms = t_s40.elapsed().as_secs_f64() * 1e3;

                let mut bk40_seq = DynamicBkFactor::empty(n40);
                let t_m40 = Instant::now();
                factor_multifrontal_bk_into(
                    k40.values(),
                    &sym40,
                    eps40,
                    Executor::Seq,
                    &mut bk40_seq,
                )
                .unwrap();
                let m40_seq_ms = t_m40.elapsed().as_secs_f64() * 1e3;

                let mut bk40_par = DynamicBkFactor::empty(n40);
                let t_p40 = Instant::now();
                factor_multifrontal_bk_into(k40.values(), &sym40, eps40, par_exec, &mut bk40_par)
                    .unwrap();
                let m40_par_ms = t_p40.elapsed().as_secs_f64() * 1e3;

                assert_eq!(bk40_seq.num_2x2, bk40_par.num_2x2);
                assert!(bk40_seq.num_2x2 > 500);

                eprintln!(
                    "[Wave2A 40x40 Stokes n={n40} {ord:?}] simp={s40_ms:.2}ms (nnz_L={}) | mf_seq={m40_seq_ms:.2}ms ({:.1}x) | mf_par4={m40_par_ms:.2}ms ({:.1}x) (nnz_L={}, 2x2={})",
                    bk40_simp.l_values.len(),
                    s40_ms / m40_seq_ms,
                    s40_ms / m40_par_ms,
                    bk40_seq.l_values.len(),
                    bk40_seq.num_2x2,
                );
            }
        }
    }
}
