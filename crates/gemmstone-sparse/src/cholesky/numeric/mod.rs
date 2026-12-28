//! Stages 2–4 (`factor`, zero-allocation `refactor`, and single/multi-RHS `solve_in_place`)
//! for [`SparseCholesky`] (`P A Pᵀ = L Lᴴ`) and [`SparseLdlt`] (`P A Pᵀ = L D Lᴴ`).

mod bk_factor;
mod bk_refactor;
mod ldlt;
mod simplicial;
mod solve;
mod supernodal;
#[cfg(test)]
mod tests;

pub(super) use bk_factor::is_stable_2x2_duff_reid;
pub(super) use bk_refactor::{DynamicBkFactor, LowerBkEntry};

use self::simplicial::{factor_chol_node, factor_chol_range};
use self::supernodal::{
    SnodeFactorCtx, extract_csc_from_supernodes_raw, factor_snode_chol_node,
    factor_snode_chol_range,
};
use crate::cholesky::symbolic::{
    LazyLRowIndices, NONE, PermutedUpperEntry, SupernodalSymbolic, SymbolicCholesky,
};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelPreference, KernelScalar, LANE_ALIGN, Magnitude, MemStack,
    One, SolveError, Zero,
};
use gemmstone_kernels::{GemmBackendPolicy, GemmDispatchOptions};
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
