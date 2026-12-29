//! Incremental rank-`k` Woodbury low-rank sparse updates over immutable base direct factors.
//!
//! [`WoodburySolver`] solves modified linear systems of the form
//! `A_mod = A + U * C * Vᴴ` where `A` is represented by any immutable [`Factorization`] (such as
//! [`crate::SparseLu`], [`crate::SparseCholesky`], or [`crate::SparseLdlt`]),
//! `U, V ∈ 𝔽^{n × k}`, and `C ∈ 𝔽^{k × k}`.
//!
//! The formulation never inverts `C`, so singular or zero coupling matrices (such as switches
//! toggled off or zeroed branch deltas) are handled without regularization. Precomputing
//! `W = A⁻¹ U` and `G = Vᴴ W` once allows subsequent coupling updates via
//! [`WoodburySolver::update_coupling`] and [`WoodburySolver::update_branch_deltas`] to run in
//! `O(k³)` time without re-factorizing `A` or re-solving `A⁻¹ U`. All three solve modes
//! (`NoTrans`, `Trans`, and `ConjTrans`) reuse the same `k × k` capacitance LU factorization.
#![forbid(unsafe_code)]

use gemmstone_core::{
    Arithmetic, ConjTrans, Executor, Factorization, Float, KernelScalar, LANE_ALIGN, Magnitude,
    MatrixView, MatrixViewMut, MemBuffer, MemStack, Preconditioner, ProductAccumulator, Scratch,
    SolveError, StackReq, StructureError, VectorView, VectorViewMut, Zero, checked_count,
};
use gemmstone_matrix::Mat;

/// A single circuit conductance or switch branch stamp for [`WoodburySolver::from_branch_updates`].
///
/// - Grounded branch (`pos = Some(p), neg = None` or `pos = None, neg = Some(q)`): stamps
///   `delta * e_p e_pᵀ`.
/// - Floating branch (`pos = Some(p), neg = Some(q)` with `p != q`): stamps
///   `delta * (e_p - e_q)(e_p - e_q)ᵀ`.
/// - Degenerate self-loop (`pos == neg`) or ground-to-ground (`None, None`) contributes zero.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WoodburyBranchUpdate<T> {
    /// Positive terminal node index, or `None` for the reference (ground) node.
    pub pos: Option<usize>,
    /// Negative terminal node index, or `None` for the reference (ground) node.
    pub neg: Option<usize>,
    /// Conductance, admittance, or switch delta stamped onto the branch (`0` turns the branch
    /// update off cleanly).
    pub delta: T,
}

impl<T> WoodburyBranchUpdate<T> {
    /// Create a branch update with explicit optional terminal indices and delta value.
    #[inline]
    pub const fn new(pos: Option<usize>, neg: Option<usize>, delta: T) -> Self {
        Self { pos, neg, delta }
    }

    /// Create a grounded branch update stamping `delta * e_node e_nodeᵀ`.
    #[inline]
    pub const fn grounded(node: usize, delta: T) -> Self {
        Self {
            pos: Some(node),
            neg: None,
            delta,
        }
    }

    /// Create a floating two-terminal branch update stamping `delta * (e_pos - e_neg)(e_pos - e_neg)ᵀ`.
    #[inline]
    pub const fn floating(pos: usize, neg: usize, delta: T) -> Self {
        Self {
            pos: Some(pos),
            neg: Some(neg),
            delta,
        }
    }
}

/// Low-rank Woodbury solver representing `A_mod = A + U * C * Vᴴ` over an immutable base
/// [`Factorization`] `B`.
///
/// Precomputes `W = A⁻¹ U ∈ 𝔽^{n × k}`, `G = Vᴴ W ∈ 𝔽^{k × k}`, and the partial-pivoting dense
/// LU factorization of the `k × k` capacitance matrix `M = I_k + C G`. Implements both
/// [`Factorization`] and [`Preconditioner`] across `NoTrans`, `Trans`, and `ConjTrans`.
#[derive(Clone, Debug)]
pub struct WoodburySolver<T: KernelScalar, B> {
    base: B,
    n: usize,
    k: usize,
    /// Column-major `n × k` basis matrix `U`.
    u: Vec<T>,
    /// Column-major `n × k` basis matrix `V`.
    v: Vec<T>,
    /// Column-major `n × k` precomputed factor `W = A⁻¹ U`.
    w: Vec<T>,
    /// Column-major `k × k` coupling matrix `C`.
    c: Vec<T>,
    /// Column-major `k × k` Gram matrix `G = Vᴴ W`.
    vh_w: Vec<T>,
    /// Column-major `k × k` partial-pivoting LU factors of `M = I_k + C G`.
    cap_lu: Vec<T>,
    /// Row pivot table for `P * M = L * U`.
    cap_piv: Vec<usize>,
}

impl<T: KernelScalar, B> WoodburySolver<T, B> {
    /// Dimension `n` of the linear system.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Update rank `k` (`u.ncols()`).
    #[inline]
    pub fn rank(&self) -> usize {
        self.k
    }

    /// Borrow the immutable base factorization `A`.
    #[inline]
    pub fn base(&self) -> &B {
        &self.base
    }

    /// Consume the Woodbury wrapper and recover the underlying base factorization `A`.
    #[inline]
    pub fn into_base(self) -> B {
        self.base
    }
}

impl<T: KernelScalar, B: Factorization<T>> WoodburySolver<T, B> {
    /// Construct a Woodbury solver for `A_mod = A + U * C * Vᴴ` over `base`.
    ///
    /// Computes `W = A⁻¹ U` in a single multi-RHS solve against `base`, forms `G = Vᴴ W`, and
    /// factors the `k × k` capacitance matrix `M = I_k + C G`. When `k == 0`, constructs a
    /// zero-overhead pass-through wrapper around `base`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `u`, `c`, or `v` have incompatible dimensions,
    /// [`SolveError::Shape`] if `n * k` or `k * k` overflows layout limits,
    /// [`SolveError::NonFinite`] if `u`, `c`, or `v` contains NaN or infinity,
    /// [`SolveError::singular`] if the capacitance matrix `I_k + C Vᴴ A⁻¹ U` is singular, or
    /// propagates any [`SolveError`] from solving `A W = U` against `base`.
    pub fn new(
        base: B,
        u: MatrixView<'_, T>,
        c: MatrixView<'_, T>,
        v: MatrixView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        let n = base.dim();
        let k = u.ncols();

        if u.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, k),
                actual: u.shape(),
            });
        }

        if v.shape() != (n, k) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, k),
                actual: v.shape(),
            });
        }

        if c.shape() != (k, k) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, k),
                actual: c.shape(),
            });
        }

        if k == 0 {
            return Ok(Self {
                base,
                n,
                k: 0,
                u: Vec::new(),
                v: Vec::new(),
                w: Vec::new(),
                c: Vec::new(),
                vh_w: Vec::new(),
                cap_lu: Vec::new(),
                cap_piv: Vec::new(),
            });
        }

        let nk = checked_count(n, k)?;
        let kk = checked_count(k, k)?;

        let u_col = copy_view_col_major_finite(u, nk)?;
        let v_col = copy_view_col_major_finite(v, nk)?;
        let c_col = copy_view_col_major_finite(c, kk)?;

        Self::from_col_major(base, n, k, u_col, c_col, v_col, exec)
    }

    /// Construct a Woodbury solver for `A_mod = A + U * Vᴴ` (identity coupling `C = I_k`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `u` or `v` have incompatible dimensions,
    /// [`SolveError::Shape`] if `n * k` or `k * k` overflows layout limits,
    /// [`SolveError::NonFinite`] if `u` or `v` contains NaN or infinity,
    /// [`SolveError::singular`] if `I_k + Vᴴ A⁻¹ U` is singular, or propagates any [`SolveError`]
    /// from solving `A W = U` against `base`.
    pub fn new_identity(
        base: B,
        u: MatrixView<'_, T>,
        v: MatrixView<'_, T>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let k = u.ncols();
        let eye = Mat::<T>::try_identity(k)?;
        Self::new(base, u, eye.view(), v, exec)
    }

    /// Construct a Woodbury solver for a set of grounded or floating branch conductance / switch
    /// updates over `base`.
    ///
    /// Each entry in `updates` contributes a rank-1 branch stamp (`delta * (e_p - e_q)(e_p - e_q)ᵀ`,
    /// or `delta * e_p e_pᵀ` when grounded). Subsequent switch toggles or conductance sweeps over
    /// the same branch topology can be applied in `O(k³)` via [`Self::update_branch_deltas`]
    /// without re-solving `A⁻¹ U`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::Structure`]
    /// wrapping [`StructureError::IndexOutOfBounds`] if any terminal index is `>= base.dim()`,
    /// [`SolveError::Shape`] if `n * k` or `k * k` overflows layout limits,
    /// [`SolveError::NonFinite`] if any branch delta is NaN or infinity,
    /// [`SolveError::singular`] if the resulting capacitance matrix is singular, or propagates
    /// any [`SolveError`] from solving `A W = U` against `base`.
    pub fn from_branch_updates(
        base: B,
        updates: &[WoodburyBranchUpdate<T>],
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        let n = base.dim();
        let k = updates.len();

        if k == 0 {
            return Ok(Self {
                base,
                n,
                k: 0,
                u: Vec::new(),
                v: Vec::new(),
                w: Vec::new(),
                c: Vec::new(),
                vh_w: Vec::new(),
                cap_lu: Vec::new(),
                cap_piv: Vec::new(),
            });
        }

        let nk = checked_count(n, k)?;
        let kk = checked_count(k, k)?;

        let mut u_col = vec![T::ZERO; nk];
        let mut c_col = vec![T::ZERO; kk];

        for (col, upd) in updates.iter().enumerate() {
            if !upd.delta.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if let Some(p) = upd.pos
                && p >= n
            {
                return Err(StructureError::IndexOutOfBounds { index: p, bound: n }.into());
            }

            if let Some(q) = upd.neg
                && q >= n
            {
                return Err(StructureError::IndexOutOfBounds { index: q, bound: n }.into());
            }

            c_col[col * k + col] = upd.delta;

            match (upd.pos, upd.neg) {
                (Some(p), Some(q)) if p == q => {}
                (Some(p), Some(q)) => {
                    u_col[col * n + p] = T::ONE;
                    u_col[col * n + q] = -T::ONE;
                }
                (Some(p), None) => {
                    u_col[col * n + p] = T::ONE;
                }
                (None, Some(q)) => {
                    u_col[col * n + q] = -T::ONE;
                }
                (None, None) => {}
            }
        }

        let v_col = u_col.clone();
        Self::from_col_major(base, n, k, u_col, c_col, v_col, exec)
    }

    fn from_col_major(
        base: B,
        n: usize,
        k: usize,
        u: Vec<T>,
        c: Vec<T>,
        v: Vec<T>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let mut w = u.clone();

        if n > 0 {
            let req = base.solve_scratch_req(k, exec);
            let mut buf = MemBuffer::new(req);
            base.solve_with_scratch(
                MatrixViewMut::from_col_major(&mut w, n, k)?,
                ConjTrans::NoTrans,
                exec,
                Scratch::Growable(&mut buf),
            )?;
        }

        let vh_w = compute_vh_w(n, k, &v, &w)?;

        let mut cap_lu = vec![T::ZERO; k * k];
        let mut cap_piv = vec![0usize; k];
        form_and_factor_capacitance(k, &c, &vh_w, &mut cap_lu, &mut cap_piv)?;

        Ok(Self {
            base,
            n,
            k,
            u,
            v,
            w,
            c,
            vh_w,
            cap_lu,
            cap_piv,
        })
    }

    /// Borrow the precomputed `k × k` transfer matrix `K = Vᴴ A⁻¹ U`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if forming a view fails (never fails for valid instances).
    #[inline]
    pub fn transfer_matrix(&self) -> Result<MatrixView<'_, T>, SolveError> {
        MatrixView::from_col_major(&self.vh_w, self.k, self.k).map_err(SolveError::from)
    }

    /// Compute the inverse-free singularity-safe Woodbury perturbation operator
    /// `M = (I_k + Δ K)⁻¹ Δ` (`k × k`, where `Δ = C` and `K = Vᴴ A⁻¹ U`), which satisfies
    /// `(A + U Δ Vᴴ)⁻¹ = A⁻¹ - W M Vᴴ A⁻¹` without ever inverting `Δ`.
    ///
    /// Works seamlessly when `Δ` is singular or identically zero (for example, pure reactive
    /// `Δ = j ω ΔC` at `ω = 0`, where `M = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if allocating the output fails, or [`SolveError::OutOfRange`]
    /// if solving `(I_k + Δ K) M = Δ` overflows.
    pub fn perturbation_operator(&self) -> Result<Mat<T>, SolveError> {
        let mut out = Mat::<T>::try_zeros(self.k, self.k)?;
        self.perturbation_operator_into(out.view_mut())?;
        Ok(out)
    }

    /// Compute the inverse-free singularity-safe Woodbury perturbation operator
    /// `M = (I_k + Δ K)⁻¹ Δ` directly into caller-owned `out` (`k × k`) with **zero heap
    /// allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `out.shape() != (self.rank(), self.rank())`,
    /// or [`SolveError::OutOfRange`] on arithmetic overflow.
    pub fn perturbation_operator_into(
        &self,
        mut out: MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        let k = self.k;

        if out.shape() != (k, k) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, k),
                actual: out.shape(),
            });
        }

        if k == 0 {
            return Ok(());
        }

        // Solve `(I_k + Δ K) m_col = Δ[:, col]` column-by-column directly in place using `out`
        // when column-major contiguous, or a small stack slice otherwise.
        let mut col_buf = [T::ZERO; 32];

        for col in 0..k {
            if k <= col_buf.len() {
                for (r, slot) in col_buf.iter_mut().enumerate().take(k) {
                    *slot = self.c[col * k + r];
                }

                solve_dense_lu_col(
                    k,
                    &self.cap_lu,
                    &self.cap_piv,
                    ConjTrans::NoTrans,
                    &mut col_buf[..k],
                )?;

                for (r, &val) in col_buf.iter().enumerate().take(k) {
                    out[(r, col)] = val;
                }
            } else {
                let mut tmp = vec![T::ZERO; k];
                tmp.copy_from_slice(&self.c[col * k..(col + 1) * k]);
                solve_dense_lu_col(k, &self.cap_lu, &self.cap_piv, ConjTrans::NoTrans, &mut tmp)?;

                for (r, &val) in tmp.iter().enumerate() {
                    out[(r, col)] = val;
                }
            }
        }

        Ok(())
    }

    /// Transient scratch required by [`Self::update_perturbation_in_place`] for zero-allocation
    /// atomic singularity-safe perturbation updates.
    #[inline]
    pub fn update_perturbation_scratch_req(&self) -> StackReq {
        if self.k == 0 {
            return StackReq::EMPTY;
        }

        let kk = self.k.saturating_mul(self.k);
        StackReq::new_aligned::<T>(kk, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(kk, LANE_ALIGN))
            .and(StackReq::new::<usize>(self.k))
    }

    /// Atomically update the perturbation matrix `Δ` (`C <- delta`) and re-factor the inverse-free
    /// capacitance operator `I_k + Δ K` in place using caller-provided `stack` (**zero heap
    /// allocations**), handling singular or zero `Δ` cleanly without inverting `Δ`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `delta.shape() != (self.rank(), self.rank())`,
    /// [`SolveError::NonFinite`] if `delta` contains non-finite values, [`SolveError::singular`]
    /// if `I_k + Δ K` is singular (preserving prior state atomically), or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn update_perturbation_in_place(
        &mut self,
        delta: MatrixView<'_, T>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let k = self.k;

        if delta.shape() != (k, k) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, k),
                actual: delta.shape(),
            });
        }

        if k == 0 {
            return Ok(());
        }

        let kk = k * k;
        let (mut new_c, stack) = stack.make_aligned_with::<T>(kk, LANE_ALIGN, |_| T::ZERO);
        let (mut new_lu, stack) = stack.make_aligned_with::<T>(kk, LANE_ALIGN, |_| T::ZERO);
        let (mut new_piv, _) = stack.make_with::<usize>(k, |_| 0usize);

        for col in 0..k {
            for row in 0..k {
                let v = delta[(row, col)];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                new_c[col * k + row] = v;
            }
        }

        form_and_factor_capacitance(k, &new_c, &self.vh_w, &mut new_lu, &mut new_piv)?;

        self.c.copy_from_slice(&new_c);
        self.cap_lu.copy_from_slice(&new_lu);
        self.cap_piv.copy_from_slice(&new_piv);

        Ok(())
    }

    /// Replace the `k × k` coupling matrix `C` in `O(k³)` time without re-solving `W = A⁻¹ U`.
    ///
    /// Reuses the cached `G = Vᴴ W` product and atomically updates the capacitance factorization
    /// `M = I_k + C G` only if the new coupling succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `c.shape() != (self.rank(), self.rank())`,
    /// [`SolveError::NonFinite`] if `c` contains NaN or infinity, [`SolveError::singular`] if the
    /// updated capacitance matrix `I_k + C G` is singular, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn update_coupling(&mut self, c: MatrixView<'_, T>) -> Result<(), SolveError> {
        let k = self.k;

        if c.shape() != (k, k) {
            return Err(SolveError::DimensionMismatch {
                expected: (k, k),
                actual: c.shape(),
            });
        }

        if k == 0 {
            return Ok(());
        }

        let new_c = copy_view_col_major_finite(c, k * k)?;
        let mut new_lu = vec![T::ZERO; k * k];
        let mut new_piv = vec![0usize; k];
        form_and_factor_capacitance(k, &new_c, &self.vh_w, &mut new_lu, &mut new_piv)?;

        self.c = new_c;
        self.cap_lu = new_lu;
        self.cap_piv = new_piv;

        Ok(())
    }

    /// Replace the diagonal coupling entries `C = diag(deltas)` in `O(k³)` time without
    /// re-solving `W = A⁻¹ U`.
    ///
    /// Ideal for switch state toggles (including setting individual deltas to `0`) and parameter
    /// sweeps on a solver created with [`Self::from_branch_updates`]. Atomically preserves the
    /// prior factorization if the update fails.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `deltas.len() != self.rank()`,
    /// [`SolveError::NonFinite`] if any delta is NaN or infinity, [`SolveError::singular`] if the
    /// updated capacitance matrix is singular, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn update_branch_deltas(&mut self, deltas: &[T]) -> Result<(), SolveError> {
        let k = self.k;

        if deltas.len() != k {
            return Err(SolveError::DimensionMismatch {
                expected: (k, 1),
                actual: (deltas.len(), 1),
            });
        }

        if k == 0 {
            return Ok(());
        }

        for &d in deltas {
            if !d.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut new_c = vec![T::ZERO; k * k];
        for (i, &d) in deltas.iter().enumerate() {
            new_c[i * k + i] = d;
        }

        let mut new_lu = vec![T::ZERO; k * k];
        let mut new_piv = vec![0usize; k];
        form_and_factor_capacitance_diag(k, deltas, &self.vh_w, &mut new_lu, &mut new_piv)?;

        self.c = new_c;
        self.cap_lu = new_lu;
        self.cap_piv = new_piv;

        Ok(())
    }

    /// Transient scratch required by [`Self::solve_in_place`] for `nrhs` right-hand sides across
    /// `NoTrans`, `Trans`, and `ConjTrans`.
    pub fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if self.n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let base_req = self.base.solve_scratch_req(nrhs, exec);
        if self.k == 0 {
            return base_req;
        }

        let corr_req = StackReq::new_aligned::<T>(self.n.saturating_mul(nrhs), LANE_ALIGN);
        let k_req = StackReq::new_aligned::<T>(self.k, LANE_ALIGN);
        let small_req = k_req.and(k_req);

        corr_req.and(base_req.or(small_req))
    }

    /// Solve `(A + U C Vᴴ) X = rhs` for a dense matrix of right-hand sides.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::Shape`] if allocating the result fails, [`SolveError::NonFinite`] if `rhs`
    /// contains NaN or infinity, [`SolveError::OutOfRange`] on numeric overflow, or propagates
    /// any [`SolveError`] from the base factorization solve.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        self.solve_trans(rhs, ConjTrans::NoTrans)
    }

    /// Solve `op(A + U C Vᴴ) X = rhs` (`NoTrans`, `Trans`, or `ConjTrans`) for a dense matrix of
    /// right-hand sides.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::Shape`] if allocating the result fails, [`SolveError::NonFinite`] if `rhs`
    /// contains NaN or infinity, [`SolveError::OutOfRange`] on numeric overflow, or propagates
    /// any [`SolveError`] from the base factorization solve.
    pub fn solve_trans(
        &self,
        rhs: MatrixView<'_, T>,
        mode: ConjTrans,
    ) -> Result<Mat<T>, SolveError> {
        gemmstone_matrix::solve::solve_trans(self, mode, rhs)
    }

    /// Solve `(A + U C Vᴴ) x = rhs` for a single contiguous right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, [`SolveError::OutOfRange`] on
    /// numeric overflow, or propagates any [`SolveError`] from the base factorization solve.
    pub fn solve_vec(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        self.solve_vec_trans(rhs, ConjTrans::NoTrans)
    }

    /// Solve `op(A + U C Vᴴ) x = rhs` (`NoTrans`, `Trans`, or `ConjTrans`) for a single
    /// contiguous right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, [`SolveError::OutOfRange`] on
    /// numeric overflow, or propagates any [`SolveError`] from the base factorization solve.
    pub fn solve_vec_trans(&self, rhs: &[T], mode: ConjTrans) -> Result<Vec<T>, SolveError> {
        if rhs.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (rhs.len(), 1),
            });
        }

        let mut out = rhs.to_vec();
        let mut buf = MemBuffer::new(self.solve_scratch_req(1, Executor::Seq));
        self.solve_in_place(
            VectorViewMut::from_slice(&mut out).into_matrix(),
            mode,
            Executor::Seq,
            &mut buf,
        )?;

        Ok(out)
    }

    /// Solve `op(A + U C Vᴴ) X = rhs` in place with caller-provided scratch and zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_scratch_req`], [`SolveError::NonFinite`] if `rhs` contains NaN or infinity,
    /// [`SolveError::OutOfRange`] on numeric overflow, or propagates any [`SolveError`] from the
    /// base factorization solve.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs, mode, exec, scratch.into())
    }
}

impl<T: KernelScalar, B: Factorization<T>> Factorization<T> for WoodburySolver<T, B> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        WoodburySolver::solve_scratch_req(self, nrhs, exec)
    }

    fn solve_with_scratch(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.n;
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        if self.k == 0 {
            return self.base.solve_with_scratch(rhs, mode, exec, scratch);
        }

        for col in 0..nrhs {
            for row in 0..n {
                if !rhs[(row, col)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let k = self.k;
        let stack = scratch.try_as_stack(self.solve_scratch_req(nrhs, exec))?;

        // Step 1: Y = op(A)^{-1} B directly in place inside `rhs`.
        self.base
            .solve_with_scratch(rhs.reborrow(), mode, exec, Scratch::Fixed(stack))?;

        match mode {
            ConjTrans::NoTrans => {
                let (mut s_buf, stack) = stack.make_aligned_with::<T>(k, LANE_ALIGN, |_| T::ZERO);
                let (mut t_buf, _) = stack.make_aligned_with::<T>(k, LANE_ALIGN, |_| T::ZERO);

                for col in 0..nrhs {
                    exec.check_cancelled()?;

                    // s = V^H * y_col
                    for (p, s_slot) in s_buf.iter_mut().enumerate() {
                        let v_col = &self.v[p * n..(p + 1) * n];
                        let mut acc = ProductAccumulator::<T>::new();

                        for (r, &vrp) in v_col.iter().enumerate() {
                            acc.add_product(vrp.conj(), rhs[(r, col)]);
                        }

                        let val = acc.rounded();
                        if !val.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        *s_slot = val;
                    }

                    // t = C * s
                    for (i, t_slot) in t_buf.iter_mut().enumerate() {
                        let mut acc = ProductAccumulator::<T>::new();

                        for (p, &sp) in s_buf.iter().enumerate() {
                            acc.add_product(self.c[p * k + i], sp);
                        }

                        let val = acc.rounded();
                        if !val.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        *t_slot = val;
                    }

                    // Solve M * z = t in place inside `t_buf`.
                    solve_dense_lu_col(
                        k,
                        &self.cap_lu,
                        &self.cap_piv,
                        ConjTrans::NoTrans,
                        &mut t_buf,
                    )?;

                    // x_col = y_col - W * z
                    for r in 0..n {
                        let mut acc = ProductAccumulator::<T>::new();
                        acc.add_term(rhs[(r, col)]);

                        for (p, &zp) in t_buf.iter().enumerate() {
                            acc.add_product(-self.w[p * n + r], zp);
                        }

                        let val = acc.rounded();
                        if !val.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        rhs[(r, col)] = val;
                    }
                }
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                let conj = mode == ConjTrans::ConjTrans;
                let (mut corr, rem_stack) =
                    stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);

                {
                    let (mut t_buf, sub_stack) =
                        rem_stack.make_aligned_with::<T>(k, LANE_ALIGN, |_| T::ZERO);
                    let (mut q_buf, _) =
                        sub_stack.make_aligned_with::<T>(k, LANE_ALIGN, |_| T::ZERO);

                    for col in 0..nrhs {
                        exec.check_cancelled()?;

                        // Trans:     t = U^T * y_col
                        // ConjTrans: t = U^H * y_col
                        for (p, t_slot) in t_buf.iter_mut().enumerate() {
                            let u_col = &self.u[p * n..(p + 1) * n];
                            let mut acc = ProductAccumulator::<T>::new();

                            for (r, &urp) in u_col.iter().enumerate() {
                                let coeff = if conj { urp.conj() } else { urp };
                                acc.add_product(coeff, rhs[(r, col)]);
                            }

                            let val = acc.rounded();
                            if !val.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                            *t_slot = val;
                        }

                        // Solve M^T * z = t (Trans) or M^H * z = t (ConjTrans) in place.
                        solve_dense_lu_col(k, &self.cap_lu, &self.cap_piv, mode, &mut t_buf)?;

                        // Trans:     q = C^T * z
                        // ConjTrans: q = C^H * z
                        for (p, q_slot) in q_buf.iter_mut().enumerate() {
                            let c_col = &self.c[p * k..(p + 1) * k];
                            let mut acc = ProductAccumulator::<T>::new();

                            for (i, &cip) in c_col.iter().enumerate() {
                                let coeff = if conj { cip.conj() } else { cip };
                                acc.add_product(coeff, t_buf[i]);
                            }

                            let val = acc.rounded();
                            if !val.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                            *q_slot = val;
                        }

                        // Trans:     w_col = conj(V) * q
                        // ConjTrans: w_col = V * q
                        let corr_col = &mut corr[col * n..(col + 1) * n];
                        for (r, dst) in corr_col.iter_mut().enumerate() {
                            let mut acc = ProductAccumulator::<T>::new();

                            for (p, &qp) in q_buf.iter().enumerate() {
                                let vrp = self.v[p * n + r];
                                let coeff = if conj { vrp } else { vrp.conj() };
                                acc.add_product(coeff, qp);
                            }

                            let val = acc.rounded();
                            if !val.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                            *dst = val;
                        }
                    }
                }

                // Step 3: Solve op(A) * Delta = W_rhs in one multi-RHS call.
                self.base.solve_with_scratch(
                    MatrixViewMut::from_col_major(&mut corr, n, nrhs)?,
                    mode,
                    exec,
                    Scratch::Fixed(rem_stack),
                )?;

                // Step 4: X = Y - Delta.
                for col in 0..nrhs {
                    let corr_col = &corr[col * n..(col + 1) * n];
                    for (r, &delta) in corr_col.iter().enumerate() {
                        let val = rhs[(r, col)] - delta;
                        if !val.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        rhs[(r, col)] = val;
                    }
                }
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar, B: Factorization<T>> Preconditioner<T> for WoodburySolver<T, B> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.solve_scratch_req(1, exec)
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.solve_scratch_req(nrhs, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let expected = (self.n, r.ncols());

        for actual in [r.shape(), z.shape()] {
            if actual != expected {
                return Err(SolveError::DimensionMismatch { expected, actual });
            }
        }

        let mut scratch = Scratch::Fixed(stack);
        scratch.try_as_stack(self.solve_scratch_req(r.ncols(), exec))?;
        z.copy_from(r)?;
        self.solve_with_scratch(z, trans, exec, scratch)
    }
}

fn copy_view_col_major_finite<T: KernelScalar>(
    view: MatrixView<'_, T>,
    len: usize,
) -> Result<Vec<T>, SolveError> {
    let (nrows, ncols) = view.shape();
    let mut out = Vec::with_capacity(len);

    for col in 0..ncols {
        for row in 0..nrows {
            let v = view[(row, col)];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            out.push(v);
        }
    }

    Ok(out)
}

fn compute_vh_w<T: KernelScalar>(
    n: usize,
    k: usize,
    v: &[T],
    w: &[T],
) -> Result<Vec<T>, SolveError> {
    let mut g = vec![T::ZERO; k * k];

    for col in 0..k {
        let w_col = &w[col * n..(col + 1) * n];

        for row in 0..k {
            let v_col = &v[row * n..(row + 1) * n];
            let mut acc = ProductAccumulator::<T>::new();

            for (&vr, &wr) in v_col.iter().zip(w_col) {
                acc.add_product(vr.conj(), wr);
            }

            let val = acc.rounded();
            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            g[col * k + row] = val;
        }
    }

    Ok(g)
}

fn form_and_factor_capacitance<T: KernelScalar>(
    k: usize,
    c: &[T],
    vh_w: &[T],
    cap_lu: &mut [T],
    cap_piv: &mut [usize],
) -> Result<(), SolveError> {
    for col in 0..k {
        let g_col = &vh_w[col * k..(col + 1) * k];

        for row in 0..k {
            let mut acc = ProductAccumulator::<T>::new();
            if row == col {
                acc.add_term(T::ONE);
            }

            for (p, &gp) in g_col.iter().enumerate() {
                acc.add_product(c[p * k + row], gp);
            }

            let val = acc.rounded();
            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            cap_lu[col * k + row] = val;
        }
    }

    factor_dense_lu(k, cap_lu, cap_piv)
}

fn form_and_factor_capacitance_diag<T: KernelScalar>(
    k: usize,
    deltas: &[T],
    vh_w: &[T],
    cap_lu: &mut [T],
    cap_piv: &mut [usize],
) -> Result<(), SolveError> {
    for col in 0..k {
        let g_col = &vh_w[col * k..(col + 1) * k];

        for (row, &delta) in deltas.iter().enumerate() {
            let base = if row == col { T::ONE } else { T::ZERO };
            let val = Arithmetic::mul_add(delta, g_col[row], base);
            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            cap_lu[col * k + row] = val;
        }
    }

    factor_dense_lu(k, cap_lu, cap_piv)
}

/// Self-contained partial-pivoting dense LU factorization (`P * M = L * U`) on a column-major
/// `k × k` buffer in safe Rust.
fn factor_dense_lu<T: KernelScalar>(
    k: usize,
    a: &mut [T],
    piv: &mut [usize],
) -> Result<(), SolveError> {
    let mut max_norm = T::Real::ZERO;

    for &v in a.iter() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let mag = Magnitude::abs(v);
        if mag > max_norm {
            max_norm = mag;
        }
    }

    if max_norm == T::Real::ZERO {
        return Err(SolveError::singular(0));
    }

    let scale = T::Real::from_usize(k.saturating_mul(8).max(1)).ok_or(SolveError::OutOfRange)?;
    let piv_tol = T::Real::EPSILON * scale * max_norm;

    for col in 0..k {
        let col_off = col * k;
        let mut best_row = col;
        let mut best_mag = T::Real::ZERO;

        for r in col..k {
            let v = a[col_off + r];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let mag = Magnitude::abs(v);
            if mag > best_mag {
                best_mag = mag;
                best_row = r;
            }
        }

        if best_mag <= piv_tol {
            return Err(SolveError::singular(col));
        }

        piv[col] = best_row;

        if best_row != col {
            for j in 0..k {
                let j_off = j * k;
                a.swap(j_off + col, j_off + best_row);
            }
        }

        let diag = a[col_off + col];
        let inv_diag = KernelScalar::div_fast(T::ONE, diag);
        if !inv_diag.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        for r in (col + 1)..k {
            let l_rk = KernelScalar::mul_fast(a[col_off + r], inv_diag);
            if !l_rk.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            a[col_off + r] = l_rk;
        }

        for j in (col + 1)..k {
            let j_off = j * k;
            let u_kj = a[j_off + col];
            if u_kj == T::ZERO {
                continue;
            }

            let neg_u_kj = -u_kj;
            for r in (col + 1)..k {
                let l_rk = a[col_off + r];
                a[j_off + r] = Arithmetic::mul_add(l_rk, neg_u_kj, a[j_off + r]);
            }
        }
    }

    Ok(())
}

/// Solve `op(M) * x = b` in place for a single column vector `x` of length `k` using the
/// partial-pivoting LU factors (`P * M = L * U`) stored in column-major `a`.
fn solve_dense_lu_col<T: KernelScalar>(
    k: usize,
    a: &[T],
    piv: &[usize],
    mode: ConjTrans,
    x: &mut [T],
) -> Result<(), SolveError> {
    match mode {
        ConjTrans::NoTrans => {
            for (col, &p) in piv.iter().enumerate() {
                if p != col {
                    x.swap(col, p);
                }
            }

            for col in 0..k {
                let xk = x[col];
                if xk == T::ZERO {
                    continue;
                }

                let neg_xk = -xk;
                let col_off = col * k;
                for r in (col + 1)..k {
                    x[r] = Arithmetic::mul_add(a[col_off + r], neg_xk, x[r]);
                }
            }

            for col in (0..k).rev() {
                let col_off = col * k;
                let diag = a[col_off + col];
                let xk = KernelScalar::div_fast(x[col], diag);
                if !xk.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[col] = xk;

                if xk == T::ZERO {
                    continue;
                }

                let neg_xk = -xk;
                for r in 0..col {
                    x[r] = Arithmetic::mul_add(a[col_off + r], neg_xk, x[r]);
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let conj = mode == ConjTrans::ConjTrans;

            for col in 0..k {
                let col_off = col * k;
                let mut sum = x[col];

                for (r, &xr) in x.iter().enumerate().take(col) {
                    let u_rc = a[col_off + r];
                    let coeff = if conj { u_rc.conj() } else { u_rc };
                    sum = Arithmetic::mul_add(-coeff, xr, sum);
                }

                let diag = a[col_off + col];
                let diag_op = if conj { diag.conj() } else { diag };
                let yk = KernelScalar::div_fast(sum, diag_op);
                if !yk.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[col] = yk;
            }

            for col in (0..k).rev() {
                let col_off = col * k;
                let mut sum = x[col];

                for r in (col + 1)..k {
                    let l_rc = a[col_off + r];
                    let coeff = if conj { l_rc.conj() } else { l_rc };
                    sum = Arithmetic::mul_add(-coeff, x[r], sum);
                }

                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                x[col] = sum;
            }

            for (col, &p) in piv.iter().enumerate().rev() {
                if p != col {
                    x.swap(col, p);
                }
            }
        }
    }

    Ok(())
}

/// Scratch memory required by [`compute_inverse_free_perturbation_into`] for a `k × k` system.
#[inline]
pub fn inverse_free_perturbation_scratch_req<T: KernelScalar>(k: usize) -> StackReq {
    if k == 0 {
        return StackReq::EMPTY;
    }

    let kk = k.saturating_mul(k);
    StackReq::new_aligned::<T>(kk, LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(kk, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(kk, LANE_ALIGN))
        .and(StackReq::new::<usize>(k))
        .and(StackReq::new_aligned::<T>(k, LANE_ALIGN))
}

/// Compute the inverse-free singularity-safe Woodbury perturbation operator
/// `M = (I_k + Δ K)⁻¹ Δ` for arbitrary `k × k` matrices `(Δ, K)` without inverting `Δ`.
///
/// Handles singular or identically zero `Δ` (such as pure reactive `Δ = j ω ΔC` at `ω = 0`).
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `delta` or `k_mat` is not square,
/// [`SolveError::DimensionMismatch`] if their dimensions differ, [`SolveError::NonFinite`] if any
/// entry is non-finite, [`SolveError::singular`] if `I_k + Δ K` is singular, or
/// [`SolveError::OutOfRange`] on numeric overflow.
pub fn compute_inverse_free_perturbation<T: KernelScalar>(
    delta: MatrixView<'_, T>,
    k_mat: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    if delta.nrows() != delta.ncols() || k_mat.nrows() != k_mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let k = delta.nrows();

    if k_mat.shape() != (k, k) {
        return Err(SolveError::DimensionMismatch {
            expected: (k, k),
            actual: k_mat.shape(),
        });
    }

    let mut out = Mat::<T>::try_zeros(k, k)?;
    let mut buf = MemBuffer::new(inverse_free_perturbation_scratch_req::<T>(k));
    compute_inverse_free_perturbation_into(delta, k_mat, out.view_mut(), MemStack::new(&mut buf))?;

    Ok(out)
}

/// Compute `M = (I_k + Δ K)⁻¹ Δ` directly into `out` using caller-provided `stack` (**zero heap
/// allocations**).
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `delta` or `k_mat` is not square,
/// [`SolveError::DimensionMismatch`] if `delta`, `k_mat`, or `out` dimensions differ,
/// [`SolveError::NonFinite`] if any entry is non-finite, [`SolveError::singular`] if `I_k + Δ K`
/// is singular, or [`SolveError::OutOfRange`] on numeric overflow.
pub fn compute_inverse_free_perturbation_into<T: KernelScalar>(
    delta: MatrixView<'_, T>,
    k_mat: MatrixView<'_, T>,
    mut out: MatrixViewMut<'_, T>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if delta.nrows() != delta.ncols() || k_mat.nrows() != k_mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let k = delta.nrows();

    if k_mat.shape() != (k, k) {
        return Err(SolveError::DimensionMismatch {
            expected: (k, k),
            actual: k_mat.shape(),
        });
    }

    if out.shape() != (k, k) {
        return Err(SolveError::DimensionMismatch {
            expected: (k, k),
            actual: out.shape(),
        });
    }

    if k == 0 {
        return Ok(());
    }

    let kk = k * k;
    let (mut c_buf, stack) = stack.make_aligned_with::<T>(kk, LANE_ALIGN, |_| T::ZERO);
    let (mut g_buf, stack) = stack.make_aligned_with::<T>(kk, LANE_ALIGN, |_| T::ZERO);
    let (mut lu_buf, stack) = stack.make_aligned_with::<T>(kk, LANE_ALIGN, |_| T::ZERO);
    let (mut piv_buf, stack) = stack.make_with::<usize>(k, |_| 0usize);
    let (mut col_buf, _) = stack.make_aligned_with::<T>(k, LANE_ALIGN, |_| T::ZERO);

    for col in 0..k {
        for row in 0..k {
            let dv = delta[(row, col)];
            let kv = k_mat[(row, col)];

            if !dv.is_finite() || !kv.is_finite() {
                return Err(SolveError::NonFinite);
            }

            c_buf[col * k + row] = dv;
            g_buf[col * k + row] = kv;
        }
    }

    form_and_factor_capacitance(k, &c_buf, &g_buf, &mut lu_buf, &mut piv_buf)?;

    for col in 0..k {
        col_buf.copy_from_slice(&c_buf[col * k..(col + 1) * k]);
        solve_dense_lu_col(k, &lu_buf, &piv_buf, ConjTrans::NoTrans, &mut col_buf)?;

        for (row, &val) in col_buf.iter().enumerate() {
            out[(row, col)] = val;
        }
    }

    Ok(())
}
