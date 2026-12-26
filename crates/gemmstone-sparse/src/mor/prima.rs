//! Odabasioglu–Celik–Pileggi (`PRIMA`) passivity-preserving Block-Krylov model-order reduction.
//!
//! Reduces sparse descriptor systems of the form
//! $$C \dot{x} + G x = B u, \qquad y = L^H x$$
//! with transfer function $H(s) = L^H (G + s C)^{-1} B$ into compact dense reduced systems
//! $\tilde{C} \dot{\tilde{x}} + \tilde{G} \tilde{x} = \tilde{B} u$, $y = \tilde{L}^H \tilde{x}$
//! via orthonormal congruence projection $V \in \mathbb{F}^{n \times q}$.
//!
//! Supports both single-point expansion around $s_0$ and multi-point rational Krylov expansion
//! across multiple shifts `expansion_points = [s_0, s_1, ...]` for wideband accuracy.
#![forbid(unsafe_code)]

use super::{
    build_krylov_basis, check_dense_finite, check_sparse_finite, is_hermitian_part_psd,
    lift_to_complex, mat_frobenius_norm, solve_small_complex_lu,
};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::lu::LuOptions;
use crate::spmv::spmm_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, Complex, ConjTrans, Executor, Float, KernelScalar, MatrixView, One,
    SolveError, Zero,
};
use gemmstone_matrix::{Mat, OpView};

/// Configuration for [`prima_reduce`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct PrimaOptions {
    /// Target reduced order `q` (number of orthonormal congruence basis vectors).
    pub order: usize,
    /// Single real expansion shift `s_0` (default `0.0`), used when [`Self::expansion_points`]
    /// is empty.
    pub expansion_point: f64,
    /// Optional multi-point real expansion shifts `[s_0, s_1, ...]`. When non-empty, builds a
    /// wideband multi-point `PRIMA` rational Krylov basis across all supplied shifts.
    pub expansion_points: Vec<f64>,
    /// Relative column-deflation threshold in iterated Modified Gram–Schmidt (default `1e-12`).
    pub deflation_tol: f64,
    /// Sparse LU options used to factor shifted matrices `G + s_k C`.
    pub lu_options: LuOptions,
}

impl Default for PrimaOptions {
    fn default() -> Self {
        Self {
            order: 20,
            expansion_point: 0.0,
            expansion_points: Vec::new(),
            deflation_tol: 1e-12,
            lu_options: LuOptions::default(),
        }
    }
}

impl PrimaOptions {
    /// Return a copy with target reduced order `order`.
    #[inline]
    pub fn with_order(mut self, order: usize) -> Self {
        self.order = order;
        self
    }

    /// Return a copy with single expansion point `s0`.
    #[inline]
    pub fn with_expansion_point(mut self, s0: f64) -> Self {
        self.expansion_point = s0;
        self
    }

    /// Return a copy with multi-point expansion shifts `shifts`.
    #[inline]
    pub fn with_expansion_points(mut self, shifts: Vec<f64>) -> Self {
        self.expansion_points = shifts;
        self
    }

    /// Return a copy with column deflation tolerance `tol`.
    #[inline]
    pub fn with_deflation_tol(mut self, tol: f64) -> Self {
        self.deflation_tol = tol;
        self
    }

    /// Return a copy with sparse LU options `lu_options`.
    #[inline]
    pub fn with_lu_options(mut self, lu_options: LuOptions) -> Self {
        self.lu_options = lu_options;
        self
    }

    fn validate(&self) -> Result<(), SolveError> {
        self.lu_options.numeric.validate()?;

        if !self.deflation_tol.is_finite() || self.deflation_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "deflation_tol",
                requirement: "finite and nonnegative",
            });
        }

        if self.expansion_points.is_empty() {
            if !self.expansion_point.is_finite() {
                return Err(SolveError::InvalidOption {
                    name: "expansion_point",
                    requirement: "finite",
                });
            }
        } else if self.expansion_points.iter().any(|s| !s.is_finite()) {
            return Err(SolveError::InvalidOption {
                name: "expansion_points",
                requirement: "all finite",
            });
        }

        Ok(())
    }
}

/// Reduced-order descriptor macromodel produced by [`prima_reduce`].
///
/// Represents $\tilde{C} \dot{\tilde{x}} + \tilde{G} \tilde{x} = \tilde{B} u$,
/// $y = \tilde{L}^H \tilde{x}$ obtained by orthonormal congruence projection
/// $\tilde{G} = V^H G V$, $\tilde{C} = V^H C V$, $\tilde{B} = V^H B$, $\tilde{L} = V^H L$.
#[derive(Clone, Debug, PartialEq)]
pub struct PrimaModel<T: KernelScalar> {
    g_red: Mat<T>,
    c_red: Mat<T>,
    b_red: Mat<T>,
    l_red: Mat<T>,
    v: Mat<T>,
}

impl<T: KernelScalar> PrimaModel<T> {
    /// Achieved reduced state dimension `q` (may be less than `options.order` on deflation or
    /// invariant-subspace termination).
    #[inline]
    pub fn order(&self) -> usize {
        self.g_red.nrows()
    }

    /// Number of input columns `p` in `B`.
    #[inline]
    pub fn num_inputs(&self) -> usize {
        self.b_red.ncols()
    }

    /// Number of output rows `m` in `L^H`.
    #[inline]
    pub fn num_outputs(&self) -> usize {
        self.l_red.ncols()
    }

    /// Reduced conductance/stiffness matrix $\tilde{G} = V^H G V$ (`q × q`).
    #[inline]
    pub fn g_red(&self) -> MatrixView<'_, T> {
        self.g_red.view()
    }

    /// Reduced capacitance/mass matrix $\tilde{C} = V^H C V$ (`q × q`).
    #[inline]
    pub fn c_red(&self) -> MatrixView<'_, T> {
        self.c_red.view()
    }

    /// Reduced input incidence matrix $\tilde{B} = V^H B$ (`q × p`).
    #[inline]
    pub fn b_red(&self) -> MatrixView<'_, T> {
        self.b_red.view()
    }

    /// Reduced output incidence matrix $\tilde{L} = V^H L$ (`q × m`).
    #[inline]
    pub fn l_red(&self) -> MatrixView<'_, T> {
        self.l_red.view()
    }

    /// Orthonormal congruence projection basis $V$ (`n × q`, satisfying $V^H V = I_q$).
    #[inline]
    pub fn basis(&self) -> MatrixView<'_, T> {
        self.v.view()
    }

    /// Evaluate the reduced transfer matrix $H_r(s) = \tilde{L}^H (\tilde{G} + s \tilde{C})^{-1} \tilde{B}$
    /// (`m × p`) at complex frequency `s`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `s` or any reduced entry is non-finite,
    /// [`SolveError::singular`] if $\tilde{G} + s \tilde{C}$ is singular at `s`, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn eval_freq(&self, s: Complex<T::Real>) -> Result<Mat<Complex<T::Real>>, SolveError>
    where
        Complex<T::Real>: KernelScalar<Real = T::Real>,
    {
        if !s.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let q = self.order();
        let p = self.num_inputs();
        let m = self.num_outputs();

        if q == 0 || p == 0 || m == 0 {
            return Ok(Mat::try_zeros(m, p)?);
        }

        let mut pencil = Mat::try_from_fn(q, q, |r, c| {
            let g_rc = lift_to_complex(self.g_red[(r, c)]);
            let c_rc = lift_to_complex(self.c_red[(r, c)]);
            Arithmetic::mul_add(s, c_rc, g_rc)
        })?;
        let mut x = Mat::try_from_fn(q, p, |r, c| lift_to_complex(self.b_red[(r, c)]))?;

        solve_small_complex_lu(&mut pencil, &mut x)?;

        let mut h = Mat::try_zeros(m, p)?;

        for j in 0..p {
            for i in 0..m {
                let mut acc = Complex::ZERO;

                for k in 0..q {
                    let l_ki = lift_to_complex(self.l_red[(k, i)]).conj();
                    acc = Arithmetic::mul_add(l_ki, x[(k, j)], acc);
                }

                if !acc.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                h[(i, j)] = acc;
            }
        }

        Ok(h)
    }

    /// Verify congruence passivity conditions for the reduced macromodel:
    ///
    /// 1. $\frac{1}{2}(\tilde{G} + \tilde{G}^H) \succeq -\text{tol} \cdot \|\frac{1}{2}(\tilde{G} + \tilde{G}^H)\|_F I$,
    /// 2. $\frac{1}{2}(\tilde{C} + \tilde{C}^H) \succeq -\text{tol} \cdot \|\frac{1}{2}(\tilde{C} + \tilde{C}^H)\|_F I$, and
    /// 3. $\tilde{B} = \tilde{L}$ within relative tolerance `tol`.
    pub fn verify_congruence_passivity(&self, tol: T::Real) -> bool {
        if !tol.is_finite() || tol < T::Real::ZERO {
            return false;
        }

        if self.b_red.shape() != self.l_red.shape() {
            return false;
        }

        let b_norm = mat_frobenius_norm(self.b_red.view());
        let l_norm = mat_frobenius_norm(self.l_red.view());

        if !b_norm.is_finite() || !l_norm.is_finite() {
            return false;
        }

        let diff_scale = b_norm.max(l_norm).max(T::Real::ONE);
        let diff_bound = tol * diff_scale;
        let (q, p) = self.b_red.shape();
        let mut diff_max = T::Real::ZERO;

        for c in 0..p {
            for r in 0..q {
                let d = (self.b_red[(r, c)] - self.l_red[(r, c)]).abs();

                if !d.is_finite() {
                    return false;
                }

                if d > diff_max {
                    diff_max = d;
                }
            }
        }

        if diff_max > diff_bound {
            return false;
        }

        is_hermitian_part_psd(self.g_red.view(), tol)
            && is_hermitian_part_psd(self.c_red.view(), tol)
    }
}

/// Reduce a sparse descriptor system $C \dot{x} + G x = B u$, $y = L^H x$ via Odabasioglu–Celik–Pileggi
/// (`PRIMA`) Block-Krylov congruence projection.
///
/// Accepts CSC or CSR sparse matrices `g` and `c` (including differing sparsity patterns).
/// When `l` is `None`, defaults to `L = B` for symmetric passive multi-port impedance/admittance
/// macromodels.
///
/// # Errors
///
/// Returns [`SolveError`] if execution is cancelled, options are invalid, `g` or `c` is
/// non-square, dimensions of `g`, `c`, `b`, or `l` mismatch, any entry is non-finite, or the
/// shifted sparse matrix $G + s_k C$ is singular or overflows during factorization or solve.
pub fn prima_reduce<T, I>(
    g: CompressedView<'_, T, I>,
    c: CompressedView<'_, T, I>,
    b: MatrixView<'_, T>,
    l: Option<MatrixView<'_, T>>,
    options: PrimaOptions,
    exec: Executor<'_>,
) -> Result<PrimaModel<T>, SolveError>
where
    T: KernelScalar,
    I: SparseIndex,
{
    exec.check_cancelled()?;
    options.validate()?;

    if g.nrows() != g.ncols() || c.nrows() != c.ncols() {
        return Err(SolveError::NonSquare);
    }

    if g.shape() != c.shape() {
        return Err(SolveError::DimensionMismatch {
            expected: g.shape(),
            actual: c.shape(),
        });
    }

    let n = g.nrows();

    if b.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, b.ncols()),
            actual: b.shape(),
        });
    }

    if let Some(l_view) = l
        && l_view.nrows() != n
    {
        return Err(SolveError::DimensionMismatch {
            expected: (n, l_view.ncols()),
            actual: l_view.shape(),
        });
    }

    check_sparse_finite(g)?;
    check_sparse_finite(c)?;
    check_dense_finite(b)?;

    if let Some(l_view) = l {
        check_dense_finite(l_view)?;
    }

    let p = b.ncols();
    let m = l.map_or(p, |lv| lv.ncols());

    if n == 0 || p == 0 || options.order == 0 {
        return Ok(PrimaModel {
            g_red: Mat::try_zeros(0, 0)?,
            c_red: Mat::try_zeros(0, 0)?,
            b_red: Mat::try_zeros(0, p)?,
            l_red: Mat::try_zeros(0, m)?,
            v: Mat::try_zeros(n, 0)?,
        });
    }

    let single_shift = [options.expansion_point];
    let shifts: &[f64] = if options.expansion_points.is_empty() {
        &single_shift
    } else {
        &options.expansion_points
    };

    let v = build_krylov_basis(
        g,
        c,
        b,
        shifts,
        options.order,
        options.deflation_tol,
        options.lu_options,
        exec,
    )?;
    let q = v.ncols();

    if q == 0 {
        return Ok(PrimaModel {
            g_red: Mat::try_zeros(0, 0)?,
            c_red: Mat::try_zeros(0, 0)?,
            b_red: Mat::try_zeros(0, p)?,
            l_red: Mat::try_zeros(0, m)?,
            v,
        });
    }

    // Congruence projection: G_r = V^H G V, C_r = V^H C V, B_r = V^H B, L_r = V^H L.
    let mut gv = Mat::try_zeros(n, q)?;
    let mut cv = Mat::try_zeros(n, q)?;

    spmm_with_executor(
        g,
        ConjTrans::NoTrans,
        v.view(),
        gv.view_mut(),
        Accum::Replace,
        T::ONE,
        exec,
    )?;
    spmm_with_executor(
        c,
        ConjTrans::NoTrans,
        v.view(),
        cv.view_mut(),
        Accum::Replace,
        T::ONE,
        exec,
    )?;

    let vh = OpView::from(v.view()).adjoint();
    let g_red = vh.try_mul(gv.view().into())?;
    let c_red = vh.try_mul(cv.view().into())?;
    let b_red = vh.try_mul(b.into())?;
    let l_red = match l {
        Some(l_view) => vh.try_mul(l_view.into())?,
        None => b_red.clone(),
    };

    Ok(PrimaModel {
        g_red,
        c_red,
        b_red,
        l_red,
        v,
    })
}
