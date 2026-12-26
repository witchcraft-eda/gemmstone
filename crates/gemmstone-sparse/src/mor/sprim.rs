//! Freund (`SPRIM`) structure-preserving reduced-order interconnect macromodeling.
//!
//! For $2 \times 2$ block-partitioned MNA RLC systems with $n_1$ nodal voltages and $n_2$
//! branch/inductor currents,
//! $$G = \begin{bmatrix} G_{11} & G_{12} \\ G_{21} & G_{22} \end{bmatrix}, \qquad
//!   C = \begin{bmatrix} C_{11} & 0 \\ 0 & C_{22} \end{bmatrix}, \qquad
//!   B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix},$$
//! `SPRIM` splits the Block-Arnoldi Krylov basis $V = [V_1; V_2]$ along the voltage/current
//! boundary, orthonormalizes $V_1 \to Q_1$ and $V_2 \to Q_2$ independently, and applies the
//! block-diagonal congruence projection $\tilde{V} = \operatorname{blkdiag}(Q_1, Q_2)$.
//!
//! This strictly preserves passivity, $2 \times 2$ second-order MNA block structure, exact
//! block-diagonal $C$, and skew-symmetric reciprocity ($\tilde{G}_{21} = -\tilde{G}_{12}^T$),
//! matching twice as many moments as [`crate::mor::prima_reduce`] at the same Krylov order.
#![forbid(unsafe_code)]

use super::{
    build_krylov_basis, check_dense_finite, check_sparse_finite, is_hermitian_part_psd,
    lift_to_complex, mat_frobenius_norm, orthonormalize_matrix_columns, solve_small_complex_lu,
};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::lu::LuOptions;
use crate::spmv::spmm_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, Complex, ConjTrans, Elementary, Executor, Float, KernelScalar, MatrixView,
    One, SolveError, Zero,
};
use gemmstone_matrix::{Mat, OpView};

/// Configuration for [`sprim_reduce`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct SprimOptions {
    /// Number of Block-Arnoldi Krylov basis vectors `q` generated before splitting into voltage
    /// and current subspaces (`Q_1` has at most `min(n_voltage, q)` columns and `Q_2` has at
    /// most `min(n - n_voltage, q)` columns).
    pub krylov_order: usize,
    /// Real expansion shift `s_0` (default `0.0`).
    pub expansion_point: f64,
    /// Relative column-deflation threshold in iterated Modified Gram–Schmidt (default `1e-12`).
    pub deflation_tol: f64,
    /// Sparse LU options used to factor `G + s_0 C`.
    pub lu_options: LuOptions,
}

impl Default for SprimOptions {
    fn default() -> Self {
        Self {
            krylov_order: 20,
            expansion_point: 0.0,
            deflation_tol: 1e-12,
            lu_options: LuOptions::default(),
        }
    }
}

impl SprimOptions {
    /// Return a copy with Krylov order `krylov_order`.
    #[inline]
    pub fn with_krylov_order(mut self, krylov_order: usize) -> Self {
        self.krylov_order = krylov_order;
        self
    }

    /// Return a copy with expansion point `s0`.
    #[inline]
    pub fn with_expansion_point(mut self, s0: f64) -> Self {
        self.expansion_point = s0;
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

        if !self.expansion_point.is_finite() {
            return Err(SolveError::InvalidOption {
                name: "expansion_point",
                requirement: "finite",
            });
        }

        Ok(())
    }
}

/// Structure-preserving $2 \times 2$ MNA reduced-order macromodel produced by [`sprim_reduce`].
#[derive(Clone, Debug, PartialEq)]
pub struct SprimModel<T: KernelScalar> {
    g11_red: Mat<T>,
    g12_red: Mat<T>,
    g21_red: Mat<T>,
    g22_red: Mat<T>,
    c11_red: Mat<T>,
    c22_red: Mat<T>,
    b1_red: Mat<T>,
    b2_red: Mat<T>,
    q1: Mat<T>,
    q2: Mat<T>,
}

impl<T: KernelScalar> SprimModel<T> {
    /// Reduced voltage-subspace dimension `q_1`.
    #[inline]
    pub fn order_voltage(&self) -> usize {
        self.g11_red.nrows()
    }

    /// Reduced current-subspace dimension `q_2`.
    #[inline]
    pub fn order_current(&self) -> usize {
        self.g22_red.nrows()
    }

    /// Total reduced state dimension `q_1 + q_2`.
    #[inline]
    pub fn total_order(&self) -> usize {
        self.order_voltage() + self.order_current()
    }

    /// Number of external ports `p` (columns of `B`).
    #[inline]
    pub fn num_ports(&self) -> usize {
        self.b1_red.ncols()
    }

    /// Reduced voltage-block conductance $\tilde{G}_{11} = Q_1^H G_{11} Q_1$ (`q_1 × q_1`).
    #[inline]
    pub fn g11_red(&self) -> MatrixView<'_, T> {
        self.g11_red.view()
    }

    /// Reduced voltage-current incidence coupling $\tilde{G}_{12} = Q_1^H G_{12} Q_2$ (`q_1 × q_2`).
    #[inline]
    pub fn g12_red(&self) -> MatrixView<'_, T> {
        self.g12_red.view()
    }

    /// Reduced current-voltage incidence coupling $\tilde{G}_{21} = Q_2^H G_{21} Q_1$ (`q_2 × q_1`).
    #[inline]
    pub fn g21_red(&self) -> MatrixView<'_, T> {
        self.g21_red.view()
    }

    /// Reduced branch resistance block $\tilde{G}_{22} = Q_2^H G_{22} Q_2$ (`q_2 × q_2`).
    #[inline]
    pub fn g22_red(&self) -> MatrixView<'_, T> {
        self.g22_red.view()
    }

    /// Reduced nodal capacitance block $\tilde{C}_{11} = Q_1^H C_{11} Q_1$ (`q_1 × q_1`).
    #[inline]
    pub fn c11_red(&self) -> MatrixView<'_, T> {
        self.c11_red.view()
    }

    /// Reduced branch inductance block $\tilde{C}_{22} = Q_2^H C_{22} Q_2$ (`q_2 × q_2`).
    #[inline]
    pub fn c22_red(&self) -> MatrixView<'_, T> {
        self.c22_red.view()
    }

    /// Reduced voltage-block port incidence $\tilde{B}_1 = Q_1^H B_1$ (`q_1 × p`).
    #[inline]
    pub fn b1_red(&self) -> MatrixView<'_, T> {
        self.b1_red.view()
    }

    /// Reduced current-block port incidence $\tilde{B}_2 = Q_2^H B_2$ (`q_2 × p`).
    #[inline]
    pub fn b2_red(&self) -> MatrixView<'_, T> {
        self.b2_red.view()
    }

    /// Orthonormal voltage-subspace basis $Q_1$ (`n_voltage × q_1`).
    #[inline]
    pub fn q1(&self) -> MatrixView<'_, T> {
        self.q1.view()
    }

    /// Orthonormal current-subspace basis $Q_2$ (`(n - n_voltage) × q_2`).
    #[inline]
    pub fn q2(&self) -> MatrixView<'_, T> {
        self.q2.view()
    }

    /// Evaluate the reduced transfer matrix $H_r(s) = \tilde{B}^H (\tilde{G} + s \tilde{C})^{-1} \tilde{B}$
    /// (`p × p`) at complex frequency `s`.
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

        let q1 = self.order_voltage();
        let q2 = self.order_current();
        let qt = q1 + q2;
        let p = self.num_ports();

        if qt == 0 || p == 0 {
            return Ok(Mat::try_zeros(p, p)?);
        }

        let mut pencil = Mat::try_zeros(qt, qt)?;

        for c in 0..q1 {
            for r in 0..q1 {
                let g_rc = lift_to_complex(self.g11_red[(r, c)]);
                let c_rc = lift_to_complex(self.c11_red[(r, c)]);
                pencil[(r, c)] = Arithmetic::mul_add(s, c_rc, g_rc);
            }

            for r in 0..q2 {
                pencil[(q1 + r, c)] = lift_to_complex(self.g21_red[(r, c)]);
            }
        }

        for c in 0..q2 {
            for r in 0..q1 {
                pencil[(r, q1 + c)] = lift_to_complex(self.g12_red[(r, c)]);
            }

            for r in 0..q2 {
                let g_rc = lift_to_complex(self.g22_red[(r, c)]);
                let c_rc = lift_to_complex(self.c22_red[(r, c)]);
                pencil[(q1 + r, q1 + c)] = Arithmetic::mul_add(s, c_rc, g_rc);
            }
        }

        let mut x = Mat::try_zeros(qt, p)?;

        for j in 0..p {
            for r in 0..q1 {
                x[(r, j)] = lift_to_complex(self.b1_red[(r, j)]);
            }

            for r in 0..q2 {
                x[(q1 + r, j)] = lift_to_complex(self.b2_red[(r, j)]);
            }
        }

        let b_full = x.clone();
        solve_small_complex_lu(&mut pencil, &mut x)?;

        let mut h = Mat::try_zeros(p, p)?;

        for j in 0..p {
            for i in 0..p {
                let mut acc = Complex::ZERO;

                for k in 0..qt {
                    acc = Arithmetic::mul_add(b_full[(k, i)].conj(), x[(k, j)], acc);
                }

                if !acc.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                h[(i, j)] = acc;
            }
        }

        Ok(h)
    }

    /// Verify $2 \times 2$ MNA structure preservation and passivity of the reduced macromodel:
    ///
    /// 1. Skew-adjoint coupling: $\|\tilde{G}_{21} + \tilde{G}_{12}^H\|_F \le \text{tol} \cdot \max(\|\tilde{G}_{12}\|_F, \|\tilde{G}_{21}\|_F, 1)$
    ///    (which reduces to exact $\tilde{G}_{21} = -\tilde{G}_{12}^T$ for real RLC systems), and
    /// 2. Positive semi-definiteness of the Hermitian parts of $\tilde{G}_{11}$, $\tilde{G}_{22}$,
    ///    $\tilde{C}_{11}$, and $\tilde{C}_{22}$ up to relative shift `tol`.
    pub fn verify_structure_and_passivity(&self, tol: T::Real) -> bool {
        if !tol.is_finite() || tol < T::Real::ZERO {
            return false;
        }

        let g12_norm = mat_frobenius_norm(self.g12_red.view());
        let g21_norm = mat_frobenius_norm(self.g21_red.view());

        if !g12_norm.is_finite() || !g21_norm.is_finite() {
            return false;
        }

        let coupling_scale = g12_norm.max(g21_norm).max(T::Real::ONE);
        let q1 = self.order_voltage();
        let q2 = self.order_current();
        let mut skew_sq_max = T::Real::ZERO;
        let mut skew_sum = T::Real::ZERO;

        for c in 0..q1 {
            for r in 0..q2 {
                let err = (self.g21_red[(r, c)] + self.g12_red[(c, r)].conj()).abs();

                if !err.is_finite() {
                    return false;
                }

                if err > skew_sq_max {
                    skew_sq_max = err;
                }
            }
        }

        if skew_sq_max > T::Real::ZERO {
            for c in 0..q1 {
                for r in 0..q2 {
                    let s =
                        (self.g21_red[(r, c)] + self.g12_red[(c, r)].conj()).abs() / skew_sq_max;
                    skew_sum += s * s;
                }
            }

            let skew_frob = skew_sq_max * skew_sum.sqrt();

            if skew_frob > tol * coupling_scale {
                return false;
            }
        }

        is_hermitian_part_psd(self.g11_red.view(), tol)
            && is_hermitian_part_psd(self.g22_red.view(), tol)
            && is_hermitian_part_psd(self.c11_red.view(), tol)
            && is_hermitian_part_psd(self.c22_red.view(), tol)
    }
}

/// Reduce a $2 \times 2$ block-partitioned MNA RLC system (`0..n_voltage` voltage nodes and
/// `n_voltage..n` branch/inductor currents) via Freund's structure-preserving `SPRIM` projection.
///
/// The susceptance matrix `c` must be block-diagonal with respect to `n_voltage` (all nonzero
/// entries lie in `C_{11}` or `C_{22}`; explicit structural zeros in `C_{12}`/`C_{21}` are
/// allowed).
///
/// # Errors
///
/// Returns [`SolveError`] if execution is cancelled, options are invalid, `n_voltage > n`, `g`
/// or `c` is non-square, dimensions mismatch, `c` has nonzero off-diagonal block entries across
/// the `n_voltage` partition, any entry is non-finite, or sparse LU factorization/solve fails.
pub fn sprim_reduce<T, I>(
    g: CompressedView<'_, T, I>,
    c: CompressedView<'_, T, I>,
    b: MatrixView<'_, T>,
    n_voltage: usize,
    options: SprimOptions,
    exec: Executor<'_>,
) -> Result<SprimModel<T>, SolveError>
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

    if n_voltage > n {
        return Err(SolveError::InvalidOption {
            name: "n_voltage",
            requirement: "at most matrix dimension n",
        });
    }

    if b.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, b.ncols()),
            actual: b.shape(),
        });
    }

    check_sparse_finite(g)?;
    check_sparse_finite(c)?;
    check_dense_finite(b)?;

    // Validate block-diagonal C across the (0..n_voltage, n_voltage..n) partition.
    for (row, col, &val) in c.iter() {
        if val != T::ZERO && ((row < n_voltage) != (col < n_voltage)) {
            return Err(SolveError::InvalidOption {
                name: "n_voltage",
                requirement: "partition where C is block-diagonal (C12 = 0 and C21 = 0)",
            });
        }
    }

    let n1 = n_voltage;
    let n2 = n - n_voltage;
    let p = b.ncols();

    if n == 0 || p == 0 || options.krylov_order == 0 {
        return Ok(SprimModel {
            g11_red: Mat::try_zeros(0, 0)?,
            g12_red: Mat::try_zeros(0, 0)?,
            g21_red: Mat::try_zeros(0, 0)?,
            g22_red: Mat::try_zeros(0, 0)?,
            c11_red: Mat::try_zeros(0, 0)?,
            c22_red: Mat::try_zeros(0, 0)?,
            b1_red: Mat::try_zeros(0, p)?,
            b2_red: Mat::try_zeros(0, p)?,
            q1: Mat::try_zeros(n1, 0)?,
            q2: Mat::try_zeros(n2, 0)?,
        });
    }

    // 1. Build Block-Arnoldi Krylov basis V = [V_1; V_2] of order <= krylov_order.
    let shifts = [options.expansion_point];
    let v = build_krylov_basis(
        g,
        c,
        b,
        &shifts,
        options.krylov_order,
        options.deflation_tol,
        options.lu_options,
        exec,
    )?;
    let q = v.ncols();

    if q == 0 {
        return Ok(SprimModel {
            g11_red: Mat::try_zeros(0, 0)?,
            g12_red: Mat::try_zeros(0, 0)?,
            g21_red: Mat::try_zeros(0, 0)?,
            g22_red: Mat::try_zeros(0, 0)?,
            c11_red: Mat::try_zeros(0, 0)?,
            c22_red: Mat::try_zeros(0, 0)?,
            b1_red: Mat::try_zeros(0, p)?,
            b2_red: Mat::try_zeros(0, p)?,
            q1: Mat::try_zeros(n1, 0)?,
            q2: Mat::try_zeros(n2, 0)?,
        });
    }

    // 2. Partition V into V_1 (n1 × q) and V_2 (n2 × q), orthonormalizing each independently.
    let (v1, v2) = v.view().split_at_rows(n1)?;
    let q1 = orthonormalize_matrix_columns(v1, options.deflation_tol)?;
    let q2 = orthonormalize_matrix_columns(v2, options.deflation_tol)?;
    let k1 = q1.ncols();
    let k2 = q2.ncols();
    let kt = k1 + k2;

    if kt == 0 {
        return Ok(SprimModel {
            g11_red: Mat::try_zeros(0, 0)?,
            g12_red: Mat::try_zeros(0, 0)?,
            g21_red: Mat::try_zeros(0, 0)?,
            g22_red: Mat::try_zeros(0, 0)?,
            c11_red: Mat::try_zeros(0, 0)?,
            c22_red: Mat::try_zeros(0, 0)?,
            b1_red: Mat::try_zeros(0, p)?,
            b2_red: Mat::try_zeros(0, p)?,
            q1,
            q2,
        });
    }

    // 3. Apply block-diagonal basis V_blk = blkdiag(Q_1, Q_2) to G and C via two SpMM calls.
    let mut v_blk = Mat::try_zeros(n, kt)?;

    for j in 0..k1 {
        for r in 0..n1 {
            v_blk[(r, j)] = q1[(r, j)];
        }
    }

    for j in 0..k2 {
        for r in 0..n2 {
            v_blk[(n1 + r, k1 + j)] = q2[(r, j)];
        }
    }

    let mut gv = Mat::try_zeros(n, kt)?;
    let mut cv = Mat::try_zeros(n, kt)?;

    spmm_with_executor(
        g,
        ConjTrans::NoTrans,
        v_blk.view(),
        gv.view_mut(),
        Accum::Replace,
        T::ONE,
        exec,
    )?;
    spmm_with_executor(
        c,
        ConjTrans::NoTrans,
        v_blk.view(),
        cv.view_mut(),
        Accum::Replace,
        T::ONE,
        exec,
    )?;

    // 4. Project each 2×2 block independently: Q_a^H * Block * Q_b.
    let (gv_top, gv_bot) = gv.view().split_at_rows(n1)?;
    let (gv11, gv12) = gv_top.split_at_columns(k1)?;
    let (gv21, gv22) = gv_bot.split_at_columns(k1)?;

    let (cv_top, cv_bot) = cv.view().split_at_rows(n1)?;
    let (cv11, _) = cv_top.split_at_columns(k1)?;
    let (_, cv22) = cv_bot.split_at_columns(k1)?;

    let (b1, b2) = b.split_at_rows(n1)?;

    let q1h = OpView::from(q1.view()).adjoint();
    let q2h = OpView::from(q2.view()).adjoint();

    let g11_red = q1h.try_mul(gv11.into())?;
    let g12_red = q1h.try_mul(gv12.into())?;
    let g21_red = q2h.try_mul(gv21.into())?;
    let g22_red = q2h.try_mul(gv22.into())?;

    let c11_red = q1h.try_mul(cv11.into())?;
    let c22_red = q2h.try_mul(cv22.into())?;

    let b1_red = q1h.try_mul(b1.into())?;
    let b2_red = q2h.try_mul(b2.into())?;

    Ok(SprimModel {
        g11_red,
        g12_red,
        g21_red,
        g22_red,
        c11_red,
        c22_red,
        b1_red,
        b2_red,
        q1,
        q2,
    })
}
