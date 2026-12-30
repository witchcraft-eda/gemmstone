//! Shared internal dense linear algebra, PRNG, and truncation helpers for tensor decompositions.
#![forbid(unsafe_code)]

use alloc::vec::Vec;
use gemmstone_core::{
    Accum, Conj, ConjTrans, Elementary, Executor, Float, KernelScalar, MatrixView, MatrixViewMut,
    MemBuffer, MemStack, ShapeError, Side, SolveError,
};
use gemmstone_dense::{Cholesky, Lq, Lu, LuOptions, Qr, Svd, SvdJob};
use gemmstone_kernels::{gemm_conj, gemm_scratch_req};
use gemmstone_matrix::Mat;

/// Default deterministic seed used by tensor decomposition initializers.
pub(crate) const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic `SplitMix64` PRNG with Box–Muller real/complex Gaussian sampling.
#[derive(Clone, Debug)]
pub(crate) struct SplitMix64 {
    state: u64,
    spare: Option<f64>,
}

impl SplitMix64 {
    /// Construct a deterministic generator from `seed`.
    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    /// Generate the next raw 64-bit unsigned integer.
    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Draw a uniform double-precision sample strictly in `(0, 1]`.
    #[inline]
    fn next_uniform_open01(&mut self) -> f64 {
        const INV_TWO_POW_53: f64 = 1.0 / ((1_u64 << 53) as f64);

        let bits = (self.next_u64() >> 11) + 1;

        (bits as f64) * INV_TWO_POW_53
    }

    /// Draw a standard real normal sample `N(0, 1)` via Box–Muller.
    pub(crate) fn next_normal_f64(&mut self) -> f64 {
        if let Some(cached) = self.spare.take() {
            return cached;
        }

        let u1 = self.next_uniform_open01();
        let u2 = self.next_uniform_open01();

        let radius = Elementary::sqrt(-2.0 * Elementary::ln(u1));
        let angle = core::f64::consts::TAU * u2;
        let (sin_a, cos_a) = Elementary::sin_cos(angle);

        self.spare = Some(radius * sin_a);

        radius * cos_a
    }

    /// Draw a standard Rademacher scalar (`±1` for real, `(±1 ± i) / sqrt(2)` for complex).
    #[inline]
    pub(crate) fn next_rademacher<T: KernelScalar>(&mut self) -> T {
        let bits = self.next_u64();

        if T::IS_REAL {
            let s = if (bits & 1) == 0 { 1.0 } else { -1.0 };
            T::from_real(T::Real::from_f64(s))
        } else {
            let scale = core::f64::consts::FRAC_1_SQRT_2;
            let re = if (bits & 1) == 0 { scale } else { -scale };
            let im = if (bits & 2) == 0 { scale } else { -scale };
            T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
        }
    }

    /// Draw a standard Gaussian scalar for `T` (`N(0, 1)` for real, `CN(0, 1)` for complex).
    pub(crate) fn next_gaussian<T: KernelScalar>(&mut self) -> T {
        if T::IS_REAL {
            let re = T::Real::from_f64(self.next_normal_f64());
            T::from_real(re)
        } else {
            let scale = core::f64::consts::FRAC_1_SQRT_2;
            let re = T::Real::from_f64(self.next_normal_f64() * scale);
            let im = T::Real::from_f64(self.next_normal_f64() * scale);
            T::from_real_imag(re, im)
        }
    }
}

/// Validate that a nonnegative finite tolerance was provided.
#[inline]
pub(crate) fn validate_tol(name: &'static str, tol: f64) -> Result<(), SolveError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(SolveError::InvalidOption {
            name,
            requirement: "finite and nonnegative",
        });
    }

    Ok(())
}

/// Validate that every entry of `slice` is finite.
pub(crate) fn check_slice_finite<T: KernelScalar>(slice: &[T]) -> Result<(), SolveError> {
    for &v in slice {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    Ok(())
}

/// Validate that every entry of `mat` is finite.
pub(crate) fn check_matrix_finite<T: KernelScalar>(
    mat: MatrixView<'_, T>,
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();

    for j in 0..n {
        for i in 0..m {
            if !mat[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    Ok(())
}

/// Compute the checked product of tensor dimensions (`1` for a 0-way scalar tensor).
pub(crate) fn checked_product(shape: &[usize]) -> Result<usize, SolveError> {
    let mut total = 1usize;

    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or(ShapeError::DimensionOverflow {
                rows: total,
                cols: dim,
            })?;
    }

    Ok(total)
}

/// Allocate a zero-initialized vector of length `elements`, failing cleanly on OOM.
pub(crate) fn zeroed_vec<T: KernelScalar>(elements: usize) -> Result<Vec<T>, SolveError> {
    let mut data = Vec::new();
    data.try_reserve_exact(elements)
        .map_err(|_| ShapeError::AllocationFailed { elements })?;
    data.resize(elements, T::ZERO);

    Ok(data)
}

#[inline]
fn view_and_conj<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    trans: ConjTrans,
) -> (MatrixView<'_, T>, Conj) {
    match trans {
        ConjTrans::NoTrans => (mat, Conj::No),
        ConjTrans::Trans => (mat.transpose(), Conj::No),
        ConjTrans::ConjTrans => (mat.transpose(), Conj::Yes),
    }
}

/// Allocate and compute `alpha * op_a(A) * op_b(B)` into a column-major `Mat<T>`.
pub(crate) fn gemm_alloc<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans_a: ConjTrans,
    b: MatrixView<'_, T>,
    trans_b: ConjTrans,
    alpha: T,
) -> Result<Mat<T>, SolveError> {
    let (a_view, conj_a) = view_and_conj(a, trans_a);
    let (b_view, conj_b) = view_and_conj(b, trans_b);

    let m = a_view.nrows();
    let k = a_view.ncols();
    let n = b_view.ncols();

    if k != b_view.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (k, n),
            actual: b_view.shape(),
        });
    }

    let mut out = Mat::try_zeros(m, n)?;

    if m == 0 || n == 0 || k == 0 || alpha == T::ZERO {
        return Ok(out);
    }

    let req = gemm_scratch_req::<T>(m, k, n, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    gemm_conj(
        a_view,
        conj_a,
        b_view,
        conj_b,
        out.view_mut(),
        Accum::Replace,
        alpha,
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;

    Ok(out)
}

/// Compute `out = alpha * op_a(A) * op_b(B)` with explicit conjugation flags and [`Executor`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_conj_into_exec<T: KernelScalar>(
    a: MatrixView<'_, T>,
    conj_a: Conj,
    b: MatrixView<'_, T>,
    conj_b: Conj,
    mut out: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let (m, k) = a.shape();
    let (bk, n) = b.shape();

    if k != bk {
        return Err(SolveError::DimensionMismatch {
            expected: (k, n),
            actual: (bk, n),
        });
    }

    if out.shape() != (m, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (m, n),
            actual: out.shape(),
        });
    }

    if m == 0 || n == 0 || k == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            out.fill(T::ZERO);
        }

        return Ok(());
    }

    let req = gemm_scratch_req::<T>(m, k, n, exec);
    let mut buf = MemBuffer::new(req);
    gemm_conj(
        a,
        conj_a,
        b,
        conj_b,
        out,
        accum,
        alpha,
        exec,
        MemStack::new(&mut buf),
    )?;

    Ok(())
}

/// Allocate a contiguous row-major `Vec<T>` storing `op_a(A) * op_b(B)` (`m × n`) using `exec`.
pub(crate) fn gemm_row_major_vec_exec<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans_a: ConjTrans,
    b: MatrixView<'_, T>,
    trans_b: ConjTrans,
    exec: Executor<'_>,
) -> Result<(Vec<T>, usize, usize), SolveError> {
    let (a_view, conj_a) = view_and_conj(a, trans_a);
    let (b_view, conj_b) = view_and_conj(b, trans_b);

    let m = a_view.nrows();
    let k = a_view.ncols();
    let n = b_view.ncols();

    if k != b_view.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (k, n),
            actual: b_view.shape(),
        });
    }

    let len = checked_product(&[m, n])?;
    let mut data = zeroed_vec::<T>(len)?;

    if m == 0 || n == 0 || k == 0 {
        return Ok((data, m, n));
    }

    let out_view = MatrixViewMut::from_row_major(&mut data, m, n)?;
    gemm_conj_into_exec(
        a_view,
        conj_a,
        b_view,
        conj_b,
        out_view,
        Accum::Replace,
        T::ONE,
        exec,
    )?;

    Ok((data, m, n))
}

/// Compute thin orthonormal `Q` (`m × min(m, n)`) from Householder QR of `mat` (`m × n`) using
/// `exec`.
pub(crate) fn thin_qr_q_exec<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    if k == 0 {
        return Ok(Mat::try_zeros(m, 0)?);
    }

    let qr = Qr::new(mat)?;
    let mut q = Mat::try_zeros(m, k)?;

    for i in 0..k {
        q[(i, i)] = T::ONE;
    }

    let req = Qr::<T>::solve_scratch_req(m, n, k, exec);
    let mut buf = MemBuffer::new(req);
    qr.apply_q_in_place(q.view_mut(), exec, MemStack::new(&mut buf))?;

    Ok(q)
}

/// Compute `out = alpha * op_a(A) * op_b(B)` with explicit conjugation flags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_conj_into<T: KernelScalar>(
    a: MatrixView<'_, T>,
    conj_a: Conj,
    b: MatrixView<'_, T>,
    conj_b: Conj,
    mut out: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<(), SolveError> {
    let (m, k) = a.shape();
    let (bk, n) = b.shape();

    if k != bk {
        return Err(SolveError::DimensionMismatch {
            expected: (k, n),
            actual: (bk, n),
        });
    }

    if out.shape() != (m, n) {
        return Err(SolveError::DimensionMismatch {
            expected: (m, n),
            actual: out.shape(),
        });
    }

    if m == 0 || n == 0 || k == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            out.fill(T::ZERO);
        }

        return Ok(());
    }

    let req = gemm_scratch_req::<T>(m, k, n, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    gemm_conj(
        a,
        conj_a,
        b,
        conj_b,
        out,
        accum,
        alpha,
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;

    Ok(())
}

/// Allocate a contiguous row-major `Vec<T>` storing `op_a(A) * op_b(B)` (`m × n`).
pub(crate) fn gemm_row_major_vec<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans_a: ConjTrans,
    b: MatrixView<'_, T>,
    trans_b: ConjTrans,
) -> Result<(Vec<T>, usize, usize), SolveError> {
    let (a_view, conj_a) = view_and_conj(a, trans_a);
    let (b_view, conj_b) = view_and_conj(b, trans_b);

    let m = a_view.nrows();
    let k = a_view.ncols();
    let n = b_view.ncols();

    if k != b_view.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (k, n),
            actual: b_view.shape(),
        });
    }

    let len = checked_product(&[m, n])?;
    let mut data = zeroed_vec::<T>(len)?;

    if m == 0 || n == 0 || k == 0 {
        return Ok((data, m, n));
    }

    let out_view = MatrixViewMut::from_row_major(&mut data, m, n)?;
    gemm_conj_into(
        a_view,
        conj_a,
        b_view,
        conj_b,
        out_view,
        Accum::Replace,
        T::ONE,
    )?;

    Ok((data, m, n))
}

/// Copy `src` into a newly allocated column-major `Mat<T>` storing `src^H`.
pub(crate) fn adjoint_mat<T: KernelScalar>(src: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    let (m, n) = src.shape();
    let out = Mat::try_from_fn(n, m, |r, c| src[(c, r)].conj())?;

    Ok(out)
}

/// Determine the smallest retained rank `r <= max_rank` such that the discarded tail singular
/// value energy satisfies `sum_{j >= r} sigma_j^2 <= max_tail_sq`.
pub(crate) fn truncated_rank_tail_sq<R: Float>(
    singular_values: &[R],
    max_tail_sq: f64,
    max_rank: usize,
) -> usize {
    if singular_values.is_empty() || max_rank == 0 {
        return 0;
    }

    let mut tail_sq = 0.0_f64;
    let mut kept = singular_values.len();

    for (idx, &sv) in singular_values.iter().enumerate().rev() {
        let v = sv.to_f64();
        let next_tail = tail_sq + v * v;

        if v <= 0.0 || next_tail <= max_tail_sq {
            tail_sq = next_tail;
            kept = idx;
        } else {
            break;
        }
    }

    kept.min(max_rank)
}

/// Compute thin upper-triangular factor `R` (`min(m, n) × n`) from Householder QR of `mat` (`m × n`).
pub(crate) fn thin_qr_r<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    if k == 0 {
        return Ok(Mat::try_zeros(0, n)?);
    }

    let qr = Qr::new(mat)?;
    let factors = qr.factors();
    let mut r = Mat::try_zeros(k, n)?;

    for col in 0..n {
        let max_row = (col + 1).min(k);

        for row in 0..max_row {
            r[(row, col)] = factors[(row, col)];
        }
    }

    Ok(r)
}

/// Compute thin LQ factors `(L, Q)` where `L` is `m × k` and `Q` is `k × n` with `k = min(m, n)`
/// and `L * Q == mat`, `Q * Q^H == I_k`.
pub(crate) fn thin_lq_l_and_q<T: KernelScalar>(
    mat: MatrixView<'_, T>,
) -> Result<(Mat<T>, Mat<T>), SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    if k == 0 {
        return Ok((Mat::try_zeros(m, 0)?, Mat::try_zeros(0, n)?));
    }

    let lq = Lq::new(mat)?;
    let l = lq.l_mat();
    let q = lq.q_mat()?;

    Ok((l, q))
}

/// Solve `A * G^T = M` for `A` (`n_mode × r`), equivalently `G * A^T = M^T` where `G` (`r × r`)
/// is a Hermitian (nearly) positive definite Gram matrix.
///
/// Attempts fast Cholesky first, falling back to equilibrated LU and finally minimum-norm SVD
/// if `G` is numerically singular or indefinite.
pub(crate) fn solve_gram_right<T: KernelScalar>(
    gram: MatrixView<'_, T>,
    rhs_m: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    let r = gram.nrows();
    let n_mode = rhs_m.nrows();

    if gram.ncols() != r {
        return Err(SolveError::NonSquare);
    }

    if rhs_m.ncols() != r {
        return Err(SolveError::DimensionMismatch {
            expected: (n_mode, r),
            actual: rhs_m.shape(),
        });
    }

    if r == 0 || n_mode == 0 {
        return Ok(Mat::try_zeros(n_mode, r)?);
    }

    // Build `M^T` (`r × n_mode`, plain transpose without conjugation).
    let m_trans = Mat::try_from_fn(r, n_mode, |row, col| rhs_m[(col, row)])?;

    let sol_trans = if let Ok(chol) = Cholesky::new(gram, Side::Lower) {
        match chol.solve(m_trans.view()) {
            Ok(sol) => sol,
            Err(_) => solve_gram_fallback(gram, m_trans.view())?,
        }
    } else {
        solve_gram_fallback(gram, m_trans.view())?
    };

    // Transpose back: `A = (A^T)^T` (`n_mode × r`).
    let factor = Mat::try_from_fn(n_mode, r, |row, col| sol_trans[(col, row)])?;

    Ok(factor)
}

fn solve_gram_fallback<T: KernelScalar>(
    gram: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    if let Ok(lu) = Lu::factor_with(gram, LuOptions::default())
        && let Ok(sol) = lu.solve(rhs)
    {
        return Ok(sol);
    }

    let svd = Svd::new(gram, SvdJob::Thin)?;

    svd.solve(rhs)
}
