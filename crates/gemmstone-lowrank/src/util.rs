//! Shared internal dense linear algebra helpers for low-rank and hierarchical algorithms.
#![forbid(unsafe_code)]

use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Executor, Float, KernelScalar, MatrixView, MatrixViewMut,
    MemBuffer, MemStack, SolveError, VectorView, VectorViewMut,
};
use gemmstone_dense::{Qr, Svd, SvdJob};
use gemmstone_kernels::{gemm_conj, gemm_scratch_req, gemv};
use gemmstone_matrix::Mat;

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

/// Compute thin orthonormal factor `Q` (`m × min(m, n)`) from Householder QR of `mat` (`m × n`).
pub(crate) fn thin_qr_q<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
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

    let req = Qr::<T>::solve_scratch_req(m, n, k, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    qr.apply_q_in_place(q.view_mut(), Executor::Seq, MemStack::new(&mut buf))?;

    Ok(q)
}

/// Compute thin QR factors `(Q, R)` where `Q` is `m × k` and `R` is `k × n` with `k = min(m, n)`.
pub(crate) fn thin_qr_q_and_r<T: KernelScalar>(
    mat: MatrixView<'_, T>,
) -> Result<(Mat<T>, Mat<T>), SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    if k == 0 {
        return Ok((Mat::try_zeros(m, 0)?, Mat::try_zeros(0, n)?));
    }

    let qr = Qr::new(mat)?;
    let mut q = Mat::try_zeros(m, k)?;

    for i in 0..k {
        q[(i, i)] = T::ONE;
    }

    let req = Qr::<T>::solve_scratch_req(m, n, k, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    qr.apply_q_in_place(q.view_mut(), Executor::Seq, MemStack::new(&mut buf))?;

    let factors = qr.factors();
    let mut r = Mat::try_zeros(k, n)?;

    for col in 0..n {
        let max_row = (col + 1).min(k);

        for row in 0..max_row {
            r[(row, col)] = factors[(row, col)];
        }
    }

    Ok((q, r))
}

/// Allocate and compute `alpha * op_a(A) * op_b(B)` via `gemm_conj`.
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

/// Compute `out = alpha * op_a(A) * op_b(B)` (`Accum::Replace`) or accumulate (`Accum::Add`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_into<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans_a: ConjTrans,
    b: MatrixView<'_, T>,
    trans_b: ConjTrans,
    mut out: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<(), SolveError> {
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
        a_view,
        conj_a,
        b_view,
        conj_b,
        out,
        accum,
        alpha,
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;

    Ok(())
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

/// Compute `y += alpha * conj(A) * x` (for `Trans` of conjugated factors).
pub(crate) fn gemv_conj_notrans_add<T: KernelScalar>(
    a: MatrixView<'_, T>,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    alpha: T,
) -> Result<(), SolveError> {
    let (m, n) = a.shape();

    if x.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (x.len(), 1),
        });
    }

    if y.len() != m {
        return Err(SolveError::DimensionMismatch {
            expected: (m, 1),
            actual: (y.len(), 1),
        });
    }

    if m == 0 || n == 0 || alpha == T::ZERO {
        return Ok(());
    }

    if T::IS_REAL {
        gemv(a, ConjTrans::NoTrans, x, y, Accum::Add, alpha)?;
        return Ok(());
    }

    for i in 0..m {
        let mut acc = T::ZERO;

        for j in 0..n {
            acc = Arithmetic::mul_add(a[(i, j)].conj(), x[j], acc);
        }

        y[i] = Arithmetic::mul_add(alpha, acc, y[i]);
    }

    Ok(())
}

/// Determine how many leading singular values to retain under a relative Frobenius energy
/// tolerance `tol` and cap `max_rank`.
pub(crate) fn truncated_rank_frobenius<R: Float>(
    singular_values: &[R],
    tol: f64,
    max_rank: usize,
) -> usize {
    if singular_values.is_empty() || max_rank == 0 {
        return 0;
    }

    let s0 = singular_values[0].to_f64();

    if !s0.is_finite() || s0 <= 0.0 {
        return 0;
    }

    let mut total_sq = 0.0_f64;

    for &sv in singular_values {
        let v = sv.to_f64();
        total_sq += v * v;
    }

    if total_sq <= 0.0 {
        return 0;
    }

    let thresh_sq = (tol * tol) * total_sq;
    let mut tail_sq = 0.0_f64;
    let mut kept = singular_values.len();

    for (idx, &sv) in singular_values.iter().enumerate().rev() {
        let v = sv.to_f64();
        let next_tail = tail_sq + v * v;

        if v <= 0.0 || next_tail <= thresh_sq {
            tail_sq = next_tail;
            kept = idx;
        } else {
            break;
        }
    }

    kept.min(max_rank)
}

/// Compute a truncated thin left orthonormal basis `U` (`m × k`) of `mat` (`m × n`) via SVD.
pub(crate) fn truncated_left_basis<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    tol: f64,
    max_rank: usize,
) -> Result<Mat<T>, SolveError> {
    let (m, n) = mat.shape();

    if m == 0 || n == 0 || max_rank == 0 {
        return Ok(Mat::try_zeros(m, 0)?);
    }

    let svd = Svd::new(mat, SvdJob::Thin)?;
    let rank = truncated_rank_frobenius(svd.singular_values(), tol, max_rank);

    if rank == 0 {
        return Ok(Mat::try_zeros(m, 0)?);
    }

    let u_view = svd.u().slice(0..m, 0..rank)?;

    Ok(Mat::try_from_view(u_view)?)
}

/// Compute the 2-norm squared of a slice in `f64` precision.
#[inline]
pub(crate) fn norm2_sq_f64<T: KernelScalar>(v: &[T]) -> f64 {
    let mut sum = 0.0_f64;

    for &x in v {
        let a = x.abs().to_f64();
        sum += a * a;
    }

    sum
}

/// Compute the Hermitian inner product `a^H b = sum_i conj(a[i]) * b[i]` in working precision.
#[inline]
pub(crate) fn dot_hermitian<T: KernelScalar>(a: &[T], b: &[T]) -> T {
    let mut sum = T::ZERO;

    for (&ai, &bi) in a.iter().zip(b.iter()) {
        sum = Arithmetic::mul_add(ai.conj(), bi, sum);
    }

    sum
}

/// Copy a dense matrix `src` into a newly allocated `Mat<T>` storing `src^H`.
pub(crate) fn adjoint_mat<T: KernelScalar>(src: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    let (m, n) = src.shape();
    let out = Mat::try_from_fn(n, m, |r, c| src[(c, r)].conj())?;

    Ok(out)
}
