use gemmstone_dense::{Complex, ConjTrans, Float, KernelScalar, Mat, MatrixView};

pub(crate) trait TestField: KernelScalar {
    fn from_re_im(re: f64, im: f64) -> Self;
}

impl TestField for f32 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re as f32
    }
}

impl TestField for f64 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
}

impl TestField for Complex<f32> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re as f32, im as f32)
    }
}

impl TestField for Complex<f64> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re, im)
    }
}

pub(crate) fn deterministic_val<T: TestField>(seed: usize) -> T {
    let re = (((seed.wrapping_mul(37) + 13) % 97) as f64 / 48.0) - 1.0;
    let im = (((seed.wrapping_mul(53) + 7) % 89) as f64 / 44.0) - 1.0;
    T::from_re_im(re, im)
}

pub(crate) fn well_conditioned_matrix<T: TestField>(n: usize) -> Mat<T> {
    let diag_boost = (n as f64) * 1.5 + 2.0;

    Mat::from_fn(n, n, |r, c| {
        let base = deterministic_val::<T>(r * 131 + c * 17 + 5);

        if r == c {
            base + T::from_real(T::Real::from_f64(diag_boost))
        } else {
            base
        }
    })
}

pub(crate) fn hpd_matrix<T: TestField>(n: usize) -> Mat<T> {
    // Build A = M^H * M + n * I (strictly Hermitian positive definite).
    let m = Mat::from_fn(n, n, |r, c| deterministic_val::<T>(r * 73 + c * 29 + 3));
    let mut a = Mat::<T>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let mut sum = T::ZERO;

            for k in 0..n {
                sum = gemmstone_core::Arithmetic::mul_add(m[(k, i)].conj(), m[(k, j)], sum);
            }

            if i == j {
                sum = T::from_real(sum.real() + T::Real::from_f64(n as f64 + 2.0));
            }

            a[(i, j)] = sum;
        }
    }

    a
}

pub(crate) fn op_apply<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans: ConjTrans,
    r: usize,
    c: usize,
) -> T {
    match trans {
        ConjTrans::NoTrans => a[(r, c)],
        ConjTrans::Trans => a[(c, r)],
        ConjTrans::ConjTrans => a[(c, r)].conj(),
    }
}

pub(crate) fn max_abs_diff<T: KernelScalar>(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> f64 {
    assert_eq!(a.shape(), b.shape());

    let mut worst = 0.0_f64;

    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let d = (a[(r, c)] - b[(r, c)]).abs().to_f64();

            if d > worst {
                worst = d;
            }
        }
    }

    worst
}

pub(crate) fn max_abs<T: KernelScalar>(a: MatrixView<'_, T>) -> f64 {
    let mut worst = 0.0_f64;

    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let v = a[(r, c)].abs().to_f64();

            if v > worst {
                worst = v;
            }
        }
    }

    worst
}
