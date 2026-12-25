use super::*;
#[cfg(not(miri))]
use crate::GemmBackendPolicy;
#[cfg(not(miri))]
use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{Arithmetic, Complex, Float, Layout, Magnitude, MemBuffer};

fn is_in_side(r: usize, c: usize, side: Side) -> bool {
    match side {
        Side::Lower => c <= r,
        Side::Upper => r <= c,
    }
}

fn is_nan_field<T: KernelScalar>(x: T) -> bool {
    x.real().is_nan() || x.imag().is_nan()
}

trait TestScalar: KernelScalar {
    const TOL: f64;
    fn make(seed: usize) -> Self;
    fn make_nan() -> Self;
    fn make_noisy_diag(seed: usize) -> Self;
    fn close(a: Self, b: Self, scale: f64) -> bool;
}

impl TestScalar for f32 {
    const TOL: f64 = 2e-4;
    fn make(seed: usize) -> Self {
        ((seed * 7 + 3) % 37) as f32 * 0.125 - 2.25
    }
    fn make_nan() -> Self {
        f32::NAN
    }
    fn make_noisy_diag(seed: usize) -> Self {
        Self::make(seed)
    }
    fn close(a: Self, b: Self, scale: f64) -> bool {
        (a as f64 - b as f64).abs() <= Self::TOL * scale
    }
}

impl TestScalar for f64 {
    const TOL: f64 = 1e-11;
    fn make(seed: usize) -> Self {
        ((seed * 7 + 3) % 37) as f64 * 0.125 - 2.25
    }
    fn make_nan() -> Self {
        f64::NAN
    }
    fn make_noisy_diag(seed: usize) -> Self {
        Self::make(seed)
    }
    fn close(a: Self, b: Self, scale: f64) -> bool {
        (a - b).abs() <= Self::TOL * scale
    }
}

impl TestScalar for Complex<f32> {
    const TOL: f64 = 3e-4;
    fn make(seed: usize) -> Self {
        Complex::from_cartesian(
            ((seed * 7 + 3) % 37) as f32 * 0.125 - 2.25,
            ((seed * 11 + 5) % 31) as f32 * 0.125 - 1.75,
        )
    }
    fn make_nan() -> Self {
        Complex::from_cartesian(f32::NAN, f32::NAN)
    }
    fn make_noisy_diag(seed: usize) -> Self {
        // Non-zero imaginary component on input diagonal to verify `herk` zeroes `Im(C[i, i])`.
        Complex::from_cartesian(((seed * 5 + 1) % 19) as f32 * 0.25, 0.375)
    }
    fn close(a: Self, b: Self, scale: f64) -> bool {
        (a.re as f64 - b.re as f64).abs() <= Self::TOL * scale
            && (a.im as f64 - b.im as f64).abs() <= Self::TOL * scale
    }
}

impl TestScalar for Complex<f64> {
    const TOL: f64 = 1e-11;
    fn make(seed: usize) -> Self {
        Complex::from_cartesian(
            ((seed * 7 + 3) % 37) as f64 * 0.125 - 2.25,
            ((seed * 11 + 5) % 31) as f64 * 0.125 - 1.75,
        )
    }
    fn make_nan() -> Self {
        Complex::from_cartesian(f64::NAN, f64::NAN)
    }
    fn make_noisy_diag(seed: usize) -> Self {
        Complex::from_cartesian(((seed * 5 + 1) % 19) as f64 * 0.25, 0.375)
    }
    fn close(a: Self, b: Self, scale: f64) -> bool {
        (a.re - b.re).abs() <= Self::TOL * scale && (a.im - b.im).abs() <= Self::TOL * scale
    }
}

fn verify_syrk_all_modes<T: TestScalar>() {
    let dims: &[(usize, usize)] = if cfg!(miri) {
        if size_of::<T>() == 8 {
            &[(0, 3), (5, 0), (5, 3), (33, 1)]
        } else {
            &[(5, 3)]
        }
    } else {
        &[
            (0, 0),
            (0, 5),
            (1, 0),
            (1, 1),
            (1, 17),
            (15, 0),
            (15, 7),
            (16, 16),
            (32, 19),
            (33, 17),
            (97, 35),
        ]
    };
    let alphas_all = [T::ZERO, T::ONE, -T::ONE, T::make(4)];
    let alphas_miri = [T::ZERO, T::make(4)];
    let alphas: &[T] = if cfg!(miri) {
        &alphas_miri
    } else {
        &alphas_all
    };

    for &(n, k) in dims {
        let mut buf = MemBuffer::new(syrk_scratch_req::<T>(n, k, Executor::Seq));
        for side in [Side::Lower, Side::Upper] {
            for trans in [SyrkTrans::NoTrans, SyrkTrans::Trans] {
                let (a_rows, a_cols) = match trans {
                    SyrkTrans::NoTrans => (n, k),
                    SyrkTrans::Trans => (k, n),
                };
                let a_data: Vec<T> = (0..a_rows * a_cols).map(T::make).collect();
                let a_view = MatrixView::from_row_major(&a_data, a_rows, a_cols).unwrap();

                for accum in [Accum::Replace, Accum::Add] {
                    for &alpha in alphas {
                        let mut c_init = vec![T::make_nan(); n * n];
                        for r in 0..n {
                            for col in 0..n {
                                if is_in_side(r, col, side) && accum == Accum::Add {
                                    c_init[r * n + col] = T::make(r * 13 + col * 7 + 100);
                                }
                                // Note: for Accum::Replace, BOTH active and opposite triangles
                                // start filled with NaN! Active must be overwritten cleanly;
                                // opposite strict triangle must stay NaN!
                            }
                        }
                        let mut c_actual = c_init.clone();
                        syrk(
                            side,
                            trans,
                            a_view,
                            MatrixViewMut::from_row_major(&mut c_actual, n, n).unwrap(),
                            accum,
                            alpha,
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();

                        for r in 0..n {
                            for col in 0..n {
                                let got = c_actual[r * n + col];
                                if !is_in_side(r, col, side) {
                                    assert!(
                                        is_nan_field(got),
                                        "syrk touched opposite triangle at ({r}, {col}) for n={n}, k={k}, side={side:?}"
                                    );
                                    continue;
                                }
                                let mut dot = T::ZERO;
                                if k > 0 && alpha != T::ZERO {
                                    for p in 0..k {
                                        let ai = match trans {
                                            SyrkTrans::NoTrans => a_view[(r, p)],
                                            SyrkTrans::Trans => a_view[(p, r)],
                                        };
                                        let aj = match trans {
                                            SyrkTrans::NoTrans => a_view[(col, p)],
                                            SyrkTrans::Trans => a_view[(p, col)],
                                        };
                                        dot = gemmstone_core::Arithmetic::mul_add(ai, aj, dot);
                                    }
                                }
                                let term = if k == 0 || alpha == T::ZERO {
                                    T::ZERO
                                } else {
                                    KernelScalar::mul_fast(alpha, dot)
                                };
                                let expected = match accum {
                                    Accum::Replace => term,
                                    Accum::Add => c_init[r * n + col] + term,
                                };
                                let scale = (k.max(1) as f64) * (1.0 + expected.abs().to_f64());
                                assert!(
                                    T::close(got, expected, scale),
                                    "syrk mismatch n={n} k={k} side={side:?} trans={trans:?} accum={accum:?} ({r},{col}): got={got:?} expected={expected:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn verify_herk_all_modes<T: TestScalar>() {
    let dims: &[(usize, usize)] = if cfg!(miri) {
        if size_of::<T>() == 16 {
            &[(0, 2), (5, 0), (5, 3), (33, 1)]
        } else {
            &[(5, 3)]
        }
    } else {
        &[
            (0, 0),
            (1, 0),
            (1, 9),
            (15, 7),
            (16, 16),
            (32, 19),
            (33, 17),
            (97, 35),
        ]
    };
    let alphas_all = [
        T::Real::from_f64(0.0),
        T::Real::from_f64(1.0),
        T::Real::from_f64(-1.0),
        T::Real::from_f64(1.75),
    ];
    let alphas_miri = [T::Real::from_f64(0.0), T::Real::from_f64(1.75)];
    let alphas: &[T::Real] = if cfg!(miri) {
        &alphas_miri
    } else {
        &alphas_all
    };

    for &(n, k) in dims {
        let mut buf = MemBuffer::new(herk_scratch_req::<T>(n, k, Executor::Seq));
        for side in [Side::Lower, Side::Upper] {
            for trans in [HerkTrans::NoTrans, HerkTrans::ConjTrans] {
                let (a_rows, a_cols) = match trans {
                    HerkTrans::NoTrans => (n, k),
                    HerkTrans::ConjTrans => (k, n),
                };
                let a_data: Vec<T> = (0..a_rows * a_cols).map(T::make).collect();
                let a_view = MatrixView::from_row_major(&a_data, a_rows, a_cols).unwrap();

                for accum in [Accum::Replace, Accum::Add] {
                    for &alpha in alphas {
                        let mut c_init = vec![T::make_nan(); n * n];
                        for r in 0..n {
                            for col in 0..n {
                                if is_in_side(r, col, side) && accum == Accum::Add {
                                    c_init[r * n + col] = if r == col {
                                        T::make_noisy_diag(r)
                                    } else {
                                        T::make(r * 17 + col * 5 + 50)
                                    };
                                }
                            }
                        }
                        let mut c_actual = c_init.clone();
                        herk(
                            side,
                            trans,
                            a_view,
                            MatrixViewMut::from_row_major(&mut c_actual, n, n).unwrap(),
                            accum,
                            alpha,
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();

                        for r in 0..n {
                            for col in 0..n {
                                let got = c_actual[r * n + col];
                                if !is_in_side(r, col, side) {
                                    assert!(
                                        is_nan_field(got),
                                        "herk touched opposite triangle at ({r}, {col}) for n={n}, k={k}, side={side:?}"
                                    );
                                    continue;
                                }
                                if (k == 0 || alpha == <T::Real as Zero>::ZERO)
                                    && accum == Accum::Add
                                {
                                    assert_eq!(got, c_init[r * n + col]);
                                    continue;
                                }
                                if r == col {
                                    assert_eq!(
                                        got.imag(),
                                        <T::Real as Zero>::ZERO,
                                        "herk diagonal must be strictly real at ({r}, {r}): got={got:?}"
                                    );
                                    let mut diag_re = <T::Real as Zero>::ZERO;
                                    if k > 0 && alpha != <T::Real as Zero>::ZERO {
                                        for p in 0..k {
                                            let v = match trans {
                                                HerkTrans::NoTrans => a_view[(r, p)],
                                                HerkTrans::ConjTrans => a_view[(p, r)],
                                            };
                                            diag_re += v.abs_sq();
                                        }
                                    }
                                    let term = alpha * diag_re;
                                    let expected_re = match accum {
                                        Accum::Replace => term,
                                        Accum::Add => c_init[r * n + r].real() + term,
                                    };
                                    let expected = T::from_real(expected_re);
                                    let scale = (k.max(1) as f64) * (1.0 + expected.abs().to_f64());
                                    assert!(
                                        T::close(got, expected, scale),
                                        "herk diag mismatch n={n} k={k} ({r},{r}): got={got:?} expected={expected:?}"
                                    );
                                } else {
                                    let mut dot = T::ZERO;
                                    if k > 0 && alpha != <T::Real as Zero>::ZERO {
                                        for p in 0..k {
                                            let (ai, aj) = match trans {
                                                HerkTrans::NoTrans => {
                                                    (a_view[(r, p)], a_view[(col, p)].conj())
                                                }
                                                HerkTrans::ConjTrans => {
                                                    (a_view[(p, r)].conj(), a_view[(p, col)])
                                                }
                                            };
                                            dot = gemmstone_core::Arithmetic::mul_add(ai, aj, dot);
                                        }
                                    }
                                    let term = if k == 0 || alpha == <T::Real as Zero>::ZERO {
                                        T::ZERO
                                    } else {
                                        dot.scale(alpha)
                                    };
                                    let expected = match accum {
                                        Accum::Replace => term,
                                        Accum::Add => c_init[r * n + col] + term,
                                    };
                                    let scale = (k.max(1) as f64) * (1.0 + expected.abs().to_f64());
                                    assert!(
                                        T::close(got, expected, scale),
                                        "herk off-diag mismatch n={n} k={k} side={side:?} trans={trans:?} accum={accum:?} ({r},{col}): got={got:?} expected={expected:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn syrk_f32_f64_c32_c64_comprehensive() {
    verify_syrk_all_modes::<f32>();
    verify_syrk_all_modes::<f64>();
    verify_syrk_all_modes::<Complex<f32>>();
    verify_syrk_all_modes::<Complex<f64>>();
}

#[test]
fn herk_f32_f64_c32_c64_comprehensive() {
    verify_herk_all_modes::<f32>();
    verify_herk_all_modes::<f64>();
    verify_herk_all_modes::<Complex<f32>>();
    verify_herk_all_modes::<Complex<f64>>();
}

#[test]
fn alpha_zero_with_nan_in_a_and_c_and_shape_validation() {
    // When alpha == 0, A may contain NaN without poisoning C:
    // - Accum::Replace overwrites the active triangle of C (initially NaN) with 0.0
    //   while leaving the opposite strict triangle NaN.
    // - Accum::Add leaves C completely untouched.
    let n = 35usize;
    let k = 19usize;
    let a_nan = vec![Complex::from_cartesian(f64::NAN, f64::NAN); n * k];
    let av = MatrixView::from_row_major(&a_nan, n, k).unwrap();
    let mut buf = MemBuffer::new(syrk_scratch_req::<Complex<f64>>(n, k, Executor::Seq));

    for side in [Side::Lower, Side::Upper] {
        let mut c_rep = vec![Complex::from_cartesian(f64::NAN, f64::NAN); n * n];
        syrk(
            side,
            SyrkTrans::NoTrans,
            av,
            MatrixViewMut::from_row_major(&mut c_rep, n, n).unwrap(),
            Accum::Replace,
            Complex::ZERO,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        for r in 0..n {
            for col in 0..n {
                if is_in_side(r, col, side) {
                    assert_eq!(c_rep[r * n + col], Complex::ZERO);
                } else {
                    assert!(is_nan_field(c_rep[r * n + col]));
                }
            }
        }

        let mut c_herk = vec![Complex::from_cartesian(f64::NAN, f64::NAN); n * n];
        herk(
            side,
            HerkTrans::NoTrans,
            av,
            MatrixViewMut::from_row_major(&mut c_herk, n, n).unwrap(),
            Accum::Replace,
            0.0,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        for r in 0..n {
            for col in 0..n {
                if is_in_side(r, col, side) {
                    assert_eq!(c_herk[r * n + col], Complex::ZERO);
                } else {
                    assert!(is_nan_field(c_herk[r * n + col]));
                }
            }
        }

        let mut c_add = vec![Complex::from_cartesian(f64::NAN, f64::NAN); n * n];
        for r in 0..n {
            for col in 0..n {
                if is_in_side(r, col, side) {
                    c_add[r * n + col] = Complex::from_cartesian(3.25, -1.5);
                }
            }
        }
        let before = c_add.clone();
        syrk(
            side,
            SyrkTrans::NoTrans,
            av,
            MatrixViewMut::from_row_major(&mut c_add, n, n).unwrap(),
            Accum::Add,
            Complex::ZERO,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        herk(
            side,
            HerkTrans::NoTrans,
            av,
            MatrixViewMut::from_row_major(&mut c_add, n, n).unwrap(),
            Accum::Add,
            0.0,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        for r in 0..n {
            for col in 0..n {
                if is_in_side(r, col, side) {
                    assert_eq!(c_add[r * n + col], before[r * n + col]);
                } else {
                    assert!(is_nan_field(c_add[r * n + col]));
                }
            }
        }
    }

    // Shape errors checked even when alpha == 0 or k == 0.
    let mut non_sq = vec![0.0_f64; 12];
    assert_eq!(
        syrk(
            Side::Lower,
            SyrkTrans::NoTrans,
            MatrixView::from_row_major(&[1.0_f64; 6], 3, 2).unwrap(),
            MatrixViewMut::from_row_major(&mut non_sq, 3, 4).unwrap(),
            Accum::Replace,
            0.0,
            Executor::Seq,
            MemStack::new(&mut []),
        ),
        Err(ShapeError::ShapeMismatch {
            expected: (3, 3),
            actual: (3, 4),
        })
    );
    let mut sq = vec![0.0_f64; 9];
    assert_eq!(
        syrk(
            Side::Lower,
            SyrkTrans::NoTrans,
            MatrixView::from_row_major(&[1.0_f64; 8], 4, 2).unwrap(),
            MatrixViewMut::from_row_major(&mut sq, 3, 3).unwrap(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut []),
        ),
        Err(ShapeError::ShapeMismatch {
            expected: (3, 2),
            actual: (4, 2),
        })
    );
    assert_eq!(
        herk(
            Side::Upper,
            HerkTrans::ConjTrans,
            MatrixView::from_row_major(&[1.0_f64; 8], 2, 4).unwrap(),
            MatrixViewMut::from_row_major(&mut sq, 3, 3).unwrap(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut []),
        ),
        Err(ShapeError::ShapeMismatch {
            expected: (2, 3),
            actual: (2, 4),
        })
    );

    // ConjTrans conversions:
    assert_eq!(
        SyrkTrans::try_from(ConjTrans::NoTrans),
        Ok(SyrkTrans::NoTrans)
    );
    assert_eq!(SyrkTrans::try_from(ConjTrans::Trans), Ok(SyrkTrans::Trans));
    assert_eq!(
        SyrkTrans::try_from(ConjTrans::ConjTrans),
        Err(ConjTrans::ConjTrans)
    );
    assert_eq!(ConjTrans::from(SyrkTrans::Trans), ConjTrans::Trans);

    assert_eq!(
        HerkTrans::try_from(ConjTrans::NoTrans),
        Ok(HerkTrans::NoTrans)
    );
    assert_eq!(
        HerkTrans::try_from(ConjTrans::ConjTrans),
        Ok(HerkTrans::ConjTrans)
    );
    assert_eq!(HerkTrans::try_from(ConjTrans::Trans), Err(ConjTrans::Trans));
    assert_eq!(ConjTrans::from(HerkTrans::ConjTrans), ConjTrans::ConjTrans);
}

#[test]
fn negative_and_non_unit_strides_preserve_padding_and_opposite_nan_triangle() {
    let sizes: &[usize] = if cfg!(miri) {
        &[9usize]
    } else {
        &[15usize, 33, 65]
    };
    let k = if cfg!(miri) { 7usize } else { 23usize };
    for &n in sizes {
        // Non-unit strided A (`rs = 2 * k + 3, cs = 2`) with reversed rows & cols:
        let a_rs = 2 * k + 3;
        let a_cs = 2usize;
        let mut a_raw = vec![Complex::from_cartesian(f64::NAN, f64::NAN); n * a_rs + 5];
        for r in 0..n {
            for p in 0..k {
                a_raw[2 + r * a_rs + p * a_cs] = Complex::<f64>::make(r * 29 + p * 7 + 3);
            }
        }
        let a_pos = MatrixView::from_layout(
            &a_raw[2..],
            Layout::strided(n, k, a_rs as isize, a_cs as isize).unwrap(),
        )
        .unwrap();
        let a_neg = a_pos.reverse_rows().reverse_cols();

        // Non-unit strided C (`rs = 3 * n + 5, cs = 3`) with reversed rows & cols,
        // padding cells set to canary `(-888.0, 777.0)` and opposite strict triangle set to `NaN`!
        let canary = Complex::from_cartesian(-888.0_f64, 777.0);
        let c_rs = 3 * n + 5;
        let c_cs = 3usize;
        let mut buf = MemBuffer::new(herk_scratch_req::<Complex<f64>>(n, k, Executor::Seq));

        for side in [Side::Lower, Side::Upper] {
            let raw_len = n * c_rs + 7;
            let mut c_raw = vec![canary; raw_len];
            let mut c_view = MatrixViewMut::from_layout(
                &mut c_raw[3..],
                Layout::strided(n, n, c_rs as isize, c_cs as isize).unwrap(),
            )
            .unwrap()
            .into_reverse_rows()
            .into_reverse_cols();

            for r in 0..n {
                for col in 0..n {
                    c_view[(r, col)] = if is_in_side(r, col, side) {
                        if r == col {
                            Complex::from_cartesian(2.0, 99.0)
                        } else {
                            Complex::<f64>::make(r * 11 + col * 3 + 1)
                        }
                    } else {
                        Complex::<f64>::make_nan()
                    };
                }
            }

            // Reference snapshot of logical C before update:
            let mut c_before = vec![Complex::ZERO; n * n];
            for r in 0..n {
                for col in 0..n {
                    c_before[r * n + col] = c_view[(r, col)];
                }
            }

            herk(
                side,
                HerkTrans::NoTrans,
                a_neg,
                c_view.reborrow(),
                Accum::Add,
                -0.75,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();

            let mut used = vec![false; raw_len];
            for r in 0..n {
                for col in 0..n {
                    // Map reversed logical `(r, col)` back to physical index in `c_raw`:
                    let phys_r = n - 1 - r;
                    let phys_c = n - 1 - col;
                    used[3 + phys_r * c_rs + phys_c * c_cs] = true;

                    let got = c_view[(r, col)];
                    if !is_in_side(r, col, side) {
                        assert!(is_nan_field(got));
                    } else if r == col {
                        assert_eq!(got.imag(), 0.0);
                        let mut d = 0.0;
                        for p in 0..k {
                            d += a_neg[(r, p)].abs_sq();
                        }
                        let expected =
                            Complex::from_cartesian(c_before[r * n + r].real() - 0.75 * d, 0.0);
                        assert!(Complex::<f64>::close(got, expected, k as f64 * (1.0 + d)));
                    } else {
                        let mut dot = Complex::ZERO;
                        for p in 0..k {
                            dot = gemmstone_core::Arithmetic::mul_add(
                                a_neg[(r, p)],
                                a_neg[(col, p)].conj(),
                                dot,
                            );
                        }
                        let expected = c_before[r * n + col] + dot.scale(-0.75);
                        assert!(Complex::<f64>::close(
                            got,
                            expected,
                            k as f64 * (1.0 + expected.abs())
                        ));
                    }
                }
            }
            // Every non-logical padding slot in `c_raw` must still equal `canary`!
            for (idx, &val) in c_raw.iter().enumerate() {
                if !used[idx] {
                    assert_eq!(val, canary, "stride padding corrupted at raw index {idx}");
                }
            }
        }
    }
}

#[cfg(not(miri))]
#[test]
fn backend_policies_empty_stack_and_multithreaded_pool_parity() {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    for &(n, k) in &[(33usize, 25usize), (97, 65)] {
        // 1. Real f64 `syrk` across Auto, ForceSme2, ForceVector, ForceScalar,
        //    empty stack fallback, and multi-threaded `ThreadPool(4)` with forced parallel fission.
        let a_real: Vec<f64> = (0..k * n).map(f64::make).collect();
        let av_t = MatrixView::from_row_major(&a_real, k, n).unwrap();
        let mut ref_out = vec![f64::NAN; n * n];
        let mut seq_buf = MemBuffer::new(syrk_scratch_req::<f64>(n, k, Executor::Seq));

        syrk_with_options(
            Side::Lower,
            SyrkTrans::Trans,
            av_t,
            MatrixViewMut::from_row_major(&mut ref_out, n, n).unwrap(),
            Accum::Replace,
            1.25,
            Executor::Seq,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceScalar,
                ..Default::default()
            },
            MemStack::new(&mut seq_buf),
        )
        .unwrap();

        for backend in [
            GemmBackendPolicy::Auto,
            GemmBackendPolicy::ForceSme2,
            GemmBackendPolicy::ForceVector,
            GemmBackendPolicy::ForceScalar,
        ] {
            let mut par_buf = MemBuffer::new(syrk_scratch_req::<f64>(n, k, par_exec));
            let mut got = vec![f64::NAN; n * n];
            syrk_with_options(
                Side::Lower,
                SyrkTrans::Trans,
                av_t,
                MatrixViewMut::from_row_major(&mut got, n, n).unwrap(),
                Accum::Replace,
                1.25,
                par_exec,
                GemmDispatchOptions {
                    backend,
                    min_parallel_flops: Some(0),
                    max_parallel_lanes: None,
                },
                MemStack::new(&mut par_buf),
            )
            .unwrap();

            for r in 0..n {
                for col in 0..n {
                    if col <= r {
                        assert!(
                            f64::close(
                                got[r * n + col],
                                ref_out[r * n + col],
                                (k as f64) * (1.0 + ref_out[r * n + col].abs())
                            ),
                            "f64 parity mismatch backend={backend:?} n={n} ({r},{col})"
                        );
                    } else {
                        assert!(got[r * n + col].is_nan());
                    }
                }
            }
        }

        // Verify 0-byte MemStack fallback produces identical results without panicking:
        let mut tight = vec![f64::NAN; n * n];
        syrk(
            Side::Lower,
            SyrkTrans::Trans,
            av_t,
            MatrixViewMut::from_row_major(&mut tight, n, n).unwrap(),
            Accum::Replace,
            1.25,
            par_exec,
            MemStack::new(&mut []),
        )
        .unwrap();
        for r in 0..n {
            for col in 0..=r {
                assert!(f64::close(
                    tight[r * n + col],
                    ref_out[r * n + col],
                    (k as f64) * (1.0 + ref_out[r * n + col].abs())
                ));
            }
        }

        // 2. Complex<f64> `herk` (`Side::Upper`, `HerkTrans::ConjTrans`, `Accum::Add`) across
        //    all backends and `ThreadPool(4)`.
        let a_cplx: Vec<Complex<f64>> = (0..k * n).map(Complex::<f64>::make).collect();
        let av_c = MatrixView::from_row_major(&a_cplx, k, n).unwrap();
        let mut c_seed = vec![Complex::<f64>::make_nan(); n * n];
        for r in 0..n {
            for col in r..n {
                c_seed[r * n + col] = if r == col {
                    Complex::from_cartesian(4.5, -0.875)
                } else {
                    Complex::<f64>::make(r * 19 + col)
                };
            }
        }

        let mut c_ref = c_seed.clone();
        let mut c_seq_buf = MemBuffer::new(herk_scratch_req::<Complex<f64>>(n, k, Executor::Seq));
        herk_with_options(
            Side::Upper,
            HerkTrans::ConjTrans,
            av_c,
            MatrixViewMut::from_row_major(&mut c_ref, n, n).unwrap(),
            Accum::Add,
            -0.625,
            Executor::Seq,
            GemmDispatchOptions {
                backend: GemmBackendPolicy::ForceScalar,
                ..Default::default()
            },
            MemStack::new(&mut c_seq_buf),
        )
        .unwrap();

        for backend in [
            GemmBackendPolicy::Auto,
            GemmBackendPolicy::ForceSme2,
            GemmBackendPolicy::ForceVector,
        ] {
            let mut c_par_buf = MemBuffer::new(herk_scratch_req::<Complex<f64>>(n, k, par_exec));
            let mut c_got = c_seed.clone();
            herk_with_options(
                Side::Upper,
                HerkTrans::ConjTrans,
                av_c,
                MatrixViewMut::from_row_major(&mut c_got, n, n).unwrap(),
                Accum::Add,
                -0.625,
                par_exec,
                GemmDispatchOptions {
                    backend,
                    min_parallel_flops: Some(0),
                    max_parallel_lanes: None,
                },
                MemStack::new(&mut c_par_buf),
            )
            .unwrap();

            for r in 0..n {
                for col in 0..n {
                    if r <= col {
                        if r == col {
                            assert_eq!(c_got[r * n + col].im, 0.0);
                        }
                        assert!(
                            Complex::<f64>::close(
                                c_got[r * n + col],
                                c_ref[r * n + col],
                                (k as f64) * (1.0 + c_ref[r * n + col].abs())
                            ),
                            "Complex<f64> herk parity mismatch backend={backend:?} n={n} ({r},{col})"
                        );
                    } else {
                        assert!(is_nan_field(c_got[r * n + col]));
                    }
                }
            }
        }
    }
}

fn verify_syr2k_her2k<T: TestScalar>(alpha: T) {
    let dims: &[(usize, usize)] = if cfg!(miri) {
        if size_of::<T>() == 16 {
            &[(0, 3), (5, 0), (5, 3), (33, 1)]
        } else {
            &[(5, 3)]
        }
    } else {
        &[(0, 3), (5, 0), (15, 7), (49, 13), (80, 19)]
    };

    for &(n, k) in dims {
        for side in [Side::Lower, Side::Upper] {
            for accum in [Accum::Replace, Accum::Add] {
                // syr2k NoTrans and Trans
                for trans in [SyrkTrans::NoTrans, SyrkTrans::Trans] {
                    let (rows, cols) = match trans {
                        SyrkTrans::NoTrans => (n, k),
                        SyrkTrans::Trans => (k, n),
                    };
                    let a_data: Vec<T> = (0..rows * cols).map(|i| T::make(i * 3 + 1)).collect();
                    let b_data: Vec<T> = (0..rows * cols).map(|i| T::make(i * 5 + 7)).collect();
                    let a_v = MatrixView::from_row_major(&a_data, rows, cols).unwrap();
                    let b_v = MatrixView::from_row_major(&b_data, rows, cols).unwrap();

                    let mut c = vec![T::make_nan(); n * n];
                    for r in 0..n {
                        for col in 0..n {
                            if is_in_side(r, col, side) {
                                c[r * n + col] = T::make(r * 11 + col * 17 + 2);
                            }
                        }
                    }
                    let c_init = c.clone();
                    let mut buf = MemBuffer::new(syr2k_scratch_req::<T>(n, k, Executor::Seq));
                    syr2k(
                        side,
                        trans,
                        a_v,
                        b_v,
                        MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                        accum,
                        alpha,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    for r in 0..n {
                        for col in 0..n {
                            if !is_in_side(r, col, side) {
                                assert!(is_nan_field(c[r * n + col]));
                                continue;
                            }
                            let mut s1 = T::ZERO;
                            let mut s2 = T::ZERO;
                            for p in 0..k {
                                let (ar, bp, br, ap) = match trans {
                                    SyrkTrans::NoTrans => {
                                        (a_v[(r, p)], b_v[(col, p)], b_v[(r, p)], a_v[(col, p)])
                                    }
                                    SyrkTrans::Trans => {
                                        (a_v[(p, r)], b_v[(p, col)], b_v[(p, r)], a_v[(p, col)])
                                    }
                                };
                                s1 += ar * bp;
                                s2 += br * ap;
                            }
                            let expected = match accum {
                                Accum::Replace => alpha * (s1 + s2),
                                Accum::Add => c_init[r * n + col] + alpha * (s1 + s2),
                            };
                            assert!(
                                T::close(
                                    c[r * n + col],
                                    expected,
                                    (k.max(1) as f64) * (1.0 + expected.abs().to_f64())
                                ),
                                "syr2k mismatch n={n} k={k} side={side:?} trans={trans:?} ({r},{col})"
                            );
                        }
                    }
                }

                // her2k NoTrans and ConjTrans
                for trans in [HerkTrans::NoTrans, HerkTrans::ConjTrans] {
                    let (rows, cols) = match trans {
                        HerkTrans::NoTrans => (n, k),
                        HerkTrans::ConjTrans => (k, n),
                    };
                    let a_data: Vec<T> = (0..rows * cols).map(|i| T::make(i * 3 + 1)).collect();
                    let b_data: Vec<T> = (0..rows * cols).map(|i| T::make(i * 5 + 7)).collect();
                    let a_v = MatrixView::from_row_major(&a_data, rows, cols).unwrap();
                    let b_v = MatrixView::from_row_major(&b_data, rows, cols).unwrap();

                    let mut c = vec![T::make_nan(); n * n];
                    for r in 0..n {
                        for col in 0..n {
                            if is_in_side(r, col, side) {
                                c[r * n + col] = if r == col {
                                    T::make_noisy_diag(r * 13 + 3)
                                } else {
                                    T::make(r * 11 + col * 17 + 2)
                                };
                            }
                        }
                    }
                    let c_init = c.clone();
                    let mut buf = MemBuffer::new(her2k_scratch_req::<T>(n, k, Executor::Seq));
                    her2k(
                        side,
                        trans,
                        a_v,
                        b_v,
                        MatrixViewMut::from_row_major(&mut c, n, n).unwrap(),
                        accum,
                        alpha,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    for r in 0..n {
                        for col in 0..n {
                            if !is_in_side(r, col, side) {
                                assert!(is_nan_field(c[r * n + col]));
                                continue;
                            }
                            let mut s1 = T::ZERO;
                            let mut s2 = T::ZERO;
                            for p in 0..k {
                                let (ar, bp, br, ap) = match trans {
                                    HerkTrans::NoTrans => (
                                        a_v[(r, p)],
                                        b_v[(col, p)].conj(),
                                        b_v[(r, p)],
                                        a_v[(col, p)].conj(),
                                    ),
                                    HerkTrans::ConjTrans => (
                                        a_v[(p, r)].conj(),
                                        b_v[(p, col)],
                                        b_v[(p, r)].conj(),
                                        a_v[(p, col)],
                                    ),
                                };
                                s1 += ar * bp;
                                s2 += br * ap;
                            }
                            let mut expected = alpha * s1 + alpha.conj() * s2;
                            if accum == Accum::Add {
                                expected += c_init[r * n + col];
                            }
                            if r == col && (k > 0 || accum == Accum::Replace) {
                                assert_eq!(c[r * n + col].imag(), <T::Real as Zero>::ZERO);
                                expected = T::from_real(expected.real());
                            }
                            assert!(
                                T::close(
                                    c[r * n + col],
                                    expected,
                                    (k.max(1) as f64) * (1.0 + expected.abs().to_f64())
                                ),
                                "her2k mismatch n={n} k={k} side={side:?} trans={trans:?} ({r},{col})"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn syr2k_and_her2k_cover_all_fields_and_nonreal_alpha() {
    verify_syr2k_her2k::<f32>(-1.25);
    verify_syr2k_her2k::<f64>(-0.75);
    verify_syr2k_her2k::<Complex<f32>>(Complex::new(0.5, -0.75));
    verify_syr2k_her2k::<Complex<f64>>(Complex::new(-0.5, 1.25));
}
