//! Integration tests for Givens rotations, SVD, and QZ decompositions across extreme exponent ranges.

use gemmstone_core::Arithmetic as _;
use gemmstone_core::Magnitude;
use gemmstone_dense::{
    Complex, Float, Givens, KernelScalar, Mat, One, Qz, SolveError, Svd, SvdJob, Zero, mat,
};

fn check_rotation<T: KernelScalar>(small: T, large: T) {
    let tol = T::Real::from_f64(16.) * T::Real::EPSILON;
    for (f, g) in [
        (small, large),
        (large, small),
        (-small, large),
        (large, -small),
        (small, -large),
        (-large, small),
        (-small, -large),
        (-large, -small),
    ] {
        let (rot, r) = Givens::lartg(f, g);
        assert!(rot.c.is_finite() && rot.s.is_finite() && r.is_finite());
        assert!(rot.c >= T::Real::ZERO);
        assert!((rot.c * rot.c + rot.s.abs_sq() - T::Real::ONE).abs() <= tol);
        let (x, y) = rot.apply_2(f, g);
        let norm = large.abs();
        assert!((x - r).abs() / norm <= tol);
        assert!(y.abs() / norm <= tol);
        let phase = f / T::from_real(f.abs());
        assert!((r / T::from_real(norm) - phase).abs() <= tol);
    }
}

#[test]
fn givens_keeps_the_phase_when_the_ratio_underflows() {
    check_rotation(1e-250_f64, 1e250);
    check_rotation(1e-20_f32, 1e30);
    check_rotation(
        Complex::from_cartesian(3e-250_f64, -4e-250),
        Complex::from_cartesian(-5e250, 12e250),
    );
    check_rotation(
        Complex::from_cartesian(3e-20_f32, -4e-20),
        Complex::from_cartesian(-5e30, 12e30),
    );
}

fn check_identity<T: KernelScalar>(big: T, small: T) {
    let rhs = mat![[big, small], [small, -big]];
    let eye = Mat::<T>::identity(2);
    for job in [SvdJob::Thin, SvdJob::Full] {
        let svd = Svd::new(eye.view(), job).unwrap();
        // Compare individual elements, including both components of complex entries.
        assert_eq!(svd.solve(rhs.view()).unwrap(), rhs);
        assert_eq!(
            svd.solve_min_norm(rhs.view(), Some(T::Real::ZERO)).unwrap(),
            rhs
        );
    }
}

#[test]
fn svd_projection_preserves_every_rhs_component() {
    check_identity(1e200_f64, 1e-200);
    check_identity(1e30_f32, 1e-20);
    check_identity(
        Complex::from_cartesian(1e200_f64, 1e-200),
        Complex::from_cartesian(1e-200, -2e-200),
    );
    check_identity(
        Complex::from_cartesian(1e-20_f32, -1e30),
        Complex::from_cartesian(-1e-20, 2e-20),
    );
}

fn check_diagonal<T: KernelScalar>(big: T, small: T) {
    let tol = T::Real::from_f64(16.) * T::Real::EPSILON;
    let zero = T::Real::ZERO;
    for (a, b) in [(big, small), (small, big)] {
        let d = mat![[a, T::ZERO], [T::ZERO, b]];
        for job in [SvdJob::Thin, SvdJob::Full] {
            let svd = Svd::new(d.view(), job).unwrap();
            assert_eq!(svd.numerical_rank(zero), 2);
            assert_eq!(svd.rank(), 1);
            for (&sv, expected) in svd.singular_values().iter().zip([big.abs(), small.abs()]) {
                assert!((sv / expected - T::Real::ONE).abs() <= tol);
            }
            {
                let rhs = mat![[a], [b]];
                let x = svd.solve_min_norm(rhs.view(), Some(zero)).unwrap();
                for i in 0..2 {
                    assert!((x[(i, 0)] - T::ONE).abs() <= tol);
                }
            }
        }
        let qz = Qz::new(d.view(), d.view()).unwrap();
        assert!(qz.eigenvalues().iter().all(|&(_, beta)| beta > zero));
        let finite = qz.finite_eigenvalues(zero);
        assert_eq!(finite.len(), 2);
        for lambda in finite {
            assert!((lambda.re - T::Real::ONE).abs() <= tol && lambda.im.abs() <= tol);
        }
        assert_eq!(qz.finite_eigenvalues(tol).len(), 1);
    }
}

#[test]
fn zero_tolerance_keeps_isolated_values_across_the_exponent_range() {
    check_diagonal(1e200_f64, 1e-200);
    check_diagonal(1e30_f32, 1e-20);
    check_diagonal(
        Complex::from_cartesian(3e200_f64, -4e200),
        Complex::from_cartesian(-4e-200, 3e-200),
    );
    check_diagonal(
        Complex::from_cartesian(-3e30_f32, 4e30),
        Complex::from_cartesian(4e-20, 3e-20),
    );
    check_diagonal(f64::MAX, f64::from_bits(1));
    check_diagonal(f32::MAX, f32::from_bits(1));
}

fn check_destructive_scale<T: KernelScalar>(big: T, small: T) {
    let coupled = mat![[big, T::ZERO], [T::ONE, small]];
    let eye = Mat::<T>::identity(2);
    for (a, b) in [(&coupled, &eye), (&eye, &coupled)] {
        assert_eq!(
            Qz::new(a.view(), b.view()).unwrap_err(),
            SolveError::OutOfRange
        );
    }
    let wide = mat![[big, T::ONE, small]];
    for view in [coupled.view(), wide.view(), wide.view().transpose()] {
        assert_eq!(
            Svd::new(view, SvdJob::Thin).unwrap_err(),
            SolveError::OutOfRange
        );
    }
}

#[test]
fn destructive_global_scaling_returns_a_range_error_including_one_lost_component() {
    check_destructive_scale(1e200_f64, 1e-200);
    check_destructive_scale(1e30_f32, 1e-20);
    check_destructive_scale(
        Complex::from_cartesian(1e200_f64, 0.),
        Complex::from_cartesian(1., 1e-200),
    );
    check_destructive_scale(
        Complex::from_cartesian(0., 1e30_f32),
        Complex::from_cartesian(1e-20, 1.),
    );
}
