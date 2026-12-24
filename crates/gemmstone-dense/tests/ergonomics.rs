//! Comprehensive tests for `Col<T>`, `Mat<T>` helpers, `mat!` / `col!` macros, algebraic
//! operators, and 1-line scratch-managed `.new(...)` / `.solve(...)` / `.solve_vec(...)` /
//! `Lu::determinant()` / `Cholesky::log_determinant()` entry points across real and complex scalars.
use gemmstone_core::Magnitude;
use gemmstone_dense::{
    Cholesky, Col, ColPivQr, Complex, GeneralizedSchur, HermitianEigen, Lu, Mat, Qr, Qz, RealSchur,
    Schur, ShapeError, Side, SolveError, Svd, SvdJob, VectorView, col, mat,
};

#[test]
fn col_constructors_views_indexing_display_dot_and_norm2() {
    let empty: Col<f64> = Col::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.capacity(), 0);
    assert_eq!(empty, Col::default());
    assert_eq!(format!("{empty}"), "[]");

    let mut v = Col::from_slice(&[1.0_f64, -2.0, 3.5]);
    assert_eq!(v.len(), 3);
    assert!(!v.is_empty());
    assert_eq!(v[1], -2.0);
    v[1] = 4.0;
    assert_eq!(v.as_slice(), &[1.0, 4.0, 3.5]);
    v.as_mut_slice()[2] = -2.0;
    assert_eq!(format!("{v}"), "[1, 4, -2]");

    let z = Col::<f64>::zeros(4);
    assert_eq!(z.as_slice(), &[0.0, 0.0, 0.0, 0.0]);
    let e = Col::from_elem(3, 2.5_f64);
    assert_eq!(e.as_slice(), &[2.5, 2.5, 2.5]);
    let f = Col::from_fn(4, |i| (i * i) as f64);
    assert_eq!(f.as_slice(), &[0.0, 1.0, 4.0, 9.0]);

    // Strided (non-contiguous) VectorView -> Col::from_view & resize_and_copy_from
    let m = Mat::from_row_major_vec(3, 2, vec![10.0_f64, 20., 30., 40., 50., 60.]).unwrap();
    let col1_view = m.view().column(1).unwrap();
    assert!(col1_view.as_slice().is_none());
    let mut from_strided = Col::from_view(col1_view);
    assert_eq!(from_strided.as_slice(), &[20.0, 40.0, 60.0]);
    assert_eq!(from_strided.as_mat_view().shape(), (3, 1));
    from_strided.as_mat_view_mut()[(1, 0)] = 42.0;
    assert_eq!(from_strided[1], 42.0);

    let cap_before = from_strided.capacity();
    from_strided.resize_zeros(2);
    assert_eq!(from_strided.as_slice(), &[0.0, 0.0]);
    assert!(from_strided.capacity() >= cap_before);
    from_strided.resize_and_copy_from(m.view().column(0).unwrap());
    assert_eq!(from_strided.into_vec(), vec![10.0, 30.0, 50.0]);

    // Sesquilinear dot product x^H y (conjugates first argument!) + ProductAccumulator cancellation resistance
    let x_c = col![
        Complex::from_cartesian(1.0_f64, 2.0),
        Complex::from_cartesian(3.0, -1.0)
    ];
    let y_c = col![
        Complex::from_cartesian(2.0_f64, -1.0),
        Complex::from_cartesian(-1.0, 4.0)
    ];
    // (1 - 2i)(2 - i) + (3 + i)(-1 + 4i) = (0 - 5i) + (-7 + 11i) = -7 + 6i
    let dot_xy = x_c.dot(y_c.view()).unwrap();
    assert!((dot_xy.re - (-7.0)).abs() < 1e-14);
    assert!((dot_xy.im - 6.0).abs() < 1e-14);

    // Extreme cancellation in dot: (1e200 * 1e100) + 1.0 - (1e200 * 1e100) == 1.0 via ProductAccumulator!
    let x_ext = col![1e200_f64, 1.0, -1e200];
    let y_ext = col![1e100_f64, 1.0, 1e100];
    let dot_ext = x_ext.dot(y_ext.view()).unwrap();
    assert!((dot_ext - 1.0).abs() < 1e-15, "dot_ext = {dot_ext}");
    assert!(matches!(
        x_ext.dot(VectorView::from_slice(&[1.0, 2.0])),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // Overflow- and underflow-safe norm2
    let huge = col![3e300_f64, 4e300];
    assert!((huge.norm2() - 5e300) / 5e300 < 1e-15);
    let tiny = col![3e-305_f64, 4e-305];
    assert!((tiny.norm2() - 5e-305) / 5e-305 < 1e-15);
    let c_tiny = col![Complex::from_cartesian(3e-305_f64, 4e-305)];
    assert!((c_tiny.norm2() - 5e-305) / 5e-305 < 1e-15);
}

#[test]
fn mat_methods_macros_and_algebraic_operators() {
    let empty: Mat<f64> = mat![];
    assert_eq!(empty.shape(), (0, 0));
    assert_eq!(format!("{empty}"), "[]");
    assert_eq!(empty.trace().unwrap(), 0.0);
    assert_eq!(empty.norm_frobenius(), 0.0);

    let empty_c: Col<f64> = col![];
    assert_eq!(empty_c.len(), 0);
    let rep_c = col![7.0_f64; 3];
    assert_eq!(rep_c.as_slice(), &[7.0, 7.0, 7.0]);

    let a = mat![
        [
            Complex::from_cartesian(1.0_f64, 2.0),
            Complex::from_cartesian(3.0, -1.0),
            Complex::from_cartesian(0.5, 0.0)
        ],
        [
            Complex::from_cartesian(-2.0, 0.5),
            Complex::from_cartesian(4.0, 1.5),
            Complex::from_cartesian(1.0, -3.0)
        ],
    ];
    assert_eq!(a.shape(), (2, 3));
    let at = a.transpose();
    let ah = a.adjoint();
    assert_eq!(at.shape(), (3, 2));
    assert_eq!(ah.shape(), (3, 2));
    for r in 0..2 {
        for c in 0..3 {
            assert_eq!(at[(c, r)], a[(r, c)]);
            assert_eq!(ah.get(c, r).unwrap(), a[(r, c)].conj());
        }
    }
    assert!(matches!(a.trace(), Err(SolveError::NonSquare)));

    // Extreme trace cancellation and Frobenius overflow/underflow resistance
    let tr_mat = mat![[1e300_f64, 9.0], [-4.0, 3.25], [0.0, 0.0]];
    assert!(matches!(tr_mat.trace(), Err(SolveError::NonSquare)));
    let sq_ext = mat![[1e300_f64, 2.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, -1e300],];
    assert!((sq_ext.trace().unwrap() - 3.5).abs() < 1e-15);

    let frob_huge = mat![[3e300_f64, 0.0], [0.0, 4e300]];
    assert!((frob_huge.norm_frobenius() - 5e300) / 5e300 < 1e-15);
    let frob_tiny = mat![[3e-305_f64, 0.0], [0.0, 4e-305]];
    assert!((frob_tiny.norm_frobenius() - 5e-305) / 5e-305 < 1e-15);

    // Display formatting
    let d_mat = mat![[1_i32, 2], [3, 4]];
    assert_eq!(format!("{d_mat}"), "[[1, 2],\n [3, 4]]");

    // Matrix * Matrix, Matrix * View, View * Matrix, try_mul, try_mul_views
    let m1 = mat![[1.0_f64, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let m2 = mat![[7.0_f64, 8.0], [9.0, 10.0], [11.0, 12.0]];
    let expected_prod = mat![[58.0_f64, 64.0], [139.0, 154.0]];
    assert_eq!(&m1 * &m2, expected_prod);
    assert_eq!(m1.clone() * m2.clone(), expected_prod);
    assert_eq!(&m1 * m2.view(), expected_prod);
    assert_eq!(m1.view() * &m2, expected_prod);
    assert_eq!(
        Mat::try_mul_views(m1.view(), m2.view()).unwrap(),
        expected_prod
    );
    assert!(matches!(
        m2.try_mul(m2.view()),
        Err(ShapeError::ShapeMismatch { .. })
    ));

    // Matrix * Col, Matrix * VectorView, MatrixView * Col, try_mul_vec
    let x = col![2.0_f64, -1.0, 3.0];
    let expected_mv = col![9.0_f64, 21.0];
    assert_eq!(&m1 * &x, expected_mv);
    assert_eq!(m1.clone() * x.clone(), expected_mv);
    assert_eq!(&m1 * x.view(), expected_mv);
    assert_eq!(m1.view() * &x, expected_mv);
    assert!(matches!(
        m1.try_mul_vec(expected_mv.view()),
        Err(ShapeError::ShapeMismatch { .. })
    ));

    // +/-, unary -, scalar *
    let p1 = mat![[1.0_f64, -2.0], [3.0, 4.0]];
    let p2 = mat![[0.5_f64, 2.0], [-1.0, 1.0]];
    assert_eq!(&p1 + &p2, mat![[1.5, 0.0], [2.0, 5.0]]);
    assert_eq!(&p1 - &p2, mat![[0.5, -4.0], [4.0, 3.0]]);
    assert_eq!(-&p1, mat![[-1.0, 2.0], [-3.0, -4.0]]);
    assert_eq!(-p1.clone(), mat![[-1.0, 2.0], [-3.0, -4.0]]);
    assert_eq!(2.0_f64 * &p1, mat![[2.0, -4.0], [6.0, 8.0]]);
    assert_eq!(&p1 * 2.0_f64, mat![[2.0, -4.0], [6.0, 8.0]]);
    assert_eq!(p1.scale(0.5), mat![[0.5, -1.0], [1.5, 2.0]]);

    let c1 = col![1.0_f64, -2.0, 4.0];
    let c2 = col![3.0_f64, 2.0, -1.0];
    assert_eq!(&c1 + &c2, col![4.0, 0.0, 3.0]);
    assert_eq!(&c1 - &c2, col![-2.0, -4.0, 5.0]);
    assert_eq!(-&c1, col![-1.0, 2.0, -4.0]);
    assert_eq!(-c1.clone(), col![-1.0, 2.0, -4.0]);
    assert_eq!(3.0_f64 * &c1, col![3.0, -6.0, 12.0]);
    assert_eq!(&c1 * 3.0_f64, col![3.0, -6.0, 12.0]);
    assert_eq!(c1.scale(-0.5), col![-0.5, 1.0, -2.0]);

    // Complex scalar * Mat / Col
    let alpha = Complex::from_cartesian(0.0_f64, 2.0);
    let cm = mat![[Complex::from_cartesian(1.0_f64, -1.0)]];
    let cc = col![Complex::from_cartesian(1.0_f64, -1.0)];
    assert_eq!(alpha * &cm, mat![[Complex::from_cartesian(2.0, 2.0)]]);
    assert_eq!(&cc * alpha, col![Complex::from_cartesian(2.0, 2.0)]);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn mat_mul_operator_panics_on_shape_mismatch() {
    let a = mat![[1.0_f64, 2.0], [3.0, 4.0]];
    let b = mat![[1.0_f64, 2.0]];
    let _ = &a * &b;
}

#[test]
fn one_line_decompositions_solves_determinant_and_log_determinant() {
    // 1. Lu::new + solve + solve_vec + determinant (real, permuted, extreme equilibrated, complex)
    let a = mat![[0.0_f64, 2.0, 1.0], [1.0, -1.0, 3.0], [2.0, 1.0, -1.0],];
    // det(a) = -2 * (-1 - 6) + 1 * (1 - (-2)) = 14 + 3 = 17
    let x_true = col![1.5_f64, -2.0, 0.5];
    let b_vec = &a * &x_true;
    let b_mat = mat![
        [b_vec[0], 2.0 * b_vec[0]],
        [b_vec[1], 2.0 * b_vec[1]],
        [b_vec[2], 2.0 * b_vec[2]]
    ];

    let lu = Lu::new(a.view()).unwrap();
    assert!(
        (lu.determinant() - 17.0).abs() < 1e-13,
        "det = {}",
        lu.determinant()
    );
    let x_lu = lu.solve_vec(b_vec.view()).unwrap();
    assert!((&x_lu - &x_true).norm2() < 1e-13);
    let xm_lu = lu.solve(b_mat.view()).unwrap();
    assert!((&(&a * &xm_lu) - &b_mat).norm_frobenius() < 1e-13);

    // Extreme-scale determinant via Scaled product + Ruiz equilibration:
    // diag(2e200, 3e200, 0.5e-200, 1e-200) -> det = 3.0 without intermediate overflow!
    let a_ext = mat![
        [0.0_f64, 2e200, 0.0, 0.0],
        [3e200, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5e-200, 0.0],
        [0.0, 0.0, 0.0, 1e-200],
    ];
    let lu_ext = Lu::new(a_ext.view()).unwrap();
    assert!(
        (lu_ext.determinant() - (-3.0)).abs() < 1e-13,
        "det_ext = {}",
        lu_ext.determinant()
    );

    // Complex LU determinant & solve
    let ac = mat![
        [
            Complex::from_cartesian(2.0_f64, 1.0),
            Complex::from_cartesian(-1.0, 0.5)
        ],
        [
            Complex::from_cartesian(0.5, -1.0),
            Complex::from_cartesian(3.0, -2.0)
        ],
    ];
    let det_exact = ac[(0, 0)] * ac[(1, 1)] - ac[(0, 1)] * ac[(1, 0)];
    let luc = Lu::new(ac.view()).unwrap();
    let det_lu = luc.determinant();
    assert!((det_lu - det_exact).abs() < 1e-13);
    let bc = col![
        Complex::from_cartesian(1.0_f64, -2.0),
        Complex::from_cartesian(3.0, 0.5)
    ];
    let xc = luc.solve_vec(bc.view()).unwrap();
    assert!((&(&ac * &xc) - &bc).norm2() < 1e-13);

    // 2. Cholesky::new + solve + solve_vec + log_determinant (Lower & Upper, real & complex, overflow-safe)
    let spd = mat![[4.0_f64, 1.0, -0.5], [1.0, 5.0, 0.25], [-0.5, 0.25, 3.0],];
    let spd_det = Lu::new(spd.view()).unwrap().determinant();
    for side in [Side::Lower, Side::Upper] {
        let chol = Cholesky::new(spd.view(), side).unwrap();
        assert!((chol.log_determinant() - spd_det.ln()).abs() < 1e-13);
        let xc = chol.solve_vec(b_vec.view()).unwrap();
        assert!((&(&spd * &xc) - &b_vec).norm2() < 1e-13);
        let xmc = chol.solve(b_mat.view()).unwrap();
        assert!((&(&spd * &xmc) - &b_mat).norm_frobenius() < 1e-13);
    }
    // Extreme 1e200 * I_4 where det(A) = 1e800 overflows f64, but log_determinant = 4 * ln(1e200) is exact!
    let huge_spd = Mat::<f64>::identity(4).scale(1e200);
    let chol_huge = Cholesky::new(huge_spd.view(), Side::Lower).unwrap();
    let expected_ldet = 4.0 * (1e200_f64).ln();
    assert!((chol_huge.log_determinant() - expected_ldet).abs() / expected_ldet.abs() < 1e-15);

    // 3. Qr::new + solve + solve_vec (overdetermined least squares)
    let tall = mat![[1.0_f64, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0],];
    let x_ls_exact = col![2.5_f64, -1.25];
    let b_ls = &tall * &x_ls_exact;
    let qr = Qr::new(tall.view()).unwrap();
    assert!((&qr.solve_vec(b_ls.view()).unwrap() - &x_ls_exact).norm2() < 1e-13);
    let b_ls_mat = mat![
        [b_ls[0], -b_ls[0]],
        [b_ls[1], -b_ls[1]],
        [b_ls[2], -b_ls[2]],
        [b_ls[3], -b_ls[3]],
    ];
    let xm_qr = qr.solve(b_ls_mat.view()).unwrap();
    assert!((&(&tall * &xm_qr) - &b_ls_mat).norm_frobenius() < 1e-13);

    // 4. ColPivQr::new + solve + solve_vec & 5. Svd::new + solve + solve_vec (rank-deficient & underdetermined)
    let wide = tall.transpose(); // 2 x 4 full row rank
    let b_wide = col![3.0_f64, -2.0];
    let b_wide_mat = mat![[3.0_f64, 1.0], [-2.0, 4.0]];

    let cpqr = ColPivQr::new(wide.view()).unwrap();
    assert_eq!(cpqr.rank(), 2);
    let x_cp = cpqr.solve_vec(b_wide.view()).unwrap();
    assert!((&(&wide * &x_cp) - &b_wide).norm2() < 1e-13);
    let xm_cp = cpqr.solve(b_wide_mat.view()).unwrap();
    assert!((&(&wide * &xm_cp) - &b_wide_mat).norm_frobenius() < 1e-13);

    let svd = Svd::new(wide.view(), SvdJob::Thin).unwrap();
    let x_svd = svd.solve_vec(b_wide.view()).unwrap();
    assert!((&(&wide * &x_svd) - &b_wide).norm2() < 1e-13);
    // Minimum-norm property: ||x_svd||_2 <= ||x_cp||_2
    assert!(x_svd.norm2() <= x_cp.norm2() + 1e-12);
    let xm_svd = svd.solve(b_wide_mat.view()).unwrap();
    assert!((&(&wide * &xm_svd) - &b_wide_mat).norm_frobenius() < 1e-13);

    let svd_vals = gemmstone_dense::SingularValues::new(wide.view()).unwrap();
    assert_eq!(svd_vals.singular_values(), svd.singular_values());

    // 6. HermitianEigen::new, 7. Schur::new / RealSchur::new (real & complex), 8. GeneralizedSchur::new / Qz::new
    let he = HermitianEigen::new(spd.view(), Side::Lower).unwrap();
    let q_he = Mat::from_view(he.eigenvectors());
    let d_he = Mat::from_fn(3, 3, |r, c| if r == c { he.eigenvalues()[r] } else { 0.0 });
    assert!((&(&(&q_he * &d_he) * q_he.adjoint()) - &spd).norm_frobenius() < 1e-13);

    let sch_r = RealSchur::new(a.view()).unwrap();
    let qr_s = Mat::from_view(sch_r.q());
    let tr_s = Mat::from_view(sch_r.t());
    assert!((&(&(&qr_s * &tr_s) * qr_s.adjoint()) - &a).norm_frobenius() < 1e-13);

    let sch_c = Schur::new(ac.view()).unwrap();
    let qc_s = Mat::from_view(sch_c.q());
    let tc_s = Mat::from_view(sch_c.t());
    assert!((&(&(&qc_s * &tc_s) * qc_s.adjoint()) - &ac).norm_frobenius() < 1e-13);

    let qz_r = GeneralizedSchur::new(a.view(), spd.view()).unwrap();
    let qq = Mat::from_view(qz_r.q());
    let zz = Mat::from_view(qz_r.z());
    let ss = Mat::from_view(qz_r.s());
    let tt = Mat::from_view(qz_r.t());
    assert!((&(&(&qq * &ss) * zz.adjoint()) - &a).norm_frobenius() < 1e-12);
    assert!((&(&(&qq * &tt) * zz.adjoint()) - &spd).norm_frobenius() < 1e-12);

    let bc_m = mat![
        [
            Complex::from_cartesian(1.5_f64, 0.0),
            Complex::from_cartesian(0.2, -0.1)
        ],
        [
            Complex::from_cartesian(-0.1, 0.3),
            Complex::from_cartesian(2.0, 0.5)
        ],
    ];
    let qz_c = Qz::new(ac.view(), bc_m.view()).unwrap();
    let qqc = Mat::from_view(qz_c.q());
    let zzc = Mat::from_view(qz_c.z());
    let ssc = Mat::from_view(qz_c.s());
    let ttc = Mat::from_view(qz_c.t());
    assert!((&(&(&qqc * &ssc) * zzc.adjoint()) - &ac).norm_frobenius() < 1e-13);
    assert!((&(&(&qqc * &ttc) * zzc.adjoint()) - &bc_m).norm_frobenius() < 1e-13);
}
