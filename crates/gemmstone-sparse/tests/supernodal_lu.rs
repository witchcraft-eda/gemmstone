//! Supernodal `SME2` frontal sparse LU + pre-resolved branchless `refactor` tape verification
//! across real (`f64`) and complex (`Complex<f64>`) 2D PEX meshes, including `Reused`
//! stability and automatic `Repivoted` pivot-drop fallback.

use gemmstone_core::{
    Complex, Executor, LANE_ALIGN, MemBuffer, MemStack, StackReq, VectorView, VectorViewMut,
};
use gemmstone_dense::ConjTrans;
use gemmstone_sparse::{
    CompressedMat, Coo, LuOptions, Ordering, RefactorStatus, SparseLu, SymbolicLu,
    sparse_componentwise_backward_error,
};

fn build_pex_9pt_real(
    nx: usize,
    ny: usize,
    scale: f64,
    drop_diag_at: Option<usize>,
) -> CompressedMat<f64, u32> {
    let dim = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(dim, dim, dim * 9);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = if x == 0 || y == 0 { 0.5 } else { 0.03 };
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx_i = x as isize + dx;
                    let ny_i = y as isize + dy;
                    if nx_i >= 0 && nx_i < nx as isize && ny_i >= 0 && ny_i < ny as isize {
                        let v = (ny_i as usize) * nx + (nx_i as usize);
                        let g = (if dx == 0 || dy == 0 { 1.0 } else { 0.25 }) * scale;
                        let asym = if dx > 0 { 0.06 * scale } else { 0.0 };
                        coo.push(u, v, -(g + asym));
                        diag += g;
                    }
                }
            }
            if drop_diag_at == Some(u) {
                diag *= 1e-15;
            }
            coo.push(u, u, diag);
        }
    }
    coo.compile_csc().unwrap().0
}

fn build_pex_9pt_complex(nx: usize, ny: usize, omega: f64) -> CompressedMat<Complex<f64>, u32> {
    let dim = nx * ny;
    let mut coo = Coo::<Complex<f64>, u32>::with_capacity(dim, dim, dim * 9);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag_re = if x == 0 || y == 0 { 0.5 } else { 0.04 };
            let mut diag_im = omega * 0.15;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx_i = x as isize + dx;
                    let ny_i = y as isize + dy;
                    if nx_i >= 0 && nx_i < nx as isize && ny_i >= 0 && ny_i < ny as isize {
                        let v = (ny_i as usize) * nx + (nx_i as usize);
                        let g = if dx == 0 || dy == 0 { 1.0 } else { 0.25 };
                        let c = if dx == 0 || dy == 0 {
                            0.08 * omega
                        } else {
                            0.02 * omega
                        };
                        coo.push(u, v, Complex::from_cartesian(-g, -c));
                        diag_re += g;
                        diag_im += c;
                    }
                }
            }
            coo.push(u, u, Complex::from_cartesian(diag_re, diag_im));
        }
    }
    coo.compile_csc().unwrap().0
}

#[test]
fn supernodal_sme2_pex_real_factor_refactor_and_repivot() {
    let (nx, ny) = (32, 32); // 1,024-node irreducible 9-point PEX mesh -> triggers supernodal SME2
    let dim = nx * ny;
    let mat1 = build_pex_9pt_real(nx, ny, 1.0, None);
    let opts = LuOptions::new(Ordering::Amd, false);
    let sym = SymbolicLu::with_options(mat1.pattern(), opts.symbolic).unwrap();
    assert!(sym.num_supernodes() > 0);
    assert!(sym.max_supernode_width() >= 16);

    let mut sn_buf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut lu_sn = SparseLu::factor(
        mat1.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut sn_buf),
    )
    .unwrap();

    // Scalar baseline using tight scalar-only MemStack
    let sc_req = StackReq::new_aligned::<f64>(dim, LANE_ALIGN)
        .and(StackReq::new::<usize>(dim * 6))
        .or(sym.solve_scratch_req::<f64>(1, Executor::Seq));
    let mut sc_buf = MemBuffer::new(sc_req);
    let lu_sc = SparseLu::factor(
        mat1.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut sc_buf),
    )
    .unwrap();

    let rhs_orig: Vec<f64> = (0..dim)
        .map(|i| 0.5 + ((i * 17) % 23) as f64 * 0.07)
        .collect();
    let mut x_sn = rhs_orig.clone();
    let mut x_sc = rhs_orig.clone();
    lu_sn
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_sn),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut sn_buf),
        )
        .unwrap();
    lu_sc
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_sc),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut sc_buf),
        )
        .unwrap();

    let omega1 = sparse_componentwise_backward_error(
        mat1.as_view(),
        VectorView::from_slice(&rhs_orig),
        VectorView::from_slice(&x_sn),
    )
    .unwrap();
    assert!(
        omega1 <= 1e-12,
        "supernodal factor backward error too large: {omega1:e}"
    );
    let max_rel_vs_scalar = x_sn
        .iter()
        .zip(&x_sc)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_rel_vs_scalar <= 1e-10,
        "supernodal vs scalar mismatch: {max_rel_vs_scalar:e}"
    );

    // Smooth conductance update -> must reuse supernodal SME2 refactor tape (`Reused`)!
    let mat2 = build_pex_9pt_real(nx, ny, 1.35, None);
    lu_sn = lu_sn
        .refactor(mat2.as_view(), Executor::Seq, MemStack::new(&mut sn_buf))
        .unwrap();
    let st = lu_sn.status().unwrap();
    assert_eq!(st, RefactorStatus::Reused);
    let mut x2 = rhs_orig.clone();
    lu_sn
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x2),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut sn_buf),
        )
        .unwrap();
    let omega2 = sparse_componentwise_backward_error(
        mat2.as_view(),
        VectorView::from_slice(&rhs_orig),
        VectorView::from_slice(&x2),
    )
    .unwrap();
    assert!(
        omega2 <= 1e-12,
        "supernodal refactor backward error too large: {omega2:e}"
    );

    // Severe diagonal pivot collapse -> must automatically trigger `Repivoted` and still solve accurately!
    let mat3 = build_pex_9pt_real(nx, ny, 1.0, Some(dim / 2));
    lu_sn = lu_sn
        .refactor(mat3.as_view(), Executor::Seq, MemStack::new(&mut sn_buf))
        .unwrap();
    let st3 = lu_sn.status().unwrap();
    assert_eq!(st3, RefactorStatus::Repivoted);
    let mut x3 = rhs_orig.clone();
    lu_sn
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x3),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut sn_buf),
        )
        .unwrap();
    let omega3 = sparse_componentwise_backward_error(
        mat3.as_view(),
        VectorView::from_slice(&rhs_orig),
        VectorView::from_slice(&x3),
    )
    .unwrap();
    assert!(
        omega3 <= 1e-11,
        "repivoted backward error too large: {omega3:e}"
    );
}

#[test]
fn supernodal_sme2_pex_complex_ac_factor_and_refactor() {
    let (nx, ny) = (28, 28); // 784-node complex AC PEX mesh
    let dim = nx * ny;
    let mat1 = build_pex_9pt_complex(nx, ny, 0.5);
    let mat2 = build_pex_9pt_complex(nx, ny, 1.2);
    let opts = LuOptions::new(Ordering::Amd, false);
    let sym = SymbolicLu::with_options(mat1.pattern(), opts.symbolic).unwrap();
    let mut buf = MemBuffer::new(
        sym.factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym.solve_scratch_req::<Complex<f64>>(1, Executor::Seq)),
    );
    let mut lu = SparseLu::factor(
        mat1.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    lu = lu
        .refactor(mat2.as_view(), Executor::Seq, MemStack::new(&mut buf))
        .unwrap();
    let st = lu.status().unwrap();
    assert_eq!(st, RefactorStatus::Reused);

    let rhs_orig: Vec<Complex<f64>> = (0..dim)
        .map(|i| {
            Complex::from_cartesian(0.5 + (i % 11) as f64 * 0.05, -0.2 + (i % 7) as f64 * 0.03)
        })
        .collect();
    let mut x = rhs_orig.clone();
    lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let omega = sparse_componentwise_backward_error(
        mat2.as_view(),
        VectorView::from_slice(&rhs_orig),
        VectorView::from_slice(&x),
    )
    .unwrap();
    assert!(
        omega <= 1e-12,
        "complex supernodal refactor backward error too large: {omega:e}"
    );
}

#[test]
fn same_order_btf_blocks_dispatch_by_fill_and_reuse_pivots() {
    // A one-way coupling keeps the narrow ladder and dense block distinct.
    let m = 128;
    let n = 2 * m;
    let mut coo = Coo::<f64, u32>::new(n, n);
    let mut rhs = vec![0.; n];
    let mut entry = |i: usize, j: usize, v: f64| {
        coo.push(i, j, v);
        rhs[i] += v;
    };
    for i in 0..m {
        entry(i, i, 4.);
        if i > 0 {
            entry(i, i - 1, -1.);
            entry(i - 1, i, -1.);
        }
        for j in 0..m {
            entry(i + m, j + m, if i == j { m as f64 + 1. } else { -1. });
        }
    }
    entry(0, m, -0.5);
    let (a, _) = coo.compile_csc().unwrap();
    let mut ws = gemmstone_sparse::SparseLuWorkspace::analyze(a.pattern()).unwrap();
    assert_eq!(ws.symbolic().num_blocks(), 2);
    assert_eq!(ws.symbolic().num_supernodal_blocks(), 1);
    let mut scratch = MemBuffer::new(StackReq::EMPTY);
    let mut x = vec![0.; n];
    for status in [None, Some(RefactorStatus::Reused)] {
        let factor = ws.factor(a.as_view(), &mut scratch).unwrap();
        assert_eq!(factor.status(), status);
        factor.solve_into(&rhs, &mut x).unwrap();
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
    }
}

#[test]
fn long_ladder_needs_only_scalar_scratch() {
    let n = 1024;
    let mut coo = Coo::<f64>::new(n, n);
    for i in 0..n {
        coo.push(i, i, 4.);
        if i > 0 {
            coo.push(i, i - 1, -1.);
            coo.push(i - 1, i, -1.);
        }
    }
    let (a, _) = coo.compile_csc().unwrap();
    let sym = SymbolicLu::new(a.pattern()).unwrap();
    assert_eq!(sym.num_supernodal_blocks(), 0);
    assert!(
        sym.factor_scratch_req::<f64>(Executor::Seq).size_bytes()
            < SymbolicLu::<usize>::factor_scratch_req_for_dim::<f64>(n, Executor::Seq).size_bytes()
    );
}
