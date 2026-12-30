//! Live Apple Silicon Metal GPU and `CAULDRUN_DISABLE_METAL=1` CPU-fallback verification for
//! `MetalBlockSaAmgPreconditioner` (`GM26`).
#![cfg(feature = "sparse")]

use gemmstone_core::{Executor, MemBuffer, MemStack, Preconditioner, VectorView, VectorViewMut};
use gemmstone_krylov::{FlexibleCg, IterativeOptions};
use gemmstone_metal::MetalBlockSaAmgPreconditioner;
use gemmstone_sparse::{BcsrMat, BlockSaAmgOptions, Coo, rigid_body_modes_3d};

fn build_3d_elasticity_f64(side: usize) -> (BcsrMat<f64, usize, usize>, Vec<[f64; 3]>) {
    let n_nodes = side * side * side;
    let n = n_nodes * 3;
    let h = 1.0 / (side as f64);
    let mut coords = Vec::with_capacity(n_nodes);

    for k in 0..side {
        for j in 0..side {
            for i in 0..side {
                coords.push([
                    (i as f64 + 0.5) * h,
                    (j as f64 + 0.5) * h,
                    (k as f64 + 0.5) * h,
                ]);
            }
        }
    }

    let idx = |i: usize, j: usize, k: usize| -> usize { (k * side + j) * side + i };
    let mut coo = Coo::<f64, usize>::new(n, n);

    let mut add_spring = |a: usize, b: usize, dir: [f64; 3], kn: f64, kt: f64| {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let d = [dir[0] / len, dir[1] / len, dir[2] / len];

        for r in 0..3 {
            for c in 0..3 {
                let delta = if r == c { 1.0 } else { 0.0 };
                let v = kn * d[r] * d[c] + kt * (delta - d[r] * d[c]);
                coo.push(a * 3 + r, a * 3 + c, v);
                coo.push(b * 3 + r, b * 3 + c, v);
                coo.push(a * 3 + r, b * 3 + c, -v);
                coo.push(b * 3 + r, a * 3 + c, -v);
            }
        }
    };

    for k in 0..side {
        for j in 0..side {
            for i in 0..side {
                let u = idx(i, j, k);

                if i + 1 < side {
                    add_spring(u, idx(i + 1, j, k), [h, 0.0, 0.0], 1.4, 0.3);
                }

                if j + 1 < side {
                    add_spring(u, idx(i, j + 1, k), [0.0, h, 0.0], 1.4, 0.3);
                }

                if k + 1 < side {
                    add_spring(u, idx(i, j, k + 1), [0.0, 0.0, h], 1.4, 0.3);
                }

                if i + 1 < side && j + 1 < side {
                    add_spring(u, idx(i + 1, j + 1, k), [h, h, 0.0], 0.4, 0.0);
                }

                if i + 1 < side && k + 1 < side {
                    add_spring(u, idx(i + 1, j, k + 1), [h, 0.0, h], 0.4, 0.0);
                }

                if j + 1 < side && k + 1 < side {
                    add_spring(u, idx(i, j + 1, k + 1), [0.0, h, h], 0.4, 0.0);
                }
            }
        }
    }

    for k in 0..side {
        for j in 0..side {
            let u = idx(0, j, k);

            for d in 0..3 {
                coo.push(u * 3 + d, u * 3 + d, 2.8);
            }
        }
    }

    let csr = coo.compile_csr().unwrap().0;
    let bcsr = BcsrMat::<f64, usize, usize>::from_compressed(csr.as_view(), 3, 3).unwrap();

    (bcsr, coords)
}

#[test]
fn metal_block_sa_amg_3d_elasticity_gpu_and_fallback() {
    let (a64, coords) = build_3d_elasticity_f64(8);
    let ns64 = rigid_body_modes_3d::<f64>(&coords).unwrap();
    let n = a64.nrows();
    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).sin() + 0.3).collect();

    let opts = BlockSaAmgOptions::default().with_max_coarse_size(128);
    let precond = MetalBlockSaAmgPreconditioner::build_from_f64(
        &a64,
        Some(ns64.view()),
        opts,
        256,
        Executor::Seq,
    )
    .unwrap();

    let metal_disabled = std::env::var("CAULDRUN_DISABLE_METAL")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if metal_disabled {
        assert!(!precond.is_using_metal());
        assert_eq!(precond.num_gpu_levels(), 0);
    } else if cfg!(target_os = "macos") {
        assert!(
            precond.is_using_metal(),
            "Expected MetalBlockSaAmgPreconditioner to execute on Apple Metal GPU"
        );
        assert!(precond.num_gpu_levels() >= 1);
    }

    // Solve in FP64 with mixed-precision FP32 Metal Block SA-AMG via FlexibleCg.
    let mut x = vec![0.0_f64; n];
    let mut buf = MemBuffer::new(FlexibleCg::scratch_req(&a64, &precond, Executor::Seq));
    let out = FlexibleCg::solve_in_place(
        &a64,
        &precond,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        IterativeOptions::default()
            .with_rtol(1e-9)
            .with_max_iterations(80)
            .with_restart(10),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!(
        out.is_converged(),
        "FlexibleCg + MetalBlockSaAmg failed: {out:?}"
    );
    assert!(
        out.iterations() <= 35,
        "Too many FCG iterations: {}",
        out.iterations()
    );

    if precond.is_using_metal() {
        assert!(precond.gpu_vcycles_executed() >= out.iterations());
    }

    // Direct FP32 Preconditioner::apply smoke test.
    let r32: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
    let mut z32 = vec![0.0_f32; n];
    let mut buf32 = MemBuffer::new(
        <MetalBlockSaAmgPreconditioner as Preconditioner<f32>>::apply_scratch_req(
            &precond,
            Executor::Seq,
        ),
    );
    <MetalBlockSaAmgPreconditioner as Preconditioner<f32>>::apply(
        &precond,
        VectorView::from_slice(&r32),
        VectorViewMut::from_slice(&mut z32),
        Executor::Seq,
        MemStack::new(&mut buf32),
    )
    .unwrap();
    assert!(z32.iter().all(|v| v.is_finite()));
}
