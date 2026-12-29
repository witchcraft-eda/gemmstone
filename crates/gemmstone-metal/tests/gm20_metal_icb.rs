//! Sprint GM20 live Apple Silicon Metal tests for Caracal Static GPU Supernodal ICB Executor
//! (`MetalStaticSupernodalExecutor`) and UMA target-`cblk` residency + immediate slot recycling
//! pool (`MetalCblkSlotPool`), verified under `MTL_DEBUG_LAYER=1`.

#![cfg(feature = "sparse")]

use cauldrun_metal::{MetalContext, SharedMetalArena};
use gemmstone_core::{Executor, MemBuffer, MemStack, NumericError, SolveError};
use gemmstone_metal::{MetalCblkSlotPool, MetalFrontalPrecision, MetalStaticSupernodalExecutor};
use gemmstone_sparse::{
    CholeskyOptions, CompressedMat, Coo, Ordering, SparseCholesky, StaticScheduleOptions,
    StaticSupernodalSchedule, SupernodalTaskKind, SymbolicCholesky,
};

fn build_3d_spd_csc(nx: usize, ny: usize, nz: usize, diag_shift: f64) -> CompressedMat<f64, u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                coo.push(u, u, diag_shift + 0.03 * ((u % 9) as f64));

                if x + 1 < nx {
                    coo.push(u, u + 1, -1.0);
                    coo.push(u + 1, u, -1.0);
                }

                if y + 1 < ny {
                    coo.push(u, u + nx, -1.0);
                    coo.push(u + nx, u, -1.0);
                }

                if z + 1 < nz {
                    coo.push(u, u + stride_z, -1.0);
                    coo.push(u + stride_z, u, -1.0);
                }
            }
        }
    }

    coo.compile_csc().expect("valid 3D SPD CSC").0
}

fn scaled_residual(mat: &CompressedMat<f64, u32>, x: &[f64], b: &[f64]) -> f64 {
    let n = mat.nrows();
    let mut ax = vec![0.0_f64; n];

    for (col, &xc) in x.iter().enumerate() {
        let (rows, vals) = mat.as_view().lane(col);

        for (&r, &v) in rows.iter().zip(vals.iter()) {
            ax[r as usize] += v * xc;
        }
    }

    let mut err_sq = 0.0_f64;
    let mut x_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for i in 0..n {
        let d = ax[i] - b[i];
        err_sq += d * d;
        x_sq += x[i] * x[i];
        b_sq += b[i] * b[i];
    }

    let denom = 14.0 * x_sq.sqrt() + b_sq.sqrt();
    err_sq.sqrt() / denom.max(1.0)
}

#[test]
fn metal_static_supernodal_icb_executor_ds_and_fp32_parity_and_replay() {
    let mat_a = build_3d_spd_csc(8, 8, 6, 7.5);
    let mat_b = build_3d_spd_csc(8, 8, 6, 8.25);
    let n = mat_a.nrows();

    let sym = SymbolicCholesky::analyze(
        mat_a.pattern(),
        CholeskyOptions {
            ordering: Ordering::MultilevelNd,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("SymbolicCholesky");
    assert!(sym.uses_supernodal());

    let schedule = StaticSupernodalSchedule::plan(
        &sym,
        StaticScheduleOptions::default()
            .with_num_lanes(4)
            .with_row_tile_size(32),
    )
    .expect("StaticSupernodalSchedule::plan");

    let rhs: Vec<f64> = (0..n)
        .map(|i| ((i * 19) as f64 * 0.07).sin() + 0.4 * ((i * 7) as f64 * 0.03).cos())
        .collect();
    let metal_available = MetalContext::global().is_some();

    // 1. DoubleSingle (~48-bit): `< 1e-11` residual parity across multiple replays of same ICB.
    let mut exec_ds = MetalStaticSupernodalExecutor::compile(
        &sym,
        schedule.clone(),
        MetalFrontalPrecision::DoubleSingle,
    )
    .expect("compile DS ICB executor");

    assert_eq!(exec_ds.is_using_metal(), metal_available);

    if metal_available {
        assert!(
            exec_ds.uses_indirect_command_buffer(),
            "expected hardware MTLIndirectCommandBuffer to be active"
        );
    }

    let mut panels = vec![0.0_f64; exec_ds.total_panel_elems()];
    let mut work = vec![0.0_f64; n];

    for mat in [&mat_a, &mat_b] {
        let rep = exec_ds
            .factor_into_f64(mat.values(), &mut panels)
            .expect("ICB DS factor");
        assert_eq!(rep.dim, n);
        assert_eq!(rep.used_gpu, metal_available);
        assert_eq!(rep.used_icb, metal_available);

        let mut x = rhs.clone();
        exec_ds
            .solve_vec_with_panels_f64(&panels, &mut x, &mut work)
            .expect("solve with ICB panels");
        let res = scaled_residual(mat, &x, &rhs);
        assert!(res < 1e-11, "DoubleSingle ICB residual {res:e}");

        // Compare against CPU `SparseCholesky` reference.
        let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let ref_chol = SparseCholesky::factor(mat.as_view(), &sym, Executor::Seq, &mut fbuf)
            .expect("ref SparseCholesky");
        let rhs_mat = gemmstone_sparse::Mat::from_fn(n, 1, |r, _| rhs[r]);
        let ref_sol = ref_chol.solve(rhs_mat.view()).expect("ref solve");
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;

        for i in 0..n {
            let d = x[i] - ref_sol[(i, 0)];
            diff_sq += d * d;
            ref_sq += ref_sol[(i, 0)] * ref_sol[(i, 0)];
        }

        let rel = diff_sq.sqrt() / ref_sq.sqrt();
        assert!(
            rel < 1e-11,
            "DoubleSingle ICB vs SparseCholesky diff {rel:e}"
        );
    }

    // 2. Non-SPD detection via atomic status buffer inside ICB.
    let mut bad_vals = mat_a.values().to_vec();
    let (rows0, _) = mat_a.as_view().lane(0);
    let diag0_pos = rows0.iter().position(|&r| r == 0).expect("diag 0 present");
    bad_vals[diag0_pos] = -5.0;

    let err = exec_ds
        .factor_into_f64(&bad_vals, &mut panels)
        .expect_err("non-SPD matrix must return NotPositiveDefinite");
    assert!(
        matches!(
            err,
            SolveError::Numeric(NumericError::NotPositiveDefinite { .. })
        ),
        "unexpected error for non-SPD matrix: {err:?}"
    );

    // 3. Fp32 ICB executor (`< 1e-5` residual parity).
    let mut exec_f32 =
        MetalStaticSupernodalExecutor::compile(&sym, schedule, MetalFrontalPrecision::Fp32)
            .expect("compile Fp32 ICB executor");

    if metal_available {
        assert!(exec_f32.uses_indirect_command_buffer());
    }

    let rep_f32 = exec_f32
        .factor_into_f64(mat_a.values(), &mut panels)
        .expect("ICB Fp32 factor");
    assert_eq!(rep_f32.used_gpu, metal_available);

    let mut x_f32 = rhs.clone();
    exec_f32
        .solve_vec_with_panels_f64(&panels, &mut x_f32, &mut work)
        .expect("solve Fp32 panels");
    let res_f32 = scaled_residual(&mat_a, &x_f32, &rhs);
    assert!(res_f32 < 1e-5, "Fp32 ICB residual {res_f32:e}");
}

#[test]
fn metal_cblk_slot_pool_target_residency_and_immediate_slot_recycling() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let spd = build_3d_spd_csc(8, 8, 6, 7.5);
    let sym = SymbolicCholesky::analyze(
        spd.pattern(),
        CholeskyOptions {
            ordering: Ordering::MultilevelNd,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("SymbolicCholesky");
    let schedule = StaticSupernodalSchedule::plan(&sym, StaticScheduleOptions::default())
        .expect("StaticSupernodalSchedule::plan");

    let arena = SharedMetalArena::new(ctx);
    let mut pool = MetalCblkSlotPool::from_schedule(&arena, &schedule);
    let snodes = schedule.supernodes();

    // Replay the right-looking schedule lifecycle through `MetalCblkSlotPool`:
    // acquire target `cblk` slots on demand (keeping them resident across incoming updates) and
    // immediately recycle each source `cblk`'s UMA lease back to `SharedMetalArena` on final
    // trailing `GEMM` consumption!
    for task in schedule.tasks() {
        match task.kind {
            SupernodalTaskKind::Potrf { cblk, .. } => {
                let elems = snodes[cblk].width * snodes[cblk].num_rows;
                let lease = pool
                    .acquire_target_slot::<f32>(cblk, elems.max(1))
                    .expect("acquire potrf slot");
                lease.as_mut_slice::<f32>(elems.max(1))[0] = 1.0;

                if snodes[cblk].outgoing_consumers == 0 {
                    assert!(pool.release_cblk(cblk).expect("release root"));
                }
            }
            SupernodalTaskKind::Trsm { .. } => {}
            SupernodalTaskKind::SyrkGemmUpdate {
                src_cblk,
                dst_cblk,
                is_final_consumption,
                ..
            } => {
                let dst_elems = snodes[dst_cblk].width * snodes[dst_cblk].num_rows;
                let _ = pool
                    .acquire_target_slot::<f32>(dst_cblk, dst_elems.max(1))
                    .expect("acquire dst target slot");

                let recycled = pool
                    .consume_source_cblk(src_cblk)
                    .expect("consume_source_cblk");
                assert_eq!(
                    recycled, is_final_consumption,
                    "slot recycle for src_cblk={src_cblk} must match schedule's is_final_consumption"
                );
            }
        }
    }

    let st = pool.stats();
    assert_eq!(st.live_slots, 0, "all cblk slots must be released at end");
    assert!(
        st.target_residency_hits > 0,
        "expected target_residency_hits > 0, got {st:?}"
    );
    assert!(
        st.immediate_recycles > 0,
        "expected immediate_recycles > 0, got {st:?}"
    );
    assert!(
        st.arena.total_reuses > 0,
        "expected SharedMetalArena to reuse recycled UMA pages, got {st:?}"
    );
    assert!(
        st.arena.total_allocations < st.num_cblks,
        "slot recycling must allocate far fewer MTLBuffers ({}) than supernodes ({})",
        st.arena.total_allocations,
        st.num_cblks
    );
}
