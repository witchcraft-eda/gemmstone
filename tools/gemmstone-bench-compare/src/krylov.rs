//! Suite 4: Krylov solver benchmarks (`BlockGmres` vs `8x` single-RHS `Gmres`).

use std::hint::black_box;

use gemmstone::iterative::{BlockGmres, Gmres, IterativeOptions};
use gemmstone::kernels::Accum;
use gemmstone::sparse::{CompressedMat, Coo, Ilu0Preconditioner, spmm};
use gemmstone::{
    ConjTrans, Executor, Mat, MatrixView, MemBuffer, MemStack, VectorView, VectorViewMut,
};

use crate::measure_median_ms;
use crate::report::KrylovRow;

fn build_2d_convection_diffusion_csr(
    nx: usize,
    ny: usize,
) -> Result<CompressedMat<f64, u32>, String> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 5);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = 0.25_f64;

            // Diffusion + upwind convection (strictly diagonally dominant, non-symmetric).
            if x > 0 {
                coo.push(u, u - 1, -1.4);
                diag += 1.4;
            } else {
                diag += 1.0;
            }
            if x + 1 < nx {
                coo.push(u, u + 1, -0.7);
                diag += 1.0;
            } else {
                diag += 1.0;
            }
            if y > 0 {
                coo.push(u, u - nx, -1.3);
                diag += 1.3;
            } else {
                diag += 1.0;
            }
            if y + 1 < ny {
                coo.push(u, u + nx, -0.75);
                diag += 1.0;
            } else {
                diag += 1.0;
            }

            coo.push(u, u, diag);
        }
    }

    let (csr, _) = coo
        .compile_csr()
        .map_err(|e| format!("compile 2D convection-diffusion CSR: {e}"))?;

    Ok(csr)
}

fn max_col_rel_residual(
    csr: &CompressedMat<f64, u32>,
    x: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
) -> Result<f64, String> {
    let (n, nrhs) = b.shape();
    let mut resid = Mat::<f64>::from_fn(n, nrhs, |r, c| b[(r, c)]);

    spmm(
        csr.as_view(),
        ConjTrans::NoTrans,
        x,
        resid.view_mut(),
        Accum::Add,
        -1.0,
    )
    .map_err(|e| format!("Krylov residual spmm: {e}"))?;

    let mut max_rel = 0.0_f64;

    for c in 0..nrhs {
        let mut r_sq = 0.0_f64;
        let mut b_sq = 0.0_f64;

        for r in 0..n {
            let rv = resid[(r, c)];
            let bv = b[(r, c)];
            r_sq += rv * rv;
            b_sq += bv * bv;
        }

        let rel = r_sq.sqrt() / b_sq.sqrt().max(f64::MIN_POSITIVE);
        if rel > max_rel {
            max_rel = rel;
        }
    }

    Ok(max_rel)
}

pub(crate) fn run_krylov_suite(quick: bool, exec: Executor<'_>) -> Result<Vec<KrylovRow>, String> {
    let (nx, ny) = if quick { (30, 30) } else { (40, 40) };
    let nrhs = 8usize;
    let reps = if quick { 3 } else { 5 };
    let csr = build_2d_convection_diffusion_csr(nx, ny)?;
    let n = csr.nrows();

    let precond = Ilu0Preconditioner::factor(csr.as_view())
        .map_err(|e| format!("Ilu0Preconditioner::factor: {e}"))?;

    // 8 linearly independent spatial modes as ground-truth RHS columns.
    let x_true = Mat::from_fn(n, nrhs, |idx, col| {
        let x = idx % nx;
        let y = idx / nx;
        let kx = (col + 1) as f64 * std::f64::consts::PI / (nx as f64 + 1.0);
        let ky = (col + 2) as f64 * std::f64::consts::PI / (ny as f64 + 1.0);
        let wave = (kx * (x as f64 + 1.0)).sin() * (ky * (y as f64 + 1.0)).cos();
        let bias = (((idx * (col + 3) + 5) % 19) as f64 - 9.0) * 0.03;
        wave + bias
    });

    let mut b_mat = Mat::<f64>::zeros(n, nrhs);
    spmm(
        csr.as_view(),
        ConjTrans::NoTrans,
        x_true.view(),
        b_mat.view_mut(),
        Accum::Replace,
        1.0,
    )
    .map_err(|e| format!("Krylov RHS spmm: {e}"))?;

    let b_cols: Vec<Vec<f64>> = (0..nrhs)
        .map(|c| (0..n).map(|r| b_mat[(r, c)]).collect())
        .collect();

    // 1. 8x single-RHS Gmres
    let single_opts = IterativeOptions::<f64>::default()
        .with_rtol(1e-10)
        .with_restart(30)
        .with_max_iterations(400);
    let mut sbuf = MemBuffer::new(Gmres::scratch_req(
        &csr,
        &precond,
        single_opts.restart,
        exec,
    ));
    let mut x_single = Mat::<f64>::zeros(n, nrhs);
    let mut x_col = vec![0.0_f64; n];
    let mut gmres_total_iters = 0usize;

    let gmres_8x_ms = measure_median_ms(1, reps, || {
        gmres_total_iters = 0;

        for (c, rhs_col) in b_cols.iter().enumerate() {
            x_col.fill(0.0);

            let outcome = Gmres::solve_in_place(
                &csr,
                &precond,
                VectorView::from_slice(rhs_col),
                VectorViewMut::from_slice(&mut x_col),
                single_opts,
                exec,
                MemStack::new(&mut sbuf),
            )
            .map_err(|e| format!("Gmres col {c}: {e}"))?;

            if !outcome.is_converged() {
                return Err(format!("Gmres col {c} failed to converge: {outcome:?}"));
            }

            gmres_total_iters += outcome.iterations();
            for (r, &val) in x_col.iter().enumerate() {
                x_single[(r, c)] = val;
            }
        }

        black_box(x_single[(0, 0)]);
        Ok(())
    })?;

    let gmres_max_rel_res = max_col_rel_residual(&csr, x_single.view(), b_mat.view())?;
    if !gmres_max_rel_res.is_finite() || gmres_max_rel_res > 1e-9 {
        return Err(format!(
            "8x Gmres residual too high: {gmres_max_rel_res:.3e}"
        ));
    }

    // 2. BlockGmres (nrhs = 8)
    let block_opts = IterativeOptions::<f64>::default()
        .with_rtol(1e-10)
        .with_restart(20)
        .with_max_iterations(200);
    let mut bbuf = MemBuffer::new(BlockGmres::scratch_req(
        &csr,
        &precond,
        nrhs,
        block_opts.restart,
        exec,
    ));
    let mut x_block = Mat::<f64>::zeros(n, nrhs);
    let mut block_gmres_iters = 0usize;
    let mut block_gmres_deflated = 0usize;

    let block_gmres_ms = measure_median_ms(1, reps, || {
        x_block.resize_zeros(n, nrhs);

        let outcome = BlockGmres::solve_in_place(
            &csr,
            &precond,
            b_mat.view(),
            x_block.view_mut(),
            block_opts,
            exec,
            MemStack::new(&mut bbuf),
        )
        .map_err(|e| format!("BlockGmres: {e}"))?;

        if !outcome.is_converged() {
            return Err(format!("BlockGmres failed to converge: {outcome:?}"));
        }

        block_gmres_iters = outcome.iterations();
        block_gmres_deflated = outcome.deflated_columns();
        black_box(x_block[(0, 0)]);
        Ok(())
    })?;

    let block_gmres_max_rel_res = max_col_rel_residual(&csr, x_block.view(), b_mat.view())?;
    if !block_gmres_max_rel_res.is_finite() || block_gmres_max_rel_res > 1e-9 {
        return Err(format!(
            "BlockGmres residual too high: {block_gmres_max_rel_res:.3e}"
        ));
    }

    let speedup = gmres_8x_ms / block_gmres_ms.max(1e-9);

    Ok(vec![KrylovRow {
        case_name: format!("2D {nx}x{ny} convection-diffusion (ILU0)"),
        nrows: n,
        nnz_a: csr.nnz(),
        nrhs,
        gmres_8x_ms,
        gmres_total_iters,
        gmres_max_rel_res,
        block_gmres_ms,
        block_gmres_iters,
        block_gmres_deflated,
        block_gmres_max_rel_res,
        speedup,
    }])
}
