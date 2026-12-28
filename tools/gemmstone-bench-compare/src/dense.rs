//! Suite 2: Dense factorizations (`Lu`, `Cholesky`, `Qr`, `Lq`, `Svd`, `Qz`) and `expm`.

use std::hint::black_box;

use cauldrun_scheduler::ThreadPool;
use gemmstone::dense::{
    Cholesky, CholeskyWorkspace, ExpmWorkspace, Lq, LqWorkspace, Lu, LuOptions as DenseLuOptions,
    LuWorkspace, Qr, QrWorkspace, Qz, Svd, SvdJob, SvdWorkspace, componentwise_backward_error,
};
use gemmstone::kernels::{Accum, gemm, gemm_scratch_req};
use gemmstone::{
    ConjTrans, Executor, Mat, MatrixView, MemBuffer, MemStack, Side, VectorView, VectorViewMut,
};

use crate::measure_median_ms;
use crate::report::DenseRow;

struct DenseFixtures {
    n: usize,
    a: Mat<f64>,
    a_spd: Mat<f64>,
    b_pencil: Mat<f64>,
    a_exp: Mat<f64>,
    b: Vec<f64>,
    b_spd: Vec<f64>,
}

#[derive(Clone, Copy)]
struct DenseBenchCtx<'a> {
    exec: Executor<'a>,
    threads: usize,
    fast_reps: usize,
    spectral_reps: usize,
}

fn dense_matvec(a: MatrixView<'_, f64>, x: &[f64]) -> Vec<f64> {
    let n = a.nrows();
    let mut b = vec![0.0_f64; n];

    for (r, slot) in b.iter_mut().enumerate() {
        let mut sum = 0.0_f64;

        for (c, &xv) in x.iter().enumerate() {
            sum = a[(r, c)].mul_add(xv, sum);
        }

        *slot = sum;
    }

    b
}

fn build_dense_fixtures(n: usize) -> DenseFixtures {
    let diag_bias = 2.0 * (n as f64).sqrt() + 4.0;

    let a = Mat::from_fn(n, n, |r, c| {
        if r == c {
            diag_bias + ((r * 7) % 13) as f64 * 0.15
        } else {
            let base = (((r * 17 + c * 31) % 23) as f64 - 11.0) * 0.03;
            let asym = if r < c { 0.02 } else { -0.01 };
            base + asym
        }
    });

    let a_spd = Mat::from_fn(n, n, |r, c| {
        if r == c {
            diag_bias * 1.5 + ((r * 5) % 11) as f64 * 0.2
        } else {
            0.5 * (a[(r, c)] + a[(c, r)])
        }
    });

    let b_pencil = Mat::from_fn(n, n, |r, c| {
        if r == c {
            3.5 + (r % 9) as f64 * 0.25
        } else {
            0.04 / (1.0 + r.abs_diff(c) as f64)
        }
    });

    let norm_a = a.norm_1().max(1.0);
    let a_exp = a.scale(1.5 / norm_a);

    let x_true: Vec<f64> = (0..n)
        .map(|i| 0.75 + (((i * 11 + 3) % 17) as f64 - 8.0) * 0.08)
        .collect();
    let b = dense_matvec(a.view(), &x_true);
    let b_spd = dense_matvec(a_spd.view(), &x_true);

    DenseFixtures {
        n,
        a,
        a_spd,
        b_pencil,
        a_exp,
        b,
        b_spd,
    }
}

fn rel_frob_diff(a: MatrixView<'_, f64>, b: MatrixView<'_, f64>) -> f64 {
    let (m, n) = a.shape();
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for r in 0..m {
        for c in 0..n {
            let av = a[(r, c)];
            let d = av - b[(r, c)];
            diff_sq += d * d;
            ref_sq += av * av;
        }
    }

    diff_sq.sqrt() / ref_sq.sqrt().max(f64::MIN_POSITIVE)
}

fn bench_dense_lu(fx: &DenseFixtures, ctx: DenseBenchCtx<'_>) -> Result<DenseRow, String> {
    let n = fx.n;
    let n3 = (n as f64).powi(3);
    let mut ws = LuWorkspace::<f64>::new();
    let mut buf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(n, ctx.exec)
            .or(Lu::<f64>::solve_scratch_req_for(n, 1, ctx.exec)),
    );
    let opts = DenseLuOptions::default();

    let median_ms = measure_median_ms(1, ctx.fast_reps, || {
        let lu = ws
            .factor_with(fx.a.view(), opts, (ctx.exec, MemStack::new(&mut buf)))
            .map_err(|e| format!("dense Lu N={n}: {e}"))?;
        black_box(lu.nrows());
        Ok(())
    })?;

    let lu = ws
        .current()
        .ok_or_else(|| "missing Lu factor".to_string())?;
    let mut x = fx.b.clone();

    lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        ctx.exec,
        MemStack::new(&mut buf),
    )
    .map_err(|e| format!("dense Lu solve N={n}: {e}"))?;

    let berr = componentwise_backward_error(
        fx.a.view(),
        VectorView::from_slice(&fx.b),
        VectorView::from_slice(&x),
    )
    .map_err(|e| format!("dense Lu berr N={n}: {e}"))?;

    if !berr.is_finite() || berr > 1e-12 {
        return Err(format!(
            "dense Lu N={n} backward error too high: {berr:.3e}"
        ));
    }

    Ok(DenseRow {
        op: "Lu".to_string(),
        scalar: "f64".to_string(),
        n,
        threads: ctx.threads,
        median_ms,
        gflops: Some((2.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
        error_metric: "berr".to_string(),
        error_value: berr,
    })
}

fn bench_dense_cholesky(fx: &DenseFixtures, ctx: DenseBenchCtx<'_>) -> Result<DenseRow, String> {
    let n = fx.n;
    let n3 = (n as f64).powi(3);
    let mut ws = CholeskyWorkspace::<f64>::new();
    let mut buf = MemBuffer::new(
        Cholesky::<f64>::factor_scratch_req(n, ctx.exec)
            .or(Cholesky::<f64>::solve_scratch_req_for(n, 1, ctx.exec)),
    );

    let median_ms = measure_median_ms(1, ctx.fast_reps, || {
        let chol = ws
            .factor(
                fx.a_spd.view(),
                Side::Lower,
                (ctx.exec, MemStack::new(&mut buf)),
            )
            .map_err(|e| format!("dense Cholesky N={n}: {e}"))?;
        black_box(chol.nrows());
        Ok(())
    })?;

    let chol = ws
        .current()
        .ok_or_else(|| "missing Cholesky factor".to_string())?;
    let mut x = fx.b_spd.clone();

    chol.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ctx.exec,
        MemStack::new(&mut buf),
    )
    .map_err(|e| format!("dense Cholesky solve N={n}: {e}"))?;

    let berr = componentwise_backward_error(
        fx.a_spd.view(),
        VectorView::from_slice(&fx.b_spd),
        VectorView::from_slice(&x),
    )
    .map_err(|e| format!("dense Cholesky berr N={n}: {e}"))?;

    if !berr.is_finite() || berr > 1e-12 {
        return Err(format!(
            "dense Cholesky N={n} backward error too high: {berr:.3e}"
        ));
    }

    Ok(DenseRow {
        op: "Cholesky".to_string(),
        scalar: "f64".to_string(),
        n,
        threads: ctx.threads,
        median_ms,
        gflops: Some((1.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
        error_metric: "berr".to_string(),
        error_value: berr,
    })
}

fn bench_dense_qr(fx: &DenseFixtures, ctx: DenseBenchCtx<'_>) -> Result<DenseRow, String> {
    let n = fx.n;
    let n3 = (n as f64).powi(3);
    let mut ws = QrWorkspace::<f64>::new();
    let mut buf = MemBuffer::new(
        Qr::<f64>::factor_scratch_req(n, n, ctx.exec)
            .or(Qr::<f64>::solve_scratch_req(n, n, 1, ctx.exec)),
    );

    let median_ms = measure_median_ms(1, ctx.fast_reps, || {
        let qr = ws
            .factor(fx.a.view(), (ctx.exec, MemStack::new(&mut buf)))
            .map_err(|e| format!("dense Qr N={n}: {e}"))?;
        black_box(qr.nrows());
        Ok(())
    })?;

    let qr = ws
        .current()
        .ok_or_else(|| "missing Qr factor".to_string())?;
    let rhs_view =
        MatrixView::from_col_major(&fx.b, n, 1).map_err(|e| format!("dense Qr rhs view: {e}"))?;
    let mut sol = Mat::<f64>::zeros(n, 1);

    qr.solve_least_squares_into(rhs_view, sol.view_mut(), ctx.exec, MemStack::new(&mut buf))
        .map_err(|e| format!("dense Qr solve N={n}: {e}"))?;

    let x: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
    let berr = componentwise_backward_error(
        fx.a.view(),
        VectorView::from_slice(&fx.b),
        VectorView::from_slice(&x),
    )
    .map_err(|e| format!("dense Qr berr N={n}: {e}"))?;

    if !berr.is_finite() || berr > 1e-12 {
        return Err(format!(
            "dense Qr N={n} backward error too high: {berr:.3e}"
        ));
    }

    Ok(DenseRow {
        op: "Qr".to_string(),
        scalar: "f64".to_string(),
        n,
        threads: ctx.threads,
        median_ms,
        gflops: Some((4.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
        error_metric: "berr".to_string(),
        error_value: berr,
    })
}

fn bench_dense_lq(fx: &DenseFixtures, ctx: DenseBenchCtx<'_>) -> Result<DenseRow, String> {
    let n = fx.n;
    let n3 = (n as f64).powi(3);
    let mut ws = LqWorkspace::<f64>::new();
    let mut buf = MemBuffer::new(
        Lq::<f64>::factor_scratch_req(n, n, ctx.exec)
            .or(Lq::<f64>::solve_scratch_req(n, n, 1, ctx.exec)),
    );

    let median_ms = measure_median_ms(1, ctx.fast_reps, || {
        let lq = ws
            .factor(fx.a.view(), (ctx.exec, MemStack::new(&mut buf)))
            .map_err(|e| format!("dense Lq N={n}: {e}"))?;
        black_box(lq.nrows());
        Ok(())
    })?;

    let lq = ws
        .current()
        .ok_or_else(|| "missing Lq factor".to_string())?;
    let rhs_view =
        MatrixView::from_col_major(&fx.b, n, 1).map_err(|e| format!("dense Lq rhs view: {e}"))?;
    let mut sol = Mat::<f64>::zeros(n, 1);

    lq.solve_min_norm_into(rhs_view, sol.view_mut(), ctx.exec, MemStack::new(&mut buf))
        .map_err(|e| format!("dense Lq solve N={n}: {e}"))?;

    let x: Vec<f64> = (0..n).map(|i| sol[(i, 0)]).collect();
    let berr = componentwise_backward_error(
        fx.a.view(),
        VectorView::from_slice(&fx.b),
        VectorView::from_slice(&x),
    )
    .map_err(|e| format!("dense Lq berr N={n}: {e}"))?;

    if !berr.is_finite() || berr > 1e-12 {
        return Err(format!(
            "dense Lq N={n} backward error too high: {berr:.3e}"
        ));
    }

    Ok(DenseRow {
        op: "Lq".to_string(),
        scalar: "f64".to_string(),
        n,
        threads: ctx.threads,
        median_ms,
        gflops: Some((4.0 / 3.0) * n3 / (median_ms.max(1e-9) * 1e6)),
        error_metric: "berr".to_string(),
        error_value: berr,
    })
}

fn bench_dense_svd(fx: &DenseFixtures, ctx: DenseBenchCtx<'_>) -> Result<DenseRow, String> {
    let n = fx.n;
    let mut ws = SvdWorkspace::<f64>::new();
    let mut buf = MemBuffer::new(Svd::<f64>::compute_scratch_req(
        n,
        n,
        SvdJob::Thin,
        ctx.exec,
    ));

    let median_ms = measure_median_ms(1, ctx.spectral_reps, || {
        let svd = ws
            .compute(
                fx.a.view(),
                SvdJob::Thin,
                (ctx.exec, MemStack::new(&mut buf)),
            )
            .map_err(|e| format!("dense Svd N={n}: {e}"))?;
        black_box(svd.singular_values().first().copied());
        Ok(())
    })?;

    let svd = ws
        .current()
        .ok_or_else(|| "missing Svd factor".to_string())?;
    let u = svd.u();
    let vh = svd.vh();
    let sigma = svd.singular_values();
    let u_sigma = Mat::from_fn(n, n, |r, c| u[(r, c)] * sigma[c]);
    let mut recon = Mat::<f64>::zeros(n, n);
    let mut gbuf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));

    gemm(
        u_sigma.view(),
        vh,
        recon.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .map_err(|e| format!("dense Svd recon gemm N={n}: {e}"))?;

    let recon_err = rel_frob_diff(fx.a.view(), recon.view());
    if !recon_err.is_finite() || recon_err > 1e-12 {
        return Err(format!(
            "dense Svd N={n} reconstruction error too high: {recon_err:.3e}"
        ));
    }

    Ok(DenseRow {
        op: "Svd (thin)".to_string(),
        scalar: "f64".to_string(),
        n,
        threads: ctx.threads,
        median_ms,
        gflops: None,
        error_metric: "rel_recon".to_string(),
        error_value: recon_err,
    })
}

fn bench_dense_qz(fx: &DenseFixtures, ctx: DenseBenchCtx<'_>) -> Result<DenseRow, String> {
    let n = fx.n;
    let mut buf = MemBuffer::new(Qz::<f64>::compute_scratch_req(n, ctx.exec));
    let mut last_qz = None;

    let median_ms = measure_median_ms(1, ctx.spectral_reps, || {
        let qz = Qz::compute(
            fx.a.view(),
            fx.b_pencil.view(),
            ctx.exec,
            MemStack::new(&mut buf),
        )
        .map_err(|e| format!("dense Qz N={n}: {e}"))?;
        black_box(qz.eigenvalues().len());
        last_qz = Some(qz);
        Ok(())
    })?;

    let qz = last_qz.ok_or_else(|| "missing Qz factor".to_string())?;
    let mut tmp = Mat::<f64>::zeros(n, n);
    let mut recon_a = Mat::<f64>::zeros(n, n);
    let mut recon_b = Mat::<f64>::zeros(n, n);
    let mut gbuf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));
    let zt = qz.z().transpose();

    gemm(
        qz.q(),
        qz.s(),
        tmp.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .map_err(|e| format!("dense Qz Q*S gemm N={n}: {e}"))?;
    gemm(
        tmp.view(),
        zt,
        recon_a.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .map_err(|e| format!("dense Qz Q*S*Z^T gemm N={n}: {e}"))?;

    gemm(
        qz.q(),
        qz.t(),
        tmp.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .map_err(|e| format!("dense Qz Q*T gemm N={n}: {e}"))?;
    gemm(
        tmp.view(),
        zt,
        recon_b.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .map_err(|e| format!("dense Qz Q*T*Z^T gemm N={n}: {e}"))?;

    let err_a = rel_frob_diff(fx.a.view(), recon_a.view());
    let err_b = rel_frob_diff(fx.b_pencil.view(), recon_b.view());
    let qz_err = err_a.max(err_b);

    if !qz_err.is_finite() || qz_err > 1e-11 {
        return Err(format!(
            "dense Qz N={n} reconstruction error too high: {qz_err:.3e}"
        ));
    }

    Ok(DenseRow {
        op: "Qz".to_string(),
        scalar: "f64".to_string(),
        n,
        threads: ctx.threads,
        median_ms,
        gflops: None,
        error_metric: "rel_recon".to_string(),
        error_value: qz_err,
    })
}

fn bench_dense_expm(fx: &DenseFixtures, ctx: DenseBenchCtx<'_>) -> Result<DenseRow, String> {
    let n = fx.n;
    let mut ws = ExpmWorkspace::<f64>::new();
    let mut out = Mat::<f64>::zeros(n, n);
    let mut buf = MemBuffer::new(ExpmWorkspace::<f64>::compute_scratch_req(n, ctx.exec));

    let median_ms = measure_median_ms(1, ctx.fast_reps, || {
        ws.compute_into(
            fx.a_exp.view(),
            out.view_mut(),
            (ctx.exec, MemStack::new(&mut buf)),
        )
        .map_err(|e| format!("dense expm N={n}: {e}"))?;
        black_box(out[(0, 0)]);
        Ok(())
    })?;

    let neg_a = fx.a_exp.scale(-1.0);
    let mut out_neg = Mat::<f64>::zeros(n, n);

    ws.compute_into(
        neg_a.view(),
        out_neg.view_mut(),
        (ctx.exec, MemStack::new(&mut buf)),
    )
    .map_err(|e| format!("dense expm(-A) N={n}: {e}"))?;

    let mut prod = Mat::<f64>::zeros(n, n);
    let mut gbuf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));

    gemm(
        out.view(),
        out_neg.view(),
        prod.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .map_err(|e| format!("dense expm verify gemm N={n}: {e}"))?;

    let eye = Mat::<f64>::identity(n);
    let expm_err = rel_frob_diff(eye.view(), prod.view());

    if !expm_err.is_finite() || expm_err > 1e-12 {
        return Err(format!(
            "dense expm N={n} exp(A)*exp(-A)=I error too high: {expm_err:.3e}"
        ));
    }

    Ok(DenseRow {
        op: "expm".to_string(),
        scalar: "f64".to_string(),
        n,
        threads: ctx.threads,
        median_ms,
        gflops: None,
        error_metric: "inv_err".to_string(),
        error_value: expm_err,
    })
}

pub(crate) fn run_dense_suite(quick: bool, pool: &ThreadPool) -> Result<Vec<DenseRow>, String> {
    let sizes: &[usize] = if quick { &[64, 128] } else { &[128, 256] };
    let ctx = DenseBenchCtx {
        exec: pool.executor(),
        threads: pool.lanes().max(1),
        fast_reps: if quick { 3 } else { 5 },
        spectral_reps: if quick { 2 } else { 3 },
    };
    let mut rows = Vec::new();

    for &n in sizes {
        let fx = build_dense_fixtures(n);

        rows.push(bench_dense_lu(&fx, ctx)?);
        rows.push(bench_dense_cholesky(&fx, ctx)?);
        rows.push(bench_dense_qr(&fx, ctx)?);
        rows.push(bench_dense_lq(&fx, ctx)?);
        rows.push(bench_dense_svd(&fx, ctx)?);
        rows.push(bench_dense_qz(&fx, ctx)?);
        rows.push(bench_dense_expm(&fx, ctx)?);
    }

    Ok(rows)
}
