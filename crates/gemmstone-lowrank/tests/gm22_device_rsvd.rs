//! Parity verification for `GM22` [`DeviceRandomizedSvd`] on square and rectangular real and
//! complex operators over [`CpuVectorSpace`].

use gemmstone_core::{
    Accum, Complex64, ConjTrans, CpuVectorSpace, DeviceLinOp, Executor, SolveError,
};
use gemmstone_lowrank::{
    DeviceRandomizedSvd, RsvdOptions, device_rsvd_with_options, rsvd_with_options,
};
use gemmstone_matrix::Mat;

fn build_low_rank_real(m: usize, n: usize, rank: usize) -> Mat<f64> {
    let mut a = Mat::<f64>::zeros(m, n);

    for k in 0..rank {
        let sigma = 10.0_f64.powf(-(k as f64) * 0.45);

        for i in 0..m {
            let ui = ((i + 1) as f64 * (k + 1) as f64 * 0.17).sin();

            for j in 0..n {
                let vj = ((j + 1) as f64 * (k + 2) as f64 * 0.13).cos();
                a[(i, j)] += sigma * ui * vj;
            }
        }
    }

    a
}

fn build_low_rank_complex(m: usize, n: usize, rank: usize) -> Mat<Complex64> {
    let mut a = Mat::<Complex64>::zeros(m, n);

    for k in 0..rank {
        let sigma = 10.0_f64.powf(-(k as f64) * 0.4);

        for i in 0..m {
            let phase_u = (i + 1) as f64 * (k + 1) as f64 * 0.19;
            let ui = Complex64::new(phase_u.cos(), phase_u.sin());

            for j in 0..n {
                let phase_v = (j + 1) as f64 * (k + 2) as f64 * 0.11;
                let vj = Complex64::new(phase_v.cos(), -phase_v.sin());
                a[(i, j)] += ui * vj * Complex64::new(sigma, 0.0);
            }
        }
    }

    a
}

fn frob_rel_err_f64(a: &Mat<f64>, approx: &Mat<f64>) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut norm_sq = 0.0_f64;

    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let d = a[(r, c)] - approx[(r, c)];
            err_sq += d * d;
            norm_sq += a[(r, c)] * a[(r, c)];
        }
    }

    (err_sq / norm_sq.max(1e-300)).sqrt()
}

fn frob_rel_err_c64(a: &Mat<Complex64>, approx: &Mat<Complex64>) -> f64 {
    let mut err_sq = 0.0_f64;
    let mut norm_sq = 0.0_f64;

    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            let d = a[(r, c)] - approx[(r, c)];
            err_sq += d.norm_sqr();
            norm_sq += a[(r, c)].norm_sqr();
        }
    }

    (err_sq / norm_sq.max(1e-300)).sqrt()
}

#[test]
fn device_rsvd_square_real_and_complex_match_host_rsvd() {
    let n = 48usize;
    let rank = 6usize;
    let opts = RsvdOptions::new(rank)
        .with_oversampling(8)
        .with_power_iters(2);

    // Real square operator.
    let a = build_low_rank_real(n, n, rank);
    let space = CpuVectorSpace::<f64>::new(n, Executor::Seq);
    let op = space.adapt_op(&a);

    let host = rsvd_with_options(a.view(), opts).unwrap();
    let dev = device_rsvd_with_options(&space, &op, opts).unwrap();
    let recon = dev.reconstruct_host(&space, &space).unwrap();

    assert_eq!(dev.rank(), rank);
    assert!(frob_rel_err_f64(&a, &recon) <= 1e-12);

    for (&s_h, &s_d) in host
        .singular_values()
        .iter()
        .zip(dev.singular_values().iter())
    {
        assert!((s_h - s_d).abs() <= 1e-11 * s_h.max(1.0));
    }

    // Complex square operator.
    let ac = build_low_rank_complex(n, n, rank);
    let space_c = CpuVectorSpace::<Complex64>::new(n, Executor::Seq);
    let op_c = space_c.adapt_op(&ac);

    let host_c = rsvd_with_options(ac.view(), opts).unwrap();
    let dev_c = device_rsvd_with_options(&space_c, &op_c, opts).unwrap();
    let recon_c = dev_c.reconstruct_host(&space_c, &space_c).unwrap();

    assert_eq!(dev_c.rank(), rank);
    assert!(frob_rel_err_c64(&ac, &recon_c) <= 1e-12);

    for (&s_h, &s_d) in host_c
        .singular_values()
        .iter()
        .zip(dev_c.singular_values().iter())
    {
        assert!((s_h - s_d).abs() <= 1e-11 * s_h.max(1.0));
    }
}

struct RectFwd<'a>(&'a Mat<f64>);
struct RectAdj<'a>(&'a Mat<f64>);

impl DeviceLinOp<f64, CpuVectorSpace<'_, f64>> for RectFwd<'_> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }

    fn ncols(&self) -> usize {
        self.0.ncols()
    }

    fn apply_device(
        &self,
        _space: &CpuVectorSpace<'_, f64>,
        x: &gemmstone_core::CpuVec<f64>,
        y: &mut gemmstone_core::CpuVec<f64>,
        accum: Accum,
        alpha: f64,
        _scratch: &mut gemmstone_core::CpuVectorScratch,
    ) -> Result<(), SolveError> {
        let xs = x.as_slice();
        let ys = y.as_mut_slice();

        for (r, yr) in ys.iter_mut().enumerate().take(self.0.nrows()) {
            let mut acc = 0.0_f64;

            for (c, &xc) in xs.iter().enumerate().take(self.0.ncols()) {
                acc += self.0[(r, c)] * xc;
            }

            match accum {
                Accum::Replace => *yr = alpha * acc,
                Accum::Add => *yr += alpha * acc,
            }
        }

        Ok(())
    }
}

impl DeviceLinOp<f64, CpuVectorSpace<'_, f64>> for RectAdj<'_> {
    fn nrows(&self) -> usize {
        self.0.ncols()
    }

    fn ncols(&self) -> usize {
        self.0.nrows()
    }

    fn apply_device(
        &self,
        _space: &CpuVectorSpace<'_, f64>,
        x: &gemmstone_core::CpuVec<f64>,
        y: &mut gemmstone_core::CpuVec<f64>,
        accum: Accum,
        alpha: f64,
        _scratch: &mut gemmstone_core::CpuVectorScratch,
    ) -> Result<(), SolveError> {
        let xs = x.as_slice();
        let ys = y.as_mut_slice();

        for (c, yc) in ys.iter_mut().enumerate().take(self.0.ncols()) {
            let mut acc = 0.0_f64;

            for (r, &xr) in xs.iter().enumerate().take(self.0.nrows()) {
                acc += self.0[(r, c)] * xr;
            }

            match accum {
                Accum::Replace => *yc = alpha * acc,
                Accum::Add => *yc += alpha * acc,
            }
        }

        Ok(())
    }

    fn apply_trans_device(
        &self,
        space: &CpuVectorSpace<'_, f64>,
        trans: ConjTrans,
        x: &gemmstone_core::CpuVec<f64>,
        y: &mut gemmstone_core::CpuVec<f64>,
        accum: Accum,
        alpha: f64,
        scratch: &mut gemmstone_core::CpuVectorScratch,
    ) -> Result<(), SolveError> {
        match trans {
            ConjTrans::NoTrans => self.apply_device(space, x, y, accum, alpha, scratch),
            ConjTrans::Trans | ConjTrans::ConjTrans => Err(SolveError::UnsupportedOperation),
        }
    }
}

#[test]
fn device_rsvd_rectangular_operator_matches_host_rsvd() {
    let m = 60usize;
    let n = 40usize;
    let rank = 5usize;
    let a = build_low_rank_real(m, n, rank);
    let opts = RsvdOptions::new(rank)
        .with_oversampling(8)
        .with_power_iters(2);

    let row_space = CpuVectorSpace::<f64>::new(m, Executor::Seq);
    let col_space = CpuVectorSpace::<f64>::new(n, Executor::Seq);

    let fwd = RectFwd(&a);
    let adj = RectAdj(&a);

    let host = rsvd_with_options(a.view(), opts).unwrap();
    let dev = DeviceRandomizedSvd::compute_rectangular_device(
        &row_space,
        &col_space,
        |_cs, rs, x, y, s| fwd.apply_device(rs, x, y, Accum::Replace, 1.0, s),
        |_rs, cs, x, y, s| adj.apply_device(cs, x, y, Accum::Replace, 1.0, s),
        opts,
    )
    .unwrap();
    let recon = dev.reconstruct_host(&row_space, &col_space).unwrap();

    assert_eq!(dev.rank(), rank);
    assert!(frob_rel_err_f64(&a, &recon) <= 1e-12);

    for (&s_h, &s_d) in host
        .singular_values()
        .iter()
        .zip(dev.singular_values().iter())
    {
        assert!((s_h - s_d).abs() <= 1e-11 * s_h.max(1.0));
    }
}
