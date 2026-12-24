//! Symmetrically equilibrated mixed-precision PCG (`FP64` outer state + `FP32` AMG/IC(0)
//! preconditioner) on a 2D SPD resistive power-grid mesh, alongside detected
//! `HardwareTopology` and `SchedulerPolicy` inspection.
//!
//! Run with:
//! ```sh
//! cargo run --example mixed_precision_pcg
//! ```

use gemmstone::execution::{HardwareTopology, SchedulerPolicy};
use gemmstone::iterative::IterativeOptions;
use gemmstone::sparse::{Coo, MixedPcg, MixedPcgPreconditioner};
use gemmstone::{VectorView, VectorViewMut};

fn build_2d_spd_grid(nx: usize, ny: usize) -> (Coo<f64, u32>, Vec<f64>) {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, 5 * n);
    let mut rhs = vec![0.0_f64; n];

    let g_h = 1.0 / 5.0; // 5 Ohm horizontal rail resistance
    let g_v = 1.0 / 8.0; // 8 Ohm vertical strap resistance
    let g_leak = 1e-4; // shunt load conductance

    for y in 0..ny {
        for x in 0..nx {
            let idx = y * nx + x;
            let mut diag = g_leak;
            if x > 0 {
                coo.push(idx, idx - 1, -g_h);
                diag += g_h;
            }
            if x + 1 < nx {
                coo.push(idx, idx + 1, -g_h);
                diag += g_h;
            }
            if y > 0 {
                coo.push(idx, idx - nx, -g_v);
                diag += g_v;
            }
            if y + 1 < ny {
                coo.push(idx, idx + nx, -g_v);
                diag += g_v;
            }
            // Supply pad tied to 1.0 V at corner (0, 0) via 1 Ohm via resistance
            if x == 0 && y == 0 {
                let g_pad = 1.0;
                diag += g_pad;
                rhs[idx] = g_pad * 1.0;
            }
            coo.push(idx, idx, diag);
        }
    }
    (coo, rhs)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let topo = HardwareTopology::detect();
    let policy = SchedulerPolicy::from_hardware(topo);
    println!(
        "Hardware: {} ({} CPUs, fast_lanes={}) | {}",
        topo.cpu_brand,
        topo.total_cpus,
        policy.fast_lanes,
        policy.summary_line()
    );

    let (nx, ny) = (24, 24);
    let n = nx * ny;
    let (coo, rhs) = build_2d_spd_grid(nx, ny);
    let (csr, _) = coo.compile_csr()?;

    let opts = IterativeOptions {
        rtol: 1e-11,
        atol: 1e-14,
        max_iterations: 200,
        ..IterativeOptions::default()
    };

    for (label, precond) in [
        ("FP32 AMG", MixedPcgPreconditioner::Amg),
        ("FP32 IC(0)", MixedPcgPreconditioner::Ic0),
    ] {
        let mut x = vec![0.0_f64; n];
        let outcome = MixedPcg::solve(
            csr.as_view(),
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x),
            precond,
            opts,
        )?;
        assert!(outcome.is_converged(), "{label} failed: {outcome:?}");
        assert!(x[0] > 0.90 && x[n - 1] > 0.50 && x[n - 1] < x[0]);
        println!(
            "{label:10} -> converged in {:3} iters | residual={:.2e} | V(0,0)={:.4} V | V(far)={:.4} V",
            outcome.iterations(),
            outcome.residual(),
            x[0],
            x[n - 1]
        );
    }

    Ok(())
}
