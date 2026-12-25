//! Dirichlet boundary elimination (`DirichletSystem`), automatic SPD solver dispatch
//! (`SpdSolver`), indefinite `SparseLdlt` with automatic 2x2 Bunch–Kaufman pivoting, and
//! lockstep SoA `BatchRefactorTape` parameter sweeps.
//!
//! Run with `cargo run --example batched_taped_and_spd`.

use gemmstone::VectorView;
use gemmstone::sparse::{
    BatchRefactorTape, Coo, DEFAULT_TAPE_MIN_PIVOT, SparseLdlt, SpdSolver, SpdSolverOptions,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Assemble a 1D Poisson rod with Dirichlet endpoints x[0] = 1.0, x[n-1] = 0.0,
    //    eliminate fixed DOFs into a reduced SPD `DirichletSystem`, and solve via `SpdSolver`.
    let n = 16usize;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for i in 0..n {
        coo.push(i, i, 2.0);
        if i + 1 < n {
            coo.push(i, i + 1, -1.0);
            coo.push(i + 1, i, -1.0);
        }
    }

    let mut eliminated = vec![false; n];
    eliminated[0] = true;
    eliminated[n - 1] = true;
    let mut known = vec![0.0_f64; n];
    known[0] = 1.0;
    known[n - 1] = 0.0;
    let rhs_full = vec![0.0_f64; n];

    let dirichlet = coo.compile_dirichlet_csr(&eliminated, &known, &rhs_full)?;
    let mut spd = SpdSolver::prepare(dirichlet.matrix.as_view(), SpdSolverOptions::default())?;
    let (x_free, report) = spd.solve(&dirichlet.rhs)?;
    let x_full = dirichlet.scatter_solution(&x_free, &known)?;
    println!(
        "Dirichlet + SpdSolver ({:?}): x[0]={:.3}, x[mid]={:.3}, x[end]={:.3}",
        report.method,
        x_full[0],
        x_full[n / 2],
        x_full[n - 1]
    );

    // 2. Indefinite saddle-point system solved directly via `SparseLdlt` (automatic 2x2 pivots).
    let mut kkt_coo = Coo::<f64>::new(4, 4);
    for (r, c, v) in [
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 2, -0.5),
        (2, 1, -0.5),
        (2, 2, 3.0),
        (2, 3, 1.0),
        (3, 2, 1.0),
    ] {
        kkt_coo.push(r, c, v);
    }
    let (kkt, _) = kkt_coo.compile_csc()?;
    let ldlt = SparseLdlt::new(kkt.as_view())?;
    let x_kkt = ldlt.solve_vec(VectorView::from_slice(&[1.0, 2.0, 3.0, 4.0]))?;
    println!(
        "SparseLdlt saddle solve: inertia={:?} 2x2_pivots={} x={:.4?}",
        ldlt.inertia(),
        ldlt.num_2x2_pivots(),
        x_kkt.as_slice()
    );

    // 3. Compile a `BatchRefactorTape` once and solve 8 parameter-perturbed systems in lockstep SoA.
    let mut sweep_coo = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        sweep_coo.push(i, i, 4.0);
        if i + 1 < 4 {
            sweep_coo.push(i, i + 1, -1.0);
            sweep_coo.push(i + 1, i, -1.0);
        }
    }
    let (nominal, _) = sweep_coo.compile_csc()?;
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view())?;
    let pattern_slots = tape.map_pattern_slots(nominal.pattern())?;

    let batch = 8usize;
    let stride = 8usize;
    let mut slots = vec![0.0_f64; tape.num_slots() * stride];
    let mut rhs_orig = vec![0.0_f64; 4 * stride];
    let mut rhs_piv = vec![0.0_f64; 4 * stride];
    let mut x_orig = vec![0.0_f64; 4 * stride];
    let mut ok = vec![false; batch];

    let mut lane_vals = nominal.values().to_vec();
    for lane in 0..batch {
        let scale = 1.0 + 0.1 * lane as f64;
        for (dst, &src) in lane_vals.iter_mut().zip(nominal.values()) {
            *dst = src * scale;
        }
        tape.scatter_compressed_lane(&pattern_slots, &lane_vals, &mut slots, lane, stride)?;
        for r in 0..4 {
            rhs_orig[r * stride + lane] = (r + 1) as f64;
        }
    }

    tape.permute_rhs_soa(&rhs_orig, &mut rhs_piv, batch, stride)?;
    let stable = tape.factor_and_solve_pivoted_soa(
        &mut slots,
        &mut rhs_piv,
        batch,
        stride,
        DEFAULT_TAPE_MIN_PIVOT,
        &mut ok,
    )?;
    tape.unpermute_sol_soa(&rhs_piv, &mut x_orig, batch, stride)?;
    assert_eq!(stable, batch);
    println!(
        "BatchRefactorTape solved {stable}/{batch} lanes: lane0 x[0]={:.5}, lane7 x[0]={:.5}",
        x_orig[0],
        x_orig[batch - 1]
    );

    Ok(())
}
