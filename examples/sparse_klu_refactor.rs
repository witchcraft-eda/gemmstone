//! Compile a circuit pattern once and update the coefficients in each Newton step.
//!
//! Run with `cargo run --example sparse_klu_refactor`.

use gemmstone::sparse::sparse_componentwise_backward_error;
use gemmstone::{Coo, SparseLuWorkspace, VectorView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 6-node resistive + nonlinear diode-like ladder:
    //   V_in = 1.0 V drives node 0 through R_src = 100 Ohm;
    //   nodes 0..5 coupled by R_ser = 50 Ohm, each with shunt conductance g_shunt(k).
    let n = 6usize;
    let r_src = 100.0_f64;
    let r_ser = 50.0_f64;
    let g_src = 1.0 / r_src;
    let g_ser = 1.0 / r_ser;

    let mut coo = Coo::<f64, u32>::new(n, n);
    let mut diag_triplets = Vec::with_capacity(n);

    // Base passive stamps + placeholder dynamic conductance entries on each diagonal
    coo.push(0, 0, g_src);
    for i in 0..n {
        if i + 1 < n {
            coo.push(i, i, g_ser);
            coo.push(i + 1, i + 1, g_ser);
            coo.push(i, i + 1, -g_ser);
            coo.push(i + 1, i, -g_ser);
        }
        let idx = coo.push(i, i, 1e-3);
        diag_triplets.push(idx);
    }

    // Compile CSC pattern once and extract direct O(1) stamp slots
    let (mut mat, stamp_map) = coo.compile_csc()?;
    let diag_slots: Vec<_> = diag_triplets.iter().map(|&t| stamp_map.slot(t)).collect();
    let base_values = mat.values().to_vec();

    // Analyze the topology and warm the numeric buffers.
    let mut ws = SparseLuWorkspace::analyze(mat.pattern())?;
    let mut scratch = gemmstone::MemBuffer::new(gemmstone::StackReq::EMPTY);
    ws.factor(mat.as_view(), &mut scratch)?;

    let rhs = [g_src * 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // Reuse the stamp slots and pivot order for five Newton updates.
    for step in 0..5 {
        let g_nl = 1e-3 * (1.0 + 0.5 * step as f64);
        mat.values_mut().copy_from_slice(&base_values);
        for &slot in &diag_slots {
            mat.try_stamp(slot, g_nl)?;
        }

        let lu = ws.factor(mat.as_view(), &mut scratch)?;
        let status = lu.status().unwrap();
        let mut x = rhs;
        lu.solve_slice_in_place(&mut x, gemmstone::Executor::Seq, &mut scratch)?;

        let berr = sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&x),
        )?;
        assert!(berr < 1e-14, "backward error too large: {berr:e}");
        println!(
            "step={step} g_nl={g_nl:.4e} S refactor={status:?} v0={:.6} V v_end={:.6} V berr={berr:.2e}",
            x[0],
            x[n - 1]
        );
    }

    Ok(())
}
