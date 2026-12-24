# gemmstone-krylov

Solve matrix-free systems with CG, MINRES, BiCGSTAB, GMRES or flexible GMRES.
Pass a borrowed matrix or implement `gemmstone_core::LinOp` for your model.

```rust
use gemmstone_core::{IdentityPreconditioner, MatrixView, VectorView};
use gemmstone_krylov::Cg;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = MatrixView::from_row_major(&[4.0_f64, 1.0, 1.0, 3.0], 2, 2)?;
    let b = VectorView::from_slice(&[5.0, 4.0]);
    let identity = IdentityPreconditioner::new(2);

    let plan = Cg::new().rtol(1e-10).prepare(&a, &identity)?;
    let x = plan.solve(b)?;
    assert!((x[0] - 1.0).abs() < 1e-12);
    Ok(())
}
```

Use `solve_in_place` for an initial guess and reusable scratch space.
Use `solve_with_outcome` to keep an incomplete iterate and its diagnostics.
