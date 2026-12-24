# gemmstone-dense

Solve dense real and complex systems, fit least squares models and compute
eigenvalues or singular values.

```rust
use gemmstone_dense::{DenseSolve, SolveError, col, mat};

fn main() -> Result<(), SolveError> {
    let a = mat![[2.0_f64, 0.0], [0.0, 4.0]];
    let x = a.solve(&col![6.0, 8.0])?;

    assert_eq!(x, col![3.0, 2.0]);
    Ok(())
}
```

Keep a `Lu` factor for new right-hand sides. Reuse a `LuWorkspace` when
the coefficients change. For positive definite systems, use `Cholesky`.
