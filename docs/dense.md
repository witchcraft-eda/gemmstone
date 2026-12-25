Dense solves, least squares and spectral decompositions. Enable `dense`.

## Choosing a solver

| Problem | Start with |
| --- | --- |
| Square system | `Lu` or `a.solve(&b)` with `DenseSolve` |
| Positive definite system | `Cholesky` |
| Symmetric indefinite system | `PivotedLdlt` for real `f64` matrices |
| Full-rank least squares | `Qr` |
| Rank estimation | `ColPivQr` |
| Minimum-norm solution | `Svd` |
| Singular values alone | `SingularValues` |
| Symmetric or Hermitian eigenproblem | `HermitianEigen` |
| General eigenproblem or matrix pencil | `Schur` or `GeneralizedSchur` |

## Reusing storage

When only the right-hand side changes, keep the factor from `Lu::new`
and call `solve_vec` for each vector or `solve` for a block of columns.
When coefficients change, reuse typed factor storage (`LuWorkspace`) with a
shared `SolveWorkspace` (which carries both the `Executor` and growable or
prepared scratch). Use `factor_with(a.view(), LuOptions::default().equilibrate(false), &mut ctx)`
for already scaled inputs, or pair a workspace via `ws.into_solver(Executor::Seq)`
for single-object factor-and-solve loops.

```rust
use gemmstone::{ConjTrans, LuWorkspace, SolveError, SolveWorkspace, VectorViewMut, mat};

fn main() -> Result<(), SolveError> {
    let mut a = mat![[4.0_f64, 1.0], [2.0, 3.0]];
    let mut workspace = LuWorkspace::new();
    let mut ctx = SolveWorkspace::seq();

    for diagonal in [4.0, 6.0] {
        a[(0, 0)] = diagonal;
        let lu = workspace.factor(a.view(), &mut ctx)?;
        let mut x = [diagonal + 1.0, 5.0];

        ctx.solve_vec_in_place(lu, VectorViewMut::from_slice(&mut x), ConjTrans::NoTrans)?;
        assert!((x[0] - 1.0).abs() < 1e-14);
    }
    Ok(())
}
```

The factor borrows its workspace while releasing `ctx` immediately for solving.
You can reuse the workspace after a failed update. `SolveWorkspace::growable`
grows as needed. For a fixed limit, combine factor and solve requirements with
`StackReq::or` and construct `SolveWorkspace::prepared` (or pass `(exec, MemStack::new(&mut buf))`).
Checked solves return `SolveError::InsufficientScratch` if the stack is too small.

## Accuracy

`MixedLu` uses single-precision factors and double-precision refinement.
It checks the componentwise backward error against `backward_tol`, which
defaults to `64 * n * f64::EPSILON`. The one-shot solve can retry in double
precision. An unmet target returns `SolveError::Inaccurate`.

Diagonal SVD inputs and upper triangular QZ pencils retain their individual
scales. General inputs can return `SolveError::OutOfRange` when normalization
would lose a nonzero component.
