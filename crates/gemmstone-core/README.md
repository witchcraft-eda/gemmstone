# gemmstone-core

Borrow matrices and vectors from slices, implement matrix-free operators
with `LinOp`, and share execution and scratch storage across solvers.

```rust
use gemmstone_core::{Accuracy, MatrixView, ShapeError, reduction};

fn main() -> Result<(), ShapeError> {
    let a = MatrixView::from_row_major(&[3.0_f64, 4.0, 0.0, 2.0], 2, 2)?;
    let first = a.row(0)?;

    assert_eq!(reduction::norm2(first, Accuracy::Extended), 5.0);
    Ok(())
}
```

Use `Executor::Seq` for one lane. Pass a growable `MemBuffer` for convenience
or a fixed `MemStack` when you need a scratch limit.
