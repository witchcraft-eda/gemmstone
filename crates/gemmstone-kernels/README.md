# gemmstone-kernels

Apply vector updates, matrix products and triangular solves to borrowed views.
The kernels select available CPU instructions at runtime and have a portable
Rust fallback.

```rust
use gemmstone_core::{ShapeError, VectorView, VectorViewMut};
use gemmstone_kernels::axpy;

fn main() -> Result<(), ShapeError> {
    let x = VectorView::from_slice(&[1.0_f64, 2.0]);
    let mut y = [3.0, 4.0];

    axpy(2.0, x, VectorViewMut::from_slice(&mut y))?;
    assert_eq!(y, [5.0, 8.0]);
    Ok(())
}
```

Size the scratch buffer for `gemm` with `gemm_scratch_req` using the same
dimensions and executor. Products use standard BLAS arithmetic in the
output precision. Intermediate results can overflow or underflow.
