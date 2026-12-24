# gemmstone-matrix

Owned matrices and columns with borrowed, strided views. Write `mat!` literals
as rows. The matrix stores the entries in column-major order.

```rust
use gemmstone_matrix::{col, mat};

let a = mat![[2.0_f64, 1.0], [1.0, 3.0]];
assert_eq!(&a * &col![1., 2.], col![4., 7.]);
```

Use `try_add`, `try_sub`, and `try_mul` to handle shape and allocation errors.
For repeated products, size a fixed buffer with `mul_scratch_req` and reuse
it with `try_mul_into`. Enable `kernels` for accelerated products and triangular
solves.
