# `gemmstone-tensor`

Pure-Rust `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` dense tensor decompositions built on `gemmstone-dense` across all four `KernelScalar` types (`f32`, `f64`, `Complex32`, `Complex64`):

- Dense `d`-way `Tensor<T>` with Kolda–Bader mode-`n` unfolding/folding, `n`-mode products, Hermitian inner products, Khatri–Rao products, and MTTKRP
- Tucker decompositions: classic `hosvd`, Sequentially Truncated `st_hosvd`, and Higher-Order Orthogonal Iteration (`hooi`)
- Canonical Polyadic Alternating Least Squares (`cp_als`) with HOSVD initialization and safeguarded swamp acceleration
- Oseledets Tensor-Train (`tt_svd`), `O(d r^2)` entry evaluation, `O(d n r^3)` Hermitian inner product and QR Frobenius norm, exact addition, and `TT-rounding`

## Example

```rust
use gemmstone_tensor::{Tensor, TtOptions, TuckerOptions, st_hosvd, tt_svd};

let tensor = Tensor::from_fn(&[4, 4, 4, 4], |idx| {
    1.0_f64 / (1.0 + (idx[0] + idx[1] + idx[2] + idx[3]) as f64 / 4.0)
});

let tucker = st_hosvd(&tensor, TuckerOptions::default().with_tolerance(1e-8))?;
assert!(tensor.relative_error(&tucker.reconstruct()?)? <= 1e-8);

let tt = tt_svd(&tensor, TtOptions::default().with_tolerance(1e-8))?;
assert!((tt.eval(&[1, 2, 0, 3])? - tensor[&[1, 2, 0, 3][..]]).abs() < 1e-7);
# Ok::<(), gemmstone_core::SolveError>(())
```
