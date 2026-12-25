# gemmstone-metal

Apple Silicon Metal GPU linear-algebra kernels (`MetalCoreKernels`),
batched dense LU (`MetalBatchedDenseLu`), batched taped sparse LU
(`BatchedTapedLu`), and algebraic multigrid (`MetalAmgPreconditioner`,
`MetalSpdSolver`), built on `cauldrun-metal`.

```rust
use gemmstone_metal::MetalBatchedDenseLu;

let solver = MetalBatchedDenseLu::new();
let _using_gpu = solver.is_using_metal();
```

GPU dispatch falls back cleanly to CPU when Metal is unavailable or disabled
with `CAULDRUN_DISABLE_METAL=1`. Enable `sparse` to use `MetalCsrMatrix`,
`BatchedTapedLu`, and `MetalAmgPreconditioner`.
