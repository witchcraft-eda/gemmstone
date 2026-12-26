# gemmstone-hip

AMD HIP/ROCm GPU dense and sparse linear algebra solvers built directly atop Layer-0 `cauldrun-hip` with zero build-time `hipcc` or ROCm C++ SDK dependencies:

- `HipBatchedDenseLu` & `HipBatchedDenseWorkspace`: 100% coalesced `wave32` SoA batched dense real (`f64`) and complex (`Complex64`) partial-pivoted LU (`Fp32`, `DoubleSingle`, `Fp64` / `Auto`) with `HipArena` pooling, 3-stream triple-buffered `HipFlight` pipelining overlapped with Zen 5 `FP64` iterative-refinement polish, and `HipGraphExec`-cached VRAM-resident execution.
- `HipBatchedTapedLu` & `HipBatchedTapedWorkspace`: lockstep SoA real (`f64`) and complex (`Complex64`) `BatchRefactorTape` sparse LU refactorization and triangular solve (`Fp32`, `DoubleSingle`, `Fp64` / `Auto`) with 3-stream triple-buffered Zen 5 `FP64` polish and VRAM-resident `factor_and_solve_device_resident` / `factor_device_resident` / `solve_device_resident` (`HipGraphExec` replay).
- `HipCoreKernels`, `HipCsrMatrix`, `HipAmgPreconditioner`, and `HipSpdSolver`: CSR-Adaptive `wave32` SpMV (`CSR-Stream` LDS + `CSR-Vector` `__shfl_down` reduction), deterministic zero-atomic restriction, `HipGraphExec`-captured multi-level symmetric Chebyshev AMG V-cycles, and hybrid GPU-AMG / CPU-`FP64` `MixedPcg`.
- `HipWmmaGemm` & `HipWmmaGmresIr`: RDNA 4 (`gfx12`) `FP16`/`BF16` LDS-double-buffered `128x128x32` hardware WMMA GEMM (`f32` and native packed `u16` buffers) and single-flight GPU-resident blocked LU + 3-precision `FP64` GMRES-IR certifying `O(n * eps_64)` componentwise backward error.
- Transparent CPU fallback on non-GPU hosts, macOS, Miri, `docs.rs`, and when `CAULDRUN_DISABLE_HIP=1` is set.
