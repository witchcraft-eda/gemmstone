# gemmstone-hip

AMD HIP/ROCm GPU dense and sparse linear algebra solvers built directly atop Layer-0 `cauldrun-hip` with zero build-time `hipcc` or ROCm C++ SDK dependencies:

- `HipBatchedDenseLu`: batched dense real (`f64`) and complex (`Complex64`) partial-pivoted LU (`Fp32`, `DoubleSingle`, `Fp64` / `Auto`) overlapped with Zen 5 `FP64` iterative-refinement polish via double-buffered `HipFlight` pinned-host pipelining.
- `HipBatchedTapedLu`: lockstep SoA real (`f64`) and complex (`Complex64`) `BatchRefactorTape` sparse LU refactorization and triangular solve (`Fp32`, `DoubleSingle`, `Fp64` / `Auto`) with overlapped Zen 5 `FP64` polish.
- `HipCoreKernels`, `HipCsrMatrix`, `HipAmgPreconditioner`, and `HipSpdSolver`: single-flight GPU CSR SpMV, residual, Chebyshev smoothers, zero-atomic aggregation AMG V-cycles, and hybrid GPU-AMG / CPU-`FP64` `MixedPcg`.
- `HipWmmaGmresIr`: RDNA 4 (`gfx12`) `FP16`/`BF16` hardware WMMA (`16x16x16`) blocked LU + 3-precision `FP64` GMRES-IR certifying `O(n * eps_64)` componentwise backward error.
- Transparent CPU fallback on non-GPU hosts, macOS, Miri, `docs.rs`, and when `CAULDRUN_DISABLE_HIP=1` is set.
