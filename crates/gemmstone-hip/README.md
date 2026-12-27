# gemmstone-hip

AMD HIP/ROCm GPU dense and sparse linear algebra solvers built directly atop Layer-0 `cauldrun-hip` with zero build-time `hipcc` or ROCm C++ SDK dependencies:

- `HipBatchedDenseLu` & `HipBatchedDenseWorkspace`: 100% coalesced `wave32` SoA batched dense real (`f64`) and complex (`Complex64`) partial-pivoted LU (`Fp32`, `DoubleSingle`, `Fp64` / `Auto`) with `HipArena` pooling, 3-stream triple-buffered `HipFlight` pipelining overlapped with Zen 5 `FP64` iterative-refinement polish, and `HipGraphExec`-cached VRAM-resident execution.
- `HipBatchedTapedLu` & `HipBatchedTapedWorkspace`: lockstep SoA real (`f64`) and complex (`Complex64`) `BatchRefactorTape` sparse LU refactorization and triangular solve (`Fp32`, `DoubleSingle`, `Fp64` / `Auto`) with 3-stream triple-buffered Zen 5 `FP64` polish and VRAM-resident `factor_and_solve_device_resident` / `factor_device_resident` / `solve_device_resident` (`HipGraphExec` replay).
- `HipBatchedSparseLu`: high-level VRAM-resident KLU-class batched sparse LU (`Ordering::Amd`, `Ordering::MultilevelNd`, `Ordering::Colamd`, `Ordering::Rcm`, `Ordering::NestedDissection`, `Ordering::Markowitz`, `Ordering::Natural` + `BTF`) supporting CSC/CSR patterns, `1,000+` simultaneous real/complex circuits (`Fp32`, `DoubleSingle`, `Fp64`, `Complex32`, `DoubleSingleComplex`, `Complex64`, `Auto`), Tier-1 `64 KiB` XOR-swizzled full-LDS `wave32` kernels (`0` bank conflicts, `0` scratch spills), Tier-2 2×-ILP `VOPD` `ds_float2` (`-mllvm -amdgpu-enable-vopd=true`, `41` VGPRs ≤ 48, `0` spills), `HipArena` zero-reallocation pooling, 3-stream `HipFlight` pipelining with overlapped host `FP64`/`Complex64` polish, `HipGraphExec` caching, zero warm-loop heap allocations, singular-lane isolation, and two-stage `factor_vram_*` / `solve_vram_*` reuse.
- `HipCoreKernels`, `HipCsrMatrix`, `HipAmgPreconditioner`, and `HipSpdSolver`: CSR-Adaptive `wave32` SpMV (`CSR-Stream` LDS + `CSR-Vector` zero-LDS RDNA 4 DPP `v_add_f32_dpp` + `v_permlanex16_b32` reductions with `0` `ds_bpermute` instructions), deterministic zero-atomic restriction, `HipGraphExec`-captured multi-level symmetric Chebyshev AMG V-cycles, and hybrid GPU-AMG / CPU-`FP64` `MixedPcg`.
- `HipWmmaGemm` & `HipWmmaGmresIr`: RDNA 4 (`gfx12`) 8-wide MALL-swizzled, XOR-swizzled `32 KiB` LDS-double-buffered `128×128×32` `FP16`/`BF16` (`83–114` TF/s) and `128×128×64` 4-wave `4×4` native OCP `FP8` (`E4M3FN`, `116–181` TF/s, zero-SDK bitwise codec + `v_cvt_pk_fp8_f32`, `0` VGPR spills) hardware WMMA GEMM (`f32`, packed `u16`, and packed `u8` buffers) and single-flight GPU-resident blocked LU + 4-precision `FP8 -> FP16 -> FP32 -> FP64` GMRES-IR certifying `O(n * eps_64)` componentwise backward error (`< 1e-12`).
- Transparent CPU fallback on non-GPU hosts, macOS, Miri, `docs.rs`, and when `CAULDRUN_DISABLE_HIP=1` is set.

## RX 9070 XT (`gfx1201`, ROCm 7.2) Before → After Scorecard

| Kernel / Workload | Before | After | Notes |
|:------------------|:-------|:------|:------|
| `HipWmmaGemm` `FP16` (`packed16`, `1024³` / `2048³` / `4096³`) | `20.52` / `67.95` / — TF/s | **`52.67` / `88.83` / `111.95` TF/s** | 8-wide MALL swizzle, `__byte_perm` B-transpose, `0` spills |
| `HipWmmaGemm` `BF16` (`packed16`, `1024³` / `2048³` / `4096³`) | `18.68` / `66.31` / — TF/s | **`50.31` / `83.25` / `114.40` TF/s** | Fast interior K-loop, `__launch_bounds__(256, 2)`, `0` spills |
| `HipWmmaGemm` OCP `FP8 E4M3FN` (`packed8`, `2048³` / `4096³`) | — *(new)* | **`116.31` / `181.49` TF/s** | `v_wmma_f32_16x16x16_fp8_fp8`, 4-wave `4×4`, `0` spills |
| `HipWmmaGemm` OCP `FP8 E4M3FN` (`f32_in`, `2048³` / `4096³`) | — *(new)* | **`64.15` / `72.72` TF/s** | 8-wave `2×4`, `v_cvt_pk_fp8_f32`, `0` spills |
| `HipWmmaGmresIr` `N=512` (`FP16` / `BF16` / `FP8`) | `18.22` / `13.18` / — ms | **`10.60` / `10.99` / `14.60` ms** | `1.74×` / `1.67×` / `1.26×` vs Zen 5 FP64 LU, `berr ≤ 1.8e-12` |
| `HipWmmaGmresIr` `N=1024` (`FP16` / `BF16` / `FP8`) | `42.61` / `61.03` / — ms | **`36.68` / `38.59` / `58.07` ms** | `2.22×` / `2.11×` / `1.40×` vs Zen 5 FP64 LU, `berr ≤ 4.3e-12` |
| CSR-Adaptive SpMV (Skewed Circuit, `N=32768`) | `294.7 µs` (`15.9 GB/s`) | **`121.3 µs` (`38.6 GB/s`)** | `2.43×` speedup, `ds_bpermute: 30 → 0`, `0` spills |
| AMG V-cycle `256×256` (1-lvl / 4-lvl `HipGraph`) | `472.2` / `649.5 µs` | **`378.0` / `546.4 µs`** | Zero-LDS DPP + `v_permlanex16_b32` reductions |
| `HipBatchedSparseLu` `DoubleSingle` (`6×6` / `8×8` Tier-2, `B=1024/2048`) | `3.57` / `8.35 ms` | **`3.24` / `8.19 ms`** | 2×-ILP `VOPD` (`41` VGPRs, `0` spills, `VOPD: 459 → 531`) |
