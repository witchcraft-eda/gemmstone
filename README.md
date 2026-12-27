# gemmstone

Pure-Rust dense, sparse, low-rank, tensor, and matrix-free numerical linear algebra with
zero-allocation reusable workspaces, `no_std + alloc` / `wasm32` parity across the core
algorithmic stack, real and complex (`f32`, `f64`, `Complex32`, `Complex64`) support,
`~105`-bit `DoubleDouble` dense solvers, mathematically certified Rump interval enclosures,
cooperative cancellation, and hardware-accelerated kernels on Apple Silicon (SME2 `FMOPA`/`BFMOPA`,
NEON, Metal) and Linux/Windows (AVX2+FMA, AVX-512F/VL/BF16 `vdpbf16ps`, AMD HIP/ROCm RDNA 4 `WMMA`).

```toml
[dependencies]
gemmstone = "0.5"
```

Default features enable `std`, `dense`, and `sparse`. Use `full` to enable every
module (including `fixed`, `lowrank`, `tensor`, `verified`, `double-double`, `metal`, and `hip`),
or disable `default-features` with
`features = ["alloc", "dense", "lowrank", "tensor", "verified", "double-double", "iterative", "fixed"]`
for `no_std + alloc` and `wasm32-unknown-unknown` builds. Parallel worker pools, `WorkScheduler`,
`Sme2Governor`, and `HardwareArbiter` live in the standalone [`cauldrun`](https://github.com/witchcraft-eda/cauldrun) runtime.

| Feature         | What it provides |
|:--------------- |:---------------- |
| `fixed`         | Stack-allocated `no_std` small real & complex (`f32`/`f64`/`Complex32`/`Complex64`) matrices, LU, Cholesky, QR, symmetric eigen, and SVD |
| `matrix`        | Owned `Mat<T>` / `Col<T>`, block assembly (`hstack`/`vstack`/`from_blocks`/`kron`), norms, and structured views (`no_std + alloc`) |
| `kernels`       | Blocked GEMM, SYRK/HERK, SYR2K/HER2K, TRSM, POTRF, SIMD BLAS-1/2 (`panel`), and `FP16`/`BF16 -> FP32` widening GEMM with Apple Silicon SME2 (`FMOPA`/`BFMOPA`), ARM64 NEON, and x86_64 AVX2+FMA / AVX-512F/VL + dynamic L3-aware blocking + native Zen 5 `AVX-512 BF16` (`vdpbf16ps`) microkernels (`no_std + alloc` fallback) |
| `dense`         | Square & rectangular LU, Cholesky (`HermitianDiagPolicy`, $O(N^2)$ incremental append / Givens update / backward orthogonal-Givens downdate), Bunch–Kaufman LDLᵀ, complex-symmetric (`A = Aᵀ`) `ComplexSymmetricLdlt`, tall & wide QR, Compact-WY LQ, column-pivoted QR, SVD, Hermitian & generalized Hermitian eigen, Schur + reordering (`TRSEN`), QZ + reordering (`TGSEN`) & `deflating_subspace_sep`, `Eigen` / `GeneralizedEigen`, polynomial & nonlinear eigensolvers (`solve_pep`, Beyn `solve_nep_contour`, Ruhe `solve_nep_newton`), matrix functions (`expm`, `logm`, `sqrtm`, `signm`, `powm`), Sylvester/Lyapunov & Riccati (`solve_care`, `solve_dare`), `SingularityWitness`, $\kappa_1(A)$-driven `AdaptiveSolver` (`f64` → `DoubleDouble`), and 3-precision `FP32`/`FP16`/`BF16` `MixedLu` / `MixedCholesky` GMRES-IR (`no_std + alloc`) |
| `lowrank`       | Randomized SVD (`rsvd`) & range finder, shifted Nyström SPD approximation & preconditioner, Frangella–Tropp–Udell `NystromPcg` + matrix-free `KernelLinOp` (with adaptive rank doubling), partially-pivoted `ACA+`, cluster-tree $\mathcal{H}$-matrix (`HMatrix`) + approximate $\mathcal{H}$-LU (`HMatrixLu`), and nested `HssMatrix` (`no_std + alloc`) |
| `tensor`        | Dense $d$-way `Tensor<T>` with mode-$n$ unfolding/folding and $n$-mode products, Tucker / `HOSVD` / `ST-HOSVD` / `HOOI`, `CP-ALS`, and Oseledets Tensor-Train (`TT-SVD`, `eval`, `dot`, `add`, `round`) (`no_std + alloc`) |
| `verified`      | Mathematically certified Rump `verifylss` / Krawczyk dense & sparse linear-system enclosures (`verify_linear_system`, `verify_linear_system_interval`, `verify_sparse_linear_system`) and certified symmetric/general eigenvalue enclosures (`verify_eigenpair`, `verify_symmetric_eigen`, `verify_general_eigenvalues`) via `broomstick-interval` (`no_std + alloc` for dense) |
| `double-double` | Extended-precision `~105`-bit `DoubleDouble` dense solvers (`DdLu`, `DdCholesky`, `DdQr`, `DdSvd`, `DdSchur`) achieving `< 1e-30` residual on $\kappa \in [10^{12}, 10^{26}]$ matrices (`no_std + alloc`) |
| `iterative`     | Matrix-free `LinOp` / `Preconditioner` combinators, CG, FCG, MINRES, BiCGSTAB, GMRES, FGMRES, deflated `BlockCg` / `BlockGmres`, recycled `GcroDr`, Harmonic-Balance `BlockDiagonalPreconditioner` / `CirculantBlockPreconditioner`, rectangular `LSQR` / `LSMR`, Thick-Restart Lanczos (+ generalized $M$-orthogonal / shift-invert), and Krylov–Schur implicitly restarted Arnoldi (+ generalized / shift-invert) (`no_std + alloc`) |
| `sparse`        | CSC/CSR/COO assembly (`u32`, `usize`, `u64`, `i64`), pattern-locked `StampSlot` updates, Dirichlet elimination, Matrix Market (`.mtx`) I/O, parallel `SpMM` and DAG level-set `sptrsv_parallel`, pure-Rust multilevel hypergraph partitioning (`Hypergraph`, `partition_hypergraph_kway`) and `Ordering::MultilevelNd` nested dissection, multifrontal task-DAG `SparseLu` / `SparseCholesky` / `SparseLdlt` / `SparseQr` / `SparseComplexSymmetricLdlt` / `SparseKktSolver`, out-of-core NVMe-streamed `OocCholesky` & `OocLu` under `cauldrun_core::MemoryBudget`, Spectre APS-style `SchurBorderSolver`, incremental rank-$k$ `WoodburySolver`, `SingularityWitness`, `BatchRefactorTape`, `BandLu`, `KronWorkspace`, `SpdSolver`, `IC(0)`, `ILU(0)`/`ILUT`, symmetric & non-symmetric AMG (`NonsymAmgPreconditioner`), Hiptmair–Xu 3D `H(curl)` Maxwell `AmsPreconditioner`, Restricted Additive Schwarz (`RasPreconditioner`), saddle-point KKT preconditioners, Polizzi `FEAST` contour-integral & shift-invert sparse eigensolvers, and passivity-preserving MOR (`PRIMA`, `SPRIM`, `Loewner`) |
| `metal`         | Apple Silicon Unified-Memory Metal GPU linear-algebra kernels (`Fp32`, `Complex32`, ~48-bit `DoubleSingle` `ds_float2`, and `DoubleSingleComplex` `ds_complex2`), async `MetalFlight`-pipelined `MetalBatchedDenseLu`, `BatchedTapedLu`, VRAM-resident `MetalBatchedSparseLu`, and `MetalSpdSolver`, plus supernodal frontal GPU offload (`MetalFrontalOffload`, `N_front >= 512`) built on `cauldrun-metal` (with transparent CPU fallback) |
| `hip`           | AMD HIP/ROCm GPU batched dense/taped/sparse LU (`HipBatchedDenseLu`, `HipBatchedTapedLu`, VRAM-resident `64 KiB` XOR-swizzled LDS + 2×-ILP `VOPD` `ds_float2` `HipBatchedSparseLu`), zero-LDS RDNA 4 DPP/`v_permlanex16` CSR SpMV & AMG/SPD solvers, and RDNA 4 MALL-swizzled `FP16`/`BF16` (`88–114` TF/s) & native OCP `FP8` (`E4M3FN`, `116–181` TF/s) `WMMA` 4-precision GMRES-IR built on `cauldrun-hip` (with transparent CPU fallback) |

Add `serde` separately to enable serialization across supported types in enabled modules.

## Zen 5 (Ryzen 7 9800X3D) + RDNA 4 (RX 9070 XT `gfx1201`) Performance Scorecard

Measured live on AMD Ryzen 7 9800X3D (Zen 5, 8P/16T, `96 MiB` 3D V-Cache, `avx512f/dq/vl/bw/bf16`)
+ AMD Radeon RX 9070 XT (`gfx1201`, 64 CUs, `64 MiB` Infinity Cache MALL, `wave32`, ROCm 7.2 `hiprtc`)
with `0` VGPR/stack spills audited via `llvm-readelf` / `cargo asm` and `0` hot-path heap allocations:

| Kernel / Workload | Before | After | Gain / Notes |
|:------------------|:-------|:------|:-------------|
| RDNA 4 `HipWmmaGemm` `FP16` (`packed16`, `1024³` / `2048³` / `4096³`) | `20.52` / `67.95` / — TF/s | **`52.67` / `88.83` / `111.95` TF/s** | `2.57×` / `+31%`, 8-wide MALL swizzle, `0` spills |
| RDNA 4 `HipWmmaGemm` `BF16` (`packed16`, `1024³` / `2048³` / `4096³`) | `18.68` / `66.31` / — TF/s | **`50.31` / `83.25` / `114.40` TF/s** | `2.69×` / `+26%`, `__byte_perm` B-transpose, `0` spills |
| RDNA 4 `HipWmmaGemm` OCP `FP8 E4M3FN` (`packed8`, `2048³` / `4096³`) | — *(new)* | **`116.31` / `181.49` TF/s** | 4-wave `4×4` `128×128×64` WMMA, `0` spills |
| RDNA 4 `HipWmmaGmresIr` `N=1024` (`FP16` / `BF16` / `FP8→FP16→FP32→FP64`) | `42.61` / `61.03` / — ms | **`36.68` / `38.59` / `58.07` ms** | `2.22×` / `2.11×` / `1.40×` vs Zen 5 FP64 LU, `berr < 5e-12` |
| RDNA 4 CSR-Adaptive SpMV (Skewed Circuit, `N=32768`, hubs ≤ 2048 nnz) | `294.7 µs` (`15.9 GB/s`) | **`121.3 µs` (`38.6 GB/s`)** | `2.43×` (`7.92×` vs CPU), `ds_bpermute: 30 → 0` |
| RDNA 4 AMG V-cycle `256×256` (1-lvl / 4-lvl `HipGraph`) | `472.2` / `649.5 µs` | **`378.0` / `546.4 µs`** | Zero-LDS DPP + `v_permlanex16_b32` reductions |
| RDNA 4 `HipBatchedSparseLu` `DoubleSingle` (`6×6` / `8×8` Tier-2, `B=1024/2048`) | `3.57` / `8.35 ms` | **`3.24` / `8.19 ms`** | 2×-ILP `VOPD` (`41` VGPRs ≤ 48, `0` spills, `berr ≤ 1.4e-14`) |
| Zen 5 `gemm_bf16_to_f32` (`vdpbf16ps`, `2048³` 1T / 8T) | `0.88 GF/s` (1T scalar) | **`519.5 GF/s` (1T) / `3.35 TF/s` (8T)** | `590×` 1T / `6.45×` 8T scaling, `0` spills, `0` heap allocs |
| Zen 5 `gemm` `f64` (`1024³` / `2048³`, 1T row-major) | `93.70` / `88.35 GF/s` | **`131.85` / `116.38 GF/s`** | `+40.7%` / `+31.7%`, CPUID `96 MiB` L3 `NC` + 4K anti-alias |
| Zen 5 `gemm` `f32` (`1024³` / `2048³`, 1T row-major) | `227.92` / `193.48 GF/s` | **`269.04` / `267.95 GF/s`** | `+18.0%` / `+38.5%`, `avx512vl` `k`-masked tails |

## Choosing a Solver and Workspace

- **One-shot dense solves**: `Lu::new(a.view())?.solve_vec(b.view())` (or `Cholesky`, `Ldlt`, `Qr`, `Svd`).
- **Repeated dense or sparse solves with zero hot-loop heap allocations**: reuse a
  `DirectWorkspace` (`LuWorkspace`, `CholeskyWorkspace`, `SparseLuWorkspace`,
  `SparseCholeskyWorkspace`, `SparseLdltWorkspace`) directly with a `SolveWorkspace`, or bundle
  both into a single `LinearSolver::seq(ws)` / `ws.into_solver(exec)` handle.
- **SPD sparse systems with automatic direct/iterative selection**: `SpdSolver::prepare` chooses
  between `SparseCholesky`, CG+IC(0), and mixed-precision FP64/FP32 PCG (IC(0)/AMG) based on
  problem size and options.
- **Parameter sweeps / Monte Carlo batches**: compile a fixed sparsity pattern once into
  `BatchRefactorTape` (AVX-512F/NEON CPU SoA, Metal `BatchedTapedLu`, or AMD HIP `HipBatchedTapedLu`),
  use `MetalBatchedSparseLu` / `HipBatchedSparseLu` for high-level VRAM-resident `1,000+`-circuit
  KLU-class sweeps, or use `MetalBatchedDenseLu` / `HipBatchedDenseLu` for independent dense batches.
- **Matrix-free systems & eigenproblems**: wrap closures with `FnLinOp` / `FnPreconditioner`
  and compose with `ScaledOp`, `ShiftedOp`, `SumOp`, `ComposedOp`, `Block2x2Op`, then solve
  with `Gmres`/`Cg`/`Minres`/`Lsqr`/`Lsmr`, `thick_restart_lanczos`, or
  `implicitly_restarted_arnoldi`.

## Verification, Proofs, and Numerical Guarantees

- **Safe-Rust core**: `gemmstone`, `gemmstone-core`, `gemmstone-fixed`, `gemmstone-matrix`,
  `gemmstone-dense`, `gemmstone-lowrank`, `gemmstone-tensor`, `gemmstone-krylov`, and
  `gemmstone-sparse` enforce `#![forbid(unsafe_code)]`; `unsafe` is strictly quarantined in
  `gemmstone-kernels`, `gemmstone-metal`, and `gemmstone-hip` with `#![deny(unsafe_op_in_unsafe_fn)]`
  and documented `// SAFETY:` invariants.
- **Written mathematical proofs & safety notes**:
  - [docs/proofs/dense_backward_stability.md](docs/proofs/dense_backward_stability.md) — dense backward stability, Ruiz equilibration, `MixedLu`, `PivotedLdlt`, Compact-WY `Qr`/`Lq`/`ColPivQr`, `Svd`, `Schur`/`Qz` reordering, Padé `expm`, and `rcond_1`.
  - [docs/proofs/sparse_direct_invariants.md](docs/proofs/sparse_direct_invariants.md) — KLU BTF, MC64 scaling, Gilbert–Peierls reachability, supernodal Cholesky/LDLᵀ amalgamation, frontal `SparseQr`, and `BatchRefactorTape`.
  - [docs/proofs/krylov_and_spectral_bounds.md](docs/proofs/krylov_and_spectral_bounds.md) — Hermitian inner products, DGKS reorthogonalization, $M$-orthogonal generalized eigenproblems, block deflation, and stopping norms.
  - [docs/proofs/simd_and_gpu_safety.md](docs/proofs/simd_and_gpu_safety.md) — exhaustive `unsafe` invariant catalog across `gemmstone-kernels` and `gemmstone-metal` (`MetalPod` ABI, SME2 ZA hygiene, `ds_float2`/`ds_complex2` error bounds).
  - [docs/proofs/lowrank_mor_gcrodr_and_verified.md](docs/proofs/lowrank_mor_gcrodr_and_verified.md) — $\mathcal{H}$-matrix `ACA+`/`HSS`, matrix functions & CARE/DARE Riccati, dense-node Schur splitting, `PRIMA`/`SPRIM`/`Loewner` passivity, `GCRO-DR` recycling, `WoodburySolver`, `SingularityWitness`, 3-precision `FP16`/`BF16` GMRES-IR, `DoubleDouble`, tensor truncation, and Rump interval enclosures.
  - [docs/proofs/cholesky_updates_indefinite_and_csym.md](docs/proofs/cholesky_updates_indefinite_and_csym.md) — $O(N^2)$ incremental Cholesky append/rank-1 update/backward orthogonal-Givens downdate stability, sparse indefinite Bunch–Kaufman KKT `LDLᵀ` & saddle-point preconditioner clustering, and complex-symmetric ($A = A^T$) breakdown guards.
  - [docs/proofs/multilevel_ooc_feast_and_ams.md](docs/proofs/multilevel_ooc_feast_and_ams.md) — multilevel hypergraph partitioning & nested dissection (`GM15`), VRAM-resident batched sparse LU & $\kappa_1(A)$-driven `AdaptiveSolver` (`GM16`), out-of-core NVMe `MemoryBudget` factor paging (`GM17`), Polizzi `FEAST` / `PEP` / Beyn & Ruhe `NEP`, Hiptmair–Xu Maxwell `AMS` regular decomposition, and Frangella–Tropp–Udell `NystromPcg` spectral bounds (`GM18`).
- **Backward error & conditioning**: direct factorizations target $\mathcal{O}(n \varepsilon)$
  backward error, expose `estimate_rcond_1` (Higham Algorithm 4.1), reject non-finite inputs
  and silent underflow (`SolveError::OutOfRange`), and avoid silently mutating previous valid
  factors on failed refactors.
- **Continuous verification**: CI runs unit/integration suites across Linux and macOS, `wasm32`
  `no_std + alloc` checks, Miri on `core`/`fixed`/`matrix`/`kernels`/`krylov`, zero-allocation
  assertions across all workspaces, dense-vs-Krylov spectral oracles (`tests/spectral_oracles.rs`),
  Apple Silicon Metal validation under `MTL_DEBUG_LAYER=1` and `CAULDRUN_DISABLE_METAL=1`,
  upstream [Netlib BLAS-3, zero-fallback LAPACK 3.12.1 (`LIN` + `EIG`), and SuiteSparse](tools/gemmstone-oss-suites/README.md)
  conformance suites, and reproducible cross-arch benchmarks in
  [tools/gemmstone-bench-compare/README.md](tools/gemmstone-bench-compare/README.md).

## Examples

```sh
cargo run --example workspaces_and_linear_solver
cargo run --example matrix_free_krylov_and_eig
cargo run --example batched_taped_and_spd
cargo run --example sparse_klu_refactor
cargo run --example mixed_precision_pcg
cargo run --example svd_qz_and_sparse_cholesky
```

## Development

Run the full workspace test suite:

```sh
cargo test --workspace --all-features
```

See [tools/gemmstone-oss-suites/README.md](tools/gemmstone-oss-suites/README.md) to run the
external Netlib BLAS-3, Reference LAPACK 3.12.1, and SuiteSparse verification suites locally.

## License

`AGPL-3.0-or-later`. While the long-term licensing model is still being finalized, we are open
to less restrictive licensing terms for contributors and downstream users—please open a pull
request or issue to discuss.

### User Chip Designs, Scripts & Runtime Boundary Notice

- **User Data & Design Outputs:** Running `gemmstone` (directly or inside downstream solvers
  and services) on your circuits, meshes, matrices, or scientific datasets does **not**
  subject your designs, netlists, waveforms, or simulation outputs (`.sch`, `.cir`, `.va`,
  `.v`, `.raw`, `.csv`, `.gds`, `.cdl`, `.scs`, `.edareview`) to `AGPL-3.0-or-later`.
- **External Tools & Client Scripts:** Invoking tools backed by `gemmstone` over CLI, files,
  IPC, or via the `Apache-2.0` Python/Ruby client SDKs does **not** subject external user
  scripts to `AGPL-3.0-or-later`.
