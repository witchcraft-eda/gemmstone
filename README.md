# gemmstone

Pure-Rust dense, sparse, and matrix-free numerical linear algebra with zero-allocation
reusable workspaces, `no_std + alloc` / `wasm32` parity across the core algorithmic stack,
real and complex (`f32`, `f64`, `Complex32`, `Complex64`) support, cooperative cancellation,
and hardware-accelerated kernels on Apple Silicon (SME2, NEON, Metal) and Linux ARM64/x86_64
(AVX2+FMA, AVX-512F).

```toml
[dependencies]
gemmstone = "0.3"
```

Default features enable `std`, `dense`, and `sparse`. Use `full` to enable every
module (including `fixed` and `metal`), or disable `default-features` with
`features = ["alloc", "dense", "iterative", "fixed"]` for `no_std + alloc` and
`wasm32-unknown-unknown` builds. Parallel worker pools, `WorkScheduler`,
`Sme2Governor`, and `HardwareArbiter` live in the standalone [`cauldrun`](https://github.com/witchcraft-eda/cauldrun) runtime.

| Feature     | What it provides |
|:----------- |:---------------- |
| `fixed`     | Stack-allocated `no_std` small real & complex (`f32`/`f64`/`Complex32`/`Complex64`) matrices, LU, Cholesky, QR, symmetric eigen, and SVD |
| `matrix`    | Owned `Mat<T>` / `Col<T>`, block assembly (`hstack`/`vstack`/`from_blocks`/`kron`), norms, and structured views (`no_std + alloc`) |
| `kernels`   | Blocked GEMM, SYRK/HERK, SYR2K/HER2K, TRSM, POTRF, and SIMD BLAS-1/2 (`panel`) with SME2, ARM64 NEON, and x86_64 AVX2+FMA / AVX-512F microkernels (`no_std + alloc` fallback) |
| `dense`     | Square & rectangular LU, Cholesky (`HermitianDiagPolicy`), Bunch–Kaufman LDLᵀ, tall & wide QR, Compact-WY LQ, column-pivoted QR, SVD, Hermitian & generalized Hermitian eigen, Schur + reordering (`TRSEN`), QZ + reordering (`TGSEN`) & `deflating_subspace_sep`, `Eigen` / `GeneralizedEigen`, Padé `expm`, Sylvester/Lyapunov, and mixed-precision iterative refinement (`no_std + alloc`) |
| `iterative` | Matrix-free `LinOp` / `Preconditioner` combinators, CG, FCG, MINRES, BiCGSTAB, GMRES, FGMRES, deflated `BlockCg` / `BlockGmres`, rectangular `LSQR` / `LSMR`, Thick-Restart Lanczos (+ generalized $M$-orthogonal / shift-invert), and Krylov–Schur implicitly restarted Arnoldi (+ generalized / shift-invert) (`no_std + alloc`) |
| `sparse`    | CSC/CSR/COO assembly, pattern-locked `StampSlot` updates, Dirichlet elimination, Matrix Market (`.mtx`) I/O, parallel `SpMM` and DAG level-set `sptrsv_parallel`, KLU-style `SparseLu` (BTF + MC64 + AMD/COLAMD/RCM/NestedDissection), supernodal BLAS-3 `SparseCholesky` & `SparseLdlt` (automatic 2×2 Bunch–Kaufman fallback), blocked Compact-WY frontal `SparseQr<T>` (multi-RHS, `r_factor`, rank detection), `BatchRefactorTape`, `BandLu`, `KronWorkspace`, `SpdSolver`, `IC(0)`, `ILU(0)`/`ILUT`, and AMG |
| `metal`     | Apple Silicon Unified-Memory Metal GPU linear-algebra kernels (`Fp32`, `Complex32`, ~48-bit `DoubleSingle` `ds_float2`, and `DoubleSingleComplex` `ds_complex2`), `MetalBatchedDenseLu`, single/multi-RHS `BatchedTapedLu`, and `MetalSpdSolver` built on `cauldrun-metal` (with transparent CPU fallback) |

Add `serde` separately to enable serialization across supported types in enabled modules.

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
  `BatchRefactorTape` (CPU SoA or Metal `BatchedTapedLu`), or use `MetalBatchedDenseLu` for
  independent dense batches.
- **Matrix-free systems & eigenproblems**: wrap closures with `FnLinOp` / `FnPreconditioner`
  and compose with `ScaledOp`, `ShiftedOp`, `SumOp`, `ComposedOp`, `Block2x2Op`, then solve
  with `Gmres`/`Cg`/`Minres`/`Lsqr`/`Lsmr`, `thick_restart_lanczos`, or
  `implicitly_restarted_arnoldi`.

## Verification, Proofs, and Numerical Guarantees

- **Safe-Rust core**: `gemmstone`, `gemmstone-core`, `gemmstone-fixed`, `gemmstone-matrix`,
  `gemmstone-dense`, `gemmstone-krylov`, and `gemmstone-sparse` enforce `#![forbid(unsafe_code)]`;
  `unsafe` is strictly quarantined in `gemmstone-kernels` and `gemmstone-metal` with
  `#![deny(unsafe_op_in_unsafe_fn)]` and documented `// SAFETY:` invariants.
- **Written mathematical proofs & safety notes**:
  - [docs/proofs/dense_backward_stability.md](docs/proofs/dense_backward_stability.md) — dense backward stability, Ruiz equilibration, `MixedLu`, `PivotedLdlt`, Compact-WY `Qr`/`Lq`/`ColPivQr`, `Svd`, `Schur`/`Qz` reordering, Padé `expm`, and `rcond_1`.
  - [docs/proofs/sparse_direct_invariants.md](docs/proofs/sparse_direct_invariants.md) — KLU BTF, MC64 scaling, Gilbert–Peierls reachability, supernodal Cholesky/LDLᵀ amalgamation, frontal `SparseQr`, and `BatchRefactorTape`.
  - [docs/proofs/krylov_and_spectral_bounds.md](docs/proofs/krylov_and_spectral_bounds.md) — Hermitian inner products, DGKS reorthogonalization, $M$-orthogonal generalized eigenproblems, block deflation, and stopping norms.
  - [docs/proofs/simd_and_gpu_safety.md](docs/proofs/simd_and_gpu_safety.md) — exhaustive `unsafe` invariant catalog across `gemmstone-kernels` and `gemmstone-metal` (`MetalPod` ABI, SME2 ZA hygiene, `ds_float2`/`ds_complex2` error bounds).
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
