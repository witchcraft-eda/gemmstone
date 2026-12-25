# gemmstone

Pure-Rust dense, sparse, and matrix-free numerical linear algebra with zero-allocation
reusable workspaces, real and complex (`f32`, `f64`, `Complex32`, `Complex64`) support,
cooperative cancellation, and hardware-accelerated kernels on Apple Silicon (SME2, NEON,
Metal) and Linux ARM64/x86_64.

```toml
[dependencies]
gemmstone = "0.2"
```

Default features enable `dense` and `sparse`. Use `full` to enable every
module (including `fixed` and `metal`). Parallel worker pools, `WorkScheduler`,
`Sme2Governor`, and `HardwareArbiter` live in the standalone [`cauldrun`](https://github.com/witchcraft-eda/cauldrun) runtime.

| Feature     | What it provides |
|:----------- |:---------------- |
| `fixed`     | Stack-allocated small real & complex (`f32`/`f64`/`Complex32`/`Complex64`) matrices, LU, Cholesky, QR, symmetric eigen, and SVD |
| `matrix`    | Owned `Mat<T>` / `Col<T>`, block assembly (`hstack`/`vstack`/`from_blocks`/`kron`), norms, and structured views |
| `kernels`   | Blocked GEMM, SYRK/HERK, SYR2K/HER2K, TRSM, and POTRF with SME2, ARM64 NEON (`f32`/`f64`/`Complex32`/`Complex64`), and AVX2+FMA microkernels |
| `dense`     | LU, Cholesky, Bunch–Kaufman LDLᵀ, QR, column-pivoted QR, SVD, Hermitian eigen, Schur + reordering + eigenvectors (`TREVC`/`TRSEN`), QZ + eigenvectors (`TGEVC`), Bartels–Stewart Sylvester/Lyapunov, and mixed-precision iterative refinement |
| `iterative` | Matrix-free `LinOp` / `Preconditioner` combinators, CG, FCG, MINRES, BiCGSTAB, GMRES, FGMRES, rectangular `LSQR` / `LSMR`, Thick-Restart Lanczos, and Krylov–Schur implicitly restarted Arnoldi |
| `sparse`    | CSC/CSR/COO assembly, pattern-locked `StampSlot` updates, Dirichlet elimination, Matrix Market (`.mtx`) I/O, `sptrsv`, KLU-style `SparseLu` (BTF + MC64 + AMD/COLAMD/RCM/NestedDissection), `SparseCholesky` (parallel elimination-tree), `SparseLdlt` (automatic 2×2 Bunch–Kaufman pivots), generic reusable `SparseQr<T>`, `BatchRefactorTape`, `BandLu`, `KronWorkspace`, `SpdSolver`, `IC(0)`, `ILU(0)`/`ILUT`, and AMG |
| `metal`     | Apple Silicon Unified-Memory Metal GPU linear-algebra kernels (`Fp32` and ~48-bit `DoubleSingle` `ds_float2`), `MetalBatchedDenseLu`, `BatchedTapedLu`, and `MetalSpdSolver` built on `cauldrun-metal` (with transparent CPU fallback) |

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

## Verification and Numerical Guarantees

- **Safe-Rust core**: `gemmstone`, `gemmstone-core`, `gemmstone-fixed`, `gemmstone-matrix`,
  `gemmstone-dense`, `gemmstone-krylov`, and `gemmstone-sparse` enforce `#![forbid(unsafe_code)]`.
- **Backward error & conditioning**: direct factorizations target $\mathcal{O}(n \varepsilon)$
  backward error, expose `estimate_rcond_1` (Higham Algorithm 4.1), reject non-finite inputs
  and silent underflow (`SolveError::OutOfRange`), and avoid silently mutating previous valid
  factors on failed refactors.
- **Continuous verification**: CI runs unit/integration suites across Linux and macOS, Miri on
  `core`/`fixed`/`matrix`/`krylov`, zero-allocation assertions on hot paths, Apple Silicon
  Metal validation under `MTL_DEBUG_LAYER=1` and `CAULDRUN_DISABLE_METAL=1`, and scheduled
  upstream [Netlib BLAS-3, LAPACK 3.12.1, and SuiteSparse](tools/gemmstone-oss-suites/README.md)
  verification.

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

For a local checkout, place [Broomstick](https://github.com/witchcraft-eda/broomstick) and
[Cauldrun](https://github.com/witchcraft-eda/cauldrun) beside `gemmstone` and run:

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
