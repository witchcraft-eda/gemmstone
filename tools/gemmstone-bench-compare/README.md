# `gemmstone-bench-compare`

Reproducible cross-architecture benchmark runner for `gemmstone`, designed to capture comparable Markdown tables and machine-readable JSON baselines across Apple Silicon (`SME2` / `NEON` / `Metal` / `Accelerate.framework`) and Linux `x86_64` (`AVX2+FMA` / `AVX-512F` / `OpenBLAS`).

Every benchmark performs explicit warmup iterations, records median timings (`ms` and `GFLOP/s` or speedup ratios), and verifies numerical accuracy (Freivalds `O(n²)` check for GEMM, componentwise backward error `< 1e-12` for linear/sparse direct solves, relative Frobenius reconstruction error for `Svd`/`Qz`/`expm`, and relative residuals for Krylov and Metal batched solvers) so no computation is optimized away.

## Benchmark Suites

| `--suite` | Coverage |
| --- | --- |
| `gemm` | `f32`, `f64`, `Complex32`, `Complex64` across `N ∈ {128, 256, 512}` (`{128, 256}` in `--quick`): `Auto` (1T & multi-T), `ForceVector` (NEON / AVX2+FMA / AVX-512F), `ForceScalar` (`N = 128`), and optional platform BLAS (`Accelerate` / `OpenBLAS`) |
| `dense` | `Lu`, `Cholesky`, `Qr`, `Lq`, `Svd` (thin), `Qz`, and `expm` (`f64`) on `N ∈ {128, 256}` (`{64, 128}` in `--quick`) |
| `sparse` | `SparseLu` (`analyze`, `factor`, zero-alloc `refactor`, `solve`) on 2D `40×40` & `60×60` circuit/PDE stencils; `SparseCholesky` **supernodal vs forced-simplicial** speedup on 3D `12×12×12` (`1728`) & `16×16×16` (`4096`) SPD Laplacians plus optional SuiteSparse `bcsstk16` (`4884×4884`); blocked Householder `SparseQr` on an overdetermined `1600×400` 2D mesh |
| `krylov` | `BlockGmres` (`nrhs = 8`) vs `8×` single-RHS `Gmres` (`Ilu0Preconditioner`) on a non-symmetric 2D convection-diffusion mesh |
| `metal` | `MetalBatchedDenseLu` (`f64` `Fp32` & `DoubleSingle`; `Complex64` `Complex32` & `DoubleSingleComplex`; `batch = 64, N = 32, nrhs = 4`) and `BatchedTapedLu` (`batch = 64, N = 32`, single- & multi-RHS real & complex), reporting `Metal GPU` vs `CPU fallback` |
| `all` | Runs all five suites in order (default) |

## CLI Options

```text
--suite all|gemm|dense|sparse|krylov|metal   Select suite (default: all)
--quick                                      Smaller dimensions & fewer reps for fast smoke runs
--threads <N>                                Worker thread count (default: fast CPUs capped at 8, fallback 4)
--json <PATH>                                Write machine-readable JSON report to PATH
--suitesparse-dir <PATH>                     Optional SuiteSparse cache dir (or direct bcsstk16 file)
                                             to add bcsstk16 (4884x4884) to SparseCholesky
-h, --help                                   Print CLI usage
```

## Running on Apple Silicon (macOS: `SME2` / `NEON` / `Metal` / `Accelerate`)

```bash
# 1. Pure gemmstone baseline (SME2 + NEON + Metal GPU, offline-ready, zero external deps)
cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml -- \
  --suite all --threads 4 --json bench-apple-silicon.json

# 2. Include Apple Accelerate.framework CBLAS comparison (cblas_{s,d,c,z}gemm)
#    Optionally pin Accelerate threads via VECLIB_MAXIMUM_THREADS=1 or =4 for apples-to-apples comparisons.
VECLIB_MAXIMUM_THREADS=4 cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml \
  --features accelerate -- \
  --suite all --threads 4 --json bench-apple-accelerate.json

# 3. Include SuiteSparse bcsstk16 (4884x4884) supernodal vs simplicial SparseCholesky
cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml -- \
  --suite sparse --threads 4 \
  --suitesparse-dir tools/gemmstone-oss-suites/.cache/SuiteSparse

# 4. Measure Metal CPU fallback explicitly on macOS
CAULDRUN_DISABLE_METAL=1 cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml -- \
  --suite metal --quick
```

## Running on Linux `x86_64` (`AVX2+FMA` / `AVX-512F` / `OpenBLAS`)

`gemmstone-kernels` automatically detects `AVX-512F` and `AVX2+FMA` at runtime (no `-C target-cpu=native` required for kernel dispatch).

```bash
# 1. Pure gemmstone baseline (runtime-detected AVX-512F / AVX2+FMA, Metal suite reports CPU fallback)
cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml -- \
  --suite all --threads 8 --json bench-linux-x86_64.json

# 2. Include OpenBLAS CBLAS comparison (requires libopenblas-dev / openblas-devel installed)
#    Control OpenBLAS threading via OPENBLAS_NUM_THREADS=1 (for 1T comparison) or =8 (for multi-T).
OPENBLAS_NUM_THREADS=1 cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml \
  --features openblas -- \
  --suite gemm --threads 8 --json bench-linux-openblas-1t.json

OPENBLAS_NUM_THREADS=8 cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml \
  --features openblas -- \
  --suite gemm --threads 8 --json bench-linux-openblas-8t.json

# 3. Fast CI / smoke run across all suites
cargo run --release --manifest-path tools/gemmstone-bench-compare/Cargo.toml -- --quick
```

## Lint & Safety Notes

- `src/main.rs` is `#![forbid(unsafe_code)]`.
- Optional CBLAS FFI bindings (`cblas_{s,d,c,z}gemm`) live exclusively in `src/blas_ref.rs` (built as a separate `[lib]` crate `blas_ref`) with `#![deny(unsafe_op_in_unsafe_fn)]`, compile-time `Complex32`/`Complex64` ABI layout assertions, and explicit `// SAFETY:` comments.
- With default features (no `accelerate` or `openblas`), `src/blas_ref.rs` compiles a zero-dependency, zero-`unsafe` stub so `cargo clippy --manifest-path tools/gemmstone-bench-compare/Cargo.toml --all-targets -- -D warnings` works cleanly on every platform.
