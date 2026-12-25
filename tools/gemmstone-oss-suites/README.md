# Open-Source Linear Algebra Test Suite Harness

Reproducible harness for testing `gemmstone` against upstream open-source numerical linear algebra suites:

1. **Netlib Reference BLAS Level-3 (`xblat3{s,d,c,z}`)** — tests `{s,d,c,z}gemm`, `{s,d,c,z}trsm`, `{s,d,c,z}syrk`, and `{c,z}herk` on both standard Netlib inputs and extended large-`N` inputs (`N <= 65`) across SME2, NEON, scalar, and multi-threaded `ThreadPool` backends.
2. **Netlib Reference LAPACK 3.12.1 (`TESTING/LIN` & `TESTING/EIG`)** — links upstream Fortran test executables against our Rust Fortran-ABI interposition shim (`gemmstone-fortran-shim`) and runs:
   - `LIN`: `GE` (`Lu`/`rcond`), `PO` (`Cholesky`/`rcond`), `QR`, and `Q3` (`ColPivQr`) across `S`, `D`, `C`, `Z` (`N = 0..70`).
   - `EIG`: `SVD` (`Svd`), `SEP` (`HermitianEigen`), `ES` (`Schur`), and `GS` (`Qz`) across `S`, `D`, `C`, `Z`.
   - `mixed` (diagnostic): `DSGESV` / `ZCGESV` against `MixedLu`.
3. **SuiteSparse Bundled Matrices** (`KLU/Matrix`, `CXSparse/Matrix`, `SPQR/Matrix`, `LDL/Matrix`) — exercises `SparseLu` (`AMD+BTF`, `MC64+AMD`, `COLAMD+BTF`, `refactor`), `SparseCholesky`, `SparseLdlt`, `CG`, `MixedPcg` (`IC0`/`AMG`/`Jacobi`), `MINRES`, `GMRES`, `BiCgStab`, and `FGMRES` + `ILU0`/`ILUT` across 63 real & complex square matrices (including `bcsstk16` `4884x4884` SPD and `mhd1280b` `1280x1280` complex Hermitian).

> **Note:** In-repo regression tests and the Higham Test Matrix Toolbox (`ACM TOMS 745` / MATLAB `gallery`) live directly in `crates/gemmstone-dense/tests/open_source_regressions.rs` and run automatically with `cargo test -p gemmstone-dense`.

## Prerequisites

- Rust toolchain (`cargo`)
- A Fortran compiler (`flang` or `gfortran`, e.g. `brew install flang` or `brew install gcc`) for the Netlib BLAS-3 and LAPACK suites (not required for `sparse`)
- Network access on the first run to clone `Reference-LAPACK v3.12.1` and `SuiteSparse` into `.cache/` (subsequent runs work with `--offline`)

## Usage

```bash
# Run all external suites (Netlib BLAS-3, Netlib LAPACK LIN+EIG, SuiteSparse)
./tools/gemmstone-oss-suites/run.sh

# Run individual suites
./tools/gemmstone-oss-suites/run.sh blas3
./tools/gemmstone-oss-suites/run.sh lapack
./tools/gemmstone-oss-suites/run.sh sparse
./tools/gemmstone-oss-suites/run.sh mixed   # informational DSGESV/ZCGESV diagnostic

# Faster BLAS-3 pass (auto:1 + auto:4) or reuse an existing offline cache
./tools/gemmstone-oss-suites/run.sh all --quick --offline
./tools/gemmstone-oss-suites/run.sh all --cache-dir /path/to/cache --offline
```

## Intentional LAPACK Contract Differences

- **Complex Cholesky diagonal Hermiticity (`HermitianDiagPolicy::ProjectReal`)**: `Cholesky::factor_in_place` strictly rejects complex matrices with nonzero imaginary diagonal entries by default, whereas LAPACK `CPOTRF`/`ZPOTRF` ignore `Im(A[i,i])` and `cchkpo`/`zchkpo` intentionally inject nonzero imaginary diagonals via `claipd`/`zlaipd`. `gemmstone-fortran-shim` explicitly passes `CholeskyOptions::default().hermitian_diag_policy(HermitianDiagPolicy::ProjectReal)` to match LAPACK's contract.
- **Mixed-precision `DSGESV`/`ZCGESV`**: `MixedLu` performs FP64 Ruiz equilibration before FP32 demotion, so it solves `1e40`-scaled matrices accurately in FP32+IR without overflowing (tripping LAPACK's test assertion that assumes FP32 must overflow and fall back to FP64).
- **Out-of-scope Fortran shapes & Schur reordering**: `xgetrf` (`M != N`) and `xgeqrf` (`M < N`) fall back to Reference `xgetf2`/`xgeqr2` with separate fallback counters; `xgees`/`xgges` use our `Schur`/`Qz` for all decompositions and delegate only `SORT='S'` eigenvalue reordering to Reference `xtrsen`/`xtgsen`.
