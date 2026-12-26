#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
CACHE_DIR="${GEMMSTONE_OSS_CACHE_DIR:-${LINALG_OSS_CACHE_DIR:-$SCRIPT_DIR/.cache}}"
FC="${FC:-}"
QUICK=0
OFFLINE=0
TARGETS=()

usage() {
  cat <<'EOF'
Usage: run.sh [all|blas3|lapack|sparse|mixed ...] [options]

Suites:
  all       Run blas3, lapack, and sparse (default)
  blas3     Netlib Reference BLAS Level-3 (S/D/C/Z, std + extended N<=65 across backends)
  lapack    Netlib Reference LAPACK 3.12.1 LIN (GE/PO/SR/TR/QR/LQ/QP) & EIG (SVD/SEP/SG/ES/GS/EV/GV) (S/D/C/Z, 0 fallbacks)
  sparse    SuiteSparse bundled matrix suite (KLU, CXSparse, SPQR, LDL)
  mixed     Informational Netlib DSGESV/ZCGESV diagnostic against MixedLu

Options:
  --quick            BLAS-3: test auto:1 and auto:4 instead of all 5 backend configs
  --offline          Do not fetch git repos or crates.io (use existing cache + Cargo.lock)
  --fc <compiler>    Fortran compiler (default: auto-detect flang or gfortran)
  --cache-dir <dir>  Cache directory for upstream repos & build outputs (default: .cache)
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    all|blas3|lapack|sparse|mixed) TARGETS+=("$1"); shift ;;
    --quick) QUICK=1; shift ;;
    --offline) OFFLINE=1; shift ;;
    --fc) FC="$2"; shift 2 ;;
    --fc=*) FC="${1#*=}"; shift ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --cache-dir=*) CACHE_DIR="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=(all)
fi

RUN_BLAS3=0
RUN_LAPACK=0
RUN_SPARSE=0
RUN_MIXED=0
for t in "${TARGETS[@]}"; do
  case "$t" in
    all) RUN_BLAS3=1; RUN_LAPACK=1; RUN_SPARSE=1 ;;
    blas3) RUN_BLAS3=1 ;;
    lapack) RUN_LAPACK=1 ;;
    sparse) RUN_SPARSE=1 ;;
    mixed) RUN_MIXED=1 ;;
  esac
done

mkdir -p "$CACHE_DIR"
CACHE_DIR="$(cd "$CACHE_DIR" && pwd)"
LAPACK_DIR="$CACHE_DIR/lapack"
SUITESPARSE_DIR="$CACHE_DIR/SuiteSparse"
OUT_DIR="$CACHE_DIR/out"
mkdir -p "$OUT_DIR"

NCPU="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

SYS_LDFLAGS=()
SYS_LDFLAGS_STR=""
if [[ "$(uname -s)" == "Darwin" ]]; then
  SYS_LDFLAGS=(-Wl,-framework,CoreGraphics -Wl,-framework,Foundation -lobjc)
  SYS_LDFLAGS_STR="-Wl,-framework,CoreGraphics -Wl,-framework,Foundation -lobjc"
fi

CARGO_FLAGS=(--release)
if [[ $OFFLINE -eq 1 ]]; then
  CARGO_FLAGS+=(--offline)
fi

ensure_lockfile() {
  local crate_dir="$1"
  if [[ $OFFLINE -eq 1 && ! -f "$crate_dir/Cargo.lock" && -f "$WORKSPACE_DIR/Cargo.lock" ]]; then
    cp "$WORKSPACE_DIR/Cargo.lock" "$crate_dir/Cargo.lock"
  fi
}

detect_fc() {
  if [[ -n "$FC" ]]; then
    return
  fi
  for cand in flang gfortran /opt/homebrew/bin/flang /opt/homebrew/bin/gfortran /usr/local/bin/gfortran; do
    if command -v "$cand" >/dev/null 2>&1; then
      FC="$cand"
      return
    fi
  done
  echo "ERROR: no Fortran compiler (flang or gfortran) found. Install flang or gfortran or pass --fc." >&2
  exit 1
}

ensure_lapack() {
  detect_fc
  if [[ ! -d "$LAPACK_DIR/TESTING" ]]; then
    if [[ $OFFLINE -eq 1 ]]; then
      echo "ERROR: Reference-LAPACK cache missing at $LAPACK_DIR (run without --offline once)." >&2
      exit 1
    fi
    echo "==> Cloning Netlib Reference-LAPACK v3.12.1 into $LAPACK_DIR"
    git clone --depth 1 --branch v3.12.1 https://github.com/Reference-LAPACK/lapack.git "$LAPACK_DIR"
  fi

  if [[ ! -f "$LAPACK_DIR/make.inc" ]]; then
    local cc_bin="${CC:-}"
    if [[ -z "$cc_bin" ]]; then
      for cand in clang gcc cc; do
        if command -v "$cand" >/dev/null 2>&1; then
          cc_bin="$cand"
          break
        fi
      done
    fi
    local fflags="-O2"
    if "$FC" --version 2>&1 | grep -qi "GNU Fortran"; then
      fflags="-O2 -frecursive -fallow-argument-mismatch"
    fi
    cat >"$LAPACK_DIR/make.inc" <<EOF
SHELL = /bin/sh
CC = ${cc_bin:-cc}
CFLAGS = -O2
FC = $FC
FFLAGS = $fflags
FFLAGS_DRV = \$(FFLAGS)
FFLAGS_NOOPT = -O0
LDFLAGS =
AR = ar
ARFLAGS = cr
RANLIB = ranlib
TIMER = INT_CPU_TIME
BLASLIB      = \$(TOPSRCDIR)/librefblas.a
CBLASLIB     = \$(TOPSRCDIR)/libcblas.a
LAPACKLIB    = \$(TOPSRCDIR)/liblapack.a
TMGLIB       = \$(TOPSRCDIR)/libtmglib.a
LAPACKELIB   = \$(TOPSRCDIR)/liblapacke.a
EOF
  fi

  if [[ ! -f "$LAPACK_DIR/librefblas.a" ]]; then
    echo "==> Building Reference BLAS (librefblas.a)"
    make -C "$LAPACK_DIR" -j"$NCPU" blaslib >/dev/null
  fi
  if [[ ! -f "$LAPACK_DIR/liblapack.a" ]]; then
    echo "==> Building Reference LAPACK (liblapack.a)"
    make -C "$LAPACK_DIR" -j"$NCPU" lapacklib >/dev/null
  fi
  if [[ $RUN_LAPACK -eq 1 || $RUN_MIXED -eq 1 ]]; then
    if [[ ! -f "$LAPACK_DIR/libtmglib.a" ]]; then
      echo "==> Building Reference LAPACK TMG (libtmglib.a)"
      make -C "$LAPACK_DIR" -j"$NCPU" tmglib >/dev/null
    fi
  fi
}

build_shim() {
  echo "==> Building gemmstone-fortran-shim (--release)"
  ensure_lockfile "$SCRIPT_DIR/gemmstone-fortran-shim"
  cargo build --manifest-path "$SCRIPT_DIR/gemmstone-fortran-shim/Cargo.toml" --target-dir "$SCRIPT_DIR/gemmstone-fortran-shim/target" "${CARGO_FLAGS[@]}"
  SHIM_LIB="$SCRIPT_DIR/gemmstone-fortran-shim/target/release/libgemmstone_fortran_shim.a"
}

ensure_suitesparse() {
  if [[ ! -d "$SUITESPARSE_DIR/KLU/Matrix" ]]; then
    if [[ $OFFLINE -eq 1 ]]; then
      echo "ERROR: SuiteSparse cache missing at $SUITESPARSE_DIR (run without --offline once)." >&2
      exit 1
    fi
    echo "==> Sparse-cloning SuiteSparse test matrices into $SUITESPARSE_DIR"
    git clone --depth 1 --filter=blob:none --sparse https://github.com/DrTimothyAldenDavis/SuiteSparse.git "$SUITESPARSE_DIR"
    git -C "$SUITESPARSE_DIR" sparse-checkout set KLU/Matrix CXSparse/Matrix SPQR/Matrix LDL/Matrix
  fi
}

run_blas3_suite() {
  echo "=== [1/3] Netlib Reference BLAS Level-3 Suite ==="
  local blas3_dir="$OUT_DIR/blas3"
  mkdir -p "$blas3_dir"

  for p in s d c z; do
    local bin="$blas3_dir/xblat3$p"
    if [[ ! -f "$bin" || "$SHIM_LIB" -nt "$bin" ]]; then
      "$FC" -O2 -o "$bin" "$LAPACK_DIR/BLAS/TESTING/${p}blat3.f" "$SHIM_LIB" "$LAPACK_DIR/liblapack.a" "$LAPACK_DIR/librefblas.a" "${SYS_LDFLAGS[@]}"
    fi
  done

  # Standard Netlib decks (N = 0,1,2,3,5,9 + error exits)
  for p in s d c z; do
    (
      cd "$blas3_dir"
      rm -f "${p}blat3_std.out"
      local err_log="$blas3_dir/${p}blat3_std.err"
      GEMMSTONE_SHIM_STATS=1 "./xblat3$p" <"$SCRIPT_DIR/inputs/blas3/${p}blat3_std.in" 2>"$err_log"
      if grep -qE "([1-9][0-9]* FAILED|FAILS TO PASS|FATAL)" "${p}blat3_std.out" || ! grep -q "END OF TESTS" "${p}blat3_std.out"; then
        echo "FAIL: BLAS-3 std ($p) did not complete cleanly in $blas3_dir/${p}blat3_std.out" >&2
        tail -n 20 "${p}blat3_std.out" >&2
        exit 1
      fi
      if ! grep -q "\[gemmstone-shim calls\]" "$err_log"; then
        echo "FAIL: BLAS-3 std ($p) did not record shim invocations" >&2
        exit 1
      fi
    )
  done
  echo "  PASS: Netlib BLAS-3 standard decks (S/D/C/Z)"

  # Extended N <= 65 decks exercising SME2, recursive SYRK/HERK, blocked TRSM, and ThreadPool
  local configs=("auto:1" "sme2:1" "neon:1" "scalar:1" "auto:4")
  if [[ $QUICK -eq 1 ]]; then
    configs=("auto:1" "auto:4")
  fi

  for cfg in "${configs[@]}"; do
    local backend="${cfg%%:*}"
    local threads="${cfg##*:}"
    for p in s d c z; do
      (
        cd "$blas3_dir"
        rm -f "${p}blat3_big.out"
        local err_log="$blas3_dir/${p}blat3_big_${backend}_${threads}t.err"
        local par_flops=""
        if [[ "$threads" -gt 1 ]]; then
          # Lower the parallel FLOP crossover so N<=65 Netlib decks exercise multi-lane BLAS-3.
          par_flops="16384"
        fi
        GEMMSTONE_SHIM_STATS=1 GEMMSTONE_TEST_BACKEND="$backend" GEMMSTONE_TEST_THREADS="$threads" \
          GEMMSTONE_TEST_MIN_PARALLEL_FLOPS="$par_flops" \
          "./xblat3$p" <"$SCRIPT_DIR/inputs/blas3/${p}blat3_big.in" 2>"$err_log"
        if grep -qE "([1-9][0-9]* FAILED|FAILS TO PASS|FATAL)" "${p}blat3_big.out" || ! grep -q "END OF TESTS" "${p}blat3_big.out"; then
          echo "FAIL: BLAS-3 extended ($p, backend=$backend, threads=$threads)" >&2
          tail -n 20 "${p}blat3_big.out" >&2
          exit 1
        fi
        if ! grep -q "\[gemmstone-shim calls\]" "$err_log"; then
          echo "FAIL: BLAS-3 extended ($p, $cfg) did not record shim invocations" >&2
          exit 1
        fi
      )
    done
    echo "  PASS: Netlib BLAS-3 extended N<=65 (S/D/C/Z, backend=$backend, threads=$threads)"
  done
}

check_lapack_output() {
  local label="$1"
  local out_file="$2"
  local err_file="$3"
  if grep -qE "failed to pass|Error code from|\[BUG\]|\[WARN\]" "$out_file" || grep -qE "\[BUG\]|\[WARN\]" "$err_file"; then
    echo "FAIL: $label — see $out_file and $err_file" >&2
    grep -E "failed to pass|Error code from|\[BUG\]|\[WARN\]" "$out_file" "$err_file" | head -n 30 >&2 || true
    exit 1
  fi
  if ! grep -q "All tests for" "$out_file"; then
    echo "FAIL: $label — missing 'All tests for' summary in $out_file" >&2
    exit 1
  fi
  if ! grep -q "\[gemmstone-shim calls\]" "$err_file"; then
    echo "FAIL: $label — no shim calls recorded in $err_file" >&2
    exit 1
  fi
  if grep -qE "_fb=[1-9]" "$err_file"; then
    echo "FAIL: $label — nonzero Fortran fallback recorded in $err_file" >&2
    grep "\[gemmstone-shim calls\]" "$err_file" >&2
    exit 1
  fi
}

run_lapack_suite() {
  echo "=== [2/3] Netlib Reference LAPACK 3.12.1 LIN & EIG Suite ==="
  local lap_out="$OUT_DIR/lapack"
  mkdir -p "$lap_out"

  # Relink LIN and EIG executables if missing or older than our shim
  local need_lin=0
  for p in s d c z; do
    if [[ ! -f "$LAPACK_DIR/TESTING/LIN/xlintst$p" || "$SHIM_LIB" -nt "$LAPACK_DIR/TESTING/LIN/xlintst$p" ]]; then
      need_lin=1
      rm -f "$LAPACK_DIR/TESTING/LIN/xlintst$p"
    fi
  done
  if [[ $need_lin -eq 1 ]]; then
    echo "  Linking LAPACK TESTING/LIN executables with gemmstone-fortran-shim..."
    make -C "$LAPACK_DIR/TESTING/LIN" -j"$NCPU" \
      LDFLAGS="$SYS_LDFLAGS_STR" \
      LAPACKLIB="$SHIM_LIB $LAPACK_DIR/liblapack.a" \
      BLASLIB="$SHIM_LIB $LAPACK_DIR/librefblas.a" \
      xlintsts xlintstd xlintstc xlintstz >/dev/null
  fi

  local need_eig=0
  for p in s d c z; do
    if [[ ! -f "$LAPACK_DIR/TESTING/EIG/xeigtst$p" || "$SHIM_LIB" -nt "$LAPACK_DIR/TESTING/EIG/xeigtst$p" ]]; then
      need_eig=1
      rm -f "$LAPACK_DIR/TESTING/EIG/xeigtst$p"
    fi
  done
  if [[ $need_eig -eq 1 ]]; then
    echo "  Linking LAPACK TESTING/EIG executables with gemmstone-fortran-shim..."
    make -C "$LAPACK_DIR/TESTING/EIG" -j"$NCPU" \
      LDFLAGS="$SYS_LDFLAGS_STR" \
      LAPACKLIB="$SHIM_LIB $LAPACK_DIR/liblapack.a" \
      BLASLIB="$SHIM_LIB $LAPACK_DIR/librefblas.a" \
      xeigtsts xeigtstd xeigtstc xeigtstz >/dev/null
  fi

  # LIN (S, D, C, Z)
  for p in s d c z; do
    local out="$lap_out/lin_$p.out"
    local err="$lap_out/lin_$p.err"
    GEMMSTONE_SHIM_STATS=1 \
      "$LAPACK_DIR/TESTING/LIN/xlintst$p" <"$SCRIPT_DIR/inputs/lapack/lin_$p.in" >"$out" 2>"$err"
    check_lapack_output "LAPACK LIN ($p)" "$out" "$err"
    echo "  PASS: LAPACK LIN ($p) — $(grep '\[gemmstone-shim calls\]' "$err" | tail -n 1)"
  done

  # EIG (SVD, SEP, SG, ES, GS, EV, GV across S, D, C, Z)
  for p in s d c z; do
    for suite in svd sep sg es gs ev gv; do
      local deck="$SCRIPT_DIR/inputs/lapack/eig_${suite}.in"
      if [[ "$suite" == "sg" || "$suite" == "es" || "$suite" == "gs" || "$suite" == "ev" || "$suite" == "gv" ]]; then
        deck="$SCRIPT_DIR/inputs/lapack/eig_${suite}_${p}.in"
      fi
      local out="$lap_out/eig_${suite}_${p}.out"
      local err="$lap_out/eig_${suite}_${p}.err"
      GEMMSTONE_SHIM_STATS=1 "$LAPACK_DIR/TESTING/EIG/xeigtst$p" <"$deck" >"$out" 2>"$err"
      check_lapack_output "LAPACK EIG $suite ($p)" "$out" "$err"
    done
    echo "  PASS: LAPACK EIG SVD/SEP/SG/ES/GS/EV/GV ($p)"
  done
}

run_mixed_diagnostic() {
  echo "=== [Diagnostic] Netlib Reference LAPACK DSGESV / ZCGESV vs MixedLu ==="
  local lap_out="$OUT_DIR/lapack"
  mkdir -p "$lap_out"
  for p in ds zc; do
    if [[ ! -f "$LAPACK_DIR/TESTING/LIN/xlintst$p" || "$SHIM_LIB" -nt "$LAPACK_DIR/TESTING/LIN/xlintst$p" ]]; then
      rm -f "$LAPACK_DIR/TESTING/LIN/xlintst$p"
      make -C "$LAPACK_DIR/TESTING/LIN" -j"$NCPU" \
        LDFLAGS="$SYS_LDFLAGS_STR" \
        LAPACKLIB="$SHIM_LIB $LAPACK_DIR/liblapack.a" \
        BLASLIB="$SHIM_LIB $LAPACK_DIR/librefblas.a" \
        "xlintst$p" >/dev/null
    fi
    local out="$lap_out/lin_$p.out"
    local err="$lap_out/lin_$p.err"
    GEMMSTONE_SHIM_STATS=1 GEMMSTONE_LAPACK_TOL=1 \
      "$LAPACK_DIR/TESTING/LIN/xlintst$p" <"$SCRIPT_DIR/inputs/lapack/lin_$p.in" >"$out" 2>"$err"
    echo "  [$p gesv diagnostic]"
    grep -E "failed to pass|All tests for|did not fall back" "$out" | sed 's/^/    /' || true
  done
}

run_sparse_suite() {
  echo "=== [3/3] SuiteSparse Open-Source Matrix Suite ==="
  ensure_suitesparse
  ensure_lockfile "$SCRIPT_DIR/sparse-suite-runner"
  local sparse_threads="$NCPU"
  if [[ "$sparse_threads" -gt 4 ]]; then
    sparse_threads=4
  fi
  GEMMSTONE_TEST_THREADS="${GEMMSTONE_TEST_THREADS:-$sparse_threads}" \
    cargo run --manifest-path "$SCRIPT_DIR/sparse-suite-runner/Cargo.toml" "${CARGO_FLAGS[@]}" -- "$SUITESPARSE_DIR"
}

if [[ $RUN_BLAS3 -eq 1 || $RUN_LAPACK -eq 1 || $RUN_MIXED -eq 1 ]]; then
  ensure_lapack
  build_shim
fi

if [[ $RUN_BLAS3 -eq 1 ]]; then
  run_blas3_suite
fi
if [[ $RUN_LAPACK -eq 1 ]]; then
  run_lapack_suite
fi
if [[ $RUN_MIXED -eq 1 ]]; then
  run_mixed_diagnostic
fi
if [[ $RUN_SPARSE -eq 1 ]]; then
  run_sparse_suite
fi

echo ""
echo "ALL REQUESTED OPEN-SOURCE LINEAR ALGEBRA SUITES PASSED."
