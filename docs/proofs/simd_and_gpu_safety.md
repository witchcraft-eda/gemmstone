# SIMD Kernel & GPU `unsafe` Safety Invariant Catalog

This document provides the complete soundness and `// SAFETY:` audit for `gemmstone`.

## 1. Crate-Level `unsafe` Quarantine

Seven of the nine workspace crates strictly enforce `#![forbid(unsafe_code)]`:

| Crate | Policy | Scope |
| :--- | :---: | :--- |
| `gemmstone` (root facade) | `#![forbid(unsafe_code)]` | Re-exports, prelude, policy |
| `gemmstone-core` | `#![forbid(unsafe_code)]` | Scalars, views, `MemStack`, `rcond`, equilibration |
| `gemmstone-fixed` | `#![forbid(unsafe_code)]` | Stack-allocated fixed-size linear algebra (`no_std`) |
| `gemmstone-matrix` | `#![forbid(unsafe_code)]` | Owned `Mat<T>`, `Col<T>`, block assembly |
| `gemmstone-dense` | `#![forbid(unsafe_code)]` | LU, MixedLU, Cholesky, LDLᵀ, QR/LQ/ColPivQR, SVD, Schur, QZ, Eigen, `expm` |
| `gemmstone-krylov` | `#![forbid(unsafe_code)]` | Matrix-free Krylov linear & eigen solvers (`no_std + alloc`) |
| `gemmstone-sparse` | `#![forbid(unsafe_code)]` | KLU LU, supernodal Cholesky/LDLᵀ, frontal QR, tapes, AMG/ILU |
| **`gemmstone-kernels`** | **`#![deny(unsafe_op_in_unsafe_fn)]`** | SIMD GEMM/BLAS-1/2/3 microkernels & packing |
| **`gemmstone-metal`** | **`#![deny(unsafe_op_in_unsafe_fn)]`** | Apple Silicon Metal GPU kernels & `MetalPod` ABI |

Workspace-wide `[workspace.lints.rust]` enforces `unsafe_op_in_unsafe_fn = "deny"` and `missing_docs = "deny"`, ensuring every `unsafe` operation inside an `unsafe fn` requires its own explicit `unsafe { ... }` block with a local `// SAFETY:` justification.

---

## 2. `gemmstone-kernels` Safety Invariants

Every `unsafe` site in `crates/gemmstone-kernels/src/` falls into one of five audited categories:

### 2.1 `MemStack` Alignment & Disjoint Packing Buffers
- **Files:** `gemm/dispatch.rs`, `gemm/slice.rs`, `gemm/complex_pack.rs`, `pack_numeric.rs`, `portable.rs`, `portable/scatter.rs`, `syrk.rs`, `native/mod.rs`, `native/cached.rs`, `native/neon.rs`, `x86.rs`.
- **Invariants:**
  1. All packed micro-panels ($A_p, B_p$) and scratch tiles are allocated from `MemStack` with alignment `LANE_ALIGN = 64` bytes (sufficient for NEON 16B, AVX2 32B, AVX-512 64B, and Apple Silicon cache-line boundaries).
  2. When packing into `[MaybeUninit<T>]`, loops write every element in `0..len` (including zero-padded row/column tails for partial micro-tiles `mr < MR`, `nr < NR`) before `assume_init` / `from_raw_parts` exposes initialized slices.
  3. Source matrix pointers (`MatrixView`) and destination matrix pointers (`MatrixViewMut`) are proven non-negative-stride and in-bounds from validated `(nrows, ncols, row_stride, col_stride)` before pointer arithmetic (`add(r * rs + c * cs)`). Parallel threads partition `C` into strictly disjoint column/row slabs via safe `split_at_rows`/`split_at_columns` or checked disjoint tile coordinates (`gemm/slice.rs`, `syrk.rs`) so no two lanes alias a mutable cell of `C`.
  4. Type-specialized dispatch (`panel.rs`, `gemm/complex_pack.rs`, `native/mod.rs`, `x86.rs`) gates every pointer cast on `TypeId::of::<T>() == TypeId::of::<Concrete>()` (and `#[repr(C)]` layout equivalence `Complex<R> == [R; 2]`), which is sound because `TypeId` guarantees identical concrete type and alignment.

### 2.2 Runtime ISA Feature Detection
- **AArch64 NEON (`native/neon.rs`, `native/neon/pack_neon.rs`, `panel.rs`, `gemm/complex_pack.rs`):** NEON is architecturally mandatory on all `aarch64` targets (`#[cfg(target_arch = "aarch64")]`); `#[target_feature(enable = "neon")]` functions are invoked only on `aarch64`.
- **Apple Silicon SME2 (`native/sme2.rs`):** Runtime capability is probed once via `sysctlbyname` (`hw.optional.arm.FEAT_SME2`, NUL-terminated static C string, bounded output buffer) and cached in an atomic/once state. SME2 assembly kernels are never called unless SME2 is confirmed present and `GemmBackendPolicy` allows SME2.
- **x86_64 AVX2+FMA & AVX-512F (`x86.rs`, `panel.rs`):** Under `#[cfg(all(target_arch = "x86_64", feature = "std"))]`, capability is detected once via `std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")` and `is_x86_feature_detected!("avx512f")`. Under `no_std` (including `wasm32-unknown-unknown` and `x86_64 --no-default-features`), dispatch falls back cleanly to compile-time `#[cfg(target_feature = ...)]` or the portable kernel (`portable.rs`).

### 2.3 Apple Silicon SME2 ZA-State & ABI Hygiene (`native/sme2.rs`, `native/wide.rs`, `native/wide_tests.rs`)
Every SME2 assembly entry point (`f32_kernel`, `f64_kernel`, `f64_wide_kernel`, `pack_b_f64`, `f32_scatter`, `f64_scatter`) upholds strict AArch64 PCS + SME ABI contracts:
1. **Base C ABI preservation:** Saves and restores all callee-saved GPRs (`x19`–`x29`, `lr`, `sp`), never clobbers platform register `x18`, and saves/restores callee-saved SIMD registers `d8`–`d15` on all exit paths (verified by dedicated assembly harness tests `preserve_registers` in `sme2.rs` and `preserved_registers` in `wide_tests.rs`).
2. **Private ZA-state hygiene & active-ZA rejection:** Before executing `smstart`, each kernel reads `SVCR` and **immediately declines** (returning `0` without mutating memory or ZA state) if streaming mode or ZA storage is already active (`reject_live_za` / `live_za_declines` regression tests). On normal entry, the kernel enters streaming/ZA mode privately, clears/uses ZA tiles exclusively for its micro-panel accumulation, and unconditionally executes `smstop` before returning so caller state is left with SM=0, ZA=0.
3. **Bounds validation before FFI:** Unsupported layouts, zero dimensions, or under-sized descriptors are rejected in Rust before crossing into assembly (`wide_tests.rs`).

### 2.4 AVX2 / AVX-512 & NEON Register Microkernels (`x86.rs`, `native/neon/pack_neon.rs`, `panel.rs`)
- Microkernel contracts (`f64` $6 \times 8$ AVX2, $8 \times 16$ AVX-512; `f32` $8 \times 8$ AVX2, $16 \times 16$ AVX-512; complex $3 \times 4$ / $4 \times 8$ interleaved panels; NEON `4×4`/`8×4` packs and BLAS-1/2 `axpy`/`dot`/`gemv` in `panel.rs`) require exact packed buffer sizes `kc * MR` / `kc * NR`, validated at the safe call site (`x86.rs::gemm_*`, `native/mod.rs`) before calling the `unsafe` inner loop.
- Remainder elements (`len % LANES`) are always processed with scalar loops; SIMD loads/stores never read or write past `slice.len()`.

### 2.5 Miri Verification Coverage
Under `cargo +nightly miri test`, portable kernels, `MemStack` packing/unpacking, `Complex` packing, `trsm`, `syrk`/`herk`, `potrf`, and `panel.rs` scalar paths execute directly under Miri's Stacked Borrows / Tree Borrows memory model, verifying absence of out-of-bounds pointer arithmetic, alignment violations, uninitialized reads, and aliasing UB.

---

## 3. `gemmstone-metal` Safety Invariants

All Metal command encoding and Unified-Memory buffer management is delegated to `cauldrun-metal`. Every `unsafe` block inside `crates/gemmstone-metal/src/` falls into three audited categories:

### 3.1 `MetalPod` ABI Static Assertions (`batched_lu.rs`, `batched_dense_lu.rs`, `kernels.rs`)
Every Rust struct uploaded directly to Metal GPU buffers implements `unsafe impl MetalPod` backed by **compile-time `const` assertions** proving exact Metal Shading Language (MSL) layout compatibility and zero uninitialized padding bytes:
- `batched_lu.rs`: `PodTapeDivOp` (`#[repr(transparent)]` over `TapeDivOp`, 8 bytes, `offset_of!` verified), `PodTapeFmaOp` (12 bytes), `PodTapeTriOp` (12 bytes), and kernel param structs — enabling zero-copy `pod_div_ops` / `pod_fma_ops` / `pod_tri_ops` slice casts.
- `batched_dense_lu.rs`:
  - `Complex32Pod`: `#[repr(C, align(8))]` (`re: f32, im: f32`, 8 bytes, 0 padding, matches MSL `float2`).
  - `DsComplex2`: `#[repr(C, align(8))]` (`re: [f32; 2], im: [f32; 2]`, 16 bytes, 0 padding, matches MSL `float4` / `ds_complex2`).
  - `BatchedDenseLuParams`: `#[repr(C)]` composed solely of `u32`/`f32` words with explicit zeroed padding fields and `const` `size_of`/`offset_of` checks.

### 3.2 Pre-Dispatch Bounds & Structural Validation (`kernels.rs`, `amg/mod.rs`, `batched_lu.rs`, `batched_dense_lu.rs`)
Because Metal compute shaders index GPU buffers without hardware bounds traps, `gemmstone-metal` validates every index and buffer extent on CPU **before** calling `unsafe { ctx.dispatch_1d(...) }` or `unsafe { ctx.execute_batch(...) }`:
1. **Sparse CSR validation (`validate_csr_u32`):** Verifies `row_ptr.len() == n + 1`, `row_ptr[0] == 0`, monotonic non-decreasing `row_ptr`, `row_ptr[n] == col_idx.len() == values.len()`, and `col_idx[k] < ncols` for every nonzero. `MetalCsrMatrix` keeps those validated buffers private and immutable, allowing `run_csr_spmv_f32_prevalidated` (`amg/mod.rs`) to dispatch safely without re-scanning indices on every PCG iteration.
2. **Batched SoA extent checks:** `BatchedTapedLu` and `MetalBatchedDenseLu` check `(n, nrhs, batch_size, stride, elem_size)` byte lengths and exclusive `&mut` borrows on all GPU-written buffers for the synchronous lifetime of `execute_batch`, preventing CPU/GPU data races or buffer overruns.
3. **Threadgroup & reduction bounds:** `dot_reduce_f32` rounds threadgroup sizes down to powers of two and verifies shared-memory byte alignment (16-byte multiple) and output partial-sum capacity before dispatch.

### 3.3 `DoubleSingle` (`ds_float2`) & `DoubleSingleComplex` (`ds_complex2`) Error Bounds
Apple Silicon Metal GPUs lack native `FP64` ALUs; `gemmstone-metal` represents extended-precision values as unevaluated non-overlapping `f32` sums $x = x_{\mathrm{hi}} + x_{\mathrm{lo}}$ with $|x_{\mathrm{lo}}| \le \frac{1}{2}\operatorname{ulp}(x_{\mathrm{hi}})$ using Knuth `TwoSum` (6 flops) and hardware-FMA `TwoProd` (`fma(a, b, -p)`, 2 flops):
- **Effective precision:** $2 \times 24 = 48$ significand bits ($u_{\mathrm{ds}} \approx 2^{-48} \approx 3.55 \times 10^{-15}$, matching `f64` within $\sim 10^{-13}$ on dot products and LU factorizations, tested in `kernels::tests::ds_float2_math_matches_rust_f64_within_1e13`).
- **Complex extension (`ds_complex2`):** Performs complex multiplication and Smith-style overflow-safe complex division in `ds_float2` real/imaginary pairs, achieving $\sim 48$-bit accuracy on GPU followed by `FP64` `Complex<f64>` iterative refinement polish on CPU (`batched_dense_lu.rs`, `batched_lu.rs`) to certify full `FP64` backward error $\le O(n \varepsilon_{64})$ even at $\kappa = 10^8$.
- **Non-finite / overflow safety:** `ds_mul` guards infinite and overflowed high words so `Inf` propagates cleanly without generating `NaN` (`kernels::tests::ds_mul_handles_infinity_and_overflow_without_nan`).

### 3.4 Live Hardware Validation
All Metal kernels and batched solvers are continuously verified under both:
- `MTL_DEBUG_LAYER=1` (Apple Metal API Validation layer checking command encoding, resource hazards, and shader buffer bindings on live GPU hardware), and
- `CAULDRUN_DISABLE_METAL=1` (verifying bit-accurate transparent CPU fallback when Metal is unavailable or disabled).
