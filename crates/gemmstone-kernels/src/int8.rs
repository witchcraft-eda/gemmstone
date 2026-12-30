//! Hardware-accelerated and portable signed `INT8 × INT8 -> INT32` GEMM (`i8 × i8 -> i32`).
//!
//! Dispatches across:
//! 1. Apple Silicon `SME2` 4-way widening `SMOPA` (`16×16×4` per instruction, `32×32` ZA tiling),
//! 2. `x86_64` Zen 4/5 `AVX-512 VNNI` (`vpdpbusd` with exact `+128` signed bias correction),
//! 3. `aarch64` `NEON` `sdot` (`FEAT_DotProd` `vdotq_s32`) fallback for non-SME2 ARM64, and
//! 4. Safe cache-blocked `#![no_std]` portable `i8 × i8 -> i32` fallback.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::Accum;
use gemmstone_core::{
    Executor, KernelPreference, MatrixView, MatrixViewMut, SolveError, check_shape,
};

/// Return `true` when Apple Silicon `SME2` 4-way widening `INT8 -> INT32` `SMOPA` is available.
#[inline]
pub fn sme2_i8_smopa_available() -> bool {
    crate::native::i8_smopa_available()
}

/// Return `true` when `x86_64` `AVX-512 VNNI` (`vpdpbusd`) `INT8 -> INT32` GEMM is available.
#[inline]
pub fn avx512_vnni_available() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        crate::x86::has_avx512_vnni()
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

/// Return `true` when `aarch64` `NEON` `FEAT_DotProd` (`sdot`) `INT8 -> INT32` GEMM is available.
#[inline]
pub fn neon_dotprod_available() -> bool {
    #[cfg(all(target_arch = "aarch64", feature = "std", not(miri)))]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "std"), not(miri)))]
    {
        cfg!(target_feature = "dotprod")
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        false
    }
}

/// Compute signed integer matrix product `c = a * b` (`Accum::Replace`) or `c += a * b`
/// (`Accum::Add`) with exact `i32` accumulation (`i8 × i8 -> i32`).
///
/// Honors `exec`'s [`KernelPreference`] (bypassing SME2 for [`KernelPreference::Scalar`] and
/// [`KernelPreference::Vector`]) and matrix-unit governor permits.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or
/// [`SolveError::DimensionMismatch`] if `a.ncols() != b.nrows()` or
/// `c.shape() != (a.nrows(), b.ncols())`.
pub fn gemm_i8_to_i32(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    accum: Accum,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let (m, k) = a.shape();
    let n = b.ncols();
    check_shape((k, n), b.shape())?;
    check_shape((m, n), c.shape())?;

    if m == 0 || n == 0 {
        return Ok(());
    }

    if k == 0 {
        if accum == Accum::Replace {
            c.fill(0);
        }

        return Ok(());
    }

    // Multi-threaded split along M (or N) when parallel lanes are enabled and problem is large.
    let work = m.saturating_mul(n).saturating_mul(k);

    if exec.lanes() > 1 && work >= 1_048_576 && (m >= 64 || n >= 64) {
        gemm_i8_parallel(a, b, c, accum, exec);
        return Ok(());
    }

    gemm_i8_serial(a, b, c, accum, exec);

    Ok(())
}

fn gemm_i8_parallel(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    accum: Accum,
    exec: Executor<'_>,
) {
    let (m, k) = a.shape();
    let n = b.ncols();

    if exec.lanes() <= 1 || m.saturating_mul(n).saturating_mul(k) < 524_288 {
        gemm_i8_serial(a, b, c, accum, exec);
        return;
    }

    let mut empty = [];
    let stack = gemmstone_core::MemStack::new(&mut empty);

    if m >= n && m >= 64 {
        let mid = ((m / 2) / 32).max(1) * 32;

        if mid < m
            && let Ok((a0, a1)) = a.split_at_rows(mid)
            && let Ok((c0, c1)) = c.reborrow().split_at_rows(mid)
        {
            exec.join(
                stack,
                |e, _| gemm_i8_parallel(a0, b, c0, accum, e),
                |e, _| gemm_i8_parallel(a1, b, c1, accum, e),
            );

            return;
        }
    } else if n >= 64 {
        let mid = ((n / 2) / 32).max(1) * 32;

        if mid < n
            && let Ok((b0, b1)) = b.split_at_columns(mid)
            && let Ok((c0, c1)) = c.reborrow().split_at_columns(mid)
        {
            exec.join(
                stack,
                |e, _| gemm_i8_parallel(a, b0, c0, accum, e),
                |e, _| gemm_i8_parallel(a, b1, c1, accum, e),
            );

            return;
        }
    }

    gemm_i8_serial(a, b, c, accum, exec);
}

fn gemm_i8_serial(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    accum: Accum,
    exec: Executor<'_>,
) {
    let (m, k) = a.shape();
    let n = b.ncols();
    let pref = exec.kernel_preference();

    // 1. x86_64 Zen 4/5 AVX-512 VNNI (`vpdpbusd` + exact signed bias correction).
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if pref != KernelPreference::Scalar
        && crate::x86::gemm_i8_avx512_vnni(a, b, c.reborrow(), accum)
    {
        return;
    }

    // 2. Apple Silicon SME2 4-way widening `SMOPA`.
    if sme2_i8_smopa_available() {
        match pref {
            KernelPreference::Scalar | KernelPreference::Vector => {}
            KernelPreference::MatrixUnit => {
                let _permit = exec.try_acquire_matrix_unit();

                if crate::native::i8_gemm_sme2(a, b, c.reborrow(), accum) {
                    return;
                }
            }
            KernelPreference::Auto => {
                let worth_sme = m >= 16 || n >= 16 || (m >= 8 && n >= 8 && k >= 16);

                if worth_sme {
                    let work = m.saturating_mul(n).saturating_mul(k);

                    if let Some(_lease) = exec.acquire_matrix_unit_or_spill(work)
                        && crate::native::i8_gemm_sme2(a, b, c.reborrow(), accum)
                    {
                        return;
                    }
                }
            }
        }
    }

    // 3. ARM64 NEON `sdot` (`FEAT_DotProd`) fallback for non-SME2 ARM64 or `KernelPreference::Vector`.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if pref != KernelPreference::Scalar && neon_dotprod_available() {
        // SAFETY: `neon_dotprod_available()` confirmed `FEAT_DotProd` on this CPU.
        unsafe {
            gemm_i8_neon_sdot(a, b, c.reborrow(), accum);
        }
        return;
    }

    // 4. Safe cache-blocked portable `i8 × i8 -> i32` fallback.
    gemm_i8_portable(a, b, c, accum);
}

/// ARM64 `NEON` `FEAT_DotProd` (`sdot`) `4×4` cache-blocked `i8 × i8 -> i32` kernel.
///
/// # Safety
/// Caller must ensure `FEAT_DotProd` (`dotprod`) is supported by the executing CPU.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "dotprod")]
unsafe fn gemm_i8_neon_sdot(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    accum: Accum,
) {
    use core::arch::aarch64::{vdotq_s32, vdupq_n_s32, vgetq_lane_s32, vld1q_s8};

    const MR: usize = 4;
    const NR: usize = 4;
    const KC: usize = 256;

    let (m, k) = a.shape();
    let n = b.ncols();

    let mut pa = [[0i8; KC]; MR];
    let mut pb = [[0i8; KC]; NR];

    for pc in (0..k).step_by(KC) {
        let kc = KC.min(k - pc);
        let kc16 = kc.div_ceil(16) * 16;
        let add = accum == Accum::Add || pc != 0;

        for jc in (0..n).step_by(NR) {
            let nr = NR.min(n - jc);

            for (j, pb_row) in pb.iter_mut().enumerate().take(nr) {
                for (p, slot) in pb_row.iter_mut().enumerate().take(kc) {
                    *slot = b[(pc + p, jc + j)];
                }

                pb_row[kc..kc16].fill(0);
            }

            for ic in (0..m).step_by(MR) {
                let mr = MR.min(m - ic);

                for (r, pa_row) in pa.iter_mut().enumerate().take(mr) {
                    for (p, slot) in pa_row.iter_mut().enumerate().take(kc) {
                        *slot = a[(ic + r, pc + p)];
                    }

                    pa_row[kc..kc16].fill(0);
                }

                for (r, pa_row) in pa.iter().enumerate().take(mr) {
                    for (j, pb_row) in pb.iter().enumerate().take(nr) {
                        let mut vsum = vdupq_n_s32(0);
                        let mut p = 0usize;

                        while p < kc16 {
                            // SAFETY: `p + 16 <= kc16 <= KC`, both buffers hold `KC` initialized bytes.
                            unsafe {
                                let va = vld1q_s8(pa_row.as_ptr().add(p));
                                let vb = vld1q_s8(pb_row.as_ptr().add(p));
                                vsum = vdotq_s32(vsum, va, vb);
                            }
                            p += 16;
                        }

                        let sum = vgetq_lane_s32::<0>(vsum)
                            .wrapping_add(vgetq_lane_s32::<1>(vsum))
                            .wrapping_add(vgetq_lane_s32::<2>(vsum))
                            .wrapping_add(vgetq_lane_s32::<3>(vsum));

                        if add {
                            c[(ic + r, jc + j)] = c[(ic + r, jc + j)].wrapping_add(sum);
                        } else {
                            c[(ic + r, jc + j)] = sum;
                        }
                    }
                }
            }
        }
    }
}

const PORTABLE_MR: usize = 8;
const PORTABLE_NR: usize = 8;
const PORTABLE_KC: usize = 64;

/// Cache-blocked `#![no_std]` portable `i8 × i8 -> i32` GEMM.
pub(crate) fn gemm_i8_portable(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    accum: Accum,
) {
    let (m, k) = a.shape();
    let n = b.ncols();

    let mut pa = [[0i32; PORTABLE_MR]; PORTABLE_KC];
    let mut pb = [[0i32; PORTABLE_NR]; PORTABLE_KC];

    for jc in (0..n).step_by(PORTABLE_NR) {
        let nr = PORTABLE_NR.min(n - jc);

        for pc in (0..k).step_by(PORTABLE_KC) {
            let kc = PORTABLE_KC.min(k - pc);
            let add_to_c = accum == Accum::Add || pc != 0;

            for (p, pb_row) in pb.iter_mut().enumerate().take(kc) {
                for (j, slot) in pb_row.iter_mut().enumerate().take(nr) {
                    *slot = i32::from(b[(pc + p, jc + j)]);
                }

                if nr < PORTABLE_NR {
                    pb_row[nr..].fill(0);
                }
            }

            for ic in (0..m).step_by(PORTABLE_MR) {
                let mr = PORTABLE_MR.min(m - ic);

                for (p, pa_col) in pa.iter_mut().enumerate().take(kc) {
                    for (r, slot) in pa_col.iter_mut().enumerate().take(mr) {
                        *slot = i32::from(a[(ic + r, pc + p)]);
                    }

                    if mr < PORTABLE_MR {
                        pa_col[mr..].fill(0);
                    }
                }

                let mut tile = [[0i32; PORTABLE_NR]; PORTABLE_MR];

                for p in 0..kc {
                    let a_col = &pa[p];
                    let b_row = &pb[p];

                    for r in 0..PORTABLE_MR {
                        let av = a_col[r];

                        for j in 0..PORTABLE_NR {
                            tile[r][j] = tile[r][j].wrapping_add(av.wrapping_mul(b_row[j]));
                        }
                    }
                }

                for (r, tile_row) in tile.iter().enumerate().take(mr) {
                    for (j, &val) in tile_row.iter().enumerate().take(nr) {
                        if add_to_c {
                            c[(ic + r, jc + j)] = c[(ic + r, jc + j)].wrapping_add(val);
                        } else {
                            c[(ic + r, jc + j)] = val;
                        }
                    }
                }
            }
        }
    }
}

/// Scalar subblock fallback used if Apple SME2 declines mid-GEMM.
#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn subblock_i8_portable(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    ic: usize,
    jc: usize,
    pc: usize,
    mc: usize,
    nc: usize,
    kc: usize,
    accum: Accum,
) {
    let (c_rows, c_cols) = c.shape();
    let offset_c = c_rows > mc || c_cols > nc;

    for r in 0..mc {
        for j in 0..nc {
            let mut sum = 0i32;

            for p in 0..kc {
                sum = sum.wrapping_add(
                    i32::from(a[(ic + r, pc + p)]).wrapping_mul(i32::from(b[(pc + p, jc + j)])),
                );
            }

            let (cr, cj) = if offset_c { (ic + r, jc + j) } else { (r, j) };

            match accum {
                Accum::Replace => c[(cr, cj)] = sum,
                Accum::Add => c[(cr, cj)] = c[(cr, cj)].wrapping_add(sum),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    #[test]
    fn i8_gemm_parity_across_all_backends_and_shapes() {
        #[cfg(not(miri))]
        let shapes = [
            (1usize, 1usize, 1usize),
            (3, 5, 7),
            (15, 17, 19),
            (16, 16, 16),
            (32, 32, 32),
            (33, 65, 47),
            (65, 97, 129),
        ];

        #[cfg(miri)]
        let shapes = [(1usize, 1usize, 1usize), (9, 10, 11), (17, 19, 13)];

        for &(m, n, k) in &shapes {
            let a_data: Vec<i8> = (0..m * k)
                .map(|idx| (((idx * 37 + 11) % 255) as i32 - 128) as i8)
                .collect();
            let b_data: Vec<i8> = (0..k * n)
                .map(|idx| (((idx * 29 + 5) % 255) as i32 - 128) as i8)
                .collect();
            let init_c: Vec<i32> = (0..m * n)
                .map(|idx| ((idx * 13 + 7) % 101) as i32 - 50)
                .collect();

            let a = MatrixView::from_row_major(&a_data, m, k).unwrap();
            let b = MatrixView::from_row_major(&b_data, k, n).unwrap();

            for accum in [Accum::Replace, Accum::Add] {
                let mut c_ref = init_c.clone();
                gemm_i8_portable(
                    a,
                    b,
                    MatrixViewMut::from_row_major(&mut c_ref, m, n).unwrap(),
                    accum,
                );

                // Public API (SME2 on Apple Silicon, AVX-512 VNNI on Zen 4/5, NEON sdot / portable).
                let mut c_out = init_c.clone();
                gemm_i8_to_i32(
                    a,
                    b,
                    MatrixViewMut::from_row_major(&mut c_out, m, n).unwrap(),
                    accum,
                    Executor::Seq,
                )
                .unwrap();
                assert_eq!(
                    c_out, c_ref,
                    "row-major mismatch for ({m},{n},{k}) {accum:?}"
                );

                // Direct Apple SME2 SMOPA parity check when available.
                if sme2_i8_smopa_available() {
                    let mut c_sme = init_c.clone();
                    let ran = crate::native::i8_gemm_sme2(
                        a,
                        b,
                        MatrixViewMut::from_row_major(&mut c_sme, m, n).unwrap(),
                        accum,
                    );
                    assert!(ran, "SME2 SMOPA must run on Apple Silicon");
                    assert_eq!(
                        c_sme, c_ref,
                        "SME2 SMOPA mismatch for ({m},{n},{k}) {accum:?}"
                    );
                }

                // Direct ARM64 NEON sdot parity check when available.
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if neon_dotprod_available() {
                    let mut c_sdot = init_c.clone();
                    // SAFETY: `neon_dotprod_available()` checked above.
                    unsafe {
                        gemm_i8_neon_sdot(
                            a,
                            b,
                            MatrixViewMut::from_row_major(&mut c_sdot, m, n).unwrap(),
                            accum,
                        );
                    }
                    assert_eq!(
                        c_sdot, c_ref,
                        "NEON sdot mismatch for ({m},{n},{k}) {accum:?}"
                    );
                }

                // Column-major A, B, and C.
                let mut a_col = vec![0i8; m * k];
                let mut b_col = vec![0i8; k * n];
                let mut c_col = vec![0i32; m * n];
                for r in 0..m {
                    for p in 0..k {
                        a_col[p * m + r] = a_data[r * k + p];
                    }
                }
                for p in 0..k {
                    for j in 0..n {
                        b_col[j * k + p] = b_data[p * n + j];
                    }
                }
                for r in 0..m {
                    for j in 0..n {
                        c_col[j * m + r] = init_c[r * n + j];
                    }
                }

                gemm_i8_to_i32(
                    MatrixView::from_col_major(&a_col, m, k).unwrap(),
                    MatrixView::from_col_major(&b_col, k, n).unwrap(),
                    MatrixViewMut::from_col_major(&mut c_col, m, n).unwrap(),
                    accum,
                    Executor::Seq,
                )
                .unwrap();

                for r in 0..m {
                    for j in 0..n {
                        assert_eq!(
                            c_col[j * m + r],
                            c_ref[r * n + j],
                            "col-major mismatch at ({r},{j}) for ({m},{n},{k}) {accum:?}"
                        );
                    }
                }

                // Strided C (`col_stride = 2`).
                let mut c_strided = vec![999_999i32; m * n * 2];
                for r in 0..m {
                    for j in 0..n {
                        c_strided[(r * n + j) * 2] = init_c[r * n + j];
                    }
                }

                gemm_i8_to_i32(
                    a,
                    b,
                    MatrixViewMut::from_strided(&mut c_strided, m, n, (n * 2) as isize, 2).unwrap(),
                    accum,
                    Executor::Seq,
                )
                .unwrap();

                for r in 0..m {
                    for j in 0..n {
                        assert_eq!(c_strided[(r * n + j) * 2], c_ref[r * n + j]);
                        assert_eq!(c_strided[(r * n + j) * 2 + 1], 999_999);
                    }
                }
            }
        }
    }
}
