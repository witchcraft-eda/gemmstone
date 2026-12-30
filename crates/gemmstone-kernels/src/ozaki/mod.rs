//! Ozaki-II (CRT modular INT8) and Ozaki-I (adaptive-slice INT8) `FP64` `DGEMM` / `ZGEMM`
//! emulation with $O(mk + kn)$ dynamic-range guard and zero-allocation warm-loop workspaces.
//!
//! - **Ozaki-II** maps each row of `A` and column of `B` into exact power-of-2 scaled fixed-point
//!   integers, reduces them modulo `S` (`14..=20`) pairwise-coprime moduli `<= 256` whose product
//!   exceeds `2^106`, runs `S` hardware-accelerated `i8 × i8 -> i32` GEMMs (`SME2 SMOPA`,
//!   `AVX-512 VNNI`, `NEON sdot`, or portable fallback), and reconstructs IEEE-754 `f64` via
//!   106-bit double-double CRT fractional accumulation.
//! - **Ozaki-I** extracts adaptive error-free 6-bit signed INT8 slices via exact truncation and
//!   accumulates slice products in double-double precision.
//! - [`OzakiGuard`] scans `(A, B, alpha)` in $O(mk + kn)$ and falls back seamlessly to native
//!   `FP64` GEMM whenever inputs are non-finite, subnormal, near overflow/underflow, or exceed
//!   safe exponent-spread bounds.
#![deny(unsafe_op_in_unsafe_fn)]

mod crt;
mod guard;

pub use crt::{
    MAX_OZAKI_MODULI, MIN_OZAKI_MODULI, OZAKI_MODULI, OzakiCrtPlan, log2_modulus_product,
    scale_pow2,
};
pub use guard::{OzakiDecision, OzakiFallbackReason, OzakiGuard, OzakiMode};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::{Accum, Conj, gemm_conj, gemm_i8_to_i32, gemm_scratch_req};
#[cfg(feature = "alloc")]
use crt::{CrtPlan, dd_add, f64_exponent, floor_f64, log2_approx_exact_f64, round_f64, trunc_f64};
#[cfg(feature = "alloc")]
use gemmstone_core::{
    Arithmetic, Complex, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, SolveError,
    check_shape,
};
#[cfg(feature = "alloc")]
use guard::scan_ab_f64;

/// Configuration options for [`ozaki_dgemm_with_workspace`] and [`ozaki_zgemm_with_workspace`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OzakiOptions {
    /// Emulation mode (`Auto`, `OzakiII`, `OzakiI`, or `NativeFp64`).
    pub mode: OzakiMode,
    /// Dynamic-range and exponent-spread guard configuration.
    pub guard: OzakiGuard,
    /// Optional explicit modulus count (`14..=20`) for Ozaki-II (`None` selects the minimal safe
    /// modulus count from the $O(mk + kn)$ row/column norm scan).
    pub num_moduli: Option<usize>,
    /// Maximum number of adaptive 6-bit INT8 slices per operand in Ozaki-I (default `10`).
    pub ozaki_i_slices: usize,
    /// If `true`, complex `ZGEMM` uses 3M Gauss splitting when real and imaginary magnitudes are
    /// balanced; otherwise uses unconditionally accurate 4M real Ozaki GEMMs (default `false`).
    pub prefer_3m_complex: bool,
}

impl Default for OzakiOptions {
    #[inline]
    fn default() -> Self {
        Self {
            mode: OzakiMode::Auto,
            guard: OzakiGuard::default(),
            num_moduli: None,
            ozaki_i_slices: 10,
            prefer_3m_complex: false,
        }
    }
}

/// Execution summary returned by [`ozaki_dgemm_with_workspace`] and [`ozaki_zgemm_with_workspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OzakiReport {
    /// Path chosen by [`OzakiGuard`] and [`OzakiOptions::mode`].
    pub decision: OzakiDecision,
    /// Number of coprime moduli executed (`0` when not Ozaki-II).
    pub num_moduli_used: usize,
    /// Number of INT8 slices extracted from `A` (`0` when not Ozaki-I).
    pub num_slices_a: usize,
    /// Number of INT8 slices extracted from `B` (`0` when not Ozaki-I).
    pub num_slices_b: usize,
}

/// Reusable workspace enabling zero heap allocations (`alloc_count == 0`) on warm
/// [`ozaki_dgemm_with_workspace`] and [`ozaki_zgemm_with_workspace`] calls.
#[cfg(feature = "alloc")]
pub struct OzakiWorkspace {
    // Cached CRT plan for the last modulus count (avoids re-computing LUTs on warm calls).
    crt_plan: Option<CrtPlan>,

    // O(mk + kn) scan scratch.
    a_row_exp: Vec<i32>,
    a_row_norm: Vec<f64>,
    a_row_shift: Vec<i32>,
    b_col_exp: Vec<i32>,
    b_col_norm: Vec<f64>,
    b_col_shift: Vec<i32>,
    a_col_rel: Vec<f64>,
    b_row_rel: Vec<f64>,

    // Ozaki-II split fixed-point integers (`a = hi * 2^31 + lo`), single-modulus INT8 buffers,
    // INT32 GEMM output, and 120-bit fixed-point CRT accumulator.
    a_hi: Vec<i32>,
    a_lo: Vec<i32>,
    b_hi: Vec<i32>,
    b_lo: Vec<i32>,
    a_i8: Vec<i8>,
    b_i8: Vec<i8>,
    c_i32: Vec<i32>,
    c_i32_chunk: Vec<i32>,
    crt_acc: Vec<u128>,
    s_hi: Vec<f64>,
    s_lo: Vec<f64>,

    // Ozaki-I adaptive slice scratch.
    a_res: Vec<f64>,
    b_res: Vec<f64>,
    a_slices: Vec<i8>,
    b_slices: Vec<i8>,
    a_slice_exp: Vec<i32>,
    b_slice_exp: Vec<i32>,

    // Complex ZGEMM real/imaginary split buffers.
    za_re: Vec<f64>,
    za_im: Vec<f64>,
    zb_re: Vec<f64>,
    zb_im: Vec<f64>,
    zc_re: Vec<f64>,
    zc_im: Vec<f64>,
    ztmp_a: Vec<f64>,
    ztmp_b: Vec<f64>,
    ztmp_c: Vec<f64>,

    // Reusable scratch for transparent native `FP64` GEMM fallback (zero warm-loop allocs!).
    native_scratch: MemBuffer,
}

#[cfg(feature = "alloc")]
impl Default for OzakiWorkspace {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
impl OzakiWorkspace {
    /// Construct an empty workspace that sizes itself lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            crt_plan: None,
            a_row_exp: Vec::new(),
            a_row_norm: Vec::new(),
            a_row_shift: Vec::new(),
            b_col_exp: Vec::new(),
            b_col_norm: Vec::new(),
            b_col_shift: Vec::new(),
            a_col_rel: Vec::new(),
            b_row_rel: Vec::new(),
            a_hi: Vec::new(),
            a_lo: Vec::new(),
            b_hi: Vec::new(),
            b_lo: Vec::new(),
            a_i8: Vec::new(),
            b_i8: Vec::new(),
            c_i32: Vec::new(),
            c_i32_chunk: Vec::new(),
            crt_acc: Vec::new(),
            s_hi: Vec::new(),
            s_lo: Vec::new(),
            a_res: Vec::new(),
            b_res: Vec::new(),
            a_slices: Vec::new(),
            b_slices: Vec::new(),
            a_slice_exp: Vec::new(),
            b_slice_exp: Vec::new(),
            za_re: Vec::new(),
            za_im: Vec::new(),
            zb_re: Vec::new(),
            zb_im: Vec::new(),
            zc_re: Vec::new(),
            zc_im: Vec::new(),
            ztmp_a: Vec::new(),
            ztmp_b: Vec::new(),
            ztmp_c: Vec::new(),
            native_scratch: MemBuffer::new(gemmstone_core::StackReq::EMPTY),
        }
    }

    /// Construct a workspace pre-sized for `DGEMM` of shape `(m, k) × (k, n) -> (m, n)`.
    #[must_use]
    pub fn for_dgemm(m: usize, k: usize, n: usize) -> Self {
        let mut ws = Self::new();
        ws.reserve_dgemm(m, k, n, Executor::Seq);
        ws
    }

    /// Construct a workspace pre-sized for `ZGEMM` of shape `(m, k) × (k, n) -> (m, n)`.
    #[must_use]
    pub fn for_zgemm(m: usize, k: usize, n: usize) -> Self {
        let mut ws = Self::new();
        ws.reserve_zgemm(m, k, n, Executor::Seq);
        ws
    }

    /// Ensure sufficient capacity for zero-allocation `DGEMM` of shape `(m, k, n)` on `exec`.
    pub fn reserve_dgemm(&mut self, m: usize, k: usize, n: usize, exec: Executor<'_>) {
        self.reserve_dgemm_with_slices(m, k, n, 10, exec);
    }

    /// Ensure sufficient capacity for zero-allocation `DGEMM` (including Ozaki-I with `max_slices`)
    /// of shape `(m, k, n)` on `exec`.
    pub fn reserve_dgemm_with_slices(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        max_slices: usize,
        exec: Executor<'_>,
    ) {
        let mk = m.saturating_mul(k);
        let kn = k.saturating_mul(n);
        let mn = m.saturating_mul(n);
        let s = max_slices.clamp(1, 16);

        ensure_len(&mut self.a_row_exp, m, 0);
        ensure_len(&mut self.a_row_norm, m, 0.0);
        ensure_len(&mut self.a_row_shift, m, 0);
        ensure_len(&mut self.b_col_exp, n, 0);
        ensure_len(&mut self.b_col_norm, n, 0.0);
        ensure_len(&mut self.b_col_shift, n, 0);
        ensure_len(&mut self.a_col_rel, k, 0.0);
        ensure_len(&mut self.b_row_rel, k, 0.0);

        ensure_len(&mut self.a_hi, mk, 0);
        ensure_len(&mut self.a_lo, mk, 0);
        ensure_len(&mut self.b_hi, kn, 0);
        ensure_len(&mut self.b_lo, kn, 0);
        ensure_len(&mut self.a_i8, mk, 0);
        ensure_len(&mut self.b_i8, kn, 0);
        ensure_len(&mut self.c_i32, mn, 0);
        ensure_len(&mut self.crt_acc, mn, 0);
        ensure_len(&mut self.s_hi, mn, 0.0);
        ensure_len(&mut self.s_lo, mn, 0.0);

        if k > OZAKI_K_CHUNK {
            ensure_len(&mut self.c_i32_chunk, mn, 0);
        }

        ensure_len(&mut self.a_res, mk, 0.0);
        ensure_len(&mut self.b_res, kn, 0.0);
        ensure_len(&mut self.a_slices, mk.saturating_mul(s), 0);
        ensure_len(&mut self.b_slices, kn.saturating_mul(s), 0);
        ensure_len(&mut self.a_slice_exp, m.saturating_mul(s), 0);
        ensure_len(&mut self.b_slice_exp, n.saturating_mul(s), 0);

        let req = gemm_scratch_req::<f64>(m, k, n, exec);

        if !MemStack::new(&mut self.native_scratch).can_hold(req) {
            self.native_scratch = MemBuffer::new(req);
        }
    }

    /// Ensure sufficient capacity for zero-allocation `ZGEMM` of shape `(m, k, n)` on `exec`.
    pub fn reserve_zgemm(&mut self, m: usize, k: usize, n: usize, exec: Executor<'_>) {
        self.reserve_dgemm(m, k, n, exec);

        let mk = m.saturating_mul(k);
        let kn = k.saturating_mul(n);
        let mn = m.saturating_mul(n);

        ensure_len(&mut self.za_re, mk, 0.0);
        ensure_len(&mut self.za_im, mk, 0.0);
        ensure_len(&mut self.zb_re, kn, 0.0);
        ensure_len(&mut self.zb_im, kn, 0.0);
        ensure_len(&mut self.zc_re, mn, 0.0);
        ensure_len(&mut self.zc_im, mn, 0.0);
        ensure_len(&mut self.ztmp_a, mk, 0.0);
        ensure_len(&mut self.ztmp_b, kn, 0.0);
        ensure_len(&mut self.ztmp_c, mn, 0.0);

        let req = gemm_scratch_req::<Complex<f64>>(m, k, n, exec)
            .or(gemm_scratch_req::<f64>(m, k, n, exec));

        if !MemStack::new(&mut self.native_scratch).can_hold(req) {
            self.native_scratch = MemBuffer::new(req);
        }
    }

    /// Ensure the cached CRT plan matches `num_moduli`.
    fn ensure_crt_plan(&mut self, num_moduli: usize) {
        let needs_rebuild = match &self.crt_plan {
            Some(plan) => plan.num_moduli != num_moduli,
            None => true,
        };

        if needs_rebuild {
            self.crt_plan = Some(CrtPlan::new(num_moduli));
        }
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn ensure_len<T: Copy>(buf: &mut Vec<T>, len: usize, fill: T) {
    if buf.len() < len {
        buf.resize(len, fill);
    }
}

/// Safe `K`-chunk size guaranteeing zero `i32` overflow (`65536 * 128 * 128 = 2^30 < 2^31`).
#[cfg(feature = "alloc")]
const OZAKI_K_CHUNK: usize = 65_536;

/// Compute real `FP64` `DGEMM`: `c = alpha * a * b` (`Accum::Replace`) or `c += alpha * a * b`
/// (`Accum::Add`) using Ozaki-II (CRT INT8), Ozaki-I (adaptive INT8 slices), or native `FP64`
/// fallback governed by [`OzakiGuard`].
///
/// Warm calls with an already-sized [`OzakiWorkspace`] perform **zero heap allocations**.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or
/// [`SolveError::DimensionMismatch`] if `a.ncols() != b.nrows()` or
/// `c.shape() != (a.nrows(), b.ncols())`.
#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
pub fn ozaki_dgemm_with_workspace(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    mut c: MatrixViewMut<'_, f64>,
    accum: Accum,
    alpha: f64,
    options: OzakiOptions,
    exec: Executor<'_>,
    ws: &mut OzakiWorkspace,
) -> Result<OzakiReport, SolveError> {
    exec.check_cancelled()?;

    let (m, k) = a.shape();
    let n = b.ncols();
    check_shape((k, n), b.shape())?;
    check_shape((m, n), c.shape())?;

    if m == 0 || n == 0 {
        return Ok(OzakiReport {
            decision: OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem),
            num_moduli_used: 0,
            num_slices_a: 0,
            num_slices_b: 0,
        });
    }

    if k == 0 || alpha == 0.0 {
        if accum == Accum::Replace {
            c.fill(0.0);
        }

        return Ok(OzakiReport {
            decision: OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem),
            num_moduli_used: 0,
            num_slices_a: 0,
            num_slices_b: 0,
        });
    }

    if options.mode == OzakiMode::NativeFp64 {
        let req = gemm_scratch_req::<f64>(m, k, n, exec);

        if !MemStack::new(&mut ws.native_scratch).can_hold(req) {
            ws.native_scratch = MemBuffer::new(req);
        }

        gemm_conj(
            a,
            Conj::No,
            b,
            Conj::No,
            c,
            accum,
            alpha,
            exec,
            MemStack::new(&mut ws.native_scratch),
        )?;

        return Ok(OzakiReport {
            decision: OzakiDecision::NativeFp64(OzakiFallbackReason::ForcedNative),
            num_moduli_used: 0,
            num_slices_a: 0,
            num_slices_b: 0,
        });
    }

    // Quick size guard before touching scan buffers under `OzakiMode::Auto`.
    if options.mode == OzakiMode::Auto {
        let flops = m.saturating_mul(n).saturating_mul(k).saturating_mul(2);

        if flops < options.guard.min_flop_threshold {
            let req = gemm_scratch_req::<f64>(m, k, n, exec);

            if !MemStack::new(&mut ws.native_scratch).can_hold(req) {
                ws.native_scratch = MemBuffer::new(req);
            }

            gemm_conj(
                a,
                Conj::No,
                b,
                Conj::No,
                c,
                accum,
                alpha,
                exec,
                MemStack::new(&mut ws.native_scratch),
            )?;

            return Ok(OzakiReport {
                decision: OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem),
                num_moduli_used: 0,
                num_slices_a: 0,
                num_slices_b: 0,
            });
        }
    }

    ws.reserve_dgemm_with_slices(m, k, n, options.ozaki_i_slices, exec);

    let stats = scan_ab_f64(
        a,
        b,
        &options.guard,
        &mut ws.a_row_exp[..m],
        &mut ws.a_row_norm[..m],
        &mut ws.b_col_exp[..n],
        &mut ws.b_col_norm[..n],
        &mut ws.a_col_rel[..k],
        &mut ws.b_row_rel[..k],
    );

    let decision = options.guard.decide_from_stats(
        m,
        k,
        n,
        alpha,
        options.mode,
        options.num_moduli,
        options.ozaki_i_slices,
        &stats,
    );

    match decision {
        OzakiDecision::OzakiII { num_moduli } => {
            run_ozaki_ii_dgemm(a, b, c, accum, alpha, num_moduli, exec, ws)?;

            Ok(OzakiReport {
                decision,
                num_moduli_used: num_moduli,
                num_slices_a: 0,
                num_slices_b: 0,
            })
        }
        OzakiDecision::OzakiI { max_slices } => {
            let (sa, sb) = run_ozaki_i_dgemm(a, b, c, accum, alpha, max_slices, exec, ws)?;

            Ok(OzakiReport {
                decision,
                num_moduli_used: 0,
                num_slices_a: sa,
                num_slices_b: sb,
            })
        }
        OzakiDecision::NativeFp64(_) => {
            gemm_conj(
                a,
                Conj::No,
                b,
                Conj::No,
                c,
                accum,
                alpha,
                exec,
                MemStack::new(&mut ws.native_scratch),
            )?;

            Ok(OzakiReport {
                decision,
                num_moduli_used: 0,
                num_slices_a: 0,
                num_slices_b: 0,
            })
        }
    }
}

/// Ozaki-II CRT modular INT8 `DGEMM` engine using pre-scanned row/column norms in `ws`.
#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn run_ozaki_ii_dgemm(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    mut c: MatrixViewMut<'_, f64>,
    accum: Accum,
    alpha: f64,
    num_moduli: usize,
    exec: Executor<'_>,
    ws: &mut OzakiWorkspace,
) -> Result<(), SolveError> {
    let (m, k) = a.shape();
    let n = b.ncols();
    let mk = m * k;
    let kn = k * n;
    let mn = m * n;

    ws.ensure_crt_plan(num_moduli);

    let Some(plan) = ws.crt_plan.as_ref() else {
        return Err(SolveError::OutOfRange);
    };

    let half_budget = 0.5 * (plan.log2_m - 1.5);

    // 1. Compute exact per-row (`A`) and per-column (`B`) power-of-2 shifts guaranteeing
    //    `|a_i64|, |b_i64| <= 2^61` and strict Cauchy–Schwarz `< M/2` non-wraparound.
    for i in 0..m {
        let rn = ws.a_row_norm[i];

        if rn == 0.0 {
            ws.a_row_shift[i] = 0;
            continue;
        }

        let e_ceil = ws.a_row_exp[i];
        let raw_mu = (floor_f64(half_budget - log2_approx_exact_f64(rn)) as i32) - e_ceil;
        ws.a_row_shift[i] = raw_mu.min(61 - e_ceil);
    }

    for j in 0..n {
        let cn = ws.b_col_norm[j];

        if cn == 0.0 {
            ws.b_col_shift[j] = 0;
            continue;
        }

        let f_ceil = ws.b_col_exp[j];
        let raw_nu = (floor_f64(half_budget - log2_approx_exact_f64(cn)) as i32) - f_ceil;
        ws.b_col_shift[j] = raw_nu.min(61 - f_ceil);
    }

    // 2. Quantize `A` (row-major `m × k`) and `B` (column-major `n × k` so `B^T` has `cs == 1`
    //    for fast SME2 NEON 4×4 panel packing!) into exact split `i64 = hi * 2^31 + lo`.
    for i in 0..m {
        let row_off = i * k;

        if ws.a_row_norm[i] == 0.0 {
            ws.a_hi[row_off..row_off + k].fill(0);
            ws.a_lo[row_off..row_off + k].fill(0);
            continue;
        }

        let shift = ws.a_row_shift[i];

        if (-1022..=1023).contains(&shift) {
            let factor = scale_pow2(1.0, shift);

            for p in 0..k {
                let q = round_f64(a[(i, p)] * factor) as i64;
                ws.a_hi[row_off + p] = (q >> 31) as i32;
                ws.a_lo[row_off + p] = (q as u64 & 0x7FFF_FFFF) as i32;
            }
        } else {
            for p in 0..k {
                let q = round_f64(scale_pow2(a[(i, p)], shift)) as i64;
                ws.a_hi[row_off + p] = (q >> 31) as i32;
                ws.a_lo[row_off + p] = (q as u64 & 0x7FFF_FFFF) as i32;
            }
        }
    }

    for j in 0..n {
        let col_off = j * k;

        if ws.b_col_norm[j] == 0.0 {
            ws.b_hi[col_off..col_off + k].fill(0);
            ws.b_lo[col_off..col_off + k].fill(0);
            continue;
        }

        let shift = ws.b_col_shift[j];

        if (-1022..=1023).contains(&shift) {
            let factor = scale_pow2(1.0, shift);

            for p in 0..k {
                let q = round_f64(b[(p, j)] * factor) as i64;
                ws.b_hi[col_off + p] = (q >> 31) as i32;
                ws.b_lo[col_off + p] = (q as u64 & 0x7FFF_FFFF) as i32;
            }
        } else {
            for p in 0..k {
                let q = round_f64(scale_pow2(b[(p, j)], shift)) as i64;
                ws.b_hi[col_off + p] = (q >> 31) as i32;
                ws.b_lo[col_off + p] = (q as u64 & 0x7FFF_FFFF) as i32;
            }
        }
    }

    // 3. Stream across the `num_moduli` coprime moduli:
    //    NEON Barrett reduce -> INT8 matrix-unit GEMM -> 120-bit fixed-point CRT fold.
    for (p, &m_u16) in OZAKI_MODULI.iter().enumerate().take(num_moduli) {
        exec.check_cancelled()?;

        plan.reduce_split_slice(p, &ws.a_hi[..mk], &ws.a_lo[..mk], &mut ws.a_i8[..mk]);
        plan.reduce_split_slice(p, &ws.b_hi[..kn], &ws.b_lo[..kn], &mut ws.b_i8[..kn]);

        if k <= OZAKI_K_CHUNK {
            let a_v = MatrixView::from_row_major(&ws.a_i8[..mk], m, k)?;
            let b_v = MatrixView::from_col_major(&ws.b_i8[..kn], k, n)?;
            let c_v = MatrixViewMut::from_row_major(&mut ws.c_i32[..mn], m, n)?;

            gemm_i8_to_i32(a_v, b_v, c_v, Accum::Replace, exec)?;
        } else {
            let m_mod = i32::from(m_u16);
            ws.c_i32[..mn].fill(0);

            for k0 in (0..k).step_by(OZAKI_K_CHUNK) {
                let kc = OZAKI_K_CHUNK.min(k - k0);
                let a_full = MatrixView::from_row_major(&ws.a_i8[..mk], m, k)?;
                let b_full = MatrixView::from_col_major(&ws.b_i8[..kn], k, n)?;
                let a_sub = a_full.slice(0..m, k0..k0 + kc)?;
                let b_sub = b_full.slice(k0..k0 + kc, 0..n)?;
                let c_sub = MatrixViewMut::from_row_major(&mut ws.c_i32_chunk[..mn], m, n)?;

                gemm_i8_to_i32(a_sub, b_sub, c_sub, Accum::Replace, exec)?;

                for idx in 0..mn {
                    let sum = ws.c_i32[idx].wrapping_add(ws.c_i32_chunk[idx]);
                    let r = plan.rem_i32(p, sum) as i32;
                    ws.c_i32[idx] = if r > (m_mod >> 1) { r - m_mod } else { r };
                }
            }
        }

        plan.fold_modulus_slice(p, &ws.c_i32[..mn], &mut ws.crt_acc[..mn]);
    }

    // 4. Exact 120-bit fixed-point CRT finalization + power-of-2 unscaling + `alpha`/`accum`.
    let unit_alpha = alpha == 1.0;

    for i in 0..m {
        let row_off = i * n;
        let a_zero = ws.a_row_norm[i] == 0.0;
        let mu_i = ws.a_row_shift[i];

        if a_zero {
            if accum == Accum::Replace {
                for j in 0..n {
                    c[(i, j)] = 0.0;
                }
            }
            continue;
        }

        for j in 0..n {
            let val = if ws.b_col_norm[j] == 0.0 {
                0.0
            } else {
                let c_int = plan.finalize_fp120(ws.crt_acc[row_off + j]);
                let exp = -(mu_i + ws.b_col_shift[j]);
                let unscaled = if (-1022..=1023).contains(&exp) {
                    c_int * f64::from_bits(((exp + 1023) as u64) << 52)
                } else {
                    scale_pow2(c_int, exp)
                };

                if unit_alpha {
                    unscaled
                } else {
                    alpha * unscaled
                }
            };

            match accum {
                Accum::Replace => c[(i, j)] = val,
                Accum::Add => c[(i, j)] += val,
            }
        }
    }

    Ok(())
}

/// Ozaki-I adaptive fixed-point INT8 slicing `DGEMM` with error-free 6-bit slice extraction
/// and double-double slice accumulation.
#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn run_ozaki_i_dgemm(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    mut c: MatrixViewMut<'_, f64>,
    accum: Accum,
    alpha: f64,
    max_slices: usize,
    exec: Executor<'_>,
    ws: &mut OzakiWorkspace,
) -> Result<(usize, usize), SolveError> {
    let (m, k) = a.shape();
    let n = b.ncols();
    let mk = m * k;
    let kn = k * n;
    let mn = m * n;

    // Copy A (row-major `m × k`) and B (col-major `n × k`) into mutable residual buffers.
    for i in 0..m {
        let off = i * k;

        for p in 0..k {
            ws.a_res[off + p] = a[(i, p)];
        }
    }

    for j in 0..n {
        let off = j * k;

        for p in 0..k {
            ws.b_res[off + p] = b[(p, j)];
        }
    }

    // Extract adaptive error-free 6-bit signed INT8 slices from `A` (`|q| <= 127`).
    let mut num_slices_a = 0usize;

    for s in 0..max_slices {
        let mut any_nonzero = false;
        let slice_off = s * mk;
        let exp_off = s * m;

        for i in 0..m {
            let row_off = i * k;
            let mut r_max = 0.0_f64;

            for p in 0..k {
                let av = ws.a_res[row_off + p].abs();

                if av > r_max {
                    r_max = av;
                }
            }

            if r_max == 0.0 {
                ws.a_slice_exp[exp_off + i] = i32::MIN;
                ws.a_slices[slice_off + row_off..slice_off + row_off + k].fill(0);
                continue;
            }

            any_nonzero = true;
            // Choose `sigma = floor(log2(r_max)) - 6` so `|res / 2^sigma| < 128`.
            // Truncation to `i8` (`[-127, 127]`) makes `res - q * 2^sigma` 100% error-free!
            let sigma = f64_exponent(r_max) - 6;
            ws.a_slice_exp[exp_off + i] = sigma;

            for p in 0..k {
                let v = ws.a_res[row_off + p];
                let q = (trunc_f64(scale_pow2(v, -sigma)) as i32).clamp(-127, 127) as i8;
                ws.a_slices[slice_off + row_off + p] = q;

                if q != 0 {
                    ws.a_res[row_off + p] = v - scale_pow2(f64::from(q), sigma);
                }
            }
        }

        if !any_nonzero {
            break;
        }

        num_slices_a += 1;
    }

    // Extract adaptive error-free 6-bit signed INT8 slices from `B`.
    let mut num_slices_b = 0usize;

    for t in 0..max_slices {
        let mut any_nonzero = false;
        let slice_off = t * kn;
        let exp_off = t * n;

        for j in 0..n {
            let col_off = j * k;
            let mut c_max = 0.0_f64;

            for p in 0..k {
                let av = ws.b_res[col_off + p].abs();

                if av > c_max {
                    c_max = av;
                }
            }

            if c_max == 0.0 {
                ws.b_slice_exp[exp_off + j] = i32::MIN;
                ws.b_slices[slice_off + col_off..slice_off + col_off + k].fill(0);
                continue;
            }

            any_nonzero = true;
            let sigma = f64_exponent(c_max) - 6;
            ws.b_slice_exp[exp_off + j] = sigma;

            for p in 0..k {
                let v = ws.b_res[col_off + p];
                let q = (trunc_f64(scale_pow2(v, -sigma)) as i32).clamp(-127, 127) as i8;
                ws.b_slices[slice_off + col_off + p] = q;

                if q != 0 {
                    ws.b_res[col_off + p] = v - scale_pow2(f64::from(q), sigma);
                }
            }
        }

        if !any_nonzero {
            break;
        }

        num_slices_b += 1;
    }

    ws.s_hi[..mn].fill(0.0);
    ws.s_lo[..mn].fill(0.0);

    // Triangular truncation: pairs with `s + t < max_slices` cover `6 * max_slices >= 60` bits.
    let s_cut = max_slices;

    for s in 0..num_slices_a {
        let a_slice = &ws.a_slices[s * mk..(s + 1) * mk];
        let a_exps = &ws.a_slice_exp[s * m..(s + 1) * m];

        for t in 0..num_slices_b {
            if s + t >= s_cut {
                continue;
            }

            exec.check_cancelled()?;

            let b_slice = &ws.b_slices[t * kn..(t + 1) * kn];
            let b_exps = &ws.b_slice_exp[t * n..(t + 1) * n];

            if k <= OZAKI_K_CHUNK {
                let a_v = MatrixView::from_row_major(a_slice, m, k)?;
                let b_v = MatrixView::from_col_major(b_slice, k, n)?;
                let c_v = MatrixViewMut::from_row_major(&mut ws.c_i32[..mn], m, n)?;

                gemm_i8_to_i32(a_v, b_v, c_v, Accum::Replace, exec)?;

                for (i, &ea) in a_exps.iter().enumerate().take(m) {
                    if ea == i32::MIN {
                        continue;
                    }

                    let row_off = i * n;

                    for (j, &eb) in b_exps.iter().enumerate().take(n) {
                        if eb == i32::MIN {
                            continue;
                        }

                        let prod_i32 = ws.c_i32[row_off + j];

                        if prod_i32 != 0 {
                            let term = scale_pow2(f64::from(prod_i32), ea + eb);
                            let idx = row_off + j;
                            let (nh, nl) = dd_add(ws.s_hi[idx], ws.s_lo[idx], term, 0.0);
                            ws.s_hi[idx] = nh;
                            ws.s_lo[idx] = nl;
                        }
                    }
                }
            } else {
                for k0 in (0..k).step_by(OZAKI_K_CHUNK) {
                    let kc = OZAKI_K_CHUNK.min(k - k0);
                    let a_sub =
                        MatrixView::from_row_major(a_slice, m, k)?.slice(0..m, k0..k0 + kc)?;
                    let b_sub =
                        MatrixView::from_col_major(b_slice, k, n)?.slice(k0..k0 + kc, 0..n)?;
                    let c_sub = MatrixViewMut::from_row_major(&mut ws.c_i32_chunk[..mn], m, n)?;

                    gemm_i8_to_i32(a_sub, b_sub, c_sub, Accum::Replace, exec)?;

                    for (i, &ea) in a_exps.iter().enumerate().take(m) {
                        if ea == i32::MIN {
                            continue;
                        }

                        let row_off = i * n;

                        for (j, &eb) in b_exps.iter().enumerate().take(n) {
                            if eb == i32::MIN {
                                continue;
                            }

                            let prod_i32 = ws.c_i32_chunk[row_off + j];

                            if prod_i32 != 0 {
                                let term = scale_pow2(f64::from(prod_i32), ea + eb);
                                let idx = row_off + j;
                                let (nh, nl) = dd_add(ws.s_hi[idx], ws.s_lo[idx], term, 0.0);
                                ws.s_hi[idx] = nh;
                                ws.s_lo[idx] = nl;
                            }
                        }
                    }
                }
            }
        }
    }

    let unit_alpha = alpha == 1.0;

    for i in 0..m {
        let row_off = i * n;

        for j in 0..n {
            let idx = row_off + j;
            let raw = ws.s_hi[idx] + ws.s_lo[idx];
            let val = if unit_alpha { raw } else { alpha * raw };

            match accum {
                Accum::Replace => c[(i, j)] = val,
                Accum::Add => c[(i, j)] += val,
            }
        }
    }

    Ok((num_slices_a, num_slices_b))
}

/// Compute complex `FP64` `ZGEMM` (`Complex<f64>`):
/// `c = alpha * op(a) * op(b)` (`Accum::Replace`) or `c += alpha * op(a) * op(b)` (`Accum::Add`)
/// using 4-real (or optionally 3-real when `prefer_3m_complex` is enabled and real/imaginary
/// scales match) Ozaki GEMMs, with transparent fallback to native complex `FP64` GEMM.
///
/// Warm calls with an already-sized [`OzakiWorkspace`] perform **zero heap allocations**.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or
/// [`SolveError::DimensionMismatch`] if `a.ncols() != b.nrows()` or
/// `c.shape() != (a.nrows(), b.ncols())`.
#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
pub fn ozaki_zgemm_with_workspace(
    a: MatrixView<'_, Complex<f64>>,
    conj_a: Conj,
    b: MatrixView<'_, Complex<f64>>,
    conj_b: Conj,
    mut c: MatrixViewMut<'_, Complex<f64>>,
    accum: Accum,
    alpha: Complex<f64>,
    options: OzakiOptions,
    exec: Executor<'_>,
    ws: &mut OzakiWorkspace,
) -> Result<OzakiReport, SolveError> {
    exec.check_cancelled()?;

    let (m, k) = a.shape();
    let n = b.ncols();
    check_shape((k, n), b.shape())?;
    check_shape((m, n), c.shape())?;

    if m == 0 || n == 0 {
        return Ok(OzakiReport {
            decision: OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem),
            num_moduli_used: 0,
            num_slices_a: 0,
            num_slices_b: 0,
        });
    }

    if k == 0 || (alpha.re == 0.0 && alpha.im == 0.0) {
        if accum == Accum::Replace {
            c.fill(Complex::from_cartesian(0.0, 0.0));
        }

        return Ok(OzakiReport {
            decision: OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem),
            num_moduli_used: 0,
            num_slices_a: 0,
            num_slices_b: 0,
        });
    }

    if options.mode == OzakiMode::NativeFp64 || !alpha.re.is_finite() || !alpha.im.is_finite() {
        let req = gemm_scratch_req::<Complex<f64>>(m, k, n, exec);

        if !MemStack::new(&mut ws.native_scratch).can_hold(req) {
            ws.native_scratch = MemBuffer::new(req);
        }

        gemm_conj(
            a,
            conj_a,
            b,
            conj_b,
            c,
            accum,
            alpha,
            exec,
            MemStack::new(&mut ws.native_scratch),
        )?;

        let reason = if options.mode == OzakiMode::NativeFp64 {
            OzakiFallbackReason::ForcedNative
        } else {
            OzakiFallbackReason::NonFiniteInput
        };

        return Ok(OzakiReport {
            decision: OzakiDecision::NativeFp64(reason),
            num_moduli_used: 0,
            num_slices_a: 0,
            num_slices_b: 0,
        });
    }

    if options.mode == OzakiMode::Auto {
        let complex_flops = m.saturating_mul(n).saturating_mul(k).saturating_mul(8);

        if complex_flops < options.guard.min_flop_threshold {
            let req = gemm_scratch_req::<Complex<f64>>(m, k, n, exec);

            if !MemStack::new(&mut ws.native_scratch).can_hold(req) {
                ws.native_scratch = MemBuffer::new(req);
            }

            gemm_conj(
                a,
                conj_a,
                b,
                conj_b,
                c,
                accum,
                alpha,
                exec,
                MemStack::new(&mut ws.native_scratch),
            )?;

            return Ok(OzakiReport {
                decision: OzakiDecision::NativeFp64(OzakiFallbackReason::SmallProblem),
                num_moduli_used: 0,
                num_slices_a: 0,
                num_slices_b: 0,
            });
        }
    }

    ws.reserve_zgemm(m, k, n, exec);

    let mk = m * k;
    let kn = k * n;
    let mn = m * n;
    let sign_a = if conj_a == Conj::Yes { -1.0 } else { 1.0 };
    let sign_b = if conj_b == Conj::Yes { -1.0 } else { 1.0 };

    let mut max_ar = 0.0_f64;
    let mut max_ai = 0.0_f64;
    let mut max_br = 0.0_f64;
    let mut max_bi = 0.0_f64;

    for i in 0..m {
        let off = i * k;

        for p in 0..k {
            let z = a[(i, p)];

            if !z.re.is_finite() || !z.im.is_finite() {
                gemm_conj(
                    a,
                    conj_a,
                    b,
                    conj_b,
                    c,
                    accum,
                    alpha,
                    exec,
                    MemStack::new(&mut ws.native_scratch),
                )?;

                return Ok(OzakiReport {
                    decision: OzakiDecision::NativeFp64(OzakiFallbackReason::NonFiniteInput),
                    num_moduli_used: 0,
                    num_slices_a: 0,
                    num_slices_b: 0,
                });
            }

            let re = z.re;
            let im = sign_a * z.im;
            ws.za_re[off + p] = re;
            ws.za_im[off + p] = im;
            max_ar = max_ar.max(re.abs());
            max_ai = max_ai.max(im.abs());
        }
    }

    for p in 0..k {
        let off = p * n;

        for j in 0..n {
            let z = b[(p, j)];

            if !z.re.is_finite() || !z.im.is_finite() {
                gemm_conj(
                    a,
                    conj_a,
                    b,
                    conj_b,
                    c,
                    accum,
                    alpha,
                    exec,
                    MemStack::new(&mut ws.native_scratch),
                )?;

                return Ok(OzakiReport {
                    decision: OzakiDecision::NativeFp64(OzakiFallbackReason::NonFiniteInput),
                    num_moduli_used: 0,
                    num_slices_a: 0,
                    num_slices_b: 0,
                });
            }

            let re = z.re;
            let im = sign_b * z.im;
            ws.zb_re[off + j] = re;
            ws.zb_im[off + j] = im;
            max_br = max_br.max(re.abs());
            max_bi = max_bi.max(im.abs());
        }
    }

    // Split workspace borrows cleanly by taking real-part slices via temporary swaps.
    let za_re = core::mem::take(&mut ws.za_re);
    let za_im = core::mem::take(&mut ws.za_im);
    let zb_re = core::mem::take(&mut ws.zb_re);
    let zb_im = core::mem::take(&mut ws.zb_im);
    let mut zc_re = core::mem::take(&mut ws.zc_re);
    let mut zc_im = core::mem::take(&mut ws.zc_im);
    let mut ztmp_a = core::mem::take(&mut ws.ztmp_a);
    let mut ztmp_b = core::mem::take(&mut ws.ztmp_b);
    let mut ztmp_c = core::mem::take(&mut ws.ztmp_c);

    let real_opts = OzakiOptions {
        guard: OzakiGuard {
            min_flop_threshold: options.guard.min_flop_threshold / 4,
            ..options.guard
        },
        ..options
    };

    let balanced_3m = options.prefer_3m_complex
        && max_ar > 0.0
        && max_ai > 0.0
        && max_br > 0.0
        && max_bi > 0.0
        && max_ar <= 4.0 * max_ai
        && max_ai <= 4.0 * max_ar
        && max_br <= 4.0 * max_bi
        && max_bi <= 4.0 * max_br;

    let result: Result<OzakiReport, SolveError> = (|| {
        let ar = MatrixView::from_row_major(&za_re[..mk], m, k)?;
        let ai = MatrixView::from_row_major(&za_im[..mk], m, k)?;
        let br = MatrixView::from_row_major(&zb_re[..kn], k, n)?;
        let bi = MatrixView::from_row_major(&zb_im[..kn], k, n)?;

        if balanced_3m {
            // 3M Gauss complex product:
            // P1 = Ar * Br, P2 = Ai * Bi, P3 = (Ar + Ai) * (Br + Bi)
            // Re(AB) = P1 - P2, Im(AB) = P3 - P1 - P2.
            for idx in 0..mk {
                ztmp_a[idx] = za_re[idx] + za_im[idx];
            }

            for idx in 0..kn {
                ztmp_b[idx] = zb_re[idx] + zb_im[idx];
            }

            let rep = ozaki_dgemm_with_workspace(
                ar,
                br,
                MatrixViewMut::from_row_major(&mut zc_re[..mn], m, n)?,
                Accum::Replace,
                1.0,
                real_opts,
                exec,
                ws,
            )?;

            ozaki_dgemm_with_workspace(
                ai,
                bi,
                MatrixViewMut::from_row_major(&mut ztmp_c[..mn], m, n)?,
                Accum::Replace,
                1.0,
                real_opts,
                exec,
                ws,
            )?;

            ozaki_dgemm_with_workspace(
                MatrixView::from_row_major(&ztmp_a[..mk], m, k)?,
                MatrixView::from_row_major(&ztmp_b[..kn], k, n)?,
                MatrixViewMut::from_row_major(&mut zc_im[..mn], m, n)?,
                Accum::Replace,
                1.0,
                real_opts,
                exec,
                ws,
            )?;

            for idx in 0..mn {
                let p1 = zc_re[idx];
                let p2 = ztmp_c[idx];
                zc_re[idx] = p1 - p2;
                zc_im[idx] = zc_im[idx] - p1 - p2;
            }

            Ok(rep)
        } else {
            // Unconditionally stable 4M complex product:
            // Re(AB) = Ar*Br - Ai*Bi, Im(AB) = Ar*Bi + Ai*Br.
            let rep = ozaki_dgemm_with_workspace(
                ar,
                br,
                MatrixViewMut::from_row_major(&mut zc_re[..mn], m, n)?,
                Accum::Replace,
                1.0,
                real_opts,
                exec,
                ws,
            )?;

            ozaki_dgemm_with_workspace(
                ai,
                bi,
                MatrixViewMut::from_row_major(&mut zc_re[..mn], m, n)?,
                Accum::Add,
                -1.0,
                real_opts,
                exec,
                ws,
            )?;

            ozaki_dgemm_with_workspace(
                ar,
                bi,
                MatrixViewMut::from_row_major(&mut zc_im[..mn], m, n)?,
                Accum::Replace,
                1.0,
                real_opts,
                exec,
                ws,
            )?;

            ozaki_dgemm_with_workspace(
                ai,
                br,
                MatrixViewMut::from_row_major(&mut zc_im[..mn], m, n)?,
                Accum::Add,
                1.0,
                real_opts,
                exec,
                ws,
            )?;

            Ok(rep)
        }
    })();

    if result.is_ok() {
        for i in 0..m {
            let off = i * n;

            for j in 0..n {
                let pr = zc_re[off + j];
                let pi = zc_im[off + j];
                let scaled = Complex::from_cartesian(
                    Arithmetic::mul_add(alpha.re, pr, -(alpha.im * pi)),
                    Arithmetic::mul_add(alpha.re, pi, alpha.im * pr),
                );

                match accum {
                    Accum::Replace => c[(i, j)] = scaled,
                    Accum::Add => c[(i, j)] += scaled,
                }
            }
        }
    }

    // Restore workspace buffers unconditionally so zero allocations occur on the next call.
    ws.za_re = za_re;
    ws.za_im = za_im;
    ws.zb_re = zb_re;
    ws.zb_im = zb_im;
    ws.zc_re = zc_re;
    ws.zc_im = zc_im;
    ws.ztmp_a = ztmp_a;
    ws.ztmp_b = ztmp_b;
    ws.ztmp_c = ztmp_c;

    result
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::{gemm, gemm_scratch_req};
    use std::vec;
    use std::vec::Vec;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((*state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn rel_backward_err_f64(
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        c_got: MatrixView<'_, f64>,
        c_ref: MatrixView<'_, f64>,
        alpha: f64,
    ) -> f64 {
        let (m, k) = a.shape();
        let n = b.ncols();

        let mut err_sq = 0.0_f64;
        let mut a_sq = 0.0_f64;
        let mut b_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;

        for i in 0..m {
            for p in 0..k {
                a_sq += a[(i, p)] * a[(i, p)];
            }
        }

        for p in 0..k {
            for j in 0..n {
                b_sq += b[(p, j)] * b[(p, j)];
            }
        }

        for i in 0..m {
            for j in 0..n {
                let d = c_got[(i, j)] - c_ref[(i, j)];
                err_sq += d * d;
                ref_sq += c_ref[(i, j)] * c_ref[(i, j)];
            }
        }

        let denom = (alpha.abs() * a_sq.sqrt() * b_sq.sqrt())
            .max(ref_sq.sqrt())
            .max(f64::MIN_POSITIVE);
        err_sq.sqrt() / denom
    }

    #[test]
    fn ozaki_ii_and_ozaki_i_netlib_dgemm_parity_all_shapes_and_edge_cases() {
        let shapes = [
            (1usize, 1usize, 1usize),
            (7, 13, 11),
            (16, 16, 16),
            (33, 65, 47),
            (129, 17, 19), // tall-skinny
            (19, 131, 17), // fat
            (64, 64, 64),
        ];

        let mut rng = 0xDEAD_BEEF_CAFE_1234u64;
        let mut ws = OzakiWorkspace::new();

        for &(m, n, k) in &shapes {
            let a_data: Vec<f64> = (0..m * k).map(|_| lcg(&mut rng)).collect();
            let b_data: Vec<f64> = (0..k * n).map(|_| lcg(&mut rng)).collect();
            let init_c: Vec<f64> = (0..m * n).map(|_| lcg(&mut rng)).collect();

            let a = MatrixView::from_row_major(&a_data, m, k).unwrap();
            let b = MatrixView::from_row_major(&b_data, k, n).unwrap();
            let mut ref_buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));

            for &(accum, alpha) in &[(Accum::Replace, 1.0_f64), (Accum::Add, -1.75_f64)] {
                let mut c_ref = init_c.clone();
                gemm(
                    a,
                    b,
                    MatrixViewMut::from_row_major(&mut c_ref, m, n).unwrap(),
                    accum,
                    alpha,
                    Executor::Seq,
                    MemStack::new(&mut ref_buf),
                )
                .unwrap();

                for mode in [OzakiMode::OzakiII, OzakiMode::OzakiI] {
                    let mut c_got = init_c.clone();
                    let opts = OzakiOptions {
                        mode,
                        ..OzakiOptions::default()
                    };

                    let report = ozaki_dgemm_with_workspace(
                        a,
                        b,
                        MatrixViewMut::from_row_major(&mut c_got, m, n).unwrap(),
                        accum,
                        alpha,
                        opts,
                        Executor::Seq,
                        &mut ws,
                    )
                    .unwrap();

                    match mode {
                        OzakiMode::OzakiII => {
                            assert!(matches!(report.decision, OzakiDecision::OzakiII { .. }));
                        }
                        OzakiMode::OzakiI => {
                            assert!(matches!(report.decision, OzakiDecision::OzakiI { .. }));
                        }
                        _ => unreachable!(),
                    }

                    let berr = rel_backward_err_f64(
                        a,
                        b,
                        MatrixView::from_row_major(&c_got, m, n).unwrap(),
                        MatrixView::from_row_major(&c_ref, m, n).unwrap(),
                        alpha,
                    );
                    assert!(
                        berr <= 1e-14,
                        "{mode:?} DGEMM berr={berr:e} > 1e-14 for ({m},{n},{k}) {accum:?} alpha={alpha}"
                    );
                }
            }
        }
    }

    #[test]
    fn ozaki_edge_cases_zeros_subnormals_ill_conditioned_and_wide_exponent_spread() {
        let mut ws = OzakiWorkspace::new();
        let n = 32usize;

        // 1. Zeros and signed zeros (`-0.0`).
        let a_zero = vec![-0.0_f64; n * n];
        let b_zero = vec![0.0_f64; n * n];
        let mut c_zero = vec![42.0_f64; n * n];
        let rep_z = ozaki_dgemm_with_workspace(
            MatrixView::from_row_major(&a_zero, n, n).unwrap(),
            MatrixView::from_row_major(&b_zero, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c_zero, n, n).unwrap(),
            Accum::Replace,
            1.0,
            OzakiOptions {
                mode: OzakiMode::OzakiII,
                ..OzakiOptions::default()
            },
            Executor::Seq,
            &mut ws,
        )
        .unwrap();
        assert!(matches!(rep_z.decision, OzakiDecision::OzakiII { .. }));
        assert!(c_zero.iter().all(|&v| v == 0.0));

        // 2. Subnormals trigger OzakiGuard -> NativeFp64 seamlessly with exact IEEE result.
        let mut a_sub = vec![1.0_f64; n * n];
        let mut b_sub = vec![1.0_f64; n * n];
        a_sub[0] = f64::from_bits(1);
        b_sub[0] = 1e200;
        let mut c_sub = vec![0.0_f64; n * n];
        let rep_sub = ozaki_dgemm_with_workspace(
            MatrixView::from_row_major(&a_sub, n, n).unwrap(),
            MatrixView::from_row_major(&b_sub, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c_sub, n, n).unwrap(),
            Accum::Replace,
            1.0,
            OzakiOptions {
                mode: OzakiMode::OzakiII,
                ..OzakiOptions::default()
            },
            Executor::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(
            rep_sub.decision,
            OzakiDecision::NativeFp64(OzakiFallbackReason::SubnormalOrExtremeExponent)
        );
        assert!(c_sub[0].is_finite());

        // 3. Adversarial wide exponent spread (`A = A0 * D`, `B = D^-1 * B0`, `kappa(D) = 1e12`)
        //    is caught by OzakiGuard and achieves `<= 1e-14` relative error via NativeFp64 fallback!
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut a_wide = vec![0.0_f64; n * n];
        let mut b_wide = vec![0.0_f64; n * n];
        for i in 0..n {
            for k in 0..n {
                let d = 10.0_f64.powf(12.0 * (k as f64) / ((n - 1) as f64));
                a_wide[i * n + k] = (lcg(&mut rng) + 2.0) * d;
            }
        }
        for k in 0..n {
            let inv_d = 10.0_f64.powf(-12.0 * (k as f64) / ((n - 1) as f64));
            for j in 0..n {
                b_wide[k * n + j] = (lcg(&mut rng) + 2.0) * inv_d;
            }
        }

        let av = MatrixView::from_row_major(&a_wide, n, n).unwrap();
        let bv = MatrixView::from_row_major(&b_wide, n, n).unwrap();
        let mut c_wide = vec![0.0_f64; n * n];
        let mut c_ref = vec![0.0_f64; n * n];
        let mut ref_buf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));
        gemm(
            av,
            bv,
            MatrixViewMut::from_row_major(&mut c_ref, n, n).unwrap(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut ref_buf),
        )
        .unwrap();

        let rep_wide = ozaki_dgemm_with_workspace(
            av,
            bv,
            MatrixViewMut::from_row_major(&mut c_wide, n, n).unwrap(),
            Accum::Replace,
            1.0,
            OzakiOptions {
                mode: OzakiMode::OzakiII,
                ..OzakiOptions::default()
            },
            Executor::Seq,
            &mut ws,
        )
        .unwrap();
        assert!(matches!(rep_wide.decision, OzakiDecision::NativeFp64(_)));

        let max_rel = c_wide
            .iter()
            .zip(&c_ref)
            .map(|(&g, &r)| (g - r).abs() / r.abs().max(1.0))
            .fold(0.0_f64, f64::max);
        assert!(max_rel <= 1e-14, "wide-spread max_rel={max_rel:e}");

        // 4. Row-graded ill-conditioned matrix (`D_r * A0` × `B0 * D_c`, `kappa = 1e12`):
        //    Ozaki-II handles per-row & per-col grading natively WITHOUT fallback!
        let mut a_graded = vec![0.0_f64; n * n];
        let mut b_graded = vec![0.0_f64; n * n];
        for i in 0..n {
            let dr = 10.0_f64.powf(-12.0 * (i as f64) / ((n - 1) as f64));
            for k in 0..n {
                a_graded[i * n + k] = dr * (lcg(&mut rng) + 2.0);
            }
        }
        for k in 0..n {
            for j in 0..n {
                let dc = 10.0_f64.powf(12.0 * (j as f64) / ((n - 1) as f64));
                b_graded[k * n + j] = dc * (lcg(&mut rng) + 2.0);
            }
        }

        let av_g = MatrixView::from_row_major(&a_graded, n, n).unwrap();
        let bv_g = MatrixView::from_row_major(&b_graded, n, n).unwrap();
        let mut c_g = vec![0.0_f64; n * n];
        let mut c_g_ref = vec![0.0_f64; n * n];
        gemm(
            av_g,
            bv_g,
            MatrixViewMut::from_row_major(&mut c_g_ref, n, n).unwrap(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut ref_buf),
        )
        .unwrap();

        let rep_g = ozaki_dgemm_with_workspace(
            av_g,
            bv_g,
            MatrixViewMut::from_row_major(&mut c_g, n, n).unwrap(),
            Accum::Replace,
            1.0,
            OzakiOptions {
                mode: OzakiMode::OzakiII,
                ..OzakiOptions::default()
            },
            Executor::Seq,
            &mut ws,
        )
        .unwrap();
        assert!(
            matches!(rep_g.decision, OzakiDecision::OzakiII { .. }),
            "row/col-graded matrices should run natively in Ozaki-II, got {:?}",
            rep_g.decision
        );

        let max_rel_g = c_g
            .iter()
            .zip(&c_g_ref)
            .map(|(&g, &r)| (g - r).abs() / r.abs().max(f64::MIN_POSITIVE))
            .fold(0.0_f64, f64::max);
        assert!(
            max_rel_g <= 1e-14,
            "row/col-graded Ozaki-II max_rel={max_rel_g:e}"
        );
    }

    #[test]
    fn ozaki_zgemm_parity_4m_and_3m_with_conjugation() {
        let mut rng = 0x5555_AAAA_3333_CCCCu64;
        let mut ws = OzakiWorkspace::new();

        for &(m, n, k) in &[(17usize, 19usize, 23usize), (48, 33, 41)] {
            let a_data: Vec<Complex<f64>> = (0..m * k)
                .map(|_| Complex::from_cartesian(lcg(&mut rng), lcg(&mut rng)))
                .collect();
            let b_data: Vec<Complex<f64>> = (0..k * n)
                .map(|_| Complex::from_cartesian(lcg(&mut rng), lcg(&mut rng)))
                .collect();
            let init_c: Vec<Complex<f64>> = (0..m * n)
                .map(|_| Complex::from_cartesian(lcg(&mut rng), lcg(&mut rng)))
                .collect();

            let a = MatrixView::from_row_major(&a_data, m, k).unwrap();
            let b = MatrixView::from_row_major(&b_data, k, n).unwrap();
            let alpha = Complex::from_cartesian(0.75, -1.25);
            let mut ref_buf =
                MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, Executor::Seq));

            for &(conj_a, conj_b, prefer_3m) in &[
                (Conj::No, Conj::No, false),
                (Conj::Yes, Conj::No, false),
                (Conj::No, Conj::Yes, true),
                (Conj::Yes, Conj::Yes, true),
            ] {
                let mut c_ref = init_c.clone();
                gemm_conj(
                    a,
                    conj_a,
                    b,
                    conj_b,
                    MatrixViewMut::from_row_major(&mut c_ref, m, n).unwrap(),
                    Accum::Add,
                    alpha,
                    Executor::Seq,
                    MemStack::new(&mut ref_buf),
                )
                .unwrap();

                let mut c_got = init_c.clone();
                let opts = OzakiOptions {
                    mode: OzakiMode::OzakiII,
                    prefer_3m_complex: prefer_3m,
                    ..OzakiOptions::default()
                };

                let rep = ozaki_zgemm_with_workspace(
                    a,
                    conj_a,
                    b,
                    conj_b,
                    MatrixViewMut::from_row_major(&mut c_got, m, n).unwrap(),
                    Accum::Add,
                    alpha,
                    opts,
                    Executor::Seq,
                    &mut ws,
                )
                .unwrap();
                assert!(matches!(rep.decision, OzakiDecision::OzakiII { .. }));

                let err_norm: f64 = c_got
                    .iter()
                    .zip(&c_ref)
                    .map(|(g, r)| {
                        let dr = g.re - r.re;
                        let di = g.im - r.im;
                        dr * dr + di * di
                    })
                    .sum::<f64>()
                    .sqrt();
                let ref_norm: f64 = c_ref
                    .iter()
                    .map(|r| r.re * r.re + r.im * r.im)
                    .sum::<f64>()
                    .sqrt()
                    .max(1.0);
                let rel = err_norm / ref_norm;
                assert!(
                    rel <= 1e-14,
                    "ZGEMM rel={rel:e} > 1e-14 for ({m},{n},{k}) {conj_a:?} {conj_b:?} 3m={prefer_3m}"
                );
            }
        }
    }
}
