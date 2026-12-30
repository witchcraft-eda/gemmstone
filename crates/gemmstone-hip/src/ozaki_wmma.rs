//! AMD RDNA 4 (`gfx1201`) `wmma_i32_16x16x16_iu8` Ozaki-II CRT `FP64` `DGEMM` emulation
//! with transparent zero-allocation CPU [`ozaki_dgemm_with_workspace`] fallback.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::HipContext;
use gemmstone_core::{Accum, Executor, MatrixView, MatrixViewMut, SolveError, check_shape};
use gemmstone_kernels::ozaki::{
    MAX_OZAKI_MODULI, MIN_OZAKI_MODULI, OzakiCrtPlan, OzakiDecision, OzakiMode, OzakiOptions,
    OzakiReport, OzakiWorkspace, log2_modulus_product, ozaki_dgemm_with_workspace, scale_pow2,
};

use crate::wmma_gmres_ir::HipWmmaGemm;

/// Execution summary returned by [`HipOzakiGemm::dgemm_with_workspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipOzakiReport {
    /// Underlying Ozaki decision and modulus/slice counts.
    pub ozaki: OzakiReport,
    /// `true` when INT8 matrix products executed via RDNA 4 HIP `wmma_i32_16x16x16_iu8`.
    pub used_hip_wmma: bool,
}

#[inline]
fn ensure_len<T: Copy>(buf: &mut Vec<T>, len: usize, fill: T) {
    if buf.len() < len {
        buf.resize(len, fill);
    }
}

#[inline]
fn f64_exp(x: f64) -> i32 {
    (((x.to_bits() >> 52) & 0x7FF) as i32) - 1023
}

/// Reusable workspace for [`HipOzakiGemm::dgemm_with_workspace`] with zero warm-loop heap
/// allocations on both live RDNA 4 GPUs and CPU fallback hosts.
pub struct HipOzakiWorkspace {
    crt_plan: Option<OzakiCrtPlan>,
    a_row_exp: Vec<i32>,
    a_row_norm: Vec<f64>,
    a_row_shift: Vec<i32>,
    b_col_exp: Vec<i32>,
    b_col_norm: Vec<f64>,
    b_col_shift: Vec<i32>,
    a_hi: Vec<i32>,
    a_lo: Vec<i32>,
    b_hi: Vec<i32>,
    b_lo: Vec<i32>,
    a_i8: Vec<i8>,
    b_i8: Vec<i8>,
    c_i32: Vec<i32>,
    crt_acc: Vec<u128>,
    cpu_ws: OzakiWorkspace,
}

impl Default for HipOzakiWorkspace {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl HipOzakiWorkspace {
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
            a_hi: Vec::new(),
            a_lo: Vec::new(),
            b_hi: Vec::new(),
            b_lo: Vec::new(),
            a_i8: Vec::new(),
            b_i8: Vec::new(),
            c_i32: Vec::new(),
            crt_acc: Vec::new(),
            cpu_ws: OzakiWorkspace::new(),
        }
    }

    /// Pre-size host buffers for zero-allocation `m × k × n` `DGEMM`.
    pub fn reserve(&mut self, m: usize, k: usize, n: usize, exec: Executor<'_>) {
        let mk = m.saturating_mul(k);
        let kn = k.saturating_mul(n);
        let mn = m.saturating_mul(n);

        ensure_len(&mut self.a_row_exp, m, 0);
        ensure_len(&mut self.a_row_norm, m, 0.0);
        ensure_len(&mut self.a_row_shift, m, 0);
        ensure_len(&mut self.b_col_exp, n, 0);
        ensure_len(&mut self.b_col_norm, n, 0.0);
        ensure_len(&mut self.b_col_shift, n, 0);
        ensure_len(&mut self.a_hi, mk, 0);
        ensure_len(&mut self.a_lo, mk, 0);
        ensure_len(&mut self.b_hi, kn, 0);
        ensure_len(&mut self.b_lo, kn, 0);
        ensure_len(&mut self.a_i8, mk, 0);
        ensure_len(&mut self.b_i8, kn, 0);
        ensure_len(&mut self.c_i32, mn, 0);
        ensure_len(&mut self.crt_acc, mn, 0);
        self.cpu_ws.reserve_dgemm(m, k, n, exec);
    }

    fn ensure_crt_plan(&mut self, num_moduli: usize) {
        let rebuild = match &self.crt_plan {
            Some(p) => p.num_moduli() != num_moduli,
            None => true,
        };

        if rebuild {
            self.crt_plan = Some(OzakiCrtPlan::new(num_moduli));
        }
    }
}

/// AMD RDNA 4 (`gfx1201`) `wmma_i32_16x16x16_iu8` Ozaki-II CRT `FP64` `DGEMM` driver.
pub struct HipOzakiGemm;

impl HipOzakiGemm {
    /// Return `true` when an AMD HIP device context is available (`CAULDRUN_DISABLE_HIP != 1`).
    #[must_use]
    pub fn is_available() -> bool {
        HipContext::global().is_some()
    }

    /// Compute `FP64` `DGEMM` (`c = alpha * a * b` or `c += alpha * a * b`) using RDNA 4
    /// `wmma_i32_16x16x16_iu8` Ozaki-II CRT when a HIP GPU is available, transparently falling
    /// back to CPU [`ozaki_dgemm_with_workspace`] otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] on dimension mismatch or cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn dgemm_with_workspace(
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        mut c: MatrixViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        options: OzakiOptions,
        exec: Executor<'_>,
        ws: &mut HipOzakiWorkspace,
    ) -> Result<HipOzakiReport, SolveError> {
        exec.check_cancelled()?;

        let (m, k) = a.shape();
        let n = b.ncols();
        check_shape((k, n), b.shape())?;
        check_shape((m, n), c.shape())?;

        let try_hip = HipContext::global().is_some()
            && m >= 16
            && n >= 16
            && (16..=65_536).contains(&k)
            && options.mode != OzakiMode::NativeFp64
            && options.mode != OzakiMode::OzakiI
            && alpha.is_finite()
            && alpha != 0.0;

        if !try_hip {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(HipOzakiReport {
                ozaki,
                used_hip_wmma: false,
            });
        }

        let decision = options.guard.inspect_f64(a, b, alpha, options.mode);

        let OzakiDecision::OzakiII { num_moduli } = decision else {
            let ozaki =
                ozaki_dgemm_with_workspace(a, b, c, accum, alpha, options, exec, &mut ws.cpu_ws)?;
            return Ok(HipOzakiReport {
                ozaki,
                used_hip_wmma: false,
            });
        };

        let num_moduli = options
            .num_moduli
            .map_or(num_moduli, |s| s.clamp(MIN_OZAKI_MODULI, MAX_OZAKI_MODULI));

        ws.reserve(m, k, n, exec);
        ws.ensure_crt_plan(num_moduli);

        let mk = m * k;
        let kn = k * n;
        let mn = m * n;

        let Some(plan) = ws.crt_plan.as_ref() else {
            return Err(SolveError::OutOfRange);
        };

        let _ = log2_modulus_product(num_moduli);
        let half_budget = 0.5 * (plan.log2_m() - 1.5);

        for i in 0..m {
            let mut r_max = 0.0_f64;

            for p in 0..k {
                r_max = r_max.max(a[(i, p)].abs());
            }

            if r_max == 0.0 {
                ws.a_row_norm[i] = 0.0;
                ws.a_row_shift[i] = 0;
                ws.a_hi[i * k..(i + 1) * k].fill(0);
                ws.a_lo[i * k..(i + 1) * k].fill(0);
                continue;
            }

            let e_ceil = f64_exp(r_max) + 1;
            let inv = scale_pow2(1.0, -e_ceil);
            let mut sq = 0.0_f64;

            for p in 0..k {
                let s = a[(i, p)] * inv;
                sq = s.mul_add(s, sq);
            }

            let rn = sq.sqrt();
            ws.a_row_norm[i] = rn;
            let shift = ((half_budget - rn.log2()).floor() as i32 - e_ceil).min(61 - e_ceil);
            ws.a_row_shift[i] = shift;

            for p in 0..k {
                let q = scale_pow2(a[(i, p)], shift).round() as i64;
                ws.a_hi[i * k + p] = (q >> 31) as i32;
                ws.a_lo[i * k + p] = (q as u64 & 0x7FFF_FFFF) as i32;
            }
        }

        for j in 0..n {
            let mut c_max = 0.0_f64;

            for p in 0..k {
                c_max = c_max.max(b[(p, j)].abs());
            }

            if c_max == 0.0 {
                ws.b_col_norm[j] = 0.0;
                ws.b_col_shift[j] = 0;
                continue;
            }

            let f_ceil = f64_exp(c_max) + 1;
            let inv = scale_pow2(1.0, -f_ceil);
            let mut sq = 0.0_f64;

            for p in 0..k {
                let s = b[(p, j)] * inv;
                sq = s.mul_add(s, sq);
            }

            let cn = sq.sqrt();
            ws.b_col_norm[j] = cn;
            ws.b_col_shift[j] =
                ((half_budget - cn.log2()).floor() as i32 - f_ceil).min(61 - f_ceil);
        }

        for p in 0..k {
            let row_off = p * n;

            for j in 0..n {
                if ws.b_col_norm[j] == 0.0 {
                    ws.b_hi[row_off + j] = 0;
                    ws.b_lo[row_off + j] = 0;
                } else {
                    let q = scale_pow2(b[(p, j)], ws.b_col_shift[j]).round() as i64;
                    ws.b_hi[row_off + j] = (q >> 31) as i32;
                    ws.b_lo[row_off + j] = (q as u64 & 0x7FFF_FFFF) as i32;
                }
            }
        }

        for s in 0..num_moduli {
            plan.reduce_split_slice(s, &ws.a_hi[..mk], &ws.a_lo[..mk], &mut ws.a_i8[..mk]);
            plan.reduce_split_slice(s, &ws.b_hi[..kn], &ws.b_lo[..kn], &mut ws.b_i8[..kn]);

            if HipWmmaGemm::gemm_i8_row_major(
                m,
                n,
                k,
                &ws.a_i8[..mk],
                &ws.b_i8[..kn],
                &mut ws.c_i32[..mn],
                false,
            )
            .is_err()
            {
                let ozaki = ozaki_dgemm_with_workspace(
                    a,
                    b,
                    c,
                    accum,
                    alpha,
                    options,
                    exec,
                    &mut ws.cpu_ws,
                )?;
                return Ok(HipOzakiReport {
                    ozaki,
                    used_hip_wmma: false,
                });
            }

            plan.fold_modulus_slice(s, &ws.c_i32[..mn], &mut ws.crt_acc[..mn]);
        }

        let unit_alpha = alpha == 1.0;

        for i in 0..m {
            let row_off = i * n;
            let a_zero = ws.a_row_norm[i] == 0.0;
            let mu_i = ws.a_row_shift[i];

            for j in 0..n {
                let val = if a_zero || ws.b_col_norm[j] == 0.0 {
                    0.0
                } else {
                    let c_int = plan.finalize_fp120(ws.crt_acc[row_off + j]);
                    let unscaled = scale_pow2(c_int, -(mu_i + ws.b_col_shift[j]));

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

        Ok(HipOzakiReport {
            ozaki: OzakiReport {
                decision: OzakiDecision::OzakiII { num_moduli },
                num_moduli_used: num_moduli,
                num_slices_a: 0,
                num_slices_b: 0,
            },
            used_hip_wmma: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_ozaki_dgemm_accuracy_and_fallback() {
        let (m, k, n) = (32, 32, 32);
        let a_data: Vec<f64> = (0..m * k)
            .map(|i| (((i * 19 + 7) % 41) as f64 - 20.0) * 0.0625)
            .collect();
        let b_data: Vec<f64> = (0..k * n)
            .map(|i| (((i * 13 + 3) % 37) as f64 - 18.0) * 0.0625)
            .collect();
        let mut c_got = vec![0.0_f64; m * n];
        let mut ws = HipOzakiWorkspace::new();

        let opts = OzakiOptions {
            mode: OzakiMode::OzakiII,
            ..OzakiOptions::default()
        };

        let rep = HipOzakiGemm::dgemm_with_workspace(
            MatrixView::from_row_major(&a_data, m, k).unwrap(),
            MatrixView::from_row_major(&b_data, k, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c_got, m, n).unwrap(),
            Accum::Replace,
            1.0,
            opts,
            Executor::Seq,
            &mut ws,
        )
        .unwrap();

        assert!(matches!(rep.ozaki.decision, OzakiDecision::OzakiII { .. }));

        for i in 0..m {
            for j in 0..n {
                let mut exact = 0.0_f64;

                for p in 0..k {
                    exact += a_data[i * k + p] * b_data[p * n + j];
                }

                let err = (c_got[i * n + j] - exact).abs() / exact.abs().max(1.0);
                assert!(err <= 1e-14, "HIP Ozaki DGEMM err={err:e} at ({i},{j})");
            }
        }
    }
}
