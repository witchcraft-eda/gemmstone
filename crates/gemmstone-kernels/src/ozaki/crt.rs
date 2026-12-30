//! Chinese Remainder Theorem (CRT) moduli, exact 192-bit product constants, double-double
//! fractional lookup tables, and branchless Barrett modular reducers for Ozaki-II `FP64` GEMM.
#![deny(unsafe_op_in_unsafe_fn)]

/// Pairwise-coprime moduli `<= 256` ordered from largest to smallest.
///
/// - Prefix `14`: `prod > 2^109.18` (`> 2^106`)
/// - Prefix `15`: `prod > 2^116.68`
/// - Prefix `16`: `prod > 2^124.17`
/// - Prefix `20`: `prod > 2^153.67`
pub const OZAKI_MODULI: [u16; 20] = [
    256, 251, 243, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 169, 167,
    163,
];

/// Minimum number of coprime moduli used by Ozaki-II (`prod > 2^109.18 > 2^106`).
pub const MIN_OZAKI_MODULI: usize = 14;

/// Maximum number of coprime moduli supported in [`OZAKI_MODULI`].
pub const MAX_OZAKI_MODULI: usize = OZAKI_MODULI.len();

/// Precomputed CRT reconstruction tables and branchless Barrett reducers for a chosen prefix
/// `num_moduli` (`14..=20`) of [`OZAKI_MODULI`].
#[derive(Clone, Debug)]
pub struct OzakiCrtPlan {
    pub(crate) num_moduli: usize,
    pub(crate) m_hi: f64,
    pub(crate) m_lo: f64,
    pub(crate) m_scaled_120: f64,
    pub(crate) log2_m: f64,
    pub(crate) magic64: [u64; MAX_OZAKI_MODULI],
    pub(crate) bias_i32: [i64; MAX_OZAKI_MODULI],
    pub(crate) pow31_mod: [i32; MAX_OZAKI_MODULI],
    pub(crate) pow30_mod: [i32; MAX_OZAKI_MODULI],
    pub(crate) magic31: [i32; MAX_OZAKI_MODULI],
    pub(crate) lut_fp120: [[u128; 256]; MAX_OZAKI_MODULI],
}

#[cfg(feature = "alloc")]
pub(crate) type CrtPlan = OzakiCrtPlan;

/// Exact 192-bit unsigned integer (`w[0] + w[1]*2^64 + w[2]*2^128`) for `#![no_std]` CRT setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct U192([u64; 3]);

impl U192 {
    const ONE: Self = Self([1, 0, 0]);

    #[inline]
    fn mul_u16(self, rhs: u16) -> Self {
        let r = u128::from(rhs);
        let p0 = u128::from(self.0[0]) * r;
        let p1 = u128::from(self.0[1]) * r + (p0 >> 64);
        let p2 = u128::from(self.0[2]) * r + (p1 >> 64);
        Self([p0 as u64, p1 as u64, p2 as u64])
    }

    #[inline]
    fn div_rem_u16(self, rhs: u16) -> (Self, u16) {
        let d = u128::from(rhs);
        let n2 = u128::from(self.0[2]);
        let q2 = (n2 / d) as u64;
        let r2 = n2 % d;

        let n1 = (r2 << 64) | u128::from(self.0[1]);
        let q1 = (n1 / d) as u64;
        let r1 = n1 % d;

        let n0 = (r1 << 64) | u128::from(self.0[0]);
        let q0 = (n0 / d) as u64;
        let r0 = (n0 % d) as u16;

        (Self([q0, q1, q2]), r0)
    }

    #[inline]
    fn rem_u16(self, rhs: u16) -> u16 {
        self.div_rem_u16(rhs).1
    }

    /// Convert to exact 106-bit double-double `(hi, lo)` and `log2(self)`.
    fn to_dd_and_log2(self) -> (f64, f64, f64) {
        // Exact sum `w0 + w1*2^64 + w2*2^128` accumulated in double-double precision.
        let p64 = scale_pow2(1.0, 64);
        let p128 = scale_pow2(1.0, 128);

        let (h2, l2) = u64_to_dd(self.0[2]);
        let (h1, l1) = u64_to_dd(self.0[1]);
        let (h0, l0) = u64_to_dd(self.0[0]);

        let (sh, sl) = dd_add(h2 * p128, l2 * p128, h1 * p64, l1 * p64);
        let (m_hi, m_lo) = dd_add(sh, sl, h0, l0);

        let log2_m = log2_approx_exact_f64(m_hi);

        (m_hi, m_lo, log2_m)
    }
}

#[inline]
fn u64_to_dd(x: u64) -> (f64, f64) {
    let hi = x as f64;
    let hi_u64 = hi as u64;
    let lo = if x >= hi_u64 {
        (x - hi_u64) as f64
    } else {
        -((hi_u64 - x) as f64)
    };
    (hi, lo)
}

#[inline]
pub(crate) fn dd_add(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let s = a_hi + b_hi;
    let v = s - a_hi;
    let e = (a_hi - (s - v)) + (b_hi - v);
    let t = e + (a_lo + b_lo);
    let hi = s + t;
    let lo = t - (hi - s);
    (hi, lo)
}

/// Exact power-of-2 scaling `x * 2^exp` in `#![no_std]` without intermediate overflow/underflow.
#[inline]
pub fn scale_pow2(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || exp == 0 {
        return x;
    }

    while exp > 1023 {
        x *= f64::from_bits(0x7FE0_0000_0000_0000);
        exp -= 1023;
    }

    while exp < -1022 {
        x *= f64::from_bits(0x0010_0000_0000_0000);
        exp += 1022;
    }

    let factor = f64::from_bits(((exp + 1023) as u64) << 52);
    x * factor
}

/// Unbiased binary exponent `floor(log2(|x|))` for positive finite normal `f64`.
#[inline]
pub(crate) fn f64_exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7FF) as i32;

    if biased == 0 {
        let scaled = x * f64::from_bits((1023 + 54) << 52);
        return (((scaled.to_bits() >> 52) & 0x7FF) as i32) - 1023 - 54;
    }

    biased - 1023
}

/// `#![no_std]` high-accuracy `log2(x)` for positive finite `x`.
#[inline]
pub(crate) fn log2_approx_exact_f64(x: f64) -> f64 {
    let exp = f64_exponent(x);
    let m = scale_pow2(x, -exp); // m in [1.0, 2.0)
    // Reduce to [sqrt(0.5), sqrt(2.0)] for rapidly convergent atanh series.
    let (adj, y) = if m >= core::f64::consts::SQRT_2 {
        (1.0_f64, m * 0.5)
    } else {
        (0.0_f64, m)
    };
    let t = (y - 1.0) / (y + 1.0);
    let t2 = t * t;
    let poly = t
        * (2.0
            + t2 * (2.0 / 3.0
                + t2 * (2.0 / 5.0
                    + t2 * (2.0 / 7.0
                        + t2 * (2.0 / 9.0 + t2 * (2.0 / 11.0 + t2 * (2.0 / 13.0)))))));

    (exp as f64) + adj + poly * core::f64::consts::LOG2_E
}

/// `#![no_std]` round-to-nearest-ties-to-away/even helper (sufficient for integer rounding of
/// values within `2^-50` of an integer and scaling shifts).
#[cfg(any(feature = "alloc", test))]
#[inline]
pub(crate) fn round_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.round()
    }
    #[cfg(not(feature = "std"))]
    {
        if x.abs() >= 4_503_599_627_370_496.0_f64 {
            return x;
        }

        if x >= 0.0 {
            ((x + 0.5) as i64) as f64
        } else {
            ((x - 0.5) as i64) as f64
        }
    }
}

/// `#![no_std]` `floor(x)` for moderate finite floats.
#[cfg(any(feature = "alloc", test))]
#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.floor()
    }
    #[cfg(not(feature = "std"))]
    {
        if x.abs() >= 4_503_599_627_370_496.0_f64 {
            return x;
        }

        let i = x as i64;
        let f = i as f64;
        if x < f { f - 1.0 } else { f }
    }
}

/// `#![no_std]` `trunc(x)` for finite floats with `|x| < 2^52`.
#[cfg(any(feature = "alloc", test))]
#[inline]
pub(crate) fn trunc_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.trunc()
    }
    #[cfg(not(feature = "std"))]
    {
        if x.abs() >= 4_503_599_627_370_496.0_f64 {
            return x;
        }

        (x as i64) as f64
    }
}

/// Multiplicative inverse `a^-1 mod m` for coprime `0 < a < m`.
fn mod_inv(a: u16, m: u16) -> u16 {
    let mut t = 0i32;
    let mut new_t = 1i32;
    let mut r = i32::from(m);
    let mut new_r = i32::from(a % m);

    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;

        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }

    if t < 0 {
        t += i32::from(m);
    }

    t as u16
}

/// Precompute the exact `log2(prod_{p=0..num_moduli} m_p)` for choosing `num_moduli`.
#[inline]
pub fn log2_modulus_product(num_moduli: usize) -> f64 {
    let mut prod = U192::ONE;

    for &m in OZAKI_MODULI.iter().take(num_moduli) {
        prod = prod.mul_u16(m);
    }

    prod.to_dd_and_log2().2
}

impl OzakiCrtPlan {
    /// Construct a complete CRT plan for `num_moduli` in `MIN_OZAKI_MODULI..=MAX_OZAKI_MODULI`.
    #[must_use]
    pub fn new(num_moduli: usize) -> Self {
        let count = num_moduli.clamp(MIN_OZAKI_MODULI, MAX_OZAKI_MODULI);
        let mut prod = U192::ONE;

        for &m in OZAKI_MODULI.iter().take(count) {
            prod = prod.mul_u16(m);
        }

        let (m_hi, m_lo, log2_m) = prod.to_dd_and_log2();
        let m_scaled_120 = scale_pow2(m_hi, -120) + scale_pow2(m_lo, -120);

        let mut plan = Self {
            num_moduli: count,
            m_hi,
            m_lo,
            m_scaled_120,
            log2_m,
            magic64: [0u64; MAX_OZAKI_MODULI],
            bias_i32: [0i64; MAX_OZAKI_MODULI],
            pow31_mod: [0i32; MAX_OZAKI_MODULI],
            pow30_mod: [0i32; MAX_OZAKI_MODULI],
            magic31: [0i32; MAX_OZAKI_MODULI],
            lut_fp120: [[0u128; 256]; MAX_OZAKI_MODULI],
        };

        for p in 0..count {
            let m = OZAKI_MODULI[p];
            let m_u64 = u64::from(m);
            let m_i64 = i64::from(m);
            let m_i32 = i32::from(m);

            plan.magic64[p] = (((1u128 << 64) + u128::from(m) - 1) / u128::from(m)) as u64;
            plan.bias_i32[p] = ((1i64 << 31) / m_i64 + 1) * m_i64;
            plan.pow31_mod[p] = ((1u64 << 31) % m_u64) as i32;
            plan.pow30_mod[p] = ((1u64 << 30) % m_u64) as i32;
            plan.magic31[p] = (((1u64 << 31) + (m_u64 / 2)) / m_u64) as i32;

            let (mp, _) = prod.div_rem_u16(m);
            let mp_mod = mp.rem_u16(m);
            let qp = mod_inv(mp_mod, m);
            let half = m_i32 / 2;

            for (r, lut_slot) in plan.lut_fp120[p]
                .iter_mut()
                .enumerate()
                .take(usize::from(m))
            {
                let prod_mod = ((r as u32) * u32::from(qp)) % u32::from(m);
                let u_centered = if m == 256 {
                    if prod_mod >= 128 {
                        (prod_mod as i32) - 256
                    } else {
                        prod_mod as i32
                    }
                } else if (prod_mod as i32) > half {
                    (prod_mod as i32) - m_i32
                } else {
                    prod_mod as i32
                };

                // Exact 120-bit fixed-point `round((u_centered / m) * 2^120)` in two's complement.
                let mag = ((u128::from(u_centered.unsigned_abs())) << 120) + u128::from(m / 2);
                let q = mag / u128::from(m);
                *lut_slot = if u_centered < 0 { q.wrapping_neg() } else { q };
            }
        }

        plan
    }

    /// Number of pairwise-coprime moduli active in this plan (`14..=20`).
    #[inline]
    #[must_use]
    pub fn num_moduli(&self) -> usize {
        self.num_moduli
    }

    /// Exact 106-bit double-double `(m_hi, m_lo)` representation of the modulus product `M`.
    #[inline]
    #[must_use]
    pub fn modulus_product_dd(&self) -> (f64, f64) {
        (self.m_hi, self.m_lo)
    }

    /// Scaled modulus product `M * 2^-120` for converting 120-bit fixed-point fractional CRT
    /// sums directly to `f64` in one multiplication.
    #[inline]
    #[must_use]
    pub fn modulus_product_scaled_120(&self) -> f64 {
        self.m_scaled_120
    }

    /// Binary logarithm `log2(M)` of the modulus product `M`.
    #[inline]
    #[must_use]
    pub fn log2_m(&self) -> f64 {
        self.log2_m
    }

    /// Lookup the 120-bit fixed-point two's-complement entry `round((u / m_p) * 2^120)` for
    /// residue `rem in 0..m_p`.
    #[inline(always)]
    #[must_use]
    pub fn lut_fp120(&self, p: usize, rem: usize) -> u128 {
        self.lut_fp120[p][rem]
    }

    /// Extract the signed 120-bit fractional CRT residue and multiply by `M * 2^-120`, avoiding
    /// soft-float `i128 -> f64` compiler-rt calls via two hardware 64-bit conversions.
    #[inline(always)]
    #[must_use]
    pub fn finalize_fp120(&self, acc: u128) -> f64 {
        const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
        let frac_i128 = ((acc << 8) as i128) >> 8;
        let mag = frac_i128.unsigned_abs();
        let hi = (mag >> 64) as u64;
        let lo = mag as u64;
        let abs_f = ((hi as f64) * TWO_POW_64 + (lo as f64)) * self.m_scaled_120;
        if frac_i128 < 0 { -abs_f } else { abs_f }
    }

    /// Fold one modulus slice `c_i32` into the 120-bit fixed-point CRT accumulator `acc`.
    pub fn fold_modulus_slice(&self, p: usize, c_i32: &[i32], acc: &mut [u128]) {
        let len = c_i32.len().min(acc.len());
        let lut = &self.lut_fp120[p];
        let m = OZAKI_MODULI[p];

        if m == 256 {
            if p == 0 {
                for idx in 0..len {
                    acc[idx] = lut[(c_i32[idx] as u32 & 255) as usize];
                }
            } else {
                for idx in 0..len {
                    acc[idx] = acc[idx].wrapping_add(lut[(c_i32[idx] as u32 & 255) as usize]);
                }
            }

            return;
        }

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: Base AArch64 NEON is always available on `aarch64`.
            unsafe {
                self.fold_modulus_slice_neon(p, &c_i32[..len], &mut acc[..len]);
            }
        }

        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        {
            let m_u64 = u64::from(m);
            let bias = self.bias_i32[p];
            let magic = u128::from(self.magic64[p]);

            if p == 0 {
                for idx in 0..len {
                    let x_pos = (i64::from(c_i32[idx]) + bias) as u64;
                    let q = ((u128::from(x_pos) * magic) >> 64) as u64;
                    let r = (x_pos - q * m_u64) as usize;
                    acc[idx] = lut[r];
                }
            } else {
                for idx in 0..len {
                    let x_pos = (i64::from(c_i32[idx]) + bias) as u64;
                    let q = ((u128::from(x_pos) * magic) >> 64) as u64;
                    let r = (x_pos - q * m_u64) as usize;
                    acc[idx] = acc[idx].wrapping_add(lut[r]);
                }
            }
        }
    }

    /// 4-wide NEON branchless Euclidean remainder + 120-bit fixed-point CRT fold for `m < 256`.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[target_feature(enable = "neon")]
    unsafe fn fold_modulus_slice_neon(&self, p: usize, c_i32: &[i32], acc: &mut [u128]) {
        use core::arch::aarch64::*;

        let len = c_i32.len();
        let lut = &self.lut_fp120[p];
        let m = i32::from(OZAKI_MODULI[p]);
        let v_m = vdupq_n_s32(m);
        let v_zero = vdupq_n_s32(0);
        let v_magic = vdupq_n_s32(self.magic31[p]);
        let src_ptr = c_i32.as_ptr();
        let acc_ptr = acc.as_mut_ptr();

        let mut i = 0usize;

        while i + 4 <= len {
            // SAFETY: `i + 4 <= len`, so `src_ptr[i..i+4]` and `acc_ptr[i..i+4]` are valid.
            // Each `r` lane is guaranteed in `0..m` (`m <= 251 < 256`) by two branchless
            // conditional adjustments below.
            unsafe {
                let v = vld1q_s32(src_ptr.add(i));
                let q = vqdmulhq_s32(v, v_magic);
                let mut r = vmlsq_s32(v, q, v_m);

                // Normalize `r` into `[0, m)` via at most two branchless adjustments.
                let lt1 = vcltq_s32(r, v_zero);
                r = vaddq_s32(r, vandq_s32(vreinterpretq_s32_u32(lt1), v_m));
                let lt2 = vcltq_s32(r, v_zero);
                r = vaddq_s32(r, vandq_s32(vreinterpretq_s32_u32(lt2), v_m));

                let ge1 = vcgeq_s32(r, v_m);
                r = vsubq_s32(r, vandq_s32(vreinterpretq_s32_u32(ge1), v_m));
                let ge2 = vcgeq_s32(r, v_m);
                r = vsubq_s32(r, vandq_s32(vreinterpretq_s32_u32(ge2), v_m));

                let r0 = vgetq_lane_s32::<0>(r) as usize;
                let r1 = vgetq_lane_s32::<1>(r) as usize;
                let r2 = vgetq_lane_s32::<2>(r) as usize;
                let r3 = vgetq_lane_s32::<3>(r) as usize;

                if p == 0 {
                    *acc_ptr.add(i) = *lut.get_unchecked(r0);
                    *acc_ptr.add(i + 1) = *lut.get_unchecked(r1);
                    *acc_ptr.add(i + 2) = *lut.get_unchecked(r2);
                    *acc_ptr.add(i + 3) = *lut.get_unchecked(r3);
                } else {
                    *acc_ptr.add(i) = (*acc_ptr.add(i)).wrapping_add(*lut.get_unchecked(r0));
                    *acc_ptr.add(i + 1) =
                        (*acc_ptr.add(i + 1)).wrapping_add(*lut.get_unchecked(r1));
                    *acc_ptr.add(i + 2) =
                        (*acc_ptr.add(i + 2)).wrapping_add(*lut.get_unchecked(r2));
                    *acc_ptr.add(i + 3) =
                        (*acc_ptr.add(i + 3)).wrapping_add(*lut.get_unchecked(r3));
                }
            }

            i += 4;
        }

        while i < len {
            let r = self.rem_i32(p, c_i32[i]);

            if p == 0 {
                acc[i] = lut[r];
            } else {
                acc[i] = acc[i].wrapping_add(lut[r]);
            }

            i += 1;
        }
    }

    /// Branchless exact Euclidean remainder `x.rem_euclid(m_p) as usize` for any `x: i32`.
    #[inline(always)]
    #[must_use]
    pub fn rem_i32(&self, p: usize, x: i32) -> usize {
        let m = OZAKI_MODULI[p];

        if m == 256 {
            return (x as u32 & 255) as usize;
        }

        let x_pos = (i64::from(x) + self.bias_i32[p]) as u64;
        let q = ((u128::from(x_pos) * u128::from(self.magic64[p])) >> 64) as u64;
        (x_pos - q * u64::from(m)) as usize
    }

    /// Centered signed residue in `[-floor(m_p/2), floor((m_p-1)/2)]` for `(hi * 2^31 + lo)`
    /// where `|hi| <= 2^30` and `0 <= lo < 2^31`.
    #[inline(always)]
    pub(crate) fn centered_mod_split(&self, p: usize, hi: i32, lo: i32) -> i8 {
        let m = OZAKI_MODULI[p];

        if m == 256 {
            return lo as i8;
        }

        let m_i32 = i32::from(m);
        let r_hi = self.rem_i32(p, hi) as i32;
        let r_lo = self.rem_i32(p, lo) as i32;
        let comb = r_hi * self.pow31_mod[p] + r_lo;
        let r = self.rem_i32(p, comb) as i32;
        let half = m_i32 >> 1;

        if r > half { (r - m_i32) as i8 } else { r as i8 }
    }

    /// Reduce a contiguous slice of `(hi, lo)` split `i64` values (`a = hi * 2^31 + lo`,
    /// `|hi| <= 2^30`, `0 <= lo < 2^31`) modulo `OZAKI_MODULI[p]` into centered `i8` residues.
    pub fn reduce_split_slice(&self, p: usize, hi: &[i32], lo: &[i32], out: &mut [i8]) {
        let len = hi.len().min(lo.len()).min(out.len());
        let m = OZAKI_MODULI[p];

        if m == 256 {
            for (dst, &v) in out[..len].iter_mut().zip(&lo[..len]) {
                *dst = v as i8;
            }

            return;
        }

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: Base AArch64 NEON is always available on `aarch64`.
            unsafe {
                self.reduce_split_slice_neon(p, &hi[..len], &lo[..len], &mut out[..len]);
            }
        }

        #[cfg(not(all(target_arch = "aarch64", not(miri))))]
        {
            for idx in 0..len {
                out[idx] = self.centered_mod_split(p, hi[idx], lo[idx]);
            }
        }
    }

    /// 16-wide NEON branchless Barrett reduction `(hi * 2^31 + lo) mod m_p` -> centered `i8`.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[target_feature(enable = "neon")]
    unsafe fn reduce_split_slice_neon(&self, p: usize, hi: &[i32], lo: &[i32], out: &mut [i8]) {
        use core::arch::aarch64::*;

        #[inline]
        #[target_feature(enable = "neon")]
        #[allow(clippy::too_many_arguments)]
        fn reduce_4(
            h: int32x4_t,
            l: int32x4_t,
            v_m: int32x4_t,
            v_half: int32x4_t,
            v_neg_half: int32x4_t,
            v_magic: int32x4_t,
            v_pow31: int32x4_t,
            v_pow30: int32x4_t,
            v_bias30: int32x4_t,
        ) -> int32x4_t {
            // Shift `lo` in `[0, 2^31)` by `-2^30` so `|l_s| <= 2^30`, matching `|h| <= 2^30`.
            let l_s = vsubq_s32(l, v_bias30);

            let qh = vqdmulhq_s32(h, v_magic);
            let rh = vmlsq_s32(h, qh, v_m);

            let ql = vqdmulhq_s32(l_s, v_magic);
            let rl = vmlsq_s32(l_s, ql, v_m);

            // comb = rh * (2^31 mod m) + rl + (2^30 mod m), |comb| < 70_000.
            let comb = vaddq_s32(vmlaq_s32(rl, rh, v_pow31), v_pow30);
            let qc = vqdmulhq_s32(comb, v_magic);
            let mut r = vmlsq_s32(comb, qc, v_m);

            // Center into `[-half, half]` via at most two branchless adjustments.
            let gt1 = vcgtq_s32(r, v_half);
            r = vsubq_s32(r, vandq_s32(vreinterpretq_s32_u32(gt1), v_m));
            let lt1 = vcltq_s32(r, v_neg_half);
            r = vaddq_s32(r, vandq_s32(vreinterpretq_s32_u32(lt1), v_m));

            let gt2 = vcgtq_s32(r, v_half);
            r = vsubq_s32(r, vandq_s32(vreinterpretq_s32_u32(gt2), v_m));
            let lt2 = vcltq_s32(r, v_neg_half);
            vaddq_s32(r, vandq_s32(vreinterpretq_s32_u32(lt2), v_m))
        }

        let len = hi.len();
        let m = i32::from(OZAKI_MODULI[p]);
        let half = m >> 1;
        let neg_half = -half;
        let v_m = vdupq_n_s32(m);
        let v_half = vdupq_n_s32(half);
        let v_neg_half = vdupq_n_s32(neg_half);
        let v_magic = vdupq_n_s32(self.magic31[p]);
        let v_pow31 = vdupq_n_s32(self.pow31_mod[p]);
        let v_pow30 = vdupq_n_s32(self.pow30_mod[p]);
        let v_bias30 = vdupq_n_s32(1 << 30);

        let hi_ptr = hi.as_ptr();
        let lo_ptr = lo.as_ptr();
        let out_ptr = out.as_mut_ptr();

        let mut i = 0usize;

        while i + 16 <= len {
            // SAFETY: `i + 16 <= len`, so all 16 elements are in bounds for `hi`, `lo`, and `out`.
            unsafe {
                let r0 = reduce_4(
                    vld1q_s32(hi_ptr.add(i)),
                    vld1q_s32(lo_ptr.add(i)),
                    v_m,
                    v_half,
                    v_neg_half,
                    v_magic,
                    v_pow31,
                    v_pow30,
                    v_bias30,
                );
                let r1 = reduce_4(
                    vld1q_s32(hi_ptr.add(i + 4)),
                    vld1q_s32(lo_ptr.add(i + 4)),
                    v_m,
                    v_half,
                    v_neg_half,
                    v_magic,
                    v_pow31,
                    v_pow30,
                    v_bias30,
                );
                let r2 = reduce_4(
                    vld1q_s32(hi_ptr.add(i + 8)),
                    vld1q_s32(lo_ptr.add(i + 8)),
                    v_m,
                    v_half,
                    v_neg_half,
                    v_magic,
                    v_pow31,
                    v_pow30,
                    v_bias30,
                );
                let r3 = reduce_4(
                    vld1q_s32(hi_ptr.add(i + 12)),
                    vld1q_s32(lo_ptr.add(i + 12)),
                    v_m,
                    v_half,
                    v_neg_half,
                    v_magic,
                    v_pow31,
                    v_pow30,
                    v_bias30,
                );

                let n01 = vcombine_s16(vmovn_s32(r0), vmovn_s32(r1));
                let n23 = vcombine_s16(vmovn_s32(r2), vmovn_s32(r3));
                let packed = vcombine_s8(vmovn_s16(n01), vmovn_s16(n23));
                vst1q_s8(out_ptr.add(i), packed);
            }

            i += 16;
        }

        while i < len {
            out[i] = self.centered_mod_split(p, hi[i], lo[i]);
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gcd(mut a: u16, mut b: u16) -> u16 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    #[test]
    fn moduli_are_pairwise_coprime_and_crt_reconstructs_exactly() {
        for (i, &mi) in OZAKI_MODULI.iter().enumerate() {
            assert!(mi <= 256);

            for &mj in &OZAKI_MODULI[(i + 1)..] {
                assert_eq!(gcd(mi, mj), 1, "moduli {mi} and {mj} are not coprime");
            }
        }

        assert!(log2_modulus_product(MIN_OZAKI_MODULI) > 106.0);

        for count in [14usize, 15, 16, 18, 20] {
            let plan = CrtPlan::new(count);
            assert!(plan.log2_m > 106.0);

            // Verify branchless `rem_i32` matches `i32::rem_euclid` across edge cases.
            for (p, &m_u16) in OZAKI_MODULI.iter().enumerate().take(count) {
                let m = i32::from(m_u16);

                for &v in &[
                    i32::MIN,
                    i32::MIN + 1,
                    -1_000_000_007,
                    -m - 1,
                    -m,
                    -m + 1,
                    -1,
                    0,
                    1,
                    m - 1,
                    m,
                    m + 1,
                    1_000_000_007,
                    i32::MAX - 1,
                    i32::MAX,
                ] {
                    assert_eq!(
                        plan.rem_i32(p, v) as i32,
                        v.rem_euclid(m),
                        "rem_i32 mismatch for m={m} v={v}"
                    );
                }
            }

            // Verify NEON & scalar `reduce_split_slice` match exact `i64::rem_euclid`.
            let samples: [i64; 19] = [
                -(1i64 << 61),
                -(1i64 << 61) + 1,
                -(1i64 << 53),
                -(1i64 << 31) - 1,
                -(1i64 << 31),
                -(1i64 << 30),
                -100_003,
                -256,
                -129,
                -128,
                -1,
                0,
                1,
                127,
                128,
                255,
                100_003,
                (1i64 << 53) - 1,
                (1i64 << 61) - 1,
            ];
            let hi: std::vec::Vec<i32> = samples.iter().map(|&v| (v >> 31) as i32).collect();
            let lo: std::vec::Vec<i32> = samples
                .iter()
                .map(|&v| (v as u64 & 0x7FFF_FFFF) as i32)
                .collect();
            let mut out = std::vec![0i8; samples.len()];

            for (p, &m_u16) in OZAKI_MODULI.iter().enumerate().take(count) {
                plan.reduce_split_slice(p, &hi, &lo, &mut out);
                let m = i64::from(m_u16);

                for (idx, &v) in samples.iter().enumerate() {
                    let expected_mod = v.rem_euclid(m);
                    let got_mod = i64::from(out[idx]).rem_euclid(m);
                    assert_eq!(
                        got_mod, expected_mod,
                        "split mod mismatch for m={m} v={v}: got {}",
                        out[idx]
                    );
                }
            }

            // Verify exact 120-bit fixed-point CRT reconstruction on large i128 integers.
            let test_vals: [i128; 7] = [
                0,
                1,
                -1,
                123_456_789_012_345_678_901_234_567_890,
                -987_654_321_098_765_432_109_876_543_210,
                1i128 << 104,
                -(1i128 << 104) + 17,
            ];

            for &val in &test_vals {
                let mut acc = 0u128;

                for (p, &m_u16) in OZAKI_MODULI.iter().enumerate().take(count) {
                    let m = i128::from(m_u16);
                    let r = val.rem_euclid(m) as usize;
                    acc = acc.wrapping_add(plan.lut_fp120(p, r));
                }

                let recon = plan.finalize_fp120(acc);
                let exact = val as f64;
                let abs_err = (recon - exact).abs();
                let bound = (1e-15 * exact.abs()).max(1e-34 * plan.m_hi);
                assert!(
                    abs_err <= bound,
                    "CRT reconstruction failed for count={count}, val={val}: got={recon:e} exact={exact:e} abs_err={abs_err:e} bound={bound:e}"
                );
            }
        }
    }
}
