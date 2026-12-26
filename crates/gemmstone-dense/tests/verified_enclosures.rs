//! Rigorous oracle verification tests for dense Rump `verifylss` / Krawczyk linear and
//! eigenvalue enclosures.
#![forbid(unsafe_code)]

use broomstick_interval::Interval;
use gemmstone_dense::verified::{
    VerifiedOptions, verify_eigenpair, verify_general_eigenvalues, verify_linear_system,
    verify_linear_system_interval, verify_linear_system_with_options, verify_symmetric_eigen,
};
use gemmstone_dense::{Col, HermitianEigen, Mat, MatrixView, Side, SolveError, VectorView};
use std::cmp::Ordering;

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

fn lcm_1_to(k: usize) -> u128 {
    let mut acc = 1u128;

    for v in 2..=(k as u128) {
        acc = (acc / gcd_u128(acc, v)) * v;
    }

    acc
}

fn binom_u128(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    let mut num = 1u128;

    for i in 0..k {
        num = num * ((n - i) as u128) / ((i + 1) as u128);
    }

    num
}

/// Compare an exact finite `f64` against an exact rational `num / den` (`den > 0`) with
/// infinite precision and zero floating-point rounding.
fn cmp_f64_rational(f: f64, num: i128, den: u128) -> Ordering {
    assert!(f.is_finite());
    assert!(den > 0);

    if f == 0.0 {
        return 0i128.cmp(&num);
    }

    let f_neg = f.is_sign_negative();
    let r_neg = num < 0;

    if f_neg && !r_neg {
        return Ordering::Less;
    }

    if !f_neg && r_neg {
        return Ordering::Greater;
    }

    let bits = f.abs().to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    let (sig, exp): (u128, i32) = if raw_exp == 0 {
        (u128::from(frac), -1074)
    } else {
        (u128::from((1u64 << 52) | frac), raw_exp - 1023 - 52)
    };

    let num_abs = num.unsigned_abs();
    let lhs = sig
        .checked_mul(den)
        .expect("significand * denominator fits in u128");

    let mag_ord = if exp == 0 {
        lhs.cmp(&num_abs)
    } else if exp > 0 {
        let shift = exp as u32;

        if shift >= 128 || lhs > (u128::MAX >> shift) {
            Ordering::Greater
        } else {
            (lhs << shift).cmp(&num_abs)
        }
    } else {
        let shift = (-exp) as u32;

        if shift >= 128 || num_abs > (u128::MAX >> shift) {
            Ordering::Less
        } else {
            lhs.cmp(&(num_abs << shift))
        }
    };

    if f_neg { mag_ord.reverse() } else { mag_ord }
}

fn interval_contains_rational(iv: Interval<f64>, num: i128, den: u128) -> bool {
    let Some((lo, hi)) = iv.bounds() else {
        return false;
    };

    cmp_f64_rational(lo, num, den) != Ordering::Greater
        && cmp_f64_rational(hi, num, den) != Ordering::Less
}

/// Minimal exact signed big integer used purely as an independent formal Sturm oracle for
/// Wilkinson `W_21^+` eigenvalues (zero floating-point rounding).
#[derive(Clone, Debug, PartialEq, Eq)]
struct BigInt {
    neg: bool,
    limbs: Vec<u64>, // little-endian base 2^64, no trailing zeros
}

impl BigInt {
    fn from_i64(v: i64) -> Self {
        if v == 0 {
            Self {
                neg: false,
                limbs: Vec::new(),
            }
        } else {
            Self {
                neg: v < 0,
                limbs: vec![v.unsigned_abs()],
            }
        }
    }

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self {
                neg: false,
                limbs: Vec::new(),
            }
        } else {
            Self {
                neg: false,
                limbs: vec![v],
            }
        }
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }

        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    fn sign(&self) -> i8 {
        if self.limbs.is_empty() {
            0
        } else if self.neg {
            -1
        } else {
            1
        }
    }

    fn neg_val(&self) -> Self {
        let mut out = self.clone();

        if !out.limbs.is_empty() {
            out.neg = !out.neg;
        }

        out
    }

    fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
        if a.len() != b.len() {
            return a.len().cmp(&b.len());
        }

        for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
            if x != y {
                return x.cmp(&y);
            }
        }

        Ordering::Equal
    }

    fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        let len = a.len().max(b.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u128;

        for i in 0..len {
            let av = u128::from(*a.get(i).unwrap_or(&0));
            let bv = u128::from(*b.get(i).unwrap_or(&0));
            let sum = av + bv + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }

        if carry != 0 {
            out.push(carry as u64);
        }

        out
    }

    fn sub_mag(big: &[u64], small: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(big.len());
        let mut borrow = 0u128;

        for (i, &big_limb) in big.iter().enumerate() {
            let av = u128::from(big_limb);
            let bv = u128::from(*small.get(i).unwrap_or(&0)) + borrow;

            if av >= bv {
                out.push((av - bv) as u64);
                borrow = 0;
            } else {
                out.push(((1u128 << 64) + av - bv) as u64);
                borrow = 1;
            }
        }

        out
    }

    fn add(&self, rhs: &Self) -> Self {
        let mut out = if self.neg == rhs.neg {
            Self {
                neg: self.neg,
                limbs: Self::add_mag(&self.limbs, &rhs.limbs),
            }
        } else {
            match Self::cmp_mag(&self.limbs, &rhs.limbs) {
                Ordering::Equal => Self::from_i64(0),
                Ordering::Greater => Self {
                    neg: self.neg,
                    limbs: Self::sub_mag(&self.limbs, &rhs.limbs),
                },
                Ordering::Less => Self {
                    neg: rhs.neg,
                    limbs: Self::sub_mag(&rhs.limbs, &self.limbs),
                },
            }
        };

        out.normalize();
        out
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg_val())
    }

    fn mul(&self, rhs: &Self) -> Self {
        if self.limbs.is_empty() || rhs.limbs.is_empty() {
            return Self::from_i64(0);
        }

        let mut out = vec![0u64; self.limbs.len() + rhs.limbs.len()];

        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;

            for (j, &b) in rhs.limbs.iter().enumerate() {
                let prod = u128::from(a) * u128::from(b) + u128::from(out[i + j]) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }

            out[i + rhs.limbs.len()] = carry as u64;
        }

        let mut res = Self {
            neg: self.neg ^ rhs.neg,
            limbs: out,
        };
        res.normalize();
        res
    }

    fn shl(&self, bits: usize) -> Self {
        if self.limbs.is_empty() || bits == 0 {
            return self.clone();
        }

        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; word_shift + self.limbs.len() + usize::from(bit_shift != 0)];
        let mut carry = 0u64;

        for (i, &limb) in self.limbs.iter().enumerate() {
            if bit_shift == 0 {
                out[word_shift + i] = limb;
            } else {
                out[word_shift + i] = (limb << bit_shift) | carry;
                carry = limb >> (64 - bit_shift);
            }
        }

        if bit_shift != 0 && carry != 0 {
            out[word_shift + self.limbs.len()] = carry;
        }

        let mut res = Self {
            neg: self.neg,
            limbs: out,
        };
        res.normalize();
        res
    }
}

/// Exact number of eigenvalues of a symmetric tridiagonal integer matrix with unit off-diagonals
/// strictly less than `mu` (`count_lt`) and less than or equal to `mu` (`count_le`), computed
/// with zero rounding error via exact multi-precision Sturm polynomials.
fn exact_sturm_counts_unit_tridiag(diag: &[i64], mu: f64) -> (usize, usize) {
    assert!(mu.is_finite());

    let (m_big, s): (BigInt, usize) = if mu == 0.0 {
        (BigInt::from_i64(0), 0)
    } else {
        let bits = mu.abs().to_bits();
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (sig, exp) = if raw_exp == 0 {
            (frac, -1074i32)
        } else {
            ((1u64 << 52) | frac, raw_exp - 1023 - 52)
        };
        let mut val = BigInt::from_u64(sig);

        if mu.is_sign_negative() {
            val = val.neg_val();
        }

        if exp >= 0 {
            (val.shl(exp as usize), 0)
        } else {
            (val, (-exp) as usize)
        }
    };

    // Scaled exact integer Sturm polynomials Q_k = 2^(k*s) * det(T_k - mu * I).
    let mut q_prev2 = BigInt::from_i64(1);
    let mut q_prev1 = BigInt::from_i64(diag[0]).shl(s).sub(&m_big);
    let mut signs = Vec::with_capacity(diag.len() + 1);
    signs.push(q_prev2.sign());
    signs.push(q_prev1.sign());

    for &d_k in &diag[1..] {
        let coeff = BigInt::from_i64(d_k).shl(s).sub(&m_big);
        let term1 = coeff.mul(&q_prev1);
        let term2 = q_prev2.shl(2 * s);
        let q_cur = term1.sub(&term2);
        signs.push(q_cur.sign());
        q_prev2 = q_prev1;
        q_prev1 = q_cur;
    }

    // Standard Sturm sign-change count on an unreduced tridiagonal matrix (all e_k = 1 != 0):
    // for interior zeros (p_{k-1} * p_{k+1} < 0 always), skipping zeros gives exact count < mu.
    // If p_n(mu) == 0, mu itself is a simple eigenvalue, so count_le = count_lt + 1.
    let mut changes = 0usize;
    let mut last_nonzero = 0i8;

    for &sgn in &signs[..diag.len()] {
        if sgn != 0 {
            if last_nonzero != 0 && sgn != last_nonzero {
                changes += 1;
            }

            last_nonzero = sgn;
        }
    }

    let last_sign = signs[diag.len()];

    if last_sign == 0 {
        (changes, changes + 1)
    } else {
        if last_nonzero != 0 && last_sign != last_nonzero {
            changes += 1;
        }

        (changes, changes)
    }
}

fn build_scaled_hilbert(n: usize) -> (Mat<f64>, u128) {
    let scale = lcm_1_to(2 * n - 1);
    assert!(scale <= (1u128 << 53), "scale must be exact in f64");

    let mut h = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let denom = (i + j + 1) as u128;
            assert_eq!(scale % denom, 0);
            let entry = scale / denom;
            assert!(entry <= (1u128 << 53));
            h[(i, j)] = entry as f64;
        }
    }

    (h, scale)
}

#[test]
fn hilbert_exact_integer_and_rational_oracles() {
    for &n in &[4usize, 6, 8, 10, 11, 12] {
        // Arrange: exact integer-scaled Hilbert matrix H_n^int = L_n * H_n.
        let (h, scale) = build_scaled_hilbert(n);

        // Case A: exact all-ones solution x* = [1, ..., 1]^T with exact integer RHS.
        let mut b_ones = Col::<f64>::zeros(n);

        for i in 0..n {
            let mut row_sum = 0u128;

            for j in 0..n {
                row_sum += scale / ((i + j + 1) as u128);
            }

            assert!(row_sum <= (1u128 << 53), "RHS must be exact in f64");
            b_ones[i] = row_sum as f64;
        }

        // Act
        let sol_ones = verify_linear_system(h.view(), b_ones.view())
            .unwrap_or_else(|e| panic!("verifylss failed on H_{n} (all-ones): {e:?}"));

        // Assert
        let exact_ones = vec![1.0_f64; n];
        assert!(
            sol_ones.contains_point(&exact_ones),
            "H_{n} enclosure missed exact all-ones solution"
        );
        assert!(
            sol_ones.contraction_norm_inf < 1.0,
            "H_{n} contraction norm = {}",
            sol_ones.contraction_norm_inf
        );
        assert!(
            sol_ones.max_relative_radius < 1e-10,
            "H_{n} relative radius too wide: {}",
            sol_ones.max_relative_radius
        );

        // Case B: exact analytical rational solution to H_n^int * x = e_0 (first column of H_n^-1 / L_n).
        let mut e0 = Col::<f64>::zeros(n);
        e0[0] = 1.0;

        // Act
        let sol_e0 = verify_linear_system(h.view(), e0.view())
            .unwrap_or_else(|e| panic!("verifylss failed on H_{n} (e_0): {e:?}"));

        // Assert exact infinite-precision rational containment for every coordinate.
        for (i, &enc) in sol_e0.enclosures.iter().enumerate().take(n) {
            let mag = ((i + 1) as u128) * binom_u128(n + i, i + 1) * binom_u128(n, i + 1);
            let num: i128 = if i % 2 == 0 {
                i128::try_from(mag).expect("exact numerator fits in i128")
            } else {
                -i128::try_from(mag).expect("exact numerator fits in i128")
            };

            assert!(
                interval_contains_rational(enc, num, scale),
                "H_{n} coord {i} enclosure {enc} does not contain exact rational {num}/{scale}"
            );
        }

        assert!(
            sol_e0.max_relative_radius < 1e-10,
            "H_{n} (e_0) relative radius too wide: {}",
            sol_e0.max_relative_radius
        );
    }
}

#[test]
fn interval_matrix_system_encloses_50_concrete_samples() {
    // Arrange: 6x6 well-conditioned interval matrix [A] and interval RHS [b].
    let n = 6usize;
    let delta_a = 1e-4_f64;
    let delta_b = 1e-3_f64;

    let mut a_mid = vec![0.0_f64; n * n];
    let mut b_mid = vec![0.0_f64; n];

    for i in 0..n {
        b_mid[i] = (i as f64 + 1.0) * 1.5 - 3.0;

        for j in 0..n {
            a_mid[i * n + j] = if i == j {
                8.0 + (i as f64)
            } else {
                1.0 / ((i.abs_diff(j) + 1) as f64)
            };
        }
    }

    let a_iv_data: Vec<Interval<f64>> = a_mid
        .iter()
        .map(|&v| Interval::from_bounds(v - delta_a, v + delta_a).unwrap())
        .collect();
    let b_iv_data: Vec<Interval<f64>> = b_mid
        .iter()
        .map(|&v| Interval::from_bounds(v - delta_b, v + delta_b).unwrap())
        .collect();

    let a_iv_view = MatrixView::from_row_major(&a_iv_data, n, n).unwrap();
    let b_iv_view = VectorView::from_slice(&b_iv_data);

    // Act
    let sol = verify_linear_system_interval(a_iv_view, b_iv_view, VerifiedOptions::default())
        .expect("interval system verification should succeed");

    // Assert: 50 extreme/corner and deterministic pseudo-random matrices A ∈ [A], b ∈ [b].
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state
    };

    for sample in 0..50usize {
        let mut a_sample = Mat::<f64>::zeros(n, n);
        let mut b_sample = Col::<f64>::zeros(n);

        for i in 0..n {
            let b_iv = b_iv_data[i];
            b_sample[i] = match sample {
                0 => b_iv.lower().unwrap(),
                1 => b_iv.upper().unwrap(),
                2 => b_iv.midpoint().unwrap(),
                _ => {
                    let r = next_u64();

                    if (r & 1) == 0 {
                        b_iv.lower().unwrap()
                    } else {
                        b_iv.upper().unwrap()
                    }
                }
            };

            for j in 0..n {
                let a_iv = a_iv_data[i * n + j];
                a_sample[(i, j)] = match sample {
                    0 => a_iv.lower().unwrap(),
                    1 => a_iv.upper().unwrap(),
                    2 => a_iv.midpoint().unwrap(),
                    _ => {
                        let r = next_u64();

                        if (r & 3) == 0 {
                            a_iv.midpoint().unwrap()
                        } else if (r & 1) == 0 {
                            a_iv.lower().unwrap()
                        } else {
                            a_iv.upper().unwrap()
                        }
                    }
                };
            }
        }

        let concrete = verify_linear_system(a_sample.view(), b_sample.view())
            .expect("every concrete sample matrix inside [A] must be certified nonsingular");

        for i in 0..n {
            assert!(
                concrete.enclosures[i].is_subset_of(sol.enclosures[i]),
                "sample {sample} coord {i}: concrete {} not inside interval enclosure {}",
                concrete.enclosures[i],
                sol.enclosures[i]
            );
        }
    }

    // Also verify an interval matrix containing a singular matrix is rejected.
    let singular_iv_data = [
        Interval::from_bounds(-1.0, 1.0).unwrap(),
        Interval::point(0.0).unwrap(),
        Interval::point(0.0).unwrap(),
        Interval::point(1.0).unwrap(),
    ];
    let rhs_iv = [Interval::point(1.0).unwrap(), Interval::point(1.0).unwrap()];
    let bad = verify_linear_system_interval(
        MatrixView::from_row_major(&singular_iv_data, 2, 2).unwrap(),
        VectorView::from_slice(&rhs_iv),
        VerifiedOptions::default(),
    );
    assert!(
        bad.is_err(),
        "interval matrix containing singular matrix must fail"
    );
}

#[test]
fn wilkinson_w21_plus_certified_spectrum_and_eigenpairs() {
    // Arrange: exact 21x21 Wilkinson W_21^+ tridiagonal matrix.
    let n = 21usize;
    let diag_i64: Vec<i64> = (0..n).map(|i| (i as i64 - 10).abs()).collect();
    let mut w21 = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        w21[(i, i)] = diag_i64[i] as f64;

        if i + 1 < n {
            w21[(i, i + 1)] = 1.0;
            w21[(i + 1, i)] = 1.0;
        }
    }

    // Act
    let spec = verify_symmetric_eigen(w21.view())
        .expect("verify_symmetric_eigen must succeed on Wilkinson W_21^+");

    // Assert: formally prove λ_k ∈ [lo_k, hi_k] for ALL 21 eigenvalues via exact integer Sturm.
    assert_eq!(spec.eigenvalues.len(), n);
    assert!(
        spec.max_radius < 1e-11,
        "W_21^+ max_radius too large: {}",
        spec.max_radius
    );

    for (k, &iv) in spec.eigenvalues.iter().enumerate() {
        let (lo, hi) = iv.bounds().expect("bounded eigenvalue enclosure");
        let (lt_lo, _) = exact_sturm_counts_unit_tridiag(&diag_i64, lo);
        let (_, le_hi) = exact_sturm_counts_unit_tridiag(&diag_i64, hi);

        assert!(
            lt_lo <= k,
            "W_21^+ eigenvalue {k}: lower bound {lo} is too high (already {lt_lo} eigenvalues < lo)"
        );
        assert!(
            le_hi > k,
            "W_21^+ eigenvalue {k}: upper bound {hi} is too low (only {le_hi} eigenvalues <= hi)"
        );
    }

    // Cross-check against exact nearest-f64 reference values of W_21^+ (independently verified by
    // 120-bit rational Sturm bisection: λ_0 = -1.1254415221199842222987745...,
    // λ_1 = 0.2538058170966781677100907..., λ_19 = 10.7461941829033218322899092...,
    // λ_20 = 10.7461941829033934318574612...).
    assert!(spec.eigenvalues[0].contains(-1.125_441_522_119_984_3));
    assert!(spec.eigenvalues[1].contains(0.253_805_817_096_678_15));
    assert!(spec.eigenvalues[19].contains(10.746_194_182_903_322));
    assert!(spec.eigenvalues[20].contains(10.746_194_182_903_393));

    // Also test direct verify_eigenpair on well-separated eigenvalues λ_0, λ_1, λ_2.
    let approx = HermitianEigen::new(w21.view(), Side::Lower).unwrap();

    for &k in &[0usize, 1, 2] {
        let col_vec: Vec<f64> = (0..n).map(|r| approx.eigenvectors()[(r, k)]).collect();
        let pair = verify_eigenpair(
            w21.view(),
            approx.eigenvalues()[k],
            VectorView::from_slice(&col_vec),
            VerifiedOptions::default(),
        )
        .unwrap_or_else(|e| panic!("verify_eigenpair failed on W_21^+ mode {k}: {e:?}"));

        let width = pair.eigenvalue.width().unwrap();
        assert!(
            width < 1e-13,
            "W_21^+ mode {k} eigenpair width too wide: {width}"
        );

        let (lo, hi) = pair.eigenvalue.bounds().unwrap();
        let (lt_lo, _) = exact_sturm_counts_unit_tridiag(&diag_i64, lo);
        let (_, le_hi) = exact_sturm_counts_unit_tridiag(&diag_i64, hi);
        assert!(lt_lo <= k && le_hi > k);
    }
}

#[test]
fn symmetric_repeated_eigenvalues_certified_and_simple_eigenpair_rejected() {
    // Arrange: exact orthogonal similarity of diag(-2, 3, 3, 3) via Hadamard/2.
    let h = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    let d = [-2.0, 3.0, 3.0, 3.0];
    let mut a = Mat::<f64>::zeros(4, 4);

    for i in 0..4 {
        for j in 0..4 {
            let mut sum = 0.0;

            for k in 0..4 {
                sum += h[i][k] * d[k] * h[j][k];
            }

            a[(i, j)] = sum;
        }
    }

    // Act
    let spec = verify_symmetric_eigen(a.view()).expect("symmetric spectrum must certify multiples");

    // Assert
    assert!(spec.eigenvalues[0].contains(-2.0));
    assert!(spec.eigenvalues[1].contains(3.0));
    assert!(spec.eigenvalues[2].contains(3.0));
    assert!(spec.eigenvalues[3].contains(3.0));

    // verify_eigenpair MUST reject the multiplicity-3 eigenvalue 3.0 as non-simple.
    let v_mult = [0.5, -0.5, 0.5, -0.5];
    let err = verify_eigenpair(
        a.view(),
        3.0,
        VectorView::from_slice(&v_mult),
        VerifiedOptions::default(),
    );
    assert!(
        err.is_err(),
        "verify_eigenpair must reject multiple eigenvalue"
    );
}

#[test]
fn general_nonsymmetric_companion_and_complex_spectra() {
    // Arrange 1: companion matrix of (x - 1)(x - 2)(x - 3)(x - 4) = x^4 - 10 x^3 + 35 x^2 - 50 x + 24.
    let mut comp = Mat::<f64>::zeros(4, 4);
    comp[(0, 1)] = 1.0;
    comp[(1, 2)] = 1.0;
    comp[(2, 3)] = 1.0;
    comp[(3, 0)] = -24.0;
    comp[(3, 1)] = 50.0;
    comp[(3, 2)] = -35.0;
    comp[(3, 3)] = 10.0;

    // Act 1
    let comp_spec = verify_general_eigenvalues(comp.view())
        .expect("verify_general_eigenvalues should certify companion matrix");

    // Assert 1
    assert_eq!(comp_spec.disks.len(), 4);
    assert!(
        comp_spec.max_radius < 1e-10,
        "companion max_radius = {}",
        comp_spec.max_radius
    );

    for &root in &[1.0_f64, 2.0, 3.0, 4.0] {
        assert!(
            comp_spec.contains_point(root, 0.0),
            "companion spectrum missed exact root {root}"
        );

        let v = [1.0, root, root * root, root * root * root];
        let pair = verify_eigenpair(
            comp.view(),
            root + 1e-7,
            VectorView::from_slice(&v),
            VerifiedOptions::default(),
        )
        .unwrap_or_else(|e| panic!("verify_eigenpair failed for companion root {root}: {e:?}"));

        assert!(pair.eigenvalue.contains(root));
        assert!(pair.eigenvalue.width().unwrap() < 1e-13);
    }

    // Arrange 2: exact integer similarity of complex-conjugate + real blocks:
    // eigenvalues {1 ± 2i, -3 ± 4i, 5}.
    let s = [
        [1.0, 1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ];
    let s_inv = [
        [1.0, -1.0, 1.0, -1.0, 0.0],
        [0.0, 1.0, -1.0, 1.0, -1.0],
        [0.0, 0.0, 1.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, -1.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ];
    let block = [
        [1.0, -2.0, 0.0, 0.0, 0.0],
        [2.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -3.0, 4.0, 0.0],
        [0.0, 0.0, -4.0, -3.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 5.0],
    ];

    let mut sb = [[0.0_f64; 5]; 5];

    for i in 0..5 {
        for j in 0..5 {
            for k in 0..5 {
                sb[i][j] += s[i][k] * block[k][j];
            }
        }
    }

    let mut coupled = Mat::<f64>::zeros(5, 5);

    for i in 0..5 {
        for j in 0..5 {
            let mut sum = 0.0;

            for k in 0..5 {
                sum += sb[i][k] * s_inv[k][j];
            }

            coupled[(i, j)] = sum;
        }
    }

    // Act 2
    let coupled_spec = verify_general_eigenvalues(coupled.view())
        .expect("verify_general_eigenvalues should certify complex-conjugate spectrum");

    // Assert 2
    assert_eq!(coupled_spec.disks.len(), 5);
    assert!(
        coupled_spec.max_radius < 1e-11,
        "coupled max_radius = {}",
        coupled_spec.max_radius
    );

    for &(re, im) in &[
        (1.0, 2.0),
        (1.0, -2.0),
        (-3.0, 4.0),
        (-3.0, -4.0),
        (5.0, 0.0),
    ] {
        assert!(
            coupled_spec.contains_point(re, im),
            "coupled spectrum missed exact eigenvalue {re} + {im}i; disks = {:?}",
            coupled_spec.disks
        );
    }

    // Real eigenpair λ = 5 has exact eigenvector S * e_4 = [1, 0, 0, 1, 1]^T.
    let v5 = [1.0, 0.0, 0.0, 1.0, 1.0];
    let pair5 = verify_eigenpair(
        coupled.view(),
        5.0 + 1e-6,
        VectorView::from_slice(&v5),
        VerifiedOptions::default(),
    )
    .expect("simple real eigenpair λ = 5 should certify");
    assert!(pair5.eigenvalue.contains(5.0));
    assert!(pair5.eigenvalue.width().unwrap() < 1e-13);

    // Arrange 3: defective Jordan block (eigenvalues 3, 3, -2) under unimodular shear.
    let mut jordan = Mat::<f64>::zeros(3, 3);
    // S = [[1, 1, 0], [0, 1, 1], [0, 0, 1]], S^-1 = [[1, -1, 1], [0, 1, -1], [0, 0, 1]]
    let sj = [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]];
    let sj_inv = [[1.0, -1.0, 1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]];
    let jmat = [[3.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, -2.0]];

    for i in 0..3 {
        for j in 0..3 {
            let mut sum = 0.0;

            for k in 0..3 {
                for l in 0..3 {
                    sum += sj[i][k] * jmat[k][l] * sj_inv[l][j];
                }
            }

            jordan[(i, j)] = sum;
        }
    }

    // Act 3 & Assert 3
    let j_spec = verify_general_eigenvalues(jordan.view())
        .expect("verify_general_eigenvalues must still certify defective Jordan block");
    assert!(j_spec.contains_point(3.0, 0.0));
    assert!(j_spec.contains_point(-2.0, 0.0));

    let v_defective = [1.0, 0.0, 0.0];
    assert!(
        verify_eigenpair(
            jordan.view(),
            3.0,
            VectorView::from_slice(&v_defective),
            VerifiedOptions::default()
        )
        .is_err(),
        "verify_eigenpair must reject defective Jordan eigenvalue"
    );
}

#[test]
fn singular_rank_deficient_and_invalid_inputs_rejected() {
    // Exact singular matrix with nontrivial nullspace [1, -2, 1, 0]^T.
    let mut singular = Mat::<f64>::zeros(4, 4);
    let rows = [
        [1.0, 1.0, 1.0, 2.0],
        [2.0, 3.0, 4.0, 5.0],
        [3.0, 4.0, 5.0, 7.0], // row 0 + row 1
        [1.0, -1.0, -3.0, 4.0],
    ];

    for i in 0..4 {
        for j in 0..4 {
            singular[(i, j)] = rows[i][j];
        }
    }

    let b = Col::from_slice(&[1.0, 2.0, 3.0, 4.0]);

    assert!(
        verify_linear_system(singular.view(), b.view()).is_err(),
        "exact singular matrix must return Err"
    );

    // Rank-1 outer product matrix.
    let mut rank1 = Mat::<f64>::zeros(4, 4);

    for i in 0..4 {
        for j in 0..4 {
            rank1[(i, j)] = ((i + 1) * (j + 2)) as f64;
        }
    }

    assert!(
        verify_linear_system(rank1.view(), b.view()).is_err(),
        "rank-1 matrix must return Err"
    );

    // Non-square, dimension mismatch, NaN, and invalid options.
    let rect = Mat::<f64>::zeros(2, 3);
    assert_eq!(
        verify_linear_system(rect.view(), Col::from_slice(&[1.0, 2.0]).view()),
        Err(SolveError::NonSquare)
    );

    let eye = Mat::<f64>::identity(3);
    assert!(matches!(
        verify_linear_system(eye.view(), Col::from_slice(&[1.0, 2.0]).view()),
        Err(SolveError::DimensionMismatch { .. })
    ));

    let mut nan_mat = Mat::<f64>::identity(2);
    nan_mat[(0, 1)] = f64::NAN;
    assert_eq!(
        verify_linear_system(nan_mat.view(), Col::from_slice(&[1.0, 2.0]).view()),
        Err(SolveError::NonFinite)
    );

    let bad_opts = VerifiedOptions {
        max_krawczyk_iters: 0,
        ..VerifiedOptions::default()
    };
    assert!(matches!(
        verify_linear_system_with_options(
            eye.view(),
            Col::from_slice(&[1.0, 2.0, 3.0]).view(),
            bad_opts
        ),
        Err(SolveError::InvalidOption { .. })
    ));

    // Asymmetric matrix rejected by verify_symmetric_eigen.
    let mut asym = Mat::<f64>::identity(2);
    asym[(0, 1)] = 1.0;
    asym[(1, 0)] = 2.0;
    assert_eq!(
        verify_symmetric_eigen(asym.view()),
        Err(SolveError::NotHermitian)
    );
}
