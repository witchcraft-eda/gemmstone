use super::{
    Cholesky, CholeskyDowndateOptions, apply_rot_pair_slice, dot_conj_left_slice, vec_norm_sq,
};
use crate::{ConjTrans, Side, SolveError};
use gemmstone_core::{
    Arithmetic, Elementary, Float, KernelScalar, LANE_ALIGN, MatrixView, One, Scratch, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_kernels::Accum;

impl<T: KernelScalar> Cholesky<T> {
    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) using the
    /// backward-stable LINPACK `dchdd` / Stewart–Björck–Park orthogonal Givens algorithm with
    /// strict positive-definiteness enforcement.
    ///
    /// This operation is strictly atomic: if `A − α v vᴴ` is not positive definite, `self` is
    /// left completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, allocation fails, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
    ) -> Result<(), SolveError> {
        self.rank1_downdate_with_options(v, alpha, CholeskyDowndateOptions::default())
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) using
    /// caller-provided `scratch` with **zero heap allocations**.
    ///
    /// Size `scratch` via [`Cholesky::rank1_downdate_scratch_req`]. This operation is strictly
    /// atomic: if validation, scratch sizing, or positive definiteness fails, `self` is left
    /// completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, `scratch` is insufficient, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate_with_scratch<'s>(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.rank1_downdate_with_options_and_scratch(
            v,
            alpha,
            CholeskyDowndateOptions::default(),
            scratch,
        )
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) with
    /// explicit [`CholeskyDowndateOptions`] controlling diagonal floor and roundoff jitter.
    ///
    /// This operation is strictly atomic: if validation fails or `A − α v vᴴ` is not positive
    /// definite, `self` is left completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` or any option is invalid,
    /// `v` contains a non-finite entry, allocation fails, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate_with_options(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
        opts: CholeskyDowndateOptions,
    ) -> Result<(), SolveError> {
        self.rank1_downdate_with_options_and_scratch(v, alpha, opts, &mut crate::owned::scratch())
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky downdate `A ← A − α v vᴴ` (`α ≥ 0`) with
    /// explicit [`CholeskyDowndateOptions`] and caller-provided `scratch` with **zero heap
    /// allocations**.
    ///
    /// Size `scratch` via [`Cholesky::rank1_downdate_scratch_req`]. This operation is strictly
    /// atomic: if validation, scratch sizing, or positive definiteness fails, `self` is left
    /// completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` or any option is invalid,
    /// `v` contains a non-finite entry, `scratch` is insufficient, or `A − α v vᴴ` fails positive
    /// definiteness.
    pub fn rank1_downdate_with_options_and_scratch<'s>(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
        opts: CholeskyDowndateOptions,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        let n = self.dim;

        if v.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (v.len(), 1),
            });
        }

        if !alpha.is_finite() || alpha < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "alpha",
                requirement: "finite and nonnegative",
            });
        }

        let min_diag = match opts.min_diag_abs {
            Some(val) => {
                if !val.is_finite() || val < 0.0 {
                    return Err(SolveError::InvalidOption {
                        name: "min_diag_abs",
                        requirement: "finite and nonnegative",
                    });
                }

                let casted = T::Real::from_f64(val);

                if !casted.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "min_diag_abs",
                        requirement: "finite and nonnegative",
                    });
                }

                casted
            }
            None => T::Real::MIN_POSITIVE,
        };

        let jitter = match opts.jitter {
            Some(val) => {
                if !val.is_finite() || val < 0.0 {
                    return Err(SolveError::InvalidOption {
                        name: "jitter",
                        requirement: "finite and nonnegative",
                    });
                }

                let casted = T::Real::from_f64(val);

                if !casted.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "jitter",
                        requirement: "finite and nonnegative",
                    });
                }

                Some(casted)
            }
            None => None,
        };

        for i in 0..n {
            if !v[i].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::rank1_downdate_scratch_req(n))?;

        if n == 0 {
            return Ok(());
        }

        if alpha == T::Real::ZERO {
            if opts.min_diag_abs.is_some() {
                let factors = self.factors();

                for k in 0..n {
                    if factors[(k, k)].real() < min_diag {
                        return Err(SolveError::not_positive_definite(k));
                    }
                }
            }

            return Ok(());
        }

        let sqrt_alpha = alpha.sqrt();
        let (mut p, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        for i in 0..n {
            let scaled = v[i].scale(sqrt_alpha);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            p[i] = scaled;
        }

        // Step 1: Solve L p = w (Lower) or U^H p = w (Upper) without mutating `self`.
        match self.side {
            Side::Lower => solve_lower_vec_downdate(self.factors(), &mut p)?,
            Side::Upper => solve_upper_conj_trans_vec_downdate(self.factors(), &mut p)?,
        }

        // Step 2: Check `rho_sq = 1 - ||p||_2^2` and validate all new diagonals BEFORE mutating `self`.
        let norm_p_sq = vec_norm_sq(&p);
        let raw_rho_sq = T::Real::ONE - norm_p_sq;

        let mut rho_sq = if raw_rho_sq > T::Real::ZERO {
            raw_rho_sq
        } else if let Some(j) = jitter
            && j > T::Real::ZERO
            && raw_rho_sq + j > T::Real::ZERO
        {
            j
        } else {
            return Err(SolveError::not_positive_definite(downdate_failing_pivot(
                &p,
            )));
        };

        let (mut cs, stack) = stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut sn, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let diag_ok =
            build_downdate_rotations(self.factors(), &p, rho_sq, min_diag, &mut cs, &mut sn);

        if let Err(pivot) = diag_ok {
            if let Some(j) = jitter
                && j > T::Real::ZERO
                && raw_rho_sq < j
                && raw_rho_sq + j > T::Real::ZERO
            {
                rho_sq = j;

                if let Err(retry_pivot) =
                    build_downdate_rotations(self.factors(), &p, rho_sq, min_diag, &mut cs, &mut sn)
                {
                    return Err(SolveError::not_positive_definite(retry_pivot));
                }
            } else {
                return Err(SolveError::not_positive_definite(pivot));
            }
        }

        // Step 3: Apply the backward orthogonal Givens sweep in place.
        let side = self.side;

        match side {
            Side::Lower => {
                let (mut z, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
                let mut factors = self.factors_mut();

                if factors.layout().row_stride() == 1 {
                    let mut rem = n;

                    while rem >= 4 {
                        let k0 = rem - 4;
                        let (_, tail) = factors.reborrow().split_at_columns(k0)?;
                        let (mut m0, tail) = tail.split_at_columns(1)?;
                        let (mut m1, tail) = tail.split_at_columns(1)?;
                        let (mut m2, tail) = tail.split_at_columns(1)?;
                        let (mut m3, _) = tail.split_at_columns(1)?;

                        let mut v0 = m0.column_mut(0)?;
                        let mut v1 = m1.column_mut(0)?;
                        let mut v2 = m2.column_mut(0)?;
                        let mut v3 = m3.column_mut(0)?;

                        let c0 = v0.as_mut_slice().expect("unit row stride");
                        let c1 = v1.as_mut_slice().expect("unit row stride");
                        let c2 = v2.as_mut_slice().expect("unit row stride");
                        let c3 = v3.as_mut_slice().expect("unit row stride");

                        let (k1, k2, k3) = (k0 + 1, k0 + 2, k0 + 3);
                        let cs4 = [cs[k3], cs[k2], cs[k1], cs[k0]];
                        let sba4 = [sn[k3], sn[k2], sn[k1], sn[k0]];
                        let sab4 = [
                            -sba4[0].conj(),
                            -sba4[1].conj(),
                            -sba4[2].conj(),
                            -sba4[3].conj(),
                        ];

                        // Apply the 4x4 lower-triangular corner in exact order k3 -> k2 -> k1 -> k0.
                        let l33 = c3[k3].real();
                        c3[k3] = T::from_real(cs4[0] * l33);
                        z[k3] = sba4[0].scale(l33);

                        let l22 = c2[k2].real();
                        c2[k2] = T::from_real(cs4[1] * l22);
                        z[k2] = sba4[1].scale(l22);
                        apply_rot_pair_slice(
                            &mut c2[k3..rem],
                            &mut z[k3..rem],
                            cs4[1],
                            sab4[1],
                            sba4[1],
                        );

                        let l11 = c1[k1].real();
                        c1[k1] = T::from_real(cs4[2] * l11);
                        z[k1] = sba4[2].scale(l11);
                        apply_rot_pair_slice(
                            &mut c1[k2..rem],
                            &mut z[k2..rem],
                            cs4[2],
                            sab4[2],
                            sba4[2],
                        );

                        let l00 = c0[k0].real();
                        c0[k0] = T::from_real(cs4[3] * l00);
                        z[k0] = sba4[3].scale(l00);
                        apply_rot_pair_slice(
                            &mut c0[k1..rem],
                            &mut z[k1..rem],
                            cs4[3],
                            sab4[3],
                            sba4[3],
                        );

                        if rem < n {
                            gemmstone_kernels::panel::rot_pair_cols4_contiguous(
                                &mut c3[rem..n],
                                &mut c2[rem..n],
                                &mut c1[rem..n],
                                &mut c0[rem..n],
                                &mut z[rem..n],
                                cs4,
                                sab4,
                                sba4,
                            );
                        }

                        rem = k0;
                    }

                    for k in (0..rem).rev() {
                        let c = cs[k];
                        let s = sn[k];
                        let neg_s_conj = -s.conj();

                        let mut col_view = factors.column_mut(k)?;
                        let col = col_view.as_mut_slice().expect("unit row stride");

                        let lkk = col[k].real();
                        col[k] = T::from_real(c * lkk);
                        z[k] = s.scale(lkk);

                        apply_rot_pair_slice(
                            &mut col[(k + 1)..n],
                            &mut z[(k + 1)..n],
                            c,
                            neg_s_conj,
                            s,
                        );
                    }
                } else {
                    for k in (0..n).rev() {
                        let c = cs[k];
                        let s = sn[k];
                        let neg_s_conj = -s.conj();

                        let lkk = factors[(k, k)].real();
                        factors[(k, k)] = T::from_real(c * lkk);
                        z[k] = s.scale(lkk);

                        for i in (k + 1)..n {
                            let lik = factors[(i, k)];
                            let zi = z[i];
                            factors[(i, k)] = Arithmetic::mul_add(neg_s_conj, zi, lik.scale(c));
                            z[i] = Arithmetic::mul_add(s, lik, zi.scale(c));
                        }
                    }
                }
            }
            Side::Upper => {
                let mut factors = self.factors_mut();

                if factors.layout().row_stride() == 1 {
                    let mut i0 = 0usize;

                    while i0 + 4 <= n {
                        let (_, tail) = factors.reborrow().split_at_columns(i0)?;
                        let (mut m0, tail) = tail.split_at_columns(1)?;
                        let (mut m1, tail) = tail.split_at_columns(1)?;
                        let (mut m2, tail) = tail.split_at_columns(1)?;
                        let (mut m3, _) = tail.split_at_columns(1)?;

                        let mut v0 = m0.column_mut(0)?;
                        let mut v1 = m1.column_mut(0)?;
                        let mut v2 = m2.column_mut(0)?;
                        let mut v3 = m3.column_mut(0)?;

                        let c0 = v0.as_mut_slice().expect("unit row stride");
                        let c1 = v1.as_mut_slice().expect("unit row stride");
                        let c2 = v2.as_mut_slice().expect("unit row stride");
                        let c3 = v3.as_mut_slice().expect("unit row stride");

                        let u00 = c0[i0].real();
                        c0[i0] = T::from_real(cs[i0] * u00);
                        let y0 = sn[i0].conj().scale(u00);

                        let u11 = c1[i0 + 1].real();
                        c1[i0 + 1] = T::from_real(cs[i0 + 1] * u11);
                        let mut y1 = sn[i0 + 1].conj().scale(u11);
                        apply_upper_downdate_entry(&mut c1[i0], &mut y1, cs[i0], sn[i0]);

                        let u22 = c2[i0 + 2].real();
                        c2[i0 + 2] = T::from_real(cs[i0 + 2] * u22);
                        let mut y2 = sn[i0 + 2].conj().scale(u22);
                        apply_upper_downdate_entry(
                            &mut c2[i0 + 1],
                            &mut y2,
                            cs[i0 + 1],
                            sn[i0 + 1],
                        );
                        apply_upper_downdate_entry(&mut c2[i0], &mut y2, cs[i0], sn[i0]);

                        let u33 = c3[i0 + 3].real();
                        c3[i0 + 3] = T::from_real(cs[i0 + 3] * u33);
                        let mut y3 = sn[i0 + 3].conj().scale(u33);
                        apply_upper_downdate_entry(
                            &mut c3[i0 + 2],
                            &mut y3,
                            cs[i0 + 2],
                            sn[i0 + 2],
                        );
                        apply_upper_downdate_entry(
                            &mut c3[i0 + 1],
                            &mut y3,
                            cs[i0 + 1],
                            sn[i0 + 1],
                        );
                        apply_upper_downdate_entry(&mut c3[i0], &mut y3, cs[i0], sn[i0]);

                        let mut ys = [y0, y1, y2, y3];
                        gemmstone_kernels::panel::rot_upper_cols4_contiguous(
                            &mut c0[..i0],
                            &mut c1[..i0],
                            &mut c2[..i0],
                            &mut c3[..i0],
                            &cs[..i0],
                            &sn[..i0],
                            &mut ys,
                            true,
                            true,
                        );

                        i0 += 4;
                    }

                    for i in i0..n {
                        let mut col_view = factors.column_mut(i)?;
                        let col = col_view.as_mut_slice().expect("unit row stride");

                        let uii = col[i].real();
                        col[i] = T::from_real(cs[i] * uii);
                        let mut yi = sn[i].conj().scale(uii);

                        for ((uki_slot, &c), &s) in
                            col[..i].iter_mut().zip(&cs[..i]).zip(&sn[..i]).rev()
                        {
                            apply_upper_downdate_entry(uki_slot, &mut yi, c, s);
                        }
                    }
                } else {
                    for i in 0..n {
                        let uii = factors[(i, i)].real();
                        factors[(i, i)] = T::from_real(cs[i] * uii);
                        let mut yi = sn[i].conj().scale(uii);

                        for k in (0..i).rev() {
                            let c = cs[k];
                            let s = sn[k];
                            let s_conj = s.conj();
                            let uki = factors[(k, i)];
                            factors[(k, i)] = Arithmetic::mul_add(-s, yi, uki.scale(c));
                            yi = Arithmetic::mul_add(s_conj, uki, yi.scale(c));
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

#[inline(always)]
fn apply_upper_downdate_entry<T: KernelScalar>(u: &mut T, y: &mut T, c: T::Real, s: T) {
    let uv = *u;
    let yv = *y;
    *u = Arithmetic::mul_add(-s, yv, uv.scale(c));
    *y = Arithmetic::mul_add(s.conj(), uv, yv.scale(c));
}

fn solve_lower_vec_downdate<T: KernelScalar>(
    l: MatrixView<'_, T>,
    p: &mut [T],
) -> Result<(), SolveError> {
    const NB: usize = 16;
    let n = p.len();

    if l.layout().row_stride() == 1 {
        let mut j0 = 0usize;

        while j0 < n {
            let jb = (n - j0).min(NB);
            let j_end = j0 + jb;

            for j in j0..j_end {
                let col = l.column(j)?.as_slice().expect("unit row stride");
                let ljj = col[j].real();

                if p[j].real().is_nan() || p[j].imag().is_nan() {
                    return Err(SolveError::NonFinite);
                }

                let pj = KernelScalar::div_fast(p[j], T::from_real(ljj));

                if !pj.is_finite() {
                    return Err(SolveError::not_positive_definite(j));
                }

                p[j] = pj;

                if pj == T::ZERO {
                    continue;
                }

                let neg_pj = -pj;

                for i in (j + 1)..j_end {
                    p[i] = Arithmetic::mul_add(neg_pj, col[i], p[i]);
                }
            }

            if j_end < n {
                let (p_head, p_tail) = p.split_at_mut(j_end);
                let sub = l.slice(j_end..n, j0..j_end)?;
                gemmstone_kernels::panel::gemv(
                    sub,
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&p_head[j0..j_end]),
                    VectorViewMut::from_slice(p_tail),
                    Accum::Add,
                    -T::ONE,
                )?;
            }

            j0 = j_end;
        }
    } else {
        for j in 0..n {
            let ljj = l[(j, j)].real();

            if p[j].real().is_nan() || p[j].imag().is_nan() {
                return Err(SolveError::NonFinite);
            }

            let pj = KernelScalar::div_fast(p[j], T::from_real(ljj));

            if !pj.is_finite() {
                return Err(SolveError::not_positive_definite(j));
            }

            p[j] = pj;

            if pj == T::ZERO {
                continue;
            }

            let neg_pj = -pj;

            for i in (j + 1)..n {
                p[i] = Arithmetic::mul_add(neg_pj, l[(i, j)], p[i]);
            }
        }
    }

    Ok(())
}

fn solve_upper_conj_trans_vec_downdate<T: KernelScalar>(
    u: MatrixView<'_, T>,
    p: &mut [T],
) -> Result<(), SolveError> {
    let n = p.len();

    if u.layout().row_stride() == 1 {
        for j in 0..n {
            let col = u.column(j)?.as_slice().expect("unit row stride");
            let sum = dot_conj_left_slice(&col[..j], &p[..j]);
            let rhs = p[j] - sum;

            if rhs.real().is_nan() || rhs.imag().is_nan() {
                return Err(SolveError::NonFinite);
            }

            let ujj = col[j].real();
            let pj = KernelScalar::div_fast(rhs, T::from_real(ujj));

            if !pj.is_finite() {
                return Err(SolveError::not_positive_definite(j));
            }

            p[j] = pj;
        }
    } else {
        for j in 0..n {
            let mut sum = T::ZERO;

            for i in 0..j {
                sum = Arithmetic::mul_add(u[(i, j)].conj(), p[i], sum);
            }

            let rhs = p[j] - sum;

            if rhs.real().is_nan() || rhs.imag().is_nan() {
                return Err(SolveError::NonFinite);
            }

            let ujj = u[(j, j)].real();
            let pj = KernelScalar::div_fast(rhs, T::from_real(ujj));

            if !pj.is_finite() {
                return Err(SolveError::not_positive_definite(j));
            }

            p[j] = pj;
        }
    }

    Ok(())
}

fn downdate_failing_pivot<T: KernelScalar>(p: &[T]) -> usize {
    let mut partial = T::Real::ZERO;

    for (k, &pk) in p.iter().enumerate() {
        partial += pk.abs_sq();

        if !partial.is_finite() || partial >= T::Real::ONE {
            return k;
        }
    }

    p.len().saturating_sub(1)
}

fn build_downdate_rotations<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    p: &[T],
    rho_sq: T::Real,
    min_diag: T::Real,
    cs: &mut [T::Real],
    sn: &mut [T],
) -> Result<(), usize> {
    let n = p.len();
    let mut alpha_next = rho_sq.sqrt();

    if !alpha_next.is_finite() || alpha_next == T::Real::ZERO {
        return Err(downdate_failing_pivot(p));
    }

    for k in (0..n).rev() {
        let pk_abs = p[k].abs();
        let alpha_cur = alpha_next.hypot(pk_abs);

        if !alpha_cur.is_finite() || alpha_cur == T::Real::ZERO {
            return Err(k);
        }

        let ck = KernelScalar::div_fast(alpha_next, alpha_cur);
        let sk = KernelScalar::div_fast(p[k], T::from_real(alpha_cur));

        if !ck.is_finite() || !sk.is_finite() {
            return Err(k);
        }

        cs[k] = ck;
        sn[k] = sk;
        alpha_next = alpha_cur;
    }

    for (k, &ck) in cs.iter().enumerate() {
        let new_diag = ck * factors[(k, k)].real();

        if !new_diag.is_finite() || new_diag <= T::Real::ZERO || new_diag < min_diag {
            return Err(k);
        }
    }

    Ok(())
}
