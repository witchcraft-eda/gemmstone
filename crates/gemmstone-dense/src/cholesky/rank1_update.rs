use super::{Cholesky, apply_rot_pair_slice, copy_triangle_into};
use crate::{Givens, Mat, Side, SolveError};
use gemmstone_core::{
    Arithmetic, Elementary, Float, KernelScalar, LANE_ALIGN, MatrixViewMut, MemStack, One, Scratch,
    VectorView, Zero,
};

impl<T: KernelScalar> Cholesky<T> {
    /// Apply an `O(n²)` Hermitian rank-1 Cholesky update `A ← A + α v vᴴ` (`α ≥ 0`) using
    /// overflow-safe unitary Givens rotations while preserving strictly positive real diagonals.
    ///
    /// This operation is strictly atomic: if validation or arithmetic fails, `self` is left
    /// completely unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, allocation fails, or an intermediate rotation overflows.
    pub fn rank1_update(&mut self, v: VectorView<'_, T>, alpha: T::Real) -> Result<(), SolveError> {
        self.rank1_update_with_scratch(v, alpha, &mut crate::owned::scratch())
    }

    /// Apply an `O(n²)` Hermitian rank-1 Cholesky update `A ← A + α v vᴴ` (`α ≥ 0`) using
    /// caller-provided `scratch` with **zero heap allocations** on the normal path.
    ///
    /// Size `scratch` via [`Cholesky::rank1_update_scratch_req`]. This operation is strictly
    /// atomic: if validation, scratch sizing, or arithmetic fails, `self` is left completely
    /// unchanged.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `v.len() != self.nrows()`, `alpha` is negative or non-finite,
    /// `v` contains a non-finite entry, `scratch` is insufficient, allocation fails on extreme
    /// near-overflow inputs, or an intermediate rotation overflows.
    pub fn rank1_update_with_scratch<'s>(
        &mut self,
        v: VectorView<'_, T>,
        alpha: T::Real,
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

        for i in 0..n {
            if !v[i].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::rank1_update_scratch_req(n))?;

        if n == 0 || alpha == T::Real::ZERO {
            return Ok(());
        }

        let sqrt_alpha = alpha.sqrt();
        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let mut max_w = T::Real::ZERO;

        for i in 0..n {
            let scaled = v[i].scale(sqrt_alpha);

            if !scaled.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let mag = scaled.abs();

            if mag > max_w {
                max_w = mag;
            }

            w[i] = scaled;
        }

        if max_w == T::Real::ZERO {
            return Ok(());
        }

        let side = self.side;
        let safe_limit = T::Real::MAX * T::Real::from_f64(0.0625);
        let mut max_diag = T::Real::ZERO;

        {
            let factors = self.factors();

            for k in 0..n {
                let d = factors[(k, k)].real();

                if d > max_diag {
                    max_diag = d;
                }
            }
        }

        if max_w > safe_limit || max_diag > safe_limit {
            let mut staged = Mat::<T>::try_zeros(n, n)?;
            copy_triangle_into(self.factors(), staged.view_mut(), side, n);
            rank1_update_factors_checked(staged.view_mut(), side, &mut w, stack)?;
            copy_triangle_into(staged.view(), self.factors_mut(), side, n);

            return Ok(());
        }

        rank1_update_factors_fast(self.factors_mut(), side, &mut w, stack)
    }
}

#[inline(always)]
fn apply_upper_update_entry<T: KernelScalar>(u: &mut T, y: &mut T, c: T::Real, s: T) {
    let uv = *u;
    let yv = *y;
    *u = Arithmetic::mul_add(s, yv, uv.scale(c));
    *y = Arithmetic::mul_add(-s.conj(), uv, yv.scale(c));
}

#[inline]
fn finish_upper_update_diag<T: KernelScalar>(
    diag_slot: &mut T,
    yj: T,
    c_slot: &mut T::Real,
    s_slot: &mut T,
) -> Result<(T::Real, T), SolveError> {
    if yj == T::ZERO {
        *c_slot = T::Real::ONE;
        *s_slot = T::ZERO;

        return Ok((T::Real::ONE, T::ZERO));
    }

    let ujj = diag_slot.real();
    let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
    let r_real = r.real();

    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    *diag_slot = T::from_real(r_real);
    *c_slot = rot.c;
    *s_slot = rot.s;

    Ok((rot.c, rot.s))
}

fn rank1_update_factors_fast<T: KernelScalar>(
    mut factors: MatrixViewMut<'_, T>,
    side: Side,
    w: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = w.len();

    match side {
        Side::Lower => {
            if factors.layout().row_stride() == 1 {
                for k in 0..n {
                    let wk = w[k];

                    if wk == T::ZERO {
                        continue;
                    }

                    let mut col_view = factors.column_mut(k)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");

                    let lkk = col[k].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();

                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    col[k] = T::from_real(r_real);
                    apply_rot_pair_slice(
                        &mut col[(k + 1)..n],
                        &mut w[(k + 1)..n],
                        rot.c,
                        rot.s.conj(),
                        -rot.s,
                    );
                }
            } else {
                for k in 0..n {
                    let wk = w[k];

                    if wk == T::ZERO {
                        continue;
                    }

                    let lkk = factors[(k, k)].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();

                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    factors[(k, k)] = T::from_real(r_real);

                    let c = rot.c;
                    let s = rot.s;
                    let s_conj = s.conj();
                    let neg_s = -s;

                    for i in (k + 1)..n {
                        let lik = factors[(i, k)];
                        let wi = w[i];
                        factors[(i, k)] = Arithmetic::mul_add(s_conj, wi, lik.scale(c));
                        w[i] = Arithmetic::mul_add(neg_s, lik, wi.scale(c));
                    }
                }
            }
        }
        Side::Upper => {
            let (mut cs, stack) =
                stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
            let (mut sn, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            if factors.layout().row_stride() == 1 {
                let mut j0 = 0usize;

                while j0 + 4 <= n {
                    let (_, tail) = factors.reborrow().split_at_columns(j0)?;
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

                    let mut y0 = w[j0].conj();
                    let mut y1 = w[j0 + 1].conj();
                    let mut y2 = w[j0 + 2].conj();
                    let mut y3 = w[j0 + 3].conj();

                    let mut ys = [y0, y1, y2, y3];
                    gemmstone_kernels::panel::rot_upper_cols4_contiguous(
                        &mut c0[..j0],
                        &mut c1[..j0],
                        &mut c2[..j0],
                        &mut c3[..j0],
                        &cs[..j0],
                        &sn[..j0],
                        &mut ys,
                        false,
                        false,
                    );
                    [y0, y1, y2, y3] = ys;

                    let (ck0, sk0) =
                        finish_upper_update_diag(&mut c0[j0], y0, &mut cs[j0], &mut sn[j0])?;
                    apply_upper_update_entry(&mut c1[j0], &mut y1, ck0, sk0);
                    apply_upper_update_entry(&mut c2[j0], &mut y2, ck0, sk0);
                    apply_upper_update_entry(&mut c3[j0], &mut y3, ck0, sk0);

                    let (ck1, sk1) = finish_upper_update_diag(
                        &mut c1[j0 + 1],
                        y1,
                        &mut cs[j0 + 1],
                        &mut sn[j0 + 1],
                    )?;
                    apply_upper_update_entry(&mut c2[j0 + 1], &mut y2, ck1, sk1);
                    apply_upper_update_entry(&mut c3[j0 + 1], &mut y3, ck1, sk1);

                    let (ck2, sk2) = finish_upper_update_diag(
                        &mut c2[j0 + 2],
                        y2,
                        &mut cs[j0 + 2],
                        &mut sn[j0 + 2],
                    )?;
                    apply_upper_update_entry(&mut c3[j0 + 2], &mut y3, ck2, sk2);

                    let _ = finish_upper_update_diag(
                        &mut c3[j0 + 3],
                        y3,
                        &mut cs[j0 + 3],
                        &mut sn[j0 + 3],
                    )?;

                    j0 += 4;
                }

                for j in j0..n {
                    let mut col_view = factors.column_mut(j)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");
                    let mut yj = w[j].conj();

                    for ((ukj_slot, &ck), &sk) in col[..j].iter_mut().zip(&cs[..j]).zip(&sn[..j]) {
                        apply_upper_update_entry(ukj_slot, &mut yj, ck, sk);
                    }

                    let _ = finish_upper_update_diag(&mut col[j], yj, &mut cs[j], &mut sn[j])?;
                }
            } else {
                for j in 0..n {
                    let mut yj = w[j].conj();

                    for k in 0..j {
                        let ck = cs[k];
                        let sk = sn[k];
                        let ukj = factors[(k, j)];
                        factors[(k, j)] = Arithmetic::mul_add(sk, yj, ukj.scale(ck));
                        yj = Arithmetic::mul_add(-sk.conj(), ukj, yj.scale(ck));
                    }

                    if yj == T::ZERO {
                        cs[j] = T::Real::ONE;
                        sn[j] = T::ZERO;
                    } else {
                        let ujj = factors[(j, j)].real();
                        let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
                        let r_real = r.real();

                        if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        factors[(j, j)] = T::from_real(r_real);
                        cs[j] = rot.c;
                        sn[j] = rot.s;
                    }
                }
            }
        }
    }

    Ok(())
}

fn rank1_update_factors_checked<T: KernelScalar>(
    mut factors: MatrixViewMut<'_, T>,
    side: Side,
    w: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = w.len();

    match side {
        Side::Lower => {
            if factors.layout().row_stride() == 1 {
                for k in 0..n {
                    let wk = w[k];

                    if wk == T::ZERO {
                        continue;
                    }

                    let mut col_view = factors.column_mut(k)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");

                    let lkk = col[k].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();

                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    col[k] = T::from_real(r_real);

                    let c = rot.c;
                    let s = rot.s;
                    let s_conj = s.conj();
                    let neg_s = -s;

                    for i in (k + 1)..n {
                        let lik = col[i];
                        let wi = w[i];
                        let new_lik = Arithmetic::mul_add(s_conj, wi, lik.scale(c));
                        let new_wi = Arithmetic::mul_add(neg_s, lik, wi.scale(c));

                        if !new_lik.is_finite() || !new_wi.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        col[i] = new_lik;
                        w[i] = new_wi;
                    }
                }
            } else {
                for k in 0..n {
                    let wk = w[k];

                    if wk == T::ZERO {
                        continue;
                    }

                    let lkk = factors[(k, k)].real();
                    let (rot, r) = Givens::lartg(T::from_real(lkk), wk.conj());
                    let r_real = r.real();

                    if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    factors[(k, k)] = T::from_real(r_real);

                    let c = rot.c;
                    let s = rot.s;
                    let s_conj = s.conj();
                    let neg_s = -s;

                    for i in (k + 1)..n {
                        let lik = factors[(i, k)];
                        let wi = w[i];
                        let new_lik = Arithmetic::mul_add(s_conj, wi, lik.scale(c));
                        let new_wi = Arithmetic::mul_add(neg_s, lik, wi.scale(c));

                        if !new_lik.is_finite() || !new_wi.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        factors[(i, k)] = new_lik;
                        w[i] = new_wi;
                    }
                }
            }
        }
        Side::Upper => {
            let (mut cs, stack) =
                stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
            let (mut sn, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            if factors.layout().row_stride() == 1 {
                for j in 0..n {
                    let mut col_view = factors.column_mut(j)?;
                    let col = col_view.as_mut_slice().expect("unit row stride");
                    let mut yj = w[j].conj();

                    for k in 0..j {
                        let sk = sn[k];

                        if sk == T::ZERO {
                            continue;
                        }

                        let ck = cs[k];
                        let ukj = col[k];
                        let new_ukj = Arithmetic::mul_add(sk, yj, ukj.scale(ck));
                        let new_yj = Arithmetic::mul_add(-sk.conj(), ukj, yj.scale(ck));

                        if !new_ukj.is_finite() || !new_yj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        col[k] = new_ukj;
                        yj = new_yj;
                    }

                    if yj == T::ZERO {
                        cs[j] = T::Real::ONE;
                        sn[j] = T::ZERO;
                    } else {
                        let ujj = col[j].real();
                        let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
                        let r_real = r.real();

                        if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        col[j] = T::from_real(r_real);
                        cs[j] = rot.c;
                        sn[j] = rot.s;
                    }
                }
            } else {
                for j in 0..n {
                    let mut yj = w[j].conj();

                    for k in 0..j {
                        let sk = sn[k];

                        if sk == T::ZERO {
                            continue;
                        }

                        let ck = cs[k];
                        let ukj = factors[(k, j)];
                        let new_ukj = Arithmetic::mul_add(sk, yj, ukj.scale(ck));
                        let new_yj = Arithmetic::mul_add(-sk.conj(), ukj, yj.scale(ck));

                        if !new_ukj.is_finite() || !new_yj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        factors[(k, j)] = new_ukj;
                        yj = new_yj;
                    }

                    if yj == T::ZERO {
                        cs[j] = T::Real::ONE;
                        sn[j] = T::ZERO;
                    } else {
                        let ujj = factors[(j, j)].real();
                        let (rot, r) = Givens::lartg(T::from_real(ujj), yj);
                        let r_real = r.real();

                        if !r_real.is_finite() || !rot.c.is_finite() || !rot.s.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        factors[(j, j)] = T::from_real(r_real);
                        cs[j] = rot.c;
                        sn[j] = rot.s;
                    }
                }
            }
        }
    }

    Ok(())
}
