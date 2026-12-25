//! Mixed-precision preconditioner adapter wrapping a lower-precision (`f32` / `Complex<f32>`)
//! [`Preconditioner`] as a full-precision (`f64` / `Complex<f64>`) [`Preconditioner`] with
//! overflow/underflow-safe dynamic max-norm scaling and optional symmetric diagonal equilibration.
use alloc::{boxed::Box, vec::Vec};
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Complex, Executor, KernelScalar, LANE_ALIGN, MemStack, Preconditioner, SolveError, StackReq,
    VectorView, VectorViewMut, Zero,
};

/// Working-precision / narrow-precision scalar pair supported by [`MixedPrecisionPreconditioner`]
/// (`f64` ↔ `f32` and `Complex<f64>` ↔ `Complex<f32>`).
pub trait MixedPrecisionScalar: KernelScalar<Real = f64> {
    /// Narrow scalar type consumed by the inner preconditioner.
    type Narrow: KernelScalar<Real = f32>;

    /// Narrow a normalized value (typically with magnitude `<= 1`) into [`Self::Narrow`].
    fn narrow(self) -> Self::Narrow;

    /// Widen a value from [`Self::Narrow`] back to working precision.
    fn widen(value: Self::Narrow) -> Self;
}

impl MixedPrecisionScalar for f64 {
    type Narrow = f32;

    #[inline]
    fn narrow(self) -> f32 {
        self as f32
    }

    #[inline]
    fn widen(value: f32) -> f64 {
        f64::from(value)
    }
}

impl MixedPrecisionScalar for Complex<f64> {
    type Narrow = Complex<f32>;

    #[inline]
    fn narrow(self) -> Complex<f32> {
        Complex::from_cartesian(self.re as f32, self.im as f32)
    }

    #[inline]
    fn widen(value: Complex<f32>) -> Complex<f64> {
        Complex::from_cartesian(f64::from(value.re), f64::from(value.im))
    }
}

/// Optional symmetric diagonal equilibration vector `D^{-1/2}` (strictly positive finite entries)
/// for [`MixedPrecisionPreconditioner`].
pub trait DiagonalScaling {
    /// Return the inverse square-root diagonal scaling entries, or `None` when unscaled.
    fn as_slice(&self) -> Option<&[f64]>;
}

impl DiagonalScaling for () {
    #[inline]
    fn as_slice(&self) -> Option<&[f64]> {
        None
    }
}

impl DiagonalScaling for &[f64] {
    #[inline]
    fn as_slice(&self) -> Option<&[f64]> {
        Some(self)
    }
}

impl DiagonalScaling for Vec<f64> {
    #[inline]
    fn as_slice(&self) -> Option<&[f64]> {
        Some(self.as_slice())
    }
}

impl DiagonalScaling for &Vec<f64> {
    #[inline]
    fn as_slice(&self) -> Option<&[f64]> {
        Some(Vec::as_slice(self))
    }
}

impl DiagonalScaling for Box<[f64]> {
    #[inline]
    fn as_slice(&self) -> Option<&[f64]> {
        Some(self)
    }
}

#[cfg(target_has_atomic = "ptr")]
impl DiagonalScaling for alloc::sync::Arc<[f64]> {
    #[inline]
    fn as_slice(&self) -> Option<&[f64]> {
        Some(self)
    }
}

/// Adapter that exposes a narrow-precision (`f32` / `Complex<f32>`) [`Preconditioner`] as a
/// full-precision (`f64` / `Complex<f64>`) [`Preconditioner`] with zero heap allocations.
///
/// Before casting to `FP32`, the input residual is normalized by its infinity norm so tiny
/// residuals (`1e-12` .. `1e-300`) never underflow `f32` and large residuals (`1e100`+) never
/// overflow `f32`. When constructed with [`Self::with_diagonal_scaling`], the adapter also
/// applies symmetric diagonal equilibration `z = D^{-1/2} M^{-1} (D^{-1/2} r)` around the inner
/// preconditioner.
///
/// Pair with [`crate::FlexibleCg`] (for SPD/HPD systems) or [`crate::Fgmres`] (for general
/// non-symmetric systems).
#[derive(Clone, Debug)]
pub struct MixedPrecisionPreconditioner<P, D = ()> {
    inner: P,
    scaling: D,
}

impl<P> MixedPrecisionPreconditioner<P, ()> {
    /// Wrap a narrow-precision preconditioner without diagonal equilibration.
    #[inline]
    pub const fn new(inner: P) -> Self {
        Self { inner, scaling: () }
    }
}

impl<P, D: DiagonalScaling> MixedPrecisionPreconditioner<P, D> {
    /// Wrap a narrow-precision preconditioner with symmetric diagonal equilibration factors
    /// `inv_sqrt_diag[i] = d_i^{-1/2} > 0`.
    ///
    /// Validates that `inv_sqrt_diag` has length `inner.dim()` and strictly positive finite entries.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `inv_sqrt_diag` length differs from
    /// `inner.dim()`, [`SolveError::NonFinite`] if any entry is non-finite, or
    /// [`SolveError::not_positive_definite`] if any entry is non-positive.
    pub fn with_diagonal_scaling<N: KernelScalar>(
        inner: P,
        inv_sqrt_diag: D,
    ) -> Result<Self, SolveError>
    where
        P: Preconditioner<N>,
    {
        if let Some(scale) = inv_sqrt_diag.as_slice() {
            let n = inner.dim();
            if scale.len() != n {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (scale.len(), 1),
                });
            }
            for (i, &s) in scale.iter().enumerate() {
                if !s.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                if s <= 0.0 {
                    return Err(SolveError::not_positive_definite(i));
                }
            }
        }
        Ok(Self {
            inner,
            scaling: inv_sqrt_diag,
        })
    }

    /// Borrow the underlying narrow-precision preconditioner.
    #[inline]
    pub fn inner(&self) -> &P {
        &self.inner
    }

    /// Mutably borrow the underlying narrow-precision preconditioner.
    #[inline]
    pub fn inner_mut(&mut self) -> &mut P {
        &mut self.inner
    }

    /// Consume the adapter and return the underlying preconditioner.
    #[inline]
    pub fn into_inner(self) -> P {
        self.inner
    }

    /// Borrow the optional diagonal scaling vector `D^{-1/2}`.
    #[inline]
    pub fn diagonal_scaling(&self) -> Option<&[f64]> {
        self.scaling.as_slice()
    }
}

impl<T, P, D> Preconditioner<T> for MixedPrecisionPreconditioner<P, D>
where
    T: MixedPrecisionScalar,
    P: Preconditioner<T::Narrow>,
    D: DiagonalScaling,
{
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.inner.dim();
        if n == 0 {
            return StackReq::EMPTY;
        }
        let v = StackReq::new_aligned::<T::Narrow>(n, LANE_ALIGN);
        v.and(v).and(self.inner.apply_scratch_req(exec))
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.inner.dim();
        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        let diag = self.scaling.as_slice();
        if let Some(d) = diag
            && d.len() != n
        {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (d.len(), 1),
            });
        }
        if n == 0 {
            return Ok(());
        }

        // Compute `s_max = max_i |d_i * r_i|`, switching to exponent-separated `Scaled` if
        // any intermediate product overflows `f64::MAX`.
        let mut s_max = 0.0_f64;
        let mut overflowed = false;
        for i in 0..n {
            let ri = r[i];
            if !ri.is_finite() {
                for j in 0..n {
                    z[j] = T::from_real(f64::NAN);
                }
                return Ok(());
            }
            let mag = match diag {
                Some(d) => {
                    let s = d[i];
                    if !s.is_finite() || s <= 0.0 {
                        for j in 0..n {
                            z[j] = T::from_real(f64::NAN);
                        }
                        return Ok(());
                    }
                    ri.abs() * s
                }
                None => ri.abs(),
            };
            if !mag.is_finite() {
                overflowed = true;
                break;
            }
            if mag > s_max {
                s_max = mag;
            }
        }

        if !overflowed && s_max == 0.0 {
            for j in 0..n {
                z[j] = T::ZERO;
            }
            return Ok(());
        }

        let (mut r_narrow, stack) =
            stack.make_aligned_with::<T::Narrow>(n, LANE_ALIGN, |_| T::Narrow::ZERO);
        let (mut z_narrow, stack) =
            stack.make_aligned_with::<T::Narrow>(n, LANE_ALIGN, |_| T::Narrow::ZERO);

        if !overflowed {
            let inv_s_max = 1.0 / s_max;
            let use_mul = inv_s_max.is_finite() && inv_s_max > 0.0;
            for i in 0..n {
                let scaled_r = match diag {
                    Some(d) => r[i].scale(d[i]),
                    None => r[i],
                };
                let norm_r = if use_mul {
                    let prod = scaled_r.scale(inv_s_max);
                    if prod.is_finite() {
                        prod
                    } else {
                        KernelScalar::div_fast(scaled_r, T::from_real(s_max))
                    }
                } else {
                    KernelScalar::div_fast(scaled_r, T::from_real(s_max))
                };
                r_narrow[i] = norm_r.narrow();
            }

            self.inner.apply(
                VectorView::from_slice(&r_narrow),
                VectorViewMut::from_slice(&mut z_narrow),
                exec,
                stack,
            )?;

            for i in 0..n {
                let zi = T::widen(z_narrow[i]);
                if !zi.is_finite() {
                    z[i] = T::from_real(f64::NAN);
                    continue;
                }
                let out = match diag {
                    Some(d) => zi.scale(s_max).scale(d[i]),
                    None => zi.scale(s_max),
                };
                z[i] = if out.is_finite() {
                    out
                } else {
                    // Fallback to exponent-separated rescaling in case `zi * s_max` overflowed
                    // while `zi * (s_max * d[i])` is representable.
                    match diag {
                        Some(d) => {
                            let a = zi.abs();
                            if a == 0.0 {
                                T::ZERO
                            } else {
                                let unit = KernelScalar::div_fast(zi, T::from_real(a));
                                let mag = Scaled::new(a)
                                    .product(Scaled::new(s_max))
                                    .product(Scaled::new(d[i]))
                                    .rounded();
                                unit.scale(mag)
                            }
                        }
                        None => out,
                    }
                };
            }
        } else {
            // Exponent-separated path when `|r_i| * d_i > f64::MAX`.
            let d = diag.expect("overflow only occurs with diagonal scaling");
            let mut max_scaled = Scaled::new(0.0_f64);
            for i in 0..n {
                let ri = r[i];
                let s = d[i];
                if !ri.is_finite() || !s.is_finite() || s <= 0.0 {
                    for j in 0..n {
                        z[j] = T::from_real(f64::NAN);
                    }
                    return Ok(());
                }
                let m = Scaled::new(ri.abs()).product(Scaled::new(s));
                if !m.is_zero() && (max_scaled.is_zero() || m.ratio(max_scaled) > 1.0) {
                    max_scaled = m;
                }
            }
            if max_scaled.is_zero() {
                for j in 0..n {
                    z[j] = T::ZERO;
                }
                return Ok(());
            }
            for i in 0..n {
                let a = r[i].abs();
                if a == 0.0 {
                    r_narrow[i] = T::Narrow::ZERO;
                } else {
                    let unit = KernelScalar::div_fast(r[i], T::from_real(a));
                    let mag_ratio = Scaled::new(a).product(Scaled::new(d[i])).ratio(max_scaled);
                    r_narrow[i] = unit.scale(mag_ratio).narrow();
                }
            }

            self.inner.apply(
                VectorView::from_slice(&r_narrow),
                VectorViewMut::from_slice(&mut z_narrow),
                exec,
                stack,
            )?;

            for i in 0..n {
                let zi = T::widen(z_narrow[i]);
                if !zi.is_finite() {
                    z[i] = T::from_real(f64::NAN);
                } else {
                    let a = zi.abs();
                    if a == 0.0 {
                        z[i] = T::ZERO;
                    } else {
                        let unit = KernelScalar::div_fast(zi, T::from_real(a));
                        let mag = max_scaled
                            .product(Scaled::new(d[i]))
                            .product(Scaled::new(a))
                            .rounded();
                        z[i] = unit.scale(mag);
                    }
                }
            }
        }

        Ok(())
    }
}
