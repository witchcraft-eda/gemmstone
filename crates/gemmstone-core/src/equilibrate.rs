//! Overflow/underflow-safe row and column equilibration for real and complex matrices.
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::ConjTrans;
use crate::SolveError;

use crate::{KernelReal, KernelScalar};
#[cfg(feature = "alloc")]
use crate::{MatrixView, MatrixViewMut, One};

/// Row and column scaling factors `(D_r, D_c)` such that the equilibrated matrix is
/// `A_hat = D_r^{-1} A D_c^{-1}`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct Equilibration<R: KernelReal> {
    /// Positive row divisors in original row order (diagonal of `D_r`).
    pub row_scales: Vec<R>,
    /// Positive column divisors in original column order (diagonal of `D_c`).
    pub col_scales: Vec<R>,
}

#[cfg(feature = "alloc")]
impl<R: KernelReal> Default for Equilibration<R> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

use broomstick_core::checked::{self, RangeError, Underflow};

fn range_error(e: RangeError) -> SolveError {
    match e {
        RangeError::NonFinite => SolveError::NonFinite,
        RangeError::DivisionByZero
        | RangeError::Overflow
        | RangeError::Underflow
        | RangeError::PrecisionLoss
        | RangeError::Unchanged => SolveError::OutOfRange,
    }
}

/// Divide a real value without losing a nonzero component.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if an input or quotient is non-finite, or
/// [`SolveError::OutOfRange`] if `divisor` is zero, the quotient overflows, or a nonzero value
/// underflows to zero.
#[inline]
pub fn checked_div_real<R: KernelReal>(value: R, divisor: R) -> Result<R, SolveError> {
    checked::div(value, divisor, Underflow::RejectZero).map_err(range_error)
}

/// Divide by a real scale, rejecting lost solution components.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if an input or quotient is non-finite, or
/// [`SolveError::OutOfRange`] if `divisor` is zero, the quotient overflows, or a nonzero component
/// underflows or loses subnormal precision.
#[inline]
pub fn checked_div_scale<T: KernelScalar>(value: T, divisor: T::Real) -> Result<T, SolveError> {
    checked::div(value, divisor, Underflow::CheckPrecision).map_err(range_error)
}

/// Multiply by a real scale, preserving exactly representable subnormals.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if an input or product is non-finite, or
/// [`SolveError::OutOfRange`] if the product overflows or a nonzero component underflows or loses
/// subnormal precision.
#[inline]
pub fn checked_mul_scale<T: KernelScalar>(value: T, factor: T::Real) -> Result<T, SolveError> {
    checked::mul(value, factor, Underflow::CheckPrecision).map_err(range_error)
}

/// Compute `value * factor / divisor` without overflowing the scale ratio.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if an input or result is non-finite, or
/// [`SolveError::OutOfRange`] if `divisor` is zero, the result overflows, or a nonzero component
/// underflows or loses subnormal precision.
#[inline]
pub fn rescale_field<T: KernelScalar>(
    value: T,
    factor: T::Real,
    divisor: T::Real,
) -> Result<T, SolveError> {
    checked::rescale(value, factor, divisor, Underflow::CheckPrecision).map_err(range_error)
}

/// Divide by a triangular pivot, rejecting lost solution components.
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if an input or quotient is non-finite, or
/// [`SolveError::OutOfRange`] if `divisor` is zero, the quotient overflows, or a nonzero component
/// underflows or loses precision.
#[inline]
pub fn checked_div_field<T: KernelScalar>(value: T, divisor: T) -> Result<T, SolveError> {
    checked::validate_quotient(value, divisor, KernelScalar::div_fast(value, divisor))
        .map_err(range_error)
}

/// Divide a matrix entry or factor by a positive real scale, rejecting overflow/NaN while
/// allowing harmless underflow of tiny off-diagonal entries to zero.
///
/// # Errors
///
/// Returns [`SolveError::OutOfRange`] if the quotient is non-finite (for example, due to division
/// by zero, non-finite inputs, or overflow).
#[inline]
pub fn div_entry_scale<T: KernelScalar>(value: T, divisor: T::Real) -> Result<T, SolveError> {
    let result = KernelScalar::div_fast(value, T::from_real(divisor));
    if !result.is_finite() {
        Err(SolveError::OutOfRange)
    } else {
        Ok(result)
    }
}

/// Divide a matrix entry or multiplier by a nonzero pivot, rejecting overflow/NaN while
/// allowing harmless underflow of negligible entries to zero.
///
/// # Errors
///
/// Returns [`SolveError::OutOfRange`] if the quotient is non-finite (for example, due to division
/// by zero, non-finite inputs, or overflow).
#[inline]
pub fn div_entry_field<T: KernelScalar>(value: T, divisor: T) -> Result<T, SolveError> {
    let result = KernelScalar::div_fast(value, divisor);
    if !result.is_finite() {
        Err(SolveError::OutOfRange)
    } else {
        Ok(result)
    }
}

/// Nearest power of two to `x.sqrt()` for positive finite `x`.
///
/// Using exact powers of two for damped Ruiz steps modifies only IEEE-754 exponent bits
/// (zero mantissa rounding error across sweeps) and reaches an exact fixed point (`1.0`)
/// once every row and column infinity norm lies in `(0.5, 2.0)`.
#[cfg(feature = "alloc")]
#[inline]
fn damped_pow2_sqrt<R: KernelReal>(x: R) -> R {
    let xf = x.sqrt().to_f64();
    if xf <= 0.0 || !xf.is_finite() {
        return R::ONE;
    }
    let bits = xf.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        return R::ONE;
    }
    let exp = biased - 1023;
    let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52));
    let rounded_exp = if mant >= core::f64::consts::SQRT_2 {
        exp + 1
    } else {
        exp
    };
    let p2 = crate::scaled::scale_pow2(1.0, rounded_exp);
    let r = R::from_f64(p2);
    if r.is_finite() && r > R::ZERO {
        r
    } else {
        R::ONE
    }
}

/// Apply two positive real divisors `(dr, dc)` to `orig` in the order that avoids
/// intermediate overflow and underflow.
#[cfg(feature = "alloc")]
#[inline]
fn div_entry_two_scales<T: KernelScalar>(
    orig: T,
    dr: T::Real,
    dc: T::Real,
) -> Result<T, SolveError> {
    if orig == T::ZERO {
        return Ok(T::ZERO);
    }
    let (first, second) = if orig.abs() <= T::Real::ONE {
        if dr < dc { (dr, dc) } else { (dc, dr) }
    } else if dr > dc {
        (dr, dc)
    } else {
        (dc, dr)
    };
    let step1 = div_entry_scale(orig, first)?;
    div_entry_scale(step1, second)
}

/// Maximum number of row and column scaling sweeps in Ruiz equilibration.
pub const RUIZ_MAX_SWEEPS: usize = 10;

#[cfg(feature = "alloc")]
impl<R: KernelReal> Equilibration<R> {
    /// Construct an empty [`Equilibration`] container with **zero heap allocations**.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            row_scales: Vec::new(),
            col_scales: Vec::new(),
        }
    }

    /// Construct a validated caller-supplied [`Equilibration`] (`D_r`, `D_c`), rejecting any
    /// non-finite or non-positive scale entry.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if any scale is non-finite, or
    /// [`SolveError::InvalidOption`] if any scale is zero or negative.
    pub fn from_scales(row_scales: Vec<R>, col_scales: Vec<R>) -> Result<Self, SolveError> {
        let eq = Self {
            row_scales,
            col_scales,
        };
        eq.validate(eq.row_scales.len(), eq.col_scales.len())?;
        Ok(eq)
    }

    /// Validate dimensions and verify that every row and column scale is finite and strictly
    /// positive (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `row_scales.len() != nrows` or
    /// `col_scales.len() != ncols`, [`SolveError::NonFinite`] if any scale is non-finite, or
    /// [`SolveError::InvalidOption`] if any scale is zero or negative.
    pub fn validate(&self, nrows: usize, ncols: usize) -> Result<(), SolveError> {
        if self.row_scales.len() != nrows {
            return Err(SolveError::DimensionMismatch {
                expected: (nrows, 1),
                actual: (self.row_scales.len(), 1),
            });
        }
        if self.col_scales.len() != ncols {
            return Err(SolveError::DimensionMismatch {
                expected: (ncols, 1),
                actual: (self.col_scales.len(), 1),
            });
        }
        for &s in self.row_scales.iter().chain(&self.col_scales) {
            if !s.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if s <= R::ZERO {
                return Err(SolveError::InvalidOption {
                    name: "equilibration_scale",
                    requirement: "finite and strictly positive",
                });
            }
        }
        Ok(())
    }

    /// Apply this equilibration `A <- D_r^{-1} A D_c^{-1}` in place after validating scales and
    /// matrix finiteness.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::InvalidOption`] if scale
    /// validation fails, [`SolveError::NonFinite`] if any scale or matrix entry is non-finite, or
    /// [`SolveError::OutOfRange`] if scaling an entry overflows.
    pub fn apply_to_matrix<T: KernelScalar<Real = R>>(
        &self,
        mut mat: MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        let (m, n) = mat.shape();
        self.validate(m, n)?;
        for i in 0..m {
            let rs = self.row_scales[i];
            for j in 0..n {
                let v = mat[(i, j)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                mat[(i, j)] = div_entry_two_scales(v, rs, self.col_scales[j])?;
            }
        }
        Ok(())
    }

    /// Core damped (`sqrt`) multi-pass Ruiz equilibration in place, returning `Ok(had_underflow)`
    /// (`true` iff any nonzero matrix entry underflowed to `0` during scaling).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `row_scales` or `col_scales` does not match
    /// `mat`'s dimensions, [`SolveError::NonFinite`] if `mat` contains a non-finite entry,
    /// [`SolveError::Numeric`] (with `NumericError::Singular`) if any row or column is identically
    /// zero, or [`SolveError::OutOfRange`] if a scale factor or scaled entry overflows or
    /// underflows to zero.
    pub fn compute_and_apply_tracked_into<T: KernelScalar<Real = R>>(
        mut mat: MatrixViewMut<'_, T>,
        row_scales: &mut [R],
        col_scales: &mut [R],
        max_sweeps: usize,
    ) -> Result<bool, SolveError> {
        let (m, n) = mat.shape();
        if row_scales.len() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, 1),
                actual: (row_scales.len(), 1),
            });
        }
        if col_scales.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (col_scales.len(), 1),
            });
        }

        row_scales.fill(R::ONE);
        col_scales.fill(R::ONE);
        if m == 0 || n == 0 {
            return Ok(false);
        }

        // Validate finiteness and structural non-zero rows/columns upfront before any scaling.
        for i in 0..m {
            let mut rmax = R::ZERO;
            for j in 0..n {
                let v = mat[(i, j)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let a = v.abs();
                if a > rmax {
                    rmax = a;
                }
            }
            if rmax == R::ZERO {
                return Err(SolveError::singular(i));
            }
        }
        for j in 0..n {
            let mut cmax = R::ZERO;
            for i in 0..m {
                let a = mat[(i, j)].abs();
                if a > cmax {
                    cmax = a;
                }
            }
            if cmax == R::ZERO {
                return Err(SolveError::singular(j));
            }
        }

        let mut had_underflow = false;

        for _sweep in 0..max_sweeps {
            let mut changed = false;

            for (i, r_scale) in row_scales.iter_mut().enumerate() {
                let mut rmax = R::ZERO;
                for j in 0..n {
                    let a = mat[(i, j)].abs();
                    if a > rmax {
                        rmax = a;
                    }
                }
                if rmax == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                let dr = damped_pow2_sqrt(rmax);
                if dr != R::ONE {
                    changed = true;
                    let next_rs = *r_scale * dr;
                    if !next_rs.is_finite() || next_rs == R::ZERO {
                        return Err(SolveError::OutOfRange);
                    }
                    *r_scale = next_rs;
                    for j in 0..n {
                        let orig = mat[(i, j)];
                        let scaled = div_entry_scale(orig, dr)?;
                        if orig != T::ZERO && scaled == T::ZERO {
                            had_underflow = true;
                        }
                        mat[(i, j)] = scaled;
                    }
                }
            }

            for (j, c_scale) in col_scales.iter_mut().enumerate() {
                let mut cmax = R::ZERO;
                for i in 0..m {
                    let a = mat[(i, j)].abs();
                    if a > cmax {
                        cmax = a;
                    }
                }
                if cmax == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                let dc = damped_pow2_sqrt(cmax);
                if dc != R::ONE {
                    changed = true;
                    let next_cs = *c_scale * dc;
                    if !next_cs.is_finite() || next_cs == R::ZERO {
                        return Err(SolveError::OutOfRange);
                    }
                    *c_scale = next_cs;
                    for i in 0..m {
                        let orig = mat[(i, j)];
                        let scaled = div_entry_scale(orig, dc)?;
                        if orig != T::ZERO && scaled == T::ZERO {
                            had_underflow = true;
                        }
                        mat[(i, j)] = scaled;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        // Final unit-infinity-norm polish pass.
        for (i, r_scale) in row_scales.iter_mut().enumerate() {
            let mut rmax = R::ZERO;
            for j in 0..n {
                let a = mat[(i, j)].abs();
                if a > rmax {
                    rmax = a;
                }
            }
            if rmax == R::ZERO {
                return Err(SolveError::OutOfRange);
            }
            if rmax != R::ONE {
                let next_rs = *r_scale * rmax;
                if !next_rs.is_finite() || next_rs == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                *r_scale = next_rs;
                for j in 0..n {
                    let orig = mat[(i, j)];
                    let scaled = div_entry_scale(orig, rmax)?;
                    if orig != T::ZERO && scaled == T::ZERO {
                        had_underflow = true;
                    }
                    mat[(i, j)] = scaled;
                }
            }
        }
        for (j, c_scale) in col_scales.iter_mut().enumerate() {
            let mut cmax = R::ZERO;
            for i in 0..m {
                let a = mat[(i, j)].abs();
                if a > cmax {
                    cmax = a;
                }
            }
            if cmax == R::ZERO {
                return Err(SolveError::OutOfRange);
            }
            if cmax != R::ONE {
                let next_cs = *c_scale * cmax;
                if !next_cs.is_finite() || next_cs == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                *c_scale = next_cs;
                for i in 0..m {
                    let orig = mat[(i, j)];
                    let scaled = div_entry_scale(orig, cmax)?;
                    if orig != T::ZERO && scaled == T::ZERO {
                        had_underflow = true;
                    }
                    mat[(i, j)] = scaled;
                }
            }
        }

        Ok(had_underflow)
    }

    /// Compute row and column equilibration scales via damped (`sqrt`) multi-pass Ruiz scaling
    /// and apply `D_r^{-1} A D_c^{-1}` in place, writing scales into caller-provided buffers
    /// with **zero heap allocation**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `row_scales` or `col_scales` does not match
    /// `mat`'s dimensions, [`SolveError::NonFinite`] if `mat` contains a non-finite entry,
    /// [`SolveError::Numeric`] (with `NumericError::Singular`) if any row or column is identically
    /// zero, or [`SolveError::OutOfRange`] if a scale factor or scaled entry overflows or
    /// underflows to zero.
    pub fn compute_and_apply_into<T: KernelScalar<Real = R>>(
        mat: MatrixViewMut<'_, T>,
        row_scales: &mut [R],
        col_scales: &mut [R],
    ) -> Result<(), SolveError> {
        Self::compute_and_apply_tracked_into(mat, row_scales, col_scales, RUIZ_MAX_SWEEPS)
            .map(|_| ())
    }

    /// Reuse `self`'s internal `row_scales` and `col_scales` buffers to equilibrate `mat` in place
    /// with **zero heap allocations** whenever capacities are `>= (mat.nrows(), mat.ncols())`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if reserving scale storage fails, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::Numeric`] (with
    /// `NumericError::Singular`) if any row or column is identically zero, or
    /// [`SolveError::OutOfRange`] if a scale factor or scaled entry overflows or underflows to
    /// zero.
    pub fn compute_and_apply_reuse<T: KernelScalar<Real = R>>(
        &mut self,
        mat: MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        self.compute_and_apply_tracked_reuse(mat, RUIZ_MAX_SWEEPS)
            .map(|_| ())
    }

    fn reset_scales(&mut self, rows: usize, cols: usize) -> Result<(), SolveError> {
        for (scales, elements) in [(&mut self.row_scales, rows), (&mut self.col_scales, cols)] {
            scales
                .try_reserve_exact(elements.saturating_sub(scales.len()))
                .map_err(|_| crate::ShapeError::AllocationFailed { elements })?;
        }

        self.row_scales.clear();
        self.row_scales.resize(rows, R::ONE);
        self.col_scales.clear();
        self.col_scales.resize(cols, R::ONE);
        Ok(())
    }

    /// Reuse `self`'s buffers with explicit `max_sweeps` and return `Ok(had_underflow)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if reserving scale storage fails, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::Numeric`] (with
    /// `NumericError::Singular`) if any row or column is identically zero, or
    /// [`SolveError::OutOfRange`] if a scale factor or scaled entry overflows or underflows to
    /// zero.
    pub fn compute_and_apply_tracked_reuse<T: KernelScalar<Real = R>>(
        &mut self,
        mat: MatrixViewMut<'_, T>,
        max_sweeps: usize,
    ) -> Result<bool, SolveError> {
        let (m, n) = mat.shape();
        self.reset_scales(m, n)?;
        Self::compute_and_apply_tracked_into(
            mat,
            &mut self.row_scales,
            &mut self.col_scales,
            max_sweeps,
        )
    }

    /// Compute row and column equilibration scales and apply `D_r^{-1} A D_c^{-1}` in place.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if allocating scale storage fails, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::Numeric`] (with
    /// `NumericError::Singular`) if any row or column is identically zero, or
    /// [`SolveError::OutOfRange`] if a scale factor or scaled entry overflows or underflows to
    /// zero.
    pub fn compute_and_apply<T: KernelScalar<Real = R>>(
        mat: MatrixViewMut<'_, T>,
    ) -> Result<Self, SolveError> {
        let mut eq = Self::empty();
        eq.compute_and_apply_reuse(mat)?;
        Ok(eq)
    }

    /// Compute equilibration scales without modifying `mat`, reusing `self`'s buffers with
    /// **zero heap allocations** whenever capacities are `>= (mat.nrows(), mat.ncols())`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if reserving scale storage fails, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::Numeric`] (with
    /// `NumericError::Singular`) if any row or column is identically zero, or
    /// [`SolveError::OutOfRange`] if a scale factor or scaled entry overflows or underflows to
    /// zero.
    pub fn compute_into<T: KernelScalar<Real = R>>(
        &mut self,
        mat: MatrixView<'_, T>,
    ) -> Result<(), SolveError> {
        let (m, n) = mat.shape();
        self.reset_scales(m, n)?;
        if m == 0 || n == 0 {
            return Ok(());
        }

        for i in 0..m {
            let mut rmax = R::ZERO;
            for j in 0..n {
                let v = mat[(i, j)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                let a = v.abs();
                if a > rmax {
                    rmax = a;
                }
            }
            if rmax == R::ZERO {
                return Err(SolveError::singular(i));
            }
        }
        for j in 0..n {
            let mut cmax = R::ZERO;
            for i in 0..m {
                let a = mat[(i, j)].abs();
                if a > cmax {
                    cmax = a;
                }
            }
            if cmax == R::ZERO {
                return Err(SolveError::singular(j));
            }
        }

        let row_scales = &mut self.row_scales;
        let col_scales = &mut self.col_scales;

        for _sweep in 0..RUIZ_MAX_SWEEPS {
            let mut changed = false;

            for (i, r_scale) in row_scales.iter_mut().enumerate() {
                let rs = *r_scale;
                let mut rmax = R::ZERO;
                for (j, &cs) in col_scales.iter().enumerate() {
                    let a = div_entry_two_scales(mat[(i, j)], rs, cs)?.abs();
                    if a > rmax {
                        rmax = a;
                    }
                }
                if rmax == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                let dr = damped_pow2_sqrt(rmax);
                if dr != R::ONE {
                    changed = true;
                    let next_rs = rs * dr;
                    if !next_rs.is_finite() || next_rs == R::ZERO {
                        return Err(SolveError::OutOfRange);
                    }
                    *r_scale = next_rs;
                }
            }

            for (j, c_scale) in col_scales.iter_mut().enumerate() {
                let cs = *c_scale;
                let mut cmax = R::ZERO;
                for (i, &rs) in row_scales.iter().enumerate() {
                    let a = div_entry_two_scales(mat[(i, j)], rs, cs)?.abs();
                    if a > cmax {
                        cmax = a;
                    }
                }
                if cmax == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                let dc = damped_pow2_sqrt(cmax);
                if dc != R::ONE {
                    changed = true;
                    let next_cs = cs * dc;
                    if !next_cs.is_finite() || next_cs == R::ZERO {
                        return Err(SolveError::OutOfRange);
                    }
                    *c_scale = next_cs;
                }
            }

            if !changed {
                break;
            }
        }

        for (i, r_scale) in row_scales.iter_mut().enumerate() {
            let rs = *r_scale;
            let mut rmax = R::ZERO;
            for (j, &cs) in col_scales.iter().enumerate() {
                let a = div_entry_two_scales(mat[(i, j)], rs, cs)?.abs();
                if a > rmax {
                    rmax = a;
                }
            }
            if rmax == R::ZERO {
                return Err(SolveError::OutOfRange);
            }
            if rmax != R::ONE {
                let next_rs = rs * rmax;
                if !next_rs.is_finite() || next_rs == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                *r_scale = next_rs;
            }
        }
        for (j, c_scale) in col_scales.iter_mut().enumerate() {
            let cs = *c_scale;
            let mut cmax = R::ZERO;
            for (i, &rs) in row_scales.iter().enumerate() {
                let a = div_entry_two_scales(mat[(i, j)], rs, cs)?.abs();
                if a > cmax {
                    cmax = a;
                }
            }
            if cmax == R::ZERO {
                return Err(SolveError::OutOfRange);
            }
            if cmax != R::ONE {
                let next_cs = cs * cmax;
                if !next_cs.is_finite() || next_cs == R::ZERO {
                    return Err(SolveError::OutOfRange);
                }
                *c_scale = next_cs;
            }
        }

        Ok(())
    }

    /// Compute equilibration scales without modifying `mat`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if allocating scale storage fails, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::Numeric`] (with
    /// `NumericError::Singular`) if any row or column is identically zero, or
    /// [`SolveError::OutOfRange`] if a scale factor or scaled entry overflows or underflows to
    /// zero.
    pub fn compute<T: KernelScalar<Real = R>>(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        let mut eq = Self::empty();
        eq.compute_into(mat)?;
        Ok(eq)
    }

    /// Return the input/output scales `(rhs_scales, sol_scales)` for solving `op(A) x = b`.
    #[inline]
    pub fn scales_for(&self, trans: ConjTrans) -> (&[R], &[R]) {
        match trans {
            ConjTrans::NoTrans => (&self.row_scales, &self.col_scales),
            ConjTrans::Trans | ConjTrans::ConjTrans => (&self.col_scales, &self.row_scales),
        }
    }
}
