use broomstick_core::{Float as RealScalar, Scaled};
use broomstick_sum::ScaledSum;

/// Failure to factor or solve a fixed-size system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SolveError {
    /// The coefficient matrix is rectangular.
    #[error("matrix must be square")]
    NonSquare,

    /// Vector or scratch array dimensions do not match the matrix.
    #[error("incompatible matrix, vector or scale dimensions")]
    DimensionMismatch,

    /// A pivot is zero or numerically singular.
    #[error("matrix is singular or numerically singular")]
    Singular,

    /// An input or intermediate value is infinite or NaN.
    #[error("encountered a non-finite value")]
    NonFinite,

    /// Intermediate scaling or the solution is outside the backing float's range.
    #[error("numeric scaling or result exceeded representable range")]
    OutOfRange,

    /// The computed solution failed the componentwise backward-error check.
    #[error("solution failed componentwise backward-error check")]
    Inaccurate,
}

/// A pivoted LU factorization that retains the original matrix for residual checks.
#[derive(Clone, Copy, Debug)]
pub struct Lu<Rows, Values, Indices> {
    original: Rows,
    factors: Rows,
    row_scales: Values,
    column_scales: Values,
    permutation: Indices,
}

impl<F: RealScalar, const N: usize> Lu<[[F; N]; N], [F; N], [usize; N]> {
    /// Factor a square array using fixed-size storage inferred from the input.
    pub fn new(matrix: [[F; N]; N]) -> Result<Self, SolveError> {
        Self::factorize(matrix, [F::ZERO; N], [0; N])
    }
}

impl<Rows: Copy, Values: Copy, Indices> Lu<Rows, Values, Indices> {
    /// Factor a square matrix using caller-provided arrays for scales and pivots.
    pub fn factorize<F: RealScalar, Row: AsRef<[F]> + AsMut<[F]> + Copy>(
        original: Rows,
        scales: Values,
        permutation: Indices,
    ) -> Result<Self, SolveError>
    where
        Rows: AsRef<[Row]> + AsMut<[Row]>,
        Values: AsRef<[F]> + AsMut<[F]>,
        Indices: AsRef<[usize]> + AsMut<[usize]>,
    {
        let mut result = Self {
            original,
            factors: original,
            row_scales: scales,
            column_scales: scales,
            permutation,
        };
        factorize(
            result.factors.as_mut(),
            result.row_scales.as_mut(),
            result.column_scales.as_mut(),
            result.permutation.as_mut(),
        )?;

        Ok(result)
    }

    /// Solve into an equally sized output and check the backward error.
    pub fn solve<F: RealScalar, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F]>,
        Indices: AsRef<[usize]>,
    {
        let n = self.factors.as_ref().len();
        if rhs.len() != n || result.len() != n {
            return Err(SolveError::DimensionMismatch);
        }
        if rhs.iter().any(|value| !value.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        let run_solve = |target: &mut [F]| -> Result<(), SolveError> {
            let has_subnormal_rhs = n <= 16
                && rhs
                    .iter()
                    .any(|&v| v != F::zero() && v.abs() < F::MIN_POSITIVE);
            if has_subnormal_rhs {
                if let Err(SolveError::OutOfRange) = solve_scaled(
                    self.factors.as_ref(),
                    self.row_scales.as_ref(),
                    self.column_scales.as_ref(),
                    self.permutation.as_ref(),
                    rhs,
                    target,
                ) {
                    solve(
                        self.factors.as_ref(),
                        self.row_scales.as_ref(),
                        self.column_scales.as_ref(),
                        self.permutation.as_ref(),
                        rhs,
                        target,
                    )?;
                }
            } else {
                solve(
                    self.factors.as_ref(),
                    self.row_scales.as_ref(),
                    self.column_scales.as_ref(),
                    self.permutation.as_ref(),
                    rhs,
                    target,
                )?;
                if n <= 16
                    && target
                        .iter()
                        .any(|&v| v != F::zero() && v.abs() < F::MIN_POSITIVE)
                {
                    let mut refined = [F::zero(); 16];
                    if solve_scaled(
                        self.factors.as_ref(),
                        self.row_scales.as_ref(),
                        self.column_scales.as_ref(),
                        self.permutation.as_ref(),
                        rhs,
                        &mut refined[..n],
                    )
                    .is_ok()
                    {
                        target.copy_from_slice(&refined[..n]);
                    }
                }
            }
            validate(self.original.as_ref(), rhs, target)
        };

        const STACK_CANDIDATE_CAP: usize = 64;
        if n <= STACK_CANDIDATE_CAP {
            let mut candidate = [F::zero(); STACK_CANDIDATE_CAP];
            run_solve(&mut candidate[..n])?;
            result.copy_from_slice(&candidate[..n]);
            Ok(())
        } else {
            run_solve(result)
        }
    }
}

// Shared, allocation-free LU decomposition for uniform matrices and LinearMap.
// A is equilibrated by rows and columns before partial pivoting. permutation[i]
// identifies the original row represented by row i of the factorization.
fn factorize<F: RealScalar, Row: AsRef<[F]> + AsMut<[F]> + Copy>(
    matrix: &mut [Row],
    row_scales: &mut [F],
    column_scales: &mut [F],
    permutation: &mut [usize],
) -> Result<(), SolveError> {
    let n = matrix.len();
    if row_scales.len() != n || column_scales.len() != n || permutation.len() != n {
        return Err(SolveError::DimensionMismatch);
    }

    if matrix.iter().any(|row| row.as_ref().len() != n) {
        return Err(SolveError::NonSquare);
    }

    for (i, row) in matrix.iter_mut().enumerate() {
        permutation[i] = i;
        let mut scale = F::zero();

        for &value in row.as_ref() {
            if !value.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if value.abs() > scale {
                scale = value.abs();
            }
        }

        if scale == F::zero() {
            return Err(SolveError::Singular);
        }
        row_scales[i] = scale;

        for value in row.as_mut() {
            *value = div_entry(*value, scale)?;
        }
    }

    for (column, scale) in column_scales.iter_mut().enumerate() {
        *scale = F::zero();

        for row in matrix.iter() {
            let value = row.as_ref()[column].abs();

            if value > *scale {
                *scale = value;
            }
        }

        if *scale == F::zero() {
            return Err(SolveError::Singular);
        }

        for row in matrix.iter_mut() {
            row.as_mut()[column] = div_entry(row.as_ref()[column], *scale)?;
        }
    }

    let tolerance =
        F::EPSILON * F::from_usize(n.saturating_mul(8)).ok_or(SolveError::OutOfRange)?;

    for column in 0..n {
        let mut pivot = column;

        for row in column + 1..n {
            if matrix[row].as_ref()[column].abs() > matrix[pivot].as_ref()[column].abs() {
                pivot = row;
            }
        }

        if matrix[pivot].as_ref()[column].abs() <= tolerance {
            return Err(SolveError::Singular);
        }
        matrix.swap(column, pivot);
        permutation.swap(column, pivot);
        let pivot_row = matrix[column];

        for row in &mut matrix[column + 1..] {
            let factor = div_entry(row.as_ref()[column], pivot_row.as_ref()[column])?;
            row.as_mut()[column] = factor;

            for (entry, pivot_entry) in row.as_mut()[column + 1..]
                .iter_mut()
                .zip(&pivot_row.as_ref()[column + 1..])
            {
                *entry = (-factor).mul_add(*pivot_entry, *entry);

                if !entry.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }
    }

    Ok(())
}

fn solve<F: RealScalar, Row: AsRef<[F]>>(
    lu: &[Row],
    row_scales: &[F],
    column_scales: &[F],
    permutation: &[usize],
    rhs: &[F],
    result: &mut [F],
) -> Result<(), SolveError> {
    if rhs.iter().any(|value| !value.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    let attempt = |result: &mut [F], rhs_scale: F| {
        for (row, entries) in lu.iter().enumerate() {
            let original_row = permutation[row];
            let normalized = checked_div(rhs[original_row], rhs_scale)?;
            let mut value = checked_div(normalized, row_scales[original_row])?;

            for (&entry, &previous) in entries.as_ref()[..row].iter().zip(&result[..row]) {
                value = (-entry).mul_add(previous, value);
            }

            if !value.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            result[row] = value;
        }

        for row in (0..lu.len()).rev() {
            let mut value = result[row];

            for (&entry, &previous) in lu[row].as_ref()[row + 1..].iter().zip(&result[row + 1..]) {
                value = (-entry).mul_add(previous, value);
            }
            result[row] = checked_div(value, lu[row].as_ref()[row])?;
        }

        for (value, &scale) in result.iter_mut().zip(column_scales) {
            *value = rescale(*value, rhs_scale, scale)?;
        }

        Ok(())
    };

    match attempt(result, F::one()) {
        Ok(()) => Ok(()),
        Err(SolveError::OutOfRange) => {
            // A representable solution can have an unrepresentable equilibrated
            // RHS. Retry with a normalized RHS, restoring its scale at the end.
            // Keep the unscaled path first: normalization itself can lose small
            // components in a RHS whose components have widely differing scales.
            let scale = rhs
                .iter()
                .fold(F::zero(), |max, value| max.max(value.abs()));

            if scale == F::zero() || scale == F::one() {
                Err(SolveError::OutOfRange)
            } else {
                attempt(result, scale)
            }
        }

        Err(error) => Err(error),
    }
}

use broomstick_core::checked::{self, Underflow};
fn div_entry<F: RealScalar>(v: F, d: F) -> Result<F, SolveError> {
    let q = v / d;
    if !q.is_finite() {
        Err(SolveError::OutOfRange)
    } else {
        Ok(q)
    }
}
fn checked_div<F: RealScalar>(v: F, d: F) -> Result<F, SolveError> {
    checked::div(v, d, Underflow::RejectZero).map_err(|_| SolveError::OutOfRange)
}
fn rescale<F: RealScalar>(v: F, a: F, d: F) -> Result<F, SolveError> {
    checked::rescale(v, a, d, Underflow::RejectZero).map_err(|_| SolveError::OutOfRange)
}

#[inline]
fn scaled_div<F: RealScalar>(num: Scaled<F>, denom: F) -> Scaled<F> {
    num.quotient(Scaled::new(denom))
}

// Extended-exponent substitution for small systems involving subnormal numbers,
// retaining full mantissa precision on subnormal intermediates before final rounding.
fn solve_scaled<F: RealScalar, Row: AsRef<[F]>>(
    lu: &[Row],
    row_scales: &[F],
    column_scales: &[F],
    permutation: &[usize],
    rhs: &[F],
    result: &mut [F],
) -> Result<(), SolveError> {
    let n = lu.len();
    debug_assert!(n <= 16);
    let mut work = [Scaled::new(F::zero()); 16];

    for (row, entries) in lu.iter().enumerate() {
        let original_row = permutation[row];
        let mut acc = ScaledSum::new();
        acc.add(scaled_div(
            Scaled::new(rhs[original_row]),
            row_scales[original_row],
        ));
        for (&entry, &previous) in entries.as_ref()[..row].iter().zip(&work[..row]) {
            acc.add(Scaled::new(-entry).product(previous));
        }
        work[row] = acc.total();
        if !work[row].is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    let one = Scaled::new(F::one());
    for row in (0..n).rev() {
        let mut acc = ScaledSum::new();
        acc.add(work[row]);
        for (&entry, &previous) in lu[row].as_ref()[row + 1..].iter().zip(&work[row + 1..n]) {
            acc.add(Scaled::new(-entry).product(previous));
        }
        work[row] = scaled_div(acc.total(), lu[row].as_ref()[row]);
        if !work[row].is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    for ((dst, &w), &col_scale) in result.iter_mut().zip(&work[..n]).zip(column_scales) {
        let scaled_x = scaled_div(w, col_scale);
        let rounded = scaled_x.ratio(one);
        if !rounded.is_finite() || (!scaled_x.is_zero() && rounded == F::zero()) {
            return Err(SolveError::OutOfRange);
        }
        *dst = rounded;
    }
    Ok(())
}

// Componentwise backward error. Each product retains its own binary exponent;
// only terms within the same equation share an accumulation scale. Compare
// scaled values directly, without rounding the residual or its bound to zero.
// This checks a nearby system, not forward accuracy for an ill-conditioned one.
fn validate<F: RealScalar, Row: AsRef<[F]>>(
    matrix: &[Row],
    rhs: &[F],
    solution: &[F],
) -> Result<(), SolveError> {
    let tolerance = Scaled::new(
        F::EPSILON
            * F::from_usize(matrix.len().max(1).saturating_mul(64))
                .ok_or(SolveError::OutOfRange)?,
    );

    // A subnormal solution component rounds on a fixed grid. Its half-ulp
    // can itself be below the scalar range, so keep it in scaled form.
    let half_ulp =
        Scaled::new(F::zero().previous_float().abs()).product(Scaled::new(F::from_f64(0.5)));
    for (row, &b) in matrix.iter().zip(rhs) {
        let mut residual = ScaledSum::new();
        let mut magnitude = ScaledSum::new();
        // Allow one rounding step per row. Summing a floor per term could
        // hide errors in a coupled system with heavy cancellation.
        let mut largest_subnormal_coefficient = F::zero();
        let b = Scaled::new(b);
        residual.add(b.negative());
        magnitude.add(b.abs());

        for (&a, &x) in row.as_ref().iter().zip(solution) {
            let product = Scaled::new(a).product(Scaled::new(x));
            residual.add(product);
            magnitude.add(product.abs());
            if x != F::zero() && x.abs() < F::MIN_POSITIVE {
                largest_subnormal_coefficient = largest_subnormal_coefficient.max(a.abs());
            }
        }

        let rounding = Scaled::new(largest_subnormal_coefficient).product(half_ulp);
        if residual
            .total()
            .abs_greater_than(magnitude.total().product(tolerance).plus(rounding))
        {
            return Err(SolveError::Inaccurate);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn residuals_retain_independent_row_scales_and_unrepresentable_products() {
        macro_rules! check {
            ($f:ident) => {
                let u = $f::from_bits(1);
                let large = $f::MAX * 0.75;
                let matrix = [[1.0, 0.0], [0.0, u]];
                assert!(super::validate(&matrix, &[large, u], &[large, 1.0]).is_ok());
                assert_eq!(
                    super::validate(&matrix, &[large, u], &[large, 2.0]),
                    Err(crate::SolveError::Inaccurate)
                );
                assert_eq!(
                    super::validate(&matrix, &[large, u], &[large, 0.0]),
                    Err(crate::SolveError::Inaccurate)
                );
                assert!(super::validate(&[[large, large]], &[0.0], &[4.0, -4.0]).is_ok());
                assert_eq!(
                    super::validate(&[[large, large]], &[0.0], &[4.0, -3.0]),
                    Err(crate::SolveError::Inaccurate)
                );
            };
        }
        check!(f32);
        check!(f64);
    }

    #[test]
    fn residual_check_rejects_incorrect_solutions() {
        let a = [[1.0_f64, 0.0], [0.0, 1.0]];
        assert!(super::validate(&a, &[1.0, 2.0], &[1.0, 2.0]).is_ok());
        assert_eq!(
            super::validate(&a, &[1.0, 2.0], &[1.0, 3.0]),
            Err(crate::SolveError::Inaccurate)
        );
        let a = [[1e200, 1e-100], [1e200, -1e-100]];
        assert!(super::validate(&a, &[1e-200, -1e-200], &[0.0, 1e-100]).is_ok());
        assert_eq!(
            super::validate(&a, &[1e-200, -1e-200], &[0.0, 2e-100]),
            Err(crate::SolveError::Inaccurate)
        );
    }

    #[test]
    fn scaled_div_handles_subnormal_denominators() {
        let tiny = f64::from_bits(1);
        let q = super::scaled_div(super::Scaled::new(tiny), tiny);
        let val = q.ratio(super::Scaled::new(1.0_f64));
        assert_eq!(val, 1.0);

        let lu = crate::Lu::new([[tiny, 0.0], [0.0, 2.0]]).unwrap();
        let mut x = [0.0_f64; 2];
        lu.solve(&[tiny, 4.0], &mut x).unwrap();
        assert!((x[0] - 1.0).abs() <= 1e-14);
        assert!((x[1] - 2.0).abs() <= 1e-14);
    }

    #[test]
    fn factorize_allows_harmless_off_diagonal_underflow() {
        let lu = crate::Lu::new([[1e200_f64, 1e-200], [0.0, 1.0]]).unwrap();
        let mut x = [0.0_f64; 2];
        lu.solve(&[1e200, 3.0], &mut x).unwrap();
        assert!((x[0] - 1.0).abs() <= 1e-14);
        assert!((x[1] - 3.0).abs() <= 1e-14);
    }

    #[test]
    fn solve_does_not_clobber_output_when_validation_or_range_fails() {
        // Construct a system that factors cleanly (within tolerance) yet has an unrepresentable
        // solution (`1e300 / 1e-200 = inf` -> OutOfRange), and verify `out` stays untouched.
        let lu = crate::Lu::new([[1e-200_f64, 0.0], [0.0, 1.0]]).unwrap();
        let mut out = [42.0_f64, -7.0];
        assert_eq!(
            lu.solve(&[1e300, 1.0], &mut out),
            Err(crate::SolveError::OutOfRange)
        );
        assert_eq!(out, [42.0, -7.0]);

        // Also test a nearly singular system where `validate` rejects with `Inaccurate`.
        // Use f32 where a 2x2 near-singular matrix has pivot > 16*eps yet large residual on
        // carefully chosen RHS.
        let mut lu_bad = crate::Lu::new([[1.0_f64, 0.0], [0.0, 1.0]]).unwrap();
        // Perturb stored original to trigger `validate` failure without affecting factors.
        lu_bad.original[0][0] = 2.0;
        let mut out2 = [11.0_f64, 22.0];
        assert_eq!(
            lu_bad.solve(&[1.0, 1.0], &mut out2),
            Err(crate::SolveError::Inaccurate)
        );
        assert_eq!(out2, [11.0, 22.0]);
    }
}
