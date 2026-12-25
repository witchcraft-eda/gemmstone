use broomstick_core::checked::{self, Underflow};
use broomstick_core::{Arithmetic, Float, Magnitude, One, Scaled, Zero};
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

#[cfg(feature = "core")]
impl From<SolveError> for gemmstone_core::SolveError {
    #[inline]
    fn from(err: SolveError) -> Self {
        match err {
            SolveError::NonSquare => Self::NonSquare,
            SolveError::DimensionMismatch => Self::DimensionMismatch {
                expected: (0, 0),
                actual: (0, 0),
            },
            SolveError::Singular => Self::singular(0),
            SolveError::NonFinite => Self::NonFinite,
            SolveError::OutOfRange => Self::OutOfRange,
            SolveError::Inaccurate => Self::Inaccurate,
        }
    }
}

/// Marker wrapper storing the original matrix for post-solve componentwise backward-error
/// validation inside [`Lu`].
#[derive(Clone, Copy, Debug)]
pub struct Validated<Rows>(pub(crate) Rows);

/// Zero-sized marker for [`Lu`] that omits the original matrix copy and skips post-solve
/// backward-error validation, halving the matrix stack footprint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unchecked;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SolveMode {
    NoTrans,
    Trans,
    ConjTrans,
}

mod sealed {
    use super::{Unchecked, Validated};

    pub trait Validation<Row> {
        fn original_rows(&self) -> Option<&[Row]>;
    }

    impl<Rows: AsRef<[Row]>, Row> Validation<Row> for Validated<Rows> {
        #[inline]
        fn original_rows(&self) -> Option<&[Row]> {
            Some(self.0.as_ref())
        }
    }

    impl<Row> Validation<Row> for Unchecked {
        #[inline]
        fn original_rows(&self) -> Option<&[Row]> {
            None
        }
    }
}

/// A pivoted LU factorization with fixed, allocation-free storage for real or complex
/// [`Arithmetic`] scalars.
///
/// By default (`Mode = Validated<Rows>`), the factorization retains the original matrix to
/// verify componentwise backward error on each solve. Construct via [`Lu::new_unchecked`] or
/// [`Lu::factorize_unchecked`] (`Mode = Unchecked`) to halve the matrix stack footprint and
/// skip post-solve validation.
#[derive(Clone, Copy, Debug)]
pub struct Lu<Rows, Values, Indices, Mode = Validated<Rows>> {
    original: Mode,
    factors: Rows,
    row_scales: Values,
    column_scales: Values,
    permutation: Indices,
}

impl<F: Arithmetic, const N: usize> Lu<[[F; N]; N], [F::Real; N], [usize; N]> {
    /// Factor a square array using fixed-size storage inferred from the input, retaining the
    /// original matrix for post-solve componentwise backward-error validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if any entry is non-finite, [`SolveError::Singular`] if
    /// any row, column, or pivot is zero or numerically singular, or [`SolveError::OutOfRange`] if
    /// equilibration scaling overflows or the pivot tolerance cannot be represented.
    pub fn new(matrix: [[F; N]; N]) -> Result<Self, SolveError> {
        Self::factorize(matrix, [F::Real::ZERO; N], [0; N])
    }
}

impl<F: Arithmetic, const N: usize> Lu<[[F; N]; N], [F::Real; N], [usize; N], Unchecked> {
    /// Factor a square array without retaining the original matrix copy or running post-solve
    /// backward-error validation, halving the matrix stack footprint.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if any entry is non-finite, [`SolveError::Singular`] if
    /// any row, column, or pivot is zero or numerically singular, or [`SolveError::OutOfRange`] if
    /// equilibration scaling overflows or the pivot tolerance cannot be represented.
    pub fn new_unchecked(matrix: [[F; N]; N]) -> Result<Self, SolveError> {
        Self::factorize_unchecked(matrix, [F::Real::ZERO; N], [0; N])
    }
}

impl<Rows: Copy, Values: Copy, Indices> Lu<Rows, Values, Indices, Validated<Rows>> {
    /// Factor a square matrix using caller-provided arrays for scales and pivots, retaining
    /// the original matrix for post-solve validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `scales` or `permutation` does not match the
    /// row count, [`SolveError::NonSquare`] if any row length differs from the row count,
    /// [`SolveError::NonFinite`] if any entry is non-finite, [`SolveError::Singular`] if any row,
    /// column, or pivot is zero or numerically singular, or [`SolveError::OutOfRange`] if scaling
    /// overflows or the pivot tolerance cannot be represented.
    pub fn factorize<F: Arithmetic, Row: AsRef<[F]> + AsMut<[F]> + Copy>(
        original: Rows,
        scales: Values,
        permutation: Indices,
    ) -> Result<Self, SolveError>
    where
        Rows: AsRef<[Row]> + AsMut<[Row]>,
        Values: AsRef<[F::Real]> + AsMut<[F::Real]>,
        Indices: AsRef<[usize]> + AsMut<[usize]>,
    {
        let mut result = Self {
            original: Validated(original),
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
}

impl<Rows: Copy, Values: Copy, Indices> Lu<Rows, Values, Indices, Unchecked> {
    /// Factor a square matrix using caller-provided arrays for scales and pivots without
    /// retaining the original matrix or validating solves.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `scales` or `permutation` does not match the
    /// row count, [`SolveError::NonSquare`] if any row length differs from the row count,
    /// [`SolveError::NonFinite`] if any entry is non-finite, [`SolveError::Singular`] if any row,
    /// column, or pivot is zero or numerically singular, or [`SolveError::OutOfRange`] if scaling
    /// overflows or the pivot tolerance cannot be represented.
    pub fn factorize_unchecked<F: Arithmetic, Row: AsRef<[F]> + AsMut<[F]> + Copy>(
        matrix: Rows,
        scales: Values,
        permutation: Indices,
    ) -> Result<Self, SolveError>
    where
        Rows: AsRef<[Row]> + AsMut<[Row]>,
        Values: AsRef<[F::Real]> + AsMut<[F::Real]>,
        Indices: AsRef<[usize]> + AsMut<[usize]>,
    {
        let mut result = Self {
            original: Unchecked,
            factors: matrix,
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
}

impl<F: Arithmetic, const N: usize, Mode> Lu<[[F; N]; N], [F::Real; N], [usize; N], Mode> {
    /// Compute `det(A)` from the LU factors, permutation parity, and equilibration scales
    /// using extended-range [`Scaled`] products.
    pub fn determinant(&self) -> F {
        compute_determinant(
            &self.factors,
            &self.row_scales,
            &self.column_scales,
            &self.permutation,
        )
    }

    /// Solve `A * x = rhs` and return the fixed-size solution array, validating the backward
    /// error unless constructed unchecked.
    ///
    /// Uses stack-allocated extended-exponent arithmetic for any `N` whenever subnormals occur.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if intermediate substitution or unscaling overflows or loses a
    /// nonzero component, or [`SolveError::Inaccurate`] if post-solve backward-error validation
    /// fails in [`Validated`] mode.
    pub fn solve_array(&self, rhs: &[F; N]) -> Result<[F; N], SolveError>
    where
        Mode: sealed::Validation<[F; N]>,
    {
        self.solve_array_with_mode(rhs, SolveMode::NoTrans, true)
    }

    /// Solve `Aᵀ * x = rhs` and return the fixed-size solution array.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if intermediate substitution or unscaling overflows or loses a
    /// nonzero component, or [`SolveError::Inaccurate`] if post-solve backward-error validation
    /// fails in [`Validated`] mode.
    pub fn solve_trans_array(&self, rhs: &[F; N]) -> Result<[F; N], SolveError>
    where
        Mode: sealed::Validation<[F; N]>,
    {
        self.solve_array_with_mode(rhs, SolveMode::Trans, true)
    }

    /// Solve `Aᴴ * x = rhs` and return the fixed-size solution array.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if intermediate substitution or unscaling overflows or loses a
    /// nonzero component, or [`SolveError::Inaccurate`] if post-solve backward-error validation
    /// fails in [`Validated`] mode.
    pub fn solve_conj_trans_array(&self, rhs: &[F; N]) -> Result<[F; N], SolveError>
    where
        Mode: sealed::Validation<[F; N]>,
    {
        self.solve_array_with_mode(rhs, SolveMode::ConjTrans, true)
    }

    /// Solve `A * x = rhs` into a fixed-size array without running backward-error validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if intermediate substitution or unscaling overflows or loses a
    /// nonzero component.
    pub fn solve_array_unchecked(&self, rhs: &[F; N]) -> Result<[F; N], SolveError>
    where
        Mode: sealed::Validation<[F; N]>,
    {
        self.solve_array_with_mode(rhs, SolveMode::NoTrans, false)
    }

    /// Solve `Aᵀ * x = rhs` into a fixed-size array without running backward-error validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if intermediate substitution or unscaling overflows or loses a
    /// nonzero component.
    pub fn solve_trans_array_unchecked(&self, rhs: &[F; N]) -> Result<[F; N], SolveError>
    where
        Mode: sealed::Validation<[F; N]>,
    {
        self.solve_array_with_mode(rhs, SolveMode::Trans, false)
    }

    /// Solve `Aᴴ * x = rhs` into a fixed-size array without running backward-error validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if intermediate substitution or unscaling overflows or loses a
    /// nonzero component.
    pub fn solve_conj_trans_array_unchecked(&self, rhs: &[F; N]) -> Result<[F; N], SolveError>
    where
        Mode: sealed::Validation<[F; N]>,
    {
        self.solve_array_with_mode(rhs, SolveMode::ConjTrans, false)
    }

    fn solve_array_with_mode(
        &self,
        rhs: &[F; N],
        mode: SolveMode,
        validate_result: bool,
    ) -> Result<[F; N], SolveError>
    where
        Mode: sealed::Validation<[F; N]>,
    {
        if rhs.iter().any(|value| !value.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        let mut out = [F::zero(); N];
        if rhs.iter().any(|&v| has_subnormal_component(v)) {
            if let Err(SolveError::OutOfRange) = solve_scaled_array(
                &self.factors,
                &self.row_scales,
                &self.column_scales,
                &self.permutation,
                rhs,
                &mut out,
                mode,
            ) {
                solve_core(
                    &self.factors,
                    &self.row_scales,
                    &self.column_scales,
                    &self.permutation,
                    rhs,
                    &mut out,
                    mode,
                )?;
            }
        } else {
            solve_core(
                &self.factors,
                &self.row_scales,
                &self.column_scales,
                &self.permutation,
                rhs,
                &mut out,
                mode,
            )?;
            if out.iter().any(|&v| has_subnormal_component(v)) {
                let mut refined = [F::zero(); N];
                if solve_scaled_array(
                    &self.factors,
                    &self.row_scales,
                    &self.column_scales,
                    &self.permutation,
                    rhs,
                    &mut refined,
                    mode,
                )
                .is_ok()
                {
                    out = refined;
                }
            }
        }
        if validate_result && let Some(orig) = self.original.original_rows() {
            validate(orig, rhs, &out, mode)?;
        }
        Ok(out)
    }
}

impl<Rows, Values, Indices, Mode> Lu<Rows, Values, Indices, Mode> {
    /// Drop the retained original matrix copy, converting into an unchecked factorization.
    #[inline]
    pub fn into_unchecked(self) -> Lu<Rows, Values, Indices, Unchecked> {
        Lu {
            original: Unchecked,
            factors: self.factors,
            row_scales: self.row_scales,
            column_scales: self.column_scales,
            permutation: self.permutation,
        }
    }

    /// Compute `det(A)` from custom storage containers.
    pub fn determinant_with<F: Arithmetic, Row: AsRef<[F]>>(&self) -> F
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
    {
        compute_determinant(
            self.factors.as_ref(),
            self.row_scales.as_ref(),
            self.column_scales.as_ref(),
            self.permutation.as_ref(),
        )
    }

    /// Solve `A * x = rhs` into an equally sized output and check the backward error
    /// (unless constructed unchecked).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `result.len()` differs from the
    /// system dimension, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if substitution or unscaling overflows or loses a nonzero
    /// component, or [`SolveError::Inaccurate`] if post-solve backward-error validation fails in
    /// [`Validated`] mode.
    pub fn solve<F: Arithmetic, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
        Mode: sealed::Validation<Row>,
    {
        self.solve_with_mode(rhs, result, SolveMode::NoTrans, true)
    }

    /// Solve `Aᵀ * x = rhs` into an equally sized output and check the backward error
    /// (unless constructed unchecked).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `result.len()` differs from the
    /// system dimension, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if substitution or unscaling overflows or loses a nonzero
    /// component, or [`SolveError::Inaccurate`] if post-solve backward-error validation fails in
    /// [`Validated`] mode.
    pub fn solve_trans<F: Arithmetic, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
        Mode: sealed::Validation<Row>,
    {
        self.solve_with_mode(rhs, result, SolveMode::Trans, true)
    }

    /// Solve `Aᴴ * x = rhs` into an equally sized output and check the backward error
    /// (unless constructed unchecked).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `result.len()` differs from the
    /// system dimension, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if substitution or unscaling overflows or loses a nonzero
    /// component, or [`SolveError::Inaccurate`] if post-solve backward-error validation fails in
    /// [`Validated`] mode.
    pub fn solve_conj_trans<F: Arithmetic, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
        Mode: sealed::Validation<Row>,
    {
        self.solve_with_mode(rhs, result, SolveMode::ConjTrans, true)
    }

    /// Solve `A * x = rhs` into `result` without running post-solve backward-error validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `result.len()` differs from the
    /// system dimension, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if substitution or unscaling overflows or loses a nonzero
    /// component.
    pub fn solve_unchecked<F: Arithmetic, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
        Mode: sealed::Validation<Row>,
    {
        self.solve_with_mode(rhs, result, SolveMode::NoTrans, false)
    }

    /// Solve `Aᵀ * x = rhs` into `result` without running post-solve backward-error validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `result.len()` differs from the
    /// system dimension, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if substitution or unscaling overflows or loses a nonzero
    /// component.
    pub fn solve_trans_unchecked<F: Arithmetic, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
        Mode: sealed::Validation<Row>,
    {
        self.solve_with_mode(rhs, result, SolveMode::Trans, false)
    }

    /// Solve `Aᴴ * x = rhs` into `result` without running post-solve backward-error validation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `result.len()` differs from the
    /// system dimension, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if substitution or unscaling overflows or loses a nonzero
    /// component.
    pub fn solve_conj_trans_unchecked<F: Arithmetic, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
        Mode: sealed::Validation<Row>,
    {
        self.solve_with_mode(rhs, result, SolveMode::ConjTrans, false)
    }

    fn solve_with_mode<F: Arithmetic, Row: AsRef<[F]>>(
        &self,
        rhs: &[F],
        result: &mut [F],
        mode: SolveMode,
        validate_result: bool,
    ) -> Result<(), SolveError>
    where
        Rows: AsRef<[Row]>,
        Values: AsRef<[F::Real]>,
        Indices: AsRef<[usize]>,
        Mode: sealed::Validation<Row>,
    {
        const STACK_CAP: usize = 64;

        let n = self.factors.as_ref().len();
        if rhs.len() != n || result.len() != n {
            return Err(SolveError::DimensionMismatch);
        }
        if rhs.iter().any(|value| !value.is_finite()) {
            return Err(SolveError::NonFinite);
        }

        let run_solve = |target: &mut [F]| -> Result<(), SolveError> {
            let has_subnormal_rhs =
                n <= STACK_CAP && rhs.iter().any(|&v| has_subnormal_component(v));
            if has_subnormal_rhs {
                if let Err(SolveError::OutOfRange) = solve_scaled_fixed::<F, Row, STACK_CAP>(
                    self.factors.as_ref(),
                    self.row_scales.as_ref(),
                    self.column_scales.as_ref(),
                    self.permutation.as_ref(),
                    rhs,
                    target,
                    mode,
                ) {
                    solve_core(
                        self.factors.as_ref(),
                        self.row_scales.as_ref(),
                        self.column_scales.as_ref(),
                        self.permutation.as_ref(),
                        rhs,
                        target,
                        mode,
                    )?;
                }
            } else {
                solve_core(
                    self.factors.as_ref(),
                    self.row_scales.as_ref(),
                    self.column_scales.as_ref(),
                    self.permutation.as_ref(),
                    rhs,
                    target,
                    mode,
                )?;
                if n <= STACK_CAP && target.iter().any(|&v| has_subnormal_component(v)) {
                    let mut refined = [F::zero(); STACK_CAP];
                    if solve_scaled_fixed::<F, Row, STACK_CAP>(
                        self.factors.as_ref(),
                        self.row_scales.as_ref(),
                        self.column_scales.as_ref(),
                        self.permutation.as_ref(),
                        rhs,
                        &mut refined[..n],
                        mode,
                    )
                    .is_ok()
                    {
                        target.copy_from_slice(&refined[..n]);
                    }
                }
            }
            if validate_result && let Some(orig) = self.original.original_rows() {
                validate(orig, rhs, target, mode)?;
            }
            Ok(())
        };

        if n <= STACK_CAP {
            let mut candidate = [F::zero(); STACK_CAP];
            run_solve(&mut candidate[..n])?;
            result.copy_from_slice(&candidate[..n]);
            Ok(())
        } else {
            run_solve(result)
        }
    }
}

#[inline]
fn has_subnormal_component<F: Arithmetic>(v: F) -> bool {
    let re = v.real();
    if re != F::Real::ZERO && re.abs() < F::Real::MIN_POSITIVE {
        return true;
    }
    let im = v.imag();
    im != F::Real::ZERO && im.abs() < F::Real::MIN_POSITIVE
}

#[inline]
fn extract_imag_unit<F: Arithmetic>(sample: F) -> Option<F> {
    let im = sample.imag();
    if im == F::Real::ZERO || !im.is_finite() {
        return None;
    }
    let pure_imag = sample - F::from_real(sample.real());
    let unit = pure_imag.scale_ratio(F::Real::ONE, im);
    unit.is_finite().then_some(unit)
}

fn find_imag_unit<F: Arithmetic, Row: AsRef<[F]>>(lu: &[Row], rhs: &[F]) -> Option<F> {
    for &v in rhs {
        if let Some(u) = extract_imag_unit(v) {
            return Some(u);
        }
    }
    for row in lu {
        for &v in row.as_ref() {
            if let Some(u) = extract_imag_unit(v) {
                return Some(u);
            }
        }
    }
    None
}

fn permutation_is_odd(perm: &[usize]) -> bool {
    let n = perm.len();
    let mut cycles = 0usize;
    for i in 0..n {
        let mut cur = perm[i];
        let mut is_min = true;
        let mut steps = 0usize;
        while cur != i && steps < n {
            if cur < i || cur >= n {
                is_min = false;
                break;
            }
            cur = perm[cur];
            steps += 1;
        }
        if is_min && cur == i {
            cycles += 1;
        }
    }
    !(n - cycles).is_multiple_of(2)
}

fn compute_determinant<F: Arithmetic, Row: AsRef<[F]>>(
    factors: &[Row],
    row_scales: &[F::Real],
    column_scales: &[F::Real],
    permutation: &[usize],
) -> F {
    let n = factors.len();
    if n == 0 {
        return F::one();
    }

    let mut phase = if permutation_is_odd(permutation) {
        -F::one()
    } else {
        F::one()
    };
    let mut mag = Scaled::new(F::Real::ONE);

    for i in 0..n {
        let u_ii = factors[i].as_ref()[i];
        if !u_ii.is_finite() {
            return u_ii;
        }
        let u_abs = scalar_abs(u_ii);
        if u_abs == F::Real::ZERO {
            return F::zero();
        }
        mag = mag
            .product(Scaled::new(u_abs))
            .product(Scaled::new(row_scales[i]))
            .product(Scaled::new(column_scales[i]));
        let unit = u_ii.scale_ratio(F::Real::ONE, u_abs);
        phase *= unit;
        if (i & 15) == 15 {
            let pa = scalar_abs(phase);
            if pa > F::Real::ZERO {
                phase = phase.scale_ratio(F::Real::ONE, pa);
            }
        }
    }

    let pa = scalar_abs(phase);
    if pa > F::Real::ZERO {
        phase = phase.scale_ratio(F::Real::ONE, pa);
    }
    let one = Scaled::new(F::Real::ONE);
    if let Some(imag_unit) = extract_imag_unit(phase) {
        let re = Scaled::new(phase.real()).product(mag).ratio(one);
        let im = Scaled::new(phase.imag()).product(mag).ratio(one);
        F::from_real(re) + imag_unit.scale(im)
    } else {
        let mag_val = mag.ratio(one);
        if phase.real() < F::Real::ZERO {
            F::from_real(-mag_val)
        } else {
            F::from_real(mag_val)
        }
    }
}

#[inline]
fn scalar_abs<F: Arithmetic>(v: F) -> F::Real {
    let ar = v.real().abs();
    let ai = v.imag().abs();
    if ai == F::Real::ZERO {
        ar
    } else if ar == F::Real::ZERO {
        ai
    } else {
        v.abs()
    }
}

// Shared, allocation-free LU decomposition.
// A is equilibrated by rows and columns before partial pivoting: A = D_r P^T L U D_c.
// permutation[i] identifies the original row represented by row i of the factorization.
fn factorize<F: Arithmetic, Row: AsRef<[F]> + AsMut<[F]> + Copy>(
    matrix: &mut [Row],
    row_scales: &mut [F::Real],
    column_scales: &mut [F::Real],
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
        let mut scale = F::Real::ZERO;

        for &value in row.as_ref() {
            if !value.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let abs = scalar_abs(value);
            if abs > scale {
                scale = abs;
            }
        }

        if scale == F::Real::ZERO {
            return Err(SolveError::Singular);
        }
        row_scales[i] = scale;

        for value in row.as_mut() {
            *value = div_real_entry(*value, scale)?;
        }
    }

    for (column, scale) in column_scales.iter_mut().enumerate() {
        *scale = F::Real::ZERO;

        for row in matrix.iter() {
            let value = scalar_abs(row.as_ref()[column]);

            if value > *scale {
                *scale = value;
            }
        }

        if *scale == F::Real::ZERO {
            return Err(SolveError::Singular);
        }

        for row in matrix.iter_mut() {
            row.as_mut()[column] = div_real_entry(row.as_ref()[column], *scale)?;
        }
    }

    let tolerance = F::Real::EPSILON
        * F::Real::from_usize(n.saturating_mul(8)).ok_or(SolveError::OutOfRange)?;

    for column in 0..n {
        let mut pivot = column;

        for row in column + 1..n {
            if scalar_abs(matrix[row].as_ref()[column]) > scalar_abs(matrix[pivot].as_ref()[column])
            {
                pivot = row;
            }
        }

        if scalar_abs(matrix[pivot].as_ref()[column]) <= tolerance {
            return Err(SolveError::Singular);
        }
        matrix.swap(column, pivot);
        permutation.swap(column, pivot);
        let pivot_row = matrix[column];

        for row in &mut matrix[column + 1..] {
            let factor = div_scalar_entry(row.as_ref()[column], pivot_row.as_ref()[column])?;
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

// Apply `out[perm[i]] = in[i]` in place with zero heap or stack allocation.
fn apply_inv_perm_in_place<F: Copy>(result: &mut [F], perm: &[usize]) {
    let n = result.len();
    for i in 0..n {
        let mut cur = perm[i];
        let mut is_min = true;
        let mut steps = 0usize;
        while cur != i && steps < n {
            if cur < i || cur >= n {
                is_min = false;
                break;
            }
            cur = perm[cur];
            steps += 1;
        }
        if !is_min || cur != i {
            continue;
        }
        let mut pos = i;
        let mut val = result[i];
        loop {
            let nxt = perm[pos];
            core::mem::swap(&mut val, &mut result[nxt]);
            pos = nxt;
            if pos == i {
                break;
            }
        }
    }
}

fn solve_core<F: Arithmetic, Row: AsRef<[F]>>(
    lu: &[Row],
    row_scales: &[F::Real],
    column_scales: &[F::Real],
    permutation: &[usize],
    rhs: &[F],
    result: &mut [F],
    mode: SolveMode,
) -> Result<(), SolveError> {
    if rhs.iter().any(|value| !value.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    let n = lu.len();
    let attempt = |result: &mut [F], rhs_scale: F::Real| -> Result<(), SolveError> {
        match mode {
            SolveMode::NoTrans => {
                for (row, entries) in lu.iter().enumerate() {
                    let original_row = permutation[row];
                    let normalized = checked_div_real(rhs[original_row], rhs_scale)?;
                    let mut value = checked_div_real(normalized, row_scales[original_row])?;

                    for (&entry, &previous) in entries.as_ref()[..row].iter().zip(&result[..row]) {
                        value = (-entry).mul_add(previous, value);
                    }

                    if !value.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    result[row] = value;
                }

                for row in (0..n).rev() {
                    let mut value = result[row];

                    for (&entry, &previous) in
                        lu[row].as_ref()[row + 1..].iter().zip(&result[row + 1..])
                    {
                        value = (-entry).mul_add(previous, value);
                    }
                    result[row] = checked_div_scalar(value, lu[row].as_ref()[row])?;
                }

                for (value, &scale) in result.iter_mut().zip(column_scales) {
                    *value = rescale(*value, rhs_scale, scale)?;
                }
            }
            SolveMode::Trans | SolveMode::ConjTrans => {
                let conj = mode == SolveMode::ConjTrans;
                let op = |v: F| if conj { v.conj() } else { v };

                // Forward solve op(U) * w = D_c^{-1} * (b / rhs_scale).
                for row in 0..n {
                    let normalized = checked_div_real(rhs[row], rhs_scale)?;
                    let mut value = checked_div_real(normalized, column_scales[row])?;

                    for (k, &prev) in result[..row].iter().enumerate() {
                        let u_kr = op(lu[k].as_ref()[row]);
                        value = (-u_kr).mul_add(prev, value);
                    }
                    if !value.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    result[row] = checked_div_scalar(value, op(lu[row].as_ref()[row]))?;
                }

                // Backward solve op(L) * y = w (unit diagonal).
                for row in (0..n).rev() {
                    let mut value = result[row];
                    for k in (row + 1)..n {
                        let l_kr = op(lu[k].as_ref()[row]);
                        value = (-l_kr).mul_add(result[k], value);
                    }
                    if !value.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    result[row] = value;
                }

                // Apply P^T in place, then unscale by D_r^{-1} * rhs_scale.
                apply_inv_perm_in_place(result, permutation);
                for (value, &scale) in result.iter_mut().zip(row_scales) {
                    *value = rescale(*value, rhs_scale, scale)?;
                }
            }
        }

        Ok(())
    };

    match attempt(result, F::Real::ONE) {
        Ok(()) => Ok(()),
        Err(SolveError::OutOfRange) => {
            // A representable solution can have an unrepresentable equilibrated
            // RHS. Retry with a normalized RHS, restoring its scale at the end.
            let scale = rhs
                .iter()
                .fold(F::Real::ZERO, |max, value| max.max(scalar_abs(*value)));

            if scale == F::Real::ZERO || scale == F::Real::ONE {
                Err(SolveError::OutOfRange)
            } else {
                attempt(result, scale)
            }
        }
        Err(error) => Err(error),
    }
}

fn div_real_entry<F: Arithmetic>(v: F, d: F::Real) -> Result<F, SolveError> {
    let q = v.scale_ratio(F::Real::ONE, d);
    if !q.is_finite() {
        Err(SolveError::OutOfRange)
    } else {
        Ok(q)
    }
}

fn div_scalar_entry<F: Arithmetic>(v: F, d: F) -> Result<F, SolveError> {
    let q = v / d;
    if !q.is_finite() {
        Err(SolveError::OutOfRange)
    } else {
        Ok(q)
    }
}

fn checked_div_real<F: Arithmetic>(v: F, d: F::Real) -> Result<F, SolveError> {
    checked::div(v, d, Underflow::RejectZero).map_err(|_| SolveError::OutOfRange)
}

fn checked_div_scalar<F: Arithmetic>(v: F, d: F) -> Result<F, SolveError> {
    if d.imag() == F::Real::ZERO {
        return checked::div(v, d.real(), Underflow::RejectZero)
            .map_err(|_| SolveError::OutOfRange);
    }
    if !v.is_finite() || !d.is_finite() || d == F::zero() {
        return Err(SolveError::OutOfRange);
    }
    if v == F::zero() {
        return Ok(F::zero());
    }
    let q = v / d;
    if !q.is_finite() || q == F::zero() {
        Err(SolveError::OutOfRange)
    } else {
        Ok(q)
    }
}

fn rescale<F: Arithmetic>(v: F, a: F::Real, d: F::Real) -> Result<F, SolveError> {
    checked::rescale(v, a, d, Underflow::RejectZero).map_err(|_| SolveError::OutOfRange)
}

#[derive(Clone, Copy)]
struct ScaledScalar<R: Float> {
    re: Scaled<R>,
    im: Scaled<R>,
}

impl<R: Float> ScaledScalar<R> {
    #[inline]
    fn zero() -> Self {
        Self {
            re: Scaled::new(R::ZERO),
            im: Scaled::new(R::ZERO),
        }
    }

    #[inline]
    fn from_scalar<F: Arithmetic<Real = R>>(v: F) -> Self {
        Self {
            re: Scaled::new(v.real()),
            im: Scaled::new(v.imag()),
        }
    }

    #[inline]
    fn is_finite(self, has_imag: bool) -> bool {
        self.re.is_finite() && (!has_imag || self.im.is_finite())
    }

    #[inline]
    fn div_real(self, d: R, has_imag: bool) -> Self {
        let sd = Scaled::new(d);
        Self {
            re: self.re.quotient(sd),
            im: if has_imag {
                self.im.quotient(sd)
            } else {
                Scaled::new(R::ZERO)
            },
        }
    }

    #[inline]
    fn div_scalar<F: Arithmetic<Real = R>>(self, d: F, has_imag: bool) -> Self {
        if !has_imag || d.imag() == R::ZERO {
            return self.div_real(d.real(), has_imag);
        }
        let s = d.real().abs().max(d.imag().abs());
        if s == R::ZERO || !s.is_finite() {
            return Self {
                re: Scaled::new(R::INFINITY),
                im: Scaled::new(R::INFINITY),
            };
        }
        let ss = Scaled::new(s);
        let dr = Scaled::new(d.real()).quotient(ss);
        let di = Scaled::new(d.imag()).quotient(ss);
        let denom = ss.product(dr.product(dr).plus(di.product(di)));
        let num_re = self.re.product(dr).plus(self.im.product(di));
        let num_im = self.im.product(dr).plus(self.re.product(di).negative());
        Self {
            re: num_re.quotient(denom),
            im: num_im.quotient(denom),
        }
    }

    #[inline]
    fn into_unscaled<F: Arithmetic<Real = R>>(
        self,
        scale: R,
        imag_unit: Option<F>,
    ) -> Result<F, SolveError> {
        let one = Scaled::new(R::ONE);
        let scaled = self.div_real(scale, imag_unit.is_some());
        let re = scaled.re.ratio(one);
        let Some(unit) = imag_unit else {
            if !re.is_finite() || (!scaled.re.is_zero() && re == R::ZERO) {
                return Err(SolveError::OutOfRange);
            }
            return Ok(F::from_real(re));
        };
        let im = scaled.im.ratio(one);
        if !re.is_finite()
            || !im.is_finite()
            || ((!scaled.re.is_zero() || !scaled.im.is_zero()) && re == R::ZERO && im == R::ZERO)
        {
            return Err(SolveError::OutOfRange);
        }
        Ok(F::from_real(re) + unit.scale(im))
    }
}

#[inline]
fn scaled_sub_mul<F: Arithmetic>(
    acc_re: &mut ScaledSum<F::Real>,
    acc_im: &mut ScaledSum<F::Real>,
    coeff: F,
    val: ScaledScalar<F::Real>,
    has_imag: bool,
) {
    let neg_c = -coeff;
    if !has_imag {
        acc_re.add(Scaled::new(neg_c.real()).product(val.re));
    } else {
        let cr = Scaled::new(neg_c.real());
        let ci = Scaled::new(neg_c.imag());
        acc_re.add(cr.product(val.re));
        acc_re.add(ci.product(val.im).negative());
        acc_im.add(cr.product(val.im));
        acc_im.add(ci.product(val.re));
    }
}

#[inline(never)]
fn solve_scaled_fixed<F: Arithmetic, Row: AsRef<[F]>, const CAP: usize>(
    lu: &[Row],
    row_scales: &[F::Real],
    column_scales: &[F::Real],
    permutation: &[usize],
    rhs: &[F],
    result: &mut [F],
    mode: SolveMode,
) -> Result<(), SolveError> {
    let mut work = [ScaledScalar::zero(); CAP];
    solve_scaled_with_buf(
        lu,
        row_scales,
        column_scales,
        permutation,
        rhs,
        result,
        &mut work[..lu.len()],
        mode,
    )
}

#[inline(never)]
fn solve_scaled_array<F: Arithmetic, const N: usize>(
    lu: &[[F; N]; N],
    row_scales: &[F::Real; N],
    column_scales: &[F::Real; N],
    permutation: &[usize; N],
    rhs: &[F; N],
    result: &mut [F; N],
    mode: SolveMode,
) -> Result<(), SolveError> {
    let mut work = [ScaledScalar::zero(); N];
    solve_scaled_with_buf(
        lu,
        row_scales,
        column_scales,
        permutation,
        rhs,
        result,
        &mut work,
        mode,
    )
}

// Extended-exponent substitution retaining full mantissa precision on subnormal intermediates
// before final rounding.
#[allow(clippy::too_many_arguments)]
fn solve_scaled_with_buf<F: Arithmetic, Row: AsRef<[F]>>(
    lu: &[Row],
    row_scales: &[F::Real],
    column_scales: &[F::Real],
    permutation: &[usize],
    rhs: &[F],
    result: &mut [F],
    work: &mut [ScaledScalar<F::Real>],
    mode: SolveMode,
) -> Result<(), SolveError> {
    let n = lu.len();
    let imag_unit = find_imag_unit(lu, rhs);
    let has_imag = imag_unit.is_some();

    match mode {
        SolveMode::NoTrans => {
            for (row, entries) in lu.iter().enumerate() {
                let original_row = permutation[row];
                let init = ScaledScalar::from_scalar(rhs[original_row])
                    .div_real(row_scales[original_row], has_imag);
                let mut acc_re = ScaledSum::new();
                let mut acc_im = ScaledSum::new();
                acc_re.add(init.re);
                if has_imag {
                    acc_im.add(init.im);
                }
                for (&entry, &previous) in entries.as_ref()[..row].iter().zip(&work[..row]) {
                    scaled_sub_mul(&mut acc_re, &mut acc_im, entry, previous, has_imag);
                }
                work[row] = ScaledScalar {
                    re: acc_re.total(),
                    im: if has_imag {
                        acc_im.total()
                    } else {
                        Scaled::new(F::Real::ZERO)
                    },
                };
                if !work[row].is_finite(has_imag) {
                    return Err(SolveError::OutOfRange);
                }
            }

            for row in (0..n).rev() {
                let mut acc_re = ScaledSum::new();
                let mut acc_im = ScaledSum::new();
                acc_re.add(work[row].re);
                if has_imag {
                    acc_im.add(work[row].im);
                }
                for (&entry, &previous) in lu[row].as_ref()[row + 1..].iter().zip(&work[row + 1..n])
                {
                    scaled_sub_mul(&mut acc_re, &mut acc_im, entry, previous, has_imag);
                }
                let sum = ScaledScalar {
                    re: acc_re.total(),
                    im: if has_imag {
                        acc_im.total()
                    } else {
                        Scaled::new(F::Real::ZERO)
                    },
                };
                work[row] = sum.div_scalar(lu[row].as_ref()[row], has_imag);
                if !work[row].is_finite(has_imag) {
                    return Err(SolveError::OutOfRange);
                }
            }

            for ((dst, &w), &col_scale) in result.iter_mut().zip(work.iter()).zip(column_scales) {
                *dst = w.into_unscaled(col_scale, imag_unit)?;
            }
        }
        SolveMode::Trans | SolveMode::ConjTrans => {
            let conj = mode == SolveMode::ConjTrans;
            let op = |v: F| if conj { v.conj() } else { v };

            for row in 0..n {
                let init =
                    ScaledScalar::from_scalar(rhs[row]).div_real(column_scales[row], has_imag);
                let mut acc_re = ScaledSum::new();
                let mut acc_im = ScaledSum::new();
                acc_re.add(init.re);
                if has_imag {
                    acc_im.add(init.im);
                }
                for (k, &prev) in work[..row].iter().enumerate() {
                    scaled_sub_mul(
                        &mut acc_re,
                        &mut acc_im,
                        op(lu[k].as_ref()[row]),
                        prev,
                        has_imag,
                    );
                }
                let sum = ScaledScalar {
                    re: acc_re.total(),
                    im: if has_imag {
                        acc_im.total()
                    } else {
                        Scaled::new(F::Real::ZERO)
                    },
                };
                work[row] = sum.div_scalar(op(lu[row].as_ref()[row]), has_imag);
                if !work[row].is_finite(has_imag) {
                    return Err(SolveError::OutOfRange);
                }
            }

            for row in (0..n).rev() {
                let mut acc_re = ScaledSum::new();
                let mut acc_im = ScaledSum::new();
                acc_re.add(work[row].re);
                if has_imag {
                    acc_im.add(work[row].im);
                }
                for (k, &prev) in work[row + 1..n].iter().enumerate() {
                    scaled_sub_mul(
                        &mut acc_re,
                        &mut acc_im,
                        op(lu[row + 1 + k].as_ref()[row]),
                        prev,
                        has_imag,
                    );
                }
                work[row] = ScaledScalar {
                    re: acc_re.total(),
                    im: if has_imag {
                        acc_im.total()
                    } else {
                        Scaled::new(F::Real::ZERO)
                    },
                };
                if !work[row].is_finite(has_imag) {
                    return Err(SolveError::OutOfRange);
                }
            }

            for (row, &w) in work.iter().enumerate() {
                let orig = permutation[row];
                result[orig] = w.into_unscaled(row_scales[orig], imag_unit)?;
            }
        }
    }

    Ok(())
}

// Componentwise backward error. Each product retains its own binary exponent;
// only terms within the same equation share an accumulation scale. Compare
// scaled values directly, without rounding the residual or its bound to zero.
// This checks a nearby system, not forward accuracy for an ill-conditioned one.
fn validate<F: Arithmetic, Row: AsRef<[F]>>(
    matrix: &[Row],
    rhs: &[F],
    solution: &[F],
    mode: SolveMode,
) -> Result<(), SolveError> {
    let n = matrix.len();
    let tolerance = Scaled::new(
        F::Real::EPSILON
            * F::Real::from_usize(n.max(1).saturating_mul(64)).ok_or(SolveError::OutOfRange)?,
    );

    // A subnormal solution component rounds on a fixed grid. Its half-ulp
    // can itself be below the scalar range, so keep it in scaled form.
    let half_ulp = Scaled::new(F::Real::ZERO.previous_float().abs())
        .product(Scaled::new(F::Real::from_f64(0.5)));

    let eq_count = rhs.len();
    for (eq, &b) in rhs.iter().enumerate().take(eq_count) {
        let mut res_re = ScaledSum::new();
        let mut res_im = ScaledSum::new();
        let mut magnitude = ScaledSum::new();
        let mut any_imag = false;
        // Allow one rounding step per row. Summing a floor per term could
        // hide errors in a coupled system with heavy cancellation.
        let mut largest_subnormal_coefficient = F::Real::ZERO;

        let b_re = Scaled::new(b.real());
        res_re.add(b_re.negative());
        magnitude.add(b_re.abs());
        if b.imag() != F::Real::ZERO {
            any_imag = true;
            let b_im = Scaled::new(b.imag());
            res_im.add(b_im.negative());
            magnitude.add(b_im.abs());
        }

        for (k, &x) in solution.iter().enumerate() {
            let a = match mode {
                SolveMode::NoTrans => matrix[eq].as_ref()[k],
                SolveMode::Trans => matrix[k].as_ref()[eq],
                SolveMode::ConjTrans => matrix[k].as_ref()[eq].conj(),
            };
            let ai_val = a.imag();
            let xi_val = x.imag();
            if ai_val == F::Real::ZERO && xi_val == F::Real::ZERO {
                let product = Scaled::new(a.real()).product(Scaled::new(x.real()));
                res_re.add(product);
                magnitude.add(product.abs());
            } else {
                any_imag = true;
                let ar = Scaled::new(a.real());
                let ai = Scaled::new(ai_val);
                let xr = Scaled::new(x.real());
                let xi = Scaled::new(xi_val);
                let p_rr = ar.product(xr);
                let p_ii = ai.product(xi);
                let p_ri = ar.product(xi);
                let p_ir = ai.product(xr);
                res_re.add(p_rr);
                res_re.add(p_ii.negative());
                res_im.add(p_ri);
                res_im.add(p_ir);
                magnitude.add(p_rr.abs());
                magnitude.add(p_ii.abs());
                magnitude.add(p_ri.abs());
                magnitude.add(p_ir.abs());
            }
            if has_subnormal_component(x) {
                largest_subnormal_coefficient = largest_subnormal_coefficient.max(scalar_abs(a));
            }
        }

        let rounding = Scaled::new(largest_subnormal_coefficient).product(half_ulp);
        let limit = magnitude.total().product(tolerance).plus(rounding);
        if res_re.total().abs_greater_than(limit)
            || (any_imag && res_im.total().abs_greater_than(limit))
        {
            return Err(SolveError::Inaccurate);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::SolveMode;

    #[test]
    fn residuals_retain_independent_row_scales_and_unrepresentable_products() {
        macro_rules! check {
            ($f:ident) => {
                let u = $f::from_bits(1);
                let large = $f::MAX * 0.75;
                let matrix = [[1.0, 0.0], [0.0, u]];
                assert!(
                    super::validate(&matrix, &[large, u], &[large, 1.0], SolveMode::NoTrans)
                        .is_ok()
                );
                assert_eq!(
                    super::validate(&matrix, &[large, u], &[large, 2.0], SolveMode::NoTrans),
                    Err(crate::SolveError::Inaccurate)
                );
                assert_eq!(
                    super::validate(&matrix, &[large, u], &[large, 0.0], SolveMode::NoTrans),
                    Err(crate::SolveError::Inaccurate)
                );
                assert!(
                    super::validate(&[[large, large]], &[0.0], &[4.0, -4.0], SolveMode::NoTrans)
                        .is_ok()
                );
                assert_eq!(
                    super::validate(&[[large, large]], &[0.0], &[4.0, -3.0], SolveMode::NoTrans),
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
        assert!(super::validate(&a, &[1.0, 2.0], &[1.0, 2.0], SolveMode::NoTrans).is_ok());
        assert_eq!(
            super::validate(&a, &[1.0, 2.0], &[1.0, 3.0], SolveMode::NoTrans),
            Err(crate::SolveError::Inaccurate)
        );
        let a = [[1e200, 1e-100], [1e200, -1e-100]];
        assert!(
            super::validate(&a, &[1e-200, -1e-200], &[0.0, 1e-100], SolveMode::NoTrans).is_ok()
        );
        assert_eq!(
            super::validate(&a, &[1e-200, -1e-200], &[0.0, 2e-100], SolveMode::NoTrans),
            Err(crate::SolveError::Inaccurate)
        );
    }

    #[test]
    fn scaled_div_handles_subnormal_denominators() {
        let tiny = f64::from_bits(1);
        let lu = crate::Lu::new([[tiny, 0.0], [0.0, 2.0]]).unwrap();
        let x = lu.solve_array(&[tiny, 4.0]).unwrap();
        assert!((x[0] - 1.0).abs() <= 1e-14);
        assert!((x[1] - 2.0).abs() <= 1e-14);
    }

    #[test]
    fn subnormal_protection_extends_beyond_16_dimensions() {
        const N: usize = 20;
        let tiny = f64::from_bits(1);
        let mut a = [[0.0_f64; N]; N];
        let mut b = [0.0_f64; N];
        for i in 0..N {
            a[i][i] = if i == 0 { tiny } else { 2.0 };
            b[i] = if i == 0 { tiny } else { 2.0 * (i + 1) as f64 };
        }
        let lu = crate::Lu::new(a).unwrap();
        let x_arr = lu.solve_array(&b).unwrap();
        let mut x_slice = [0.0_f64; N];
        lu.solve(&b, &mut x_slice).unwrap();
        for i in 0..N {
            let expected = (i + 1) as f64;
            assert!((x_arr[i] - expected).abs() <= 1e-13);
            assert!((x_slice[i] - expected).abs() <= 1e-13);
        }
    }

    #[test]
    fn factorize_allows_harmless_off_diagonal_underflow() {
        let lu = crate::Lu::new([[1e200_f64, 1e-200], [0.0, 1.0]]).unwrap();
        let x = lu.solve_array(&[1e200, 3.0]).unwrap();
        assert!((x[0] - 1.0).abs() <= 1e-14);
        assert!((x[1] - 3.0).abs() <= 1e-14);
    }

    #[test]
    fn solve_does_not_clobber_output_when_validation_or_range_fails() {
        let lu = crate::Lu::new([[1e-200_f64, 0.0], [0.0, 1.0]]).unwrap();
        let mut out = [42.0_f64, -7.0];
        assert_eq!(
            lu.solve(&[1e300, 1.0], &mut out),
            Err(crate::SolveError::OutOfRange)
        );
        assert_eq!(out, [42.0, -7.0]);

        let mut lu_bad = crate::Lu::new([[1.0_f64, 0.0], [0.0, 1.0]]).unwrap();
        lu_bad.original.0[0][0] = 2.0;
        let mut out2 = [11.0_f64, 22.0];
        assert_eq!(
            lu_bad.solve(&[1.0, 1.0], &mut out2),
            Err(crate::SolveError::Inaccurate)
        );
        assert_eq!(out2, [11.0, 22.0]);
    }

    #[test]
    fn solve_trans_determinant_and_unchecked_stack_savings() {
        // Non-symmetric pivoted matrix:
        // A = [[0, 2, 1], [3, 1, 0], [1, 0, 4]]
        // det(A) = -2*(12 - 0) + 1*(0 - 1) = -25
        let a = [[0.0_f64, 2.0, 1.0], [3.0, 1.0, 0.0], [1.0, 0.0, 4.0]];
        let lu = crate::Lu::new(a).unwrap();
        let lu_u = crate::Lu::new_unchecked(a).unwrap();

        assert!(core::mem::size_of_val(&lu_u) < core::mem::size_of_val(&lu));
        assert!((lu.determinant() + 25.0).abs() < 1e-12);
        assert!((lu_u.determinant() + 25.0).abs() < 1e-12);

        // A^T * [1, 2, 3]^T = [6 + 3, 2 + 2, 1 + 12] = [9, 4, 13]
        let x_t = lu.solve_trans_array(&[9.0, 4.0, 13.0]).unwrap();
        let x_tu = lu_u.solve_trans_array(&[9.0, 4.0, 13.0]).unwrap();
        for (i, expected) in [1.0_f64, 2.0, 3.0].into_iter().enumerate() {
            assert!((x_t[i] - expected).abs() < 1e-13);
            assert!((x_tu[i] - expected).abs() < 1e-13);
        }

        // Into unchecked preserves factors and solutions.
        let lu_dropped = lu.into_unchecked();
        let x = lu_dropped.solve_array(&[7.0, 5.0, 13.0]).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-13);
        assert!((x[1] - 2.0).abs() < 1e-13);
        assert!((x[2] - 3.0).abs() < 1e-13);
    }

    #[test]
    fn generic_float_bound_caller_compiles_like_units_model() {
        fn solve_generic<F: broomstick_core::Float>(a: [[F; 2]; 2], b: [F; 2]) -> [F; 2] {
            let lu = crate::Lu::factorize(a, [F::zero(); 2], [0; 2]).unwrap();
            let mut out = [F::zero(); 2];
            lu.solve(&b, &mut out).unwrap();
            out
        }
        let x = solve_generic([[2.0_f64, 0.0], [0.0, 4.0]], [6.0, 8.0]);
        assert!((x[0] - 3.0).abs() < 1e-14 && (x[1] - 2.0).abs() < 1e-14);
    }

    #[test]
    fn complex_fixed_lu_solve_trans_conj_trans_and_determinant() {
        use broomstick_complex::{Complex64, Magnitude};

        // A = [[1 + 2i, 3 - i], [0 + i, 2 + 0i]]
        // det(A) = (1 + 2i)*2 - (3 - i)*i = (2 + 4i) - (1 + 3i) = 1 + i
        let a = [
            [Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)],
            [Complex64::new(0.0, 1.0), Complex64::new(2.0, 0.0)],
        ];
        let lu = crate::Lu::new(a).unwrap();
        let det = lu.determinant();
        assert!((det.re - 1.0).abs() < 1e-13 && (det.im - 1.0).abs() < 1e-13);

        let x_true = [Complex64::new(1.0, -1.0), Complex64::new(2.0, 3.0)];
        let b = [
            a[0][0] * x_true[0] + a[0][1] * x_true[1],
            a[1][0] * x_true[0] + a[1][1] * x_true[1],
        ];
        let x = lu.solve_array(&b).unwrap();
        for i in 0..2 {
            assert!((x[i] - x_true[i]).abs() < 1e-13);
        }

        // Subnormal complex RHS exercises the extended-exponent complex path too.
        let tiny = f64::from_bits(1);
        let a_tiny = [
            [Complex64::new(0.0, tiny), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(2.0, 0.0)],
        ];
        let lu_tiny = crate::Lu::new(a_tiny).unwrap();
        let x_tiny = lu_tiny
            .solve_array(&[Complex64::new(0.0, tiny), Complex64::new(4.0, 0.0)])
            .unwrap();
        assert!((x_tiny[0] - Complex64::new(1.0, 0.0)).abs() < 1e-13);
        assert!((x_tiny[1] - Complex64::new(2.0, 0.0)).abs() < 1e-13);

        // A^T * x_true
        let b_t = [
            a[0][0] * x_true[0] + a[1][0] * x_true[1],
            a[0][1] * x_true[0] + a[1][1] * x_true[1],
        ];
        let x_t = lu.solve_trans_array(&b_t).unwrap();
        for i in 0..2 {
            assert!((x_t[i] - x_true[i]).abs() < 1e-13);
        }

        // A^H * x_true
        let b_h = [
            a[0][0].conj() * x_true[0] + a[1][0].conj() * x_true[1],
            a[0][1].conj() * x_true[0] + a[1][1].conj() * x_true[1],
        ];
        let x_h = lu.solve_conj_trans_array(&b_h).unwrap();
        for i in 0..2 {
            assert!((x_h[i] - x_true[i]).abs() < 1e-13);
        }
    }
}
