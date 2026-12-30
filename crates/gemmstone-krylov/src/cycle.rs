//! Allocation-free right-preconditioned Arnoldi cycles.
//!
//! Use [`ArnoldiCycle`] for a fixed preconditioner or [`FlexibleArnoldiCycle`]
//! to retain a different preconditioned direction at each step. Each call to
//! `advance` supplies exactly the current step's buffers to the callback.
//!
//! Solve `2x = [4, 0]` from zero with the identity preconditioner.
//!
//! ```
//! use gemmstone_core::{MemBuffer, MemStack, SolveError};
//! use gemmstone_krylov::cycle::ArnoldiCycle;
//!
//! let rhs = [4.0, 0.0];
//! let mut x = [0.0; 2];
//! let mut buf = MemBuffer::new(ArnoldiCycle::<f64>::scratch_req(2, 2));
//! ArnoldiCycle::with(2, 2, &rhs, MemStack::new(&mut buf), |cycle, _| {
//!     let Some(cycle) = cycle else { return Ok(()) };
//!     while let Some(step) = cycle.advance(|v, w| {
//!         for (out, &value) in w.iter_mut().zip(v) {
//!             *out = 2.0 * value;
//!         }
//!         Ok(())
//!     })? {
//!         if step.est_residual < 1e-12 {
//!             break;
//!         }
//!     }
//!     cycle.compute_krylov_direction(&mut x)
//! })??;
//! assert_eq!(x, [2.0, 0.0]);
//! # Ok::<(), SolveError>(())
//! ```
use crate::arnoldi::{ArnoldiHessenberg, accumulate_columns};
use crate::norm2;
use gemmstone_core::{
    Arithmetic, KernelScalar, LANE_ALIGN, MemStack, Scratch, SolveError, StackReq, Zero,
};

pub use crate::arnoldi::ArnoldiStep;

/// Standard Arnoldi cycle. Apply the fixed preconditioner to the final direction.
pub type ArnoldiCycle<'a, T> = Cycle<'a, T, false>;

/// Flexible Arnoldi cycle retaining the preconditioned basis for corrections.
pub type FlexibleArnoldiCycle<'a, T> = Cycle<'a, T, true>;

/// Stack-backed state shared by standard and flexible cycles.
pub struct Cycle<'a, T: KernelScalar, const FLEXIBLE: bool> {
    basis: ArnoldiHessenberg<'a, T>,
    work: &'a mut [T],
    directions: &'a mut [T],
    beta: T::Real,
}

fn check_length(expected: usize, actual: usize) -> Result<(), SolveError> {
    if actual != expected {
        return Err(SolveError::DimensionMismatch {
            expected: (expected, 1),
            actual: (actual, 1),
        });
    }

    Ok(())
}

impl<T: KernelScalar, const FLEXIBLE: bool> Cycle<'_, T, FLEXIBLE> {
    /// Scratch required by [`Self::with`], capped at `n` steps.
    pub fn scratch_req(n: usize, max_steps: usize) -> StackReq {
        let m = max_steps.min(n);
        if m == 0 {
            return StackReq::EMPTY;
        }

        let req = ArnoldiHessenberg::<T>::scratch_req(n, m)
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN));

        if FLEXIBLE {
            req.and(StackReq::new_aligned::<T>(m.saturating_mul(n), LANE_ALIGN))
        } else {
            req
        }
    }

    /// Initialize a cycle from `r0` and pass the remaining stack to `f`.
    /// An empty cycle or a zero initial residual calls `f(None, stack)` without
    /// consuming scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `r0.len() != n`, `r0` has a non-finite norm, or `stack` has less
    /// space than [`Self::scratch_req`].
    pub fn with<R>(
        n: usize,
        max_steps: usize,
        r0: &[T],
        stack: &mut MemStack,
        f: impl FnOnce(Option<&mut Cycle<'_, T, FLEXIBLE>>, &mut MemStack) -> R,
    ) -> Result<R, SolveError> {
        check_length(n, r0.len())?;
        let m = max_steps.min(n);
        if m == 0 {
            return Ok(f(None, stack));
        }

        let beta = norm2(r0);
        if !beta.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if beta == T::Real::ZERO {
            return Ok(f(None, stack));
        }

        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(Self::scratch_req(n, m))?;
        Ok(ArnoldiHessenberg::with_stack(
            n,
            m,
            stack,
            |mut basis, stack| {
                basis.init_cycle(r0, beta, gemmstone_core::Executor::Seq);
                let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
                let mut storage;
                let (directions, stack) = if FLEXIBLE {
                    let (buf, remaining) =
                        stack.make_aligned_with::<T>(m * n, LANE_ALIGN, |_| T::ZERO);
                    storage = buf;
                    (&mut storage[..], remaining)
                } else {
                    (&mut [][..], stack)
                };

                let mut cycle = Cycle {
                    basis,
                    work: &mut work,
                    directions,
                    beta,
                };
                f(Some(&mut cycle), stack)
            },
        ))
    }

    /// Euclidean norm of the initial residual.
    pub fn beta(&self) -> T::Real {
        self.beta
    }

    /// Maximum number of steps in this cycle.
    pub fn max_steps(&self) -> usize {
        self.basis.max_steps()
    }

    /// Number of successfully completed steps.
    pub fn steps_done(&self) -> usize {
        self.basis.steps_done()
    }
}

impl<T: KernelScalar> Cycle<'_, T, false> {
    /// Write `A M⁻¹ v` into the supplied work vector. Returns `None` without
    /// invoking the callback after breakdown or the step limit.
    ///
    /// # Errors
    /// Propagates any [`SolveError`] from `apply`, or returns [`SolveError::NonFinite`] if
    /// orthogonalization or the Givens rotation produces a non-finite value.
    pub fn advance(
        &mut self,
        apply: impl FnOnce(&[T], &mut [T]) -> Result<(), SolveError>,
    ) -> Result<Option<ArnoldiStep<T::Real>>, SolveError> {
        let Some(v) = self.basis.current_vector() else {
            return Ok(None);
        };
        apply(v, self.work)?;
        self.basis
            .advance_step(self.work, gemmstone_core::Executor::Seq)
            .map(Some)
    }

    /// Write the current least-squares direction into a vector of length `n`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `dx.len() != n` or if solving the upper-triangular Hessenberg
    /// least-squares system encounters a zero, non-finite, or overflowing pivot.
    pub fn compute_krylov_direction(&mut self, dx: &mut [T]) -> Result<(), SolveError> {
        check_length(self.work.len(), dx.len())?;
        self.basis
            .compute_direction(dx, gemmstone_core::Executor::Seq)
    }
}

impl<T: KernelScalar> Cycle<'_, T, true> {
    /// Write `z = M⁻¹ v` and `w = A z` into the supplied buffers. Returns
    /// `None` without invoking the callback after breakdown or the step limit.
    ///
    /// # Errors
    /// Propagates any [`SolveError`] from `apply`, or returns [`SolveError::NonFinite`] if `z`,
    /// `w`, orthogonalization, or the Givens rotation produces a non-finite value.
    pub fn advance(
        &mut self,
        apply: impl FnOnce(&[T], &mut [T], &mut [T]) -> Result<(), SolveError>,
    ) -> Result<Option<ArnoldiStep<T::Real>>, SolveError> {
        let Some(v) = self.basis.current_vector() else {
            return Ok(None);
        };
        let n = self.work.len();
        let start = self.steps_done() * n;
        let z = &mut self.directions[start..start + n];
        apply(v, z, self.work)?;
        if z.iter().any(|val| !val.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        self.basis
            .advance_step(self.work, gemmstone_core::Executor::Seq)
            .map(Some)
    }

    /// Write the current candidate into `x_out` without changing `x_base`.
    /// Both vectors must have length `n`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `x_base` or `x_out` does not have length `n`, or if solving the
    /// upper-triangular Hessenberg least-squares system fails.
    pub fn write_candidate(&mut self, x_base: &[T], x_out: &mut [T]) -> Result<(), SolveError> {
        let n = self.work.len();
        check_length(n, x_base.len())?;
        check_length(n, x_out.len())?;

        let y = self.basis.solve_least_squares()?;
        x_out.copy_from_slice(x_base);
        accumulate_columns(self.directions, n, y, x_out, gemmstone_core::Executor::Seq);
        Ok(())
    }

    /// Add the current correction to a vector of length `n`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `x.len() != n` or if solving the upper-triangular Hessenberg
    /// least-squares system fails.
    pub fn add_correction(&mut self, x: &mut [T]) -> Result<(), SolveError> {
        let n = self.work.len();
        check_length(n, x.len())?;

        let y = self.basis.solve_least_squares()?;
        accumulate_columns(self.directions, n, y, x, gemmstone_core::Executor::Seq);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_core::{Complex, Magnitude, MemBuffer};
    use gemmstone_matrix::Mat;

    #[test]
    fn flexible_and_standard_arnoldi_solve_complex_nonsymmetric_system() {
        let n = 6;
        let a = Mat::from_fn(n, n, |r, c| {
            if r == c {
                Complex::from_cartesian(4.0_f64, 0.5)
            } else {
                Complex::from_cartesian(
                    0.3 / (1.0 + r.abs_diff(c) as f64),
                    -0.2 * ((r as f64) - (c as f64)) / (n as f64),
                )
            }
        });
        let b: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::from_cartesian((i + 1) as f64, -0.5 * (i as f64)))
            .collect();

        // 1. FlexibleArnoldiCycle with diagonal right preconditioner
        let mut fbuf = MemBuffer::new(FlexibleArnoldiCycle::<Complex<f64>>::scratch_req(n, n));
        let mut x_flex = vec![Complex::ZERO; n];
        FlexibleArnoldiCycle::with(n, n, &b, MemStack::new(&mut fbuf), |opt, _| {
            let fcycle = opt.expect("expected non-zero cycle");
            while let Some(step) = fcycle
                .advance(|vj, zj, w| {
                    for i in 0..n {
                        zj[i] = KernelScalar::div_fast(vj[i], a[(i, i)]);
                    }
                    for r in 0..n {
                        let mut s = Complex::ZERO;
                        for c in 0..n {
                            s = gemmstone_core::Arithmetic::mul_add(a[(r, c)], zj[c], s);
                        }
                        w[r] = s;
                    }
                    Ok(())
                })
                .unwrap()
            {
                if step.est_residual < 1e-14 || step.happy_breakdown {
                    break;
                }
            }
            fcycle.add_correction(&mut x_flex).unwrap();
        })
        .unwrap();

        // 2. ArnoldiCycle (standard right-preconditioned)
        let mut sbuf = MemBuffer::new(ArnoldiCycle::<Complex<f64>>::scratch_req(n, n));
        let mut dx = vec![Complex::ZERO; n];
        ArnoldiCycle::with(n, n, &b, MemStack::new(&mut sbuf), |opt, _| {
            let scycle = opt.expect("expected non-zero cycle");
            while let Some(step) = scycle
                .advance(|vj, w| {
                    for r in 0..n {
                        let mut s = Complex::ZERO;
                        for c in 0..n {
                            let zc = KernelScalar::div_fast(vj[c], a[(c, c)]);
                            s = gemmstone_core::Arithmetic::mul_add(a[(r, c)], zc, s);
                        }
                        w[r] = s;
                    }
                    Ok(())
                })
                .unwrap()
            {
                if step.est_residual < 1e-14 || step.happy_breakdown {
                    break;
                }
            }
            scycle.compute_krylov_direction(&mut dx).unwrap();
        })
        .unwrap();
        let x_std: Vec<Complex<f64>> = (0..n)
            .map(|i| KernelScalar::div_fast(dx[i], a[(i, i)]))
            .collect();

        for i in 0..n {
            let mut ax_f = Complex::ZERO;
            let mut ax_s = Complex::ZERO;
            for j in 0..n {
                ax_f = gemmstone_core::Arithmetic::mul_add(a[(i, j)], x_flex[j], ax_f);
                ax_s = gemmstone_core::Arithmetic::mul_add(a[(i, j)], x_std[j], ax_s);
            }
            assert!((ax_f - b[i]).abs() < 1e-12);
            assert!((ax_s - b[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_a_short_residual_before_initializing_the_cycle() {
        let result = ArnoldiCycle::with(
            2,
            1,
            &[1.0_f64],
            MemStack::new(&mut []),
            |_, _| unreachable!(),
        );
        assert_eq!(
            result,
            Err(SolveError::DimensionMismatch {
                expected: (2, 1),
                actual: (1, 1),
            })
        );
    }

    #[test]
    fn short_stack_returns_an_error_before_cycle_initialization() {
        let mut buffer = MemBuffer::new(StackReq::EMPTY);
        let r0 = [1.0_f64, 0.0];
        for result in [
            ArnoldiCycle::with(2, 2, &r0, MemStack::new(&mut buffer), |_, _| unreachable!()),
            FlexibleArnoldiCycle::with(
                2,
                2,
                &r0,
                MemStack::new(&mut buffer),
                |_, _| unreachable!(),
            ),
        ] {
            assert!(matches!(
                result,
                Err(SolveError::InsufficientScratch { .. })
            ));
        }
    }

    #[test]
    fn cycle_owns_progress_and_checks_destination_before_writing() {
        let mut buffer = MemBuffer::new(ArnoldiCycle::<f64>::scratch_req(2, 1));
        ArnoldiCycle::with(2, 1, &[1., 0.], MemStack::new(&mut buffer), |cycle, _| {
            let c = cycle.unwrap();
            assert!(matches!(
                c.advance(|_, _| Err(SolveError::Cancelled)),
                Err(SolveError::Cancelled)
            ));
            assert!(matches!(
                c.advance(|_, w| {
                    w.fill(f64::NAN);
                    Ok(())
                }),
                Err(SolveError::NonFinite)
            ));
            assert_eq!(c.steps_done(), 0);

            let step = c
                .advance(|_, w| {
                    w.copy_from_slice(&[1., 1.]);
                    Ok(())
                })
                .unwrap()
                .unwrap();
            assert!(!step.happy_breakdown);
            assert!(c.advance(|_, _| unreachable!()).unwrap().is_none());
            assert_eq!(c.steps_done(), 1);

            let mut out = [3.0];
            assert_eq!(
                c.compute_krylov_direction(&mut out),
                Err(SolveError::DimensionMismatch {
                    expected: (2, 1),
                    actual: (1, 1),
                })
            );
            assert_eq!(out, [3.0]);
        })
        .unwrap();
    }

    #[test]
    fn flexible_cycle_stops_on_breakdown_and_checks_both_vectors() {
        let mut buffer = MemBuffer::new(FlexibleArnoldiCycle::<f64>::scratch_req(2, 2));
        FlexibleArnoldiCycle::with(2, 2, &[1., 0.], MemStack::new(&mut buffer), |cycle, _| {
            let c = cycle.unwrap();
            let step = c
                .advance(|v, z, w| {
                    z.copy_from_slice(v);
                    w.copy_from_slice(v);
                    Ok(())
                })
                .unwrap()
                .unwrap();
            assert!(step.happy_breakdown);
            assert!(c.advance(|_, _, _| unreachable!()).unwrap().is_none());
            let mut out = [3.0, 4.0];
            assert!(c.write_candidate(&[], &mut out).is_err());
            assert!(c.write_candidate(&[1., 2.], &mut out[..1]).is_err());
            assert!(c.add_correction(&mut out[..1]).is_err());
            assert_eq!(out, [3., 4.]);
            c.write_candidate(&[2., 4.], &mut out).unwrap();
            assert_eq!(out, [3., 4.]);
        })
        .unwrap();
    }

    #[test]
    fn flexible_cycle_rejects_nonfinite_preconditioned_z() {
        let mut buffer = MemBuffer::new(FlexibleArnoldiCycle::<f64>::scratch_req(2, 2));
        FlexibleArnoldiCycle::with(2, 2, &[1., 0.], MemStack::new(&mut buffer), |cycle, _| {
            let c = cycle.unwrap();
            let err = c
                .advance(|_v, z, w| {
                    z.copy_from_slice(&[f64::NAN, 1.0]);
                    // Finite `w` despite non-finite `z` must still fail with `NonFinite`.
                    w.copy_from_slice(&[1.0, 2.0]);
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(err, SolveError::NonFinite);
            assert_eq!(c.steps_done(), 0);
        })
        .unwrap();
    }
}
