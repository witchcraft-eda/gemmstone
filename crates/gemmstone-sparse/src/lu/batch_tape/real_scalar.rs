//! Single-lane real (`f64`) taped LU factorization and triangular solve entry points
//! and unchecked scalar kernels.

use gemmstone_core::{ConjTrans, SolveError};

use super::BatchRefactorTape;
use super::helpers::{pivot_ok, validate_min_pivot};

impl BatchRefactorTape {
    /// Factor a single lane's compacted `slots` in place.
    ///
    /// Returns `Ok(false)` if any pivot drops below `min_pivot` or becomes non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`.
    #[inline]
    pub fn factor_single(&self, slots: &mut [f64], min_pivot: f64) -> Result<bool, SolveError> {
        validate_min_pivot(min_pivot)?;

        if slots.len() < self.num_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (self.num_slots, 1),
                actual: (slots.len(), 1),
            });
        }

        Ok(self.factor_single_unchecked(slots, min_pivot))
    }

    /// Solve `L U z = rhs_piv` in place for a single lane given factored `slots` and pivoted RHS.
    ///
    /// Returns `Ok(false)` if any diagonal pivot is below `min_pivot` or a solution entry is
    /// non-finite.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()` or
    /// `rhs_piv.len() < self.nrows()`.
    #[inline]
    pub fn solve_pivoted_single(
        &self,
        slots: &[f64],
        rhs_piv: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        validate_min_pivot(min_pivot)?;

        if slots.len() < self.num_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (self.num_slots, 1),
                actual: (slots.len(), 1),
            });
        }

        if rhs_piv.len() < self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (rhs_piv.len(), 1),
            });
        }

        Ok(self.solve_pivoted_single_unchecked(slots, rhs_piv, min_pivot))
    }

    /// Factor a single lane's `slots` and solve `L U z = rhs_piv` in place.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()` or
    /// `rhs_piv.len() < self.nrows()`.
    #[inline]
    pub fn factor_and_solve_pivoted_single(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        if !self.factor_single(slots, min_pivot)? {
            return Ok(false);
        }

        self.solve_pivoted_single(slots, rhs_piv, min_pivot)
    }

    /// Solve `A x = rhs_orig` in original coordinates for a single lane using factored `slots`,
    /// writing the unpermuted solution to `sol_orig` with zero heap allocations for `n <= 256`
    /// (or any `n` via [`Self::solve_single_with_work`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`,
    /// `rhs_orig.len() != self.nrows()`, or `sol_orig.len() != self.nrows()`.
    pub fn solve_single(
        &self,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        if self.n <= 256 {
            let mut work = [0.0_f64; 256];
            self.solve_single_with_work(slots, rhs_orig, sol_orig, &mut work[..self.n], min_pivot)
        } else {
            let mut work = vec![0.0_f64; self.n];
            self.solve_single_with_work(slots, rhs_orig, sol_orig, &mut work, min_pivot)
        }
    }

    /// Zero-allocation version of [`Self::solve_single`] using a caller-supplied `work` buffer
    /// of length `>= self.nrows()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`,
    /// `rhs_orig.len() != self.nrows()`, `sol_orig.len() != self.nrows()`, or
    /// `work.len() < self.nrows()`.
    pub fn solve_single_with_work(
        &self,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        work: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        validate_min_pivot(min_pivot)?;

        if slots.len() < self.num_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (self.num_slots, 1),
                actual: (slots.len(), 1),
            });
        }

        if rhs_orig.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (rhs_orig.len(), 1),
            });
        }

        if sol_orig.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (sol_orig.len(), 1),
            });
        }

        if work.len() < self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (work.len(), 1),
            });
        }

        for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
            work[piv_r] = rhs_orig[orig_r as usize];
        }

        if !self.solve_pivoted_single_unchecked(slots, &mut work[..self.n], min_pivot) {
            return Ok(false);
        }

        for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
            sol_orig[orig_c as usize] = work[piv_c];
        }

        Ok(true)
    }

    /// Solve `op(L U) z = rhs_piv` in place for a single lane with **zero heap allocations**.
    ///
    /// For [`ConjTrans::NoTrans`], solves `L U z = rhs_piv`. For [`ConjTrans::Trans`] and
    /// [`ConjTrans::ConjTrans`], solves `Uᵀ Lᵀ y = rhs_piv` reusing the existing `L`/`U` tape.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()` or
    /// `rhs_piv.len() < self.nrows()`.
    #[inline]
    pub fn solve_pivoted_single_trans(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_piv: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        match mode {
            ConjTrans::NoTrans => self.solve_pivoted_single(slots, rhs_piv, min_pivot),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                validate_min_pivot(min_pivot)?;

                if slots.len() < self.num_slots {
                    return Err(SolveError::DimensionMismatch {
                        expected: (self.num_slots, 1),
                        actual: (slots.len(), 1),
                    });
                }

                if rhs_piv.len() < self.n {
                    return Err(SolveError::DimensionMismatch {
                        expected: (self.n, 1),
                        actual: (rhs_piv.len(), 1),
                    });
                }

                Ok(self.solve_pivoted_single_trans_unchecked(slots, rhs_piv, min_pivot))
            }
        }
    }

    /// Solve `op(A) x = rhs_orig` in original coordinates for a single lane reusing factored
    /// `slots`, with zero heap allocations for `n <= 256` (or any `n` via
    /// [`Self::solve_single_trans_with_work`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if `slots.len() < self.num_slots()`,
    /// `rhs_orig.len() != self.nrows()`, or `sol_orig.len() != self.nrows()`.
    pub fn solve_single_trans(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        if self.n <= 256 {
            let mut work = [0.0_f64; 256];
            self.solve_single_trans_with_work(
                mode,
                slots,
                rhs_orig,
                sol_orig,
                &mut work[..self.n],
                min_pivot,
            )
        } else {
            let mut work = vec![0.0_f64; self.n];
            self.solve_single_trans_with_work(mode, slots, rhs_orig, sol_orig, &mut work, min_pivot)
        }
    }

    /// Zero-allocation single-lane solve of `op(A) x = rhs_orig` using caller-supplied `work`
    /// of length `>= self.nrows()`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite, or
    /// [`SolveError::DimensionMismatch`] if any slice length is incompatible.
    pub fn solve_single_trans_with_work(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_orig: &[f64],
        sol_orig: &mut [f64],
        work: &mut [f64],
        min_pivot: f64,
    ) -> Result<bool, SolveError> {
        match mode {
            ConjTrans::NoTrans => {
                self.solve_single_with_work(slots, rhs_orig, sol_orig, work, min_pivot)
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                validate_min_pivot(min_pivot)?;

                if slots.len() < self.num_slots {
                    return Err(SolveError::DimensionMismatch {
                        expected: (self.num_slots, 1),
                        actual: (slots.len(), 1),
                    });
                }

                if rhs_orig.len() != self.n {
                    return Err(SolveError::DimensionMismatch {
                        expected: (self.n, 1),
                        actual: (rhs_orig.len(), 1),
                    });
                }

                if sol_orig.len() != self.n {
                    return Err(SolveError::DimensionMismatch {
                        expected: (self.n, 1),
                        actual: (sol_orig.len(), 1),
                    });
                }

                if work.len() < self.n {
                    return Err(SolveError::DimensionMismatch {
                        expected: (self.n, 1),
                        actual: (work.len(), 1),
                    });
                }

                for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
                    work[piv_c] = rhs_orig[orig_c as usize];
                }

                if !self.solve_pivoted_single_trans_unchecked(slots, &mut work[..self.n], min_pivot)
                {
                    return Ok(false);
                }

                for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
                    sol_orig[orig_r as usize] = work[piv_r];
                }

                Ok(true)
            }
        }
    }

    #[inline]
    fn factor_single_unchecked(&self, slots: &mut [f64], min_pivot: f64) -> bool {
        for k in 0..self.n {
            let piv = slots[self.diag_slots[k] as usize];

            if !pivot_ok(piv, min_pivot) {
                return false;
            }

            let inv_piv = 1.0 / piv;

            if !inv_piv.is_finite() {
                return false;
            }

            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;
            let fs = self.fma_ptr[k] as usize;
            let fe = self.fma_ptr[k + 1] as usize;
            let u_start = self.diag_slots[k] as usize + 1;
            let u_end = self.slot_row_ptr[k + 1] as usize;
            let u_len = u_end - u_start;

            debug_assert_eq!((de - ds) * u_len, fe - fs);

            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_slot = op.dst_slot as usize;
                let lv = slots[l_slot] * inv_piv;
                slots[l_slot] = lv;
                let neg_lv = -lv;

                for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                    let uv = slots[fma.u_slot as usize];
                    let dst = &mut slots[fma.dst_slot as usize];
                    *dst = neg_lv.mul_add(uv, *dst);
                }

                fma_pos += u_len;
            }
        }

        true
    }

    #[inline]
    fn solve_pivoted_single_unchecked(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        min_pivot: f64,
    ) -> bool {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let mut sum = rhs[r];

            for op in &self.fwd_ops[fs..fe] {
                sum = (-slots[op.slot as usize]).mul_add(rhs[op.src_row as usize], sum);
            }

            rhs[r] = sum;
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let mut sum = rhs[k];

            for op in &self.back_ops[bs..be] {
                sum = (-slots[op.slot as usize]).mul_add(rhs[op.src_row as usize], sum);
            }

            let diag = slots[self.diag_slots[k] as usize];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let xk = sum / diag;

            if !xk.is_finite() {
                return false;
            }

            rhs[k] = xk;
        }

        true
    }

    #[inline]
    fn solve_pivoted_single_trans_unchecked(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        min_pivot: f64,
    ) -> bool {
        // 1. Forward solve `Uᵀ z = w` (`k = 0..n`, scatter-updating `c > k` via `back_ops`).
        for k in 0..self.n {
            let diag = slots[self.diag_slots[k] as usize];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let zk = rhs[k] / diag;

            if !zk.is_finite() {
                return false;
            }

            rhs[k] = zk;
            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let c = op.src_row as usize;
                rhs[c] = (-slots[op.slot as usize]).mul_add(zk, rhs[c]);
            }
        }

        // 2. Unit upper-triangular backward solve `Lᵀ y = z` (`r = n - 1` down to `1`).
        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let yr = rhs[r];

            for op in &self.fwd_ops[fs..fe] {
                let c = op.src_row as usize;
                rhs[c] = (-slots[op.slot as usize]).mul_add(yr, rhs[c]);
            }
        }

        true
    }
}
