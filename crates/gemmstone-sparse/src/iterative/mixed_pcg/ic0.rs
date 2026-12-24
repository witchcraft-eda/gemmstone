//! Incomplete Cholesky with zero fill.
use super::{Fp32Csr, check_vectors};
use gemmstone_core::{Executor, MemStack, Preconditioner, SolveError, VectorView, VectorViewMut};
use std::ops::{Index, IndexMut};

/// Zero-fill `FP32` Incomplete Cholesky `IC(0)` preconditioner (with automatic diagonal shift fallback).
#[derive(Clone, Debug)]
pub struct Fp32Ic0Preconditioner {
    n: usize,
    /// Lower-triangular CSR (`col <= row`, sorted ascending per row, last entry is diagonal `L_rr`).
    /// Inserting missing pivots can increase the entry count beyond the input's u32 offsets.
    l_row_ptr: Vec<usize>,
    l_col_idx: Vec<u32>,
    l_vals: Vec<f32>,
    inv_diag: Vec<f32>,
}

impl Fp32Ic0Preconditioner {
    /// Build an `IC(0)` factor in `FP32` on the equilibrated `FP32` CSR matrix.
    pub fn build(a: &Fp32Csr) -> Self {
        let n = a.dim();
        // CompressedPattern guarantees sorted, unique columns. Keep only the
        // lower triangle and insert a zero pivot for a missing diagonal.
        let mut l_row_ptr = Vec::with_capacity(n + 1);
        let mut l_col_idx = Vec::with_capacity(a.values().len() / 2 + n);
        let mut l_orig = Vec::with_capacity(a.values().len() / 2 + n);
        l_row_ptr.push(0);
        for r in 0..n {
            let mut has_diag = false;
            for k in a.pattern().lane_range(r) {
                let c = a.col_idx()[k] as usize;
                if c > r {
                    break;
                }
                l_col_idx.push(c as u32);
                l_orig.push(a.values()[k]);
                has_diag = c == r;
            }
            if !has_diag {
                l_col_idx.push(r as u32);
                l_orig.push(0.0);
            }
            l_row_ptr.push(l_col_idx.len());
        }

        // Factor with increasing diagonal shift if a non-M-matrix hits a non-positive pivot.
        let mut l_vals = vec![0.0_f32; l_orig.len()];
        let mut inv_diag = vec![1.0_f32; n];
        let mut shift = 0.0_f32;
        for attempt in 0..6 {
            l_vals.copy_from_slice(&l_orig);
            if shift > 0.0 {
                for r in 0..n {
                    let diag_pos = l_row_ptr[r + 1] - 1;
                    l_vals[diag_pos] += shift;
                }
            }
            let mut ok = true;
            for r in 0..n {
                let rs = l_row_ptr[r];
                let re = l_row_ptr[r + 1];
                let diag_pos = re - 1;
                for pos in rs..diag_pos {
                    let c = l_col_idx[pos] as usize;
                    // dot product of row r[..pos] and row c[..diag_c]
                    let cs = l_row_ptr[c];
                    let ce = l_row_ptr[c + 1] - 1;
                    let mut sum = l_vals[pos];
                    let mut pr = rs;
                    let mut pc = cs;
                    while pr < pos && pc < ce {
                        let kr = l_col_idx[pr];
                        let kc = l_col_idx[pc];
                        if kr == kc {
                            sum -= l_vals[pr] * l_vals[pc];
                            pr += 1;
                            pc += 1;
                        } else if kr < kc {
                            pr += 1;
                        } else {
                            pc += 1;
                        }
                    }
                    l_vals[pos] = sum * inv_diag[c];
                }
                let mut diag_v = l_vals[diag_pos];
                for &value in &l_vals[rs..diag_pos] {
                    diag_v -= value * value;
                }
                if diag_v <= 1e-6_f32 || !diag_v.is_finite() {
                    ok = false;
                    break;
                }
                let root = diag_v.sqrt();
                l_vals[diag_pos] = root;
                inv_diag[r] = 1.0 / root;
            }
            if ok {
                break;
            }
            shift = if attempt == 0 { 0.02 } else { shift * 4.0 };
            if attempt == 5 {
                // Safe diagonal fallback
                l_vals.fill(0.0);
                for r in 0..n {
                    let diag_pos = l_row_ptr[r + 1] - 1;
                    l_vals[diag_pos] = 1.0;
                    inv_diag[r] = 1.0;
                }
            }
        }

        Self {
            n,
            l_row_ptr,
            l_col_idx,
            l_vals,
            inv_diag,
        }
    }

    /// Preconditioner dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Fallible version of [`Self::apply`] validating slice dimensions against [`Self::dim`].
    pub fn try_apply(&self, r: &[f32], z: &mut [f32]) -> Result<(), SolveError> {
        check_vectors(self.n, r.len(), z.len())?;
        self.solve_into(r, z, Executor::Seq)
    }

    pub(super) fn solve_into(
        &self,
        r: &(impl Index<usize, Output = f32> + ?Sized),
        z: &mut (impl IndexMut<usize, Output = f32> + ?Sized),
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        // Forward solve L * y = r
        for i in 0..self.n {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let rs = self.l_row_ptr[i];
            let diag_pos = self.l_row_ptr[i + 1] - 1;
            let mut sum = r[i];
            for pos in rs..diag_pos {
                sum -= self.l_vals[pos] * z[self.l_col_idx[pos] as usize];
            }
            z[i] = sum * self.inv_diag[i];
        }

        // Backward solve L^T * z = y
        for i in (0..self.n).rev() {
            let zi = z[i] * self.inv_diag[i];
            z[i] = zi;
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let rs = self.l_row_ptr[i];
            let diag_pos = self.l_row_ptr[i + 1] - 1;
            for pos in rs..diag_pos {
                z[self.l_col_idx[pos] as usize] -= self.l_vals[pos] * zi;
            }
        }
        Ok(())
    }

    /// Apply `(L L^T)^{-1} r` into `z` in `FP32`.
    ///
    /// # Panics
    /// Panics if `r.len() != self.dim()` or `z.len() != self.dim()`.
    pub fn apply(&self, r: &[f32], z: &mut [f32]) {
        self.try_apply(r, z)
            .expect("Fp32Ic0Preconditioner::apply slice length must match preconditioner dim");
    }
}

impl Preconditioner<f32> for Fp32Ic0Preconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        r: VectorView<'_, f32>,
        mut z: VectorViewMut<'_, f32>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        check_vectors(self.n, r.len(), z.len())?;
        self.solve_into(&r, &mut z, exec)
    }
}
