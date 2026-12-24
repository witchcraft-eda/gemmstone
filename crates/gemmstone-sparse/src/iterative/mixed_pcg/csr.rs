//! Validated FP32 storage shared by CPU and device preconditioners.
use super::{
    check_vectors,
    scaling::{SpdStorageMode, diagonal_scaling_and_mode},
};
use crate::{CompressedMat, CompressedPattern, CompressedView, Major, SparseIndex};
use gemmstone_core::{
    Accum, Executor, LinOp, MemStack, SolveError, StructureError, VectorView, VectorViewMut,
};

/// Square row-compressed FP32 matrix with sorted, unique column indices.
/// Its smoothing weights are derived from the same immutable entries.
#[derive(Clone, Debug)]
pub struct Fp32Csr {
    matrix: CompressedMat<f32, u32>,
    inv_diag: Vec<f32>,
}

impl Fp32Csr {
    /// Validate the row boundaries, column indices and entries. Missing or
    /// nonpositive diagonal entries use a unit smoothing weight. SPD solves
    /// should use [`Self::from_equilibrated_spd`] for stricter validation.
    pub fn new(
        n: usize,
        row_ptr: Vec<u32>,
        col_idx: Vec<u32>,
        values: Vec<f32>,
    ) -> Result<Self, SolveError> {
        let pattern = CompressedPattern::new(Major::Row, n, n, row_ptr, col_idx)?;
        Self::from_pattern_and_values(pattern, values)
    }

    /// Reuse a validated square CSR pattern and take ownership of its entries.
    pub fn from_pattern_and_values(
        pattern: CompressedPattern<u32>,
        values: Vec<f32>,
    ) -> Result<Self, SolveError> {
        if pattern.major() != Major::Row {
            return Err(crate::SparseError::Structure(StructureError::WrongMajor {
                expected: Major::Row,
                actual: pattern.major(),
            })
            .into());
        }
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        let matrix = CompressedMat::from_pattern_and_values(pattern, values)?;
        if matrix.values().iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }

        let mut inv_diag = Vec::with_capacity(matrix.nrows());
        for row in 0..matrix.nrows() {
            let d = matrix
                .pattern()
                .find_offset(row, row)
                .map_or(0.0, |p| matrix.values()[p]);
            let weight = if d > 0.0 { d.recip() } else { 1.0 };
            if !weight.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            inv_diag.push(weight);
        }

        Ok(Self { matrix, inv_diag })
    }

    /// Order of the square matrix.
    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Shared validated row structure.
    pub fn pattern(&self) -> &CompressedPattern<u32> {
        self.matrix.pattern()
    }

    /// CSR row boundaries.
    pub fn row_ptr(&self) -> &[u32] {
        self.pattern().ptrs()
    }

    /// Zero-based column indices in CSR order.
    pub fn col_idx(&self) -> &[u32] {
        self.pattern().indices()
    }

    /// Entries in CSR order.
    pub fn values(&self) -> &[f32] {
        self.matrix.values()
    }

    /// Reciprocal diagonal weights for smoothing.
    pub fn inv_diag(&self) -> &[f32] {
        &self.inv_diag
    }

    /// Build a symmetrically scaled `FP32` CSR copy `Â = D^(-1/2) A D^(-1/2)` from an
    /// `FP64` sparse matrix (`CSR` or `CSC`, full symmetric or single-triangle SPD), returning
    /// `(csr32, inv_sqrt_diag)`.
    pub fn from_equilibrated_spd<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
    ) -> Result<(Self, Vec<f64>), SolveError> {
        let (inv_sqrt, storage_mode) = diagonal_scaling_and_mode(mat)?;
        Ok((Self::from_scaling(mat, &inv_sqrt, storage_mode)?, inv_sqrt))
    }

    pub(super) fn from_scaling<I: SparseIndex>(
        mat: CompressedView<'_, f64, I>,
        inv_sqrt: &[f64],
        storage_mode: SpdStorageMode,
    ) -> Result<Self, SolveError> {
        let n = mat.nrows();
        // Build full symmetric row-major CSR with scaled f32 values.
        let mut row_ptr = vec![0u32; n + 1];
        let mut col_idx: Vec<u32>;
        let mut values: Vec<f32>;

        match storage_mode {
            SpdStorageMode::Full => {
                col_idx = Vec::with_capacity(mat.nnz());
                values = Vec::with_capacity(mat.nnz());
                match mat.major() {
                    Major::Row => {
                        for r in 0..n {
                            let dr = inv_sqrt[r];
                            let (cols, vals) = mat.lane(r);
                            for (&c_i, &v) in cols.iter().zip(vals.iter()) {
                                let c = c_i.to_usize();
                                let scaled = (v * dr * inv_sqrt[c]) as f32;
                                col_idx.push(c as u32);
                                values.push(scaled);
                            }
                            row_ptr[r + 1] = col_idx.len() as u32;
                        }
                    }
                    Major::Col => {
                        let mut counts = vec![0u32; n];
                        for c in 0..n {
                            let (rows, _) = mat.lane(c);
                            for &r_i in rows {
                                counts[r_i.to_usize()] += 1;
                            }
                        }
                        for r in 0..n {
                            row_ptr[r + 1] = row_ptr[r] + counts[r];
                        }
                        let nnz = row_ptr[n] as usize;
                        col_idx.resize(nnz, 0);
                        values.resize(nnz, 0.0);
                        let mut cursor = row_ptr[..n].to_vec();
                        for c in 0..n {
                            let dc = inv_sqrt[c];
                            let (rows, vals) = mat.lane(c);
                            for (&r_i, &v) in rows.iter().zip(vals.iter()) {
                                let r = r_i.to_usize();
                                let pos = cursor[r] as usize;
                                cursor[r] += 1;
                                col_idx[pos] = c as u32;
                                values[pos] = (v * inv_sqrt[r] * dc) as f32;
                            }
                        }
                    }
                }
            }
            SpdStorageMode::SingleTriangle => {
                // Symmetrically expand single-triangle (lower-only or upper-only) into full CSR.
                let mut counts = vec![0u32; n];
                match mat.major() {
                    Major::Row => {
                        for r in 0..n {
                            let (cols, _) = mat.lane(r);
                            for &c_i in cols {
                                let c = c_i.to_usize();
                                counts[r] += 1;
                                if c != r {
                                    counts[c] += 1;
                                }
                            }
                        }
                    }
                    Major::Col => {
                        for c in 0..n {
                            let (rows, _) = mat.lane(c);
                            for &r_i in rows {
                                let r = r_i.to_usize();
                                counts[r] += 1;
                                if r != c {
                                    counts[c] += 1;
                                }
                            }
                        }
                    }
                }
                for r in 0..n {
                    row_ptr[r + 1] = row_ptr[r] + counts[r];
                }
                let full_nnz = row_ptr[n] as usize;
                col_idx = vec![0u32; full_nnz];
                values = vec![0.0_f32; full_nnz];
                let mut cursor = row_ptr[..n].to_vec();

                match mat.major() {
                    Major::Row => {
                        for r in 0..n {
                            let dr = inv_sqrt[r];
                            let (cols, vals) = mat.lane(r);
                            for (&c_i, &v) in cols.iter().zip(vals) {
                                let c = c_i.to_usize();
                                let scaled = (v * dr * inv_sqrt[c]) as f32;
                                let pr = cursor[r] as usize;
                                cursor[r] += 1;
                                col_idx[pr] = c as u32;
                                values[pr] = scaled;
                                if c != r {
                                    let pc = cursor[c] as usize;
                                    cursor[c] += 1;
                                    col_idx[pc] = r as u32;
                                    values[pc] = scaled;
                                }
                            }
                        }
                    }
                    Major::Col => {
                        for c in 0..n {
                            let dc = inv_sqrt[c];
                            let (rows, vals) = mat.lane(c);
                            for (&r_i, &v) in rows.iter().zip(vals) {
                                let r = r_i.to_usize();
                                let scaled = (v * inv_sqrt[r] * dc) as f32;
                                let pr = cursor[r] as usize;
                                cursor[r] += 1;
                                col_idx[pr] = c as u32;
                                values[pr] = scaled;
                                if r != c {
                                    let pc = cursor[c] as usize;
                                    cursor[c] += 1;
                                    col_idx[pc] = r as u32;
                                    values[pc] = scaled;
                                }
                            }
                        }
                    }
                }
                for r in 0..n {
                    let s = row_ptr[r] as usize;
                    let e = row_ptr[r + 1] as usize;
                    if !col_idx[s..e].is_sorted() {
                        sort_u32_f32_row(&mut col_idx[s..e], &mut values[s..e]);
                    }
                }
            }
        }

        Self::new(n, row_ptr, col_idx, values)
    }

    /// Write the matrix-vector product into `y`.
    pub fn try_spmv(&self, x: &[f32], y: &mut [f32]) -> Result<(), SolveError> {
        self.spmv_with_executor(x, y, Executor::Seq)
    }

    pub(super) fn spmv_with_executor(
        &self,
        x: &[f32],
        y: &mut [f32],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        check_vectors(self.dim(), x.len(), y.len())?;

        for (r, value) in y.iter_mut().enumerate() {
            if r % 128 == 0 {
                exec.check_cancelled()?;
            }
            *value = self.row_product(r, |c| x[c]);
        }
        Ok(())
    }

    #[inline]
    fn row_product(&self, row: usize, x: impl Fn(usize) -> f32) -> f32 {
        let mut sum = 0.0_f32;
        for k in self.pattern().lane_range(row) {
            sum = self.values()[k].mul_add(x(self.col_idx()[k] as usize), sum);
        }
        sum
    }

    /// Compute `y = A * x` in `FP32`.
    ///
    /// # Panics
    /// Panics if `x.len() != self.dim()` or `y.len() != self.dim()`.
    #[inline]
    pub fn spmv(&self, x: &[f32], y: &mut [f32]) {
        self.try_spmv(x, y)
            .expect("Fp32Csr::spmv slice length must match matrix dimension");
    }

    /// Fallible forward + backward symmetric Gauss-Seidel smoothing sweep in `FP32`.
    pub fn try_sgs_smooth(
        &self,
        rhs: &[f32],
        x: &mut [f32],
        sweeps: usize,
    ) -> Result<(), SolveError> {
        self.smooth_with_executor(rhs, x, sweeps, Executor::Seq)
    }

    pub(super) fn smooth_with_executor(
        &self,
        rhs: &[f32],
        x: &mut [f32],
        sweeps: usize,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        check_vectors(n, rhs.len(), x.len())?;

        for _ in 0..sweeps {
            for r in (0..n).chain((0..n).rev()) {
                if r % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let mut sum = rhs[r];
                for k in self.pattern().lane_range(r) {
                    let c = self.col_idx()[k] as usize;
                    if c != r {
                        sum -= self.values()[k] * x[c];
                    }
                }
                x[r] = sum * self.inv_diag[r];
            }
        }
        Ok(())
    }

    /// Forward + backward symmetric Gauss-Seidel smoothing sweep in `FP32`.
    ///
    /// # Panics
    /// Panics if `rhs.len() != self.dim()` or `x.len() != self.dim()`.
    pub fn sgs_smooth(&self, rhs: &[f32], x: &mut [f32], sweeps: usize) {
        self.try_sgs_smooth(rhs, x, sweeps)
            .expect("Fp32Csr::sgs_smooth slice length must match matrix dimension");
    }
}

impl LinOp<f32> for Fp32Csr {
    #[inline]
    fn nrows(&self) -> usize {
        self.dim()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.dim()
    }

    fn apply(
        &self,
        x: VectorView<'_, f32>,
        mut y: VectorViewMut<'_, f32>,
        accum: Accum,
        alpha: f32,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        check_vectors(self.dim(), x.len(), y.len())?;

        if accum == Accum::Replace {
            y.fill(0.0);
        }
        if alpha != 0.0 {
            for r in 0..self.dim() {
                if r % 128 == 0 {
                    exec.check_cancelled()?;
                }
                let sum = self.row_product(r, |c| x[c]);
                y[r] += alpha * sum;
            }
        }
        Ok(())
    }
}

#[inline]
fn sort_u32_f32_row(cols: &mut [u32], vals: &mut [f32]) {
    let len = cols.len();
    for i in 1..len {
        let kc = cols[i];
        let kv = vals[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > kc {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j -= 1;
        }
        cols[j] = kc;
        vals[j] = kv;
    }
}
