//! Dense row-major `d`-way [`Tensor<T>`] storage, Kolda–Bader mode-`n` unfolding/folding,
//! `n`-mode products, inner products, Khatri–Rao products, and MTTKRP.
#![forbid(unsafe_code)]

use crate::util::{
    check_matrix_finite, check_slice_finite, checked_product, gemm_alloc, gemm_conj_into,
    zeroed_vec,
};
use alloc::{vec, vec::Vec};
use core::ops::{Index, IndexMut};
use gemmstone_core::{
    Accum, Accuracy, Arithmetic, Conj, ConjTrans, KernelScalar, MatrixView, ShapeError, SolveError,
    VectorView, Zero, reduction,
};
use gemmstone_matrix::Mat;

/// Dense `d`-way tensor stored contiguously in row-major order (last index varies fastest).
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor<T: KernelScalar> {
    shape: Vec<usize>,
    data: Vec<T>,
}

impl<T: KernelScalar> Tensor<T> {
    /// Allocate a zero-initialized tensor with dimensions `shape`.
    ///
    /// # Panics
    /// Panics if the element count overflows `usize` or allocation fails. Use [`Self::try_zeros`]
    /// for runtime-validated shapes.
    #[track_caller]
    pub fn zeros(shape: &[usize]) -> Self {
        Self::try_zeros(shape).expect("cannot allocate tensor")
    }

    /// Allocate a zero-initialized tensor with dimensions `shape`, checking for overflow and OOM.
    ///
    /// # Errors
    /// Returns [`SolveError::Shape`] if the product of `shape` overflows `usize` or allocation
    /// fails.
    pub fn try_zeros(shape: &[usize]) -> Result<Self, SolveError> {
        let len = checked_product(shape)?;
        let data = zeroed_vec::<T>(len)?;

        Ok(Self {
            shape: shape.to_vec(),
            data,
        })
    }

    /// Construct a tensor from explicit `shape` and flat row-major `data`.
    ///
    /// # Errors
    /// Returns [`SolveError::Shape`] if the product of `shape` overflows `usize`, or
    /// [`SolveError::DimensionMismatch`] if `data.len()` does not match the product of `shape`.
    pub fn from_vec(shape: impl Into<Vec<usize>>, data: Vec<T>) -> Result<Self, SolveError> {
        let shape = shape.into();
        let expected = checked_product(&shape)?;

        if data.len() != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, 1),
                actual: (data.len(), 1),
            });
        }

        Ok(Self { shape, data })
    }

    /// Construct a tensor with dimensions `shape` by evaluating `f` at every multi-index in
    /// row-major order.
    ///
    /// # Panics
    /// Panics if the element count overflows `usize` or allocation fails. Use
    /// [`Self::try_from_fn`] for runtime-validated shapes.
    #[track_caller]
    pub fn from_fn(shape: &[usize], f: impl FnMut(&[usize]) -> T) -> Self {
        Self::try_from_fn(shape, f).expect("cannot allocate tensor")
    }

    /// Construct a tensor with dimensions `shape` by evaluating `f` at every multi-index in
    /// row-major order, checking for overflow and OOM.
    ///
    /// # Errors
    /// Returns [`SolveError::Shape`] if the product of `shape` overflows `usize` or allocation
    /// fails.
    pub fn try_from_fn(
        shape: &[usize],
        mut f: impl FnMut(&[usize]) -> T,
    ) -> Result<Self, SolveError> {
        let len = checked_product(shape)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| ShapeError::AllocationFailed { elements: len })?;

        if len == 0 {
            return Ok(Self {
                shape: shape.to_vec(),
                data,
            });
        }

        let d = shape.len();

        if d == 0 {
            data.push(f(&[]));

            return Ok(Self {
                shape: Vec::new(),
                data,
            });
        }

        let mut index = vec![0usize; d];

        for _ in 0..len {
            data.push(f(&index));

            for axis in (0..d).rev() {
                index[axis] += 1;

                if index[axis] < shape[axis] {
                    break;
                }

                index[axis] = 0;
            }
        }

        Ok(Self {
            shape: shape.to_vec(),
            data,
        })
    }

    /// Number of modes (order `d`) of the tensor.
    #[inline]
    pub fn order(&self) -> usize {
        self.shape.len()
    }

    /// Mode dimensions `[n_0, n_1, ..., n_{d-1}]`.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Total number of scalar entries `prod_k n_k` (`1` for a 0-way scalar tensor).
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the tensor has zero entries (at least one mode has dimension `0`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Contiguous row-major backing slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable contiguous row-major backing slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consume the tensor and return its flat row-major backing storage.
    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    #[inline]
    fn linear_index(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.shape.len() {
            return None;
        }

        let mut offset = 0usize;

        for (&coord, &dim) in index.iter().zip(&self.shape) {
            if coord >= dim {
                return None;
            }

            offset = offset * dim + coord;
        }

        Some(offset)
    }

    /// Borrow the entry at multi-index `index`, or `None` if `index.len() != self.order()` or
    /// any coordinate is out of bounds.
    #[inline]
    pub fn get(&self, index: &[usize]) -> Option<&T> {
        let offset = self.linear_index(index)?;
        self.data.get(offset)
    }

    /// Mutably borrow the entry at multi-index `index`, or `None` if `index.len() != self.order()`
    /// or any coordinate is out of bounds.
    #[inline]
    pub fn get_mut(&mut self, index: &[usize]) -> Option<&mut T> {
        let offset = self.linear_index(index)?;
        self.data.get_mut(offset)
    }

    /// Frobenius norm `‖X‖_F = (sum |X[i]|^2)^{1/2}` computed with extended-range accumulation.
    pub fn frobenius_norm(&self) -> T::Real {
        reduction::norm2(VectorView::from_slice(&self.data), Accuracy::Extended)
    }

    /// Relative Frobenius error `‖self - other‖_F / ‖self‖_F`.
    ///
    /// If `‖self‖_F == 0`, returns `0` when `other` is also identically zero and `‖other‖_F`
    /// otherwise.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `self.shape() != other.shape()`, or
    /// [`SolveError::NonFinite`] if either tensor contains a non-finite value.
    pub fn relative_error(&self, other: &Self) -> Result<T::Real, SolveError> {
        if self.shape != other.shape {
            return Err(SolveError::DimensionMismatch {
                expected: (self.len(), self.order()),
                actual: (other.len(), other.order()),
            });
        }

        check_slice_finite(&self.data)?;
        check_slice_finite(&other.data)?;

        let diff_norm = reduction::norm2_iter(
            || self.data.iter().zip(&other.data).map(|(&a, &b)| a - b),
            Accuracy::Extended,
        );
        let self_norm = self.frobenius_norm();

        if self_norm == T::Real::ZERO {
            return Ok(diff_norm);
        }

        Ok(diff_norm / self_norm)
    }

    /// Hermitian tensor inner product `<self, other> = sum_i conj(self[i]) * other[i]`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `self.shape() != other.shape()`,
    /// [`SolveError::NonFinite`] if any entry is non-finite, or [`SolveError::OutOfRange`] if
    /// the sum overflows `T`.
    pub fn inner_product(&self, other: &Self) -> Result<T, SolveError> {
        if self.shape != other.shape {
            return Err(SolveError::DimensionMismatch {
                expected: (self.len(), self.order()),
                actual: (other.len(), other.order()),
            });
        }

        reduction::dot(
            VectorView::from_slice(&self.data),
            VectorView::from_slice(&other.data),
            Accuracy::Extended,
        )
    }

    /// Kolda–Bader mode-`mode` matricization `X_(mode)` of shape
    /// `n_mode × (prod_{k != mode} n_k)`.
    ///
    /// Element `(i_0, ..., i_{d-1})` maps to row `i_mode` and column
    /// `j = sum_{k != mode} i_k * prod_{m < k, m != mode} n_m` (the first remaining mode varies
    /// fastest along columns).
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `mode >= self.order()`, or [`SolveError::Shape`]
    /// if the unfolded dimensions overflow or allocation fails.
    pub fn unfold(&self, mode: usize) -> Result<Mat<T>, SolveError> {
        let d = self.order();

        if mode >= d {
            return Err(SolveError::InvalidOption {
                name: "mode",
                requirement: "mode < tensor.order()",
            });
        }

        let rows = self.shape[mode];
        let cols = other_modes_product(&self.shape, mode)?;
        let mut mat = Mat::try_zeros(rows, cols)?;

        if rows == 0 || cols == 0 {
            return Ok(mat);
        }

        let rm_strides = row_major_strides(&self.shape);
        let mode_stride = rm_strides[mode];
        let other_modes: Vec<usize> = (0..d).filter(|&k| k != mode).collect();
        let mut coords = vec![0usize; other_modes.len()];
        let mut base_offset = 0usize;

        for col in 0..cols {
            for row in 0..rows {
                mat[(row, col)] = self.data[base_offset + row * mode_stride];
            }

            advance_kolda_bader_odometer(
                &other_modes,
                &self.shape,
                &rm_strides,
                &mut coords,
                &mut base_offset,
            );
        }

        Ok(mat)
    }

    /// Exact inverse of [`Self::unfold`]: fold a mode-`mode` matricization `mat`
    /// (`shape[mode] × prod_{k != mode} shape[k]`) back into a row-major tensor of dimensions
    /// `shape`.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `mode >= shape.len()`,
    /// [`SolveError::DimensionMismatch`] if `mat.shape()` does not match the mode-`mode`
    /// unfolding dimensions of `shape`, or [`SolveError::Shape`] if allocation fails.
    pub fn fold(mat: MatrixView<'_, T>, mode: usize, shape: &[usize]) -> Result<Self, SolveError> {
        let d = shape.len();

        if mode >= d {
            return Err(SolveError::InvalidOption {
                name: "mode",
                requirement: "mode < shape.len()",
            });
        }

        let rows = shape[mode];
        let cols = other_modes_product(shape, mode)?;

        if mat.shape() != (rows, cols) {
            return Err(SolveError::DimensionMismatch {
                expected: (rows, cols),
                actual: mat.shape(),
            });
        }

        let total = checked_product(shape)?;
        let mut data = zeroed_vec::<T>(total)?;

        if rows == 0 || cols == 0 {
            return Ok(Self {
                shape: shape.to_vec(),
                data,
            });
        }

        let rm_strides = row_major_strides(shape);
        let mode_stride = rm_strides[mode];
        let other_modes: Vec<usize> = (0..d).filter(|&k| k != mode).collect();
        let mut coords = vec![0usize; other_modes.len()];
        let mut base_offset = 0usize;

        for col in 0..cols {
            for row in 0..rows {
                data[base_offset + row * mode_stride] = mat[(row, col)];
            }

            advance_kolda_bader_odometer(
                &other_modes,
                shape,
                &rm_strides,
                &mut coords,
                &mut base_offset,
            );
        }

        Ok(Self {
            shape: shape.to_vec(),
            data,
        })
    }

    /// Compute the `mode`-mode product `Y = self ×_mode factor`, where `factor` has shape
    /// `r × self.shape()[mode]`.
    ///
    /// The resulting tensor has the same shape as `self` except mode `mode` has dimension `r`,
    /// satisfying `Y_(mode) = factor * X_(mode)`.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `mode >= self.order()`,
    /// [`SolveError::DimensionMismatch`] if `factor.ncols() != self.shape()[mode]`, or any
    /// allocation/GEMM error.
    pub fn mode_product(&self, mode: usize, factor: MatrixView<'_, T>) -> Result<Self, SolveError> {
        let d = self.order();

        if mode >= d {
            return Err(SolveError::InvalidOption {
                name: "mode",
                requirement: "mode < tensor.order()",
            });
        }

        let n_mode = self.shape[mode];

        if factor.ncols() != n_mode {
            return Err(SolveError::DimensionMismatch {
                expected: (factor.nrows(), n_mode),
                actual: factor.shape(),
            });
        }

        let mut out_shape = self.shape.clone();
        out_shape[mode] = factor.nrows();

        if self.is_empty() || factor.nrows() == 0 {
            return Self::try_zeros(&out_shape);
        }

        let unfolded = self.unfold(mode)?;
        let prod = gemm_alloc(
            factor,
            ConjTrans::NoTrans,
            unfolded.view(),
            ConjTrans::NoTrans,
            T::ONE,
        )?;

        Self::fold(prod.view(), mode, &out_shape)
    }

    /// Contract all modes `0..self.order()` with `factors`:
    /// `self ×_0 factors[0] ×_1 factors[1] ... ×_{d-1} factors[d - 1]`.
    ///
    /// Contractions are scheduled from smallest output-to-input ratio to largest so intermediate
    /// tensors stay as compact as possible while producing the mathematically identical result.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `factors.len() != self.order()` or any
    /// `factors[k].ncols() != self.shape()[k]`, or any allocation/GEMM error.
    pub fn multi_mode_product(&self, factors: &[MatrixView<'_, T>]) -> Result<Self, SolveError> {
        let d = self.order();

        if factors.len() != d {
            return Err(SolveError::DimensionMismatch {
                expected: (d, 1),
                actual: (factors.len(), 1),
            });
        }

        for (mode, &factor) in factors.iter().enumerate() {
            if factor.ncols() != self.shape[mode] {
                return Err(SolveError::DimensionMismatch {
                    expected: (factor.nrows(), self.shape[mode]),
                    actual: factor.shape(),
                });
            }
        }

        if d == 0 {
            return Ok(self.clone());
        }

        // Contract modes with the smallest output-to-input size ratio first to minimize
        // intermediate tensor volume (distinct mode products commute).
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| {
            let lhs = (factors[a].nrows() as u128) * (self.shape[b].max(1) as u128);
            let rhs = (factors[b].nrows() as u128) * (self.shape[a].max(1) as u128);

            lhs.cmp(&rhs).then_with(|| a.cmp(&b))
        });

        let mut current = self.mode_product(order[0], factors[order[0]])?;

        for &mode in &order[1..] {
            current = current.mode_product(mode, factors[mode])?;
        }

        Ok(current)
    }

    /// Matricized Tensor Times Khatri–Rao Product (`MTTKRP`) along `mode`:
    /// `M = X_(mode) * (A^(d-1) ⊙ ... ⊙ A^(mode+1) ⊙ A^(mode-1) ⊙ ... ⊙ A^(0))`.
    ///
    /// `factors` must have length `self.order()`; `factors[mode]` is ignored for order `>= 2`
    /// while each other factor `factors[k]` must have shape `(self.shape()[k], rank)`. For a
    /// 1-way tensor, `rank = factors[0].ncols()`.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `mode >= self.order()`,
    /// [`SolveError::DimensionMismatch`] if `factors` has wrong length or incompatible shapes,
    /// [`SolveError::NonFinite`] if inputs contain non-finite values, or any allocation/GEMM
    /// error.
    pub fn mttkrp(&self, mode: usize, factors: &[MatrixView<'_, T>]) -> Result<Mat<T>, SolveError> {
        self.mttkrp_impl(mode, factors, false)
    }

    /// Conjugated Matricized Tensor Times Khatri–Rao Product along `mode`:
    /// `M = X_(mode) * conj(A^(d-1) ⊙ ... ⊙ A^(mode+1) ⊙ A^(mode-1) ⊙ ... ⊙ A^(0))`.
    ///
    /// Identical to [`Self::mttkrp`] for real scalars, and forms the exact right-hand side of
    /// the Wirtinger normal equations in complex CP-ALS.
    ///
    /// # Errors
    /// Returns the same error variants as [`Self::mttkrp`].
    pub fn mttkrp_conj(
        &self,
        mode: usize,
        factors: &[MatrixView<'_, T>],
    ) -> Result<Mat<T>, SolveError> {
        self.mttkrp_impl(mode, factors, true)
    }

    fn mttkrp_impl(
        &self,
        mode: usize,
        factors: &[MatrixView<'_, T>],
        conjugate_factors: bool,
    ) -> Result<Mat<T>, SolveError> {
        let d = self.order();

        if mode >= d {
            return Err(SolveError::InvalidOption {
                name: "mode",
                requirement: "mode < tensor.order()",
            });
        }

        if factors.len() != d {
            return Err(SolveError::DimensionMismatch {
                expected: (d, 1),
                actual: (factors.len(), 1),
            });
        }

        if d == 1 {
            let r = factors[0].ncols();
            let n0 = self.shape[0];

            check_slice_finite(&self.data)?;

            let out = Mat::try_from_fn(n0, r, |row, _| self.data[row])?;

            return Ok(out);
        }

        let first_other = if mode == 0 { 1 } else { 0 };
        let r = factors[first_other].ncols();

        for (k, &fac) in factors.iter().enumerate() {
            if k == mode {
                continue;
            }

            if fac.shape() != (self.shape[k], r) {
                return Err(SolveError::DimensionMismatch {
                    expected: (self.shape[k], r),
                    actual: fac.shape(),
                });
            }

            check_matrix_finite(fac)?;
        }

        check_slice_finite(&self.data)?;

        let n_mode = self.shape[mode];

        if r == 0 || self.is_empty() {
            return Ok(Mat::try_zeros(n_mode, r)?);
        }

        let conj_flag = if conjugate_factors && !T::IS_REAL {
            Conj::Yes
        } else {
            Conj::No
        };

        if mode < d - 1 {
            // Step 1: contract the trailing mode `d - 1` directly via BLAS-3 GEMM without
            // permuting `self.data`.
            let n_last = self.shape[d - 1];
            let mut prefix_rows = self.len() / n_last;
            let x_view = MatrixView::from_row_major(&self.data, prefix_rows, n_last)?;
            let mut work = Mat::try_zeros(prefix_rows, r)?;

            gemm_conj_into(
                x_view,
                Conj::No,
                factors[d - 1],
                conj_flag,
                work.view_mut(),
                Accum::Replace,
                T::ONE,
            )?;

            // Step 2: contract modes `d - 2` down to `mode + 1` from the trailing side.
            for k in (mode + 1..d - 1).rev() {
                let nk = self.shape[k];
                let next_rows = prefix_rows / nk;
                let fac = factors[k];
                let mut next = Mat::try_zeros(next_rows, r)?;

                for col in 0..r {
                    for p in 0..next_rows {
                        let base = p * nk;
                        let mut acc = T::ZERO;

                        for ik in 0..nk {
                            let fval = maybe_conj(fac[(ik, col)], conjugate_factors);
                            acc = Arithmetic::mul_add(work[(base + ik, col)], fval, acc);
                        }

                        next[(p, col)] = acc;
                    }
                }

                work = next;
                prefix_rows = next_rows;
            }

            // Step 3: contract leading modes `0..mode` from the front.
            for k in 0..mode {
                let nk = self.shape[k];
                let tail_rows = prefix_rows / nk;
                let fac = factors[k];
                let mut next = Mat::try_zeros(tail_rows, r)?;

                for col in 0..r {
                    for ik in 0..nk {
                        let fval = maybe_conj(fac[(ik, col)], conjugate_factors);
                        let offset = ik * tail_rows;

                        for t in 0..tail_rows {
                            next[(t, col)] =
                                Arithmetic::mul_add(fval, work[(offset + t, col)], next[(t, col)]);
                        }
                    }
                }

                work = next;
                prefix_rows = tail_rows;
            }

            Ok(work)
        } else {
            // `mode == d - 1`: contract leading mode `0` via GEMM on `X^T * phi(A^(0))`.
            let n0 = self.shape[0];
            let mut tail_rows = self.len() / n0;
            let x_view = MatrixView::from_row_major(&self.data, n0, tail_rows)?;
            let mut work = Mat::try_zeros(tail_rows, r)?;

            gemm_conj_into(
                x_view.transpose(),
                Conj::No,
                factors[0],
                conj_flag,
                work.view_mut(),
                Accum::Replace,
                T::ONE,
            )?;

            // Contract remaining leading modes `1..(d - 1)`.
            for k in 1..mode {
                let nk = self.shape[k];
                let next_tail = tail_rows / nk;
                let fac = factors[k];
                let mut next = Mat::try_zeros(next_tail, r)?;

                for col in 0..r {
                    for ik in 0..nk {
                        let fval = maybe_conj(fac[(ik, col)], conjugate_factors);
                        let offset = ik * next_tail;

                        for t in 0..next_tail {
                            next[(t, col)] =
                                Arithmetic::mul_add(fval, work[(offset + t, col)], next[(t, col)]);
                        }
                    }
                }

                work = next;
                tail_rows = next_tail;
            }

            Ok(work)
        }
    }
}

impl<T: KernelScalar> Index<&[usize]> for Tensor<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: &[usize]) -> &Self::Output {
        self.get(index).expect("tensor index out of bounds")
    }
}

impl<T: KernelScalar> IndexMut<&[usize]> for Tensor<T> {
    #[inline]
    fn index_mut(&mut self, index: &[usize]) -> &mut Self::Output {
        self.get_mut(index).expect("tensor index out of bounds")
    }
}

/// Column-wise Khatri–Rao product `A ⊙ B` of `A` (`m × r`) and `B` (`n × r`), producing an
/// `(m * n) × r` matrix with `(A ⊙ B)[i * n + j, col] = A[i, col] * B[j, col]`.
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if `a.ncols() != b.ncols()`, or
/// [`SolveError::Shape`] if `m * n` overflows or allocation fails.
pub fn khatri_rao<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
) -> Result<Mat<T>, SolveError> {
    let (m, ra) = a.shape();
    let (n, rb) = b.shape();

    if ra != rb {
        return Err(SolveError::DimensionMismatch {
            expected: (n, ra),
            actual: (n, rb),
        });
    }

    let out_rows = checked_product(&[m, n])?;
    let mut out = Mat::try_zeros(out_rows, ra)?;

    for col in 0..ra {
        for i in 0..m {
            let a_val = a[(i, col)];
            let base = i * n;

            for j in 0..n {
                out[(base + j, col)] = a_val * b[(j, col)];
            }
        }
    }

    Ok(out)
}

#[inline]
fn maybe_conj<T: KernelScalar>(val: T, conjugate: bool) -> T {
    if conjugate && !T::IS_REAL {
        val.conj()
    } else {
        val
    }
}

fn other_modes_product(shape: &[usize], mode: usize) -> Result<usize, SolveError> {
    let mut prod = 1usize;

    for (k, &dim) in shape.iter().enumerate() {
        if k != mode {
            prod = prod.checked_mul(dim).ok_or(ShapeError::DimensionOverflow {
                rows: prod,
                cols: dim,
            })?;
        }
    }

    Ok(prod)
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let d = shape.len();
    let mut strides = vec![1usize; d];

    for axis in (0..d.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }

    strides
}

#[inline]
fn advance_kolda_bader_odometer(
    other_modes: &[usize],
    shape: &[usize],
    rm_strides: &[usize],
    coords: &mut [usize],
    base_offset: &mut usize,
) {
    for (pos, &m) in other_modes.iter().enumerate() {
        coords[pos] += 1;
        *base_offset += rm_strides[m];

        if coords[pos] < shape[m] {
            break;
        }

        *base_offset -= coords[pos] * rm_strides[m];
        coords[pos] = 0;
    }
}
