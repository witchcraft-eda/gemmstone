//! Parallel tensor contractions, Kolda–Bader mode-`k` unfoldings/foldings, slab-batched mode
//! products, and batched TT core contractions over [`Executor`] + BLAS-3 GEMM with reusable
//! zero-allocation [`TensorContractWorkspace`].
#![forbid(unsafe_code)]

use crate::tensor::Tensor;
use crate::util::{checked_product, zeroed_vec};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Conj, Executor, KernelScalar, MatrixView, MatrixViewMut, MemBuffer, MemStack,
    ShapeError, SolveError, StackReq,
};
use gemmstone_kernels::{gemm_conj, gemm_scratch_req};
use gemmstone_matrix::Mat;

/// Reusable pre-allocated workspace for zero-allocation warm tensor contractions
/// ([`contract_into`], [`mode_product_into`], and [`contract_tt_cores_into`]).
///
/// Once pre-sized via [`Self::for_contraction`], [`Self::for_mode_product`],
/// [`Self::for_tt_core_contraction`], or after one warm call, subsequent calls of compatible
/// dimensions execute with **zero heap allocations (`alloc_count == 0`)**.
pub struct TensorContractWorkspace<T: KernelScalar> {
    buf_a: Vec<T>,
    buf_b: Vec<T>,
    gemm_buf: MemBuffer,
    // Pre-allocated small metadata scratch vectors so plan validation/striding never allocates.
    mark_a: Vec<bool>,
    mark_b: Vec<bool>,
    perm_a: Vec<usize>,
    perm_b: Vec<usize>,
    strides_a: Vec<usize>,
    strides_b: Vec<usize>,
    out_dims_a: Vec<usize>,
    out_dims_b: Vec<usize>,
    out_strides_a: Vec<usize>,
    out_strides_b: Vec<usize>,
    in_strides_a: Vec<usize>,
    in_strides_b: Vec<usize>,
}

impl<T: KernelScalar> Default for TensorContractWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> TensorContractWorkspace<T> {
    /// Create an empty workspace that will grow on first use.
    #[inline]
    pub fn new() -> Self {
        Self {
            buf_a: Vec::new(),
            buf_b: Vec::new(),
            gemm_buf: MemBuffer::new(StackReq::EMPTY),
            mark_a: Vec::new(),
            mark_b: Vec::new(),
            perm_a: Vec::new(),
            perm_b: Vec::new(),
            strides_a: Vec::new(),
            strides_b: Vec::new(),
            out_dims_a: Vec::new(),
            out_dims_b: Vec::new(),
            out_strides_a: Vec::new(),
            out_strides_b: Vec::new(),
            in_strides_a: Vec::new(),
            in_strides_b: Vec::new(),
        }
    }

    /// Pre-size a workspace for contracting tensors of shapes `shape_a` and `shape_b` along
    /// `axes_a` and `axes_b` under `exec`, guaranteeing `alloc_count == 0` on [`contract_into`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if axes or shapes are invalid or allocation fails.
    pub fn for_contraction(
        shape_a: &[usize],
        axes_a: &[usize],
        shape_b: &[usize],
        axes_b: &[usize],
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let mut ws = Self::new();
        ws.prepare_contraction(shape_a, axes_a, shape_b, axes_b, exec)?;

        Ok(ws)
    }

    /// Pre-size a workspace for [`mode_product_into`] on tensors of `shape` along `mode` with
    /// output mode dimension `out_mode_dim` under `exec`, guaranteeing `alloc_count == 0`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mode >= shape.len()` or dimensions overflow.
    pub fn for_mode_product(
        shape: &[usize],
        mode: usize,
        out_mode_dim: usize,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let mut ws = Self::new();
        ws.prepare_mode_product(shape, mode, out_mode_dim, exec)?;

        Ok(ws)
    }

    /// Pre-size a workspace for [`contract_tt_cores_into`] on adjacent TT cores of shapes
    /// `[r_l, n_a, r_m]` and `[r_m, n_b, r_r]` under `exec`, guaranteeing `alloc_count == 0`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if core shapes are invalid or dimensions overflow.
    pub fn for_tt_core_contraction(
        core_a_shape: [usize; 3],
        core_b_shape: [usize; 3],
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        if core_a_shape[2] != core_b_shape[0] {
            return Err(SolveError::DimensionMismatch {
                expected: (core_a_shape[2], 1),
                actual: (core_b_shape[0], 1),
            });
        }

        let m = checked_product(&[core_a_shape[0], core_a_shape[1]])?;
        let k = core_a_shape[2];
        let n = checked_product(&[core_b_shape[1], core_b_shape[2]])?;
        let mut ws = Self::new();
        ws.ensure_gemm_scratch(gemm_scratch_req::<T>(m, k, n, exec));

        Ok(ws)
    }

    /// Ensure sufficient pre-allocated capacity for [`contract_into`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if axes or shapes are invalid or allocation fails.
    pub fn prepare_contraction(
        &mut self,
        shape_a: &[usize],
        axes_a: &[usize],
        shape_b: &[usize],
        axes_b: &[usize],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let (m, k, n, direct_a, direct_b) =
            self.populate_contraction_plan(shape_a, axes_a, shape_b, axes_b)?;

        let need_a = if direct_a {
            0
        } else {
            checked_product(&[m, k])?
        };
        let need_b = if direct_b {
            0
        } else {
            checked_product(&[k, n])?
        };

        ensure_vec_len(&mut self.buf_a, need_a)?;
        ensure_vec_len(&mut self.buf_b, need_b)?;
        self.ensure_gemm_scratch(gemm_scratch_req::<T>(m, k, n, exec));

        Ok(())
    }

    /// Ensure sufficient pre-allocated capacity for [`mode_product_into`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mode >= shape.len()` or dimensions overflow.
    pub fn prepare_mode_product(
        &mut self,
        shape: &[usize],
        mode: usize,
        out_mode_dim: usize,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        if mode >= shape.len() {
            return Err(SolveError::InvalidOption {
                name: "mode",
                requirement: "mode < tensor.order()",
            });
        }

        let outer = checked_product(&shape[..mode])?;
        let n_m = shape[mode];
        let inner = checked_product(&shape[(mode + 1)..])?;

        let req = if outer == 1 {
            gemm_scratch_req::<T>(out_mode_dim, n_m, inner, exec)
        } else if inner == 1 {
            gemm_scratch_req::<T>(outer, n_m, out_mode_dim, exec)
        } else {
            let slab_req = gemm_scratch_req::<T>(out_mode_dim, n_m, inner, Executor::Seq);

            if exec.lanes() <= 1 || outer <= 1 {
                slab_req
            } else {
                exec.fission_scratch_req(slab_req)
            }
        };

        self.ensure_gemm_scratch(req);

        Ok(())
    }

    fn ensure_gemm_scratch(&mut self, req: StackReq) {
        if self.gemm_buf.len() < req.size_bytes() {
            self.gemm_buf = MemBuffer::new(req);
        }
    }

    /// Validate contraction axes and populate reusable metadata scratch vectors with zero heap
    /// allocations once vectors are sized to `max(da, db)`.
    fn populate_contraction_plan(
        &mut self,
        shape_a: &[usize],
        axes_a: &[usize],
        shape_b: &[usize],
        axes_b: &[usize],
    ) -> Result<(usize, usize, usize, bool, bool), SolveError> {
        let da = shape_a.len();
        let db = shape_b.len();

        if axes_a.len() != axes_b.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (axes_a.len(), 1),
                actual: (axes_b.len(), 1),
            });
        }

        if self.mark_a.len() < da {
            self.mark_a.resize(da, false);
        }

        if self.mark_b.len() < db {
            self.mark_b.resize(db, false);
        }

        self.mark_a[..da].fill(false);
        self.mark_b[..db].fill(false);

        let mut k = 1usize;

        for (&ax_a, &ax_b) in axes_a.iter().zip(axes_b.iter()) {
            if ax_a >= da || ax_b >= db {
                return Err(SolveError::InvalidOption {
                    name: "axes",
                    requirement: "every contraction axis must be strictly less than tensor order",
                });
            }

            if self.mark_a[ax_a] || self.mark_b[ax_b] {
                return Err(SolveError::InvalidOption {
                    name: "axes",
                    requirement: "contraction axes must not contain duplicates",
                });
            }

            if shape_a[ax_a] != shape_b[ax_b] {
                return Err(SolveError::DimensionMismatch {
                    expected: (shape_a[ax_a], 1),
                    actual: (shape_b[ax_b], 1),
                });
            }

            self.mark_a[ax_a] = true;
            self.mark_b[ax_b] = true;
            k = k
                .checked_mul(shape_a[ax_a])
                .ok_or(ShapeError::DimensionOverflow {
                    rows: k,
                    cols: shape_a[ax_a],
                })?;
        }

        // Build target permutations:
        // - A: [free_a..., axes_a...] -> row-major `(M × K)`
        // - B: [axes_b..., free_b...] -> row-major `(K × N)`
        self.perm_a.clear();
        self.perm_b.clear();

        if self.perm_a.capacity() < da {
            self.perm_a.reserve(da - self.perm_a.capacity());
        }

        if self.perm_b.capacity() < db {
            self.perm_b.reserve(db - self.perm_b.capacity());
        }

        let mut m = 1usize;

        for (ax, &dim) in shape_a.iter().enumerate() {
            if !self.mark_a[ax] {
                self.perm_a.push(ax);
                m = m
                    .checked_mul(dim)
                    .ok_or(ShapeError::DimensionOverflow { rows: m, cols: dim })?;
            }
        }

        for &ax in axes_a {
            self.perm_a.push(ax);
        }

        for &ax in axes_b {
            self.perm_b.push(ax);
        }

        let mut n = 1usize;

        for (ax, &dim) in shape_b.iter().enumerate() {
            if !self.mark_b[ax] {
                self.perm_b.push(ax);
                n = n
                    .checked_mul(dim)
                    .ok_or(ShapeError::DimensionOverflow { rows: n, cols: dim })?;
            }
        }

        let direct_a = self.perm_a.iter().enumerate().all(|(i, &ax)| i == ax);
        let direct_b = self.perm_b.iter().enumerate().all(|(i, &ax)| i == ax);

        // Compute row-major strides and permuted strides in-place for zero-alloc permutation.
        fill_rm_strides(shape_a, &mut self.strides_a);
        fill_rm_strides(shape_b, &mut self.strides_b);

        if !direct_a {
            fill_perm_metadata(
                shape_a,
                &self.strides_a,
                &self.perm_a,
                &mut self.out_dims_a,
                &mut self.out_strides_a,
                &mut self.in_strides_a,
            );
        }

        if !direct_b {
            fill_perm_metadata(
                shape_b,
                &self.strides_b,
                &self.perm_b,
                &mut self.out_dims_b,
                &mut self.out_strides_b,
                &mut self.in_strides_b,
            );
        }

        Ok((m, k, n, direct_a, direct_b))
    }
}

/// Contract tensor `a` with tensor `b` over paired modes `(axes_a[i], axes_b[i])` in parallel via
/// `exec` and BLAS-3 GEMM, returning a new tensor of shape `[free_a..., free_b...]`.
///
/// # Errors
/// Returns [`SolveError`] if axes are out of range, duplicated, or have mismatched dimensions, or
/// if allocation/GEMM fails.
pub fn contract<T: KernelScalar>(
    a: &Tensor<T>,
    axes_a: &[usize],
    b: &Tensor<T>,
    axes_b: &[usize],
    exec: Executor<'_>,
) -> Result<Tensor<T>, SolveError> {
    let out_shape = contracted_output_shape(a.shape(), axes_a, b.shape(), axes_b)?;
    let mut out = Tensor::try_zeros(&out_shape)?;
    let mut ws =
        TensorContractWorkspace::for_contraction(a.shape(), axes_a, b.shape(), axes_b, exec)?;
    contract_into(a, axes_a, b, axes_b, &mut out, &mut ws, exec)?;

    Ok(out)
}

/// Contract tensor `a` with tensor `b` over paired modes `(axes_a[i], axes_b[i])` into existing
/// output tensor `out` using reusable `workspace` and parallel [`Executor`].
///
/// Performs **zero heap allocations (`alloc_count == 0`)** once `workspace` has been prepared via
/// [`TensorContractWorkspace::for_contraction`] or a prior warm call of at least the same size.
///
/// # Errors
/// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if any axis is
/// invalid or duplicated, [`SolveError::DimensionMismatch`] if contracted dimensions or
/// `out.shape()` disagree, or any GEMM error.
pub fn contract_into<T: KernelScalar>(
    a: &Tensor<T>,
    axes_a: &[usize],
    b: &Tensor<T>,
    axes_b: &[usize],
    out: &mut Tensor<T>,
    workspace: &mut TensorContractWorkspace<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let shape_a = a.shape();
    let shape_b = b.shape();

    let (m, k, n, direct_a, direct_b) =
        workspace.populate_contraction_plan(shape_a, axes_a, shape_b, axes_b)?;

    // Validate `out.shape()` matches `[free_a..., free_b...]` without allocating a Vec.
    let expected_order = (shape_a.len() - axes_a.len()) + (shape_b.len() - axes_b.len());

    if out.order() != expected_order {
        return Err(SolveError::DimensionMismatch {
            expected: (expected_order, 1),
            actual: (out.order(), 1),
        });
    }

    let mut pos = 0usize;

    for (ax, &dim) in shape_a.iter().enumerate() {
        if !workspace.mark_a[ax] {
            if out.shape()[pos] != dim {
                return Err(SolveError::DimensionMismatch {
                    expected: (dim, pos),
                    actual: (out.shape()[pos], pos),
                });
            }

            pos += 1;
        }
    }

    for (ax, &dim) in shape_b.iter().enumerate() {
        if !workspace.mark_b[ax] {
            if out.shape()[pos] != dim {
                return Err(SolveError::DimensionMismatch {
                    expected: (dim, pos),
                    actual: (out.shape()[pos], pos),
                });
            }

            pos += 1;
        }
    }

    if m == 0 || n == 0 || k == 0 {
        out.as_mut_slice().fill(T::ZERO);

        return Ok(());
    }

    let a_len = m * k;
    let b_len = k * n;

    if !direct_a {
        ensure_vec_len(&mut workspace.buf_a, a_len)?;
        permute_tensor_parallel(
            a.as_slice(),
            &mut workspace.buf_a[..a_len],
            &workspace.out_dims_a,
            &workspace.out_strides_a,
            &workspace.in_strides_a,
            exec,
        );
    }

    if !direct_b {
        ensure_vec_len(&mut workspace.buf_b, b_len)?;
        permute_tensor_parallel(
            b.as_slice(),
            &mut workspace.buf_b[..b_len],
            &workspace.out_dims_b,
            &workspace.out_strides_b,
            &workspace.in_strides_b,
            exec,
        );
    }

    let req = gemm_scratch_req::<T>(m, k, n, exec);
    workspace.ensure_gemm_scratch(req);

    let a_slice = if direct_a {
        a.as_slice()
    } else {
        &workspace.buf_a[..a_len]
    };
    let b_slice = if direct_b {
        b.as_slice()
    } else {
        &workspace.buf_b[..b_len]
    };

    let a_view = MatrixView::from_row_major(a_slice, m, k)?;
    let b_view = MatrixView::from_row_major(b_slice, k, n)?;
    let out_view = MatrixViewMut::from_row_major(out.as_mut_slice(), m, n)?;

    gemm_conj(
        a_view,
        Conj::No,
        b_view,
        Conj::No,
        out_view,
        Accum::Replace,
        T::ONE,
        exec,
        MemStack::new(&mut workspace.gemm_buf),
    )?;

    Ok(())
}

/// Parallel Kolda–Bader mode-`mode` unfolding `X_(mode)` of shape
/// `n_mode × (prod_{k != mode} n_k)` over `exec`.
///
/// # Errors
/// Returns [`SolveError::InvalidOption`] if `mode >= tensor.order()`, or [`SolveError::Shape`]
/// if dimensions overflow or allocation fails.
pub fn unfold_par<T: KernelScalar>(
    tensor: &Tensor<T>,
    mode: usize,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let d = tensor.order();

    if mode >= d {
        return Err(SolveError::InvalidOption {
            name: "mode",
            requirement: "mode < tensor.order()",
        });
    }

    let rows = tensor.shape()[mode];
    let cols = other_modes_product(tensor.shape(), mode)?;
    let mut mat = Mat::try_zeros(rows, cols)?;

    if rows == 0 || cols == 0 {
        return Ok(mat);
    }

    unfold_into_par(tensor, mode, mat.view_mut(), exec)?;

    Ok(mat)
}

/// Parallel zero-allocation Kolda–Bader mode-`mode` unfolding directly into `out` (`rows × cols`,
/// column-major or general strided [`MatrixViewMut`]).
///
/// # Errors
/// Returns [`SolveError::InvalidOption`] if `mode >= tensor.order()`, or
/// [`SolveError::DimensionMismatch`] if `out.shape()` does not match the mode-`mode` unfolding.
pub fn unfold_into_par<T: KernelScalar>(
    tensor: &Tensor<T>,
    mode: usize,
    out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let d = tensor.order();

    if mode >= d {
        return Err(SolveError::InvalidOption {
            name: "mode",
            requirement: "mode < tensor.order()",
        });
    }

    let rows = tensor.shape()[mode];
    let cols = other_modes_product(tensor.shape(), mode)?;

    if out.shape() != (rows, cols) {
        return Err(SolveError::DimensionMismatch {
            expected: (rows, cols),
            actual: out.shape(),
        });
    }

    if rows == 0 || cols == 0 {
        return Ok(());
    }

    let shape = tensor.shape();
    let rm_strides = build_rm_strides(shape);
    let mode_stride = rm_strides[mode];
    let other_modes: Vec<usize> = (0..d).filter(|&k| k != mode).collect();
    let other_dims: Vec<usize> = other_modes.iter().map(|&k| shape[k]).collect();
    let other_rm_strides: Vec<usize> = other_modes.iter().map(|&k| rm_strides[k]).collect();

    unfold_cols_rec(
        tensor.as_slice(),
        rows,
        mode_stride,
        &other_dims,
        &other_rm_strides,
        0,
        out,
        exec,
    )?;

    Ok(())
}

/// Parallel inverse of [`unfold_par`]: fold Kolda–Bader mode-`mode` matrix `mat` back into a
/// contiguous row-major [`Tensor`] of `shape` via `exec`.
///
/// # Errors
/// Returns [`SolveError`] if `mode >= shape.len()`, `mat.shape()` mismatches, or allocation fails.
pub fn fold_par<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    mode: usize,
    shape: &[usize],
    exec: Executor<'_>,
) -> Result<Tensor<T>, SolveError> {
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

    if rows > 0 && cols > 0 {
        fold_into_slice_par(mat, mode, shape, &mut data, exec);
    }

    Tensor::from_vec(shape, data)
}

/// Parallel zero-unfold `mode`-mode product `Y = tensor ×_mode factor` (`factor` is
/// `r × tensor.shape()[mode]`) using slab-batched BLAS-3 GEMM over `exec`.
///
/// # Errors
/// Returns [`SolveError`] if `mode >= tensor.order()`, `factor.ncols() != tensor.shape()[mode]`,
/// or allocation/GEMM fails.
pub fn mode_product_par<T: KernelScalar>(
    tensor: &Tensor<T>,
    mode: usize,
    factor: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Tensor<T>, SolveError> {
    let d = tensor.order();

    if mode >= d {
        return Err(SolveError::InvalidOption {
            name: "mode",
            requirement: "mode < tensor.order()",
        });
    }

    let n_mode = tensor.shape()[mode];

    if factor.ncols() != n_mode {
        return Err(SolveError::DimensionMismatch {
            expected: (factor.nrows(), n_mode),
            actual: factor.shape(),
        });
    }

    let mut out_shape = tensor.shape().to_vec();
    out_shape[mode] = factor.nrows();
    let mut out = Tensor::try_zeros(&out_shape)?;

    if out.is_empty() || tensor.is_empty() {
        return Ok(out);
    }

    let mut ws =
        TensorContractWorkspace::for_mode_product(tensor.shape(), mode, factor.nrows(), exec)?;
    mode_product_into(tensor, mode, factor, &mut out, &mut ws, exec)?;

    Ok(out)
}

/// Parallel zero-unfold, zero-allocation `mode`-mode product `out = tensor ×_mode factor` using
/// reusable `workspace` and [`Executor`].
///
/// Avoids intermediate unfolding/folding copies completely by dispatching contiguous slabs straight
/// to BLAS-3 `gemm_conj`. Performs **zero heap allocations (`alloc_count == 0`)** once `workspace`
/// is prepared via [`TensorContractWorkspace::for_mode_product`].
///
/// # Errors
/// Returns [`SolveError`] if `mode`, `factor`, or `out` dimensions disagree, or on cancellation /
/// GEMM failure.
pub fn mode_product_into<T: KernelScalar>(
    tensor: &Tensor<T>,
    mode: usize,
    factor: MatrixView<'_, T>,
    out: &mut Tensor<T>,
    workspace: &mut TensorContractWorkspace<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let shape = tensor.shape();
    let d = shape.len();

    if mode >= d {
        return Err(SolveError::InvalidOption {
            name: "mode",
            requirement: "mode < tensor.order()",
        });
    }

    let n_m = shape[mode];
    let r = factor.nrows();

    if factor.ncols() != n_m {
        return Err(SolveError::DimensionMismatch {
            expected: (r, n_m),
            actual: factor.shape(),
        });
    }

    if out.order() != d {
        return Err(SolveError::DimensionMismatch {
            expected: (d, 1),
            actual: (out.order(), 1),
        });
    }

    for (ax, (&s_in, &s_out)) in shape.iter().zip(out.shape().iter()).enumerate() {
        let expected = if ax == mode { r } else { s_in };

        if s_out != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, ax),
                actual: (s_out, ax),
            });
        }
    }

    if out.is_empty() || tensor.is_empty() {
        out.as_mut_slice().fill(T::ZERO);

        return Ok(());
    }

    let outer = checked_product(&shape[..mode])?;
    let inner = checked_product(&shape[(mode + 1)..])?;

    workspace.prepare_mode_product(shape, mode, r, exec)?;
    let stack = MemStack::new(&mut workspace.gemm_buf);

    if outer == 1 {
        // Leading mode: X is already `n_m × inner` row-major -> single parallel GEMM `factor * X`.
        let x_mat = MatrixView::from_row_major(tensor.as_slice(), n_m, inner)?;
        let out_mat = MatrixViewMut::from_row_major(out.as_mut_slice(), r, inner)?;
        gemm_conj(
            factor,
            Conj::No,
            x_mat,
            Conj::No,
            out_mat,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        return Ok(());
    }

    if inner == 1 {
        // Trailing mode: X is already `outer × n_m` row-major -> single parallel GEMM `X * factor^T`.
        let x_mat = MatrixView::from_row_major(tensor.as_slice(), outer, n_m)?;
        let out_mat = MatrixViewMut::from_row_major(out.as_mut_slice(), outer, r)?;
        gemm_conj(
            x_mat,
            Conj::No,
            factor.transpose(),
            Conj::No,
            out_mat,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        return Ok(());
    }

    // Interior mode: `outer` contiguous `(n_m × inner)` slabs multiplied in parallel via Executor.
    mode_product_slabs_rec(
        tensor.as_slice(),
        out.as_mut_slice(),
        factor,
        outer,
        n_m,
        r,
        inner,
        exec,
        stack,
    )
}

/// Parallel contraction of two adjacent 3-way TT cores `core_a` (`[r_l, n_a, r_m]`) and `core_b`
/// (`[r_m, n_b, r_r]`) into a 4-way merged core `[r_l, n_a, n_b, r_r]` using BLAS-3 GEMM.
///
/// # Errors
/// Returns [`SolveError`] if either core is not 3-way, bond dimensions disagree, or allocation
/// fails.
pub fn contract_tt_cores_par<T: KernelScalar>(
    core_a: &Tensor<T>,
    core_b: &Tensor<T>,
    exec: Executor<'_>,
) -> Result<Tensor<T>, SolveError> {
    if core_a.order() != 3 || core_b.order() != 3 {
        return Err(SolveError::InvalidOption {
            name: "cores",
            requirement: "TT cores must have order 3",
        });
    }

    let sa = [core_a.shape()[0], core_a.shape()[1], core_a.shape()[2]];
    let sb = [core_b.shape()[0], core_b.shape()[1], core_b.shape()[2]];

    if sa[2] != sb[0] {
        return Err(SolveError::DimensionMismatch {
            expected: (sa[2], 1),
            actual: (sb[0], 1),
        });
    }

    let mut out = Tensor::try_zeros(&[sa[0], sa[1], sb[1], sb[2]])?;
    let mut ws = TensorContractWorkspace::for_tt_core_contraction(sa, sb, exec)?;
    contract_tt_cores_into(core_a, core_b, &mut out, &mut ws, exec)?;

    Ok(out)
}

/// Zero-allocation parallel contraction of two adjacent 3-way TT cores `core_a` (`[r_l, n_a, r_m]`)
/// and `core_b` (`[r_m, n_b, r_r]`) directly into pre-allocated 4-way `out` (`[r_l, n_a, n_b, r_r]`)
/// using reusable `workspace` (`alloc_count == 0`).
///
/// # Errors
/// Returns [`SolveError`] if shapes mismatch, cancellation occurs, or GEMM fails.
pub fn contract_tt_cores_into<T: KernelScalar>(
    core_a: &Tensor<T>,
    core_b: &Tensor<T>,
    out: &mut Tensor<T>,
    workspace: &mut TensorContractWorkspace<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if core_a.order() != 3 || core_b.order() != 3 {
        return Err(SolveError::InvalidOption {
            name: "cores",
            requirement: "TT cores must have order 3",
        });
    }

    let r_l = core_a.shape()[0];
    let n_a = core_a.shape()[1];
    let r_m = core_a.shape()[2];
    let n_b = core_b.shape()[1];
    let r_r = core_b.shape()[2];

    if core_b.shape()[0] != r_m {
        return Err(SolveError::DimensionMismatch {
            expected: (r_m, 1),
            actual: (core_b.shape()[0], 1),
        });
    }

    if out.shape() != [r_l, n_a, n_b, r_r] {
        return Err(SolveError::DimensionMismatch {
            expected: (r_l * n_a, n_b * r_r),
            actual: (out.len(), out.order()),
        });
    }

    let m = r_l * n_a;
    let n = n_b * r_r;

    if m == 0 || r_m == 0 || n == 0 {
        out.as_mut_slice().fill(T::ZERO);

        return Ok(());
    }

    let req = gemm_scratch_req::<T>(m, r_m, n, exec);
    workspace.ensure_gemm_scratch(req);

    let a_view = MatrixView::from_row_major(core_a.as_slice(), m, r_m)?;
    let b_view = MatrixView::from_row_major(core_b.as_slice(), r_m, n)?;
    let out_view = MatrixViewMut::from_row_major(out.as_mut_slice(), m, n)?;

    gemm_conj(
        a_view,
        Conj::No,
        b_view,
        Conj::No,
        out_view,
        Accum::Replace,
        T::ONE,
        exec,
        MemStack::new(&mut workspace.gemm_buf),
    )?;

    Ok(())
}

fn ensure_vec_len<T: KernelScalar>(buf: &mut Vec<T>, len: usize) -> Result<(), SolveError> {
    if buf.len() < len {
        buf.try_reserve_exact(len - buf.len())
            .map_err(|_| ShapeError::AllocationFailed { elements: len })?;
        buf.resize(len, T::ZERO);
    }

    Ok(())
}

fn contracted_output_shape(
    shape_a: &[usize],
    axes_a: &[usize],
    shape_b: &[usize],
    axes_b: &[usize],
) -> Result<Vec<usize>, SolveError> {
    if axes_a.len() != axes_b.len() {
        return Err(SolveError::DimensionMismatch {
            expected: (axes_a.len(), 1),
            actual: (axes_b.len(), 1),
        });
    }

    let mut mark_a = vec![false; shape_a.len()];
    let mut mark_b = vec![false; shape_b.len()];

    for (&ax_a, &ax_b) in axes_a.iter().zip(axes_b.iter()) {
        if ax_a >= shape_a.len() || ax_b >= shape_b.len() {
            return Err(SolveError::InvalidOption {
                name: "axes",
                requirement: "every contraction axis must be strictly less than tensor order",
            });
        }

        if mark_a[ax_a] || mark_b[ax_b] {
            return Err(SolveError::InvalidOption {
                name: "axes",
                requirement: "contraction axes must not contain duplicates",
            });
        }

        if shape_a[ax_a] != shape_b[ax_b] {
            return Err(SolveError::DimensionMismatch {
                expected: (shape_a[ax_a], 1),
                actual: (shape_b[ax_b], 1),
            });
        }

        mark_a[ax_a] = true;
        mark_b[ax_b] = true;
    }

    let mut out =
        Vec::with_capacity((shape_a.len() - axes_a.len()) + (shape_b.len() - axes_b.len()));

    for (ax, &dim) in shape_a.iter().enumerate() {
        if !mark_a[ax] {
            out.push(dim);
        }
    }

    for (ax, &dim) in shape_b.iter().enumerate() {
        if !mark_b[ax] {
            out.push(dim);
        }
    }

    Ok(out)
}

fn fill_rm_strides(shape: &[usize], out: &mut Vec<usize>) {
    let d = shape.len();
    out.clear();

    if out.capacity() < d {
        out.reserve(d - out.capacity());
    }

    out.resize(d, 1);

    for axis in (0..d.saturating_sub(1)).rev() {
        out[axis] = out[axis + 1] * shape[axis + 1];
    }
}

fn build_rm_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = Vec::with_capacity(shape.len());
    fill_rm_strides(shape, &mut s);
    s
}

fn fill_perm_metadata(
    in_shape: &[usize],
    in_rm_strides: &[usize],
    perm: &[usize],
    out_dims: &mut Vec<usize>,
    out_strides: &mut Vec<usize>,
    in_strides_per_out: &mut Vec<usize>,
) {
    let d = perm.len();
    out_dims.clear();
    in_strides_per_out.clear();

    if out_dims.capacity() < d {
        out_dims.reserve(d - out_dims.capacity());
    }

    if in_strides_per_out.capacity() < d {
        in_strides_per_out.reserve(d - in_strides_per_out.capacity());
    }

    for &ax in perm {
        out_dims.push(in_shape[ax]);
        in_strides_per_out.push(in_rm_strides[ax]);
    }

    fill_rm_strides(out_dims, out_strides);
}

fn permute_tensor_parallel<T: KernelScalar>(
    src: &[T],
    dst: &mut [T],
    out_dims: &[usize],
    out_strides: &[usize],
    in_strides_per_out: &[usize],
    exec: Executor<'_>,
) {
    permute_chunk_rec(src, dst, 0, out_dims, out_strides, in_strides_per_out, exec);
}

fn permute_chunk_rec<T: KernelScalar>(
    src: &[T],
    dst: &mut [T],
    base_out: usize,
    out_dims: &[usize],
    out_strides: &[usize],
    in_strides_per_out: &[usize],
    exec: Executor<'_>,
) {
    let len = dst.len();

    if len == 0 {
        return;
    }

    if exec.lanes() <= 1 || len <= 4096 {
        let d = out_dims.len();

        if d == 0 {
            dst[0] = src[0];
            return;
        }

        let inner_dim = out_dims[d - 1];
        let inner_in_stride = in_strides_per_out[d - 1];
        let mut idx = base_out;

        while idx < base_out + len {
            let mut rem = idx;
            let mut src_off = 0usize;

            for axis in 0..d {
                let coord = rem / out_strides[axis];
                rem -= coord * out_strides[axis];
                src_off += coord * in_strides_per_out[axis];
            }

            // Copy contiguous inner run along the fastest output dimension.
            let inner_pos = idx % inner_dim;
            let run = (inner_dim - inner_pos).min(base_out + len - idx);
            let dst_base = idx - base_out;

            if inner_in_stride == 1 {
                dst[dst_base..(dst_base + run)].copy_from_slice(&src[src_off..(src_off + run)]);
            } else {
                for t in 0..run {
                    dst[dst_base + t] = src[src_off + t * inner_in_stride];
                }
            }

            idx += run;
        }

        return;
    }

    let mid = len / 2;
    let (l_dst, r_dst) = dst.split_at_mut(mid);

    exec.join(
        MemStack::new(&mut []),
        |le, _| {
            permute_chunk_rec(
                src,
                l_dst,
                base_out,
                out_dims,
                out_strides,
                in_strides_per_out,
                le,
            )
        },
        |re, _| {
            permute_chunk_rec(
                src,
                r_dst,
                base_out + mid,
                out_dims,
                out_strides,
                in_strides_per_out,
                re,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn unfold_cols_rec<T: KernelScalar>(
    src: &[T],
    rows: usize,
    mode_stride: usize,
    other_dims: &[usize],
    other_rm_strides: &[usize],
    col_start: usize,
    mut out: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n_cols = out.ncols();

    if n_cols == 0 {
        return Ok(());
    }

    if exec.lanes() <= 1 || n_cols * rows <= 4096 || n_cols <= 4 {
        for local_c in 0..n_cols {
            let mut rem = col_start + local_c;
            let mut base_off = 0usize;

            for (&dim, &stride) in other_dims.iter().zip(other_rm_strides.iter()) {
                let coord = rem % dim;
                rem /= dim;
                base_off += coord * stride;
            }

            if mode_stride == 1 {
                for r in 0..rows {
                    out[(r, local_c)] = src[base_off + r];
                }
            } else {
                for r in 0..rows {
                    out[(r, local_c)] = src[base_off + r * mode_stride];
                }
            }
        }

        return Ok(());
    }

    let mid = n_cols / 2;
    let (left, right) = out.split_at_columns(mid)?;

    let (res_l, res_r) = exec.join(
        MemStack::new(&mut []),
        |le, _| {
            unfold_cols_rec(
                src,
                rows,
                mode_stride,
                other_dims,
                other_rm_strides,
                col_start,
                left,
                le,
            )
        },
        |re, _| {
            unfold_cols_rec(
                src,
                rows,
                mode_stride,
                other_dims,
                other_rm_strides,
                col_start + mid,
                right,
                re,
            )
        },
    );

    res_l?;
    res_r
}

fn fold_into_slice_par<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    mode: usize,
    shape: &[usize],
    dst: &mut [T],
    exec: Executor<'_>,
) {
    let d = shape.len();
    let outer = shape[..mode].iter().product::<usize>();
    let n_m = shape[mode];
    let inner = shape[(mode + 1)..].iter().product::<usize>();

    // In Kolda-Bader ordering, column index is `col = c_before + outer * c_after` where
    // `c_before` enumerates modes `< mode` (first mode varying fastest) and `c_after` enumerates
    // modes `> mode` (mode `mode + 1` varying fastest).
    let before_dims = &shape[..mode];
    let after_dims = &shape[(mode + 1)..];
    let before_rm = build_rm_strides(before_dims);
    let after_rm = build_rm_strides(after_dims);

    // Precompute row-major outer slab -> Kolda-Bader `c_before` mapping (or compute on the fly).
    let _ = d;

    fold_slabs_rec(
        mat,
        dst,
        0,
        outer,
        n_m,
        inner,
        before_dims,
        &before_rm,
        after_dims,
        &after_rm,
        exec,
    );
}

#[allow(clippy::too_many_arguments)]
fn fold_slabs_rec<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    dst: &mut [T],
    slab_start: usize,
    slab_count: usize,
    n_m: usize,
    inner: usize,
    before_dims: &[usize],
    before_rm: &[usize],
    after_dims: &[usize],
    after_rm: &[usize],
    exec: Executor<'_>,
) {
    if slab_count == 0 {
        return;
    }

    let slab_len = n_m * inner;
    let outer_total: usize = before_dims.iter().product();

    if exec.lanes() <= 1 || slab_count * slab_len <= 4096 || slab_count <= 2 {
        for s_rel in 0..slab_count {
            let s_abs = slab_start + s_rel;

            // Convert row-major outer index `s_abs` into Kolda-Bader `c_before`.
            let mut rem = s_abs;
            let mut c_before = 0usize;
            let mut kb_stride = 1usize;

            for (&dim, &rm_s) in before_dims.iter().zip(before_rm.iter()) {
                let coord = rem / rm_s;
                rem -= coord * rm_s;
                c_before += coord * kb_stride;
                kb_stride *= dim;
            }

            let dst_slab = &mut dst[(s_rel * slab_len)..((s_rel + 1) * slab_len)];

            for inner_idx in 0..inner {
                let mut rem_a = inner_idx;
                let mut c_after = 0usize;
                let mut kb_a = 1usize;

                for (&dim, &rm_s) in after_dims.iter().zip(after_rm.iter()) {
                    let coord = rem_a / rm_s;
                    rem_a -= coord * rm_s;
                    c_after += coord * kb_a;
                    kb_a *= dim;
                }

                let col = c_before + outer_total * c_after;

                for r in 0..n_m {
                    dst_slab[r * inner + inner_idx] = mat[(r, col)];
                }
            }
        }

        return;
    }

    let mid = slab_count / 2;
    let (l_dst, r_dst) = dst.split_at_mut(mid * slab_len);

    exec.join(
        MemStack::new(&mut []),
        |le, _| {
            fold_slabs_rec(
                mat,
                l_dst,
                slab_start,
                mid,
                n_m,
                inner,
                before_dims,
                before_rm,
                after_dims,
                after_rm,
                le,
            )
        },
        |re, _| {
            fold_slabs_rec(
                mat,
                r_dst,
                slab_start + mid,
                slab_count - mid,
                n_m,
                inner,
                before_dims,
                before_rm,
                after_dims,
                after_rm,
                re,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn mode_product_slabs_rec<T: KernelScalar>(
    src: &[T],
    dst: &mut [T],
    factor: MatrixView<'_, T>,
    slab_count: usize,
    n_m: usize,
    r: usize,
    inner: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if slab_count == 0 {
        return Ok(());
    }

    let in_slab = n_m * inner;
    let out_slab = r * inner;

    if exec.lanes() <= 1 || slab_count == 1 {
        for s in 0..slab_count {
            exec.check_cancelled()?;
            let x_view =
                MatrixView::from_row_major(&src[s * in_slab..(s + 1) * in_slab], n_m, inner)?;
            let y_view = MatrixViewMut::from_row_major(
                &mut dst[s * out_slab..(s + 1) * out_slab],
                r,
                inner,
            )?;

            gemm_conj(
                factor,
                Conj::No,
                x_view,
                Conj::No,
                y_view,
                Accum::Replace,
                T::ONE,
                Executor::Seq,
                stack,
            )?;
        }

        return Ok(());
    }

    let left_lanes = exec.lanes() / 2;
    let mid = ((slab_count * left_lanes) / exec.lanes()).clamp(1, slab_count - 1);
    let (l_src, r_src) = src.split_at(mid * in_slab);
    let (l_dst, r_dst) = dst.split_at_mut(mid * out_slab);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| mode_product_slabs_rec(l_src, l_dst, factor, mid, n_m, r, inner, le, ls),
        |re, rs| {
            mode_product_slabs_rec(
                r_src,
                r_dst,
                factor,
                slab_count - mid,
                n_m,
                r,
                inner,
                re,
                rs,
            )
        },
    );

    res_l?;
    res_r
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
