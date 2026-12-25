//! Matrix products over borrowed views. Validate inputs before dispatching to a concrete scalar.
mod complex;
mod complex_pack;
mod dispatch;
mod parallel;
mod serial;
mod slice;

use crate::{Accum, Conj};
use dispatch::with_kernel;
use gemmstone_core::{
    Executor, KernelReal, KernelScalar, MatrixView, MatrixViewMut, MemStack, ShapeError, StackReq,
    check_shape,
};
use parallel::multiply;
use serial::SerialKernel;
pub use slice::{
    gemm_field_scratch_req, gemm_field_scratch_req_with_shape, gemm_field_slice,
    gemm_field_slice_with_shape,
};

// These parameters are invariant across all output tiles. Only the views,
// scratch and execution budget change as a product is split across lanes.
#[derive(Clone, Copy)]
struct Product<T> {
    conj_left: Conj,
    conj_right: Conj,
    accum: Accum,
    alpha: T,
}

/// Kernel backend dispatch policy for benchmarking and `SME2` spillover control.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GemmBackendPolicy {
    /// Default dispatch: use native `SME2`/`SME` when available and permitted, else per-core
    /// SIMD (`NEON` on `aarch64`, runtime-detected `AVX2 + FMA` on `x86_64`).
    #[default]
    Auto,
    /// Force native `SME2`/`SME` microkernels (bypasses governor permit throttling; falls back to
    /// portable only on unsupported shapes/strides or non-SME platforms).
    ForceSme2,
    /// Force the per-core portable SIMD microkernel (`NEON` on `aarch64`, `AVX2 + FMA` on `x86_64`),
    /// never entering `smstart`.
    ForceVector,
    /// Force pure scalar Rust FMA microkernels (`gemmstone_core::Arithmetic::mul_add`), bypassing `SME2`, `NEON`, and `AVX2 + FMA`.
    ForceScalar,
}

/// Optional dispatch overrides for [`gemm_with_options`] and [`gemm_conj_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GemmDispatchOptions {
    /// Select the kernel family for this call. Defaults to automatic dispatch.
    pub backend: GemmBackendPolicy,
    /// Override minimum `m * n * k` multiply-adds before splitting one GEMM across lanes.
    pub min_parallel_flops: Option<usize>,
    /// Override maximum lanes allowed to parallelize a single GEMM.
    pub max_parallel_lanes: Option<usize>,
}

impl GemmDispatchOptions {
    /// Use the executor's preferred backend and parallel thresholds.
    pub fn for_executor(exec: Executor<'_>) -> Self {
        use gemmstone_core::KernelPreference;

        let backend = match exec.kernel_preference() {
            KernelPreference::Auto => GemmBackendPolicy::Auto,
            KernelPreference::Scalar => GemmBackendPolicy::ForceScalar,
            KernelPreference::Vector => GemmBackendPolicy::ForceVector,
            KernelPreference::MatrixUnit => GemmBackendPolicy::ForceSme2,
        };

        Self {
            backend,
            ..Self::default()
        }
    }

    pub(crate) fn lanes(self, exec: Executor<'_>) -> usize {
        let cap = self.max_parallel_lanes.unwrap_or_else(|| {
            gemmstone_core::KernelThresholds::for_executor(exec).max_intra_gemm_lanes
        });

        exec.lanes().min(cap.max(1))
    }
}

/// Explicit GEMM problem dimensions for `C (m × n) <- alpha * A (m × k) * B (k × n)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmShape {
    /// Output row count (`rows = A.nrows() = C.nrows()`).
    pub m: usize,
    /// Output column count (`cols = B.ncols() = C.ncols()`).
    pub n: usize,
    /// Inner contraction depth (`depth = A.ncols() = B.nrows()`).
    pub k: usize,
}

impl GemmShape {
    /// Construct a [`GemmShape`] from `(m, n, k)` = `(rows, cols, depth)`.
    #[inline]
    pub const fn mnk(m: usize, n: usize, k: usize) -> Self {
        Self { m, n, k }
    }
}

/// Mixed-precision real input matrix view for [`gemm_mixed`].
#[derive(Clone, Copy, Debug)]
pub enum MixedInput<'a> {
    /// Input stored in single precision.
    F32(MatrixView<'a, f32>),
    /// Input stored in double precision.
    F64(MatrixView<'a, f64>),
}

impl MixedInput<'_> {
    /// Number of rows in this view.
    #[inline]
    pub fn nrows(self) -> usize {
        match self {
            Self::F32(v) => v.nrows(),
            Self::F64(v) => v.nrows(),
        }
    }

    /// Number of columns in this view.
    #[inline]
    pub fn ncols(self) -> usize {
        match self {
            Self::F32(v) => v.ncols(),
            Self::F64(v) => v.ncols(),
        }
    }

    /// View dimensions in `(rows, columns)` order.
    #[inline]
    pub fn shape(self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }
}

#[inline]
pub(crate) fn field_real_work_factor<T: KernelScalar>() -> usize {
    with_kernel!(field T, Scalar => <Scalar as SerialKernel<Scalar, Scalar>>::REAL_WORK_FACTOR)
}

#[inline]
pub(crate) fn field_serial_scratch_req<T: KernelScalar>(
    rows: usize,
    depth: usize,
    cols: usize,
) -> StackReq {
    if rows == 0 || cols == 0 || depth == 0 {
        return StackReq::EMPTY;
    }

    with_kernel!(field T, Scalar => <Scalar as SerialKernel<Scalar, Scalar>>::serial_scratch_req(rows, depth, cols))
}

/// Scratch memory requirement for [`gemm`] on `(rows = m, depth = k, cols = n)` and `exec`.
pub fn gemm_scratch_req<T: KernelScalar>(
    rows: usize,
    depth: usize,
    cols: usize,
    exec: Executor<'_>,
) -> StackReq {
    if rows == 0 || cols == 0 || depth == 0 {
        return StackReq::EMPTY;
    }

    let per_lane = field_serial_scratch_req::<T>(rows, depth, cols);
    exec.fission_scratch_req(per_lane)
}

/// Scratch memory requirement for [`gemm_mixed`] on `(rows = m, depth = k, cols = n)` and `exec`.
pub fn gemm_mixed_scratch_req<S: KernelReal>(
    rows: usize,
    depth: usize,
    cols: usize,
    exec: Executor<'_>,
) -> StackReq {
    gemm_scratch_req::<S>(rows, depth, cols, exec)
}

/// Compute `output = alpha * left * right` (`Accum::Replace`) or
/// `output += alpha * left * right` (`Accum::Add`) without heap allocation.
///
/// A zero `alpha` or empty inner dimension contributes zero without reading
/// the inputs. Otherwise the kernel uses the working precision of `T` without
/// scanning the inputs for extreme values. Kernels may apply `alpha` to an
/// operand or to partial or complete dot products. The evaluation order can
/// affect rounding, intermediate overflow or underflow, and non-finite results.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `left.ncols() != right.nrows()` or
/// `output.shape() != (left.nrows(), right.ncols())`.
pub fn gemm<T: KernelScalar>(
    left: MatrixView<'_, T>,
    right: MatrixView<'_, T>,
    output: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    gemm_conj(
        left,
        Conj::No,
        right,
        Conj::No,
        output,
        accum,
        alpha,
        exec,
        stack,
    )
}

/// Like [`gemm`], with explicit [`GemmDispatchOptions`] propagated across parallel worker lanes.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `left.ncols() != right.nrows()` or
/// `output.shape() != (left.nrows(), right.ncols())`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_with_options<T: KernelScalar>(
    left: MatrixView<'_, T>,
    right: MatrixView<'_, T>,
    output: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    gemm_conj_with_options(
        left,
        Conj::No,
        right,
        Conj::No,
        output,
        accum,
        alpha,
        exec,
        opts,
        stack,
    )
}

/// Like [`gemm`], with optional on-the-fly complex conjugation of `left` and/or `right`
/// (`Conj::Yes`), avoiding intermediate copy-conjugate scratch buffers.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `left.ncols() != right.nrows()` or
/// `output.shape() != (left.nrows(), right.ncols())`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_conj<T: KernelScalar>(
    left: MatrixView<'_, T>,
    conj_left: Conj,
    right: MatrixView<'_, T>,
    conj_right: Conj,
    output: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let opts = GemmDispatchOptions::for_executor(exec);
    gemm_conj_with_options(
        left, conj_left, right, conj_right, output, accum, alpha, exec, opts, stack,
    )
}

/// Like [`gemm_conj`], with explicit [`GemmDispatchOptions`] propagated across parallel worker lanes.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `left.ncols() != right.nrows()` or
/// `output.shape() != (left.nrows(), right.ncols())`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_conj_with_options<T: KernelScalar>(
    left: MatrixView<'_, T>,
    conj_left: Conj,
    right: MatrixView<'_, T>,
    conj_right: Conj,
    mut output: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    if !prepare_output(left.shape(), right.shape(), &mut output, accum, alpha)? {
        return Ok(());
    }

    with_kernel!(field T, Scalar => {
        let (left, right, output, alpha) = dispatch::views::<_, Scalar>(left, right, output, alpha);
        let product = Product { conj_left, conj_right, accum, alpha };

        multiply(left, right, output, product, exec, opts, stack)
    });

    Ok(())
}

/// Mixed-precision `f32`/`f64` GEMM converting each input scalar to `S` before arithmetic.
/// The scaling and range behavior is the same as for [`gemm`] in precision `S`.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `left.ncols() != right.nrows()` or
/// `output.shape() != (left.nrows(), right.ncols())`.
pub fn gemm_mixed<S: KernelReal>(
    left: MixedInput<'_>,
    right: MixedInput<'_>,
    mut output: MatrixViewMut<'_, S>,
    accum: Accum,
    alpha: S,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    if !prepare_output(left.shape(), right.shape(), &mut output, accum, alpha)? {
        return Ok(());
    }

    let opts = GemmDispatchOptions::for_executor(exec);

    with_kernel!(real S, Scalar => {
        use MixedInput::{F32, F64};

        let (output, alpha) = dispatch::output::<_, Scalar>(output, alpha);
        let product = Product { conj_left: Conj::No, conj_right: Conj::No, accum, alpha };

        match (left, right) {
            (F32(a), F32(b)) => multiply(a, b, output, product, exec, opts, stack),
            (F32(a), F64(b)) => multiply(a, b, output, product, exec, opts, stack),
            (F64(a), F32(b)) => multiply(a, b, output, product, exec, opts, stack),
            (F64(a), F64(b)) => multiply(a, b, output, product, exec, opts, stack),
        }
    });

    Ok(())
}

// Handle zero products before reading the inputs or acquiring a matrix unit.
fn prepare_output<T: KernelScalar>(
    (m, k): (usize, usize),
    right: (usize, usize),
    output: &mut MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<bool, ShapeError> {
    let n = right.1;
    check_shape((k, n), right)?;
    check_shape((m, n), output.shape())?;

    if output.is_empty() {
        return Ok(false);
    }

    if k == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            output.fill(T::ZERO);
        }
        return Ok(false);
    }

    Ok(true)
}
