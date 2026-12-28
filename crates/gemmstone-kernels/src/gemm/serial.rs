//! Dispatch one serial product. Precision conversion happens in the packing loop.
use super::{GemmBackendPolicy, Product, complex};
use crate::{
    Accum,
    native::{NativeScalar, ScalarProduct},
    portable::{self, MultiplyOps},
};
use gemmstone_core::{
    Complex, KernelReal, KernelScalar, MatrixView, MatrixViewMut, MemStack, StackReq,
};

// The four supported GEMM precision pairs use direct casts. Equal
// precisions are passed through without conversion in the packing loop.
pub(super) trait PackInto<S>: KernelReal {
    fn pack_into(self) -> S;
}

impl<S: KernelReal> PackInto<S> for S {
    #[inline]
    fn pack_into(self) -> S {
        self
    }
}

impl PackInto<f32> for f64 {
    #[inline]
    fn pack_into(self) -> f32 {
        self as f32
    }
}

impl PackInto<f64> for f32 {
    #[inline]
    fn pack_into(self) -> f64 {
        self as f64
    }
}

// Each output representation defines its serial kernel and packing requirements.
// Mixed products use the same dispatch as homogeneous real products.
pub(super) trait SerialKernel<A, B>: KernelScalar {
    const REAL_WORK_FACTOR: usize;

    fn serial_scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq;

    fn serial_gemm(
        left: MatrixView<'_, A>,
        right: MatrixView<'_, B>,
        output: MatrixViewMut<'_, Self>,
        product: Product<Self>,
        backend: GemmBackendPolicy,
        stack: &mut MemStack,
    );
}

impl<A: PackInto<S>, B: PackInto<S>, S: NativeScalar> SerialKernel<A, B> for S {
    const REAL_WORK_FACTOR: usize = 1;

    fn serial_scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
        S::scratch_req(rows, depth, cols)
    }

    fn serial_gemm(
        left: MatrixView<'_, A>,
        right: MatrixView<'_, B>,
        output: MatrixViewMut<'_, Self>,
        product: Product<Self>,
        backend: GemmBackendPolicy,
        stack: &mut MemStack,
    ) {
        execute_real(
            left,
            right,
            output,
            product.accum,
            product.alpha,
            backend,
            stack,
        );
    }
}

impl<R: NativeScalar> SerialKernel<Complex<R>, Complex<R>> for Complex<R>
where
    Complex<R>: KernelScalar,
{
    const REAL_WORK_FACTOR: usize = 4;

    fn serial_scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
        complex::scratch_req::<R>(rows, depth, cols)
    }

    fn serial_gemm(
        left: MatrixView<'_, Self>,
        right: MatrixView<'_, Self>,
        output: MatrixViewMut<'_, Self>,
        product: Product<Self>,
        backend: GemmBackendPolicy,
        stack: &mut MemStack,
    ) {
        complex::multiply(left, right, output, product, backend, stack);
    }
}

#[inline(always)]
pub(super) fn execute_real<A: PackInto<S>, B: PackInto<S>, S: NativeScalar>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    mut output: MatrixViewMut<'_, S>,
    accum: Accum,
    alpha: S,
    backend: GemmBackendPolicy,
    stack: &mut MemStack,
) {
    let try_native = match backend {
        GemmBackendPolicy::ForceScalar | GemmBackendPolicy::ForceVector => false,
        GemmBackendPolicy::ForceSme2 => true,
        GemmBackendPolicy::Auto => {
            left.nrows() >= 16
                && right.ncols() >= 8
                && left.ncols() >= 16
                && left.layout().is_non_negative_strides()
                && right.layout().is_non_negative_strides()
                && output.layout().is_non_negative_strides()
        }
    };

    if try_native
        && S::compute(
            left,
            right,
            output.reborrow(),
            ScalarProduct {
                map_a: A::pack_into,
                map_b: B::pack_into,
                accum,
                alpha,
            },
            stack,
        )
    {
        return;
    }

    portable::multiply(
        left,
        right,
        output,
        MultiplyOps {
            map_a: A::pack_into,
            map_b: B::pack_into,
            conj_left: false,
            conj_right: false,
            accum,
            alpha,
            force_scalar: backend == GemmBackendPolicy::ForceScalar,
        },
        stack,
    );
}
