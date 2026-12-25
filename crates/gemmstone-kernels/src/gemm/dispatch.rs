//! Specialize the public `T: KernelScalar` entry points for the four kernel types.
//! The same mapping selects scratch sizes and the kernel using that scratch.
use core::any::Any;
use gemmstone_core::{KernelScalar, MatrixView, MatrixViewMut};

// Keep concrete kernel bounds private so callers can use any T: KernelScalar.
// The type comparisons are constant after monomorphization. The checked
// conversions below also enforce type equality independently of this macro.
macro_rules! with_kernel {
    (real $field:ty, $kernel:ident => $body:expr) => {
        with_kernel!($field, $kernel, [f32, f64], $body)
    };
    (field $field:ty, $kernel:ident => $body:expr) => {
        with_kernel!($field, $kernel, [f32, f64, gemmstone_core::Complex<f32>, gemmstone_core::Complex<f64>], $body)
    };
    ($field:ty, $kernel:ident, [$($ty:ty),+], $body:expr) => {{
        use core::any::TypeId;
        $(
            if TypeId::of::<$field>() == TypeId::of::<$ty>() {
                type $kernel = $ty;
                $body
            } else
        )+
        {
            unreachable!("unsupported field type")
        }
    }};
}

pub(super) use with_kernel;

#[inline]
pub(super) fn output<T: KernelScalar, U: KernelScalar>(
    output: MatrixViewMut<'_, T>,
    alpha: T,
) -> (MatrixViewMut<'_, U>, U) {
    let &alpha = (&alpha as &dyn Any)
        .downcast_ref::<U>()
        .expect("wrong kernel type");
    // SAFETY: The downcast proves T and U are the identical 'static type.
    // Consuming the view preserves the exclusive borrow and its lifetime.
    (unsafe { output.cast::<U>() }, alpha)
}

#[inline]
pub(super) fn views<'a, 'b, 'c, T: KernelScalar, U: KernelScalar>(
    left: MatrixView<'a, T>,
    right: MatrixView<'b, T>,
    dest: MatrixViewMut<'c, T>,
    alpha: T,
) -> (
    MatrixView<'a, U>,
    MatrixView<'b, U>,
    MatrixViewMut<'c, U>,
    U,
) {
    let (dest, alpha) = output::<T, U>(dest, alpha);
    // SAFETY: output::<T, U> only returns when T and U are identical.
    // Both inputs retain their original borrow lifetimes and layouts.
    unsafe { (left.cast::<U>(), right.cast::<U>(), dest, alpha) }
}
