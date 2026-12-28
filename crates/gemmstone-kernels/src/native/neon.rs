//! NEON micro-panel packing and alpha-scaling wrappers for [`super::NativeScalar`].
//!
//! Enabled across all `aarch64` targets (macOS and Linux) whenever `not(miri)`.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
use super::NativeScalar;
#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
use crate::pack_numeric;
#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
use gemmstone_core::{KernelReal, MatrixView};

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod pack_neon;

#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
pub(in crate::native) use pack_neon::{scale_f32, scale_f64};

/// Logical source rectangle `(row..row+rows, depth..depth+inner)` for NEON micro-panel packing.
#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
#[derive(Clone, Copy)]
pub(in crate::native) struct PanelWindow {
    pub row: usize,
    pub depth: usize,
    pub rows: usize,
    pub inner: usize,
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
pub(crate) unsafe fn pack_f32<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f32,
) {
    // SAFETY: Caller upholds `pack_neon::pack_f32` panel bounds and disjoint scratch invariants.
    unsafe { pack_neon::pack_f32::<MR>(source, rs, cs, rows, inner, out) };
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
pub(crate) unsafe fn pack_f64<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f64,
) {
    // SAFETY: Caller upholds `pack_neon::pack_f64` panel bounds and disjoint scratch invariants.
    unsafe { pack_neon::pack_f64::<MR>(source, rs, cs, rows, inner, out) };
}

#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
#[inline]
pub(in crate::native) fn pack_panel<'a, Q: KernelReal, S: NativeScalar, const MR: usize>(
    source: MatrixView<'_, Q>,
    window: PanelWindow,
    scratch: &'a mut [core::mem::MaybeUninit<[S; MR]>],
    map: impl Fn(Q) -> S + Copy,
    neon_alpha: Option<S>,
) -> &'a mut [[S; MR]] {
    let PanelWindow {
        row,
        depth,
        rows,
        inner,
    } = window;

    let Some(alpha) = neon_alpha else {
        return pack_numeric::left(source, row, depth, rows, inner, scratch, map);
    };

    if !source.layout().is_non_negative_strides()
        || core::any::TypeId::of::<Q>() != core::any::TypeId::of::<S>()
    {
        return pack_numeric::left(source, row, depth, rows, inner, scratch, map);
    }

    assert!(MR > 0 && MR.is_multiple_of(4) && rows > 0 && rows <= MR);
    assert!(row <= source.nrows() && rows <= source.nrows() - row);
    assert!(depth <= source.ncols() && inner <= source.ncols() - depth);

    let scratch = &mut scratch[..inner];

    if inner == 0 {
        return &mut [];
    }

    let (rs, cs) = source.strides();
    let rs = rs as usize;
    let cs = cs as usize;

    // SAFETY: exact primitive scalar identity with non-negative strides establishes
    // the bit layout. Checked ranges select only logical source cells;
    // scratch is private, disjoint, and large enough for every padded lane.
    unsafe {
        S::pack::<MR>(
            source.as_ptr().add(row * rs + depth * cs).cast::<S>(),
            rs,
            cs,
            rows,
            inner,
            scratch.as_mut_ptr().cast(),
        );

        if alpha != S::ONE {
            S::scale_packed(scratch.as_mut_ptr().cast(), inner * MR, alpha);
        }

        core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner)
    }
}

#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
pub(in crate::native) fn pack_native_rows<'a, Q: KernelReal, S: NativeScalar>(
    source: MatrixView<'_, Q>,
    window: PanelWindow,
    scratch: &'a mut [core::mem::MaybeUninit<[S; 32]>],
    map: impl Fn(Q) -> S + Copy,
    neon_alpha: Option<S>,
) -> &'a mut [[S; 32]] {
    let PanelWindow {
        row,
        depth,
        rows,
        inner,
    } = window;

    assert!(row <= source.nrows() && rows <= source.nrows() - row);

    let count = rows
        .div_ceil(32)
        .checked_mul(inner)
        .expect("bounded packed rows");
    let scratch = &mut scratch[..count];

    for r in (0..rows).step_by(32) {
        let start = r / 32 * inner;
        pack_panel(
            source,
            PanelWindow {
                row: row + r,
                depth,
                rows: 32.min(rows - r),
                inner,
            },
            &mut scratch[start..start + inner],
            map,
            neon_alpha,
        );
    }

    // SAFETY: every packed micro-panel initialized inner full 32-lane rows.
    unsafe { core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), count) }
}
