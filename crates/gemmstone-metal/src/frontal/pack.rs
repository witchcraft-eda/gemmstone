//! Matrix view packing/unpacking, UMA upload/download transfers, and row-swap helpers for
//! [`super::MetalFrontalOffload`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{MetalError, ds_to_f64, f64_to_ds};
use gemmstone_core::{MatrixView, MatrixViewMut, NumericError, SolveError};

pub(super) enum UploadError {
    NonFinite,
    Overflow,
}

pub(super) fn upload_lower_f64_to_f32(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [f32],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for r in 0..n {
            let row = r * n;
            for c in 0..=r {
                let s = src[row + c];
                if !s.is_finite() {
                    return Err(UploadError::NonFinite);
                }
                let v = s as f32;
                if !v.is_finite() {
                    return Err(UploadError::Overflow);
                }
                dst[row + c] = v;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..=r {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let v = s as f32;
            if !v.is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = v;
        }
    }

    Ok(())
}

pub(super) fn upload_lower_f64_to_ds(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [[f32; 2]],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for r in 0..n {
            let row = r * n;
            for c in 0..=r {
                let s = src[row + c];
                if !s.is_finite() {
                    return Err(UploadError::NonFinite);
                }
                let ds = f64_to_ds(s);
                if !ds[0].is_finite() {
                    return Err(UploadError::Overflow);
                }
                dst[row + c] = ds;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..=r {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = ds;
        }
    }

    Ok(())
}

pub(super) fn upload_full_f64_to_f32(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [f32],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let v = s as f32;
            if !v.is_finite() {
                return Err(UploadError::Overflow);
            }
            *d = v;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let v = s as f32;
            if !v.is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = v;
        }
    }

    Ok(())
}

pub(super) fn upload_full_f64_to_ds(
    view: MatrixView<'_, f64>,
    n: usize,
    dst: &mut [[f32; 2]],
) -> Result<(), UploadError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(UploadError::Overflow);
            }
            *d = ds;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let s = *view.get(r, c).unwrap();
            if !s.is_finite() {
                return Err(UploadError::NonFinite);
            }
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(UploadError::Overflow);
            }
            dst[row + c] = ds;
        }
    }

    Ok(())
}

pub(super) fn download_lower_f32_cols_to_view(
    src: &[f32],
    n: usize,
    col_limit: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..n {
            let row = r * n;
            let c_end = (r + 1).min(col_limit);
            for c in 0..c_end {
                let v = f64::from(src[row + c]);
                if !v.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                slice[row + c] = v;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        let c_end = (r + 1).min(col_limit);
        for c in 0..c_end {
            let v = f64::from(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

pub(super) fn download_lower_ds_cols_to_view(
    src: &[[f32; 2]],
    n: usize,
    col_limit: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..n {
            let row = r * n;
            let c_end = (r + 1).min(col_limit);
            for c in 0..c_end {
                let v = ds_to_f64(src[row + c]);
                if !v.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                slice[row + c] = v;
            }
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        let c_end = (r + 1).min(col_limit);
        for c in 0..c_end {
            let v = ds_to_f64(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

pub(super) fn download_full_f32_to_view(
    src: &[f32],
    n: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            let v = f64::from(s);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *d = v;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let v = f64::from(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

pub(super) fn download_full_ds_to_view(
    src: &[[f32; 2]],
    n: usize,
    mut dst: MatrixViewMut<'_, f64>,
) -> Result<(), SolveError> {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            let v = ds_to_f64(s);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *d = v;
        }
        return Ok(());
    }

    for r in 0..n {
        let row = r * n;
        for c in 0..n {
            let v = ds_to_f64(src[row + c]);
            if !v.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            *dst.get_mut(r, c).unwrap() = v;
        }
    }

    Ok(())
}

pub(super) fn pack_view_to_f32(
    view: MatrixView<'_, f64>,
    dst: &mut [f32],
) -> Result<(), MetalError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            let v = s as f32;
            if !v.is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows f32".into(),
                });
            }
            *d = v;
        }
        return Ok(());
    }

    let (m, n) = view.shape();
    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            let v = (*view.get(r, c).unwrap()) as f32;
            if !v.is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows f32".into(),
                });
            }
            dst[row + c] = v;
        }
    }

    Ok(())
}

pub(super) fn pack_view_to_ds(
    view: MatrixView<'_, f64>,
    dst: &mut [[f32; 2]],
) -> Result<(), MetalError> {
    if let Some(src) = view.as_row_major_slice() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            let ds = f64_to_ds(s);
            if !ds[0].is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows ds_float2".into(),
                });
            }
            *d = ds;
        }
        return Ok(());
    }

    let (m, n) = view.shape();
    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            let ds = f64_to_ds(*view.get(r, c).unwrap());
            if !ds[0].is_finite() {
                return Err(MetalError::InvalidArgument {
                    message: "matrix entry is non-finite or overflows ds_float2".into(),
                });
            }
            dst[row + c] = ds;
        }
    }

    Ok(())
}

pub(super) fn unpack_f32_to_view(src: &[f32], m: usize, n: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            *d = f64::from(s);
        }
        return;
    }

    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            *dst.get_mut(r, c).unwrap() = f64::from(src[row + c]);
        }
    }
}

pub(super) fn unpack_ds_to_view(
    src: &[[f32; 2]],
    m: usize,
    n: usize,
    mut dst: MatrixViewMut<'_, f64>,
) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for (d, &s) in slice.iter_mut().zip(src.iter()) {
            *d = ds_to_f64(s);
        }
        return;
    }

    for r in 0..m {
        let row = r * n;
        for c in 0..n {
            *dst.get_mut(r, c).unwrap() = ds_to_f64(src[row + c]);
        }
    }
}

pub(super) fn unpack_lower_f32_to_view(src: &[f32], m: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..m {
            let row = r * m;
            for c in 0..=r {
                slice[row + c] = f64::from(src[row + c]);
            }
        }
        return;
    }

    for r in 0..m {
        let row = r * m;
        for c in 0..=r {
            *dst.get_mut(r, c).unwrap() = f64::from(src[row + c]);
        }
    }
}

pub(super) fn unpack_lower_ds_to_view(src: &[[f32; 2]], m: usize, mut dst: MatrixViewMut<'_, f64>) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..m {
            let row = r * m;
            for c in 0..=r {
                slice[row + c] = ds_to_f64(src[row + c]);
            }
        }
        return;
    }

    for r in 0..m {
        let row = r * m;
        for c in 0..=r {
            *dst.get_mut(r, c).unwrap() = ds_to_f64(src[row + c]);
        }
    }
}

pub(super) fn unpack_lower_submatrix_to_view(
    tail: &[f64],
    rem: usize,
    offset: usize,
    mut dst: MatrixViewMut<'_, f64>,
) {
    let n = dst.nrows();
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..rem {
            let dst_row = (offset + r) * n + offset;
            let src_row = r * rem;
            slice[dst_row..dst_row + r + 1].copy_from_slice(&tail[src_row..src_row + r + 1]);
        }
        return;
    }

    for r in 0..rem {
        let src_row = r * rem;
        for c in 0..=r {
            *dst.get_mut(offset + r, offset + c).unwrap() = tail[src_row + c];
        }
    }
}

pub(super) fn apply_row_swaps_outside_panel<T>(
    buf: &mut [T],
    n: usize,
    k: usize,
    nb: usize,
    piv: &[usize],
) {
    let right_col = k + nb;

    for j in 0..nb {
        let r0 = k + j;
        let r1 = piv[r0];
        if r1 == r0 {
            continue;
        }

        debug_assert!(r1 > r0);
        let (top, bot) = buf.split_at_mut(r1 * n);
        let row0 = &mut top[r0 * n..(r0 + 1) * n];
        let row1 = &mut bot[..n];

        if k > 0 {
            row0[..k].swap_with_slice(&mut row1[..k]);
        }
        if right_col < n {
            row0[right_col..n].swap_with_slice(&mut row1[right_col..n]);
        }
    }
}

pub(super) fn pack_view_row_major(view: MatrixView<'_, f64>) -> Vec<f64> {
    let (m, n) = view.shape();
    if let Some(slice) = view.as_row_major_slice() {
        return slice.to_vec();
    }

    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            out[r * n + c] = *view.get(r, c).unwrap();
        }
    }

    out
}

pub(super) fn pack_lower_row_major(view: MatrixView<'_, f64>) -> Vec<f64> {
    let n = view.nrows();
    if let Some(slice) = view.as_row_major_slice() {
        return slice.to_vec();
    }

    let mut out = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..=r {
            out[r * n + c] = *view.get(r, c).unwrap();
        }
    }

    out
}

pub(super) fn unpack_row_major_to_view(
    src: &[f64],
    m: usize,
    n: usize,
    mut dst: MatrixViewMut<'_, f64>,
) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        slice.copy_from_slice(&src[..m * n]);
        return;
    }

    for r in 0..m {
        for c in 0..n {
            *dst.get_mut(r, c).unwrap() = src[r * n + c];
        }
    }
}

pub(super) fn unpack_lower_row_major_to_view(
    src: &[f64],
    n: usize,
    mut dst: MatrixViewMut<'_, f64>,
) {
    if let Some(slice) = dst.as_row_major_slice_mut() {
        for r in 0..n {
            let row = r * n;
            slice[row..row + r + 1].copy_from_slice(&src[row..row + r + 1]);
        }
        return;
    }

    for r in 0..n {
        for c in 0..=r {
            *dst.get_mut(r, c).unwrap() = src[r * n + c];
        }
    }
}
