//! Store only logical cells; never borrow a slice across stride gaps.
use gemmstone_core::{KernelScalar, MatrixViewMut};

#[inline]
pub(crate) fn tile<S: KernelScalar, const MR: usize, const NR: usize>(
    output: &mut MatrixViewMut<'_, S>,
    row: usize,
    col: usize,
    values: &[[S; NR]; MR],
    rows: usize,
    cols: usize,
    add: bool,
) {
    assert!(rows <= MR && cols <= NR);
    assert!(row <= output.nrows() && rows <= output.nrows() - row);
    assert!(col <= output.ncols() && cols <= output.ncols() - col);
    if rows == 0 || cols == 0 {
        return;
    }
    let (rs, cs) = output.strides();
    let pointer = output.as_mut_ptr();
    for (r, values) in values[..rows].iter().enumerate() {
        // SAFETY: the exclusive/injective logical-cell contract and checked
        // tile bounds establish each write. Gaps have no borrow here.
        unsafe {
            let start = pointer.offset(((row + r) as isize) * rs + (col as isize) * cs);
            if cs == 1 {
                let destination = core::slice::from_raw_parts_mut(start, cols);
                for (out, &value) in destination.iter_mut().zip(&values[..cols]) {
                    *out = if add { *out + value } else { value };
                }
            } else {
                for (c, &value) in values[..cols].iter().enumerate() {
                    let out = start.offset((c as isize) * cs);
                    out.write(if add { out.read() + value } else { value });
                }
            }
        }
    }
}
