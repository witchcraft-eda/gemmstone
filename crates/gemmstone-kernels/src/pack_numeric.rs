//! Convert and transpose 4×4 strips before writing K-major scalar panels.
//! Supports positive, zero, and negative `(rs, cs)` strides.
use core::mem::MaybeUninit;
use gemmstone_core::MatrixView;

pub(super) fn left<'a, Q: Copy, S: Copy, const MR: usize>(
    source: MatrixView<'_, Q>,
    row: usize,
    depth: usize,
    rows: usize,
    inner: usize,
    panel: &'a mut [MaybeUninit<[S; MR]>],
    map: impl Fn(Q) -> S + Copy,
) -> &'a mut [[S; MR]] {
    assert!(rows > 0 && rows <= MR && MR > 0);
    assert!(row <= source.nrows() && rows <= source.nrows() - row);
    assert!(depth <= source.ncols() && inner <= source.ncols() - depth);
    let panel = &mut panel[..inner];
    if inner == 0 {
        return &mut [];
    }
    // SAFETY: MaybeUninit has the same layout as its element, and an array
    // contains MR contiguous elements. This slice borrows only scratch;
    // every selected element is initialized below.
    let values = unsafe {
        core::slice::from_raw_parts_mut(
            panel.as_mut_ptr().cast::<MaybeUninit<S>>(),
            inner.checked_mul(MR).expect("bounded scalar panel"),
        )
    };
    let (rs, cs) = source.strides();
    let pointer = source.as_ptr();
    if rs.unsigned_abs() <= cs.unsigned_abs() {
        for (k, values) in values.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
            let offset = (row as isize) * rs + ((depth + k) as isize) * cs;
            if rs == 1 {
                // SAFETY: rs == 1 guarantees `rows` forward-contiguous logical entries.
                let input = unsafe { core::slice::from_raw_parts(pointer.offset(offset), rows) };
                for (out, &input) in values[..rows].iter_mut().zip(input) {
                    out.write(map(input));
                }
                let last = map(input[rows - 1]);
                values[rows..].fill(MaybeUninit::new(last));
            } else {
                for (r, out) in values[..rows].iter_mut().enumerate() {
                    // SAFETY: checked logical rows/columns; Copy leaves source live.
                    out.write(map(unsafe {
                        pointer.offset(offset + (r as isize) * rs).read()
                    }));
                }
                // SAFETY: rows > 0 and final selected row is in bounds.
                let last =
                    map(unsafe { pointer.offset(offset + ((rows - 1) as isize) * rs).read() });
                values[rows..].fill(MaybeUninit::new(last));
            }
        }
    } else {
        let full_rb = (MR / 4) * 4;
        for rb in (0..full_rb).step_by(4) {
            // SAFETY: checked non-empty ranges and validated view arithmetic place
            // all four row starts inside the backing allocation.
            let (r0, r1, r2, r3) = unsafe {
                (
                    pointer
                        .offset(((row + rb.min(rows - 1)) as isize) * rs + (depth as isize) * cs),
                    pointer.offset(
                        ((row + (rb + 1).min(rows - 1)) as isize) * rs + (depth as isize) * cs,
                    ),
                    pointer.offset(
                        ((row + (rb + 2).min(rows - 1)) as isize) * rs + (depth as isize) * cs,
                    ),
                    pointer.offset(
                        ((row + (rb + 3).min(rows - 1)) as isize) * rs + (depth as isize) * cs,
                    ),
                )
            };
            if cs == 1 {
                // SAFETY: cs == 1 guarantees `inner` forward-contiguous columns per row.
                let (a, b, c, d) = unsafe {
                    (
                        core::slice::from_raw_parts(r0, inner),
                        core::slice::from_raw_parts(r1, inner),
                        core::slice::from_raw_parts(r2, inner),
                        core::slice::from_raw_parts(r3, inner),
                    )
                };
                for (k, (((a, b), c), d)) in a
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<4>().0)
                    .zip(c.as_chunks::<4>().0)
                    .zip(d.as_chunks::<4>().0)
                    .enumerate()
                {
                    let a = a.map(map);
                    let b = b.map(map);
                    let c = c.map(map);
                    let d = d.map(map);
                    values[k * 4 * MR + rb..k * 4 * MR + rb + 4]
                        .copy_from_slice(&[a[0], b[0], c[0], d[0]].map(MaybeUninit::new));
                    values[(k * 4 + 1) * MR + rb..(k * 4 + 1) * MR + rb + 4]
                        .copy_from_slice(&[a[1], b[1], c[1], d[1]].map(MaybeUninit::new));
                    values[(k * 4 + 2) * MR + rb..(k * 4 + 2) * MR + rb + 4]
                        .copy_from_slice(&[a[2], b[2], c[2], d[2]].map(MaybeUninit::new));
                    values[(k * 4 + 3) * MR + rb..(k * 4 + 3) * MR + rb + 4]
                        .copy_from_slice(&[a[3], b[3], c[3], d[3]].map(MaybeUninit::new));
                }
                for k in inner / 4 * 4..inner {
                    values[k * MR + rb..k * MR + rb + 4].copy_from_slice(
                        &[map(a[k]), map(b[k]), map(c[k]), map(d[k])].map(MaybeUninit::new),
                    );
                }
            } else {
                for (k, values) in values.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                    let koff = (k as isize) * cs;
                    // SAFETY: k is within checked column bounds and each row pointer
                    // selects a valid logical row.
                    let values4 = unsafe {
                        [
                            r0.offset(koff).read(),
                            r1.offset(koff).read(),
                            r2.offset(koff).read(),
                            r3.offset(koff).read(),
                        ]
                    };
                    values[rb..rb + 4].copy_from_slice(&values4.map(map).map(MaybeUninit::new));
                }
            }
        }
        for rb in full_rb..MR {
            // SAFETY: checked non-empty ranges and validated view arithmetic place
            // this row start inside the backing allocation.
            let rptr = unsafe {
                pointer.offset(((row + rb.min(rows - 1)) as isize) * rs + (depth as isize) * cs)
            };
            if cs == 1 {
                // SAFETY: cs == 1 guarantees `inner` forward-contiguous columns in this row.
                let row_slice = unsafe { core::slice::from_raw_parts(rptr, inner) };
                for (k, &v) in row_slice.iter().enumerate() {
                    values[k * MR + rb].write(map(v));
                }
            } else {
                for (k, values) in values.as_chunks_mut::<MR>().0.iter_mut().enumerate() {
                    let koff = (k as isize) * cs;
                    // SAFETY: k is within checked column bounds and `rptr` selects a valid logical row.
                    values[rb].write(map(unsafe { rptr.offset(koff).read() }));
                }
            }
        }
    }
    // SAFETY: every depth row has all MR entries initialized, including replicated lanes.
    unsafe { core::slice::from_raw_parts_mut(panel.as_mut_ptr().cast(), inner) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn converted_transpose_panels_cover_strides_and_partial_tiles() {
        use gemmstone_core::MatrixView;
        let data: Vec<u32> = (0..20000).collect();
        for source in [
            MatrixView::from_strided(&data[7..], 40, 13, 13, 1).unwrap(),
            MatrixView::from_strided(&data[7..], 40, 13, 1, 40).unwrap(),
            MatrixView::from_strided(&data[7..], 40, 13, 94, 3).unwrap(),
            MatrixView::from_strided(&data[7..], 40, 13, 0, 3).unwrap(),
            MatrixView::from_strided(&data[7..], 40, 13, 94, 0).unwrap(),
            MatrixView::from_strided(&data[7..], 40, 13, 0, 0).unwrap(),
            MatrixView::from_strided(&data[7..], 13, 40, 128, 3)
                .unwrap()
                .transpose(),
            MatrixView::from_strided(&data[7..], 40, 13, 13, 1)
                .unwrap()
                .reverse_rows(),
            MatrixView::from_strided(&data[7..], 40, 13, 13, 1)
                .unwrap()
                .reverse_cols(),
            MatrixView::from_strided(&data[7..], 40, 13, 13, 1)
                .unwrap()
                .reverse_rows()
                .reverse_cols(),
        ] {
            for rows in [1, 3, 16, 31, 32] {
                for inner in [0, 1, 4, 9] {
                    let mut scratch = [core::mem::MaybeUninit::new([99.0f64; 32]); 11];
                    let panel = super::left(source, 2, 3, rows, inner, &mut scratch, |x| {
                        x as f64 * 0.25 + 1.0
                    });
                    for k in 0..inner {
                        for r in 0..32 {
                            assert_eq!(
                                panel[k][r],
                                source[(2 + r.min(rows - 1), 3 + k)] as f64 * 0.25 + 1.0
                            );
                        }
                    }
                    let expected = panel.to_vec();
                    for unused in &scratch[inner..] {
                        // SAFETY: the test initialized unused capacity to 99.
                        assert!(
                            unsafe { unused.assume_init_ref() }
                                .iter()
                                .all(|&x| x == 99.0)
                        );
                    }
                    let mut uninitialized = [core::mem::MaybeUninit::uninit(); 11];
                    let actual = super::left(source, 2, 3, rows, inner, &mut uninitialized, |x| {
                        x as f64 * 0.25 + 1.0
                    });
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}
