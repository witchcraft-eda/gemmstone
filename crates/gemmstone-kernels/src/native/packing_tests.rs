//! Primitive panel prefix and alignment tests.
#[test]
fn memstack_panel_bases_have_cache_line_alignment() {
    use gemmstone_core::{LANE_ALIGN, MemBuffer, MemStack, StackReq};
    let mut buf = MemBuffer::new(StackReq::new_aligned::<f64>(64, LANE_ALIGN));
    let stack = MemStack::new(&mut buf);
    let (panel, _) = stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
    assert_eq!(panel.as_ptr().cast::<u8>().align_offset(LANE_ALIGN), 0);
}

#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
#[test]
fn large_f32_panels_preserve_tails_and_padding_with_limited_scratch() {
    use super::{NativeScalar, ScalarProduct, sme};
    use crate::Accum;
    use gemmstone_core::{LANE_ALIGN, MatrixView, MatrixViewMut, MemBuffer, MemStack, StackReq};

    if !sme::available(false) {
        return;
    }

    // Separable, exactly representable inputs give a cheap reference for every
    // cell, including the final partial row, depth and column panels.
    let row = |i: usize| (i % 11) as f32 - 5.0;
    let col = |j: usize| (j % 13) as f32 - 6.0;
    let x = |p: usize| (p % 7 + 1) as f32;
    let y = |p: usize| (p % 5 + 1) as f32;
    for (m, k, n) in [(65, 1537, 33), (1025, 2049, 2051)] {
        let dot = (0..k).map(|p| x(p) * y(p)).sum::<f32>();
        let a: Vec<_> = (0..m * k).map(|i| row(i / k) * x(i % k)).collect();
        let mut b = vec![f32::NAN; k * (n + 7)];
        for (p, values) in b.chunks_exact_mut(n + 7).enumerate() {
            for (j, v) in values[..n].iter_mut().enumerate() {
                *v = y(p) * col(j);
            }
        }
        let left = MatrixView::from_row_major(&a, m, k).unwrap();
        let right = MatrixView::from_strided(&b, k, n, (n + 7) as isize, 1).unwrap();
        for req in [
            f32::scratch_req(m, k, n),
            StackReq::new_aligned::<u8>(128 * 1024, LANE_ALIGN),
        ] {
            let mut work = MemBuffer::new(req);
            let mut c = vec![f32::NAN; m * (n + 1)];
            for (accum, scale) in [(Accum::Replace, -0.75), (Accum::Add, -1.5)] {
                let out = MatrixViewMut::from_strided(&mut c, m, n, (n + 1) as isize, 1).unwrap();
                assert!(f32::compute(
                    left,
                    right,
                    out,
                    ScalarProduct {
                        map_a: |v| v,
                        map_b: |v| v,
                        accum,
                        alpha: -0.75,
                    },
                    MemStack::new(&mut work),
                ));
                for (i, values) in c.chunks_exact(n + 1).enumerate() {
                    for (j, &v) in values[..n].iter().enumerate() {
                        assert_eq!(v, scale * row(i) * dot * col(j), "cell ({i}, {j})");
                    }
                    assert!(values[n].is_nan());
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[test]
fn batched_row_panels_expose_only_initialized_prefixes() {
    use gemmstone_core::{LANE_ALIGN, MatrixView, MemBuffer, MemStack, StackReq};
    let data: Vec<f64> = (0..20000).map(|x| x as f64 * 0.25).collect();
    let mut buf = MemBuffer::new(StackReq::new_aligned::<[f64; 32]>(4 * 17, LANE_ALIGN));
    for source in [
        MatrixView::from_strided(&data[7..], 140, 20, 20, 1).unwrap(),
        MatrixView::from_strided(&data[7..], 140, 20, 1, 140).unwrap(),
        MatrixView::from_strided(&data[7..], 140, 20, 134, 3).unwrap(),
        MatrixView::from_strided(&data[7..], 140, 20, 0, 3).unwrap(),
    ] {
        for rows in [0usize, 1, 31, 32, 33, 63, 64, 65, 127, 128] {
            for inner in [0, 1, 4, 13] {
                let stack = MemStack::new(&mut buf);
                let (scratch, _) = stack.make_aligned_uninit::<[f64; 32]>(4 * 17, LANE_ALIGN);
                let actual = super::pack_native_rows(
                    source,
                    super::PanelWindow {
                        row: 2,
                        depth: 3,
                        rows,
                        inner,
                    },
                    scratch,
                    |x| x,
                    Some(1.0),
                );
                assert_eq!(actual.len(), rows.div_ceil(32) * inner);
                for panel in 0..rows.div_ceil(32) {
                    for k in 0..inner {
                        for lane in 0..32 {
                            assert_eq!(
                                actual[panel * inner + k][lane],
                                source[(2 + (panel * 32 + lane).min(rows - 1), 3 + k)]
                            );
                        }
                    }
                }
            }
        }
    }
}
