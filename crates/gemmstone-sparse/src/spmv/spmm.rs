//! Sparse matrix-dense matrix multiplication (`SpMM`) kernels and parallel entry points.

use super::*;

#[derive(Clone, Copy)]
struct SpmmChunkCfg<'a, T: KernelScalar> {
    min_chunk_rows: usize,
    conj: bool,
    alpha: T,
    unit_alpha: bool,
    zero_first: bool,
    cancelled: &'a AtomicBool,
}

/// 8/4-column register-blocked CSR SpMM over contiguous column-major `X` and `Y`
/// (`x.row_stride() == 1` and `y.row_stride() == 1`). Reads each sparse row `(cols, vals)` once
/// per 8 RHS columns, cutting matrix memory traffic by 8× and exposing independent FMA chains.
///
/// Parallelizes by row-partitioning `Y` across `exec` lanes first (scaling to all lanes even for
/// narrow `nrhs`) and falling back to column-partitioning when rows are too small.
fn spmm_csr_col_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_start: usize,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        min_chunk_rows,
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
    } = cfg;
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y.nrows();
    let nrhs = x.ncols();

    if exec.lanes() > 1 && rows > min_chunk_rows {
        let mid = rows / 2;
        let (y_lo, y_hi) = y.split_at_rows(mid).expect("valid row split");
        exec.join(
            stack,
            |e, s| {
                spmm_csr_col_major_chunk(effective, x, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_col_major_chunk(effective, x, y_hi, row_start + mid, cfg, e, s);
            },
        );
        return;
    }

    if exec.lanes() > 1 && nrhs >= 2 {
        let mid = if nrhs >= 16 {
            ((nrhs / 2) / 8 * 8).max(8)
        } else if nrhs >= 8 {
            ((nrhs / 2) / 4 * 4).max(4)
        } else {
            nrhs / 2
        };
        let (x_lo, x_hi) = x.split_at_columns(mid).expect("valid col split");
        let (y_lo, y_hi) = y.split_at_columns(mid).expect("valid col split");
        exec.join(
            stack,
            |e, s| {
                spmm_csr_col_major_chunk(effective, x_lo, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_col_major_chunk(effective, x_hi, y_hi, row_start, cfg, e, s);
            },
        );
        return;
    }

    let mut col0 = 0usize;

    while col0 + 8 <= nrhs {
        let x0 = x.column(col0).expect("col0").as_slice().expect("rs == 1");
        let x1 = x
            .column(col0 + 1)
            .expect("col1")
            .as_slice()
            .expect("rs == 1");
        let x2 = x
            .column(col0 + 2)
            .expect("col2")
            .as_slice()
            .expect("rs == 1");
        let x3 = x
            .column(col0 + 3)
            .expect("col3")
            .as_slice()
            .expect("rs == 1");
        let x4 = x
            .column(col0 + 4)
            .expect("col4")
            .as_slice()
            .expect("rs == 1");
        let x5 = x
            .column(col0 + 5)
            .expect("col5")
            .as_slice()
            .expect("rs == 1");
        let x6 = x
            .column(col0 + 6)
            .expect("col6")
            .as_slice()
            .expect("rs == 1");
        let x7 = x
            .column(col0 + 7)
            .expect("col7")
            .as_slice()
            .expect("rs == 1");

        let (_, y_panel) = y.reborrow().split_at_columns(col0).expect("col split");
        let (mut yc0, r1) = y_panel.split_at_columns(1).expect("c0");
        let (mut yc1, r2) = r1.split_at_columns(1).expect("c1");
        let (mut yc2, r3) = r2.split_at_columns(1).expect("c2");
        let (mut yc3, r4) = r3.split_at_columns(1).expect("c3");
        let (mut yc4, r5) = r4.split_at_columns(1).expect("c4");
        let (mut yc5, r6) = r5.split_at_columns(1).expect("c5");
        let (mut yc6, r7) = r6.split_at_columns(1).expect("c6");
        let (mut yc7, _) = r7.split_at_columns(1).expect("c7");
        let mut y0v = yc0.column_mut(0).expect("y0");
        let mut y1v = yc1.column_mut(0).expect("y1");
        let mut y2v = yc2.column_mut(0).expect("y2");
        let mut y3v = yc3.column_mut(0).expect("y3");
        let mut y4v = yc4.column_mut(0).expect("y4");
        let mut y5v = yc5.column_mut(0).expect("y5");
        let mut y6v = yc6.column_mut(0).expect("y6");
        let mut y7v = yc7.column_mut(0).expect("y7");
        let y0 = y0v.as_mut_slice().expect("rs == 1");
        let y1 = y1v.as_mut_slice().expect("rs == 1");
        let y2 = y2v.as_mut_slice().expect("rs == 1");
        let y3 = y3v.as_mut_slice().expect("rs == 1");
        let y4 = y4v.as_mut_slice().expect("rs == 1");
        let y5 = y5v.as_mut_slice().expect("rs == 1");
        let y6 = y6v.as_mut_slice().expect("rs == 1");
        let y7 = y7v.as_mut_slice().expect("rs == 1");

        for off in 0..rows {
            if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(row_start + off);
            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;
            let mut s4 = T::ZERO;
            let mut s5 = T::ZERO;
            let mut s6 = T::ZERO;
            let mut s7 = T::ZERO;

            for (&c, &v_raw) in cols.iter().zip(vals) {
                let v = apply_conj(v_raw, conj);
                let idx = c.to_usize();
                s0 = Arithmetic::mul_add(v, x0[idx], s0);
                s1 = Arithmetic::mul_add(v, x1[idx], s1);
                s2 = Arithmetic::mul_add(v, x2[idx], s2);
                s3 = Arithmetic::mul_add(v, x3[idx], s3);
                s4 = Arithmetic::mul_add(v, x4[idx], s4);
                s5 = Arithmetic::mul_add(v, x5[idx], s5);
                s6 = Arithmetic::mul_add(v, x6[idx], s6);
                s7 = Arithmetic::mul_add(v, x7[idx], s7);
            }

            if zero_first {
                if unit_alpha {
                    y0[off] = s0;
                    y1[off] = s1;
                    y2[off] = s2;
                    y3[off] = s3;
                    y4[off] = s4;
                    y5[off] = s5;
                    y6[off] = s6;
                    y7[off] = s7;
                } else {
                    y0[off] = KernelScalar::mul_fast(alpha, s0);
                    y1[off] = KernelScalar::mul_fast(alpha, s1);
                    y2[off] = KernelScalar::mul_fast(alpha, s2);
                    y3[off] = KernelScalar::mul_fast(alpha, s3);
                    y4[off] = KernelScalar::mul_fast(alpha, s4);
                    y5[off] = KernelScalar::mul_fast(alpha, s5);
                    y6[off] = KernelScalar::mul_fast(alpha, s6);
                    y7[off] = KernelScalar::mul_fast(alpha, s7);
                }
            } else if unit_alpha {
                y0[off] += s0;
                y1[off] += s1;
                y2[off] += s2;
                y3[off] += s3;
                y4[off] += s4;
                y5[off] += s5;
                y6[off] += s6;
                y7[off] += s7;
            } else {
                y0[off] += KernelScalar::mul_fast(alpha, s0);
                y1[off] += KernelScalar::mul_fast(alpha, s1);
                y2[off] += KernelScalar::mul_fast(alpha, s2);
                y3[off] += KernelScalar::mul_fast(alpha, s3);
                y4[off] += KernelScalar::mul_fast(alpha, s4);
                y5[off] += KernelScalar::mul_fast(alpha, s5);
                y6[off] += KernelScalar::mul_fast(alpha, s6);
                y7[off] += KernelScalar::mul_fast(alpha, s7);
            }
        }

        col0 += 8;
    }

    while col0 + 4 <= nrhs {
        let x0 = x.column(col0).expect("col0").as_slice().expect("rs == 1");
        let x1 = x
            .column(col0 + 1)
            .expect("col1")
            .as_slice()
            .expect("rs == 1");
        let x2 = x
            .column(col0 + 2)
            .expect("col2")
            .as_slice()
            .expect("rs == 1");
        let x3 = x
            .column(col0 + 3)
            .expect("col3")
            .as_slice()
            .expect("rs == 1");

        let (_, y_panel) = y.reborrow().split_at_columns(col0).expect("col split");
        let (mut yc0, rest1) = y_panel.split_at_columns(1).expect("c0");
        let (mut yc1, rest2) = rest1.split_at_columns(1).expect("c1");
        let (mut yc2, rest3) = rest2.split_at_columns(1).expect("c2");
        let (mut yc3, _) = rest3.split_at_columns(1).expect("c3");
        let mut y0v = yc0.column_mut(0).expect("y0");
        let mut y1v = yc1.column_mut(0).expect("y1");
        let mut y2v = yc2.column_mut(0).expect("y2");
        let mut y3v = yc3.column_mut(0).expect("y3");
        let y0 = y0v.as_mut_slice().expect("rs == 1");
        let y1 = y1v.as_mut_slice().expect("rs == 1");
        let y2 = y2v.as_mut_slice().expect("rs == 1");
        let y3 = y3v.as_mut_slice().expect("rs == 1");

        for off in 0..rows {
            if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(row_start + off);
            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;

            for (&c, &v_raw) in cols.iter().zip(vals) {
                let v = apply_conj(v_raw, conj);
                let idx = c.to_usize();
                s0 = Arithmetic::mul_add(v, x0[idx], s0);
                s1 = Arithmetic::mul_add(v, x1[idx], s1);
                s2 = Arithmetic::mul_add(v, x2[idx], s2);
                s3 = Arithmetic::mul_add(v, x3[idx], s3);
            }

            if zero_first {
                if unit_alpha {
                    y0[off] = s0;
                    y1[off] = s1;
                    y2[off] = s2;
                    y3[off] = s3;
                } else {
                    y0[off] = KernelScalar::mul_fast(alpha, s0);
                    y1[off] = KernelScalar::mul_fast(alpha, s1);
                    y2[off] = KernelScalar::mul_fast(alpha, s2);
                    y3[off] = KernelScalar::mul_fast(alpha, s3);
                }
            } else if unit_alpha {
                y0[off] += s0;
                y1[off] += s1;
                y2[off] += s2;
                y3[off] += s3;
            } else {
                y0[off] += KernelScalar::mul_fast(alpha, s0);
                y1[off] += KernelScalar::mul_fast(alpha, s1);
                y2[off] += KernelScalar::mul_fast(alpha, s2);
                y3[off] += KernelScalar::mul_fast(alpha, s3);
            }
        }

        col0 += 4;
    }

    for j in col0..nrhs {
        let xj = x.column(j).expect("col").as_slice().expect("rs == 1");
        let mut yjv = y.column_mut(j).expect("col");
        let yj = yjv.as_mut_slice().expect("rs == 1");

        for (off, dst) in yj.iter_mut().enumerate() {
            if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (cols, vals) = effective.lane(row_start + off);
            let mut sum = T::ZERO;

            for (&c, &v_raw) in cols.iter().zip(vals) {
                sum = Arithmetic::mul_add(apply_conj(v_raw, conj), xj[c.to_usize()], sum);
            }

            let val = if unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };
            if zero_first {
                *dst = val;
            } else {
                *dst += val;
            }
        }
    }
}

/// 8/4-column register-blocked CSC SpMM over contiguous column-major `X` and `Y`.
/// Parallelizes across disjoint RHS column panels via `exec.join` whenever `nrhs >= 2`.
fn spmm_csc_col_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
        ..
    } = cfg;
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let nrhs = x.ncols();

    if exec.lanes() > 1 && nrhs >= 2 {
        let mid = if nrhs >= 16 {
            ((nrhs / 2) / 8 * 8).max(8)
        } else if nrhs >= 8 {
            ((nrhs / 2) / 4 * 4).max(4)
        } else {
            nrhs / 2
        };
        let (x_lo, x_hi) = x.split_at_columns(mid).expect("valid col split");
        let (y_lo, y_hi) = y.split_at_columns(mid).expect("valid col split");
        exec.join(
            stack,
            |e, s| {
                spmm_csc_col_major_chunk(effective, x_lo, y_lo, cfg, e, s);
            },
            |e, s| {
                spmm_csc_col_major_chunk(effective, x_hi, y_hi, cfg, e, s);
            },
        );
        return;
    }

    if zero_first {
        y.fill(T::ZERO);
    }

    let op_cols = effective.ncols();
    let mut col0 = 0usize;

    while col0 + 8 <= nrhs {
        let x0 = x.column(col0).expect("col0").as_slice().expect("rs == 1");
        let x1 = x
            .column(col0 + 1)
            .expect("col1")
            .as_slice()
            .expect("rs == 1");
        let x2 = x
            .column(col0 + 2)
            .expect("col2")
            .as_slice()
            .expect("rs == 1");
        let x3 = x
            .column(col0 + 3)
            .expect("col3")
            .as_slice()
            .expect("rs == 1");
        let x4 = x
            .column(col0 + 4)
            .expect("col4")
            .as_slice()
            .expect("rs == 1");
        let x5 = x
            .column(col0 + 5)
            .expect("col5")
            .as_slice()
            .expect("rs == 1");
        let x6 = x
            .column(col0 + 6)
            .expect("col6")
            .as_slice()
            .expect("rs == 1");
        let x7 = x
            .column(col0 + 7)
            .expect("col7")
            .as_slice()
            .expect("rs == 1");

        let (_, y_panel) = y.reborrow().split_at_columns(col0).expect("col split");
        let (mut yc0, r1) = y_panel.split_at_columns(1).expect("c0");
        let (mut yc1, r2) = r1.split_at_columns(1).expect("c1");
        let (mut yc2, r3) = r2.split_at_columns(1).expect("c2");
        let (mut yc3, r4) = r3.split_at_columns(1).expect("c3");
        let (mut yc4, r5) = r4.split_at_columns(1).expect("c4");
        let (mut yc5, r6) = r5.split_at_columns(1).expect("c5");
        let (mut yc6, r7) = r6.split_at_columns(1).expect("c6");
        let (mut yc7, _) = r7.split_at_columns(1).expect("c7");
        let mut y0v = yc0.column_mut(0).expect("y0");
        let mut y1v = yc1.column_mut(0).expect("y1");
        let mut y2v = yc2.column_mut(0).expect("y2");
        let mut y3v = yc3.column_mut(0).expect("y3");
        let mut y4v = yc4.column_mut(0).expect("y4");
        let mut y5v = yc5.column_mut(0).expect("y5");
        let mut y6v = yc6.column_mut(0).expect("y6");
        let mut y7v = yc7.column_mut(0).expect("y7");
        let y0 = y0v.as_mut_slice().expect("rs == 1");
        let y1 = y1v.as_mut_slice().expect("rs == 1");
        let y2 = y2v.as_mut_slice().expect("rs == 1");
        let y3 = y3v.as_mut_slice().expect("rs == 1");
        let y4 = y4v.as_mut_slice().expect("rs == 1");
        let y5 = y5v.as_mut_slice().expect("rs == 1");
        let y6 = y6v.as_mut_slice().expect("rs == 1");
        let y7 = y7v.as_mut_slice().expect("rs == 1");

        for c in 0..op_cols {
            if c % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (s0, s1, s2, s3, s4, s5, s6, s7) = if unit_alpha {
                (x0[c], x1[c], x2[c], x3[c], x4[c], x5[c], x6[c], x7[c])
            } else {
                (
                    KernelScalar::mul_fast(alpha, x0[c]),
                    KernelScalar::mul_fast(alpha, x1[c]),
                    KernelScalar::mul_fast(alpha, x2[c]),
                    KernelScalar::mul_fast(alpha, x3[c]),
                    KernelScalar::mul_fast(alpha, x4[c]),
                    KernelScalar::mul_fast(alpha, x5[c]),
                    KernelScalar::mul_fast(alpha, x6[c]),
                    KernelScalar::mul_fast(alpha, x7[c]),
                )
            };
            let (rows, vals) = effective.lane(c);

            for (&r, &v_raw) in rows.iter().zip(vals) {
                let v = apply_conj(v_raw, conj);
                let row = r.to_usize();
                y0[row] = Arithmetic::mul_add(v, s0, y0[row]);
                y1[row] = Arithmetic::mul_add(v, s1, y1[row]);
                y2[row] = Arithmetic::mul_add(v, s2, y2[row]);
                y3[row] = Arithmetic::mul_add(v, s3, y3[row]);
                y4[row] = Arithmetic::mul_add(v, s4, y4[row]);
                y5[row] = Arithmetic::mul_add(v, s5, y5[row]);
                y6[row] = Arithmetic::mul_add(v, s6, y6[row]);
                y7[row] = Arithmetic::mul_add(v, s7, y7[row]);
            }
        }

        col0 += 8;
    }

    while col0 + 4 <= nrhs {
        let x0 = x.column(col0).expect("col0").as_slice().expect("rs == 1");
        let x1 = x
            .column(col0 + 1)
            .expect("col1")
            .as_slice()
            .expect("rs == 1");
        let x2 = x
            .column(col0 + 2)
            .expect("col2")
            .as_slice()
            .expect("rs == 1");
        let x3 = x
            .column(col0 + 3)
            .expect("col3")
            .as_slice()
            .expect("rs == 1");

        let (_, y_panel) = y.reborrow().split_at_columns(col0).expect("col split");
        let (mut yc0, rest1) = y_panel.split_at_columns(1).expect("c0");
        let (mut yc1, rest2) = rest1.split_at_columns(1).expect("c1");
        let (mut yc2, rest3) = rest2.split_at_columns(1).expect("c2");
        let (mut yc3, _) = rest3.split_at_columns(1).expect("c3");
        let mut y0v = yc0.column_mut(0).expect("y0");
        let mut y1v = yc1.column_mut(0).expect("y1");
        let mut y2v = yc2.column_mut(0).expect("y2");
        let mut y3v = yc3.column_mut(0).expect("y3");
        let y0 = y0v.as_mut_slice().expect("rs == 1");
        let y1 = y1v.as_mut_slice().expect("rs == 1");
        let y2 = y2v.as_mut_slice().expect("rs == 1");
        let y3 = y3v.as_mut_slice().expect("rs == 1");

        for c in 0..op_cols {
            if c % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let (s0, s1, s2, s3) = if unit_alpha {
                (x0[c], x1[c], x2[c], x3[c])
            } else {
                (
                    KernelScalar::mul_fast(alpha, x0[c]),
                    KernelScalar::mul_fast(alpha, x1[c]),
                    KernelScalar::mul_fast(alpha, x2[c]),
                    KernelScalar::mul_fast(alpha, x3[c]),
                )
            };
            let (rows, vals) = effective.lane(c);

            for (&r, &v_raw) in rows.iter().zip(vals) {
                let v = apply_conj(v_raw, conj);
                let row = r.to_usize();
                y0[row] = Arithmetic::mul_add(v, s0, y0[row]);
                y1[row] = Arithmetic::mul_add(v, s1, y1[row]);
                y2[row] = Arithmetic::mul_add(v, s2, y2[row]);
                y3[row] = Arithmetic::mul_add(v, s3, y3[row]);
            }
        }

        col0 += 4;
    }

    for j in col0..nrhs {
        let xj = x.column(j).expect("col").as_slice().expect("rs == 1");
        let mut yjv = y.column_mut(j).expect("col");
        let yj = yjv.as_mut_slice().expect("rs == 1");

        for (c, &xc) in xj.iter().enumerate() {
            if c % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            let sc = if unit_alpha {
                xc
            } else {
                KernelScalar::mul_fast(alpha, xc)
            };
            let (rows, vals) = effective.lane(c);

            for (&r, &v_raw) in rows.iter().zip(vals) {
                let row = r.to_usize();
                yj[row] = Arithmetic::mul_add(apply_conj(v_raw, conj), sc, yj[row]);
            }
        }
    }
}

/// Parallel row-chunked CSR SpMM over contiguous row-major `X` and `Y` (`cs == 1`),
/// dispatching each row's contiguous update through SIMD `axpy_contiguous` (`AVX-512F`/`NEON`)
/// with worker-local first-touch zeroing for optimal L1/L2 CCD locality.
fn spmm_csr_row_major_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_start: usize,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        min_chunk_rows,
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
    } = cfg;
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y.nrows();

    if exec.lanes() > 1 && rows > min_chunk_rows {
        let mid = rows / 2;
        let (y_lo, y_hi) = y.split_at_rows(mid).expect("valid row split");
        exec.join(
            stack,
            |e, s| {
                spmm_csr_row_major_chunk(effective, x, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_row_major_chunk(effective, x, y_hi, row_start + mid, cfg, e, s);
            },
        );
        return;
    }

    for off in 0..rows {
        if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let (cols, vals) = effective.lane(row_start + off);
        let mut y_row_view = y.row_mut(off).expect("valid row");
        let y_row = y_row_view.as_mut_slice().expect("cs == 1");
        if zero_first {
            y_row.fill(T::ZERO);
        }

        for (&c, &v) in cols.iter().zip(vals) {
            let av = if unit_alpha {
                apply_conj(v, conj)
            } else {
                KernelScalar::mul_fast(alpha, apply_conj(v, conj))
            };
            let x_row = x
                .row(c.to_usize())
                .expect("valid x row")
                .as_slice()
                .expect("cs == 1");
            let _ = axpy_contiguous(av, x_row, y_row);
        }
    }
}

/// Parallel column-block-partitioned CSC SpMM for row-major or general strided `X` and `Y`.
fn spmm_csc_general_col_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    unit_row_slices: bool,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        conj,
        alpha,
        unit_alpha,
        zero_first,
        cancelled,
        ..
    } = cfg;
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let nrhs = x.ncols();

    if exec.lanes() > 1 && nrhs >= 2 {
        let mid = nrhs / 2;
        let (x_lo, x_hi) = x.split_at_columns(mid).expect("valid col split");
        let (y_lo, y_hi) = y.split_at_columns(mid).expect("valid col split");
        exec.join(
            stack,
            |e, s| {
                spmm_csc_general_col_chunk(effective, x_lo, y_lo, unit_row_slices, cfg, e, s);
            },
            |e, s| {
                spmm_csc_general_col_chunk(effective, x_hi, y_hi, unit_row_slices, cfg, e, s);
            },
        );
        return;
    }

    if zero_first {
        y.fill(T::ZERO);
    }

    let op_cols = effective.ncols();

    for c in 0..op_cols {
        if c % 128 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let (rows, vals) = effective.lane(c);

        if unit_row_slices {
            let x_row = x.row(c).expect("valid x row").as_slice().expect("cs == 1");

            for (&r, &v) in rows.iter().zip(vals) {
                let av = if unit_alpha {
                    apply_conj(v, conj)
                } else {
                    KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                };
                let mut y_row_view = y.row_mut(r.to_usize()).expect("valid y row");
                let y_row = y_row_view.as_mut_slice().expect("cs == 1");
                let _ = axpy_contiguous(av, x_row, y_row);
            }
        } else {
            for (&r, &v) in rows.iter().zip(vals) {
                let av = if unit_alpha {
                    apply_conj(v, conj)
                } else {
                    KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                };
                let row = r.to_usize();

                for j in 0..nrhs {
                    y[(row, j)] = Arithmetic::mul_add(av, x[(c, j)], y[(row, j)]);
                }
            }
        }
    }
}

/// Parallel row-chunked CSR SpMM over general strided `X` and `Y`.
fn spmm_csr_strided_row_chunk<T: KernelScalar, I: SparseIndex>(
    effective: CompressedView<'_, T, I>,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    row_start: usize,
    cfg: SpmmChunkCfg<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    let SpmmChunkCfg {
        min_chunk_rows,
        conj,
        alpha,
        unit_alpha,
        cancelled,
        ..
    } = cfg;
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let rows = y.nrows();

    if exec.lanes() > 1 && rows > min_chunk_rows {
        let mid = rows / 2;
        let (y_lo, y_hi) = y.split_at_rows(mid).expect("valid row split");
        exec.join(
            stack,
            |e, s| {
                spmm_csr_strided_row_chunk(effective, x, y_lo, row_start, cfg, e, s);
            },
            |e, s| {
                spmm_csr_strided_row_chunk(effective, x, y_hi, row_start + mid, cfg, e, s);
            },
        );
        return;
    }

    let nrhs = x.ncols();

    for off in 0..rows {
        if off % 256 == 0 && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled()) {
            cancelled.store(true, AtomicOrdering::Relaxed);
            return;
        }

        let (cols, vals) = effective.lane(row_start + off);

        for (&c, &v) in cols.iter().zip(vals) {
            let av = if unit_alpha {
                apply_conj(v, conj)
            } else {
                KernelScalar::mul_fast(alpha, apply_conj(v, conj))
            };
            let col = c.to_usize();

            for j in 0..nrhs {
                y[(off, j)] = Arithmetic::mul_add(av, x[(col, j)], y[(off, j)]);
            }
        }
    }
}

/// Scale `y *= beta` in place, parallelizing across disjoint column or row partitions when large.
fn scale_matrix_in_place<T: KernelScalar>(
    mut y: MatrixViewMut<'_, T>,
    beta: T,
    cancelled: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    let (rows, cols) = y.shape();

    if exec.lanes() > 1 && cols >= 2 && rows.saturating_mul(cols) >= PARALLEL_SPMM_MIN_WORK {
        let mid = cols / 2;
        let (y_lo, y_hi) = y.split_at_columns(mid).expect("valid col split");
        exec.join(
            stack,
            |e, s| scale_matrix_in_place(y_lo, beta, cancelled, e, s),
            |e, s| scale_matrix_in_place(y_hi, beta, cancelled, e, s),
        );
        return;
    }

    if exec.lanes() > 1 && rows >= 256 && rows.saturating_mul(cols) >= PARALLEL_SPMM_MIN_WORK {
        let mid = rows / 2;
        let (y_lo, y_hi) = y.split_at_rows(mid).expect("valid row split");
        exec.join(
            stack,
            |e, s| scale_matrix_in_place(y_lo, beta, cancelled, e, s),
            |e, s| scale_matrix_in_place(y_hi, beta, cancelled, e, s),
        );
        return;
    }

    if let Some(slice) = y.as_col_major_slice_mut() {
        for (idx, dst) in slice.iter_mut().enumerate() {
            if idx.is_multiple_of(4096)
                && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            *dst *= beta;
        }
    } else if let Some(slice) = y.as_row_major_slice_mut() {
        for (idx, dst) in slice.iter_mut().enumerate() {
            if idx.is_multiple_of(4096)
                && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            *dst *= beta;
        }
    } else {
        for r in 0..rows {
            if r.is_multiple_of(128)
                && (cancelled.load(AtomicOrdering::Relaxed) || exec.is_cancelled())
            {
                cancelled.store(true, AtomicOrdering::Relaxed);
                return;
            }

            for c in 0..cols {
                y[(r, c)] *= beta;
            }
        }
    }
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`).
/// Each right-hand side uses the scaling and non-finite policy of [`spmv`].
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of
/// `op(A)` or `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
pub fn spmm<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    y: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
) -> Result<(), SolveError> {
    spmm_with_executor(a, trans, x, y, accum, alpha, Executor::Seq)
}

/// Compute `Y = alpha * op(A) * X + beta * Y` sequentially using [`Executor::Seq`].
///
/// When `beta == 0`, existing entries of `Y` are overwritten without reading them.
/// When `beta == 1`, accumulates directly into `Y` without a separate scaling pass.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of
/// `op(A)` or `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
pub fn spmm_scaled<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    y: MatrixViewMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<(), SolveError> {
    spmm_scaled_with_executor(a, trans, x, y, alpha, beta, Executor::Seq)
}

/// Compute `Y = alpha * op(A) * X + beta * Y` using the supplied [`Executor`] for cooperative
/// cancellation and deterministic multi-lane parallel execution across both CSR (row-partitioned)
/// and CSC (column-block-partitioned) sparse matrices.
///
/// When `beta == 0`, existing entries of `Y` are overwritten without reading them.
/// When `beta == 1`, accumulates directly into `Y` without a separate scaling pass.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`, or
/// [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of `op(A)` or
/// `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
pub fn spmm_scaled_with_executor<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    alpha: T,
    beta: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let effective = oriented(a, trans);
    let (op_rows, op_cols) = effective.shape();
    let nrhs = x.ncols();

    if x.nrows() != op_cols {
        return Err(SolveError::DimensionMismatch {
            expected: (op_cols, nrhs),
            actual: x.shape(),
        });
    }

    if y.shape() != (op_rows, nrhs) {
        return Err(SolveError::DimensionMismatch {
            expected: (op_rows, nrhs),
            actual: y.shape(),
        });
    }

    if op_rows == 0 || nrhs == 0 {
        return Ok(());
    }

    if beta == T::ZERO {
        return spmm_with_executor(a, trans, x, y, Accum::Replace, alpha, exec);
    }

    if beta == T::ONE {
        return spmm_with_executor(a, trans, x, y, Accum::Add, alpha, exec);
    }

    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && op_rows.saturating_mul(nrhs) >= PARALLEL_SPMM_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };
    let cancelled = AtomicBool::new(false);

    scale_matrix_in_place(
        y.reborrow(),
        beta,
        &cancelled,
        run_exec,
        MemStack::new(&mut []),
    );

    if cancelled.load(AtomicOrdering::Relaxed) {
        return Err(SolveError::Cancelled);
    }

    if alpha == T::ZERO {
        return Ok(());
    }

    spmm_with_executor(a, trans, x, y, Accum::Add, alpha, exec)
}

/// Compute `Y = alpha * op(A) * X` (`Accum::Replace`) or `Y += alpha * op(A) * X` (`Accum::Add`)
/// using the supplied [`Executor`].
///
/// Parallelizes deterministically across `exec` lanes with zero data races for both CSR
/// (row-partitioned) and CSC (column-block-partitioned when `nrhs >= 2`).
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`, or
/// [`SolveError::DimensionMismatch`] if `x.nrows()` does not match the column count of `op(A)` or
/// `y.shape()` does not match `(op(A).nrows(), x.ncols())`.
pub fn spmm_with_executor<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    trans: ConjTrans,
    x: MatrixView<'_, T>,
    mut y: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let effective = oriented(a, trans);
    let (op_rows, op_cols) = effective.shape();
    let nrhs = x.ncols();

    if x.nrows() != op_cols {
        return Err(SolveError::DimensionMismatch {
            expected: (op_cols, nrhs),
            actual: x.shape(),
        });
    }

    if y.shape() != (op_rows, nrhs) {
        return Err(SolveError::DimensionMismatch {
            expected: (op_rows, nrhs),
            actual: y.shape(),
        });
    }

    if op_rows == 0 || nrhs == 0 {
        return Ok(());
    }

    if nrhs == 1 {
        return spmv_with_executor(a, trans, x.column(0)?, y.column_mut(0)?, accum, alpha, exec);
    }

    if alpha == T::ZERO {
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        return Ok(());
    }

    if sparse_needs_extended(a, alpha, op_cols, x.iter().copied()) {
        for j in 0..nrhs {
            spmv_with_executor(a, trans, x.column(j)?, y.column_mut(j)?, accum, alpha, exec)?;
        }

        return Ok(());
    }

    if op_cols == 0 || a.nnz() == 0 {
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }
        return Ok(());
    }

    let conj = trans == ConjTrans::ConjTrans;
    let unit_alpha = alpha == T::ONE;
    let zero_first = accum == Accum::Replace;
    let y_layout = y.layout();
    let x_layout = x.layout();
    let unit_col_slices = y_layout.row_stride() == 1 && x_layout.row_stride() == 1;
    let unit_row_slices = y_layout.col_stride() == 1 && x_layout.col_stride() == 1;
    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && effective.nnz().saturating_mul(nrhs) >= PARALLEL_SPMM_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };

    if unit_col_slices {
        let cancelled = AtomicBool::new(false);
        let min_chunk_rows = (op_rows / (exec.lanes() * 2)).clamp(64, 2048);
        let cfg = SpmmChunkCfg {
            min_chunk_rows,
            conj,
            alpha,
            unit_alpha,
            zero_first,
            cancelled: &cancelled,
        };

        match effective.major() {
            Major::Row => {
                spmm_csr_col_major_chunk(effective, x, y, 0, cfg, run_exec, MemStack::new(&mut []));
            }
            Major::Col => {
                spmm_csc_col_major_chunk(effective, x, y, cfg, run_exec, MemStack::new(&mut []))
            }
        }

        if cancelled.load(AtomicOrdering::Relaxed) {
            return Err(SolveError::Cancelled);
        }

        return Ok(());
    }

    let col_major_y = y_layout.row_stride().unsigned_abs() < y_layout.col_stride().unsigned_abs();

    if col_major_y && !can_parallel {
        if zero_first {
            y.fill(T::ZERO);
        }
        // Non-unit-stride column-major dense output: loop over RHS columns outside.
        for j in 0..nrhs {
            spmv_with_executor(
                a,
                trans,
                x.column(j)?,
                y.column_mut(j)?,
                Accum::Add,
                alpha,
                exec,
            )?;
        }

        return Ok(());
    }

    match effective.major() {
        Major::Row => {
            if unit_row_slices && can_parallel && op_rows >= 2 {
                let min_chunk_rows = (op_rows / (exec.lanes() * 2)).clamp(64, 2048);
                let cancelled = AtomicBool::new(false);
                let cfg = SpmmChunkCfg {
                    min_chunk_rows,
                    conj,
                    alpha,
                    unit_alpha,
                    zero_first,
                    cancelled: &cancelled,
                };
                spmm_csr_row_major_chunk(effective, x, y, 0, cfg, run_exec, MemStack::new(&mut []));

                if cancelled.load(AtomicOrdering::Relaxed) {
                    return Err(SolveError::Cancelled);
                }

                return Ok(());
            }

            if zero_first {
                y.fill(T::ZERO);
            }

            if !unit_row_slices && can_parallel && op_rows >= 2 {
                let min_chunk_rows = (op_rows / (exec.lanes() * 2)).clamp(64, 2048);
                let cancelled = AtomicBool::new(false);
                let cfg = SpmmChunkCfg {
                    min_chunk_rows,
                    conj,
                    alpha,
                    unit_alpha,
                    zero_first,
                    cancelled: &cancelled,
                };
                spmm_csr_strided_row_chunk(
                    effective,
                    x,
                    y,
                    0,
                    cfg,
                    run_exec,
                    MemStack::new(&mut []),
                );

                if cancelled.load(AtomicOrdering::Relaxed) {
                    return Err(SolveError::Cancelled);
                }

                return Ok(());
            }

            for r in 0..op_rows {
                if r % 128 == 0 {
                    exec.check_cancelled()?;
                }

                let (cols, vals) = effective.lane(r);

                if unit_row_slices {
                    let mut y_row_view = y.row_mut(r)?;
                    let y_row = y_row_view.as_mut_slice().expect("cs == 1");

                    for (&c, &v) in cols.iter().zip(vals) {
                        let av = if unit_alpha {
                            apply_conj(v, conj)
                        } else {
                            KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                        };
                        let x_row = x.row(c.to_usize())?.as_slice().expect("cs == 1");
                        let _ = axpy_contiguous(av, x_row, y_row);
                    }
                } else {
                    for (&c, &v) in cols.iter().zip(vals) {
                        let av = if unit_alpha {
                            apply_conj(v, conj)
                        } else {
                            KernelScalar::mul_fast(alpha, apply_conj(v, conj))
                        };
                        let col = c.to_usize();

                        for j in 0..nrhs {
                            y[(r, j)] = Arithmetic::mul_add(av, x[(col, j)], y[(r, j)]);
                        }
                    }
                }
            }
        }
        Major::Col => {
            let cancelled = AtomicBool::new(false);
            let cfg = SpmmChunkCfg {
                min_chunk_rows: 0,
                conj,
                alpha,
                unit_alpha,
                zero_first,
                cancelled: &cancelled,
            };
            spmm_csc_general_col_chunk(
                effective,
                x,
                y,
                unit_row_slices,
                cfg,
                run_exec,
                MemStack::new(&mut []),
            );

            if cancelled.load(AtomicOrdering::Relaxed) {
                return Err(SolveError::Cancelled);
            }
        }
    }

    Ok(())
}
