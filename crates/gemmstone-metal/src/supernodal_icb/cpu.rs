//! Zero-allocation CPU `FP64` replay and supernodal triangular solve kernels for
//! [`super::MetalStaticSupernodalExecutor`].
#![forbid(unsafe_code)]

use gemmstone_core::SolveError;
use gemmstone_sparse::{StaticSupernodalSchedule, SupernodalTaskKind};

/// Zero-allocation CPU `FP64` replay of [`StaticSupernodalSchedule`] used when Metal is disabled.
pub(super) fn factor_schedule_cpu_f64(
    schedule: &StaticSupernodalSchedule,
    values: &[f64],
    panels: &mut [f64],
) -> Result<(), SolveError> {
    for &v in values {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    panels.fill(0.0);

    for e in schedule.scatter_entries() {
        let mut v = values[e.src_offset];

        if e.mirror_offset != usize::MAX {
            v = 0.5 * (v + values[e.mirror_offset]);
        }

        panels[e.flat_panel_offset] = v;
    }

    let supernodes = schedule.supernodes();
    let perm = schedule.perm();
    let rel_map = schedule.rel_map();

    for task in schedule.tasks() {
        match task.kind {
            SupernodalTaskKind::Potrf {
                cblk,
                width,
                ld,
                panel_offset,
            } => {
                let c0 = supernodes[cblk].col_start;

                for j in 0..width {
                    let d = panels[panel_offset + j * ld + j];

                    if !d.is_finite() || d <= 0.0 {
                        return Err(SolveError::not_positive_definite(perm[c0 + j]));
                    }

                    let r = d.sqrt();
                    panels[panel_offset + j * ld + j] = r;

                    for row in (j + 1)..width {
                        panels[panel_offset + j * ld + row] /= r;
                    }

                    for col in (j + 1)..width {
                        let l_cj = panels[panel_offset + j * ld + col];

                        for row in col..width {
                            let l_rj = panels[panel_offset + j * ld + row];
                            panels[panel_offset + col * ld + row] -= l_rj * l_cj;
                        }
                    }
                }
            }
            SupernodalTaskKind::Trsm {
                row_start,
                row_len,
                width,
                ld,
                panel_offset,
                ..
            } => {
                for local_r in 0..row_len {
                    let row = width + row_start + local_r;

                    for j in 0..width {
                        let mut acc = panels[panel_offset + j * ld + row];

                        for k in 0..j {
                            acc -= panels[panel_offset + k * ld + row]
                                * panels[panel_offset + k * ld + j];
                        }

                        panels[panel_offset + j * ld + row] =
                            acc / panels[panel_offset + j * ld + j];
                    }
                }
            }
            SupernodalTaskKind::SyrkGemmUpdate {
                src_p_start,
                src_p_end,
                src_m,
                src_w,
                src_panel_offset,
                dst_m,
                dst_panel_offset,
                rel_map_offset,
                ..
            } => {
                let r_top = src_p_end - src_p_start;
                let r_tot = src_m - src_p_start;

                for j in 0..r_top {
                    let dst_col = rel_map[rel_map_offset + j] as usize;
                    let src_r_j = src_p_start + j;

                    for i in j..r_tot {
                        let dst_row = rel_map[rel_map_offset + i] as usize;
                        let src_r_i = src_p_start + i;
                        let mut acc = 0.0_f64;

                        for q in 0..src_w {
                            let col_off = src_panel_offset + q * src_m;
                            acc += panels[col_off + src_r_i] * panels[col_off + src_r_j];
                        }

                        panels[dst_panel_offset + dst_col * dst_m + dst_row] -= acc;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Zero-allocation forward (`L y = P b`) and backward (`L^T z = y`) solve over factored supernodal
/// panels produced by [`super::MetalStaticSupernodalExecutor::factor_into_f64`].
pub(super) fn solve_vec_with_panels_f64_impl(
    schedule: &StaticSupernodalSchedule,
    panels: &[f64],
    rhs: &mut [f64],
    work: &mut [f64],
) -> Result<(), SolveError> {
    let n = schedule.dim();

    if panels.len() != schedule.total_panel_elems() {
        return Err(SolveError::DimensionMismatch {
            expected: (schedule.total_panel_elems(), 1),
            actual: (panels.len(), 1),
        });
    }

    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }

    if work.len() < n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (work.len(), 1),
        });
    }

    if n == 0 {
        return Ok(());
    }

    for &v in rhs.iter() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let perm = schedule.perm();
    let rows = schedule.rows();
    let work_n = &mut work[..n];

    for (k, &orig) in perm.iter().enumerate() {
        work_n[k] = rhs[orig];
    }

    for sn in schedule.supernodes() {
        let c0 = sn.col_start;
        let w = sn.width;
        let m = sn.num_rows;
        let h = m - w;
        let base = sn.val_offset;
        let sn_rows = &rows[sn.row_start..sn.row_start + m];

        for j in 0..w {
            let mut acc = work_n[c0 + j];

            for k in 0..j {
                acc -= panels[base + k * m + j] * work_n[c0 + k];
            }

            work_n[c0 + j] = acc / panels[base + j * m + j];
        }

        if h > 0 {
            for j in 0..w {
                let xj = work_n[c0 + j];

                if xj != 0.0 {
                    let col_off = base + j * m;

                    for i in 0..h {
                        work_n[sn_rows[w + i]] -= panels[col_off + w + i] * xj;
                    }
                }
            }
        }
    }

    for sn in schedule.supernodes().iter().rev() {
        let c0 = sn.col_start;
        let w = sn.width;
        let m = sn.num_rows;
        let h = m - w;
        let base = sn.val_offset;
        let sn_rows = &rows[sn.row_start..sn.row_start + m];

        if h > 0 {
            for j in 0..w {
                let col_off = base + j * m;
                let mut sum = 0.0_f64;

                for i in 0..h {
                    sum += panels[col_off + w + i] * work_n[sn_rows[w + i]];
                }

                work_n[c0 + j] -= sum;
            }
        }

        for j in (0..w).rev() {
            let mut acc = work_n[c0 + j];

            for r in (j + 1)..w {
                acc -= panels[base + j * m + r] * work_n[c0 + r];
            }

            work_n[c0 + j] = acc / panels[base + j * m + j];
        }
    }

    for (k, &orig) in perm.iter().enumerate() {
        rhs[orig] = work_n[k];
    }

    Ok(())
}
