//! Formatted-addition ECO rounding (`blr_add_lowrank`) for [`BlrMatrix`], folding a global
//! low-rank update `U * V^T` into every tile while preserving the global singular-value error
//! tolerance `tau = eps * S_ref` and updating derived `FP16`/`FP32` tile classifications
//! (arXiv:2612.29878).
#![forbid(unsafe_code)]

use super::{BlrDenseTile, BlrLowRankTile, BlrMatrix, BlrTile};
use crate::util::{check_matrix_finite, gemm_alloc, gemm_into, thin_qr_q_and_r, validate_tol};
#[cfg(not(feature = "std"))]
use gemmstone_core::Arithmetic as _;
use gemmstone_core::{Accum, ConjTrans, MatrixView, SolveError};
use gemmstone_dense::{SingularValues, Svd, SvdJob};
use gemmstone_matrix::Mat;

/// Fold a global low-rank update `Delta = u * v^T` (`u` is `M × r`, `v` is `J × r`, in
/// original unpermuted coordinates) into `blr` via tile-wise formatted addition and QR/SVD
/// rounding under the global singular-value cutoff `tau = eps * S_ref`.
///
/// Updates `blr.s_ref` if any tile's leading singular value increases, reclassifies tile
/// precisions (`FP32` iff `S_k / S_ref >= 0.037`, else scaled `FP16`), and refreshes packed
/// apply buffers so subsequent zero-allocation applies immediately reflect the folded update.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `u.nrows() != blr.nrows()`,
/// `v.nrows() != blr.ncols()`, or `u.ncols() != v.ncols()`, [`SolveError::InvalidOption`] if
/// `tol_override` is negative or non-finite, [`SolveError::NonFinite`] if `u` or `v` contains
/// NaN/Inf, or propagates QR/SVD/allocation errors.
pub fn blr_add_lowrank(
    blr: &mut BlrMatrix,
    u: MatrixView<'_, f64>,
    v: MatrixView<'_, f64>,
    tol_override: Option<f64>,
) -> Result<(), SolveError> {
    let eps = match tol_override {
        Some(t) => {
            validate_tol("tol_override", t)?;
            t
        }
        None => blr.tolerance(),
    };

    if u.nrows() != blr.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (blr.nrows(), u.ncols()),
            actual: u.shape(),
        });
    }

    if v.nrows() != blr.ncols() {
        return Err(SolveError::DimensionMismatch {
            expected: (blr.ncols(), u.ncols()),
            actual: v.shape(),
        });
    }

    if u.ncols() != v.ncols() {
        return Err(SolveError::DimensionMismatch {
            expected: (v.nrows(), u.ncols()),
            actual: v.shape(),
        });
    }

    check_matrix_finite(u)?;
    check_matrix_finite(v)?;

    let r_add = u.ncols();

    if r_add == 0 || blr.nrows() == 0 || blr.ncols() == 0 {
        return Ok(());
    }

    // Permute `u` and `v` once into cluster-tree tile order (`O((M + J) * r_add)`).
    let mut u_perm = Mat::try_zeros(blr.nrows(), r_add)?;
    let mut v_perm = Mat::try_zeros(blr.ncols(), r_add)?;

    for q in 0..r_add {
        for (gr, &orig_r) in blr.row_perm.iter().enumerate() {
            u_perm[(gr, q)] = u[(orig_r, q)];
        }

        for (gc, &orig_c) in blr.col_perm.iter().enumerate() {
            v_perm[(gc, q)] = v[(orig_c, q)];
        }
    }

    let nr = blr.row_ranges.len();
    let nc = blr.col_ranges.len();
    let mut s_ref = blr.s_ref;

    for bi in 0..nr {
        let r_range = blr.row_ranges[bi].clone();
        let m = r_range.len();
        let u_sub = u_perm.slice(r_range, 0..r_add)?;

        if is_view_zero(u_sub) {
            continue;
        }

        for bj in 0..nc {
            let c_range = blr.col_ranges[bj].clone();
            let n = c_range.len();
            let v_sub = v_perm.slice(c_range, 0..r_add)?;

            if is_view_zero(v_sub) {
                continue;
            }

            let tile_idx = bi * nc + bj;
            let cur_tile = core::mem::replace(
                &mut blr.tiles[tile_idx],
                BlrTile::Zero { nrows: m, ncols: n },
            );

            let updated = match cur_tile {
                BlrTile::Dense(d) => {
                    let mut sum = Mat::try_from_view(d.as_view_f64())?;
                    gemm_into(
                        u_sub,
                        ConjTrans::NoTrans,
                        v_sub,
                        ConjTrans::Trans,
                        sum.view_mut(),
                        Accum::Add,
                        1.0,
                    )?;
                    let sv = SingularValues::new(sum.view())?;
                    let sigma_max = sv.singular_values().first().copied().unwrap_or(0.0);

                    if sigma_max > s_ref {
                        s_ref = sigma_max;
                    }

                    let tau = eps * s_ref;

                    if sigma_max == 0.0 || (tau > 0.0 && sigma_max <= tau) {
                        BlrTile::Zero { nrows: m, ncols: n }
                    } else {
                        BlrTile::Dense(BlrDenseTile::from_mat(sum, sigma_max, s_ref))
                    }
                }
                BlrTile::Zero { .. } => {
                    let (tile, sigma_max) = round_lowrank_factors(u_sub, v_sub, eps, &mut s_ref)?;
                    let _ = sigma_max;
                    tile
                }
                BlrTile::LowRank(lr) => {
                    let r0 = lr.rank();
                    let r_tot = r0 + r_add;
                    let mut u_cat = Mat::try_zeros(m, r_tot)?;
                    let mut v_cat = Mat::try_zeros(n, r_tot)?;

                    let u0 = lr.u_f64();
                    let v0 = lr.v_f64();
                    let s0 = lr.singular_values();

                    for q in 0..r0 {
                        let sq = s0[q];

                        for i in 0..m {
                            u_cat[(i, q)] = u0[(i, q)];
                        }

                        for j in 0..n {
                            v_cat[(j, q)] = v0[(j, q)] * sq;
                        }
                    }

                    for q in 0..r_add {
                        for i in 0..m {
                            u_cat[(i, r0 + q)] = u_sub[(i, q)];
                        }

                        for j in 0..n {
                            v_cat[(j, r0 + q)] = v_sub[(j, q)];
                        }
                    }

                    let (tile, _) =
                        round_lowrank_factors(u_cat.view(), v_cat.view(), eps, &mut s_ref)?;
                    tile
                }
            };

            blr.tiles[tile_idx] = updated;
        }
    }

    // Reconcile all tiles against the final `s_ref` and tolerance `tau = eps * s_ref`.
    blr.s_ref = s_ref;
    blr.tolerance = eps;
    let final_tau = eps * s_ref;

    for tile in &mut blr.tiles {
        if let BlrTile::LowRank(lr) = tile {
            let collapsed = lr.truncate_to_threshold(final_tau, s_ref);

            if collapsed {
                let m = lr.nrows();
                let n = lr.ncols();
                *tile = BlrTile::Zero { nrows: m, ncols: n };
            }
        }
    }

    blr.refresh_metadata();
    Ok(())
}

/// Formatted QR+SVD rounding of `U * V^T` (`m × r` times `r × n`) under global singular-value
/// threshold `tau = eps * s_ref`. Falls back to a `Dense` tile only if retained rank would exceed
/// dense storage.
fn round_lowrank_factors(
    u: MatrixView<'_, f64>,
    v: MatrixView<'_, f64>,
    eps: f64,
    s_ref: &mut f64,
) -> Result<(BlrTile, f64), SolveError> {
    let m = u.nrows();
    let n = v.nrows();
    let r = u.ncols();

    if m == 0 || n == 0 || r == 0 {
        return Ok((BlrTile::Zero { nrows: m, ncols: n }, 0.0));
    }

    let (qu, ru) = thin_qr_q_and_r(u)?;
    let (qv, rv) = thin_qr_q_and_r(v)?;
    let core = gemm_alloc(
        ru.view(),
        ConjTrans::NoTrans,
        rv.view(),
        ConjTrans::Trans,
        1.0,
    )?;
    let svd = Svd::new(core.view(), SvdJob::Thin)?;
    let svs = svd.singular_values();
    let sigma_max = svs.first().copied().unwrap_or(0.0);

    if sigma_max > *s_ref {
        *s_ref = sigma_max;
    }

    let tau = eps * (*s_ref);

    if sigma_max == 0.0 || (tau > 0.0 && sigma_max <= tau) {
        return Ok((BlrTile::Zero { nrows: m, ncols: n }, 0.0));
    }

    let mut kept = 0usize;

    while kept < svs.len() && svs[kept] > tau {
        kept += 1;
    }

    if kept == 0 {
        return Ok((BlrTile::Zero { nrows: m, ncols: n }, 0.0));
    }

    let uk = svd.u().slice(0..qu.ncols(), 0..kept)?;
    let vk = svd.v().slice(0..qv.ncols(), 0..kept)?;
    let u_new = gemm_alloc(qu.view(), ConjTrans::NoTrans, uk, ConjTrans::NoTrans, 1.0)?;
    let v_new = gemm_alloc(qv.view(), ConjTrans::NoTrans, vk, ConjTrans::NoTrans, 1.0)?;

    let lr_storage = m.saturating_add(n).saturating_mul(kept);
    let dense_storage = m.saturating_mul(n);

    if lr_storage >= dense_storage {
        let mut dense = Mat::try_zeros(m, n)?;

        for q in 0..kept {
            let sq = svs[q];

            for i in 0..m {
                let u_iq = u_new[(i, q)] * sq;

                for j in 0..n {
                    dense[(i, j)] = u_iq.mul_add(v_new[(j, q)], dense[(i, j)]);
                }
            }
        }

        return Ok((
            BlrTile::Dense(BlrDenseTile::from_mat(dense, sigma_max, *s_ref)),
            sigma_max,
        ));
    }

    Ok((
        BlrTile::LowRank(BlrLowRankTile::from_svd_factors(
            u_new,
            svs[..kept].to_vec(),
            v_new,
            *s_ref,
        )),
        sigma_max,
    ))
}

#[inline]
fn is_view_zero(view: MatrixView<'_, f64>) -> bool {
    let (m, n) = view.shape();

    for j in 0..n {
        for i in 0..m {
            if view[(i, j)] != 0.0 {
                return false;
            }
        }
    }

    true
}
