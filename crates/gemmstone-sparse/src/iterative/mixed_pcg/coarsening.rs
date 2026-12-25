//! Strong-connection aggregation and Galerkin coarse operators.
use super::Fp32Csr;
use gemmstone_core::{SolveError, StructureError};

const UNASSIGNED: u32 = u32::MAX;

/// Greedy strong-connection aggregation (`~4:1` coarsening on 2D meshes, `~6-8:1` on 3D meshes).
pub(super) fn build_strong_aggregates(a: &Fp32Csr, theta: f32) -> (Vec<u32>, usize) {
    let n = a.dim();
    let mut agg_of = vec![UNASSIGNED; n];
    let sqrt_diag: Vec<f32> = a
        .inv_diag()
        .iter()
        .map(|&d| if d > 0.0 { (1.0 / d).sqrt() } else { 1.0 })
        .collect();

    let mut next_agg = 0u32;

    // Pass 1: Seed aggregates from unassigned nodes with all unassigned strong neighbors.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }
        let s = a.row_ptr()[u] as usize;
        let e = a.row_ptr()[u + 1] as usize;
        let sqrt_du = sqrt_diag[u];
        let mut has_strong_unassigned = false;
        let mut all_strong_unassigned = true;
        for k in s..e {
            let v = a.col_idx()[k] as usize;
            if v == u {
                continue;
            }
            let aij = -a.values()[k];
            if aij > theta * (sqrt_du * sqrt_diag[v]) {
                if agg_of[v] != UNASSIGNED {
                    all_strong_unassigned = false;
                } else {
                    has_strong_unassigned = true;
                }
            }
        }
        if has_strong_unassigned && all_strong_unassigned {
            let id = next_agg;
            next_agg += 1;
            agg_of[u] = id;
            for k in s..e {
                let v = a.col_idx()[k] as usize;
                if v != u && agg_of[v] == UNASSIGNED {
                    let aij = -a.values()[k];
                    if aij > theta * (sqrt_du * sqrt_diag[v]) {
                        agg_of[v] = id;
                    }
                }
            }
        }
    }

    // Pass 2: Attach remaining unassigned nodes to their strongest already-assigned neighbor,
    // or create a small pair/singleton aggregate.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }
        let s = a.row_ptr()[u] as usize;
        let e = a.row_ptr()[u + 1] as usize;
        let mut best_agg = UNASSIGNED;
        let mut best_strength = 0.0_f32;
        for k in s..e {
            let v = a.col_idx()[k] as usize;
            if v != u && agg_of[v] != UNASSIGNED {
                let w = a.values()[k].abs();
                if w > best_strength {
                    best_strength = w;
                    best_agg = agg_of[v];
                }
            }
        }
        if best_agg != UNASSIGNED {
            agg_of[u] = best_agg;
        } else {
            let id = next_agg;
            next_agg += 1;
            agg_of[u] = id;
            for &column in &a.col_idx()[s..e] {
                let v = column as usize;
                if v != u && agg_of[v] == UNASSIGNED {
                    agg_of[v] = id;
                }
            }
        }
    }

    (agg_of, next_agg as usize)
}

/// Galerkin coarse matrix `A_c = scale * Pᵀ A_f P` for piecewise-constant aggregation `P`.
///
/// Scatter into one flat buffer to avoid a separate allocation per coarse row.
pub(super) fn build_galerkin_coarse(
    a: &Fp32Csr,
    agg_of: &[u32],
    n_coarse: usize,
) -> Result<Fp32Csr, SolveError> {
    // Compensate for coarse-grid stiffening when aggregates average at least two nodes.
    let scale: f32 = if a.dim() >= n_coarse.saturating_mul(2) {
        1.0 / 1.92
    } else {
        1.0
    };

    let mut offsets = vec![0usize; n_coarse + 1];
    for (&aggregate, row) in agg_of.iter().zip(a.row_ptr().windows(2)) {
        offsets[aggregate as usize + 1] += (row[1] - row[0]) as usize;
    }
    for cr in 0..n_coarse {
        offsets[cr + 1] += offsets[cr];
    }

    let total = offsets[n_coarse];
    let mut flat: Vec<(u32, f32)> = vec![(0, 0.0); total];
    let mut cursor = offsets[..n_coarse].to_vec();
    for (r, &aggregate) in agg_of.iter().enumerate() {
        let cr = aggregate as usize;
        let mut pos = cursor[cr];
        for k in a.row_ptr()[r] as usize..a.row_ptr()[r + 1] as usize {
            flat[pos] = (agg_of[a.col_idx()[k] as usize], a.values()[k]);
            pos += 1;
        }
        cursor[cr] = pos;
    }

    let mut row_ptr = Vec::with_capacity(n_coarse + 1);
    let mut col_idx = Vec::with_capacity((total / 2).max(n_coarse));
    let mut values = Vec::with_capacity((total / 2).max(n_coarse));

    row_ptr.push(0u32);
    for cr in 0..n_coarse {
        let entries = &mut flat[offsets[cr]..offsets[cr + 1]];
        entries.sort_unstable_by_key(|&(c, _)| c);

        let mut idx = 0usize;
        while idx < entries.len() {
            let c = entries[idx].0;
            let mut sum = 0.0_f32;
            while idx < entries.len() && entries[idx].0 == c {
                sum += entries[idx].1;
                idx += 1;
            }
            let scaled = sum * scale;

            if scaled != 0.0 || c as usize == cr {
                col_idx.push(c);
                values.push(scaled);
            }
        }

        let end = u32::try_from(col_idx.len()).map_err(|_| StructureError::IndexOverflow)?;
        row_ptr.push(end);
    }
    Fp32Csr::new(n_coarse, row_ptr, col_idx, values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_strong_aggregates_avoids_diag_product_overflow_for_large_f32_entries() {
        // Diagonal 1e25_f32 makes `du * diag[v] = 1e50_f32` overflow to +inf in f32,
        // whereas `sqrt(du) * sqrt(diag[v]) = 1e25_f32` stays finite and detects strong coupling.
        let d = 1e25_f32;
        let off = -0.45 * d;
        // 4-node 1D Laplacian chain scaled by 1e25:
        // row 0: [d, off], row 1: [off, d, off], row 2: [off, d, off], row 3: [off, d]
        let csr = Fp32Csr::new(
            4,
            vec![0, 2, 5, 8, 10],
            vec![0, 1, 0, 1, 2, 1, 2, 3, 2, 3],
            vec![d, off, off, d, off, off, d, off, off, d],
        )
        .unwrap();
        let (agg_of, n_coarse) = build_strong_aggregates(&csr, 0.25);
        assert!(
            n_coarse <= 2,
            "strong connections at scale 1e25_f32 must coarsen 4 nodes to <= 2 aggregates, got {n_coarse} ({agg_of:?})"
        );
    }
}
