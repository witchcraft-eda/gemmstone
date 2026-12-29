//! One-pass panel compression builder ([`BlrBuilder`]) constructing a cluster-tree tiled
//! [`BlrMatrix`] using global singular-value threshold `tau = eps * S_ref` without ever
//! materializing the full `M × J` dense matrix (arXiv:2612.29878).
#![forbid(unsafe_code)]

use super::fp16::{extract_leaf_clusters, uniform_tile_ranges};
use super::{BlrDenseTile, BlrLowRankTile, BlrMatrix, BlrOptions, BlrTile};
use crate::hmatrix::ClusterTree;
use crate::util::check_matrix_finite;
use alloc::{vec, vec::Vec};
use core::ops::Range;
use gemmstone_core::{MatrixView, SolveError};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_matrix::Mat;

/// One-pass panel-streaming builder for [`BlrMatrix`].
///
/// Compresses one column-block panel (`M × b_j`) or one tile `(bi, bj)` at a time against the
/// global singular-value cutoff `tau = eps * S_ref`, never allocating an `M × J` dense matrix.
/// When `options.s_ref` is `None`, `S_ref` tracks `max_k S_k` across all streamed panels and
/// [`Self::finish`] applies exact in-place singular-value post-truncation and derived
/// `FP32`/`ScaledFp16` tile classification on the already-compressed tiles.
#[derive(Clone, Debug)]
pub struct BlrBuilder {
    nrows: usize,
    ncols: usize,
    row_perm: Vec<usize>,
    col_perm: Vec<usize>,
    row_ranges: Vec<Range<usize>>,
    col_ranges: Vec<Range<usize>>,
    admissible_mask: Option<Vec<bool>>,
    options: BlrOptions,
    tiles: Vec<Option<BlrTile>>,
    s_ref: f64,
    fixed_s_ref: bool,
}

impl BlrBuilder {
    /// Start a one-pass [`BlrBuilder`] from row and column [`ClusterTree`]s.
    ///
    /// Leaf clusters of `row_tree` and `col_tree` define the flat BLR tile partitioning. When
    /// `options.admissibility` is `Some(adm)`, inadmissible near-field tile pairs stay dense
    /// while admissible tile pairs are SVD-compressed against `tau = eps * S_ref`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn from_cluster_trees(
        row_tree: &ClusterTree,
        col_tree: &ClusterTree,
        options: BlrOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        let (row_ranges, row_node_ids) = extract_leaf_clusters(row_tree);
        let (col_ranges, col_node_ids) = extract_leaf_clusters(col_tree);
        let nr = row_ranges.len();
        let nc = col_ranges.len();

        let admissible_mask = options.admissibility.map(|adm| {
            let mut mask = vec![false; nr * nc];
            let r_nodes = row_tree.nodes();
            let c_nodes = col_tree.nodes();

            for (bi, &rn_id) in row_node_ids.iter().enumerate() {
                for (bj, &cn_id) in col_node_ids.iter().enumerate() {
                    mask[bi * nc + bj] = adm.is_admissible(&r_nodes[rn_id], &c_nodes[cn_id]);
                }
            }

            mask
        });

        let (s_ref, fixed_s_ref) = match options.s_ref {
            Some(sr) => (sr, true),
            None => (0.0, false),
        };

        Ok(Self {
            nrows: row_tree.len(),
            ncols: col_tree.len(),
            row_perm: row_tree.perm().to_vec(),
            col_perm: col_tree.perm().to_vec(),
            row_ranges,
            col_ranges,
            admissible_mask,
            options,
            tiles: vec![None; nr * nc],
            s_ref,
            fixed_s_ref,
        })
    }

    /// Start a one-pass [`BlrBuilder`] with uniform contiguous tiling of `nrows × ncols` using
    /// `options.tile_size` (default `220`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn from_dimensions(
        nrows: usize,
        ncols: usize,
        options: BlrOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        let row_ranges = uniform_tile_ranges(nrows, options.tile_size);
        let col_ranges = uniform_tile_ranges(ncols, options.tile_size);
        let nr = row_ranges.len();
        let nc = col_ranges.len();
        let (s_ref, fixed_s_ref) = match options.s_ref {
            Some(sr) => (sr, true),
            None => (0.0, false),
        };

        Ok(Self {
            nrows,
            ncols,
            row_perm: (0..nrows).collect(),
            col_perm: (0..ncols).collect(),
            row_ranges,
            col_ranges,
            admissible_mask: None,
            options,
            tiles: vec![None; nr * nc],
            s_ref,
            fixed_s_ref,
        })
    }

    /// Number of row tiles in this builder's grid.
    #[inline]
    pub fn num_row_tiles(&self) -> usize {
        self.row_ranges.len()
    }

    /// Number of column tiles in this builder's grid.
    #[inline]
    pub fn num_col_tiles(&self) -> usize {
        self.col_ranges.len()
    }

    /// Row index ranges in permuted cluster coordinates.
    #[inline]
    pub fn row_ranges(&self) -> &[Range<usize>] {
        &self.row_ranges
    }

    /// Column index ranges in permuted cluster coordinates.
    #[inline]
    pub fn col_ranges(&self) -> &[Range<usize>] {
        &self.col_ranges
    }

    /// Row permutation (`row_perm[permuted_row] = orig_row`).
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Column permutation (`col_perm[permuted_col] = orig_col`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Push and compress one full column-block panel `panel` (`M × b_j`, rows already in
    /// permuted cluster order matching [`Self::row_perm`], columns matching `col_ranges[col_tile]`)
    /// in a single pass without ever materializing the full `M × J` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `col_tile >= self.num_col_tiles()`,
    /// [`SolveError::DimensionMismatch`] if `panel.shape() != (M, col_ranges[col_tile].len())`,
    /// [`SolveError::NonFinite`] if `panel` contains NaN/Inf, or propagates SVD errors.
    pub fn push_col_panel(
        &mut self,
        col_tile: usize,
        panel: MatrixView<'_, f64>,
    ) -> Result<(), SolveError> {
        if col_tile >= self.col_ranges.len() {
            return Err(SolveError::OutOfRange);
        }

        let expected_cols = self.col_ranges[col_tile].len();

        if panel.shape() != (self.nrows, expected_cols) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, expected_cols),
                actual: panel.shape(),
            });
        }

        check_matrix_finite(panel)?;

        let nr = self.row_ranges.len();

        for bi in 0..nr {
            let r_range = self.row_ranges[bi].clone();
            let sub = panel.slice(r_range, 0..expected_cols)?;
            self.compress_single_tile(bi, col_tile, sub)?;
        }

        Ok(())
    }

    /// Build a [`BlrMatrix`] in one streaming pass from a lazy entry evaluator
    /// `eval(orig_row, orig_col)` — allocating **at most one column panel** (`M × tile_width`)
    /// at a time and never materializing the full `M × J` dense matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `eval` returns NaN/Inf, or propagates SVD errors.
    pub fn build_from_kernel<F>(mut self, mut eval: F) -> Result<BlrMatrix, SolveError>
    where
        F: FnMut(usize, usize) -> f64,
    {
        let nc = self.col_ranges.len();
        let max_cw = self.col_ranges.iter().map(|r| r.len()).max().unwrap_or(0);
        let mut panel_buf = Mat::try_zeros(self.nrows, max_cw)?;

        for bj in 0..nc {
            let c_range = self.col_ranges[bj].clone();
            let bw = c_range.len();

            for (lc, gc) in c_range.enumerate() {
                let orig_c = self.col_perm[gc];

                for (gr, &orig_r) in self.row_perm.iter().enumerate() {
                    let v = eval(orig_r, orig_c);

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    panel_buf[(gr, lc)] = v;
                }
            }

            let panel_view = panel_buf.slice(0..self.nrows, 0..bw)?;
            self.push_col_panel(bj, panel_view)?;
        }

        self.finish()
    }

    /// Build a [`BlrMatrix`] in one panel-streaming pass from a column-panel generator
    /// `fill_panel(orig_row_perm, orig_col_slice, panel_out)` — allowing callers with fast
    /// batched kernel or Green's-function evaluators to fill one `M × b_j` panel at a time
    /// without ever materializing `M × J`.
    ///
    /// # Errors
    ///
    /// Propagates errors from `fill_panel` or panel compression.
    pub fn build_from_panels<F>(mut self, mut fill_panel: F) -> Result<BlrMatrix, SolveError>
    where
        F: FnMut(&[usize], &[usize], &mut Mat<f64>) -> Result<(), SolveError>,
    {
        let nc = self.col_ranges.len();
        let mut orig_cols = Vec::new();

        for bj in 0..nc {
            let c_range = self.col_ranges[bj].clone();
            let bw = c_range.len();
            orig_cols.clear();
            orig_cols.extend(c_range.map(|gc| self.col_perm[gc]));

            let mut panel = Mat::try_zeros(self.nrows, bw)?;
            fill_panel(&self.row_perm, &orig_cols, &mut panel)?;
            self.push_col_panel(bj, panel.view())?;
        }

        self.finish()
    }

    /// Finalize the [`BlrMatrix`]: apply any deferred in-place singular-value truncation when
    /// `s_ref` grew during the streaming pass, classify every tile (`FP32` iff
    /// `S_k / S_ref >= 0.037`, else scaled `FP16`), and pack all zero-alloc apply buffers.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if any column panel was not pushed before
    /// calling `finish`.
    pub fn finish(self) -> Result<BlrMatrix, SolveError> {
        let final_s_ref = self.s_ref;
        let final_tau = self.options.tolerance * final_s_ref;
        let mut out_tiles = Vec::with_capacity(self.tiles.len());

        for opt_tile in self.tiles {
            let Some(tile) = opt_tile else {
                return Err(SolveError::InvalidFactorization);
            };

            let finalized = match tile {
                BlrTile::Zero { nrows, ncols } => BlrTile::Zero { nrows, ncols },
                BlrTile::Dense(mut d) => {
                    if final_tau > 0.0 && d.sigma_max() <= final_tau {
                        BlrTile::Zero {
                            nrows: d.nrows(),
                            ncols: d.ncols(),
                        }
                    } else {
                        d.repack(final_s_ref);
                        BlrTile::Dense(d)
                    }
                }
                BlrTile::LowRank(mut lr) => {
                    let collapsed = lr.truncate_to_threshold(final_tau, final_s_ref);

                    if collapsed {
                        BlrTile::Zero {
                            nrows: lr.nrows(),
                            ncols: lr.ncols(),
                        }
                    } else {
                        BlrTile::LowRank(lr)
                    }
                }
            };

            out_tiles.push(finalized);
        }

        let mut blr = BlrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row_perm: self.row_perm,
            col_perm: self.col_perm,
            row_ranges: self.row_ranges,
            col_ranges: self.col_ranges,
            tiles: out_tiles,
            s_ref: final_s_ref,
            tolerance: self.options.tolerance,
            max_rank: 0,
        };
        blr.refresh_metadata();

        Ok(blr)
    }

    fn compress_single_tile(
        &mut self,
        bi: usize,
        bj: usize,
        sub: MatrixView<'_, f64>,
    ) -> Result<(), SolveError> {
        let (m, n) = sub.shape();
        let nc = self.col_ranges.len();
        let idx = bi * nc + bj;

        if m == 0 || n == 0 {
            self.tiles[idx] = Some(BlrTile::Zero { nrows: m, ncols: n });
            return Ok(());
        }

        let allow_low_rank = match &self.admissible_mask {
            Some(mask) => mask[idx],
            None => true,
        };

        // Compute thin SVD of this small tile (`<= tile_size × tile_size`) to obtain exact
        // singular values `sigma_0 >= sigma_1 >= ...` and optimal low-rank factors.
        let svd = Svd::new(sub, SvdJob::Thin)?;
        let svs = svd.singular_values();
        let sigma_max = svs.first().copied().unwrap_or(0.0);

        if !self.fixed_s_ref && sigma_max > self.s_ref {
            self.s_ref = sigma_max;
        }

        let cur_tau = self.options.tolerance * self.s_ref;

        if sigma_max == 0.0 || (cur_tau > 0.0 && sigma_max <= cur_tau) {
            self.tiles[idx] = Some(BlrTile::Zero { nrows: m, ncols: n });
            return Ok(());
        }

        if !allow_low_rank {
            let dense = Mat::try_from_view(sub)?;
            self.tiles[idx] = Some(BlrTile::Dense(BlrDenseTile::from_mat(
                dense, sigma_max, self.s_ref,
            )));
            return Ok(());
        }

        let rank_cap = self.options.max_rank.unwrap_or(m.min(n)).min(svs.len());
        let mut kept = 0usize;

        while kept < rank_cap && svs[kept] > cur_tau {
            kept += 1;
        }

        if kept == 0 {
            self.tiles[idx] = Some(BlrTile::Zero { nrows: m, ncols: n });
            return Ok(());
        }

        // Only store as low-rank when factored storage is strictly smaller than dense storage.
        let lr_storage = m.saturating_add(n).saturating_mul(kept);
        let dense_storage = m.saturating_mul(n);

        if lr_storage >= dense_storage {
            let dense = Mat::try_from_view(sub)?;
            self.tiles[idx] = Some(BlrTile::Dense(BlrDenseTile::from_mat(
                dense, sigma_max, self.s_ref,
            )));
            return Ok(());
        }

        let u_view = svd.u().slice(0..m, 0..kept)?;
        let v_view = svd.v().slice(0..n, 0..kept)?;
        let u_mat = Mat::try_from_view(u_view)?;
        let v_mat = Mat::try_from_view(v_view)?;
        let s_vec = svs[..kept].to_vec();

        self.tiles[idx] = Some(BlrTile::LowRank(BlrLowRankTile::from_svd_factors(
            u_mat, s_vec, v_mat, self.s_ref,
        )));

        Ok(())
    }
}
