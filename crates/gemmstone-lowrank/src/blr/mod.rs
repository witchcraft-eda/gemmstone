//! Cluster-tree tiled Block Low-Rank (`BlrMatrix`) representation with one-pass panel
//! compression, ECO formatted-addition rounding, derived mixed-precision `FP16`/`FP32` tile
//! classification (`S_k / S_ref >= 0.037` -> `FP32`, else scaled `FP16`), and zero-allocation
//! batched apply with strict `FP32` accumulation (arXiv:2612.29878).
#![forbid(unsafe_code)]

mod apply;
mod builder;
mod fp16;
mod rounding;

pub use builder::BlrBuilder;
pub use fp16::{f16_bits_to_f32, f32_to_f16_bits};
pub use rounding::blr_add_lowrank;

use crate::hmatrix::Admissibility;
use crate::util::validate_tol;
use alloc::vec::Vec;
use core::ops::Range;
#[cfg(not(feature = "std"))]
use gemmstone_core::Arithmetic as _;
use gemmstone_core::{MatrixView, SolveError};
use gemmstone_matrix::Mat;

/// Default flat tile dimension for cluster-tree tiled [`BlrMatrix`] (`~220`).
pub const DEFAULT_BLR_TILE_SIZE: usize = 220;

/// Derived mixed-precision tile classification threshold `S_k / S_ref >= 0.037`:
/// tiles meeting or exceeding this singular-value ratio stay in IEEE `FP32`; smaller tiles are
/// stored in scaled IEEE `FP16` with strict `FP32` accumulation (never `TF32`).
pub const FP32_TILE_RATIO_THRESHOLD: f64 = 0.037;

/// Derived storage precision assigned to an individual [`BlrMatrix`] tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlrTilePrecision {
    /// Stored in IEEE-754 single precision (`f32`) because `S_k / S_ref >= 0.037`.
    Fp32,
    /// Stored in max-abs-scaled IEEE-754 binary16 (`half` / `u16`) because `S_k / S_ref < 0.037`,
    /// with strict `FP32` rescaling and accumulation.
    ScaledFp16,
}

/// Classify a tile's storage precision from its leading singular value `s_k` and the global
/// reference singular value `s_ref`: `Fp32` iff `s_k / s_ref >= 0.037`, else `ScaledFp16`.
#[inline]
pub fn classify_blr_tile_precision(s_k: f64, s_ref: f64) -> BlrTilePrecision {
    if !s_ref.is_finite() || s_ref <= 0.0 {
        return BlrTilePrecision::Fp32;
    }

    if s_k >= FP32_TILE_RATIO_THRESHOLD * s_ref {
        BlrTilePrecision::Fp32
    } else {
        BlrTilePrecision::ScaledFp16
    }
}

/// Configuration for [`BlrBuilder`] and [`BlrMatrix`] compression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlrOptions {
    /// Target maximum leaf tile dimension along rows and columns (default `220`).
    pub tile_size: usize,
    /// Global relative singular-value truncation tolerance `eps` (`tau = eps * S_ref`, default `1e-4`).
    pub tolerance: f64,
    /// Optional explicit cap on per-tile low-rank factor rank (`None` = automatic based on tile size).
    pub max_rank: Option<usize>,
    /// Optional geometric admissibility criterion used when row and column
    /// [`crate::ClusterTree`]s are provided (`None` = compress any tile where low-rank storage
    /// beats dense storage).
    pub admissibility: Option<Admissibility>,
    /// Optional caller-supplied global reference singular value `S_ref`.
    /// When `None`, `S_ref` is tracked dynamically during the single-pass panel compression and
    /// reconciled in place at finalization without ever materializing the full dense matrix.
    pub s_ref: Option<f64>,
}

impl Default for BlrOptions {
    #[inline]
    fn default() -> Self {
        Self {
            tile_size: DEFAULT_BLR_TILE_SIZE,
            tolerance: 1e-4,
            max_rank: None,
            admissibility: None,
            s_ref: None,
        }
    }
}

impl BlrOptions {
    /// Create default options with explicit `tolerance` (`eps`) and `tile_size`.
    #[inline]
    pub const fn new(tolerance: f64, tile_size: usize) -> Self {
        Self {
            tile_size,
            tolerance,
            max_rank: None,
            admissibility: None,
            s_ref: None,
        }
    }

    /// Return a copy with `tile_size` updated.
    #[inline]
    pub const fn with_tile_size(mut self, tile_size: usize) -> Self {
        self.tile_size = tile_size;
        self
    }

    /// Return a copy with `tolerance` (`eps`) updated.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Return a copy with an explicit per-tile maximum rank cap.
    #[inline]
    pub const fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = Some(max_rank);
        self
    }

    /// Return a copy with geometric admissibility enabled for cluster-tree builds.
    #[inline]
    pub const fn with_admissibility(mut self, admissibility: Admissibility) -> Self {
        self.admissibility = Some(admissibility);
        self
    }

    /// Return a copy with an explicit global reference singular value `S_ref`.
    #[inline]
    pub const fn with_s_ref(mut self, s_ref: f64) -> Self {
        self.s_ref = Some(s_ref);
        self
    }

    /// Validate all option invariants.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tile_size == 0`, `tolerance` is negative or
    /// non-finite, `admissibility` is invalid, or `s_ref` is non-positive/non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.tile_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "tile_size",
                requirement: "at least 1",
            });
        }

        validate_tol("tolerance", self.tolerance)?;

        if let Some(adm) = self.admissibility {
            adm.validate()?;
        }

        if let Some(sr) = self.s_ref
            && (!sr.is_finite() || sr <= 0.0)
        {
            return Err(SolveError::InvalidOption {
                name: "s_ref",
                requirement: "finite and strictly positive",
            });
        }

        Ok(())
    }
}

/// Dense tile stored inside a [`BlrMatrix`], carrying both `f64` reference values and
/// pre-quantized `FP32` or max-abs-scaled `FP16` row-major buffers for zero-alloc apply.
#[derive(Clone, Debug)]
pub struct BlrDenseTile {
    data_f64: Mat<f64>,
    sigma_max: f64,
    precision: BlrTilePrecision,
    data_f32: Vec<f32>,
    data_f16: Vec<u16>,
    fp16_scale: f32,
}

impl BlrDenseTile {
    pub(super) fn from_mat(data_f64: Mat<f64>, sigma_max: f64, s_ref: f64) -> Self {
        let mut tile = Self {
            data_f64,
            sigma_max,
            precision: BlrTilePrecision::Fp32,
            data_f32: Vec::new(),
            data_f16: Vec::new(),
            fp16_scale: 1.0,
        };
        tile.repack(s_ref);
        tile
    }

    /// Reclassify and repack this dense tile against `s_ref`.
    pub(super) fn repack(&mut self, s_ref: f64) {
        let (m, n) = self.data_f64.shape();
        self.precision = classify_blr_tile_precision(self.sigma_max, s_ref);

        match self.precision {
            BlrTilePrecision::Fp32 => {
                self.data_f16.clear();
                self.fp16_scale = 1.0;
                self.data_f32.clear();
                self.data_f32.reserve(m * n);

                for i in 0..m {
                    for j in 0..n {
                        self.data_f32.push(self.data_f64[(i, j)] as f32);
                    }
                }
            }
            BlrTilePrecision::ScaledFp16 => {
                self.data_f32.clear();
                let mut max_abs = 0.0_f64;

                for i in 0..m {
                    for j in 0..n {
                        let a = self.data_f64[(i, j)].abs();

                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                }

                let scale = if max_abs > 0.0 { max_abs } else { 1.0 };
                let inv_scale = 1.0 / scale;
                self.fp16_scale = scale as f32;
                self.data_f16.clear();
                self.data_f16.reserve(m * n);

                for i in 0..m {
                    for j in 0..n {
                        let scaled = (self.data_f64[(i, j)] * inv_scale) as f32;
                        self.data_f16.push(f32_to_f16_bits(scaled));
                    }
                }
            }
        }
    }

    /// Tile row count.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.data_f64.nrows()
    }

    /// Tile column count.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.data_f64.ncols()
    }

    /// Leading singular value `S_k` of this tile.
    #[inline]
    pub fn sigma_max(&self) -> f64 {
        self.sigma_max
    }

    /// Derived mixed-precision classification (`Fp32` or `ScaledFp16`).
    #[inline]
    pub fn precision(&self) -> BlrTilePrecision {
        self.precision
    }

    /// `FP64` tile matrix view.
    #[inline]
    pub fn as_view_f64(&self) -> MatrixView<'_, f64> {
        self.data_f64.view()
    }

    /// Row-major `FP32` data (non-empty iff `precision == Fp32`).
    #[inline]
    pub fn data_f32(&self) -> &[f32] {
        &self.data_f32
    }

    /// Row-major IEEE-754 binary16 bits (non-empty iff `precision == ScaledFp16`).
    #[inline]
    pub fn data_f16_bits(&self) -> &[u16] {
        &self.data_f16
    }

    /// Scalar `FP32` multiplier restoring `ScaledFp16` values (`1.0` for `Fp32`).
    #[inline]
    pub fn fp16_scale(&self) -> f32 {
        self.fp16_scale
    }
}

/// Low-rank tile `U * diag(singular_values) * V^T` stored inside a [`BlrMatrix`], carrying
/// pre-quantized `FP32` or max-abs-scaled `FP16` row-major factors for zero-alloc batched apply.
#[derive(Clone, Debug)]
pub struct BlrLowRankTile {
    u: Mat<f64>,
    singular_values: Vec<f64>,
    v: Mat<f64>,
    precision: BlrTilePrecision,
    u_f32: Vec<f32>,
    v_scaled_f32: Vec<f32>,
    u_f16: Vec<u16>,
    v_scaled_f16: Vec<u16>,
    fp16_scale: f32,
}

impl BlrLowRankTile {
    pub(super) fn from_svd_factors(
        u: Mat<f64>,
        singular_values: Vec<f64>,
        v: Mat<f64>,
        s_ref: f64,
    ) -> Self {
        let mut tile = Self {
            u,
            singular_values,
            v,
            precision: BlrTilePrecision::Fp32,
            u_f32: Vec::new(),
            v_scaled_f32: Vec::new(),
            u_f16: Vec::new(),
            v_scaled_f16: Vec::new(),
            fp16_scale: 1.0,
        };
        tile.repack(s_ref);
        tile
    }

    /// Shrink this tile in place to retain only singular values `> tau`, returning `true` if the
    /// tile collapsed to rank `0`.
    pub(super) fn truncate_to_threshold(&mut self, tau: f64, s_ref: f64) -> bool {
        let new_r = self
            .singular_values
            .iter()
            .take_while(|&&s| s > tau)
            .count();

        if new_r == 0 {
            return true;
        }

        if new_r < self.singular_values.len() {
            let m = self.u.nrows();
            let n = self.v.nrows();
            let mut u_new = Mat::zeros(m, new_r);
            let mut v_new = Mat::zeros(n, new_r);

            for q in 0..new_r {
                for i in 0..m {
                    u_new[(i, q)] = self.u[(i, q)];
                }

                for j in 0..n {
                    v_new[(j, q)] = self.v[(j, q)];
                }
            }

            self.u = u_new;
            self.v = v_new;
            self.singular_values.truncate(new_r);
        }

        self.repack(s_ref);
        false
    }

    /// Reclassify and repack low-rank factors against `s_ref`.
    pub(super) fn repack(&mut self, s_ref: f64) {
        let m = self.u.nrows();
        let n = self.v.nrows();
        let r = self.singular_values.len();
        let s_k = self.sigma_max();
        self.precision = classify_blr_tile_precision(s_k, s_ref);

        match self.precision {
            BlrTilePrecision::Fp32 => {
                self.u_f16.clear();
                self.v_scaled_f16.clear();
                self.fp16_scale = 1.0;

                self.u_f32.clear();
                self.u_f32.reserve(m * r);

                for i in 0..m {
                    for q in 0..r {
                        self.u_f32.push(self.u[(i, q)] as f32);
                    }
                }

                self.v_scaled_f32.clear();
                self.v_scaled_f32.reserve(n * r);

                for j in 0..n {
                    for q in 0..r {
                        self.v_scaled_f32
                            .push((self.v[(j, q)] * self.singular_values[q]) as f32);
                    }
                }
            }
            BlrTilePrecision::ScaledFp16 => {
                self.u_f32.clear();
                self.v_scaled_f32.clear();

                let mut max_u = 0.0_f64;

                for i in 0..m {
                    for q in 0..r {
                        let a = self.u[(i, q)].abs();

                        if a > max_u {
                            max_u = a;
                        }
                    }
                }

                let mut max_vs = 0.0_f64;

                for j in 0..n {
                    for q in 0..r {
                        let a = (self.v[(j, q)] * self.singular_values[q]).abs();

                        if a > max_vs {
                            max_vs = a;
                        }
                    }
                }

                let scale_u = if max_u > 0.0 { max_u } else { 1.0 };
                let scale_v = if max_vs > 0.0 { max_vs } else { 1.0 };
                let inv_u = 1.0 / scale_u;
                let inv_v = 1.0 / scale_v;
                self.fp16_scale = (scale_u * scale_v) as f32;

                self.u_f16.clear();
                self.u_f16.reserve(m * r);

                for i in 0..m {
                    for q in 0..r {
                        self.u_f16
                            .push(f32_to_f16_bits((self.u[(i, q)] * inv_u) as f32));
                    }
                }

                self.v_scaled_f16.clear();
                self.v_scaled_f16.reserve(n * r);

                for j in 0..n {
                    for q in 0..r {
                        let scaled = (self.v[(j, q)] * self.singular_values[q] * inv_v) as f32;
                        self.v_scaled_f16.push(f32_to_f16_bits(scaled));
                    }
                }
            }
        }
    }

    /// Tile row count.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.u.nrows()
    }

    /// Tile column count.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.v.nrows()
    }

    /// Numerical rank `r`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.singular_values.len()
    }

    /// Leading singular value `S_k` of this tile (`0.0` if rank 0).
    #[inline]
    pub fn sigma_max(&self) -> f64 {
        self.singular_values.first().copied().unwrap_or(0.0)
    }

    /// Singular values in descending order (`len == rank`).
    #[inline]
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// Left orthonormal factor `U` (`nrows × rank`).
    #[inline]
    pub fn u_f64(&self) -> MatrixView<'_, f64> {
        self.u.view()
    }

    /// Right orthonormal factor `V` (`ncols × rank`).
    #[inline]
    pub fn v_f64(&self) -> MatrixView<'_, f64> {
        self.v.view()
    }

    /// Derived mixed-precision classification (`Fp32` or `ScaledFp16`).
    #[inline]
    pub fn precision(&self) -> BlrTilePrecision {
        self.precision
    }

    /// Row-major `FP32` left factor `U` (`nrows * rank`, non-empty iff `Fp32`).
    #[inline]
    pub fn u_f32(&self) -> &[f32] {
        &self.u_f32
    }

    /// Row-major `FP32` scaled right factor `V * diag(s)` (`ncols * rank`, non-empty iff `Fp32`).
    #[inline]
    pub fn v_scaled_f32(&self) -> &[f32] {
        &self.v_scaled_f32
    }

    /// Row-major IEEE-754 binary16 bits for normalized `U` (non-empty iff `ScaledFp16`).
    #[inline]
    pub fn u_f16_bits(&self) -> &[u16] {
        &self.u_f16
    }

    /// Row-major IEEE-754 binary16 bits for normalized `V * diag(s)` (non-empty iff `ScaledFp16`).
    #[inline]
    pub fn v_scaled_f16_bits(&self) -> &[u16] {
        &self.v_scaled_f16
    }

    /// Scalar `FP32` multiplier restoring `ScaledFp16` tile products (`1.0` for `Fp32`).
    #[inline]
    pub fn fp16_scale(&self) -> f32 {
        self.fp16_scale
    }
}

/// One tile inside the flat block grid of a [`BlrMatrix`].
#[derive(Clone, Debug)]
pub enum BlrTile {
    /// Structurally or numerically truncated rank-0 tile (zero storage).
    Zero {
        /// Tile row dimension.
        nrows: usize,
        /// Tile column dimension.
        ncols: usize,
    },
    /// Uncompressed dense tile.
    Dense(BlrDenseTile),
    /// Compressed low-rank tile `U * diag(s) * V^T`.
    LowRank(BlrLowRankTile),
}

impl BlrTile {
    /// Tile row count.
    #[inline]
    pub fn nrows(&self) -> usize {
        match self {
            Self::Zero { nrows, .. } => *nrows,
            Self::Dense(d) => d.nrows(),
            Self::LowRank(lr) => lr.nrows(),
        }
    }

    /// Tile column count.
    #[inline]
    pub fn ncols(&self) -> usize {
        match self {
            Self::Zero { ncols, .. } => *ncols,
            Self::Dense(d) => d.ncols(),
            Self::LowRank(lr) => lr.ncols(),
        }
    }

    /// Leading singular value `S_k` (`0.0` for `Zero`).
    #[inline]
    pub fn sigma_max(&self) -> f64 {
        match self {
            Self::Zero { .. } => 0.0,
            Self::Dense(d) => d.sigma_max(),
            Self::LowRank(lr) => lr.sigma_max(),
        }
    }

    /// Derived mixed-precision classification (`None` for `Zero` tiles).
    #[inline]
    pub fn precision(&self) -> Option<BlrTilePrecision> {
        match self {
            Self::Zero { .. } => None,
            Self::Dense(d) => Some(d.precision()),
            Self::LowRank(lr) => Some(lr.precision()),
        }
    }

    /// Compressed scalar count stored in this tile (`0` for `Zero`).
    #[inline]
    pub fn storage_entries(&self) -> usize {
        match self {
            Self::Zero { .. } => 0,
            Self::Dense(d) => d.nrows().saturating_mul(d.ncols()),
            Self::LowRank(lr) => lr
                .nrows()
                .saturating_add(lr.ncols())
                .saturating_mul(lr.rank()),
        }
    }

    pub(super) fn repack(&mut self, s_ref: f64) {
        match self {
            Self::Zero { .. } => {}
            Self::Dense(d) => d.repack(s_ref),
            Self::LowRank(lr) => lr.repack(s_ref),
        }
    }
}

/// Summary compression and mixed-precision telemetry for a [`BlrMatrix`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlrStats {
    /// Total rows `M`.
    pub nrows: usize,
    /// Total columns `J`.
    pub ncols: usize,
    /// Number of row tiles.
    pub num_row_tiles: usize,
    /// Number of column tiles.
    pub num_col_tiles: usize,
    /// Number of dense tiles.
    pub dense_tiles: usize,
    /// Number of low-rank tiles.
    pub low_rank_tiles: usize,
    /// Number of zero (truncated) tiles.
    pub zero_tiles: usize,
    /// Number of non-zero tiles classified as `FP32` (`S_k / S_ref >= 0.037`).
    pub fp32_tiles: usize,
    /// Number of non-zero tiles classified as scaled `FP16` (`S_k / S_ref < 0.037`).
    pub fp16_tiles: usize,
    /// Maximum rank across all low-rank tiles.
    pub max_rank: usize,
    /// Global reference singular value `S_ref`.
    pub s_ref: f64,
    /// Global singular-value cutoff `tau = eps * S_ref`.
    pub threshold_tau: f64,
    /// Compression ratio `(M * J) / stored_entries` (`>= 1.0` when compressed).
    pub compression_ratio: f64,
}

/// Cluster-tree tiled Block Low-Rank (`BLR`) matrix with derived mixed-precision `FP16`/`FP32`
/// tiles and zero-allocation batched apply.
#[derive(Clone, Debug)]
pub struct BlrMatrix {
    nrows: usize,
    ncols: usize,
    row_perm: Vec<usize>,
    col_perm: Vec<usize>,
    row_ranges: Vec<Range<usize>>,
    col_ranges: Vec<Range<usize>>,
    /// Row-major grid of tiles (`len == row_ranges.len() * col_ranges.len()`).
    tiles: Vec<BlrTile>,
    s_ref: f64,
    tolerance: f64,
    max_rank: usize,
}

impl BlrMatrix {
    /// Total rows `M`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Total columns `J`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Shape `(M, J)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Global reference singular value `S_ref`.
    #[inline]
    pub fn s_ref(&self) -> f64 {
        self.s_ref
    }

    /// Target relative singular-value tolerance `eps`.
    #[inline]
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Active global singular-value truncation threshold `tau = eps * S_ref`.
    #[inline]
    pub fn threshold_tau(&self) -> f64 {
        self.tolerance * self.s_ref
    }

    /// Row cluster permutation (`row_perm[permuted_row] = orig_row`).
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Column cluster permutation (`col_perm[permuted_col] = orig_col`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Flat row tile ranges in permuted coordinates.
    #[inline]
    pub fn row_ranges(&self) -> &[Range<usize>] {
        &self.row_ranges
    }

    /// Flat column tile ranges in permuted coordinates.
    #[inline]
    pub fn col_ranges(&self) -> &[Range<usize>] {
        &self.col_ranges
    }

    /// Number of row tile blocks.
    #[inline]
    pub fn num_row_tiles(&self) -> usize {
        self.row_ranges.len()
    }

    /// Number of column tile blocks.
    #[inline]
    pub fn num_col_tiles(&self) -> usize {
        self.col_ranges.len()
    }

    /// Maximum low-rank factor rank across all tiles.
    #[inline]
    pub fn max_tile_rank(&self) -> usize {
        self.max_rank
    }

    /// Borrow tile at grid position `(row_tile, col_tile)`.
    #[inline]
    pub fn tile(&self, row_tile: usize, col_tile: usize) -> Option<&BlrTile> {
        let nc = self.col_ranges.len();

        if row_tile < self.row_ranges.len() && col_tile < nc {
            self.tiles.get(row_tile * nc + col_tile)
        } else {
            None
        }
    }

    /// Slice of all tiles in row-major `(row_tile, col_tile)` order.
    #[inline]
    pub fn tiles(&self) -> &[BlrTile] {
        &self.tiles
    }

    /// Recompute tile precision classifications and packed `FP32`/`FP16` buffers against
    /// `self.s_ref` (called automatically after construction and ECO formatted addition).
    pub(super) fn refresh_metadata(&mut self) {
        let mut max_r = 0usize;

        for tile in &mut self.tiles {
            tile.repack(self.s_ref);

            if let BlrTile::LowRank(lr) = tile
                && lr.rank() > max_r
            {
                max_r = lr.rank();
            }
        }

        self.max_rank = max_r;
    }

    /// Compute summary compression and mixed-precision statistics for this [`BlrMatrix`].
    pub fn stats(&self) -> BlrStats {
        let mut dense_tiles = 0usize;
        let mut low_rank_tiles = 0usize;
        let mut zero_tiles = 0usize;
        let mut fp32_tiles = 0usize;
        let mut fp16_tiles = 0usize;
        let mut stored_entries = 0usize;

        for tile in &self.tiles {
            stored_entries = stored_entries.saturating_add(tile.storage_entries());

            match tile {
                BlrTile::Zero { .. } => zero_tiles += 1,
                BlrTile::Dense(d) => {
                    dense_tiles += 1;

                    match d.precision() {
                        BlrTilePrecision::Fp32 => fp32_tiles += 1,
                        BlrTilePrecision::ScaledFp16 => fp16_tiles += 1,
                    }
                }
                BlrTile::LowRank(lr) => {
                    low_rank_tiles += 1;

                    match lr.precision() {
                        BlrTilePrecision::Fp32 => fp32_tiles += 1,
                        BlrTilePrecision::ScaledFp16 => fp16_tiles += 1,
                    }
                }
            }
        }

        let full = (self.nrows as f64) * (self.ncols as f64);
        let compression_ratio = if stored_entries == 0 {
            if full == 0.0 { 1.0 } else { f64::INFINITY }
        } else {
            full / (stored_entries as f64)
        };

        BlrStats {
            nrows: self.nrows,
            ncols: self.ncols,
            num_row_tiles: self.row_ranges.len(),
            num_col_tiles: self.col_ranges.len(),
            dense_tiles,
            low_rank_tiles,
            zero_tiles,
            fp32_tiles,
            fp16_tiles,
            max_rank: self.max_rank,
            s_ref: self.s_ref,
            threshold_tau: self.threshold_tau(),
            compression_ratio,
        }
    }

    /// Materialize the full `M × J` dense matrix in original (unpermuted) coordinates.
    ///
    /// Intended for small-matrix diagnostics and verification tests.
    pub fn to_dense_f64(&self) -> Mat<f64> {
        let mut out = Mat::zeros(self.nrows, self.ncols);
        let nc = self.col_ranges.len();

        for (bi, r_range) in self.row_ranges.iter().enumerate() {
            for (bj, c_range) in self.col_ranges.iter().enumerate() {
                match &self.tiles[bi * nc + bj] {
                    BlrTile::Zero { .. } => {}
                    BlrTile::Dense(d) => {
                        let dv = d.as_view_f64();

                        for (lr, gr) in r_range.clone().enumerate() {
                            let orig_r = self.row_perm[gr];

                            for (lc, gc) in c_range.clone().enumerate() {
                                let orig_c = self.col_perm[gc];
                                out[(orig_r, orig_c)] = dv[(lr, lc)];
                            }
                        }
                    }
                    BlrTile::LowRank(lr_tile) => {
                        let u = lr_tile.u_f64();
                        let v = lr_tile.v_f64();
                        let s = lr_tile.singular_values();
                        let rank = s.len();

                        for (lr, gr) in r_range.clone().enumerate() {
                            let orig_r = self.row_perm[gr];

                            for (lc, gc) in c_range.clone().enumerate() {
                                let orig_c = self.col_perm[gc];
                                let mut acc = 0.0_f64;

                                for q in 0..rank {
                                    acc = (u[(lr, q)] * s[q]).mul_add(v[(lc, q)], acc);
                                }

                                out[(orig_r, orig_c)] = acc;
                            }
                        }
                    }
                }
            }
        }

        out
    }

    /// Formatted ECO addition `self <- self + U * V^T` maintaining global error tolerance `eps`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions mismatch, inputs are non-finite, or SVD fails.
    pub fn add_lowrank(
        &mut self,
        u: MatrixView<'_, f64>,
        v: MatrixView<'_, f64>,
    ) -> Result<(), SolveError> {
        blr_add_lowrank(self, u, v, None)
    }
}
