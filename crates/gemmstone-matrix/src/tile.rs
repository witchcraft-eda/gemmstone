//! Morton Z-order tiled dense matrix storage ([`TileMat<T>`]) laying out contiguous `MB × NB`
//! column-major tiles in 2D space-filling Z-order for Apple Silicon 128-byte cache lines and
//! AMD Zen 5 L2 / V-Cache locality, with safe zero-`unsafe` disjoint mutable tile splitting for
//! dynamic wave-free DAG factorizations.
#![forbid(unsafe_code)]

use crate::{Mat, zeroed_buffer};
use alloc::vec::Vec;
use gemmstone_core::{
    KernelScalar, MatrixView, MatrixViewMut, ShapeError, SolveError, checked_count,
};

/// Default square tile dimension for `f64` matrices (`128 × 128 × 8 = 128 KiB`, tuned for
/// Apple Silicon 128B cache lines and Zen 5 L2 / V-Cache).
pub const DEFAULT_TILE_SIZE_F64: usize = 128;

/// Default square tile dimension for `f32` matrices (`128 × 128 × 4 = 64 KiB`).
pub const DEFAULT_TILE_SIZE_F32: usize = 128;

/// Default square tile dimension for `Complex<f64>` matrices (`64 × 64 × 16 = 64 KiB`).
pub const DEFAULT_TILE_SIZE_COMPLEX64: usize = 64;

/// Select the cache-tuned default tile dimension for scalar type `T`.
#[inline]
pub const fn default_tile_size<T>() -> usize {
    if size_of::<T>() >= 16 {
        DEFAULT_TILE_SIZE_COMPLEX64
    } else if size_of::<T>() >= 8 {
        DEFAULT_TILE_SIZE_F64
    } else {
        DEFAULT_TILE_SIZE_F32
    }
}

/// Spread the low 32 bits of `v` into the even bit positions of a `u64`.
#[inline]
const fn part1by1(v: u32) -> u64 {
    let mut x = v as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

/// Compute the 2D Morton Z-order code interleaving tile row `tr` and tile column `tc`.
#[inline]
pub const fn morton_encode(tr: u32, tc: u32) -> u64 {
    part1by1(tr) | (part1by1(tc) << 1)
}

/// Dense matrix stored as contiguous column-major `tile_rows × tile_cols` tiles arranged in
/// compact 2D **Morton Z-order**.
///
/// Non-multiple trailing tiles store their exact trimmed `(tile_h, tile_w)` dimensions so total
/// memory equals `nrows * ncols * size_of::<T>()` with zero padding waste while preserving
/// 2D cache locality across tile-DAG Cholesky, QR, and Tournament-Pivoting CALU factorizations.
#[derive(Clone, Debug, PartialEq)]
pub struct TileMat<T> {
    nrows: usize,
    ncols: usize,
    tile_rows: usize,
    tile_cols: usize,
    mt: usize,
    nt: usize,
    /// Maps grid coordinate `tr * nt + tc` to its compact Morton slot in `0..(mt * nt)`.
    grid_to_slot: Vec<usize>,
    /// Inverse mapping: Morton slot `s` -> `(tr, tc)`.
    slot_to_grid: Vec<(usize, usize)>,
    /// Element offset in `data` for each Morton slot (`len == mt * nt + 1`).
    slot_offsets: Vec<usize>,
    /// Contiguous flat element storage laid out in Morton slot order (column-major inside each tile).
    data: Vec<T>,
}

impl<T: KernelScalar> TileMat<T> {
    /// Allocate a zero-initialized [`TileMat<T>`] with explicit `(tile_rows, tile_cols)` tile
    /// dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tile_rows == 0` or `tile_cols == 0`, or
    /// [`SolveError::Shape`] if `nrows * ncols` overflows or allocation fails.
    pub fn try_zeros(
        nrows: usize,
        ncols: usize,
        tile_rows: usize,
        tile_cols: usize,
    ) -> Result<Self, SolveError> {
        if tile_rows == 0 || tile_cols == 0 {
            return Err(SolveError::InvalidOption {
                name: "tile_size",
                requirement: "tile_rows >= 1 and tile_cols >= 1",
            });
        }

        let total_elems = checked_count(nrows, ncols)?;
        let mt = nrows.div_ceil(tile_rows);
        let nt = ncols.div_ceil(tile_cols);
        let ntiles = checked_count(mt, nt)?;

        // Sort all tile coordinates `(tr, tc)` by Morton Z-order code for compact 2D locality.
        let mut order: Vec<(u64, usize, usize)> = Vec::new();
        order
            .try_reserve_exact(ntiles)
            .map_err(|_| ShapeError::AllocationFailed { elements: ntiles })?;

        for tr in 0..mt {
            for tc in 0..nt {
                order.push((morton_encode(tr as u32, tc as u32), tr, tc));
            }
        }

        order.sort_unstable_by_key(|&(code, _, _)| code);

        let mut grid_to_slot = alloc::vec![0usize; ntiles];
        let mut slot_to_grid = Vec::new();
        slot_to_grid
            .try_reserve_exact(ntiles)
            .map_err(|_| ShapeError::AllocationFailed { elements: ntiles })?;
        let mut slot_offsets = Vec::new();
        slot_offsets
            .try_reserve_exact(ntiles + 1)
            .map_err(|_| ShapeError::AllocationFailed {
                elements: ntiles + 1,
            })?;
        slot_offsets.push(0usize);

        let mut cursor = 0usize;

        for (slot, &(_, tr, tc)) in order.iter().enumerate() {
            grid_to_slot[tr * nt + tc] = slot;
            slot_to_grid.push((tr, tc));

            let h = (nrows - tr * tile_rows).min(tile_rows);
            let w = (ncols - tc * tile_cols).min(tile_cols);
            cursor += h * w;
            slot_offsets.push(cursor);
        }

        debug_assert_eq!(cursor, total_elems);
        let data = zeroed_buffer::<T>(total_elems)?;

        Ok(Self {
            nrows,
            ncols,
            tile_rows,
            tile_cols,
            mt,
            nt,
            grid_to_slot,
            slot_to_grid,
            slot_offsets,
            data,
        })
    }

    /// Allocate a zero-initialized [`TileMat<T>`] using cache-tuned default tile sizes
    /// ([`default_tile_size::<T>()`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if element count overflows or allocation fails.
    pub fn try_zeros_default(nrows: usize, ncols: usize) -> Result<Self, SolveError> {
        let nb = default_tile_size::<T>();
        Self::try_zeros(nrows, ncols, nb, nb)
    }

    /// Construct a Morton-ordered [`TileMat<T>`] from any dense [`MatrixView<'_, T>`] with
    /// explicit tile dimensions `(tile_rows, tile_cols)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if tile dimensions are zero or allocation fails.
    pub fn try_from_matrix_view(
        view: MatrixView<'_, T>,
        tile_rows: usize,
        tile_cols: usize,
    ) -> Result<Self, SolveError> {
        let mut tiled = Self::try_zeros(view.nrows(), view.ncols(), tile_rows, tile_cols)?;
        tiled.copy_from_view(view)?;
        Ok(tiled)
    }

    /// Construct a Morton-ordered [`TileMat<T>`] from a [`MatrixView<'_, T>`] using default
    /// cache-tuned tile dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if allocation fails.
    pub fn try_from_matrix_view_default(view: MatrixView<'_, T>) -> Result<Self, SolveError> {
        let nb = default_tile_size::<T>();
        Self::try_from_matrix_view(view, nb, nb)
    }

    /// Copy entries from `view` into `self` in place with **zero heap allocations** (ideal for
    /// warm benchmarks and repeated factorizations).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `view.shape() != self.shape()`.
    pub fn copy_from_view(&mut self, view: MatrixView<'_, T>) -> Result<(), SolveError> {
        if view.shape() != (self.nrows, self.ncols) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: view.shape(),
            });
        }

        let unit_col = view.layout().row_stride() == 1;

        for slot in 0..self.slot_to_grid.len() {
            let (tr, tc) = self.slot_to_grid[slot];
            let r0 = tr * self.tile_rows;
            let c0 = tc * self.tile_cols;
            let h = (self.nrows - r0).min(self.tile_rows);
            let w = (self.ncols - c0).min(self.tile_cols);
            let off = self.slot_offsets[slot];
            let dst = &mut self.data[off..off + h * w];

            if unit_col {
                for j in 0..w {
                    if let Ok(col) = view.column(c0 + j)
                        && let Some(src_col) = col.as_slice()
                    {
                        dst[j * h..(j + 1) * h].copy_from_slice(&src_col[r0..r0 + h]);
                    }
                }
            } else {
                for j in 0..w {
                    for i in 0..h {
                        dst[j * h + i] = view[(r0 + i, c0 + j)];
                    }
                }
            }
        }

        Ok(())
    }

    /// Copy entries from `self` into an existing dense [`MatrixViewMut<'_, T>`] with **zero heap
    /// allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `dst.shape() != self.shape()`.
    pub fn copy_into_view(&self, mut dst: MatrixViewMut<'_, T>) -> Result<(), SolveError> {
        if dst.shape() != (self.nrows, self.ncols) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: dst.shape(),
            });
        }

        let unit_col = dst.layout().row_stride() == 1;

        for slot in 0..self.slot_to_grid.len() {
            let (tr, tc) = self.slot_to_grid[slot];
            let r0 = tr * self.tile_rows;
            let c0 = tc * self.tile_cols;
            let h = (self.nrows - r0).min(self.tile_rows);
            let w = (self.ncols - c0).min(self.tile_cols);
            let off = self.slot_offsets[slot];
            let src = &self.data[off..off + h * w];

            if unit_col {
                for j in 0..w {
                    if let Ok(mut col) = dst.column_mut(c0 + j)
                        && let Some(dst_col) = col.as_mut_slice()
                    {
                        dst_col[r0..r0 + h].copy_from_slice(&src[j * h..(j + 1) * h]);
                    }
                }
            } else {
                for j in 0..w {
                    for i in 0..h {
                        dst[(r0 + i, c0 + j)] = src[j * h + i];
                    }
                }
            }
        }

        Ok(())
    }

    /// Materialize this tiled matrix into a standard column-major owned [`Mat<T>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if allocating the output [`Mat<T>`] fails.
    pub fn try_to_mat(&self) -> Result<Mat<T>, SolveError> {
        let mut out = Mat::try_zeros(self.nrows, self.ncols)?;
        self.copy_into_view(out.view_mut())?;
        Ok(out)
    }

    /// Fill every element in every tile with `value`.
    #[inline]
    pub fn fill(&mut self, value: T) {
        self.data.fill(value);
    }

    /// Read scalar entry `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<T> {
        if row >= self.nrows || col >= self.ncols {
            return None;
        }

        let tr = row / self.tile_rows;
        let tc = col / self.tile_cols;
        let lr = row - tr * self.tile_rows;
        let lc = col - tc * self.tile_cols;
        let (h, _) = self.tile_shape(tr, tc);
        let slice = self.tile_slice(tr, tc);
        Some(slice[lc * h + lr])
    }

    /// Write scalar entry `(row, col)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `(row, col)` is out of bounds.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: T) -> Result<(), SolveError> {
        if row >= self.nrows || col >= self.ncols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: (row + 1, col + 1),
            });
        }

        let tr = row / self.tile_rows;
        let tc = col / self.tile_cols;
        let lr = row - tr * self.tile_rows;
        let lc = col - tc * self.tile_cols;
        let (h, _) = self.tile_shape(tr, tc);
        let slice = self.tile_slice_mut(tr, tc);
        slice[lc * h + lr] = value;
        Ok(())
    }
}

impl<T> TileMat<T> {
    /// Total scalar rows `m`.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Total scalar columns `n`.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Matrix dimensions `(nrows, ncols)`.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Nominal tile height `MB`.
    #[inline]
    pub const fn tile_rows(&self) -> usize {
        self.tile_rows
    }

    /// Nominal tile width `NB`.
    #[inline]
    pub const fn tile_cols(&self) -> usize {
        self.tile_cols
    }

    /// Number of tile rows `mt = ceil(nrows / MB)`.
    #[inline]
    pub const fn num_tile_rows(&self) -> usize {
        self.mt
    }

    /// Number of tile columns `nt = ceil(ncols / NB)`.
    #[inline]
    pub const fn num_tile_cols(&self) -> usize {
        self.nt
    }

    /// Total number of tiles `mt * nt`.
    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.slot_to_grid.len()
    }

    /// Actual `(height, width)` of tile `(tr, tc)` (edge tiles are trimmed to matrix bounds).
    #[inline]
    pub fn tile_shape(&self, tr: usize, tc: usize) -> (usize, usize) {
        let r0 = tr * self.tile_rows;
        let c0 = tc * self.tile_cols;
        let h = self.nrows.saturating_sub(r0).min(self.tile_rows);
        let w = self.ncols.saturating_sub(c0).min(self.tile_cols);
        (h, w)
    }

    /// Compact Morton Z-order storage slot index for tile `(tr, tc)`.
    #[inline]
    pub fn morton_slot(&self, tr: usize, tc: usize) -> usize {
        self.grid_to_slot[tr * self.nt + tc]
    }

    /// Tile coordinates `(tr, tc)` in exact Morton Z-order layout sequence.
    #[inline]
    pub fn morton_order(&self) -> &[(usize, usize)] {
        &self.slot_to_grid
    }

    /// Contiguous column-major slice for tile `(tr, tc)`.
    #[inline]
    pub fn tile_slice(&self, tr: usize, tc: usize) -> &[T] {
        let slot = self.grid_to_slot[tr * self.nt + tc];
        let s = self.slot_offsets[slot];
        let e = self.slot_offsets[slot + 1];
        &self.data[s..e]
    }

    /// Mutable contiguous column-major slice for tile `(tr, tc)`.
    #[inline]
    pub fn tile_slice_mut(&mut self, tr: usize, tc: usize) -> &mut [T] {
        let slot = self.grid_to_slot[tr * self.nt + tc];
        let s = self.slot_offsets[slot];
        let e = self.slot_offsets[slot + 1];
        &mut self.data[s..e]
    }

    /// Borrow tile `(tr, tc)` as a column-major [`MatrixView<'_, T>`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError`] if `(tr, tc)` is out of tile bounds.
    pub fn tile_view(&self, tr: usize, tc: usize) -> Result<MatrixView<'_, T>, ShapeError> {
        if tr >= self.mt || tc >= self.nt {
            return Err(ShapeError::ShapeMismatch {
                expected: (self.mt, self.nt),
                actual: (tr + 1, tc + 1),
            });
        }

        let (h, w) = self.tile_shape(tr, tc);
        MatrixView::from_col_major(self.tile_slice(tr, tc), h, w)
    }

    /// Mutably borrow tile `(tr, tc)` as a column-major [`MatrixViewMut<'_, T>`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError`] if `(tr, tc)` is out of tile bounds.
    pub fn tile_view_mut(
        &mut self,
        tr: usize,
        tc: usize,
    ) -> Result<MatrixViewMut<'_, T>, ShapeError> {
        if tr >= self.mt || tc >= self.nt {
            return Err(ShapeError::ShapeMismatch {
                expected: (self.mt, self.nt),
                actual: (tr + 1, tc + 1),
            });
        }

        let (h, w) = self.tile_shape(tr, tc);
        MatrixViewMut::from_col_major(self.tile_slice_mut(tr, tc), h, w)
    }

    /// Safely partition `self` into `mt * nt` strictly disjoint mutable tile slices indexed by
    /// `out[tr * nt + tc]` using pure safe `split_at_mut` in Morton slot order (**zero `unsafe`
    /// and zero heap allocations**).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `out.len() != self.num_tiles()`.
    pub fn split_tiles_mut_into<'a>(
        &'a mut self,
        out: &mut [Option<&'a mut [T]>],
    ) -> Result<(), SolveError> {
        let ntiles = self.slot_to_grid.len();

        if out.len() != ntiles {
            return Err(SolveError::DimensionMismatch {
                expected: (ntiles, 1),
                actual: (out.len(), 1),
            });
        }

        let nt = self.nt;
        let mut rest: &mut [T] = &mut self.data;

        for slot in 0..ntiles {
            let len = self.slot_offsets[slot + 1] - self.slot_offsets[slot];
            let (head, tail) = rest.split_at_mut(len);
            let (tr, tc) = self.slot_to_grid[slot];
            out[tr * nt + tc] = Some(head);
            rest = tail;
        }

        Ok(())
    }
}
