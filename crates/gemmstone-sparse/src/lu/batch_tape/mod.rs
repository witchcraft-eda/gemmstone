//! Branchless pre-recorded sparse LU refactorization and solve tape (`BatchRefactorTape`)
//! for lockstep Structure-of-Arrays (`SoA`) batched solves on CPU SIMD and GPU backends.
//!
//! A [`BatchRefactorTape`] compiles once from a nominal sparse matrix (`CompressedView`),
//! completed [`SparseLu`](crate::lu::SparseLu) factorization, or dense [`MatrixView`](gemmstone_core::MatrixView), capturing:
//! - Fill-reducing & pivot-locked permutations `(row_perm, col_perm)` such that `P A Q = L U`,
//! - Compacted structural + fill-in slot layout (`0..num_slots`), and
//! - Flat `#[repr(C)]` elimination (`TapeDivOp`, `TapeFmaOp`) and triangular solve (`TapeTriOp`)
//!   bytecode streams that run with zero dynamic pivoting branches and zero per-batch allocations.

mod compile;
mod complex_par;
mod complex_soa;
mod helpers;
mod layout;
mod real_par;
mod real_scalar;
mod real_soa;

/// Default minimum pivot magnitude below which a taped lane is flagged for full-pivoting fallback.
pub const DEFAULT_TAPE_MIN_PIVOT: f64 = 1e-18;

/// Contiguous lane width per L1-resident cache-line SoA slab (`16` `f64` lanes = `128` bytes).
pub const SOA_SLAB_WIDTH: usize = SOA_TILE_WIDE;

/// Wide SIMD tile width (`16` `f64` lanes = `128` bytes = one Apple Silicon cache line)
/// used for cache-blocked SoA loops.
const SOA_TILE_WIDE: usize = 16;

/// Secondary SIMD tile width (`8` `f64` lanes = `64` bytes) for medium tails.
const SOA_TILE: usize = 8;

/// Maximum pivot-row U entries cached contiguously on stack per step `k` when `r_cnt >= 2`.
const U_ROW_CACHE_CAP: usize = 64;

/// Branchless taped LU column-scaling op: `slots[dst_slot] /= slots[piv_slot]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TapeDivOp {
    /// Destination `L` multiplier slot `(r, k)` with `r > k`.
    pub dst_slot: u32,
    /// Diagonal pivot slot `(k, k)`.
    pub piv_slot: u32,
}

/// Branchless taped LU trailing-update FMA op:
/// `slots[dst_slot] -= slots[l_slot] * slots[u_slot]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TapeFmaOp {
    /// Destination active-submatrix slot `(r, c)` with `r > k, c > k`.
    pub dst_slot: u32,
    /// Lower-triangular multiplier slot `(r, k)`.
    pub l_slot: u32,
    /// Upper-triangular pivot-row slot `(k, c)`.
    pub u_slot: u32,
}

/// Branchless taped triangular-solve FMA op:
/// `rhs[dst_row] -= slots[slot] * rhs[src_row]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TapeTriOp {
    /// Destination pivoted row index.
    pub dst_row: u32,
    /// Source pivoted row index.
    pub src_row: u32,
    /// Factor slot index (`L[dst_row, src_row]` or `U[dst_row, src_row]`).
    pub slot: u32,
}

/// Pre-compiled branchless sparse LU elimination and triangular-solve tape (`P A Q = L U`)
/// designed for lockstep batched refactorization in SoA layout (`slots[slot * stride + lane]`).
///
/// The compiled bytecode records are plain `#[repr(C)]` `u32` structs so downstream GPU
/// backends (such as `gemmstone-metal`) can upload them directly without re-encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchRefactorTape {
    n: usize,
    num_slots: usize,
    /// `row_perm[piv_r] = orig_r`.
    row_perm: Vec<u32>,
    /// `orig_to_piv_row[orig_r] = piv_r`.
    orig_to_piv_row: Vec<u32>,
    /// `col_perm[piv_c] = orig_c`.
    col_perm: Vec<u32>,
    /// `orig_to_piv_col[orig_c] = piv_c`.
    orig_to_piv_col: Vec<u32>,
    /// CSR row pointers (`len == n + 1`) into `slot_col_idx` (slot id == CSR offset).
    slot_row_ptr: Vec<u32>,
    /// Strictly ascending pivoted column index for each slot `0..num_slots`.
    slot_col_idx: Vec<u32>,
    /// Diagonal slot `(k, k)` for each pivot step `k = 0..n`.
    diag_slots: Vec<u32>,
    /// Step-indexed slices into `div_ops` (`len == n + 1`).
    div_ptr: Vec<u32>,
    div_ops: Vec<TapeDivOp>,
    /// Step-indexed slices into `fma_ops` (`len == n + 1`).
    fma_ptr: Vec<u32>,
    fma_ops: Vec<TapeFmaOp>,
    /// Forward substitution row pointers (`len == n + 1`, row `r` uses `fwd_ops[fwd_ptr[r]..fwd_ptr[r+1]]`).
    fwd_ptr: Vec<u32>,
    /// Forward substitution ops (`L y = b_piv`, unit diagonal).
    fwd_ops: Vec<TapeTriOp>,
    /// Back substitution step pointers (`len == n + 1`, step `s` solves row `k = n - 1 - s`).
    back_ptr: Vec<u32>,
    back_ops: Vec<TapeTriOp>,
}

impl BatchRefactorTape {
    /// Matrix order `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Total number of compacted `L + U` slots per batch lane.
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// `row_perm[piv_r]` is the original row placed at pivoted row `piv_r`.
    #[inline]
    pub fn row_perm(&self) -> &[u32] {
        &self.row_perm
    }

    /// `orig_to_piv_row[orig_r]` is the pivoted row assigned to original row `orig_r`.
    #[inline]
    pub fn orig_to_piv_row(&self) -> &[u32] {
        &self.orig_to_piv_row
    }

    /// `col_perm[piv_c]` is the original column placed at pivoted column `piv_c`.
    #[inline]
    pub fn col_perm(&self) -> &[u32] {
        &self.col_perm
    }

    /// `orig_to_piv_col[orig_c]` is the pivoted column assigned to original column `orig_c`.
    #[inline]
    pub fn orig_to_piv_col(&self) -> &[u32] {
        &self.orig_to_piv_col
    }

    /// Diagonal pivot slot index `(k, k)` for each step `k = 0..n`.
    #[inline]
    pub fn diag_slots(&self) -> &[u32] {
        &self.diag_slots
    }

    /// Step pointers into [`Self::div_ops`] (`len == n + 1`).
    #[inline]
    pub fn div_ptr(&self) -> &[u32] {
        &self.div_ptr
    }

    /// Column-scaling ops for LU factorization.
    #[inline]
    pub fn div_ops(&self) -> &[TapeDivOp] {
        &self.div_ops
    }

    /// Step pointers into [`Self::fma_ops`] (`len == n + 1`).
    #[inline]
    pub fn fma_ptr(&self) -> &[u32] {
        &self.fma_ptr
    }

    /// Trailing-update FMA ops for LU factorization.
    #[inline]
    pub fn fma_ops(&self) -> &[TapeFmaOp] {
        &self.fma_ops
    }

    /// Row pointers into [`Self::fwd_ops`] (`len == n + 1`).
    #[inline]
    pub fn fwd_ptr(&self) -> &[u32] {
        &self.fwd_ptr
    }

    /// Forward substitution ops (`L y = b_piv`, unit diagonal).
    #[inline]
    pub fn fwd_ops(&self) -> &[TapeTriOp] {
        &self.fwd_ops
    }

    /// Step pointers into [`Self::back_ops`] (`len == n + 1`, step `s` solves row `n - 1 - s`).
    #[inline]
    pub fn back_ptr(&self) -> &[u32] {
        &self.back_ptr
    }

    /// Back substitution ops (`U z = y`, grouped bottom-to-top by step).
    #[inline]
    pub fn back_ops(&self) -> &[TapeTriOp] {
        &self.back_ops
    }

    /// CSR row pointers (`len == n + 1`) into the compact pivoted slot layout.
    #[inline]
    pub fn slot_row_ptr(&self) -> &[u32] {
        &self.slot_row_ptr
    }

    /// Strictly ascending pivoted column indices (`len == num_slots`) for each compact slot.
    #[inline]
    pub fn slot_col_idx(&self) -> &[u32] {
        &self.slot_col_idx
    }

    /// Look up the compact slot index for pivoted coordinate `(piv_row, piv_col)`.
    #[inline]
    pub fn slot_for_piv(&self, piv_row: usize, piv_col: usize) -> Option<u32> {
        if piv_row >= self.n || piv_col >= self.n {
            return None;
        }

        let s = self.slot_row_ptr[piv_row] as usize;
        let e = self.slot_row_ptr[piv_row + 1] as usize;
        let target = piv_col as u32;
        let pos = self.slot_col_idx[s..e].binary_search(&target).ok()?;

        Some((s + pos) as u32)
    }

    /// Look up the compact slot index for original (unpermuted) matrix coordinate
    /// `(orig_row, orig_col)`.
    #[inline]
    pub fn slot_for_orig(&self, orig_row: usize, orig_col: usize) -> Option<u32> {
        if orig_row >= self.n || orig_col >= self.n {
            return None;
        }

        let piv_r = self.orig_to_piv_row[orig_row] as usize;
        let piv_c = self.orig_to_piv_col[orig_col] as usize;

        self.slot_for_piv(piv_r, piv_c)
    }

    /// Required number of `f64` elements for a zero-copy L1-slabbed `slots` buffer covering
    /// `batch_size` lanes (`ceil(batch_size / SOA_SLAB_WIDTH) * num_slots * SOA_SLAB_WIDTH`).
    #[inline]
    pub fn slab_slots_len(&self, batch_size: usize) -> usize {
        batch_size.div_ceil(SOA_SLAB_WIDTH) * self.num_slots * SOA_SLAB_WIDTH
    }

    /// Required number of `f64` elements for a zero-copy L1-slabbed `rhs` buffer covering
    /// `batch_size` lanes (`ceil(batch_size / SOA_SLAB_WIDTH) * nrows * SOA_SLAB_WIDTH`).
    #[inline]
    pub fn slab_rhs_len(&self, batch_size: usize) -> usize {
        batch_size.div_ceil(SOA_SLAB_WIDTH) * self.n * SOA_SLAB_WIDTH
    }
}
