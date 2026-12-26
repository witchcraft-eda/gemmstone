//! Pattern-to-slot mapping, SoA and L1-slab scattering, and RHS/solution permutations
//! for real and complex batched taped LU solves.

use crate::compressed::{CompressedPattern, Major};
use crate::index::SparseIndex;
use gemmstone_core::{Complex, ConjTrans, SolveError, StructureError};

use super::helpers::validate_vec_soa;
use super::{BatchRefactorTape, SOA_SLAB_WIDTH};

impl BatchRefactorTape {
    /// Pre-resolve every compressed entry offset of `pattern` to its tape slot index.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern` does not match `self.nrows()`, or
    /// [`SolveError`] wrapping [`StructureError::PatternMismatch`] if `pattern` contains an entry
    /// absent from the tape.
    pub fn map_pattern_slots<I: SparseIndex>(
        &self,
        pattern: &CompressedPattern<I>,
    ) -> Result<Vec<u32>, SolveError> {
        if pattern.nrows() != self.n || pattern.ncols() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: pattern.shape(),
            });
        }

        let mut mapped = Vec::with_capacity(pattern.nnz());

        match pattern.major() {
            Major::Col => {
                for c in 0..self.n {
                    for &r_i in pattern.lane_indices(c) {
                        let slot = self
                            .slot_for_orig(r_i.to_usize(), c)
                            .ok_or(StructureError::PatternMismatch)?;
                        mapped.push(slot);
                    }
                }
            }
            Major::Row => {
                for r in 0..self.n {
                    for &c_i in pattern.lane_indices(r) {
                        let slot = self
                            .slot_for_orig(r, c_i.to_usize())
                            .ok_or(StructureError::PatternMismatch)?;
                        mapped.push(slot);
                    }
                }
            }
        }

        Ok(mapped)
    }

    /// Zero all tape slots for `lane` and scatter `mat_values` using a `pattern_slots` map from
    /// [`Self::map_pattern_slots`] into SoA buffer `slots` (`slots[slot * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= stride`, or `slots.len() < self.num_slots() * stride`; [`SolveError::OutOfRange`]
    /// on size multiplication overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index exceeds `self.num_slots()`.
    pub fn scatter_compressed_lane(
        &self,
        pattern_slots: &[u32],
        mat_values: &[f64],
        slots: &mut [f64],
        lane: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        if pattern_slots.len() != mat_values.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern_slots.len(), 1),
                actual: (mat_values.len(), 1),
            });
        }

        if lane >= stride {
            return Err(SolveError::DimensionMismatch {
                expected: (stride, 1),
                actual: (lane + 1, 1),
            });
        }

        let need_slots = self
            .num_slots
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;

        if slots.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slots.len(), 1),
            });
        }

        for s in 0..self.num_slots {
            slots[s * stride + lane] = 0.0;
        }

        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;

            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }

            slots[su * stride + lane] = val;
        }

        Ok(())
    }

    /// Scatter an entire batch of compressed value slices sharing `pattern_slots` into SoA
    /// `slots` (`slots[slot * stride + lane]`), zeroing fill-in slots automatically.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_values.len()`, any lane's
    /// value slice length differs from `pattern_slots.len()`, or `slots` is too short;
    /// [`SolveError::OutOfRange`] on size overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if any slot index is out of range.
    pub fn scatter_compressed_batch(
        &self,
        pattern_slots: &[u32],
        batch_values: &[&[f64]],
        slots: &mut [f64],
        stride: usize,
    ) -> Result<(), SolveError> {
        let batch_size = batch_values.len();

        if stride < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (stride, 1),
            });
        }

        for (lane, vals) in batch_values.iter().enumerate() {
            self.scatter_compressed_lane(pattern_slots, vals, slots, lane, stride)?;
        }

        Ok(())
    }

    /// Permute original-order RHS vectors `rhs_orig[orig_r * stride + lane]` into pivoted order
    /// `rhs_piv[piv_r * stride + lane]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    pub fn permute_rhs_soa(
        &self,
        rhs_orig: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        validate_vec_soa(self.n, batch_size, stride, rhs_orig.len(), rhs_piv.len())?;

        for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
            let src = orig_r as usize * stride;
            let dst = piv_r * stride;
            rhs_piv[dst..dst + batch_size].copy_from_slice(&rhs_orig[src..src + batch_size]);
        }

        Ok(())
    }

    /// Unpermute pivoted-order solutions `sol_piv[piv_c * stride + lane]` back into original
    /// unknown order `sol_orig[orig_c * stride + lane]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    pub fn unpermute_sol_soa(
        &self,
        sol_piv: &[f64],
        sol_orig: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        validate_vec_soa(self.n, batch_size, stride, sol_piv.len(), sol_orig.len())?;

        for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
            let src = piv_c * stride;
            let dst = orig_c as usize * stride;
            sol_orig[dst..dst + batch_size].copy_from_slice(&sol_piv[src..src + batch_size]);
        }

        Ok(())
    }

    /// Permute original-order RHS vectors into pivoted order for `op(A) x = b`:
    /// `P b` for [`ConjTrans::NoTrans`] and `Qᵀ b` for [`ConjTrans::Trans`] /
    /// [`ConjTrans::ConjTrans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    pub fn permute_rhs_soa_trans(
        &self,
        mode: ConjTrans,
        rhs_orig: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        match mode {
            ConjTrans::NoTrans => self.permute_rhs_soa(rhs_orig, rhs_piv, batch_size, stride),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                validate_vec_soa(self.n, batch_size, stride, rhs_orig.len(), rhs_piv.len())?;

                for (piv_c, &orig_c) in self.col_perm.iter().enumerate() {
                    let src = orig_c as usize * stride;
                    let dst = piv_c * stride;
                    rhs_piv[dst..dst + batch_size]
                        .copy_from_slice(&rhs_orig[src..src + batch_size]);
                }

                Ok(())
            }
        }
    }

    /// Unpermute pivoted-order solutions back into original unknown order for `op(A) x = b`:
    /// `Q w` for [`ConjTrans::NoTrans`] and `Pᵀ y` for [`ConjTrans::Trans`] /
    /// [`ConjTrans::ConjTrans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or either slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    pub fn unpermute_sol_soa_trans(
        &self,
        mode: ConjTrans,
        sol_piv: &[f64],
        sol_orig: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        match mode {
            ConjTrans::NoTrans => self.unpermute_sol_soa(sol_piv, sol_orig, batch_size, stride),
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                validate_vec_soa(self.n, batch_size, stride, sol_piv.len(), sol_orig.len())?;

                for (piv_r, &orig_r) in self.row_perm.iter().enumerate() {
                    let src = piv_r * stride;
                    let dst = orig_r as usize * stride;
                    sol_orig[dst..dst + batch_size]
                        .copy_from_slice(&sol_piv[src..src + batch_size]);
                }

                Ok(())
            }
        }
    }

    /// Zero all tape slots for `lane` and scatter complex `mat_values` into planar-SoA buffers
    /// `(slots_re, slots_im)` (`slots_re[slot * stride + lane]`, `slots_im[slot * stride + lane]`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= stride`, or `slots_re`/`slots_im` is shorter than `self.num_slots() * stride`;
    /// [`SolveError::OutOfRange`] on size overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index is out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_compressed_lane_complex(
        &self,
        pattern_slots: &[u32],
        mat_values: &[Complex<f64>],
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        lane: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        if pattern_slots.len() != mat_values.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern_slots.len(), 1),
                actual: (mat_values.len(), 1),
            });
        }

        if lane >= stride {
            return Err(SolveError::DimensionMismatch {
                expected: (stride, 1),
                actual: (lane + 1, 1),
            });
        }

        let need_slots = self
            .num_slots
            .checked_mul(stride)
            .ok_or(SolveError::OutOfRange)?;

        if slots_re.len() < need_slots || slots_im.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slots_re.len().min(slots_im.len()), 1),
            });
        }

        for s in 0..self.num_slots {
            let idx = s * stride + lane;
            slots_re[idx] = 0.0;
            slots_im[idx] = 0.0;
        }

        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;

            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }

            let idx = su * stride + lane;
            slots_re[idx] = val.re;
            slots_im[idx] = val.im;
        }

        Ok(())
    }

    /// Scatter a batch of complex compressed value slices into planar-SoA buffers `(slots_re, slots_im)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_values.len()`, any lane slice
    /// length differs from `pattern_slots.len()`, or `slots_re`/`slots_im` is too short;
    /// [`SolveError::OutOfRange`] on size overflow; or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index is out of range.
    pub fn scatter_compressed_batch_complex(
        &self,
        pattern_slots: &[u32],
        batch_values: &[&[Complex<f64>]],
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        stride: usize,
    ) -> Result<(), SolveError> {
        let batch_size = batch_values.len();

        if stride < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (stride, 1),
            });
        }

        for (lane, vals) in batch_values.iter().enumerate() {
            self.scatter_compressed_lane_complex(
                pattern_slots,
                vals,
                slots_re,
                slots_im,
                lane,
                stride,
            )?;
        }

        Ok(())
    }

    /// Permute planar-SoA complex RHS vectors `(rhs_orig_re, rhs_orig_im)` into pivoted order.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn permute_rhs_soa_complex(
        &self,
        rhs_orig_re: &[f64],
        rhs_orig_im: &[f64],
        rhs_piv_re: &mut [f64],
        rhs_piv_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.permute_rhs_soa(rhs_orig_re, rhs_piv_re, batch_size, stride)?;
        self.permute_rhs_soa(rhs_orig_im, rhs_piv_im, batch_size, stride)
    }

    /// Unpermute planar-SoA complex solutions `(sol_piv_re, sol_piv_im)` back into original order.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn unpermute_sol_soa_complex(
        &self,
        sol_piv_re: &[f64],
        sol_piv_im: &[f64],
        sol_orig_re: &mut [f64],
        sol_orig_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.unpermute_sol_soa(sol_piv_re, sol_orig_re, batch_size, stride)?;
        self.unpermute_sol_soa(sol_piv_im, sol_orig_im, batch_size, stride)
    }

    /// Permute planar-SoA complex RHS vectors into pivoted order for `op(A) x = b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn permute_rhs_soa_complex_trans(
        &self,
        mode: ConjTrans,
        rhs_orig_re: &[f64],
        rhs_orig_im: &[f64],
        rhs_piv_re: &mut [f64],
        rhs_piv_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.permute_rhs_soa_trans(mode, rhs_orig_re, rhs_piv_re, batch_size, stride)?;
        self.permute_rhs_soa_trans(mode, rhs_orig_im, rhs_piv_im, batch_size, stride)
    }

    /// Unpermute planar-SoA complex solutions back into original unknown order for `op(A) x = b`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `stride < batch_size` or any planar slice is
    /// shorter than `self.nrows() * stride`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn unpermute_sol_soa_complex_trans(
        &self,
        mode: ConjTrans,
        sol_piv_re: &[f64],
        sol_piv_im: &[f64],
        sol_orig_re: &mut [f64],
        sol_orig_im: &mut [f64],
        batch_size: usize,
        stride: usize,
    ) -> Result<(), SolveError> {
        self.unpermute_sol_soa_trans(mode, sol_piv_re, sol_orig_re, batch_size, stride)?;
        self.unpermute_sol_soa_trans(mode, sol_piv_im, sol_orig_im, batch_size, stride)
    }

    /// Zero and scatter one lane of `mat_values` into a zero-copy L1-slabbed `slots` buffer
    /// (`slab_idx * num_slots * SOA_SLAB_WIDTH + slot * SOA_SLAB_WIDTH + local_lane`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= batch_size`, or `slabs.len() < self.slab_slots_len(batch_size)`, or
    /// [`SolveError`] wrapping [`StructureError::PatternMismatch`] if a slot index is out of
    /// range.
    pub fn scatter_compressed_slab_lane(
        &self,
        pattern_slots: &[u32],
        mat_values: &[f64],
        slabs: &mut [f64],
        lane: usize,
        batch_size: usize,
    ) -> Result<(), SolveError> {
        if pattern_slots.len() != mat_values.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern_slots.len(), 1),
                actual: (mat_values.len(), 1),
            });
        }

        if lane >= batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (lane + 1, 1),
            });
        }

        let need = self.slab_slots_len(batch_size);

        if slabs.len() < need {
            return Err(SolveError::DimensionMismatch {
                expected: (need, 1),
                actual: (slabs.len(), 1),
            });
        }

        let slab_idx = lane / SOA_SLAB_WIDTH;
        let local_lane = lane % SOA_SLAB_WIDTH;
        let slab_base = slab_idx * self.num_slots * SOA_SLAB_WIDTH;

        for s in 0..self.num_slots {
            slabs[slab_base + s * SOA_SLAB_WIDTH + local_lane] = 0.0;
        }

        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;

            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }

            slabs[slab_base + su * SOA_SLAB_WIDTH + local_lane] = val;
        }

        Ok(())
    }

    /// Zero and scatter one complex lane into zero-copy L1-slabbed planar buffers
    /// `(slabs_re, slabs_im)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern_slots.len() != mat_values.len()`,
    /// `lane >= batch_size`, or `slabs_re`/`slabs_im` is shorter than
    /// `self.slab_slots_len(batch_size)`, or [`SolveError`] wrapping
    /// [`StructureError::PatternMismatch`] if a slot index is out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_compressed_slab_lane_complex(
        &self,
        pattern_slots: &[u32],
        mat_values: &[Complex<f64>],
        slabs_re: &mut [f64],
        slabs_im: &mut [f64],
        lane: usize,
        batch_size: usize,
    ) -> Result<(), SolveError> {
        if pattern_slots.len() != mat_values.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (pattern_slots.len(), 1),
                actual: (mat_values.len(), 1),
            });
        }

        if lane >= batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (lane + 1, 1),
            });
        }

        let need = self.slab_slots_len(batch_size);

        if slabs_re.len() < need || slabs_im.len() < need {
            return Err(SolveError::DimensionMismatch {
                expected: (need, 1),
                actual: (slabs_re.len().min(slabs_im.len()), 1),
            });
        }

        let slab_idx = lane / SOA_SLAB_WIDTH;
        let local_lane = lane % SOA_SLAB_WIDTH;
        let slab_base = slab_idx * self.num_slots * SOA_SLAB_WIDTH;

        for s in 0..self.num_slots {
            let idx = slab_base + s * SOA_SLAB_WIDTH + local_lane;
            slabs_re[idx] = 0.0;
            slabs_im[idx] = 0.0;
        }

        for (&slot, &val) in pattern_slots.iter().zip(mat_values.iter()) {
            let su = slot as usize;

            if su >= self.num_slots {
                return Err(StructureError::PatternMismatch.into());
            }

            let idx = slab_base + su * SOA_SLAB_WIDTH + local_lane;
            slabs_re[idx] = val.re;
            slabs_im[idx] = val.im;
        }

        Ok(())
    }
}
