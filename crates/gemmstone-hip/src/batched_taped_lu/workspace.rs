//! Execution report and reusable VRAM-resident workspace for [`super::HipBatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{
    HipBuffer, HipError, HipFlight, HipGraphExec, HipKernelArgs, PinnedHostBuffer, c64_to_dsc,
    ds_to_f64, dsc_to_c64, f64_to_ds,
};
use gemmstone_core::Complex64;

use crate::kernels::HipGpuPrecision;

use super::shaders::taped_elem_bytes;

/// Execution summary returned by [`HipBatchedTapedLu`](super::HipBatchedTapedLu) solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipBatchedTapedReport {
    /// Number of batch lanes whose pivots remained stable (`ok_lanes[t] == true`).
    pub stable_lanes: usize,
    /// `true` if the batch ran on AMD HIP GPU; `false` on CPU fallback.
    pub used_hip: bool,
    /// Resolved precision executed on the GPU (or `Fp64` on CPU fallback).
    pub precision: HipGpuPrecision,
    /// Maximum componentwise backward error when Zen 5 `FP64` polish was requested.
    pub max_backward_error: Option<f64>,
    /// Cumulative GPU elapsed milliseconds across flights, if measured.
    pub gpu_ms: Option<f32>,
}

/// Reusable VRAM-resident workspace for [`HipBatchedTapedLu`](super::HipBatchedTapedLu), keeping SoA factor `slots`, `rhs`,
/// and `status` buffers permanently resident in GPU VRAM across repeated Newton / Monte Carlo /
/// transient / AC iterations with zero per-call `hipMalloc` and automatic per-mode
/// [`HipGraphExec`] caching (`mode = 0` factor+solve, `mode = 1` factor-only, `mode = 2`
/// solve-only).
pub struct HipBatchedTapedWorkspace {
    // Cached graphs indexed by `mode` (0, 1, 2); MUST drop strictly BEFORE captured VRAM buffers.
    pub(super) cached_graphs: [Option<(usize, u64, HipGraphExec)>; 3],
    pub(super) kernel_args: HipKernelArgs,
    pub(super) flight: HipFlight,
    pub(super) n: usize,
    pub(super) num_slots: usize,
    pub(super) capacity_lanes: usize,
    pub(super) stride: usize,
    pub(super) precision: HipGpuPrecision,
    pub(super) is_complex: bool,
    pub(super) slots_dev: HipBuffer,
    pub(super) rhs_dev: HipBuffer,
    pub(super) status_dev: HipBuffer,
    pub(super) slots_pin: PinnedHostBuffer,
    pub(super) rhs_pin: PinnedHostBuffer,
    pub(super) status_pin: PinnedHostBuffer,
}

impl std::fmt::Debug for HipBatchedTapedWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedTapedWorkspace")
            .field("n", &self.n)
            .field("num_slots", &self.num_slots)
            .field("capacity_lanes", &self.capacity_lanes)
            .field("stride", &self.stride)
            .field("precision", &self.precision)
            .field("is_complex", &self.is_complex)
            .field("cached_graph", &self.is_using_hip_graph())
            .finish()
    }
}

impl HipBatchedTapedWorkspace {
    /// System dimension `n`.
    #[must_use]
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Number of sparse factor slots per lane.
    #[must_use]
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Maximum batch lanes allocated in this workspace.
    #[must_use]
    #[inline]
    pub fn capacity_lanes(&self) -> usize {
        self.capacity_lanes
    }

    /// SoA lane stride (`>= capacity_lanes`, aligned to `32` for coalesced `wave32` access).
    #[must_use]
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Resolved GPU precision stored in this workspace.
    #[must_use]
    #[inline]
    pub fn precision(&self) -> HipGpuPrecision {
        self.precision
    }

    /// Return `true` when this workspace holds complex slots and RHS vectors.
    #[must_use]
    #[inline]
    pub fn is_complex(&self) -> bool {
        self.is_complex
    }

    /// Return `true` when at least one replayable [`HipGraphExec`] is cached for this workspace.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.cached_graphs.iter().any(Option::is_some)
    }

    /// Borrow the VRAM-resident SoA factor-slot buffer (`slots[slot * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn slots_buffer(&self) -> &HipBuffer {
        &self.slots_dev
    }

    /// Mutably borrow the VRAM-resident SoA factor-slot buffer (e.g. for GPU MNA stamping kernels).
    #[inline]
    pub fn slots_buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.slots_dev
    }

    /// Borrow the VRAM-resident SoA RHS/solution buffer (`rhs[row * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn rhs_buffer(&self) -> &HipBuffer {
        &self.rhs_dev
    }

    /// Mutably borrow the VRAM-resident SoA RHS/solution buffer.
    #[inline]
    pub fn rhs_buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.rhs_dev
    }

    /// Borrow the VRAM-resident per-lane stability status buffer (`1` = stable, `0` = singular).
    #[must_use]
    #[inline]
    pub fn status_buffer(&self) -> &HipBuffer {
        &self.status_dev
    }

    /// Borrow the dedicated [`HipFlight`] owned by this workspace.
    #[must_use]
    #[inline]
    pub fn flight(&self) -> &HipFlight {
        &self.flight
    }

    /// Upload real SoA factor slots (`slots[slot * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_slots_f64(
        &mut self,
        slots: &[f64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || slots.len() < self.num_slots * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_slots_f64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.num_slots == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, false);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.slots_pin.as_mut_slice::<f32>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = v as f32;
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.slots_pin.as_mut_slice::<[f32; 2]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = f64_to_ds(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.slots_pin.as_mut_slice::<f64>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    dst[slot_i * s..slot_i * s + batch_size].copy_from_slice(
                        &slots[slot_i * host_stride..slot_i * host_stride + batch_size],
                    );
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight.upload_async(
                &self.slots_pin,
                &mut self.slots_dev,
                self.num_slots * s * elem,
            )?;
        }
        self.flight.synchronize()
    }

    /// Upload real SoA RHS vectors (`rhs[row * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_rhs_f64(
        &mut self,
        rhs: &[f64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_rhs_f64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, false);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.rhs_pin.as_mut_slice::<f32>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = v as f32;
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(src_row) {
                        *d = f64_to_ds(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.rhs_pin.as_mut_slice::<f64>(self.n * s);
                for r in 0..self.n {
                    dst[r * s..r * s + batch_size]
                        .copy_from_slice(&rhs[r * host_stride..r * host_stride + batch_size]);
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download real SoA solution vectors from VRAM into `rhs_out[row * host_stride + lane]`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_rhs_f64(
        &mut self,
        rhs_out: &mut [f64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs_out.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::download_rhs_f64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, false);
        // SAFETY: Buffers are owned by `self` and synchronized below before host reads.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let src = self.rhs_pin.as_slice::<f32>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = f64::from(v);
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let src = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = ds_to_f64(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let src = self.rhs_pin.as_slice::<f64>(self.n * s);
                for r in 0..self.n {
                    rhs_out[r * host_stride..r * host_stride + batch_size]
                        .copy_from_slice(&src[r * s..r * s + batch_size]);
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Upload complex SoA factor slots (`slots[slot * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_slots_c64(
        &mut self,
        slots: &[Complex64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || slots.len() < self.num_slots * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_slots_c64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.num_slots == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, true);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.slots_pin.as_mut_slice::<[f32; 2]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re as f32, v.im as f32];
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.slots_pin.as_mut_slice::<[f32; 4]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = c64_to_dsc(v.re, v.im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.slots_pin.as_mut_slice::<[f64; 2]>(self.num_slots * s);
                for slot_i in 0..self.num_slots {
                    let src_row = &slots[slot_i * host_stride..slot_i * host_stride + batch_size];
                    let dst_row = &mut dst[slot_i * s..slot_i * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re, v.im];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight.upload_async(
                &self.slots_pin,
                &mut self.slots_dev,
                self.num_slots * s * elem,
            )?;
        }
        self.flight.synchronize()
    }

    /// Upload complex SoA RHS vectors (`rhs[row * host_stride + lane]`) into VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_rhs_c64(
        &mut self,
        rhs: &[Complex64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::upload_rhs_c64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, true);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dst = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re as f32, v.im as f32];
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dst = self.rhs_pin.as_mut_slice::<[f32; 4]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = c64_to_dsc(v.re, v.im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dst = self.rhs_pin.as_mut_slice::<[f64; 2]>(self.n * s);
                for r in 0..self.n {
                    let src_row = &rhs[r * host_stride..r * host_stride + batch_size];
                    let dst_row = &mut dst[r * s..r * s + batch_size];
                    for (d, v) in dst_row.iter_mut().zip(src_row) {
                        *d = [v.re, v.im];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download complex SoA solution vectors from VRAM into `rhs_out[row * host_stride + lane]`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_rhs_c64(
        &mut self,
        rhs_out: &mut [Complex64],
        batch_size: usize,
        host_stride: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || host_stride < batch_size
            || rhs_out.len() < self.n * host_stride
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::download_rhs_c64 invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = taped_elem_bytes(self.precision, true);
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let src = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let src = self.rhs_pin.as_slice::<[f32; 4]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        let (re, im) = dsc_to_c64(v);
                        *d = Complex64::new(re, im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let src = self.rhs_pin.as_slice::<[f64; 2]>(self.n * s);
                for r in 0..self.n {
                    let dst_row = &mut rhs_out[r * host_stride..r * host_stride + batch_size];
                    for (d, &v) in dst_row.iter_mut().zip(&src[r * s..r * s + batch_size]) {
                        *d = Complex64::new(v[0], v[1]);
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Download per-lane pivot-stability flags into `ok_lanes` and return the count of stable lanes.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_status(&mut self, ok_lanes: &mut [bool]) -> Result<usize, HipError> {
        let count = ok_lanes.len();
        if count > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedTapedWorkspace::download_status exceeds capacity".into(),
            });
        }
        if count == 0 {
            return Ok(0);
        }
        // SAFETY: Buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .download_async(&self.status_dev, &mut self.status_pin, count * 4)?;
        }
        self.flight.synchronize()?;
        let mut stable = 0usize;
        for (dst, &st) in ok_lanes
            .iter_mut()
            .zip(self.status_pin.as_slice::<u32>(count))
        {
            let ok = st == 1;
            *dst = ok;
            stable += usize::from(ok);
        }
        Ok(stable)
    }
}
