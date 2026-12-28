//! Reusable VRAM-resident workspace and report types for [`HipBatchedDenseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

/// Summary report returned by [`HipBatchedDenseLu`] solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipBatchedDenseLuReport {
    /// Number of systems solved successfully (`ok_lanes[i] == true`).
    pub solved: usize,
    /// Number of systems that ran Zen 5 `FP64` iterative-refinement polish.
    pub polished: usize,
    /// Maximum componentwise backward error across all solved systems.
    pub max_backward_error: f64,
    /// `true` if GPU factorization ran on AMD HIP; `false` on CPU fallback.
    pub used_hip: bool,
    /// Resolved numeric precision executed on the GPU (or `Fp64` on CPU fallback).
    pub precision: HipGpuPrecision,
    /// Cumulative GPU elapsed milliseconds across flights, if measured.
    pub gpu_ms: Option<f32>,
}

/// Reusable VRAM-resident workspace for [`HipBatchedDenseLu`] keeping SoA matrices, RHS/solution
/// vectors, pivots, and status flags resident in GPU VRAM across repeated batched solves with
/// zero per-call `hipMalloc` and optional [`HipGraphExec`] caching.
pub struct HipBatchedDenseWorkspace {
    // Cached graph drops BEFORE captured device buffers.
    pub(super) cached_graph: Option<(usize, u64, HipGraphExec)>,
    pub(super) ctx: &'static HipContext,
    pub(super) pipes: &'static DenseLuPipelines,
    pub(super) flight: HipFlight,
    pub(super) n: usize,
    pub(super) capacity_lanes: usize,
    pub(super) stride: usize,
    pub(super) precision: HipGpuPrecision,
    pub(super) is_complex: bool,
    pub(super) mat_dev: HipBuffer,
    pub(super) rhs_dev: HipBuffer,
    pub(super) piv_dev: HipBuffer,
    pub(super) status_dev: HipBuffer,
    pub(super) mat_pin: PinnedHostBuffer,
    pub(super) rhs_pin: PinnedHostBuffer,
    pub(super) status_pin: PinnedHostBuffer,
}

impl std::fmt::Debug for HipBatchedDenseWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipBatchedDenseWorkspace")
            .field("n", &self.n)
            .field("capacity_lanes", &self.capacity_lanes)
            .field("stride", &self.stride)
            .field("precision", &self.precision)
            .field("is_complex", &self.is_complex)
            .field("cached_graph", &self.cached_graph.is_some())
            .finish()
    }
}

impl HipBatchedDenseWorkspace {
    /// Matrix order `n`.
    #[must_use]
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Maximum batch size allocated in this workspace.
    #[must_use]
    #[inline]
    pub fn capacity_lanes(&self) -> usize {
        self.capacity_lanes
    }

    /// SoA lane stride (`>= capacity_lanes`, rounded to a multiple of `32` for coalesced wave32 access).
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

    /// Return `true` when this workspace holds complex matrices/RHS.
    #[must_use]
    #[inline]
    pub fn is_complex(&self) -> bool {
        self.is_complex
    }

    /// Return `true` when a replayable [`HipGraphExec`] is currently cached for this workspace.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.cached_graph.is_some()
    }

    /// Borrow the VRAM-resident SoA matrix buffer (`mat[(r * n + c) * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn mat_buffer(&self) -> &HipBuffer {
        &self.mat_dev
    }

    /// Mutably borrow the VRAM-resident SoA matrix buffer.
    #[inline]
    pub fn mat_buffer_mut(&mut self) -> &mut HipBuffer {
        &mut self.mat_dev
    }

    /// Borrow the VRAM-resident SoA RHS/solution buffer (`rhs[r * stride + lane]`).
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

    /// Borrow the VRAM-resident SoA pivot buffer (`piv[r * stride + lane]`).
    #[must_use]
    #[inline]
    pub fn piv_buffer(&self) -> &HipBuffer {
        &self.piv_dev
    }

    /// Borrow the VRAM-resident per-lane status buffer (`1` = solved, `0` = singular).
    #[must_use]
    #[inline]
    pub fn status_buffer(&self) -> &HipBuffer {
        &self.status_dev
    }

    /// Borrow the dedicated [`HipFlight`] stream for this workspace.
    #[must_use]
    #[inline]
    pub fn flight(&self) -> &HipFlight {
        &self.flight
    }

    /// Pack and upload `batch_size` AoS real row-major `n x n` matrices and `n`-element RHS
    /// vectors from host `f64` slices into VRAM-resident SoA layout.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] on complex/size mismatch or [`HipError::ExecutionFailed`].
    pub fn upload_real_aos(
        &mut self,
        matrices: &[f64],
        rhs: &[f64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if self.is_complex || batch_size > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_real_aos type or capacity mismatch"
                    .into(),
            });
        }
        let nn = self.n * self.n;
        if matrices.len() < batch_size * nn || rhs.len() < batch_size * self.n {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_real_aos slice too small".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, false);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dm = self.mat_pin.as_mut_slice::<f32>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, &v) in src.iter().enumerate() {
                        dm[e * s + b] = v as f32;
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<f32>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, &v) in src.iter().enumerate() {
                        dr[r * s + b] = v as f32;
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dm = self.mat_pin.as_mut_slice::<[f32; 2]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, &v) in src.iter().enumerate() {
                        dm[e * s + b] = f64_to_ds(v);
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, &v) in src.iter().enumerate() {
                        dr[r * s + b] = f64_to_ds(v);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dm = self.mat_pin.as_mut_slice::<f64>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, &v) in src.iter().enumerate() {
                        dm[e * s + b] = v;
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<f64>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, &v) in src.iter().enumerate() {
                        dr[r * s + b] = v;
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Pinned and device buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.mat_pin, &mut self.mat_dev, nn * s * elem)?;
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download `batch_size` real solution vectors from VRAM-resident SoA `rhs_dev` into host AoS
    /// `f64` slice `rhs_out`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_real_rhs_aos(
        &mut self,
        rhs_out: &mut [f64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if self.is_complex
            || batch_size > self.capacity_lanes
            || rhs_out.len() < batch_size * self.n
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::download_real_rhs_aos invalid arguments".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, false);
        // SAFETY: Buffers are owned by `self` and synchronized before reading `self.rhs_pin`.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let sr = self.rhs_pin.as_slice::<f32>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        *d = f64::from(sr[r * s + b]);
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let sr = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        *d = ds_to_f64(sr[r * s + b]);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let sr = self.rhs_pin.as_slice::<f64>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        *d = sr[r * s + b];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Pack and upload `batch_size` AoS complex row-major `n x n` matrices and RHS vectors into
    /// VRAM-resident SoA layout.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn upload_complex_aos(
        &mut self,
        matrices: &[Complex64],
        rhs: &[Complex64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex || batch_size > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_complex_aos type or capacity mismatch"
                    .into(),
            });
        }
        let nn = self.n * self.n;
        if matrices.len() < batch_size * nn || rhs.len() < batch_size * self.n {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::upload_complex_aos slice too small".into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, true);
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let dm = self.mat_pin.as_mut_slice::<[f32; 2]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, v) in src.iter().enumerate() {
                        dm[e * s + b] = [v.re as f32, v.im as f32];
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, v) in src.iter().enumerate() {
                        dr[r * s + b] = [v.re as f32, v.im as f32];
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let dm = self.mat_pin.as_mut_slice::<[f32; 4]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, v) in src.iter().enumerate() {
                        dm[e * s + b] = c64_to_dsc(v.re, v.im);
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f32; 4]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, v) in src.iter().enumerate() {
                        dr[r * s + b] = c64_to_dsc(v.re, v.im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let dm = self.mat_pin.as_mut_slice::<[f64; 2]>(nn * s);
                for b in 0..batch_size {
                    let src = &matrices[b * nn..(b + 1) * nn];
                    for (e, v) in src.iter().enumerate() {
                        dm[e * s + b] = [v.re, v.im];
                    }
                }
                let dr = self.rhs_pin.as_mut_slice::<[f64; 2]>(self.n * s);
                for b in 0..batch_size {
                    let src = &rhs[b * self.n..(b + 1) * self.n];
                    for (r, v) in src.iter().enumerate() {
                        dr[r * s + b] = [v.re, v.im];
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        // SAFETY: Pinned and device buffers are owned by `self` and synchronized below.
        unsafe {
            self.flight
                .upload_async(&self.mat_pin, &mut self.mat_dev, nn * s * elem)?;
            self.flight
                .upload_async(&self.rhs_pin, &mut self.rhs_dev, self.n * s * elem)?;
        }
        self.flight.synchronize()
    }

    /// Download `batch_size` complex solution vectors from VRAM-resident SoA `rhs_dev` into host
    /// AoS `Complex64` slice `rhs_out`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_complex_rhs_aos(
        &mut self,
        rhs_out: &mut [Complex64],
        batch_size: usize,
    ) -> Result<(), HipError> {
        if !self.is_complex
            || batch_size > self.capacity_lanes
            || rhs_out.len() < batch_size * self.n
        {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::download_complex_rhs_aos invalid arguments"
                    .into(),
            });
        }
        if batch_size == 0 || self.n == 0 {
            return Ok(());
        }
        let s = self.stride;
        let elem = dense_elem_bytes(self.precision, true);
        // SAFETY: Buffers are owned by `self` and synchronized before reading `self.rhs_pin`.
        unsafe {
            self.flight
                .download_async(&self.rhs_dev, &mut self.rhs_pin, self.n * s * elem)?;
        }
        self.flight.synchronize()?;
        match self.precision {
            HipGpuPrecision::Fp32 => {
                let sr = self.rhs_pin.as_slice::<[f32; 2]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        let v = sr[r * s + b];
                        *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                    }
                }
            }
            HipGpuPrecision::DoubleSingle => {
                let sr = self.rhs_pin.as_slice::<[f32; 4]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        let (re, im) = dsc_to_c64(sr[r * s + b]);
                        *d = Complex64::new(re, im);
                    }
                }
            }
            HipGpuPrecision::Fp64 => {
                let sr = self.rhs_pin.as_slice::<[f64; 2]>(self.n * s);
                for b in 0..batch_size {
                    let dst = &mut rhs_out[b * self.n..(b + 1) * self.n];
                    for (r, d) in dst.iter_mut().enumerate() {
                        let v = sr[r * s + b];
                        *d = Complex64::new(v[0], v[1]);
                    }
                }
            }
            HipGpuPrecision::Auto => unreachable!(),
        }
        Ok(())
    }

    /// Download per-lane solve status flags into `ok_lanes` and return the number of solved lanes.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::InvalidArgument`] or [`HipError::ExecutionFailed`].
    pub fn download_status(&mut self, ok_lanes: &mut [bool]) -> Result<usize, HipError> {
        let count = ok_lanes.len();
        if count > self.capacity_lanes {
            return Err(HipError::InvalidArgument {
                message: "HipBatchedDenseWorkspace::download_status exceeds workspace capacity"
                    .into(),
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
        let mut solved = 0usize;
        for (dst, &st) in ok_lanes
            .iter_mut()
            .zip(self.status_pin.as_slice::<u32>(count))
        {
            let ok = st == 1;
            *dst = ok;
            solved += usize::from(ok);
        }
        Ok(solved)
    }
}
