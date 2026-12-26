//! Production `OnceLock`-cached Metal Shading Language (`MSL`) compute kernel library for:
//! - Coalesced `FP32` CSR sparse matrix-vector multiply (`csr_spmv_f32`) & fused residual (`csr_residual_f32`),
//! - Vector `axpby` (`vec_axpby_f32`) & tree-reduced dot product (`dot_reduce_f32`),
//! - Damped Jacobi / Chebyshev polynomial smoothers (`jacobi_chebyshev_smooth_f32`),
//! - Deterministic zero-atomic aggregation AMG restriction & prolongation (`amg_restrict_f32`, `amg_prolong_add_f32`),
//! - Extended-precision `float2` double-single (`~48`-bit mantissa, `< 1e-13` relative error vs `f64`)
//!   arithmetic & transcendentals (`DS_FLOAT2_MSL_HEADER`: `ds_add`, `ds_sub`, `ds_mul`, `ds_div`,
//!   `ds_sqrt`, `ds_exp`, `ds_log`) for GPU refinement.
//!
//! All embedded MSL uses explicit `metal::` prefixes and zero C++ headers so `rust_only` stays `2/2` green.
use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec,
    MetalError, MetalFlight, MetalPipeline, MetalPod, MtlSize, SharedMetalArena, SharedMetalBuffer,
};
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

const CORE_KERNELS_MSL_BODY: &str = r#"
struct CsrSpmvParams {
    uint n;
    float alpha;
    float beta;
    uint _pad;
};

struct AxpbyParams {
    uint n;
    float alpha;
    float beta;
    uint _pad;
};

struct SmoothParams {
    uint n;
    float omega;
    uint _pad0;
    uint _pad1;
};

kernel void csr_spmv_f32(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant CsrSpmvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    uint s = row_ptr[gid];
    uint e = row_ptr[gid + 1];
    float acc = 0.0f;
    for (uint k = s; k < e; ++k) {
        acc = metal::fma(values[k], x[col_idx[k]], acc);
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * acc;
    } else {
        y[gid] = metal::fma(p.alpha, acc, p.beta * y[gid]);
    }
}

kernel void csr_residual_f32(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device float* r_out [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    uint s = row_ptr[gid];
    uint e = row_ptr[gid + 1];
    float acc = 0.0f;
    for (uint k = s; k < e; ++k) {
        acc = metal::fma(values[k], x[col_idx[k]], acc);
    }
    r_out[gid] = b[gid] - acc;
}

kernel void vec_axpby_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant AxpbyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * x[gid];
    } else {
        y[gid] = metal::fma(p.alpha, x[gid], p.beta * y[gid]);
    }
}

kernel void dot_reduce_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    float v = (gid < n) ? (a[gid] * b[gid]) : 0.0f;
    smem[lid] = v;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint active = tg_size;
    while (active > 1) {
        uint half_active = active >> 1;
        uint odd = active & 1u;
        if (lid < half_active) {
            smem[lid] += smem[lid + half_active + odd];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        active = half_active + odd;
    }
    if (lid == 0) {
        partials[tg_id] = smem[0];
    }
}

kernel void amg_first_smooth_f32(
    device const float* inv_diag [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant SmoothParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    x_out[gid] = p.omega * inv_diag[gid] * b[gid];
}

kernel void jacobi_chebyshev_smooth_f32(
    device const uint* row_ptr [[buffer(0)]],
    device const uint* col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* inv_diag [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const float* x_in [[buffer(5)]],
    device float* x_out [[buffer(6)]],
    constant SmoothParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) {
        return;
    }
    uint s = row_ptr[gid];
    uint e = row_ptr[gid + 1];
    float ax = 0.0f;
    for (uint k = s; k < e; ++k) {
        ax = metal::fma(values[k], x_in[col_idx[k]], ax);
    }
    float res = b[gid] - ax;
    x_out[gid] = metal::fma(p.omega * inv_diag[gid], res, x_in[gid]);
}

kernel void amg_restrict_f32(
    device const uint* agg_ptr [[buffer(0)]],
    device const uint* agg_members [[buffer(1)]],
    device const float* r_fine [[buffer(2)]],
    device float* r_coarse [[buffer(3)]],
    constant uint& n_coarse [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_coarse) {
        return;
    }
    uint s = agg_ptr[gid];
    uint e = agg_ptr[gid + 1];
    float sum = 0.0f;
    for (uint k = s; k < e; ++k) {
        sum += r_fine[agg_members[k]];
    }
    r_coarse[gid] = sum;
}

kernel void amg_prolong_add_f32(
    device const uint* agg_of [[buffer(0)]],
    device const float* x_coarse [[buffer(1)]],
    device float* x_fine [[buffer(2)]],
    constant uint& n_fine [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_fine) {
        return;
    }
    x_fine[gid] += x_coarse[agg_of[gid]];
}

// Verification kernel exercising all ds_float2 primitives:
//   op 0: add, 1: sub, 2: mul, 3: div, 4: sqrt(a), 5: exp(a), 6: log(a)
kernel void ds_float2_eval_test(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& op [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count) {
        return;
    }
    float2 va = a[gid];
    float2 vb = b[gid];
    float2 res;
    if (op == 0) {
        res = ds_add(va, vb);
    } else if (op == 1) {
        res = ds_sub(va, vb);
    } else if (op == 2) {
        res = ds_mul(va, vb);
    } else if (op == 3) {
        res = ds_div(va, vb);
    } else if (op == 4) {
        res = ds_sqrt(va);
    } else if (op == 5) {
        res = ds_exp(va);
    } else {
        res = ds_log(va);
    }
    out[gid] = res;
}
"#;

/// Uniform parameters for the CSR matrix-vector product.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsrSpmvParams {
    /// Number of output entries.
    pub n: u32,
    /// Coefficient of the new product.
    pub alpha: f32,
    /// Coefficient of the previous output. Zero skips the read.
    pub beta: f32,
    /// Reserved for Metal layout compatibility. Set to zero.
    pub _pad: u32,
}

/// Uniform parameters for the update `y = alpha * x + beta * y`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxpbyParams {
    /// Number of output entries.
    pub n: u32,
    /// Coefficient of the new product.
    pub alpha: f32,
    /// Coefficient of the previous output. Zero skips the read.
    pub beta: f32,
    /// Reserved for Metal layout compatibility. Set to zero.
    pub _pad: u32,
}

/// Uniform parameters for one multigrid smoothing pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmoothParams {
    /// Number of output entries.
    pub n: u32,
    /// Relaxation weight for the diagonal correction.
    pub omega: f32,
    /// First reserved word. Set to zero.
    pub _pad0: u32,
    /// Second reserved word. Set to zero.
    pub _pad1: u32,
}

// SAFETY: Each repr(C) layout consists of exactly four initialized 32-bit
// integers or floats, with explicit padding fields and no implicit padding.
const _: () = {
    assert!(size_of::<CsrSpmvParams>() == 16);
    assert!(size_of::<AxpbyParams>() == 16);
    assert!(size_of::<SmoothParams>() == 16);
};
unsafe impl MetalPod for CsrSpmvParams {}
unsafe impl MetalPod for AxpbyParams {}
unsafe impl MetalPod for SmoothParams {}

/// `OnceLock`-cached compiled pipelines for the core MSL kernel library.
pub struct MetalCoreKernels {
    // Keep construction private. Safe dispatch must use the exact compiled kernels.
    csr_spmv_f32: Arc<MetalPipeline>,
    /// Compute the residual `b - A x` from CSR data.
    pub csr_residual_f32: Arc<MetalPipeline>,
    /// Combine two vectors with independent coefficients.
    pub vec_axpby_f32: Arc<MetalPipeline>,
    /// Reduce products to one partial sum per threadgroup.
    pub dot_reduce_f32: Arc<MetalPipeline>,
    /// Apply a first diagonal correction from a zero guess.
    pub amg_first_smooth_f32: Arc<MetalPipeline>,
    /// Apply a weighted diagonal correction to the current iterate.
    pub jacobi_chebyshev_smooth_f32: Arc<MetalPipeline>,
    /// Sum the fine residuals belonging to each coarse aggregate.
    pub amg_restrict_f32: Arc<MetalPipeline>,
    /// Add the coarse correction to the corresponding fine entries.
    pub amg_prolong_add_f32: Arc<MetalPipeline>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) ds_float2_eval_test: Arc<MetalPipeline>,
}

fn invalid_buffer() -> MetalError {
    MetalError::InvalidArgument {
        message: "incompatible Metal buffer sizes or sparse indices".into(),
    }
}

fn check_elements(buffer: &SharedMetalBuffer, n: usize) -> Result<(), MetalError> {
    if n > u32::MAX as usize || n > buffer.logical_bytes() / size_of::<u32>() {
        return Err(invalid_buffer());
    }
    Ok(())
}

/// Round `max_threads.min(256)` down to the largest power of two `<= max_threads`.
#[inline]
fn dot_reduce_threadgroup_size(max_threads: usize) -> usize {
    let capped = max_threads.min(256);
    if capped == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - capped.leading_zeros())
}

/// Validate a square `n x n` `u32`-indexed CSR matrix pattern before uploading or dispatching on GPU.
///
/// # Errors
///
/// Returns [`MetalError::InvalidArgument`] if `n >= u32::MAX as usize`, `rows.len() != n + 1`,
/// `rows[0] != 0`, `rows[n] as usize != cols.len()`, `cols.len() != values`, `rows` is not sorted,
/// or any column index is `>= n`.
pub fn validate_csr_u32(
    n: usize,
    rows: &[u32],
    cols: &[u32],
    values: usize,
) -> Result<(), MetalError> {
    if n >= u32::MAX as usize
        || rows.len() != n + 1
        || rows[0] != 0
        || rows[n] as usize != cols.len()
        || cols.len() != values
        || !rows.is_sorted()
        || cols.iter().any(|&col| col as usize >= n)
    {
        return Err(invalid_buffer());
    }
    Ok(())
}

/// Validated, exclusively owned Unified-Memory GPU buffers for one AMG fine-to-coarse grid level.
///
/// Immutable operator and aggregate index buffers (`row_ptr`, `col_idx`, `values`, `inv_diag`,
/// `agg_of`, `agg_ptr`, `agg_members`) are bounds-checked once at upload and kept private so safe
/// callers in `#![forbid(unsafe_code)]` sparse crates can run batched single-`MTLCommandBuffer`
/// downward and upward V-cycles soundly without `unsafe`.
pub struct ValidatedMetalAmgLevel {
    n_fine: usize,
    n_coarse: usize,
    row_ptr: SharedMetalBuffer,
    col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
    inv_diag: SharedMetalBuffer,
    agg_of: SharedMetalBuffer,
    agg_ptr: SharedMetalBuffer,
    agg_members: SharedMetalBuffer,
    rhs_buf: SharedMetalBuffer,
    x_buf: SharedMetalBuffer,
    x_tmp_buf: SharedMetalBuffer,
    res_buf: SharedMetalBuffer,
}

impl ValidatedMetalAmgLevel {
    /// Validate all CSR and aggregate indices and upload into `16 KiB`-page-aligned Unified Memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if the CSR pattern, level dimensions, `inv_diag`,
    /// or aggregate index arrays are invalid or out of bounds, or [`MetalError`] if shared buffer
    /// allocation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        ctx: &MetalContext,
        n_fine: usize,
        n_coarse: usize,
        row_ptr_host: &[u32],
        col_idx_host: &[u32],
        values_host: &[f32],
        inv_diag_host: &[f32],
        agg_of_host: &[u32],
        agg_ptr_host: &[u32],
        agg_members_host: &[u32],
    ) -> Result<Self, MetalError> {
        validate_csr_u32(n_fine, row_ptr_host, col_idx_host, values_host.len())?;
        if n_fine == 0
            || n_coarse == 0
            || n_coarse > n_fine
            || inv_diag_host.len() != n_fine
            || agg_of_host.len() != n_fine
            || agg_of_host.iter().any(|&c| c as usize >= n_coarse)
            || agg_ptr_host.len() != n_coarse + 1
            || agg_ptr_host[0] != 0
            || agg_ptr_host[n_coarse] as usize != n_fine
            || !agg_ptr_host.is_sorted()
            || agg_members_host.len() != n_fine
            || agg_members_host.iter().any(|&f| f as usize >= n_fine)
        {
            return Err(invalid_buffer());
        }

        let mut row_ptr = ctx.alloc_shared::<u32>(row_ptr_host.len())?;
        row_ptr
            .as_mut_slice::<u32>(row_ptr_host.len())
            .copy_from_slice(row_ptr_host);
        let mut col_idx = ctx.alloc_shared::<u32>(col_idx_host.len().max(1))?;
        if !col_idx_host.is_empty() {
            col_idx
                .as_mut_slice::<u32>(col_idx_host.len())
                .copy_from_slice(col_idx_host);
        }
        let mut values = ctx.alloc_shared::<f32>(values_host.len().max(1))?;
        if !values_host.is_empty() {
            values
                .as_mut_slice::<f32>(values_host.len())
                .copy_from_slice(values_host);
        }
        let mut inv_diag = ctx.alloc_shared::<f32>(n_fine)?;
        inv_diag
            .as_mut_slice::<f32>(n_fine)
            .copy_from_slice(inv_diag_host);
        let mut agg_of = ctx.alloc_shared::<u32>(n_fine)?;
        agg_of
            .as_mut_slice::<u32>(n_fine)
            .copy_from_slice(agg_of_host);
        let mut agg_ptr = ctx.alloc_shared::<u32>(agg_ptr_host.len())?;
        agg_ptr
            .as_mut_slice::<u32>(agg_ptr_host.len())
            .copy_from_slice(agg_ptr_host);
        let mut agg_members = ctx.alloc_shared::<u32>(n_fine)?;
        agg_members
            .as_mut_slice::<u32>(n_fine)
            .copy_from_slice(agg_members_host);

        let rhs_buf = ctx.alloc_shared::<f32>(n_fine)?;
        let x_buf = ctx.alloc_shared::<f32>(n_fine)?;
        let x_tmp_buf = ctx.alloc_shared::<f32>(n_fine)?;
        let res_buf = ctx.alloc_shared::<f32>(n_fine)?;

        Ok(Self {
            n_fine,
            n_coarse,
            row_ptr,
            col_idx,
            values,
            inv_diag,
            agg_of,
            agg_ptr,
            agg_members,
            rhs_buf,
            x_buf,
            x_tmp_buf,
            res_buf,
        })
    }

    /// Number of unknowns at this level.
    #[inline]
    pub fn n_fine(&self) -> usize {
        self.n_fine
    }

    /// Number of aggregates passed to the next coarser level.
    #[inline]
    pub fn n_coarse(&self) -> usize {
        self.n_coarse
    }

    /// Write `src` (`n_fine` elements) into this level's Unified-Memory RHS buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `src.len() != self.n_fine()`.
    pub fn write_rhs(&mut self, src: &[f32]) -> Result<(), MetalError> {
        if src.len() != self.n_fine {
            return Err(invalid_buffer());
        }
        self.rhs_buf
            .as_mut_slice::<f32>(self.n_fine)
            .copy_from_slice(src);
        Ok(())
    }

    /// Copy this level's Unified-Memory solution buffer (`n_fine` elements) into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `dst.len() != self.n_fine()`.
    pub fn read_x(&self, dst: &mut [f32]) -> Result<(), MetalError> {
        if dst.len() != self.n_fine {
            return Err(invalid_buffer());
        }
        dst.copy_from_slice(self.x_buf.as_slice::<f32>(self.n_fine));
        Ok(())
    }
}

struct MetalAmgLevelScratch {
    n_fine: usize,
    rhs_buf: SharedMetalBuffer,
    x_buf: SharedMetalBuffer,
    x_tmp_buf: SharedMetalBuffer,
    res_buf: SharedMetalBuffer,
}

/// Disjoint Unified-Memory V-cycle scratch slot enabling double-buffered ping-pong
/// [`MetalFlight`] execution across two concurrent AMG V-cycles sharing one immutable hierarchy.
pub struct MetalAmgSlot {
    level_scratch: Vec<MetalAmgLevelScratch>,
    coarse_rhs_buf: SharedMetalBuffer,
    coarse_x_buf: SharedMetalBuffer,
    coarse_n: usize,
}

impl MetalAmgSlot {
    /// Allocate a disjoint V-cycle working-buffer slot matching `levels`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `levels` is empty, or [`MetalError`] if
    /// Unified-Memory shared buffer allocation fails.
    pub fn allocate(
        ctx: &MetalContext,
        levels: &[ValidatedMetalAmgLevel],
    ) -> Result<Self, MetalError> {
        if levels.is_empty() {
            return Err(MetalError::InvalidArgument {
                message: "AMG slot requires at least one level".into(),
            });
        }

        let mut level_scratch = Vec::with_capacity(levels.len());
        for lvl in levels {
            let n_fine = lvl.n_fine;
            level_scratch.push(MetalAmgLevelScratch {
                n_fine,
                rhs_buf: ctx.alloc_shared::<f32>(n_fine)?,
                x_buf: ctx.alloc_shared::<f32>(n_fine)?,
                x_tmp_buf: ctx.alloc_shared::<f32>(n_fine)?,
                res_buf: ctx.alloc_shared::<f32>(n_fine)?,
            });
        }

        let coarse_n = levels.last().unwrap().n_coarse;
        let coarse_rhs_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        let coarse_x_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;

        Ok(Self {
            level_scratch,
            coarse_rhs_buf,
            coarse_x_buf,
            coarse_n,
        })
    }

    /// Dimension of the finest grid in this slot.
    #[inline]
    pub fn n_fine(&self) -> usize {
        self.level_scratch[0].n_fine
    }

    /// Dimension of the coarse CPU cutoff grid in this slot.
    #[inline]
    pub fn coarse_n(&self) -> usize {
        self.coarse_n
    }

    /// Write `src` (`self.n_fine()` elements) into the finest level's Unified-Memory RHS buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `src.len() != self.n_fine()`.
    pub fn write_rhs(&mut self, src: &[f32]) -> Result<(), MetalError> {
        let n = self.n_fine();
        if src.len() != n {
            return Err(invalid_buffer());
        }
        self.level_scratch[0]
            .rhs_buf
            .as_mut_slice::<f32>(n)
            .copy_from_slice(src);
        Ok(())
    }

    /// Borrow the finest level's Unified-Memory RHS buffer mutably for zero-copy host writes.
    #[inline]
    pub fn rhs_mut_slice(&mut self) -> &mut [f32] {
        let n = self.n_fine();
        self.level_scratch[0].rhs_buf.as_mut_slice::<f32>(n)
    }

    /// Copy the finest level's Unified-Memory solution buffer into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `dst.len() != self.n_fine()`.
    pub fn read_x(&self, dst: &mut [f32]) -> Result<(), MetalError> {
        let n = self.n_fine();
        if dst.len() != n {
            return Err(invalid_buffer());
        }
        dst.copy_from_slice(self.level_scratch[0].x_buf.as_slice::<f32>(n));
        Ok(())
    }

    /// Borrow the finest level's Unified-Memory solution buffer for zero-copy host reads.
    #[inline]
    pub fn x_slice(&self) -> &[f32] {
        let n = self.n_fine();
        self.level_scratch[0].x_buf.as_slice::<f32>(n)
    }

    /// Borrow the restricted coarse RHS vector directly from Unified Memory after downward pass.
    #[inline]
    pub fn coarse_rhs_slice(&self) -> &[f32] {
        self.coarse_rhs_buf.as_slice::<f32>(self.coarse_n)
    }

    /// Borrow the coarse solution vector mutably directly in Unified Memory before upward pass.
    #[inline]
    pub fn coarse_x_mut_slice(&mut self) -> &mut [f32] {
        self.coarse_x_buf.as_mut_slice::<f32>(self.coarse_n)
    }

    /// Borrow both coarse Unified-Memory buffers (`coarse_rhs`, `coarse_x`) disjointly without copying.
    #[inline]
    pub fn coarse_slices_mut(&mut self) -> (&[f32], &mut [f32]) {
        let nc = self.coarse_n;
        (
            self.coarse_rhs_buf.as_slice::<f32>(nc),
            self.coarse_x_buf.as_mut_slice::<f32>(nc),
        )
    }
}

/// Prepared multi-pass AMG downward or upward V-cycle ready for asynchronous [`MetalFlight`]
/// submission via [`Self::dispatch_async`].
///
/// Holds an exclusive borrow on its [`MetalAmgSlot`] and shared borrows on the validated
/// hierarchy levels until dropped, preventing CPU/GPU aliasing across overlapping flights.
pub struct MetalAmgAsyncBatch<'a> {
    ctx: &'static MetalContext,
    bufs: Vec<[MetalBufferBinding<'a>; 7]>,
    buf_lens: Vec<usize>,
    bytes: Vec<MetalBytesBinding<'a>>,
    meta: Vec<(&'static MetalPipeline, usize)>,
    _slot_guard: PhantomData<&'a mut MetalAmgSlot>,
}

impl MetalAmgAsyncBatch<'_> {
    /// Commit all prepared AMG passes asynchronously into one `MTLCommandBuffer`, returning a
    /// [`MetalFlight`] that exclusively borrows this batch until [`MetalFlight::wait`] or drop.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if asynchronous command buffer submission fails.
    pub fn dispatch_async(&mut self) -> Result<MetalFlight<'_>, MetalError> {
        let mut specs = Vec::with_capacity(self.meta.len());
        for idx in 0..self.meta.len() {
            let (pipe, threads) = self.meta[idx];
            let tg = pipe.recommended_1d_threadgroup(threads);
            specs.push(MetalDispatchSpec {
                pipeline: pipe,
                buffers: &self.bufs[idx][..self.buf_lens[idx]],
                bytes: &self.bytes[idx..idx + 1],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(threads),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: idx > 0,
            });
        }

        // SAFETY: `prepare_amg_*_vcycle_async` validated all level dimensions against `slot`,
        // `ValidatedMetalAmgLevel::upload` validated all CSR/aggregate indices, all operator
        // buffers are read-only, and `&mut self` (plus `_slot_guard`) enforces exclusive access
        // to every GPU-written buffer in `slot` until the returned `MetalFlight` completes.
        unsafe { self.ctx.dispatch_batch_async(&specs) }
    }
}

impl MetalCoreKernels {
    /// Return the globally compiled `OnceLock`-cached core Metal compute library.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if Metal is unavailable, or [`MetalError`] if
    /// compiling the core Metal shader pipelines fails.
    pub fn global() -> Result<&'static Self, MetalError> {
        static CORE: OnceLock<Result<MetalCoreKernels, MetalError>> = OnceLock::new();
        let Some(ctx) = MetalContext::global() else {
            return Err(MetalError::Unavailable);
        };
        let res = CORE.get_or_init(|| Self::compile(ctx));
        match res {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }

    fn compile(ctx: &MetalContext) -> Result<Self, MetalError> {
        let mut src =
            String::with_capacity(DS_FLOAT2_MSL_HEADER.len() + CORE_KERNELS_MSL_BODY.len() + 64);
        src.push_str("#include <metal_stdlib>\n");
        src.push_str(DS_FLOAT2_MSL_HEADER);
        src.push_str(CORE_KERNELS_MSL_BODY);
        let names = [
            "csr_spmv_f32",
            "csr_residual_f32",
            "vec_axpby_f32",
            "dot_reduce_f32",
            "amg_first_smooth_f32",
            "jacobi_chebyshev_smooth_f32",
            "amg_restrict_f32",
            "amg_prolong_add_f32",
            "ds_float2_eval_test",
        ];
        // Compile with `fast_math = false` so Knuth TwoSum / Dekker TwoProd keep exact IEEE-754 rounding.
        let mut pipes =
            ctx.compile_library_kernels_with_options("gemmstone_core_msl", &src, &names, false)?;
        let ds_float2_eval_test = pipes.pop().unwrap();
        let amg_prolong_add_f32 = pipes.pop().unwrap();
        let amg_restrict_f32 = pipes.pop().unwrap();
        let jacobi_chebyshev_smooth_f32 = pipes.pop().unwrap();
        let amg_first_smooth_f32 = pipes.pop().unwrap();
        let dot_reduce_f32 = pipes.pop().unwrap();
        let vec_axpby_f32 = pipes.pop().unwrap();
        let csr_residual_f32 = pipes.pop().unwrap();
        let csr_spmv_f32 = pipes.pop().unwrap();
        Ok(Self {
            csr_spmv_f32,
            csr_residual_f32,
            vec_axpby_f32,
            dot_reduce_f32,
            amg_first_smooth_f32,
            jacobi_chebyshev_smooth_f32,
            amg_restrict_f32,
            amg_prolong_add_f32,
            ds_float2_eval_test,
        })
    }

    /// Execute `y = alpha * A * x + beta * y` in `FP32` directly on Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if any buffer is too small or the CSR structure
    /// fails validation, or [`MetalError`] if GPU command execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn run_csr_spmv_f32(
        &self,
        ctx: &MetalContext,
        row_ptr: &SharedMetalBuffer,
        col_idx: &SharedMetalBuffer,
        values: &SharedMetalBuffer,
        x: &SharedMetalBuffer,
        y: &mut SharedMetalBuffer,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        check_elements(row_ptr, n.saturating_add(1))?;
        let rows = row_ptr.as_slice::<u32>(n + 1);
        let nnz = rows[n] as usize;
        check_elements(col_idx, nnz)?;
        check_elements(values, nnz)?;
        validate_csr_u32(n, rows, col_idx.as_slice::<u32>(nnz), nnz)?;
        // SAFETY: `validate_csr_u32` verified `row_ptr`, `col_idx`, and `values` for dimension `n`
        // above, and the buffers are shared-borrowed for the synchronous dispatch.
        unsafe {
            self.run_csr_spmv_f32_prevalidated(ctx, row_ptr, col_idx, values, x, y, n, alpha, beta)
        }
    }

    /// Pre-validated `O(1)` fast path for `y = alpha * A * x + beta * y` when `(row_ptr, col_idx,
    /// values)` were validated once at upload and kept private/immutable.
    ///
    /// # Safety
    /// `(row_ptr, col_idx, values)` must represent a valid `n x n` `u32` CSR matrix (as checked by
    /// [`validate_csr_u32`]) whose backing buffers hold at least `n + 1` row pointers and `nnz`
    /// column indices/values and are not mutated concurrently during dispatch.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "sparse"), allow(dead_code))]
    pub(crate) unsafe fn run_csr_spmv_f32_prevalidated(
        &self,
        ctx: &MetalContext,
        row_ptr: &SharedMetalBuffer,
        col_idx: &SharedMetalBuffer,
        values: &SharedMetalBuffer,
        x: &SharedMetalBuffer,
        y: &mut SharedMetalBuffer,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        check_elements(x, n)?;
        check_elements(y, n)?;
        let params = CsrSpmvParams {
            n: n as u32,
            alpha,
            beta,
            _pad: 0,
        };
        // SAFETY: Caller guarantees validated CSR buffers for dimension `n`, `x`/`y` hold at least
        // `n` elements, and `y` is exclusively borrowed through GPU completion.
        unsafe {
            ctx.dispatch_1d(
                &self.csr_spmv_f32,
                &[
                    MetalBufferBinding::new(0, row_ptr),
                    MetalBufferBinding::new(1, col_idx),
                    MetalBufferBinding::new(2, values),
                    MetalBufferBinding::new(3, x),
                    MetalBufferBinding::new(4, y),
                ],
                &[MetalBytesBinding::from_pod(5, &params)],
                n,
                0,
            )
        }
    }

    /// Execute `y = alpha * x + beta * y` in `FP32` directly on Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `x` or `y` holds fewer than `n` elements, or
    /// [`MetalError`] if GPU command execution fails.
    ///
    /// ```compile_fail
    /// use cauldrun_metal::{MetalContext, SharedMetalBuffer};
    /// use gemmstone_metal::MetalCoreKernels;
    /// fn alias(k: &MetalCoreKernels, ctx: &MetalContext, x: &SharedMetalBuffer, y: &mut SharedMetalBuffer) {
    ///     let live = y.as_slice::<f32>(1);
    ///     k.run_vec_axpby_f32(ctx, x, y, 1, 1., 0.).unwrap();
    ///     println!("{}", live[0]);
    /// }
    /// ```
    pub fn run_vec_axpby_f32(
        &self,
        ctx: &MetalContext,
        x: &SharedMetalBuffer,
        y: &mut SharedMetalBuffer,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        check_elements(x, n)?;
        check_elements(y, n)?;
        let params = AxpbyParams {
            n: n as u32,
            alpha,
            beta,
            _pad: 0,
        };
        // SAFETY: Both buffers hold n floats and y is exclusively borrowed through completion.
        unsafe {
            ctx.dispatch_1d(
                &self.vec_axpby_f32,
                &[MetalBufferBinding::new(0, x), MetalBufferBinding::new(1, y)],
                &[MetalBytesBinding::from_pod(2, &params)],
                n,
                0,
            )
        }
    }

    /// Execute a tree-reduced GPU `FP32` dot product accumulating partial sums in `FP64` on CPU
    /// (zero atomics, zero races), using a pooled [`SharedMetalArena`] buffer for partials.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `a` or `b` holds fewer than `n` elements or
    /// threadgroup sizing is zero, or [`MetalError`] if arena lease allocation or GPU command
    /// execution fails.
    pub fn run_dot_f32(
        &self,
        arena: &SharedMetalArena,
        a: &SharedMetalBuffer,
        b: &SharedMetalBuffer,
        n: usize,
    ) -> Result<f64, MetalError> {
        if n == 0 {
            return Ok(0.0);
        }
        check_elements(a, n)?;
        check_elements(b, n)?;
        let tg = dot_reduce_threadgroup_size(self.dot_reduce_f32.max_threads_per_threadgroup());
        if tg == 0 {
            return Err(MetalError::InvalidArgument {
                message: "dot_reduce_f32 pipeline reports zero max threads per threadgroup".into(),
            });
        }
        let num_groups = n.div_ceil(tg);
        let partials = arena.lease::<f32>(num_groups)?;
        let n_u32 = n as u32;
        let smem_bytes = (tg * std::mem::size_of::<f32>()).next_multiple_of(16);
        // SAFETY: The kernel bounds reads by n and writes one float per group to a private lease.
        unsafe {
            arena.context().execute_batch(&[MetalDispatchSpec {
                pipeline: &self.dot_reduce_f32,
                buffers: &[
                    MetalBufferBinding::new(0, a),
                    MetalBufferBinding::new(1, b),
                    MetalBufferBinding::new(2, &partials),
                ],
                bytes: &[MetalBytesBinding::from_pod(3, &n_u32)],
                threadgroup_mem: &[(0, smem_bytes)],
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(num_groups),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: false,
            }])
        }?;
        let mut sum = 0.0_f64;
        for &v in partials.as_slice::<f32>(num_groups) {
            sum += f64::from(v);
        }
        Ok(sum)
    }

    /// Encode and execute the entire downward AMG V-cycle across `levels` into one
    /// `MTLCommandBuffer` (pre-smoothing with `(omega_0, omega_1)`, fused residual, and
    /// zero-atomic restriction into the next level's `rhs_buf` or `coarse_rhs_buf`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `levels` is empty, consecutive level dimensions
    /// do not match, or `coarse_rhs_buf` is too small, or [`MetalError`] if GPU command execution
    /// fails.
    pub fn run_amg_downward_vcycle_f32(
        &self,
        ctx: &MetalContext,
        levels: &mut [ValidatedMetalAmgLevel],
        coarse_rhs_buf: &mut SharedMetalBuffer,
        omega_0: f32,
        omega_1: f32,
    ) -> Result<(), MetalError> {
        let level_omegas = vec![(omega_0, omega_1); levels.len()];
        self.run_amg_downward_vcycle_per_level_f32(ctx, levels, coarse_rhs_buf, &level_omegas)
    }

    /// Per-level Chebyshev smoother variant of [`Self::run_amg_downward_vcycle_f32`].
    pub(crate) fn run_amg_downward_vcycle_per_level_f32(
        &self,
        ctx: &MetalContext,
        levels: &mut [ValidatedMetalAmgLevel],
        coarse_rhs_buf: &mut SharedMetalBuffer,
        level_omegas: &[(f32, f32)],
    ) -> Result<(), MetalError> {
        let num_g = levels.len();
        if num_g == 0 {
            return Err(MetalError::InvalidArgument {
                message: "AMG downward V-cycle requires at least one level".into(),
            });
        }
        if level_omegas.len() != num_g {
            return Err(MetalError::InvalidArgument {
                message: "AMG downward V-cycle omega count must match level count".into(),
            });
        }
        for w in levels.windows(2) {
            if w[0].n_coarse != w[1].n_fine {
                return Err(invalid_buffer());
            }
        }
        check_elements(coarse_rhs_buf, levels[num_g - 1].n_coarse)?;

        let mut smooth_params_0 = Vec::with_capacity(num_g);
        let mut smooth_params_1 = Vec::with_capacity(num_g);
        let mut n_fine_u32 = Vec::with_capacity(num_g);
        let mut n_coarse_u32 = Vec::with_capacity(num_g);
        for (lvl, &(omega_0, omega_1)) in levels.iter().zip(level_omegas.iter()) {
            smooth_params_0.push(SmoothParams {
                n: lvl.n_fine as u32,
                omega: omega_0,
                _pad0: 0,
                _pad1: 0,
            });
            smooth_params_1.push(SmoothParams {
                n: lvl.n_fine as u32,
                omega: omega_1,
                _pad0: 0,
                _pad1: 0,
            });
            n_fine_u32.push(lvl.n_fine as u32);
            n_coarse_u32.push(lvl.n_coarse as u32);
        }

        let levels_ref: &[ValidatedMetalAmgLevel] = &*levels;
        let coarse_rhs_ref: &SharedMetalBuffer = &*coarse_rhs_buf;

        let mut down_bufs: Vec<[MetalBufferBinding<'_>; 7]> = Vec::with_capacity(num_g * 4);
        let mut down_buf_lens: Vec<usize> = Vec::with_capacity(num_g * 4);
        let mut down_bytes: Vec<MetalBytesBinding<'_>> = Vec::with_capacity(num_g * 4);
        let mut down_meta: Vec<(&MetalPipeline, usize)> = Vec::with_capacity(num_g * 4);

        for l in 0..num_g {
            let lvl = &levels_ref[l];
            let next_rhs = if l + 1 < num_g {
                &levels_ref[l + 1].rhs_buf
            } else {
                coarse_rhs_ref
            };

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.inv_diag),
                MetalBufferBinding::new(1, &lvl.rhs_buf),
                MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                MetalBufferBinding::new(2, &lvl.x_tmp_buf),
            ]);
            down_buf_lens.push(3);
            down_bytes.push(MetalBytesBinding::from_pod(3, &smooth_params_0[l]));
            down_meta.push((&self.amg_first_smooth_f32, lvl.n_fine));

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &lvl.inv_diag),
                MetalBufferBinding::new(4, &lvl.rhs_buf),
                MetalBufferBinding::new(5, &lvl.x_tmp_buf),
                MetalBufferBinding::new(6, &lvl.x_buf),
            ]);
            down_buf_lens.push(7);
            down_bytes.push(MetalBytesBinding::from_pod(7, &smooth_params_1[l]));
            down_meta.push((&self.jacobi_chebyshev_smooth_f32, lvl.n_fine));

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &lvl.x_buf),
                MetalBufferBinding::new(4, &lvl.rhs_buf),
                MetalBufferBinding::new(5, &lvl.res_buf),
                MetalBufferBinding::new(5, &lvl.res_buf),
            ]);
            down_buf_lens.push(6);
            down_bytes.push(MetalBytesBinding::from_pod(6, &n_fine_u32[l]));
            down_meta.push((&self.csr_residual_f32, lvl.n_fine));

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.agg_ptr),
                MetalBufferBinding::new(1, &lvl.agg_members),
                MetalBufferBinding::new(2, &lvl.res_buf),
                MetalBufferBinding::new(3, next_rhs),
                MetalBufferBinding::new(3, next_rhs),
                MetalBufferBinding::new(3, next_rhs),
                MetalBufferBinding::new(3, next_rhs),
            ]);
            down_buf_lens.push(4);
            down_bytes.push(MetalBytesBinding::from_pod(4, &n_coarse_u32[l]));
            down_meta.push((&self.amg_restrict_f32, lvl.n_coarse));
        }

        let mut specs = Vec::with_capacity(down_meta.len());
        for idx in 0..down_meta.len() {
            let (pipe, threads) = down_meta[idx];
            let tg = pipe.recommended_1d_threadgroup(threads);
            specs.push(MetalDispatchSpec {
                pipeline: pipe,
                buffers: &down_bufs[idx][..down_buf_lens[idx]],
                bytes: &down_bytes[idx..idx + 1],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(threads),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: idx > 0,
            });
        }
        // SAFETY: `ValidatedMetalAmgLevel::upload` validated all CSR and aggregate indices,
        // consecutive dimensions and `coarse_rhs_buf` size are checked above, and `&mut` borrows
        // on `levels` and `coarse_rhs_buf` guarantee exclusive access to every written buffer.
        unsafe { ctx.execute_batch(&specs) }
    }

    /// Encode and execute the entire upward AMG V-cycle across `levels` into one
    /// `MTLCommandBuffer` (prolongation from `coarse_x_buf` and reversed Chebyshev post-smoothing
    /// `(omega_1, omega_0)` for exact symmetric `B^{-1}`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `levels` is empty, consecutive level dimensions
    /// do not match, or `coarse_x_buf` is too small, or [`MetalError`] if GPU command execution
    /// fails.
    pub fn run_amg_upward_vcycle_f32(
        &self,
        ctx: &MetalContext,
        levels: &mut [ValidatedMetalAmgLevel],
        coarse_x_buf: &SharedMetalBuffer,
        omega_0: f32,
        omega_1: f32,
    ) -> Result<(), MetalError> {
        let level_omegas = vec![(omega_0, omega_1); levels.len()];
        self.run_amg_upward_vcycle_per_level_f32(ctx, levels, coarse_x_buf, &level_omegas)
    }

    /// Per-level Chebyshev smoother variant of [`Self::run_amg_upward_vcycle_f32`].
    pub(crate) fn run_amg_upward_vcycle_per_level_f32(
        &self,
        ctx: &MetalContext,
        levels: &mut [ValidatedMetalAmgLevel],
        coarse_x_buf: &SharedMetalBuffer,
        level_omegas: &[(f32, f32)],
    ) -> Result<(), MetalError> {
        let num_g = levels.len();
        if num_g == 0 {
            return Err(MetalError::InvalidArgument {
                message: "AMG upward V-cycle requires at least one level".into(),
            });
        }
        if level_omegas.len() != num_g {
            return Err(MetalError::InvalidArgument {
                message: "AMG upward V-cycle omega count must match level count".into(),
            });
        }
        for w in levels.windows(2) {
            if w[0].n_coarse != w[1].n_fine {
                return Err(invalid_buffer());
            }
        }
        check_elements(coarse_x_buf, levels[num_g - 1].n_coarse)?;

        let mut smooth_params_0 = Vec::with_capacity(num_g);
        let mut smooth_params_1 = Vec::with_capacity(num_g);
        let mut n_fine_u32 = Vec::with_capacity(num_g);
        for (lvl, &(omega_0, omega_1)) in levels.iter().zip(level_omegas.iter()) {
            smooth_params_0.push(SmoothParams {
                n: lvl.n_fine as u32,
                omega: omega_0,
                _pad0: 0,
                _pad1: 0,
            });
            smooth_params_1.push(SmoothParams {
                n: lvl.n_fine as u32,
                omega: omega_1,
                _pad0: 0,
                _pad1: 0,
            });
            n_fine_u32.push(lvl.n_fine as u32);
        }

        let levels_ref: &[ValidatedMetalAmgLevel] = &*levels;

        let mut up_bufs: Vec<[MetalBufferBinding<'_>; 7]> = Vec::with_capacity(num_g * 3);
        let mut up_buf_lens: Vec<usize> = Vec::with_capacity(num_g * 3);
        let mut up_bytes: Vec<MetalBytesBinding<'_>> = Vec::with_capacity(num_g * 3);
        let mut up_meta: Vec<(&MetalPipeline, usize)> = Vec::with_capacity(num_g * 3);

        for l in (0..num_g).rev() {
            let lvl = &levels_ref[l];
            let cx = if l + 1 < num_g {
                &levels_ref[l + 1].x_buf
            } else {
                coarse_x_buf
            };

            up_bufs.push([
                MetalBufferBinding::new(0, &lvl.agg_of),
                MetalBufferBinding::new(1, cx),
                MetalBufferBinding::new(2, &lvl.x_buf),
                MetalBufferBinding::new(2, &lvl.x_buf),
                MetalBufferBinding::new(2, &lvl.x_buf),
                MetalBufferBinding::new(2, &lvl.x_buf),
                MetalBufferBinding::new(2, &lvl.x_buf),
            ]);
            up_buf_lens.push(3);
            up_bytes.push(MetalBytesBinding::from_pod(3, &n_fine_u32[l]));
            up_meta.push((&self.amg_prolong_add_f32, lvl.n_fine));

            up_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &lvl.inv_diag),
                MetalBufferBinding::new(4, &lvl.rhs_buf),
                MetalBufferBinding::new(5, &lvl.x_buf),
                MetalBufferBinding::new(6, &lvl.x_tmp_buf),
            ]);
            up_buf_lens.push(7);
            up_bytes.push(MetalBytesBinding::from_pod(7, &smooth_params_1[l]));
            up_meta.push((&self.jacobi_chebyshev_smooth_f32, lvl.n_fine));

            up_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &lvl.inv_diag),
                MetalBufferBinding::new(4, &lvl.rhs_buf),
                MetalBufferBinding::new(5, &lvl.x_tmp_buf),
                MetalBufferBinding::new(6, &lvl.x_buf),
            ]);
            up_buf_lens.push(7);
            up_bytes.push(MetalBytesBinding::from_pod(7, &smooth_params_0[l]));
            up_meta.push((&self.jacobi_chebyshev_smooth_f32, lvl.n_fine));
        }

        let mut specs = Vec::with_capacity(up_meta.len());
        for idx in 0..up_meta.len() {
            let (pipe, threads) = up_meta[idx];
            let tg = pipe.recommended_1d_threadgroup(threads);
            specs.push(MetalDispatchSpec {
                pipeline: pipe,
                buffers: &up_bufs[idx][..up_buf_lens[idx]],
                bytes: &up_bytes[idx..idx + 1],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(threads),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: idx > 0,
            });
        }
        // SAFETY: `ValidatedMetalAmgLevel::upload` validated all CSR and aggregate indices,
        // consecutive dimensions and `coarse_x_buf` size are checked above, and `&mut levels`
        // guarantees exclusive access to every written level buffer.
        unsafe { ctx.execute_batch(&specs) }
    }

    /// Prepare an asynchronous downward AMG V-cycle across immutable `levels` writing exclusively
    /// into disjoint `slot` buffers.
    ///
    /// Call [`MetalAmgAsyncBatch::dispatch_async`] on the returned batch to obtain a
    /// [`MetalFlight`] that can run concurrently alongside CPU work or a second [`MetalAmgSlot`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `levels` is empty, `slot` dimensions do not
    /// match `levels`, or parameter slice lengths differ from `levels.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_amg_downward_vcycle_async<'a>(
        &'static self,
        ctx: &'static MetalContext,
        levels: &'a [ValidatedMetalAmgLevel],
        slot: &'a mut MetalAmgSlot,
        smooth_params_0: &'a [SmoothParams],
        smooth_params_1: &'a [SmoothParams],
        n_fine_u32: &'a [u32],
        n_coarse_u32: &'a [u32],
    ) -> Result<MetalAmgAsyncBatch<'a>, MetalError> {
        let num_g = levels.len();
        if num_g == 0 {
            return Err(MetalError::InvalidArgument {
                message: "AMG downward V-cycle requires at least one level".into(),
            });
        }
        if slot.level_scratch.len() != num_g
            || smooth_params_0.len() != num_g
            || smooth_params_1.len() != num_g
            || n_fine_u32.len() != num_g
            || n_coarse_u32.len() != num_g
        {
            return Err(invalid_buffer());
        }

        for l in 0..num_g {
            if slot.level_scratch[l].n_fine != levels[l].n_fine {
                return Err(invalid_buffer());
            }
            if l + 1 < num_g && levels[l].n_coarse != levels[l + 1].n_fine {
                return Err(invalid_buffer());
            }
        }
        if slot.coarse_n != levels[num_g - 1].n_coarse {
            return Err(invalid_buffer());
        }

        let slot_ref: &'a MetalAmgSlot = &*slot;
        let mut down_bufs: Vec<[MetalBufferBinding<'a>; 7]> = Vec::with_capacity(num_g * 4);
        let mut down_buf_lens: Vec<usize> = Vec::with_capacity(num_g * 4);
        let mut down_bytes: Vec<MetalBytesBinding<'a>> = Vec::with_capacity(num_g * 4);
        let mut down_meta: Vec<(&'static MetalPipeline, usize)> = Vec::with_capacity(num_g * 4);

        for l in 0..num_g {
            let lvl = &levels[l];
            let sc = &slot_ref.level_scratch[l];
            let next_rhs = if l + 1 < num_g {
                &slot_ref.level_scratch[l + 1].rhs_buf
            } else {
                &slot_ref.coarse_rhs_buf
            };

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.inv_diag),
                MetalBufferBinding::new(1, &sc.rhs_buf),
                MetalBufferBinding::new(2, &sc.x_tmp_buf),
                MetalBufferBinding::new(2, &sc.x_tmp_buf),
                MetalBufferBinding::new(2, &sc.x_tmp_buf),
                MetalBufferBinding::new(2, &sc.x_tmp_buf),
                MetalBufferBinding::new(2, &sc.x_tmp_buf),
            ]);
            down_buf_lens.push(3);
            down_bytes.push(MetalBytesBinding::from_pod(3, &smooth_params_0[l]));
            down_meta.push((&self.amg_first_smooth_f32, lvl.n_fine));

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &lvl.inv_diag),
                MetalBufferBinding::new(4, &sc.rhs_buf),
                MetalBufferBinding::new(5, &sc.x_tmp_buf),
                MetalBufferBinding::new(6, &sc.x_buf),
            ]);
            down_buf_lens.push(7);
            down_bytes.push(MetalBytesBinding::from_pod(7, &smooth_params_1[l]));
            down_meta.push((&self.jacobi_chebyshev_smooth_f32, lvl.n_fine));

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &sc.x_buf),
                MetalBufferBinding::new(4, &sc.rhs_buf),
                MetalBufferBinding::new(5, &sc.res_buf),
                MetalBufferBinding::new(5, &sc.res_buf),
            ]);
            down_buf_lens.push(6);
            down_bytes.push(MetalBytesBinding::from_pod(6, &n_fine_u32[l]));
            down_meta.push((&self.csr_residual_f32, lvl.n_fine));

            down_bufs.push([
                MetalBufferBinding::new(0, &lvl.agg_ptr),
                MetalBufferBinding::new(1, &lvl.agg_members),
                MetalBufferBinding::new(2, &sc.res_buf),
                MetalBufferBinding::new(3, next_rhs),
                MetalBufferBinding::new(3, next_rhs),
                MetalBufferBinding::new(3, next_rhs),
                MetalBufferBinding::new(3, next_rhs),
            ]);
            down_buf_lens.push(4);
            down_bytes.push(MetalBytesBinding::from_pod(4, &n_coarse_u32[l]));
            down_meta.push((&self.amg_restrict_f32, lvl.n_coarse));
        }

        Ok(MetalAmgAsyncBatch {
            ctx,
            bufs: down_bufs,
            buf_lens: down_buf_lens,
            bytes: down_bytes,
            meta: down_meta,
            _slot_guard: PhantomData,
        })
    }

    /// Prepare an asynchronous upward AMG V-cycle across immutable `levels` writing exclusively
    /// into disjoint `slot` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `levels` is empty, `slot` dimensions do not
    /// match `levels`, or parameter slice lengths differ from `levels.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_amg_upward_vcycle_async<'a>(
        &'static self,
        ctx: &'static MetalContext,
        levels: &'a [ValidatedMetalAmgLevel],
        slot: &'a mut MetalAmgSlot,
        smooth_params_0: &'a [SmoothParams],
        smooth_params_1: &'a [SmoothParams],
        n_fine_u32: &'a [u32],
    ) -> Result<MetalAmgAsyncBatch<'a>, MetalError> {
        let num_g = levels.len();
        if num_g == 0 {
            return Err(MetalError::InvalidArgument {
                message: "AMG upward V-cycle requires at least one level".into(),
            });
        }
        if slot.level_scratch.len() != num_g
            || smooth_params_0.len() != num_g
            || smooth_params_1.len() != num_g
            || n_fine_u32.len() != num_g
        {
            return Err(invalid_buffer());
        }

        for l in 0..num_g {
            if slot.level_scratch[l].n_fine != levels[l].n_fine {
                return Err(invalid_buffer());
            }
            if l + 1 < num_g && levels[l].n_coarse != levels[l + 1].n_fine {
                return Err(invalid_buffer());
            }
        }
        if slot.coarse_n != levels[num_g - 1].n_coarse {
            return Err(invalid_buffer());
        }

        let slot_ref: &'a MetalAmgSlot = &*slot;
        let mut up_bufs: Vec<[MetalBufferBinding<'a>; 7]> = Vec::with_capacity(num_g * 3);
        let mut up_buf_lens: Vec<usize> = Vec::with_capacity(num_g * 3);
        let mut up_bytes: Vec<MetalBytesBinding<'a>> = Vec::with_capacity(num_g * 3);
        let mut up_meta: Vec<(&'static MetalPipeline, usize)> = Vec::with_capacity(num_g * 3);

        for l in (0..num_g).rev() {
            let lvl = &levels[l];
            let sc = &slot_ref.level_scratch[l];
            let cx = if l + 1 < num_g {
                &slot_ref.level_scratch[l + 1].x_buf
            } else {
                &slot_ref.coarse_x_buf
            };

            up_bufs.push([
                MetalBufferBinding::new(0, &lvl.agg_of),
                MetalBufferBinding::new(1, cx),
                MetalBufferBinding::new(2, &sc.x_buf),
                MetalBufferBinding::new(2, &sc.x_buf),
                MetalBufferBinding::new(2, &sc.x_buf),
                MetalBufferBinding::new(2, &sc.x_buf),
                MetalBufferBinding::new(2, &sc.x_buf),
            ]);
            up_buf_lens.push(3);
            up_bytes.push(MetalBytesBinding::from_pod(3, &n_fine_u32[l]));
            up_meta.push((&self.amg_prolong_add_f32, lvl.n_fine));

            up_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &lvl.inv_diag),
                MetalBufferBinding::new(4, &sc.rhs_buf),
                MetalBufferBinding::new(5, &sc.x_buf),
                MetalBufferBinding::new(6, &sc.x_tmp_buf),
            ]);
            up_buf_lens.push(7);
            up_bytes.push(MetalBytesBinding::from_pod(7, &smooth_params_1[l]));
            up_meta.push((&self.jacobi_chebyshev_smooth_f32, lvl.n_fine));

            up_bufs.push([
                MetalBufferBinding::new(0, &lvl.row_ptr),
                MetalBufferBinding::new(1, &lvl.col_idx),
                MetalBufferBinding::new(2, &lvl.values),
                MetalBufferBinding::new(3, &lvl.inv_diag),
                MetalBufferBinding::new(4, &sc.rhs_buf),
                MetalBufferBinding::new(5, &sc.x_tmp_buf),
                MetalBufferBinding::new(6, &sc.x_buf),
            ]);
            up_buf_lens.push(7);
            up_bytes.push(MetalBytesBinding::from_pod(7, &smooth_params_0[l]));
            up_meta.push((&self.jacobi_chebyshev_smooth_f32, lvl.n_fine));
        }

        Ok(MetalAmgAsyncBatch {
            ctx,
            bufs: up_bufs,
            buf_lens: up_buf_lens,
            bytes: up_bytes,
            meta: up_meta,
            _slot_guard: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cauldrun_metal::{checked_f64_to_ds, ds_to_f64, f64_to_ds};

    #[test]
    fn double_single_split_handles_range_and_special_values() {
        let pi = std::f64::consts::PI;
        let approx = ds_to_f64(checked_f64_to_ds(pi).unwrap());
        assert!((approx - pi).abs() < 1e-14);
        for sign in [1.0, -1.0] {
            for value in [sign * f64::INFINITY, sign * 1e40] {
                assert!(checked_f64_to_ds(value).is_none());
                assert_eq!(ds_to_f64(f64_to_ds(value)), sign * f64::INFINITY);
            }
            assert!(checked_f64_to_ds(sign * 1e-60).is_none());
            assert_eq!(
                ds_to_f64(f64_to_ds(sign * 1e-60)).to_bits(),
                (sign * 0.0).to_bits()
            );
            assert_eq!(
                ds_to_f64(checked_f64_to_ds(sign * 0.0).unwrap()).to_bits(),
                (sign * 0.0).to_bits()
            );
        }
        assert!(checked_f64_to_ds(f64::NAN).is_none());
        assert!(ds_to_f64(f64_to_ds(f64::NAN)).is_nan());
    }

    #[test]
    fn validate_metal_sparse_indices_before_dispatch() {
        assert!(validate_csr_u32(2, &[0, 1, 2], &[0, 1], 2).is_ok());
        assert!(validate_csr_u32(2, &[0, 1, 2], &[0, 2], 2).is_err());
        assert!(validate_csr_u32(2, &[0, 3, 2], &[0, 1], 2).is_err());
        assert!(validate_csr_u32(2, &[0, 1, 2], &[0, 1], 1).is_err());
    }

    #[test]
    fn shared_arena_zero_alloc_across_100_dispatches() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
        let arena = SharedMetalArena::new(ctx);
        let n = 4096usize;

        for iter in 0..105 {
            let mut x = arena.lease::<f32>(n).expect("lease x");
            let mut y = arena.lease::<f32>(n).expect("lease y");
            if iter == 0 {
                for (i, s) in x.as_mut_slice::<f32>(n).iter_mut().enumerate() {
                    *s = (i as f32) * 0.01 + 1.0;
                }
            }
            for s in y.as_mut_slice::<f32>(n).iter_mut() {
                *s = 2.0;
            }
            kernels
                .run_vec_axpby_f32(ctx, &x, &mut y, n, 3.0, 0.5)
                .expect("vec_axpby_f32");
            let got = y.as_slice::<f32>(n)[100];
            let exp = 3.0 * (100.0 * 0.01 + 1.0) + 0.5 * 2.0;
            if iter == 0 {
                assert!((got - exp).abs() < 1e-5);
            }
        }
        let st = arena.stats();
        assert_eq!(
            st.total_allocations, 2,
            "expected exactly 2 pooled MTLBuffers across 105 dispatches, got {st:?}"
        );
        assert!(
            st.total_reuses >= 200,
            "expected >= 200 zero-alloc buffer reuses, got {st:?}"
        );
    }

    #[test]
    fn ds_float2_math_matches_rust_f64_within_1e13() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
        let arena = SharedMetalArena::new(ctx);
        let n = 256usize;
        let mut a_buf = arena.lease::<[f32; 2]>(n).expect("a_buf");
        let mut b_buf = arena.lease::<[f32; 2]>(n).expect("b_buf");
        let out_buf = arena.lease::<[f32; 2]>(n).expect("out_buf");

        let mut a_f64 = Vec::with_capacity(n);
        let mut b_f64 = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) / ((n - 1) as f64);
            let va = 0.05 + 40.0 * t; // positive domain for sqrt & log; also tests exp
            let vb = 1.2345678901234e-2 + 7.5 * (1.0 - t);
            a_f64.push(va);
            b_f64.push(vb);
            a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
            b_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(vb);
        }

        let count_u32 = n as u32;
        for (op, name) in [
            (0u32, "ds_add"),
            (1u32, "ds_sub"),
            (2u32, "ds_mul"),
            (3u32, "ds_div"),
            (4u32, "ds_sqrt"),
            (5u32, "ds_exp"),
            (6u32, "ds_log"),
        ] {
            if op == 5 {
                // Test ds_exp over full SPICE range [-40, +40] (staying inside float32 normal range)
                for (i, input) in a_f64.iter_mut().enumerate() {
                    let t = (i as f64) / ((n - 1) as f64);
                    let va = if i == n - 1 { 88.5 } else { -40.0 + 80.0 * t };
                    *input = va;
                    a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
                }
            } else if op == 6 {
                for (i, input) in a_f64.iter_mut().enumerate() {
                    let t = (i as f64) / ((n - 1) as f64);
                    let va = match i {
                        0 => 2.0_f64.powi(127),
                        1 => f64::from(f32::MAX),
                        2 => f64::from(f32::MIN_POSITIVE),
                        3 => 1.0 + 2.0_f64.powi(-30),
                        4 => 1.0 - 2.0_f64.powi(-30),
                        _ => 10.0_f64.powf(-10.0 + 20.0 * t),
                    };
                    *input = va;
                    a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
                }
            }
            // SAFETY: The two inputs and private output each hold n float2 elements.
            unsafe {
                ctx.dispatch_1d(
                    &kernels.ds_float2_eval_test,
                    &[
                        MetalBufferBinding::new(0, &a_buf),
                        MetalBufferBinding::new(1, &b_buf),
                        MetalBufferBinding::new(2, &out_buf),
                    ],
                    &[
                        MetalBytesBinding::from_pod(3, &count_u32),
                        MetalBytesBinding::from_pod(4, &op),
                    ],
                    n,
                    0,
                )
            }
            .expect("dispatch ds_float2_eval_test");

            let out_s = out_buf.as_slice::<[f32; 2]>(n);
            let a_s = a_buf.as_slice::<[f32; 2]>(n);
            let b_s = b_buf.as_slice::<[f32; 2]>(n);
            let mut max_rel = 0.0_f64;
            for i in 0..n {
                let got = ds_to_f64(out_s[i]);
                // Reference evaluated in exact FP64 on the exact 48-bit DS input pair
                // (avoids conflating 48-bit input quantization under near-equal `a - b` cancellation).
                let xa = ds_to_f64(a_s[i]);
                let xb = ds_to_f64(b_s[i]);
                let want = match op {
                    0 => xa + xb,
                    1 => xa - xb,
                    2 => xa * xb,
                    3 => xa / xb,
                    4 => xa.sqrt(),
                    5 => xa.exp(),
                    _ => xa.ln(),
                };
                let rel = (got - want).abs() / want.abs().max(1e-30);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 1e-13,
                    "{name}[{i}] (a={xa:.15e}): got={got:.15e} want={want:.15e} rel={rel:.3e}",
                );
            }
            eprintln!("{name}: max_rel vs FP64 = {max_rel:.3e}");
            assert!(max_rel < 1e-13);
        }
    }

    #[test]
    fn csr_spmv_and_dot_reduce_match_cpu_f64() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
        let arena = SharedMetalArena::new(ctx);
        let n = 2048usize;
        // 1D tridiagonal Laplacian CSR
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(3 * n);
        let mut vals = Vec::with_capacity(3 * n);
        row_ptr.push(0u32);
        for r in 0..n {
            if r > 0 {
                col_idx.push((r - 1) as u32);
                vals.push(-1.0_f32);
            }
            col_idx.push(r as u32);
            vals.push(2.5_f32);
            if r + 1 < n {
                col_idx.push((r + 1) as u32);
                vals.push(-1.0_f32);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let mut rp_b = arena.lease::<u32>(row_ptr.len()).unwrap();
        let mut ci_b = arena.lease::<u32>(col_idx.len()).unwrap();
        let mut va_b = arena.lease::<f32>(vals.len()).unwrap();
        let mut x_b = arena.lease::<f32>(n).unwrap();
        let mut y_b = arena.lease::<f32>(n).unwrap();
        rp_b.as_mut_slice::<u32>(row_ptr.len())
            .copy_from_slice(&row_ptr);
        ci_b.as_mut_slice::<u32>(col_idx.len())
            .copy_from_slice(&col_idx);
        va_b.as_mut_slice::<f32>(vals.len()).copy_from_slice(&vals);
        for (i, s) in x_b.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *s = ((i as f32) * 0.017).sin();
        }
        kernels
            .run_csr_spmv_f32(ctx, &rp_b, &ci_b, &va_b, &x_b, &mut y_b, n, 1.0, 0.0)
            .unwrap();
        let xs = x_b.as_slice::<f32>(n);
        let ys = y_b.as_slice::<f32>(n);
        let mut cpu_dot = 0.0_f64;
        for r in 0..n {
            let mut acc = 0.0_f64;
            for k in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                acc += f64::from(vals[k]) * f64::from(xs[col_idx[k] as usize]);
            }
            assert!((f64::from(ys[r]) - acc).abs() < 1e-5);
            cpu_dot += f64::from(xs[r]) * f64::from(ys[r]);
        }
        let gpu_dot = kernels.run_dot_f32(&arena, &x_b, &y_b, n).unwrap();
        assert!(
            (gpu_dot - cpu_dot).abs() / cpu_dot.abs().max(1.0) < 1e-5,
            "dot mismatch: gpu={gpu_dot} cpu={cpu_dot}"
        );
    }

    #[test]
    fn dot_reduce_threadgroup_size_rounds_down_to_power_of_two() {
        assert_eq!(dot_reduce_threadgroup_size(0), 0);
        assert_eq!(dot_reduce_threadgroup_size(1), 1);
        assert_eq!(dot_reduce_threadgroup_size(3), 2);
        assert_eq!(dot_reduce_threadgroup_size(24), 16);
        assert_eq!(dot_reduce_threadgroup_size(32), 32);
        assert_eq!(dot_reduce_threadgroup_size(96), 64);
        assert_eq!(dot_reduce_threadgroup_size(192), 128);
        assert_eq!(dot_reduce_threadgroup_size(255), 128);
        assert_eq!(dot_reduce_threadgroup_size(256), 256);
        assert_eq!(dot_reduce_threadgroup_size(384), 256);
        assert_eq!(dot_reduce_threadgroup_size(1024), 256);
    }

    #[test]
    fn dot_reduce_f32_non_power_of_two_threadgroups_never_drop_elements() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
        let arena = SharedMetalArena::new(ctx);
        let n = 577usize;
        let mut a = arena.lease::<f32>(n).expect("lease a");
        let mut b = arena.lease::<f32>(n).expect("lease b");
        let mut expected = 0.0_f64;
        for i in 0..n {
            let va = 1.0_f32 + ((i % 7) as f32) * 0.25;
            let vb = 0.5_f32 + ((i % 5) as f32) * 0.125;
            a.as_mut_slice::<f32>(n)[i] = va;
            b.as_mut_slice::<f32>(n)[i] = vb;
            expected += f64::from(va) * f64::from(vb);
        }

        let max_tg = kernels.dot_reduce_f32.max_threads_per_threadgroup();
        for tg in [1usize, 3, 5, 24, 48, 96, 192] {
            if tg > max_tg {
                continue;
            }
            let num_groups = n.div_ceil(tg);
            let partials = arena.lease::<f32>(num_groups).expect("lease partials");
            let n_u32 = n as u32;
            let smem_bytes = (tg * std::mem::size_of::<f32>()).next_multiple_of(16);
            // SAFETY: Buffers hold `n` inputs and `num_groups` private partial slots.
            unsafe {
                ctx.execute_batch(&[MetalDispatchSpec {
                    pipeline: &kernels.dot_reduce_f32,
                    buffers: &[
                        MetalBufferBinding::new(0, &a),
                        MetalBufferBinding::new(1, &b),
                        MetalBufferBinding::new(2, &partials),
                    ],
                    bytes: &[MetalBytesBinding::from_pod(3, &n_u32)],
                    threadgroup_mem: &[(0, smem_bytes)],
                    dispatch_by_threadgroups: true,
                    grid: MtlSize::new_1d(num_groups),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: false,
                }])
            }
            .expect("dispatch dot_reduce_f32 with non-pow2 tg");
            let got: f64 = partials
                .as_slice::<f32>(num_groups)
                .iter()
                .map(|&v| f64::from(v))
                .sum();
            assert!(
                (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "dot_reduce_f32 dropped elements at tg={tg}: got={got}, expected={expected}"
            );
        }
    }

    #[test]
    fn ds_mul_handles_infinity_and_overflow_without_nan() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
        let arena = SharedMetalArena::new(ctx);
        let cases: [([f32; 2], [f32; 2]); 8] = [
            ([f32::INFINITY, 0.0], [2.5, 1e-8]),
            ([f32::NEG_INFINITY, 0.0], [2.5, 0.0]),
            ([f32::INFINITY, 0.0], [-2.5, -1e-8]),
            ([2.5, 1e-8], [f32::INFINITY, 0.0]),
            ([f32::INFINITY, 0.0], [f32::INFINITY, 0.0]),
            ([1e25_f32, 0.0], [1e25_f32, 0.0]),
            ([f32::INFINITY, 0.0], [0.0, 0.0]),
            ([f32::NAN, 0.0], [2.5, 0.0]),
        ];
        let n = cases.len();
        let mut a_buf = arena.lease::<[f32; 2]>(n).expect("a_buf");
        let mut b_buf = arena.lease::<[f32; 2]>(n).expect("b_buf");
        let out_buf = arena.lease::<[f32; 2]>(n).expect("out_buf");
        for (i, &(a, b)) in cases.iter().enumerate() {
            a_buf.as_mut_slice::<[f32; 2]>(n)[i] = a;
            b_buf.as_mut_slice::<[f32; 2]>(n)[i] = b;
        }
        let count_u32 = n as u32;
        let op = 2u32; // ds_mul
        // SAFETY: Buffers hold `n` `float2` elements and `out_buf` is privately leased.
        unsafe {
            ctx.dispatch_1d(
                &kernels.ds_float2_eval_test,
                &[
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &b_buf),
                    MetalBufferBinding::new(2, &out_buf),
                ],
                &[
                    MetalBytesBinding::from_pod(3, &count_u32),
                    MetalBytesBinding::from_pod(4, &op),
                ],
                n,
                0,
            )
        }
        .expect("dispatch ds_mul special cases");

        let out = out_buf.as_slice::<[f32; 2]>(n);
        // (+inf) * (+2.5) = +inf
        assert_eq!(out[0], [f32::INFINITY, 0.0]);
        assert_eq!(ds_to_f64(out[0]), f64::INFINITY);
        // (-inf) * (+2.5) = -inf
        assert_eq!(out[1], [f32::NEG_INFINITY, 0.0]);
        assert_eq!(ds_to_f64(out[1]), f64::NEG_INFINITY);
        // (+inf) * (-2.5) = -inf
        assert_eq!(out[2], [f32::NEG_INFINITY, 0.0]);
        // (+2.5) * (+inf) = +inf
        assert_eq!(out[3], [f32::INFINITY, 0.0]);
        // (+inf) * (+inf) = +inf
        assert_eq!(out[4], [f32::INFINITY, 0.0]);
        // (1e25) * (1e25) overflows f32 to +inf without producing NaN
        assert_eq!(out[5], [f32::INFINITY, 0.0]);
        // (+inf) * 0 = NaN
        assert!(out[6][0].is_nan() && out[6][1] == 0.0);
        // NaN * finite = NaN
        assert!(out[7][0].is_nan() && out[7][1] == 0.0);
    }
}
