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

mod amg;
mod shaders;
mod smoother_graph;
#[cfg(test)]
mod tests;

pub use amg::{MetalAmgAsyncBatch, MetalAmgSlot, ValidatedMetalAmgLevel};
use shaders::CORE_KERNELS_MSL_BODY;
pub use shaders::{AxpbyParams, CsrSpmvParams, SmoothParams};
pub use smoother_graph::MetalChebyshevSmootherGraph;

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
    #[cfg(test)]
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

impl MetalCoreKernels {
    #[cfg(feature = "sparse")]
    #[inline]
    pub(crate) fn csr_spmv_f32_pipeline(&self) -> &MetalPipeline {
        &self.csr_spmv_f32
    }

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
        let names: &[&str] = &[
            "csr_spmv_f32",
            "csr_residual_f32",
            "vec_axpby_f32",
            "dot_reduce_f32",
            "amg_first_smooth_f32",
            "jacobi_chebyshev_smooth_f32",
            "amg_restrict_f32",
            "amg_prolong_add_f32",
            #[cfg(test)]
            "ds_float2_eval_test",
        ];
        // Compile with `fast_math = false` so Knuth TwoSum / Dekker TwoProd keep exact IEEE-754 rounding.
        let mut pipes =
            ctx.compile_library_kernels_with_options("gemmstone_core_msl", &src, names, false)?;
        #[cfg(test)]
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
            #[cfg(test)]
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
