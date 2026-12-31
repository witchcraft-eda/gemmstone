//! Metal GPU command-buffer dispatchers for standalone frontal BLAS-3 views and UMA-resident
//! panel/Schur updates.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalDispatchReceipt, MetalDispatchSpec, MetalError,
    MtlSize, SharedMetalBuffer, ds_to_f64, f64_to_ds,
};
use gemmstone_core::{MatrixView, MatrixViewMut};

use crate::telemetry::{JobPriority, execute_specs_with_priority};

use super::pack::{
    pack_view_to_ds, pack_view_to_f32, unpack_ds_to_view, unpack_f32_to_view,
    unpack_lower_ds_to_view, unpack_lower_f32_to_view, upload_lower_f64_to_ds,
    upload_lower_f64_to_f32,
};
use super::shaders::{
    DS_TG_DIM, FP32_TG_THREADS, FrontalGemmDsParams, FrontalGemmF32Params, FrontalGpuState,
    FrontalSyrkDsParams, FrontalSyrkF32Params, FrontalTrsmParams, GEMM_SYRK_TILE_DIM,
    TRSM_TILE_DIM,
};
use super::{MetalFrontalOffload, MetalFrontalPrecision};

impl MetalFrontalOffload {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_gemm_views_gpu(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: MatrixView<'_, f64>,
        b: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_gemm m exceeds u32".into(),
        })?;
        let n_u32 = u32::try_from(n).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_gemm n exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_gemm k exceeds u32".into(),
        })?;

        let grid = MtlSize::new_2d(
            n.div_ceil(GEMM_SYRK_TILE_DIM),
            m.div_ceil(GEMM_SYRK_TILE_DIM),
        );

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.gemm_f32) {
                    return Err(MetalError::Unavailable);
                }

                let alpha_f32 = alpha as f32;
                let beta_f32 = beta as f32;
                if !alpha_f32.is_finite() || !beta_f32.is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow f32".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<f32>(m * k)?;
                let mut b_buf = gpu.arena.lease::<f32>(k * n)?;
                let mut c_buf = gpu.arena.lease::<f32>(m * n)?;

                pack_view_to_f32(a, a_buf.as_mut_slice::<f32>(m * k))?;
                pack_view_to_f32(b, b_buf.as_mut_slice::<f32>(k * n))?;
                if beta != 0.0 {
                    pack_view_to_f32(c.as_view(), c_buf.as_mut_slice::<f32>(m * n))?;
                }

                let params = FrontalGemmF32Params {
                    m: m_u32,
                    n: n_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldb: n_u32,
                    ldc: n_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    b_row_off: 0,
                    b_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_f32,
                    beta: beta_f32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &b_buf),
                    MetalBufferBinding::new(2, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(3, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.gemm_f32,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`), `b_buf` (`k*n`), and `c_buf` (`m*n`) are private arena
                // leases sized for `(m, n, k)`, all shader reads/writes are bounds-guarded via
                // `ulong` indices, and execution completes synchronously before reading `c_buf`.
                let receipt = unsafe {
                    execute_specs_with_priority(gpu.ctx, &[spec], self.options.priority)
                }?;

                unpack_f32_to_view(c_buf.as_slice::<f32>(m * n), m, n, c.reborrow());
                Ok(receipt)
            }
            MetalFrontalPrecision::DoubleSingle => {
                let alpha_ds = f64_to_ds(alpha);
                let beta_ds = f64_to_ds(beta);
                if !alpha_ds[0].is_finite() || !beta_ds[0].is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow ds_float2".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<[f32; 2]>(m * k)?;
                let mut b_buf = gpu.arena.lease::<[f32; 2]>(k * n)?;
                let mut c_buf = gpu.arena.lease::<[f32; 2]>(m * n)?;

                pack_view_to_ds(a, a_buf.as_mut_slice::<[f32; 2]>(m * k))?;
                pack_view_to_ds(b, b_buf.as_mut_slice::<[f32; 2]>(k * n))?;
                if beta != 0.0 {
                    pack_view_to_ds(c.as_view(), c_buf.as_mut_slice::<[f32; 2]>(m * n))?;
                }

                let params = FrontalGemmDsParams {
                    m: m_u32,
                    n: n_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldb: n_u32,
                    ldc: n_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    b_row_off: 0,
                    b_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_ds,
                    beta: beta_ds,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &b_buf),
                    MetalBufferBinding::new(2, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(3, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.gemm_ds,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`), `b_buf` (`k*n`), and `c_buf` (`m*n`) hold `float2`
                // double-single elements matching the kernel ABI, every access is bounds-guarded,
                // and execution completes before reading `c_buf`.
                let receipt = unsafe {
                    execute_specs_with_priority(gpu.ctx, &[spec], self.options.priority)
                }?;

                unpack_ds_to_view(c_buf.as_slice::<[f32; 2]>(m * n), m, n, c.reborrow());
                Ok(receipt)
            }
        }
    }

    pub(super) fn dispatch_syrk_lower_views_gpu(
        &self,
        m: usize,
        k: usize,
        alpha: f64,
        a: MatrixView<'_, f64>,
        beta: f64,
        mut c: MatrixViewMut<'_, f64>,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_syrk_lower m exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_syrk_lower k exceeds u32".into(),
        })?;

        let tiles = m.div_ceil(GEMM_SYRK_TILE_DIM);
        let grid = MtlSize::new_2d(tiles, tiles);

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                if !gpu.supports_fp32_simdgroup(&gpu.pipes.syrk_f32) {
                    return Err(MetalError::Unavailable);
                }

                let alpha_f32 = alpha as f32;
                let beta_f32 = beta as f32;
                if !alpha_f32.is_finite() || !beta_f32.is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow f32".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<f32>(m * k)?;
                let mut c_buf = gpu.arena.lease::<f32>(m * m)?;

                pack_view_to_f32(a, a_buf.as_mut_slice::<f32>(m * k))?;
                if beta != 0.0 {
                    upload_lower_f64_to_f32(c.as_view(), m, c_buf.as_mut_slice::<f32>(m * m))
                        .map_err(|_| MetalError::InvalidArgument {
                            message: "matrix entry is non-finite or overflowed f32".into(),
                        })?;
                }

                let params = FrontalSyrkF32Params {
                    m: m_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldc: m_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_f32,
                    beta: beta_f32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.syrk_f32,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`) and `c_buf` (`m*m`) are private leases matching kernel
                // dimensions, upper tiles exit uniformly before touching memory, and lower writes
                // are strictly bounds-guarded by `g_row < m && g_col < m && g_row >= g_col`.
                let receipt = unsafe {
                    execute_specs_with_priority(gpu.ctx, &[spec], self.options.priority)
                }?;

                unpack_lower_f32_to_view(c_buf.as_slice::<f32>(m * m), m, c.reborrow());
                Ok(receipt)
            }
            MetalFrontalPrecision::DoubleSingle => {
                let alpha_ds = f64_to_ds(alpha);
                let beta_ds = f64_to_ds(beta);
                if !alpha_ds[0].is_finite() || !beta_ds[0].is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "alpha/beta overflow ds_float2".into(),
                    });
                }

                let mut a_buf = gpu.arena.lease::<[f32; 2]>(m * k)?;
                let mut c_buf = gpu.arena.lease::<[f32; 2]>(m * m)?;

                pack_view_to_ds(a, a_buf.as_mut_slice::<[f32; 2]>(m * k))?;
                if beta != 0.0 {
                    upload_lower_f64_to_ds(c.as_view(), m, c_buf.as_mut_slice::<[f32; 2]>(m * m))
                        .map_err(|_| MetalError::InvalidArgument {
                        message: "matrix entry is non-finite or overflowed ds_float2".into(),
                    })?;
                }

                let params = FrontalSyrkDsParams {
                    m: m_u32,
                    k: k_u32,
                    lda: k_u32,
                    ldc: m_u32,
                    a_row_off: 0,
                    a_col_off: 0,
                    c_row_off: 0,
                    c_col_off: 0,
                    alpha: alpha_ds,
                    beta: beta_ds,
                };
                let buffers = [
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &c_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.syrk_ds,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
                    memory_barrier: false,
                };

                // SAFETY: `a_buf` (`m*k`) and `c_buf` (`m*m`) hold `float2` double-single elements
                // sized for `(m, k)`, upper tiles exit uniformly, and all reads/writes are
                // bounds-guarded before synchronous completion.
                let receipt = unsafe {
                    execute_specs_with_priority(gpu.ctx, &[spec], self.options.priority)
                }?;

                unpack_lower_ds_to_view(c_buf.as_slice::<[f32; 2]>(m * m), m, c.reborrow());
                Ok(receipt)
            }
        }
    }

    pub(super) fn dispatch_trsm_views_gpu(
        &self,
        m: usize,
        k: usize,
        l: MatrixView<'_, f64>,
        mut b: MatrixViewMut<'_, f64>,
    ) -> Result<MetalDispatchReceipt, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_trsm m exceeds u32".into(),
        })?;
        let k_u32 = u32::try_from(k).map_err(|_| MetalError::InvalidArgument {
            message: "frontal_trsm k exceeds u32".into(),
        })?;

        let grid = MtlSize::new_2d(1, m.div_ceil(TRSM_TILE_DIM));
        let tg = MtlSize::new_2d(TRSM_TILE_DIM, TRSM_TILE_DIM);
        let params = FrontalTrsmParams {
            m: m_u32,
            k: k_u32,
            ldl: k_u32,
            ldb: k_u32,
            l_row_off: 0,
            l_col_off: 0,
            b_row_off: 0,
            b_col_off: 0,
        };

        match self.options.precision {
            MetalFrontalPrecision::Fp32 => {
                let mut l_buf = gpu.arena.lease::<f32>(k * k)?;
                let mut b_buf = gpu.arena.lease::<f32>(m * k)?;

                upload_lower_f64_to_f32(l, k, l_buf.as_mut_slice::<f32>(k * k)).map_err(|_| {
                    MetalError::InvalidArgument {
                        message: "L entry is non-finite or overflows f32".into(),
                    }
                })?;
                pack_view_to_f32(b.as_view(), b_buf.as_mut_slice::<f32>(m * k))?;

                let buffers = [
                    MetalBufferBinding::new(0, &l_buf),
                    MetalBufferBinding::new(1, &b_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.trsm_f32,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `l_buf` (`k*k`) and `b_buf` (`m*k`) are private leases matching `(m, k)`,
                // all diagonal entries of `L` were verified finite and non-zero, and each
                // threadgroup operates exclusively on its disjoint 16-row strip of `b_buf`.
                let receipt = unsafe {
                    execute_specs_with_priority(gpu.ctx, &[spec], self.options.priority)
                }?;

                let b_src = b_buf.as_slice::<f32>(m * k);
                if b_src.iter().any(|v| !v.is_finite()) {
                    return Err(MetalError::ExecutionFailed {
                        message: "frontal_trsm_right_lower_trans_f32 produced non-finite value"
                            .into(),
                    });
                }

                unpack_f32_to_view(b_src, m, k, b.reborrow());
                Ok(receipt)
            }
            MetalFrontalPrecision::DoubleSingle => {
                let mut l_buf = gpu.arena.lease::<[f32; 2]>(k * k)?;
                let mut b_buf = gpu.arena.lease::<[f32; 2]>(m * k)?;

                upload_lower_f64_to_ds(l, k, l_buf.as_mut_slice::<[f32; 2]>(k * k)).map_err(
                    |_| MetalError::InvalidArgument {
                        message: "L entry is non-finite or overflows ds_float2".into(),
                    },
                )?;
                pack_view_to_ds(b.as_view(), b_buf.as_mut_slice::<[f32; 2]>(m * k))?;

                let buffers = [
                    MetalBufferBinding::new(0, &l_buf),
                    MetalBufferBinding::new(1, &b_buf),
                ];
                let bytes = [MetalBytesBinding::from_pod(2, &params)];
                let spec = MetalDispatchSpec {
                    pipeline: &gpu.pipes.trsm_ds,
                    buffers: &buffers,
                    bytes: &bytes,
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: true,
                    grid,
                    threadgroup: tg,
                    memory_barrier: false,
                };

                // SAFETY: `l_buf` (`k*k`) and `b_buf` (`m*k`) hold `float2` double-single elements
                // matching `(m, k)`, all diagonals of `L` are finite and non-zero, and each
                // threadgroup writes exclusively to its disjoint 16-row strip of `b_buf`.
                let receipt = unsafe {
                    execute_specs_with_priority(gpu.ctx, &[spec], self.options.priority)
                }?;

                let b_src = b_buf.as_slice::<[f32; 2]>(m * k);
                if b_src.iter().any(|&v| !ds_to_f64(v).is_finite()) {
                    return Err(MetalError::ExecutionFailed {
                        message: "frontal_trsm_right_lower_trans_ds produced non-finite value"
                            .into(),
                    });
                }

                unpack_ds_to_view(b_src, m, k, b.reborrow());
                Ok(receipt)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_potrf_panel_f32_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
    priority: Option<JobPriority>,
) -> Result<MetalDispatchReceipt, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let trsm_params = FrontalTrsmParams {
        m: trail_u32,
        k: nb_u32,
        ldl: n_u32,
        ldb: n_u32,
        l_row_off: k_u32,
        l_col_off: k_u32,
        b_row_off: next_u32,
        b_col_off: k_u32,
    };
    let syrk_params = FrontalSyrkF32Params {
        m: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: -1.0_f32,
        beta: 1.0_f32,
        _pad0: 0,
        _pad1: 0,
    };

    let buf_bindings = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
    ];
    let trsm_bytes = [MetalBytesBinding::from_pod(2, &trsm_params)];
    let syrk_bytes = [MetalBytesBinding::from_pod(2, &syrk_params)];

    let syrk_tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let specs = [
        MetalDispatchSpec {
            pipeline: &gpu.pipes.trsm_f32,
            buffers: &buf_bindings,
            bytes: &trsm_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(1, trail.div_ceil(TRSM_TILE_DIM)),
            threadgroup: MtlSize::new_2d(TRSM_TILE_DIM, TRSM_TILE_DIM),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &gpu.pipes.syrk_f32,
            buffers: &buf_bindings,
            bytes: &syrk_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(syrk_tiles, syrk_tiles),
            threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
            memory_barrier: true,
        },
    ];

    // SAFETY: `front_buf` holds `n * n` `f32` elements; pass 0 reads strictly lower `L_11` at
    // `(k..k+nb, k..k+nb)` and updates disjoint `A_21` at `(k+nb..n, k..k+nb)`; pass 1 inserts
    // `MTLBarrierScopeBuffers` before reading `L_21` and updating disjoint lower `A_22` at
    // `(k+nb..n, k+nb..n)`; execution finishes synchronously before any CPU access.
    unsafe { execute_specs_with_priority(gpu.ctx, &specs, priority) }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_potrf_panel_ds_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
    priority: Option<JobPriority>,
) -> Result<MetalDispatchReceipt, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let trsm_params = FrontalTrsmParams {
        m: trail_u32,
        k: nb_u32,
        ldl: n_u32,
        ldb: n_u32,
        l_row_off: k_u32,
        l_col_off: k_u32,
        b_row_off: next_u32,
        b_col_off: k_u32,
    };
    let syrk_params = FrontalSyrkDsParams {
        m: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: f64_to_ds(-1.0),
        beta: f64_to_ds(1.0),
    };

    let buf_bindings = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
    ];
    let trsm_bytes = [MetalBytesBinding::from_pod(2, &trsm_params)];
    let syrk_bytes = [MetalBytesBinding::from_pod(2, &syrk_params)];

    let syrk_tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let specs = [
        MetalDispatchSpec {
            pipeline: &gpu.pipes.trsm_ds,
            buffers: &buf_bindings,
            bytes: &trsm_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(1, trail.div_ceil(TRSM_TILE_DIM)),
            threadgroup: MtlSize::new_2d(TRSM_TILE_DIM, TRSM_TILE_DIM),
            memory_barrier: false,
        },
        MetalDispatchSpec {
            pipeline: &gpu.pipes.syrk_ds,
            buffers: &buf_bindings,
            bytes: &syrk_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: true,
            grid: MtlSize::new_2d(syrk_tiles, syrk_tiles),
            threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
            memory_barrier: true,
        },
    ];

    // SAFETY: `front_buf` holds `n * n` `float2` double-single elements; pass 0 reads strictly
    // lower `L_11` at `(k..k+nb, k..k+nb)` and updates disjoint `A_21` at `(k+nb..n, k..k+nb)`;
    // pass 1 inserts `MTLBarrierScopeBuffers` before reading `L_21` and updating disjoint lower
    // `A_22` at `(k+nb..n, k+nb..n)`; execution completes before any CPU access.
    unsafe { execute_specs_with_priority(gpu.ctx, &specs, priority) }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_lu_schur_f32_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
    priority: Option<JobPriority>,
) -> Result<MetalDispatchReceipt, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let params = FrontalGemmF32Params {
        m: trail_u32,
        n: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldb: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        b_row_off: k_u32,
        b_col_off: next_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: -1.0_f32,
        beta: 1.0_f32,
        _pad0: 0,
        _pad1: 0,
    };
    let buffers = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
        MetalBufferBinding::new(2, front_buf),
    ];
    let bytes = [MetalBytesBinding::from_pod(3, &params)];
    let tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let spec = MetalDispatchSpec {
        pipeline: &gpu.pipes.gemm_f32,
        buffers: &buffers,
        bytes: &bytes,
        threadgroup_mem: &[],
        dispatch_by_threadgroups: true,
        grid: MtlSize::new_2d(tiles, tiles),
        threadgroup: MtlSize::new_1d(FP32_TG_THREADS),
        memory_barrier: false,
    };

    // SAFETY: `front_buf` holds `n * n` `f32` elements; `L_21` (`k+nb..n, k..k+nb`), `U_12`
    // (`k..k+nb, k+nb..n`), and `A_22` (`k+nb..n, k+nb..n`) are strictly disjoint sub-windows of
    // `front_buf`, all shader accesses are bounds-guarded, and execution is synchronous.
    unsafe { execute_specs_with_priority(gpu.ctx, &[spec], priority) }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_lu_schur_ds_resident(
    gpu: &FrontalGpuState,
    front_buf: &SharedMetalBuffer,
    n_u32: u32,
    k_u32: u32,
    nb_u32: u32,
    trail: usize,
    priority: Option<JobPriority>,
) -> Result<MetalDispatchReceipt, MetalError> {
    let trail_u32 = trail as u32;
    let next_u32 = k_u32 + nb_u32;

    let params = FrontalGemmDsParams {
        m: trail_u32,
        n: trail_u32,
        k: nb_u32,
        lda: n_u32,
        ldb: n_u32,
        ldc: n_u32,
        a_row_off: next_u32,
        a_col_off: k_u32,
        b_row_off: k_u32,
        b_col_off: next_u32,
        c_row_off: next_u32,
        c_col_off: next_u32,
        alpha: f64_to_ds(-1.0),
        beta: f64_to_ds(1.0),
    };
    let buffers = [
        MetalBufferBinding::new(0, front_buf),
        MetalBufferBinding::new(1, front_buf),
        MetalBufferBinding::new(2, front_buf),
    ];
    let bytes = [MetalBytesBinding::from_pod(3, &params)];
    let tiles = trail.div_ceil(GEMM_SYRK_TILE_DIM);
    let spec = MetalDispatchSpec {
        pipeline: &gpu.pipes.gemm_ds,
        buffers: &buffers,
        bytes: &bytes,
        threadgroup_mem: &[],
        dispatch_by_threadgroups: true,
        grid: MtlSize::new_2d(tiles, tiles),
        threadgroup: MtlSize::new_2d(DS_TG_DIM, DS_TG_DIM),
        memory_barrier: false,
    };

    // SAFETY: `front_buf` holds `n * n` `float2` double-single elements; `L_21`, `U_12`, and
    // `A_22` occupy strictly disjoint sub-windows of `front_buf`, all shader accesses are
    // bounds-guarded, and execution finishes synchronously before CPU reads.
    unsafe { execute_specs_with_priority(gpu.ctx, &[spec], priority) }
}
