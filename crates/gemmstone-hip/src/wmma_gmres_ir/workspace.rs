//! Persistent host and GPU workspaces for zero-allocation repeated
//! [`HipWmmaGmresIr::solve_into`] calls.
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{
    HipBufferLease, HipContext, HipError, HipGraphExec, HipKernelArgs, PinnedBufferLease,
};
use gemmstone_core::{Executor, MatrixView, MemBuffer, MemStack, SolveError, StackReq};
use gemmstone_dense::{Lu, LuWorkspace};

use crate::kernels::{PooledFlight, lease_arena_device_bytes, lease_arena_pinned_bytes};

use super::shaders::{LuPanelCfg, WmmaPipelines, wmma_pipelines};
use super::{HipWmmaGmresIr, HipWmmaGmresIrOptions, HipWmmaGmresIrReport, HipWmmaPrecision};

#[inline]
pub(super) fn wmma_prec_slot(precision: HipWmmaPrecision) -> usize {
    match precision {
        HipWmmaPrecision::Fp16 => 0,
        HipWmmaPrecision::Bf16 => 1,
        HipWmmaPrecision::Fp8E4m3 => 2,
    }
}

pub(super) struct WmmaGpuWorkspace {
    // Cached graphs MUST drop strictly BEFORE `flight` and all captured arena leases!
    pub(super) graphs: [Option<(usize, usize, HipGraphExec)>; 3],
    pub(super) flight: PooledFlight,
    pub(super) kernel_args: HipKernelArgs,
    pub(super) ctx: &'static HipContext,
    pub(super) cap_n: usize,
    pub(super) cap_nb: usize,
    pub(super) pin_a: PinnedBufferLease<'static>,
    pub(super) pin_piv: PinnedBufferLease<'static>,
    pub(super) pin_ok: PinnedBufferLease<'static>,
    pub(super) pin_cfg: PinnedBufferLease<'static>,
    pub(super) dev_a: HipBufferLease<'static>,
    pub(super) dev_piv: HipBufferLease<'static>,
    pub(super) dev_swaps: HipBufferLease<'static>,
    pub(super) dev_ok: HipBufferLease<'static>,
    pub(super) dev_cfg: HipBufferLease<'static>,
    pub(super) dev_l21_packed: HipBufferLease<'static>,
    pub(super) dev_u12_packed: HipBufferLease<'static>,
}

impl WmmaGpuWorkspace {
    fn create(ctx: &'static HipContext, n: usize, nb: usize) -> Result<Self, HipError> {
        let cap_n = n.max(16);
        let cap_nb = nb.clamp(16, 128).next_multiple_of(16);
        let mat_bytes = cap_n * cap_n * 4;
        let piv_bytes = cap_n * 4;
        let swaps_bytes = cap_nb * 4;
        let cfg_bytes = std::mem::size_of::<LuPanelCfg>();
        let l21_packed_bytes = cap_n * cap_nb.next_multiple_of(16) * 2;
        let u12_packed_bytes = cap_nb * cap_n.next_multiple_of(16) * 2;

        Ok(Self {
            graphs: [None, None, None],
            flight: PooledFlight::checkout(ctx)?,
            kernel_args: HipKernelArgs::with_capacity(16),
            ctx,
            cap_n,
            cap_nb,
            pin_a: lease_arena_pinned_bytes(ctx, mat_bytes)?,
            pin_piv: lease_arena_pinned_bytes(ctx, piv_bytes)?,
            pin_ok: lease_arena_pinned_bytes(ctx, 4)?,
            pin_cfg: lease_arena_pinned_bytes(ctx, cfg_bytes)?,
            dev_a: lease_arena_device_bytes(ctx, mat_bytes)?,
            dev_piv: lease_arena_device_bytes(ctx, piv_bytes)?,
            dev_swaps: lease_arena_device_bytes(ctx, swaps_bytes)?,
            dev_ok: lease_arena_device_bytes(ctx, 4)?,
            dev_cfg: lease_arena_device_bytes(ctx, cfg_bytes)?,
            dev_l21_packed: lease_arena_device_bytes(ctx, l21_packed_bytes)?,
            dev_u12_packed: lease_arena_device_bytes(ctx, u12_packed_bytes)?,
        })
    }

    fn ensure_capacity(&mut self, n: usize, nb: usize) -> Result<(), HipError> {
        if n <= self.cap_n && nb <= self.cap_nb {
            return Ok(());
        }

        let new_n = n.max(self.cap_n);
        let new_nb = nb.max(self.cap_nb).clamp(16, 128).next_multiple_of(16);
        let mat_bytes = new_n * new_n * 4;
        let piv_bytes = new_n * 4;
        let swaps_bytes = new_nb * 4;
        let l21_packed_bytes = new_n * new_nb.next_multiple_of(16) * 2;
        let u12_packed_bytes = new_nb * new_n.next_multiple_of(16) * 2;

        // Drop all cached graphs referencing old buffer addresses BEFORE replacing leases.
        self.graphs = [None, None, None];
        self.pin_a = lease_arena_pinned_bytes(self.ctx, mat_bytes)?;
        self.pin_piv = lease_arena_pinned_bytes(self.ctx, piv_bytes)?;
        self.dev_a = lease_arena_device_bytes(self.ctx, mat_bytes)?;
        self.dev_piv = lease_arena_device_bytes(self.ctx, piv_bytes)?;
        self.dev_swaps = lease_arena_device_bytes(self.ctx, swaps_bytes)?;
        self.dev_l21_packed = lease_arena_device_bytes(self.ctx, l21_packed_bytes)?;
        self.dev_u12_packed = lease_arena_device_bytes(self.ctx, u12_packed_bytes)?;
        self.cap_n = new_n;
        self.cap_nb = new_nb;

        Ok(())
    }

    fn has_cached_graph(&self) -> bool {
        self.graphs.iter().any(Option::is_some)
    }
}

/// Persistent host and GPU workspace for zero-allocation repeated [`HipWmmaGmresIr::solve_into`]
/// calls.
///
/// Preallocates all Ruiz equilibration vectors, widened `FP64` LU buffers, preallocated Arnoldi
/// `V`/`Z` Krylov bases, Hessenberg/Givens scratch, CPU `FP64` fallback [`LuWorkspace`] +
/// [`MemBuffer`], and (when AMD HIP is active) `HipArena`-pooled blocked-LU VRAM/pinned buffers
/// plus per-precision cached [`HipGraphExec`] plans so warm solves allocate `0` heap bytes
/// (`alloc_count == 0`) on both live `gfx1201` GPUs and `CAULDRUN_DISABLE_HIP=1` CPU fallbacks.
pub struct HipWmmaGmresIrWorkspace {
    pub(super) cap_n: usize,
    pub(super) cap_subspace: usize,
    pub(super) enable_graph_cache: bool,
    pub(super) a_hat_rm: Vec<f64>,
    pub(super) abs_a_hat_rm: Vec<f64>,
    pub(super) row_max: Vec<f64>,
    pub(super) col_max: Vec<f64>,
    pub(super) row_scales: Vec<f64>,
    pub(super) col_scales: Vec<f64>,
    pub(super) inv_dr: Vec<f64>,
    pub(super) inv_dc: Vec<f64>,
    pub(super) b_hat: Vec<f64>,
    pub(super) abs_b_hat: Vec<f64>,
    pub(super) lu64: Vec<f64>,
    pub(super) piv: Vec<usize>,
    pub(super) inv_diag: Vec<f64>,
    pub(super) ax_buf: Vec<f64>,
    pub(super) abs_x_buf: Vec<f64>,
    pub(super) abs_ax_buf: Vec<f64>,
    pub(super) x_hat: Vec<f64>,
    pub(super) r_hat: Vec<f64>,
    pub(super) dx_hat: Vec<f64>,
    pub(super) x_cand: Vec<f64>,
    pub(super) cand_ax_buf: Vec<f64>,
    pub(super) v_buf: Vec<f64>,
    pub(super) z_buf: Vec<f64>,
    pub(super) h: Vec<f64>,
    pub(super) cs: Vec<f64>,
    pub(super) sn: Vec<f64>,
    pub(super) g: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) dgks_corr: Vec<f64>,
    pub(super) cpu_lu_ws: LuWorkspace<f64>,
    pub(super) cpu_mem: MemBuffer,
    pub(super) hip_runtime: Option<Option<(&'static HipContext, &'static WmmaPipelines)>>,
    pub(super) gpu: Option<WmmaGpuWorkspace>,
}

impl std::fmt::Debug for HipWmmaGmresIrWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipWmmaGmresIrWorkspace")
            .field("cap_n", &self.cap_n)
            .field("cap_subspace", &self.cap_subspace)
            .field("using_hip", &self.gpu.is_some())
            .field("using_hip_graph", &self.is_using_hip_graph())
            .finish()
    }
}

impl Default for HipWmmaGmresIrWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl HipWmmaGmresIrWorkspace {
    /// Create an empty workspace that grows lazily on first use and reuses all host and GPU
    /// buffers on subsequent warm solves.
    #[must_use]
    pub fn new() -> Self {
        Self::new_inner(true)
    }

    pub(super) fn new_stateless() -> Self {
        Self::new_inner(false)
    }

    fn new_inner(enable_graph_cache: bool) -> Self {
        Self {
            cap_n: 0,
            cap_subspace: 0,
            enable_graph_cache,
            a_hat_rm: Vec::new(),
            abs_a_hat_rm: Vec::new(),
            row_max: Vec::new(),
            col_max: Vec::new(),
            row_scales: Vec::new(),
            col_scales: Vec::new(),
            inv_dr: Vec::new(),
            inv_dc: Vec::new(),
            b_hat: Vec::new(),
            abs_b_hat: Vec::new(),
            lu64: Vec::new(),
            piv: Vec::new(),
            inv_diag: Vec::new(),
            ax_buf: Vec::new(),
            abs_x_buf: Vec::new(),
            abs_ax_buf: Vec::new(),
            x_hat: Vec::new(),
            r_hat: Vec::new(),
            dx_hat: Vec::new(),
            x_cand: Vec::new(),
            cand_ax_buf: Vec::new(),
            v_buf: Vec::new(),
            z_buf: Vec::new(),
            h: Vec::new(),
            cs: Vec::new(),
            sn: Vec::new(),
            g: Vec::new(),
            y: Vec::new(),
            dgks_corr: Vec::new(),
            cpu_lu_ws: LuWorkspace::new(),
            cpu_mem: MemBuffer::new(StackReq::EMPTY),
            hip_runtime: None,
            gpu: None,
        }
    }

    #[inline]
    pub(super) fn resolve_hip_runtime(
        &mut self,
    ) -> Option<(&'static HipContext, &'static WmmaPipelines)> {
        if let Some(cached) = self.hip_runtime {
            return cached;
        }

        let resolved =
            HipContext::global().and_then(|ctx| wmma_pipelines(ctx).ok().map(|pipes| (ctx, pipes)));
        self.hip_runtime = Some(resolved);

        resolved
    }

    /// Preallocate host (and, when HIP is active, GPU) buffers for systems up to dimension
    /// `max_n` with GMRES-IR subspace size up to `max_gmres_subspace`.
    #[must_use]
    pub fn with_capacity(max_n: usize, max_gmres_subspace: usize) -> Self {
        let mut ws = Self::new();

        if max_n > 0 {
            let m_sub = max_gmres_subspace.clamp(1, max_n);
            ws.ensure_host_capacity(max_n, m_sub);
            ws.ensure_cpu_lu_scratch(max_n);

            if max_n >= 16
                && let Some((ctx, _)) = ws.resolve_hip_runtime()
                && let Ok(gpu) = WmmaGpuWorkspace::create(ctx, max_n, 64)
            {
                ws.gpu = Some(gpu);
            }
        }

        ws
    }

    /// Maximum matrix dimension `n` currently preallocated in this workspace.
    #[must_use]
    #[inline]
    pub fn capacity_dim(&self) -> usize {
        self.cap_n
    }

    /// Return `true` when at least one blocked-LU [`HipGraphExec`] is cached in this workspace.
    #[must_use]
    #[inline]
    pub fn is_using_hip_graph(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(WmmaGpuWorkspace::has_cached_graph)
    }

    /// Solve dense `n x n` real system `a * x = b`, writing the certified `FP64` solution into
    /// `x_out` while reusing all preallocated host and GPU buffers in `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is non-square, `b`/`x_out` lengths mismatch, or `a` is singular.
    pub fn solve_into(
        &mut self,
        a: MatrixView<'_, f64>,
        b: &[f64],
        x_out: &mut [f64],
        options: HipWmmaGmresIrOptions,
    ) -> Result<HipWmmaGmresIrReport, SolveError> {
        HipWmmaGmresIr::solve_into(a, b, x_out, options, self)
    }

    pub(super) fn ensure_host_capacity(&mut self, n: usize, m_sub: usize) {
        let nn = n * n;
        let m_need = m_sub.max(1);

        if n > self.cap_n {
            if self.a_hat_rm.len() < nn {
                self.a_hat_rm.resize(nn, 0.0);
            }
            if self.abs_a_hat_rm.len() < nn {
                self.abs_a_hat_rm.resize(nn, 0.0);
            }
            if self.lu64.len() < nn {
                self.lu64.resize(nn, 0.0);
            }
            if self.row_max.len() < n {
                self.row_max.resize(n, 0.0);
            }
            if self.col_max.len() < n {
                self.col_max.resize(n, 0.0);
            }
            if self.row_scales.len() < n {
                self.row_scales.resize(n, 1.0);
            }
            if self.col_scales.len() < n {
                self.col_scales.resize(n, 1.0);
            }
            if self.inv_dr.len() < n {
                self.inv_dr.resize(n, 1.0);
            }
            if self.inv_dc.len() < n {
                self.inv_dc.resize(n, 1.0);
            }
            if self.b_hat.len() < n {
                self.b_hat.resize(n, 0.0);
            }
            if self.abs_b_hat.len() < n {
                self.abs_b_hat.resize(n, 0.0);
            }
            if self.piv.len() < n {
                self.piv.resize(n, 0);
            }
            if self.inv_diag.len() < n {
                self.inv_diag.resize(n, 0.0);
            }
            if self.ax_buf.len() < n {
                self.ax_buf.resize(n, 0.0);
            }
            if self.abs_x_buf.len() < n {
                self.abs_x_buf.resize(n, 0.0);
            }
            if self.abs_ax_buf.len() < n {
                self.abs_ax_buf.resize(n, 0.0);
            }
            if self.x_hat.len() < n {
                self.x_hat.resize(n, 0.0);
            }
            if self.r_hat.len() < n {
                self.r_hat.resize(n, 0.0);
            }
            if self.dx_hat.len() < n {
                self.dx_hat.resize(n, 0.0);
            }
            if self.x_cand.len() < n {
                self.x_cand.resize(n, 0.0);
            }
            if self.cand_ax_buf.len() < n {
                self.cand_ax_buf.resize(n, 0.0);
            }
            self.cap_n = n;
        }

        let v_need = self.cap_n * (m_need.max(self.cap_subspace) + 1);
        let z_need = self.cap_n * m_need.max(self.cap_subspace);
        let m_cap = m_need.max(self.cap_subspace);
        if self.v_buf.len() < v_need {
            self.v_buf.resize(v_need, 0.0);
        }
        if self.z_buf.len() < z_need {
            self.z_buf.resize(z_need, 0.0);
        }
        if self.h.len() < (m_cap + 1) * m_cap {
            self.h.resize((m_cap + 1) * m_cap, 0.0);
        }
        if self.cs.len() < m_cap {
            self.cs.resize(m_cap, 0.0);
        }
        if self.sn.len() < m_cap {
            self.sn.resize(m_cap, 0.0);
        }
        if self.g.len() < m_cap + 1 {
            self.g.resize(m_cap + 1, 0.0);
        }
        if self.y.len() < m_cap {
            self.y.resize(m_cap, 0.0);
        }
        if self.dgks_corr.len() < m_cap + 1 {
            self.dgks_corr.resize(m_cap + 1, 0.0);
        }
        self.cap_subspace = m_cap;
    }

    pub(super) fn ensure_cpu_lu_scratch(&mut self, n: usize) {
        let req = Lu::<f64>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(n, 1, Executor::Seq));
        if !MemStack::new(&mut self.cpu_mem).can_hold(req) {
            self.cpu_mem = MemBuffer::new(req);
        }
    }

    pub(super) fn ensure_gpu_workspace(
        &mut self,
        ctx: &'static HipContext,
        n: usize,
        nb: usize,
    ) -> Result<&mut WmmaGpuWorkspace, HipError> {
        if self.gpu.is_none() {
            self.gpu = Some(WmmaGpuWorkspace::create(ctx, n, nb)?);
        }

        let gpu = self.gpu.as_mut().expect("gpu workspace initialized");
        gpu.ensure_capacity(n, nb)?;

        Ok(gpu)
    }
}
