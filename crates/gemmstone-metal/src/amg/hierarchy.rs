//! Validated, zero-`unsafe` Unified-Memory GPU buffers and batched AMG V-cycle hierarchy.
use crate::{
    MetalContext, MetalCoreKernels, MetalError, SharedMetalBuffer, ValidatedMetalAmgLevel,
    validate_csr_u32,
};

/// Host data for one square fine grid and its coarse aggregates.
pub struct MetalAmgLevel<'a> {
    /// CSR row boundaries from zero through the length of `values`.
    pub row_ptr: &'a [u32],
    /// Zero-based column index per stored entry.
    pub col_idx: &'a [u32],
    /// Fine-grid matrix entries in CSR order.
    pub values: &'a [f32],
    /// Reciprocal diagonal entry per fine-grid row.
    pub inv_diag: &'a [f32],
    /// Coarse aggregate index in `0..n_coarse` for each fine-grid row.
    pub agg_of: &'a [u32],
    /// Number of coarse unknowns produced by restriction.
    pub n_coarse: usize,
}

/// Validated AMG levels with private, reusable Unified-Memory GPU storage.
pub struct MetalAmgHierarchy {
    ctx: &'static MetalContext,
    kernels: &'static MetalCoreKernels,
    gpu_levels: Vec<ValidatedMetalAmgLevel>,
    /// Unified-Memory RHS/X buffers for the CPU coarse cutoff level (`lvl == gpu_levels.len()`).
    coarse_rhs_buf: SharedMetalBuffer,
    coarse_x_buf: SharedMetalBuffer,
    coarse_n: usize,
}

fn invalid_hierarchy_buffer() -> MetalError {
    MetalError::InvalidArgument {
        message: "incompatible Metal buffer sizes or sparse indices".into(),
    }
}

impl MetalAmgHierarchy {
    /// Number of GPU levels, excluding the CPU coarse solve.
    pub fn num_levels(&self) -> usize {
        self.gpu_levels.len()
    }

    /// Check all indirect accesses once at upload, before running any shaders.
    pub fn upload<'a>(
        levels: impl IntoIterator<Item = MetalAmgLevel<'a>>,
    ) -> Result<Self, MetalError> {
        let mut iter = levels.into_iter().peekable();
        if iter.peek().is_none() {
            return Err(MetalError::InvalidArgument {
                message: "AMG hierarchy requires at least one level".into(),
            });
        }
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalCoreKernels::global()?;
        let mut gpu_levels: Vec<ValidatedMetalAmgLevel> = Vec::new();
        for lvl in iter {
            let n_fine = lvl.inv_diag.len();
            let n_coarse = lvl.n_coarse;
            validate_csr_u32(n_fine, lvl.row_ptr, lvl.col_idx, lvl.values.len())?;
            if n_fine == 0
                || n_coarse == 0
                || n_coarse > n_fine
                || lvl.agg_of.len() != n_fine
                || lvl.agg_of.iter().any(|&c| c as usize >= n_coarse)
                || gpu_levels
                    .last()
                    .is_some_and(|prev| prev.n_coarse() != n_fine)
            {
                return Err(invalid_hierarchy_buffer());
            }
            // Build deterministic zero-atomic CSR reverse aggregate map (`agg_ptr`, `agg_members`)
            let mut counts = vec![0u32; n_coarse];
            for &c in lvl.agg_of {
                counts[c as usize] += 1;
            }
            let mut agg_ptr_host = vec![0u32; n_coarse + 1];
            for c in 0..n_coarse {
                agg_ptr_host[c + 1] = agg_ptr_host[c] + counts[c];
            }
            let mut cursor = agg_ptr_host[..n_coarse].to_vec();
            let mut agg_members_host = vec![0u32; n_fine];
            for (fine_i, &c) in lvl.agg_of.iter().enumerate() {
                let pos = cursor[c as usize] as usize;
                agg_members_host[pos] = fine_i as u32;
                cursor[c as usize] += 1;
            }

            let validated = ValidatedMetalAmgLevel::upload(
                ctx,
                n_fine,
                n_coarse,
                lvl.row_ptr,
                lvl.col_idx,
                lvl.values,
                lvl.inv_diag,
                lvl.agg_of,
                &agg_ptr_host,
                &agg_members_host,
            )?;
            gpu_levels.push(validated);
        }
        if gpu_levels.is_empty() {
            return Err(MetalError::Unavailable);
        }
        let coarse_n = gpu_levels.last().unwrap().n_coarse();
        let coarse_rhs_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        let coarse_x_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        Ok(Self {
            ctx,
            kernels,
            gpu_levels,
            coarse_rhs_buf,
            coarse_x_buf,
            coarse_n,
        })
    }

    /// Execute a V-cycle, lending only the disjoint coarse vectors to the CPU solver.
    pub fn apply(
        &mut self,
        r: &[f32],
        z: &mut [f32],
        solve_coarse: impl FnOnce(usize, &[f32], &mut [f32]),
    ) -> Result<(), MetalError> {
        let num_g = self.gpu_levels.len();
        let n0 = self.gpu_levels[0].n_fine();
        if r.len() != n0 || z.len() != n0 {
            return Err(MetalError::InvalidArgument {
                message: format!(
                    "AMG hierarchy vector length mismatch: expected {n0}, got r.len()={}, z.len()={}",
                    r.len(),
                    z.len()
                ),
            });
        }
        // Zero-copy host write straight into Unified-Memory shared buffer.
        self.gpu_levels[0].write_rhs(r)?;

        // 2-step optimal symmetric Chebyshev smoother weights for SPD diagonally-equilibrated
        // M-matrices (`lambda in [0.45, 2.0]`): downward uses `(0.564, 1.477)` and upward uses
        // reversed `(1.477, 0.564)`, keeping `B^{-1}` strictly symmetric positive definite.
        const OMEGA_0: f32 = 0.564;
        const OMEGA_1: f32 = 1.477;

        // 1. Encode entire downward V-cycle into ONE MTLCommandBuffer.
        self.kernels.run_amg_downward_vcycle_f32(
            self.ctx,
            &mut self.gpu_levels,
            &mut self.coarse_rhs_buf,
            OMEGA_0,
            OMEGA_1,
        )?;

        // 2. Solve remaining coarse hierarchy on CPU reading/writing directly from Unified Memory.
        {
            let nc = self.coarse_n;
            let coarse_rhs = self.coarse_rhs_buf.as_slice::<f32>(nc);
            let coarse_x = self.coarse_x_buf.as_mut_slice::<f32>(nc);
            solve_coarse(num_g, coarse_rhs, coarse_x);
        }

        // 3. Encode entire upward V-cycle into ONE MTLCommandBuffer.
        self.kernels.run_amg_upward_vcycle_f32(
            self.ctx,
            &mut self.gpu_levels,
            &self.coarse_x_buf,
            OMEGA_0,
            OMEGA_1,
        )?;

        // Zero-copy read straight out of Unified Memory.
        self.gpu_levels[0].read_x(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amg_hierarchy_validates_empty_levels_and_apply_vector_lengths() {
        let empty: [MetalAmgLevel<'_>; 0] = [];
        let err = MetalAmgHierarchy::upload(empty)
            .err()
            .expect("empty levels must fail");
        assert!(
            matches!(err, MetalError::InvalidArgument { .. }),
            "expected InvalidArgument for empty levels, got {err:?}"
        );

        if MetalContext::global().is_none() {
            return;
        }
        let row_ptr = [0u32, 2, 4];
        let col_idx = [0u32, 1, 0, 1];
        let values = [2.0_f32, -1.0, -1.0, 2.0];
        let inv_diag = [0.5_f32, 0.5];
        let agg_of = [0u32, 0];
        let mut hier = MetalAmgHierarchy::upload([MetalAmgLevel {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
            inv_diag: &inv_diag,
            agg_of: &agg_of,
            n_coarse: 1,
        }])
        .expect("upload 1-level AMG");

        let mut z_short = [0.0_f32; 1];
        let err_z = hier
            .apply(&[1.0_f32, 2.0], &mut z_short, |_, _, _| {})
            .unwrap_err();
        assert!(matches!(err_z, MetalError::InvalidArgument { .. }));

        let mut z_ok = [0.0_f32; 2];
        let err_r = hier.apply(&[1.0_f32], &mut z_ok, |_, _, _| {}).unwrap_err();
        assert!(matches!(err_r, MetalError::InvalidArgument { .. }));
    }
}
