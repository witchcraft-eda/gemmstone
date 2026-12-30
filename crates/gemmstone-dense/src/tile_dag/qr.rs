//! Wave-free dynamic critical-path Tile-DAG QR factorization (`GEQRT` -> `TSQRT` -> `LARFB` ->
//! `SSRFB`) over Morton Z-order [`TileMat<T>`].
//!
//! Diagonal reflectors `V_{k,k}` are snapshotted into [`TileQrFactors`] inside `GEQRT(k)` so
//! `LARFB(k, j)` reads `V_{k,k}` + `T_{k,k}` without touching tile `A_{k,k}`, allowing
//! `TSQRT(k+1, k)` and `LARFB(k, j)` to execute concurrently with zero barrier stalls.

use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::householder::{apply_householder_left, householder_column, householder_vector};
use crate::mat::Mat;
use crate::tile_dag::scheduler::{LockedRegions, TileDagWorkspace, reserve_exact_grow};
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemBuffer, MemStack,
    ShapeError, StackReq, VectorViewMut,
};
use gemmstone_kernels::{
    Accum, Conj, gemm_conj, gemm_scratch_req, panel::axpy_contiguous, trsm, trsm_scratch_req,
};
use gemmstone_matrix::TileMat;

#[derive(Clone, Copy, Debug)]
enum QrTask {
    Geqrt { k: usize },
    Larfb { k: usize, j: usize },
    Tsqrt { k: usize, i: usize },
    Ssrfb { k: usize, i: usize, j: usize },
}

/// Owned Tile-DAG QR factorization (`A = Q * R`) stored in Morton Z-order tiles plus compact-WY
/// block reflector matrices `T_{i, k}` and diagonal reflector snapshots `V_{k, k}`.
///
/// Can be reused across repeated factorizations via [`Self::copy_from_view`] and
/// [`tile_qr_in_place`] with **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct TileQrFactors<T: KernelScalar> {
    tiles: TileMat<T>,
    /// Snapshotted unit-lower diagonal Householder matrices `V_{k, k}` (`h_k × r_k`, col-major).
    diag_v: Vec<T>,
    diag_v_offsets: Vec<usize>,
    /// Compact-WY upper-triangular `T_{i, k}` (`r_k × r_k`, col-major) indexed by
    /// `t_slot(i, k)` for `0 <= k < kt`, `k <= i < mt`.
    t_data: Vec<T>,
    t_offsets: Vec<usize>,
    t_grid: Vec<usize>,
    kt: usize,
}

impl<T: KernelScalar> TileQrFactors<T> {
    /// Allocate storage for a Tile-DAG QR factorization of an `m × n` matrix with square tile
    /// dimension `tile_size`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tile_size == 0`, or [`SolveError::Shape`] if
    /// dimensions overflow or allocation fails.
    pub fn try_alloc(m: usize, n: usize, tile_size: usize) -> Result<Self, SolveError> {
        let tiles = TileMat::try_zeros(m, n, tile_size, tile_size)?;
        let mt = tiles.num_tile_rows();
        let nt = tiles.num_tile_cols();
        let kt = mt.min(nt);

        let mut diag_v_offsets = Vec::new();
        diag_v_offsets
            .try_reserve_exact(kt + 1)
            .map_err(|_| ShapeError::AllocationFailed { elements: kt + 1 })?;
        diag_v_offsets.push(0usize);

        let mut dv_total = 0usize;

        for k in 0..kt {
            let (hk, wk) = tiles.tile_shape(k, k);
            let rk = hk.min(wk);
            dv_total += hk * rk;
            diag_v_offsets.push(dv_total);
        }

        let mut diag_v = Vec::new();
        diag_v
            .try_reserve_exact(dv_total)
            .map_err(|_| ShapeError::AllocationFailed { elements: dv_total })?;
        diag_v.resize(dv_total, T::ZERO);

        let mut t_grid = alloc::vec![usize::MAX; mt * kt];
        let mut t_offsets = Vec::new();
        t_offsets.push(0usize);
        let mut t_total = 0usize;
        let mut t_count = 0usize;

        for k in 0..kt {
            let (hk, wk) = tiles.tile_shape(k, k);
            let rk = hk.min(wk);

            for i in k..mt {
                t_grid[i * kt + k] = t_count;
                t_count += 1;
                t_total += rk * rk;
                t_offsets.push(t_total);
            }
        }

        let mut t_data = Vec::new();
        t_data
            .try_reserve_exact(t_total)
            .map_err(|_| ShapeError::AllocationFailed { elements: t_total })?;
        t_data.resize(t_total, T::ZERO);

        Ok(Self {
            tiles,
            diag_v,
            diag_v_offsets,
            t_data,
            t_offsets,
            t_grid,
            kt,
        })
    }

    /// Copy `src` (`m × n`) into this factor container's Morton tiles without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `src.shape() != (self.nrows(), self.ncols())`.
    #[inline]
    pub fn copy_from_view(&mut self, src: MatrixView<'_, T>) -> Result<(), SolveError> {
        self.tiles.copy_from_view(src)
    }

    /// Number of matrix rows `m`.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.tiles.nrows()
    }

    /// Number of matrix columns `n`.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.tiles.ncols()
    }

    /// Nominal square tile dimension `nb`.
    #[inline]
    pub const fn tile_size(&self) -> usize {
        self.tiles.tile_rows()
    }

    /// Borrow the underlying Morton-ordered tile matrix holding `R` in its upper tile triangle
    /// and sub-diagonal `TSQRT` reflector blocks below.
    #[inline]
    pub fn tiles(&self) -> &TileMat<T> {
        &self.tiles
    }

    #[inline]
    fn t_slot(&self, i: usize, k: usize) -> usize {
        self.t_grid[i * self.kt + k]
    }

    #[inline]
    fn t_view(&self, i: usize, k: usize) -> Result<MatrixView<'_, T>, SolveError> {
        let slot = self.t_slot(i, k);
        let s = self.t_offsets[slot];
        let e = self.t_offsets[slot + 1];
        let (hk, wk) = self.tiles.tile_shape(k, k);
        let rk = hk.min(wk);
        Ok(MatrixView::from_col_major(&self.t_data[s..e], rk, rk)?)
    }

    #[inline]
    fn diag_v_view(&self, k: usize) -> Result<MatrixView<'_, T>, SolveError> {
        let s = self.diag_v_offsets[k];
        let e = self.diag_v_offsets[k + 1];
        let (hk, wk) = self.tiles.tile_shape(k, k);
        let rk = hk.min(wk);
        Ok(MatrixView::from_col_major(&self.diag_v[s..e], hk, rk)?)
    }
}

/// Reusable workspace for wave-free Tile-DAG QR factorization, `Q^H` application, and solve
/// (`alloc_count == 0` on warm loops).
pub struct TileQrWorkspace<T: KernelScalar> {
    dag: TileDagWorkspace,
    tasks: Vec<QrTask>,
    /// Most recent `Ssrfb` or `Larfb` task writing tile `(tr * nt + tc)`.
    last_tile: Vec<usize>,
    /// `Tsqrt(k, i)` task IDs for step `k`.
    tsqrt_ids: Vec<usize>,
    /// `Larfb(k, j)` task IDs for step `k`.
    larfb_ids: Vec<usize>,
    apply_scratch: MemBuffer,
    apply_req: StackReq,
    _marker: core::marker::PhantomData<T>,
}

impl<T: KernelScalar> core::fmt::Debug for TileQrWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TileQrWorkspace")
            .field("dag", &self.dag)
            .field("tasks_cap", &self.tasks.capacity())
            .finish()
    }
}

impl<T: KernelScalar> Default for TileQrWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> TileQrWorkspace<T> {
    /// Construct an empty workspace with zero heap allocations.
    #[inline]
    pub fn new() -> Self {
        Self {
            dag: TileDagWorkspace::new(),
            tasks: Vec::new(),
            last_tile: Vec::new(),
            tsqrt_ids: Vec::new(),
            larfb_ids: Vec::new(),
            apply_scratch: MemBuffer::new(StackReq::EMPTY),
            apply_req: StackReq::EMPTY,
            _marker: core::marker::PhantomData,
        }
    }

    /// Preallocate all DAG, worker scratch, and solve/apply buffers for matrices up to `m × n`
    /// with tile size `tile_size` and up to `max_nrhs` right-hand side columns.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tile_size == 0`, or [`SolveError::Shape`] if
    /// allocation fails.
    pub fn prepare(
        &mut self,
        m: usize,
        n: usize,
        tile_size: usize,
        max_nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        if tile_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "tile_size",
                requirement: "tile_size >= 1",
            });
        }

        let mt = m.div_ceil(tile_size);
        let nt = n.div_ceil(tile_size);
        let max_tasks = qr_task_count(mt, nt);
        let max_edges = max_tasks.saturating_mul(3);
        let per_worker = qr_worker_scratch_req::<T>(tile_size);
        let lanes = exec.lanes().max(1).min(max_tasks.max(1));
        let fission_req = if lanes > 1 {
            exec.fission_scratch_req(StackReq::EMPTY)
        } else {
            StackReq::EMPTY
        };

        reserve_exact_grow(&mut self.tasks, max_tasks)?;
        reserve_exact_grow(&mut self.last_tile, mt.saturating_mul(nt))?;
        reserve_exact_grow(&mut self.tsqrt_ids, mt)?;
        reserve_exact_grow(&mut self.larfb_ids, nt)?;
        self.dag
            .reserve(max_tasks, max_edges, lanes, per_worker, fission_req)?;

        if max_nrhs > 0 {
            let areq = qr_apply_scratch_req::<T>(tile_size, max_nrhs, exec);
            self.ensure_apply_scratch(areq)?;
        }

        Ok(())
    }

    fn ensure_apply_scratch(&mut self, req: StackReq) -> Result<(), SolveError> {
        if req.size_bytes() > self.apply_req.size_bytes()
            || req.align_bytes() > self.apply_req.align_bytes()
        {
            let merged = self.apply_req.or(req);
            self.apply_scratch =
                MemBuffer::try_new(merged).map_err(|_| ShapeError::AllocationFailed {
                    elements: merged.size_bytes(),
                })?;
            self.apply_req = merged;
        }

        Ok(())
    }
}

#[inline]
fn qr_task_count(mt: usize, nt: usize) -> usize {
    let kt = mt.min(nt);
    let mut total = 0usize;

    for k in 0..kt {
        let rem_r = mt - 1 - k;
        let rem_c = nt - 1 - k;
        total += 1 + rem_c + rem_r + rem_r * rem_c;
    }

    total
}

#[inline]
fn qr_worker_scratch_req<T: KernelScalar>(nb: usize) -> StackReq {
    // Enough for `W`, `W2` (`nb × nb` each), `tau` (`nb`), `col` (`nb + 1`), plus serial GEMM.
    let tile_req = StackReq::new_aligned::<T>(nb.saturating_mul(nb), LANE_ALIGN);
    let vec_req = StackReq::new_aligned::<T>(nb.saturating_add(1), LANE_ALIGN);
    let gemm_req = gemm_scratch_req::<T>(nb, nb, nb, Executor::Seq);
    tile_req
        .and(tile_req)
        .and(vec_req)
        .and(vec_req)
        .and(gemm_req)
}

#[inline]
fn qr_apply_scratch_req<T: KernelScalar>(nb: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
    let w_req = StackReq::new_aligned::<T>(nb.saturating_mul(nrhs), LANE_ALIGN);
    let gemm_req = gemm_scratch_req::<T>(nb, nb, nrhs, exec);
    let trsm_req = trsm_scratch_req::<T>(OpSide::Left, nb, nrhs, exec);
    w_req.and(w_req).and(gemm_req.or(trsm_req))
}

/// Build upper-triangular Compact-WY factor `T` (`r × r`, col-major in `t_out`) for a standard
/// unit-lower `h × r` reflector tile `v_col` (`v[r, c] = 1` on diagonal, `0` above) and `tau[..r]`.
///
/// Produces `Q = H_0^H ... H_{r-1}^H = I - V * T * V^H` and `Q^H = I - V * T^H * V^H`.
fn build_diag_wy_t<T: KernelScalar>(v_col: &[T], h: usize, r: usize, tau: &[T], t_out: &mut [T]) {
    t_out[..r * r].fill(T::ZERO);

    for j in 0..r {
        let t_jj = tau[j].conj();

        if t_jj == T::ZERO {
            continue;
        }

        let vj = &v_col[j * h..(j + 1) * h];

        for i in 0..j {
            let vi = &v_col[i * h..(i + 1) * h];
            let mut dot = vi[j].conj();

            for row in (j + 1)..h {
                dot = Arithmetic::mul_add(vi[row].conj(), vj[row], dot);
            }

            // Store temporary `V[:, 0..j]^H * v_j` in column `j` of `T`.
            t_out[j * r + i] = dot;
        }

        let neg_tjj = -t_jj;

        for i in 0..j {
            let mut sum = T::ZERO;

            for l in i..j {
                sum = Arithmetic::mul_add(t_out[l * r + i], t_out[j * r + l], sum);
            }

            t_out[j * r + i] = KernelScalar::mul_fast(neg_tjj, sum);
        }

        t_out[j * r + j] = t_jj;
    }
}

/// Build upper-triangular Compact-WY factor `T` (`r × r`, col-major in `t_out`) for a `TSQRT`
/// stacked reflector `[I_r; V_bot]` (`V_bot` is `hi × r`, col-major in `v_bot`) and `tau[..r]`.
fn build_tsqrt_wy_t<T: KernelScalar>(v_bot: &[T], hi: usize, r: usize, tau: &[T], t_out: &mut [T]) {
    t_out[..r * r].fill(T::ZERO);

    for j in 0..r {
        let t_jj = tau[j].conj();

        if t_jj == T::ZERO {
            continue;
        }

        let vj = &v_bot[j * hi..(j + 1) * hi];

        for i in 0..j {
            let vi = &v_bot[i * hi..(i + 1) * hi];
            let mut dot = T::ZERO;

            for row in 0..hi {
                dot = Arithmetic::mul_add(vi[row].conj(), vj[row], dot);
            }

            t_out[j * r + i] = dot;
        }

        let neg_tjj = -t_jj;

        for i in 0..j {
            let mut sum = T::ZERO;

            for l in i..j {
                sum = Arithmetic::mul_add(t_out[l * r + i], t_out[j * r + l], sum);
            }

            t_out[j * r + i] = KernelScalar::mul_fast(neg_tjj, sum);
        }

        t_out[j * r + j] = t_jj;
    }
}

/// `GEQRT` kernel on diagonal tile `A_{k, k}` (`h × w`, `r = min(h, w)`):
/// computes Householder QR in place, snapshots unit-lower `V_{k, k}` (`h × r`) into `diag_v_out`,
/// and builds compact-WY `T_{k, k}` (`r × r`) into `t_out`.
fn kernel_geqrt<T: KernelScalar>(
    a_buf: &mut [T],
    h: usize,
    w: usize,
    diag_v_out: &mut [T],
    t_out: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let r = h.min(w);

    if r == 0 {
        return Ok(());
    }

    let (mut tau, stack) = stack.make_aligned_with::<T>(r, LANE_ALIGN, |_| T::ZERO);
    let (mut work, _) = stack.make_aligned_with::<T>(w, LANE_ALIGN, |_| T::ZERO);
    let mut a = MatrixViewMut::from_col_major(a_buf, h, w)?;

    for c in 0..r {
        let tc = householder_column(a.reborrow(), c, c)?;
        tau[c] = tc;

        if c + 1 < w && tc != T::ZERO {
            let (left, right) = a.reborrow().split_at_columns(c + 1)?;
            let v_tail = left.as_view().column(c)?.slice((c + 1)..h)?;
            let trailing = right.into_slice(c..h, 0..(w - c - 1))?;
            apply_householder_left(v_tail, tc, trailing, &mut work[..(w - c - 1)])?;
        }
    }

    // Snapshot unit-lower `V_{k, k}` (`h × r`, col-major) so `LARFB` never contends on `A_{k, k}`.
    for c in 0..r {
        let col_dst = &mut diag_v_out[c * h..(c + 1) * h];
        let col_src = &a_buf[c * h..(c + 1) * h];

        col_dst[..c].fill(T::ZERO);
        col_dst[c] = T::ONE;
        col_dst[(c + 1)..h].copy_from_slice(&col_src[(c + 1)..h]);
    }

    build_diag_wy_t(diag_v_out, h, r, &tau, t_out);
    Ok(())
}

/// `LARFB` kernel: apply `Q_{k,k}^H = I - V * T^H * V^H` (`conj_trans == true`) or
/// `Q_{k,k} = I - V * T * V^H` (`conj_trans == false`) to tile `C` (`h × w_c`).
fn kernel_larfb<T: KernelScalar>(
    v_view: MatrixView<'_, T>,
    t_view: MatrixView<'_, T>,
    mut c: MatrixViewMut<'_, T>,
    conj_trans: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let h = v_view.nrows();
    let r = v_view.ncols();
    let wc = c.ncols();

    if h == 0 || r == 0 || wc == 0 {
        return Ok(());
    }

    let (mut w_buf, stack) = stack.make_aligned_with::<T>(r * wc, LANE_ALIGN, |_| T::ZERO);
    let (mut w2_buf, stack) = stack.make_aligned_with::<T>(r * wc, LANE_ALIGN, |_| T::ZERO);
    let mut w_view = MatrixViewMut::from_col_major(&mut w_buf, r, wc)?;
    let mut w2_view = MatrixViewMut::from_col_major(&mut w2_buf, r, wc)?;

    // 1. W = V^H * C
    gemm_conj(
        v_view.transpose(),
        Conj::Yes,
        c.as_view(),
        Conj::No,
        w_view.reborrow(),
        Accum::Replace,
        T::ONE,
        exec,
        stack,
    )?;

    // 2. W2 = op(T) * W
    if conj_trans {
        gemm_conj(
            t_view.transpose(),
            Conj::Yes,
            w_view.as_view(),
            Conj::No,
            w2_view.reborrow(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    } else {
        gemm_conj(
            t_view,
            Conj::No,
            w_view.as_view(),
            Conj::No,
            w2_view.reborrow(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    }

    // 3. C -= V * W2
    gemm_conj(
        v_view,
        Conj::No,
        w2_view.as_view(),
        Conj::No,
        c.reborrow(),
        Accum::Add,
        -T::ONE,
        exec,
        stack,
    )?;

    Ok(())
}

/// `TSQRT` kernel: factor stacked `[R; B]` where `R` is upper triangular inside `r_buf`
/// (`hk × w`, with `hk >= w`) and `B` is `hi × w` in `b_buf`. Writes updated `R`, stores
/// sub-block reflectors `V_bot` into `b_buf`, and writes compact-WY `T` (`w × w`) into `t_out`.
#[allow(clippy::too_many_arguments)]
fn kernel_tsqrt<T: KernelScalar>(
    r_buf: &mut [T],
    hk: usize,
    b_buf: &mut [T],
    hi: usize,
    w: usize,
    t_out: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if hi == 0 || w == 0 {
        return Ok(());
    }

    let (mut tau, stack) = stack.make_aligned_with::<T>(w, LANE_ALIGN, |_| T::ZERO);
    let (mut col_buf, _) = stack.make_aligned_with::<T>(hi + 1, LANE_ALIGN, |_| T::ZERO);

    for c in 0..w {
        col_buf[0] = r_buf[c * hk + c];
        col_buf[1..1 + hi].copy_from_slice(&b_buf[c * hi..(c + 1) * hi]);

        let (beta, tc) = householder_vector(VectorViewMut::from_slice(&mut col_buf[..1 + hi]))?;
        r_buf[c * hk + c] = T::from_real(beta);
        b_buf[c * hi..(c + 1) * hi].copy_from_slice(&col_buf[1..1 + hi]);
        tau[c] = tc;

        if tc == T::ZERO || c + 1 >= w {
            continue;
        }

        let v = &col_buf[1..1 + hi];

        for col in (c + 1)..w {
            let b_col = &mut b_buf[col * hi..(col + 1) * hi];
            let mut dot = r_buf[col * hk + c];

            for (&vr, &br) in v.iter().zip(b_col.iter()) {
                dot = Arithmetic::mul_add(vr.conj(), br, dot);
            }

            let s = KernelScalar::mul_fast(tc, dot);

            if !s.is_finite() {
                return Err(SolveError::NonFinite);
            }

            r_buf[col * hk + c] -= s;
            axpy_contiguous(-s, v, b_col)?;
        }
    }

    build_tsqrt_wy_t(b_buf, hi, w, &tau, t_out);
    Ok(())
}

/// `SSRFB` kernel: apply `Q_{i,k}^H = I - [I_r; V] * T^H * [I_r, V^H]` (`conj_trans == true`) or
/// `Q_{i,k} = I - [I_r; V] * T * [I_r, V^H]` (`conj_trans == false`) to `[C1[0..r, :]; C2]`.
#[allow(clippy::too_many_arguments)]
fn kernel_ssrfb<T: KernelScalar>(
    v_view: MatrixView<'_, T>,
    t_view: MatrixView<'_, T>,
    mut c1_top: MatrixViewMut<'_, T>,
    mut c2: MatrixViewMut<'_, T>,
    conj_trans: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let hi = v_view.nrows();
    let r = v_view.ncols();
    let wc = c2.ncols();

    if hi == 0 || r == 0 || wc == 0 {
        return Ok(());
    }

    let (mut w_buf, stack) = stack.make_aligned_with::<T>(r * wc, LANE_ALIGN, |_| T::ZERO);
    let (mut w2_buf, stack) = stack.make_aligned_with::<T>(r * wc, LANE_ALIGN, |_| T::ZERO);

    // 1. W = C1_top + V^H * C2
    for col in 0..wc {
        for row in 0..r {
            w_buf[col * r + row] = c1_top[(row, col)];
        }
    }

    let mut w_view = MatrixViewMut::from_col_major(&mut w_buf, r, wc)?;
    let mut w2_view = MatrixViewMut::from_col_major(&mut w2_buf, r, wc)?;

    gemm_conj(
        v_view.transpose(),
        Conj::Yes,
        c2.as_view(),
        Conj::No,
        w_view.reborrow(),
        Accum::Add,
        T::ONE,
        exec,
        stack,
    )?;

    // 2. W2 = op(T) * W
    if conj_trans {
        gemm_conj(
            t_view.transpose(),
            Conj::Yes,
            w_view.as_view(),
            Conj::No,
            w2_view.reborrow(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    } else {
        gemm_conj(
            t_view,
            Conj::No,
            w_view.as_view(),
            Conj::No,
            w2_view.reborrow(),
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    }

    // 3. C1_top -= W2
    for col in 0..wc {
        for row in 0..r {
            c1_top[(row, col)] -= w2_view[(row, col)];
        }
    }

    // 4. C2 -= V * W2
    gemm_conj(
        v_view,
        Conj::No,
        w2_view.as_view(),
        Conj::No,
        c2.reborrow(),
        Accum::Add,
        -T::ONE,
        exec,
        stack,
    )?;

    Ok(())
}

/// Factor `factors.tiles` (`m × n`, `m >= n`) in place using a wave-free critical-path Tile-DAG
/// (`GEQRT` -> `TSQRT` -> `LARFB` -> `SSRFB`).
///
/// Warm calls reusing both `factors` and `ws` perform **zero heap allocations** (for matrices with
/// `<= 1024` tiles).
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `m < n`, [`SolveError::InvalidOption`] if tiles
/// are not square, [`SolveError::NonFinite`] or [`SolveError::OutOfRange`] on invalid entries, or
/// [`SolveError::Cancelled`] if execution is cancelled.
pub fn tile_qr_in_place<T: KernelScalar>(
    factors: &mut TileQrFactors<T>,
    exec: Executor<'_>,
    ws: &mut TileQrWorkspace<T>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let m = factors.nrows();
    let n = factors.ncols();

    if m < n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: (m, n),
        });
    }

    if factors.tiles.tile_rows() != factors.tiles.tile_cols() {
        return Err(SolveError::InvalidOption {
            name: "tile_size",
            requirement: "square tiles (tile_rows == tile_cols) are required for tile_qr",
        });
    }

    if m == 0 || n == 0 {
        return Ok(());
    }

    let nb = factors.tiles.tile_rows();
    let mt = factors.tiles.num_tile_rows();
    let nt = factors.tiles.num_tile_cols();
    let kt = factors.kt;
    let total_tasks = qr_task_count(mt, nt);

    reserve_exact_grow(&mut ws.tasks, total_tasks)?;
    reserve_exact_grow(&mut ws.last_tile, mt * nt)?;
    reserve_exact_grow(&mut ws.tsqrt_ids, mt)?;
    reserve_exact_grow(&mut ws.larfb_ids, nt)?;

    ws.tasks.clear();
    ws.last_tile.clear();
    ws.last_tile.resize(mt * nt, usize::MAX);
    ws.tsqrt_ids.clear();
    ws.tsqrt_ids.resize(mt, usize::MAX);
    ws.larfb_ids.clear();
    ws.larfb_ids.resize(nt, usize::MAX);
    ws.dag.reset();

    // Build wave-free Tile-DAG where `Geqrt(k)` starts immediately after `Ssrfb(k - 1, k, k)`.
    for k in 0..kt {
        let step_base = ((kt - k) as u32) * 8;

        // 1. Diagonal GEQRT(k).
        let geqrt_id = ws.dag.add_task(step_base + 7);
        ws.tasks.push(QrTask::Geqrt { k });

        if ws.last_tile[k * nt + k] != usize::MAX {
            ws.dag.add_edge(ws.last_tile[k * nt + k], geqrt_id);
        }

        ws.last_tile[k * nt + k] = geqrt_id;

        // 2. Row-k LARFB(k, j) for j in (k + 1)..nt.
        for j in (k + 1)..nt {
            let prio = if j == k + 1 {
                step_base + 6
            } else {
                step_base + 4
            };
            let lid = ws.dag.add_task(prio);
            ws.tasks.push(QrTask::Larfb { k, j });
            ws.dag.add_edge(geqrt_id, lid);

            if ws.last_tile[k * nt + j] != usize::MAX {
                ws.dag.add_edge(ws.last_tile[k * nt + j], lid);
            }

            ws.last_tile[k * nt + j] = lid;
            ws.larfb_ids[j] = lid;
        }

        // 3. Column-k TSQRT(k, i) chain for i in (k + 1)..mt.
        let mut prev_diag = geqrt_id;

        for i in (k + 1)..mt {
            let prio = if i == k + 1 {
                step_base + 6
            } else {
                step_base + 4
            };
            let tid = ws.dag.add_task(prio);
            ws.tasks.push(QrTask::Tsqrt { k, i });
            ws.dag.add_edge(prev_diag, tid);

            if ws.last_tile[i * nt + k] != usize::MAX {
                ws.dag.add_edge(ws.last_tile[i * nt + k], tid);
            }

            ws.last_tile[k * nt + k] = tid;
            ws.last_tile[i * nt + k] = tid;
            ws.tsqrt_ids[i] = tid;
            prev_diag = tid;
        }

        // 4. Trailing SSRFB(k, i, j) for i in (k + 1)..mt, j in (k + 1)..nt.
        for j in (k + 1)..nt {
            let mut prev_row_k = ws.larfb_ids[j];

            for i in (k + 1)..mt {
                let prio = if j == k + 1 && i == k + 1 {
                    step_base + 5
                } else if j == k + 1 {
                    step_base + 3
                } else {
                    step_base + 1
                };
                let sid = ws.dag.add_task(prio);
                ws.tasks.push(QrTask::Ssrfb { k, i, j });
                ws.dag.add_edge(ws.tsqrt_ids[i], sid);
                ws.dag.add_edge(prev_row_k, sid);

                if ws.last_tile[i * nt + j] != usize::MAX {
                    ws.dag.add_edge(ws.last_tile[i * nt + j], sid);
                }

                ws.last_tile[k * nt + j] = sid;
                ws.last_tile[i * nt + j] = sid;
                prev_row_k = sid;
            }
        }
    }

    ws.dag.finalize_graph()?;

    let per_worker = qr_worker_scratch_req::<T>(nb);
    let tasks_ref = &ws.tasks;
    let t_grid = &factors.t_grid;
    let tile_h = |tr: usize| m.saturating_sub(tr * nb).min(nb);
    let tile_w = |tc: usize| n.saturating_sub(tc * nb).min(nb);

    let a_regions = LockedRegions::from_tile_mat(&mut factors.tiles)?;
    let v_regions = LockedRegions::from_offsets(&mut factors.diag_v, &factors.diag_v_offsets)?;
    let t_regions = LockedRegions::from_offsets(&mut factors.t_data, &factors.t_offsets)?;

    ws.dag
        .run(exec, per_worker, |tid, stack| match tasks_ref[tid] {
            QrTask::Geqrt { k } => {
                let hk = tile_h(k);
                let wk = tile_w(k);
                let t_slot = t_grid[k * kt + k];
                a_regions.with_write(k * nt + k, |a_buf| {
                    v_regions.with_write(k, |dv_buf| {
                        t_regions.with_write(t_slot, |t_buf| {
                            kernel_geqrt(a_buf, hk, wk, dv_buf, t_buf, stack)
                        })
                    })
                })
            }
            QrTask::Larfb { k, j } => {
                let hk = tile_h(k);
                let wk = tile_w(k);
                let rk = hk.min(wk);
                let wj = tile_w(j);
                let t_slot = t_grid[k * kt + k];
                v_regions.with_read(k, |dv_buf| {
                    t_regions.with_read(t_slot, |t_buf| {
                        a_regions.with_write(k * nt + j, |c_buf| {
                            let v_view = MatrixView::from_col_major(dv_buf, hk, rk)?;
                            let t_view = MatrixView::from_col_major(t_buf, rk, rk)?;
                            let c_view = MatrixViewMut::from_col_major(c_buf, hk, wj)?;
                            kernel_larfb(v_view, t_view, c_view, true, Executor::Seq, stack)
                        })
                    })
                })
            }
            QrTask::Tsqrt { k, i } => {
                let hk = tile_h(k);
                let wk = tile_w(k);
                let hi = tile_h(i);
                let t_slot = t_grid[i * kt + k];
                a_regions.with_write2(k * nt + k, i * nt + k, |r_buf, b_buf| {
                    t_regions.with_write(t_slot, |t_buf| {
                        kernel_tsqrt(r_buf, hk, b_buf, hi, wk, t_buf, stack)
                    })
                })
            }
            QrTask::Ssrfb { k, i, j } => {
                let hk = tile_h(k);
                let wk = tile_w(k);
                let hi = tile_h(i);
                let wj = tile_w(j);
                let t_slot = t_grid[i * kt + k];
                t_regions.with_read(t_slot, |t_buf| {
                    a_regions.with_read1_write2(
                        i * nt + k,
                        k * nt + j,
                        i * nt + j,
                        |v_buf, c1, c2| {
                            let v_view = MatrixView::from_col_major(v_buf, hi, wk)?;
                            let t_view = MatrixView::from_col_major(t_buf, wk, wk)?;
                            let c1_full = MatrixViewMut::from_col_major(c1, hk, wj)?;
                            let c1_top = c1_full.into_slice(0..wk, 0..wj)?;
                            let c2_view = MatrixViewMut::from_col_major(c2, hi, wj)?;
                            kernel_ssrfb(
                                v_view,
                                t_view,
                                c1_top,
                                c2_view,
                                true,
                                Executor::Seq,
                                stack,
                            )
                        },
                    )
                })
            }
        })
}

/// Convert `mat` (`m × n`, `m >= n`) into Morton Z-order tiles (`tile_size × tile_size`) and
/// compute its wave-free Tile-DAG QR factorization.
///
/// # Errors
///
/// Returns [`SolveError`] if `m < n`, `tile_size == 0`, allocation fails, entries are non-finite,
/// or execution is cancelled.
pub fn tile_qr<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    tile_size: usize,
    exec: Executor<'_>,
    ws: &mut TileQrWorkspace<T>,
) -> Result<TileQrFactors<T>, SolveError> {
    let mut factors = TileQrFactors::try_alloc(mat.nrows(), mat.ncols(), tile_size)?;
    factors.copy_from_view(mat)?;
    tile_qr_in_place(&mut factors, exec, ws)?;
    Ok(factors)
}

/// Apply `Q^H` from [`TileQrFactors<T>`] in place to `rhs` (`m × nrhs`) with zero warm-loop
/// allocations.
///
/// # Errors
///
/// Returns [`SolveError`] if `rhs.nrows() != factors.nrows()`, allocation fails, or execution is
/// cancelled.
pub fn tile_qr_apply_qh<T: KernelScalar>(
    factors: &TileQrFactors<T>,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    ws: &mut TileQrWorkspace<T>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let m = factors.nrows();
    let nrhs = rhs.ncols();

    if rhs.nrows() != m {
        return Err(SolveError::DimensionMismatch {
            expected: (m, nrhs),
            actual: rhs.shape(),
        });
    }

    if m == 0 || nrhs == 0 || factors.kt == 0 {
        return Ok(());
    }

    let nb = factors.tile_size();
    let mt = factors.tiles.num_tile_rows();
    let kt = factors.kt;
    let req = qr_apply_scratch_req::<T>(nb, nrhs, exec);
    ws.ensure_apply_scratch(req)?;
    let stack = MemStack::new(ws.apply_scratch.as_mut());

    for k in 0..kt {
        exec.check_cancelled()?;
        let r0 = k * nb;
        let (hk, wk) = factors.tiles.tile_shape(k, k);
        let v_diag = factors.diag_v_view(k)?;
        let t_diag = factors.t_view(k, k)?;
        let bk = rhs.reborrow().into_slice(r0..r0 + hk, 0..nrhs)?;
        kernel_larfb(v_diag, t_diag, bk, true, exec, stack)?;

        for i in (k + 1)..mt {
            let ri = i * nb;
            let (hi, _) = factors.tiles.tile_shape(i, k);
            let v_sub = factors.tiles.tile_view(i, k)?;
            let t_sub = factors.t_view(i, k)?;
            let (top, bot) = rhs.reborrow().split_at_rows(ri)?;
            let c1_top = top.into_slice(r0..r0 + wk, 0..nrhs)?;
            let c2 = bot.into_slice(0..hi, 0..nrhs)?;
            kernel_ssrfb(v_sub, t_sub, c1_top, c2, true, exec, stack)?;
        }
    }

    Ok(())
}

/// Solve full-rank least-squares / square linear system `min ||A X - B||_2` in place using
/// [`TileQrFactors<T>`]: overwrites the top `n` rows of `rhs` (`m × nrhs`) with `X`.
///
/// # Errors
///
/// Returns [`SolveError`] if `rhs.nrows() != factors.nrows()`, `R` is singular, or execution is
/// cancelled.
pub fn tile_qr_solve_in_place<T: KernelScalar>(
    factors: &TileQrFactors<T>,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    ws: &mut TileQrWorkspace<T>,
) -> Result<(), SolveError> {
    tile_qr_apply_qh(factors, rhs.reborrow(), exec, ws)?;

    let n = factors.ncols();
    let nrhs = rhs.ncols();

    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let nb = factors.tile_size();
    let nt = factors.tiles.num_tile_cols();
    let req = qr_apply_scratch_req::<T>(nb, nrhs, exec);
    ws.ensure_apply_scratch(req)?;
    let stack = MemStack::new(ws.apply_scratch.as_mut());

    // Backward tile substitution: R * X = (Q^H B)[0..n, :].
    for k in (0..nt).rev() {
        exec.check_cancelled()?;
        let r0 = k * nb;
        let (_, wk) = factors.tiles.tile_shape(k, k);

        for j in (k + 1)..nt {
            let rj = j * nb;
            let (_, wj) = factors.tiles.tile_shape(j, j);
            let rkj = factors.tiles.tile_view(k, j)?.slice(0..wk, 0..wj)?;
            let (top, bot) = rhs.reborrow().split_at_rows(rj)?;
            let xj = bot.as_view().slice(0..wj, 0..nrhs)?;
            let bk = top.into_slice(r0..r0 + wk, 0..nrhs)?;
            gemm_conj(
                rkj,
                Conj::No,
                xj,
                Conj::No,
                bk,
                Accum::Add,
                -T::ONE,
                exec,
                stack,
            )?;
        }

        let rkk = factors.tiles.tile_view(k, k)?.slice(0..wk, 0..wk)?;
        let bk = rhs.reborrow().into_slice(r0..r0 + wk, 0..nrhs)?;
        trsm(
            OpSide::Left,
            Side::Upper,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            rkk,
            bk,
            exec,
            stack,
        )?;
    }

    Ok(())
}

/// Materialize the orthogonal/unitary factor `Q` (`m × n` when `thin == true`, or `m × m` when
/// `thin == false`) into an owned column-major [`Mat<T>`].
///
/// # Errors
///
/// Returns [`SolveError`] if allocation fails or execution is cancelled.
pub fn tile_qr_form_q<T: KernelScalar>(
    factors: &TileQrFactors<T>,
    thin: bool,
    exec: Executor<'_>,
    ws: &mut TileQrWorkspace<T>,
) -> Result<Mat<T>, SolveError> {
    exec.check_cancelled()?;
    let m = factors.nrows();
    let q_cols = if thin { factors.ncols() } else { m };
    let mut q = Mat::try_zeros(m, q_cols)?;

    for i in 0..m.min(q_cols) {
        q[(i, i)] = T::ONE;
    }

    if m == 0 || q_cols == 0 || factors.kt == 0 {
        return Ok(q);
    }

    let nb = factors.tile_size();
    let mt = factors.tiles.num_tile_rows();
    let kt = factors.kt;
    let req = qr_apply_scratch_req::<T>(nb, q_cols, exec);
    ws.ensure_apply_scratch(req)?;
    let stack = MemStack::new(ws.apply_scratch.as_mut());
    let mut qv = q.view_mut();

    for k in (0..kt).rev() {
        exec.check_cancelled()?;
        let r0 = k * nb;
        let (hk, wk) = factors.tiles.tile_shape(k, k);

        for i in ((k + 1)..mt).rev() {
            let ri = i * nb;
            let (hi, _) = factors.tiles.tile_shape(i, k);
            let v_sub = factors.tiles.tile_view(i, k)?;
            let t_sub = factors.t_view(i, k)?;
            let (top, bot) = qv.reborrow().split_at_rows(ri)?;
            let c1_top = top.into_slice(r0..r0 + wk, 0..q_cols)?;
            let c2 = bot.into_slice(0..hi, 0..q_cols)?;
            kernel_ssrfb(v_sub, t_sub, c1_top, c2, false, exec, stack)?;
        }

        let v_diag = factors.diag_v_view(k)?;
        let t_diag = factors.t_view(k, k)?;
        let bk = qv.reborrow().into_slice(r0..r0 + hk, 0..q_cols)?;
        kernel_larfb(v_diag, t_diag, bk, false, exec, stack)?;
    }

    Ok(q)
}
