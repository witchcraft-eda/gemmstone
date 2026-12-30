//! Wave-free dynamic critical-path Tile-DAG Cholesky factorization (`POTRF` -> `TRSM` -> `HERK` /
//! `GEMM`) over Morton Z-order [`TileMat<T>`].

use crate::cholesky::HermitianDiagPolicy;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::tile_dag::scheduler::{LockedRegions, TileDagWorkspace, reserve_exact_grow};
use alloc::vec::Vec;
use gemmstone_core::{
    Executor, KernelScalar, MatrixView, MatrixViewMut, MemBuffer, MemStack, One, ShapeError,
    StackReq,
};
use gemmstone_kernels::{
    Accum, Conj, HerkTrans, gemm_conj, gemm_scratch_req, herk, herk_scratch_req, potrf, trsm,
    trsm_scratch_req,
};
use gemmstone_matrix::TileMat;

#[derive(Clone, Copy, Debug)]
enum CholTask {
    Potrf { k: usize },
    Trsm { k: usize, i: usize },
    Herk { k: usize, i: usize },
    Gemm { k: usize, i: usize, j: usize },
}

/// Reusable workspace for wave-free Tile-DAG Cholesky factorization and solve (`alloc_count == 0`
/// on warm loops).
pub struct TileCholeskyWorkspace<T: KernelScalar> {
    dag: TileDagWorkspace,
    tasks: Vec<CholTask>,
    /// Index of the most recent task writing each tile slot `(tr * mt + tc)` (`usize::MAX` = none).
    last_writer: Vec<usize>,
    /// Index of the `Trsm(k, i)` task for step `k` (`len == mt`).
    trsm_ids: Vec<usize>,
    solve_scratch: MemBuffer,
    solve_req: StackReq,
    _marker: core::marker::PhantomData<T>,
}

impl<T: KernelScalar> core::fmt::Debug for TileCholeskyWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TileCholeskyWorkspace")
            .field("dag", &self.dag)
            .field("tasks_cap", &self.tasks.capacity())
            .finish()
    }
}

impl<T: KernelScalar> Default for TileCholeskyWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> TileCholeskyWorkspace<T> {
    /// Construct an empty workspace with zero heap allocations.
    #[inline]
    pub fn new() -> Self {
        Self {
            dag: TileDagWorkspace::new(),
            tasks: Vec::new(),
            last_writer: Vec::new(),
            trsm_ids: Vec::new(),
            solve_scratch: MemBuffer::new(StackReq::EMPTY),
            solve_req: StackReq::EMPTY,
            _marker: core::marker::PhantomData,
        }
    }

    /// Preallocate all DAG, worker scratch, and triangular solve buffers for matrices up to
    /// `n × n` with tile size `tile_size` and up to `max_nrhs` solve columns.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tile_size == 0`, or [`SolveError::Shape`] if
    /// allocation fails.
    pub fn prepare(
        &mut self,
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

        let mt = n.div_ceil(tile_size);
        let max_tasks = chol_task_count(mt);
        let max_edges = max_tasks.saturating_mul(3);
        let per_worker = chol_worker_scratch_req::<T>(tile_size);
        let lanes = exec.lanes().max(1).min(max_tasks.max(1));
        let fission_req = if lanes > 1 {
            exec.fission_scratch_req(StackReq::EMPTY)
        } else {
            StackReq::EMPTY
        };

        reserve_exact_grow(&mut self.tasks, max_tasks)?;
        reserve_exact_grow(&mut self.last_writer, mt.saturating_mul(mt))?;
        reserve_exact_grow(&mut self.trsm_ids, mt)?;
        self.dag
            .reserve(max_tasks, max_edges, lanes, per_worker, fission_req)?;

        if max_nrhs > 0 {
            let sreq = chol_solve_scratch_req::<T>(tile_size, max_nrhs, exec);
            self.ensure_solve_scratch(sreq)?;
        }

        Ok(())
    }

    fn ensure_solve_scratch(&mut self, req: StackReq) -> Result<(), SolveError> {
        if req.size_bytes() > self.solve_req.size_bytes()
            || req.align_bytes() > self.solve_req.align_bytes()
        {
            let merged = self.solve_req.or(req);
            self.solve_scratch =
                MemBuffer::try_new(merged).map_err(|_| ShapeError::AllocationFailed {
                    elements: merged.size_bytes(),
                })?;
            self.solve_req = merged;
        }

        Ok(())
    }
}

#[inline]
fn chol_task_count(mt: usize) -> usize {
    // Sum_{k=0..mt} (1 + (mt-1-k) + (mt-1-k) + (mt-1-k)*(mt-2-k)/2)
    let mut total = 0usize;

    for k in 0..mt {
        let rem = mt - 1 - k;
        total += 1 + 2 * rem + (rem * rem.saturating_sub(1)) / 2;
    }

    total
}

#[inline]
fn chol_worker_scratch_req<T: KernelScalar>(nb: usize) -> StackReq {
    let potrf_req = potrf::factor_scratch_req::<T>(nb, Executor::Seq);
    let trsm_r = trsm_scratch_req::<T>(OpSide::Right, nb, nb, Executor::Seq);
    let trsm_l = trsm_scratch_req::<T>(OpSide::Left, nb, nb, Executor::Seq);
    let herk_r = herk_scratch_req::<T>(nb, nb, Executor::Seq);
    let gemm_r = gemm_scratch_req::<T>(nb, nb, nb, Executor::Seq);
    potrf_req.or(trsm_r).or(trsm_l).or(herk_r).or(gemm_r)
}

#[inline]
fn chol_solve_scratch_req<T: KernelScalar>(nb: usize, nrhs: usize, exec: Executor<'_>) -> StackReq {
    let trsm_r = trsm_scratch_req::<T>(OpSide::Left, nb, nrhs, exec);
    let gemm_r = gemm_scratch_req::<T>(nb, nb, nrhs, exec);
    trsm_r.or(gemm_r)
}

/// Factor a square SPD/HPD matrix stored in Morton Z-order [`TileMat<T>`] in place via a
/// wave-free dynamic critical-path tile DAG (`POTRF` -> `TRSM` -> `HERK` / `GEMM`).
///
/// - For [`Side::Lower`], overwrites the lower tile triangle with `L` such that `A = L * L^H`.
/// - For [`Side::Upper`], overwrites the upper tile triangle with `U` such that `A = U^H * U`.
///
/// Warm calls reusing `ws` perform **zero heap allocations** (for matrices with `<= 1024` tiles).
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::InvalidOption`] if
/// `mat.tile_rows() != mat.tile_cols()`, [`SolveError::Numeric`] if `mat` is not positive
/// definite, or [`SolveError::Cancelled`] if execution is cancelled.
pub fn tile_cholesky_in_place<T: KernelScalar>(
    mat: &mut TileMat<T>,
    side: Side,
    diag_policy: HermitianDiagPolicy,
    exec: Executor<'_>,
    ws: &mut TileCholeskyWorkspace<T>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if mat.tile_rows() != mat.tile_cols() {
        return Err(SolveError::InvalidOption {
            name: "tile_size",
            requirement: "square tiles (tile_rows == tile_cols) are required for tile_cholesky",
        });
    }

    let n = mat.nrows();

    if n == 0 {
        return Ok(());
    }

    let nb = mat.tile_rows();
    let mt = mat.num_tile_rows();
    let ntiles = mt * mt;
    let total_tasks = chol_task_count(mt);

    reserve_exact_grow(&mut ws.tasks, total_tasks)?;
    reserve_exact_grow(&mut ws.last_writer, ntiles)?;
    reserve_exact_grow(&mut ws.trsm_ids, mt)?;

    ws.tasks.clear();
    ws.last_writer.clear();
    ws.last_writer.resize(ntiles, usize::MAX);
    ws.trsm_ids.clear();
    ws.trsm_ids.resize(mt, usize::MAX);
    ws.dag.reset();

    // Build wave-free critical-path DAG with step-weighted priorities so lookahead `Potrf(k+1)`
    // and panel `Trsm(k+1, *)` preempt trailing off-critical-path `Gemm(k, *, *)`.
    for k in 0..mt {
        let step_base = ((mt - k) as u32) * 8;

        // 1. Diagonal POTRF(k) on tile (k, k).
        let potrf_id = ws.dag.add_task(step_base + 7);
        ws.tasks.push(CholTask::Potrf { k });
        let diag_idx = k * mt + k;

        if ws.last_writer[diag_idx] != usize::MAX {
            ws.dag.add_edge(ws.last_writer[diag_idx], potrf_id);
        }

        ws.last_writer[diag_idx] = potrf_id;

        // 2. Panel TRSM(k, i) for i in (k + 1)..mt.
        for i in (k + 1)..mt {
            let prio = if i == k + 1 {
                step_base + 6
            } else {
                step_base + 4
            };
            let tid = ws.dag.add_task(prio);
            ws.tasks.push(CholTask::Trsm { k, i });
            ws.dag.add_edge(potrf_id, tid);

            let panel_idx = match side {
                Side::Lower => i * mt + k,
                Side::Upper => k * mt + i,
            };

            if ws.last_writer[panel_idx] != usize::MAX {
                ws.dag.add_edge(ws.last_writer[panel_idx], tid);
            }

            ws.last_writer[panel_idx] = tid;
            ws.trsm_ids[i] = tid;
        }

        // 3. Diagonal HERK(k, i) for i in (k + 1)..mt.
        for i in (k + 1)..mt {
            let prio = if i == k + 1 {
                step_base + 5
            } else {
                step_base + 2
            };
            let hid = ws.dag.add_task(prio);
            ws.tasks.push(CholTask::Herk { k, i });
            ws.dag.add_edge(ws.trsm_ids[i], hid);

            let d_idx = i * mt + i;

            if ws.last_writer[d_idx] != usize::MAX {
                ws.dag.add_edge(ws.last_writer[d_idx], hid);
            }

            ws.last_writer[d_idx] = hid;
        }

        // 4. Trailing off-diagonal GEMM(k, i, j) for k < j < i < mt.
        for j in (k + 1)..mt {
            for i in (j + 1)..mt {
                let prio = if j == k + 1 {
                    step_base + 3
                } else {
                    step_base + 1
                };
                let gid = ws.dag.add_task(prio);
                ws.tasks.push(CholTask::Gemm { k, i, j });
                ws.dag.add_edge(ws.trsm_ids[i], gid);
                ws.dag.add_edge(ws.trsm_ids[j], gid);

                let c_idx = match side {
                    Side::Lower => i * mt + j,
                    Side::Upper => j * mt + i,
                };

                if ws.last_writer[c_idx] != usize::MAX {
                    ws.dag.add_edge(ws.last_writer[c_idx], gid);
                }

                ws.last_writer[c_idx] = gid;
            }
        }
    }

    ws.dag.finalize_graph()?;

    let per_worker = chol_worker_scratch_req::<T>(nb);
    let tasks_ref = &ws.tasks;
    let tile_dim = |t: usize| n.saturating_sub(t * nb).min(nb);
    let regions = LockedRegions::from_tile_mat(mat)?;

    ws.dag
        .run(exec, per_worker, |tid, stack| match tasks_ref[tid] {
            CholTask::Potrf { k } => {
                let d = tile_dim(k);
                regions.with_write(k * mt + k, |buf| {
                    let view = MatrixViewMut::from_col_major(buf, d, d)?;
                    potrf::factor_in_place_with_policy(
                        view,
                        side,
                        diag_policy,
                        Executor::Seq,
                        stack,
                    )
                })
            }
            CholTask::Trsm { k, i } => {
                let dk = tile_dim(k);
                let di = tile_dim(i);

                match side {
                    Side::Lower => regions.with_read1_write1(k * mt + k, i * mt + k, |lkk, aik| {
                        let a = MatrixView::from_col_major(lkk, dk, dk)?;
                        let b = MatrixViewMut::from_col_major(aik, di, dk)?;
                        trsm(
                            OpSide::Right,
                            Side::Lower,
                            Diag::NonUnit,
                            ConjTrans::ConjTrans,
                            a,
                            b,
                            Executor::Seq,
                            stack,
                        )
                    }),
                    Side::Upper => regions.with_read1_write1(k * mt + k, k * mt + i, |ukk, aki| {
                        let a = MatrixView::from_col_major(ukk, dk, dk)?;
                        let b = MatrixViewMut::from_col_major(aki, dk, di)?;
                        trsm(
                            OpSide::Left,
                            Side::Upper,
                            Diag::NonUnit,
                            ConjTrans::ConjTrans,
                            a,
                            b,
                            Executor::Seq,
                            stack,
                        )
                    }),
                }
            }
            CholTask::Herk { k, i } => {
                let dk = tile_dim(k);
                let di = tile_dim(i);

                match side {
                    Side::Lower => regions.with_read1_write1(i * mt + k, i * mt + i, |lik, aii| {
                        let a = MatrixView::from_col_major(lik, di, dk)?;
                        let c = MatrixViewMut::from_col_major(aii, di, di)?;
                        herk(
                            Side::Lower,
                            HerkTrans::NoTrans,
                            a,
                            c,
                            Accum::Add,
                            -T::Real::ONE,
                            Executor::Seq,
                            stack,
                        )?;
                        Ok(())
                    }),
                    Side::Upper => regions.with_read1_write1(k * mt + i, i * mt + i, |uki, aii| {
                        let a = MatrixView::from_col_major(uki, dk, di)?;
                        let c = MatrixViewMut::from_col_major(aii, di, di)?;
                        herk(
                            Side::Upper,
                            HerkTrans::ConjTrans,
                            a,
                            c,
                            Accum::Add,
                            -T::Real::ONE,
                            Executor::Seq,
                            stack,
                        )?;
                        Ok(())
                    }),
                }
            }
            CholTask::Gemm { k, i, j } => {
                let dk = tile_dim(k);
                let di = tile_dim(i);
                let dj = tile_dim(j);

                match side {
                    Side::Lower => regions.with_read2_write1(
                        i * mt + k,
                        j * mt + k,
                        i * mt + j,
                        |lik, ljk, aij| {
                            let a = MatrixView::from_col_major(lik, di, dk)?;
                            let b = MatrixView::from_col_major(ljk, dj, dk)?;
                            let c = MatrixViewMut::from_col_major(aij, di, dj)?;
                            gemm_conj(
                                a,
                                Conj::No,
                                b.transpose(),
                                Conj::Yes,
                                c,
                                Accum::Add,
                                -T::ONE,
                                Executor::Seq,
                                stack,
                            )?;
                            Ok(())
                        },
                    ),
                    Side::Upper => regions.with_read2_write1(
                        k * mt + j,
                        k * mt + i,
                        j * mt + i,
                        |ukj, uki, aji| {
                            let a = MatrixView::from_col_major(ukj, dk, dj)?;
                            let b = MatrixView::from_col_major(uki, dk, di)?;
                            let c = MatrixViewMut::from_col_major(aji, dj, di)?;
                            gemm_conj(
                                a.transpose(),
                                Conj::Yes,
                                b,
                                Conj::No,
                                c,
                                Accum::Add,
                                -T::ONE,
                                Executor::Seq,
                                stack,
                            )?;
                            Ok(())
                        },
                    ),
                }
            }
        })
}

/// Convert `mat` into Morton Z-order [`TileMat<T>`] (`tile_size × tile_size`) and compute its
/// wave-free Tile-DAG Cholesky factor (`L` for [`Side::Lower`], `U` for [`Side::Upper`]).
///
/// # Errors
///
/// Returns [`SolveError`] if `mat` is non-square, not positive definite, `tile_size == 0`,
/// allocation fails, or execution is cancelled.
pub fn tile_cholesky<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    side: Side,
    tile_size: usize,
    exec: Executor<'_>,
    ws: &mut TileCholeskyWorkspace<T>,
) -> Result<TileMat<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let mut tiled = TileMat::try_from_matrix_view(mat, tile_size, tile_size)?;
    tile_cholesky_in_place(&mut tiled, side, HermitianDiagPolicy::Strict, exec, ws)?;
    Ok(tiled)
}

/// Solve `A * X = B` in place using a Cholesky factor stored in Morton [`TileMat<T>`].
///
/// Performs block-tiled forward and backward substitution directly over `factor`'s Morton tiles
/// with **zero heap allocations** when `ws` has been prepared or warmed up.
///
/// # Errors
///
/// Returns [`SolveError`] if dimensions do not match, `factor` is not square or has non-square
/// tiles, `factor` has a singular diagonal, or execution is cancelled.
pub fn tile_cholesky_solve_in_place<T: KernelScalar>(
    factor: &TileMat<T>,
    side: Side,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    ws: &mut TileCholeskyWorkspace<T>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if factor.nrows() != factor.ncols() {
        return Err(SolveError::NonSquare);
    }

    if factor.tile_rows() != factor.tile_cols() {
        return Err(SolveError::InvalidOption {
            name: "tile_size",
            requirement: "square tiles (tile_rows == tile_cols) are required",
        });
    }

    let n = factor.nrows();
    let nrhs = rhs.ncols();

    if rhs.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nrhs),
            actual: rhs.shape(),
        });
    }

    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let nb = factor.tile_rows();
    let mt = factor.num_tile_rows();
    let req = chol_solve_scratch_req::<T>(nb, nrhs, exec);
    ws.ensure_solve_scratch(req)?;
    let stack = MemStack::new(ws.solve_scratch.as_mut());

    match side {
        Side::Lower => {
            // 1. Forward solve: L * Y = B
            for k in 0..mt {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);
                let lkk = factor.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    lkk,
                    bk,
                    exec,
                    stack,
                )?;

                for i in (k + 1)..mt {
                    let ri = i * nb;
                    let hi = n.saturating_sub(ri).min(nb);
                    let lik = factor.tile_view(i, k)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(ri)?;
                    let bk_view = top.as_view().slice(r0..r0 + h, 0..nrhs)?;
                    let bi_mut = bot.into_slice(0..hi, 0..nrhs)?;
                    gemm_conj(
                        lik,
                        Conj::No,
                        bk_view,
                        Conj::No,
                        bi_mut,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }
            }

            // 2. Backward solve: L^H * X = Y
            for k in (0..mt).rev() {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);

                for i in (k + 1)..mt {
                    let ri = i * nb;
                    let hi = n.saturating_sub(ri).min(nb);
                    let lik = factor.tile_view(i, k)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(ri)?;
                    let xi_view = bot.as_view().slice(0..hi, 0..nrhs)?;
                    let bk_mut = top.into_slice(r0..r0 + h, 0..nrhs)?;
                    gemm_conj(
                        lik.transpose(),
                        Conj::Yes,
                        xi_view,
                        Conj::No,
                        bk_mut,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }

                let lkk = factor.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::ConjTrans,
                    lkk,
                    bk,
                    exec,
                    stack,
                )?;
            }
        }
        Side::Upper => {
            // 1. Forward solve: U^H * Y = B
            for k in 0..mt {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);
                let ukk = factor.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    ConjTrans::ConjTrans,
                    ukk,
                    bk,
                    exec,
                    stack,
                )?;

                for i in (k + 1)..mt {
                    let ri = i * nb;
                    let hi = n.saturating_sub(ri).min(nb);
                    let uki = factor.tile_view(k, i)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(ri)?;
                    let bk_view = top.as_view().slice(r0..r0 + h, 0..nrhs)?;
                    let bi_mut = bot.into_slice(0..hi, 0..nrhs)?;
                    gemm_conj(
                        uki.transpose(),
                        Conj::Yes,
                        bk_view,
                        Conj::No,
                        bi_mut,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }
            }

            // 2. Backward solve: U * X = Y
            for k in (0..mt).rev() {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);

                for i in (k + 1)..mt {
                    let ri = i * nb;
                    let hi = n.saturating_sub(ri).min(nb);
                    let uki = factor.tile_view(k, i)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(ri)?;
                    let xi_view = bot.as_view().slice(0..hi, 0..nrhs)?;
                    let bk_mut = top.into_slice(r0..r0 + h, 0..nrhs)?;
                    gemm_conj(
                        uki,
                        Conj::No,
                        xi_view,
                        Conj::No,
                        bk_mut,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }

                let ukk = factor.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    ukk,
                    bk,
                    exec,
                    stack,
                )?;
            }
        }
    }

    Ok(())
}
