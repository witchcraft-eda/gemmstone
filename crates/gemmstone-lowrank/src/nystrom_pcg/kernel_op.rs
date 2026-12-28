use super::ops::is_all_zero_vec;
use core::fmt;
use core::marker::PhantomData;
use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Executor, KernelScalar, LANE_ALIGN, LinOp, MatrixView,
    MatrixViewMut, MemStack, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_kernels::{gemm_conj, gemm_scratch_req};

/// Default L1-friendly tile edge for [`KernelLinOp`].
const DEFAULT_KERNEL_TILE_SIZE: usize = 64;

/// Matrix-free symmetric/Hermitian kernel operator backed by an entry-evaluation closure
/// `eval(i, j) -> T`.
///
/// Implements [`LinOp<T>`] without allocating an `n × n` matrix, using cache-tiled single-vector
/// (`apply`) and BLAS-3 tile-batched multi-column (`apply_block`) evaluation with parallel row
/// splitting across [`Executor`] lanes.
pub struct KernelLinOp<T: KernelScalar, F> {
    n: usize,
    eval: F,
    tile_size: usize,
    _marker: PhantomData<fn() -> T>,
}

impl<T: KernelScalar, F> fmt::Debug for KernelLinOp<T, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelLinOp")
            .field("n", &self.n)
            .field("tile_size", &self.tile_size)
            .finish()
    }
}

impl<T: KernelScalar, F> KernelLinOp<T, F>
where
    F: Fn(usize, usize) -> T + Sync,
{
    /// Construct an `n × n` matrix-free kernel operator from entry evaluator `eval(i, j)`.
    #[inline]
    pub fn new(n: usize, eval: F) -> Self {
        Self {
            n,
            eval,
            tile_size: DEFAULT_KERNEL_TILE_SIZE,
            _marker: PhantomData,
        }
    }

    /// Override the cache tile edge length (clamped to at least `1`).
    #[inline]
    pub fn with_tile_size(mut self, tile_size: usize) -> Self {
        self.tile_size = tile_size.max(1);
        self
    }

    /// Matrix dimension `n`.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Cache tile edge length used for tiled operator evaluation.
    #[inline]
    pub const fn tile_size(&self) -> usize {
        self.tile_size
    }

    #[inline]
    fn eval_entry(&self, trans: ConjTrans, row: usize, col: usize) -> T {
        match trans {
            ConjTrans::NoTrans => (self.eval)(row, col),
            ConjTrans::Trans => (self.eval)(col, row),
            ConjTrans::ConjTrans => (self.eval)(col, row).conj(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_vec_strip(
        &self,
        trans: ConjTrans,
        row_start: usize,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let rows = y.len();
        let tb = self.tile_size;

        if exec.lanes() > 1 && rows >= tb.saturating_mul(2) {
            let mid = ((rows / 2) / tb).max(1) * tb;
            let mid = mid.min(rows - 1);
            let (y_top, y_bot) = y.split_at(mid)?;

            let (r_top, r_bot) = exec.join(
                stack,
                |e_top, s_top| {
                    self.apply_vec_strip(trans, row_start, x, y_top, accum, alpha, e_top, s_top)
                },
                |e_bot, s_bot| {
                    self.apply_vec_strip(
                        trans,
                        row_start + mid,
                        x,
                        y_bot,
                        accum,
                        alpha,
                        e_bot,
                        s_bot,
                    )
                },
            );

            r_top?;
            r_bot?;

            return Ok(());
        }

        let n = self.n;
        let unit_alpha = alpha == T::ONE;
        let mut r_rel = 0usize;

        while r_rel + 4 <= rows {
            if r_rel.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let gi0 = row_start + r_rel;
            let gi1 = gi0 + 1;
            let gi2 = gi0 + 2;
            let gi3 = gi0 + 3;

            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;

            for j0 in (0..n).step_by(tb) {
                let j_end = (j0 + tb).min(n);

                for j in j0..j_end {
                    let xj = x[j];
                    s0 = Arithmetic::mul_add(self.eval_entry(trans, gi0, j), xj, s0);
                    s1 = Arithmetic::mul_add(self.eval_entry(trans, gi1, j), xj, s1);
                    s2 = Arithmetic::mul_add(self.eval_entry(trans, gi2, j), xj, s2);
                    s3 = Arithmetic::mul_add(self.eval_entry(trans, gi3, j), xj, s3);
                }
            }

            let sums = [s0, s1, s2, s3];

            for (off, sum) in sums.into_iter().enumerate() {
                let scaled = if unit_alpha {
                    sum
                } else {
                    KernelScalar::mul_fast(alpha, sum)
                };

                y[r_rel + off] = if accum == Accum::Replace {
                    scaled
                } else {
                    y[r_rel + off] + scaled
                };
            }

            r_rel += 4;
        }

        while r_rel < rows {
            let gi = row_start + r_rel;
            let mut sum = T::ZERO;

            for j in 0..n {
                sum = Arithmetic::mul_add(self.eval_entry(trans, gi, j), x[j], sum);
            }

            let scaled = if unit_alpha {
                sum
            } else {
                KernelScalar::mul_fast(alpha, sum)
            };

            y[r_rel] = if accum == Accum::Replace {
                scaled
            } else {
                y[r_rel] + scaled
            };

            r_rel += 1;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_block_strip(
        &self,
        trans: ConjTrans,
        row_start: usize,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let rows = y.nrows();
        let nrhs = x.ncols();
        let tb = self.tile_size.min(self.n).max(1);

        if exec.lanes() > 1 && rows >= tb.saturating_mul(2) {
            let mid = ((rows / 2) / tb).max(1) * tb;
            let mid = mid.min(rows - 1);
            let (y_top, y_bot) = y.split_at_rows(mid)?;

            let (r_top, r_bot) = exec.join(
                stack,
                |e_top, s_top| {
                    self.apply_block_strip(trans, row_start, x, y_top, accum, alpha, e_top, s_top)
                },
                |e_bot, s_bot| {
                    self.apply_block_strip(
                        trans,
                        row_start + mid,
                        x,
                        y_bot,
                        accum,
                        alpha,
                        e_bot,
                        s_bot,
                    )
                },
            );

            r_top?;
            r_bot?;

            return Ok(());
        }

        let n = self.n;
        let tile_req = kernel_block_lane_req::<T>(tb, nrhs);

        if stack.can_hold(tile_req) {
            let (mut k_tile, sub_stack) =
                stack.make_aligned_with::<T>(tb * tb, LANE_ALIGN, |_| T::ZERO);

            for i_rel in (0..rows).step_by(tb) {
                exec.check_cancelled()?;

                let ib = tb.min(rows - i_rel);
                let mut y_tile = y.slice_mut(i_rel..(i_rel + ib), 0..nrhs)?;

                for j0 in (0..n).step_by(tb) {
                    let jb = tb.min(n - j0);

                    for ii in 0..ib {
                        let gi = row_start + i_rel + ii;
                        let row_off = ii * jb;

                        for jj in 0..jb {
                            k_tile[row_off + jj] = self.eval_entry(trans, gi, j0 + jj);
                        }
                    }

                    let k_view = MatrixView::from_row_major(&k_tile[..ib * jb], ib, jb)?;
                    let x_tile = x.slice(j0..(j0 + jb), 0..nrhs)?;
                    let tile_accum = if j0 == 0 { accum } else { Accum::Add };

                    gemm_conj(
                        k_view,
                        Conj::No,
                        x_tile,
                        Conj::No,
                        y_tile.reborrow(),
                        tile_accum,
                        alpha,
                        Executor::Seq,
                        sub_stack,
                    )?;
                }
            }

            return Ok(());
        }

        // Allocation-free fallback when caller did not pre-size block scratch.
        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let unit_alpha = alpha == T::ONE;

        for i_rel in 0..rows {
            if i_rel.is_multiple_of(32) {
                exec.check_cancelled()?;
            }

            let gi = row_start + i_rel;

            for j in 0..n {
                let raw = self.eval_entry(trans, gi, j);
                let val = if unit_alpha {
                    raw
                } else {
                    KernelScalar::mul_fast(alpha, raw)
                };

                for col in 0..nrhs {
                    y[(i_rel, col)] = Arithmetic::mul_add(val, x[(j, col)], y[(i_rel, col)]);
                }
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar, F> LinOp<T> for KernelLinOp<T, F>
where
    F: Fn(usize, usize) -> T + Sync,
{
    #[inline]
    fn nrows(&self) -> usize {
        self.n
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.n
    }

    #[inline]
    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        if self.n == 0 || nrhs < 2 {
            return StackReq::EMPTY;
        }

        let tb = self.tile_size.min(self.n).max(1);

        exec.fission_scratch_req(kernel_block_lane_req::<T>(tb, nrhs))
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if x.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, 1),
                actual: (y.len(), 1),
            });
        }

        if self.n == 0 || alpha == T::ZERO || is_all_zero_vec(x) {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }

            return Ok(());
        }

        self.apply_vec_strip(trans, 0, x, y, accum, alpha, exec, scratch)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let nrhs = x.ncols();

        if x.nrows() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, nrhs),
                actual: x.shape(),
            });
        }

        if y.shape() != (self.n, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, nrhs),
                actual: y.shape(),
            });
        }

        if self.n == 0 || nrhs == 0 || alpha == T::ZERO {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }

            return Ok(());
        }

        if nrhs == 1 {
            return self.apply_trans(
                trans,
                x.column(0)?,
                y.into_column(0)?,
                accum,
                alpha,
                exec,
                scratch,
            );
        }

        self.apply_block_strip(trans, 0, x, y, accum, alpha, exec, scratch)
    }
}

#[inline]
fn kernel_block_lane_req<T: KernelScalar>(tb: usize, nrhs: usize) -> StackReq {
    StackReq::new_aligned::<T>(tb.saturating_mul(tb), LANE_ALIGN).and(gemm_scratch_req::<T>(
        tb,
        tb,
        nrhs,
        Executor::Seq,
    ))
}
