use crate::aca::LowRankBlock;
use crate::util::{gemm_alloc, gemm_into};
use alloc::boxed::Box;
use gemmstone_core::{
    Accum, ConjTrans, KernelScalar, MatrixView, MatrixViewMut, SolveError, VectorView,
    VectorViewMut,
};
use gemmstone_kernels::gemv;
use gemmstone_matrix::Mat;

#[derive(Clone, Debug)]
pub(super) enum HBlock<T: KernelScalar> {
    Dense(Mat<T>),
    LowRank(LowRankBlock<T>),
    Block2x2 {
        nrows: usize,
        ncols: usize,
        row_split: usize,
        col_split: usize,
        children: Box<[[HBlock<T>; 2]; 2]>,
    },
    Block2x1 {
        nrows: usize,
        ncols: usize,
        row_split: usize,
        children: Box<[HBlock<T>; 2]>,
    },
    Block1x2 {
        nrows: usize,
        ncols: usize,
        col_split: usize,
        children: Box<[HBlock<T>; 2]>,
    },
}

impl<T: KernelScalar> HBlock<T> {
    pub(super) fn nrows(&self) -> usize {
        match self {
            Self::Dense(d) => d.nrows(),
            Self::LowRank(lr) => lr.nrows(),
            Self::Block2x2 { nrows, .. }
            | Self::Block2x1 { nrows, .. }
            | Self::Block1x2 { nrows, .. } => *nrows,
        }
    }

    pub(super) fn ncols(&self) -> usize {
        match self {
            Self::Dense(d) => d.ncols(),
            Self::LowRank(lr) => lr.ncols(),
            Self::Block2x2 { ncols, .. }
            | Self::Block2x1 { ncols, .. }
            | Self::Block1x2 { ncols, .. } => *ncols,
        }
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    pub(super) fn dense_entries(&self) -> usize {
        match self {
            Self::Dense(d) => d.nrows().saturating_mul(d.ncols()),
            Self::LowRank(_) => 0,
            Self::Block2x2 { children, .. } => {
                children[0][0].dense_entries()
                    + children[0][1].dense_entries()
                    + children[1][0].dense_entries()
                    + children[1][1].dense_entries()
            }
            Self::Block2x1 { children, .. } | Self::Block1x2 { children, .. } => {
                children[0].dense_entries() + children[1].dense_entries()
            }
        }
    }

    pub(super) fn low_rank_entries(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::LowRank(lr) => lr.storage_entries(),
            Self::Block2x2 { children, .. } => {
                children[0][0].low_rank_entries()
                    + children[0][1].low_rank_entries()
                    + children[1][0].low_rank_entries()
                    + children[1][1].low_rank_entries()
            }
            Self::Block2x1 { children, .. } | Self::Block1x2 { children, .. } => {
                children[0].low_rank_entries() + children[1].low_rank_entries()
            }
        }
    }

    pub(super) fn max_block_rank(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::LowRank(lr) => lr.rank(),
            Self::Block2x2 { children, .. } => children[0][0]
                .max_block_rank()
                .max(children[0][1].max_block_rank())
                .max(children[1][0].max_block_rank())
                .max(children[1][1].max_block_rank()),
            Self::Block2x1 { children, .. } | Self::Block1x2 { children, .. } => children[0]
                .max_block_rank()
                .max(children[1].max_block_rank()),
        }
    }

    pub(super) fn scale(&self, alpha: T) -> Self {
        match self {
            Self::Dense(d) => Self::Dense(d.scale(alpha)),
            Self::LowRank(lr) => Self::LowRank(lr.scale(alpha)),
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => Self::Block2x2 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                col_split: *col_split,
                children: Box::new([
                    [children[0][0].scale(alpha), children[0][1].scale(alpha)],
                    [children[1][0].scale(alpha), children[1][1].scale(alpha)],
                ]),
            },
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => Self::Block2x1 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                children: Box::new([children[0].scale(alpha), children[1].scale(alpha)]),
            },
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => Self::Block1x2 {
                nrows: *nrows,
                ncols: *ncols,
                col_split: *col_split,
                children: Box::new([children[0].scale(alpha), children[1].scale(alpha)]),
            },
        }
    }

    fn write_to_dense(&self, mut dst: MatrixViewMut<'_, T>) {
        match self {
            Self::Dense(d) => {
                dst.copy_from(d.view()).expect("dense copy shape");
            }
            Self::LowRank(lr) => {
                let d = lr.to_dense();
                dst.copy_from(d.view()).expect("low-rank copy shape");
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => {
                children[0][0]
                    .write_to_dense(dst.slice_mut(0..*row_split, 0..*col_split).expect("slice"));
                children[0][1].write_to_dense(
                    dst.slice_mut(0..*row_split, *col_split..*ncols)
                        .expect("slice"),
                );
                children[1][0].write_to_dense(
                    dst.slice_mut(*row_split..*nrows, 0..*col_split)
                        .expect("slice"),
                );
                children[1][1].write_to_dense(
                    dst.slice_mut(*row_split..*nrows, *col_split..*ncols)
                        .expect("slice"),
                );
            }
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => {
                children[0].write_to_dense(dst.slice_mut(0..*row_split, 0..*ncols).expect("slice"));
                children[1]
                    .write_to_dense(dst.slice_mut(*row_split..*nrows, 0..*ncols).expect("slice"));
            }
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => {
                children[0].write_to_dense(dst.slice_mut(0..*nrows, 0..*col_split).expect("slice"));
                children[1]
                    .write_to_dense(dst.slice_mut(0..*nrows, *col_split..*ncols).expect("slice"));
            }
        }
    }

    pub(super) fn to_dense(&self) -> Mat<T> {
        let mut out = Mat::zeros(self.nrows(), self.ncols());
        self.write_to_dense(out.view_mut());

        out
    }

    pub(super) fn matvec_add(
        &self,
        trans: ConjTrans,
        alpha: T,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        lr_buf: &mut [T],
    ) -> Result<(), SolveError> {
        match self {
            Self::Dense(d) => {
                gemv(d.view(), trans, x, y, Accum::Add, alpha)?;
            }
            Self::LowRank(lr) => {
                lr.matvec_add_with_buf(alpha, x, y, trans, lr_buf)?;
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split)?;
                    let x1 = x.slice(*col_split..*ncols)?;
                    let (mut y0, mut y1) = y.split_at(*row_split)?;

                    children[0][0].matvec_add(trans, alpha, x0, y0.reborrow(), lr_buf)?;
                    children[0][1].matvec_add(trans, alpha, x1, y0, lr_buf)?;
                    children[1][0].matvec_add(trans, alpha, x0, y1.reborrow(), lr_buf)?;
                    children[1][1].matvec_add(trans, alpha, x1, y1, lr_buf)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split)?;
                    let x1 = x.slice(*row_split..*nrows)?;
                    let (mut y0, mut y1) = y.split_at(*col_split)?;

                    children[0][0].matvec_add(trans, alpha, x0, y0.reborrow(), lr_buf)?;
                    children[1][0].matvec_add(trans, alpha, x1, y0, lr_buf)?;
                    children[0][1].matvec_add(trans, alpha, x0, y1.reborrow(), lr_buf)?;
                    children[1][1].matvec_add(trans, alpha, x1, y1, lr_buf)?;
                }
            },
            Self::Block2x1 {
                nrows,
                row_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (y0, y1) = y.split_at(*row_split)?;
                    children[0].matvec_add(trans, alpha, x, y0, lr_buf)?;
                    children[1].matvec_add(trans, alpha, x, y1, lr_buf)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split)?;
                    let x1 = x.slice(*row_split..*nrows)?;
                    children[0].matvec_add(trans, alpha, x0, y.reborrow(), lr_buf)?;
                    children[1].matvec_add(trans, alpha, x1, y, lr_buf)?;
                }
            },
            Self::Block1x2 {
                ncols,
                col_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split)?;
                    let x1 = x.slice(*col_split..*ncols)?;
                    children[0].matvec_add(trans, alpha, x0, y.reborrow(), lr_buf)?;
                    children[1].matvec_add(trans, alpha, x1, y, lr_buf)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (y0, y1) = y.split_at(*col_split)?;
                    children[0].matvec_add(trans, alpha, x, y0, lr_buf)?;
                    children[1].matvec_add(trans, alpha, x, y1, lr_buf)?;
                }
            },
        }

        Ok(())
    }

    pub(super) fn apply_mat_add(
        &self,
        trans: ConjTrans,
        alpha: T,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        let nrhs = x.ncols();

        if nrhs == 0 || alpha == T::ZERO {
            return Ok(());
        }

        match self {
            Self::Dense(d) => {
                gemm_into(d.view(), trans, x, ConjTrans::NoTrans, y, Accum::Add, alpha)?;
            }
            Self::LowRank(lr) => {
                if lr.rank() == 0 {
                    return Ok(());
                }

                match trans {
                    ConjTrans::NoTrans => {
                        let tmp = gemm_alloc(
                            lr.v(),
                            ConjTrans::ConjTrans,
                            x,
                            ConjTrans::NoTrans,
                            T::ONE,
                        )?;
                        gemm_into(
                            lr.u(),
                            ConjTrans::NoTrans,
                            tmp.view(),
                            ConjTrans::NoTrans,
                            y,
                            Accum::Add,
                            alpha,
                        )?;
                    }
                    ConjTrans::ConjTrans => {
                        let tmp = gemm_alloc(
                            lr.u(),
                            ConjTrans::ConjTrans,
                            x,
                            ConjTrans::NoTrans,
                            T::ONE,
                        )?;
                        gemm_into(
                            lr.v(),
                            ConjTrans::NoTrans,
                            tmp.view(),
                            ConjTrans::NoTrans,
                            y,
                            Accum::Add,
                            alpha,
                        )?;
                    }
                    ConjTrans::Trans => {
                        let tmp =
                            gemm_alloc(lr.u(), ConjTrans::Trans, x, ConjTrans::NoTrans, T::ONE)?;
                        let v_conj =
                            Mat::try_from_fn(lr.ncols(), lr.rank(), |i, j| lr.v()[(i, j)].conj())?;
                        gemm_into(
                            v_conj.view(),
                            ConjTrans::NoTrans,
                            tmp.view(),
                            ConjTrans::NoTrans,
                            y,
                            Accum::Add,
                            alpha,
                        )?;
                    }
                }
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split, 0..nrhs)?;
                    let x1 = x.slice(*col_split..*ncols, 0..nrhs)?;
                    let (mut y0, mut y1) = y.split_at_rows(*row_split)?;

                    children[0][0].apply_mat_add(trans, alpha, x0, y0.reborrow())?;
                    children[0][1].apply_mat_add(trans, alpha, x1, y0)?;
                    children[1][0].apply_mat_add(trans, alpha, x0, y1.reborrow())?;
                    children[1][1].apply_mat_add(trans, alpha, x1, y1)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split, 0..nrhs)?;
                    let x1 = x.slice(*row_split..*nrows, 0..nrhs)?;
                    let (mut y0, mut y1) = y.split_at_rows(*col_split)?;

                    children[0][0].apply_mat_add(trans, alpha, x0, y0.reborrow())?;
                    children[1][0].apply_mat_add(trans, alpha, x1, y0)?;
                    children[0][1].apply_mat_add(trans, alpha, x0, y1.reborrow())?;
                    children[1][1].apply_mat_add(trans, alpha, x1, y1)?;
                }
            },
            Self::Block2x1 {
                nrows,
                row_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (y0, y1) = y.split_at_rows(*row_split)?;
                    children[0].apply_mat_add(trans, alpha, x, y0)?;
                    children[1].apply_mat_add(trans, alpha, x, y1)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split, 0..nrhs)?;
                    let x1 = x.slice(*row_split..*nrows, 0..nrhs)?;
                    children[0].apply_mat_add(trans, alpha, x0, y.reborrow())?;
                    children[1].apply_mat_add(trans, alpha, x1, y)?;
                }
            },
            Self::Block1x2 {
                ncols,
                col_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split, 0..nrhs)?;
                    let x1 = x.slice(*col_split..*ncols, 0..nrhs)?;
                    children[0].apply_mat_add(trans, alpha, x0, y.reborrow())?;
                    children[1].apply_mat_add(trans, alpha, x1, y)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (y0, y1) = y.split_at_rows(*col_split)?;
                    children[0].apply_mat_add(trans, alpha, x, y0)?;
                    children[1].apply_mat_add(trans, alpha, x, y1)?;
                }
            },
        }

        Ok(())
    }

    pub(super) fn apply_mat(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
    ) -> Result<Mat<T>, SolveError> {
        let out_rows = match trans {
            ConjTrans::NoTrans => self.nrows(),
            ConjTrans::Trans | ConjTrans::ConjTrans => self.ncols(),
        };
        let mut y = Mat::try_zeros(out_rows, x.ncols())?;
        self.apply_mat_add(trans, T::ONE, x, y.view_mut())?;

        Ok(y)
    }

    pub(super) fn to_low_rank(
        &self,
        tol: f64,
        max_rank: usize,
    ) -> Result<LowRankBlock<T>, SolveError> {
        match self {
            Self::LowRank(lr) => lr.recompress(tol, max_rank),
            Self::Dense(d) => LowRankBlock::from_dense_truncated(d.view(), tol, max_rank),
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => {
                let b00 = children[0][0].to_low_rank(tol, max_rank)?;
                let b01 = children[0][1].to_low_rank(tol, max_rank)?;
                let b10 = children[1][0].to_low_rank(tol, max_rank)?;
                let b11 = children[1][1].to_low_rank(tol, max_rank)?;

                let r00 = b00.rank();
                let r01 = b01.rank();
                let r10 = b10.rank();
                let r11 = b11.rank();
                let total_r = r00 + r01 + r10 + r11;

                if total_r == 0 {
                    return Ok(LowRankBlock::zeros(*nrows, *ncols));
                }

                let mut u = Mat::try_zeros(*nrows, total_r)?;
                let mut v = Mat::try_zeros(*ncols, total_r)?;

                let mut off = 0usize;
                copy_submatrix(b00.u(), u.slice_mut(0..*row_split, off..off + r00)?);
                copy_submatrix(b00.v(), v.slice_mut(0..*col_split, off..off + r00)?);
                off += r00;

                copy_submatrix(b01.u(), u.slice_mut(0..*row_split, off..off + r01)?);
                copy_submatrix(b01.v(), v.slice_mut(*col_split..*ncols, off..off + r01)?);
                off += r01;

                copy_submatrix(b10.u(), u.slice_mut(*row_split..*nrows, off..off + r10)?);
                copy_submatrix(b10.v(), v.slice_mut(0..*col_split, off..off + r10)?);
                off += r10;

                copy_submatrix(b11.u(), u.slice_mut(*row_split..*nrows, off..off + r11)?);
                copy_submatrix(b11.v(), v.slice_mut(*col_split..*ncols, off..off + r11)?);

                LowRankBlock::from_factors(u, v)?.recompress(tol, max_rank)
            }
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => {
                let b0 = children[0].to_low_rank(tol, max_rank)?;
                let b1 = children[1].to_low_rank(tol, max_rank)?;
                let r0 = b0.rank();
                let r1 = b1.rank();
                let total_r = r0 + r1;

                if total_r == 0 {
                    return Ok(LowRankBlock::zeros(*nrows, *ncols));
                }

                let mut u = Mat::try_zeros(*nrows, total_r)?;
                let mut v = Mat::try_zeros(*ncols, total_r)?;

                copy_submatrix(b0.u(), u.slice_mut(0..*row_split, 0..r0)?);
                copy_submatrix(b0.v(), v.slice_mut(0..*ncols, 0..r0)?);
                copy_submatrix(b1.u(), u.slice_mut(*row_split..*nrows, r0..total_r)?);
                copy_submatrix(b1.v(), v.slice_mut(0..*ncols, r0..total_r)?);

                LowRankBlock::from_factors(u, v)?.recompress(tol, max_rank)
            }
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => {
                let b0 = children[0].to_low_rank(tol, max_rank)?;
                let b1 = children[1].to_low_rank(tol, max_rank)?;
                let r0 = b0.rank();
                let r1 = b1.rank();
                let total_r = r0 + r1;

                if total_r == 0 {
                    return Ok(LowRankBlock::zeros(*nrows, *ncols));
                }

                let mut u = Mat::try_zeros(*nrows, total_r)?;
                let mut v = Mat::try_zeros(*ncols, total_r)?;

                copy_submatrix(b0.u(), u.slice_mut(0..*nrows, 0..r0)?);
                copy_submatrix(b0.v(), v.slice_mut(0..*col_split, 0..r0)?);
                copy_submatrix(b1.u(), u.slice_mut(0..*nrows, r0..total_r)?);
                copy_submatrix(b1.v(), v.slice_mut(*col_split..*ncols, r0..total_r)?);

                LowRankBlock::from_factors(u, v)?.recompress(tol, max_rank)
            }
        }
    }

    pub(super) fn add_low_rank_in_place(
        &mut self,
        lr: &LowRankBlock<T>,
        tol: f64,
        max_rank: usize,
    ) -> Result<(), SolveError> {
        if lr.rank() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(d) => {
                gemm_into(
                    lr.u(),
                    ConjTrans::NoTrans,
                    lr.v(),
                    ConjTrans::ConjTrans,
                    d.view_mut(),
                    Accum::Add,
                    T::ONE,
                )?;
            }
            Self::LowRank(cur) => {
                *cur = cur.add_formatted(lr, tol, max_rank)?;
            }
            Self::Block2x2 {
                row_split,
                col_split,
                children,
                ..
            } => {
                let (top, bot) = lr.split_rows(*row_split)?;
                let (lr00, lr01) = top.split_cols(*col_split)?;
                let (lr10, lr11) = bot.split_cols(*col_split)?;

                children[0][0].add_low_rank_in_place(&lr00, tol, max_rank)?;
                children[0][1].add_low_rank_in_place(&lr01, tol, max_rank)?;
                children[1][0].add_low_rank_in_place(&lr10, tol, max_rank)?;
                children[1][1].add_low_rank_in_place(&lr11, tol, max_rank)?;
            }
            Self::Block2x1 {
                row_split,
                children,
                ..
            } => {
                let (top, bot) = lr.split_rows(*row_split)?;
                children[0].add_low_rank_in_place(&top, tol, max_rank)?;
                children[1].add_low_rank_in_place(&bot, tol, max_rank)?;
            }
            Self::Block1x2 {
                col_split,
                children,
                ..
            } => {
                let (left, right) = lr.split_cols(*col_split)?;
                children[0].add_low_rank_in_place(&left, tol, max_rank)?;
                children[1].add_low_rank_in_place(&right, tol, max_rank)?;
            }
        }

        Ok(())
    }

    pub(super) fn add_dense_in_place(
        &mut self,
        dense: MatrixView<'_, T>,
        tol: f64,
        max_rank: usize,
    ) -> Result<(), SolveError> {
        match self {
            Self::Dense(d) => {
                let (m, n) = d.shape();

                for j in 0..n {
                    for i in 0..m {
                        d[(i, j)] += dense[(i, j)];
                    }
                }
            }
            Self::LowRank(cur) => {
                let lr_d = LowRankBlock::from_dense_truncated(dense, tol, max_rank)?;
                *cur = cur.add_formatted(&lr_d, tol, max_rank)?;
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => {
                children[0][0].add_dense_in_place(
                    dense.slice(0..*row_split, 0..*col_split)?,
                    tol,
                    max_rank,
                )?;
                children[0][1].add_dense_in_place(
                    dense.slice(0..*row_split, *col_split..*ncols)?,
                    tol,
                    max_rank,
                )?;
                children[1][0].add_dense_in_place(
                    dense.slice(*row_split..*nrows, 0..*col_split)?,
                    tol,
                    max_rank,
                )?;
                children[1][1].add_dense_in_place(
                    dense.slice(*row_split..*nrows, *col_split..*ncols)?,
                    tol,
                    max_rank,
                )?;
            }
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => {
                children[0].add_dense_in_place(
                    dense.slice(0..*row_split, 0..*ncols)?,
                    tol,
                    max_rank,
                )?;
                children[1].add_dense_in_place(
                    dense.slice(*row_split..*nrows, 0..*ncols)?,
                    tol,
                    max_rank,
                )?;
            }
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => {
                children[0].add_dense_in_place(
                    dense.slice(0..*nrows, 0..*col_split)?,
                    tol,
                    max_rank,
                )?;
                children[1].add_dense_in_place(
                    dense.slice(0..*nrows, *col_split..*ncols)?,
                    tol,
                    max_rank,
                )?;
            }
        }

        Ok(())
    }

    pub(super) fn add_formatted(
        &self,
        other: &Self,
        tol: f64,
        max_rank: usize,
    ) -> Result<Self, SolveError> {
        if self.shape() != other.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: self.shape(),
                actual: other.shape(),
            });
        }

        match (self, other) {
            (Self::Dense(a), Self::Dense(b)) => {
                let mut out = a.clone();
                let (m, n) = out.shape();

                for j in 0..n {
                    for i in 0..m {
                        out[(i, j)] += b[(i, j)];
                    }
                }

                Ok(Self::Dense(out))
            }
            (Self::LowRank(a), Self::LowRank(b)) => {
                Ok(Self::LowRank(a.add_formatted(b, tol, max_rank)?))
            }
            (Self::Dense(a), Self::LowRank(b)) | (Self::LowRank(b), Self::Dense(a)) => {
                let mut out = Self::Dense(a.clone());
                out.add_low_rank_in_place(b, tol, max_rank)?;
                Ok(out)
            }
            (
                Self::Block2x2 {
                    nrows,
                    ncols,
                    row_split: rs_a,
                    col_split: cs_a,
                    children: ch_a,
                },
                Self::Block2x2 {
                    row_split: rs_b,
                    col_split: cs_b,
                    children: ch_b,
                    ..
                },
            ) if rs_a == rs_b && cs_a == cs_b => Ok(Self::Block2x2 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *rs_a,
                col_split: *cs_a,
                children: Box::new([
                    [
                        ch_a[0][0].add_formatted(&ch_b[0][0], tol, max_rank)?,
                        ch_a[0][1].add_formatted(&ch_b[0][1], tol, max_rank)?,
                    ],
                    [
                        ch_a[1][0].add_formatted(&ch_b[1][0], tol, max_rank)?,
                        ch_a[1][1].add_formatted(&ch_b[1][1], tol, max_rank)?,
                    ],
                ]),
            }),
            (
                Self::Block2x1 {
                    nrows,
                    ncols,
                    row_split: rs_a,
                    children: ch_a,
                },
                Self::Block2x1 {
                    row_split: rs_b,
                    children: ch_b,
                    ..
                },
            ) if rs_a == rs_b => Ok(Self::Block2x1 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *rs_a,
                children: Box::new([
                    ch_a[0].add_formatted(&ch_b[0], tol, max_rank)?,
                    ch_a[1].add_formatted(&ch_b[1], tol, max_rank)?,
                ]),
            }),
            (
                Self::Block1x2 {
                    nrows,
                    ncols,
                    col_split: cs_a,
                    children: ch_a,
                },
                Self::Block1x2 {
                    col_split: cs_b,
                    children: ch_b,
                    ..
                },
            ) if cs_a == cs_b => Ok(Self::Block1x2 {
                nrows: *nrows,
                ncols: *ncols,
                col_split: *cs_a,
                children: Box::new([
                    ch_a[0].add_formatted(&ch_b[0], tol, max_rank)?,
                    ch_a[1].add_formatted(&ch_b[1], tol, max_rank)?,
                ]),
            }),
            (sub, Self::LowRank(lr)) | (Self::LowRank(lr), sub) => {
                let mut out = sub.clone();
                out.add_low_rank_in_place(lr, tol, max_rank)?;
                Ok(out)
            }
            (sub, Self::Dense(d)) | (Self::Dense(d), sub) => {
                let mut out = sub.clone();
                out.add_dense_in_place(d.view(), tol, max_rank)?;
                Ok(out)
            }
            (a, b) => {
                let mut out = a.clone();
                let b_dense = b.to_dense();
                out.add_dense_in_place(b_dense.view(), tol, max_rank)?;
                Ok(out)
            }
        }
    }
}

fn copy_submatrix<T: KernelScalar>(src: MatrixView<'_, T>, mut dst: MatrixViewMut<'_, T>) {
    if src.nrows() == 0 || src.ncols() == 0 {
        return;
    }

    dst.copy_from(src).expect("submatrix copy dimensions match");
}
