use super::block::HBlock;
use super::cluster::ClusterTree;
use super::matrix::HMatrix;
use crate::aca::LowRankBlock;
use crate::util::{adjoint_mat, check_matrix_finite, gemm_alloc, gemm_into, validate_tol};
use alloc::boxed::Box;
use gemmstone_core::{
    Accum, ConjTrans, Diag, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut,
    MemBuffer, MemStack, OpSide, Preconditioner, Scratch, Side, SolveError, StackReq, VectorView,
    VectorViewMut, checked_div_scale,
};
use gemmstone_dense::Lu;
use gemmstone_kernels::{trsm, trsm_scratch_req};
use gemmstone_matrix::Mat;

#[derive(Clone, Debug)]
enum HBlockLu<T: KernelScalar> {
    Dense(Lu<T>),
    Block2x2 {
        split: usize,
        lu11: Box<HBlockLu<T>>,
        u12: Box<HBlock<T>>,
        l21: Box<HBlock<T>>,
        lu22: Box<HBlockLu<T>>,
    },
}

impl<T: KernelScalar> HBlockLu<T> {
    fn nrows(&self) -> usize {
        match self {
            Self::Dense(lu) => lu.nrows(),
            Self::Block2x2 { lu11, lu22, .. } => lu11.nrows() + lu22.nrows(),
        }
    }

    fn max_leaf_dim(&self) -> usize {
        match self {
            Self::Dense(lu) => lu.nrows(),
            Self::Block2x2 { lu11, lu22, .. } => lu11.max_leaf_dim().max(lu22.max_leaf_dim()),
        }
    }

    fn max_offdiag_rank(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::Block2x2 {
                lu11,
                u12,
                l21,
                lu22,
                ..
            } => lu11
                .max_offdiag_rank()
                .max(lu22.max_offdiag_rank())
                .max(u12.max_block_rank())
                .max(l21.max_block_rank()),
        }
    }

    fn factor(block: &HBlock<T>, tol: f64, max_rank: usize) -> Result<Self, SolveError> {
        match block {
            HBlock::Dense(d) => Ok(Self::Dense(Lu::new(d.view())?)),
            HBlock::LowRank(lr) => Ok(Self::Dense(Lu::new(lr.to_dense().view())?)),
            HBlock::Block2x2 {
                row_split,
                col_split,
                children,
                ..
            } if row_split == col_split => {
                let lu11 = Self::factor(&children[0][0], tol, max_rank)?;
                let u12 = solve_lower_left(&lu11, &children[0][1], tol, max_rank)?;
                let l21 = solve_upper_right(&lu11, &children[1][0], tol, max_rank)?;

                let mut schur = children[1][1].clone();
                formatted_mul_sub(&mut schur, &l21, &u12, tol, max_rank)?;

                let lu22 = Self::factor(&schur, tol, max_rank)?;

                Ok(Self::Block2x2 {
                    split: *row_split,
                    lu11: Box::new(lu11),
                    u12: Box::new(u12),
                    l21: Box::new(l21),
                    lu22: Box::new(lu22),
                })
            }
            other => Ok(Self::Dense(Lu::new(other.to_dense().view())?)),
        }
    }

    /// Solve `op(L) * X = B` in place for multi-RHS dense `rhs`.
    fn solve_l_mat_in_place(
        &self,
        rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
    ) -> Result<(), SolveError> {
        let nrhs = rhs.ncols();

        if nrhs == 0 || self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_l_mat(lu, rhs, trans),
            Self::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu11.solve_l_mat_in_place(top.reborrow(), ConjTrans::NoTrans)?;
                    l21.apply_mat_add(ConjTrans::NoTrans, -T::ONE, top.as_view(), bot.reborrow())?;
                    lu22.solve_l_mat_in_place(bot, ConjTrans::NoTrans)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu22.solve_l_mat_in_place(bot.reborrow(), trans)?;
                    l21.apply_mat_add(trans, -T::ONE, bot.as_view(), top.reborrow())?;
                    lu11.solve_l_mat_in_place(top, trans)
                }
            },
        }
    }

    /// Solve `op(U) * X = B` in place for multi-RHS dense `rhs`.
    fn solve_u_mat_in_place(
        &self,
        rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
    ) -> Result<(), SolveError> {
        let nrhs = rhs.ncols();

        if nrhs == 0 || self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_u_mat(lu, rhs, trans),
            Self::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu22.solve_u_mat_in_place(bot.reborrow(), ConjTrans::NoTrans)?;
                    u12.apply_mat_add(ConjTrans::NoTrans, -T::ONE, bot.as_view(), top.reborrow())?;
                    lu11.solve_u_mat_in_place(top, ConjTrans::NoTrans)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu11.solve_u_mat_in_place(top.reborrow(), trans)?;
                    u12.apply_mat_add(trans, -T::ONE, top.as_view(), bot.reborrow())?;
                    lu22.solve_u_mat_in_place(bot, trans)
                }
            },
        }
    }

    /// Allocation-free single-vector solve `op(L) * x = b` in place using caller scratch.
    fn solve_l_vec_in_place(
        &self,
        rhs: VectorViewMut<'_, T>,
        trans: ConjTrans,
        leaf_buf: &mut [T],
        lr_buf: &mut [T],
        trsm_stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_l_vec(lu, rhs, trans, leaf_buf, trsm_stack),
            Self::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu11.solve_l_vec_in_place(
                        top.reborrow(),
                        ConjTrans::NoTrans,
                        leaf_buf,
                        lr_buf,
                        trsm_stack,
                    )?;
                    l21.matvec_add(
                        ConjTrans::NoTrans,
                        -T::ONE,
                        top.as_view(),
                        bot.reborrow(),
                        lr_buf,
                    )?;
                    lu22.solve_l_vec_in_place(bot, ConjTrans::NoTrans, leaf_buf, lr_buf, trsm_stack)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu22.solve_l_vec_in_place(bot.reborrow(), trans, leaf_buf, lr_buf, trsm_stack)?;
                    l21.matvec_add(trans, -T::ONE, bot.as_view(), top.reborrow(), lr_buf)?;
                    lu11.solve_l_vec_in_place(top, trans, leaf_buf, lr_buf, trsm_stack)
                }
            },
        }
    }

    /// Allocation-free single-vector solve `op(U) * x = b` in place using caller scratch.
    fn solve_u_vec_in_place(
        &self,
        rhs: VectorViewMut<'_, T>,
        trans: ConjTrans,
        lr_buf: &mut [T],
        trsm_stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_u_vec(lu, rhs, trans, trsm_stack),
            Self::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu22.solve_u_vec_in_place(
                        bot.reborrow(),
                        ConjTrans::NoTrans,
                        lr_buf,
                        trsm_stack,
                    )?;
                    u12.matvec_add(
                        ConjTrans::NoTrans,
                        -T::ONE,
                        bot.as_view(),
                        top.reborrow(),
                        lr_buf,
                    )?;
                    lu11.solve_u_vec_in_place(top, ConjTrans::NoTrans, lr_buf, trsm_stack)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu11.solve_u_vec_in_place(top.reborrow(), trans, lr_buf, trsm_stack)?;
                    u12.matvec_add(trans, -T::ONE, top.as_view(), bot.reborrow(), lr_buf)?;
                    lu22.solve_u_vec_in_place(bot, trans, lr_buf, trsm_stack)
                }
            },
        }
    }
}

fn solve_dense_lu_l_mat<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let nrhs = rhs.ncols();
    let row_perm = lu.row_perm();
    let eq = lu.equilibration();

    let trsm_req = trsm_scratch_req::<T>(OpSide::Left, n, nrhs, Executor::Seq);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    match trans {
        ConjTrans::NoTrans => {
            let mut work = Mat::try_zeros(n, nrhs)?;

            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    let s = scales.row_scales[orig_row];

                    for j in 0..nrhs {
                        work[(i, j)] = checked_div_scale(rhs[(orig_row, j)], s)?;
                    }
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        work[(i, j)] = rhs[(orig_row, j)];
                    }
                }
            }

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                lu.factors(),
                work.view_mut(),
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;
            rhs.copy_from(work.view())?;
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                trans,
                lu.factors(),
                rhs.reborrow(),
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;

            let mut out = Mat::try_zeros(n, nrhs)?;

            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    let s = scales.row_scales[orig_row];

                    for j in 0..nrhs {
                        out[(orig_row, j)] = checked_div_scale(rhs[(i, j)], s)?;
                    }
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        out[(orig_row, j)] = rhs[(i, j)];
                    }
                }
            }

            rhs.copy_from(out.view())?;
        }
    }

    Ok(())
}

fn solve_dense_lu_u_mat<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let nrhs = rhs.ncols();
    let eq = lu.equilibration();

    let trsm_req = trsm_scratch_req::<T>(OpSide::Left, n, nrhs, Executor::Seq);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    match trans {
        ConjTrans::NoTrans => {
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                lu.factors(),
                rhs.reborrow(),
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;

            if let Some(scales) = eq {
                for i in 0..n {
                    let s = scales.col_scales[i];

                    for j in 0..nrhs {
                        rhs[(i, j)] = checked_div_scale(rhs[(i, j)], s)?;
                    }
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            if let Some(scales) = eq {
                for i in 0..n {
                    let s = scales.col_scales[i];

                    for j in 0..nrhs {
                        rhs[(i, j)] = checked_div_scale(rhs[(i, j)], s)?;
                    }
                }
            }

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                trans,
                lu.factors(),
                rhs,
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;
        }
    }

    Ok(())
}

fn solve_dense_lu_l_vec<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: VectorViewMut<'_, T>,
    trans: ConjTrans,
    leaf_buf: &mut [T],
    trsm_stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let row_perm = lu.row_perm();
    let eq = lu.equilibration();
    let work = &mut leaf_buf[..n];

    match trans {
        ConjTrans::NoTrans => {
            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[i] = checked_div_scale(rhs[orig_row], scales.row_scales[orig_row])?;
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[i] = rhs[orig_row];
                }
            }

            let mat_view = VectorViewMut::from_slice(work).into_matrix();
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                lu.factors(),
                mat_view,
                Executor::Seq,
                trsm_stack,
            )?;

            for (i, &val) in work.iter().enumerate() {
                rhs[i] = val;
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                trans,
                lu.factors(),
                rhs.reborrow().into_matrix(),
                Executor::Seq,
                trsm_stack,
            )?;

            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[orig_row] = checked_div_scale(rhs[i], scales.row_scales[orig_row])?;
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[orig_row] = rhs[i];
                }
            }

            for (i, &val) in work.iter().enumerate() {
                rhs[i] = val;
            }
        }
    }

    Ok(())
}

fn solve_dense_lu_u_vec<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: VectorViewMut<'_, T>,
    trans: ConjTrans,
    trsm_stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let eq = lu.equilibration();

    match trans {
        ConjTrans::NoTrans => {
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                lu.factors(),
                rhs.reborrow().into_matrix(),
                Executor::Seq,
                trsm_stack,
            )?;

            if let Some(scales) = eq {
                for i in 0..n {
                    rhs[i] = checked_div_scale(rhs[i], scales.col_scales[i])?;
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            if let Some(scales) = eq {
                for i in 0..n {
                    rhs[i] = checked_div_scale(rhs[i], scales.col_scales[i])?;
                }
            }

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                trans,
                lu.factors(),
                rhs.into_matrix(),
                Executor::Seq,
                trsm_stack,
            )?;
        }
    }

    Ok(())
}

/// Solve `L * X = B` preserving low-rank blocks on admissible regions.
fn solve_lower_left<T: KernelScalar>(
    lu: &HBlockLu<T>,
    rhs: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<HBlock<T>, SolveError> {
    match rhs {
        HBlock::LowRank(lr) => {
            if lr.rank() == 0 {
                return Ok(HBlock::LowRank(lr.clone()));
            }

            let mut u = Mat::try_from_view(lr.u())?;
            lu.solve_l_mat_in_place(u.view_mut(), ConjTrans::NoTrans)?;

            Ok(HBlock::LowRank(LowRankBlock::from_factors(
                u,
                Mat::try_from_view(lr.v())?,
            )?))
        }
        HBlock::Dense(d) => {
            let mut out = d.clone();
            lu.solve_l_mat_in_place(out.view_mut(), ConjTrans::NoTrans)?;

            Ok(HBlock::Dense(out))
        }
        HBlock::Block1x2 {
            nrows,
            ncols,
            col_split,
            children,
        } => {
            let left = solve_lower_left(lu, &children[0], tol, max_rank)?;
            let right = solve_lower_left(lu, &children[1], tol, max_rank)?;

            Ok(HBlock::Block1x2 {
                nrows: *nrows,
                ncols: *ncols,
                col_split: *col_split,
                children: Box::new([left, right]),
            })
        }
        HBlock::Block2x2 {
            nrows,
            ncols,
            row_split,
            col_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } if split == row_split => {
                let x00 = solve_lower_left(lu11, &children[0][0], tol, max_rank)?;
                let x01 = solve_lower_left(lu11, &children[0][1], tol, max_rank)?;

                let mut rhs10 = children[1][0].clone();
                formatted_mul_sub(&mut rhs10, l21, &x00, tol, max_rank)?;
                let x10 = solve_lower_left(lu22, &rhs10, tol, max_rank)?;

                let mut rhs11 = children[1][1].clone();
                formatted_mul_sub(&mut rhs11, l21, &x01, tol, max_rank)?;
                let x11 = solve_lower_left(lu22, &rhs11, tol, max_rank)?;

                Ok(HBlock::Block2x2 {
                    nrows: *nrows,
                    ncols: *ncols,
                    row_split: *row_split,
                    col_split: *col_split,
                    children: Box::new([[x00, x01], [x10, x11]]),
                })
            }
            _ => {
                let mut out = rhs.to_dense();
                lu.solve_l_mat_in_place(out.view_mut(), ConjTrans::NoTrans)?;
                Ok(HBlock::Dense(out))
            }
        },
        HBlock::Block2x1 {
            nrows,
            ncols,
            row_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } if split == row_split => {
                let x0 = solve_lower_left(lu11, &children[0], tol, max_rank)?;
                let mut rhs1 = children[1].clone();
                formatted_mul_sub(&mut rhs1, l21, &x0, tol, max_rank)?;
                let x1 = solve_lower_left(lu22, &rhs1, tol, max_rank)?;

                Ok(HBlock::Block2x1 {
                    nrows: *nrows,
                    ncols: *ncols,
                    row_split: *row_split,
                    children: Box::new([x0, x1]),
                })
            }
            _ => {
                let mut out = rhs.to_dense();
                lu.solve_l_mat_in_place(out.view_mut(), ConjTrans::NoTrans)?;
                Ok(HBlock::Dense(out))
            }
        },
    }
}

/// Solve `X * U = B` (equivalently `Uᴴ * Xᴴ = Bᴴ`) preserving low-rank blocks.
fn solve_upper_right<T: KernelScalar>(
    lu: &HBlockLu<T>,
    rhs: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<HBlock<T>, SolveError> {
    match rhs {
        HBlock::LowRank(lr) => {
            if lr.rank() == 0 {
                return Ok(HBlock::LowRank(lr.clone()));
            }

            let mut v = Mat::try_from_view(lr.v())?;
            lu.solve_u_mat_in_place(v.view_mut(), ConjTrans::ConjTrans)?;

            Ok(HBlock::LowRank(LowRankBlock::from_factors(
                Mat::try_from_view(lr.u())?,
                v,
            )?))
        }
        HBlock::Dense(d) => {
            let mut bh = adjoint_mat(d.view())?;
            lu.solve_u_mat_in_place(bh.view_mut(), ConjTrans::ConjTrans)?;

            Ok(HBlock::Dense(adjoint_mat(bh.view())?))
        }
        HBlock::Block2x1 {
            nrows,
            ncols,
            row_split,
            children,
        } => {
            let top = solve_upper_right(lu, &children[0], tol, max_rank)?;
            let bot = solve_upper_right(lu, &children[1], tol, max_rank)?;

            Ok(HBlock::Block2x1 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                children: Box::new([top, bot]),
            })
        }
        HBlock::Block2x2 {
            nrows,
            ncols,
            row_split,
            col_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } if split == col_split => {
                let x00 = solve_upper_right(lu11, &children[0][0], tol, max_rank)?;
                let x10 = solve_upper_right(lu11, &children[1][0], tol, max_rank)?;

                let mut rhs01 = children[0][1].clone();
                formatted_mul_sub(&mut rhs01, &x00, u12, tol, max_rank)?;
                let x01 = solve_upper_right(lu22, &rhs01, tol, max_rank)?;

                let mut rhs11 = children[1][1].clone();
                formatted_mul_sub(&mut rhs11, &x10, u12, tol, max_rank)?;
                let x11 = solve_upper_right(lu22, &rhs11, tol, max_rank)?;

                Ok(HBlock::Block2x2 {
                    nrows: *nrows,
                    ncols: *ncols,
                    row_split: *row_split,
                    col_split: *col_split,
                    children: Box::new([[x00, x01], [x10, x11]]),
                })
            }
            _ => {
                let mut bh = adjoint_mat(rhs.to_dense().view())?;
                lu.solve_u_mat_in_place(bh.view_mut(), ConjTrans::ConjTrans)?;
                Ok(HBlock::Dense(adjoint_mat(bh.view())?))
            }
        },
        HBlock::Block1x2 {
            nrows,
            ncols,
            col_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } if split == col_split => {
                let x0 = solve_upper_right(lu11, &children[0], tol, max_rank)?;
                let mut rhs1 = children[1].clone();
                formatted_mul_sub(&mut rhs1, &x0, u12, tol, max_rank)?;
                let x1 = solve_upper_right(lu22, &rhs1, tol, max_rank)?;

                Ok(HBlock::Block1x2 {
                    nrows: *nrows,
                    ncols: *ncols,
                    col_split: *col_split,
                    children: Box::new([x0, x1]),
                })
            }
            _ => {
                let mut bh = adjoint_mat(rhs.to_dense().view())?;
                lu.solve_u_mat_in_place(bh.view_mut(), ConjTrans::ConjTrans)?;
                Ok(HBlock::Dense(adjoint_mat(bh.view())?))
            }
        },
    }
}

/// Compute `A * B` directly into a compressed [`LowRankBlock`].
fn formatted_mul_to_low_rank<T: KernelScalar>(
    a: &HBlock<T>,
    b: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<LowRankBlock<T>, SolveError> {
    if let HBlock::LowRank(lr_a) = a {
        if lr_a.rank() == 0 {
            return Ok(LowRankBlock::zeros(a.nrows(), b.ncols()));
        }

        let w = b.apply_mat(ConjTrans::ConjTrans, lr_a.v())?;

        return LowRankBlock::from_factors(Mat::try_from_view(lr_a.u())?, w)?
            .recompress(tol, max_rank);
    }

    if let HBlock::LowRank(lr_b) = b {
        if lr_b.rank() == 0 {
            return Ok(LowRankBlock::zeros(a.nrows(), b.ncols()));
        }

        let w = a.apply_mat(ConjTrans::NoTrans, lr_b.u())?;

        return LowRankBlock::from_factors(w, Mat::try_from_view(lr_b.v())?)?
            .recompress(tol, max_rank);
    }

    match (a, b) {
        (HBlock::Dense(da), HBlock::Dense(db)) => {
            let prod = gemm_alloc(
                da.view(),
                ConjTrans::NoTrans,
                db.view(),
                ConjTrans::NoTrans,
                T::ONE,
            )?;
            LowRankBlock::from_dense_truncated(prod.view(), tol, max_rank)
        }
        (
            HBlock::Block2x2 {
                nrows,
                row_split,
                col_split: a_cs,
                children: ch_a,
                ..
            },
            HBlock::Block2x2 {
                ncols,
                row_split: b_rs,
                col_split,
                children: ch_b,
                ..
            },
        ) if a_cs == b_rs => {
            let p00 = formatted_mul_to_low_rank(&ch_a[0][0], &ch_b[0][0], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[0][1], &ch_b[1][0], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;
            let p01 = formatted_mul_to_low_rank(&ch_a[0][0], &ch_b[0][1], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[0][1], &ch_b[1][1], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;
            let p10 = formatted_mul_to_low_rank(&ch_a[1][0], &ch_b[0][0], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[1][1], &ch_b[1][0], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;
            let p11 = formatted_mul_to_low_rank(&ch_a[1][0], &ch_b[0][1], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[1][1], &ch_b[1][1], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;

            let tmp_block = HBlock::Block2x2 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                col_split: *col_split,
                children: Box::new([
                    [HBlock::LowRank(p00), HBlock::LowRank(p01)],
                    [HBlock::LowRank(p10), HBlock::LowRank(p11)],
                ]),
            };

            tmp_block.to_low_rank(tol, max_rank)
        }
        _ => {
            let b_dense = b.to_dense();
            let prod = a.apply_mat(ConjTrans::NoTrans, b_dense.view())?;
            LowRankBlock::from_dense_truncated(prod.view(), tol, max_rank)
        }
    }
}

/// Formatted hierarchical multiply-subtract: `c <- c - a * b` with low-rank truncation at
/// `(tol, max_rank)`.
fn formatted_mul_sub<T: KernelScalar>(
    c: &mut HBlock<T>,
    a: &HBlock<T>,
    b: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<(), SolveError> {
    if let HBlock::LowRank(lr_a) = a {
        if lr_a.rank() == 0 {
            return Ok(());
        }

        let w = b.apply_mat(ConjTrans::ConjTrans, lr_a.v())?;
        let neg_u = Mat::try_from_fn(lr_a.nrows(), lr_a.rank(), |i, j| -lr_a.u()[(i, j)])?;
        let neg_lr = LowRankBlock::from_factors(neg_u, w)?;

        return c.add_low_rank_in_place(&neg_lr, tol, max_rank);
    }

    if let HBlock::LowRank(lr_b) = b {
        if lr_b.rank() == 0 {
            return Ok(());
        }

        let mut w = a.apply_mat(ConjTrans::NoTrans, lr_b.u())?;

        for col in 0..w.ncols() {
            for row in 0..w.nrows() {
                w[(row, col)] = -w[(row, col)];
            }
        }

        let neg_lr = LowRankBlock::from_factors(w, Mat::try_from_view(lr_b.v())?)?;

        return c.add_low_rank_in_place(&neg_lr, tol, max_rank);
    }

    if let (HBlock::Dense(da), HBlock::Dense(db)) = (a, b) {
        if let HBlock::Dense(dc) = c {
            return gemm_into(
                da.view(),
                ConjTrans::NoTrans,
                db.view(),
                ConjTrans::NoTrans,
                dc.view_mut(),
                Accum::Add,
                -T::ONE,
            );
        }

        let neg_prod = gemm_alloc(
            da.view(),
            ConjTrans::NoTrans,
            db.view(),
            ConjTrans::NoTrans,
            -T::ONE,
        )?;

        return c.add_dense_in_place(neg_prod.view(), tol, max_rank);
    }

    if let HBlock::LowRank(lr_c) = c {
        let prod_lr = formatted_mul_to_low_rank(a, b, tol, max_rank)?;
        let neg_prod = prod_lr.scale(-T::ONE);
        *lr_c = lr_c.add_formatted(&neg_prod, tol, max_rank)?;

        return Ok(());
    }

    if let (
        HBlock::Block2x2 {
            row_split: c_rs,
            col_split: c_cs,
            children: ch_c,
            ..
        },
        HBlock::Block2x2 {
            row_split: a_rs,
            col_split: a_cs,
            children: ch_a,
            ..
        },
        HBlock::Block2x2 {
            row_split: b_rs,
            col_split: b_cs,
            children: ch_b,
            ..
        },
    ) = (&mut *c, a, b)
        && c_rs == a_rs
        && c_cs == b_cs
        && a_cs == b_rs
    {
        formatted_mul_sub(&mut ch_c[0][0], &ch_a[0][0], &ch_b[0][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[0][0], &ch_a[0][1], &ch_b[1][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[0][1], &ch_a[0][0], &ch_b[0][1], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[0][1], &ch_a[0][1], &ch_b[1][1], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][0], &ch_a[1][0], &ch_b[0][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][0], &ch_a[1][1], &ch_b[1][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][1], &ch_a[1][0], &ch_b[0][1], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][1], &ch_a[1][1], &ch_b[1][1], tol, max_rank)?;

        return Ok(());
    }

    let b_dense = b.to_dense();
    let mut ab = a.apply_mat(ConjTrans::NoTrans, b_dense.view())?;

    for col in 0..ab.ncols() {
        for row in 0..ab.nrows() {
            ab[(row, col)] = -ab[(row, col)];
        }
    }

    c.add_dense_in_place(ab.view(), tol, max_rank)
}

/// Approximate recursive block $\mathcal{H}$-LU factorization of a square [`HMatrix<T>`],
/// usable both as a fast approximate direct solver and as a [`Preconditioner<T>`] for Krylov
/// methods (`GMRES`, `BiCGSTAB`, etc.).
#[derive(Clone, Debug)]
pub struct HMatrixLu<T: KernelScalar> {
    tree: ClusterTree,
    root: Option<HBlockLu<T>>,
    max_leaf_dim: usize,
    max_offdiag_rank: usize,
}

impl<T: KernelScalar> HMatrixLu<T> {
    /// Compute the approximate recursive block $\mathcal{H}$-LU factorization of a square
    /// [`HMatrix`] using low-rank truncation tolerance `tol` and maximum rank `max_rank`.
    ///
    /// # Errors
    /// Returns [`SolveError::NonSquare`] if `hmat` is not square, [`SolveError::SymbolicMismatch`]
    /// if row and column cluster permutations disagree, [`SolveError::InvalidOption`] if `tol` is
    /// negative or non-finite, or a numeric/allocation error if a diagonal block is singular.
    pub fn factor(hmat: &HMatrix<T>, tol: f64, max_rank: usize) -> Result<Self, SolveError> {
        validate_tol("tol", tol)?;

        if hmat.nrows() != hmat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if hmat.row_tree.perm() != hmat.col_tree.perm() {
            return Err(SolveError::SymbolicMismatch);
        }

        let Some(root_block) = &hmat.root else {
            return Ok(Self {
                tree: hmat.row_tree.clone(),
                root: None,
                max_leaf_dim: 0,
                max_offdiag_rank: 0,
            });
        };

        let root_lu = HBlockLu::factor(root_block, tol, max_rank)?;
        let max_leaf_dim = root_lu.max_leaf_dim();
        let max_offdiag_rank = root_lu.max_offdiag_rank();

        Ok(Self {
            tree: hmat.row_tree.clone(),
            root: Some(root_lu),
            max_leaf_dim,
            max_offdiag_rank,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.tree.len()
    }

    /// Number of rows `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.tree.len()
    }

    /// Number of columns `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.tree.len()
    }

    /// Solve `A * X ≈ rhs` and return the owned `n × nrhs` solution matrix in original index order.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`, or any numeric or
    /// allocation error encountered during triangular solves.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        self.solve_trans(ConjTrans::NoTrans, rhs)
    }

    /// Solve `op(A) * X ≈ rhs` (`NoTrans`, `Trans`, or `ConjTrans`) and return the owned solution.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve`].
    pub fn solve_trans(
        &self,
        trans: ConjTrans,
        rhs: MatrixView<'_, T>,
    ) -> Result<Mat<T>, SolveError> {
        let mut out = Mat::try_from_view(rhs)?;
        self.solve_in_place(out.view_mut(), trans)?;

        Ok(out)
    }

    /// Solve `op(A) * X ≈ rhs` in place inside `rhs` (in original index order).
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite values, or any triangular solve
    /// error.
    pub fn solve_in_place(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        let Some(root) = &self.root else {
            return Ok(());
        };

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        check_matrix_finite(rhs.as_view())?;

        let perm = self.tree.perm();
        let mut work = Mat::try_zeros(n, nrhs)?;

        for col in 0..nrhs {
            for (i, &orig) in perm.iter().enumerate() {
                work[(i, col)] = rhs[(orig, col)];
            }
        }

        match trans {
            ConjTrans::NoTrans => {
                root.solve_l_mat_in_place(work.view_mut(), ConjTrans::NoTrans)?;
                root.solve_u_mat_in_place(work.view_mut(), ConjTrans::NoTrans)?;
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                root.solve_u_mat_in_place(work.view_mut(), trans)?;
                root.solve_l_mat_in_place(work.view_mut(), trans)?;
            }
        }

        for col in 0..nrhs {
            for (i, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[(i, col)];
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar> Preconditioner<T> for HMatrixLu<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.tree.len()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let work_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let leaf_req = StackReq::new_aligned::<T>(self.max_leaf_dim, LANE_ALIGN);
        let lr_req = StackReq::new_aligned::<T>(self.max_offdiag_rank, LANE_ALIGN);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, self.max_leaf_dim, 1, exec);

        work_req.and(leaf_req).and(lr_req).and(trsm_req)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.dim();

        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }

        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }

        let Some(root) = &self.root else {
            return Ok(());
        };

        if n == 0 {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut leaf_buf, stack) =
            stack.make_aligned_with::<T>(self.max_leaf_dim, LANE_ALIGN, |_| T::ZERO);
        let (mut lr_buf, trsm_stack) =
            stack.make_aligned_with::<T>(self.max_offdiag_rank, LANE_ALIGN, |_| T::ZERO);

        let perm = self.tree.perm();

        for (i, &orig) in perm.iter().enumerate() {
            let v = r[orig];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            work[i] = v;
        }

        let mut work_view = VectorViewMut::from_slice(&mut work);

        match trans {
            ConjTrans::NoTrans => {
                root.solve_l_vec_in_place(
                    work_view.reborrow(),
                    ConjTrans::NoTrans,
                    &mut leaf_buf,
                    &mut lr_buf,
                    trsm_stack,
                )?;
                root.solve_u_vec_in_place(work_view, ConjTrans::NoTrans, &mut lr_buf, trsm_stack)?;
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                root.solve_u_vec_in_place(work_view.reborrow(), trans, &mut lr_buf, trsm_stack)?;
                root.solve_l_vec_in_place(
                    work_view,
                    trans,
                    &mut leaf_buf,
                    &mut lr_buf,
                    trsm_stack,
                )?;
            }
        }

        for (i, &orig) in perm.iter().enumerate() {
            z[orig] = work[i];
        }

        Ok(())
    }
}
