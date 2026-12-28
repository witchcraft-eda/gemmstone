//! Allocation-free, parallel, `SME2`/`NEON`/`AVX2`-accelerated Level-3 symmetric (`syrk`)
//! and Hermitian (`herk`) rank-`k` triangular updates.
//!
//! Only the selected triangle ([`Side::Lower`] or [`Side::Upper`]) of `C` is read and written;
//! the opposite strict triangle is never accessed (preserving packed storage or `NaN` sentinels).
//! Recursive `16`-aligned splitting dispatches off-diagonal rectangular blocks directly into
//! [`crate::gemm_conj_with_options`] (`~50%` FLOP reduction over a full `n × n` GEMM) and updates
//! diagonal sub-triangles concurrently via [`Executor::join`].
#![forbid(unsafe_code)]

use crate::gemm::{field_real_work_factor, field_serial_scratch_req};
use crate::{Accum, Conj, GemmDispatchOptions, gemm_conj_with_options};
use gemmstone_core::{
    ConjTrans, Executor, Float, KernelScalar, MatrixView, MatrixViewMut, MemStack, One, ShapeError,
    Side, StackReq, Zero, check_shape,
};

/// Base-case threshold (`n <= 8`) computed directly in L1/registers without recursion or `MemStack`.
const SYRK_BASE: usize = 8;

/// Packed triangle capacity for `rk_base` (`SYRK_BASE * (SYRK_BASE + 1) / 2`).
const SYRK_BASE_TRI_CAP: usize = SYRK_BASE * (SYRK_BASE + 1) / 2;

/// Alignment quantum (`16`) for large recursive split points (`n > 32`), ensuring off-diagonal
/// rectangular GEMM blocks hit full `16 × 16` `SME2` ZA tiles (and `8 × 8` / `8 × 4` SIMD tiles).
const TILE_ALIGN: usize = 16;

/// Transpose operation selector for [`syrk`] (unconjugated symmetric rank-`k` update).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SyrkTrans {
    /// Compute `C <- alpha * A * A^T + beta * C`, where `A` has shape `n × k` and `C` is `n × n`.
    #[default]
    NoTrans,
    /// Compute `C <- alpha * A^T * A + beta * C`, where `A` has shape `k × n` and `C` is `n × n`.
    Trans,
}

impl From<SyrkTrans> for ConjTrans {
    #[inline]
    fn from(t: SyrkTrans) -> Self {
        match t {
            SyrkTrans::NoTrans => Self::NoTrans,
            SyrkTrans::Trans => Self::Trans,
        }
    }
}

impl TryFrom<ConjTrans> for SyrkTrans {
    type Error = ConjTrans;

    #[inline]
    fn try_from(t: ConjTrans) -> Result<Self, Self::Error> {
        match t {
            ConjTrans::NoTrans => Ok(Self::NoTrans),
            ConjTrans::Trans => Ok(Self::Trans),
            ConjTrans::ConjTrans => Err(ConjTrans::ConjTrans),
        }
    }
}

/// Conjugate-transpose operation selector for [`herk`] (Hermitian rank-`k` update).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HerkTrans {
    /// Compute `C <- alpha * A * A^H + beta * C`, where `A` has shape `n × k` and `C` is `n × n`.
    #[default]
    NoTrans,
    /// Compute `C <- alpha * A^H * A + beta * C`, where `A` has shape `k × n` and `C` is `n × n`.
    ConjTrans,
}

impl From<HerkTrans> for ConjTrans {
    #[inline]
    fn from(t: HerkTrans) -> Self {
        match t {
            HerkTrans::NoTrans => Self::NoTrans,
            HerkTrans::ConjTrans => Self::ConjTrans,
        }
    }
}

impl TryFrom<ConjTrans> for HerkTrans {
    type Error = ConjTrans;

    #[inline]
    fn try_from(t: ConjTrans) -> Result<Self, Self::Error> {
        match t {
            ConjTrans::NoTrans => Ok(Self::NoTrans),
            ConjTrans::ConjTrans => Ok(Self::ConjTrans),
            ConjTrans::Trans => Err(ConjTrans::Trans),
        }
    }
}

#[inline]
const fn syrk_split(n: usize) -> usize {
    debug_assert!(n > SYRK_BASE);
    let half = n / 2;

    if n > 32 {
        (half / TILE_ALIGN) * TILE_ALIGN
    } else if n > 16 {
        (half / 8) * 8
    } else {
        (half / 4) * 4
    }
}

/// Scratch memory requirement for [`syrk`] and [`syrk_with_options`] on output dimension `n`,
/// contraction depth `k`, and executor `exec`.
pub fn syrk_scratch_req<T: KernelScalar>(n: usize, k: usize, exec: Executor<'_>) -> StackReq {
    if n <= SYRK_BASE || k == 0 {
        return StackReq::EMPTY;
    }
    let mut per_lane = StackReq::EMPTY;
    let mut active = [0usize; 16];
    let mut active_len = 1usize;
    active[0] = n;

    while active_len > 0 {
        let mut next = [0usize; 16];
        let mut next_len = 0usize;
        for &cur in &active[..active_len] {
            let mid = syrk_split(cur);
            let rest = cur - mid;
            let req_lower = field_serial_scratch_req::<T>(rest, k, mid);
            let req_upper = field_serial_scratch_req::<T>(mid, k, rest);
            per_lane = per_lane.or(req_lower).or(req_upper);

            for child in [mid, rest] {
                if child > SYRK_BASE && !next[..next_len].contains(&child) && next_len < next.len()
                {
                    next[next_len] = child;
                    next_len += 1;
                }
            }
        }
        active = next;
        active_len = next_len;
    }
    exec.fission_scratch_req(per_lane)
}

/// Scratch memory requirement for [`herk`] and [`herk_with_options`] on output dimension `n`,
/// contraction depth `k`, and executor `exec`.
#[inline]
pub fn herk_scratch_req<T: KernelScalar>(n: usize, k: usize, exec: Executor<'_>) -> StackReq {
    syrk_scratch_req::<T>(n, k, exec)
}

/// Scratch memory requirement for [`syr2k`] and [`syr2k_with_options`] on output dimension `n`,
/// contraction depth `k`, and executor `exec`.
#[inline]
pub fn syr2k_scratch_req<T: KernelScalar>(n: usize, k: usize, exec: Executor<'_>) -> StackReq {
    syrk_scratch_req::<T>(n, k, exec)
}

/// Scratch memory requirement for [`her2k`] and [`her2k_with_options`] on output dimension `n`,
/// contraction depth `k`, and executor `exec`.
#[inline]
pub fn her2k_scratch_req<T: KernelScalar>(n: usize, k: usize, exec: Executor<'_>) -> StackReq {
    syrk_scratch_req::<T>(n, k, exec)
}

/// Level-3 symmetric rank-`k` triangular update without heap allocation:
/// - [`SyrkTrans::NoTrans`]: `C <- alpha * A * A^T` ([`Accum::Replace`]) or `C += alpha * A * A^T`
///   ([`Accum::Add`]), where `A` is `n × k` and `C` is `n × n`.
/// - [`SyrkTrans::Trans`]: `C <- alpha * A^T * A` ([`Accum::Replace`]) or `C += alpha * A^T * A`
///   ([`Accum::Add`]), where `A` is `k × n` and `C` is `n × n`.
///
/// Only the triangle selected by `side` ([`Side::Lower`] or [`Side::Upper`]) of `c` is read or
/// modified; the opposite strict triangle is left completely untouched.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` does not match
/// `(c.nrows(), k)` under [`SyrkTrans::NoTrans`] or `(k, c.nrows())` under [`SyrkTrans::Trans`].
#[allow(clippy::too_many_arguments)]
pub fn syrk<T: KernelScalar>(
    side: Side,
    trans: SyrkTrans,
    a: MatrixView<'_, T>,
    c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let opts = GemmDispatchOptions::for_executor(exec);
    syrk_with_options(side, trans, a, c, accum, alpha, exec, opts, stack)
}

/// Like [`syrk`], with explicit [`GemmDispatchOptions`] propagated across parallel worker lanes.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` does not match
/// `(c.nrows(), k)` under [`SyrkTrans::NoTrans`] or `(k, c.nrows())` under [`SyrkTrans::Trans`].
#[allow(clippy::too_many_arguments)]
pub fn syrk_with_options<T: KernelScalar>(
    side: Side,
    trans: SyrkTrans,
    a: MatrixView<'_, T>,
    mut c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let n = validate_square_output(&c)?;
    let b = match trans {
        SyrkTrans::NoTrans => {
            check_shape((n, a.ncols()), a.shape())?;
            a
        }
        SyrkTrans::Trans => {
            check_shape((a.nrows(), n), a.shape())?;
            a.transpose()
        }
    };
    if n == 0 {
        return Ok(());
    }
    if b.ncols() == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            zero_triangle(&mut c, side);
        }
        return Ok(());
    }
    let cap = opts.lanes(exec);
    rk_recursive(
        side,
        b,
        Conj::No,
        Conj::No,
        false,
        c,
        accum,
        alpha,
        <T::Real as Zero>::ZERO,
        exec,
        cap,
        opts,
        stack,
    );
    Ok(())
}

/// Level-3 Hermitian rank-`k` triangular update with real scalar `alpha: T::Real` and zero heap
/// allocations:
/// - [`HerkTrans::NoTrans`]: `C <- alpha * A * A^H` ([`Accum::Replace`]) or `C += alpha * A * A^H`
///   ([`Accum::Add`]), where `A` is `n × k` and `C` is `n × n`.
/// - [`HerkTrans::ConjTrans`]: `C <- alpha * A^H * A` ([`Accum::Replace`]) or `C += alpha * A^H * A`
///   ([`Accum::Add`]), where `A` is `k × n` and `C` is `n × n`.
///
/// Only the triangle selected by `side` ([`Side::Lower`] or [`Side::Upper`]) of `c` is read or
/// modified; the opposite strict triangle is left completely untouched. When `alpha != 0` and
/// `k > 0` (or when `accum == Accum::Replace`), diagonal entries of `c` are enforced strictly real
/// (`Im(C[i, i]) == 0`), matching BLAS `ZHERK`/`CHERK`.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` does not match
/// `(c.nrows(), k)` under [`HerkTrans::NoTrans`] or `(k, c.nrows())` under
/// [`HerkTrans::ConjTrans`].
#[allow(clippy::too_many_arguments)]
pub fn herk<T: KernelScalar>(
    side: Side,
    trans: HerkTrans,
    a: MatrixView<'_, T>,
    c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T::Real,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let opts = GemmDispatchOptions::for_executor(exec);
    herk_with_options(side, trans, a, c, accum, alpha, exec, opts, stack)
}

/// Like [`herk`], with explicit [`GemmDispatchOptions`] propagated across parallel worker lanes.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` does not match
/// `(c.nrows(), k)` under [`HerkTrans::NoTrans`] or `(k, c.nrows())` under
/// [`HerkTrans::ConjTrans`].
#[allow(clippy::too_many_arguments)]
pub fn herk_with_options<T: KernelScalar>(
    side: Side,
    trans: HerkTrans,
    a: MatrixView<'_, T>,
    mut c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T::Real,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let n = validate_square_output(&c)?;
    let (b, conj_row, conj_col) = match trans {
        HerkTrans::NoTrans => {
            check_shape((n, a.ncols()), a.shape())?;
            (a, Conj::No, Conj::Yes)
        }
        HerkTrans::ConjTrans => {
            check_shape((a.nrows(), n), a.shape())?;
            (a.transpose(), Conj::Yes, Conj::No)
        }
    };
    if n == 0 {
        return Ok(());
    }
    if b.ncols() == 0 || alpha == <T::Real as Zero>::ZERO {
        if accum == Accum::Replace {
            zero_triangle(&mut c, side);
        }
        return Ok(());
    }
    let cap = opts.lanes(exec);
    rk_recursive(
        side,
        b,
        conj_row,
        conj_col,
        true,
        c,
        accum,
        T::from_real(alpha),
        alpha,
        exec,
        cap,
        opts,
        stack,
    );
    Ok(())
}

/// Level-3 symmetric rank-`2k` triangular update without heap allocation:
/// - [`SyrkTrans::NoTrans`]: `C <- alpha * A * B^T + alpha * B * A^T` ([`Accum::Replace`]) or
///   `C += ...` ([`Accum::Add`]), where `A` and `B` are `n × k` and `C` is `n × n`.
/// - [`SyrkTrans::Trans`]: `C <- alpha * A^T * B + alpha * B^T * A` ([`Accum::Replace`]) or
///   `C += ...` ([`Accum::Add`]), where `A` and `B` are `k × n` and `C` is `n × n`.
///
/// Only the triangle selected by `side` ([`Side::Lower`] or [`Side::Upper`]) of `c` is read or
/// modified; the opposite strict triangle is left completely untouched.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` and `b` do not share matching
/// dimensions `(c.nrows(), k)` under [`SyrkTrans::NoTrans`] or `(k, c.nrows())` under
/// [`SyrkTrans::Trans`].
#[allow(clippy::too_many_arguments)]
pub fn syr2k<T: KernelScalar>(
    side: Side,
    trans: SyrkTrans,
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let opts = GemmDispatchOptions::for_executor(exec);
    syr2k_with_options(side, trans, a, b, c, accum, alpha, exec, opts, stack)
}

/// Like [`syr2k`], with explicit [`GemmDispatchOptions`] propagated across parallel worker lanes.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` and `b` do not share matching
/// dimensions `(c.nrows(), k)` under [`SyrkTrans::NoTrans`] or `(k, c.nrows())` under
/// [`SyrkTrans::Trans`].
#[allow(clippy::too_many_arguments)]
pub fn syr2k_with_options<T: KernelScalar>(
    side: Side,
    trans: SyrkTrans,
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    mut c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let n = validate_square_output(&c)?;
    let (u, v) = match trans {
        SyrkTrans::NoTrans => {
            let k = a.ncols();
            check_shape((n, k), a.shape())?;
            check_shape((n, k), b.shape())?;
            (a, b)
        }
        SyrkTrans::Trans => {
            let k = a.nrows();
            check_shape((k, n), a.shape())?;
            check_shape((k, n), b.shape())?;
            (a.transpose(), b.transpose())
        }
    };
    if n == 0 {
        return Ok(());
    }
    if u.ncols() == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            zero_triangle(&mut c, side);
        }
        return Ok(());
    }
    let cap = opts.lanes(exec);
    r2k_recursive(
        side,
        u,
        v,
        Conj::No,
        Conj::No,
        false,
        c,
        accum,
        alpha,
        alpha,
        exec,
        cap,
        opts,
        stack,
    );
    Ok(())
}

/// Level-3 Hermitian rank-`2k` triangular update without heap allocation:
/// - [`HerkTrans::NoTrans`]: `C <- alpha * A * B^H + conj(alpha) * B * A^H` ([`Accum::Replace`])
///   or `C += ...` ([`Accum::Add`]), where `A` and `B` are `n × k` and `C` is `n × n`.
/// - [`HerkTrans::ConjTrans`]: `C <- alpha * A^H * B + conj(alpha) * B^H * A` ([`Accum::Replace`])
///   or `C += ...` ([`Accum::Add`]), where `A` and `B` are `k × n` and `C` is `n × n`.
///
/// Only the triangle selected by `side` ([`Side::Lower`] or [`Side::Upper`]) of `c` is read or
/// modified; the opposite strict triangle is left completely untouched. When `alpha != 0` and
/// `k > 0` (or when `accum == Accum::Replace`), diagonal entries of `c` are enforced strictly
/// real (`Im(C[i, i]) == 0`), matching BLAS `ZHER2K`/`CHER2K`.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` and `b` do not share matching
/// dimensions `(c.nrows(), k)` under [`HerkTrans::NoTrans`] or `(k, c.nrows())` under
/// [`HerkTrans::ConjTrans`].
#[allow(clippy::too_many_arguments)]
pub fn her2k<T: KernelScalar>(
    side: Side,
    trans: HerkTrans,
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let opts = GemmDispatchOptions::for_executor(exec);
    her2k_with_options(side, trans, a, b, c, accum, exec, alpha, opts, stack)
}

/// Like [`her2k`], with explicit [`GemmDispatchOptions`] propagated across parallel worker lanes.
///
/// # Errors
///
/// Returns [`ShapeError::ShapeMismatch`] if `c` is not square or `a` and `b` do not share matching
/// dimensions `(c.nrows(), k)` under [`HerkTrans::NoTrans`] or `(k, c.nrows())` under
/// [`HerkTrans::ConjTrans`].
#[allow(clippy::too_many_arguments)]
pub fn her2k_with_options<T: KernelScalar>(
    side: Side,
    trans: HerkTrans,
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    mut c: MatrixViewMut<'_, T>,
    accum: Accum,
    exec: Executor<'_>,
    alpha: T,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) -> Result<(), ShapeError> {
    let n = validate_square_output(&c)?;
    let (u, v, conj_row, conj_col, alpha_first, alpha_second) = match trans {
        HerkTrans::NoTrans => {
            let k = a.ncols();
            check_shape((n, k), a.shape())?;
            check_shape((n, k), b.shape())?;
            (a, b, Conj::No, Conj::Yes, alpha, alpha.conj())
        }
        HerkTrans::ConjTrans => {
            let k = a.nrows();
            check_shape((k, n), a.shape())?;
            check_shape((k, n), b.shape())?;
            // A^H B = (A^T)^* (B^T)^T; B^H A = (B^T)^* (A^T)^T.
            (
                a.transpose(),
                b.transpose(),
                Conj::Yes,
                Conj::No,
                alpha,
                alpha.conj(),
            )
        }
    };
    if n == 0 {
        return Ok(());
    }
    if u.ncols() == 0 || alpha == T::ZERO {
        if accum == Accum::Replace {
            zero_triangle(&mut c, side);
        }
        return Ok(());
    }
    let cap = opts.lanes(exec);
    r2k_recursive(
        side,
        u,
        v,
        conj_row,
        conj_col,
        true,
        c,
        accum,
        alpha_first,
        alpha_second,
        exec,
        cap,
        opts,
        stack,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn r2k_recursive<T: KernelScalar>(
    side: Side,
    u: MatrixView<'_, T>,
    v: MatrixView<'_, T>,
    conj_row: Conj,
    conj_col: Conj,
    hermitian_diag: bool,
    c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha_first: T,
    alpha_second: T,
    exec: Executor<'_>,
    lane_cap: usize,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) {
    let n = u.nrows();
    if n <= SYRK_BASE {
        r2k_base(
            side,
            u,
            v,
            conj_row,
            conj_col,
            hermitian_diag,
            c,
            accum,
            alpha_first,
            alpha_second,
        );
        return;
    }

    let mid = syrk_split(n);
    let rest = n - mid;
    let k = u.ncols();

    let (u0, u1) = u.split_at_rows(mid).expect("valid r2k u row split");
    let (v0, v1) = v.split_at_rows(mid).expect("valid r2k v row split");
    let (c_top, c_bot) = c.split_at_rows(mid).expect("valid r2k output row split");
    let (c00, c01) = c_top
        .split_at_columns(mid)
        .expect("valid r2k top col split");
    let (c10, c11) = c_bot
        .split_at_columns(mid)
        .expect("valid r2k bottom col split");

    let total_lanes = exec.lanes().min(lane_cap).max(1);
    let mut sub_opts = opts;
    sub_opts.max_parallel_lanes = Some(total_lanes);

    match side {
        Side::Lower => {
            let _ = c01;
            let mut c10 = c10;
            gemm_conj_with_options(
                u1,
                conj_row,
                v0.transpose(),
                conj_col,
                c10.reborrow(),
                accum,
                alpha_first,
                exec,
                sub_opts,
                stack,
            )
            .expect("validated off-diagonal lower r2k GEMM 1");
            gemm_conj_with_options(
                v1,
                conj_row,
                u0.transpose(),
                conj_col,
                c10,
                Accum::Add,
                alpha_second,
                exec,
                sub_opts,
                stack,
            )
            .expect("validated off-diagonal lower r2k GEMM 2");
        }
        Side::Upper => {
            let _ = c10;
            let mut c01 = c01;
            gemm_conj_with_options(
                u0,
                conj_row,
                v1.transpose(),
                conj_col,
                c01.reborrow(),
                accum,
                alpha_first,
                exec,
                sub_opts,
                stack,
            )
            .expect("validated off-diagonal upper r2k GEMM 1");
            gemm_conj_with_options(
                v0,
                conj_row,
                u1.transpose(),
                conj_col,
                c01,
                Accum::Add,
                alpha_second,
                exec,
                sub_opts,
                stack,
            )
            .expect("validated off-diagonal upper r2k GEMM 2");
        }
    }

    if total_lanes > 1 && worth_parallelizing_diag::<T>(exec, mid, rest, k.saturating_mul(2), opts)
    {
        let left_lanes = (total_lanes / 2).max(1);
        let right_lanes = (total_lanes - left_lanes).max(1);
        exec.join(
            stack,
            |e_left, s_left| {
                r2k_recursive(
                    side,
                    u0,
                    v0,
                    conj_row,
                    conj_col,
                    hermitian_diag,
                    c00,
                    accum,
                    alpha_first,
                    alpha_second,
                    e_left,
                    left_lanes,
                    opts,
                    s_left,
                );
            },
            |e_right, s_right| {
                r2k_recursive(
                    side,
                    u1,
                    v1,
                    conj_row,
                    conj_col,
                    hermitian_diag,
                    c11,
                    accum,
                    alpha_first,
                    alpha_second,
                    e_right,
                    right_lanes,
                    opts,
                    s_right,
                );
            },
        );
    } else {
        r2k_recursive(
            side,
            u0,
            v0,
            conj_row,
            conj_col,
            hermitian_diag,
            c00,
            accum,
            alpha_first,
            alpha_second,
            Executor::Seq,
            1,
            opts,
            stack,
        );
        r2k_recursive(
            side,
            u1,
            v1,
            conj_row,
            conj_col,
            hermitian_diag,
            c11,
            accum,
            alpha_first,
            alpha_second,
            Executor::Seq,
            1,
            opts,
            stack,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn r2k_base<T: KernelScalar>(
    side: Side,
    u: MatrixView<'_, T>,
    v: MatrixView<'_, T>,
    conj_row: Conj,
    conj_col: Conj,
    hermitian_diag: bool,
    mut c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha_first: T,
    alpha_second: T,
) {
    let n = u.nrows();
    let k = u.ncols();
    let two = T::Real::from_f64(2.0);
    let write_cell = |c: &mut MatrixViewMut<'_, T>, r: usize, col: usize, s1: T, s2: T| {
        let delta =
            KernelScalar::mul_fast(alpha_first, s1) + KernelScalar::mul_fast(alpha_second, s2);
        match accum {
            Accum::Replace => c[(r, col)] = delta,
            Accum::Add => c[(r, col)] += delta,
        }
    };

    for i in 0..n {
        if side == Side::Lower {
            for j in 0..i {
                let mut s1 = T::ZERO;
                let mut s2 = T::ZERO;
                for p in 0..k {
                    s1 = gemmstone_core::Arithmetic::mul_add(
                        apply_conj(u[(i, p)], conj_row),
                        apply_conj(v[(j, p)], conj_col),
                        s1,
                    );
                    s2 = gemmstone_core::Arithmetic::mul_add(
                        apply_conj(v[(i, p)], conj_row),
                        apply_conj(u[(j, p)], conj_col),
                        s2,
                    );
                }
                write_cell(&mut c, i, j, s1, s2);
            }
        }

        // Diagonal (i, i)
        let mut s1 = T::ZERO;
        for p in 0..k {
            s1 = gemmstone_core::Arithmetic::mul_add(
                apply_conj(u[(i, p)], conj_row),
                apply_conj(v[(i, p)], conj_col),
                s1,
            );
        }
        if hermitian_diag {
            let re = two * KernelScalar::mul_fast(alpha_first, s1).real();
            c[(i, i)] = match accum {
                Accum::Replace => T::from_real(re),
                Accum::Add => T::from_real(c[(i, i)].real() + re),
            };
        } else {
            let delta =
                KernelScalar::mul_fast(alpha_first, s1) + KernelScalar::mul_fast(alpha_second, s1);
            match accum {
                Accum::Replace => c[(i, i)] = delta,
                Accum::Add => c[(i, i)] += delta,
            }
        }

        if side == Side::Upper {
            for j in (i + 1)..n {
                let mut s1 = T::ZERO;
                let mut s2 = T::ZERO;
                for p in 0..k {
                    s1 = gemmstone_core::Arithmetic::mul_add(
                        apply_conj(u[(i, p)], conj_row),
                        apply_conj(v[(j, p)], conj_col),
                        s1,
                    );
                    s2 = gemmstone_core::Arithmetic::mul_add(
                        apply_conj(v[(i, p)], conj_row),
                        apply_conj(u[(j, p)], conj_col),
                        s2,
                    );
                }
                write_cell(&mut c, i, j, s1, s2);
            }
        }
    }
}

#[inline]
fn validate_square_output<T>(c: &MatrixViewMut<'_, T>) -> Result<usize, ShapeError> {
    let (rows, cols) = c.shape();
    check_shape((rows, rows), (rows, cols))?;
    Ok(rows)
}

fn zero_triangle<T: KernelScalar>(c: &mut MatrixViewMut<'_, T>, side: Side) {
    let n = c.nrows();
    match side {
        Side::Lower => {
            for r in 0..n {
                for col in 0..=r {
                    c[(r, col)] = T::ZERO;
                }
            }
        }
        Side::Upper => {
            for r in 0..n {
                for col in r..n {
                    c[(r, col)] = T::ZERO;
                }
            }
        }
    }
}

#[inline]
fn worth_parallelizing_diag<T: KernelScalar>(
    exec: Executor<'_>,
    mid: usize,
    rest: usize,
    k: usize,
    opts: GemmDispatchOptions,
) -> bool {
    let min_flops = opts
        .min_parallel_flops
        .unwrap_or_else(|| exec.coprocessor_thresholds().intra_min_flops / 4);
    let tri_pairs = (mid.saturating_mul(mid + 1) + rest.saturating_mul(rest + 1)) / 2;
    let work = tri_pairs
        .saturating_mul(k)
        .saturating_mul(field_real_work_factor::<T>());
    work >= min_flops
}

#[allow(clippy::too_many_arguments)]
fn rk_recursive<T: KernelScalar>(
    side: Side,
    b: MatrixView<'_, T>,
    conj_row: Conj,
    conj_col: Conj,
    hermitian_diag: bool,
    c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha_t: T,
    alpha_real: T::Real,
    exec: Executor<'_>,
    lane_cap: usize,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) {
    let n = b.nrows();
    if n <= SYRK_BASE {
        rk_base(
            side,
            b,
            conj_row,
            conj_col,
            hermitian_diag,
            c,
            accum,
            alpha_t,
            alpha_real,
        );
        return;
    }

    let mid = syrk_split(n);
    let rest = n - mid;
    let k = b.ncols();

    let (b0, b1) = b.split_at_rows(mid).expect("valid syrk row split");
    let (c_top, c_bot) = c.split_at_rows(mid).expect("valid syrk output row split");
    let (c00, c01) = c_top
        .split_at_columns(mid)
        .expect("valid syrk top col split");
    let (c10, c11) = c_bot
        .split_at_columns(mid)
        .expect("valid syrk bottom col split");

    let total_lanes = exec.lanes().min(lane_cap).max(1);
    let mut sub_opts = opts;
    sub_opts.max_parallel_lanes = Some(total_lanes);

    match side {
        Side::Lower => {
            let _ = c01;
            gemm_conj_with_options(
                b1,
                conj_row,
                b0.transpose(),
                conj_col,
                c10,
                accum,
                alpha_t,
                exec,
                sub_opts,
                stack,
            )
            .expect("validated off-diagonal lower GEMM shapes");
        }
        Side::Upper => {
            let _ = c10;
            gemm_conj_with_options(
                b0,
                conj_row,
                b1.transpose(),
                conj_col,
                c01,
                accum,
                alpha_t,
                exec,
                sub_opts,
                stack,
            )
            .expect("validated off-diagonal upper GEMM shapes");
        }
    }

    if total_lanes > 1 && worth_parallelizing_diag::<T>(exec, mid, rest, k, opts) {
        let left_lanes = (total_lanes / 2).max(1);
        let right_lanes = (total_lanes - left_lanes).max(1);
        exec.join(
            stack,
            |e_left, s_left| {
                rk_recursive(
                    side,
                    b0,
                    conj_row,
                    conj_col,
                    hermitian_diag,
                    c00,
                    accum,
                    alpha_t,
                    alpha_real,
                    e_left,
                    left_lanes,
                    opts,
                    s_left,
                );
            },
            |e_right, s_right| {
                rk_recursive(
                    side,
                    b1,
                    conj_row,
                    conj_col,
                    hermitian_diag,
                    c11,
                    accum,
                    alpha_t,
                    alpha_real,
                    e_right,
                    right_lanes,
                    opts,
                    s_right,
                );
            },
        );
    } else {
        rk_recursive(
            side,
            b0,
            conj_row,
            conj_col,
            hermitian_diag,
            c00,
            accum,
            alpha_t,
            alpha_real,
            Executor::Seq,
            1,
            opts,
            stack,
        );
        rk_recursive(
            side,
            b1,
            conj_row,
            conj_col,
            hermitian_diag,
            c11,
            accum,
            alpha_t,
            alpha_real,
            Executor::Seq,
            1,
            opts,
            stack,
        );
    }
}

#[inline(always)]
fn apply_conj<T: KernelScalar>(x: T, conj: Conj) -> T {
    match conj {
        Conj::No => x,
        Conj::Yes => x.conj(),
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_off_diag<T: KernelScalar>(
    c: &mut MatrixViewMut<'_, T>,
    r: usize,
    col: usize,
    sum: T,
    hermitian_diag: bool,
    accum: Accum,
    alpha_t: T,
    alpha_real: T::Real,
) {
    let scaled = if hermitian_diag {
        if alpha_real == <T::Real as One>::ONE {
            sum
        } else {
            sum.scale(alpha_real)
        }
    } else if alpha_t == T::ONE {
        sum
    } else {
        KernelScalar::mul_fast(alpha_t, sum)
    };
    match accum {
        Accum::Replace => c[(r, col)] = scaled,
        Accum::Add => c[(r, col)] += scaled,
    }
}

#[inline(always)]
fn write_hermitian_diag<T: KernelScalar>(
    c: &mut MatrixViewMut<'_, T>,
    idx: usize,
    diag_sum: T::Real,
    accum: Accum,
    alpha_real: T::Real,
) {
    let scaled = if alpha_real == <T::Real as One>::ONE {
        diag_sum
    } else {
        KernelScalar::mul_fast(alpha_real, diag_sum)
    };
    c[(idx, idx)] = match accum {
        Accum::Replace => T::from_real(scaled),
        Accum::Add => T::from_real(c[(idx, idx)].real() + scaled),
    };
}

#[inline(always)]
fn dot_slices<T: KernelScalar>(row_i: &[T], conj_row: Conj, row_j: &[T], conj_col: Conj) -> T {
    let mut sum = T::ZERO;
    match (conj_row, conj_col) {
        (Conj::No, Conj::No) => {
            for (&bi, &bj) in row_i.iter().zip(row_j) {
                sum = gemmstone_core::Arithmetic::mul_add(bi, bj, sum);
            }
        }
        (Conj::No, Conj::Yes) => {
            for (&bi, &bj) in row_i.iter().zip(row_j) {
                sum = gemmstone_core::Arithmetic::mul_add(bi, bj.conj(), sum);
            }
        }
        (Conj::Yes, Conj::No) => {
            for (&bi, &bj) in row_i.iter().zip(row_j) {
                sum = gemmstone_core::Arithmetic::mul_add(bi.conj(), bj, sum);
            }
        }
        (Conj::Yes, Conj::Yes) => {
            for (&bi, &bj) in row_i.iter().zip(row_j) {
                sum = gemmstone_core::Arithmetic::mul_add(bi.conj(), bj.conj(), sum);
            }
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn rk_base<T: KernelScalar>(
    side: Side,
    b: MatrixView<'_, T>,
    conj_row: Conj,
    conj_col: Conj,
    hermitian_diag: bool,
    mut c: MatrixViewMut<'_, T>,
    accum: Accum,
    alpha_t: T,
    alpha_real: T::Real,
) {
    let n = b.nrows();
    let k = b.ncols();
    debug_assert!(n <= SYRK_BASE && n == c.nrows() && n == c.ncols() && k > 0);
    let (rs, cs) = b.strides();
    let is_real = T::IS_REAL;

    // Fast path 1: contiguous rows (`cs == 1`) — SIMD-friendly contiguous slice dot products.
    if cs == 1 {
        for i in 0..n {
            let row_i_view = b.row(i).expect("row i in bounds");
            let row_i = row_i_view
                .as_slice()
                .expect("cs == 1 guarantees contiguous row slice");

            if side == Side::Lower {
                for j in 0..i {
                    let row_j_view = b.row(j).expect("row j in bounds");
                    let row_j = row_j_view
                        .as_slice()
                        .expect("cs == 1 guarantees contiguous row slice");
                    let sum = dot_slices(row_i, conj_row, row_j, conj_col);
                    write_off_diag(
                        &mut c,
                        i,
                        j,
                        sum,
                        hermitian_diag,
                        accum,
                        alpha_t,
                        alpha_real,
                    );
                }
            }

            if hermitian_diag {
                let mut diag_sum = <T::Real as Zero>::ZERO;
                if is_real {
                    for &v in row_i {
                        let vr = v.real();
                        diag_sum = gemmstone_core::Arithmetic::mul_add(vr, vr, diag_sum);
                    }
                } else {
                    for &v in row_i {
                        let vr = v.real();
                        let vi = v.imag();
                        diag_sum = gemmstone_core::Arithmetic::mul_add(
                            vr,
                            vr,
                            gemmstone_core::Arithmetic::mul_add(vi, vi, diag_sum),
                        );
                    }
                }
                write_hermitian_diag(&mut c, i, diag_sum, accum, alpha_real);
            } else {
                let mut sum = T::ZERO;
                for &v in row_i {
                    sum = gemmstone_core::Arithmetic::mul_add(v, v, sum);
                }
                write_off_diag(&mut c, i, i, sum, false, accum, alpha_t, alpha_real);
            }

            if side == Side::Upper {
                for j in (i + 1)..n {
                    let row_j_view = b.row(j).expect("row j in bounds");
                    let row_j = row_j_view
                        .as_slice()
                        .expect("cs == 1 guarantees contiguous row slice");
                    let sum = dot_slices(row_i, conj_row, row_j, conj_col);
                    write_off_diag(
                        &mut c,
                        i,
                        j,
                        sum,
                        hermitian_diag,
                        accum,
                        alpha_t,
                        alpha_real,
                    );
                }
            }
        }
        return;
    }

    // Fast path 2: contiguous columns (`rs == 1`, e.g. column-major `A` in `NoTrans`, or
    // `Trans` / `ConjTrans` on row-major `A`).
    if rs == 1 {
        // Direct scalar fast path for `n == 1` (zero stack buffer initialization).
        if n == 1 {
            if hermitian_diag {
                let mut diag_sum = <T::Real as Zero>::ZERO;

                if is_real {
                    for p in 0..k {
                        let vr = b[(0, p)].real();
                        diag_sum = gemmstone_core::Arithmetic::mul_add(vr, vr, diag_sum);
                    }
                } else {
                    for p in 0..k {
                        let v = b[(0, p)];
                        let vr = v.real();
                        let vi = v.imag();
                        diag_sum = gemmstone_core::Arithmetic::mul_add(
                            vr,
                            vr,
                            gemmstone_core::Arithmetic::mul_add(vi, vi, diag_sum),
                        );
                    }
                }

                write_hermitian_diag(&mut c, 0, diag_sum, accum, alpha_real);
            } else {
                let mut sum = T::ZERO;

                for p in 0..k {
                    let v = apply_conj(b[(0, p)], conj_row);
                    sum = gemmstone_core::Arithmetic::mul_add(v, v, sum);
                }

                write_off_diag(&mut c, 0, 0, sum, false, accum, alpha_t, alpha_real);
            }

            return;
        }

        // Register-resident column-major lower accumulation for `n <= 8` when `c.row_stride() == 1`:
        // accumulates `<= 36` scalars on stack across all `p = 0..k` and writes `c` once at the end.
        if side == Side::Lower && c.layout().row_stride() == 1 {
            let mut acc = [T::ZERO; SYRK_BASE_TRI_CAP];
            let mut diag_re = [<T::Real as Zero>::ZERO; SYRK_BASE];

            // Column-major packed lower triangle: column `j` (`j < n`) starts at
            // `col_base(j) = j * n - j * (j - 1) / 2` and holds `n - j` rows `j..n`.
            for p in 0..k {
                let b_col_view = b.column(p).expect("col p in bounds");
                let b_col = b_col_view
                    .as_slice()
                    .expect("rs == 1 guarantees contiguous column slice");

                let mut base = 0usize;

                for j in 0..n {
                    let raw_bj = b_col[j];

                    if hermitian_diag {
                        if is_real {
                            let vr = raw_bj.real();
                            diag_re[j] = gemmstone_core::Arithmetic::mul_add(vr, vr, diag_re[j]);
                        } else {
                            let vr = raw_bj.real();
                            let vi = raw_bj.imag();
                            diag_re[j] = gemmstone_core::Arithmetic::mul_add(
                                vr,
                                vr,
                                gemmstone_core::Arithmetic::mul_add(vi, vi, diag_re[j]),
                            );
                        }
                    } else {
                        let v = apply_conj(raw_bj, conj_row);
                        acc[base] = gemmstone_core::Arithmetic::mul_add(
                            v,
                            apply_conj(raw_bj, conj_col),
                            acc[base],
                        );
                    }

                    let bj = apply_conj(raw_bj, conj_col);
                    let len = n - j;

                    if is_real {
                        for off in 1..len {
                            acc[base + off] = gemmstone_core::Arithmetic::mul_add(
                                b_col[j + off],
                                bj,
                                acc[base + off],
                            );
                        }
                    } else {
                        for off in 1..len {
                            let bi = apply_conj(b_col[j + off], conj_row);
                            acc[base + off] =
                                gemmstone_core::Arithmetic::mul_add(bi, bj, acc[base + off]);
                        }
                    }

                    base += len;
                }
            }

            let mut base = 0usize;

            for j in 0..n {
                let mut c_col_view = c.column_mut(j).expect("col j in bounds");
                let c_col = c_col_view.as_mut_slice().expect("unit row stride");
                let len = n - j;

                if hermitian_diag {
                    let scaled = if alpha_real == <T::Real as One>::ONE {
                        diag_re[j]
                    } else {
                        KernelScalar::mul_fast(alpha_real, diag_re[j])
                    };
                    c_col[j] = match accum {
                        Accum::Replace => T::from_real(scaled),
                        Accum::Add => T::from_real(c_col[j].real() + scaled),
                    };
                } else {
                    let s0 = if alpha_t == T::ONE {
                        acc[base]
                    } else {
                        KernelScalar::mul_fast(alpha_t, acc[base])
                    };
                    match accum {
                        Accum::Replace => c_col[j] = s0,
                        Accum::Add => c_col[j] += s0,
                    }
                }

                for off in 1..len {
                    let sum = acc[base + off];
                    let scaled = if hermitian_diag {
                        if alpha_real == <T::Real as One>::ONE {
                            sum
                        } else {
                            sum.scale(alpha_real)
                        }
                    } else if alpha_t == T::ONE {
                        sum
                    } else {
                        KernelScalar::mul_fast(alpha_t, sum)
                    };

                    match accum {
                        Accum::Replace => c_col[j + off] = scaled,
                        Accum::Add => c_col[j + off] += scaled,
                    }
                }

                base += len;
            }

            return;
        }

        let mut tri = [T::ZERO; SYRK_BASE_TRI_CAP];
        let mut diag_re = [<T::Real as Zero>::ZERO; SYRK_BASE];

        for p in 0..k {
            let col_view = b.column(p).expect("col p in bounds");
            let col = col_view
                .as_slice()
                .expect("rs == 1 guarantees contiguous column slice");

            if hermitian_diag {
                if is_real {
                    for (d, &v) in diag_re[..n].iter_mut().zip(col) {
                        let vr = v.real();
                        *d = gemmstone_core::Arithmetic::mul_add(vr, vr, *d);
                    }
                } else {
                    for (d, &v) in diag_re[..n].iter_mut().zip(col) {
                        let vr = v.real();
                        let vi = v.imag();
                        *d = gemmstone_core::Arithmetic::mul_add(
                            vr,
                            vr,
                            gemmstone_core::Arithmetic::mul_add(vi, vi, *d),
                        );
                    }
                }
            }

            match side {
                Side::Lower => {
                    let diag_extra = usize::from(!hermitian_diag);
                    for i in 0..n {
                        let base = i * (i + 1) / 2;
                        let len = i + diag_extra;
                        let bi = apply_conj(col[i], conj_row);
                        let dst = &mut tri[base..base + len];
                        let src = &col[..len];
                        match conj_col {
                            Conj::No => {
                                let _ = crate::panel::axpy_contiguous(bi, src, dst);
                            }
                            Conj::Yes => {
                                let _ = crate::panel::axpy_conj_contiguous(bi, src, dst);
                            }
                        }
                    }
                }
                Side::Upper => {
                    let diag_skip = usize::from(hermitian_diag);
                    let mut base = 0usize;
                    for i in 0..n {
                        let start_j = i + diag_skip;
                        let len = n - start_j;
                        let bi = apply_conj(col[i], conj_row);
                        let dst = &mut tri[base..base + len];
                        let src = &col[start_j..n];
                        match conj_col {
                            Conj::No => {
                                let _ = crate::panel::axpy_contiguous(bi, src, dst);
                            }
                            Conj::Yes => {
                                let _ = crate::panel::axpy_conj_contiguous(bi, src, dst);
                            }
                        }
                        base += n - i;
                    }
                }
            }
        }

        match side {
            Side::Lower => {
                for i in 0..n {
                    let base = i * (i + 1) / 2;
                    for j in 0..i {
                        write_off_diag(
                            &mut c,
                            i,
                            j,
                            tri[base + j],
                            hermitian_diag,
                            accum,
                            alpha_t,
                            alpha_real,
                        );
                    }
                    if hermitian_diag {
                        write_hermitian_diag(&mut c, i, diag_re[i], accum, alpha_real);
                    } else {
                        write_off_diag(
                            &mut c,
                            i,
                            i,
                            tri[base + i],
                            false,
                            accum,
                            alpha_t,
                            alpha_real,
                        );
                    }
                }
            }
            Side::Upper => {
                let mut base = 0usize;
                for (i, &d_re) in diag_re[..n].iter().enumerate() {
                    if hermitian_diag {
                        write_hermitian_diag(&mut c, i, d_re, accum, alpha_real);
                        for (offset, j) in ((i + 1)..n).enumerate() {
                            write_off_diag(
                                &mut c,
                                i,
                                j,
                                tri[base + offset],
                                true,
                                accum,
                                alpha_t,
                                alpha_real,
                            );
                        }
                    } else {
                        for (offset, j) in (i..n).enumerate() {
                            write_off_diag(
                                &mut c,
                                i,
                                j,
                                tri[base + offset],
                                false,
                                accum,
                                alpha_t,
                                alpha_real,
                            );
                        }
                    }
                    base += n - i;
                }
            }
        }
        return;
    }

    // General signed / non-unit stride path.
    for i in 0..n {
        if side == Side::Lower {
            for j in 0..i {
                let mut sum = T::ZERO;
                for p in 0..k {
                    let bi = apply_conj(b[(i, p)], conj_row);
                    let bj = apply_conj(b[(j, p)], conj_col);
                    sum = gemmstone_core::Arithmetic::mul_add(bi, bj, sum);
                }
                write_off_diag(
                    &mut c,
                    i,
                    j,
                    sum,
                    hermitian_diag,
                    accum,
                    alpha_t,
                    alpha_real,
                );
            }
        }

        if hermitian_diag {
            let mut diag_sum = <T::Real as Zero>::ZERO;
            if is_real {
                for p in 0..k {
                    let vr = b[(i, p)].real();
                    diag_sum = gemmstone_core::Arithmetic::mul_add(vr, vr, diag_sum);
                }
            } else {
                for p in 0..k {
                    let v = b[(i, p)];
                    let vr = v.real();
                    let vi = v.imag();
                    diag_sum = gemmstone_core::Arithmetic::mul_add(
                        vr,
                        vr,
                        gemmstone_core::Arithmetic::mul_add(vi, vi, diag_sum),
                    );
                }
            }
            write_hermitian_diag(&mut c, i, diag_sum, accum, alpha_real);
        } else {
            let mut sum = T::ZERO;
            for p in 0..k {
                let v = b[(i, p)];
                sum = gemmstone_core::Arithmetic::mul_add(v, v, sum);
            }
            write_off_diag(&mut c, i, i, sum, false, accum, alpha_t, alpha_real);
        }

        if side == Side::Upper {
            for j in (i + 1)..n {
                let mut sum = T::ZERO;
                for p in 0..k {
                    let bi = apply_conj(b[(i, p)], conj_row);
                    let bj = apply_conj(b[(j, p)], conj_col);
                    sum = gemmstone_core::Arithmetic::mul_add(bi, bj, sum);
                }
                write_off_diag(
                    &mut c,
                    i,
                    j,
                    sum,
                    hermitian_diag,
                    accum,
                    alpha_t,
                    alpha_real,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests;
