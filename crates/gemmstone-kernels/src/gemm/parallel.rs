//! Split disjoint output tiles across lanes, preserving each dot product's reduction order.
use super::{GemmBackendPolicy, GemmDispatchOptions, Product, serial::SerialKernel};
use gemmstone_core::{Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack};

/// Lease once per serial partition. A complex 4M partition runs all its
/// real subproducts under the same lease.
#[inline]
fn serial_backend<'a>(
    exec: Executor<'a>,
    backend: GemmBackendPolicy,
    m: usize,
    k: usize,
    n: usize,
) -> (
    Option<gemmstone_core::MatrixUnitLease<'a>>,
    GemmBackendPolicy,
) {
    if backend != GemmBackendPolicy::Auto || m < 16 || k < 16 || n < 8 {
        return (None, backend);
    }
    let work = m.saturating_mul(n).saturating_mul(k);
    match exec.acquire_matrix_unit_or_spill(work) {
        Some(lease) => (Some(lease), backend),
        None => (None, GemmBackendPolicy::ForceVector),
    }
}

#[inline]
fn worth_parallelizing(
    exec: Executor<'_>,
    m: usize,
    k: usize,
    n: usize,
    real_work_factor: usize,
    opts: GemmDispatchOptions,
) -> bool {
    let min_flops = opts.min_parallel_flops.unwrap_or_else(|| {
        gemmstone_core::KernelThresholds::for_executor(exec).intra_gemm_min_flops
    });
    let min_edge = if opts.min_parallel_flops.is_some() {
        16
    } else {
        32
    };
    let work = m
        .saturating_mul(n)
        .saturating_mul(k)
        .saturating_mul(real_work_factor);
    work >= min_flops && (m >= min_edge || n >= min_edge)
}

#[inline]
fn split_point(dim: usize, left_lanes: usize, total_lanes: usize) -> usize {
    let target = dim.checked_mul(left_lanes).map_or_else(
        || ((dim as u128 * left_lanes as u128) / total_lanes as u128) as usize,
        |scaled| scaled / total_lanes,
    );

    if dim >= 64 {
        (target / 32 * 32).max(32).min(dim - 1)
    } else if dim >= 32 {
        (target / 16 * 16).max(16).min(dim - 1)
    } else {
        target.clamp(1, dim - 1)
    }
}

pub(super) fn multiply<A: KernelScalar, B: KernelScalar, T: SerialKernel<A, B>>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, T>,
    product: Product<T>,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) {
    let lanes = opts.lanes(exec);
    let (m, k, n) = (left.nrows(), left.ncols(), right.ncols());

    if lanes <= 1 || !worth_parallelizing(exec, m, k, n, T::REAL_WORK_FACTOR, opts) {
        let (_lease, backend) = serial_backend(exec, opts.backend, m, k, n);
        T::serial_gemm(left, right, output, product, backend, stack);
        return;
    }

    let first = lanes / 2;
    let second = lanes - first;
    let mid = split_point(m.max(n), first, lanes);

    let (a1, a2, b1, b2, c1, c2) = if m >= n {
        let (top, bottom) = left.split_at_rows(mid).expect("interior row split");
        let (c1, c2) = output.split_at_rows(mid).expect("interior row split");
        (top, bottom, right, right, c1, c2)
    } else {
        let (west, east) = right.split_at_columns(mid).expect("interior column split");
        let (c1, c2) = output.split_at_columns(mid).expect("interior column split");
        (left, left, west, east, c1, c2)
    };

    let child = |cap| GemmDispatchOptions {
        max_parallel_lanes: Some(cap),
        ..opts
    };

    exec.join(
        stack,
        |e, s| multiply(a1, b1, c1, product, e, child(first), s),
        |e, s| multiply(a2, b2, c2, product, e, child(second), s),
    );
}
