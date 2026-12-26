#![allow(clippy::missing_safety_doc)]

use std::ffi::c_char;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};

use cauldrun_scheduler::ThreadPool;
use gemmstone::kernels::{GemmBackendPolicy, GemmDispatchOptions};
use gemmstone::{Executor, Layout, MatrixView, MatrixViewMut};

pub mod blas3;
pub mod lapack_eig;
pub mod lapack_lin;

unsafe extern "C" {
    pub fn xerbla_(srname: *const c_char, info: *const i32, srname_len: usize);
    fn atexit(func: extern "C" fn()) -> i32;
}

static ATEXIT_INIT: Once = Once::new();

#[inline]
pub fn register_stats() {
    ATEXIT_INIT.call_once(|| unsafe {
        atexit(print_shim_stats);
    });
}

#[inline]
pub fn call_xerbla(name: &[u8], info: i32) {
    unsafe {
        xerbla_(name.as_ptr() as *const c_char, &info, name.len());
    }
}

#[inline]
pub(crate) fn upper_ascii(ptr: *const c_char) -> u8 {
    unsafe { (*ptr as u8).to_ascii_uppercase() }
}

pub fn backend_policy() -> GemmBackendPolicy {
    static POLICY: OnceLock<GemmBackendPolicy> = OnceLock::new();
    *POLICY.get_or_init(
        || match std::env::var("GEMMSTONE_TEST_BACKEND").as_deref() {
            Ok("sme2") => GemmBackendPolicy::ForceSme2,
            Ok("vector" | "neon") => GemmBackendPolicy::ForceVector,
            Ok("scalar") => GemmBackendPolicy::ForceScalar,
            _ => GemmBackendPolicy::Auto,
        },
    )
}

pub fn gemm_opts() -> GemmDispatchOptions {
    static MIN_PAR_FLOPS: OnceLock<Option<usize>> = OnceLock::new();
    let min_parallel_flops = *MIN_PAR_FLOPS.get_or_init(|| {
        std::env::var("GEMMSTONE_TEST_MIN_PARALLEL_FLOPS")
            .ok()
            .and_then(|s| s.parse().ok())
    });
    GemmDispatchOptions {
        backend: backend_policy(),
        min_parallel_flops,
        max_parallel_lanes: None,
    }
}

static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

pub fn with_executor<R>(f: impl FnOnce(Executor<'_>) -> R) -> R {
    register_stats();
    let pool = POOL.get_or_init(|| {
        let threads: usize = std::env::var("GEMMSTONE_TEST_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        if threads > 1 {
            Some(ThreadPool::new(threads))
        } else {
            None
        }
    });
    let inner = match pool {
        Some(p) => Executor::from_backend(p),
        None => Executor::Seq,
    };
    f(Executor::from_backend(&TestBackend(inner)))
}

#[derive(Debug)]
struct TestBackend<'a>(Executor<'a>);
impl gemmstone::execution::ParallelBackend for TestBackend<'_> {
    fn lanes(&self) -> usize {
        self.0.lanes()
    }
    fn kernel_preference(&self) -> gemmstone::execution::KernelPreference {
        use gemmstone::execution::KernelPreference;
        match backend_policy() {
            GemmBackendPolicy::Auto => KernelPreference::Auto,
            GemmBackendPolicy::ForceSme2 => KernelPreference::MatrixUnit,
            GemmBackendPolicy::ForceVector => KernelPreference::Vector,
            GemmBackendPolicy::ForceScalar => KernelPreference::Scalar,
        }
    }
    fn matrix_governor(&self) -> Option<&dyn gemmstone::execution::MatrixUnitGovernor> {
        match self.0 {
            Executor::Backend(b) => b.matrix_governor(),
            Executor::Seq => None,
        }
    }
    fn fission_part(
        &self,
        idx: usize,
        n: usize,
    ) -> Option<&dyn gemmstone::execution::ParallelBackend> {
        match self.0 {
            Executor::Backend(b) => b.fission_part(idx, n),
            Executor::Seq => None,
        }
    }
    fn fission_for_each(
        &self,
        n: usize,
        s: &mut gemmstone::MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut gemmstone::MemStack) + Sync),
    ) {
        self.0.fission_for_each(n, s, f);
    }
    fn join_raw(
        &self,
        s: &mut gemmstone::MemStack,
        l: &mut (dyn FnMut(Executor<'_>, &mut gemmstone::MemStack) + Send),
        r: &mut (dyn FnMut(Executor<'_>, &mut gemmstone::MemStack) + Send),
    ) {
        self.0.join(s, l, r);
    }
}

#[inline]
pub unsafe fn col_major_view<'a, T>(
    ptr: *const T,
    rows: usize,
    cols: usize,
    lda: usize,
) -> MatrixView<'a, T> {
    if rows == 0 || cols == 0 {
        let empty: &'a [T] = &[];
        return MatrixView::from_layout(
            empty,
            Layout::strided(rows, cols, 1, lda as isize).unwrap(),
        )
        .expect("empty col-major layout");
    }
    let len = (cols - 1) * lda + rows;
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    MatrixView::from_strided(slice, rows, cols, 1, lda as isize).expect("col-major MatrixView")
}

#[inline]
pub unsafe fn col_major_view_mut<'a, T>(
    ptr: *mut T,
    rows: usize,
    cols: usize,
    lda: usize,
) -> MatrixViewMut<'a, T> {
    if rows == 0 || cols == 0 {
        let empty: &'a mut [T] = &mut [];
        return MatrixViewMut::from_layout(
            empty,
            Layout::strided(rows, cols, 1, lda as isize).unwrap(),
        )
        .expect("empty col-major mut layout");
    }
    let len = (cols - 1) * lda + rows;
    let slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
    MatrixViewMut::from_strided(slice, rows, cols, 1, lda as isize)
        .expect("col-major MatrixViewMut")
}

pub struct CallCounters {
    pub sgemm: AtomicUsize,
    pub dgemm: AtomicUsize,
    pub cgemm: AtomicUsize,
    pub zgemm: AtomicUsize,
    pub ssyrk: AtomicUsize,
    pub dsyrk: AtomicUsize,
    pub csyrk: AtomicUsize,
    pub zsyrk: AtomicUsize,
    pub cherk: AtomicUsize,
    pub zherk: AtomicUsize,
    pub strsm: AtomicUsize,
    pub dtrsm: AtomicUsize,
    pub ctrsm: AtomicUsize,
    pub ztrsm: AtomicUsize,
    // LAPACK LIN
    pub getrf_ours: AtomicUsize,
    pub getrs_ours: AtomicUsize,
    pub gesv_ours: AtomicUsize,
    pub gecon_ours: AtomicUsize,
    pub dsgesv_ours: AtomicUsize,
    pub zcgesv_ours: AtomicUsize,
    pub potrf_ours: AtomicUsize,
    pub potrs_ours: AtomicUsize,
    pub posv_ours: AtomicUsize,
    pub pocon_ours: AtomicUsize,
    pub geqrf_ours: AtomicUsize,
    pub gelqf_ours: AtomicUsize,
    pub geqp3_ours: AtomicUsize,
    pub geqp3_fixed_fb: AtomicUsize,
    pub trtrs_ours: AtomicUsize,
    pub sytrf_rook_ours: AtomicUsize,
    pub sytrs_rook_ours: AtomicUsize,
    pub sysv_rook_ours: AtomicUsize,
    // LAPACK EIG
    pub syev_ours: AtomicUsize,
    pub heev_ours: AtomicUsize,
    pub sygv_ours: AtomicUsize,
    pub hegv_ours: AtomicUsize,
    pub gesvd_ours: AtomicUsize,
    pub gees_ours: AtomicUsize,
    pub gees_reorder_ours: AtomicUsize,
    pub gges_ours: AtomicUsize,
    pub gges_reorder_ours: AtomicUsize,
    pub geev_ours: AtomicUsize,
    pub ggev_ours: AtomicUsize,
}

pub static COUNTERS: CallCounters = CallCounters {
    sgemm: AtomicUsize::new(0),
    dgemm: AtomicUsize::new(0),
    cgemm: AtomicUsize::new(0),
    zgemm: AtomicUsize::new(0),
    ssyrk: AtomicUsize::new(0),
    dsyrk: AtomicUsize::new(0),
    csyrk: AtomicUsize::new(0),
    zsyrk: AtomicUsize::new(0),
    cherk: AtomicUsize::new(0),
    zherk: AtomicUsize::new(0),
    strsm: AtomicUsize::new(0),
    dtrsm: AtomicUsize::new(0),
    ctrsm: AtomicUsize::new(0),
    ztrsm: AtomicUsize::new(0),
    getrf_ours: AtomicUsize::new(0),
    getrs_ours: AtomicUsize::new(0),
    gesv_ours: AtomicUsize::new(0),
    gecon_ours: AtomicUsize::new(0),
    dsgesv_ours: AtomicUsize::new(0),
    zcgesv_ours: AtomicUsize::new(0),
    potrf_ours: AtomicUsize::new(0),
    potrs_ours: AtomicUsize::new(0),
    posv_ours: AtomicUsize::new(0),
    pocon_ours: AtomicUsize::new(0),
    geqrf_ours: AtomicUsize::new(0),
    gelqf_ours: AtomicUsize::new(0),
    geqp3_ours: AtomicUsize::new(0),
    geqp3_fixed_fb: AtomicUsize::new(0),
    trtrs_ours: AtomicUsize::new(0),
    sytrf_rook_ours: AtomicUsize::new(0),
    sytrs_rook_ours: AtomicUsize::new(0),
    sysv_rook_ours: AtomicUsize::new(0),
    syev_ours: AtomicUsize::new(0),
    heev_ours: AtomicUsize::new(0),
    sygv_ours: AtomicUsize::new(0),
    hegv_ours: AtomicUsize::new(0),
    gesvd_ours: AtomicUsize::new(0),
    gees_ours: AtomicUsize::new(0),
    gees_reorder_ours: AtomicUsize::new(0),
    gges_ours: AtomicUsize::new(0),
    gges_reorder_ours: AtomicUsize::new(0),
    geev_ours: AtomicUsize::new(0),
    ggev_ours: AtomicUsize::new(0),
};

extern "C" fn print_shim_stats() {
    if std::env::var("GEMMSTONE_SHIM_STATS").as_deref() != Ok("1") {
        return;
    }
    let entries = [
        ("sgemm", COUNTERS.sgemm.load(Ordering::Relaxed)),
        ("dgemm", COUNTERS.dgemm.load(Ordering::Relaxed)),
        ("cgemm", COUNTERS.cgemm.load(Ordering::Relaxed)),
        ("zgemm", COUNTERS.zgemm.load(Ordering::Relaxed)),
        ("ssyrk", COUNTERS.ssyrk.load(Ordering::Relaxed)),
        ("dsyrk", COUNTERS.dsyrk.load(Ordering::Relaxed)),
        ("csyrk", COUNTERS.csyrk.load(Ordering::Relaxed)),
        ("zsyrk", COUNTERS.zsyrk.load(Ordering::Relaxed)),
        ("cherk", COUNTERS.cherk.load(Ordering::Relaxed)),
        ("zherk", COUNTERS.zherk.load(Ordering::Relaxed)),
        ("strsm", COUNTERS.strsm.load(Ordering::Relaxed)),
        ("dtrsm", COUNTERS.dtrsm.load(Ordering::Relaxed)),
        ("ctrsm", COUNTERS.ctrsm.load(Ordering::Relaxed)),
        ("ztrsm", COUNTERS.ztrsm.load(Ordering::Relaxed)),
        ("getrf_ours", COUNTERS.getrf_ours.load(Ordering::Relaxed)),
        ("getrs_ours", COUNTERS.getrs_ours.load(Ordering::Relaxed)),
        ("gesv_ours", COUNTERS.gesv_ours.load(Ordering::Relaxed)),
        ("gecon_ours", COUNTERS.gecon_ours.load(Ordering::Relaxed)),
        ("dsgesv_ours", COUNTERS.dsgesv_ours.load(Ordering::Relaxed)),
        ("zcgesv_ours", COUNTERS.zcgesv_ours.load(Ordering::Relaxed)),
        ("potrf_ours", COUNTERS.potrf_ours.load(Ordering::Relaxed)),
        ("potrs_ours", COUNTERS.potrs_ours.load(Ordering::Relaxed)),
        ("posv_ours", COUNTERS.posv_ours.load(Ordering::Relaxed)),
        ("pocon_ours", COUNTERS.pocon_ours.load(Ordering::Relaxed)),
        ("geqrf_ours", COUNTERS.geqrf_ours.load(Ordering::Relaxed)),
        ("gelqf_ours", COUNTERS.gelqf_ours.load(Ordering::Relaxed)),
        ("geqp3_ours", COUNTERS.geqp3_ours.load(Ordering::Relaxed)),
        (
            "geqp3_fixed_fb",
            COUNTERS.geqp3_fixed_fb.load(Ordering::Relaxed),
        ),
        ("trtrs_ours", COUNTERS.trtrs_ours.load(Ordering::Relaxed)),
        (
            "sytrf_rook_ours",
            COUNTERS.sytrf_rook_ours.load(Ordering::Relaxed),
        ),
        (
            "sytrs_rook_ours",
            COUNTERS.sytrs_rook_ours.load(Ordering::Relaxed),
        ),
        (
            "sysv_rook_ours",
            COUNTERS.sysv_rook_ours.load(Ordering::Relaxed),
        ),
        ("syev_ours", COUNTERS.syev_ours.load(Ordering::Relaxed)),
        ("heev_ours", COUNTERS.heev_ours.load(Ordering::Relaxed)),
        ("sygv_ours", COUNTERS.sygv_ours.load(Ordering::Relaxed)),
        ("hegv_ours", COUNTERS.hegv_ours.load(Ordering::Relaxed)),
        ("gesvd_ours", COUNTERS.gesvd_ours.load(Ordering::Relaxed)),
        ("gees_ours", COUNTERS.gees_ours.load(Ordering::Relaxed)),
        (
            "gees_reorder_ours",
            COUNTERS.gees_reorder_ours.load(Ordering::Relaxed),
        ),
        ("gges_ours", COUNTERS.gges_ours.load(Ordering::Relaxed)),
        (
            "gges_reorder_ours",
            COUNTERS.gges_reorder_ours.load(Ordering::Relaxed),
        ),
        ("geev_ours", COUNTERS.geev_ours.load(Ordering::Relaxed)),
        ("ggev_ours", COUNTERS.ggev_ours.load(Ordering::Relaxed)),
    ];
    let mut parts = Vec::new();
    for (name, count) in entries {
        if count > 0 {
            parts.push(format!("{name}={count}"));
        }
    }
    if !parts.is_empty() {
        eprintln!("[gemmstone-shim calls] {}", parts.join(", "));
    }
}
