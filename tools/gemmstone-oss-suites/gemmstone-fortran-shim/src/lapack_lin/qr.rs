use std::sync::atomic::Ordering;

use gemmstone::dense::{ColPivQr, Lq, Qr};
use gemmstone::{Complex, Float, KernelScalar, MemBuffer, MemStack};

use crate::{COUNTERS, call_xerbla, col_major_view_mut, with_executor};

struct QrLqArgs<T> {
    name: &'static [u8],
    m: *const i32,
    n: *const i32,
    a: *mut T,
    lda: *const i32,
    tau: *mut T,
    work: *mut T,
    lwork: *const i32,
    info: *mut i32,
}

struct Geqp3Args<T> {
    name: &'static [u8],
    is_complex: bool,
    m: *const i32,
    n: *const i32,
    a: *mut T,
    lda: *const i32,
    jpvt: *mut i32,
    tau: *mut T,
    work: *mut T,
    lwork: *const i32,
    info: *mut i32,
}

// ---------- xGEQRF ----------

unsafe fn geqrf_impl<T: KernelScalar>(args: QrLqArgs<T>) {
    let m = unsafe { *args.m };
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let lwork = unsafe { *args.lwork };
    let lquery = lwork == -1;

    let mut info = 0;
    if m < 0 {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < m.max(1) {
        info = -4;
    } else if lwork < n.max(1) && !lquery {
        info = -7;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work = T::from_real(
            T::Real::from_usize((n.max(1) as usize) * 32).unwrap_or(gemmstone::One::ONE),
        );
        *args.info = 0;
    }

    if lquery || m == 0 || n == 0 {
        return;
    }

    COUNTERS.geqrf_ours.fetch_add(1, Ordering::Relaxed);

    let mu = m as usize;
    let nu = n as usize;
    let ku = mu.min(nu);
    let a = unsafe { col_major_view_mut(args.a, mu, nu, lda as usize) };
    let tau = unsafe { std::slice::from_raw_parts_mut(args.tau, ku) };

    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Qr::<T>::factor_scratch_req(mu, nu, exec));
        Qr::factor_in_place(a, tau, exec, MemStack::new(&mut buf))
    });

    if let Err(e) = res {
        eprintln!("[BUG] Qr::factor_in_place failed ({mu}x{nu}): {e:?}");
        unsafe { *args.info = 1 };
        return;
    }

    // LAPACK zgeqrf uses H = I - tau * v * v^H with H^H * x = beta*e0 (conjugate of our tau).
    for t in tau.iter_mut() {
        *t = t.conj();
    }
}

// ---------- xGELQF ----------

unsafe fn gelqf_impl<T: KernelScalar>(args: QrLqArgs<T>) {
    let m = unsafe { *args.m };
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let lwork = unsafe { *args.lwork };
    let lquery = lwork == -1;

    let mut info = 0;
    if m < 0 {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < m.max(1) {
        info = -4;
    } else if lwork < m.max(1) && !lquery {
        info = -7;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work = T::from_real(
            T::Real::from_usize((m.max(1) as usize) * 32).unwrap_or(gemmstone::One::ONE),
        );
        *args.info = 0;
    }

    if lquery || m == 0 || n == 0 {
        return;
    }

    COUNTERS.gelqf_ours.fetch_add(1, Ordering::Relaxed);

    let mu = m as usize;
    let nu = n as usize;
    let ku = mu.min(nu);
    let mut a = unsafe { col_major_view_mut(args.a, mu, nu, lda as usize) };
    let tau = unsafe { std::slice::from_raw_parts_mut(args.tau, ku) };

    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Lq::<T>::factor_scratch_req(mu, nu, exec));
        Lq::factor_in_place(a.reborrow(), tau, exec, MemStack::new(&mut buf))
    });

    if let Err(e) = res {
        eprintln!("[BUG] Lq::factor_in_place failed ({mu}x{nu}): {e:?}");
        unsafe { *args.info = 1 };
        return;
    }

    // LAPACK cgelqf/zgelqf (see zgelq2.f) stores conj(v) in the strict upper triangle of rows
    // 0..ku (via trailing ZLACGV) and tau_lapack = conj(tau_ours) so Q = H_k^H ... H_1^H with
    // H_i = I - tau_lapack * v * v^H satisfies A = L * Q.
    for i in 0..ku {
        for j in (i + 1)..nu {
            a[(i, j)] = a[(i, j)].conj();
        }
    }

    for t in tau.iter_mut() {
        *t = t.conj();
    }
}

// ---------- xGEQP3 ----------

unsafe fn geqp3_impl<T: KernelScalar>(args: Geqp3Args<T>) {
    let m = unsafe { *args.m };
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let lwork = unsafe { *args.lwork };
    let lquery = lwork == -1;
    let min_lwork = if args.is_complex { n + 1 } else { 3 * n + 1 }.max(1);

    let mut info = 0;
    if m < 0 {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < m.max(1) {
        info = -4;
    } else if lwork < min_lwork && !lquery {
        info = -8;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work = T::from_real(
            T::Real::from_usize((min_lwork as usize) * 8).unwrap_or(gemmstone::One::ONE),
        );
        *args.info = 0;
    }

    if lquery || m == 0 || n == 0 {
        if n > 0 && !lquery {
            let jpvt = unsafe { std::slice::from_raw_parts_mut(args.jpvt, n as usize) };
            for (j, slot) in jpvt.iter_mut().enumerate() {
                *slot = (j + 1) as i32;
            }
        }
        return;
    }

    let mu = m as usize;
    let nu = n as usize;
    let jpvt = unsafe { std::slice::from_raw_parts_mut(args.jpvt, nu) };
    let has_fixed = jpvt.iter().any(|&v| v != 0);

    if has_fixed {
        COUNTERS.geqp3_fixed_fb.fetch_add(1, Ordering::Relaxed);
        eprintln!("[WARN] geqp3 called with fixed columns (not supported by ColPivQr)");
        unsafe { *args.info = 1 };
        return;
    }

    COUNTERS.geqp3_ours.fetch_add(1, Ordering::Relaxed);

    let k_max = mu.min(nu);
    let a = unsafe { col_major_view_mut(args.a, mu, nu, lda as usize) };
    let tau = unsafe { std::slice::from_raw_parts_mut(args.tau, k_max) };
    let mut col_perm = vec![0usize; nu];

    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(ColPivQr::<T>::factor_scratch_req(mu, nu, exec));
        ColPivQr::factor_in_place(a, tau, &mut col_perm, exec, MemStack::new(&mut buf))
    });

    if let Err(e) = res {
        eprintln!("[BUG] ColPivQr::factor_in_place failed ({mu}x{nu}): {e:?}");
        unsafe { *args.info = 1 };
        return;
    }

    for (j, &orig_col) in col_perm.iter().enumerate() {
        jpvt[j] = (orig_col + 1) as i32;
    }

    for t in tau.iter_mut() {
        *t = t.conj();
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_qr_lq {
    ($geqrf:ident, $gelqf:ident, $n_geqrf:literal, $n_gelqf:literal, $ty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $geqrf(
            m: *const i32,
            n: *const i32,
            a: *mut $ty,
            lda: *const i32,
            tau: *mut $ty,
            work: *mut $ty,
            lwork: *const i32,
            info: *mut i32,
        ) {
            unsafe {
                geqrf_impl(QrLqArgs {
                    name: $n_geqrf,
                    m,
                    n,
                    a,
                    lda,
                    tau,
                    work,
                    lwork,
                    info,
                });
            }
        }

        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gelqf(
            m: *const i32,
            n: *const i32,
            a: *mut $ty,
            lda: *const i32,
            tau: *mut $ty,
            work: *mut $ty,
            lwork: *const i32,
            info: *mut i32,
        ) {
            unsafe {
                gelqf_impl(QrLqArgs {
                    name: $n_gelqf,
                    m,
                    n,
                    a,
                    lda,
                    tau,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_qr_lq!(sgeqrf_, sgelqf_, b"SGEQRF", b"SGELQF", f32);
export_qr_lq!(dgeqrf_, dgelqf_, b"DGEQRF", b"DGELQF", f64);
export_qr_lq!(cgeqrf_, cgelqf_, b"CGEQRF", b"CGELQF", Complex<f32>);
export_qr_lq!(zgeqrf_, zgelqf_, b"ZGEQRF", b"ZGELQF", Complex<f64>);

macro_rules! export_geqp3_real {
    ($geqp3:ident, $n_geqp3:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $geqp3(
            m: *const i32,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            jpvt: *mut i32,
            tau: *mut $rty,
            work: *mut $rty,
            lwork: *const i32,
            info: *mut i32,
        ) {
            unsafe {
                geqp3_impl(Geqp3Args {
                    name: $n_geqp3,
                    is_complex: false,
                    m,
                    n,
                    a,
                    lda,
                    jpvt,
                    tau,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_geqp3_real!(sgeqp3_, b"SGEQP3", f32);
export_geqp3_real!(dgeqp3_, b"DGEQP3", f64);

macro_rules! export_geqp3_complex {
    ($geqp3:ident, $n_geqp3:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $geqp3(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            jpvt: *mut i32,
            tau: *mut Complex<$rty>,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            rwork: *mut $rty,
            info: *mut i32,
        ) {
            let _ = rwork;

            unsafe {
                geqp3_impl(Geqp3Args {
                    name: $n_geqp3,
                    is_complex: true,
                    m,
                    n,
                    a,
                    lda,
                    jpvt,
                    tau,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_geqp3_complex!(cgeqp3_, b"CGEQP3", f32);
export_geqp3_complex!(zgeqp3_, b"ZGEQP3", f64);
