use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{Svd, SvdJob};
use gemmstone::{Complex, Float, KernelScalar, MemBuffer, MemStack, One};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

struct GesvdArgs<T: KernelScalar> {
    name: &'static [u8],
    is_complex: bool,
    jobu: *const c_char,
    jobvt: *const c_char,
    m: *const i32,
    n: *const i32,
    a: *mut T,
    lda: *const i32,
    s: *mut T::Real,
    u: *mut T,
    ldu: *const i32,
    vt: *mut T,
    ldvt: *const i32,
    work: *mut T,
    lwork: *const i32,
    info: *mut i32,
}

// ---------- xGESVD ----------

unsafe fn gesvd_impl<T: KernelScalar>(args: GesvdArgs<T>) {
    let ju = upper_ascii(args.jobu);
    let jvt = upper_ascii(args.jobvt);
    let m = unsafe { *args.m };
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldu = unsafe { *args.ldu };
    let ldvt = unsafe { *args.ldvt };
    let lwork = unsafe { *args.lwork };
    let lquery = lwork == -1;
    let mnmin = m.min(n);
    let mnmax = m.max(n);
    let min_lwork = if m == 0 || n == 0 {
        1
    } else if args.is_complex {
        (2 * mnmin + mnmax).max(1)
    } else {
        (3 * mnmin + mnmax).max(5 * mnmin).max(1)
    };

    let mut info = 0;
    if !matches!(ju, b'A' | b'S' | b'O' | b'N') {
        info = -1;
    } else if !matches!(jvt, b'A' | b'S' | b'O' | b'N') || (ju == b'O' && jvt == b'O') {
        info = -2;
    } else if m < 0 {
        info = -3;
    } else if n < 0 {
        info = -4;
    } else if lda < m.max(1) {
        info = -6;
    } else if ldu < 1 || (matches!(ju, b'A' | b'S') && ldu < m) {
        info = -9;
    } else if ldvt < 1 || (jvt == b'A' && ldvt < n) || (jvt == b'S' && ldvt < mnmin) {
        info = -11;
    } else if lwork < min_lwork && !lquery {
        info = -13;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work =
            T::from_real(T::Real::from_usize((min_lwork as usize) * 4).unwrap_or(T::Real::ONE));
        *args.info = 0;
    }

    if lquery || m == 0 || n == 0 {
        return;
    }

    COUNTERS.gesvd_ours.fetch_add(1, Ordering::Relaxed);

    let mu = m as usize;
    let nu = n as usize;
    let k = mu.min(nu);
    let job = if ju == b'A' || jvt == b'A' {
        SvdJob::Full
    } else {
        SvdJob::Thin
    };

    let a_view = unsafe { col_major_view(args.a as *const T, mu, nu, lda as usize) };

    if ju == b'N' && jvt == b'N' {
        let values = with_executor(|exec| {
            gemmstone::SingularValues::compute(
                a_view,
                exec,
                &mut MemBuffer::new(gemmstone::StackReq::EMPTY),
            )
        });

        match values {
            Ok(values) => unsafe {
                std::slice::from_raw_parts_mut(args.s, k).copy_from_slice(values.singular_values());
                *args.info = 0;
            },
            Err(_) => unsafe {
                *args.info = 1;
            },
        }
        return;
    }

    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Svd::<T>::compute_scratch_req(mu, nu, job, exec));
        Svd::compute(a_view, job, exec, MemStack::new(&mut buf))
    });

    match res {
        Ok(svd) => {
            let s = unsafe { std::slice::from_raw_parts_mut(args.s, k) };
            s.copy_from_slice(svd.singular_values());

            {
                let u = svd.u();

                match ju {
                    b'A' => {
                        let mut u_out = unsafe { col_major_view_mut(args.u, mu, mu, ldu as usize) };

                        for j in 0..mu {
                            for i in 0..mu {
                                u_out[(i, j)] = u[(i, j)];
                            }
                        }
                    }
                    b'S' => {
                        let mut u_out = unsafe { col_major_view_mut(args.u, mu, k, ldu as usize) };

                        for j in 0..k {
                            for i in 0..mu {
                                u_out[(i, j)] = u[(i, j)];
                            }
                        }
                    }
                    b'O' => {
                        let mut a_out = unsafe { col_major_view_mut(args.a, mu, k, lda as usize) };

                        for j in 0..k {
                            for i in 0..mu {
                                a_out[(i, j)] = u[(i, j)];
                            }
                        }
                    }
                    _ => {}
                }
            }

            {
                let vh = svd.vh();

                match jvt {
                    b'A' => {
                        let mut vt_out =
                            unsafe { col_major_view_mut(args.vt, nu, nu, ldvt as usize) };

                        for j in 0..nu {
                            for i in 0..nu {
                                vt_out[(i, j)] = vh[(i, j)];
                            }
                        }
                    }
                    b'S' => {
                        let mut vt_out =
                            unsafe { col_major_view_mut(args.vt, k, nu, ldvt as usize) };

                        for j in 0..nu {
                            for i in 0..k {
                                vt_out[(i, j)] = vh[(i, j)];
                            }
                        }
                    }
                    b'O' => {
                        let mut a_out = unsafe { col_major_view_mut(args.a, k, nu, lda as usize) };

                        for j in 0..nu {
                            for i in 0..k {
                                a_out[(i, j)] = vh[(i, j)];
                            }
                        }
                    }
                    _ => {}
                }
            }

            unsafe { *args.info = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Svd::compute failed ({mu}x{nu}, job={job:?}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_gesvd_real {
    ($gesvd:ident, $n_svd:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gesvd(
            jobu: *const c_char,
            jobvt: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            s: *mut $rty,
            u: *mut $rty,
            ldu: *const i32,
            vt: *mut $rty,
            ldvt: *const i32,
            work: *mut $rty,
            lwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                gesvd_impl(GesvdArgs {
                    name: $n_svd,
                    is_complex: false,
                    jobu,
                    jobvt,
                    m,
                    n,
                    a,
                    lda,
                    s,
                    u,
                    ldu,
                    vt,
                    ldvt,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_gesvd_real!(sgesvd_, b"SGESVD", f32);
export_gesvd_real!(dgesvd_, b"DGESVD", f64);

macro_rules! export_gesvd_complex {
    ($gesvd:ident, $n_svd:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gesvd(
            jobu: *const c_char,
            jobvt: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            s: *mut $rty,
            u: *mut Complex<$rty>,
            ldu: *const i32,
            vt: *mut Complex<$rty>,
            ldvt: *const i32,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                gesvd_impl(GesvdArgs {
                    name: $n_svd,
                    is_complex: true,
                    jobu,
                    jobvt,
                    m,
                    n,
                    a,
                    lda,
                    s,
                    u,
                    ldu,
                    vt,
                    ldvt,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_gesvd_complex!(cgesvd_, b"CGESVD", f32);
export_gesvd_complex!(zgesvd_, b"ZGESVD", f64);
