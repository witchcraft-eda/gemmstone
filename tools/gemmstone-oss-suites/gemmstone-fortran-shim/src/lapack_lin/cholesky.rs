use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{
    Cholesky, Side, SolveError, estimate_rcond_1_with, rcond_estimate_scratch_req,
    solve_with_cholesky_in_place,
};
use gemmstone::{Arithmetic, Complex, Float, KernelScalar, MemBuffer, MemStack, Zero};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

struct PotrsArgs<T> {
    name: &'static [u8],
    uplo: *const c_char,
    n: *const i32,
    nrhs: *const i32,
    a: *const T,
    lda: *const i32,
    b: *mut T,
    ldb: *const i32,
    info: *mut i32,
}

struct PosvArgs<T> {
    name: &'static [u8],
    uplo: *const c_char,
    n: *const i32,
    nrhs: *const i32,
    a: *mut T,
    lda: *const i32,
    b: *mut T,
    ldb: *const i32,
    info: *mut i32,
}

struct PoconArgs<T: KernelScalar> {
    name: &'static [u8],
    uplo: *const c_char,
    n: *const i32,
    a: *const T,
    lda: *const i32,
    anorm: *const T::Real,
    rcond: *mut T::Real,
    info: *mut i32,
}

// ---------- xPOTRF / xPOTRS / xPOSV / xPOCON ----------

unsafe fn potrf_impl<T: KernelScalar>(
    name: &[u8],
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };

    let mut info = 0;
    if !matches!(up, b'U' | b'L') {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < n.max(1) {
        info = -4;
    }

    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }

    unsafe { *info_ptr = 0 };

    if n == 0 {
        return;
    }

    COUNTERS.potrf_ours.fetch_add(1, Ordering::Relaxed);

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let nu = n as usize;
    let ldau = lda as usize;

    // Match LAPACK CPOTRF/ZPOTRF contract where Im(A[i,i]) is ignored, via explicit CholeskyOptions.
    let chol_opts = gemmstone::CholeskyOptions::default()
        .hermitian_diag_policy(gemmstone::HermitianDiagPolicy::ProjectReal);

    // Save a copy of the active triangle in case Cholesky fails and we need the exact 1-based minor index.
    let mut orig = vec![T::ZERO; nu * nu];
    {
        let av = unsafe { col_major_view(a_ptr as *const T, nu, nu, ldau) };
        for j in 0..nu {
            for i in 0..nu {
                orig[j * nu + i] = av[(i, j)];
            }
        }
    }

    let a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, ldau) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Cholesky::<T>::factor_scratch_req(nu, exec));
        Cholesky::factor_in_place_with(a_mut, side, chol_opts, exec, MemStack::new(&mut buf))
    });

    match res {
        Ok(()) => unsafe { *info_ptr = 0 },
        Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. })) => {
            // Locate exact 1-based leading minor index using our own Cholesky::factor_with on submatrices.
            let mut fail_k = 1usize;

            with_executor(|exec| {
                let mut buf = MemBuffer::new(Cholesky::<T>::factor_scratch_req(nu, exec));

                for k in 1..=nu {
                    let sub = unsafe { col_major_view(orig.as_ptr(), k, k, nu) };
                    if Cholesky::factor_with(sub, side, chol_opts, exec, MemStack::new(&mut buf))
                        .is_err()
                    {
                        fail_k = k;
                        break;
                    }
                }
            });

            unsafe { *info_ptr = fail_k as i32 };
        }
        Err(e) => {
            eprintln!("[BUG] Cholesky::factor_in_place unexpected error {e:?} (n={nu})");
            unsafe { *info_ptr = 1 };
        }
    }
}

unsafe fn potrs_impl<T: KernelScalar>(args: PotrsArgs<T>) {
    let up = upper_ascii(args.uplo);
    let n = unsafe { *args.n };
    let nrhs = unsafe { *args.nrhs };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };

    let mut info = 0;
    if !matches!(up, b'U' | b'L') {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if nrhs < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldb < n.max(1) {
        info = -7;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if n == 0 || nrhs == 0 {
        return;
    }

    COUNTERS.potrs_ours.fetch_add(1, Ordering::Relaxed);

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let nu = n as usize;
    let nrhsu = nrhs as usize;
    let a = unsafe { col_major_view(args.a, nu, nu, lda as usize) };
    let b = unsafe { col_major_view_mut(args.b, nu, nrhsu, ldb as usize) };

    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Cholesky::<T>::solve_scratch_req_for(nu, nrhsu, exec));
        solve_with_cholesky_in_place(a, side, b, exec, MemStack::new(&mut buf))
    });

    if let Err(e) = res
        && !matches!(e, SolveError::Numeric(gemmstone::NumericError::OutOfRange))
    {
        eprintln!("[BUG] our potrs returned {e:?} (n={nu}, nrhs={nrhsu})");
    }
}

unsafe fn posv_impl<T: KernelScalar>(args: PosvArgs<T>) {
    let up = upper_ascii(args.uplo);
    let n = unsafe { *args.n };
    let nrhs = unsafe { *args.nrhs };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };

    let mut info = 0;
    if !matches!(up, b'U' | b'L') {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if nrhs < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldb < n.max(1) {
        info = -7;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if n == 0 {
        return;
    }

    COUNTERS.posv_ours.fetch_add(1, Ordering::Relaxed);

    let mut finfo = 0;
    unsafe {
        potrf_impl(args.name, args.uplo, args.n, args.a, args.lda, &mut finfo);
        *args.info = finfo;
    }

    if finfo == 0 && nrhs > 0 {
        let mut sinfo = 0;

        unsafe {
            potrs_impl(PotrsArgs {
                name: args.name,
                uplo: args.uplo,
                n: args.n,
                nrhs: args.nrhs,
                a: args.a as *const T,
                lda: args.lda,
                b: args.b,
                ldb: args.ldb,
                info: &mut sinfo,
            });
        }
    }
}

unsafe fn pocon_impl<T: KernelScalar>(args: PoconArgs<T>) {
    let up = upper_ascii(args.uplo);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let anorm = unsafe { *args.anorm };

    let mut info = 0;
    if !matches!(up, b'U' | b'L') {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < n.max(1) {
        info = -4;
    } else if anorm < T::Real::ZERO || anorm.is_nan() {
        info = -5;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if n == 0 {
        unsafe { *args.rcond = gemmstone::One::ONE };
        return;
    }

    if anorm == T::Real::ZERO || !anorm.is_finite() {
        unsafe { *args.rcond = T::Real::ZERO };
        return;
    }

    COUNTERS.pocon_ours.fetch_add(1, Ordering::Relaxed);

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let nu = n as usize;
    let a = unsafe { col_major_view(args.a, nu, nu, lda as usize) };

    let res = with_executor(|exec| {
        let solve_req = Cholesky::<T>::solve_scratch_req_for(nu, 1, exec);
        let req = rcond_estimate_scratch_req::<T>(nu, solve_req);
        let mut buf = MemBuffer::new(req);

        estimate_rcond_1_with(nu, anorm, MemStack::new(&mut buf), |_tr, v, st| {
            solve_with_cholesky_in_place(a, side, v.into_matrix(), exec, st)
        })
    });

    unsafe {
        *args.rcond = match res {
            Ok(v) => v,
            Err(
                SolveError::Numeric(gemmstone::NumericError::Singular { .. })
                | SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. })
                | SolveError::OutOfRange,
            ) => T::Real::ZERO,
            Err(e) => {
                eprintln!("[BUG] pocon unexpected error (n={nu}): {e:?}");
                T::Real::ZERO
            }
        };
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_cholesky {
    ($potrf:ident, $potrs:ident, $posv:ident,
     $n_potrf:literal, $n_potrs:literal, $n_posv:literal, $ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $potrf(
            uplo: *const c_char,
            n: *const i32,
            a: *mut $ty,
            lda: *const i32,
            info: *mut i32,
            _lu: usize,
        ) {
            unsafe { potrf_impl($n_potrf, uplo, n, a, lda, info) };
        }

        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $potrs(
            uplo: *const c_char,
            n: *const i32,
            nrhs: *const i32,
            a: *const $ty,
            lda: *const i32,
            b: *mut $ty,
            ldb: *const i32,
            info: *mut i32,
            _lu: usize,
        ) {
            unsafe {
                potrs_impl(PotrsArgs {
                    name: $n_potrs,
                    uplo,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                    info,
                });
            }
        }

        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $posv(
            uplo: *const c_char,
            n: *const i32,
            nrhs: *const i32,
            a: *mut $ty,
            lda: *const i32,
            b: *mut $ty,
            ldb: *const i32,
            info: *mut i32,
            _lu: usize,
        ) {
            unsafe {
                posv_impl(PosvArgs {
                    name: $n_posv,
                    uplo,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                    info,
                });
            }
        }
    };
}

export_cholesky!(
    spotrf_, spotrs_, sposv_, b"SPOTRF", b"SPOTRS", b"SPOSV ", f32
);
export_cholesky!(
    dpotrf_, dpotrs_, dposv_, b"DPOTRF", b"DPOTRS", b"DPOSV ", f64
);
export_cholesky!(
    cpotrf_,
    cpotrs_,
    cposv_,
    b"CPOTRF",
    b"CPOTRS",
    b"CPOSV ",
    Complex<f32>
);
export_cholesky!(
    zpotrf_,
    zpotrs_,
    zposv_,
    b"ZPOTRF",
    b"ZPOTRS",
    b"ZPOSV ",
    Complex<f64>
);

macro_rules! export_pocon_real {
    ($pocon:ident, $n_pocon:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $pocon(
            uplo: *const c_char,
            n: *const i32,
            a: *const $rty,
            lda: *const i32,
            anorm: *const $rty,
            rcond: *mut $rty,
            _work: *mut $rty,
            _iwork: *mut i32,
            info: *mut i32,
            _lu: usize,
        ) {
            unsafe {
                pocon_impl(PoconArgs {
                    name: $n_pocon,
                    uplo,
                    n,
                    a,
                    lda,
                    anorm,
                    rcond,
                    info,
                });
            }
        }
    };
}

export_pocon_real!(spocon_, b"SPOCON", f32);
export_pocon_real!(dpocon_, b"DPOCON", f64);

macro_rules! export_pocon_complex {
    ($pocon:ident, $n_pocon:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $pocon(
            uplo: *const c_char,
            n: *const i32,
            a: *const Complex<$rty>,
            lda: *const i32,
            anorm: *const $rty,
            rcond: *mut $rty,
            _work: *mut Complex<$rty>,
            _rwork: *mut $rty,
            info: *mut i32,
            _lu: usize,
        ) {
            unsafe {
                pocon_impl(PoconArgs {
                    name: $n_pocon,
                    uplo,
                    n,
                    a,
                    lda,
                    anorm,
                    rcond,
                    info,
                });
            }
        }
    };
}

export_pocon_complex!(cpocon_, b"CPOCON", f32);
export_pocon_complex!(zpocon_, b"ZPOCON", f64);
