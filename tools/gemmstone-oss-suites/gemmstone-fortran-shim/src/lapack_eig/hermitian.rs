use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{
    Cholesky, CholeskyOptions, ConjTrans, Diag, GeneralizedHermitianEigen, HermitianDiagPolicy,
    HermitianEigen, OpSide, Side, trsm, trsm_scratch_req,
};
use gemmstone::kernels::{Accum, Conj, gemm_conj, gemm_scratch_req};
use gemmstone::{
    Complex, Float, KernelReal, KernelScalar, Mat, MemBuffer, MemStack, One, SolveError,
};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

struct SyevArgs<T: KernelScalar> {
    name: &'static [u8],
    is_complex: bool,
    jobz: *const c_char,
    uplo: *const c_char,
    n: *const i32,
    a: *mut T,
    lda: *const i32,
    w: *mut T::Real,
    work: *mut T,
    lwork: *const i32,
    info: *mut i32,
}

struct SygvCoreArgs<T: KernelScalar> {
    is_complex: bool,
    itype: i32,
    wantz: bool,
    side: Side,
    n: usize,
    a: *mut T,
    lda: usize,
    b: *mut T,
    ldb: usize,
    w: *mut T::Real,
    info: *mut i32,
}

struct SygvArgs<T: KernelScalar> {
    name: &'static [u8],
    is_complex: bool,
    itype: *const i32,
    jobz: *const c_char,
    uplo: *const c_char,
    n: *const i32,
    a: *mut T,
    lda: *const i32,
    b: *mut T,
    ldb: *const i32,
    w: *mut T::Real,
    work: *mut T,
    lwork: *const i32,
    info: *mut i32,
}

struct SygvdRealArgs<R> {
    name: &'static [u8],
    itype: *const i32,
    jobz: *const c_char,
    uplo: *const c_char,
    n: *const i32,
    a: *mut R,
    lda: *const i32,
    b: *mut R,
    ldb: *const i32,
    w: *mut R,
    work: *mut R,
    lwork: *const i32,
    iwork: *mut i32,
    liwork: *const i32,
    info: *mut i32,
}

struct HegvdComplexArgs<R> {
    name: &'static [u8],
    itype: *const i32,
    jobz: *const c_char,
    uplo: *const c_char,
    n: *const i32,
    a: *mut Complex<R>,
    lda: *const i32,
    b: *mut Complex<R>,
    ldb: *const i32,
    w: *mut R,
    work: *mut Complex<R>,
    lwork: *const i32,
    rwork: *mut R,
    lrwork: *const i32,
    iwork: *mut i32,
    liwork: *const i32,
    info: *mut i32,
}

// ---------- xSYEV / xHEEV ----------

unsafe fn syev_heev_impl<T: KernelScalar>(args: SyevArgs<T>) {
    let jz = upper_ascii(args.jobz);
    let up = upper_ascii(args.uplo);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let lwork = unsafe { *args.lwork };
    let lquery = lwork == -1;
    let min_lwork = if args.is_complex {
        (2 * n - 1).max(1)
    } else {
        (3 * n - 1).max(1)
    };

    let mut info = 0;
    if !matches!(jz, b'N' | b'V') {
        info = -1;
    } else if !matches!(up, b'U' | b'L') {
        info = -2;
    } else if n < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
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
            T::Real::from_usize((min_lwork as usize).max(1) * 4).unwrap_or(T::Real::ONE),
        );
        *args.info = 0;
    }

    if lquery || n == 0 {
        return;
    }

    if args.is_complex {
        COUNTERS.heev_ours.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.syev_ours.fetch_add(1, Ordering::Relaxed);
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let nu = n as usize;
    let ldau = lda as usize;
    let a = unsafe { col_major_view(args.a as *const T, nu, nu, ldau) };

    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(HermitianEigen::<T>::compute_scratch_req(nu, exec));
        HermitianEigen::compute(a, side, exec, MemStack::new(&mut buf))
    });

    match res {
        Ok(eig) => {
            let w = unsafe { std::slice::from_raw_parts_mut(args.w, nu) };
            w.copy_from_slice(eig.eigenvalues());

            if jz == b'V' {
                let mut a_mut = unsafe { col_major_view_mut(args.a, nu, nu, ldau) };
                let v = eig.eigenvectors();

                for j in 0..nu {
                    for i in 0..nu {
                        a_mut[(i, j)] = v[(i, j)];
                    }
                }
            }

            unsafe { *args.info = 0 };
        }
        Err(e) => {
            eprintln!(
                "[BUG] HermitianEigen failed (n={nu}, uplo={}): {e:?}",
                up as char
            );
            unsafe { *args.info = 1 };
        }
    }
}

// ---------- xSYGV / xHEGV / xSYGVD / xHEGVD (GeneralizedHermitianEigen) ----------

unsafe fn sygv_hegv_core<T: KernelScalar>(args: SygvCoreArgs<T>) {
    let SygvCoreArgs {
        is_complex,
        itype,
        wantz,
        side,
        n,
        a: a_ptr,
        lda,
        b: b_ptr,
        ldb,
        w: w_ptr,
        info: info_ptr,
    } = args;

    if is_complex {
        COUNTERS.hegv_ours.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.sygv_ours.fetch_add(1, Ordering::Relaxed);
    }

    let a_in = unsafe { col_major_view(a_ptr as *const T, n, n, lda) };
    let b_in = unsafe { col_major_view(b_ptr as *const T, n, n, ldb) };

    // Copy full Hermitian `A` and `B` with real-projected diagonals (matching LAPACK contract).
    let mut a_full = Mat::<T>::zeros(n, n);
    let mut b_full = Mat::<T>::zeros(n, n);

    match side {
        Side::Lower => {
            for j in 0..n {
                a_full[(j, j)] = T::from_real(a_in[(j, j)].real());
                b_full[(j, j)] = T::from_real(b_in[(j, j)].real());

                for i in (j + 1)..n {
                    a_full[(i, j)] = a_in[(i, j)];
                    a_full[(j, i)] = a_in[(i, j)].conj();
                    b_full[(i, j)] = b_in[(i, j)];
                    b_full[(j, i)] = b_in[(i, j)].conj();
                }
            }
        }
        Side::Upper => {
            for j in 0..n {
                a_full[(j, j)] = T::from_real(a_in[(j, j)].real());
                b_full[(j, j)] = T::from_real(b_in[(j, j)].real());

                for i in 0..j {
                    a_full[(i, j)] = a_in[(i, j)];
                    a_full[(j, i)] = a_in[(i, j)].conj();
                    b_full[(i, j)] = b_in[(i, j)];
                    b_full[(j, i)] = b_in[(i, j)].conj();
                }
            }
        }
    }

    // 1. Factor B = L * L^H (and also write requested U or L factor back to B on exit).
    let mut l_mat = b_full.clone();
    let chol_opts =
        CholeskyOptions::default().hermitian_diag_policy(HermitianDiagPolicy::ProjectReal);

    let chol_res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Cholesky::<T>::factor_scratch_req(n, exec));
        Cholesky::factor_in_place_with(
            l_mat.view_mut(),
            Side::Lower,
            chol_opts,
            exec,
            MemStack::new(&mut buf),
        )
    });

    if let Err(err) = chol_res {
        match err {
            SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { pivot }) => {
                unsafe { *info_ptr = (n + pivot + 1) as i32 };
            }
            _ => {
                unsafe { *info_ptr = (n + 1) as i32 };
            }
        }
        return;
    }

    // Zero strict upper triangle of `l_mat` so `l_mat` is exact lower-triangular `L`.
    for j in 0..n {
        for i in 0..j {
            l_mat[(i, j)] = T::ZERO;
        }
    }

    // Write requested Cholesky triangle (`L` or `U = L^H`) into `B` (LAPACK exit contract).
    let mut b_mut = unsafe { col_major_view_mut(b_ptr, n, n, ldb) };

    match side {
        Side::Lower => {
            for j in 0..n {
                for i in j..n {
                    b_mut[(i, j)] = l_mat[(i, j)];
                }
            }
        }
        Side::Upper => {
            // Note: B = U^H U for Side::Upper; factor `b_full` directly with Side::Upper so
            // `B` holds the exact upper Cholesky factor U (not L^H, which differs when B != I).
            let mut u_mat = b_full.clone();
            let u_ok = with_executor(|exec| {
                let mut buf = MemBuffer::new(Cholesky::<T>::factor_scratch_req(n, exec));
                Cholesky::factor_in_place_with(
                    u_mat.view_mut(),
                    Side::Upper,
                    chol_opts,
                    exec,
                    MemStack::new(&mut buf),
                )
            });

            if let Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite {
                pivot,
            })) = u_ok
            {
                unsafe { *info_ptr = (n + pivot + 1) as i32 };
                return;
            }

            for j in 0..n {
                for i in 0..=j {
                    b_mut[(i, j)] = u_mat[(i, j)];
                }
            }
        }
    }

    if itype == 1 {
        let res = with_executor(|exec| {
            let mut buf =
                MemBuffer::new(GeneralizedHermitianEigen::<T>::compute_scratch_req(n, exec));
            GeneralizedHermitianEigen::compute(
                a_full.view(),
                b_full.view(),
                Side::Lower,
                exec,
                MemStack::new(&mut buf),
            )
        });

        match res {
            Ok(geig) => {
                let w = unsafe { std::slice::from_raw_parts_mut(w_ptr, n) };
                w.copy_from_slice(geig.eigenvalues());

                if wantz {
                    let mut a_mut = unsafe { col_major_view_mut(a_ptr, n, n, lda) };
                    let v = geig.eigenvectors();

                    for j in 0..n {
                        for i in 0..n {
                            a_mut[(i, j)] = v[(i, j)];
                        }
                    }
                }

                unsafe { *info_ptr = 0 };
            }
            Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { pivot })) => {
                unsafe { *info_ptr = (n + pivot + 1) as i32 };
            }
            Err(e) => {
                eprintln!("[BUG] GeneralizedHermitianEigen failed (n={n}): {e:?}");
                unsafe { *info_ptr = 1 };
            }
        }
        return;
    }

    // ITYPE = 2 (A B x = λ x, Z^H B Z = I) or ITYPE = 3 (B A x = λ x, Z^H B^-1 Z = I):
    // Reduce to standard Hermitian eigenproblem C y = λ y where C = L^H A L.
    let res: Result<(Vec<T::Real>, Mat<T>), SolveError> = with_executor(|exec| {
        let req = gemm_scratch_req::<T>(n, n, n, exec)
            .or(HermitianEigen::<T>::compute_scratch_req(n, exec))
            .or(trsm_scratch_req::<T>(OpSide::Left, n, n, exec));
        let mut buf = MemBuffer::new(req);

        let mut tmp = Mat::<T>::zeros(n, n);
        gemm_conj(
            a_full.view(),
            Conj::No,
            l_mat.view(),
            Conj::No,
            tmp.view_mut(),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(&mut buf),
        )?;

        let mut c_mat = Mat::<T>::zeros(n, n);
        gemm_conj(
            l_mat.view().transpose(),
            Conj::Yes,
            tmp.view(),
            Conj::No,
            c_mat.view_mut(),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(&mut buf),
        )?;

        // Project exact Hermiticity on lower triangle.
        for j in 0..n {
            c_mat[(j, j)] = T::from_real(c_mat[(j, j)].real());

            for i in (j + 1)..n {
                let half = T::Real::from_f64(0.5);
                let avg = (c_mat[(i, j)] + c_mat[(j, i)].conj()).scale(half);
                c_mat[(i, j)] = avg;
                c_mat[(j, i)] = avg.conj();
            }
        }

        let eig =
            HermitianEigen::compute(c_mat.view(), Side::Lower, exec, MemStack::new(&mut buf))?;
        let evals = eig.eigenvalues().to_vec();

        if !wantz {
            return Ok((evals, Mat::zeros(0, 0)));
        }

        let mut z = Mat::<T>::zeros(n, n);

        if itype == 2 {
            // Solve L^H * Z = Y so Z^H B Z = Y^H Y = I.
            z.view_mut().copy_from(eig.eigenvectors())?;
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                l_mat.view(),
                z.view_mut(),
                exec,
                MemStack::new(&mut buf),
            )?;
        } else {
            // ITYPE == 3: Z = L * Y so Z^H B^-1 Z = Y^H Y = I.
            gemm_conj(
                l_mat.view(),
                Conj::No,
                eig.eigenvectors(),
                Conj::No,
                z.view_mut(),
                Accum::Replace,
                T::ONE,
                exec,
                MemStack::new(&mut buf),
            )?;
        }

        Ok((evals, z))
    });

    match res {
        Ok((evals, z)) => {
            let w = unsafe { std::slice::from_raw_parts_mut(w_ptr, n) };
            w.copy_from_slice(&evals);

            if wantz {
                let mut a_mut = unsafe { col_major_view_mut(a_ptr, n, n, lda) };

                for j in 0..n {
                    for i in 0..n {
                        a_mut[(i, j)] = z[(i, j)];
                    }
                }
            }

            unsafe { *info_ptr = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] xSYGV/xHEGV itype={itype} failed (n={n}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

unsafe fn sygv_hegv_impl<T: KernelScalar>(args: SygvArgs<T>) {
    let itype = unsafe { *args.itype };
    let jz = upper_ascii(args.jobz);
    let up = upper_ascii(args.uplo);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let lwork = unsafe { *args.lwork };
    let lquery = lwork == -1;
    let lwmin = if args.is_complex {
        (2 * n - 1).max(1)
    } else {
        (3 * n - 1).max(1)
    };

    let mut info = 0;
    if !(1..=3).contains(&itype) {
        info = -1;
    } else if !matches!(jz, b'N' | b'V') {
        info = -2;
    } else if !matches!(up, b'U' | b'L') {
        info = -3;
    } else if n < 0 {
        info = -4;
    } else if lda < n.max(1) {
        info = -6;
    } else if ldb < n.max(1) {
        info = -8;
    }

    if info == 0 {
        unsafe {
            *args.work =
                T::from_real(T::Real::from_usize((lwmin as usize) * 4).unwrap_or(T::Real::ONE));
        }

        if lwork < lwmin && !lquery {
            info = -11;
        }
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if lquery || n == 0 {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };

    unsafe {
        sygv_hegv_core(SygvCoreArgs {
            is_complex: args.is_complex,
            itype,
            wantz: jz == b'V',
            side,
            n: n as usize,
            a: args.a,
            lda: lda as usize,
            b: args.b,
            ldb: ldb as usize,
            w: args.w,
            info: args.info,
        });
    }
}

unsafe fn sygvd_real_impl<R: KernelReal>(args: SygvdRealArgs<R>) {
    let itype = unsafe { *args.itype };
    let jz = upper_ascii(args.jobz);
    let up = upper_ascii(args.uplo);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let lwork = unsafe { *args.lwork };
    let liwork = unsafe { *args.liwork };
    let wantz = jz == b'V';
    let lquery = lwork == -1 || liwork == -1;

    let (lwmin, liwmin) = if n <= 1 {
        (1, 1)
    } else if wantz {
        (1 + 6 * n + 2 * n * n, 3 + 5 * n)
    } else {
        (2 * n + 1, 1)
    };

    let mut info = 0;
    if !(1..=3).contains(&itype) {
        info = -1;
    } else if !matches!(jz, b'N' | b'V') {
        info = -2;
    } else if !matches!(up, b'U' | b'L') {
        info = -3;
    } else if n < 0 {
        info = -4;
    } else if lda < n.max(1) {
        info = -6;
    } else if ldb < n.max(1) {
        info = -8;
    }

    if info == 0 {
        unsafe {
            *args.work = R::from_usize(lwmin as usize).unwrap_or(R::ONE);
            *args.iwork = liwmin;
        }

        if lwork < lwmin && !lquery {
            info = -11;
        } else if liwork < liwmin && !lquery {
            info = -13;
        }
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if lquery || n == 0 {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };

    unsafe {
        sygv_hegv_core(SygvCoreArgs {
            is_complex: false,
            itype,
            wantz,
            side,
            n: n as usize,
            a: args.a,
            lda: lda as usize,
            b: args.b,
            ldb: ldb as usize,
            w: args.w,
            info: args.info,
        });
    }
}

unsafe fn hegvd_complex_impl<R: KernelReal>(args: HegvdComplexArgs<R>)
where
    Complex<R>: KernelScalar<Real = R>,
{
    let itype = unsafe { *args.itype };
    let jz = upper_ascii(args.jobz);
    let up = upper_ascii(args.uplo);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let lwork = unsafe { *args.lwork };
    let lrwork = unsafe { *args.lrwork };
    let liwork = unsafe { *args.liwork };
    let wantz = jz == b'V';
    let lquery = lwork == -1 || lrwork == -1 || liwork == -1;

    let (lwmin, lrwmin, liwmin) = if n <= 1 {
        (1, 1, 1)
    } else if wantz {
        (2 * n + n * n, 1 + 5 * n + 2 * n * n, 3 + 5 * n)
    } else {
        (n + 1, n, 1)
    };

    let mut info = 0;
    if !(1..=3).contains(&itype) {
        info = -1;
    } else if !matches!(jz, b'N' | b'V') {
        info = -2;
    } else if !matches!(up, b'U' | b'L') {
        info = -3;
    } else if n < 0 {
        info = -4;
    } else if lda < n.max(1) {
        info = -6;
    } else if ldb < n.max(1) {
        info = -8;
    }

    if info == 0 {
        unsafe {
            *args.work = Complex::new(R::from_usize(lwmin as usize).unwrap_or(R::ONE), R::ZERO);
            *args.rwork = R::from_usize(lrwmin as usize).unwrap_or(R::ONE);
            *args.iwork = liwmin;
        }

        if lwork < lwmin && !lquery {
            info = -11;
        } else if lrwork < lrwmin && !lquery {
            info = -13;
        } else if liwork < liwmin && !lquery {
            info = -15;
        }
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if lquery || n == 0 {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };

    unsafe {
        sygv_hegv_core(SygvCoreArgs {
            is_complex: true,
            itype,
            wantz,
            side,
            n: n as usize,
            a: args.a,
            lda: lda as usize,
            b: args.b,
            ldb: ldb as usize,
            w: args.w,
            info: args.info,
        });
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_hermitian_real {
    ($syev:ident, $sygv:ident, $sygvd:ident,
     $n_syev:literal, $n_sygv:literal, $n_sygvd:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $syev(
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            w: *mut $rty,
            work: *mut $rty,
            lwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                syev_heev_impl(SyevArgs {
                    name: $n_syev,
                    is_complex: false,
                    jobz,
                    uplo,
                    n,
                    a,
                    lda,
                    w,
                    work,
                    lwork,
                    info,
                });
            }
        }

        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $sygv(
            itype: *const i32,
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            b: *mut $rty,
            ldb: *const i32,
            w: *mut $rty,
            work: *mut $rty,
            lwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                sygv_hegv_impl(SygvArgs {
                    name: $n_sygv,
                    is_complex: false,
                    itype,
                    jobz,
                    uplo,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    w,
                    work,
                    lwork,
                    info,
                });
            }
        }

        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $sygvd(
            itype: *const i32,
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            b: *mut $rty,
            ldb: *const i32,
            w: *mut $rty,
            work: *mut $rty,
            lwork: *const i32,
            iwork: *mut i32,
            liwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                sygvd_real_impl(SygvdRealArgs {
                    name: $n_sygvd,
                    itype,
                    jobz,
                    uplo,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    w,
                    work,
                    lwork,
                    iwork,
                    liwork,
                    info,
                });
            }
        }
    };
}

export_hermitian_real!(
    ssyev_, ssygv_, ssygvd_, b"SSYEV ", b"SSYGV ", b"SSYGVD", f32
);
export_hermitian_real!(
    dsyev_, dsygv_, dsygvd_, b"DSYEV ", b"DSYGV ", b"DSYGVD", f64
);

macro_rules! export_hermitian_complex {
    ($heev:ident, $hegv:ident, $hegvd:ident,
     $n_heev:literal, $n_hegv:literal, $n_hegvd:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $heev(
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            w: *mut $rty,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                syev_heev_impl(SyevArgs {
                    name: $n_heev,
                    is_complex: true,
                    jobz,
                    uplo,
                    n,
                    a,
                    lda,
                    w,
                    work,
                    lwork,
                    info,
                });
            }
        }

        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $hegv(
            itype: *const i32,
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            b: *mut Complex<$rty>,
            ldb: *const i32,
            w: *mut $rty,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                sygv_hegv_impl(SygvArgs {
                    name: $n_hegv,
                    is_complex: true,
                    itype,
                    jobz,
                    uplo,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    w,
                    work,
                    lwork,
                    info,
                });
            }
        }

        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $hegvd(
            itype: *const i32,
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            b: *mut Complex<$rty>,
            ldb: *const i32,
            w: *mut $rty,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            rwork: *mut $rty,
            lrwork: *const i32,
            iwork: *mut i32,
            liwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                hegvd_complex_impl(HegvdComplexArgs {
                    name: $n_hegvd,
                    itype,
                    jobz,
                    uplo,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    w,
                    work,
                    lwork,
                    rwork,
                    lrwork,
                    iwork,
                    liwork,
                    info,
                });
            }
        }
    };
}

export_hermitian_complex!(
    cheev_, chegv_, chegvd_, b"CHEEV ", b"CHEGV ", b"CHEGVD", f32
);
export_hermitian_complex!(
    zheev_, zhegv_, zhegvd_, b"ZHEEV ", b"ZHEGV ", b"ZHEGVD", f64
);
