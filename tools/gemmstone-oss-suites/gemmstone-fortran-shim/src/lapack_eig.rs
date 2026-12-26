use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{
    Cholesky, CholeskyOptions, ConjTrans, Diag, Eigen, GeneralizedEigen, GeneralizedHermitianEigen,
    HermitianDiagPolicy, HermitianEigen, OpSide, Qz, QzOptions, Schur, Side, Svd, SvdJob, trsm,
    trsm_scratch_req,
};
use gemmstone::kernels::{Accum, Conj, gemm_conj, gemm_scratch_req};
use gemmstone::{
    Complex, Float, KernelReal, KernelScalar, Mat, MemBuffer, MemStack, One, SolveError,
};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

type RealSelect2<R> = unsafe extern "C" fn(*const R, *const R) -> i32;
type ComplexSelect1<R> = unsafe extern "C" fn(*const Complex<R>) -> i32;
type RealSelect3<R> = unsafe extern "C" fn(*const R, *const R, *const R) -> i32;
type ComplexSelect2<R> = unsafe extern "C" fn(*const Complex<R>, *const Complex<R>) -> i32;

// ---------- xSYEV / xHEEV ----------
#[allow(clippy::too_many_arguments)]
unsafe fn syev_heev_impl<T: KernelScalar>(
    name: &[u8],
    is_complex: bool,
    jobz_ptr: *const c_char,
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    w_ptr: *mut T::Real,
    work_ptr: *mut T,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let jz = upper_ascii(jobz_ptr);
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let min_lwork = if is_complex {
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = T::from_real(
            T::Real::from_usize((min_lwork as usize).max(1) * 4).unwrap_or(T::Real::ONE),
        );
        *info_ptr = 0;
    }
    if lquery || n == 0 {
        return;
    }

    if is_complex {
        COUNTERS.heev_ours.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.syev_ours.fetch_add(1, Ordering::Relaxed);
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let nu = n as usize;
    let ldau = lda as usize;
    let a = unsafe { col_major_view(a_ptr as *const T, nu, nu, ldau) };

    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(HermitianEigen::<T>::compute_scratch_req(nu, exec));
        HermitianEigen::compute(a, side, exec, MemStack::new(&mut buf))
    });
    match res {
        Ok(eig) => {
            let w = unsafe { std::slice::from_raw_parts_mut(w_ptr, nu) };
            w.copy_from_slice(eig.eigenvalues());
            if jz == b'V' {
                let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, ldau) };
                let v = eig.eigenvectors();
                for j in 0..nu {
                    for i in 0..nu {
                        a_mut[(i, j)] = v[(i, j)];
                    }
                }
            }
            unsafe { *info_ptr = 0 };
        }
        Err(e) => {
            eprintln!(
                "[BUG] HermitianEigen failed (n={nu}, uplo={}): {e:?}",
                up as char
            );
            unsafe { *info_ptr = 1 };
        }
    }
}

// ---------- xGESVD ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gesvd_impl<T: KernelScalar>(
    name: &[u8],
    is_complex: bool,
    jobu_ptr: *const c_char,
    jobvt_ptr: *const c_char,
    m_ptr: *const i32,
    n_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    s_ptr: *mut T::Real,
    u_ptr: *mut T,
    ldu_ptr: *const i32,
    vt_ptr: *mut T,
    ldvt_ptr: *const i32,
    work_ptr: *mut T,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let ju = upper_ascii(jobu_ptr);
    let jvt = upper_ascii(jobvt_ptr);
    let m = unsafe { *m_ptr };
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldu = unsafe { *ldu_ptr };
    let ldvt = unsafe { *ldvt_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let mnmin = m.min(n);
    let mnmax = m.max(n);
    let min_lwork = if m == 0 || n == 0 {
        1
    } else if is_complex {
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr =
            T::from_real(T::Real::from_usize((min_lwork as usize) * 4).unwrap_or(T::Real::ONE));
        *info_ptr = 0;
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

    let a_view = unsafe { col_major_view(a_ptr as *const T, mu, nu, lda as usize) };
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
                std::slice::from_raw_parts_mut(s_ptr, k).copy_from_slice(values.singular_values());
                *info_ptr = 0;
            },
            Err(_) => unsafe {
                *info_ptr = 1;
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
            let s = unsafe { std::slice::from_raw_parts_mut(s_ptr, k) };
            s.copy_from_slice(svd.singular_values());
            {
                let u = svd.u();
                match ju {
                    b'A' => {
                        let mut u_out = unsafe { col_major_view_mut(u_ptr, mu, mu, ldu as usize) };
                        for j in 0..mu {
                            for i in 0..mu {
                                u_out[(i, j)] = u[(i, j)];
                            }
                        }
                    }
                    b'S' => {
                        let mut u_out = unsafe { col_major_view_mut(u_ptr, mu, k, ldu as usize) };
                        for j in 0..k {
                            for i in 0..mu {
                                u_out[(i, j)] = u[(i, j)];
                            }
                        }
                    }
                    b'O' => {
                        let mut a_out = unsafe { col_major_view_mut(a_ptr, mu, k, lda as usize) };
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
                            unsafe { col_major_view_mut(vt_ptr, nu, nu, ldvt as usize) };
                        for j in 0..nu {
                            for i in 0..nu {
                                vt_out[(i, j)] = vh[(i, j)];
                            }
                        }
                    }
                    b'S' => {
                        let mut vt_out =
                            unsafe { col_major_view_mut(vt_ptr, k, nu, ldvt as usize) };
                        for j in 0..nu {
                            for i in 0..k {
                                vt_out[(i, j)] = vh[(i, j)];
                            }
                        }
                    }
                    b'O' => {
                        let mut a_out = unsafe { col_major_view_mut(a_ptr, k, nu, lda as usize) };
                        for j in 0..nu {
                            for i in 0..k {
                                a_out[(i, j)] = vh[(i, j)];
                            }
                        }
                    }
                    _ => {}
                }
            }
            unsafe { *info_ptr = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Svd::compute failed ({mu}x{nu}, job={job:?}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

// ---------- xGEES (Real & Complex Schur with native Schur::reorder) ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gees_real_impl<R: KernelReal>(
    name: &[u8],
    jobvs_ptr: *const c_char,
    sort_ptr: *const c_char,
    select: RealSelect2<R>,
    n_ptr: *const i32,
    a_ptr: *mut R,
    lda_ptr: *const i32,
    sdim_ptr: *mut i32,
    wr_ptr: *mut R,
    wi_ptr: *mut R,
    vs_ptr: *mut R,
    ldvs_ptr: *const i32,
    work_ptr: *mut R,
    lwork_ptr: *const i32,
    bwork_ptr: *mut i32,
    info_ptr: *mut i32,
) {
    let jvs = upper_ascii(jobvs_ptr);
    let srt = upper_ascii(sort_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldvs = unsafe { *ldvs_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let min_lwork = (3 * n).max(1);
    let mut info = 0;
    if !matches!(jvs, b'N' | b'V') {
        info = -1;
    } else if !matches!(srt, b'N' | b'S') {
        info = -2;
    } else if n < 0 {
        info = -4;
    } else if lda < n.max(1) {
        info = -6;
    } else if ldvs < 1 || (jvs == b'V' && ldvs < n) {
        info = -11;
    } else if lwork < min_lwork && !lquery {
        info = -13;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE);
        *info_ptr = 0;
        *sdim_ptr = 0;
    }
    if lquery || n == 0 {
        return;
    }

    COUNTERS.gees_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const R, nu, nu, lda as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Schur::<R>::compute_scratch_req(nu, exec));
        Schur::compute(a, exec, MemStack::new(&mut buf))
    });
    match res {
        Ok(schur) => {
            let (final_schur, reorder_failed) = if srt == b'S' {
                COUNTERS.gees_reorder_ours.fetch_add(1, Ordering::Relaxed);
                let _ = bwork_ptr;
                match schur.reorder(|eig| unsafe { select(&eig.re, &eig.im) } != 0) {
                    Ok((reordered, _m)) => (reordered, false),
                    Err(_) => (schur, true),
                }
            } else {
                (schur, false)
            };

            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let t = final_schur.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvs == b'V' {
                let mut vs_mut = unsafe { col_major_view_mut(vs_ptr, nu, nu, ldvs as usize) };
                let q = final_schur.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vs_mut[(i, j)] = q[(i, j)];
                    }
                }
            }
            let eigs = final_schur.eigenvalues();
            let wr = unsafe { std::slice::from_raw_parts_mut(wr_ptr, nu) };
            let wi = unsafe { std::slice::from_raw_parts_mut(wi_ptr, nu) };
            for i in 0..nu {
                wr[i] = eigs[i].re;
                wi[i] = eigs[i].im;
            }

            if srt == b'S' {
                let mut final_info = if reorder_failed { n + 1 } else { 0 };
                let mut sdim = 0i32;
                if final_info == 0 {
                    let mut lastsl = true;
                    let mut lst2sl = true;
                    let mut ip = 0i32;
                    for i in 0..nu {
                        let mut cursl = unsafe { select(&wr[i], &wi[i]) } != 0;
                        if wi[i] == R::ZERO {
                            if cursl {
                                sdim += 1;
                            }
                            ip = 0;
                            if cursl && !lastsl {
                                final_info = n + 2;
                            }
                        } else if ip == 1 {
                            cursl = cursl || lastsl;
                            lastsl = cursl;
                            if cursl {
                                sdim += 2;
                            }
                            ip = -1;
                            if cursl && !lst2sl {
                                final_info = n + 2;
                            }
                        } else {
                            ip = 1;
                        }
                        lst2sl = lastsl;
                        lastsl = cursl;
                    }
                }
                unsafe {
                    *sdim_ptr = sdim;
                    *info_ptr = final_info;
                }
            } else {
                unsafe {
                    *sdim_ptr = 0;
                    *info_ptr = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Float Schur failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gees_complex_impl<R: KernelReal>(
    name: &[u8],
    jobvs_ptr: *const c_char,
    sort_ptr: *const c_char,
    select: ComplexSelect1<R>,
    n_ptr: *const i32,
    a_ptr: *mut Complex<R>,
    lda_ptr: *const i32,
    sdim_ptr: *mut i32,
    w_ptr: *mut Complex<R>,
    vs_ptr: *mut Complex<R>,
    ldvs_ptr: *const i32,
    work_ptr: *mut Complex<R>,
    lwork_ptr: *const i32,
    bwork_ptr: *mut i32,
    info_ptr: *mut i32,
) where
    Complex<R>: KernelScalar<Real = R>,
{
    let jvs = upper_ascii(jobvs_ptr);
    let srt = upper_ascii(sort_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldvs = unsafe { *ldvs_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let min_lwork = (2 * n).max(1);
    let mut info = 0;
    if !matches!(jvs, b'N' | b'V') {
        info = -1;
    } else if !matches!(srt, b'N' | b'S') {
        info = -2;
    } else if n < 0 {
        info = -4;
    } else if lda < n.max(1) {
        info = -6;
    } else if ldvs < 1 || (jvs == b'V' && ldvs < n) {
        info = -10;
    } else if lwork < min_lwork && !lquery {
        info = -12;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = Complex::new(
            R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
            R::ZERO,
        );
        *info_ptr = 0;
        *sdim_ptr = 0;
    }
    if lquery || n == 0 {
        return;
    }

    COUNTERS.gees_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const Complex<R>, nu, nu, lda as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Schur::<Complex<R>>::compute_scratch_req(nu, exec));
        Schur::compute(a, exec, MemStack::new(&mut buf))
    });
    match res {
        Ok(schur) => {
            let (final_schur, reorder_failed) = if srt == b'S' {
                COUNTERS.gees_reorder_ours.fetch_add(1, Ordering::Relaxed);
                let _ = bwork_ptr;
                match schur.reorder(|eig| unsafe { select(&eig) } != 0) {
                    Ok((reordered, _m)) => (reordered, false),
                    Err(_) => (schur, true),
                }
            } else {
                (schur, false)
            };

            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let t = final_schur.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvs == b'V' {
                let mut vs_mut = unsafe { col_major_view_mut(vs_ptr, nu, nu, ldvs as usize) };
                let q = final_schur.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vs_mut[(i, j)] = q[(i, j)];
                    }
                }
            }
            let eigs = final_schur.eigenvalues();
            let w = unsafe { std::slice::from_raw_parts_mut(w_ptr, nu) };
            w.copy_from_slice(&eigs);

            if srt == b'S' {
                let mut final_info = if reorder_failed { n + 1 } else { 0 };
                let mut sdim = 0i32;
                if final_info == 0 {
                    let mut lastsl = true;
                    for wi in w.iter() {
                        let cursl = unsafe { select(wi) } != 0;
                        if cursl {
                            sdim += 1;
                        }
                        if cursl && !lastsl {
                            final_info = n + 2;
                        }
                        lastsl = cursl;
                    }
                }
                unsafe {
                    *sdim_ptr = sdim;
                    *info_ptr = final_info;
                }
            } else {
                unsafe {
                    *sdim_ptr = 0;
                    *info_ptr = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Complex Schur failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

// ---------- xGGES (Real & Complex QZ with native GeneralizedSchur::reorder) ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gges_real_impl<R: KernelReal>(
    name: &[u8],
    jobvsl_ptr: *const c_char,
    jobvsr_ptr: *const c_char,
    sort_ptr: *const c_char,
    selctg: RealSelect3<R>,
    n_ptr: *const i32,
    a_ptr: *mut R,
    lda_ptr: *const i32,
    b_ptr: *mut R,
    ldb_ptr: *const i32,
    sdim_ptr: *mut i32,
    alphar_ptr: *mut R,
    alphai_ptr: *mut R,
    beta_ptr: *mut R,
    vsl_ptr: *mut R,
    ldvsl_ptr: *const i32,
    vsr_ptr: *mut R,
    ldvsr_ptr: *const i32,
    work_ptr: *mut R,
    lwork_ptr: *const i32,
    bwork_ptr: *mut i32,
    info_ptr: *mut i32,
) {
    let jvsl = upper_ascii(jobvsl_ptr);
    let jvsr = upper_ascii(jobvsr_ptr);
    let srt = upper_ascii(sort_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let ldvsl = unsafe { *ldvsl_ptr };
    let ldvsr = unsafe { *ldvsr_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let min_lwork = if n == 0 { 1 } else { (8 * n).max(6 * n + 16) };

    let mut info = 0;
    if !matches!(jvsl, b'N' | b'V') {
        info = -1;
    } else if !matches!(jvsr, b'N' | b'V') {
        info = -2;
    } else if !matches!(srt, b'N' | b'S') {
        info = -3;
    } else if n < 0 {
        info = -5;
    } else if lda < n.max(1) {
        info = -7;
    } else if ldb < n.max(1) {
        info = -9;
    } else if ldvsl < 1 || (jvsl == b'V' && ldvsl < n) {
        info = -15;
    } else if ldvsr < 1 || (jvsr == b'V' && ldvsr < n) {
        info = -17;
    } else if lwork < min_lwork && !lquery {
        info = -19;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = R::from_usize((min_lwork as usize) * 2).unwrap_or(R::ONE);
        *info_ptr = 0;
        *sdim_ptr = 0;
    }
    if lquery || n == 0 {
        return;
    }

    COUNTERS.gges_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const R, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(b_ptr as *const R, nu, nu, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Qz::<R>::compute_scratch_req(nu, exec));
        Qz::compute(a, b, exec, MemStack::new(&mut buf))
    });
    match res {
        Ok(qz) => {
            let (final_qz, reorder_failed) = if srt == b'S' {
                COUNTERS.gges_reorder_ours.fetch_add(1, Ordering::Relaxed);
                let _ = bwork_ptr;
                match qz.reorder(|alpha, beta| unsafe { selctg(&alpha.re, &alpha.im, &beta) } != 0)
                {
                    Ok((reordered, _m)) => (reordered, false),
                    Err(_) => (qz, true),
                }
            } else {
                (qz, false)
            };

            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let mut b_mut = unsafe { col_major_view_mut(b_ptr, nu, nu, ldb as usize) };
            let s = final_qz.s();
            let t = final_qz.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = s[(i, j)];
                    b_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvsl == b'V' {
                let mut vsl = unsafe { col_major_view_mut(vsl_ptr, nu, nu, ldvsl as usize) };
                let q = final_qz.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vsl[(i, j)] = q[(i, j)];
                    }
                }
            }
            if jvsr == b'V' {
                let mut vsr = unsafe { col_major_view_mut(vsr_ptr, nu, nu, ldvsr as usize) };
                let z = final_qz.z();
                for j in 0..nu {
                    for i in 0..nu {
                        vsr[(i, j)] = z[(i, j)];
                    }
                }
            }
            let eigs = final_qz.eigenvalues();
            let ar = unsafe { std::slice::from_raw_parts_mut(alphar_ptr, nu) };
            let ai = unsafe { std::slice::from_raw_parts_mut(alphai_ptr, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(beta_ptr, nu) };
            for i in 0..nu {
                ar[i] = eigs[i].0.re;
                ai[i] = eigs[i].0.im;
                bt[i] = eigs[i].1;
            }

            if srt == b'S' {
                let mut final_info = if reorder_failed { n + 3 } else { 0 };
                let mut lastsl = true;
                let mut lst2sl = true;
                let mut ip = 0i32;
                let mut sdim = 0i32;
                for i in 0..nu {
                    let mut cursl = unsafe { selctg(&ar[i], &ai[i], &bt[i]) } != 0;
                    if ai[i] == R::ZERO {
                        if cursl {
                            sdim += 1;
                        }
                        ip = 0;
                        if cursl && !lastsl {
                            final_info = n + 2;
                        }
                    } else if ip == 1 {
                        cursl = cursl || lastsl;
                        lastsl = cursl;
                        if cursl {
                            sdim += 2;
                        }
                        ip = -1;
                        if cursl && !lst2sl {
                            final_info = n + 2;
                        }
                    } else {
                        ip = 1;
                    }
                    lst2sl = lastsl;
                    lastsl = cursl;
                }
                unsafe {
                    *sdim_ptr = sdim;
                    *info_ptr = final_info;
                }
            } else {
                unsafe {
                    *sdim_ptr = 0;
                    *info_ptr = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Float Qz failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gges_complex_impl<R: KernelReal>(
    name: &[u8],
    jobvsl_ptr: *const c_char,
    jobvsr_ptr: *const c_char,
    sort_ptr: *const c_char,
    selctg: ComplexSelect2<R>,
    n_ptr: *const i32,
    a_ptr: *mut Complex<R>,
    lda_ptr: *const i32,
    b_ptr: *mut Complex<R>,
    ldb_ptr: *const i32,
    sdim_ptr: *mut i32,
    alpha_ptr: *mut Complex<R>,
    beta_ptr: *mut Complex<R>,
    vsl_ptr: *mut Complex<R>,
    ldvsl_ptr: *const i32,
    vsr_ptr: *mut Complex<R>,
    ldvsr_ptr: *const i32,
    work_ptr: *mut Complex<R>,
    lwork_ptr: *const i32,
    bwork_ptr: *mut i32,
    info_ptr: *mut i32,
) where
    Complex<R>: KernelScalar<Real = R>,
{
    let jvsl = upper_ascii(jobvsl_ptr);
    let jvsr = upper_ascii(jobvsr_ptr);
    let srt = upper_ascii(sort_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let ldvsl = unsafe { *ldvsl_ptr };
    let ldvsr = unsafe { *ldvsr_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let min_lwork = (2 * n).max(1);

    let mut info = 0;
    if !matches!(jvsl, b'N' | b'V') {
        info = -1;
    } else if !matches!(jvsr, b'N' | b'V') {
        info = -2;
    } else if !matches!(srt, b'N' | b'S') {
        info = -3;
    } else if n < 0 {
        info = -5;
    } else if lda < n.max(1) {
        info = -7;
    } else if ldb < n.max(1) {
        info = -9;
    } else if ldvsl < 1 || (jvsl == b'V' && ldvsl < n) {
        info = -14;
    } else if ldvsr < 1 || (jvsr == b'V' && ldvsr < n) {
        info = -16;
    } else if lwork < min_lwork && !lquery {
        info = -18;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = Complex::new(
            R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
            R::ZERO,
        );
        *info_ptr = 0;
        *sdim_ptr = 0;
    }
    if lquery || n == 0 {
        return;
    }

    COUNTERS.gges_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const Complex<R>, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(b_ptr as *const Complex<R>, nu, nu, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Qz::<Complex<R>>::compute_scratch_req(nu, exec));
        Qz::compute(a, b, exec, MemStack::new(&mut buf))
    });
    match res {
        Ok(qz) => {
            let (final_qz, reorder_failed) = if srt == b'S' {
                COUNTERS.gges_reorder_ours.fetch_add(1, Ordering::Relaxed);
                let _ = bwork_ptr;
                match qz.reorder(|alpha, beta| {
                    let bc = Complex::new(beta, R::ZERO);
                    unsafe { selctg(&alpha, &bc) != 0 }
                }) {
                    Ok((reordered, _m)) => (reordered, false),
                    Err(_) => (qz, true),
                }
            } else {
                (qz, false)
            };

            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let mut b_mut = unsafe { col_major_view_mut(b_ptr, nu, nu, ldb as usize) };
            let s = final_qz.s();
            let t = final_qz.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = s[(i, j)];
                    b_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvsl == b'V' {
                let mut vsl = unsafe { col_major_view_mut(vsl_ptr, nu, nu, ldvsl as usize) };
                let q = final_qz.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vsl[(i, j)] = q[(i, j)];
                    }
                }
            }
            if jvsr == b'V' {
                let mut vsr = unsafe { col_major_view_mut(vsr_ptr, nu, nu, ldvsr as usize) };
                let z = final_qz.z();
                for j in 0..nu {
                    for i in 0..nu {
                        vsr[(i, j)] = z[(i, j)];
                    }
                }
            }
            let eigs = final_qz.eigenvalues();
            let al = unsafe { std::slice::from_raw_parts_mut(alpha_ptr, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(beta_ptr, nu) };
            for i in 0..nu {
                al[i] = eigs[i].0;
                bt[i] = Complex::new(eigs[i].1, R::ZERO);
            }

            if srt == b'S' {
                let mut final_info = if reorder_failed { n + 3 } else { 0 };
                let mut lastsl = true;
                let mut sdim = 0i32;
                for i in 0..nu {
                    let cursl = unsafe { selctg(&al[i], &bt[i]) } != 0;
                    if cursl {
                        sdim += 1;
                    }
                    if cursl && !lastsl {
                        final_info = n + 2;
                    }
                    lastsl = cursl;
                }
                unsafe {
                    *sdim_ptr = sdim;
                    *info_ptr = final_info;
                }
            } else {
                unsafe {
                    *sdim_ptr = 0;
                    *info_ptr = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Complex Qz failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

// ---------- xSYGV / xHEGV / xSYGVD / xHEGVD (GeneralizedHermitianEigen) ----------
#[allow(clippy::too_many_arguments)]
unsafe fn sygv_hegv_core<T: KernelScalar>(
    is_complex: bool,
    itype: i32,
    wantz: bool,
    side: Side,
    n: usize,
    a_ptr: *mut T,
    lda: usize,
    b_ptr: *mut T,
    ldb: usize,
    w_ptr: *mut T::Real,
    info_ptr: *mut i32,
) {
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

#[allow(clippy::too_many_arguments)]
unsafe fn sygv_hegv_impl<T: KernelScalar>(
    name: &[u8],
    is_complex: bool,
    itype_ptr: *const i32,
    jobz_ptr: *const c_char,
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    b_ptr: *mut T,
    ldb_ptr: *const i32,
    w_ptr: *mut T::Real,
    work_ptr: *mut T,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let itype = unsafe { *itype_ptr };
    let jz = upper_ascii(jobz_ptr);
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let lwmin = if is_complex {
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
            *work_ptr =
                T::from_real(T::Real::from_usize((lwmin as usize) * 4).unwrap_or(T::Real::ONE));
        }
        if lwork < lwmin && !lquery {
            info = -11;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if lquery || n == 0 {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    unsafe {
        sygv_hegv_core(
            is_complex,
            itype,
            jz == b'V',
            side,
            n as usize,
            a_ptr,
            lda as usize,
            b_ptr,
            ldb as usize,
            w_ptr,
            info_ptr,
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn sygvd_real_impl<R: KernelReal>(
    name: &[u8],
    itype_ptr: *const i32,
    jobz_ptr: *const c_char,
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut R,
    lda_ptr: *const i32,
    b_ptr: *mut R,
    ldb_ptr: *const i32,
    w_ptr: *mut R,
    work_ptr: *mut R,
    lwork_ptr: *const i32,
    iwork_ptr: *mut i32,
    liwork_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let itype = unsafe { *itype_ptr };
    let jz = upper_ascii(jobz_ptr);
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let lwork = unsafe { *lwork_ptr };
    let liwork = unsafe { *liwork_ptr };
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
            *work_ptr = R::from_usize(lwmin as usize).unwrap_or(R::ONE);
            *iwork_ptr = liwmin;
        }
        if lwork < lwmin && !lquery {
            info = -11;
        } else if liwork < liwmin && !lquery {
            info = -13;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if lquery || n == 0 {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    unsafe {
        sygv_hegv_core(
            false,
            itype,
            wantz,
            side,
            n as usize,
            a_ptr,
            lda as usize,
            b_ptr,
            ldb as usize,
            w_ptr,
            info_ptr,
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn hegvd_complex_impl<R: KernelReal>(
    name: &[u8],
    itype_ptr: *const i32,
    jobz_ptr: *const c_char,
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut Complex<R>,
    lda_ptr: *const i32,
    b_ptr: *mut Complex<R>,
    ldb_ptr: *const i32,
    w_ptr: *mut R,
    work_ptr: *mut Complex<R>,
    lwork_ptr: *const i32,
    rwork_ptr: *mut R,
    lrwork_ptr: *const i32,
    iwork_ptr: *mut i32,
    liwork_ptr: *const i32,
    info_ptr: *mut i32,
) where
    Complex<R>: KernelScalar<Real = R>,
{
    let itype = unsafe { *itype_ptr };
    let jz = upper_ascii(jobz_ptr);
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lrwork = unsafe { *lrwork_ptr };
    let liwork = unsafe { *liwork_ptr };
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
            *work_ptr = Complex::new(R::from_usize(lwmin as usize).unwrap_or(R::ONE), R::ZERO);
            *rwork_ptr = R::from_usize(lrwmin as usize).unwrap_or(R::ONE);
            *iwork_ptr = liwmin;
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if lquery || n == 0 {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    unsafe {
        sygv_hegv_core(
            true,
            itype,
            wantz,
            side,
            n as usize,
            a_ptr,
            lda as usize,
            b_ptr,
            ldb as usize,
            w_ptr,
            info_ptr,
        );
    }
}

// ---------- Eigenvector packing helpers for xGEEV and xGGEV ----------

/// Normalize a complex vector to unit Euclidean norm with its largest-magnitude component real
/// positive (matching LAPACK `xGEEV` convention).
fn normalize_geev_col<R: KernelReal>(col: &mut [Complex<R>]) {
    let mut max_abs = R::ZERO;
    let mut max_idx = 0usize;
    for (i, z) in col.iter().enumerate() {
        let m = z.re.hypot(z.im);
        if m > max_abs {
            max_abs = m;
            max_idx = i;
        }
    }
    if max_abs == R::ZERO || !max_abs.is_finite() {
        return;
    }

    let inv_max = KernelScalar::div_fast(R::ONE, max_abs);
    let mut sum_sq = R::ZERO;
    for z in col.iter_mut() {
        z.re *= inv_max;
        z.im *= inv_max;
        sum_sq += z.re * z.re + z.im * z.im;
    }
    let norm = sum_sq.sqrt();
    if norm == R::ZERO || !norm.is_finite() {
        return;
    }
    let inv_norm = KernelScalar::div_fast(R::ONE, norm);
    let zmax = col[max_idx];
    let zmax_abs = zmax.re.hypot(zmax.im);
    let phase = if zmax_abs > R::ZERO {
        Complex::new(
            KernelScalar::div_fast(zmax.re, zmax_abs),
            -KernelScalar::div_fast(zmax.im, zmax_abs),
        )
    } else {
        Complex::new(R::ONE, R::ZERO)
    };
    for z in col.iter_mut() {
        let r = Complex::new(z.re * inv_norm, z.im * inv_norm) * phase;
        *z = r;
    }
    col[max_idx].im = R::ZERO;
}

/// Normalize a complex vector so `max_i (|Re(v_i)| + |Im(v_i)|) == 1` (matching LAPACK `xGGEV`).
fn normalize_ggev_col<R: KernelReal>(col: &mut [Complex<R>]) {
    let mut max_l1 = R::ZERO;
    for z in col.iter() {
        let v = z.re.abs() + z.im.abs();
        if v > max_l1 {
            max_l1 = v;
        }
    }
    if max_l1 == R::ZERO || !max_l1.is_finite() {
        return;
    }
    let inv = KernelScalar::div_fast(R::ONE, max_l1);
    for z in col.iter_mut() {
        z.re *= inv;
        z.im *= inv;
    }
}

/// Pack complex eigenvectors of a real matrix into LAPACK's real `(Re, Im)` column-pair layout.
fn pack_real_eigenvectors<R: KernelReal>(
    vecs: gemmstone::MatrixView<'_, Complex<R>>,
    wi: &[R],
    mut out: gemmstone::MatrixViewMut<'_, R>,
    unit_2norm: bool,
) {
    let n = wi.len();
    let mut col_buf = vec![Complex::new(R::ZERO, R::ZERO); n];
    let mut j = 0usize;
    while j < n {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = vecs[(i, j)];
        }
        if wi[j] == R::ZERO || j + 1 >= n {
            for z in &mut col_buf {
                z.im = R::ZERO;
            }
            if unit_2norm {
                normalize_geev_col(&mut col_buf);
            } else {
                normalize_ggev_col(&mut col_buf);
            }
            for (i, z) in col_buf.iter().enumerate() {
                out[(i, j)] = z.re;
            }
            j += 1;
        } else {
            if unit_2norm {
                normalize_geev_col(&mut col_buf);
            } else {
                normalize_ggev_col(&mut col_buf);
            }
            for (i, z) in col_buf.iter().enumerate() {
                out[(i, j)] = z.re;
                out[(i, j + 1)] = z.im;
            }
            j += 2;
        }
    }
}

// ---------- xGEEV (Real & Complex Eigen) ----------
#[allow(clippy::too_many_arguments)]
unsafe fn geev_real_impl<R: KernelReal>(
    name: &[u8],
    jobvl_ptr: *const c_char,
    jobvr_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut R,
    lda_ptr: *const i32,
    wr_ptr: *mut R,
    wi_ptr: *mut R,
    vl_ptr: *mut R,
    ldvl_ptr: *const i32,
    vr_ptr: *mut R,
    ldvr_ptr: *const i32,
    work_ptr: *mut R,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let jvl = upper_ascii(jobvl_ptr);
    let jvr = upper_ascii(jobvr_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldvl = unsafe { *ldvl_ptr };
    let ldvr = unsafe { *ldvr_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let want_vl = jvl == b'V';
    let want_vr = jvr == b'V';
    let min_lwork = if n == 0 {
        1
    } else if want_vl || want_vr {
        (4 * n).max(1)
    } else {
        (3 * n).max(1)
    };

    let mut info = 0;
    if !matches!(jvl, b'N' | b'V') {
        info = -1;
    } else if !matches!(jvr, b'N' | b'V') {
        info = -2;
    } else if n < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldvl < 1 || (want_vl && ldvl < n) {
        info = -9;
    } else if ldvr < 1 || (want_vr && ldvr < n) {
        info = -11;
    }
    if info == 0 {
        unsafe {
            *work_ptr = R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE);
        }
        if lwork < min_lwork && !lquery {
            info = -13;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if lquery || n == 0 {
        return;
    }

    COUNTERS.geev_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const R, nu, nu, lda as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Eigen::<R>::compute_scratch_req(nu, exec));
        if want_vl {
            Eigen::compute_with_left(a, exec, MemStack::new(&mut buf))
        } else {
            Eigen::compute(a, exec, MemStack::new(&mut buf))
        }
    });
    match res {
        Ok(eig) => {
            let eigs = eig.eigenvalues();
            let wr = unsafe { std::slice::from_raw_parts_mut(wr_ptr, nu) };
            let wi = unsafe { std::slice::from_raw_parts_mut(wi_ptr, nu) };
            for i in 0..nu {
                wr[i] = eigs[i].re;
                wi[i] = eigs[i].im;
            }
            if want_vr {
                let vr = unsafe { col_major_view_mut(vr_ptr, nu, nu, ldvr as usize) };
                pack_real_eigenvectors(eig.eigenvectors(), wi, vr, true);
            }
            if want_vl && let Some(left) = eig.left_eigenvectors() {
                let vl = unsafe { col_major_view_mut(vl_ptr, nu, nu, ldvl as usize) };
                pack_real_eigenvectors(left, wi, vl, true);
            }
            unsafe { *info_ptr = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Float Eigen failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn geev_complex_impl<R: KernelReal>(
    name: &[u8],
    jobvl_ptr: *const c_char,
    jobvr_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut Complex<R>,
    lda_ptr: *const i32,
    w_ptr: *mut Complex<R>,
    vl_ptr: *mut Complex<R>,
    ldvl_ptr: *const i32,
    vr_ptr: *mut Complex<R>,
    ldvr_ptr: *const i32,
    work_ptr: *mut Complex<R>,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) where
    Complex<R>: KernelScalar<Real = R>,
{
    let jvl = upper_ascii(jobvl_ptr);
    let jvr = upper_ascii(jobvr_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldvl = unsafe { *ldvl_ptr };
    let ldvr = unsafe { *ldvr_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let want_vl = jvl == b'V';
    let want_vr = jvr == b'V';
    let min_lwork = (2 * n).max(1);

    let mut info = 0;
    if !matches!(jvl, b'N' | b'V') {
        info = -1;
    } else if !matches!(jvr, b'N' | b'V') {
        info = -2;
    } else if n < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldvl < 1 || (want_vl && ldvl < n) {
        info = -8;
    } else if ldvr < 1 || (want_vr && ldvr < n) {
        info = -10;
    }
    if info == 0 {
        unsafe {
            *work_ptr = Complex::new(
                R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
                R::ZERO,
            );
        }
        if lwork < min_lwork && !lquery {
            info = -12;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if lquery || n == 0 {
        return;
    }

    COUNTERS.geev_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const Complex<R>, nu, nu, lda as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Eigen::<Complex<R>>::compute_scratch_req(nu, exec));
        if want_vl {
            Eigen::compute_with_left(a, exec, MemStack::new(&mut buf))
        } else {
            Eigen::compute(a, exec, MemStack::new(&mut buf))
        }
    });
    match res {
        Ok(eig) => {
            let w = unsafe { std::slice::from_raw_parts_mut(w_ptr, nu) };
            w.copy_from_slice(eig.eigenvalues());
            let mut col_buf = vec![Complex::new(R::ZERO, R::ZERO); nu];
            if want_vr {
                let mut vr = unsafe { col_major_view_mut(vr_ptr, nu, nu, ldvr as usize) };
                let vecs = eig.eigenvectors();
                for j in 0..nu {
                    for (i, slot) in col_buf.iter_mut().enumerate() {
                        *slot = vecs[(i, j)];
                    }
                    normalize_geev_col(&mut col_buf);
                    for (i, &z) in col_buf.iter().enumerate() {
                        vr[(i, j)] = z;
                    }
                }
            }
            if want_vl && let Some(left) = eig.left_eigenvectors() {
                let mut vl = unsafe { col_major_view_mut(vl_ptr, nu, nu, ldvl as usize) };
                for j in 0..nu {
                    for (i, slot) in col_buf.iter_mut().enumerate() {
                        *slot = left[(i, j)];
                    }
                    normalize_geev_col(&mut col_buf);
                    for (i, &z) in col_buf.iter().enumerate() {
                        vl[(i, j)] = z;
                    }
                }
            }
            unsafe { *info_ptr = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Complex Eigen failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

// ---------- xGGEV (Real & Complex GeneralizedEigen) ----------
#[allow(clippy::too_many_arguments)]
unsafe fn ggev_real_impl<R: KernelReal>(
    name: &[u8],
    jobvl_ptr: *const c_char,
    jobvr_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut R,
    lda_ptr: *const i32,
    b_ptr: *mut R,
    ldb_ptr: *const i32,
    alphar_ptr: *mut R,
    alphai_ptr: *mut R,
    beta_ptr: *mut R,
    vl_ptr: *mut R,
    ldvl_ptr: *const i32,
    vr_ptr: *mut R,
    ldvr_ptr: *const i32,
    work_ptr: *mut R,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let jvl = upper_ascii(jobvl_ptr);
    let jvr = upper_ascii(jobvr_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let ldvl = unsafe { *ldvl_ptr };
    let ldvr = unsafe { *ldvr_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let want_vl = jvl == b'V';
    let want_vr = jvr == b'V';
    let min_lwork = (8 * n).max(1);

    let mut info = 0;
    if !matches!(jvl, b'N' | b'V') {
        info = -1;
    } else if !matches!(jvr, b'N' | b'V') {
        info = -2;
    } else if n < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldb < n.max(1) {
        info = -7;
    } else if ldvl < 1 || (want_vl && ldvl < n) {
        info = -12;
    } else if ldvr < 1 || (want_vr && ldvr < n) {
        info = -14;
    }
    if info == 0 {
        unsafe {
            *work_ptr = R::from_usize((min_lwork as usize) * 2).unwrap_or(R::ONE);
        }
        if lwork < min_lwork && !lquery {
            info = -16;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if lquery || n == 0 {
        return;
    }

    COUNTERS.ggev_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const R, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(b_ptr as *const R, nu, nu, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(GeneralizedEigen::<R>::compute_scratch_req(nu, exec));
        GeneralizedEigen::compute_with_options(
            a,
            b,
            QzOptions::default(),
            want_vl,
            exec,
            MemStack::new(&mut buf),
        )
    });
    match res {
        Ok(geig) => {
            let eigs = geig.eigenvalues();
            let ar = unsafe { std::slice::from_raw_parts_mut(alphar_ptr, nu) };
            let ai = unsafe { std::slice::from_raw_parts_mut(alphai_ptr, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(beta_ptr, nu) };
            for i in 0..nu {
                ar[i] = eigs[i].0.re;
                ai[i] = eigs[i].0.im;
                bt[i] = eigs[i].1;
            }
            if want_vr {
                let vr = unsafe { col_major_view_mut(vr_ptr, nu, nu, ldvr as usize) };
                pack_real_eigenvectors(geig.eigenvectors(), ai, vr, false);
            }
            if want_vl && let Some(left) = geig.left_eigenvectors() {
                let vl = unsafe { col_major_view_mut(vl_ptr, nu, nu, ldvl as usize) };
                pack_real_eigenvectors(left, ai, vl, false);
            }
            unsafe { *info_ptr = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Float GeneralizedEigen failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn ggev_complex_impl<R: KernelReal>(
    name: &[u8],
    jobvl_ptr: *const c_char,
    jobvr_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut Complex<R>,
    lda_ptr: *const i32,
    b_ptr: *mut Complex<R>,
    ldb_ptr: *const i32,
    alpha_ptr: *mut Complex<R>,
    beta_ptr: *mut Complex<R>,
    vl_ptr: *mut Complex<R>,
    ldvl_ptr: *const i32,
    vr_ptr: *mut Complex<R>,
    ldvr_ptr: *const i32,
    work_ptr: *mut Complex<R>,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) where
    Complex<R>: KernelScalar<Real = R>,
{
    let jvl = upper_ascii(jobvl_ptr);
    let jvr = upper_ascii(jobvr_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let ldvl = unsafe { *ldvl_ptr };
    let ldvr = unsafe { *ldvr_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let want_vl = jvl == b'V';
    let want_vr = jvr == b'V';
    let min_lwork = (2 * n).max(1);

    let mut info = 0;
    if !matches!(jvl, b'N' | b'V') {
        info = -1;
    } else if !matches!(jvr, b'N' | b'V') {
        info = -2;
    } else if n < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldb < n.max(1) {
        info = -7;
    } else if ldvl < 1 || (want_vl && ldvl < n) {
        info = -11;
    } else if ldvr < 1 || (want_vr && ldvr < n) {
        info = -13;
    }
    if info == 0 {
        unsafe {
            *work_ptr = Complex::new(
                R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
                R::ZERO,
            );
        }
        if lwork < min_lwork && !lquery {
            info = -15;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if lquery || n == 0 {
        return;
    }

    COUNTERS.ggev_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr as *const Complex<R>, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(b_ptr as *const Complex<R>, nu, nu, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(GeneralizedEigen::<Complex<R>>::compute_scratch_req(
            nu, exec,
        ));
        GeneralizedEigen::compute_with_options(
            a,
            b,
            QzOptions::default(),
            want_vl,
            exec,
            MemStack::new(&mut buf),
        )
    });
    match res {
        Ok(geig) => {
            let eigs = geig.eigenvalues();
            let al = unsafe { std::slice::from_raw_parts_mut(alpha_ptr, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(beta_ptr, nu) };
            for i in 0..nu {
                al[i] = eigs[i].0;
                bt[i] = Complex::new(eigs[i].1, R::ZERO);
            }
            let mut col_buf = vec![Complex::new(R::ZERO, R::ZERO); nu];
            if want_vr {
                let mut vr = unsafe { col_major_view_mut(vr_ptr, nu, nu, ldvr as usize) };
                let vecs = geig.eigenvectors();
                for j in 0..nu {
                    for (i, slot) in col_buf.iter_mut().enumerate() {
                        *slot = vecs[(i, j)];
                    }
                    normalize_ggev_col(&mut col_buf);
                    for (i, &z) in col_buf.iter().enumerate() {
                        vr[(i, j)] = z;
                    }
                }
            }
            if want_vl && let Some(left) = geig.left_eigenvectors() {
                let mut vl = unsafe { col_major_view_mut(vl_ptr, nu, nu, ldvl as usize) };
                for j in 0..nu {
                    for (i, slot) in col_buf.iter_mut().enumerate() {
                        *slot = left[(i, j)];
                    }
                    normalize_ggev_col(&mut col_buf);
                    for (i, &z) in col_buf.iter().enumerate() {
                        vl[(i, j)] = z;
                    }
                }
            }
            unsafe { *info_ptr = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Complex GeneralizedEigen failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_eig_real {
    ($syev:ident, $sygv:ident, $sygvd:ident, $gesvd:ident, $gees:ident, $gges:ident, $geev:ident, $ggev:ident, $ggev3:ident,
     $n_syev:literal, $n_sygv:literal, $n_sygvd:literal, $n_svd:literal, $n_gees:literal, $n_gges:literal, $n_geev:literal, $n_ggev:literal, $n_ggev3:literal, $rty:ty) => {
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
            unsafe { syev_heev_impl($n_syev, false, jobz, uplo, n, a, lda, w, work, lwork, info) };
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
                sygv_hegv_impl(
                    $n_sygv, false, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info,
                )
            };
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
                sygvd_real_impl(
                    $n_sygvd, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, iwork, liwork,
                    info,
                )
            };
        }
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
                gesvd_impl(
                    $n_svd, false, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork,
                    info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gees(
            jobvs: *const c_char,
            sort: *const c_char,
            select: RealSelect2<$rty>,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            sdim: *mut i32,
            wr: *mut $rty,
            wi: *mut $rty,
            vs: *mut $rty,
            ldvs: *const i32,
            work: *mut $rty,
            lwork: *const i32,
            bwork: *mut i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                gees_real_impl(
                    $n_gees, jobvs, sort, select, n, a, lda, sdim, wr, wi, vs, ldvs, work, lwork,
                    bwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gges(
            jobvsl: *const c_char,
            jobvsr: *const c_char,
            sort: *const c_char,
            selctg: RealSelect3<$rty>,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            b: *mut $rty,
            ldb: *const i32,
            sdim: *mut i32,
            alphar: *mut $rty,
            alphai: *mut $rty,
            beta: *mut $rty,
            vsl: *mut $rty,
            ldvsl: *const i32,
            vsr: *mut $rty,
            ldvsr: *const i32,
            work: *mut $rty,
            lwork: *const i32,
            bwork: *mut i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
            _l3: usize,
        ) {
            unsafe {
                gges_real_impl(
                    $n_gges, jobvsl, jobvsr, sort, selctg, n, a, lda, b, ldb, sdim, alphar, alphai,
                    beta, vsl, ldvsl, vsr, ldvsr, work, lwork, bwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $geev(
            jobvl: *const c_char,
            jobvr: *const c_char,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            wr: *mut $rty,
            wi: *mut $rty,
            vl: *mut $rty,
            ldvl: *const i32,
            vr: *mut $rty,
            ldvr: *const i32,
            work: *mut $rty,
            lwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                geev_real_impl(
                    $n_geev, jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, work, lwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $ggev(
            jobvl: *const c_char,
            jobvr: *const c_char,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            b: *mut $rty,
            ldb: *const i32,
            alphar: *mut $rty,
            alphai: *mut $rty,
            beta: *mut $rty,
            vl: *mut $rty,
            ldvl: *const i32,
            vr: *mut $rty,
            ldvr: *const i32,
            work: *mut $rty,
            lwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                ggev_real_impl(
                    $n_ggev, jobvl, jobvr, n, a, lda, b, ldb, alphar, alphai, beta, vl, ldvl, vr,
                    ldvr, work, lwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $ggev3(
            jobvl: *const c_char,
            jobvr: *const c_char,
            n: *const i32,
            a: *mut $rty,
            lda: *const i32,
            b: *mut $rty,
            ldb: *const i32,
            alphar: *mut $rty,
            alphai: *mut $rty,
            beta: *mut $rty,
            vl: *mut $rty,
            ldvl: *const i32,
            vr: *mut $rty,
            ldvr: *const i32,
            work: *mut $rty,
            lwork: *const i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                ggev_real_impl(
                    $n_ggev3, jobvl, jobvr, n, a, lda, b, ldb, alphar, alphai, beta, vl, ldvl, vr,
                    ldvr, work, lwork, info,
                )
            };
        }
    };
}

export_eig_real!(
    ssyev_, ssygv_, ssygvd_, sgesvd_, sgees_, sgges_, sgeev_, sggev_, sggev3_, b"SSYEV ",
    b"SSYGV ", b"SSYGVD", b"SGESVD", b"SGEES ", b"SGGES ", b"SGEEV ", b"SGGEV ", b"SGGEV3", f32
);
export_eig_real!(
    dsyev_, dsygv_, dsygvd_, dgesvd_, dgees_, dgges_, dgeev_, dggev_, dggev3_, b"DSYEV ",
    b"DSYGV ", b"DSYGVD", b"DGESVD", b"DGEES ", b"DGGES ", b"DGEEV ", b"DGGEV ", b"DGGEV3", f64
);

macro_rules! export_eig_complex {
    ($heev:ident, $hegv:ident, $hegvd:ident, $gesvd:ident, $gees:ident, $gges:ident, $geev:ident, $ggev:ident, $ggev3:ident,
     $n_heev:literal, $n_hegv:literal, $n_hegvd:literal, $n_svd:literal, $n_gees:literal, $n_gges:literal, $n_geev:literal, $n_ggev:literal, $n_ggev3:literal, $rty:ty) => {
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
            unsafe { syev_heev_impl($n_heev, true, jobz, uplo, n, a, lda, w, work, lwork, info) };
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
                sygv_hegv_impl(
                    $n_hegv, true, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info,
                )
            };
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
                hegvd_complex_impl(
                    $n_hegvd, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, rwork, lrwork,
                    iwork, liwork, info,
                )
            };
        }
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
                gesvd_impl(
                    $n_svd, true, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gees(
            jobvs: *const c_char,
            sort: *const c_char,
            select: ComplexSelect1<$rty>,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            sdim: *mut i32,
            w: *mut Complex<$rty>,
            vs: *mut Complex<$rty>,
            ldvs: *const i32,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            bwork: *mut i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                gees_complex_impl(
                    $n_gees, jobvs, sort, select, n, a, lda, sdim, w, vs, ldvs, work, lwork, bwork,
                    info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gges(
            jobvsl: *const c_char,
            jobvsr: *const c_char,
            sort: *const c_char,
            selctg: ComplexSelect2<$rty>,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            b: *mut Complex<$rty>,
            ldb: *const i32,
            sdim: *mut i32,
            alpha: *mut Complex<$rty>,
            beta: *mut Complex<$rty>,
            vsl: *mut Complex<$rty>,
            ldvsl: *const i32,
            vsr: *mut Complex<$rty>,
            ldvsr: *const i32,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            bwork: *mut i32,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
            _l3: usize,
        ) {
            unsafe {
                gges_complex_impl(
                    $n_gges, jobvsl, jobvsr, sort, selctg, n, a, lda, b, ldb, sdim, alpha, beta,
                    vsl, ldvsl, vsr, ldvsr, work, lwork, bwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $geev(
            jobvl: *const c_char,
            jobvr: *const c_char,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            w: *mut Complex<$rty>,
            vl: *mut Complex<$rty>,
            ldvl: *const i32,
            vr: *mut Complex<$rty>,
            ldvr: *const i32,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                geev_complex_impl(
                    $n_geev, jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, lwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $ggev(
            jobvl: *const c_char,
            jobvr: *const c_char,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            b: *mut Complex<$rty>,
            ldb: *const i32,
            alpha: *mut Complex<$rty>,
            beta: *mut Complex<$rty>,
            vl: *mut Complex<$rty>,
            ldvl: *const i32,
            vr: *mut Complex<$rty>,
            ldvr: *const i32,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                ggev_complex_impl(
                    $n_ggev, jobvl, jobvr, n, a, lda, b, ldb, alpha, beta, vl, ldvl, vr, ldvr,
                    work, lwork, info,
                )
            };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $ggev3(
            jobvl: *const c_char,
            jobvr: *const c_char,
            n: *const i32,
            a: *mut Complex<$rty>,
            lda: *const i32,
            b: *mut Complex<$rty>,
            ldb: *const i32,
            alpha: *mut Complex<$rty>,
            beta: *mut Complex<$rty>,
            vl: *mut Complex<$rty>,
            ldvl: *const i32,
            vr: *mut Complex<$rty>,
            ldvr: *const i32,
            work: *mut Complex<$rty>,
            lwork: *const i32,
            _rwork: *mut $rty,
            info: *mut i32,
            _l1: usize,
            _l2: usize,
        ) {
            unsafe {
                ggev_complex_impl(
                    $n_ggev3, jobvl, jobvr, n, a, lda, b, ldb, alpha, beta, vl, ldvl, vr, ldvr,
                    work, lwork, info,
                )
            };
        }
    };
}

export_eig_complex!(
    cheev_, chegv_, chegvd_, cgesvd_, cgees_, cgges_, cgeev_, cggev_, cggev3_, b"CHEEV ",
    b"CHEGV ", b"CHEGVD", b"CGESVD", b"CGEES ", b"CGGES ", b"CGEEV ", b"CGGEV ", b"CGGEV3", f32
);
export_eig_complex!(
    zheev_, zhegv_, zhegvd_, zgesvd_, zgees_, zgges_, zgeev_, zggev_, zggev3_, b"ZHEEV ",
    b"ZHEGV ", b"ZHEGVD", b"ZGESVD", b"ZGEES ", b"ZGGES ", b"ZGEEV ", b"ZGGEV ", b"ZGGEV3", f64
);
