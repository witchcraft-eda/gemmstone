use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{HermitianEigen, Qz, Schur, Side, Svd, SvdJob};
use gemmstone::{
    Arithmetic, Complex, Float, KernelReal, KernelScalar, Magnitude, MemBuffer, MemStack, One,
};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

type RealSelect2<R> = unsafe extern "C" fn(*const R, *const R) -> i32;
type ComplexSelect1<R> = unsafe extern "C" fn(*const Complex<R>) -> i32;
type RealSelect3<R> = unsafe extern "C" fn(*const R, *const R, *const R) -> i32;
type ComplexSelect2<R> = unsafe extern "C" fn(*const Complex<R>, *const Complex<R>) -> i32;

unsafe extern "C" {
    fn strsen_(
        job: *const c_char,
        compq: *const c_char,
        select: *const i32,
        n: *const i32,
        t: *mut f32,
        ldt: *const i32,
        q: *mut f32,
        ldq: *const i32,
        wr: *mut f32,
        wi: *mut f32,
        m: *mut i32,
        s: *mut f32,
        sep: *mut f32,
        work: *mut f32,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
        lj: usize,
        lc: usize,
    );
    fn dtrsen_(
        job: *const c_char,
        compq: *const c_char,
        select: *const i32,
        n: *const i32,
        t: *mut f64,
        ldt: *const i32,
        q: *mut f64,
        ldq: *const i32,
        wr: *mut f64,
        wi: *mut f64,
        m: *mut i32,
        s: *mut f64,
        sep: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
        lj: usize,
        lc: usize,
    );
    fn ctrsen_(
        job: *const c_char,
        compq: *const c_char,
        select: *const i32,
        n: *const i32,
        t: *mut Complex<f32>,
        ldt: *const i32,
        q: *mut Complex<f32>,
        ldq: *const i32,
        w: *mut Complex<f32>,
        m: *mut i32,
        s: *mut f32,
        sep: *mut f32,
        work: *mut Complex<f32>,
        lwork: *const i32,
        info: *mut i32,
        lj: usize,
        lc: usize,
    );
    fn ztrsen_(
        job: *const c_char,
        compq: *const c_char,
        select: *const i32,
        n: *const i32,
        t: *mut Complex<f64>,
        ldt: *const i32,
        q: *mut Complex<f64>,
        ldq: *const i32,
        w: *mut Complex<f64>,
        m: *mut i32,
        s: *mut f64,
        sep: *mut f64,
        work: *mut Complex<f64>,
        lwork: *const i32,
        info: *mut i32,
        lj: usize,
        lc: usize,
    );

    fn stgsen_(
        ijob: *const i32,
        wantq: *const i32,
        wantz: *const i32,
        select: *const i32,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        b: *mut f32,
        ldb: *const i32,
        alphar: *mut f32,
        alphai: *mut f32,
        beta: *mut f32,
        q: *mut f32,
        ldq: *const i32,
        z: *mut f32,
        ldz: *const i32,
        m: *mut i32,
        pl: *mut f32,
        pr: *mut f32,
        dif: *mut f32,
        work: *mut f32,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
    fn dtgsen_(
        ijob: *const i32,
        wantq: *const i32,
        wantz: *const i32,
        select: *const i32,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        b: *mut f64,
        ldb: *const i32,
        alphar: *mut f64,
        alphai: *mut f64,
        beta: *mut f64,
        q: *mut f64,
        ldq: *const i32,
        z: *mut f64,
        ldz: *const i32,
        m: *mut i32,
        pl: *mut f64,
        pr: *mut f64,
        dif: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
    fn ctgsen_(
        ijob: *const i32,
        wantq: *const i32,
        wantz: *const i32,
        select: *const i32,
        n: *const i32,
        a: *mut Complex<f32>,
        lda: *const i32,
        b: *mut Complex<f32>,
        ldb: *const i32,
        alpha: *mut Complex<f32>,
        beta: *mut Complex<f32>,
        q: *mut Complex<f32>,
        ldq: *const i32,
        z: *mut Complex<f32>,
        ldz: *const i32,
        m: *mut i32,
        pl: *mut f32,
        pr: *mut f32,
        dif: *mut f32,
        work: *mut Complex<f32>,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
    fn ztgsen_(
        ijob: *const i32,
        wantq: *const i32,
        wantz: *const i32,
        select: *const i32,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        b: *mut Complex<f64>,
        ldb: *const i32,
        alpha: *mut Complex<f64>,
        beta: *mut Complex<f64>,
        q: *mut Complex<f64>,
        ldq: *const i32,
        z: *mut Complex<f64>,
        ldz: *const i32,
        m: *mut i32,
        pl: *mut f64,
        pr: *mut f64,
        dif: *mut f64,
        work: *mut Complex<f64>,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
}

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

/// Exact power-of-two scale near `norm` when `norm` is extreme, else `1.0`.
#[inline]
fn pow2_scale_for_reorder<R: KernelReal>(norm: R) -> R {
    let x = norm.to_f64();
    if !x.is_finite() || x <= 0.0 {
        return R::ONE;
    }
    let lo = if std::mem::size_of::<R>() <= 4 {
        1e-10
    } else {
        1e-100
    };
    let hi = if std::mem::size_of::<R>() <= 4 {
        1e10
    } else {
        1e100
    };
    if x >= lo && x <= hi {
        return R::ONE;
    }
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let max_exp = if std::mem::size_of::<R>() <= 4 {
        120
    } else {
        990
    };
    let clamped = exp.clamp(-max_exp, max_exp);
    R::from_f64(f64::from_bits(((clamped + 1023) as u64) << 52))
}

// ---------- xGEES (Float & Complex) ----------
trait RealTrsen: KernelReal {
    #[allow(clippy::too_many_arguments)]
    unsafe fn call_trsen(
        compq: c_char,
        select: *const i32,
        n: i32,
        t: *mut Self,
        ldt: i32,
        q: *mut Self,
        ldq: i32,
        wr: *mut Self,
        wi: *mut Self,
        m: *mut i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    unsafe fn call_tgsen(
        wantq: i32,
        wantz: i32,
        select: *const i32,
        n: i32,
        a: *mut Self,
        lda: i32,
        b: *mut Self,
        ldb: i32,
        ar: *mut Self,
        ai: *mut Self,
        beta: *mut Self,
        q: *mut Self,
        ldq: i32,
        z: *mut Self,
        ldz: i32,
        m: *mut i32,
    ) -> i32;
}

impl RealTrsen for f32 {
    unsafe fn call_trsen(
        compq: c_char,
        select: *const i32,
        n: i32,
        t: *mut f32,
        ldt: i32,
        q: *mut f32,
        ldq: i32,
        wr: *mut f32,
        wi: *mut f32,
        m: *mut i32,
    ) -> i32 {
        let job = b'N' as c_char;
        let mut s = 0.0f32;
        let mut sep = 0.0f32;
        let lwork = (n.max(1)) as i32;
        let mut work = vec![0.0f32; lwork as usize];
        let mut iwork = [0i32; 1];
        let liwork = 1i32;
        let mut info = 0;
        unsafe {
            strsen_(
                &job,
                &compq,
                select,
                &n,
                t,
                &ldt,
                q,
                &ldq,
                wr,
                wi,
                m,
                &mut s,
                &mut sep,
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &liwork,
                &mut info,
                1,
                1,
            )
        };
        info
    }
    unsafe fn call_tgsen(
        wantq: i32,
        wantz: i32,
        select: *const i32,
        n: i32,
        a: *mut f32,
        lda: i32,
        b: *mut f32,
        ldb: i32,
        ar: *mut f32,
        ai: *mut f32,
        beta: *mut f32,
        q: *mut f32,
        ldq: i32,
        z: *mut f32,
        ldz: i32,
        m: *mut i32,
    ) -> i32 {
        let ijob = 0i32;
        let mut pl = 0.0f32;
        let mut pr = 0.0f32;
        let mut dif = [0.0f32; 2];
        let lwork = (4 * n + 16).max(1);
        let mut work = vec![0.0f32; lwork as usize];
        let liwork = (n + 6).max(1);
        let mut iwork = vec![0i32; liwork as usize];
        let mut info = 0;
        unsafe {
            stgsen_(
                &ijob,
                &wantq,
                &wantz,
                select,
                &n,
                a,
                &lda,
                b,
                &ldb,
                ar,
                ai,
                beta,
                q,
                &ldq,
                z,
                &ldz,
                m,
                &mut pl,
                &mut pr,
                dif.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &liwork,
                &mut info,
            )
        };
        info
    }
}

impl RealTrsen for f64 {
    unsafe fn call_trsen(
        compq: c_char,
        select: *const i32,
        n: i32,
        t: *mut f64,
        ldt: i32,
        q: *mut f64,
        ldq: i32,
        wr: *mut f64,
        wi: *mut f64,
        m: *mut i32,
    ) -> i32 {
        let job = b'N' as c_char;
        let mut s = 0.0f64;
        let mut sep = 0.0f64;
        let lwork = (n.max(1)) as i32;
        let mut work = vec![0.0f64; lwork as usize];
        let mut iwork = [0i32; 1];
        let liwork = 1i32;
        let mut info = 0;
        unsafe {
            dtrsen_(
                &job,
                &compq,
                select,
                &n,
                t,
                &ldt,
                q,
                &ldq,
                wr,
                wi,
                m,
                &mut s,
                &mut sep,
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &liwork,
                &mut info,
                1,
                1,
            )
        };
        info
    }
    unsafe fn call_tgsen(
        wantq: i32,
        wantz: i32,
        select: *const i32,
        n: i32,
        a: *mut f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
        ar: *mut f64,
        ai: *mut f64,
        beta: *mut f64,
        q: *mut f64,
        ldq: i32,
        z: *mut f64,
        ldz: i32,
        m: *mut i32,
    ) -> i32 {
        let ijob = 0i32;
        let mut pl = 0.0f64;
        let mut pr = 0.0f64;
        let mut dif = [0.0f64; 2];
        let lwork = (4 * n + 16).max(1);
        let mut work = vec![0.0f64; lwork as usize];
        let liwork = (n + 6).max(1);
        let mut iwork = vec![0i32; liwork as usize];
        let mut info = 0;
        unsafe {
            dtgsen_(
                &ijob,
                &wantq,
                &wantz,
                select,
                &n,
                a,
                &lda,
                b,
                &ldb,
                ar,
                ai,
                beta,
                q,
                &ldq,
                z,
                &ldz,
                m,
                &mut pl,
                &mut pr,
                dif.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &liwork,
                &mut info,
            )
        };
        info
    }
}

trait ComplexTrsen: KernelReal {
    #[allow(clippy::too_many_arguments)]
    unsafe fn call_trsen(
        compq: c_char,
        select: *const i32,
        n: i32,
        t: *mut Complex<Self>,
        ldt: i32,
        q: *mut Complex<Self>,
        ldq: i32,
        w: *mut Complex<Self>,
        m: *mut i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    unsafe fn call_tgsen(
        wantq: i32,
        wantz: i32,
        select: *const i32,
        n: i32,
        a: *mut Complex<Self>,
        lda: i32,
        b: *mut Complex<Self>,
        ldb: i32,
        alpha: *mut Complex<Self>,
        beta: *mut Complex<Self>,
        q: *mut Complex<Self>,
        ldq: i32,
        z: *mut Complex<Self>,
        ldz: i32,
        m: *mut i32,
    ) -> i32;
}

impl ComplexTrsen for f32 {
    unsafe fn call_trsen(
        compq: c_char,
        select: *const i32,
        n: i32,
        t: *mut Complex<f32>,
        ldt: i32,
        q: *mut Complex<f32>,
        ldq: i32,
        w: *mut Complex<f32>,
        m: *mut i32,
    ) -> i32 {
        let job = b'N' as c_char;
        let mut s = 0.0f32;
        let mut sep = 0.0f32;
        let lwork = n.max(1);
        let mut work = vec![Complex::ZERO; lwork as usize];
        let mut info = 0;
        unsafe {
            ctrsen_(
                &job,
                &compq,
                select,
                &n,
                t,
                &ldt,
                q,
                &ldq,
                w,
                m,
                &mut s,
                &mut sep,
                work.as_mut_ptr(),
                &lwork,
                &mut info,
                1,
                1,
            )
        };
        info
    }
    unsafe fn call_tgsen(
        wantq: i32,
        wantz: i32,
        select: *const i32,
        n: i32,
        a: *mut Complex<f32>,
        lda: i32,
        b: *mut Complex<f32>,
        ldb: i32,
        alpha: *mut Complex<f32>,
        beta: *mut Complex<f32>,
        q: *mut Complex<f32>,
        ldq: i32,
        z: *mut Complex<f32>,
        ldz: i32,
        m: *mut i32,
    ) -> i32 {
        let ijob = 0i32;
        let mut pl = 0.0f32;
        let mut pr = 0.0f32;
        let mut dif = [0.0f32; 2];
        let lwork = (2 * n + 16).max(1);
        let mut work = vec![Complex::ZERO; lwork as usize];
        let liwork = (n + 6).max(1);
        let mut iwork = vec![0i32; liwork as usize];
        let mut info = 0;
        unsafe {
            ctgsen_(
                &ijob,
                &wantq,
                &wantz,
                select,
                &n,
                a,
                &lda,
                b,
                &ldb,
                alpha,
                beta,
                q,
                &ldq,
                z,
                &ldz,
                m,
                &mut pl,
                &mut pr,
                dif.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &liwork,
                &mut info,
            )
        };
        info
    }
}

impl ComplexTrsen for f64 {
    unsafe fn call_trsen(
        compq: c_char,
        select: *const i32,
        n: i32,
        t: *mut Complex<f64>,
        ldt: i32,
        q: *mut Complex<f64>,
        ldq: i32,
        w: *mut Complex<f64>,
        m: *mut i32,
    ) -> i32 {
        let job = b'N' as c_char;
        let mut s = 0.0f64;
        let mut sep = 0.0f64;
        let lwork = n.max(1);
        let mut work = vec![Complex::ZERO; lwork as usize];
        let mut info = 0;
        unsafe {
            ztrsen_(
                &job,
                &compq,
                select,
                &n,
                t,
                &ldt,
                q,
                &ldq,
                w,
                m,
                &mut s,
                &mut sep,
                work.as_mut_ptr(),
                &lwork,
                &mut info,
                1,
                1,
            )
        };
        info
    }
    unsafe fn call_tgsen(
        wantq: i32,
        wantz: i32,
        select: *const i32,
        n: i32,
        a: *mut Complex<f64>,
        lda: i32,
        b: *mut Complex<f64>,
        ldb: i32,
        alpha: *mut Complex<f64>,
        beta: *mut Complex<f64>,
        q: *mut Complex<f64>,
        ldq: i32,
        z: *mut Complex<f64>,
        ldz: i32,
        m: *mut i32,
    ) -> i32 {
        let ijob = 0i32;
        let mut pl = 0.0f64;
        let mut pr = 0.0f64;
        let mut dif = [0.0f64; 2];
        let lwork = (2 * n + 16).max(1);
        let mut work = vec![Complex::ZERO; lwork as usize];
        let liwork = (n + 6).max(1);
        let mut iwork = vec![0i32; liwork as usize];
        let mut info = 0;
        unsafe {
            ztgsen_(
                &ijob,
                &wantq,
                &wantz,
                select,
                &n,
                a,
                &lda,
                b,
                &ldb,
                alpha,
                beta,
                q,
                &ldq,
                z,
                &ldz,
                m,
                &mut pl,
                &mut pr,
                dif.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                &liwork,
                &mut info,
            )
        };
        info
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gees_real_impl<R: RealTrsen>(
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
            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let t = schur.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvs == b'V' {
                let mut vs_mut = unsafe { col_major_view_mut(vs_ptr, nu, nu, ldvs as usize) };
                let q = schur.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vs_mut[(i, j)] = q[(i, j)];
                    }
                }
            }
            let eigs = schur.complex_eigenvalues();
            let wr = unsafe { std::slice::from_raw_parts_mut(wr_ptr, nu) };
            let wi = unsafe { std::slice::from_raw_parts_mut(wi_ptr, nu) };
            for i in 0..nu {
                wr[i] = eigs[i].re;
                wi[i] = eigs[i].im;
            }
            if srt == b'S' {
                let bwork = unsafe { std::slice::from_raw_parts_mut(bwork_ptr, nu) };
                for i in 0..nu {
                    bwork[i] = unsafe { select(&wr[i], &wi[i]) };
                }
                // Match LAPACK xGEES: normalize `T` to O(1) before calling Reference xTRSEN
                // so xTREXC/xLASY2 do not underflow/overflow on extreme-scaled Schur forms.
                let mut t_max = R::ZERO;
                for j in 0..nu {
                    for i in 0..nu {
                        let v = a_mut[(i, j)].abs();
                        if v > t_max {
                            t_max = v;
                        }
                    }
                }
                let t_scale = pow2_scale_for_reorder(t_max);
                if t_scale != R::ONE {
                    let inv = KernelScalar::div_fast(R::ONE, t_scale);
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] *= inv;
                        }
                    }
                }
                let mut m_out = 0i32;
                let compq = if jvs == b'V' { b'V' } else { b'N' } as c_char;
                let rinfo = unsafe {
                    R::call_trsen(
                        compq, bwork_ptr, n, a_ptr, lda, vs_ptr, ldvs, wr_ptr, wi_ptr, &mut m_out,
                    )
                };
                if t_scale != R::ONE {
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] *= t_scale;
                        }
                    }
                    for i in 0..nu {
                        wr[i] *= t_scale;
                        wi[i] *= t_scale;
                    }
                }
                let mut final_info = if rinfo != 0 { n + 1 } else { 0 };
                let mut sdim = m_out;
                if final_info == 0 {
                    // Match LAPACK xGEES: verify reordering and recompute SDIM after xTRSEN.
                    let mut lastsl = true;
                    let mut lst2sl = true;
                    let mut ip = 0i32;
                    sdim = 0;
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
unsafe fn gees_complex_impl<R: ComplexTrsen>(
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
            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let t = schur.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvs == b'V' {
                let mut vs_mut = unsafe { col_major_view_mut(vs_ptr, nu, nu, ldvs as usize) };
                let q = schur.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vs_mut[(i, j)] = q[(i, j)];
                    }
                }
            }
            let eigs = schur.complex_eigenvalues();
            let w = unsafe { std::slice::from_raw_parts_mut(w_ptr, nu) };
            w.copy_from_slice(&eigs);
            if srt == b'S' {
                let bwork = unsafe { std::slice::from_raw_parts_mut(bwork_ptr, nu) };
                for i in 0..nu {
                    bwork[i] = unsafe { select(&w[i]) };
                }
                let mut t_max = R::ZERO;
                for j in 0..nu {
                    for i in 0..nu {
                        let v = a_mut[(i, j)].abs();
                        if v > t_max {
                            t_max = v;
                        }
                    }
                }
                let t_scale = pow2_scale_for_reorder(t_max);
                if t_scale != R::ONE {
                    let inv = KernelScalar::div_fast(R::ONE, t_scale);
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] = a_mut[(i, j)].scale(inv);
                        }
                    }
                }
                let mut m_out = 0i32;
                let compq = if jvs == b'V' { b'V' } else { b'N' } as c_char;
                let rinfo = unsafe {
                    R::call_trsen(
                        compq, bwork_ptr, n, a_ptr, lda, vs_ptr, ldvs, w_ptr, &mut m_out,
                    )
                };
                if t_scale != R::ONE {
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] = a_mut[(i, j)].scale(t_scale);
                        }
                    }
                    for wi in w.iter_mut() {
                        *wi = wi.scale(t_scale);
                    }
                }
                let mut final_info = if rinfo != 0 { n + 1 } else { 0 };
                let mut sdim = m_out;
                if final_info == 0 {
                    let mut lastsl = true;
                    sdim = 0;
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

// ---------- xGGES (Float & Complex QZ) ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gges_real_impl<R: RealTrsen>(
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
    let min_lwork = if n == 0 { 1 } else { (8 * n + 16).max(1) };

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
            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let mut b_mut = unsafe { col_major_view_mut(b_ptr, nu, nu, ldb as usize) };
            let s = qz.s();
            let t = qz.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = s[(i, j)];
                    b_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvsl == b'V' {
                let mut vsl = unsafe { col_major_view_mut(vsl_ptr, nu, nu, ldvsl as usize) };
                let q = qz.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vsl[(i, j)] = q[(i, j)];
                    }
                }
            }
            if jvsr == b'V' {
                let mut vsr = unsafe { col_major_view_mut(vsr_ptr, nu, nu, ldvsr as usize) };
                let z = qz.z();
                for j in 0..nu {
                    for i in 0..nu {
                        vsr[(i, j)] = z[(i, j)];
                    }
                }
            }
            let eigs = qz.eigenvalues();
            let ar = unsafe { std::slice::from_raw_parts_mut(alphar_ptr, nu) };
            let ai = unsafe { std::slice::from_raw_parts_mut(alphai_ptr, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(beta_ptr, nu) };
            for i in 0..nu {
                ar[i] = eigs[i].0.re;
                ai[i] = eigs[i].0.im;
                bt[i] = eigs[i].1;
            }
            if srt == b'S' {
                let bwork = unsafe { std::slice::from_raw_parts_mut(bwork_ptr, nu) };
                for i in 0..nu {
                    bwork[i] = unsafe { selctg(&ar[i], &ai[i], &bt[i]) };
                }
                // Match LAPACK xGGES: normalize `(S, T)` to O(1) before calling Reference xTGSEN
                // so xTGEX2 does not underflow/overflow on extreme-scaled pencils.
                let mut s_max = R::ZERO;
                let mut t_max = R::ZERO;
                for j in 0..nu {
                    for i in 0..nu {
                        let vs = a_mut[(i, j)].abs();
                        if vs > s_max {
                            s_max = vs;
                        }
                        let vt = b_mut[(i, j)].abs();
                        if vt > t_max {
                            t_max = vt;
                        }
                    }
                }
                let s_scale = pow2_scale_for_reorder(s_max);
                let t_scale = pow2_scale_for_reorder(t_max);
                if s_scale != R::ONE {
                    let inv = KernelScalar::div_fast(R::ONE, s_scale);
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] *= inv;
                        }
                    }
                }
                if t_scale != R::ONE {
                    let inv = KernelScalar::div_fast(R::ONE, t_scale);
                    for j in 0..nu {
                        for i in 0..nu {
                            b_mut[(i, j)] *= inv;
                        }
                    }
                }
                let wantq = if jvsl == b'V' { 1 } else { 0 };
                let wantz = if jvsr == b'V' { 1 } else { 0 };
                let mut m_out = 0i32;
                let rinfo = unsafe {
                    R::call_tgsen(
                        wantq, wantz, bwork_ptr, n, a_ptr, lda, b_ptr, ldb, alphar_ptr, alphai_ptr,
                        beta_ptr, vsl_ptr, ldvsl, vsr_ptr, ldvsr, &mut m_out,
                    )
                };
                if s_scale != R::ONE {
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] *= s_scale;
                        }
                    }
                    for i in 0..nu {
                        ar[i] *= s_scale;
                        ai[i] *= s_scale;
                    }
                }
                if t_scale != R::ONE {
                    for j in 0..nu {
                        for i in 0..nu {
                            b_mut[(i, j)] *= t_scale;
                        }
                    }
                    for i in 0..nu {
                        bt[i] *= t_scale;
                    }
                }
                if std::env::var("GEMMSTONE_DEBUG_QZ").as_deref() == Ok("1") && nu == 2 {
                    eprintln!(
                        "[DEBUG_QZ n=2] bwork={:?} m_out={m_out} rinfo={rinfo} ar={:?} ai={:?} bt={:?} S=[[{:?},{:?}],[{:?},{:?}]] T=[[{:?},{:?}],[{:?},{:?}]]",
                        bwork,
                        ar,
                        ai,
                        bt,
                        a_mut[(0, 0)],
                        a_mut[(0, 1)],
                        a_mut[(1, 0)],
                        a_mut[(1, 1)],
                        b_mut[(0, 0)],
                        b_mut[(0, 1)],
                        b_mut[(1, 0)],
                        b_mut[(1, 1)]
                    );
                }
                let mut final_info = if rinfo != 0 { n + 3 } else { 0 };
                // Match LAPACK xGGES: recompute SDIM and detect post-reorder mismatches.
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
unsafe fn gges_complex_impl<R: ComplexTrsen>(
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
            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, lda as usize) };
            let mut b_mut = unsafe { col_major_view_mut(b_ptr, nu, nu, ldb as usize) };
            let s = qz.s();
            let t = qz.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = s[(i, j)];
                    b_mut[(i, j)] = t[(i, j)];
                }
            }
            if jvsl == b'V' {
                let mut vsl = unsafe { col_major_view_mut(vsl_ptr, nu, nu, ldvsl as usize) };
                let q = qz.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vsl[(i, j)] = q[(i, j)];
                    }
                }
            }
            if jvsr == b'V' {
                let mut vsr = unsafe { col_major_view_mut(vsr_ptr, nu, nu, ldvsr as usize) };
                let z = qz.z();
                for j in 0..nu {
                    for i in 0..nu {
                        vsr[(i, j)] = z[(i, j)];
                    }
                }
            }
            let eigs = qz.eigenvalues();
            let al = unsafe { std::slice::from_raw_parts_mut(alpha_ptr, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(beta_ptr, nu) };
            for i in 0..nu {
                al[i] = eigs[i].0;
                bt[i] = Complex::new(eigs[i].1, R::ZERO);
            }
            if srt == b'S' {
                let bwork = unsafe { std::slice::from_raw_parts_mut(bwork_ptr, nu) };
                for i in 0..nu {
                    bwork[i] = unsafe { selctg(&al[i], &bt[i]) };
                }
                let mut s_max = R::ZERO;
                let mut t_max = R::ZERO;
                for j in 0..nu {
                    for i in 0..nu {
                        let vs = a_mut[(i, j)].abs();
                        if vs > s_max {
                            s_max = vs;
                        }
                        let vt = b_mut[(i, j)].abs();
                        if vt > t_max {
                            t_max = vt;
                        }
                    }
                }
                let s_scale = pow2_scale_for_reorder(s_max);
                let t_scale = pow2_scale_for_reorder(t_max);
                if s_scale != R::ONE {
                    let inv = KernelScalar::div_fast(R::ONE, s_scale);
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] = a_mut[(i, j)].scale(inv);
                        }
                    }
                }
                if t_scale != R::ONE {
                    let inv = KernelScalar::div_fast(R::ONE, t_scale);
                    for j in 0..nu {
                        for i in 0..nu {
                            b_mut[(i, j)] = b_mut[(i, j)].scale(inv);
                        }
                    }
                }
                let wantq = if jvsl == b'V' { 1 } else { 0 };
                let wantz = if jvsr == b'V' { 1 } else { 0 };
                let mut m_out = 0i32;
                let rinfo = unsafe {
                    R::call_tgsen(
                        wantq, wantz, bwork_ptr, n, a_ptr, lda, b_ptr, ldb, alpha_ptr, beta_ptr,
                        vsl_ptr, ldvsl, vsr_ptr, ldvsr, &mut m_out,
                    )
                };
                if s_scale != R::ONE {
                    for j in 0..nu {
                        for i in 0..nu {
                            a_mut[(i, j)] = a_mut[(i, j)].scale(s_scale);
                        }
                    }
                    for ai in al.iter_mut() {
                        *ai = ai.scale(s_scale);
                    }
                }
                if t_scale != R::ONE {
                    for j in 0..nu {
                        for i in 0..nu {
                            b_mut[(i, j)] = b_mut[(i, j)].scale(t_scale);
                        }
                    }
                    for bi in bt.iter_mut() {
                        *bi = bi.scale(t_scale);
                    }
                }
                let mut final_info = if rinfo != 0 { n + 3 } else { 0 };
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

// --- Exported Fortran ABI symbols ---

macro_rules! export_eig_real {
    ($syev:ident, $gesvd:ident, $gees:ident, $gges:ident, $n_syev:literal, $n_svd:literal, $n_gees:literal, $n_gges:literal, $rty:ty) => {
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
    };
}

export_eig_real!(
    ssyev_, sgesvd_, sgees_, sgges_, b"SSYEV ", b"SGESVD", b"SGEES ", b"SGGES ", f32
);
export_eig_real!(
    dsyev_, dgesvd_, dgees_, dgges_, b"DSYEV ", b"DGESVD", b"DGEES ", b"DGGES ", f64
);

macro_rules! export_eig_complex {
    ($heev:ident, $gesvd:ident, $gees:ident, $gges:ident, $n_heev:literal, $n_svd:literal, $n_gees:literal, $n_gges:literal, $rty:ty) => {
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
    };
}

export_eig_complex!(
    cheev_, cgesvd_, cgees_, cgges_, b"CHEEV ", b"CGESVD", b"CGEES ", b"CGGES ", f32
);
export_eig_complex!(
    zheev_, zgesvd_, zgees_, zgges_, b"ZHEEV ", b"ZGESVD", b"ZGEES ", b"ZGGES ", f64
);
