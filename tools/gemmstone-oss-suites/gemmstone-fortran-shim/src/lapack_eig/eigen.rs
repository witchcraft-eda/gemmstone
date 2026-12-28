use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{Eigen, GeneralizedEigen, QzOptions};
use gemmstone::{Complex, KernelReal, KernelScalar, MemBuffer, MemStack};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

struct GeevRealArgs<R> {
    name: &'static [u8],
    jobvl: *const c_char,
    jobvr: *const c_char,
    n: *const i32,
    a: *mut R,
    lda: *const i32,
    wr: *mut R,
    wi: *mut R,
    vl: *mut R,
    ldvl: *const i32,
    vr: *mut R,
    ldvr: *const i32,
    work: *mut R,
    lwork: *const i32,
    info: *mut i32,
}

struct GeevComplexArgs<R> {
    name: &'static [u8],
    jobvl: *const c_char,
    jobvr: *const c_char,
    n: *const i32,
    a: *mut Complex<R>,
    lda: *const i32,
    w: *mut Complex<R>,
    vl: *mut Complex<R>,
    ldvl: *const i32,
    vr: *mut Complex<R>,
    ldvr: *const i32,
    work: *mut Complex<R>,
    lwork: *const i32,
    info: *mut i32,
}

struct GgevRealArgs<R> {
    name: &'static [u8],
    jobvl: *const c_char,
    jobvr: *const c_char,
    n: *const i32,
    a: *mut R,
    lda: *const i32,
    b: *mut R,
    ldb: *const i32,
    alphar: *mut R,
    alphai: *mut R,
    beta: *mut R,
    vl: *mut R,
    ldvl: *const i32,
    vr: *mut R,
    ldvr: *const i32,
    work: *mut R,
    lwork: *const i32,
    info: *mut i32,
}

struct GgevComplexArgs<R> {
    name: &'static [u8],
    jobvl: *const c_char,
    jobvr: *const c_char,
    n: *const i32,
    a: *mut Complex<R>,
    lda: *const i32,
    b: *mut Complex<R>,
    ldb: *const i32,
    alpha: *mut Complex<R>,
    beta: *mut Complex<R>,
    vl: *mut Complex<R>,
    ldvl: *const i32,
    vr: *mut Complex<R>,
    ldvr: *const i32,
    work: *mut Complex<R>,
    lwork: *const i32,
    info: *mut i32,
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

unsafe fn geev_real_impl<R: KernelReal>(args: GeevRealArgs<R>) {
    let jvl = upper_ascii(args.jobvl);
    let jvr = upper_ascii(args.jobvr);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldvl = unsafe { *args.ldvl };
    let ldvr = unsafe { *args.ldvr };
    let lwork = unsafe { *args.lwork };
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
            *args.work = R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE);
        }

        if lwork < min_lwork && !lquery {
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

    COUNTERS.geev_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const R, nu, nu, lda as usize) };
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
            let wr = unsafe { std::slice::from_raw_parts_mut(args.wr, nu) };
            let wi = unsafe { std::slice::from_raw_parts_mut(args.wi, nu) };
            for i in 0..nu {
                wr[i] = eigs[i].re;
                wi[i] = eigs[i].im;
            }

            if want_vr {
                let vr = unsafe { col_major_view_mut(args.vr, nu, nu, ldvr as usize) };
                pack_real_eigenvectors(eig.eigenvectors(), wi, vr, true);
            }

            if want_vl && let Some(left) = eig.left_eigenvectors() {
                let vl = unsafe { col_major_view_mut(args.vl, nu, nu, ldvl as usize) };
                pack_real_eigenvectors(left, wi, vl, true);
            }

            unsafe { *args.info = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Float Eigen failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

unsafe fn geev_complex_impl<R: KernelReal>(args: GeevComplexArgs<R>)
where
    Complex<R>: KernelScalar<Real = R>,
{
    let jvl = upper_ascii(args.jobvl);
    let jvr = upper_ascii(args.jobvr);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldvl = unsafe { *args.ldvl };
    let ldvr = unsafe { *args.ldvr };
    let lwork = unsafe { *args.lwork };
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
            *args.work = Complex::new(
                R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
                R::ZERO,
            );
        }

        if lwork < min_lwork && !lquery {
            info = -12;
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

    COUNTERS.geev_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const Complex<R>, nu, nu, lda as usize) };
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
            let w = unsafe { std::slice::from_raw_parts_mut(args.w, nu) };
            w.copy_from_slice(eig.eigenvalues());

            let mut col_buf = vec![Complex::new(R::ZERO, R::ZERO); nu];

            if want_vr {
                let mut vr = unsafe { col_major_view_mut(args.vr, nu, nu, ldvr as usize) };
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
                let mut vl = unsafe { col_major_view_mut(args.vl, nu, nu, ldvl as usize) };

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

            unsafe { *args.info = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Complex Eigen failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

// ---------- xGGEV (Real & Complex GeneralizedEigen) ----------

unsafe fn ggev_real_impl<R: KernelReal>(args: GgevRealArgs<R>) {
    let jvl = upper_ascii(args.jobvl);
    let jvr = upper_ascii(args.jobvr);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let ldvl = unsafe { *args.ldvl };
    let ldvr = unsafe { *args.ldvr };
    let lwork = unsafe { *args.lwork };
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
            *args.work = R::from_usize((min_lwork as usize) * 2).unwrap_or(R::ONE);
        }

        if lwork < min_lwork && !lquery {
            info = -16;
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

    COUNTERS.ggev_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const R, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(args.b as *const R, nu, nu, ldb as usize) };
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
            let ar = unsafe { std::slice::from_raw_parts_mut(args.alphar, nu) };
            let ai = unsafe { std::slice::from_raw_parts_mut(args.alphai, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(args.beta, nu) };
            for i in 0..nu {
                ar[i] = eigs[i].0.re;
                ai[i] = eigs[i].0.im;
                bt[i] = eigs[i].1;
            }

            if want_vr {
                let vr = unsafe { col_major_view_mut(args.vr, nu, nu, ldvr as usize) };
                pack_real_eigenvectors(geig.eigenvectors(), ai, vr, false);
            }

            if want_vl && let Some(left) = geig.left_eigenvectors() {
                let vl = unsafe { col_major_view_mut(args.vl, nu, nu, ldvl as usize) };
                pack_real_eigenvectors(left, ai, vl, false);
            }

            unsafe { *args.info = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Float GeneralizedEigen failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

unsafe fn ggev_complex_impl<R: KernelReal>(args: GgevComplexArgs<R>)
where
    Complex<R>: KernelScalar<Real = R>,
{
    let jvl = upper_ascii(args.jobvl);
    let jvr = upper_ascii(args.jobvr);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let ldvl = unsafe { *args.ldvl };
    let ldvr = unsafe { *args.ldvr };
    let lwork = unsafe { *args.lwork };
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
            *args.work = Complex::new(
                R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
                R::ZERO,
            );
        }

        if lwork < min_lwork && !lquery {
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

    COUNTERS.ggev_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const Complex<R>, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(args.b as *const Complex<R>, nu, nu, ldb as usize) };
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
            let al = unsafe { std::slice::from_raw_parts_mut(args.alpha, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(args.beta, nu) };
            for i in 0..nu {
                al[i] = eigs[i].0;
                bt[i] = Complex::new(eigs[i].1, R::ZERO);
            }

            let mut col_buf = vec![Complex::new(R::ZERO, R::ZERO); nu];

            if want_vr {
                let mut vr = unsafe { col_major_view_mut(args.vr, nu, nu, ldvr as usize) };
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
                let mut vl = unsafe { col_major_view_mut(args.vl, nu, nu, ldvl as usize) };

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

            unsafe { *args.info = 0 };
        }
        Err(e) => {
            eprintln!("[BUG] Complex GeneralizedEigen failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_eigen_real {
    ($geev:ident, $ggev:ident, $ggev3:ident,
     $n_geev:literal, $n_ggev:literal, $n_ggev3:literal, $rty:ty) => {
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
                geev_real_impl(GeevRealArgs {
                    name: $n_geev,
                    jobvl,
                    jobvr,
                    n,
                    a,
                    lda,
                    wr,
                    wi,
                    vl,
                    ldvl,
                    vr,
                    ldvr,
                    work,
                    lwork,
                    info,
                });
            }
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
                ggev_real_impl(GgevRealArgs {
                    name: $n_ggev,
                    jobvl,
                    jobvr,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    alphar,
                    alphai,
                    beta,
                    vl,
                    ldvl,
                    vr,
                    ldvr,
                    work,
                    lwork,
                    info,
                });
            }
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
                ggev_real_impl(GgevRealArgs {
                    name: $n_ggev3,
                    jobvl,
                    jobvr,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    alphar,
                    alphai,
                    beta,
                    vl,
                    ldvl,
                    vr,
                    ldvr,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_eigen_real!(
    sgeev_, sggev_, sggev3_, b"SGEEV ", b"SGGEV ", b"SGGEV3", f32
);
export_eigen_real!(
    dgeev_, dggev_, dggev3_, b"DGEEV ", b"DGGEV ", b"DGGEV3", f64
);

macro_rules! export_eigen_complex {
    ($geev:ident, $ggev:ident, $ggev3:ident,
     $n_geev:literal, $n_ggev:literal, $n_ggev3:literal, $rty:ty) => {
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
                geev_complex_impl(GeevComplexArgs {
                    name: $n_geev,
                    jobvl,
                    jobvr,
                    n,
                    a,
                    lda,
                    w,
                    vl,
                    ldvl,
                    vr,
                    ldvr,
                    work,
                    lwork,
                    info,
                });
            }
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
                ggev_complex_impl(GgevComplexArgs {
                    name: $n_ggev,
                    jobvl,
                    jobvr,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    alpha,
                    beta,
                    vl,
                    ldvl,
                    vr,
                    ldvr,
                    work,
                    lwork,
                    info,
                });
            }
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
                ggev_complex_impl(GgevComplexArgs {
                    name: $n_ggev3,
                    jobvl,
                    jobvr,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    alpha,
                    beta,
                    vl,
                    ldvl,
                    vr,
                    ldvr,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_eigen_complex!(
    cgeev_, cggev_, cggev3_, b"CGEEV ", b"CGGEV ", b"CGGEV3", f32
);
export_eigen_complex!(
    zgeev_, zggev_, zggev3_, b"ZGEEV ", b"ZGGEV ", b"ZGGEV3", f64
);
