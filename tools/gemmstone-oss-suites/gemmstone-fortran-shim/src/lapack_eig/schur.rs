use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{Qz, Schur};
use gemmstone::{Complex, KernelReal, KernelScalar, MemBuffer, MemStack};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

type RealSelect2<R> = unsafe extern "C" fn(*const R, *const R) -> i32;
type ComplexSelect1<R> = unsafe extern "C" fn(*const Complex<R>) -> i32;
type RealSelect3<R> = unsafe extern "C" fn(*const R, *const R, *const R) -> i32;
type ComplexSelect2<R> = unsafe extern "C" fn(*const Complex<R>, *const Complex<R>) -> i32;

struct GeesRealArgs<R> {
    name: &'static [u8],
    jobvs: *const c_char,
    sort: *const c_char,
    select: RealSelect2<R>,
    n: *const i32,
    a: *mut R,
    lda: *const i32,
    sdim: *mut i32,
    wr: *mut R,
    wi: *mut R,
    vs: *mut R,
    ldvs: *const i32,
    work: *mut R,
    lwork: *const i32,
    info: *mut i32,
}

struct GeesComplexArgs<R> {
    name: &'static [u8],
    jobvs: *const c_char,
    sort: *const c_char,
    select: ComplexSelect1<R>,
    n: *const i32,
    a: *mut Complex<R>,
    lda: *const i32,
    sdim: *mut i32,
    w: *mut Complex<R>,
    vs: *mut Complex<R>,
    ldvs: *const i32,
    work: *mut Complex<R>,
    lwork: *const i32,
    info: *mut i32,
}

struct GgesRealArgs<R> {
    name: &'static [u8],
    jobvsl: *const c_char,
    jobvsr: *const c_char,
    sort: *const c_char,
    selctg: RealSelect3<R>,
    n: *const i32,
    a: *mut R,
    lda: *const i32,
    b: *mut R,
    ldb: *const i32,
    sdim: *mut i32,
    alphar: *mut R,
    alphai: *mut R,
    beta: *mut R,
    vsl: *mut R,
    ldvsl: *const i32,
    vsr: *mut R,
    ldvsr: *const i32,
    work: *mut R,
    lwork: *const i32,
    info: *mut i32,
}

struct GgesComplexArgs<R> {
    name: &'static [u8],
    jobvsl: *const c_char,
    jobvsr: *const c_char,
    sort: *const c_char,
    selctg: ComplexSelect2<R>,
    n: *const i32,
    a: *mut Complex<R>,
    lda: *const i32,
    b: *mut Complex<R>,
    ldb: *const i32,
    sdim: *mut i32,
    alpha: *mut Complex<R>,
    beta: *mut Complex<R>,
    vsl: *mut Complex<R>,
    ldvsl: *const i32,
    vsr: *mut Complex<R>,
    ldvsr: *const i32,
    work: *mut Complex<R>,
    lwork: *const i32,
    info: *mut i32,
}

// ---------- xGEES (Real & Complex Schur with native Schur::reorder) ----------

unsafe fn gees_real_impl<R: KernelReal>(args: GeesRealArgs<R>) {
    let select = args.select;
    let jvs = upper_ascii(args.jobvs);
    let srt = upper_ascii(args.sort);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldvs = unsafe { *args.ldvs };
    let lwork = unsafe { *args.lwork };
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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work = R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE);
        *args.info = 0;
        *args.sdim = 0;
    }

    if lquery || n == 0 {
        return;
    }

    COUNTERS.gees_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const R, nu, nu, lda as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Schur::<R>::compute_scratch_req(nu, exec));
        Schur::compute(a, exec, MemStack::new(&mut buf))
    });

    match res {
        Ok(schur) => {
            let (final_schur, reorder_failed) = if srt == b'S' {
                COUNTERS.gees_reorder_ours.fetch_add(1, Ordering::Relaxed);

                match schur.reorder(|eig| unsafe { select(&eig.re, &eig.im) } != 0) {
                    Ok((reordered, _m)) => (reordered, false),
                    Err(_) => (schur, true),
                }
            } else {
                (schur, false)
            };

            let mut a_mut = unsafe { col_major_view_mut(args.a, nu, nu, lda as usize) };
            let t = final_schur.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = t[(i, j)];
                }
            }

            if jvs == b'V' {
                let mut vs_mut = unsafe { col_major_view_mut(args.vs, nu, nu, ldvs as usize) };
                let q = final_schur.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vs_mut[(i, j)] = q[(i, j)];
                    }
                }
            }

            let eigs = final_schur.eigenvalues();
            let wr = unsafe { std::slice::from_raw_parts_mut(args.wr, nu) };
            let wi = unsafe { std::slice::from_raw_parts_mut(args.wi, nu) };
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
                    *args.sdim = sdim;
                    *args.info = final_info;
                }
            } else {
                unsafe {
                    *args.sdim = 0;
                    *args.info = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Float Schur failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

unsafe fn gees_complex_impl<R: KernelReal>(args: GeesComplexArgs<R>)
where
    Complex<R>: KernelScalar<Real = R>,
{
    let select = args.select;
    let jvs = upper_ascii(args.jobvs);
    let srt = upper_ascii(args.sort);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldvs = unsafe { *args.ldvs };
    let lwork = unsafe { *args.lwork };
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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work = Complex::new(
            R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
            R::ZERO,
        );
        *args.info = 0;
        *args.sdim = 0;
    }

    if lquery || n == 0 {
        return;
    }

    COUNTERS.gees_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const Complex<R>, nu, nu, lda as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Schur::<Complex<R>>::compute_scratch_req(nu, exec));
        Schur::compute(a, exec, MemStack::new(&mut buf))
    });

    match res {
        Ok(schur) => {
            let (final_schur, reorder_failed) = if srt == b'S' {
                COUNTERS.gees_reorder_ours.fetch_add(1, Ordering::Relaxed);

                match schur.reorder(|eig| unsafe { select(&eig) } != 0) {
                    Ok((reordered, _m)) => (reordered, false),
                    Err(_) => (schur, true),
                }
            } else {
                (schur, false)
            };

            let mut a_mut = unsafe { col_major_view_mut(args.a, nu, nu, lda as usize) };
            let t = final_schur.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = t[(i, j)];
                }
            }

            if jvs == b'V' {
                let mut vs_mut = unsafe { col_major_view_mut(args.vs, nu, nu, ldvs as usize) };
                let q = final_schur.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vs_mut[(i, j)] = q[(i, j)];
                    }
                }
            }

            let eigs = final_schur.eigenvalues();
            let w = unsafe { std::slice::from_raw_parts_mut(args.w, nu) };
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
                    *args.sdim = sdim;
                    *args.info = final_info;
                }
            } else {
                unsafe {
                    *args.sdim = 0;
                    *args.info = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Complex Schur failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

// ---------- xGGES (Real & Complex QZ with native GeneralizedSchur::reorder) ----------

unsafe fn gges_real_impl<R: KernelReal>(args: GgesRealArgs<R>) {
    let selctg = args.selctg;
    let jvsl = upper_ascii(args.jobvsl);
    let jvsr = upper_ascii(args.jobvsr);
    let srt = upper_ascii(args.sort);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let ldvsl = unsafe { *args.ldvsl };
    let ldvsr = unsafe { *args.ldvsr };
    let lwork = unsafe { *args.lwork };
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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work = R::from_usize((min_lwork as usize) * 2).unwrap_or(R::ONE);
        *args.info = 0;
        *args.sdim = 0;
    }

    if lquery || n == 0 {
        return;
    }

    COUNTERS.gges_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const R, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(args.b as *const R, nu, nu, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Qz::<R>::compute_scratch_req(nu, exec));
        Qz::compute(a, b, exec, MemStack::new(&mut buf))
    });

    match res {
        Ok(qz) => {
            let (final_qz, reorder_failed) = if srt == b'S' {
                COUNTERS.gges_reorder_ours.fetch_add(1, Ordering::Relaxed);

                match qz.reorder(|alpha, beta| unsafe { selctg(&alpha.re, &alpha.im, &beta) } != 0)
                {
                    Ok((reordered, _m)) => (reordered, false),
                    Err(_) => (qz, true),
                }
            } else {
                (qz, false)
            };

            let mut a_mut = unsafe { col_major_view_mut(args.a, nu, nu, lda as usize) };
            let mut b_mut = unsafe { col_major_view_mut(args.b, nu, nu, ldb as usize) };
            let s = final_qz.s();
            let t = final_qz.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = s[(i, j)];
                    b_mut[(i, j)] = t[(i, j)];
                }
            }

            if jvsl == b'V' {
                let mut vsl = unsafe { col_major_view_mut(args.vsl, nu, nu, ldvsl as usize) };
                let q = final_qz.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vsl[(i, j)] = q[(i, j)];
                    }
                }
            }

            if jvsr == b'V' {
                let mut vsr = unsafe { col_major_view_mut(args.vsr, nu, nu, ldvsr as usize) };
                let z = final_qz.z();
                for j in 0..nu {
                    for i in 0..nu {
                        vsr[(i, j)] = z[(i, j)];
                    }
                }
            }

            let eigs = final_qz.eigenvalues();
            let ar = unsafe { std::slice::from_raw_parts_mut(args.alphar, nu) };
            let ai = unsafe { std::slice::from_raw_parts_mut(args.alphai, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(args.beta, nu) };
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
                    *args.sdim = sdim;
                    *args.info = final_info;
                }
            } else {
                unsafe {
                    *args.sdim = 0;
                    *args.info = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Float Qz failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

unsafe fn gges_complex_impl<R: KernelReal>(args: GgesComplexArgs<R>)
where
    Complex<R>: KernelScalar<Real = R>,
{
    let selctg = args.selctg;
    let jvsl = upper_ascii(args.jobvsl);
    let jvsr = upper_ascii(args.jobvsr);
    let srt = upper_ascii(args.sort);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let ldvsl = unsafe { *args.ldvsl };
    let ldvsr = unsafe { *args.ldvsr };
    let lwork = unsafe { *args.lwork };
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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.work = Complex::new(
            R::from_usize((min_lwork as usize) * 4).unwrap_or(R::ONE),
            R::ZERO,
        );
        *args.info = 0;
        *args.sdim = 0;
    }

    if lquery || n == 0 {
        return;
    }

    COUNTERS.gges_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a as *const Complex<R>, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(args.b as *const Complex<R>, nu, nu, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Qz::<Complex<R>>::compute_scratch_req(nu, exec));
        Qz::compute(a, b, exec, MemStack::new(&mut buf))
    });

    match res {
        Ok(qz) => {
            let (final_qz, reorder_failed) = if srt == b'S' {
                COUNTERS.gges_reorder_ours.fetch_add(1, Ordering::Relaxed);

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

            let mut a_mut = unsafe { col_major_view_mut(args.a, nu, nu, lda as usize) };
            let mut b_mut = unsafe { col_major_view_mut(args.b, nu, nu, ldb as usize) };
            let s = final_qz.s();
            let t = final_qz.t();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = s[(i, j)];
                    b_mut[(i, j)] = t[(i, j)];
                }
            }

            if jvsl == b'V' {
                let mut vsl = unsafe { col_major_view_mut(args.vsl, nu, nu, ldvsl as usize) };
                let q = final_qz.q();
                for j in 0..nu {
                    for i in 0..nu {
                        vsl[(i, j)] = q[(i, j)];
                    }
                }
            }

            if jvsr == b'V' {
                let mut vsr = unsafe { col_major_view_mut(args.vsr, nu, nu, ldvsr as usize) };
                let z = final_qz.z();
                for j in 0..nu {
                    for i in 0..nu {
                        vsr[(i, j)] = z[(i, j)];
                    }
                }
            }

            let eigs = final_qz.eigenvalues();
            let al = unsafe { std::slice::from_raw_parts_mut(args.alpha, nu) };
            let bt = unsafe { std::slice::from_raw_parts_mut(args.beta, nu) };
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
                    *args.sdim = sdim;
                    *args.info = final_info;
                }
            } else {
                unsafe {
                    *args.sdim = 0;
                    *args.info = 0;
                }
            }
        }
        Err(e) => {
            eprintln!("[BUG] Complex Qz failed (n={nu}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_schur_real {
    ($gees:ident, $gges:ident, $n_gees:literal, $n_gges:literal, $rty:ty) => {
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
            let _ = bwork;

            unsafe {
                gees_real_impl(GeesRealArgs {
                    name: $n_gees,
                    jobvs,
                    sort,
                    select,
                    n,
                    a,
                    lda,
                    sdim,
                    wr,
                    wi,
                    vs,
                    ldvs,
                    work,
                    lwork,
                    info,
                });
            }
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
            let _ = bwork;

            unsafe {
                gges_real_impl(GgesRealArgs {
                    name: $n_gges,
                    jobvsl,
                    jobvsr,
                    sort,
                    selctg,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    sdim,
                    alphar,
                    alphai,
                    beta,
                    vsl,
                    ldvsl,
                    vsr,
                    ldvsr,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_schur_real!(sgees_, sgges_, b"SGEES ", b"SGGES ", f32);
export_schur_real!(dgees_, dgges_, b"DGEES ", b"DGGES ", f64);

macro_rules! export_schur_complex {
    ($gees:ident, $gges:ident, $n_gees:literal, $n_gges:literal, $rty:ty) => {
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
            let _ = bwork;

            unsafe {
                gees_complex_impl(GeesComplexArgs {
                    name: $n_gees,
                    jobvs,
                    sort,
                    select,
                    n,
                    a,
                    lda,
                    sdim,
                    w,
                    vs,
                    ldvs,
                    work,
                    lwork,
                    info,
                });
            }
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
            let _ = bwork;

            unsafe {
                gges_complex_impl(GgesComplexArgs {
                    name: $n_gges,
                    jobvsl,
                    jobvsr,
                    sort,
                    selctg,
                    n,
                    a,
                    lda,
                    b,
                    ldb,
                    sdim,
                    alpha,
                    beta,
                    vsl,
                    ldvsl,
                    vsr,
                    ldvsr,
                    work,
                    lwork,
                    info,
                });
            }
        }
    };
}

export_schur_complex!(cgees_, cgges_, b"CGEES ", b"CGGES ", f32);
export_schur_complex!(zgees_, zgges_, b"ZGEES ", b"ZGGES ", f64);
