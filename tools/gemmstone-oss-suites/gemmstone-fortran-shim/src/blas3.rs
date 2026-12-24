use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{ConjTrans, Diag, OpSide, Side, trsm, trsm_scratch_req};
use gemmstone::kernels::{
    Accum, Conj, HerkTrans, SyrkTrans, gemm_conj_with_options, gemm_scratch_req, herk_scratch_req,
    herk_with_options, syrk_scratch_req, syrk_with_options,
};
use gemmstone::{Complex, KernelReal, KernelScalar, MemBuffer, MemStack};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, gemm_opts, upper_ascii,
    with_executor,
};

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_impl<T: KernelScalar>(
    name: &[u8],
    transa: *const c_char,
    transb: *const c_char,
    m_ptr: *const i32,
    n_ptr: *const i32,
    k_ptr: *const i32,
    alpha_ptr: *const T,
    a_ptr: *const T,
    lda_ptr: *const i32,
    b_ptr: *const T,
    ldb_ptr: *const i32,
    beta_ptr: *const T,
    c_ptr: *mut T,
    ldc_ptr: *const i32,
) {
    let ta = upper_ascii(transa);
    let tb = upper_ascii(transb);
    let m = unsafe { *m_ptr };
    let n = unsafe { *n_ptr };
    let k = unsafe { *k_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let ldc = unsafe { *ldc_ptr };

    let nota = ta == b'N';
    let notb = tb == b'N';
    let nrowa = if nota { m } else { k };
    let nrowb = if notb { k } else { n };

    let mut info = 0;
    if !matches!(ta, b'N' | b'T' | b'C') {
        info = 1;
    } else if !matches!(tb, b'N' | b'T' | b'C') {
        info = 2;
    } else if m < 0 {
        info = 3;
    } else if n < 0 {
        info = 4;
    } else if k < 0 {
        info = 5;
    } else if lda < nrowa.max(1) {
        info = 8;
    } else if ldb < nrowb.max(1) {
        info = 10;
    } else if ldc < m.max(1) {
        info = 13;
    }
    if info != 0 {
        call_xerbla(name, info);
        return;
    }

    let m = m as usize;
    let n = n as usize;
    let k = k as usize;
    let lda = lda as usize;
    let ldb = ldb as usize;
    let ldc = ldc as usize;
    let alpha = unsafe { *alpha_ptr };
    let beta = unsafe { *beta_ptr };

    if m == 0 || n == 0 || ((alpha == T::ZERO || k == 0) && beta == T::ONE) {
        return;
    }

    let mut c = unsafe { col_major_view_mut(c_ptr, m, n, ldc) };

    if alpha == T::ZERO || k == 0 {
        if beta == T::ZERO {
            c.fill(T::ZERO);
        } else {
            for j in 0..n {
                for i in 0..m {
                    c[(i, j)] = KernelScalar::mul_fast(beta, c[(i, j)]);
                }
            }
        }
        return;
    }

    let ncola = if nota { k } else { m };
    let ncolb = if notb { n } else { k };
    let a_raw = unsafe { col_major_view(a_ptr, nrowa as usize, ncola, lda) };
    let b_raw = unsafe { col_major_view(b_ptr, nrowb as usize, ncolb, ldb) };
    let a = if nota { a_raw } else { a_raw.transpose() };
    let b = if notb { b_raw } else { b_raw.transpose() };
    let conj_a = if ta == b'C' { Conj::Yes } else { Conj::No };
    let conj_b = if tb == b'C' { Conj::Yes } else { Conj::No };

    let accum = if beta == T::ZERO {
        Accum::Replace
    } else if beta == T::ONE {
        Accum::Add
    } else {
        for j in 0..n {
            for i in 0..m {
                c[(i, j)] = KernelScalar::mul_fast(beta, c[(i, j)]);
            }
        }
        Accum::Add
    };

    with_executor(|exec| {
        let mut buf = MemBuffer::new(gemm_scratch_req::<T>(m, k, n, exec));
        gemm_conj_with_options(
            a,
            conj_a,
            b,
            conj_b,
            c,
            accum,
            alpha,
            exec,
            gemm_opts(),
            MemStack::new(&mut buf),
        )
        .expect("gemm shape validated");
    });
}

#[allow(clippy::too_many_arguments)]
unsafe fn syrk_impl<T: KernelScalar>(
    name: &[u8],
    allow_conj_trans: bool,
    uplo: *const c_char,
    trans: *const c_char,
    n_ptr: *const i32,
    k_ptr: *const i32,
    alpha_ptr: *const T,
    a_ptr: *const T,
    lda_ptr: *const i32,
    beta_ptr: *const T,
    c_ptr: *mut T,
    ldc_ptr: *const i32,
) {
    let up = upper_ascii(uplo);
    let tr = upper_ascii(trans);
    let n = unsafe { *n_ptr };
    let k = unsafe { *k_ptr };
    let lda = unsafe { *lda_ptr };
    let ldc = unsafe { *ldc_ptr };

    let valid_tr = if allow_conj_trans {
        matches!(tr, b'N' | b'T' | b'C')
    } else {
        matches!(tr, b'N' | b'T')
    };
    let nota = tr == b'N';
    let nrowa = if nota { n } else { k };

    let mut info = 0;
    if !matches!(up, b'U' | b'L') {
        info = 1;
    } else if !valid_tr {
        info = 2;
    } else if n < 0 {
        info = 3;
    } else if k < 0 {
        info = 4;
    } else if lda < nrowa.max(1) {
        info = 7;
    } else if ldc < n.max(1) {
        info = 10;
    }
    if info != 0 {
        call_xerbla(name, info);
        return;
    }

    let n = n as usize;
    let k = k as usize;
    let lda = lda as usize;
    let ldc = ldc as usize;
    let alpha = unsafe { *alpha_ptr };
    let beta = unsafe { *beta_ptr };

    if n == 0 || ((alpha == T::ZERO || k == 0) && beta == T::ONE) {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let mut c = unsafe { col_major_view_mut(c_ptr, n, n, ldc) };

    if alpha == T::ZERO || k == 0 {
        match side {
            Side::Upper => {
                for j in 0..n {
                    for i in 0..=j {
                        c[(i, j)] = if beta == T::ZERO {
                            T::ZERO
                        } else {
                            KernelScalar::mul_fast(beta, c[(i, j)])
                        };
                    }
                }
            }
            Side::Lower => {
                for j in 0..n {
                    for i in j..n {
                        c[(i, j)] = if beta == T::ZERO {
                            T::ZERO
                        } else {
                            KernelScalar::mul_fast(beta, c[(i, j)])
                        };
                    }
                }
            }
        }
        return;
    }

    let accum = if beta == T::ZERO {
        Accum::Replace
    } else if beta == T::ONE {
        Accum::Add
    } else {
        match side {
            Side::Upper => {
                for j in 0..n {
                    for i in 0..=j {
                        c[(i, j)] = KernelScalar::mul_fast(beta, c[(i, j)]);
                    }
                }
            }
            Side::Lower => {
                for j in 0..n {
                    for i in j..n {
                        c[(i, j)] = KernelScalar::mul_fast(beta, c[(i, j)]);
                    }
                }
            }
        }
        Accum::Add
    };

    let ncola = if nota { k } else { n };
    let a = unsafe { col_major_view(a_ptr, nrowa as usize, ncola, lda) };
    let syrk_trans = if nota {
        SyrkTrans::NoTrans
    } else {
        SyrkTrans::Trans
    };

    with_executor(|exec| {
        let mut buf = MemBuffer::new(syrk_scratch_req::<T>(n, k, exec));
        syrk_with_options(
            side,
            syrk_trans,
            a,
            c,
            accum,
            alpha,
            exec,
            gemm_opts(),
            MemStack::new(&mut buf),
        )
        .expect("syrk shape validated");
    });
}

#[allow(clippy::too_many_arguments)]
unsafe fn herk_impl<R: KernelReal>(
    name: &[u8],
    uplo: *const c_char,
    trans: *const c_char,
    n_ptr: *const i32,
    k_ptr: *const i32,
    alpha_ptr: *const R,
    a_ptr: *const Complex<R>,
    lda_ptr: *const i32,
    beta_ptr: *const R,
    c_ptr: *mut Complex<R>,
    ldc_ptr: *const i32,
) where
    Complex<R>: KernelScalar<Real = R>,
{
    let up = upper_ascii(uplo);
    let tr = upper_ascii(trans);
    let n = unsafe { *n_ptr };
    let k = unsafe { *k_ptr };
    let lda = unsafe { *lda_ptr };
    let ldc = unsafe { *ldc_ptr };

    let nota = tr == b'N';
    let nrowa = if nota { n } else { k };

    let mut info = 0;
    if !matches!(up, b'U' | b'L') {
        info = 1;
    } else if !matches!(tr, b'N' | b'C') {
        info = 2;
    } else if n < 0 {
        info = 3;
    } else if k < 0 {
        info = 4;
    } else if lda < nrowa.max(1) {
        info = 7;
    } else if ldc < n.max(1) {
        info = 10;
    }
    if info != 0 {
        call_xerbla(name, info);
        return;
    }

    let n = n as usize;
    let k = k as usize;
    let lda = lda as usize;
    let ldc = ldc as usize;
    let alpha = unsafe { *alpha_ptr };
    let beta = unsafe { *beta_ptr };

    if n == 0 || ((alpha == R::ZERO || k == 0) && beta == R::ONE) {
        return;
    }

    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let mut c = unsafe { col_major_view_mut(c_ptr, n, n, ldc) };

    if alpha == R::ZERO || k == 0 {
        match side {
            Side::Upper => {
                for j in 0..n {
                    for i in 0..j {
                        c[(i, j)] = if beta == R::ZERO {
                            Complex::ZERO
                        } else {
                            let v = c[(i, j)];
                            Complex::new(beta * v.re, beta * v.im)
                        };
                    }
                    c[(j, j)] = if beta == R::ZERO {
                        Complex::ZERO
                    } else {
                        Complex::new(beta * c[(j, j)].re, R::ZERO)
                    };
                }
            }
            Side::Lower => {
                for j in 0..n {
                    c[(j, j)] = if beta == R::ZERO {
                        Complex::ZERO
                    } else {
                        Complex::new(beta * c[(j, j)].re, R::ZERO)
                    };
                    for i in (j + 1)..n {
                        c[(i, j)] = if beta == R::ZERO {
                            Complex::ZERO
                        } else {
                            let v = c[(i, j)];
                            Complex::new(beta * v.re, beta * v.im)
                        };
                    }
                }
            }
        }
        return;
    }

    let accum = if beta == R::ZERO {
        Accum::Replace
    } else if beta == R::ONE {
        Accum::Add
    } else {
        match side {
            Side::Upper => {
                for j in 0..n {
                    for i in 0..j {
                        let v = c[(i, j)];
                        c[(i, j)] = Complex::new(beta * v.re, beta * v.im);
                    }
                    c[(j, j)] = Complex::new(beta * c[(j, j)].re, R::ZERO);
                }
            }
            Side::Lower => {
                for j in 0..n {
                    c[(j, j)] = Complex::new(beta * c[(j, j)].re, R::ZERO);
                    for i in (j + 1)..n {
                        let v = c[(i, j)];
                        c[(i, j)] = Complex::new(beta * v.re, beta * v.im);
                    }
                }
            }
        }
        Accum::Add
    };

    let ncola = if nota { k } else { n };
    let a = unsafe { col_major_view(a_ptr, nrowa as usize, ncola, lda) };
    let herk_trans = if nota {
        HerkTrans::NoTrans
    } else {
        HerkTrans::ConjTrans
    };

    with_executor(|exec| {
        let mut buf = MemBuffer::new(herk_scratch_req::<Complex<R>>(n, k, exec));
        herk_with_options(
            side,
            herk_trans,
            a,
            c,
            accum,
            alpha,
            exec,
            gemm_opts(),
            MemStack::new(&mut buf),
        )
        .expect("herk shape validated");
    });
}

#[allow(clippy::too_many_arguments)]
unsafe fn trsm_impl<T: KernelScalar>(
    name: &[u8],
    side_ptr: *const c_char,
    uplo_ptr: *const c_char,
    transa_ptr: *const c_char,
    diag_ptr: *const c_char,
    m_ptr: *const i32,
    n_ptr: *const i32,
    alpha_ptr: *const T,
    a_ptr: *const T,
    lda_ptr: *const i32,
    b_ptr: *mut T,
    ldb_ptr: *const i32,
) {
    let sd = upper_ascii(side_ptr);
    let up = upper_ascii(uplo_ptr);
    let tr = upper_ascii(transa_ptr);
    let dg = upper_ascii(diag_ptr);
    let m = unsafe { *m_ptr };
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };

    let lside = sd == b'L';
    let nrowa = if lside { m } else { n };

    let mut info = 0;
    if !matches!(sd, b'L' | b'R') {
        info = 1;
    } else if !matches!(up, b'U' | b'L') {
        info = 2;
    } else if !matches!(tr, b'N' | b'T' | b'C') {
        info = 3;
    } else if !matches!(dg, b'U' | b'N') {
        info = 4;
    } else if m < 0 {
        info = 5;
    } else if n < 0 {
        info = 6;
    } else if lda < nrowa.max(1) {
        info = 9;
    } else if ldb < m.max(1) {
        info = 11;
    }
    if info != 0 {
        call_xerbla(name, info);
        return;
    }

    let m = m as usize;
    let n = n as usize;
    let lda = lda as usize;
    let ldb = ldb as usize;
    let alpha = unsafe { *alpha_ptr };

    if m == 0 || n == 0 {
        return;
    }

    let mut b = unsafe { col_major_view_mut(b_ptr, m, n, ldb) };
    if alpha == T::ZERO {
        b.fill(T::ZERO);
        return;
    }
    if alpha != T::ONE {
        for j in 0..n {
            for i in 0..m {
                b[(i, j)] = KernelScalar::mul_fast(alpha, b[(i, j)]);
            }
        }
    }

    let k = nrowa as usize;
    let a = unsafe { col_major_view(a_ptr, k, k, lda) };
    let op_side = if lside { OpSide::Left } else { OpSide::Right };
    let tri_side = if up == b'U' { Side::Upper } else { Side::Lower };
    let diag = if dg == b'U' {
        Diag::Unit
    } else {
        Diag::NonUnit
    };
    let trans = match tr {
        b'N' => ConjTrans::NoTrans,
        b'T' => ConjTrans::Trans,
        b'C' => ConjTrans::ConjTrans,
        _ => unreachable!(),
    };

    with_executor(|exec| {
        let mut buf = MemBuffer::new(trsm_scratch_req::<T>(op_side, m, n, exec));
        trsm(
            op_side,
            tri_side,
            diag,
            trans,
            a,
            b,
            exec,
            MemStack::new(&mut buf),
        )
        .expect("trsm failed on valid BLAS test input");
    });
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_gemm {
    ($fn_name:ident, $counter:ident, $lapack_name:literal, $ty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $fn_name(
            transa: *const c_char,
            transb: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            alpha: *const $ty,
            a: *const $ty,
            lda: *const i32,
            b: *const $ty,
            ldb: *const i32,
            beta: *const $ty,
            c: *mut $ty,
            ldc: *const i32,
            _len_a: usize,
            _len_b: usize,
        ) {
            COUNTERS.$counter.fetch_add(1, Ordering::Relaxed);
            unsafe {
                gemm_impl(
                    $lapack_name,
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    alpha,
                    a,
                    lda,
                    b,
                    ldb,
                    beta,
                    c,
                    ldc,
                );
            }
        }
    };
}

export_gemm!(sgemm_, sgemm, b"SGEMM ", f32);
export_gemm!(dgemm_, dgemm, b"DGEMM ", f64);
export_gemm!(cgemm_, cgemm, b"CGEMM ", Complex<f32>);
export_gemm!(zgemm_, zgemm, b"ZGEMM ", Complex<f64>);

macro_rules! export_syrk {
    ($fn_name:ident, $counter:ident, $lapack_name:literal, $allow_c:expr, $ty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $fn_name(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const $ty,
            a: *const $ty,
            lda: *const i32,
            beta: *const $ty,
            c: *mut $ty,
            ldc: *const i32,
            _len_u: usize,
            _len_t: usize,
        ) {
            COUNTERS.$counter.fetch_add(1, Ordering::Relaxed);
            unsafe {
                syrk_impl(
                    $lapack_name,
                    $allow_c,
                    uplo,
                    trans,
                    n,
                    k,
                    alpha,
                    a,
                    lda,
                    beta,
                    c,
                    ldc,
                );
            }
        }
    };
}

export_syrk!(ssyrk_, ssyrk, b"SSYRK ", true, f32);
export_syrk!(dsyrk_, dsyrk, b"DSYRK ", true, f64);
export_syrk!(csyrk_, csyrk, b"CSYRK ", false, Complex<f32>);
export_syrk!(zsyrk_, zsyrk, b"ZSYRK ", false, Complex<f64>);

macro_rules! export_herk {
    ($fn_name:ident, $counter:ident, $lapack_name:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $fn_name(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const $rty,
            a: *const Complex<$rty>,
            lda: *const i32,
            beta: *const $rty,
            c: *mut Complex<$rty>,
            ldc: *const i32,
            _len_u: usize,
            _len_t: usize,
        ) {
            COUNTERS.$counter.fetch_add(1, Ordering::Relaxed);
            unsafe {
                herk_impl($lapack_name, uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
            }
        }
    };
}

export_herk!(cherk_, cherk, b"CHERK ", f32);
export_herk!(zherk_, zherk, b"ZHERK ", f64);

macro_rules! export_trsm {
    ($fn_name:ident, $counter:ident, $lapack_name:literal, $ty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $fn_name(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const $ty,
            a: *const $ty,
            lda: *const i32,
            b: *mut $ty,
            ldb: *const i32,
            _l1: usize,
            _l2: usize,
            _l3: usize,
            _l4: usize,
        ) {
            COUNTERS.$counter.fetch_add(1, Ordering::Relaxed);
            unsafe {
                trsm_impl(
                    $lapack_name,
                    side,
                    uplo,
                    transa,
                    diag,
                    m,
                    n,
                    alpha,
                    a,
                    lda,
                    b,
                    ldb,
                );
            }
        }
    };
}

export_trsm!(strsm_, strsm, b"STRSM ", f32);
export_trsm!(dtrsm_, dtrsm, b"DTRSM ", f64);
export_trsm!(ctrsm_, ctrsm, b"CTRSM ", Complex<f32>);
export_trsm!(ztrsm_, ztrsm, b"ZTRSM ", Complex<f64>);
