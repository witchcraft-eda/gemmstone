use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{
    Cholesky, ColPivQr, ConjTrans, Lu, MixedLu, MixedLuOptions, MixedPrecisionScalar,
    MixedSolveMode, Qr, Side, SolveError, estimate_rcond_1_with, rcond_estimate_scratch_req,
    solve_with_cholesky_in_place, solve_with_factors_in_place,
};
use gemmstone::{
    Arithmetic, Complex, Float, KernelScalar, MemBuffer, MemStack, VectorView, VectorViewMut, Zero,
};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

unsafe extern "C" {
    fn sgetf2_(
        m: *const i32,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        ipiv: *mut i32,
        info: *mut i32,
    );
    fn dgetf2_(
        m: *const i32,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        ipiv: *mut i32,
        info: *mut i32,
    );
    fn cgetf2_(
        m: *const i32,
        n: *const i32,
        a: *mut Complex<f32>,
        lda: *const i32,
        ipiv: *mut i32,
        info: *mut i32,
    );
    fn zgetf2_(
        m: *const i32,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        ipiv: *mut i32,
        info: *mut i32,
    );

    fn sgeqr2_(
        m: *const i32,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        tau: *mut f32,
        work: *mut f32,
        info: *mut i32,
    );
    fn dgeqr2_(
        m: *const i32,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        tau: *mut f64,
        work: *mut f64,
        info: *mut i32,
    );
    fn cgeqr2_(
        m: *const i32,
        n: *const i32,
        a: *mut Complex<f32>,
        lda: *const i32,
        tau: *mut Complex<f32>,
        work: *mut Complex<f32>,
        info: *mut i32,
    );
    fn zgeqr2_(
        m: *const i32,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        tau: *mut Complex<f64>,
        work: *mut Complex<f64>,
        info: *mut i32,
    );
}

fn row_perm_to_ipiv(row_perm: &[usize], ipiv: &mut [i32]) {
    let n = row_perm.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut inv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let orig = row_perm[k];
        let p = inv[orig];
        ipiv[k] = (p + 1) as i32;
        if p != k {
            cur.swap(k, p);
            inv[cur[k]] = k;
            inv[cur[p]] = p;
        }
    }
}

fn ipiv_to_row_perm(ipiv: &[i32]) -> Vec<usize> {
    let n = ipiv.len();
    let mut perm: Vec<usize> = (0..n).collect();
    for (k, &piv) in ipiv.iter().enumerate() {
        let p = (piv - 1) as usize;
        if p < n {
            perm.swap(k, p);
        }
    }
    perm
}

trait RefGetf2: KernelScalar {
    unsafe fn ref_getf2(m: i32, n: i32, a: *mut Self, lda: i32, ipiv: *mut i32) -> i32;
    unsafe fn ref_geqr2(
        m: i32,
        n: i32,
        a: *mut Self,
        lda: i32,
        tau: *mut Self,
        work: *mut Self,
    ) -> i32;
}

impl RefGetf2 for f32 {
    unsafe fn ref_getf2(m: i32, n: i32, a: *mut Self, lda: i32, ipiv: *mut i32) -> i32 {
        let mut info = 0;
        unsafe { sgetf2_(&m, &n, a, &lda, ipiv, &mut info) };
        info
    }
    unsafe fn ref_geqr2(
        m: i32,
        n: i32,
        a: *mut Self,
        lda: i32,
        tau: *mut Self,
        work: *mut Self,
    ) -> i32 {
        let mut info = 0;
        unsafe { sgeqr2_(&m, &n, a, &lda, tau, work, &mut info) };
        info
    }
}
impl RefGetf2 for f64 {
    unsafe fn ref_getf2(m: i32, n: i32, a: *mut Self, lda: i32, ipiv: *mut i32) -> i32 {
        let mut info = 0;
        unsafe { dgetf2_(&m, &n, a, &lda, ipiv, &mut info) };
        info
    }
    unsafe fn ref_geqr2(
        m: i32,
        n: i32,
        a: *mut Self,
        lda: i32,
        tau: *mut Self,
        work: *mut Self,
    ) -> i32 {
        let mut info = 0;
        unsafe { dgeqr2_(&m, &n, a, &lda, tau, work, &mut info) };
        info
    }
}
impl RefGetf2 for Complex<f32> {
    unsafe fn ref_getf2(m: i32, n: i32, a: *mut Self, lda: i32, ipiv: *mut i32) -> i32 {
        let mut info = 0;
        unsafe { cgetf2_(&m, &n, a, &lda, ipiv, &mut info) };
        info
    }
    unsafe fn ref_geqr2(
        m: i32,
        n: i32,
        a: *mut Self,
        lda: i32,
        tau: *mut Self,
        work: *mut Self,
    ) -> i32 {
        let mut info = 0;
        unsafe { cgeqr2_(&m, &n, a, &lda, tau, work, &mut info) };
        info
    }
}
impl RefGetf2 for Complex<f64> {
    unsafe fn ref_getf2(m: i32, n: i32, a: *mut Self, lda: i32, ipiv: *mut i32) -> i32 {
        let mut info = 0;
        unsafe { zgetf2_(&m, &n, a, &lda, ipiv, &mut info) };
        info
    }
    unsafe fn ref_geqr2(
        m: i32,
        n: i32,
        a: *mut Self,
        lda: i32,
        tau: *mut Self,
        work: *mut Self,
    ) -> i32 {
        let mut info = 0;
        unsafe { zgeqr2_(&m, &n, a, &lda, tau, work, &mut info) };
        info
    }
}

// ---------- xGETRF ----------
unsafe fn getrf_impl<T: RefGetf2>(
    name: &[u8],
    m_ptr: *const i32,
    n_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    ipiv_ptr: *mut i32,
    info_ptr: *mut i32,
) {
    let m = unsafe { *m_ptr };
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let mut info = 0;
    if m < 0 {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < m.max(1) {
        info = -4;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    if m == 0 || n == 0 {
        unsafe { *info_ptr = 0 };
        return;
    }
    if m != n {
        COUNTERS.getrf_rect_fb.fetch_add(1, Ordering::Relaxed);
        let rinfo = unsafe { T::ref_getf2(m, n, a_ptr, lda, ipiv_ptr) };
        unsafe { *info_ptr = rinfo };
        return;
    }

    COUNTERS.getrf_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let ldau = lda as usize;
    let a_view = unsafe { col_major_view(a_ptr as *const T, nu, nu, ldau) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Lu::<T>::factor_scratch_req(nu, exec));
        Lu::factor_with_scratch(
            a_view,
            gemmstone::dense::LuOptions::default()
                .equilibrate(false)
                .pivot_tolerance(T::Real::ZERO),
            exec,
            MemStack::new(&mut buf),
        )
    });
    match res {
        Ok(lu) => {
            let mut a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, ldau) };
            let f = lu.factors();
            for j in 0..nu {
                for i in 0..nu {
                    a_mut[(i, j)] = f[(i, j)];
                }
            }
            let ipiv = unsafe { std::slice::from_raw_parts_mut(ipiv_ptr, nu) };
            row_perm_to_ipiv(lu.row_perm(), ipiv);
            unsafe { *info_ptr = 0 };
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            // Confirm genuinely singular vs false-positive singularity from our Lu!
            let rinfo = unsafe { T::ref_getf2(m, n, a_ptr, lda, ipiv_ptr) };
            if rinfo == 0 {
                eprintln!("[BUG] our Lu returned Singular on nonsingular {nu}x{nu} matrix!");
                unsafe { *info_ptr = 1 };
            } else {
                unsafe { *info_ptr = rinfo };
            }
        }
        Err(e) => {
            eprintln!("[BUG] our Lu returned unexpected error {e:?} on {nu}x{nu} matrix!");
            unsafe { *info_ptr = 1 };
        }
    }
}

// ---------- xGETRS ----------
#[allow(clippy::too_many_arguments)]
unsafe fn getrs_impl<T: KernelScalar>(
    name: &[u8],
    trans_ptr: *const c_char,
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *const T,
    lda_ptr: *const i32,
    ipiv_ptr: *const i32,
    b_ptr: *mut T,
    ldb_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let tr = upper_ascii(trans_ptr);
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let mut info = 0;
    if !matches!(tr, b'N' | b'T' | b'C') {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if nrhs < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldb < n.max(1) {
        info = -8;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if n == 0 || nrhs == 0 {
        return;
    }

    COUNTERS.getrs_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let nrhsu = nrhs as usize;
    let a = unsafe { col_major_view(a_ptr, nu, nu, lda as usize) };
    let b = unsafe { col_major_view_mut(b_ptr, nu, nrhsu, ldb as usize) };
    let ipiv = unsafe { std::slice::from_raw_parts(ipiv_ptr, nu) };
    let row_perm = ipiv_to_row_perm(ipiv);
    let ctrans = match tr {
        b'N' => ConjTrans::NoTrans,
        b'T' => ConjTrans::Trans,
        b'C' => ConjTrans::ConjTrans,
        _ => unreachable!(),
    };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Lu::<T>::solve_scratch_req_for(nu, nrhsu, exec));
        solve_with_factors_in_place(a, &row_perm, None, b, ctrans, exec, MemStack::new(&mut buf))
    });
    if let Err(e) = res {
        eprintln!("[WARN] our getrs returned {e:?} (n={nu}, nrhs={nrhsu})");
    }
}

// ---------- xGESV ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gesv_impl<T: RefGetf2>(
    name: &[u8],
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    ipiv_ptr: *mut i32,
    b_ptr: *mut T,
    ldb_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let mut info = 0;
    if n < 0 {
        info = -1;
    } else if nrhs < 0 {
        info = -2;
    } else if lda < n.max(1) {
        info = -4;
    } else if ldb < n.max(1) {
        info = -7;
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
    COUNTERS.gesv_ours.fetch_add(1, Ordering::Relaxed);
    let mut finfo = 0;
    unsafe { getrf_impl(name, n_ptr, n_ptr, a_ptr, lda_ptr, ipiv_ptr, &mut finfo) };
    unsafe { *info_ptr = finfo };
    if finfo == 0 && nrhs > 0 {
        let trans = b'N' as c_char;
        let mut sinfo = 0;
        unsafe {
            getrs_impl(
                name,
                &trans,
                n_ptr,
                nrhs_ptr,
                a_ptr as *const T,
                lda_ptr,
                ipiv_ptr,
                b_ptr,
                ldb_ptr,
                &mut sinfo,
            )
        };
    }
}

// ---------- xGECON ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gecon_impl<T: KernelScalar>(
    name: &[u8],
    norm_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *const T,
    lda_ptr: *const i32,
    anorm_ptr: *const T::Real,
    rcond_ptr: *mut T::Real,
    info_ptr: *mut i32,
) {
    let nm = upper_ascii(norm_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let anorm = unsafe { *anorm_ptr };
    let onenrm = nm == b'1' || nm == b'O';
    let infnrm = nm == b'I';
    let mut info = 0;
    if !onenrm && !infnrm {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < n.max(1) {
        info = -4;
    } else if anorm < T::Real::ZERO || anorm.is_nan() {
        info = -5;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if n == 0 {
        unsafe { *rcond_ptr = gemmstone::One::ONE };
        return;
    }
    if anorm == T::Real::ZERO {
        unsafe { *rcond_ptr = T::Real::ZERO };
        return;
    }
    if !anorm.is_finite() {
        unsafe { *rcond_ptr = T::Real::ZERO };
        return;
    }

    COUNTERS.gecon_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr, nu, nu, lda as usize) };
    let id_perm: Vec<usize> = (0..nu).collect();
    let res = with_executor(|exec| {
        let solve_req = Lu::<T>::solve_scratch_req_for(nu, 1, exec);
        let req = rcond_estimate_scratch_req::<T>(nu, solve_req);
        let mut buf = MemBuffer::new(req);
        estimate_rcond_1_with(nu, anorm, MemStack::new(&mut buf), |tr, v, st| {
            let eff_tr = if onenrm {
                tr
            } else {
                match tr {
                    ConjTrans::NoTrans => ConjTrans::ConjTrans,
                    ConjTrans::ConjTrans => ConjTrans::NoTrans,
                    ConjTrans::Trans => ConjTrans::NoTrans,
                }
            };
            solve_with_factors_in_place(a, &id_perm, None, v.into_matrix(), eff_tr, exec, st)
        })
    });
    unsafe {
        *rcond_ptr = match res {
            Ok(v) => v,
            Err(
                SolveError::Numeric(gemmstone::NumericError::Singular { .. })
                | SolveError::OutOfRange,
            ) => T::Real::ZERO,
            Err(e) => {
                eprintln!("[BUG] gecon unexpected error (n={nu}): {e:?}");
                T::Real::ZERO
            }
        };
    }
}

// ---------- DSGESV / ZCGESV (MixedLu) ----------
#[allow(clippy::too_many_arguments)]
unsafe fn mixed_gesv_impl<T: MixedPrecisionScalar + RefGetf2>(
    name: &[u8],
    is_complex: bool,
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    ipiv_ptr: *mut i32,
    b_ptr: *const T,
    ldb_ptr: *const i32,
    x_ptr: *mut T,
    ldx_ptr: *const i32,
    iter_ptr: *mut i32,
    info_ptr: *mut i32,
) {
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let ldx = unsafe { *ldx_ptr };
    let mut info = 0;
    if n < 0 {
        info = -1;
    } else if nrhs < 0 {
        info = -2;
    } else if lda < n.max(1) {
        info = -4;
    } else if ldb < n.max(1) {
        info = -7;
    } else if ldx < n.max(1) {
        info = -9;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *info_ptr = 0;
        *iter_ptr = 0;
    }
    if n == 0 || nrhs == 0 {
        return;
    }

    if is_complex {
        COUNTERS.zcgesv_ours.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.dsgesv_ours.fetch_add(1, Ordering::Relaxed);
    }

    let nu = n as usize;
    let nrhsu = nrhs as usize;
    let a = unsafe { col_major_view(a_ptr as *const T, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(b_ptr, nu, nrhsu, ldb as usize) };
    let mut x = unsafe { col_major_view_mut(x_ptr, nu, nrhsu, ldx as usize) };

    let opts = MixedLuOptions {
        force_mixed: true,
        backward_tol: if std::env::var("GEMMSTONE_LAPACK_TOL").as_deref() == Ok("1") {
            Some(0.5 * (nu as f64).sqrt() * f64::EPSILON)
        } else {
            None
        },
        ..MixedLuOptions::default()
    };

    let mut max_iter: i32 = 0;
    let mut used_fp64 = false;
    let mut rhs_col = vec![T::ZERO; nu];
    let mut sol_col = vec![T::ZERO; nu];

    let outcome: Result<(), SolveError> = with_executor(|exec| {
        let req = MixedLu::<T>::scratch_req_with_options(nu, opts, exec);
        let mut buf = MemBuffer::new(req);
        for j in 0..nrhsu {
            for i in 0..nu {
                rhs_col[i] = b[(i, j)];
                sol_col[i] = T::ZERO;
            }
            let report = MixedLu::solve_equilibrated_with_options(
                a,
                VectorView::from_slice(&rhs_col),
                VectorViewMut::from_slice(&mut sol_col),
                opts,
                exec,
                MemStack::new(&mut buf),
            )?;
            for i in 0..nu {
                x[(i, j)] = sol_col[i];
            }
            match report.mode {
                MixedSolveMode::Fp64Direct => used_fp64 = true,
                MixedSolveMode::Fp32IterativeRefinement | MixedSolveMode::Fp32FgmresIr => {
                    let it = (report.ir_iterations + report.fgmres_iterations) as i32;
                    max_iter = max_iter.max(it.max(1));
                }
            }
        }
        Ok(())
    });

    match outcome {
        Ok(()) => {
            unsafe {
                *info_ptr = 0;
                // Report positive ITER when FP32 IR/GMRES-IR succeeded (strict sqrt(N) check in ddrvab!),
                // and negative (-2) when FP64 fallback was used (standard THRESH check in ddrvab).
                *iter_ptr = if used_fp64 { -2 } else { max_iter };
            }
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            // Confirm exact singular column index IZERO expected by ddrvab/zdrvab.
            let mut tmp = vec![T::ZERO; nu * nu];
            for j in 0..nu {
                for i in 0..nu {
                    tmp[j * nu + i] = a[(i, j)];
                }
            }
            let rinfo = unsafe { T::ref_getf2(n, n, tmp.as_mut_ptr(), n, ipiv_ptr) };
            unsafe {
                *iter_ptr = -2;
                *info_ptr = if rinfo > 0 { rinfo } else { 1 };
            }
        }
        Err(e) => {
            eprintln!("[BUG] MixedLu failed on n={nu} nrhs={nrhsu}: {e:?}");
            unsafe {
                *iter_ptr = -2;
                *info_ptr = 1;
            }
        }
    }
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

    // Optionally zero diagonal imaginary parts (matching LAPACK CPOTRF/ZPOTRF contract
    // where Im(A[i,i]) is ignored, whereas gemmstone::Cholesky strictly rejects non-real diagonals).
    let zero_diag_imag = std::env::var("GEMMSTONE_ZERO_DIAG_IMAG").as_deref() == Ok("1");
    if zero_diag_imag {
        let mut av = unsafe { col_major_view_mut(a_ptr, nu, nu, ldau) };
        for i in 0..nu {
            av[(i, i)] = T::from_real(av[(i, i)].real());
        }
    }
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
        Cholesky::factor_in_place(a_mut, side, exec, MemStack::new(&mut buf))
    });
    match res {
        Ok(()) => unsafe { *info_ptr = 0 },
        Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. })) => {
            // Locate exact 1-based leading minor index using our own Cholesky::factor on submatrices.
            let mut fail_k = 1usize;
            with_executor(|exec| {
                let mut buf = MemBuffer::new(Cholesky::<T>::factor_scratch_req(nu, exec));
                for k in 1..=nu {
                    let sub = unsafe { col_major_view(orig.as_ptr(), k, k, nu) };
                    if Cholesky::factor(sub, side, exec, MemStack::new(&mut buf)).is_err() {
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

#[allow(clippy::too_many_arguments)]
unsafe fn potrs_impl<T: KernelScalar>(
    name: &[u8],
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *const T,
    lda_ptr: *const i32,
    b_ptr: *mut T,
    ldb_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if n == 0 || nrhs == 0 {
        return;
    }
    COUNTERS.potrs_ours.fetch_add(1, Ordering::Relaxed);
    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let nu = n as usize;
    let nrhsu = nrhs as usize;
    let a = unsafe { col_major_view(a_ptr, nu, nu, lda as usize) };
    let b = unsafe { col_major_view_mut(b_ptr, nu, nrhsu, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Cholesky::<T>::solve_scratch_req_for(nu, nrhsu, exec));
        solve_with_cholesky_in_place(a, side, b, exec, MemStack::new(&mut buf))
    });
    if let Err(e) = res {
        eprintln!("[WARN] our potrs returned {e:?} (n={nu}, nrhs={nrhsu})");
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn posv_impl<T: KernelScalar>(
    name: &[u8],
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    b_ptr: *mut T,
    ldb_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if n == 0 {
        return;
    }
    COUNTERS.posv_ours.fetch_add(1, Ordering::Relaxed);
    let mut finfo = 0;
    unsafe { potrf_impl(name, uplo_ptr, n_ptr, a_ptr, lda_ptr, &mut finfo) };
    unsafe { *info_ptr = finfo };
    if finfo == 0 && nrhs > 0 {
        let mut sinfo = 0;
        unsafe {
            potrs_impl(
                name,
                uplo_ptr,
                n_ptr,
                nrhs_ptr,
                a_ptr as *const T,
                lda_ptr,
                b_ptr,
                ldb_ptr,
                &mut sinfo,
            )
        };
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn pocon_impl<T: KernelScalar>(
    name: &[u8],
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *const T,
    lda_ptr: *const i32,
    anorm_ptr: *const T::Real,
    rcond_ptr: *mut T::Real,
    info_ptr: *mut i32,
) {
    let up = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let anorm = unsafe { *anorm_ptr };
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if n == 0 {
        unsafe { *rcond_ptr = gemmstone::One::ONE };
        return;
    }
    if anorm == T::Real::ZERO || !anorm.is_finite() {
        unsafe { *rcond_ptr = T::Real::ZERO };
        return;
    }
    COUNTERS.pocon_ours.fetch_add(1, Ordering::Relaxed);
    let side = if up == b'U' { Side::Upper } else { Side::Lower };
    let nu = n as usize;
    let a = unsafe { col_major_view(a_ptr, nu, nu, lda as usize) };
    let res = with_executor(|exec| {
        let solve_req = Cholesky::<T>::solve_scratch_req_for(nu, 1, exec);
        let req = rcond_estimate_scratch_req::<T>(nu, solve_req);
        let mut buf = MemBuffer::new(req);
        estimate_rcond_1_with(nu, anorm, MemStack::new(&mut buf), |_tr, v, st| {
            solve_with_cholesky_in_place(a, side, v.into_matrix(), exec, st)
        })
    });
    unsafe {
        *rcond_ptr = match res {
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

// ---------- xGEQRF ----------
#[allow(clippy::too_many_arguments)]
unsafe fn geqrf_impl<T: RefGetf2>(
    name: &[u8],
    m_ptr: *const i32,
    n_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    tau_ptr: *mut T,
    work_ptr: *mut T,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let m = unsafe { *m_ptr };
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let lwork = unsafe { *lwork_ptr };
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = T::from_real(
            T::Real::from_usize((n.max(1) as usize) * 32).unwrap_or(gemmstone::One::ONE),
        );
        *info_ptr = 0;
    }
    if lquery || m == 0 || n == 0 {
        return;
    }
    if m < n {
        COUNTERS.geqrf_wide_fb.fetch_add(1, Ordering::Relaxed);
        let rinfo = unsafe { T::ref_geqr2(m, n, a_ptr, lda, tau_ptr, work_ptr) };
        unsafe { *info_ptr = rinfo };
        return;
    }

    COUNTERS.geqrf_ours.fetch_add(1, Ordering::Relaxed);
    let mu = m as usize;
    let nu = n as usize;
    let a = unsafe { col_major_view_mut(a_ptr, mu, nu, lda as usize) };
    let tau = unsafe { std::slice::from_raw_parts_mut(tau_ptr, nu) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Qr::<T>::factor_scratch_req(mu, nu, exec));
        Qr::factor_in_place(a, tau, exec, MemStack::new(&mut buf))
    });
    if let Err(e) = res {
        eprintln!("[BUG] Qr::factor_in_place failed ({mu}x{nu}): {e:?}");
        unsafe { *info_ptr = 1 };
        return;
    }
    // LAPACK zgeqrf uses H = I - tau * v * v^H with H^H * x = beta*e0 (conjugate of our tau).
    for t in tau.iter_mut() {
        *t = t.conj();
    }
}

// ---------- xGEQP3 ----------
#[allow(clippy::too_many_arguments)]
unsafe fn geqp3_impl<T: KernelScalar>(
    name: &[u8],
    is_complex: bool,
    m_ptr: *const i32,
    n_ptr: *const i32,
    a_ptr: *mut T,
    lda_ptr: *const i32,
    jpvt_ptr: *mut i32,
    tau_ptr: *mut T,
    work_ptr: *mut T,
    lwork_ptr: *const i32,
    _rwork_ptr: *mut T::Real,
    info_ptr: *mut i32,
) {
    let m = unsafe { *m_ptr };
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;
    let min_lwork = if is_complex { n + 1 } else { 3 * n + 1 }.max(1);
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
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = T::from_real(
            T::Real::from_usize((min_lwork as usize) * 8).unwrap_or(gemmstone::One::ONE),
        );
        *info_ptr = 0;
    }
    if lquery || m == 0 || n == 0 {
        if n > 0 && !lquery {
            let jpvt = unsafe { std::slice::from_raw_parts_mut(jpvt_ptr, n as usize) };
            for (j, slot) in jpvt.iter_mut().enumerate() {
                *slot = (j + 1) as i32;
            }
        }
        return;
    }

    let mu = m as usize;
    let nu = n as usize;
    let jpvt = unsafe { std::slice::from_raw_parts_mut(jpvt_ptr, nu) };
    let has_fixed = jpvt.iter().any(|&v| v != 0);
    if has_fixed {
        COUNTERS.geqp3_fixed_fb.fetch_add(1, Ordering::Relaxed);
        eprintln!("[WARN] geqp3 called with fixed columns (not supported by ColPivQr)");
        unsafe { *info_ptr = 1 };
        return;
    }

    COUNTERS.geqp3_ours.fetch_add(1, Ordering::Relaxed);
    let k_max = mu.min(nu);
    let a = unsafe { col_major_view_mut(a_ptr, mu, nu, lda as usize) };
    let tau = unsafe { std::slice::from_raw_parts_mut(tau_ptr, k_max) };
    let mut col_perm = vec![0usize; nu];
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(ColPivQr::<T>::factor_scratch_req(mu, nu, exec));
        ColPivQr::factor_in_place(a, tau, &mut col_perm, exec, MemStack::new(&mut buf))
    });
    if let Err(e) = res {
        eprintln!("[BUG] ColPivQr::factor_in_place failed ({mu}x{nu}): {e:?}");
        unsafe { *info_ptr = 1 };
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

macro_rules! export_lin_real_and_complex {
    ($getrf:ident, $getrs:ident, $gesv:ident, $potrf:ident, $potrs:ident, $posv:ident, $geqrf:ident,
     $n_getrf:literal, $n_getrs:literal, $n_gesv:literal, $n_potrf:literal, $n_potrs:literal, $n_posv:literal, $n_geqrf:literal, $ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $getrf(
            m: *const i32,
            n: *const i32,
            a: *mut $ty,
            lda: *const i32,
            ipiv: *mut i32,
            info: *mut i32,
        ) {
            unsafe { getrf_impl($n_getrf, m, n, a, lda, ipiv, info) };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $getrs(
            trans: *const c_char,
            n: *const i32,
            nrhs: *const i32,
            a: *const $ty,
            lda: *const i32,
            ipiv: *const i32,
            b: *mut $ty,
            ldb: *const i32,
            info: *mut i32,
            _lt: usize,
        ) {
            unsafe { getrs_impl($n_getrs, trans, n, nrhs, a, lda, ipiv, b, ldb, info) };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gesv(
            n: *const i32,
            nrhs: *const i32,
            a: *mut $ty,
            lda: *const i32,
            ipiv: *mut i32,
            b: *mut $ty,
            ldb: *const i32,
            info: *mut i32,
        ) {
            unsafe { gesv_impl($n_gesv, n, nrhs, a, lda, ipiv, b, ldb, info) };
        }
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
            unsafe { potrs_impl($n_potrs, uplo, n, nrhs, a, lda, b, ldb, info) };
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
            unsafe { posv_impl($n_posv, uplo, n, nrhs, a, lda, b, ldb, info) };
        }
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
            unsafe { geqrf_impl($n_geqrf, m, n, a, lda, tau, work, lwork, info) };
        }
    };
}

export_lin_real_and_complex!(
    sgetrf_, sgetrs_, sgesv_, spotrf_, spotrs_, sposv_, sgeqrf_, b"SGETRF", b"SGETRS", b"SGESV ",
    b"SPOTRF", b"SPOTRS", b"SPOSV ", b"SGEQRF", f32
);
export_lin_real_and_complex!(
    dgetrf_, dgetrs_, dgesv_, dpotrf_, dpotrs_, dposv_, dgeqrf_, b"DGETRF", b"DGETRS", b"DGESV ",
    b"DPOTRF", b"DPOTRS", b"DPOSV ", b"DGEQRF", f64
);
export_lin_real_and_complex!(
    cgetrf_,
    cgetrs_,
    cgesv_,
    cpotrf_,
    cpotrs_,
    cposv_,
    cgeqrf_,
    b"CGETRF",
    b"CGETRS",
    b"CGESV ",
    b"CPOTRF",
    b"CPOTRS",
    b"CPOSV ",
    b"CGEQRF",
    Complex<f32>
);
export_lin_real_and_complex!(
    zgetrf_,
    zgetrs_,
    zgesv_,
    zpotrf_,
    zpotrs_,
    zposv_,
    zgeqrf_,
    b"ZGETRF",
    b"ZGETRS",
    b"ZGESV ",
    b"ZPOTRF",
    b"ZPOTRS",
    b"ZPOSV ",
    b"ZGEQRF",
    Complex<f64>
);

// Real gecon / pocon / geqp3
macro_rules! export_real_extra {
    ($gecon:ident, $pocon:ident, $geqp3:ident, $n_gecon:literal, $n_pocon:literal, $n_geqp3:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gecon(
            norm: *const c_char,
            n: *const i32,
            a: *const $rty,
            lda: *const i32,
            anorm: *const $rty,
            rcond: *mut $rty,
            _work: *mut $rty,
            _iwork: *mut i32,
            info: *mut i32,
            _ln: usize,
        ) {
            unsafe { gecon_impl($n_gecon, norm, n, a, lda, anorm, rcond, info) };
        }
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
            unsafe { pocon_impl($n_pocon, uplo, n, a, lda, anorm, rcond, info) };
        }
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
                geqp3_impl(
                    $n_geqp3,
                    false,
                    m,
                    n,
                    a,
                    lda,
                    jpvt,
                    tau,
                    work,
                    lwork,
                    std::ptr::null_mut(),
                    info,
                )
            };
        }
    };
}
export_real_extra!(
    sgecon_, spocon_, sgeqp3_, b"SGECON", b"SPOCON", b"SGEQP3", f32
);
export_real_extra!(
    dgecon_, dpocon_, dgeqp3_, b"DGECON", b"DPOCON", b"DGEQP3", f64
);

// Complex gecon / pocon / geqp3
macro_rules! export_complex_extra {
    ($gecon:ident, $pocon:ident, $geqp3:ident, $n_gecon:literal, $n_pocon:literal, $n_geqp3:literal, $rty:ty) => {
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $gecon(
            norm: *const c_char,
            n: *const i32,
            a: *const Complex<$rty>,
            lda: *const i32,
            anorm: *const $rty,
            rcond: *mut $rty,
            _work: *mut Complex<$rty>,
            _rwork: *mut $rty,
            info: *mut i32,
            _ln: usize,
        ) {
            unsafe { gecon_impl($n_gecon, norm, n, a, lda, anorm, rcond, info) };
        }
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
            unsafe { pocon_impl($n_pocon, uplo, n, a, lda, anorm, rcond, info) };
        }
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
            unsafe {
                geqp3_impl(
                    $n_geqp3, true, m, n, a, lda, jpvt, tau, work, lwork, rwork, info,
                )
            };
        }
    };
}
export_complex_extra!(
    cgecon_, cpocon_, cgeqp3_, b"CGECON", b"CPOCON", b"CGEQP3", f32
);
export_complex_extra!(
    zgecon_, zpocon_, zgeqp3_, b"ZGECON", b"ZPOCON", b"ZGEQP3", f64
);

// Mixed-precision DSGESV and ZCGESV
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dsgesv_(
    n: *const i32,
    nrhs: *const i32,
    a: *mut f64,
    lda: *const i32,
    ipiv: *mut i32,
    b: *const f64,
    ldb: *const i32,
    x: *mut f64,
    ldx: *const i32,
    _work: *mut f64,
    _swork: *mut f32,
    iter: *mut i32,
    info: *mut i32,
) {
    unsafe {
        mixed_gesv_impl(
            b"DSGESV", false, n, nrhs, a, lda, ipiv, b, ldb, x, ldx, iter, info,
        )
    };
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zcgesv_(
    n: *const i32,
    nrhs: *const i32,
    a: *mut Complex<f64>,
    lda: *const i32,
    ipiv: *mut i32,
    b: *const Complex<f64>,
    ldb: *const i32,
    x: *mut Complex<f64>,
    ldx: *const i32,
    _work: *mut Complex<f64>,
    _swork: *mut Complex<f32>,
    _rwork: *mut f64,
    iter: *mut i32,
    info: *mut i32,
) {
    unsafe {
        mixed_gesv_impl(
            b"ZCGESV", true, n, nrhs, a, lda, ipiv, b, ldb, x, ldx, iter, info,
        )
    };
}
