use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{
    Cholesky, ColPivQr, ConjTrans, Diag, Lq, Lu, MixedLu, MixedLuOptions, MixedPrecisionScalar,
    MixedSolveMode, OpSide, PivotedLdlt, Qr, Side, SolveError, estimate_rcond_1_with,
    rcond_estimate_scratch_req, solve_with_cholesky_in_place, solve_with_factors_in_place, trsm,
    trsm_scratch_req,
};
use gemmstone::{
    Arithmetic, Complex, Float, KernelScalar, Mat, MemBuffer, MemStack, VectorView, VectorViewMut,
    Zero,
};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

fn row_perm_to_ipiv(row_perm: &[usize], ipiv: &mut [i32]) {
    let n = row_perm.len();
    let k_max = ipiv.len().min(n);
    let mut cur: Vec<usize> = (0..n).collect();
    let mut inv: Vec<usize> = (0..n).collect();
    for (k, slot) in ipiv.iter_mut().enumerate().take(k_max) {
        let orig = row_perm[k];
        let p = inv[orig];
        *slot = (p + 1) as i32;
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

/// Pure-Rust LAPACK-compatible partial-pivoting LU completion used ONLY when our `Lu` reports
/// exact singularity (`U[k, k] == 0`), matching LAPACK `xGETRF`'s contract of continuing through
/// zero pivot columns and returning `INFO = first_zero_pivot + 1` with `P * A = L * U`.
fn factor_singular_lu_in_place<T: KernelScalar>(
    mut a: gemmstone::MatrixViewMut<'_, T>,
    ipiv: &mut [i32],
) -> i32 {
    let (m, n) = a.shape();
    let k_max = m.min(n);
    let mut info = 0i32;

    for k in 0..k_max {
        let mut p = k;
        let mut max_abs = a[(k, k)].abs();
        for i in (k + 1)..m {
            let v = a[(i, k)].abs();
            if v > max_abs {
                max_abs = v;
                p = i;
            }
        }

        ipiv[k] = (p + 1) as i32;

        if max_abs == T::Real::ZERO {
            if info == 0 {
                info = (k + 1) as i32;
            }
            continue;
        }

        if p != k {
            for j in 0..n {
                let tmp = a[(k, j)];
                a[(k, j)] = a[(p, j)];
                a[(p, j)] = tmp;
            }
        }

        let pivot = a[(k, k)];
        for i in (k + 1)..m {
            let mult = KernelScalar::div_fast(a[(i, k)], pivot);
            a[(i, k)] = mult;
        }

        for j in (k + 1)..n {
            let u_kj = a[(k, j)];
            if u_kj != T::ZERO {
                for i in (k + 1)..m {
                    let l_ik = a[(i, k)];
                    a[(i, j)] = Arithmetic::mul_add(-l_ik, u_kj, a[(i, j)]);
                }
            }
        }
    }

    info
}

// ---------- xGETRF ----------
unsafe fn getrf_impl<T: KernelScalar>(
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

    COUNTERS.getrf_ours.fetch_add(1, Ordering::Relaxed);
    let mu = m as usize;
    let nu = n as usize;
    let ku = mu.min(nu);
    let ldau = lda as usize;
    let a_view = unsafe { col_major_view(a_ptr as *const T, mu, nu, ldau) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Lu::<T>::factor_rect_scratch_req(mu, nu, exec));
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
            let mut a_mut = unsafe { col_major_view_mut(a_ptr, mu, nu, ldau) };
            let f = lu.factors();
            for j in 0..nu {
                for i in 0..mu {
                    a_mut[(i, j)] = f[(i, j)];
                }
            }
            let ipiv = unsafe { std::slice::from_raw_parts_mut(ipiv_ptr, ku) };
            row_perm_to_ipiv(lu.row_perm(), ipiv);
            unsafe { *info_ptr = 0 };
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            let a_mut = unsafe { col_major_view_mut(a_ptr, mu, nu, ldau) };
            let ipiv = unsafe { std::slice::from_raw_parts_mut(ipiv_ptr, ku) };
            let rinfo = factor_singular_lu_in_place(a_mut, ipiv);
            if rinfo == 0 {
                eprintln!("[BUG] our Lu returned Singular on nonsingular {mu}x{nu} matrix!");
                unsafe { *info_ptr = 1 };
            } else {
                unsafe { *info_ptr = rinfo };
            }
        }
        Err(e) => {
            eprintln!("[BUG] our Lu returned unexpected error {e:?} on {mu}x{nu} matrix!");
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
    if let Err(e) = res
        && !matches!(e, SolveError::Numeric(gemmstone::NumericError::OutOfRange))
    {
        eprintln!("[BUG] our getrs returned {e:?} (n={nu}, nrhs={nrhsu})");
    }
}

// ---------- xGESV ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gesv_impl<T: KernelScalar>(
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
unsafe fn mixed_gesv_impl<T: MixedPrecisionScalar>(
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
                MixedSolveMode::Fp32IterativeRefinement
                | MixedSolveMode::Fp32FgmresIr
                | MixedSolveMode::Fp16IterativeRefinement
                | MixedSolveMode::Fp16FgmresIr
                | MixedSolveMode::Bf16IterativeRefinement
                | MixedSolveMode::Bf16FgmresIr => {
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
            let mut tmp = Mat::from_fn(nu, nu, |i, j| a[(i, j)]);
            let ipiv = unsafe { std::slice::from_raw_parts_mut(ipiv_ptr, nu) };
            let rinfo = factor_singular_lu_in_place(tmp.view_mut(), ipiv);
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
    if let Err(e) = res
        && !matches!(e, SolveError::Numeric(gemmstone::NumericError::OutOfRange))
    {
        eprintln!("[BUG] our potrs returned {e:?} (n={nu}, nrhs={nrhsu})");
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
unsafe fn geqrf_impl<T: KernelScalar>(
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

    COUNTERS.geqrf_ours.fetch_add(1, Ordering::Relaxed);
    let mu = m as usize;
    let nu = n as usize;
    let ku = mu.min(nu);
    let a = unsafe { col_major_view_mut(a_ptr, mu, nu, lda as usize) };
    let tau = unsafe { std::slice::from_raw_parts_mut(tau_ptr, ku) };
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

// ---------- xGELQF ----------
#[allow(clippy::too_many_arguments)]
unsafe fn gelqf_impl<T: KernelScalar>(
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
    } else if lwork < m.max(1) && !lquery {
        info = -7;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    unsafe {
        *work_ptr = T::from_real(
            T::Real::from_usize((m.max(1) as usize) * 32).unwrap_or(gemmstone::One::ONE),
        );
        *info_ptr = 0;
    }
    if lquery || m == 0 || n == 0 {
        return;
    }

    COUNTERS.gelqf_ours.fetch_add(1, Ordering::Relaxed);
    let mu = m as usize;
    let nu = n as usize;
    let ku = mu.min(nu);
    let mut a = unsafe { col_major_view_mut(a_ptr, mu, nu, lda as usize) };
    let tau = unsafe { std::slice::from_raw_parts_mut(tau_ptr, ku) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(Lq::<T>::factor_scratch_req(mu, nu, exec));
        Lq::factor_in_place(a.reborrow(), tau, exec, MemStack::new(&mut buf))
    });
    if let Err(e) = res {
        eprintln!("[BUG] Lq::factor_in_place failed ({mu}x{nu}): {e:?}");
        unsafe { *info_ptr = 1 };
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

// ---------- xTRTRS ----------
#[allow(clippy::too_many_arguments)]
unsafe fn trtrs_impl<T: KernelScalar>(
    name: &[u8],
    uplo_ptr: *const c_char,
    trans_ptr: *const c_char,
    diag_ptr: *const c_char,
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *const T,
    lda_ptr: *const i32,
    b_ptr: *mut T,
    ldb_ptr: *const i32,
    info_ptr: *mut i32,
) {
    let uplo_ch = upper_ascii(uplo_ptr);
    let trans_ch = upper_ascii(trans_ptr);
    let diag_ch = upper_ascii(diag_ptr);
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };

    let mut info = 0;
    let side = match uplo_ch {
        b'U' => Side::Upper,
        b'L' => Side::Lower,
        _ => {
            info = -1;
            Side::Upper
        }
    };
    let trans = match trans_ch {
        b'N' => ConjTrans::NoTrans,
        b'T' => ConjTrans::Trans,
        b'C' => ConjTrans::ConjTrans,
        _ => {
            if info == 0 {
                info = -2;
            }
            ConjTrans::NoTrans
        }
    };
    let diag = match diag_ch {
        b'N' => Diag::NonUnit,
        b'U' => Diag::Unit,
        _ => {
            if info == 0 {
                info = -3;
            }
            Diag::NonUnit
        }
    };
    if info == 0 {
        if n < 0 {
            info = -4;
        } else if nrhs < 0 {
            info = -5;
        } else if lda < n.max(1) {
            info = -7;
        } else if ldb < n.max(1) {
            info = -9;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(name, -info);
        return;
    }
    if n == 0 {
        unsafe { *info_ptr = 0 };
        return;
    }

    COUNTERS.trtrs_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let nr = nrhs as usize;
    let a = unsafe { col_major_view(a_ptr, nu, nu, lda as usize) };

    if diag == Diag::NonUnit {
        for i in 0..nu {
            if a[(i, i)] == T::ZERO {
                unsafe { *info_ptr = (i + 1) as i32 };
                return;
            }
        }
    }
    if nr == 0 {
        unsafe { *info_ptr = 0 };
        return;
    }

    let b = unsafe { col_major_view_mut(b_ptr, nu, nr, ldb as usize) };
    let res = with_executor(|exec| {
        let mut buf = MemBuffer::new(trsm_scratch_req::<T>(OpSide::Left, nu, nr, exec));
        trsm(
            OpSide::Left,
            side,
            diag,
            trans,
            a,
            b,
            exec,
            MemStack::new(&mut buf),
        )
    });
    match res {
        Ok(()) => unsafe { *info_ptr = 0 },
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { pivot })) => {
            unsafe { *info_ptr = (pivot + 1) as i32 };
        }
        Err(e) => {
            eprintln!("[BUG] trtrs/trsm failed (n={nu}, nrhs={nr}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

// ---------- DSYTRF_ROOK / DSYTRS_ROOK / DSYSV_ROOK via PivotedLdlt ----------

/// Pack a completed `PivotedLdlt` (`P * A * P^T = L * D * L^T`) into LAPACK `DSYTRF_ROOK`
/// storage for `UPLO = 'L'` (un-swapping prior columns of `L` in reverse block order so
/// `DSYT01_ROOK` reconstructs `A = P_0 L_0 P_1 L_1 ... D ...`) or `UPLO = 'U'` (via index reversal).
fn pack_ldlt_to_rook(
    ldlt: &PivotedLdlt,
    side: Side,
    mut a_out: gemmstone::MatrixViewMut<'_, f64>,
    ipiv: &mut [i32],
) {
    let n = a_out.nrows();
    let f = ldlt.factors();
    let swaps = ldlt.swaps();
    let blocks = ldlt.blocks();

    // Copy lower-triangular L & D into a scratch matrix and undo later swaps on earlier columns.
    let mut m = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            m[(i, j)] = f[(i, j)];
        }
    }

    for &(k, width) in blocks.iter().rev() {
        for step in (k..k + width).rev() {
            let p = swaps[step];
            if p != step {
                for j in 0..k {
                    let tmp = m[(step, j)];
                    m[(step, j)] = m[(p, j)];
                    m[(p, j)] = tmp;
                }
            }
        }
    }

    match side {
        Side::Lower => {
            for j in 0..n {
                for i in j..n {
                    a_out[(i, j)] = m[(i, j)];
                }
            }
            for &(k, width) in blocks {
                if width == 1 {
                    ipiv[k] = (swaps[k] + 1) as i32;
                } else {
                    ipiv[k] = -((swaps[k] + 1) as i32);
                    ipiv[k + 1] = -((swaps[k + 1] + 1) as i32);
                }
            }
        }
        Side::Upper => {
            // Reversed indices `r = n - 1 - i`, `c = n - 1 - j` map lower `L D L^T` to upper `U D U^T`.
            for j in 0..n {
                let c = n - 1 - j;
                for i in j..n {
                    let r = n - 1 - i;
                    a_out[(r, c)] = m[(i, j)];
                }
            }
            for &(k, width) in blocks {
                if width == 1 {
                    let kk = n - 1 - k;
                    let pp = n - 1 - swaps[k];
                    ipiv[kk] = (pp + 1) as i32;
                } else {
                    let k0 = n - 1 - k;
                    let k1 = n - 1 - (k + 1);
                    let p0 = n - 1 - swaps[k];
                    let p1 = n - 1 - swaps[k + 1];
                    ipiv[k0] = -((p0 + 1) as i32);
                    ipiv[k1] = -((p1 + 1) as i32);
                }
            }
        }
    }
}

/// Pure-Rust singular continuation for `DSYTRF_ROOK` when `PivotedLdlt` reports exact singularity
/// (completing zero-pivot trailing columns so `DSYT01_ROOK` reconstructs singular test matrices).
fn factor_singular_rook_in_place(
    side: Side,
    mut a: gemmstone::MatrixViewMut<'_, f64>,
    ipiv: &mut [i32],
) -> i32 {
    let n = a.nrows();
    if n == 0 {
        return 0;
    }

    // Work in lower-triangle reversed coordinates if `Side::Upper`.
    let mut m = Mat::<f64>::zeros(n, n);
    match side {
        Side::Lower => {
            for j in 0..n {
                for i in j..n {
                    let v = a[(i, j)];
                    m[(i, j)] = v;
                    m[(j, i)] = v;
                }
            }
        }
        Side::Upper => {
            for j in 0..n {
                for i in 0..=j {
                    let v = a[(i, j)];
                    let rr = n - 1 - i;
                    let cc = n - 1 - j;
                    m[(rr, cc)] = v;
                    m[(cc, rr)] = v;
                }
            }
        }
    }

    let mut local_ipiv = vec![0i32; n];
    let mut first_zero: Option<usize> = None;
    let mut k = 0usize;

    while k < n {
        let mut d = k;
        let mut edge = (k, k);
        let mut diag = 0.0_f64;
        let mut off = 0.0_f64;
        for j in k..n {
            for i in j..n {
                let v = m[(i, j)].abs();
                if i == j {
                    if v > diag {
                        d = i;
                        diag = v;
                    }
                } else if v > off {
                    edge = (j, i);
                    off = v;
                }
            }
        }

        if diag == 0.0 && off == 0.0 {
            if first_zero.is_none() {
                first_zero = Some(k);
            }
            local_ipiv[k] = (k + 1) as i32;
            k += 1;
            continue;
        }

        let width = if off == 0.0 || diag / off >= 0.64 {
            1
        } else {
            2
        };
        let sw0 = if width == 1 { d } else { edge.0 };
        let sw1 = if width == 2 { edge.1 } else { k };

        // Swap ONLY within trailing submatrix `k..n` (matching LAPACK `DSYTRF_ROOK` directly!).
        let swaps_one = [(k, sw0)];
        let swaps_two = [(k, sw0), (k + 1, sw1)];
        let swap_pairs: &[(usize, usize)] = if width == 1 { &swaps_one } else { &swaps_two };

        for &(i, p) in swap_pairs {
            if p == i {
                continue;
            }
            for j in k..n {
                let t = m[(i, j)];
                m[(i, j)] = m[(p, j)];
                m[(p, j)] = t;
            }
            for j in k..n {
                let t = m[(j, i)];
                m[(j, i)] = m[(j, p)];
                m[(j, p)] = t;
            }
        }

        if width == 1 {
            local_ipiv[k] = (sw0 + 1) as i32;
        } else {
            local_ipiv[k] = -((sw0 + 1) as i32);
            local_ipiv[k + 1] = -((sw1 + 1) as i32);
        }

        let next = k + width;
        let d00 = m[(k, k)];
        for i in next..n {
            if width == 1 {
                m[(i, k)] /= d00;
            } else {
                let b = m[(k + 1, k)];
                let a1 = d00 / b;
                let c1 = m[(k + 1, k + 1)] / b;
                let x1 = m[(i, k)] / b;
                let y1 = m[(i, k + 1)] / b;
                let det = a1.mul_add(c1, -1.0);
                m[(i, k)] = c1.mul_add(x1, -y1) / det;
                m[(i, k + 1)] = a1.mul_add(y1, -x1) / det;
            }
        }
        for j in next..n {
            for i in j..n {
                let mut val = m[(i, j)];
                for l in k..next {
                    val = (-m[(i, l)]).mul_add(m[(l, j)], val);
                }
                m[(i, j)] = val;
                m[(j, i)] = val;
            }
        }
        k = next;
    }

    match side {
        Side::Lower => {
            for j in 0..n {
                for i in j..n {
                    a[(i, j)] = m[(i, j)];
                }
            }
            ipiv.copy_from_slice(&local_ipiv);
            first_zero.map_or(0, |z| (z + 1) as i32)
        }
        Side::Upper => {
            for j in 0..n {
                let c = n - 1 - j;
                for i in j..n {
                    let r = n - 1 - i;
                    a[(r, c)] = m[(i, j)];
                }
            }
            for (i, &v) in local_ipiv.iter().enumerate() {
                let dst = n - 1 - i;
                ipiv[dst] = if v > 0 {
                    (n - (v as usize) + 1) as i32
                } else {
                    -((n - ((-v) as usize) + 1) as i32)
                };
            }
            // For `UPLO = 'U'`, `DSYTRF_ROOK` sweeps `k` from `n` down to `1`, so `INFO` is the
            // largest 1-based zero pivot index in original coordinates.
            first_zero.map_or(0, |z| (n - z) as i32)
        }
    }
}

/// Solve `A * X = B` in place using LAPACK `DSYTRF_ROOK` `(A, IPIV)` format.
fn solve_rook_in_place(
    side: Side,
    a: gemmstone::MatrixView<'_, f64>,
    ipiv: &[i32],
    mut b: gemmstone::MatrixViewMut<'_, f64>,
) {
    let n = a.nrows();
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return;
    }

    match side {
        Side::Lower => {
            // 1. Solve L * Y = B (forward).
            let mut k = 0usize;
            while k < n {
                if ipiv[k] > 0 {
                    let p = (ipiv[k] - 1) as usize;
                    if p != k {
                        for col in 0..nrhs {
                            let tmp = b[(k, col)];
                            b[(k, col)] = b[(p, col)];
                            b[(p, col)] = tmp;
                        }
                    }
                    for col in 0..nrhs {
                        let bk = b[(k, col)];
                        for i in (k + 1)..n {
                            b[(i, col)] -= a[(i, k)] * bk;
                        }
                    }
                    k += 1;
                } else {
                    let p0 = ((-ipiv[k]) - 1) as usize;
                    let p1 = ((-ipiv[k + 1]) - 1) as usize;
                    if p0 != k {
                        for col in 0..nrhs {
                            let tmp = b[(k, col)];
                            b[(k, col)] = b[(p0, col)];
                            b[(p0, col)] = tmp;
                        }
                    }
                    if p1 != k + 1 {
                        for col in 0..nrhs {
                            let tmp = b[(k + 1, col)];
                            b[(k + 1, col)] = b[(p1, col)];
                            b[(p1, col)] = tmp;
                        }
                    }
                    for col in 0..nrhs {
                        let b0 = b[(k, col)];
                        let b1 = b[(k + 1, col)];
                        for i in (k + 2)..n {
                            b[(i, col)] -= a[(i, k)] * b0 + a[(i, k + 1)] * b1;
                        }
                    }
                    k += 2;
                }
            }

            // 2. Solve D * Z = Y.
            k = 0;
            while k < n {
                if ipiv[k] > 0 {
                    let d = a[(k, k)];
                    for col in 0..nrhs {
                        b[(k, col)] /= d;
                    }
                    k += 1;
                } else {
                    let akm1k = a[(k + 1, k)];
                    let akm1 = a[(k, k)] / akm1k;
                    let ak = a[(k + 1, k + 1)] / akm1k;
                    let denom = akm1 * ak - 1.0;
                    for col in 0..nrhs {
                        let bkm1 = b[(k, col)] / akm1k;
                        let bk = b[(k + 1, col)] / akm1k;
                        b[(k, col)] = (ak * bkm1 - bk) / denom;
                        b[(k + 1, col)] = (akm1 * bk - bkm1) / denom;
                    }
                    k += 2;
                }
            }

            // 3. Solve L^T * X = Z (backward).
            let mut k_end = n;
            while k_end > 0 {
                if k_end >= 2 && ipiv[k_end - 1] < 0 {
                    let k0 = k_end - 2;
                    for col in 0..nrhs {
                        let mut s0 = b[(k0, col)];
                        let mut s1 = b[(k0 + 1, col)];
                        for i in k_end..n {
                            let xi = b[(i, col)];
                            s0 -= a[(i, k0)] * xi;
                            s1 -= a[(i, k0 + 1)] * xi;
                        }
                        b[(k0, col)] = s0;
                        b[(k0 + 1, col)] = s1;
                    }
                    let p1 = ((-ipiv[k0 + 1]) - 1) as usize;
                    if p1 != k0 + 1 {
                        for col in 0..nrhs {
                            let tmp = b[(k0 + 1, col)];
                            b[(k0 + 1, col)] = b[(p1, col)];
                            b[(p1, col)] = tmp;
                        }
                    }
                    let p0 = ((-ipiv[k0]) - 1) as usize;
                    if p0 != k0 {
                        for col in 0..nrhs {
                            let tmp = b[(k0, col)];
                            b[(k0, col)] = b[(p0, col)];
                            b[(p0, col)] = tmp;
                        }
                    }
                    k_end -= 2;
                } else {
                    let k0 = k_end - 1;
                    for col in 0..nrhs {
                        let mut s0 = b[(k0, col)];
                        for i in k_end..n {
                            s0 -= a[(i, k0)] * b[(i, col)];
                        }
                        b[(k0, col)] = s0;
                    }
                    let p0 = (ipiv[k0] - 1) as usize;
                    if p0 != k0 {
                        for col in 0..nrhs {
                            let tmp = b[(k0, col)];
                            b[(k0, col)] = b[(p0, col)];
                            b[(p0, col)] = tmp;
                        }
                    }
                    k_end -= 1;
                }
            }
        }
        Side::Upper => {
            // 1. Solve U * Y = B (backward k = n-1 down to 0).
            let mut k_end = n;
            while k_end > 0 {
                let k = k_end - 1;
                if ipiv[k] > 0 {
                    let p = (ipiv[k] - 1) as usize;
                    if p != k {
                        for col in 0..nrhs {
                            let tmp = b[(k, col)];
                            b[(k, col)] = b[(p, col)];
                            b[(p, col)] = tmp;
                        }
                    }
                    for col in 0..nrhs {
                        let bk = b[(k, col)];
                        for i in 0..k {
                            b[(i, col)] -= a[(i, k)] * bk;
                        }
                    }
                    k_end -= 1;
                } else {
                    let k0 = k - 1;
                    let p_hi = ((-ipiv[k]) - 1) as usize;
                    let p_lo = ((-ipiv[k0]) - 1) as usize;
                    if p_hi != k {
                        for col in 0..nrhs {
                            let tmp = b[(k, col)];
                            b[(k, col)] = b[(p_hi, col)];
                            b[(p_hi, col)] = tmp;
                        }
                    }
                    if p_lo != k0 {
                        for col in 0..nrhs {
                            let tmp = b[(k0, col)];
                            b[(k0, col)] = b[(p_lo, col)];
                            b[(p_lo, col)] = tmp;
                        }
                    }
                    for col in 0..nrhs {
                        let b0 = b[(k0, col)];
                        let b1 = b[(k, col)];
                        for i in 0..k0 {
                            b[(i, col)] -= a[(i, k0)] * b0 + a[(i, k)] * b1;
                        }
                    }
                    k_end -= 2;
                }
            }

            // 2. Solve D * Z = Y.
            let mut k_end = n;
            while k_end > 0 {
                let k = k_end - 1;
                if ipiv[k] > 0 {
                    let d = a[(k, k)];
                    for col in 0..nrhs {
                        b[(k, col)] /= d;
                    }
                    k_end -= 1;
                } else {
                    let k0 = k - 1;
                    let akm1k = a[(k0, k)];
                    let akm1 = a[(k0, k0)] / akm1k;
                    let ak = a[(k, k)] / akm1k;
                    let denom = akm1 * ak - 1.0;
                    for col in 0..nrhs {
                        let bkm1 = b[(k0, col)] / akm1k;
                        let bk = b[(k, col)] / akm1k;
                        b[(k0, col)] = (ak * bkm1 - bk) / denom;
                        b[(k, col)] = (akm1 * bk - bkm1) / denom;
                    }
                    k_end -= 2;
                }
            }

            // 3. Solve U^T * X = Z (forward k = 0 up to n).
            let mut k = 0usize;
            while k < n {
                if ipiv[k] > 0 {
                    for col in 0..nrhs {
                        let mut s = b[(k, col)];
                        for i in 0..k {
                            s -= a[(i, k)] * b[(i, col)];
                        }
                        b[(k, col)] = s;
                    }
                    let p = (ipiv[k] - 1) as usize;
                    if p != k {
                        for col in 0..nrhs {
                            let tmp = b[(k, col)];
                            b[(k, col)] = b[(p, col)];
                            b[(p, col)] = tmp;
                        }
                    }
                    k += 1;
                } else {
                    for col in 0..nrhs {
                        let mut s0 = b[(k, col)];
                        let mut s1 = b[(k + 1, col)];
                        for i in 0..k {
                            let xi = b[(i, col)];
                            s0 -= a[(i, k)] * xi;
                            s1 -= a[(i, k + 1)] * xi;
                        }
                        b[(k, col)] = s0;
                        b[(k + 1, col)] = s1;
                    }
                    let p_lo = ((-ipiv[k]) - 1) as usize;
                    if p_lo != k {
                        for col in 0..nrhs {
                            let tmp = b[(k, col)];
                            b[(k, col)] = b[(p_lo, col)];
                            b[(p_lo, col)] = tmp;
                        }
                    }
                    let p_hi = ((-ipiv[k + 1]) - 1) as usize;
                    if p_hi != k + 1 {
                        for col in 0..nrhs {
                            let tmp = b[(k + 1, col)];
                            b[(k + 1, col)] = b[(p_hi, col)];
                            b[(p_hi, col)] = tmp;
                        }
                    }
                    k += 2;
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dsytrf_rook_(
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    a_ptr: *mut f64,
    lda_ptr: *const i32,
    ipiv_ptr: *mut i32,
    work_ptr: *mut f64,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
    _lu: usize,
) {
    let uplo_ch = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let lda = unsafe { *lda_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;

    let mut info = 0;
    let side = match uplo_ch {
        b'U' => Side::Upper,
        b'L' => Side::Lower,
        _ => {
            info = -1;
            Side::Lower
        }
    };
    if info == 0 {
        if n < 0 {
            info = -2;
        } else if lda < n.max(1) {
            info = -4;
        } else if lwork < 1 && !lquery {
            info = -7;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(b"DSYTRF_ROOK", -info);
        return;
    }
    unsafe {
        *work_ptr = ((n.max(1) as usize) * 32) as f64;
        *info_ptr = 0;
    }
    if lquery || n == 0 {
        return;
    }

    COUNTERS.sytrf_rook_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let ldau = lda as usize;

    // For `Side::Upper`, feed index-reversed lower-triangular matrix into `PivotedLdlt` so
    // `pack_ldlt_to_rook` maps it back cleanly to LAPACK upper `U D U^T`.
    let ldlt_res = match side {
        Side::Lower => {
            let a_view = unsafe { col_major_view(a_ptr as *const f64, nu, nu, ldau) };
            PivotedLdlt::new(a_view, Side::Lower)
        }
        Side::Upper => {
            let a_view = unsafe { col_major_view(a_ptr as *const f64, nu, nu, ldau) };
            let rev = Mat::from_fn(nu, nu, |i, j| {
                let ri = nu - 1 - i;
                let rj = nu - 1 - j;
                // When i >= j, ri <= rj, so (ri, rj) lies in the upper triangle of A.
                if i >= j { a_view[(ri, rj)] } else { 0.0 }
            });
            PivotedLdlt::new(rev.view(), Side::Lower)
        }
    };

    let a_mut = unsafe { col_major_view_mut(a_ptr, nu, nu, ldau) };
    let ipiv = unsafe { std::slice::from_raw_parts_mut(ipiv_ptr, nu) };

    match ldlt_res {
        Ok(ldlt) => {
            pack_ldlt_to_rook(&ldlt, side, a_mut, ipiv);
            unsafe { *info_ptr = 0 };
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            let rinfo = factor_singular_rook_in_place(side, a_mut, ipiv);
            unsafe { *info_ptr = rinfo };
        }
        Err(e) => {
            eprintln!("[BUG] PivotedLdlt failed (n={nu}): {e:?}");
            unsafe { *info_ptr = 1 };
        }
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dsytrs_rook_(
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *const f64,
    lda_ptr: *const i32,
    ipiv_ptr: *const i32,
    b_ptr: *mut f64,
    ldb_ptr: *const i32,
    info_ptr: *mut i32,
    _lu: usize,
) {
    let uplo_ch = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };

    let mut info = 0;
    let side = match uplo_ch {
        b'U' => Side::Upper,
        b'L' => Side::Lower,
        _ => {
            info = -1;
            Side::Lower
        }
    };
    if info == 0 {
        if n < 0 {
            info = -2;
        } else if nrhs < 0 {
            info = -3;
        } else if lda < n.max(1) {
            info = -5;
        } else if ldb < n.max(1) {
            info = -8;
        }
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(b"DSYTRS_ROOK", -info);
        return;
    }
    unsafe { *info_ptr = 0 };
    if n == 0 || nrhs == 0 {
        return;
    }

    COUNTERS.sytrs_rook_ours.fetch_add(1, Ordering::Relaxed);
    let nu = n as usize;
    let nr = nrhs as usize;
    let a = unsafe { col_major_view(a_ptr, nu, nu, lda as usize) };
    let ipiv = unsafe { std::slice::from_raw_parts(ipiv_ptr, nu) };
    let b = unsafe { col_major_view_mut(b_ptr, nu, nr, ldb as usize) };
    solve_rook_in_place(side, a, ipiv, b);
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dsysv_rook_(
    uplo_ptr: *const c_char,
    n_ptr: *const i32,
    nrhs_ptr: *const i32,
    a_ptr: *mut f64,
    lda_ptr: *const i32,
    ipiv_ptr: *mut i32,
    b_ptr: *mut f64,
    ldb_ptr: *const i32,
    work_ptr: *mut f64,
    lwork_ptr: *const i32,
    info_ptr: *mut i32,
    lu: usize,
) {
    let uplo_ch = upper_ascii(uplo_ptr);
    let n = unsafe { *n_ptr };
    let nrhs = unsafe { *nrhs_ptr };
    let lda = unsafe { *lda_ptr };
    let ldb = unsafe { *ldb_ptr };
    let lwork = unsafe { *lwork_ptr };
    let lquery = lwork == -1;

    let mut info = 0;
    if uplo_ch != b'U' && uplo_ch != b'L' {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if nrhs < 0 {
        info = -3;
    } else if lda < n.max(1) {
        info = -5;
    } else if ldb < n.max(1) {
        info = -8;
    } else if lwork < 1 && !lquery {
        info = -10;
    }
    if info != 0 {
        unsafe { *info_ptr = info };
        call_xerbla(b"DSYSV_ROOK ", -info);
        return;
    }
    unsafe {
        *work_ptr = ((n.max(1) as usize) * 32) as f64;
        *info_ptr = 0;
    }
    if lquery || n == 0 {
        return;
    }

    COUNTERS.sysv_rook_ours.fetch_add(1, Ordering::Relaxed);
    unsafe {
        dsytrf_rook_(
            uplo_ptr, n_ptr, a_ptr, lda_ptr, ipiv_ptr, work_ptr, lwork_ptr, info_ptr, lu,
        );
        if *info_ptr == 0 {
            dsytrs_rook_(
                uplo_ptr,
                n_ptr,
                nrhs_ptr,
                a_ptr as *const f64,
                lda_ptr,
                ipiv_ptr as *const i32,
                b_ptr,
                ldb_ptr,
                info_ptr,
                lu,
            );
        }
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
    ($getrf:ident, $getrs:ident, $gesv:ident, $potrf:ident, $potrs:ident, $posv:ident, $geqrf:ident, $gelqf:ident, $trtrs:ident,
     $n_getrf:literal, $n_getrs:literal, $n_gesv:literal, $n_potrf:literal, $n_potrs:literal, $n_posv:literal, $n_geqrf:literal, $n_gelqf:literal, $n_trtrs:literal, $ty:ty) => {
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
            unsafe { gelqf_impl($n_gelqf, m, n, a, lda, tau, work, lwork, info) };
        }
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $trtrs(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            nrhs: *const i32,
            a: *const $ty,
            lda: *const i32,
            b: *mut $ty,
            ldb: *const i32,
            info: *mut i32,
            _lu: usize,
            _lt: usize,
            _ld: usize,
        ) {
            unsafe { trtrs_impl($n_trtrs, uplo, trans, diag, n, nrhs, a, lda, b, ldb, info) };
        }
    };
}

export_lin_real_and_complex!(
    sgetrf_, sgetrs_, sgesv_, spotrf_, spotrs_, sposv_, sgeqrf_, sgelqf_, strtrs_, b"SGETRF",
    b"SGETRS", b"SGESV ", b"SPOTRF", b"SPOTRS", b"SPOSV ", b"SGEQRF", b"SGELQF", b"STRTRS", f32
);
export_lin_real_and_complex!(
    dgetrf_, dgetrs_, dgesv_, dpotrf_, dpotrs_, dposv_, dgeqrf_, dgelqf_, dtrtrs_, b"DGETRF",
    b"DGETRS", b"DGESV ", b"DPOTRF", b"DPOTRS", b"DPOSV ", b"DGEQRF", b"DGELQF", b"DTRTRS", f64
);
export_lin_real_and_complex!(
    cgetrf_,
    cgetrs_,
    cgesv_,
    cpotrf_,
    cpotrs_,
    cposv_,
    cgeqrf_,
    cgelqf_,
    ctrtrs_,
    b"CGETRF",
    b"CGETRS",
    b"CGESV ",
    b"CPOTRF",
    b"CPOTRS",
    b"CPOSV ",
    b"CGEQRF",
    b"CGELQF",
    b"CTRTRS",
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
    zgelqf_,
    ztrtrs_,
    b"ZGETRF",
    b"ZGETRS",
    b"ZGESV ",
    b"ZPOTRF",
    b"ZPOTRS",
    b"ZPOSV ",
    b"ZGEQRF",
    b"ZGELQF",
    b"ZTRTRS",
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
