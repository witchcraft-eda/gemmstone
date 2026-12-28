use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{
    ConjTrans, Lu, MixedLu, MixedLuOptions, MixedPrecisionScalar, MixedSolveMode, SolveError,
    estimate_rcond_1_with, rcond_estimate_scratch_req, solve_with_factors_in_place,
};
use gemmstone::{
    Arithmetic, Complex, Float, KernelScalar, Mat, MemBuffer, MemStack, VectorView, VectorViewMut,
    Zero,
};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

struct GetrfArgs<T> {
    name: &'static [u8],
    m: *const i32,
    n: *const i32,
    a: *mut T,
    lda: *const i32,
    ipiv: *mut i32,
    info: *mut i32,
}

struct GetrsArgs<T> {
    name: &'static [u8],
    trans: *const c_char,
    n: *const i32,
    nrhs: *const i32,
    a: *const T,
    lda: *const i32,
    ipiv: *const i32,
    b: *mut T,
    ldb: *const i32,
    info: *mut i32,
}

struct GesvArgs<T> {
    name: &'static [u8],
    n: *const i32,
    nrhs: *const i32,
    a: *mut T,
    lda: *const i32,
    ipiv: *mut i32,
    b: *mut T,
    ldb: *const i32,
    info: *mut i32,
}

struct GeconArgs<T: KernelScalar> {
    name: &'static [u8],
    norm: *const c_char,
    n: *const i32,
    a: *const T,
    lda: *const i32,
    anorm: *const T::Real,
    rcond: *mut T::Real,
    info: *mut i32,
}

struct MixedGesvArgs<T> {
    name: &'static [u8],
    is_complex: bool,
    n: *const i32,
    nrhs: *const i32,
    a: *mut T,
    lda: *const i32,
    ipiv: *mut i32,
    b: *const T,
    ldb: *const i32,
    x: *mut T,
    ldx: *const i32,
    iter: *mut i32,
    info: *mut i32,
}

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

unsafe fn getrf_impl<T: KernelScalar>(args: GetrfArgs<T>) {
    let m = unsafe { *args.m };
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };

    let mut info = 0;
    if m < 0 {
        info = -1;
    } else if n < 0 {
        info = -2;
    } else if lda < m.max(1) {
        info = -4;
    }

    if info != 0 {
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    if m == 0 || n == 0 {
        unsafe { *args.info = 0 };
        return;
    }

    COUNTERS.getrf_ours.fetch_add(1, Ordering::Relaxed);

    let mu = m as usize;
    let nu = n as usize;
    let ku = mu.min(nu);
    let ldau = lda as usize;
    let a_view = unsafe { col_major_view(args.a as *const T, mu, nu, ldau) };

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
            let mut a_mut = unsafe { col_major_view_mut(args.a, mu, nu, ldau) };
            let f = lu.factors();
            for j in 0..nu {
                for i in 0..mu {
                    a_mut[(i, j)] = f[(i, j)];
                }
            }

            let ipiv = unsafe { std::slice::from_raw_parts_mut(args.ipiv, ku) };
            row_perm_to_ipiv(lu.row_perm(), ipiv);

            unsafe { *args.info = 0 };
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            let a_mut = unsafe { col_major_view_mut(args.a, mu, nu, ldau) };
            let ipiv = unsafe { std::slice::from_raw_parts_mut(args.ipiv, ku) };
            let rinfo = factor_singular_lu_in_place(a_mut, ipiv);

            if rinfo == 0 {
                eprintln!("[BUG] our Lu returned Singular on nonsingular {mu}x{nu} matrix!");
                unsafe { *args.info = 1 };
            } else {
                unsafe { *args.info = rinfo };
            }
        }
        Err(e) => {
            eprintln!("[BUG] our Lu returned unexpected error {e:?} on {mu}x{nu} matrix!");
            unsafe { *args.info = 1 };
        }
    }
}

// ---------- xGETRS ----------

unsafe fn getrs_impl<T: KernelScalar>(args: GetrsArgs<T>) {
    let tr = upper_ascii(args.trans);
    let n = unsafe { *args.n };
    let nrhs = unsafe { *args.nrhs };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };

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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if n == 0 || nrhs == 0 {
        return;
    }

    COUNTERS.getrs_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let nrhsu = nrhs as usize;
    let a = unsafe { col_major_view(args.a, nu, nu, lda as usize) };
    let b = unsafe { col_major_view_mut(args.b, nu, nrhsu, ldb as usize) };
    let ipiv = unsafe { std::slice::from_raw_parts(args.ipiv, nu) };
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

unsafe fn gesv_impl<T: KernelScalar>(args: GesvArgs<T>) {
    let n = unsafe { *args.n };
    let nrhs = unsafe { *args.nrhs };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };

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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe { *args.info = 0 };

    if n == 0 {
        return;
    }

    COUNTERS.gesv_ours.fetch_add(1, Ordering::Relaxed);

    let mut finfo = 0;
    unsafe {
        getrf_impl(GetrfArgs {
            name: args.name,
            m: args.n,
            n: args.n,
            a: args.a,
            lda: args.lda,
            ipiv: args.ipiv,
            info: &mut finfo,
        });
        *args.info = finfo;
    }

    if finfo == 0 && nrhs > 0 {
        let trans = b'N' as c_char;
        let mut sinfo = 0;

        unsafe {
            getrs_impl(GetrsArgs {
                name: args.name,
                trans: &trans,
                n: args.n,
                nrhs: args.nrhs,
                a: args.a as *const T,
                lda: args.lda,
                ipiv: args.ipiv,
                b: args.b,
                ldb: args.ldb,
                info: &mut sinfo,
            });
        }
    }
}

// ---------- xGECON ----------

unsafe fn gecon_impl<T: KernelScalar>(args: GeconArgs<T>) {
    let nm = upper_ascii(args.norm);
    let n = unsafe { *args.n };
    let lda = unsafe { *args.lda };
    let anorm = unsafe { *args.anorm };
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

    COUNTERS.gecon_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let a = unsafe { col_major_view(args.a, nu, nu, lda as usize) };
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
        *args.rcond = match res {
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

unsafe fn mixed_gesv_impl<T: MixedPrecisionScalar>(args: MixedGesvArgs<T>) {
    let n = unsafe { *args.n };
    let nrhs = unsafe { *args.nrhs };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };
    let ldx = unsafe { *args.ldx };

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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    unsafe {
        *args.info = 0;
        *args.iter = 0;
    }

    if n == 0 || nrhs == 0 {
        return;
    }

    if args.is_complex {
        COUNTERS.zcgesv_ours.fetch_add(1, Ordering::Relaxed);
    } else {
        COUNTERS.dsgesv_ours.fetch_add(1, Ordering::Relaxed);
    }

    let nu = n as usize;
    let nrhsu = nrhs as usize;
    let a = unsafe { col_major_view(args.a as *const T, nu, nu, lda as usize) };
    let b = unsafe { col_major_view(args.b, nu, nrhsu, ldb as usize) };
    let mut x = unsafe { col_major_view_mut(args.x, nu, nrhsu, ldx as usize) };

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
                *args.info = 0;
                // Report positive ITER when FP32 IR/GMRES-IR succeeded (strict sqrt(N) check in ddrvab!),
                // and negative (-2) when FP64 fallback was used (standard THRESH check in ddrvab).
                *args.iter = if used_fp64 { -2 } else { max_iter };
            }
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            // Confirm exact singular column index IZERO expected by ddrvab/zdrvab.
            let mut tmp = Mat::from_fn(nu, nu, |i, j| a[(i, j)]);
            let ipiv = unsafe { std::slice::from_raw_parts_mut(args.ipiv, nu) };
            let rinfo = factor_singular_lu_in_place(tmp.view_mut(), ipiv);

            unsafe {
                *args.iter = -2;
                *args.info = if rinfo > 0 { rinfo } else { 1 };
            }
        }
        Err(e) => {
            eprintln!("[BUG] MixedLu failed on n={nu} nrhs={nrhsu}: {e:?}");
            unsafe {
                *args.iter = -2;
                *args.info = 1;
            }
        }
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_lu {
    ($getrf:ident, $getrs:ident, $gesv:ident,
     $n_getrf:literal, $n_getrs:literal, $n_gesv:literal, $ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $getrf(
            m: *const i32,
            n: *const i32,
            a: *mut $ty,
            lda: *const i32,
            ipiv: *mut i32,
            info: *mut i32,
        ) {
            unsafe {
                getrf_impl(GetrfArgs {
                    name: $n_getrf,
                    m,
                    n,
                    a,
                    lda,
                    ipiv,
                    info,
                });
            }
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
            unsafe {
                getrs_impl(GetrsArgs {
                    name: $n_getrs,
                    trans,
                    n,
                    nrhs,
                    a,
                    lda,
                    ipiv,
                    b,
                    ldb,
                    info,
                });
            }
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
            unsafe {
                gesv_impl(GesvArgs {
                    name: $n_gesv,
                    n,
                    nrhs,
                    a,
                    lda,
                    ipiv,
                    b,
                    ldb,
                    info,
                });
            }
        }
    };
}

export_lu!(
    sgetrf_, sgetrs_, sgesv_, b"SGETRF", b"SGETRS", b"SGESV ", f32
);
export_lu!(
    dgetrf_, dgetrs_, dgesv_, b"DGETRF", b"DGETRS", b"DGESV ", f64
);
export_lu!(
    cgetrf_,
    cgetrs_,
    cgesv_,
    b"CGETRF",
    b"CGETRS",
    b"CGESV ",
    Complex<f32>
);
export_lu!(
    zgetrf_,
    zgetrs_,
    zgesv_,
    b"ZGETRF",
    b"ZGETRS",
    b"ZGESV ",
    Complex<f64>
);

macro_rules! export_gecon_real {
    ($gecon:ident, $n_gecon:literal, $rty:ty) => {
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
            unsafe {
                gecon_impl(GeconArgs {
                    name: $n_gecon,
                    norm,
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

export_gecon_real!(sgecon_, b"SGECON", f32);
export_gecon_real!(dgecon_, b"DGECON", f64);

macro_rules! export_gecon_complex {
    ($gecon:ident, $n_gecon:literal, $rty:ty) => {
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
            unsafe {
                gecon_impl(GeconArgs {
                    name: $n_gecon,
                    norm,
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

export_gecon_complex!(cgecon_, b"CGECON", f32);
export_gecon_complex!(zgecon_, b"ZGECON", f64);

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
        mixed_gesv_impl(MixedGesvArgs {
            name: b"DSGESV",
            is_complex: false,
            n,
            nrhs,
            a,
            lda,
            ipiv,
            b,
            ldb,
            x,
            ldx,
            iter,
            info,
        });
    }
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
        mixed_gesv_impl(MixedGesvArgs {
            name: b"ZCGESV",
            is_complex: true,
            n,
            nrhs,
            a,
            lda,
            ipiv,
            b,
            ldb,
            x,
            ldx,
            iter,
            info,
        });
    }
}
