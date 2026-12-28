use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::Mat;
use gemmstone::dense::{PivotedLdlt, Side, SolveError};

use crate::{COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii};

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

/// Solve `A * X = B` in place for `UPLO = 'L'` in LAPACK `DSYTRF_ROOK` `(A, IPIV)` format.
fn solve_rook_lower_in_place(
    a: gemmstone::MatrixView<'_, f64>,
    ipiv: &[i32],
    mut b: gemmstone::MatrixViewMut<'_, f64>,
) {
    let n = a.nrows();
    let nrhs = b.ncols();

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

/// Solve `A * X = B` in place for `UPLO = 'U'` in LAPACK `DSYTRF_ROOK` `(A, IPIV)` format.
fn solve_rook_upper_in_place(
    a: gemmstone::MatrixView<'_, f64>,
    ipiv: &[i32],
    mut b: gemmstone::MatrixViewMut<'_, f64>,
) {
    let n = a.nrows();
    let nrhs = b.ncols();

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

/// Solve `A * X = B` in place using LAPACK `DSYTRF_ROOK` `(A, IPIV)` format.
fn solve_rook_in_place(
    side: Side,
    a: gemmstone::MatrixView<'_, f64>,
    ipiv: &[i32],
    b: gemmstone::MatrixViewMut<'_, f64>,
) {
    if a.nrows() == 0 || b.ncols() == 0 {
        return;
    }

    match side {
        Side::Lower => solve_rook_lower_in_place(a, ipiv, b),
        Side::Upper => solve_rook_upper_in_place(a, ipiv, b),
    }
}

// --- Exported Fortran ABI symbols ---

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
