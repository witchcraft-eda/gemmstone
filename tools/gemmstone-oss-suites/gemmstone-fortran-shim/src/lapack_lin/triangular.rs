use std::ffi::c_char;
use std::sync::atomic::Ordering;

use gemmstone::dense::{ConjTrans, Diag, OpSide, Side, SolveError, trsm, trsm_scratch_req};
use gemmstone::{Complex, KernelScalar, MemBuffer, MemStack};

use crate::{
    COUNTERS, call_xerbla, col_major_view, col_major_view_mut, upper_ascii, with_executor,
};

struct TrtrsArgs<T> {
    name: &'static [u8],
    uplo: *const c_char,
    trans: *const c_char,
    diag: *const c_char,
    n: *const i32,
    nrhs: *const i32,
    a: *const T,
    lda: *const i32,
    b: *mut T,
    ldb: *const i32,
    info: *mut i32,
}

// ---------- xTRTRS ----------

unsafe fn trtrs_impl<T: KernelScalar>(args: TrtrsArgs<T>) {
    let uplo_ch = upper_ascii(args.uplo);
    let trans_ch = upper_ascii(args.trans);
    let diag_ch = upper_ascii(args.diag);
    let n = unsafe { *args.n };
    let nrhs = unsafe { *args.nrhs };
    let lda = unsafe { *args.lda };
    let ldb = unsafe { *args.ldb };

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
        unsafe { *args.info = info };
        call_xerbla(args.name, -info);
        return;
    }

    if n == 0 {
        unsafe { *args.info = 0 };
        return;
    }

    COUNTERS.trtrs_ours.fetch_add(1, Ordering::Relaxed);

    let nu = n as usize;
    let nr = nrhs as usize;
    let a = unsafe { col_major_view(args.a, nu, nu, lda as usize) };

    if diag == Diag::NonUnit {
        for i in 0..nu {
            if a[(i, i)] == T::ZERO {
                unsafe { *args.info = (i + 1) as i32 };
                return;
            }
        }
    }

    if nr == 0 {
        unsafe { *args.info = 0 };
        return;
    }

    let b = unsafe { col_major_view_mut(args.b, nu, nr, ldb as usize) };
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
        Ok(()) => unsafe { *args.info = 0 },
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { pivot })) => {
            unsafe { *args.info = (pivot + 1) as i32 };
        }
        Err(e) => {
            eprintln!("[BUG] trtrs/trsm failed (n={nu}, nrhs={nr}): {e:?}");
            unsafe { *args.info = 1 };
        }
    }
}

// --- Exported Fortran ABI symbols ---

macro_rules! export_trtrs {
    ($trtrs:ident, $n_trtrs:literal, $ty:ty) => {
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
            unsafe {
                trtrs_impl(TrtrsArgs {
                    name: $n_trtrs,
                    uplo,
                    trans,
                    diag,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                    info,
                });
            }
        }
    };
}

export_trtrs!(strtrs_, b"STRTRS", f32);
export_trtrs!(dtrtrs_, b"DTRTRS", f64);
export_trtrs!(ctrtrs_, b"CTRTRS", Complex<f32>);
export_trtrs!(ztrtrs_, b"ZTRTRS", Complex<f64>);
