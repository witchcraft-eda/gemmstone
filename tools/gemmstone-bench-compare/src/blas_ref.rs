//! Optional platform CBLAS reference bindings for GEMM comparison benchmarks.
//!
//! - On macOS with `--features accelerate`, links `Accelerate.framework` and dispatches
//!   `cblas_{s,d,c,z}gemm`.
//! - On Linux with `--features openblas`, links `libopenblas` and dispatches
//!   `cblas_{s,d,c,z}gemm`.
//! - When neither platform feature is active, compiles a zero-dependency, zero-`unsafe`
//!   no-op stub so `cargo clippy` and offline builds work on every host.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone::{Complex32, Complex64};

/// Return the active platform CBLAS backend name, or `None` when running without a
/// platform BLAS reference feature on the current OS.
#[inline]
pub fn backend_name() -> Option<&'static str> {
    imp::backend_name()
}

/// Return `true` when an optional platform CBLAS backend is linked and active.
#[inline]
pub fn is_available() -> bool {
    backend_name().is_some()
}

/// Compute row-major `C = A * B` (`m × k` times `k × n` into `m × n`) in `f32` via CBLAS.
///
/// Returns `Ok(true)` if executed via the platform BLAS backend, `Ok(false)` if no platform
/// BLAS backend is enabled, or `Err` on invalid dimensions or slice lengths.
///
/// # Errors
///
/// Returns an error string if dimensions overflow `c_int` or any input/output slice is too short.
pub fn gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) -> Result<bool, String> {
    imp::gemm_f32(m, n, k, a, b, c)
}

/// Compute row-major `C = A * B` (`m × k` times `k × n` into `m × n`) in `f64` via CBLAS.
///
/// Returns `Ok(true)` if executed via the platform BLAS backend, `Ok(false)` if no platform
/// BLAS backend is enabled, or `Err` on invalid dimensions or slice lengths.
///
/// # Errors
///
/// Returns an error string if dimensions overflow `c_int` or any input/output slice is too short.
pub fn gemm_f64(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) -> Result<bool, String> {
    imp::gemm_f64(m, n, k, a, b, c)
}

/// Compute row-major `C = A * B` (`m × k` times `k × n` into `m × n`) in [`Complex32`] via CBLAS.
///
/// Returns `Ok(true)` if executed via the platform BLAS backend, `Ok(false)` if no platform
/// BLAS backend is enabled, or `Err` on invalid dimensions or slice lengths.
///
/// # Errors
///
/// Returns an error string if dimensions overflow `c_int` or any input/output slice is too short.
pub fn gemm_c32(
    m: usize,
    n: usize,
    k: usize,
    a: &[Complex32],
    b: &[Complex32],
    c: &mut [Complex32],
) -> Result<bool, String> {
    imp::gemm_c32(m, n, k, a, b, c)
}

/// Compute row-major `C = A * B` (`m × k` times `k × n` into `m × n`) in [`Complex64`] via CBLAS.
///
/// Returns `Ok(true)` if executed via the platform BLAS backend, `Ok(false)` if no platform
/// BLAS backend is enabled, or `Err` on invalid dimensions or slice lengths.
///
/// # Errors
///
/// Returns an error string if dimensions overflow `c_int` or any input/output slice is too short.
pub fn gemm_c64(
    m: usize,
    n: usize,
    k: usize,
    a: &[Complex64],
    b: &[Complex64],
    c: &mut [Complex64],
) -> Result<bool, String> {
    imp::gemm_c64(m, n, k, a, b, c)
}

#[cfg(any(
    all(feature = "accelerate", target_os = "macos"),
    all(feature = "openblas", target_os = "linux")
))]
mod imp {
    use gemmstone::{Complex32, Complex64};
    use std::ffi::{c_int, c_void};

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;

    const _: () = {
        assert!(std::mem::size_of::<Complex32>() == 8);
        assert!(std::mem::align_of::<Complex32>() == 4);
        assert!(std::mem::offset_of!(Complex32, re) == 0);
        assert!(std::mem::offset_of!(Complex32, im) == 4);

        assert!(std::mem::size_of::<Complex64>() == 16);
        assert!(std::mem::align_of::<Complex64>() == 8);
        assert!(std::mem::offset_of!(Complex64, re) == 0);
        assert!(std::mem::offset_of!(Complex64, im) == 8);
    };

    #[cfg_attr(
        all(feature = "accelerate", target_os = "macos"),
        link(name = "Accelerate", kind = "framework")
    )]
    #[cfg_attr(
        all(feature = "openblas", target_os = "linux"),
        link(name = "openblas")
    )]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );

        fn cblas_dgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            b: *const f64,
            ldb: c_int,
            beta: f64,
            c: *mut f64,
            ldc: c_int,
        );

        fn cblas_cgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: *const c_void,
            a: *const c_void,
            lda: c_int,
            b: *const c_void,
            ldb: c_int,
            beta: *const c_void,
            c: *mut c_void,
            ldc: c_int,
        );

        fn cblas_zgemm(
            order: c_int,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: *const c_void,
            a: *const c_void,
            lda: c_int,
            b: *const c_void,
            ldb: c_int,
            beta: *const c_void,
            c: *mut c_void,
            ldc: c_int,
        );
    }

    pub(super) fn backend_name() -> Option<&'static str> {
        if cfg!(all(feature = "accelerate", target_os = "macos")) {
            Some("Apple Accelerate")
        } else {
            Some("OpenBLAS")
        }
    }

    fn validate_dims(
        m: usize,
        n: usize,
        k: usize,
        a_len: usize,
        b_len: usize,
        c_len: usize,
    ) -> Result<(c_int, c_int, c_int), String> {
        let need_a = m
            .checked_mul(k)
            .ok_or_else(|| "CBLAS matrix A dimension overflow".to_string())?;
        let need_b = k
            .checked_mul(n)
            .ok_or_else(|| "CBLAS matrix B dimension overflow".to_string())?;
        let need_c = m
            .checked_mul(n)
            .ok_or_else(|| "CBLAS matrix C dimension overflow".to_string())?;

        if a_len < need_a || b_len < need_b || c_len < need_c {
            return Err(format!(
                "CBLAS slice length too small for ({m}, {n}, {k}): got ({a_len}, {b_len}, {c_len})"
            ));
        }

        let mi = c_int::try_from(m).map_err(|_| format!("CBLAS m={m} exceeds c_int"))?;
        let ni = c_int::try_from(n).map_err(|_| format!("CBLAS n={n} exceeds c_int"))?;
        let ki = c_int::try_from(k).map_err(|_| format!("CBLAS k={k} exceeds c_int"))?;

        Ok((mi, ni, ki))
    }

    pub(super) fn gemm_f32(
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) -> Result<bool, String> {
        let (mi, ni, ki) = validate_dims(m, n, k, a.len(), b.len(), c.len())?;

        if m == 0 || n == 0 {
            return Ok(true);
        }

        if k == 0 {
            c[..m * n].fill(0.0);
            return Ok(true);
        }

        // SAFETY: `validate_dims` guarantees `m`, `n`, `k` are positive `c_int` values and
        // `a`, `b`, `c` have at least `m*k`, `k*n`, `m*n` elements respectively. Row-major
        // leading dimensions are `lda = k`, `ldb = n`, `ldc = n` (all `>= 1`), and `c` is
        // exclusively borrowed (`&mut`) with no aliasing against `a` or `b`.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                mi,
                ni,
                ki,
                1.0_f32,
                a.as_ptr(),
                ki,
                b.as_ptr(),
                ni,
                0.0_f32,
                c.as_mut_ptr(),
                ni,
            );
        }

        Ok(true)
    }

    pub(super) fn gemm_f64(
        m: usize,
        n: usize,
        k: usize,
        a: &[f64],
        b: &[f64],
        c: &mut [f64],
    ) -> Result<bool, String> {
        let (mi, ni, ki) = validate_dims(m, n, k, a.len(), b.len(), c.len())?;

        if m == 0 || n == 0 {
            return Ok(true);
        }

        if k == 0 {
            c[..m * n].fill(0.0);
            return Ok(true);
        }

        // SAFETY: `validate_dims` guarantees `m`, `n`, `k` are positive `c_int` values and
        // `a`, `b`, `c` have at least `m*k`, `k*n`, `m*n` elements respectively. Row-major
        // leading dimensions are `lda = k`, `ldb = n`, `ldc = n` (all `>= 1`), and `c` is
        // exclusively borrowed (`&mut`) with no aliasing against `a` or `b`.
        unsafe {
            cblas_dgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                mi,
                ni,
                ki,
                1.0_f64,
                a.as_ptr(),
                ki,
                b.as_ptr(),
                ni,
                0.0_f64,
                c.as_mut_ptr(),
                ni,
            );
        }

        Ok(true)
    }

    pub(super) fn gemm_c32(
        m: usize,
        n: usize,
        k: usize,
        a: &[Complex32],
        b: &[Complex32],
        c: &mut [Complex32],
    ) -> Result<bool, String> {
        let (mi, ni, ki) = validate_dims(m, n, k, a.len(), b.len(), c.len())?;

        if m == 0 || n == 0 {
            return Ok(true);
        }

        if k == 0 {
            c[..m * n].fill(Complex32::new(0.0, 0.0));
            return Ok(true);
        }

        let alpha = Complex32::new(1.0, 0.0);
        let beta = Complex32::new(0.0, 0.0);

        // SAFETY: Compile-time assertions verify `Complex32` is `#[repr(C)]` `[f32; 2]` matching
        // CBLAS interleaved complex layout. `validate_dims` guarantees `m`, `n`, `k` are positive
        // `c_int` values and slice lengths cover `m*k`, `k*n`, `m*n` complex elements. `alpha`
        // and `beta` are valid initialized stack scalars and `c` does not alias `a` or `b`.
        unsafe {
            cblas_cgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                mi,
                ni,
                ki,
                (&raw const alpha).cast::<c_void>(),
                a.as_ptr().cast::<c_void>(),
                ki,
                b.as_ptr().cast::<c_void>(),
                ni,
                (&raw const beta).cast::<c_void>(),
                c.as_mut_ptr().cast::<c_void>(),
                ni,
            );
        }

        Ok(true)
    }

    pub(super) fn gemm_c64(
        m: usize,
        n: usize,
        k: usize,
        a: &[Complex64],
        b: &[Complex64],
        c: &mut [Complex64],
    ) -> Result<bool, String> {
        let (mi, ni, ki) = validate_dims(m, n, k, a.len(), b.len(), c.len())?;

        if m == 0 || n == 0 {
            return Ok(true);
        }

        if k == 0 {
            c[..m * n].fill(Complex64::new(0.0, 0.0));
            return Ok(true);
        }

        let alpha = Complex64::new(1.0, 0.0);
        let beta = Complex64::new(0.0, 0.0);

        // SAFETY: Compile-time assertions verify `Complex64` is `#[repr(C)]` `[f64; 2]` matching
        // CBLAS interleaved complex layout. `validate_dims` guarantees `m`, `n`, `k` are positive
        // `c_int` values and slice lengths cover `m*k`, `k*n`, `m*n` complex elements. `alpha`
        // and `beta` are valid initialized stack scalars and `c` does not alias `a` or `b`.
        unsafe {
            cblas_zgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                mi,
                ni,
                ki,
                (&raw const alpha).cast::<c_void>(),
                a.as_ptr().cast::<c_void>(),
                ki,
                b.as_ptr().cast::<c_void>(),
                ni,
                (&raw const beta).cast::<c_void>(),
                c.as_mut_ptr().cast::<c_void>(),
                ni,
            );
        }

        Ok(true)
    }
}

#[cfg(not(any(
    all(feature = "accelerate", target_os = "macos"),
    all(feature = "openblas", target_os = "linux")
)))]
mod imp {
    use gemmstone::{Complex32, Complex64};

    pub(super) fn backend_name() -> Option<&'static str> {
        None
    }

    pub(super) fn gemm_f32(
        _m: usize,
        _n: usize,
        _k: usize,
        _a: &[f32],
        _b: &[f32],
        _c: &mut [f32],
    ) -> Result<bool, String> {
        Ok(false)
    }

    pub(super) fn gemm_f64(
        _m: usize,
        _n: usize,
        _k: usize,
        _a: &[f64],
        _b: &[f64],
        _c: &mut [f64],
    ) -> Result<bool, String> {
        Ok(false)
    }

    pub(super) fn gemm_c32(
        _m: usize,
        _n: usize,
        _k: usize,
        _a: &[Complex32],
        _b: &[Complex32],
        _c: &mut [Complex32],
    ) -> Result<bool, String> {
        Ok(false)
    }

    pub(super) fn gemm_c64(
        _m: usize,
        _n: usize,
        _k: usize,
        _a: &[Complex64],
        _b: &[Complex64],
        _c: &mut [Complex64],
    ) -> Result<bool, String> {
        Ok(false)
    }
}
