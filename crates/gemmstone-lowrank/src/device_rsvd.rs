//! Device-resident Randomized Singular Value Decomposition ([`DeviceRandomizedSvd`]) executing
//! Halko–Martinsson–Tropp Algorithm 4.4 directly over [`DeviceVectorSpace<T>`] and
//! [`DeviceLinOp<T, S>`] with zero full-matrix host↔device roundtrips.
//!
//! Only the small `l × l` projected factor (`l = target_rank + oversampling`) is SVD-factored on
//! the host; range finding, stabilized subspace power iterations, two-pass DGKS basis
//! orthonormalization, and final singular-vector assembly all execute on device.
#![forbid(unsafe_code)]

use crate::rng::DeterministicRng;
use crate::rsvd::{RandomizedSvd, RsvdOptions};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, DeviceLinOp, DeviceVectorSpace, Float, KernelScalar, Magnitude,
    One, SolveError, Zero,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_matrix::Mat;

const DEVICE_RSVD_CHUNK: usize = 64;

fn rsvd_dot_many_chunked<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    count: usize,
    y: &S::Vec,
    out: &mut [T],
    scratch: &mut S::Scratch,
) -> Result<(), SolveError> {
    if count == 0 {
        return Ok(());
    }

    let first = &basis[0];
    let mut offset = 0usize;

    while offset < count {
        let len = (count - offset).min(DEVICE_RSVD_CHUNK);
        let mut refs = [first; DEVICE_RSVD_CHUNK];

        for (k, slot) in refs.iter_mut().take(len).enumerate() {
            *slot = &basis[offset + k];
        }

        space.dot_many(&refs[..len], y, &mut out[offset..offset + len], scratch)?;
        offset += len;
    }

    Ok(())
}

fn rsvd_gemv_basis_chunked<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    count: usize,
    coeffs: &[T],
    beta: T,
    y: &mut S::Vec,
    scratch: &mut S::Scratch,
) -> Result<(), SolveError> {
    if count == 0 {
        if beta == T::ZERO {
            space.zero(y)?;
        } else if beta != T::ONE {
            space.scale(beta, y)?;
        }

        return Ok(());
    }

    let first = &basis[0];
    let mut offset = 0usize;

    while offset < count {
        let len = (count - offset).min(DEVICE_RSVD_CHUNK);
        let mut refs = [first; DEVICE_RSVD_CHUNK];

        for (k, slot) in refs.iter_mut().take(len).enumerate() {
            *slot = &basis[offset + k];
        }

        let chunk_beta = if offset == 0 { beta } else { T::ONE };
        space.gemv_basis(
            &refs[..len],
            &coeffs[offset..offset + len],
            chunk_beta,
            y,
            scratch,
        )?;
        offset += len;
    }

    Ok(())
}

fn rsvd_gemv_basis_sub_chunked<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    basis: &[S::Vec],
    count: usize,
    coeffs: &[T],
    y: &mut S::Vec,
    scratch: &mut S::Scratch,
) -> Result<(), SolveError> {
    if count == 0 {
        return Ok(());
    }

    let first = &basis[0];
    let mut offset = 0usize;

    while offset < count {
        let len = (count - offset).min(DEVICE_RSVD_CHUNK);
        let mut refs = [first; DEVICE_RSVD_CHUNK];
        let mut neg = [T::ZERO; DEVICE_RSVD_CHUNK];

        for k in 0..len {
            refs[k] = &basis[offset + k];
            neg[k] = -coeffs[offset + k];
        }

        space.gemv_basis(&refs[..len], &neg[..len], T::ONE, y, scratch)?;
        offset += len;
    }

    Ok(())
}

/// Orthonormalize `vecs[0..l]` in place directly on device via two-pass DGKS Gram–Schmidt,
/// optionally writing the `l × l` upper-triangular `R` factor (`vecs_in = Q * R`) into `r_out`.
fn device_thin_qr_in_place<T: KernelScalar, S: DeviceVectorSpace<T> + ?Sized>(
    space: &S,
    vecs: &mut [S::Vec],
    mut r_out: Option<&mut Mat<T>>,
    scratch: &mut S::Scratch,
) -> Result<usize, SolveError> {
    let l = vecs.len();

    if l == 0 {
        return Ok(0);
    }

    let mut proj = vec![T::ZERO; l];
    let mut dh = vec![T::ZERO; l];
    let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let mut rank = 0usize;

    for col in 0..l {
        space.check_cancelled()?;

        let (prev, rest) = vecs.split_at_mut(col);
        let cur = &mut rest[0];
        let init_norm = space.norm2(cur, scratch)?;

        if !init_norm.is_finite() {
            return Err(SolveError::NonFinite);
        }

        proj[..col].fill(T::ZERO);

        if col > 0 && init_norm > T::Real::ZERO {
            let mut cur_norm = init_norm;

            for pass in 0..2 {
                rsvd_dot_many_chunked(space, prev, col, cur, &mut dh[..col], scratch)?;

                for &v in &dh[..col] {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                }

                if pass == 0 {
                    proj[..col].copy_from_slice(&dh[..col]);
                } else {
                    for (slot, &d) in proj[..col].iter_mut().zip(&dh[..col]) {
                        *slot += d;
                    }
                }

                rsvd_gemv_basis_sub_chunked(space, prev, col, &dh[..col], cur, scratch)?;
                let rem = space.norm2(cur, scratch)?;

                if !rem.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if pass == 0 && rem >= dgks_eta * cur_norm {
                    break;
                }

                cur_norm = rem;
            }
        }

        let r_jj = space.norm2(cur, scratch)?;

        if !r_jj.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if let Some(ref mut r_mat) = r_out {
            for (row, &val) in proj[..col].iter().enumerate() {
                r_mat[(row, col)] = val;
            }

            r_mat[(col, col)] = T::from_real(r_jj);
        }

        if r_jj > T::Real::EPSILON * init_norm.max(T::Real::ONE) * T::Real::from_f64(4.0) {
            let inv = KernelScalar::div_fast(T::Real::ONE, r_jj);
            space.scale(T::from_real(inv), cur)?;
            rank += 1;
        } else {
            space.zero(cur)?;
        }
    }

    Ok(rank)
}

/// Host `(U, singular_values, Vᴴ)` factor tuple downloaded from [`DeviceRandomizedSvd`].
pub type DownloadedSvdFactors<T> = (Mat<T>, Vec<<T as Magnitude>::Real>, Mat<T>);

/// Device-resident truncated Randomized SVD `A ≈ U * diag(σ) * Vᴴ` keeping left singular vectors
/// `U` and right singular vectors `V` resident on the target device (`CPU`, `Metal`, or `HIP`).
pub struct DeviceRandomizedSvd<T: KernelScalar, VU, VV = VU> {
    nrows: usize,
    ncols: usize,
    u_vecs: Vec<VU>,
    singular_values: Vec<T::Real>,
    v_vecs: Vec<VV>,
}

impl<T: KernelScalar, VU, VV> DeviceRandomizedSvd<T, VU, VV> {
    /// Number of rows `m` of the approximated operator.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` of the approximated operator.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Retained rank `k`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.singular_values.len()
    }

    /// Retained non-negative singular values in descending order (`len = k`).
    #[inline]
    pub fn singular_values(&self) -> &[T::Real] {
        &self.singular_values
    }

    /// Device-resident left singular vectors `u_0, ..., u_{k-1}` (orthonormal in `row_space`).
    #[inline]
    pub fn u_vecs(&self) -> &[VU] {
        &self.u_vecs
    }

    /// Device-resident right singular vectors `v_0, ..., v_{k-1}` (orthonormal in `col_space`,
    /// where `A ≈ sum_i sigma_i * u_i * v_i^H`).
    #[inline]
    pub fn v_vecs(&self) -> &[VV] {
        &self.v_vecs
    }

    /// Download `U` (`m × k`) and `Vᴴ` (`k × n`) to host matrices as a standard
    /// `(U, singular_values, Vᴴ)` tuple.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if downloading any vector or allocating host matrices fails.
    pub fn download_factors<SU, SV>(
        &self,
        row_space: &SU,
        col_space: &SV,
    ) -> Result<DownloadedSvdFactors<T>, SolveError>
    where
        SU: DeviceVectorSpace<T, Vec = VU> + ?Sized,
        SV: DeviceVectorSpace<T, Vec = VV> + ?Sized,
    {
        let m = self.nrows;
        let n = self.ncols;
        let k = self.rank();
        let mut u = Mat::try_zeros(m, k)?;
        let mut vt = Mat::try_zeros(k, n)?;
        let mut host_u = vec![T::ZERO; m];
        let mut host_v = vec![T::ZERO; n];

        for j in 0..k {
            row_space.download(&self.u_vecs[j], &mut host_u)?;
            col_space.download(&self.v_vecs[j], &mut host_v)?;

            for (r, &val) in host_u.iter().enumerate() {
                u[(r, j)] = val;
            }

            for (c, &val) in host_v.iter().enumerate() {
                vt[(j, c)] = val.conj();
            }
        }

        Ok((u, self.singular_values.clone(), vt))
    }

    /// Reconstruct the dense low-rank approximation `U * diag(σ) * Vᴴ` on the host.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if downloading vectors or matrix allocation fails.
    pub fn reconstruct_host<SU, SV>(
        &self,
        row_space: &SU,
        col_space: &SV,
    ) -> Result<Mat<T>, SolveError>
    where
        SU: DeviceVectorSpace<T, Vec = VU> + ?Sized,
        SV: DeviceVectorSpace<T, Vec = VV> + ?Sized,
    {
        let (u, sv, vt) = self.download_factors(row_space, col_space)?;
        let m = self.nrows;
        let n = self.ncols;
        let k = sv.len();

        if m == 0 || n == 0 || k == 0 {
            return Ok(Mat::try_zeros(m, n)?);
        }

        let u_scaled = Mat::try_from_fn(m, k, |r, c| u[(r, c)].scale(sv[c]))?;
        crate::util::gemm_alloc(
            u_scaled.view(),
            ConjTrans::NoTrans,
            vt.view(),
            ConjTrans::NoTrans,
            T::ONE,
        )
    }
}

impl<T: KernelScalar, V> DeviceRandomizedSvd<T, V, V> {
    /// Compute the device-resident randomized SVD of a square [`DeviceLinOp<T, S>`] supporting
    /// `NoTrans` and `ConjTrans` (for symmetric/Hermitian operators, `apply_trans_device` may
    /// simply delegate `ConjTrans` to `apply_device`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `opts` are invalid, `op` is non-square or mismatched with
    /// `space.dim()`, `op` rejects `ConjTrans`, or any device allocation / kernel / small SVD
    /// fails.
    pub fn compute_device<S, A>(space: &S, op: &A, opts: RsvdOptions) -> Result<Self, SolveError>
    where
        S: DeviceVectorSpace<T, Vec = V> + ?Sized,
        A: DeviceLinOp<T, S> + ?Sized,
    {
        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        if op.nrows() != space.dim() {
            return Err(SolveError::DimensionMismatch {
                expected: (space.dim(), space.dim()),
                actual: (op.nrows(), op.ncols()),
            });
        }

        Self::compute_rectangular_device(
            space,
            space,
            |s_in, s_out, x, y, sc_out| {
                let _ = s_in;
                op.apply_device(s_out, x, y, Accum::Replace, T::ONE, sc_out)
            },
            |s_in, s_out, x, y, sc_out| {
                let _ = s_in;
                op.apply_trans_device(
                    s_out,
                    ConjTrans::ConjTrans,
                    x,
                    y,
                    Accum::Replace,
                    T::ONE,
                    sc_out,
                )
            },
            opts,
        )
    }
}

impl<T: KernelScalar, VU, VV> DeviceRandomizedSvd<T, VU, VV> {
    /// Compute the device-resident randomized SVD of a rectangular `m × n` linear operator given
    /// forward (`y = A x`) and adjoint (`z = Aᴴ y`) device closures over `row_space` (`dim == m`)
    /// and `col_space` (`dim == n`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `opts.tolerance` is invalid, execution is cancelled, any device
    /// allocation or operator callback fails, or the small `l × l` host SVD fails.
    pub fn compute_rectangular_device<SU, SV, Fwd, Adj>(
        row_space: &SU,
        col_space: &SV,
        mut apply_fwd: Fwd,
        mut apply_adj: Adj,
        opts: RsvdOptions,
    ) -> Result<Self, SolveError>
    where
        SU: DeviceVectorSpace<T, Vec = VU> + ?Sized,
        SV: DeviceVectorSpace<T, Vec = VV> + ?Sized,
        Fwd: FnMut(&SV, &SU, &VV, &mut VU, &mut SU::Scratch) -> Result<(), SolveError>,
        Adj: FnMut(&SU, &SV, &VU, &mut VV, &mut SV::Scratch) -> Result<(), SolveError>,
    {
        if let Some(tol) = opts.tolerance {
            crate::util::validate_tol("tolerance", tol)?;
        }

        row_space.check_cancelled()?;
        col_space.check_cancelled()?;

        let m = row_space.dim();
        let n = col_space.dim();
        let min_dim = m.min(n);

        if min_dim == 0 || opts.target_rank == 0 {
            return Ok(Self {
                nrows: m,
                ncols: n,
                u_vecs: Vec::new(),
                singular_values: Vec::new(),
                v_vecs: Vec::new(),
            });
        }

        let sketch_cols = opts
            .target_rank
            .saturating_add(opts.oversampling)
            .min(min_dim);

        let mut row_scratch = row_space.alloc_scratch()?;
        let mut col_scratch = col_space.alloc_scratch()?;

        // 1. Upload deterministic Gaussian test matrix Omega (n × l) once to device.
        let mut rng = DeterministicRng::new(opts.seed);
        let omega_host = rng.gaussian_matrix::<T>(n, sketch_cols)?;
        let mut omega_dev = Vec::with_capacity(sketch_cols);
        let mut host_col = vec![T::ZERO; n];

        for c in 0..sketch_cols {
            for (r, slot) in host_col.iter_mut().enumerate() {
                *slot = omega_host[(r, c)];
            }

            let mut v_dev = col_space.alloc_zero()?;
            col_space.upload(&host_col, &mut v_dev)?;
            omega_dev.push(v_dev);
        }

        // 2. Range finder: Y = A * Omega on device, then thin QR on device -> Q.
        let mut q_dev = Vec::with_capacity(sketch_cols);

        for omega_c in &omega_dev {
            let mut y_c = row_space.alloc_zero()?;
            apply_fwd(col_space, row_space, omega_c, &mut y_c, &mut row_scratch)?;
            q_dev.push(y_c);
        }

        let _ = device_thin_qr_in_place(row_space, &mut q_dev, None, &mut row_scratch)?;

        // 3. Stabilized subspace power iterations directly on device.
        let mut z_dev = omega_dev;

        for _ in 0..opts.power_iters {
            row_space.check_cancelled()?;

            for (q_c, z_c) in q_dev.iter().zip(z_dev.iter_mut()) {
                apply_adj(row_space, col_space, q_c, z_c, &mut col_scratch)?;
            }

            let _ = device_thin_qr_in_place(col_space, &mut z_dev, None, &mut col_scratch)?;

            for (z_c, q_c) in z_dev.iter().zip(q_dev.iter_mut()) {
                apply_fwd(col_space, row_space, z_c, q_c, &mut row_scratch)?;
            }

            let _ = device_thin_qr_in_place(row_space, &mut q_dev, None, &mut row_scratch)?;
        }

        // 4. Form B = Aᴴ Q directly on device (`n × l`), then thin QR on device: B = P * R_b.
        //    Only the tiny `l × l` matrix `M = R_bᴴ` is factored on the host!
        let mut p_dev = z_dev;

        for (q_c, p_c) in q_dev.iter().zip(p_dev.iter_mut()) {
            apply_adj(row_space, col_space, q_c, p_c, &mut col_scratch)?;
        }

        let mut r_b = Mat::try_zeros(sketch_cols, sketch_cols)?;
        let _ = device_thin_qr_in_place(col_space, &mut p_dev, Some(&mut r_b), &mut col_scratch)?;

        // M = R_bᴴ (`l × l`).
        let m_small = Mat::try_from_fn(sketch_cols, sketch_cols, |r, c| r_b[(c, r)].conj())?;
        let svd = Svd::new(m_small.view(), SvdJob::Thin)?;
        let sv = svd.singular_values();
        let k_max = opts.target_rank.min(sv.len());

        let rank = if let Some(tol) = opts.tolerance {
            if k_max == 0 || sv[0] <= T::Real::ZERO {
                0
            } else {
                let thresh = T::Real::from_f64(tol) * sv[0];
                let mut kept = 0usize;

                for &s in &sv[..k_max] {
                    if s > thresh {
                        kept += 1;
                    } else {
                        break;
                    }
                }

                kept.max(1)
            }
        } else {
            k_max
        };

        if rank == 0 {
            return Ok(Self {
                nrows: m,
                ncols: n,
                u_vecs: Vec::new(),
                singular_values: Vec::new(),
                v_vecs: Vec::new(),
            });
        }

        // 5. Assemble U_r = Q * U_m[:, r] and V_r = P * conj(V_m^H[r, :])^T directly on device.
        let mut u_vecs = Vec::with_capacity(rank);
        let mut v_vecs = Vec::with_capacity(rank);
        let mut u_coeffs = vec![T::ZERO; sketch_cols];
        let mut v_coeffs = vec![T::ZERO; sketch_cols];

        for r in 0..rank {
            for j in 0..sketch_cols {
                u_coeffs[j] = svd.u()[(j, r)];
                v_coeffs[j] = svd.vh()[(r, j)].conj();
            }

            let mut u_r = row_space.alloc_zero()?;
            rsvd_gemv_basis_chunked(
                row_space,
                &q_dev,
                sketch_cols,
                &u_coeffs,
                T::ZERO,
                &mut u_r,
                &mut row_scratch,
            )?;
            u_vecs.push(u_r);

            let mut v_r = col_space.alloc_zero()?;
            rsvd_gemv_basis_chunked(
                col_space,
                &p_dev,
                sketch_cols,
                &v_coeffs,
                T::ZERO,
                &mut v_r,
                &mut col_scratch,
            )?;
            v_vecs.push(v_r);
        }

        Ok(Self {
            nrows: m,
            ncols: n,
            u_vecs,
            singular_values: sv[..rank].to_vec(),
            v_vecs,
        })
    }

    /// Reference helper comparing against host [`RandomizedSvd`] when `T` and factors are downloaded.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::reconstruct_host`].
    pub fn to_host_rsvd<SU, SV>(
        &self,
        row_space: &SU,
        col_space: &SV,
    ) -> Result<RandomizedSvd<T>, SolveError>
    where
        SU: DeviceVectorSpace<T, Vec = VU> + ?Sized,
        SV: DeviceVectorSpace<T, Vec = VV> + ?Sized,
    {
        let approx = self.reconstruct_host(row_space, col_space)?;
        RandomizedSvd::compute(
            approx.view(),
            RsvdOptions::new(self.rank())
                .with_oversampling(0)
                .with_power_iters(0),
        )
    }
}

/// Convenience function computing a device-resident rank-`rank` randomized SVD of a square
/// [`DeviceLinOp<T, S>`] with default [`RsvdOptions`].
///
/// # Errors
///
/// Propagates [`SolveError`] from [`DeviceRandomizedSvd::compute_device`].
pub fn device_rsvd<T, S, A>(
    space: &S,
    op: &A,
    rank: usize,
) -> Result<DeviceRandomizedSvd<T, S::Vec>, SolveError>
where
    T: KernelScalar,
    S: DeviceVectorSpace<T> + ?Sized,
    A: DeviceLinOp<T, S> + ?Sized,
{
    DeviceRandomizedSvd::compute_device(space, op, RsvdOptions::new(rank))
}

/// Convenience function computing a device-resident randomized SVD of a square
/// [`DeviceLinOp<T, S>`] with explicit [`RsvdOptions`].
///
/// # Errors
///
/// Propagates [`SolveError`] from [`DeviceRandomizedSvd::compute_device`].
pub fn device_rsvd_with_options<T, S, A>(
    space: &S,
    op: &A,
    opts: RsvdOptions,
) -> Result<DeviceRandomizedSvd<T, S::Vec>, SolveError>
where
    T: KernelScalar,
    S: DeviceVectorSpace<T> + ?Sized,
    A: DeviceLinOp<T, S> + ?Sized,
{
    DeviceRandomizedSvd::compute_device(space, op, opts)
}
