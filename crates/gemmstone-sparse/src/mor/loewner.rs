//! Data-driven Mayo–Antoulas Loewner matrix interpolation (`LoewnerMor`).
//!
//! Constructs a compact minimal-order descriptor state-space realization
//! $$H_r(s) = C_r (s E_r - A_r)^{-1} B_r$$
//! directly from multi-port complex frequency-response samples $\{(s_k, H(s_k))\}$ using the
//! Loewner and shifted Loewner matrix pencils $(\mathbb{L}, \mathbb{L}_s)$ and SVD rank
//! truncation.
#![forbid(unsafe_code)]

use super::{
    PsdShift, check_dense_finite, is_hermitian_matrix_psd, mat_frobenius_norm,
    solve_small_complex_lu,
};
use gemmstone_core::{
    Arithmetic, Complex, Executor, KernelReal, KernelScalar, Magnitude, MatrixView, MemBuffer,
    SolveError, checked_div_field,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_matrix::Mat;

/// A single complex frequency-response sample `(s, H(s))` for [`loewner_interpolate`].
#[derive(Clone, Debug, PartialEq)]
pub struct LoewnerSample<R: KernelReal> {
    /// Complex interpolation frequency `s` (e.g. $s = j \omega$).
    pub s: Complex<R>,
    /// Multi-port transfer matrix $H(s)$ (`p × m`, where `p` = outputs, `m` = inputs).
    pub h: Mat<Complex<R>>,
}

impl<R: KernelReal> LoewnerSample<R> {
    /// Construct a multi-port Loewner frequency sample `(s, h)`.
    #[inline]
    pub fn new(s: Complex<R>, h: Mat<Complex<R>>) -> Self {
        Self { s, h }
    }

    /// Construct a scalar (`1 × 1`) Loewner frequency sample `(s, val)`.
    #[inline]
    pub fn scalar(s: Complex<R>, val: Complex<R>) -> Self
    where
        Complex<R>: KernelScalar<Real = R>,
    {
        let mut h = Mat::zeros(1, 1);
        h[(0, 0)] = val;
        Self { s, h }
    }
}

/// Configuration for [`loewner_interpolate`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoewnerOptions {
    /// Optional explicit upper bound on the extracted reduced order `r`.
    pub max_order: Option<usize>,
    /// Relative singular-value truncation threshold on the normalized Loewner pencils
    /// $[\hat{\mathbb{L}}, \hat{\mathbb{L}}_s]$ and $[\hat{\mathbb{L}}; \hat{\mathbb{L}}_s]$
    /// (default `1e-10`).
    pub svd_tol: f64,
    /// When `true`, enforces a purely real state-space realization `(E_r, A_r, B_r, C_r)` via the
    /// exact unitary $J$ transform on complex-conjugate sample pairs (default `false`).
    pub enforce_real_state_space: bool,
}

impl Default for LoewnerOptions {
    fn default() -> Self {
        Self {
            max_order: None,
            svd_tol: 1e-10,
            enforce_real_state_space: false,
        }
    }
}

impl LoewnerOptions {
    /// Return a copy with explicit maximum reduced order `max_order`.
    #[inline]
    pub fn with_max_order(mut self, max_order: Option<usize>) -> Self {
        self.max_order = max_order;
        self
    }

    /// Return a copy with relative singular-value truncation threshold `svd_tol`.
    #[inline]
    pub fn with_svd_tol(mut self, svd_tol: f64) -> Self {
        self.svd_tol = svd_tol;
        self
    }

    /// Return a copy enabling or disabling real state-space enforcement via the unitary $J$
    /// transform.
    #[inline]
    pub fn with_enforce_real_state_space(mut self, enable: bool) -> Self {
        self.enforce_real_state_space = enable;
        self
    }

    fn validate(&self) -> Result<(), SolveError> {
        if !self.svd_tol.is_finite() || self.svd_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "svd_tol",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }
}

/// Descriptor state-space macromodel $H_r(s) = C_r (s E_r - A_r)^{-1} B_r$ produced by
/// [`loewner_interpolate`].
#[derive(Clone, Debug, PartialEq)]
pub struct LoewnerModel<R: KernelReal>
where
    Complex<R>: KernelScalar<Real = R>,
{
    e_red: Mat<Complex<R>>,
    a_red: Mat<Complex<R>>,
    b_red: Mat<Complex<R>>,
    c_red: Mat<Complex<R>>,
    singular_values: Vec<R>,
    num_outputs: usize,
    num_inputs: usize,
}

impl<R: KernelReal> LoewnerModel<R>
where
    Complex<R>: KernelScalar<Real = R>,
{
    /// Extracted descriptor state dimension (McMillan degree) `r`.
    #[inline]
    pub fn order(&self) -> usize {
        self.e_red.nrows()
    }

    /// Number of transfer-matrix output rows `p`.
    #[inline]
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Number of transfer-matrix input columns `m`.
    #[inline]
    pub fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Singular values of the frequency-normalized Loewner pencil $[\hat{\mathbb{L}}, \hat{\mathbb{L}}_s]$
    /// in descending order.
    #[inline]
    pub fn singular_values(&self) -> &[R] {
        &self.singular_values
    }

    /// Reduced descriptor matrix $E_r = -Y_r^H \mathbb{L} X_r$ (`r × r`).
    #[inline]
    pub fn e_red(&self) -> MatrixView<'_, Complex<R>> {
        self.e_red.view()
    }

    /// Reduced state matrix $A_r = -Y_r^H \mathbb{L}_s X_r$ (`r × r`).
    #[inline]
    pub fn a_red(&self) -> MatrixView<'_, Complex<R>> {
        self.a_red.view()
    }

    /// Reduced input matrix $B_r = Y_r^H V$ (`r × m`).
    #[inline]
    pub fn b_red(&self) -> MatrixView<'_, Complex<R>> {
        self.b_red.view()
    }

    /// Reduced output matrix $C_r = W X_r$ (`p × r`).
    #[inline]
    pub fn c_red(&self) -> MatrixView<'_, Complex<R>> {
        self.c_red.view()
    }

    /// Evaluate the interpolated transfer matrix $H_r(s) = C_r (s E_r - A_r)^{-1} B_r$ (`p × m`)
    /// at complex frequency `s`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `s` or any reduced entry is non-finite,
    /// [`SolveError::singular`] if $s E_r - A_r$ is singular at `s`, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn eval_freq(&self, s: Complex<R>) -> Result<Mat<Complex<R>>, SolveError> {
        if !s.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let r = self.order();
        let p = self.num_outputs;
        let m = self.num_inputs;

        if r == 0 || p == 0 || m == 0 {
            return Ok(Mat::try_zeros(p, m)?);
        }

        let mut pencil = Mat::try_from_fn(r, r, |i, j| {
            Arithmetic::mul_add(s, self.e_red[(i, j)], -self.a_red[(i, j)])
        })?;
        let mut x = self.b_red.clone();

        solve_small_complex_lu(&mut pencil, &mut x)?;

        let mut h = Mat::try_zeros(p, m)?;

        for j in 0..m {
            for i in 0..p {
                let mut acc = Complex::ZERO;

                for k in 0..r {
                    acc = Arithmetic::mul_add(self.c_red[(i, k)], x[(k, j)], acc);
                }

                if !acc.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                h[(i, j)] = acc;
            }
        }

        Ok(h)
    }

    /// Check frequency-domain passivity $H_r(j\omega) + H_r(j\omega)^H \succeq -\text{tol} \cdot I$
    /// across all angular frequencies `omega` in `omegas`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tol` is negative or non-finite,
    /// [`SolveError::NonSquare`] if the transfer matrix is not square (`num_outputs != num_inputs`),
    /// [`SolveError::NonFinite`] if any `omega` is non-finite, or propagates any evaluation error
    /// from [`Self::eval_freq`].
    pub fn check_frequency_passivity(&self, omegas: &[R], tol: R) -> Result<bool, SolveError> {
        if !tol.is_finite() || tol < R::ZERO {
            return Err(SolveError::InvalidOption {
                name: "tol",
                requirement: "finite and nonnegative",
            });
        }

        if self.num_outputs != self.num_inputs {
            return Err(SolveError::NonSquare);
        }

        let p = self.num_outputs;

        for &omega in omegas {
            if !omega.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let h = self.eval_freq(Complex::from_cartesian(R::ZERO, omega))?;
            let herm = Mat::try_from_fn(p, p, |r, c| {
                if r == c {
                    let re = h[(r, r)].re;
                    Complex::from_cartesian(re + re, R::ZERO)
                } else {
                    h[(r, c)] + h[(c, r)].conj()
                }
            })?;

            if !is_hermitian_matrix_psd(herm, PsdShift::Absolute(tol)) {
                return Ok(false);
            }
        }

        Ok(true)
    }
}

/// Compute a balanced frequency normalization scale `sigma_s > 0` from the sample frequencies so
/// that `L_hat = sigma_s * L` and `Ls_hat = Ls` share comparable magnitude across mHz..THz bands.
fn frequency_scale<R: KernelReal>(samples: &[LoewnerSample<R>]) -> R {
    let mut min_nz = R::INFINITY;
    let mut max_abs = R::ZERO;

    for sample in samples {
        let a = sample.s.abs();

        if a > R::ZERO && a < min_nz {
            min_nz = a;
        }

        if a > max_abs {
            max_abs = a;
        }
    }

    if max_abs == R::ZERO {
        return R::ONE;
    }

    if min_nz.is_finite() {
        (min_nz * max_abs).sqrt().max(R::MIN_POSITIVE)
    } else {
        max_abs
    }
}

/// Compute the Loewner and shifted-Loewner entries for a `(mu, H(mu))` and `(lambda, H(lambda))`
/// pair using frequency-normalized `mu_hat = mu / scale`, `lambda_hat = lambda / scale`.
fn loewner_pair_entry<R: KernelReal>(
    mu_hat: Complex<R>,
    h_mu: Complex<R>,
    lam_hat: Complex<R>,
    h_lam: Complex<R>,
) -> Result<(Complex<R>, Complex<R>), SolveError>
where
    Complex<R>: KernelScalar<Real = R>,
{
    let denom = mu_hat - lam_hat;

    if denom.abs() == R::ZERO {
        return Err(SolveError::InvalidOption {
            name: "samples",
            requirement: "distinct sample frequencies",
        });
    }

    let l_val = checked_div_field(h_mu - h_lam, denom)?;
    let ls_num = Arithmetic::mul_add(mu_hat, h_mu, -(lam_hat * h_lam));
    let ls_val = checked_div_field(ls_num, denom)?;

    if !l_val.is_finite() || !ls_val.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok((l_val, ls_val))
}

/// Rank from descending singular values `sv` at relative tolerance `svd_tol` with optional cap.
fn effective_rank<R: KernelReal>(sv: &[R], svd_tol: f64) -> usize {
    let Some(&s0) = sv.first() else {
        return 0;
    };

    if s0 == R::ZERO || !s0.is_finite() {
        return 0;
    }

    let cutoff = R::from_f64(svd_tol) * s0;
    let mut rank = 0usize;

    for &si in sv {
        if si > cutoff {
            rank += 1;
        } else {
            break;
        }
    }

    rank
}

/// Compute thin SVD of `mat` (`m × n`) using `gemmstone_dense::Svd`.
fn compute_thin_svd<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Svd<T>, SolveError> {
    let req = Svd::<T>::compute_scratch_req(mat.nrows(), mat.ncols(), SvdJob::Thin, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    Svd::compute(mat, SvdJob::Thin, Executor::Seq, &mut buf)
}

/// Complex-valued Mayo–Antoulas Loewner realization with interleaved odd/even frequency partition.
fn loewner_interpolate_complex<R: KernelReal>(
    samples: &[LoewnerSample<R>],
    p: usize,
    m: usize,
    scale: R,
    options: LoewnerOptions,
) -> Result<LoewnerModel<R>, SolveError>
where
    Complex<R>: KernelScalar<Real = R>,
{
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|&a, &b| {
        samples[a]
            .s
            .im
            .to_f64()
            .total_cmp(&samples[b].s.im.to_f64())
            .then_with(|| {
                samples[a]
                    .s
                    .re
                    .to_f64()
                    .total_cmp(&samples[b].s.re.to_f64())
            })
    });

    // Reject duplicate sample frequencies cleanly.
    for win in order.windows(2) {
        if samples[win[0]].s == samples[win[1]].s {
            return Err(SolveError::InvalidOption {
                name: "samples",
                requirement: "distinct sample frequencies",
            });
        }
    }

    // Interleave left and right samples across the sorted frequency range.
    let mut left_idx = Vec::with_capacity(samples.len().div_ceil(2));
    let mut right_idx = Vec::with_capacity(samples.len() / 2);

    for (pos, &idx) in order.iter().enumerate() {
        if pos % 2 == 0 {
            left_idx.push(idx);
        } else {
            right_idx.push(idx);
        }
    }

    let q_pts = left_idx.len();
    let k_pts = right_idx.len();
    let n_l = q_pts * p;
    let n_r = k_pts * m;

    let scale_c = Complex::from_cartesian(scale, R::ZERO);
    let mut l_hat = Mat::<Complex<R>>::try_zeros(n_l, n_r)?;
    let mut ls_hat = Mat::<Complex<R>>::try_zeros(n_l, n_r)?;
    let mut v_mat = Mat::<Complex<R>>::try_zeros(n_l, m)?;
    let mut w_mat = Mat::<Complex<R>>::try_zeros(p, n_r)?;

    for (i, &li) in left_idx.iter().enumerate() {
        let mu = samples[li].s;
        let mu_hat = checked_div_field(mu, scale_c)?;
        let h_mu = &samples[li].h;

        for a in 0..p {
            for b in 0..m {
                v_mat[(i * p + a, b)] = h_mu[(a, b)];
            }
        }

        for (j, &rj) in right_idx.iter().enumerate() {
            let lam = samples[rj].s;
            let lam_hat = checked_div_field(lam, scale_c)?;
            let h_lam = &samples[rj].h;

            for a in 0..p {
                for b in 0..m {
                    let (lv, lsv) =
                        loewner_pair_entry(mu_hat, h_mu[(a, b)], lam_hat, h_lam[(a, b)])?;
                    l_hat[(i * p + a, j * m + b)] = lv;
                    ls_hat[(i * p + a, j * m + b)] = lsv;
                }
            }
        }
    }

    for (j, &rj) in right_idx.iter().enumerate() {
        let h_lam = &samples[rj].h;

        for a in 0..p {
            for b in 0..m {
                w_mat[(a, j * m + b)] = h_lam[(a, b)];
            }
        }
    }

    let pencil_horiz = Mat::hstack(&[l_hat.view(), ls_hat.view()])?;
    let pencil_vert = Mat::vstack(&[l_hat.view(), ls_hat.view()])?;

    let svd_left = compute_thin_svd(pencil_horiz.view())?;
    let svd_right = compute_thin_svd(pencil_vert.view())?;
    let sv_left = svd_left.singular_values().to_vec();

    let rank_l = effective_rank(&sv_left, options.svd_tol);
    let rank_r = effective_rank(svd_right.singular_values(), options.svd_tol);
    let mut r = rank_l.min(rank_r).min(n_l.min(n_r));

    if let Some(max_ord) = options.max_order {
        r = r.min(max_ord);
    }

    if r == 0 {
        return Ok(LoewnerModel {
            e_red: Mat::try_zeros(0, 0)?,
            a_red: Mat::try_zeros(0, 0)?,
            b_red: Mat::try_zeros(0, m)?,
            c_red: Mat::try_zeros(p, 0)?,
            singular_values: sv_left,
            num_outputs: p,
            num_inputs: m,
        });
    }

    let u_full = svd_left.u();
    let v_full = svd_right.v();
    let y_r = Mat::try_from_fn(n_l, r, |row, col| u_full[(row, col)])?;
    let x_r = Mat::try_from_fn(n_r, r, |row, col| v_full[(row, col)])?;

    // E_r = -Y_r^H L X_r = (-Y_r^H L_hat X_r) / scale
    // A_r = -Y_r^H L_s X_r
    // B_r = Y_r^H V, C_r = W X_r
    let mut l_x = Mat::<Complex<R>>::try_zeros(n_l, r)?;
    let mut ls_x = Mat::<Complex<R>>::try_zeros(n_l, r)?;

    for col in 0..r {
        for row in 0..n_l {
            let mut acc_l = Complex::ZERO;
            let mut acc_ls = Complex::ZERO;

            for k in 0..n_r {
                let xk = x_r[(k, col)];
                acc_l = Arithmetic::mul_add(l_hat[(row, k)], xk, acc_l);
                acc_ls = Arithmetic::mul_add(ls_hat[(row, k)], xk, acc_ls);
            }

            l_x[(row, col)] = acc_l;
            ls_x[(row, col)] = acc_ls;
        }
    }

    let mut e_red = Mat::<Complex<R>>::try_zeros(r, r)?;
    let mut a_red = Mat::<Complex<R>>::try_zeros(r, r)?;

    for col in 0..r {
        for row in 0..r {
            let mut acc_e = Complex::ZERO;
            let mut acc_a = Complex::ZERO;

            for k in 0..n_l {
                let yk = y_r[(k, row)].conj();
                acc_e = Arithmetic::mul_add(yk, l_x[(k, col)], acc_e);
                acc_a = Arithmetic::mul_add(yk, ls_x[(k, col)], acc_a);
            }

            e_red[(row, col)] = checked_div_field(-acc_e, scale_c)?;
            a_red[(row, col)] = -acc_a;
        }
    }

    let mut b_red = Mat::<Complex<R>>::try_zeros(r, m)?;

    for col in 0..m {
        for row in 0..r {
            let mut acc = Complex::ZERO;

            for k in 0..n_l {
                acc = Arithmetic::mul_add(y_r[(k, row)].conj(), v_mat[(k, col)], acc);
            }

            b_red[(row, col)] = acc;
        }
    }

    let mut c_red = Mat::<Complex<R>>::try_zeros(p, r)?;

    for col in 0..r {
        for row in 0..p {
            let mut acc = Complex::ZERO;

            for k in 0..n_r {
                acc = Arithmetic::mul_add(w_mat[(row, k)], x_r[(k, col)], acc);
            }

            c_red[(row, col)] = acc;
        }
    }

    Ok(LoewnerModel {
        e_red,
        a_red,
        b_red,
        c_red,
        singular_values: sv_left,
        num_outputs: p,
        num_inputs: m,
    })
}

/// Real-valued Mayo–Antoulas Loewner realization via the exact unitary $J$ transform on
/// conjugate-symmetric sample data.
#[derive(Clone)]
enum RealGroup<R: KernelReal> {
    /// Conjugate pair `(s, H(s))` and `(conj(s), conj(H(s)))` with `s.im > 0`.
    Pair { s: Complex<R>, h: Mat<Complex<R>> },
    /// Purely real point `(s, H(s))` with `s.im == 0` and real `H(s)`.
    Real { s: Complex<R>, h: Mat<Complex<R>> },
}

impl<R: KernelReal> RealGroup<R> {
    fn sort_key(&self) -> (f64, f64) {
        match self {
            Self::Pair { s, .. } | Self::Real { s, .. } => (s.im.abs().to_f64(), s.re.to_f64()),
        }
    }

    fn width(&self, dim: usize) -> usize {
        match self {
            Self::Pair { .. } => 2 * dim,
            Self::Real { .. } => dim,
        }
    }
}

fn group_conjugate_samples<R: KernelReal>(
    samples: &[LoewnerSample<R>],
    scale: R,
) -> Result<Vec<RealGroup<R>>, SolveError>
where
    Complex<R>: KernelScalar<Real = R>,
{
    let freq_tol = R::from_f64(1e-10) * scale.max(R::ONE);
    let mut used = vec![false; samples.len()];
    let mut groups = Vec::new();
    let has_explicit_neg = samples.iter().any(|sample| sample.s.im < -freq_tol);

    // Check duplicate frequencies first.
    for i in 0..samples.len() {
        for j in (i + 1)..samples.len() {
            if samples[i].s == samples[j].s {
                return Err(SolveError::InvalidOption {
                    name: "samples",
                    requirement: "distinct sample frequencies",
                });
            }
        }
    }

    for i in 0..samples.len() {
        if used[i] {
            continue;
        }

        let si = samples[i].s;
        let hi = &samples[i].h;
        let h_norm = mat_frobenius_norm(hi.view()).max(R::ONE);
        let h_tol = R::from_f64(1e-8) * h_norm;

        if si.im.abs() <= freq_tol {
            // Purely real frequency: verify H(s) is real up to tolerance.
            for c in 0..hi.ncols() {
                for r in 0..hi.nrows() {
                    if hi[(r, c)].im.abs() > h_tol {
                        return Err(SolveError::InvalidOption {
                            name: "samples",
                            requirement: "real transfer matrices at real frequencies when enforce_real_state_space is true",
                        });
                    }
                }
            }

            used[i] = true;
            groups.push(RealGroup::Real {
                s: Complex::from_cartesian(si.re, R::ZERO),
                h: hi.clone(),
            });
            continue;
        }

        // Look for explicit conjugate partner.
        let target_s = si.conj();
        let mut partner = None;

        for j in (i + 1)..samples.len() {
            if !used[j] && (samples[j].s - target_s).abs() <= freq_tol {
                partner = Some(j);
                break;
            }
        }

        if let Some(j) = partner {
            let hj = &samples[j].h;

            for c in 0..hi.ncols() {
                for r in 0..hi.nrows() {
                    if (hj[(r, c)] - hi[(r, c)].conj()).abs() > h_tol {
                        return Err(SolveError::InvalidOption {
                            name: "samples",
                            requirement: "conjugate-symmetric H(conj(s)) = conj(H(s)) when enforce_real_state_space is true",
                        });
                    }
                }
            }

            used[i] = true;
            used[j] = true;

            if si.im > R::ZERO {
                groups.push(RealGroup::Pair {
                    s: si,
                    h: hi.clone(),
                });
            } else {
                groups.push(RealGroup::Pair {
                    s: samples[j].s,
                    h: hj.clone(),
                });
            }
        } else if !has_explicit_neg && si.im > R::ZERO {
            // Positive-only frequency sweep: mirror cleanly into a conjugate pair.
            used[i] = true;
            groups.push(RealGroup::Pair {
                s: si,
                h: hi.clone(),
            });
        } else {
            return Err(SolveError::InvalidOption {
                name: "samples",
                requirement: "complex-conjugate pairs (or positive-only frequencies) when enforce_real_state_space is true",
            });
        }
    }

    groups.sort_by(|a, b| {
        let ka = a.sort_key();
        let kb = b.sort_key();
        ka.0.total_cmp(&kb.0).then_with(|| ka.1.total_cmp(&kb.1))
    });

    Ok(groups)
}

fn loewner_interpolate_real<R: KernelReal>(
    samples: &[LoewnerSample<R>],
    p: usize,
    m: usize,
    scale: R,
    options: LoewnerOptions,
) -> Result<LoewnerModel<R>, SolveError>
where
    Complex<R>: KernelScalar<Real = R>,
{
    let groups = group_conjugate_samples(samples, scale)?;

    if groups.len() < 2 {
        return Err(SolveError::InvalidOption {
            name: "samples",
            requirement: "at least two conjugate pairs or real samples when enforce_real_state_space is true",
        });
    }

    let mut left_groups = Vec::with_capacity(groups.len().div_ceil(2));
    let mut right_groups = Vec::with_capacity(groups.len() / 2);

    for (pos, grp) in groups.into_iter().enumerate() {
        if pos % 2 == 0 {
            left_groups.push(grp);
        } else {
            right_groups.push(grp);
        }
    }

    let mut left_offsets = Vec::with_capacity(left_groups.len() + 1);
    left_offsets.push(0usize);

    for g in &left_groups {
        left_offsets.push(left_offsets.last().copied().unwrap() + g.width(p));
    }

    let mut right_offsets = Vec::with_capacity(right_groups.len() + 1);
    right_offsets.push(0usize);

    for g in &right_groups {
        right_offsets.push(right_offsets.last().copied().unwrap() + g.width(m));
    }

    let n_l = *left_offsets.last().unwrap();
    let n_r = *right_offsets.last().unwrap();
    let scale_c = Complex::from_cartesian(scale, R::ZERO);
    let sqrt2 = R::from_f64(2.0).sqrt();

    let mut l_hat = Mat::<R>::try_zeros(n_l, n_r)?;
    let mut ls_hat = Mat::<R>::try_zeros(n_l, n_r)?;
    let mut v_mat = Mat::<R>::try_zeros(n_l, m)?;
    let mut w_mat = Mat::<R>::try_zeros(p, n_r)?;

    // Assemble transformed real V_R = J_L^H V.
    for (gi, lg) in left_groups.iter().enumerate() {
        let r0 = left_offsets[gi];

        match lg {
            RealGroup::Pair { h, .. } => {
                for a in 0..p {
                    for b in 0..m {
                        v_mat[(r0 + a, b)] = sqrt2 * h[(a, b)].re;
                        v_mat[(r0 + p + a, b)] = -sqrt2 * h[(a, b)].im;
                    }
                }
            }
            RealGroup::Real { h, .. } => {
                for a in 0..p {
                    for b in 0..m {
                        v_mat[(r0 + a, b)] = h[(a, b)].re;
                    }
                }
            }
        }
    }

    // Assemble transformed real W_R = W J_R.
    for (gj, rg) in right_groups.iter().enumerate() {
        let c0 = right_offsets[gj];

        match rg {
            RealGroup::Pair { h, .. } => {
                for a in 0..p {
                    for b in 0..m {
                        w_mat[(a, c0 + b)] = sqrt2 * h[(a, b)].re;
                        w_mat[(a, c0 + m + b)] = sqrt2 * h[(a, b)].im;
                    }
                }
            }
            RealGroup::Real { h, .. } => {
                for a in 0..p {
                    for b in 0..m {
                        w_mat[(a, c0 + b)] = h[(a, b)].re;
                    }
                }
            }
        }
    }

    // Assemble transformed real Loewner pencils J_L^H L_hat J_R and J_L^H Ls_hat J_R.
    for (gi, lg) in left_groups.iter().enumerate() {
        let r0 = left_offsets[gi];

        for (gj, rg) in right_groups.iter().enumerate() {
            let c0 = right_offsets[gj];

            match (lg, rg) {
                (RealGroup::Pair { s: mu, h: h_mu }, RealGroup::Pair { s: lam, h: h_lam }) => {
                    let mu_hat = checked_div_field(*mu, scale_c)?;
                    let lam_hat = checked_div_field(*lam, scale_c)?;
                    let lam_conj_hat = lam_hat.conj();

                    for a in 0..p {
                        for b in 0..m {
                            let (la, lsa) =
                                loewner_pair_entry(mu_hat, h_mu[(a, b)], lam_hat, h_lam[(a, b)])?;
                            let (lb, lsb) = loewner_pair_entry(
                                mu_hat,
                                h_mu[(a, b)],
                                lam_conj_hat,
                                h_lam[(a, b)].conj(),
                            )?;

                            let l_plus = la + lb.conj();
                            let l_minus = la - lb.conj();
                            l_hat[(r0 + a, c0 + b)] = l_plus.re;
                            l_hat[(r0 + a, c0 + m + b)] = l_plus.im;
                            l_hat[(r0 + p + a, c0 + b)] = -l_minus.im;
                            l_hat[(r0 + p + a, c0 + m + b)] = l_minus.re;

                            let ls_plus = lsa + lsb.conj();
                            let ls_minus = lsa - lsb.conj();
                            ls_hat[(r0 + a, c0 + b)] = ls_plus.re;
                            ls_hat[(r0 + a, c0 + m + b)] = ls_plus.im;
                            ls_hat[(r0 + p + a, c0 + b)] = -ls_minus.im;
                            ls_hat[(r0 + p + a, c0 + m + b)] = ls_minus.re;
                        }
                    }
                }
                (RealGroup::Pair { s: mu, h: h_mu }, RealGroup::Real { s: lam, h: h_lam }) => {
                    let mu_hat = checked_div_field(*mu, scale_c)?;
                    let lam_hat = checked_div_field(*lam, scale_c)?;

                    for a in 0..p {
                        for b in 0..m {
                            let (la, lsa) =
                                loewner_pair_entry(mu_hat, h_mu[(a, b)], lam_hat, h_lam[(a, b)])?;
                            l_hat[(r0 + a, c0 + b)] = sqrt2 * la.re;
                            l_hat[(r0 + p + a, c0 + b)] = -sqrt2 * la.im;
                            ls_hat[(r0 + a, c0 + b)] = sqrt2 * lsa.re;
                            ls_hat[(r0 + p + a, c0 + b)] = -sqrt2 * lsa.im;
                        }
                    }
                }
                (RealGroup::Real { s: mu, h: h_mu }, RealGroup::Pair { s: lam, h: h_lam }) => {
                    let mu_hat = checked_div_field(*mu, scale_c)?;
                    let lam_hat = checked_div_field(*lam, scale_c)?;

                    for a in 0..p {
                        for b in 0..m {
                            let (la, lsa) =
                                loewner_pair_entry(mu_hat, h_mu[(a, b)], lam_hat, h_lam[(a, b)])?;
                            l_hat[(r0 + a, c0 + b)] = sqrt2 * la.re;
                            l_hat[(r0 + a, c0 + m + b)] = sqrt2 * la.im;
                            ls_hat[(r0 + a, c0 + b)] = sqrt2 * lsa.re;
                            ls_hat[(r0 + a, c0 + m + b)] = sqrt2 * lsa.im;
                        }
                    }
                }
                (RealGroup::Real { s: mu, h: h_mu }, RealGroup::Real { s: lam, h: h_lam }) => {
                    let mu_hat = checked_div_field(*mu, scale_c)?;
                    let lam_hat = checked_div_field(*lam, scale_c)?;

                    for a in 0..p {
                        for b in 0..m {
                            let (la, lsa) =
                                loewner_pair_entry(mu_hat, h_mu[(a, b)], lam_hat, h_lam[(a, b)])?;
                            l_hat[(r0 + a, c0 + b)] = la.re;
                            ls_hat[(r0 + a, c0 + b)] = lsa.re;
                        }
                    }
                }
            }
        }
    }

    let pencil_horiz = Mat::hstack(&[l_hat.view(), ls_hat.view()])?;
    let pencil_vert = Mat::vstack(&[l_hat.view(), ls_hat.view()])?;

    let svd_left = compute_thin_svd(pencil_horiz.view())?;
    let svd_right = compute_thin_svd(pencil_vert.view())?;
    let sv_left = svd_left.singular_values().to_vec();

    let rank_l = effective_rank(&sv_left, options.svd_tol);
    let rank_r = effective_rank(svd_right.singular_values(), options.svd_tol);
    let mut r = rank_l.min(rank_r).min(n_l.min(n_r));

    if let Some(max_ord) = options.max_order {
        r = r.min(max_ord);
    }

    if r == 0 {
        return Ok(LoewnerModel {
            e_red: Mat::try_zeros(0, 0)?,
            a_red: Mat::try_zeros(0, 0)?,
            b_red: Mat::try_zeros(0, m)?,
            c_red: Mat::try_zeros(p, 0)?,
            singular_values: sv_left,
            num_outputs: p,
            num_inputs: m,
        });
    }

    let u_full = svd_left.u();
    let v_full = svd_right.v();

    let mut l_x = Mat::<R>::try_zeros(n_l, r)?;
    let mut ls_x = Mat::<R>::try_zeros(n_l, r)?;

    for col in 0..r {
        for row in 0..n_l {
            let mut acc_l = R::ZERO;
            let mut acc_ls = R::ZERO;

            for k in 0..n_r {
                let xk = v_full[(k, col)];
                acc_l = Arithmetic::mul_add(l_hat[(row, k)], xk, acc_l);
                acc_ls = Arithmetic::mul_add(ls_hat[(row, k)], xk, acc_ls);
            }

            l_x[(row, col)] = acc_l;
            ls_x[(row, col)] = acc_ls;
        }
    }

    let mut e_red = Mat::<Complex<R>>::try_zeros(r, r)?;
    let mut a_red = Mat::<Complex<R>>::try_zeros(r, r)?;

    for col in 0..r {
        for row in 0..r {
            let mut acc_e = R::ZERO;
            let mut acc_a = R::ZERO;

            for k in 0..n_l {
                let yk = u_full[(k, row)];
                acc_e = Arithmetic::mul_add(yk, l_x[(k, col)], acc_e);
                acc_a = Arithmetic::mul_add(yk, ls_x[(k, col)], acc_a);
            }

            let e_val = checked_div_field(-acc_e, scale)?;
            e_red[(row, col)] = Complex::from_cartesian(e_val, R::ZERO);
            a_red[(row, col)] = Complex::from_cartesian(-acc_a, R::ZERO);
        }
    }

    let mut b_red = Mat::<Complex<R>>::try_zeros(r, m)?;

    for col in 0..m {
        for row in 0..r {
            let mut acc = R::ZERO;

            for k in 0..n_l {
                acc = Arithmetic::mul_add(u_full[(k, row)], v_mat[(k, col)], acc);
            }

            b_red[(row, col)] = Complex::from_cartesian(acc, R::ZERO);
        }
    }

    let mut c_red = Mat::<Complex<R>>::try_zeros(p, r)?;

    for col in 0..r {
        for row in 0..p {
            let mut acc = R::ZERO;

            for k in 0..n_r {
                acc = Arithmetic::mul_add(w_mat[(row, k)], v_full[(k, col)], acc);
            }

            c_red[(row, col)] = Complex::from_cartesian(acc, R::ZERO);
        }
    }

    Ok(LoewnerModel {
        e_red,
        a_red,
        b_red,
        c_red,
        singular_values: sv_left,
        num_outputs: p,
        num_inputs: m,
    })
}

/// Construct a data-driven Mayo–Antoulas Loewner descriptor model from complex frequency-response
/// samples `samples = [(s_k, H(s_k))]`.
///
/// # Errors
///
/// Returns [`SolveError`] if `options` is invalid, fewer than two samples are supplied, transfer
/// matrices are empty or have inconsistent shapes across samples, any sample frequency or entry
/// is non-finite, sample frequencies contain duplicates, `enforce_real_state_space` is enabled on
/// non-conjugate-symmetric data, or SVD / matrix construction fails.
pub fn loewner_interpolate<R: KernelReal>(
    samples: &[LoewnerSample<R>],
    options: LoewnerOptions,
) -> Result<LoewnerModel<R>, SolveError>
where
    Complex<R>: KernelScalar<Real = R>,
{
    options.validate()?;

    if samples.len() < 2 {
        return Err(SolveError::InvalidOption {
            name: "samples",
            requirement: "at least two frequency samples",
        });
    }

    let (p, m) = samples[0].h.shape();

    if p == 0 || m == 0 {
        return Err(SolveError::InvalidOption {
            name: "samples",
            requirement: "non-empty transfer matrices",
        });
    }

    for sample in samples {
        if !sample.s.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if sample.h.shape() != (p, m) {
            return Err(SolveError::DimensionMismatch {
                expected: (p, m),
                actual: sample.h.shape(),
            });
        }

        check_dense_finite(sample.h.view())?;
    }

    let scale = frequency_scale(samples);

    if options.enforce_real_state_space {
        loewner_interpolate_real(samples, p, m, scale, options)
    } else {
        loewner_interpolate_complex(samples, p, m, scale, options)
    }
}
