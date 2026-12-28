//! Sparse complex pencil assembly, contour quadrature, and parallel shifted-system filtering.

use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct QuadratureNode {
    pub(super) z: Complex<f64>,
    pub(super) weight: Complex<f64>,
}

pub(super) struct SparseComplexPencil {
    pub(super) n: usize,
    pub(super) a_csc: CompressedMat<Complex<f64>, usize>,
    pub(super) b_csc: Option<CompressedMat<Complex<f64>, usize>>,
    pub(super) a_norm_1: f64,
    pub(super) b_norm_1: f64,
    pub(super) union_pattern: CompressedPattern<usize>,
    pub(super) a_to_union: Vec<usize>,
    pub(super) b_to_union: Vec<usize>,
}

impl SparseComplexPencil {
    pub(super) fn from_views<T: KernelScalar, I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        b: Option<CompressedView<'_, T, I>>,
        require_hermitian: bool,
        is_f32: bool,
    ) -> Result<Self, SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        if let Some(b_view) = b {
            if b_view.nrows() != b_view.ncols() {
                return Err(SolveError::NonSquare);
            }

            if b_view.shape() != a.shape() {
                return Err(SolveError::DimensionMismatch {
                    expected: a.shape(),
                    actual: b_view.shape(),
                });
            }
        }

        let n = a.nrows();
        let a_csc = convert_to_csc_c64(a)?;
        let b_csc = match b {
            Some(b_view) => Some(convert_to_csc_c64(b_view)?),
            None => None,
        };

        if require_hermitian {
            validate_hermitian(&a_csc, is_f32)?;

            if let Some(ref bm) = b_csc {
                validate_hermitian(bm, is_f32)?;
            }
        }

        let a_norm_1 = csc_norm_1(&a_csc);
        let b_norm_1 = match &b_csc {
            Some(bm) => csc_norm_1(bm),
            None => {
                if n == 0 {
                    0.0
                } else {
                    1.0
                }
            }
        };

        let (union_pattern, a_to_union, b_to_union) =
            build_union_pattern_and_maps(&a_csc, b_csc.as_ref())?;

        Ok(Self {
            n,
            a_csc,
            b_csc,
            a_norm_1,
            b_norm_1,
            union_pattern,
            a_to_union,
            b_to_union,
        })
    }

    /// Assemble `z B − A` on the shared union CSC pattern.
    pub(super) fn build_z_b_minus_a(
        &self,
        z: Complex<f64>,
    ) -> Result<CompressedMat<Complex<f64>, usize>, SolveError> {
        let mut values = vec![Complex::<f64>::ZERO; self.union_pattern.nnz()];

        for (&slot, &a_val) in self.a_to_union.iter().zip(self.a_csc.values()) {
            values[slot] -= a_val;
        }

        match &self.b_csc {
            Some(bm) => {
                for (&slot, &b_val) in self.b_to_union.iter().zip(bm.values()) {
                    values[slot] = Arithmetic::mul_add(z, b_val, values[slot]);
                }
            }
            None => {
                for &slot in &self.b_to_union {
                    values[slot] += z;
                }
            }
        }

        CompressedMat::from_pattern_and_values(self.union_pattern.clone(), values)
            .map_err(SolveError::from)
    }

    /// Assemble `A − z B` on the shared union CSC pattern.
    pub(super) fn build_a_minus_z_b(
        &self,
        z: Complex<f64>,
    ) -> Result<CompressedMat<Complex<f64>, usize>, SolveError> {
        let mut values = vec![Complex::<f64>::ZERO; self.union_pattern.nnz()];

        for (&slot, &a_val) in self.a_to_union.iter().zip(self.a_csc.values()) {
            values[slot] += a_val;
        }

        let neg_z = -z;

        match &self.b_csc {
            Some(bm) => {
                for (&slot, &b_val) in self.b_to_union.iter().zip(bm.values()) {
                    values[slot] = Arithmetic::mul_add(neg_z, b_val, values[slot]);
                }
            }
            None => {
                for &slot in &self.b_to_union {
                    values[slot] += neg_z;
                }
            }
        }

        CompressedMat::from_pattern_and_values(self.union_pattern.clone(), values)
            .map_err(SolveError::from)
    }

    pub(super) fn mul_a_dense(
        &self,
        x: MatrixView<'_, Complex<f64>>,
    ) -> Result<Mat<Complex<f64>>, SolveError> {
        let mut out = Mat::<Complex<f64>>::zeros(self.n, x.ncols());
        spmm(
            self.a_csc.as_view(),
            ConjTrans::NoTrans,
            x,
            out.view_mut(),
            Accum::Replace,
            Complex::ONE,
        )?;
        Ok(out)
    }

    pub(super) fn mul_b_dense(
        &self,
        x: MatrixView<'_, Complex<f64>>,
    ) -> Result<Mat<Complex<f64>>, SolveError> {
        match &self.b_csc {
            Some(bm) => {
                let mut out = Mat::<Complex<f64>>::zeros(self.n, x.ncols());
                spmm(
                    bm.as_view(),
                    ConjTrans::NoTrans,
                    x,
                    out.view_mut(),
                    Accum::Replace,
                    Complex::ONE,
                )?;
                Ok(out)
            }
            None => {
                let mut out = Mat::<Complex<f64>>::zeros(x.nrows(), x.ncols());

                for i in 0..x.nrows() {
                    for j in 0..x.ncols() {
                        out[(i, j)] = x[(i, j)];
                    }
                }

                Ok(out)
            }
        }
    }

    pub(super) fn mul_bh_dense(
        &self,
        x: MatrixView<'_, Complex<f64>>,
    ) -> Result<Mat<Complex<f64>>, SolveError> {
        match &self.b_csc {
            Some(bm) => {
                let mut out = Mat::<Complex<f64>>::zeros(self.n, x.ncols());
                spmm(
                    bm.as_view(),
                    ConjTrans::ConjTrans,
                    x,
                    out.view_mut(),
                    Accum::Replace,
                    Complex::ONE,
                )?;
                Ok(out)
            }
            None => self.mul_b_dense(x),
        }
    }

    pub(super) fn scaled_residual(
        &self,
        lambda: Complex<f64>,
        x: &[Complex<f64>],
    ) -> Result<f64, SolveError> {
        let mut r = vec![Complex::<f64>::ZERO; self.n];
        spmv(
            self.a_csc.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(x),
            VectorViewMut::from_slice(&mut r),
            Accum::Replace,
            Complex::ONE,
        )?;

        match &self.b_csc {
            Some(bm) => {
                spmv(
                    bm.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(x),
                    VectorViewMut::from_slice(&mut r),
                    Accum::Add,
                    -lambda,
                )?;
            }
            None => {
                for (ri, &xi) in r.iter_mut().zip(x) {
                    *ri = Arithmetic::mul_add(-lambda, xi, *ri);
                }
            }
        }

        let res_norm = vec_norm_2(&r);
        let x_norm = vec_norm_2(x);
        let denom = (self.a_norm_1 + lambda.abs() * self.b_norm_1) * x_norm;

        if denom == 0.0 {
            Ok(0.0)
        } else {
            Ok(res_norm / denom)
        }
    }
}

pub(super) fn convert_to_csc_c64<T: KernelScalar, I: SparseIndex>(
    view: CompressedView<'_, T, I>,
) -> Result<CompressedMat<Complex<f64>, usize>, SolveError> {
    let n = view.nrows();
    let mut cols: Vec<Vec<(usize, Complex<f64>)>> = vec![Vec::new(); n];

    match view.major() {
        Major::Col => {
            for (c, col_vec) in cols.iter_mut().enumerate() {
                let (rows, vals) = view.lane(c);
                col_vec.reserve(rows.len());

                for (&r_idx, &v) in rows.iter().zip(vals) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    col_vec.push((r_idx.to_usize(), to_c64(v)));
                }
            }
        }
        Major::Row => {
            for r in 0..n {
                let (c_indices, vals) = view.lane(r);

                for (&c_idx, &v) in c_indices.iter().zip(vals) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    cols[c_idx.to_usize()].push((r, to_c64(v)));
                }
            }
        }
    }

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(view.nnz());
    let mut values = Vec::with_capacity(view.nnz());
    ptrs.push(0usize);

    for col in &mut cols {
        col.sort_unstable_by_key(|&(r, _)| r);

        for &(r, v) in col.iter() {
            if let Some(&last_r) = indices.last()
                && indices.len() > *ptrs.last().unwrap()
                && last_r == r
            {
                *values.last_mut().unwrap() += v;
            } else {
                indices.push(r);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    CompressedMat::new(Major::Col, n, n, ptrs, indices, values).map_err(SolveError::from)
}

pub(super) fn validate_hermitian(
    mat: &CompressedMat<Complex<f64>, usize>,
    is_f32: bool,
) -> Result<(), SolveError> {
    let n = mat.nrows();
    let mut max_abs = 0.0_f64;

    for &v in mat.values() {
        let m = v.abs();

        if m > max_abs {
            max_abs = m;
        }
    }

    if max_abs == 0.0 {
        return Ok(());
    }

    let tol = (if is_f32 { 1e-4 } else { 1e-10 }) * max_abs;
    let view = mat.as_view();

    for c in 0..n {
        let (rows, vals) = view.lane(c);

        for (&r, &v) in rows.iter().zip(vals) {
            if r == c {
                if v.im.abs() > tol {
                    return Err(SolveError::NotHermitian);
                }
            } else {
                let partner = view.get(c, r).copied().unwrap_or(Complex::ZERO);

                if (v - partner.conj()).abs() > tol {
                    return Err(SolveError::NotHermitian);
                }
            }
        }
    }

    Ok(())
}

pub(super) fn csc_norm_1(mat: &CompressedMat<Complex<f64>, usize>) -> f64 {
    let view = mat.as_view();
    let mut max_col = 0.0_f64;

    for c in 0..mat.ncols() {
        let (_, vals) = view.lane(c);
        let mut col_sum = 0.0_f64;

        for &v in vals {
            col_sum += v.abs();
        }

        if col_sum > max_col {
            max_col = col_sum;
        }
    }

    max_col
}

pub(super) type UnionPatternMaps = (CompressedPattern<usize>, Vec<usize>, Vec<usize>);

pub(super) fn build_union_pattern_and_maps(
    a_csc: &CompressedMat<Complex<f64>, usize>,
    b_csc: Option<&CompressedMat<Complex<f64>, usize>>,
) -> Result<UnionPatternMaps, SolveError> {
    let n = a_csc.nrows();

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(a_csc.nnz() + b_csc.map_or(n, CompressedMat::nnz));
    let mut a_to_union = vec![0usize; a_csc.nnz()];
    let mut b_to_union = vec![0usize; b_csc.map_or(n, CompressedMat::nnz)];

    ptrs.push(0usize);

    for c in 0..n {
        let a_range = a_csc.pattern().lane_range(c);
        let a_rows = &a_csc.pattern().indices()[a_range.clone()];

        match b_csc {
            Some(bm) => {
                let b_range = bm.pattern().lane_range(c);
                let b_rows = &bm.pattern().indices()[b_range.clone()];
                let mut ia = 0usize;
                let mut ib = 0usize;

                while ia < a_rows.len() && ib < b_rows.len() {
                    let ra = a_rows[ia];
                    let rb = b_rows[ib];
                    let pos = indices.len();

                    if ra < rb {
                        indices.push(ra);
                        a_to_union[a_range.start + ia] = pos;
                        ia += 1;
                    } else if rb < ra {
                        indices.push(rb);
                        b_to_union[b_range.start + ib] = pos;
                        ib += 1;
                    } else {
                        indices.push(ra);
                        a_to_union[a_range.start + ia] = pos;
                        b_to_union[b_range.start + ib] = pos;
                        ia += 1;
                        ib += 1;
                    }
                }

                while ia < a_rows.len() {
                    let pos = indices.len();
                    indices.push(a_rows[ia]);
                    a_to_union[a_range.start + ia] = pos;
                    ia += 1;
                }

                while ib < b_rows.len() {
                    let pos = indices.len();
                    indices.push(b_rows[ib]);
                    b_to_union[b_range.start + ib] = pos;
                    ib += 1;
                }
            }
            None => {
                let mut ia = 0usize;
                let mut diag_done = false;

                while ia < a_rows.len() {
                    let ra = a_rows[ia];

                    if !diag_done && c < ra {
                        b_to_union[c] = indices.len();
                        indices.push(c);
                        diag_done = true;
                    }

                    let pos = indices.len();
                    indices.push(ra);
                    a_to_union[a_range.start + ia] = pos;

                    if ra == c {
                        b_to_union[c] = pos;
                        diag_done = true;
                    }

                    ia += 1;
                }

                if !diag_done {
                    b_to_union[c] = indices.len();
                    indices.push(c);
                }
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Col, n, n, ptrs, indices)?;
    Ok((pattern, a_to_union, b_to_union))
}

/// Compute `n`-point Gauss–Legendre quadrature nodes `t_q ∈ (-1, 1)` and weights `ω_q > 0`
/// via Newton's method on Legendre polynomials `P_n(x)`.
pub(super) fn gauss_legendre_nodes_weights(n: usize) -> Vec<(f64, f64)> {
    debug_assert!(n >= 1);
    let mut nodes_weights = vec![(0.0_f64, 0.0_f64); n];
    let half = n.div_ceil(2);
    let nf = n as f64;

    for k in 0..half {
        // Tricomi asymptotic initial root estimate in `(0, 1]`.
        let mut x = (PI * ((k as f64) + 0.75) / (nf + 0.5)).cos();

        for _ in 0..16 {
            let mut p0 = 1.0_f64;
            let mut p1 = x;

            for j in 2..=n {
                let jf = j as f64;
                let pj = ((2.0 * jf - 1.0) * x * p1 - (jf - 1.0) * p0) / jf;
                p0 = p1;
                p1 = pj;
            }

            let dp = nf * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;

            if dx.abs() <= 1e-15 * (1.0 + x.abs()) {
                break;
            }
        }

        // Final derivative evaluation for exact weight `2 / ((1 - x²) [P_n'(x)]²)`.
        let mut p0 = 1.0_f64;
        let mut p1 = x;

        for j in 2..=n {
            let jf = j as f64;
            let pj = ((2.0 * jf - 1.0) * x * p1 - (jf - 1.0) * p0) / jf;
            p0 = p1;
            p1 = pj;
        }

        let dp = nf * (x * p1 - p0) / (x * x - 1.0);
        let weight = 2.0 / ((1.0 - x * x) * dp * dp);

        nodes_weights[n - 1 - k] = (x, weight);
        nodes_weights[k] = (-x, weight);
    }

    nodes_weights
}

pub(super) fn build_hermitian_quadrature(
    contour: FeastContour,
    num_nodes: usize,
) -> (Vec<QuadratureNode>, bool) {
    match contour {
        FeastContour::RealInterval { lower, upper } => {
            let center = 0.5 * (lower + upper);
            let radius = 0.5 * (upper - lower);
            (build_upper_semicircle_gl(center, radius, num_nodes), true)
        }
        FeastContour::Circle { center, radius } if center.im == 0.0 => (
            build_upper_semicircle_gl(center.re, radius, num_nodes),
            true,
        ),
        other => (build_full_contour_quadrature(other, num_nodes), false),
    }
}

pub(super) fn build_upper_semicircle_gl(
    center_re: f64,
    radius: f64,
    num_nodes: usize,
) -> Vec<QuadratureNode> {
    let gl = gauss_legendre_nodes_weights(num_nodes);
    let mut nodes = Vec::with_capacity(num_nodes);

    for (t_q, omega_q) in gl {
        let theta = FRAC_PI_2 * (1.0 + t_q);
        let (sin_t, cos_t) = theta.sin_cos();
        let exp_i = Complex::new(cos_t, sin_t);
        let z = Complex::new(center_re + radius * cos_t, radius * sin_t);
        let weight = exp_i.scale(0.25 * omega_q * radius);
        nodes.push(QuadratureNode { z, weight });
    }

    nodes
}

pub(super) fn build_full_contour_quadrature(
    contour: FeastContour,
    num_nodes: usize,
) -> Vec<QuadratureNode> {
    let (center, radius_re, radius_im, rotation_rad) = match contour {
        FeastContour::RealInterval { lower, upper } => (
            Complex::new(0.5 * (lower + upper), 0.0),
            0.5 * (upper - lower),
            0.5 * (upper - lower),
            0.0,
        ),
        FeastContour::Circle { center, radius } => (center, radius, radius, 0.0),
        FeastContour::Ellipse {
            center,
            radius_re,
            radius_im,
            rotation_rad,
        } => (center, radius_re, radius_im, rotation_rad),
    };

    let (sin_rot, cos_rot) = rotation_rad.sin_cos();
    let rot = Complex::new(cos_rot, sin_rot);
    let inv_n = 1.0 / (num_nodes as f64);
    let mut nodes = Vec::with_capacity(num_nodes);

    for q in 0..num_nodes {
        // Half-step offset avoids placing nodes directly on the real or imaginary axes.
        let theta = TAU * ((q as f64) + 0.5) * inv_n;
        let (sin_t, cos_t) = theta.sin_cos();
        let local_pos = Complex::new(radius_re * cos_t, radius_im * sin_t);
        let z = center + rot * local_pos;
        let local_w = Complex::new(radius_im * cos_t * inv_n, radius_re * sin_t * inv_n);
        let weight = rot * local_w;
        nodes.push(QuadratureNode { z, weight });
    }

    nodes
}

pub(super) type RetainedBasis = (Mat<Complex<f64>>, Mat<Complex<f64>>);

pub(super) enum ShiftedFactor {
    ComplexSym(Box<SparseComplexSymmetricLdlt<f64, usize>>),
    Lu(SparseLu<Complex<f64>, usize>),
}

impl ShiftedFactor {
    pub(super) fn solve_in_place(
        &self,
        rhs: MatrixViewMut<'_, Complex<f64>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        solve_buf: &mut MemBuffer,
    ) -> Result<(), SolveError> {
        match self {
            Self::ComplexSym(fac) => fac.solve_in_place(rhs, mode, exec, solve_buf),
            Self::Lu(lu) => lu.solve_in_place(rhs, mode, exec, solve_buf),
        }
    }
}

pub(super) fn factor_shifted_nodes_lu(
    pencil: &SparseComplexPencil,
    symbolic: &SymbolicLu<usize>,
    nodes: &[QuadratureNode],
    lu_options: LuOptions,
    exec: Executor<'_>,
) -> Result<Vec<SparseLu<Complex<f64>, usize>>, SolveError> {
    let num_nodes = nodes.len();
    let mut slots: Vec<Option<SparseLu<Complex<f64>, usize>>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut slots,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let shifted = pencil.build_z_b_minus_a(nodes[q].z)?;
            let mut local_buf = MemBuffer::new(StackReq::EMPTY);
            let lu = SparseLu::factor(
                shifted.as_view(),
                symbolic,
                lu_options.numeric,
                lane_exec,
                &mut local_buf,
            )?;
            *slot = Some(lu);
            Ok(())
        },
    )?;

    Ok(slots.into_iter().map(Option::unwrap).collect())
}

pub(super) fn factor_shifted_nodes_hermitian(
    pencil: &SparseComplexPencil,
    nodes: &[QuadratureNode],
    lu_options: LuOptions,
    is_real_symmetric: bool,
    exec: Executor<'_>,
) -> Result<Vec<ShiftedFactor>, SolveError> {
    let num_nodes = nodes.len();

    if is_real_symmetric {
        let csym_opts =
            ComplexSymmetricOptions::default().with_ordering(lu_options.symbolic.ordering);
        let mut sym_buf = MemBuffer::new(StackReq::EMPTY);

        match SymbolicComplexSymmetric::analyze(
            &pencil.union_pattern,
            csym_opts,
            exec,
            &mut sym_buf,
        ) {
            Ok(sym_csym) => {
                let mut slots: Vec<Option<ShiftedFactor>> = (0..num_nodes).map(|_| None).collect();
                let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));

                par_for_slice(
                    0,
                    &mut slots,
                    exec,
                    MemStack::new(&mut par_buf),
                    &|q, slot, lane_exec| {
                        let shifted = pencil.build_z_b_minus_a(nodes[q].z)?;
                        let mut local_buf = MemBuffer::new(StackReq::EMPTY);

                        match SparseComplexSymmetricLdlt::factor(
                            shifted.as_view(),
                            &sym_csym,
                            csym_opts,
                            lane_exec,
                            &mut local_buf,
                        ) {
                            Ok(fac) => {
                                *slot = Some(ShiftedFactor::ComplexSym(Box::new(fac)));
                                Ok(())
                            }
                            Err(SolveError::Cancelled) => Err(SolveError::Cancelled),
                            Err(_) => Ok(()),
                        }
                    },
                )?;

                if slots.iter().any(Option::is_none) {
                    let mut lu_sym_buf = MemBuffer::new(StackReq::EMPTY);
                    let symbolic_lu = SymbolicLu::analyze(
                        &pencil.union_pattern,
                        lu_options.symbolic,
                        exec,
                        &mut lu_sym_buf,
                    )?;
                    let mut par_lu_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));

                    par_for_slice(
                        0,
                        &mut slots,
                        exec,
                        MemStack::new(&mut par_lu_buf),
                        &|q, slot, lane_exec| {
                            if slot.is_some() {
                                return Ok(());
                            }

                            let shifted = pencil.build_z_b_minus_a(nodes[q].z)?;
                            let mut local_buf = MemBuffer::new(StackReq::EMPTY);
                            let lu = SparseLu::factor(
                                shifted.as_view(),
                                &symbolic_lu,
                                lu_options.numeric,
                                lane_exec,
                                &mut local_buf,
                            )?;
                            *slot = Some(ShiftedFactor::Lu(lu));
                            Ok(())
                        },
                    )?;
                }

                return Ok(slots.into_iter().map(Option::unwrap).collect());
            }
            Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
            Err(_) => {}
        }
    }

    let mut sym_buf = MemBuffer::new(StackReq::EMPTY);
    let symbolic = SymbolicLu::analyze(
        &pencil.union_pattern,
        lu_options.symbolic,
        exec,
        &mut sym_buf,
    )?;
    let lu_factors = factor_shifted_nodes_lu(pencil, &symbolic, nodes, lu_options, exec)?;
    Ok(lu_factors.into_iter().map(ShiftedFactor::Lu).collect())
}

pub(super) fn apply_half_symmetric_filter(
    factors: &[ShiftedFactor],
    nodes: &[QuadratureNode],
    rhs: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Result<(Mat<Complex<f64>>, f64, usize), SolveError> {
    let n = rhs.nrows();
    let nrhs = rhs.ncols();
    let num_nodes = factors.len();
    let mut node_results: Vec<Option<(Mat<Complex<f64>>, f64)>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut node_results,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let mut w_upper = copy_mat(rhs);
            let mut w_lower = copy_mat(rhs);
            let mut solve_buf = MemBuffer::new(StackReq::EMPTY);

            factors[q].solve_in_place(
                w_upper.view_mut(),
                ConjTrans::NoTrans,
                lane_exec,
                &mut solve_buf,
            )?;
            factors[q].solve_in_place(
                w_lower.view_mut(),
                ConjTrans::ConjTrans,
                lane_exec,
                &mut solve_buf,
            )?;

            let wq = nodes[q].weight;
            let wq_conj = wq.conj();
            let scale = wq.abs()
                * (mat_frobenius_norm(w_upper.view()) + mat_frobenius_norm(w_lower.view()));

            for i in 0..n {
                for j in 0..nrhs {
                    let upper_val = w_upper[(i, j)];
                    let lower_val = w_lower[(i, j)];
                    w_upper[(i, j)] = Arithmetic::mul_add(wq_conj, lower_val, wq * upper_val);
                }
            }

            *slot = Some((w_upper, scale));
            Ok(())
        },
    )?;

    let mut q_mat = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut quad_scale = 0.0_f64;

    for (partial, scale) in node_results.into_iter().map(Option::unwrap) {
        quad_scale += scale;

        for i in 0..n {
            for j in 0..nrhs {
                q_mat[(i, j)] += partial[(i, j)];
            }
        }
    }

    Ok((q_mat, quad_scale, 2 * num_nodes * nrhs))
}

pub(super) fn apply_one_sided_filter(
    factors: &[ShiftedFactor],
    nodes: &[QuadratureNode],
    rhs: MatrixView<'_, Complex<f64>>,
    adjoint: bool,
    exec: Executor<'_>,
) -> Result<(Mat<Complex<f64>>, f64, usize), SolveError> {
    let n = rhs.nrows();
    let nrhs = rhs.ncols();
    let num_nodes = factors.len();
    let mode = if adjoint {
        ConjTrans::ConjTrans
    } else {
        ConjTrans::NoTrans
    };
    let mut node_results: Vec<Option<(Mat<Complex<f64>>, f64)>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut node_results,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let mut sol = copy_mat(rhs);
            let mut solve_buf = MemBuffer::new(StackReq::EMPTY);

            factors[q].solve_in_place(sol.view_mut(), mode, lane_exec, &mut solve_buf)?;

            let wq = if adjoint {
                nodes[q].weight.conj()
            } else {
                nodes[q].weight
            };
            let scale = wq.abs() * mat_frobenius_norm(sol.view());

            for i in 0..n {
                for j in 0..nrhs {
                    sol[(i, j)] *= wq;
                }
            }

            *slot = Some((sol, scale));
            Ok(())
        },
    )?;

    let mut q_mat = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut quad_scale = 0.0_f64;

    for (partial, scale) in node_results.into_iter().map(Option::unwrap) {
        quad_scale += scale;

        for i in 0..n {
            for j in 0..nrhs {
                q_mat[(i, j)] += partial[(i, j)];
            }
        }
    }

    Ok((q_mat, quad_scale, num_nodes * nrhs))
}

pub(super) type TwoSidedFilterOutput = (Mat<Complex<f64>>, f64, Mat<Complex<f64>>, f64, usize);
pub(super) type TwoSidedNodePartial = (Mat<Complex<f64>>, f64, Mat<Complex<f64>>, f64);

pub(super) fn apply_two_sided_filter(
    factors: &[SparseLu<Complex<f64>, usize>],
    nodes: &[QuadratureNode],
    rhs_r: MatrixView<'_, Complex<f64>>,
    rhs_l: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Result<TwoSidedFilterOutput, SolveError> {
    let n = rhs_r.nrows();
    let nrhs = rhs_r.ncols();
    let num_nodes = factors.len();
    let mut node_results: Vec<Option<TwoSidedNodePartial>> = vec![None; num_nodes];

    let mut par_buf = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
    par_for_slice(
        0,
        &mut node_results,
        exec,
        MemStack::new(&mut par_buf),
        &|q, slot, lane_exec| {
            let mut sol_r = copy_mat(rhs_r);
            let mut sol_l = copy_mat(rhs_l);
            let mut solve_buf = MemBuffer::new(StackReq::EMPTY);

            factors[q].solve_in_place(
                sol_r.view_mut(),
                ConjTrans::NoTrans,
                lane_exec,
                &mut solve_buf,
            )?;
            factors[q].solve_in_place(
                sol_l.view_mut(),
                ConjTrans::ConjTrans,
                lane_exec,
                &mut solve_buf,
            )?;

            let wq = nodes[q].weight;
            let wq_conj = wq.conj();
            let scale_r = wq.abs() * mat_frobenius_norm(sol_r.view());
            let scale_l = wq.abs() * mat_frobenius_norm(sol_l.view());

            for i in 0..n {
                for j in 0..nrhs {
                    sol_r[(i, j)] *= wq;
                    sol_l[(i, j)] *= wq_conj;
                }
            }

            *slot = Some((sol_r, scale_r, sol_l, scale_l));
            Ok(())
        },
    )?;

    let mut q_r = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut q_l = Mat::<Complex<f64>>::zeros(n, nrhs);
    let mut total_scale_r = 0.0_f64;
    let mut total_scale_l = 0.0_f64;

    for (pr, sr, pl, sl) in node_results.into_iter().map(Option::unwrap) {
        total_scale_r += sr;
        total_scale_l += sl;

        for i in 0..n {
            for j in 0..nrhs {
                q_r[(i, j)] += pr[(i, j)];
                q_l[(i, j)] += pl[(i, j)];
            }
        }
    }

    Ok((q_r, total_scale_r, q_l, total_scale_l, 2 * num_nodes * nrhs))
}

/// Deterministic binary-fission parallel execution across independent slice slots.
pub(super) fn par_for_slice<T: Send, F>(
    base: usize,
    out: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
    f: &F,
) -> Result<(), SolveError>
where
    F: Fn(usize, &mut T, Executor<'_>) -> Result<(), SolveError> + Sync,
{
    let count = out.len();

    if exec.lanes() <= 1 || count <= 1 {
        for (offset, slot) in out.iter_mut().enumerate() {
            exec.check_cancelled()?;
            f(base + offset, slot, exec)?;
        }

        return Ok(());
    }

    let mid = count / 2;
    let (lo, hi) = out.split_at_mut(mid);
    let (rl, rr) = exec.join(
        stack,
        |le, ls| par_for_slice(base, lo, le, ls, f),
        |re, rs| par_for_slice(base + mid, hi, re, rs, f),
    );
    rl?;
    rr
}
