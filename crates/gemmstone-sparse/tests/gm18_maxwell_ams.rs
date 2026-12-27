//! Integration tests for Sprint GM18 Track B:
//! Hiptmair–Xu (2007) Auxiliary-Space Maxwell Preconditioner (`AmsPreconditioner`)
//! on genuine 3D lowest-order Nédélec hexahedral (`Q_1` edge-element) curl-curl + mass
//! FEM systems `(∇ × μ⁻¹ ∇ × + β I) E = J`.
#![forbid(unsafe_code)]

use std::f64::consts::PI;
use std::time::Instant;

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Accum, ConjTrans, Executor, MemBuffer, MemStack, Preconditioner, Scratch, SolveError,
    VectorView, VectorViewMut,
};
use gemmstone_krylov::{Cg, IterativeOptions, IterativeOutcome};
use gemmstone_sparse::iterative::ams::{AmsCycle, AmsOptions, AmsPreconditioner};
use gemmstone_sparse::{
    AmgOptions, CompressedMat, CompressedView, Coo, JacobiPreconditioner, SparseIndex, spmv,
};

/// 1D hat function `φ_a(t)` on `[0, 1]`.
#[inline]
fn hat(a: usize, t: f64) -> f64 {
    if a == 0 { 1.0 - t } else { t }
}

/// Derivative `φ'_a(t)` on `[0, 1]`.
#[inline]
fn dhat(a: usize) -> f64 {
    if a == 0 { -1.0 } else { 1.0 }
}

/// Evaluate all 12 lowest-order Nédélec hexahedral basis functions `N_e` and their curls
/// `∇ × N_e` on a physical cubic cell of side length `h` at reference coordinates `(ξ, η, ζ) ∈ [0, 1]³`.
///
/// Local edge ordering:
/// - `0..4`: x-edges `(b, c) ∈ [(0,0), (1,0), (0,1), (1,1)]`, oriented `(0, b, c) → (1, b, c)`
/// - `4..8`: y-edges `(a, c) ∈ [(0,0), (1,0), (0,1), (1,1)]`, oriented `(a, 0, c) → (a, 1, c)`
/// - `8..12`: z-edges `(a, b) ∈ [(0,0), (1,0), (0,1), (1,1)]`, oriented `(a, b, 0) → (a, b, 1)`
fn nedelec_hex_basis_and_curl(
    h: f64,
    xi: f64,
    eta: f64,
    zeta: f64,
) -> ([[f64; 3]; 12], [[f64; 3]; 12]) {
    const PAIRS: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let mut val = [[0.0; 3]; 12];
    let mut curl = [[0.0; 3]; 12];

    for (idx, &(b, c)) in PAIRS.iter().enumerate() {
        let fb = hat(b, eta);
        let fc = hat(c, zeta);
        let dfb = dhat(b);
        let dfc = dhat(c);

        val[idx] = [inv_h * fb * fc, 0.0, 0.0];
        curl[idx] = [0.0, inv_h2 * fb * dfc, -inv_h2 * dfb * fc];
    }

    for (idx, &(a, c)) in PAIRS.iter().enumerate() {
        let fa = hat(a, xi);
        let fc = hat(c, zeta);
        let dfa = dhat(a);
        let dfc = dhat(c);

        val[4 + idx] = [0.0, inv_h * fa * fc, 0.0];
        curl[4 + idx] = [-inv_h2 * fa * dfc, 0.0, inv_h2 * dfa * fc];
    }

    for (idx, &(a, b)) in PAIRS.iter().enumerate() {
        let fa = hat(a, xi);
        let fb = hat(b, eta);
        let dfa = dhat(a);
        let dfb = dhat(b);

        val[8 + idx] = [0.0, 0.0, inv_h * fa * fb];
        curl[8 + idx] = [inv_h2 * fa * dfb, -inv_h2 * dfa * fb, 0.0];
    }

    (val, curl)
}

/// Exact `12 × 12` element curl-curl stiffness matrix `K_e` and mass matrix `M_e` on a cube of
/// side length `h`, integrated exactly via `2 × 2 × 2` Gauss–Legendre quadrature.
fn nedelec_hex_element_matrices(h: f64) -> ([[f64; 12]; 12], [[f64; 12]; 12]) {
    let shift = 0.5 / 3.0_f64.sqrt();
    let gp = [0.5 - shift, 0.5 + shift];
    let w_cell = h * h * h / 8.0;

    let mut ke = [[0.0; 12]; 12];
    let mut me = [[0.0; 12]; 12];

    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let (val, curl) = nedelec_hex_basis_and_curl(h, xi, eta, zeta);

                for r in 0..12 {
                    for s in 0..12 {
                        let cdot = curl[r][0] * curl[s][0]
                            + curl[r][1] * curl[s][1]
                            + curl[r][2] * curl[s][2];
                        let vdot =
                            val[r][0] * val[s][0] + val[r][1] * val[s][1] + val[r][2] * val[s][2];

                        ke[r][s] += w_cell * cdot;
                        me[r][s] += w_cell * vdot;
                    }
                }
            }
        }
    }

    (ke, me)
}

/// Assembled 3D lowest-order Nédélec hexahedral Maxwell problem on `[0, 1]³`.
struct MaxwellHexSystem<I: SparseIndex = usize> {
    k_curl: CompressedMat<f64, I>,
    a_mat: CompressedMat<f64, I>,
    grad: CompressedMat<f64, I>,
    pi: [CompressedMat<f64, I>; 3],
    node_coords: Vec<[f64; 3]>,
    edge_midpoints: Vec<[f64; 3]>,
    edge_tangents: Vec<[f64; 3]>,
}

/// Assemble a 3D `N × N × N` lowest-order Nédélec hexahedral curl-curl + mass system on `[0, 1]³`:
/// `A = K_curl + β M`, along with exact discrete gradient `G`, exact Piola interpolation
/// `[Π_x, Π_y, Π_z]`, and nodal coordinates.
///
/// - When `pec_bc == false`: natural (PMC) boundary conditions keeping all `(N + 1)³` nodes and
///   all `3 N (N + 1)²` edges.
/// - When `pec_bc == true`: homogeneous PEC Dirichlet boundary conditions (`E × n = 0` on `∂Ω`),
///   eliminating all boundary edges and boundary nodes (`(N - 1)³` interior nodes and
///   `3 N (N - 1)²` interior edges).
fn build_maxwell_hex_3d<I: SparseIndex>(n: usize, beta: f64, pec_bc: bool) -> MaxwellHexSystem<I> {
    let h = 1.0 / (n as f64);
    let np = n + 1;
    let total_nodes = np * np * np;
    let nx_edges = n * np * np;
    let ny_edges = np * n * np;
    let nz_edges = np * np * n;
    let total_edges = nx_edges + ny_edges + nz_edges;

    let node_id = |i: usize, j: usize, k: usize| (k * np + j) * np + i;
    let x_edge_id = |i: usize, j: usize, k: usize| (k * np + j) * n + i;
    let y_edge_id = |i: usize, j: usize, k: usize| nx_edges + (k * n + j) * np + i;
    let z_edge_id = |i: usize, j: usize, k: usize| nx_edges + ny_edges + (k * np + j) * np + i;

    let is_bnd_node =
        |i: usize, j: usize, k: usize| i == 0 || i == n || j == 0 || j == n || k == 0 || k == n;

    let mut all_coords = vec![[0.0; 3]; total_nodes];
    let mut node_map: Vec<Option<usize>> = vec![None; total_nodes];
    let mut node_coords = Vec::new();

    for k in 0..np {
        for j in 0..np {
            for i in 0..np {
                let raw = node_id(i, j, k);
                let coord = [i as f64 * h, j as f64 * h, k as f64 * h];
                all_coords[raw] = coord;

                if !pec_bc || !is_bnd_node(i, j, k) {
                    node_map[raw] = Some(node_coords.len());
                    node_coords.push(coord);
                }
            }
        }
    }

    let mut edge_map: Vec<Option<usize>> = vec![None; total_edges];
    let mut edge_endpoints: Vec<(usize, usize)> = Vec::new();

    // x-edges: interior iff j ∈ 1..n and k ∈ 1..n.
    for k in 0..np {
        for j in 0..np {
            for i in 0..n {
                let raw = x_edge_id(i, j, k);
                let on_bnd = j == 0 || j == n || k == 0 || k == n;
                if !pec_bc || !on_bnd {
                    edge_map[raw] = Some(edge_endpoints.len());
                    edge_endpoints.push((node_id(i, j, k), node_id(i + 1, j, k)));
                }
            }
        }
    }

    // y-edges: interior iff i ∈ 1..n and k ∈ 1..n.
    for k in 0..np {
        for j in 0..n {
            for i in 0..np {
                let raw = y_edge_id(i, j, k);
                let on_bnd = i == 0 || i == n || k == 0 || k == n;
                if !pec_bc || !on_bnd {
                    edge_map[raw] = Some(edge_endpoints.len());
                    edge_endpoints.push((node_id(i, j, k), node_id(i, j + 1, k)));
                }
            }
        }
    }

    // z-edges: interior iff i ∈ 1..n and j ∈ 1..n.
    for k in 0..n {
        for j in 0..np {
            for i in 0..np {
                let raw = z_edge_id(i, j, k);
                let on_bnd = i == 0 || i == n || j == 0 || j == n;
                if !pec_bc || !on_bnd {
                    edge_map[raw] = Some(edge_endpoints.len());
                    edge_endpoints.push((node_id(i, j, k), node_id(i, j, k + 1)));
                }
            }
        }
    }

    let n_edges = edge_endpoints.len();
    let n_nodes = node_coords.len();
    let (ke, me) = nedelec_hex_element_matrices(h);

    let mut k_coo = Coo::<f64, I>::new(n_edges, n_edges);
    let mut a_coo = Coo::<f64, I>::new(n_edges, n_edges);

    for cz in 0..n {
        for cy in 0..n {
            for cx in 0..n {
                let local_raw = [
                    x_edge_id(cx, cy, cz),
                    x_edge_id(cx, cy + 1, cz),
                    x_edge_id(cx, cy, cz + 1),
                    x_edge_id(cx, cy + 1, cz + 1),
                    y_edge_id(cx, cy, cz),
                    y_edge_id(cx + 1, cy, cz),
                    y_edge_id(cx, cy, cz + 1),
                    y_edge_id(cx + 1, cy, cz + 1),
                    z_edge_id(cx, cy, cz),
                    z_edge_id(cx + 1, cy, cz),
                    z_edge_id(cx, cy + 1, cz),
                    z_edge_id(cx + 1, cy + 1, cz),
                ];

                for r in 0..12 {
                    let Some(gr) = edge_map[local_raw[r]] else {
                        continue;
                    };

                    for s in 0..12 {
                        let Some(gs) = edge_map[local_raw[s]] else {
                            continue;
                        };

                        let k_val = ke[r][s];
                        let a_val = k_val + beta * me[r][s];

                        if k_val != 0.0 {
                            k_coo.push(gr, gs, k_val);
                        }
                        if a_val != 0.0 {
                            a_coo.push(gr, gs, a_val);
                        }
                    }
                }
            }
        }
    }

    let mut g_coo = Coo::<f64, I>::new(n_edges, n_nodes);
    let mut pi_coo = [
        Coo::<f64, I>::new(n_edges, n_nodes),
        Coo::<f64, I>::new(n_edges, n_nodes),
        Coo::<f64, I>::new(n_edges, n_nodes),
    ];
    let mut edge_midpoints = Vec::with_capacity(n_edges);
    let mut edge_tangents = Vec::with_capacity(n_edges);

    for (e, &(u_raw, v_raw)) in edge_endpoints.iter().enumerate() {
        let xu = all_coords[u_raw];
        let xv = all_coords[v_raw];
        let dx = [xv[0] - xu[0], xv[1] - xu[1], xv[2] - xu[2]];
        edge_midpoints.push([
            0.5 * (xu[0] + xv[0]),
            0.5 * (xu[1] + xv[1]),
            0.5 * (xu[2] + xv[2]),
        ]);
        edge_tangents.push(dx);

        if let Some(u) = node_map[u_raw] {
            g_coo.push(e, u, -1.0);
            for c in 0..3 {
                if dx[c] != 0.0 {
                    pi_coo[c].push(e, u, 0.5 * dx[c]);
                }
            }
        }

        if let Some(v) = node_map[v_raw] {
            g_coo.push(e, v, 1.0);
            for c in 0..3 {
                if dx[c] != 0.0 {
                    pi_coo[c].push(e, v, 0.5 * dx[c]);
                }
            }
        }
    }

    let (k_curl, _) = k_coo.compile_csr().unwrap();
    let (a_mat, _) = a_coo.compile_csr().unwrap();
    let (grad, _) = g_coo.compile_csr().unwrap();
    let [p0, p1, p2] = pi_coo;
    let (pi0, _) = p0.compile_csr().unwrap();
    let (pi1, _) = p1.compile_csr().unwrap();
    let (pi2, _) = p2.compile_csr().unwrap();

    MaxwellHexSystem {
        k_curl,
        a_mat,
        grad,
        pi: [pi0, pi1, pi2],
        node_coords,
        edge_midpoints,
        edge_tangents,
    }
}

/// Build a smooth physically consistent manufactured electric field `E_true = E_curl + G φ`
/// and corresponding right-hand side `J = A E_true` containing both smooth solenoidal curl
/// modes and irrotational gradient modes.
fn manufactured_maxwell_rhs<I: SparseIndex>(
    sys: &MaxwellHexSystem<I>,
    seed: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n_edges = sys.a_mat.nrows();
    let n_nodes = sys.grad.ncols();

    let mut x_true = vec![0.0; n_edges];
    for e in 0..n_edges {
        let [mx, my, mz] = sys.edge_midpoints[e];
        let [tx, ty, tz] = sys.edge_tangents[e];
        let field = [
            (PI * my).sin() * (PI * mz).sin() + 0.3 * (2.0 * PI * my).sin(),
            (PI * mz).sin() * (PI * mx).sin() - 0.25 * (2.0 * PI * mz).sin(),
            (PI * mx).sin() * (PI * my).sin() + 0.2 * (2.0 * PI * mx).sin(),
        ];
        x_true[e] = field[0] * tx + field[1] * ty + field[2] * tz;
    }

    // Add a smooth nodal gradient component G φ (exciting the near-kernel of K_curl).
    let phi: Vec<f64> = sys
        .node_coords
        .iter()
        .enumerate()
        .map(|(i, &[x, y, z])| {
            (PI * x).sin() * (PI * y).sin() * (PI * z).sin()
                + 0.25 * (2.0 * PI * x + 0.1 * (seed as f64)).cos() * (PI * y).sin()
                + 0.05 * ((i as f64) * 0.31 + (seed as f64)).sin()
        })
        .collect();

    if n_nodes > 0 {
        spmv(
            sys.grad.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&phi),
            VectorViewMut::from_slice(&mut x_true),
            Accum::Add,
            1.0,
        )
        .unwrap();
    }

    let mut rhs = vec![0.0; n_edges];
    spmv(
        sys.a_mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut rhs),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    (x_true, rhs)
}

fn deterministic_vec(n: usize, seed: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let x = (i + 1) as f64;
            let s = (seed + 1) as f64;
            (0.37 * x + 1.13 * s).sin() + 0.5 * (0.19 * x * s + 0.7).cos()
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn rel_residual<I: SparseIndex>(a: CompressedView<'_, f64, I>, x: &[f64], b: &[f64]) -> f64 {
    let mut r = b.to_vec();
    spmv(
        a,
        ConjTrans::NoTrans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut r),
        Accum::Add,
        -1.0,
    )
    .unwrap();

    let b_norm = l2_norm(b);
    if b_norm == 0.0 {
        l2_norm(&r)
    } else {
        l2_norm(&r) / b_norm
    }
}

fn estimate_precond_norm(precond: &AmsPreconditioner, buf: &mut MemBuffer) -> f64 {
    let n = precond.dim();
    let mut v = deterministic_vec(n, 55);
    let n0 = l2_norm(&v);
    for val in &mut v {
        *val /= n0;
    }

    let mut w = vec![0.0; n];
    let mut norm = 0.0_f64;

    for _ in 0..12 {
        precond
            .apply(
                VectorView::from_slice(&v),
                VectorViewMut::from_slice(&mut w),
                Executor::Seq,
                MemStack::new(buf),
            )
            .unwrap();
        norm = l2_norm(&w);
        if norm == 0.0 {
            break;
        }
        for i in 0..n {
            v[i] = w[i] / norm;
        }
    }

    norm
}

fn solve_cg<I: SparseIndex, P: Preconditioner<f64>>(
    a: &CompressedMat<f64, I>,
    precond: &P,
    rhs: &[f64],
    rtol: f64,
    max_iters: usize,
    exec: Executor<'_>,
) -> (Vec<f64>, IterativeOutcome<f64>) {
    let opts = IterativeOptions {
        max_iterations: max_iters,
        rtol,
        atol: 0.0,
        ..IterativeOptions::default()
    };
    let plan = Cg::new::<f64>()
        .max_iterations(opts.max_iterations)
        .rtol(opts.rtol)
        .atol(opts.atol)
        .prepare(a, precond)
        .unwrap();

    let mut x = vec![0.0_f64; rhs.len()];
    let mut buf = MemBuffer::new(plan.scratch_req(exec));
    let outcome = plan
        .solve_in_place(
            VectorView::from_slice(rhs),
            VectorViewMut::from_slice(&mut x),
            exec,
            Scratch::Fixed(MemStack::new(&mut buf)),
        )
        .unwrap();

    (x, outcome)
}

#[test]
fn discrete_de_rham_sequence_curl_of_grad_is_exact_zero() {
    for pec_bc in [false, true] {
        let sys = build_maxwell_hex_3d::<usize>(4, 1e-4, pec_bc);
        let n_edges = sys.a_mat.nrows();
        let n_nodes = sys.grad.ncols();
        let mut max_err = 0.0_f64;

        let mut g_phi = vec![0.0; n_edges];
        let mut kg_phi = vec![0.0; n_edges];

        for seed in 0..8 {
            let phi = deterministic_vec(n_nodes, seed);

            spmv(
                sys.grad.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&phi),
                VectorViewMut::from_slice(&mut g_phi),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            spmv(
                sys.k_curl.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&g_phi),
                VectorViewMut::from_slice(&mut kg_phi),
                Accum::Replace,
                1.0,
            )
            .unwrap();

            let err = kg_phi.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            max_err = max_err.max(err);
        }

        assert!(
            max_err < 1e-13,
            "expected ||K_curl * G||_inf < 1e-13 for pec_bc={pec_bc}, got {max_err:.3e}"
        );
    }
}

#[test]
fn ams_preconditioner_is_strictly_symmetric_positive_definite() {
    for pec_bc in [false, true] {
        let sys = build_maxwell_hex_3d::<usize>(5, 1e-4, pec_bc);
        let n = sys.a_mat.nrows();

        for cycle in [AmsCycle::SymmetricMultiplicative, AmsCycle::Additive] {
            for direct_limit in [256usize, 32] {
                let opts = AmsOptions::default()
                    .with_cycle(cycle)
                    .with_direct_coarse_limit(direct_limit);

                let ams = if pec_bc {
                    AmsPreconditioner::build_with_pi(
                        sys.a_mat.as_view(),
                        sys.grad.as_view(),
                        [
                            sys.pi[0].as_view(),
                            sys.pi[1].as_view(),
                            sys.pi[2].as_view(),
                        ],
                        opts,
                    )
                    .unwrap()
                } else {
                    AmsPreconditioner::build(
                        sys.a_mat.as_view(),
                        sys.grad.as_view(),
                        &sys.node_coords,
                        opts,
                    )
                    .unwrap()
                };

                let mut buf = MemBuffer::new(ams.scratch_req(Executor::Seq));
                let norm_b = estimate_precond_norm(&ams, &mut buf).max(1e-30);
                let mut bx = vec![0.0; n];
                let mut by = vec![0.0; n];

                for trial in 0..4 {
                    let x = deterministic_vec(n, 2 * trial);
                    let y = deterministic_vec(n, 2 * trial + 1);

                    ams.apply(
                        VectorView::from_slice(&x),
                        VectorViewMut::from_slice(&mut bx),
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();
                    ams.apply(
                        VectorView::from_slice(&y),
                        VectorViewMut::from_slice(&mut by),
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();

                    let xt_by = dot(&x, &by);
                    let yt_bx = dot(&y, &bx);
                    let xt_bx = dot(&x, &bx);
                    let yt_by = dot(&y, &by);
                    let scale = (l2_norm(&x) * l2_norm(&y) * norm_b).max(1e-30);
                    let sym_err = (xt_by - yt_bx).abs() / scale;

                    assert!(
                        sym_err < 5e-13,
                        "symmetry error {sym_err:.3e} >= 5e-13 (pec_bc={pec_bc}, cycle={cycle:?}, direct_limit={direct_limit})"
                    );
                    assert!(
                        xt_bx > 0.0 && yt_by > 0.0,
                        "expected strictly positive definite B_AMS: xt_bx={xt_bx}, yt_by={yt_by}"
                    );

                    // Verify machine-epsilon vector-normalized symmetry on PEC and Additive cycles.
                    if pec_bc || cycle == AmsCycle::Additive {
                        let strict_scale = (l2_norm(&x) * l2_norm(&by))
                            .max(l2_norm(&y) * l2_norm(&bx))
                            .max(1e-30);
                        let strict_err = (xt_by - yt_bx).abs() / strict_scale;
                        assert!(
                            strict_err < 1e-14,
                            "strict symmetry error {strict_err:.3e} >= 1e-14 (pec_bc={pec_bc}, cycle={cycle:?})"
                        );
                    }
                }

                // Verify Trans and ConjTrans coincide identically with NoTrans.
                let r = deterministic_vec(n, 17);
                let mut z_no = vec![0.0; n];
                let mut z_tr = vec![0.0; n];
                let mut z_ct = vec![0.0; n];

                ams.apply_trans(
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&r),
                    VectorViewMut::from_slice(&mut z_no),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                ams.apply_trans(
                    ConjTrans::Trans,
                    VectorView::from_slice(&r),
                    VectorViewMut::from_slice(&mut z_tr),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                ams.apply_trans(
                    ConjTrans::ConjTrans,
                    VectorView::from_slice(&r),
                    VectorViewMut::from_slice(&mut z_ct),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                assert_eq!(z_no, z_tr);
                assert_eq!(z_no, z_ct);
            }
        }
    }
}

#[test]
fn ams_mesh_independence_across_3d_refinements_pmc_and_pec() {
    let beta = 1e-4_f64;
    let rtol = 1e-10_f64;
    let opts = AmsOptions::default()
        .with_cycle(AmsCycle::SymmetricMultiplicative)
        .with_direct_coarse_limit(32);

    // 1. Natural (PMC) BC using AmsPreconditioner::build (automatic Π construction).
    let mut pmc_ams_iters = Vec::new();
    let mut pmc_jac_iters = Vec::new();

    for n_cells in [4usize, 6, 8] {
        let sys = build_maxwell_hex_3d::<usize>(n_cells, beta, false);
        let n_edges = sys.a_mat.nrows();
        let (x_true, rhs) = manufactured_maxwell_rhs(&sys, 100 + n_cells);

        let ams = AmsPreconditioner::build(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            &sys.node_coords,
            opts,
        )
        .unwrap();
        let stats = ams.stats();

        assert_eq!(stats.num_edges, n_edges);
        assert_eq!(stats.num_nodes, (n_cells + 1).pow(3));
        assert!(stats.has_potential_subspace);
        assert!(
            stats.potential_amg_levels >= 2,
            "expected multi-level potential AMG on PMC {n_cells}^3, got {stats:?}"
        );
        assert!(
            stats.vector_amg_levels.iter().all(|&lvl| lvl >= 2),
            "expected multi-level vector AMG on PMC {n_cells}^3, got {stats:?}"
        );

        let (x_ams, out_ams) = solve_cg(&sys.a_mat, &ams, &rhs, rtol, 100, Executor::Seq);
        out_ams.ensure_converged().unwrap();

        let res_ams = rel_residual(sys.a_mat.as_view(), &x_ams, &rhs);
        let err_ams = x_ams
            .iter()
            .zip(&x_true)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
            / l2_norm(&x_true);

        assert!(
            res_ams <= 1e-9,
            "PMC {n_cells}^3 residual too high: {res_ams:.3e}"
        );
        assert!(
            err_ams <= 1e-5,
            "PMC {n_cells}^3 solution error too high: {err_ams:.3e}"
        );
        assert!(
            out_ams.iterations() <= 25,
            "PMC {n_cells}^3 AMS-CG took {} iterations (> 25)",
            out_ams.iterations()
        );

        let jacobi = JacobiPreconditioner::from_compressed(sys.a_mat.as_view()).unwrap();
        let (_, out_jac) = solve_cg(&sys.a_mat, &jacobi, &rhs, rtol, 1500, Executor::Seq);

        pmc_ams_iters.push(out_ams.iterations());
        pmc_jac_iters.push(out_jac.iterations());

        assert!(
            out_ams.iterations() * 5 < out_jac.iterations(),
            "PMC {n_cells}^3: AMS ({}) should dramatically outperform Jacobi ({})",
            out_ams.iterations(),
            out_jac.iterations()
        );
    }

    // 2. Homogeneous PEC Dirichlet BC using AmsPreconditioner::build_with_pi.
    let mut pec_ams_iters = Vec::new();
    let mut pec_jac_iters = Vec::new();

    for n_cells in [4usize, 6, 8] {
        let sys = build_maxwell_hex_3d::<usize>(n_cells, beta, true);
        let n_edges = sys.a_mat.nrows();
        let (x_true, rhs) = manufactured_maxwell_rhs(&sys, 200 + n_cells);

        let ams = AmsPreconditioner::build_with_pi(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            [
                sys.pi[0].as_view(),
                sys.pi[1].as_view(),
                sys.pi[2].as_view(),
            ],
            opts,
        )
        .unwrap();
        let stats = ams.stats();

        assert_eq!(stats.num_edges, n_edges);
        assert_eq!(stats.num_nodes, (n_cells - 1).pow(3));
        assert!(stats.has_potential_subspace);
        if n_cells >= 6 {
            assert!(
                stats.potential_amg_levels >= 2
                    && stats.vector_amg_levels.iter().all(|&lvl| lvl >= 2),
                "expected multi-level AMG on PEC {n_cells}^3, got {stats:?}"
            );
        }

        let (x_ams, out_ams) = solve_cg(&sys.a_mat, &ams, &rhs, rtol, 100, Executor::Seq);
        out_ams.ensure_converged().unwrap();

        let res_ams = rel_residual(sys.a_mat.as_view(), &x_ams, &rhs);
        let err_ams = x_ams
            .iter()
            .zip(&x_true)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
            / l2_norm(&x_true);

        assert!(
            res_ams <= 1e-9,
            "PEC {n_cells}^3 residual too high: {res_ams:.3e}"
        );
        assert!(
            err_ams <= 1e-5,
            "PEC {n_cells}^3 solution error too high: {err_ams:.3e}"
        );
        assert!(
            out_ams.iterations() <= 25,
            "PEC {n_cells}^3 AMS-CG took {} iterations (> 25)",
            out_ams.iterations()
        );

        let jacobi = JacobiPreconditioner::from_compressed(sys.a_mat.as_view()).unwrap();
        let (_, out_jac) = solve_cg(&sys.a_mat, &jacobi, &rhs, rtol, 1500, Executor::Seq);

        pec_ams_iters.push(out_ams.iterations());
        pec_jac_iters.push(out_jac.iterations());

        assert!(
            out_ams.iterations() * 5 < out_jac.iterations(),
            "PEC {n_cells}^3: AMS ({}) should dramatically outperform Jacobi ({})",
            out_ams.iterations(),
            out_jac.iterations()
        );
    }

    // Verify mesh-independent flatness (8^3 stays within <= 3 iterations of 4^3).
    assert!(
        pmc_ams_iters[2] <= pmc_ams_iters[0] + 3,
        "PMC AMS iterations grew with mesh refinement: {pmc_ams_iters:?}"
    );
    assert!(
        pec_ams_iters[2] <= pec_ams_iters[0] + 3,
        "PEC AMS iterations grew with mesh refinement: {pec_ams_iters:?}"
    );

    eprintln!(
        "GM18 AMS mesh-independence (beta=1e-4, rtol=1e-10, 4^3/6^3/8^3):\n  PMC AMS={pmc_ams_iters:?} vs Jacobi={pmc_jac_iters:?}\n  PEC AMS={pec_ams_iters:?} vs Jacobi={pec_jac_iters:?}"
    );
}

#[test]
fn ams_beta_robustness_down_to_1e_minus_6_and_zero_direct_limit() {
    for pec_bc in [false, true] {
        let sys = build_maxwell_hex_3d::<usize>(6, 1e-6, pec_bc);
        let (_, rhs) = manufactured_maxwell_rhs(&sys, 42);
        let opts = AmsOptions::default()
            .with_direct_coarse_limit(0)
            .with_amg_options(AmgOptions::default().with_max_coarse_size(24));

        let ams = if pec_bc {
            AmsPreconditioner::build_with_pi(
                sys.a_mat.as_view(),
                sys.grad.as_view(),
                [
                    sys.pi[0].as_view(),
                    sys.pi[1].as_view(),
                    sys.pi[2].as_view(),
                ],
                opts,
            )
            .unwrap()
        } else {
            AmsPreconditioner::build(
                sys.a_mat.as_view(),
                sys.grad.as_view(),
                &sys.node_coords,
                opts,
            )
            .unwrap()
        };

        let stats = ams.stats();
        assert!(stats.has_potential_subspace);
        assert!(stats.potential_amg_levels >= 2);
        assert!(stats.vector_amg_levels.iter().all(|&l| l >= 2));

        let (x, out) = solve_cg(&sys.a_mat, &ams, &rhs, 1e-10, 100, Executor::Seq);
        out.ensure_converged().unwrap();

        let res = rel_residual(sys.a_mat.as_view(), &x, &rhs);
        assert!(res <= 1e-9, "pec_bc={pec_bc} beta=1e-6 residual {res:.3e}");
        assert!(
            out.iterations() <= 25,
            "pec_bc={pec_bc} beta=1e-6 AMS-CG took {} iterations",
            out.iterations()
        );
    }
}

#[test]
fn ams_additive_cycle_and_parallel_executor_match_sequential() {
    let sys = build_maxwell_hex_3d::<usize>(6, 1e-4, false);
    let n = sys.a_mat.nrows();
    let (_, rhs) = manufactured_maxwell_rhs(&sys, 77);

    for cycle in [AmsCycle::Additive, AmsCycle::SymmetricMultiplicative] {
        let opts = AmsOptions::default()
            .with_cycle(cycle)
            .with_direct_coarse_limit(32);
        let ams = AmsPreconditioner::build(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            &sys.node_coords,
            opts,
        )
        .unwrap();

        // Sequential CG convergence.
        let (x_seq, out_seq) = solve_cg(&sys.a_mat, &ams, &rhs, 1e-10, 100, Executor::Seq);
        out_seq.ensure_converged().unwrap();
        assert!(rel_residual(sys.a_mat.as_view(), &x_seq, &rhs) <= 1e-9);
        assert!(
            out_seq.iterations() <= 45,
            "{cycle:?} AMS-CG took {} iterations",
            out_seq.iterations()
        );

        // Multi-lane parallel apply matches sequential apply to machine precision across pool sizes.
        for threads in [2usize, 4] {
            let pool = ThreadPool::new(threads);
            let exec_par = pool.executor();

            let mut z_seq = vec![0.0; n];
            let mut z_par = vec![0.0; n];
            let mut buf_seq = MemBuffer::new(ams.scratch_req(Executor::Seq));
            let mut buf_par = MemBuffer::new(ams.scratch_req(exec_par));

            ams.apply(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_seq),
                Executor::Seq,
                MemStack::new(&mut buf_seq),
            )
            .unwrap();
            ams.apply(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_par),
                exec_par,
                MemStack::new(&mut buf_par),
            )
            .unwrap();

            let diff: f64 = z_seq
                .iter()
                .zip(&z_par)
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(
                diff <= 1e-13 * l2_norm(&z_seq).max(1.0),
                "parallel ({threads} threads) vs sequential {cycle:?} diff={diff:.3e}"
            );
        }
    }
}

#[test]
fn ams_zero_warm_loop_scratch_reuse_and_strided_views() {
    let sys = build_maxwell_hex_3d::<usize>(5, 1e-4, false);
    let n = sys.a_mat.nrows();

    for cycle in [AmsCycle::SymmetricMultiplicative, AmsCycle::Additive] {
        let opts = AmsOptions::default()
            .with_cycle(cycle)
            .with_direct_coarse_limit(32);
        let ams = AmsPreconditioner::build(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            &sys.node_coords,
            opts,
        )
        .unwrap();

        let req = ams.apply_scratch_req(Executor::Seq);
        let mut fixed_buf = MemBuffer::new(req);
        let mut z = vec![0.0; n];

        // Reject undersized fixed stack (proves strict MemStack accounting).
        let r0 = deterministic_vec(n, 0);
        let err = ams.apply(
            VectorView::from_slice(&r0),
            VectorViewMut::from_slice(&mut z),
            Executor::Seq,
            MemStack::new(&mut []),
        );
        assert!(
            matches!(err, Err(SolveError::InsufficientScratch { .. })),
            "expected InsufficientScratch on empty MemStack, got {err:?}"
        );

        // Reuse the single pre-allocated MemBuffer across repeated apply calls.
        for k in 0..8 {
            let rk = deterministic_vec(n, k);
            ams.apply(
                VectorView::from_slice(&rk),
                VectorViewMut::from_slice(&mut z),
                Executor::Seq,
                MemStack::new(&mut fixed_buf),
            )
            .unwrap();
            assert!(dot(&rk, &z) > 0.0);
        }

        // Reuse a single pre-allocated CG scratch buffer across multiple full solves.
        let plan = Cg::new::<f64>()
            .max_iterations(60)
            .rtol(1e-10)
            .prepare(&sys.a_mat, &ams)
            .unwrap();
        let mut cg_buf = MemBuffer::new(plan.scratch_req(Executor::Seq));
        let mut x = vec![0.0; n];

        for seed in 0..3 {
            let (_, rhs) = manufactured_maxwell_rhs(&sys, seed);
            x.fill(0.0);
            let out = plan
                .solve_in_place(
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut x),
                    Executor::Seq,
                    Scratch::Fixed(MemStack::new(&mut cg_buf)),
                )
                .unwrap();
            out.ensure_converged().unwrap();
            assert!(rel_residual(sys.a_mat.as_view(), &x, &rhs) <= 1e-9);
        }

        // Verify strided (non-contiguous) VectorView / VectorViewMut matches contiguous slices.
        let mut r_strided_buf = vec![0.0; 2 * n];
        let mut z_strided_buf = vec![0.0; 2 * n];
        for i in 0..n {
            r_strided_buf[2 * i] = r0[i];
        }

        let mut z_contig = vec![0.0; n];
        ams.apply(
            VectorView::from_slice(&r0),
            VectorViewMut::from_slice(&mut z_contig),
            Executor::Seq,
            MemStack::new(&mut fixed_buf),
        )
        .unwrap();

        let r_strided = VectorView::from_strided(&r_strided_buf, n, 2).unwrap();
        let z_strided = VectorViewMut::from_strided(&mut z_strided_buf, n, 2).unwrap();
        ams.apply(
            r_strided,
            z_strided,
            Executor::Seq,
            MemStack::new(&mut fixed_buf),
        )
        .unwrap();

        for i in 0..n {
            assert!((z_strided_buf[2 * i] - z_contig[i]).abs() <= 1e-14);
        }
    }
}

#[test]
fn ams_zero_beta_mode_and_automatic_zero_beta_detection() {
    let sys_beta = build_maxwell_hex_3d::<usize>(4, 1e-4, true);
    let opts_zero = AmsOptions::default()
        .with_zero_beta_mode(true)
        .with_direct_coarse_limit(32);

    // Explicit zero_beta_mode skips the scalar potential subspace.
    let ams_explicit = AmsPreconditioner::build_with_pi(
        sys_beta.a_mat.as_view(),
        sys_beta.grad.as_view(),
        [
            sys_beta.pi[0].as_view(),
            sys_beta.pi[1].as_view(),
            sys_beta.pi[2].as_view(),
        ],
        opts_zero,
    )
    .unwrap();
    let stats_explicit = ams_explicit.stats();

    assert!(!stats_explicit.has_potential_subspace);
    assert_eq!(stats_explicit.potential_amg_levels, 0);
    assert!(stats_explicit.vector_amg_levels.iter().all(|&l| l >= 1));

    // Automatic detection when β = 0 (pure K_curl, where Gᵀ K_curl G == 0).
    let sys_pure = build_maxwell_hex_3d::<usize>(4, 0.0, true);
    let ams_auto = AmsPreconditioner::build_with_pi(
        sys_pure.a_mat.as_view(),
        sys_pure.grad.as_view(),
        [
            sys_pure.pi[0].as_view(),
            sys_pure.pi[1].as_view(),
            sys_pure.pi[2].as_view(),
        ],
        AmsOptions::default().with_direct_coarse_limit(32),
    )
    .unwrap();
    let stats_auto = ams_auto.stats();

    assert!(!stats_auto.has_potential_subspace);
    assert_eq!(stats_auto.potential_amg_levels, 0);
    assert!(stats_auto.vector_amg_levels.iter().all(|&l| l >= 1));

    // Applying AMS on pure curl-curl still yields a finite, symmetric, positive-definite action.
    let n = sys_pure.a_mat.nrows();
    let x = deterministic_vec(n, 3);
    let y = deterministic_vec(n, 4);
    let mut bx = vec![0.0; n];
    let mut by = vec![0.0; n];
    let mut buf = MemBuffer::new(ams_auto.scratch_req(Executor::Seq));

    ams_auto
        .apply(
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut bx),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    ams_auto
        .apply(
            VectorView::from_slice(&y),
            VectorViewMut::from_slice(&mut by),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    let sym_err = (dot(&x, &by) - dot(&y, &bx)).abs() / (l2_norm(&x) * l2_norm(&by)).max(1e-30);
    assert!(sym_err < 1e-13, "zero-beta symmetry error {sym_err:.3e}");
    assert!(dot(&x, &bx) > 0.0);
}

#[test]
fn ams_supports_u32_indices_csc_inputs_and_edge_cases() {
    // 1. u32 indices + CSC storage order.
    let sys = build_maxwell_hex_3d::<u32>(4, 1e-4, false);
    let a_csc = sys.a_mat.to_csc().unwrap();
    let g_csc = sys.grad.to_csc().unwrap();
    let (_, rhs) = manufactured_maxwell_rhs(&sys, 99);

    let ams = AmsPreconditioner::build(
        a_csc.as_view(),
        g_csc.as_view(),
        &sys.node_coords,
        AmsOptions::default().with_direct_coarse_limit(32),
    )
    .unwrap();

    let (x, out) = solve_cg(&sys.a_mat, &ams, &rhs, 1e-10, 80, Executor::Seq);
    out.ensure_converged().unwrap();
    assert!(rel_residual(sys.a_mat.as_view(), &x, &rhs) <= 1e-9);
    assert!(out.iterations() <= 25);

    // 2. Single-endpoint rows in G passed to build(...) (eliminated PEC boundary fallback).
    let sys_pec = build_maxwell_hex_3d::<usize>(4, 1e-4, true);
    let (_, rhs_pec) = manufactured_maxwell_rhs(&sys_pec, 11);
    let ams_fallback = AmsPreconditioner::build(
        sys_pec.a_mat.as_view(),
        sys_pec.grad.as_view(),
        &sys_pec.node_coords,
        AmsOptions::default(),
    )
    .unwrap();
    let (x_fb, out_fb) = solve_cg(
        &sys_pec.a_mat,
        &ams_fallback,
        &rhs_pec,
        1e-10,
        80,
        Executor::Seq,
    );
    out_fb.ensure_converged().unwrap();
    assert!(rel_residual(sys_pec.a_mat.as_view(), &x_fb, &rhs_pec) <= 1e-9);

    // 3. Empty 0x0 operator edge case.
    let (empty_a, _) = Coo::<f64, usize>::new(0, 0).compile_csr().unwrap();
    let (empty_g, _) = Coo::<f64, usize>::new(0, 0).compile_csr().unwrap();
    let ams_empty = AmsPreconditioner::build(
        empty_a.as_view(),
        empty_g.as_view(),
        &[],
        AmsOptions::default(),
    )
    .unwrap();
    assert_eq!(ams_empty.dim(), 0);
    assert_eq!(ams_empty.stats().num_edges, 0);
    assert!(!ams_empty.stats().has_potential_subspace);
    ams_empty
        .apply(
            VectorView::from_slice(&[]),
            VectorViewMut::from_slice(&mut []),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();

    // 4. Planar 2D coordinates (z == 0 everywhere): Π_z is identically zero and skipped cleanly.
    let mut flat_coords = sys.node_coords.clone();
    for p in &mut flat_coords {
        p[2] = 0.0;
    }
    let ams_planar = AmsPreconditioner::build(
        sys.a_mat.as_view(),
        sys.grad.as_view(),
        &flat_coords,
        AmsOptions::default(),
    )
    .unwrap();
    assert_eq!(ams_planar.stats().vector_amg_levels[2], 0);
}

#[test]
fn ams_invalid_inputs_and_error_paths() {
    let sys = build_maxwell_hex_3d::<usize>(3, 1e-4, false);
    let opts = AmsOptions::default();

    // Invalid options: zero smoother_sweeps and invalid nested AmgOptions.
    assert_eq!(
        AmsPreconditioner::build(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            &sys.node_coords,
            opts.with_smoother_sweeps(0),
        )
        .unwrap_err(),
        SolveError::InvalidOption {
            name: "smoother_sweeps",
            requirement: "at least one",
        }
    );
    assert!(matches!(
        AmsPreconditioner::build(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            &sys.node_coords,
            opts.with_amg_options(AmgOptions::default().with_strength_threshold(1.5)),
        ),
        Err(SolveError::InvalidOption { .. })
    ));

    // NonSquare A.
    let mut rect_coo = Coo::<f64, usize>::new(3, 4);
    rect_coo.push(0, 0, 1.0);
    let (rect, _) = rect_coo.compile_csr().unwrap();
    assert_eq!(
        AmsPreconditioner::build(rect.as_view(), sys.grad.as_view(), &sys.node_coords, opts)
            .unwrap_err(),
        SolveError::NonSquare
    );

    // DimensionMismatch: discrete_grad rows != A.nrows().
    let mut bad_g_coo = Coo::<f64, usize>::new(2, sys.node_coords.len());
    bad_g_coo.push(0, 0, 1.0);
    let (bad_g, _) = bad_g_coo.compile_csr().unwrap();
    assert!(matches!(
        AmsPreconditioner::build(sys.a_mat.as_view(), bad_g.as_view(), &sys.node_coords, opts),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // DimensionMismatch: node_coords length != discrete_grad.ncols().
    assert!(matches!(
        AmsPreconditioner::build(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            &sys.node_coords[..sys.node_coords.len() - 1],
            opts,
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // DimensionMismatch: mismatched Pi matrix shape in build_with_pi.
    assert!(matches!(
        AmsPreconditioner::build_with_pi(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            [bad_g.as_view(), sys.pi[1].as_view(), sys.pi[2].as_view()],
            opts,
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // NonFinite in A, discrete_grad, node_coords, and Pi.
    let mut nan_a_coo = Coo::<f64, usize>::new(2, 2);
    nan_a_coo.push(0, 0, f64::NAN);
    nan_a_coo.push(1, 1, 1.0);
    let (nan_a, _) = nan_a_coo.compile_csr().unwrap();
    let mut g2_coo = Coo::<f64, usize>::new(2, 2);
    g2_coo.push(0, 0, -1.0);
    g2_coo.push(0, 1, 1.0);
    let (g2, _) = g2_coo.compile_csr().unwrap();
    let coords2 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];

    assert_eq!(
        AmsPreconditioner::build(nan_a.as_view(), g2.as_view(), &coords2, opts).unwrap_err(),
        SolveError::NonFinite
    );

    let mut bad_coords = sys.node_coords.clone();
    bad_coords[0][1] = f64::INFINITY;
    assert_eq!(
        AmsPreconditioner::build(sys.a_mat.as_view(), sys.grad.as_view(), &bad_coords, opts)
            .unwrap_err(),
        SolveError::NonFinite
    );

    let mut nan_pi_coo = Coo::<f64, usize>::new(sys.a_mat.nrows(), sys.grad.ncols());
    nan_pi_coo.push(0, 0, f64::NAN);
    let (nan_pi, _) = nan_pi_coo.compile_csr().unwrap();
    assert_eq!(
        AmsPreconditioner::build_with_pi(
            sys.a_mat.as_view(),
            sys.grad.as_view(),
            [nan_pi.as_view(), sys.pi[1].as_view(), sys.pi[2].as_view()],
            opts,
        )
        .unwrap_err(),
        SolveError::NonFinite
    );

    // Apply dimension mismatch on r and z.
    let ams = AmsPreconditioner::build(
        sys.a_mat.as_view(),
        sys.grad.as_view(),
        &sys.node_coords,
        opts,
    )
    .unwrap();
    let n = ams.dim();
    let mut buf = MemBuffer::new(ams.scratch_req(Executor::Seq));
    let mut z = vec![0.0; n];

    assert!(matches!(
        ams.apply(
            VectorView::from_slice(&vec![0.0; n - 1]),
            VectorViewMut::from_slice(&mut z),
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        ams.apply(
            VectorView::from_slice(&vec![0.0; n]),
            VectorViewMut::from_slice(&mut z[..n - 1]),
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));
}

#[test]
fn ams_rotated_unstructured_axis_overlap_is_unconditionally_spd_and_converges() {
    // Rotate all 3D mesh node coordinates by an arbitrary SO(3) rotation so every single edge
    // has nonzero tangent components in all 3 axes (max_axis_overlap == 3, mirroring unstructured
    // tetrahedral meshes where Π_x, Π_y, Π_z all overlap on every edge).
    let (s1, c1) = 0.61_f64.sin_cos();
    let (s2, c2) = 0.73_f64.sin_cos();
    let (s3, c3) = 0.52_f64.sin_cos();
    let rot = [
        [c1 * c2, c1 * s2 * s3 - s1 * c3, c1 * s2 * c3 + s1 * s3],
        [s1 * c2, s1 * s2 * s3 + c1 * c3, s1 * s2 * c3 - c1 * s3],
        [-s2, c2 * s3, c2 * c3],
    ];
    let rotate = |p: [f64; 3]| -> [f64; 3] {
        [
            rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2],
            rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2],
            rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2],
        ]
    };

    let sys = build_maxwell_hex_3d::<usize>(6, 1e-4, false);
    let n = sys.a_mat.nrows();
    let rotated_coords: Vec<[f64; 3]> = sys.node_coords.iter().copied().map(rotate).collect();
    let (_, rhs) = manufactured_maxwell_rhs(&sys, 313);

    let pool = ThreadPool::new(4);
    let exec_par = pool.executor();

    for cycle in [AmsCycle::SymmetricMultiplicative, AmsCycle::Additive] {
        for direct_limit in [256usize, 32] {
            let opts = AmsOptions::default()
                .with_cycle(cycle)
                .with_direct_coarse_limit(direct_limit);
            let ams = AmsPreconditioner::build(
                sys.a_mat.as_view(),
                sys.grad.as_view(),
                &rotated_coords,
                opts,
            )
            .unwrap();

            // 1. Strict SPD symmetry across random test vectors.
            let mut buf = MemBuffer::new(ams.scratch_req(Executor::Seq));
            let norm_b = estimate_precond_norm(&ams, &mut buf).max(1e-30);
            let mut bx = vec![0.0; n];
            let mut by = vec![0.0; n];

            for trial in 0..4 {
                let x = deterministic_vec(n, 40 + 2 * trial);
                let y = deterministic_vec(n, 41 + 2 * trial);

                ams.apply(
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut bx),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                ams.apply(
                    VectorView::from_slice(&y),
                    VectorViewMut::from_slice(&mut by),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                let xt_by = dot(&x, &by);
                let yt_bx = dot(&y, &bx);
                let xt_bx = dot(&x, &bx);
                let yt_by = dot(&y, &by);
                let scale = (l2_norm(&x) * l2_norm(&y) * norm_b).max(1e-30);
                let sym_err = (xt_by - yt_bx).abs() / scale;

                assert!(
                    sym_err < 5e-13,
                    "rotated-axis symmetry error {sym_err:.3e} (cycle={cycle:?}, limit={direct_limit})"
                );
                assert!(
                    xt_bx > 0.0 && yt_by > 0.0,
                    "expected SPD on 3-axis overlapping rotated mesh: xt_bx={xt_bx}, yt_by={yt_by}"
                );
            }

            // 2. Parallel multi-lane apply matches sequential apply.
            let mut z_seq = vec![0.0; n];
            let mut z_par = vec![0.0; n];
            let mut buf_par = MemBuffer::new(ams.scratch_req(exec_par));

            ams.apply(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_seq),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            ams.apply(
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_par),
                exec_par,
                MemStack::new(&mut buf_par),
            )
            .unwrap();

            let par_diff = z_seq
                .iter()
                .zip(&z_par)
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(
                par_diff <= 1e-13 * l2_norm(&z_seq).max(1.0),
                "rotated-axis parallel parity diff={par_diff:.3e} (cycle={cycle:?})"
            );

            // 3. CG converges cleanly on the rotated 3-axis-overlapping system.
            let (x_cg, out_cg) = solve_cg(&sys.a_mat, &ams, &rhs, 1e-10, 100, Executor::Seq);
            out_cg.ensure_converged().unwrap();
            let res = rel_residual(sys.a_mat.as_view(), &x_cg, &rhs);
            assert!(
                res <= 1e-9,
                "rotated-axis CG residual {res:.3e} (cycle={cycle:?}, limit={direct_limit})"
            );
            if cycle == AmsCycle::SymmetricMultiplicative {
                assert!(
                    out_cg.iterations() <= 25,
                    "rotated-axis SymmetricMultiplicative CG took {} iters (> 25)",
                    out_cg.iterations()
                );
            }
        }
    }
}

#[test]
fn ams_parallel_four_subspace_setup_matches_sequential_bit_identically() {
    let beta = 1e-4_f64;
    let rtol = 1e-10_f64;
    let opts = AmsOptions::default()
        .with_cycle(AmsCycle::SymmetricMultiplicative)
        .with_direct_coarse_limit(32);

    let pool4 = ThreadPool::new(4);
    let exec4 = pool4.executor();
    let pool2 = ThreadPool::new(2);
    let exec2 = pool2.executor();

    // 1. PMC (build_with_executor) on 8^3 multi-level Maxwell system.
    let sys_pmc = build_maxwell_hex_3d::<usize>(8, beta, false);
    let (_, rhs_pmc) = manufactured_maxwell_rhs(&sys_pmc, 501);

    let t_seq_pmc = Instant::now();
    let ams_pmc_seq = AmsPreconditioner::build(
        sys_pmc.a_mat.as_view(),
        sys_pmc.grad.as_view(),
        &sys_pmc.node_coords,
        opts,
    )
    .unwrap();
    let seq_pmc_ms = t_seq_pmc.elapsed().as_secs_f64() * 1e3;

    let t_par4_pmc = Instant::now();
    let ams_pmc_par4 = AmsPreconditioner::build_with_executor(
        sys_pmc.a_mat.as_view(),
        sys_pmc.grad.as_view(),
        &sys_pmc.node_coords,
        opts,
        exec4,
    )
    .unwrap();
    let par4_pmc_ms = t_par4_pmc.elapsed().as_secs_f64() * 1e3;

    let ams_pmc_par2 = AmsPreconditioner::build_with_executor(
        sys_pmc.a_mat.as_view(),
        sys_pmc.grad.as_view(),
        &sys_pmc.node_coords,
        opts,
        exec2,
    )
    .unwrap();

    assert_eq!(ams_pmc_seq.stats(), ams_pmc_par4.stats());
    assert_eq!(ams_pmc_seq.stats(), ams_pmc_par2.stats());

    // Verify bit-identical apply on Executor::Seq (proves bit-identical Galerkin + AMG setup).
    let n_pmc = sys_pmc.a_mat.nrows();
    let mut z_seq = vec![0.0; n_pmc];
    let mut z_par4_seq_apply = vec![0.0; n_pmc];
    let mut buf_pmc = MemBuffer::new(ams_pmc_seq.scratch_req(Executor::Seq));

    ams_pmc_seq
        .apply(
            VectorView::from_slice(&rhs_pmc),
            VectorViewMut::from_slice(&mut z_seq),
            Executor::Seq,
            MemStack::new(&mut buf_pmc),
        )
        .unwrap();
    ams_pmc_par4
        .apply(
            VectorView::from_slice(&rhs_pmc),
            VectorViewMut::from_slice(&mut z_par4_seq_apply),
            Executor::Seq,
            MemStack::new(&mut buf_pmc),
        )
        .unwrap();
    assert_eq!(
        z_seq, z_par4_seq_apply,
        "parallel 4-subspace build_with_executor must produce bit-identical preconditioner action"
    );

    let (x_pmc_seq, out_pmc_seq) = solve_cg(
        &sys_pmc.a_mat,
        &ams_pmc_seq,
        &rhs_pmc,
        rtol,
        100,
        Executor::Seq,
    );
    let (x_pmc_par, out_pmc_par) =
        solve_cg(&sys_pmc.a_mat, &ams_pmc_par4, &rhs_pmc, rtol, 100, exec4);
    out_pmc_seq.ensure_converged().unwrap();
    out_pmc_par.ensure_converged().unwrap();

    assert_eq!(out_pmc_seq.iterations(), out_pmc_par.iterations());
    let pmc_diff = x_pmc_seq
        .iter()
        .zip(&x_pmc_par)
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
        / l2_norm(&x_pmc_seq).max(1.0);
    assert!(
        pmc_diff < 1e-13,
        "PMC 8^3 parallel setup + solve CG diff {pmc_diff:.3e} >= 1e-13"
    );

    // 2. PEC (build_with_pi_and_executor) on 8^3 multi-level Maxwell system.
    let sys_pec = build_maxwell_hex_3d::<usize>(8, beta, true);
    let (_, rhs_pec) = manufactured_maxwell_rhs(&sys_pec, 502);
    let pi_views = [
        sys_pec.pi[0].as_view(),
        sys_pec.pi[1].as_view(),
        sys_pec.pi[2].as_view(),
    ];

    let t_seq_pec = Instant::now();
    let ams_pec_seq = AmsPreconditioner::build_with_pi(
        sys_pec.a_mat.as_view(),
        sys_pec.grad.as_view(),
        pi_views,
        opts,
    )
    .unwrap();
    let seq_pec_ms = t_seq_pec.elapsed().as_secs_f64() * 1e3;

    let t_par4_pec = Instant::now();
    let ams_pec_par4 = AmsPreconditioner::build_with_pi_and_executor(
        sys_pec.a_mat.as_view(),
        sys_pec.grad.as_view(),
        pi_views,
        opts,
        exec4,
    )
    .unwrap();
    let par4_pec_ms = t_par4_pec.elapsed().as_secs_f64() * 1e3;

    assert_eq!(ams_pec_seq.stats(), ams_pec_par4.stats());

    let (x_pec_seq, out_pec_seq) = solve_cg(
        &sys_pec.a_mat,
        &ams_pec_seq,
        &rhs_pec,
        rtol,
        100,
        Executor::Seq,
    );
    let (x_pec_par, out_pec_par) =
        solve_cg(&sys_pec.a_mat, &ams_pec_par4, &rhs_pec, rtol, 100, exec4);
    out_pec_seq.ensure_converged().unwrap();
    out_pec_par.ensure_converged().unwrap();

    assert_eq!(out_pec_seq.iterations(), out_pec_par.iterations());
    let pec_diff = x_pec_seq
        .iter()
        .zip(&x_pec_par)
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
        / l2_norm(&x_pec_seq).max(1.0);
    assert!(
        pec_diff < 1e-13,
        "PEC 8^3 parallel setup + solve CG diff {pec_diff:.3e} >= 1e-13"
    );

    // 3. Zero-beta mode with build_with_pi_and_executor on 4 threads matches Seq.
    let zero_opts = opts.with_zero_beta_mode(true);
    let ams_zb_seq = AmsPreconditioner::build_with_pi(
        sys_pec.a_mat.as_view(),
        sys_pec.grad.as_view(),
        pi_views,
        zero_opts,
    )
    .unwrap();
    let ams_zb_par4 = AmsPreconditioner::build_with_pi_and_executor(
        sys_pec.a_mat.as_view(),
        sys_pec.grad.as_view(),
        pi_views,
        zero_opts,
        exec4,
    )
    .unwrap();
    assert_eq!(ams_zb_seq.stats(), ams_zb_par4.stats());
    assert!(!ams_zb_par4.stats().has_potential_subspace);

    eprintln!(
        "GM19 AMS 8^3 parallel 4-subspace setup:\n  PMC: seq={seq_pmc_ms:.2}ms vs par4={par4_pmc_ms:.2}ms (iters={}, diff={pmc_diff:.2e})\n  PEC: seq={seq_pec_ms:.2}ms vs par4={par4_pec_ms:.2}ms (iters={}, diff={pec_diff:.2e})",
        out_pmc_par.iterations(),
        out_pec_par.iterations(),
    );
}
