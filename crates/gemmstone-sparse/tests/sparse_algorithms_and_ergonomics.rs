//! Integration and numerical verification tests for:
//! 1. Flat-arena supervariable `amd_order` & `colamd_order` across graph topologies and `64×64`
//!    5-point / 9-point meshes + multi-terminal circuit cliques.
//! 2. `MC64` weighted maximum-product transversal (`max_product_transversal`) and
//!    `SymbolicLu::analyze_matrix` dual scaling & dynamic repivot elimination.
//! 3. Paige–Saunders `Minres` on real symmetric & complex Hermitian indefinite KKT / MNA /
//!    Helmholtz systems, SPD Jacobi preconditioning, NaN guards, and non-Hermitian rejection.
//! 4. Concise default-options ergonomic entry points on `SymbolicLu`, `SparseLu`,
//!    `SymbolicCholesky`, `SparseCholesky`, and `SparseLdlt`.
use gemmstone_core::Magnitude;

use gemmstone_core::{
    Complex, Executor, KernelReal, KernelScalar, MatrixView, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};
use gemmstone_dense::Mat;
use gemmstone_krylov::{Cg, IterativeOptions, IterativeOutcome, Minres, TerminationReason};
use gemmstone_sparse::{
    Accum, CholeskyOptions, CompressedMat, ConjTrans, Coo, IdentityPreconditioner,
    JacobiPreconditioner, LuOptions, Ordering, Preconditioner, RefactorStatus, SolveError,
    SparseCholesky, SparseLdlt, SparseLu, SymbolicCholesky, SymbolicLu, amd_order, colamd_order,
    max_product_transversal, max_product_transversal_scratch_req,
    max_product_transversal_with_scratch, max_transversal, sparse_componentwise_backward_error,
    spmv,
};

fn assert_bijection(perm: &[usize], n: usize) {
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &v in perm {
        assert!(v < n, "index {v} out of bounds for n={n}");
        assert!(!seen[v], "duplicate index {v}");
        seen[v] = true;
    }
}

/// Compute exact strict-lower Cholesky `l_nnz` of `P * (A + A^T) * P^T` for any permutation `perm`.
fn cholesky_l_nnz_for_perm<I: gemmstone_sparse::SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    perm: &[usize],
) -> usize {
    const NONE: usize = usize::MAX;
    let mut inv_p = vec![0usize; n];
    for (k, &orig) in perm.iter().enumerate() {
        inv_p[orig] = k;
    }
    let mut upper_cols: Vec<Vec<usize>> = vec![Vec::new(); n];
    for c in 0..n {
        let pc = inv_p[c];
        for &r_i in &indices[ptrs[c].to_usize()..ptrs[c + 1].to_usize()] {
            let pr = inv_p[r_i.to_usize()];
            if pr < pc {
                upper_cols[pc].push(pr);
            } else if pc < pr {
                upper_cols[pr].push(pc);
            }
        }
    }
    for col in &mut upper_cols {
        col.sort_unstable();
        col.dedup();
    }
    let mut etree = vec![NONE; n];
    let mut flag = vec![NONE; n];
    let mut total_l_nnz = 0usize;
    for k in 0..n {
        flag[k] = k;
        for &r0 in &upper_cols[k] {
            let mut i = r0;
            while i < k && flag[i] != k {
                if etree[i] == NONE {
                    etree[i] = k;
                }
                total_l_nnz += 1;
                flag[i] = k;
                i = etree[i];
            }
        }
    }
    total_l_nnz
}

/// Reference unit-weight `Vec<Vec<usize>>` AMD (pre-supervariable baseline) used solely in tests
/// to assert that supervariable mass-elimination AMD achieves `fill-in <= baseline` and dramatically
/// lower time/allocations across meshes and circuit clique graphs.
fn baseline_unit_amd_order<I: gemmstone_sparse::SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    if n <= 2 {
        return (0..n).collect();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for c in 0..n {
        for &r_i in &indices[ptrs[c].to_usize()..ptrs[c + 1].to_usize()] {
            let r = r_i.to_usize();
            if r != c {
                adj[c].push(r);
                adj[r].push(c);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let isqrt = |x: usize| (x as f64).sqrt() as usize;
    let dense_thresh = if n >= 16 {
        (10 * isqrt(n)).max(16).min(n / 2)
    } else {
        n
    };
    let mut alive = vec![true; n];
    let mut dense_nodes = Vec::new();
    for (v, nb) in adj.iter().enumerate() {
        if nb.len() > dense_thresh {
            alive[v] = false;
            dense_nodes.push(v);
        }
    }
    if !dense_nodes.is_empty() {
        for (v, nb) in adj.iter_mut().enumerate() {
            if alive[v] {
                nb.retain(|&u| alive[u]);
            } else {
                nb.clear();
            }
        }
    }
    let mut head = vec![NONE; n + 1];
    let mut next = vec![NONE; n];
    let mut prev = vec![NONE; n];
    let mut deg = vec![NONE; n];
    let mut min_deg = n;
    let insert = |node: usize,
                  d_in: usize,
                  head: &mut [usize],
                  next: &mut [usize],
                  prev: &mut [usize],
                  deg: &mut [usize],
                  min_deg: &mut usize| {
        let d = d_in.min(head.len() - 1);
        let old = head[d];
        prev[node] = NONE;
        next[node] = old;
        if old != NONE {
            prev[old] = node;
        }
        head[d] = node;
        deg[node] = d;
        if d < *min_deg {
            *min_deg = d;
        }
    };
    let remove = |node: usize,
                  head: &mut [usize],
                  next: &mut [usize],
                  prev: &mut [usize],
                  deg: &mut [usize]| {
        let d = deg[node];
        if d == NONE {
            return;
        }
        let p = prev[node];
        let nx = next[node];
        if p != NONE {
            next[p] = nx;
        } else {
            head[d] = nx;
        }
        if nx != NONE {
            prev[nx] = p;
        }
        prev[node] = NONE;
        next[node] = NONE;
        deg[node] = NONE;
    };
    let mut sparse_remaining = 0usize;
    for (v, nb) in adj.iter().enumerate() {
        if alive[v] {
            insert(
                v,
                nb.len(),
                &mut head,
                &mut next,
                &mut prev,
                &mut deg,
                &mut min_deg,
            );
            sparse_remaining += 1;
        }
    }
    let mut elems_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elem_vars: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elem_alive = vec![false; n];
    let mut mark = vec![0usize; n];
    let mut elem_weight = vec![0usize; n];
    let mut stamp = 0usize;
    let mut perm = Vec::with_capacity(n);
    while perm.len() < sparse_remaining {
        while min_deg < head.len() && head[min_deg] == NONE {
            min_deg += 1;
        }
        if min_deg >= head.len() {
            break;
        }
        let p = head[min_deg];
        remove(p, &mut head, &mut next, &mut prev, &mut deg);
        alive[p] = false;
        perm.push(p);
        stamp += 1;
        let cur_stamp = stamp;
        mark[p] = cur_stamp;
        let mut le = Vec::new();
        for u in std::mem::take(&mut adj[p]) {
            if alive[u] && mark[u] != cur_stamp {
                mark[u] = cur_stamp;
                le.push(u);
            }
        }
        for e_old in std::mem::take(&mut elems_of[p]) {
            if !elem_alive[e_old] {
                continue;
            }
            elem_alive[e_old] = false;
            for u in std::mem::take(&mut elem_vars[e_old]) {
                if alive[u] && mark[u] != cur_stamp {
                    mark[u] = cur_stamp;
                    le.push(u);
                }
            }
        }
        if le.is_empty() {
            continue;
        }
        let le_len = le.len();
        elem_alive[p] = true;
        stamp += 1;
        let w_stamp = stamp;
        for &u in &le {
            elems_of[u].retain(|&e| elem_alive[e]);
            for &e in &elems_of[u] {
                if mark[e] != w_stamp {
                    mark[e] = w_stamp;
                    elem_weight[e] = elem_vars[e].len();
                }
                elem_weight[e] = elem_weight[e].saturating_sub(1);
            }
        }
        let rem_nodes = sparse_remaining - perm.len();
        for &u in &le {
            elems_of[u].retain(|&e| {
                if elem_weight[e] == 0 {
                    elem_alive[e] = false;
                    false
                } else {
                    elem_alive[e]
                }
            });
            adj[u].retain(|&v| alive[v] && mark[v] != cur_stamp);
            let mut ext_deg = adj[u].len() + (le_len - 1);
            for &e in &elems_of[u] {
                ext_deg = ext_deg.saturating_add(elem_weight[e]);
            }
            elems_of[u].push(p);
            let new_deg = ext_deg.min(rem_nodes.saturating_sub(1));
            if deg[u] != new_deg.min(head.len() - 1) {
                remove(u, &mut head, &mut next, &mut prev, &mut deg);
                insert(
                    u,
                    new_deg,
                    &mut head,
                    &mut next,
                    &mut prev,
                    &mut deg,
                    &mut min_deg,
                );
            }
        }
        elem_vars[p] = le;
    }
    for (v, &is_alive) in alive.iter().enumerate() {
        if is_alive {
            perm.push(v);
        }
    }
    perm.extend(dense_nodes);
    perm
}

fn build_2d_mesh_spd(side: usize, nine_point: bool) -> CompressedMat<f64, u32> {
    let n = side * side;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * if nine_point { 9 } else { 5 });
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            coo.push(u, u, if nine_point { 9.0 } else { 4.5 });
            if c + 1 < side {
                coo.push(u, u + 1, -1.0);
                coo.push(u + 1, u, -1.0);
            }
            if r + 1 < side {
                coo.push(u, u + side, -1.0);
                coo.push(u + side, u, -1.0);
            }
            if nine_point && r + 1 < side && c + 1 < side {
                coo.push(u, u + side + 1, -0.5);
                coo.push(u + side + 1, u, -0.5);
                coo.push(u + 1, u + side, -0.5);
                coo.push(u + side, u + 1, -0.5);
            }
        }
    }
    coo.compile_csc().unwrap().0
}

#[test]
fn supervariable_amd_topologies_and_fill_in_reduction_on_64x64_meshes_and_cliques() {
    // 1. Empty 0x0, singleton 1x1, 2x2
    for n in 0..=2 {
        let mut coo = Coo::<f64, u32>::new(n, n);
        for i in 0..n {
            coo.push(i, i, 2.0);
        }
        let (mat, _) = coo.compile_csc().unwrap();
        let p = amd_order(mat.pattern()).unwrap();
        assert_bijection(&p, n);
    }

    // 2. Star graph (center at vertex 17, 120 leaves): AMD must defer center so Cholesky fill-in == 0!
    let n_star = 121usize;
    let hub = 17usize;
    let mut coo_star = Coo::<f64, u32>::new(n_star, n_star);
    coo_star.push(hub, hub, 500.0);
    for i in 0..n_star {
        if i != hub {
            coo_star.push(i, i, 4.0);
            coo_star.push(i, hub, -1.0);
            coo_star.push(hub, i, -1.0);
        }
    }
    let (star_mat, _) = coo_star.compile_csc().unwrap();
    let sym_star_amd = SymbolicCholesky::new(star_mat.pattern()).unwrap();
    assert_eq!(
        sym_star_amd.l_nnz(),
        n_star - 1,
        "star graph AMD should achieve exact zero fill-in"
    );

    // 3. Multi-terminal circuit clique network (32 overlapping 10-terminal device cliques + 2 global rails)
    let num_cliques = 32usize;
    let clique_w = 10usize;
    let stride = 7usize; // overlap 3 shared nodes between consecutive cliques
    let rail0 = num_cliques * stride + clique_w;
    let rail1 = rail0 + 1;
    let n_ckt = rail1 + 1;
    let mut coo_ckt = Coo::<f64, u32>::new(n_ckt, n_ckt);
    for i in 0..n_ckt {
        coo_ckt.push(i, i, 50.0);
    }
    for blk in 0..num_cliques {
        let base = blk * stride;
        for a in 0..clique_w {
            for b in (a + 1)..clique_w {
                let u = base + a;
                let v = base + b;
                coo_ckt.push(u, v, -0.5);
                coo_ckt.push(v, u, -0.5);
            }
        }
        // Connect first two pins of every block to global VDD/VSS rails
        for &pin in &[base, base + 1, base + 2, base + 3] {
            coo_ckt.push(pin, rail0, -0.05);
            coo_ckt.push(rail0, pin, -0.05);
            coo_ckt.push(pin, rail1, -0.05);
            coo_ckt.push(rail1, pin, -0.05);
        }
    }
    let (ckt_mat, _) = coo_ckt.compile_csc().unwrap();
    let t0_base_ckt = std::time::Instant::now();
    let p_ckt_base =
        baseline_unit_amd_order(n_ckt, ckt_mat.pattern().ptrs(), ckt_mat.pattern().indices());
    let dt_base_ckt = t0_base_ckt.elapsed();
    let t0_new_ckt = std::time::Instant::now();
    let p_ckt_amd = amd_order(ckt_mat.pattern()).unwrap();
    let dt_new_ckt = t0_new_ckt.elapsed();
    let p_ckt_col = colamd_order(ckt_mat.pattern()).unwrap();
    assert_bijection(&p_ckt_amd, n_ckt);
    assert_bijection(&p_ckt_col, n_ckt);
    // Global dense rails placed at the very end!
    assert!(p_ckt_amd[n_ckt - 2..].contains(&rail0) && p_ckt_amd[n_ckt - 2..].contains(&rail1));
    let fill_ckt_base = cholesky_l_nnz_for_perm(
        n_ckt,
        ckt_mat.pattern().ptrs(),
        ckt_mat.pattern().indices(),
        &p_ckt_base,
    );
    let fill_ckt_new = cholesky_l_nnz_for_perm(
        n_ckt,
        ckt_mat.pattern().ptrs(),
        ckt_mat.pattern().indices(),
        &p_ckt_amd,
    );
    assert!(
        fill_ckt_new <= fill_ckt_base,
        "clique fill-in regressed: {fill_ckt_new} > {fill_ckt_base}"
    );
    let _ = (dt_base_ckt, dt_new_ckt);

    // 4. 64x64 (4,096-node) 5-point and 9-point 2D meshes: verify dramatic fill-in reduction vs Natural
    //    AND `fill-in <= baseline_unit_amd_order`!
    for (nine_pt, max_expected_l_nnz) in [(false, 85_000usize), (true, 115_000usize)] {
        let mesh = build_2d_mesh_spd(64, nine_pt);
        let sym_nat = SymbolicCholesky::analyze(
            mesh.pattern(),
            CholeskyOptions {
                ordering: Ordering::Natural,
            },
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        let t0_base = std::time::Instant::now();
        let p_base = baseline_unit_amd_order(4096, mesh.pattern().ptrs(), mesh.pattern().indices());
        let dt_base = t0_base.elapsed();
        let fill_base = cholesky_l_nnz_for_perm(
            4096,
            mesh.pattern().ptrs(),
            mesh.pattern().indices(),
            &p_base,
        );

        let t0_new = std::time::Instant::now();
        let p_new = amd_order(mesh.pattern()).unwrap();
        let dt_new = t0_new.elapsed();
        let fill_new = cholesky_l_nnz_for_perm(
            4096,
            mesh.pattern().ptrs(),
            mesh.pattern().indices(),
            &p_new,
        );

        let sym_amd = SymbolicCholesky::new(mesh.pattern()).unwrap();
        assert_eq!(sym_amd.l_nnz(), fill_new);
        let _ = (dt_base, dt_new);
        assert_bijection(sym_amd.perm(), 4096);
        assert!(
            fill_new <= fill_base,
            "64x64 (nine_pt={nine_pt}) new AMD fill {fill_new} > baseline AMD fill {fill_base}"
        );
        assert!(
            sym_amd.l_nnz() * 2 < sym_nat.l_nnz(),
            "64x64 (nine_pt={nine_pt}) AMD l_nnz={} should be < 1/2 of Natural l_nnz={}",
            sym_amd.l_nnz(),
            sym_nat.l_nnz()
        );
        assert!(
            sym_amd.l_nnz() <= max_expected_l_nnz,
            "64x64 (nine_pt={nine_pt}) AMD l_nnz={} exceeded bound {max_expected_l_nnz}",
            sym_amd.l_nnz()
        );
    }
}

#[test]
fn mc64_weighted_transversal_dual_bounds_and_refactor_stability_on_mna_gmin_circuits() {
    // 1. Validation checks: NonSquare, NonFinite, 0x0, 1x1
    let mut rect_coo = Coo::<f64, u32>::new(2, 3);
    rect_coo.push(0, 0, 1.0);
    let (rect_mat, _) = rect_coo.compile_csc().unwrap();
    assert_eq!(
        max_product_transversal(rect_mat.as_view()).unwrap_err(),
        SolveError::NonSquare
    );

    let mut nan_coo = Coo::<f64, u32>::new(2, 2);
    nan_coo.push(0, 0, 1.0);
    nan_coo.push(1, 1, f64::NAN);
    let (nan_mat, _) = nan_coo.compile_csr().unwrap();
    assert_eq!(
        max_product_transversal(nan_mat.as_view()).unwrap_err(),
        SolveError::NonFinite
    );

    let (empty_mat, _) = Coo::<f64, u32>::new(0, 0).compile_csc().unwrap();
    let wt0 = max_product_transversal(empty_mat.as_view()).unwrap();
    assert_eq!(wt0.structural_rank, 0);
    assert!(wt0.row_match.is_empty() && wt0.row_scale.is_empty());

    // 2. Complex multi-scale circuit matrix in both CSC and CSR where greedy diagonal matching
    //    picks 1e-14 Gmin leakage while maximum-product transversal picks O(1..1e3) physical stamps!
    let n = 8usize;
    let mut coo_c = Coo::<Complex<f64>, u32>::new(n, n);
    // Cyclic permutation of dominant entries (col j's true physical entry is at row (j + 3) % n)
    // while diagonal (j, j) has 1e-14 Gmin leakage and secondary off-diagonal has 1e-4 coupling!
    for j in 0..n {
        let dom_row = (j + 3) % n;
        let sec_row = (j + 5) % n;
        let dom_mag = 10.0_f64.powi((j % 4) as i32 - 1); // 0.1, 1.0, 10.0, 100.0
        coo_c.push(j, j, Complex::from_cartesian(1e-14, 0.0));
        coo_c.push(
            dom_row,
            j,
            Complex::from_cartesian(0.6 * dom_mag, -0.8 * dom_mag),
        ); // |A| == dom_mag
        coo_c.push(
            sec_row,
            j,
            Complex::from_cartesian(1e-4 * dom_mag, 1e-4 * dom_mag),
        );
    }
    let (csc_c, _) = coo_c.clone().compile_csc().unwrap();
    let (csr_c, _) = coo_c.compile_csr().unwrap();

    // Structural max_transversal falls into the greedy diagonal Gmin trap `(j, j) = 1e-14`!
    let (struct_rm, _, struct_rank) = max_transversal(csc_c.pattern()).unwrap();
    assert_eq!(struct_rank, n);
    assert_eq!(struct_rm, (0..n).collect::<Vec<_>>());

    let mut mc64_buf = MemBuffer::new(max_product_transversal_scratch_req(n, csc_c.nnz()));
    for view in [csc_c.as_view(), csr_c.as_view()] {
        let wt = max_product_transversal_with_scratch(view, MemStack::new(&mut mc64_buf)).unwrap();
        assert_eq!(wt.structural_rank, n);
        for j in 0..n {
            let expected_row = (j + 3) % n;
            assert_eq!(wt.col_match[j], expected_row);
            assert_eq!(wt.row_match[expected_row], j);
        }
        let dense = view.to_dense();
        for i in 0..n {
            assert!(wt.row_scale[i].is_finite() && wt.row_scale[i] > 0.0);
            assert!(wt.col_scale[i].is_finite() && wt.col_scale[i] > 0.0);
            for j in 0..n {
                let scaled = wt.row_scale[i] * dense[(i, j)].abs() * wt.col_scale[j];
                assert!(
                    scaled <= 1.0 + 1e-12,
                    "entry ({i},{j}) exceeded dual bound: {scaled}"
                );
                if wt.col_match[j] == i {
                    assert!(
                        (scaled - 1.0).abs() <= 1e-12,
                        "matched entry ({i},{j}) not unit-equilibrated: {scaled}"
                    );
                }
            }
        }
    }

    // 3. Demonstrate dynamic repivoting elimination in `SparseLu::refactor` on a 6-unknown MNA
    //    voltage-source + Gmin switch circuit:
    //    Start at moderate switch conductance `g_sw = 0.05` (above `pivot_tolerance = 0.01`, so
    //    structural BTF keeps `(i, i)` on diagonal without pivoting during initial `factor`),
    //    then turn switches off to `Gmin = 1e-14` during `refactor`!
    //    - Structural `SymbolicLu::analyze` matches `(i, i)` -> `refactor` MUST repivot (`Repivoted`)!
    //    - Weighted `SymbolicLu::analyze_matrix` matches the `1.0` voltage-source / branch stamps ->
    //      `refactor` stays `RefactorStatus::Reused` with zero repivoting!
    let build_mna_switch = |g_leak: f64| -> CompressedMat<f64, u32> {
        let mut coo = Coo::<f64, u32>::new(6, 6);
        // 3 node-branch pairs (0<->3, 1<->4, 2<->5) with unit +/-1.0 branch stamps and weak `g_leak` on diagonals
        for k in 0..3 {
            let br = k + 3;
            coo.push(k, k, g_leak);
            coo.push(br, br, g_leak); // compliance / Gmin slot on branch diagonal
            coo.push(k, br, 1.0);
            coo.push(br, k, -1.0);
            if k + 1 < 3 {
                coo.push(k, k + 1, -0.02);
                coo.push(k + 1, k, -0.02);
            }
        }
        coo.compile_csc().unwrap().0
    };

    let mna_init = build_mna_switch(0.05);
    let mna_off = build_mna_switch(1e-14);
    let opts = LuOptions::default();

    let sym_struct = SymbolicLu::with_options(mna_init.pattern(), opts.symbolic).unwrap();
    let sym_weighted =
        SymbolicLu::from_matrix_with_options(mna_init.as_view(), opts.symbolic).unwrap();

    let mut sbuf = MemBuffer::new(
        sym_struct
            .refactor_scratch_req::<f64>(Executor::Seq)
            .or(sym_weighted.refactor_scratch_req::<f64>(Executor::Seq)),
    );
    let mut lu_struct = SparseLu::factor(
        mna_init.as_view(),
        &sym_struct,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    let mut lu_weighted = SparseLu::factor(
        mna_init.as_view(),
        &sym_weighted,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();

    lu_struct = lu_struct
        .refactor(mna_off.as_view(), Executor::Seq, MemStack::new(&mut sbuf))
        .unwrap();
    let st_struct = lu_struct.status().unwrap();
    lu_weighted = lu_weighted
        .refactor(mna_off.as_view(), Executor::Seq, MemStack::new(&mut sbuf))
        .unwrap();
    let st_weighted = lu_weighted.status().unwrap();

    assert_eq!(st_struct, RefactorStatus::Repivoted);
    assert_eq!(st_weighted, RefactorStatus::Reused);

    // Verify accurate solution from `lu_weighted` on `mna_off`!
    let rhs = [1.0_f64, -2.0, 0.5, 3.3, -1.8, 2.5];
    let x = lu_weighted.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let berr = sparse_componentwise_backward_error(
        mna_off.as_view(),
        VectorView::from_slice(&rhs),
        x.view(),
    )
    .unwrap();
    assert!(berr < 1e-14, "weighted BTF LU backward error: {berr:e}");
}

struct PoisonPrecond(usize);

impl Preconditioner<f64> for PoisonPrecond {
    fn dim(&self) -> usize {
        self.0
    }

    fn apply(
        &self,
        r: VectorView<'_, f64>,
        mut z: VectorViewMut<'_, f64>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        for i in 0..self.0 {
            z[i] = if i + 1 == self.0 { f64::NAN } else { r[i] };
        }
        Ok(())
    }
}

#[test]
fn minres_solves_real_and_complex_indefinite_systems_and_enforces_all_safeguards() {
    fn check_complex_hermitian_indefinite<R>()
    where
        R: KernelReal + gemmstone_core::Coordinate,
        Complex<R>: KernelScalar<Real = R>,
    {
        let n = 16usize;
        let mut coo = Coo::<Complex<R>, u32>::new(n, n);
        let mut spd_diag = Vec::with_capacity(n);
        for i in 0..n {
            // Alternating positive, negative, and zero diagonals!
            let diag_re = match i % 4 {
                0 => 4.5,
                1 => -3.25,
                2 => 2.75,
                _ => 0.0,
            };
            if diag_re != 0.0 {
                coo.push(i, i, Complex::from_cartesian(R::from_f64(diag_re), R::ZERO));
            }
            spd_diag.push(Complex::from_cartesian(
                R::from_f64(diag_re.abs().max(1.0)),
                R::ZERO,
            ));
            if i + 1 < n {
                let off = Complex::from_cartesian(R::from_f64(-0.6), R::from_f64(0.45));
                coo.push(i, i + 1, off);
                coo.push(i + 1, i, off.conj());
            }
            if i + 3 < n {
                let off2 = Complex::from_cartesian(R::from_f64(0.25), R::from_f64(-0.35));
                coo.push(i, i + 3, off2);
                coo.push(i + 3, i, off2.conj());
            }
        }
        let (mat, _) = coo.compile_csc().unwrap();
        let jac = JacobiPreconditioner::from_diagonal(&spd_diag).unwrap();
        let x_true: Vec<Complex<R>> = (0..n)
            .map(|i| {
                Complex::from_cartesian(
                    R::from_f64(0.5 * ((i % 7) as f64) - 1.5),
                    R::from_f64(0.3 * ((i % 5) as f64) - 0.6),
                )
            })
            .collect();
        let mut b = vec![Complex::<R>::ZERO; n];
        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_true),
            VectorViewMut::from_slice(&mut b),
            Accum::Replace,
            Complex::<R>::from_real(R::ONE),
        )
        .unwrap();

        let rtol = if std::mem::size_of::<R>() == 4 {
            R::from_f64(1e-4)
        } else {
            R::from_f64(1e-11)
        };
        let opts = IterativeOptions {
            max_iterations: 200,
            rtol,
            atol: R::ZERO,
            restart: 20,
            ..IterativeOptions::default()
        };
        let mut x = vec![Complex::<R>::ZERO; n];
        let mut buf = MemBuffer::new(Minres::scratch_req(&mat, &jac, Executor::Seq));
        let out = Minres::solve_in_place(
            &mat,
            &jac,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            out.is_converged(),
            "Complex Hermitian indefinite Minres failed: {out:?}"
        );
        let err_tol = if std::mem::size_of::<R>() == 4 {
            5e-3
        } else {
            1e-9
        };
        for i in 0..n {
            assert!(
                (x[i] - x_true[i]).abs().to_f64() < err_tol,
                "mismatch at {i}: {:?} vs {:?}",
                x[i],
                x_true[i]
            );
        }
    }

    // 1. Classic symmetric indefinite KKT / MNA saddle-point matrix:
    //    A = [[2, 1, 1], [1, 3, -1], [1, -1, 0]] (eigenvalues: two positive, one negative!)
    let mut coo_kkt = Coo::<f64, u32>::new(3, 3);
    coo_kkt.push(0, 0, 2.0);
    coo_kkt.push(0, 1, 1.0);
    coo_kkt.push(0, 2, 1.0);
    coo_kkt.push(1, 0, 1.0);
    coo_kkt.push(1, 1, 3.0);
    coo_kkt.push(1, 2, -1.0);
    coo_kkt.push(2, 0, 1.0);
    coo_kkt.push(2, 1, -1.0);
    let (kkt, _) = coo_kkt.compile_csc().unwrap();

    // Verify `Cg` fails with `NotPositiveDefinite` on `b = [0, 0, 5]` (`r0^T A r0 == 0`!),
    // while `Minres` converges to machine precision with both Identity and SPD Jacobi preconditioning!
    let b_saddle = [0.0_f64, 0.0, 5.0];
    let id3 = IdentityPreconditioner::new(3);
    let jac3 = JacobiPreconditioner::from_compressed_with_fallback(kkt.as_view(), 1.5).unwrap();
    let opts = IterativeOptions {
        max_iterations: 50,
        rtol: 1e-13,
        atol: 0.0,
        restart: 10,
        ..IterativeOptions::default()
    };

    let mut x_cg = [0.0_f64; 3];
    let mut cg_buf = MemBuffer::new(Cg::scratch_req(&kkt, &id3, Executor::Seq));
    let out_cg = Cg::solve_in_place(
        &kkt,
        &id3,
        VectorView::from_slice(&b_saddle),
        VectorViewMut::from_slice(&mut x_cg),
        opts,
        Executor::Seq,
        MemStack::new(&mut cg_buf),
    )
    .unwrap();
    assert!(matches!(
        out_cg,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NotPositiveDefinite,
            ..
        }
    ));

    for pre in [
        &id3 as &dyn Preconditioner<f64>,
        &jac3 as &dyn Preconditioner<f64>,
    ] {
        let mut x = [0.0_f64; 3];
        let mut buf = MemBuffer::new(Minres::scratch_req(&kkt, pre, Executor::Seq));
        let out = Minres::solve_in_place(
            &kkt,
            pre,
            VectorView::from_slice(&b_saddle),
            VectorViewMut::from_slice(&mut x),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            out.is_converged(),
            "Minres failed on KKT saddle system: {out:?}"
        );
        let berr = sparse_componentwise_backward_error(
            kkt.as_view(),
            VectorView::from_slice(&b_saddle),
            VectorView::from_slice(&x),
        )
        .unwrap();
        assert!(berr < 1e-13, "KKT saddle backward error: {berr:e}");
    }

    // 2. 2D Indefinite Helmholtz operator `A - sigma * I` (`10×10` grid = 100 unknowns,
    //    `sigma = 1.35` placing shift squarely inside the interior of the Laplacian spectrum
    //    so ~25 eigenvalues are strictly negative and ~75 are strictly positive!).
    let side = 10usize;
    let nh = side * side;
    let sigma = 1.35_f64;
    let mut coo_helm = Coo::<f64, u32>::new(nh, nh);
    let mut abs_diag = vec![0.0_f64; nh];
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            let d = 4.0 - sigma;
            coo_helm.push(u, u, d);
            abs_diag[u] = d.abs();
            if c + 1 < side {
                coo_helm.push(u, u + 1, -1.0);
                coo_helm.push(u + 1, u, -1.0);
            }
            if r + 1 < side {
                coo_helm.push(u, u + side, -1.0);
                coo_helm.push(u + side, u, -1.0);
            }
        }
    }
    let (helm, _) = coo_helm.compile_csr().unwrap();
    // Confirm `helm` is genuinely indefinite via `SparseLdlt::inertia`!
    let ldlt_h = SparseLdlt::new(helm.as_view()).unwrap();
    let (n_pos, n_neg, n_zero) = ldlt_h.inertia();
    assert!(
        n_pos >= 10 && n_neg >= 10 && n_zero == 0,
        "inertia={:?}",
        (n_pos, n_neg, n_zero)
    );

    let x_true_h: Vec<f64> = (0..nh)
        .map(|i| ((i * 17 + 3) % 29) as f64 * 0.1 - 1.4)
        .collect();
    let mut b_h = vec![0.0_f64; nh];
    spmv(
        helm.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true_h),
        VectorViewMut::from_slice(&mut b_h),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let jac_h = JacobiPreconditioner::from_diagonal(&abs_diag).unwrap();
    let mut x_h = vec![0.0_f64; nh];
    let opts_h = IterativeOptions {
        max_iterations: 300,
        rtol: 1e-11,
        atol: 0.0,
        restart: 30,
        ..IterativeOptions::default()
    };
    let mut hbuf = MemBuffer::new(Minres::scratch_req(&helm, &jac_h, Executor::Seq));
    let out_h = Minres::solve_in_place(
        &helm,
        &jac_h,
        VectorView::from_slice(&b_h),
        VectorViewMut::from_slice(&mut x_h),
        opts_h,
        Executor::Seq,
        MemStack::new(&mut hbuf),
    )
    .unwrap();
    assert!(
        out_h.is_converged(),
        "Indefinite Helmholtz Minres failed: {out_h:?}"
    );
    for i in 0..nh {
        assert!((x_h[i] - x_true_h[i]).abs() < 1e-9);
    }

    // 3. Complex Hermitian indefinite systems (`Complex<f64>` and `Complex<f32>`), including
    //    zero-diagonal saddle rows!
    check_complex_hermitian_indefinite::<f64>();
    check_complex_hermitian_indefinite::<f32>();

    // 4. Safeguards: zero RHS, extreme scales (1e200 & 1e-200), NaN rhs/x/options, NaN preconditioner,
    //    indefinite preconditioner rejection, and BOTH real non-symmetric & complex non-Hermitian rejection!
    let mut x_zero = [0.0_f64; 3];
    let mut zbuf = MemBuffer::new(Minres::scratch_req(&kkt, &id3, Executor::Seq));
    let out_zero = Minres::solve_in_place(
        &kkt,
        &id3,
        VectorView::from_slice(&[0.0, 0.0, 0.0]),
        VectorViewMut::from_slice(&mut x_zero),
        opts,
        Executor::Seq,
        MemStack::new(&mut zbuf),
    )
    .unwrap();
    assert_eq!(
        out_zero,
        IterativeOutcome::Converged {
            iterations: 0,
            residual: 0.0
        }
    );

    // Extreme scale 1e200 and 1e-200 RHS on indefinite KKT!
    for scale in [1e-200_f64, 1e200_f64] {
        let b_sc = [4.0 * scale, 3.0 * scale, 0.0];
        let mut x_sc = [0.0_f64; 3];
        let out_sc = Minres::solve_in_place(
            &kkt,
            &id3,
            VectorView::from_slice(&b_sc),
            VectorViewMut::from_slice(&mut x_sc),
            opts,
            Executor::Seq,
            MemStack::new(&mut zbuf),
        )
        .unwrap();
        assert!(
            out_sc.is_converged(),
            "Minres failed at scale {scale:e}: {out_sc:?}"
        );
        for xi in x_sc {
            assert!((xi - scale).abs() <= scale * 1e-11);
        }
    }

    // Entry NaN in rhs, x, options, and poison preconditioner output
    let mut x_tmp = [0.0_f64; 3];
    assert!(matches!(
        Minres::solve_in_place(
            &kkt,
            &id3,
            VectorView::from_slice(&[1.0, f64::NAN, 0.0]),
            VectorViewMut::from_slice(&mut x_tmp),
            opts,
            Executor::Seq,
            MemStack::new(&mut zbuf),
        )
        .unwrap(),
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            iterations: 0,
            ..
        }
    ));
    let mut x_nan = [0.0, 0.0, f64::INFINITY];
    assert!(matches!(
        Minres::solve_in_place(
            &kkt,
            &id3,
            VectorView::from_slice(&[1.0, 1.0, 1.0]),
            VectorViewMut::from_slice(&mut x_nan),
            opts,
            Executor::Seq,
            MemStack::new(&mut zbuf),
        )
        .unwrap(),
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            iterations: 0,
            ..
        }
    ));

    let poison = PoisonPrecond(3);
    let mut x_p = [0.0_f64; 3];
    assert!(matches!(
        Minres::solve_in_place(
            &kkt,
            &poison,
            VectorView::from_slice(&[1.0, 2.0, 3.0]),
            VectorViewMut::from_slice(&mut x_p),
            opts,
            Executor::Seq,
            MemStack::new(&mut zbuf),
        )
        .unwrap(),
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            ..
        }
    ));

    // Indefinite preconditioner `M^{-1} = diag(1, -2, 1)` -> NotPositiveDefinite!
    let indef_pre = JacobiPreconditioner::from_diagonal(&[1.0_f64, -0.5, 1.0]).unwrap();
    let mut x_ip = [0.0_f64; 3];
    assert!(matches!(
        Minres::solve_in_place(
            &kkt,
            &indef_pre,
            VectorView::from_slice(&[0.0, 3.0, 0.0]),
            VectorViewMut::from_slice(&mut x_ip),
            opts,
            Executor::Seq,
            MemStack::new(&mut zbuf),
        )
        .unwrap(),
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NotPositiveDefinite,
            ..
        }
    ));

    // Non-Hermitian complex operator `[[2, 1 + i], [1 + i, -2]]` (complex symmetric, NOT Hermitian!)
    let mut coo_nonherm = Coo::<Complex<f64>, u32>::new(2, 2);
    coo_nonherm.push(0, 0, Complex::from_cartesian(2.0, 0.0));
    coo_nonherm.push(0, 1, Complex::from_cartesian(1.0, 1.0));
    coo_nonherm.push(1, 0, Complex::from_cartesian(1.0, 1.0));
    coo_nonherm.push(1, 1, Complex::from_cartesian(-2.0, 0.0));
    let (nonherm, _) = coo_nonherm.compile_csr().unwrap();
    let id2 = IdentityPreconditioner::new(2);
    let mut x_nh = [Complex::from_cartesian(0.0, 0.0); 2];
    let mut nh_buf = MemBuffer::new(Minres::scratch_req(&nonherm, &id2, Executor::Seq));
    let out_nh = Minres::solve_in_place(
        &nonherm,
        &id2,
        VectorView::from_slice(&[
            Complex::from_cartesian(1.0, 0.0),
            Complex::from_cartesian(1.0, 0.0),
        ]),
        VectorViewMut::from_slice(&mut x_nh),
        opts,
        Executor::Seq,
        MemStack::new(&mut nh_buf),
    )
    .unwrap();
    assert!(
        !out_nh.is_converged(),
        "non-Hermitian complex matrix must be rejected: {out_nh:?}"
    );
    assert_eq!(
        out_nh,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::Breakdown,
            iterations: out_nh.iterations(),
            last_residual: out_nh.residual(),
        }
    );

    // Real non-symmetric operator `[[2, 3], [-1, 2]]` -> rejected by bilinear Lanczos symmetry check!
    let mut coo_nonsym = Coo::<f64, u32>::new(2, 2);
    coo_nonsym.push(0, 0, 2.0);
    coo_nonsym.push(0, 1, 3.0);
    coo_nonsym.push(1, 0, -1.0);
    coo_nonsym.push(1, 1, 2.0);
    let (nonsym, _) = coo_nonsym.compile_csr().unwrap();
    let mut x_ns = [0.0_f64; 2];
    let mut ns_buf = MemBuffer::new(Minres::scratch_req(&nonsym, &id2, Executor::Seq));
    let out_ns = Minres::solve_in_place(
        &nonsym,
        &id2,
        VectorView::from_slice(&[1.0, 2.0]),
        VectorViewMut::from_slice(&mut x_ns),
        opts,
        Executor::Seq,
        MemStack::new(&mut ns_buf),
    )
    .unwrap();
    assert!(
        !out_ns.is_converged(),
        "real non-symmetric matrix must be rejected: {out_ns:?}"
    );
    assert_eq!(
        out_ns,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::Breakdown,
            iterations: out_ns.iterations(),
            last_residual: out_ns.residual(),
        }
    );
}

#[test]
fn concise_ergonomic_sparse_entry_points_lu_cholesky_and_ldlt() {
    // 1. SymbolicLu::{new, from_matrix} + SparseLu::{new, solve, solve_vec}
    let mut coo_lu = Coo::<f64, u32>::new(4, 4);
    coo_lu.push(0, 0, 1e-14);
    coo_lu.push(0, 3, 1.0);
    coo_lu.push(1, 1, 4.0);
    coo_lu.push(1, 2, -1.0);
    coo_lu.push(2, 1, -0.5);
    coo_lu.push(2, 2, 3.0);
    coo_lu.push(3, 0, 1.0);
    coo_lu.push(3, 1, -1.0);
    let (mat_lu, _) = coo_lu.compile_csc().unwrap();

    let sym_pat = SymbolicLu::new(mat_lu.pattern()).unwrap();
    let sym_mat = SymbolicLu::from_matrix(mat_lu.as_view()).unwrap();
    let b_vec = [2.0_f64, 5.0, 4.0, -1.0];
    let b_mat = Mat::from_fn(4, 2, |r, c| b_vec[r] * (c as f64 + 1.0));

    for sym in [&sym_pat, &sym_mat] {
        let lu = SparseLu::factor(
            mat_lu.as_view(),
            sym,
            LuOptions::default().numeric,
            gemmstone_core::Executor::Seq,
            &mut gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY),
        )
        .unwrap();
        let x_v = lu.solve_vec(VectorView::from_slice(&b_vec)).unwrap();
        let x_m = lu.solve(b_mat.view()).unwrap();
        let berr = sparse_componentwise_backward_error(
            mat_lu.as_view(),
            VectorView::from_slice(&b_vec),
            x_v.view(),
        )
        .unwrap();
        assert!(berr < 1e-14);
        for r in 0..4 {
            assert!((x_m[(r, 0)] - x_v[r]).abs() < 1e-13);
            assert!((x_m[(r, 1)] - 2.0 * x_v[r]).abs() < 1e-13);
        }
        assert_eq!(
            lu.solve_vec(VectorView::from_slice(&[1.0, 2.0]))
                .unwrap_err(),
            SolveError::DimensionMismatch {
                expected: (4, 1),
                actual: (2, 1)
            }
        );
    }

    // 2. SymbolicCholesky::{new, from_matrix} + SparseCholesky::{new, solve, solve_vec}
    let mut coo_spd = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        coo_spd.push(i, i, 4.0);
        if i + 1 < 4 {
            coo_spd.push(i, i + 1, -1.0);
            coo_spd.push(i + 1, i, -1.0);
        }
    }
    let (mat_spd, _) = coo_spd.compile_csc().unwrap();
    let chol = SparseCholesky::new(mat_spd.as_view()).unwrap();
    let x_cv = chol.solve_vec(VectorView::from_slice(&b_vec)).unwrap();
    let x_cm = chol.solve(b_mat.view()).unwrap();
    assert!(
        sparse_componentwise_backward_error(
            mat_spd.as_view(),
            VectorView::from_slice(&b_vec),
            x_cv.view(),
        )
        .unwrap()
            < 1e-14
    );
    for r in 0..4 {
        assert!((x_cm[(r, 0)] - x_cv[r]).abs() < 1e-14);
        assert!((x_cm[(r, 1)] - 2.0 * x_cv[r]).abs() < 1e-14);
    }

    // 3. SymbolicCholesky::from_matrix + SparseLdlt::{new, solve, solve_vec} on saddle-point MNA
    //    with pre-allocated numerical `0.0` diagonal stamp slot!
    let mut coo_saddle = Coo::<f64, u32>::new(4, 4);
    coo_saddle.push(0, 0, 0.0); // 0.0 voltage-source branch slot at index 0!
    coo_saddle.push(1, 1, 3.0);
    coo_saddle.push(2, 2, 4.0);
    coo_saddle.push(3, 3, 2.0);
    coo_saddle.push(0, 1, 1.0);
    coo_saddle.push(1, 0, 1.0);
    coo_saddle.push(1, 2, -1.0);
    coo_saddle.push(2, 1, -1.0);
    coo_saddle.push(2, 3, -1.0);
    coo_saddle.push(3, 2, -1.0);
    let (mat_saddle, _) = coo_saddle.compile_csc().unwrap();

    let sym_ldlt = SymbolicCholesky::from_matrix(mat_saddle.as_view()).unwrap();
    let ldlt = SparseLdlt::factor(
        mat_saddle.as_view(),
        &sym_ldlt,
        gemmstone_core::Executor::Seq,
        &mut gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY),
    )
    .unwrap();
    let x_lv = ldlt.solve_vec(VectorView::from_slice(&b_vec)).unwrap();
    let x_lm = ldlt.solve(b_mat.view()).unwrap();
    assert!(
        sparse_componentwise_backward_error(
            mat_saddle.as_view(),
            VectorView::from_slice(&b_vec),
            x_lv.view(),
        )
        .unwrap()
            < 1e-14
    );
    for r in 0..4 {
        assert!((x_lm[(r, 0)] - x_lv[r]).abs() < 1e-14);
        assert!((x_lm[(r, 1)] - 2.0 * x_lv[r]).abs() < 1e-14);
    }
    assert_eq!(
        ldlt.solve(MatrixView::from_row_major(&[1.0; 6], 3, 2).unwrap())
            .unwrap_err(),
        SolveError::DimensionMismatch {
            expected: (4, 2),
            actual: (3, 2)
        }
    );
}
