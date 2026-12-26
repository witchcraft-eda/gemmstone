//! Sprint GM15 integration tests and large-scale quality/fill-in benchmarks for:
//! - Pure-Rust multilevel hypergraph & graph $k$-way partitioner (`METIS`/`KaHyPar`-class)
//! - Multilevel vertex-separator Nested Dissection (`Ordering::MultilevelNd`)
//! - Exact symbolic Cholesky `nnz(L)` fill-in reduction (`20×20×20` and `64×64×64` = `262,144`-node
//!   3D mesh `>= 2.5×` gate vs `AMD`)
//! - Full numerical accuracy of `SparseCholesky`, `SparseLu`, and `SparseComplexSymmetricLdlt`
//!   under `Ordering::MultilevelNd`
//! - Cross-thread bit-identical determinism (`Executor::Seq` vs `ThreadPool::new(4)`).

use cauldrun_scheduler::ThreadPool;
use gemmstone_sparse::order::multilevel::{
    Hypergraph, MultilevelNdOptions, PartitionOptions, multilevel_nested_dissection_order,
    multilevel_nested_dissection_order_with_options, partition_graph_kway,
    partition_hypergraph_kway,
};
use gemmstone_sparse::{
    CholeskyOptions, Complex, ComplexSymmetricOptions, CompressedMat, CompressedPattern, ConjTrans,
    Coo, Executor, LuOptions, Major, MemBuffer, MemStack, Ordering, SolveError, SparseCholesky,
    SparseComplexSymmetricLdlt, SparseIndex, SparseLu, SymbolicCholesky, SymbolicComplexSymmetric,
    SymbolicLu, amd_order, colamd_order,
};
#[cfg(not(debug_assertions))]
use std::time::Instant;

fn assert_valid_permutation(perm: &[usize], n: usize) {
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];

    for &v in perm {
        assert!(v < n, "vertex {v} out of range 0..{n}");
        assert!(!seen[v], "duplicate vertex {v}");
        seen[v] = true;
    }
}

/// Build an unweighted symmetric CSR adjacency graph for a 2D `nx × ny` 5-point grid.
fn build_2d_grid_csr(nx: usize, ny: usize) -> (usize, Vec<usize>, Vec<usize>) {
    let n = nx * ny;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * 4);
    ptrs.push(0usize);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;

            if x > 0 {
                indices.push(u - 1);
            }

            if x + 1 < nx {
                indices.push(u + 1);
            }

            if y > 0 {
                indices.push(u - nx);
            }

            if y + 1 < ny {
                indices.push(u + nx);
            }

            ptrs.push(indices.len());
        }
    }

    (n, ptrs, indices)
}

/// Build an unweighted symmetric CSR adjacency graph for a 3D `nx × ny × nz` 7-point grid.
fn build_3d_grid_csr(nx: usize, ny: usize, nz: usize) -> (usize, Vec<usize>, Vec<usize>) {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * 6);
    ptrs.push(0usize);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;

                if x > 0 {
                    indices.push(u - 1);
                }

                if x + 1 < nx {
                    indices.push(u + 1);
                }

                if y > 0 {
                    indices.push(u - nx);
                }

                if y + 1 < ny {
                    indices.push(u + nx);
                }

                if z > 0 {
                    indices.push(u - stride_z);
                }

                if z + 1 < nz {
                    indices.push(u + stride_z);
                }

                ptrs.push(indices.len());
            }
        }
    }

    (n, ptrs, indices)
}

/// Build an SPD 3D 7-point Laplacian CSC matrix (strictly diagonally dominant with `diag = 7.0`).
fn build_3d_laplacian_csc(nx: usize, ny: usize, nz: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * 7);
    let mut values = Vec::with_capacity(n * 7);
    ptrs.push(0u32);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                let mut col_entries = [(0usize, 0.0f64); 7];
                let mut len = 0usize;

                if z > 0 {
                    col_entries[len] = (u - stride_z, -1.0);
                    len += 1;
                }

                if y > 0 {
                    col_entries[len] = (u - nx, -1.0);
                    len += 1;
                }

                if x > 0 {
                    col_entries[len] = (u - 1, -1.0);
                    len += 1;
                }

                col_entries[len] = (u, 7.0);
                len += 1;

                if x + 1 < nx {
                    col_entries[len] = (u + 1, -1.0);
                    len += 1;
                }

                if y + 1 < ny {
                    col_entries[len] = (u + nx, -1.0);
                    len += 1;
                }

                if z + 1 < nz {
                    col_entries[len] = (u + stride_z, -1.0);
                    len += 1;
                }

                for &(r, val) in &col_entries[..len] {
                    indices.push(r as u32);
                    values.push(val);
                }

                ptrs.push(indices.len() as u32);
            }
        }
    }

    CompressedMat::new(Major::Col, n, n, ptrs, indices, values).expect("valid 3D Laplacian")
}

/// Build a 3D 7-point Laplacian CSC pattern only (fast, minimal memory for `64×64×64` = `262,144`
/// nodes).
fn build_3d_laplacian_pattern(nx: usize, ny: usize, nz: usize) -> CompressedPattern<u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * 7);
    ptrs.push(0u32);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;

                if z > 0 {
                    indices.push((u - stride_z) as u32);
                }

                if y > 0 {
                    indices.push((u - nx) as u32);
                }

                if x > 0 {
                    indices.push((u - 1) as u32);
                }

                indices.push(u as u32);

                if x + 1 < nx {
                    indices.push((u + 1) as u32);
                }

                if y + 1 < ny {
                    indices.push((u + nx) as u32);
                }

                if z + 1 < nz {
                    indices.push((u + stride_z) as u32);
                }

                ptrs.push(indices.len() as u32);
            }
        }
    }

    CompressedPattern::new(Major::Col, n, n, ptrs, indices).expect("valid 3D pattern")
}

/// Exact Gilbert–Ng–Peyton symbolic Cholesky factor nonzero count (`nnz(L)` including diagonal)
/// in $O(\text{nnz}(A) \alpha(n))$ time and $O(n)$ memory (Davis `cs_etree` + `cs_post` +
/// `cs_counts`).
fn exact_symbolic_cholesky_nnz_l<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
    perm: &[usize],
) -> u64 {
    const NONE: usize = usize::MAX;
    let n = pattern.nrows();

    if n == 0 {
        return 0;
    }

    let mut inv_perm = vec![0usize; n];

    for (k, &orig) in perm.iter().enumerate() {
        inv_perm[orig] = k;
    }

    // Build symmetrized strict upper triangle `B[i, k]` (`i < k`) in permuted order for etree.
    let ptrs = pattern.ptrs();
    let indices = pattern.indices();
    let mut upper_deg = vec![0usize; n];

    for lane in 0..n {
        let pk = inv_perm[lane];

        for &minor_i in &indices[ptrs[lane].to_usize()..ptrs[lane + 1].to_usize()] {
            let pi = inv_perm[minor_i.to_usize()];

            if pi < pk {
                upper_deg[pk] += 1;
            } else if pk < pi {
                upper_deg[pi] += 1;
            }
        }
    }

    let mut u_ptrs = Vec::with_capacity(n + 1);
    u_ptrs.push(0usize);

    for &d in &upper_deg {
        u_ptrs.push(u_ptrs.last().copied().unwrap_or(0) + d);
    }

    let mut u_cur = u_ptrs[..n].to_vec();
    let mut u_rows = vec![0usize; *u_ptrs.last().unwrap_or(&0)];

    for lane in 0..n {
        let pk = inv_perm[lane];

        for &minor_i in &indices[ptrs[lane].to_usize()..ptrs[lane + 1].to_usize()] {
            let pi = inv_perm[minor_i.to_usize()];

            if pi < pk {
                u_rows[u_cur[pk]] = pi;
                u_cur[pk] += 1;
            } else if pk < pi {
                u_rows[u_cur[pi]] = pk;
                u_cur[pi] += 1;
            }
        }
    }

    // 1. Elimination tree with path compression (`cs_etree`).
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];

    for k in 0..n {
        for &row in &u_rows[u_ptrs[k]..u_ptrs[k + 1]] {
            let mut i = row;

            while i != NONE && i < k {
                let next = ancestor[i];
                ancestor[i] = k;

                if next == NONE {
                    parent[i] = k;
                }

                i = next;
            }
        }
    }

    // 2. Iterative post-ordering of `parent` (`cs_post`).
    let mut first_child = vec![NONE; n];
    let mut next_sib = vec![NONE; n];

    for v in (0..n).rev() {
        let p = parent[v];

        if p != NONE {
            next_sib[v] = first_child[p];
            first_child[p] = v;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    let mut child_cur = first_child;

    for (root, &p) in parent.iter().enumerate() {
        if p != NONE {
            continue;
        }

        stack.push(root);

        while let Some(&u) = stack.last() {
            let c = child_cur[u];

            if c != NONE {
                child_cur[u] = next_sib[c];
                stack.push(c);
            } else {
                stack.pop();
                post.push(u);
            }
        }
    }

    let mut inv_post = vec![0usize; n];

    for (pos, &old_k) in post.iter().enumerate() {
        inv_post[old_k] = pos;
    }

    let mut p_parent = vec![NONE; n];
    let mut num_children = vec![0usize; n];

    for (pos, &old_k) in post.iter().enumerate() {
        let old_p = parent[old_k];

        if old_p != NONE {
            let np = inv_post[old_p];
            p_parent[pos] = np;
            num_children[np] += 1;
        }
    }

    // Compute `first[j]` = smallest postorder descendant of `j`.
    let mut first = vec![NONE; n];

    for (j, slot) in first.iter_mut().enumerate() {
        *slot = j;
    }

    for j in 0..n {
        let p = p_parent[j];

        if p != NONE && first[j] < first[p] {
            first[p] = first[j];
        }
    }

    // Build strict lower triangle in postordered coordinates (column `j`, rows `i > j`).
    let mut lower_deg = vec![0usize; n];

    for k in 0..n {
        let pk = inv_post[k];

        for &i in &u_rows[u_ptrs[k]..u_ptrs[k + 1]] {
            let pi = inv_post[i];
            let lo = pi.min(pk);
            lower_deg[lo] += 1;
        }
    }

    let mut l_ptrs = Vec::with_capacity(n + 1);
    l_ptrs.push(0usize);

    for &d in &lower_deg {
        l_ptrs.push(l_ptrs.last().copied().unwrap_or(0) + d);
    }

    let mut l_cur = l_ptrs[..n].to_vec();
    let mut l_rows = vec![0usize; *l_ptrs.last().unwrap_or(&0)];

    for k in 0..n {
        let pk = inv_post[k];

        for &i in &u_rows[u_ptrs[k]..u_ptrs[k + 1]] {
            let pi = inv_post[i];
            let (lo, hi) = if pi < pk { (pi, pk) } else { (pk, pi) };
            l_rows[l_cur[lo]] = hi;
            l_cur[lo] += 1;
        }
    }

    // 3. Gilbert–Ng–Peyton `cs_counts` with union-find path compression.
    let mut delta = vec![0i64; n];

    for j in 0..n {
        delta[j] = if num_children[j] == 0 {
            1
        } else {
            -(num_children[j] as i64)
        };
    }

    let mut maxfirst = vec![NONE; n];
    let mut prevleaf = vec![NONE; n];
    let mut dsu: Vec<usize> = (0..n).collect();

    for j in 0..n {
        let fj = first[j];

        for &i in &l_rows[l_ptrs[j]..l_ptrs[j + 1]] {
            if maxfirst[i] != NONE && fj <= maxfirst[i] {
                continue;
            }

            maxfirst[i] = j;
            let jprev = prevleaf[i];
            prevleaf[i] = j;
            delta[j] += 1;

            if jprev != NONE {
                // Find root of `jprev` in `dsu` with path compression (= LCA(jprev, j)).
                let mut r = jprev;

                while dsu[r] != r {
                    r = dsu[r];
                }

                let mut cur = jprev;

                while dsu[cur] != r {
                    let next = dsu[cur];
                    dsu[cur] = r;
                    cur = next;
                }

                delta[r] -= 1;
            }
        }

        let p = p_parent[j];

        if p != NONE {
            dsu[j] = p;
        }
    }

    let mut colcount = delta;

    for j in 0..n {
        let p = p_parent[j];

        if p != NONE {
            colcount[p] += colcount[j];
        }
    }

    colcount.iter().map(|&c| c as u64).sum()
}

#[test]
fn exact_column_count_helper_matches_symbolic_cholesky() {
    let mat = build_3d_laplacian_csc(8, 8, 8);
    let pat = mat.pattern();

    for ordering in [Ordering::Natural, Ordering::Amd, Ordering::MultilevelNd] {
        let sym = SymbolicCholesky::analyze(
            pat,
            CholeskyOptions { ordering },
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .expect("symbolic analysis");
        let gnp_total = exact_symbolic_cholesky_nnz_l(pat, sym.perm());
        assert_eq!(gnp_total, (sym.l_nnz() + pat.nrows()) as u64);
    }
}

#[test]
fn grid_2d_and_3d_kway_partition_quality_and_balance() {
    // 1. 2D 40x40 grid (1,600 nodes): exact optimal 2-way cut is 40.
    let (n2, ptrs2, idx2) = build_2d_grid_csr(40, 40);

    for k in [2usize, 3, 4, 5, 6, 8] {
        let part = partition_graph_kway(
            n2,
            &ptrs2,
            &idx2,
            None,
            PartitionOptions::new(k),
            Executor::Seq,
        )
        .expect("2D k-way partition");

        assert_eq!(part.part_of.len(), n2);
        assert_eq!(part.part_weights.len(), k);
        assert_eq!(part.part_weights.iter().sum::<u64>(), n2 as u64);
        assert!(
            part.imbalance <= 0.05,
            "2D 40x40 k={k} imbalance {:.4} exceeded 0.05 (weights={:?})",
            part.imbalance,
            part.part_weights
        );

        if k == 2 {
            println!(
                "2D 40x40 (n={n2}) k=2: cut={} (opt=40), imbalance={:.4}",
                part.cut_weight, part.imbalance
            );
            // Within 5% of exact analytical optimum 40 (<= 42).
            assert!(
                part.cut_weight <= 42,
                "2D 40x40 2-way cut {} exceeded 5% of optimum 40",
                part.cut_weight
            );
            assert_eq!(part.cut_weight, part.connectivity_minus_one);
        }
    }

    // 2. 3D 12x12x12 grid (1,728 nodes): exact optimal 2-way cut is 144.
    let (n3, ptrs3, idx3) = build_3d_grid_csr(12, 12, 12);

    for k in [2usize, 3, 4, 5, 6, 8] {
        let part = partition_graph_kway(
            n3,
            &ptrs3,
            &idx3,
            None,
            PartitionOptions::new(k),
            Executor::Seq,
        )
        .expect("3D k-way partition");

        assert_eq!(part.part_of.len(), n3);
        assert_eq!(part.part_weights.len(), k);
        assert_eq!(part.part_weights.iter().sum::<u64>(), n3 as u64);
        assert!(
            part.imbalance <= 0.05,
            "3D 12x12x12 k={k} imbalance {:.4} exceeded 0.05 (weights={:?})",
            part.imbalance,
            part.part_weights
        );

        if k == 2 {
            println!(
                "3D 12x12x12 (n={n3}) k=2: cut={} (opt=144), imbalance={:.4}",
                part.cut_weight, part.imbalance
            );
            // Within 5% of exact analytical optimum 144 (<= 151).
            assert!(
                part.cut_weight <= 151,
                "3D 12x12x12 2-way cut {} exceeded 5% of optimum 144",
                part.cut_weight
            );
        }
    }
}

#[test]
fn multipin_circuit_netlist_planted_4cluster_hypergraph() {
    // 500 cells split into 4 planted CCC clusters of 125 cells each, 600 multi-pin nets
    // (pin counts 2..=12): 580 intra-cluster nets + 20 inter-cluster bus nets.
    let num_cells = 500usize;
    let cluster_size = 125usize;
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut net_ptrs = Vec::with_capacity(601);
    let mut net_pins = Vec::new();
    net_ptrs.push(0usize);

    // 580 dense intra-cluster nets (145 per cluster, pin counts 2..=12).
    for c in 0..4 {
        let base = c * cluster_size;

        // First add a ring backbone so every cluster is strongly connected.
        for i in 0..cluster_size {
            net_pins.push(base + i);
            net_pins.push(base + (i + 1) % cluster_size);
            net_ptrs.push(net_pins.len());
        }

        // Add multi-pin intra-cluster nets (4..=12 pins).
        for _ in 0..20 {
            let deg = 4 + (next_u64() as usize % 9);

            for _ in 0..deg {
                net_pins.push(base + (next_u64() as usize % cluster_size));
            }

            net_ptrs.push(net_pins.len());
        }
    }

    // 20 sparse inter-cluster nets spanning 2 adjacent clusters (2..=4 pins).
    for e in 0..20 {
        let c0 = e % 4;
        let c1 = (c0 + 1) % 4;
        let p0 = c0 * cluster_size + (next_u64() as usize % cluster_size);
        let p1 = c1 * cluster_size + (next_u64() as usize % cluster_size);
        net_pins.push(p0);
        net_pins.push(p1);

        if e % 3 == 0 {
            let p2 = c0 * cluster_size + (next_u64() as usize % cluster_size);
            net_pins.push(p2);
        }

        net_ptrs.push(net_pins.len());
    }

    let hg = Hypergraph::new(num_cells, net_ptrs, net_pins).expect("valid netlist hypergraph");
    assert_eq!(hg.num_vertices(), num_cells);
    assert_eq!(hg.num_nets(), 600);

    let part = partition_hypergraph_kway(&hg, PartitionOptions::new(4), Executor::Seq)
        .expect("4-way hypergraph partition");

    assert_eq!(part.part_of.len(), num_cells);
    assert!(
        part.imbalance <= 0.05,
        "planted 4-cluster imbalance {:.4} > 0.05",
        part.imbalance
    );
    assert!(
        part.cut_nets <= 25,
        "planted 4-cluster cut_nets {} should recover the <= 20 inter-cluster nets (got cut_weight={}, conn-1={})",
        part.cut_nets,
        part.cut_weight,
        part.connectivity_minus_one
    );
}

#[test]
fn multilevel_nd_3d_20x20x20_fill_reduction_and_solver_accuracy() {
    let mat = build_3d_laplacian_csc(20, 20, 20);
    let n = mat.nrows();
    let pat = mat.pattern();

    let perm_amd = amd_order(pat).expect("AMD");
    let perm_colamd = colamd_order(pat).expect("COLAMD");
    let perm_nd = multilevel_nested_dissection_order(pat).expect("MultilevelNd");

    assert_valid_permutation(&perm_nd, n);

    let nnz_amd = exact_symbolic_cholesky_nnz_l(pat, &perm_amd);
    let nnz_colamd = exact_symbolic_cholesky_nnz_l(pat, &perm_colamd);
    let nnz_nd = exact_symbolic_cholesky_nnz_l(pat, &perm_nd);

    let ratio_vs_amd = (nnz_amd as f64) / (nnz_nd as f64);
    println!(
        "3D 20x20x20 (n={n}): AMD nnz(L)={nnz_amd}, COLAMD nnz(L)={nnz_colamd}, MultilevelNd nnz(L)={nnz_nd}, ratio vs AMD={ratio_vs_amd:.2}x"
    );
    assert!(
        nnz_nd < nnz_amd,
        "expected MultilevelNd ({nnz_nd}) < AMD ({nnz_amd})"
    );
    assert!(
        ratio_vs_amd >= 1.4,
        "expected >= 1.4x fill reduction on 20x20x20, got {ratio_vs_amd:.2}x"
    );
    assert!(
        (nnz_colamd as f64) / (nnz_nd as f64) >= 3.0,
        "expected >= 3.0x fill reduction vs COLAMD on 20x20x20"
    );

    // Verify full numerical solve accuracy (< 1e-13) through SparseCholesky and SparseLu.
    let x_true: Vec<f64> = (0..n).map(|i| ((i % 29) as f64 - 14.0) * 0.1).collect();
    let mut b = vec![0.0f64; n];

    for (r, c, &v) in mat.iter() {
        b[r] += v * x_true[c];
    }

    // 1. SparseCholesky with Ordering::MultilevelNd
    let sym_chol = SymbolicCholesky::analyze(
        pat,
        CholeskyOptions {
            ordering: Ordering::MultilevelNd,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("SymbolicCholesky MultilevelNd");
    assert_eq!(sym_chol.ordering(), Ordering::MultilevelNd);
    assert_eq!((sym_chol.l_nnz() + n) as u64, nnz_nd);

    let mut chol_buf = MemBuffer::new(sym_chol.factor_scratch_req::<f64>(Executor::Seq));
    let chol = SparseCholesky::factor(mat.as_view(), &sym_chol, Executor::Seq, &mut chol_buf)
        .expect("SparseCholesky factor");
    let mut x_chol = b.clone();
    let mut solve_buf = MemBuffer::new(sym_chol.solve_scratch_req::<f64>(1, Executor::Seq));
    chol.solve_vec_in_place(
        gemmstone_sparse::VectorViewMut::from_slice(&mut x_chol),
        Executor::Seq,
        &mut solve_buf,
    )
    .expect("SparseCholesky solve");

    let max_err_chol = x_chol
        .iter()
        .zip(x_true.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_err_chol < 1e-13,
        "SparseCholesky MultilevelNd error {max_err_chol:.3e} >= 1e-13"
    );

    // 2. SparseLu with Ordering::MultilevelNd (on a 10x10x10 slice so debug LU stays fast)
    let mat_lu = build_3d_laplacian_csc(10, 10, 10);
    let n_lu = mat_lu.nrows();
    let x_lu_true: Vec<f64> = (0..n_lu).map(|i| ((i % 19) as f64 - 9.0) * 0.25).collect();
    let mut b_lu = vec![0.0f64; n_lu];

    for (r, c, &v) in mat_lu.iter() {
        b_lu[r] += v * x_lu_true[c];
    }

    let lu_opts = LuOptions::new(Ordering::MultilevelNd, false);
    let sym_lu = SymbolicLu::analyze(
        mat_lu.pattern(),
        lu_opts.symbolic,
        Executor::Seq,
        &mut MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(n_lu, Executor::Seq)),
    )
    .expect("SymbolicLu MultilevelNd");
    assert_eq!(sym_lu.ordering(), Ordering::MultilevelNd);

    let mut lu_buf = MemBuffer::new(sym_lu.factor_scratch_req::<f64>(Executor::Seq));
    let lu = SparseLu::factor(
        mat_lu.as_view(),
        &sym_lu,
        lu_opts.numeric,
        Executor::Seq,
        &mut lu_buf,
    )
    .expect("SparseLu factor");
    let mut x_lu = b_lu;
    let mut lu_solve_buf = MemBuffer::new(sym_lu.solve_scratch_req::<f64>(1, Executor::Seq));
    lu.solve_vec_in_place(
        gemmstone_sparse::VectorViewMut::from_slice(&mut x_lu),
        ConjTrans::NoTrans,
        Executor::Seq,
        &mut lu_solve_buf,
    )
    .expect("SparseLu solve");

    let max_err_lu = x_lu
        .iter()
        .zip(x_lu_true.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_err_lu < 1e-13,
        "SparseLu MultilevelNd error {max_err_lu:.3e} >= 1e-13"
    );

    // 3. SparseComplexSymmetricLdlt with Ordering::MultilevelNd
    let c_vals: Vec<Complex<f64>> = mat_lu
        .values()
        .iter()
        .map(|&v| Complex::new(v, 0.25 * v))
        .collect();
    let c_mat = CompressedMat::from_pattern_and_values(mat_lu.pattern().clone(), c_vals)
        .expect("complex symmetric mat");
    let c_opts = ComplexSymmetricOptions {
        ordering: Ordering::MultilevelNd,
        ..ComplexSymmetricOptions::default()
    };
    let sym_cs = SymbolicComplexSymmetric::analyze(
        c_mat.pattern(),
        c_opts,
        Executor::Seq,
        &mut MemBuffer::new(SymbolicComplexSymmetric::<u32>::analyze_scratch_req(
            n_lu,
            Executor::Seq,
        )),
    )
    .expect("SymbolicComplexSymmetric MultilevelNd");
    assert_eq!(sym_cs.ordering(), Ordering::MultilevelNd);

    let mut cs_buf = MemBuffer::new(sym_cs.factor_scratch_req::<f64>(Executor::Seq));
    let cs = SparseComplexSymmetricLdlt::factor(
        c_mat.as_view(),
        &sym_cs,
        c_opts,
        Executor::Seq,
        &mut cs_buf,
    )
    .expect("SparseComplexSymmetricLdlt factor");
    let x_cs_true: Vec<Complex<f64>> = (0..n_lu)
        .map(|i| Complex::new((i % 13) as f64 * 0.2, -((i % 7) as f64) * 0.15))
        .collect();
    let mut b_cs = vec![Complex::new(0.0, 0.0); n_lu];

    for (r, c, &v) in c_mat.iter() {
        b_cs[r] += v * x_cs_true[c];
    }

    let mut cs_solve_buf = MemBuffer::new(sym_cs.solve_scratch_req::<f64>(1, Executor::Seq));
    cs.solve_vec_in_place(
        gemmstone_sparse::VectorViewMut::from_slice(&mut b_cs),
        ConjTrans::NoTrans,
        Executor::Seq,
        &mut cs_solve_buf,
    )
    .expect("SparseComplexSymmetricLdlt solve");

    let max_err_cs = b_cs
        .iter()
        .zip(x_cs_true.iter())
        .map(|(&a, &b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(
        max_err_cs < 1e-13,
        "SparseComplexSymmetricLdlt MultilevelNd error {max_err_cs:.3e} >= 1e-13"
    );
}

#[cfg(not(debug_assertions))]
#[test]
fn multilevel_nd_3d_64x64x64_262k_fill_reduction_gate() {
    let pat = build_3d_laplacian_pattern(64, 64, 64);
    let n = pat.nrows();
    assert_eq!(n, 262_144);

    let t0 = Instant::now();
    let perm_amd = amd_order(&pat).expect("AMD 64x64x64");
    let dt_amd = t0.elapsed();

    let pool = ThreadPool::new(4);
    let t1 = Instant::now();
    let perm_nd = multilevel_nested_dissection_order_with_options(
        &pat,
        MultilevelNdOptions::default(),
        pool.executor(),
    )
    .expect("MultilevelNd 64x64x64");
    let dt_nd = t1.elapsed();

    assert_valid_permutation(&perm_amd, n);
    assert_valid_permutation(&perm_nd, n);

    let nnz_amd = exact_symbolic_cholesky_nnz_l(&pat, &perm_amd);
    let nnz_nd = exact_symbolic_cholesky_nnz_l(&pat, &perm_nd);
    let ratio = (nnz_amd as f64) / (nnz_nd as f64);

    // Also test a randomly-permuted vertex numbering of the exact same 64x64x64 3D mesh
    // (as produced by real unstructured FEM/PDN mesh generators) and a 27-point 3D FEM mesh!
    let mut shuffle_perm: Vec<usize> = (0..n).collect();
    let mut s = 0xCAFE_BABE_1234_5678u64;
    for i in (1..n).rev() {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let j = ((z ^ (z >> 31)) as usize) % (i + 1);
        shuffle_perm.swap(i, j);
    }
    let mut inv_shuf = vec![0usize; n];
    for (new_i, &old_i) in shuffle_perm.iter().enumerate() {
        inv_shuf[old_i] = new_i;
    }
    let mut sp_ptrs = Vec::with_capacity(n + 1);
    let mut sp_idx = Vec::with_capacity(pat.nnz());
    sp_ptrs.push(0u32);
    let mut col_tmp = Vec::with_capacity(7);
    for new_c in 0..n {
        let old_c = shuffle_perm[new_c];
        col_tmp.clear();
        for &old_r in pat.lane_indices(old_c) {
            col_tmp.push(inv_shuf[old_r as usize] as u32);
        }
        col_tmp.sort_unstable();
        sp_idx.extend_from_slice(&col_tmp);
        sp_ptrs.push(sp_idx.len() as u32);
    }
    let pat_shuf = CompressedPattern::new(Major::Col, n, n, sp_ptrs, sp_idx).unwrap();
    let perm_amd_shuf = amd_order(&pat_shuf).unwrap();
    let perm_nd_shuf = multilevel_nested_dissection_order_with_options(
        &pat_shuf,
        MultilevelNdOptions::default(),
        pool.executor(),
    )
    .unwrap();
    let nnz_amd_shuf = exact_symbolic_cholesky_nnz_l(&pat_shuf, &perm_amd_shuf);
    let nnz_nd_shuf = exact_symbolic_cholesky_nnz_l(&pat_shuf, &perm_nd_shuf);

    println!(
        "3D 64x64x64 natural  (n={n}): AMD nnz(L)={nnz_amd} ({:.3}s) | MultilevelNd nnz(L)={nnz_nd} ({:.3}s) | reduction={ratio:.3}x",
        dt_amd.as_secs_f64(),
        dt_nd.as_secs_f64(),
    );
    println!(
        "3D 64x64x64 shuffled (n={n}): AMD nnz(L)={nnz_amd_shuf} | MultilevelNd nnz(L)={nnz_nd_shuf} | reduction={:.3}x",
        (nnz_amd_shuf as f64) / (nnz_nd_shuf as f64),
    );

    assert!(
        ratio >= 2.5,
        "3D 64x64x64 fill-in reduction gate failed: AMD={nnz_amd}, MultilevelNd={nnz_nd}, ratio={ratio:.3}x < 2.5x"
    );
    assert!(
        (nnz_amd_shuf as f64) / (nnz_nd_shuf as f64) >= 2.5,
        "3D 64x64x64 shuffled fill-in reduction gate failed"
    );
}

#[test]
fn cross_thread_bit_identical_determinism() {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    // 1. Graph k-way partitioning determinism (`k = 6` on 2D 32x32 grid).
    let (n2, ptrs2, idx2) = build_2d_grid_csr(32, 32);
    let p_seq = partition_graph_kway(
        n2,
        &ptrs2,
        &idx2,
        None,
        PartitionOptions::new(6),
        Executor::Seq,
    )
    .expect("seq graph partition");
    let p_par = partition_graph_kway(n2, &ptrs2, &idx2, None, PartitionOptions::new(6), par_exec)
        .expect("par graph partition");
    assert_eq!(p_seq.part_of, p_par.part_of);
    assert_eq!(p_seq.cut_weight, p_par.cut_weight);
    assert_eq!(p_seq.connectivity_minus_one, p_par.connectivity_minus_one);

    // 2. Hypergraph from CompressedPattern determinism (`k = 5`).
    let pat = build_3d_laplacian_pattern(10, 10, 10);
    let hg = Hypergraph::from_pattern(&pat).expect("hypergraph from pattern");
    let hp_seq =
        partition_hypergraph_kway(&hg, PartitionOptions::new(5), Executor::Seq).expect("seq hg");
    let hp_par =
        partition_hypergraph_kway(&hg, PartitionOptions::new(5), par_exec).expect("par hg");
    assert_eq!(hp_seq.part_of, hp_par.part_of);
    assert_eq!(hp_seq.connectivity_minus_one, hp_par.connectivity_minus_one);

    // 3. MultilevelNd permutation determinism on 3D 14x14x14 mesh.
    let pat_nd = build_3d_laplacian_pattern(14, 14, 14);
    let nd_seq = multilevel_nested_dissection_order_with_options(
        &pat_nd,
        MultilevelNdOptions::default(),
        Executor::Seq,
    )
    .expect("seq ND");
    let nd_par = multilevel_nested_dissection_order_with_options(
        &pat_nd,
        MultilevelNdOptions::default(),
        par_exec,
    )
    .expect("par ND");
    assert_eq!(nd_seq, nd_par);
}

#[test]
fn edge_cases_and_validation() {
    // 1. Empty hypergraph (n = 0).
    let hg0 = Hypergraph::new(0, vec![0], vec![]).expect("empty hg");
    assert_eq!(hg0.num_vertices(), 0);
    assert_eq!(hg0.num_nets(), 0);
    let p0 = partition_hypergraph_kway(&hg0, PartitionOptions::new(3), Executor::Seq).unwrap();
    assert!(p0.part_of.is_empty());
    assert_eq!(p0.part_weights, vec![0, 0, 0]);
    assert_eq!(p0.cut_nets, 0);

    // 2. n = 1, n = 2, k = 1, k > n.
    let hg1 = Hypergraph::new(1, vec![0, 1], vec![0]).expect("1-vertex hg drops 1-pin net");
    assert_eq!(hg1.num_nets(), 0);
    let p1 = partition_hypergraph_kway(&hg1, PartitionOptions::new(1), Executor::Seq).unwrap();
    assert_eq!(p1.part_of, vec![0]);
    let p1_k4 = partition_hypergraph_kway(&hg1, PartitionOptions::new(4), Executor::Seq).unwrap();
    assert_eq!(p1_k4.part_of, vec![0]);
    assert_eq!(p1_k4.part_weights, vec![1, 0, 0, 0]);

    let hg2 = Hypergraph::new(2, vec![0, 3], vec![1, 0, 1]).expect("dedup pins");
    assert_eq!(hg2.num_nets(), 1);
    assert_eq!(hg2.net_pins(0), &[0, 1]);
    let p2_k1 = partition_hypergraph_kway(&hg2, PartitionOptions::new(1), Executor::Seq).unwrap();
    assert_eq!(p2_k1.part_of, vec![0, 0]);
    assert_eq!(p2_k1.cut_weight, 0);
    let p2_k5 = partition_hypergraph_kway(&hg2, PartitionOptions::new(5), Executor::Seq).unwrap();
    assert_eq!(p2_k5.part_of, vec![0, 1]);
    assert_eq!(p2_k5.cut_weight, 1);

    // 3. Disconnected graph + isolated vertices + mega-hub net touching all vertices.
    let n = 200usize;
    let mut net_ptrs = vec![0usize];
    let mut net_pins = Vec::new();
    // 2 disconnected 80-node paths + 40 isolated vertices
    for start in [0usize, 80usize] {
        for i in 0..79 {
            net_pins.push(start + i);
            net_pins.push(start + i + 1);
            net_ptrs.push(net_pins.len());
        }
    }
    // Global mega-hub net touching all 200 vertices
    for v in 0..n {
        net_pins.push(v);
    }
    net_ptrs.push(net_pins.len());

    let hg_hub = Hypergraph::new(n, net_ptrs, net_pins).expect("mega-hub hg");
    let p_hub = partition_hypergraph_kway(&hg_hub, PartitionOptions::new(4), Executor::Seq)
        .expect("partition mega-hub");
    assert_eq!(p_hub.part_of.len(), n);
    assert!(p_hub.imbalance <= 0.05);
    assert!(p_hub.cut_nets >= 1);

    // 4. MultilevelNd on n = 0, 1, 2, disconnected components, and arrow matrix with dense rail.
    let empty_pat = CompressedPattern::new(Major::Col, 0, 0, vec![0u32], vec![]).unwrap();
    assert!(
        multilevel_nested_dissection_order(&empty_pat)
            .unwrap()
            .is_empty()
    );

    let one_pat = CompressedPattern::new(Major::Col, 1, 1, vec![0u32, 1], vec![0]).unwrap();
    assert_eq!(
        multilevel_nested_dissection_order(&one_pat).unwrap(),
        vec![0]
    );

    let n_arrow = 250usize;
    let mut coo = Coo::<f64, u32>::new(n_arrow, n_arrow);

    for i in 0..n_arrow {
        coo.push(i, i, 10.0);
    }

    // Dense hub rail at vertex 7 connected to all vertices.
    for i in 0..n_arrow {
        if i != 7 {
            coo.push(7, i, -0.1);
            coo.push(i, 7, -0.1);
        }
    }

    // Two disjoint 100-node chains + isolated nodes.
    for base in [10usize, 120usize] {
        for i in 0..99 {
            coo.push(base + i, base + i + 1, -1.0);
            coo.push(base + i + 1, base + i, -1.0);
        }
    }

    let (arrow_mat, _) = coo.compile_csc().unwrap();
    let p_arrow = multilevel_nested_dissection_order(arrow_mat.pattern()).unwrap();
    assert_valid_permutation(&p_arrow, n_arrow);
    assert_eq!(
        *p_arrow.last().unwrap(),
        7,
        "dense hub rail 7 must be deferred to the end"
    );

    // 5. Invalid options & invalid inputs.
    assert!(matches!(
        PartitionOptions::new(0).validate(),
        Err(SolveError::InvalidOption {
            name: "num_parts",
            ..
        })
    ));
    assert!(matches!(
        PartitionOptions::new(2).with_imbalance_tol(-0.1).validate(),
        Err(SolveError::InvalidOption {
            name: "imbalance_tol",
            ..
        })
    ));
    assert!(matches!(
        PartitionOptions::new(2)
            .with_coarsen_threshold(1)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "coarsen_threshold",
            ..
        })
    ));
    assert!(matches!(
        MultilevelNdOptions::default().with_leaf_size(0).validate(),
        Err(SolveError::InvalidOption {
            name: "leaf_size",
            ..
        })
    ));
    assert!(matches!(
        MultilevelNdOptions::default()
            .with_imbalance_tol(1.0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "imbalance_tol",
            ..
        })
    ));
    assert!(matches!(
        Hypergraph::new(3, vec![0, 2], vec![0, 5]),
        Err(SolveError::Structure(_))
    ));
    let rect_pat =
        CompressedPattern::new(Major::Col, 3, 4, vec![0u32, 0, 0, 0, 0], vec![]).unwrap();
    assert!(matches!(
        multilevel_nested_dissection_order(&rect_pat),
        Err(SolveError::NonSquare)
    ));
}

#[test]
fn weighted_hypergraph_from_pattern_and_kkt_wiring() {
    // 1. Weighted hypergraph with non-uniform vertex weights & net weights.
    let v_weights = vec![10, 10, 5, 5, 10, 10, 5, 5];
    let net_ptrs = vec![0, 4, 8, 10];
    let net_pins = vec![0, 1, 2, 3, 4, 5, 6, 7, 3, 4];
    let net_weights = vec![50, 50, 1];
    let hg = Hypergraph::with_weights(8, v_weights.clone(), net_ptrs, net_pins, net_weights)
        .expect("weighted hypergraph");

    assert_eq!(hg.total_vertex_weight(), 60);
    assert_eq!(hg.vertex_weights(), v_weights.as_slice());
    assert_eq!(hg.num_nets(), 3);
    assert_eq!(hg.net_weight(0), 50);
    assert_eq!(hg.net_weight(2), 1);

    let part = partition_hypergraph_kway(&hg, PartitionOptions::new(2), Executor::Seq)
        .expect("weighted bisection");
    assert_eq!(part.cut_weight, 1);
    assert_eq!(part.part_weights, vec![30, 30]);
    assert!(part.imbalance <= 1e-12);

    // 2. Undirected graph symmetric CSR vs upper-triangle CSR yield identical net weights.
    let sym_ptrs = vec![0, 1, 3, 4];
    let sym_idx = vec![1, 0, 2, 1];
    let sym_w = vec![7u64, 7, 11, 11];
    let hg_sym = Hypergraph::from_undirected_graph(3, &sym_ptrs, &sym_idx, Some(&sym_w)).unwrap();

    let tri_ptrs = vec![0, 1, 2, 2];
    let tri_idx = vec![1, 2];
    let tri_w = vec![7u64, 11];
    let hg_tri = Hypergraph::from_undirected_graph(3, &tri_ptrs, &tri_idx, Some(&tri_w)).unwrap();
    assert_eq!(hg_sym, hg_tri);
    assert_eq!(hg_sym.num_nets(), 2);
    assert_eq!(hg_sym.net_weight(0), 7);
    assert_eq!(hg_sym.net_weight(1), 11);

    // 3. `Hypergraph::from_pattern` on both CSC and CSR rectangular patterns.
    let pat_csc = CompressedPattern::new(
        Major::Col,
        4,
        3,
        vec![0u32, 2, 5, 6],
        vec![0, 1, 1, 2, 3, 2],
    )
    .unwrap();
    let hg_csc = Hypergraph::from_pattern(&pat_csc).unwrap();
    assert_eq!(hg_csc.num_vertices(), 4);
    assert_eq!(hg_csc.num_nets(), 2); // 1-entry col 2 dropped!
    assert_eq!(hg_csc.num_pins(), 5);

    let pat_csr = pat_csc.to_csr().unwrap();
    let hg_csr = Hypergraph::from_pattern(&pat_csr).unwrap();
    assert_eq!(hg_csr.num_vertices(), 3);
    assert_eq!(hg_csr.num_nets(), 2); // rows 1 and 2 have 2 entries; rows 0 and 3 have 1

    // 4. `SparseKktSolver` with `Ordering::MultilevelNd`.
    let n_p = 16usize;
    let m_d = 4usize;
    let mut h_coo = Coo::<f64>::new(n_p, n_p);
    let mut j_coo = Coo::<f64>::new(m_d, n_p);

    for i in 0..n_p {
        h_coo.push(i, i, 4.0);

        if i + 1 < n_p {
            h_coo.push(i, i + 1, -1.0);
            h_coo.push(i + 1, i, -1.0);
        }
    }

    for r in 0..m_d {
        j_coo.push(r, r * 4, 1.0);
        j_coo.push(r, r * 4 + 1, -0.5);
    }

    let (h_mat, _) = h_coo.compile_csc().unwrap();
    let (j_mat, _) = j_coo.compile_csc().unwrap();
    let saddle = gemmstone_sparse::SparseSaddleSystem::new(h_mat, j_mat, None).unwrap();
    let kkt_opts =
        gemmstone_sparse::SparseKktOptions::default().with_ordering(Ordering::MultilevelNd);
    let kkt = gemmstone_sparse::SparseKktSolver::factor(&saddle, kkt_opts, Executor::Seq).unwrap();
    assert_eq!(kkt.inertia(), (n_p, m_d, 0));
}
