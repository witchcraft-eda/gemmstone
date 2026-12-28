use super::*;
use crate::coo::Coo;

fn reference_ldl_symbolic<I: SparseIndex>(
    n: usize,
    b_col_ptrs: &[usize],
    b_entries: &[PermutedUpperEntry<I>],
) -> (Vec<usize>, Vec<usize>) {
    let mut etree = vec![NONE; n];
    let mut flag = vec![NONE; n];
    let mut counts = vec![0usize; n];

    for k in 0..n {
        flag[k] = k;

        for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
            let mut i = entry.row.to_usize();

            while i < k && flag[i] != k {
                if etree[i] == NONE {
                    etree[i] = k;
                }

                counts[i] += 1;
                flag[i] = k;
                i = etree[i];
            }
        }
    }

    (etree, counts)
}

#[test]
fn gnp_column_counts_and_lazy_supernode_rows_match_reference_ldl_symbolic() {
    // 1. 2D 9-point grid + disconnected 5-node block tested across post-ordered and
    //    non-post-ordered orderings (`Amd`, `Natural`, `Rcm`, `NestedDissection`).
    let side = 16usize;
    let grid_n = side * side;
    let n = grid_n + 5;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            coo.push(u, u, 8.0);

            if c + 1 < side {
                coo.push(u, u + 1, -1.0);
                coo.push(u + 1, u, -1.0);
            }
            if r + 1 < side {
                coo.push(u, u + side, -1.0);
                coo.push(u + side, u, -1.0);
            }
            if r + 1 < side && c + 1 < side {
                coo.push(u, u + side + 1, -0.2);
                coo.push(u + side + 1, u, -0.2);
            }
        }
    }

    // Disconnected 5-node cycle component.
    for i in 0..5 {
        let u = grid_n + i;
        let v = grid_n + ((i + 1) % 5);
        coo.push(u, u, 4.0);
        coo.push(u, v, -0.5);
        coo.push(v, u, -0.5);
    }

    let (mat, _) = coo.compile_csc().unwrap();

    for ordering in [
        Ordering::Amd,
        Ordering::Natural,
        Ordering::Rcm,
        Ordering::NestedDissection,
    ] {
        let sym = SymbolicCholesky::analyze(
            mat.pattern(),
            CholeskyOptions { ordering },
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();

        let (ref_etree, ref_counts) = reference_ldl_symbolic(n, &sym.b_col_ptrs, &sym.b_entries);

        assert_eq!(sym.etree_raw(), ref_etree.as_slice(), "{ordering:?} etree");

        let got_counts: Vec<usize> = (0..n)
            .map(|j| sym.l_col_ptrs[j + 1] - sym.l_col_ptrs[j])
            .collect();
        assert_eq!(got_counts, ref_counts, "{ordering:?} l_col_counts");
        assert_eq!(sym.l_nnz(), ref_counts.iter().sum::<usize>());

        // Materialize lazy `l_row_indices` and verify every supernode's tail rows match
        // the last column's exact simplicial row list.
        let l_rows = sym.l_row_indices();
        assert_eq!(l_rows.len(), sym.l_nnz());

        if let Some(sn) = sym.supernodal_data() {
            for s in 0..sn.num_supernodes() {
                let c0 = sn.col_ptrs[s];
                let c1 = sn.col_ptrs[s + 1];
                let w = c1 - c0;
                let tail = &sn.rows[sn.row_ptrs[s] + w..sn.row_ptrs[s + 1]];
                let ref_tail: Vec<usize> = l_rows[sym.l_col_ptrs[c1 - 1]..sym.l_col_ptrs[c1]]
                    .iter()
                    .map(|r| r.to_usize())
                    .collect();
                assert_eq!(tail, ref_tail.as_slice(), "{ordering:?} snode {s} tail");
            }
        }

        // Lazy `etree_plan()` must also initialize cleanly on supernodal plans.
        assert!(!sym.etree_plan().nodes.is_empty());
    }

    // 2. Saddle-point zero-diagonal dual-partitioned pattern (`partition_dual == true`).
    let np = 12usize;
    let nd = 4usize;
    let nk = np + nd;
    let mut coo_kkt = Coo::<f64, u32>::new(nk, nk);

    for i in 0..np {
        coo_kkt.push(i, i, 4.0);
        if i + 1 < np {
            coo_kkt.push(i, i + 1, -1.0);
            coo_kkt.push(i + 1, i, -1.0);
        }
    }
    for d in 0..nd {
        let r = np + d;
        for offset in 0..3 {
            let p = (d * 3 + offset) % np;
            coo_kkt.push(r, p, 1.0);
            coo_kkt.push(p, r, 1.0);
        }
    }

    let (mat_kkt, _) = coo_kkt.compile_csc().unwrap();
    let sym_kkt = SymbolicCholesky::new(mat_kkt.pattern()).unwrap();
    let (ref_etree, ref_counts) =
        reference_ldl_symbolic(nk, &sym_kkt.b_col_ptrs, &sym_kkt.b_entries);
    let got_counts: Vec<usize> = (0..nk)
        .map(|j| sym_kkt.l_col_ptrs[j + 1] - sym_kkt.l_col_ptrs[j])
        .collect();

    assert!(sym_kkt.is_partitioned());
    assert_eq!(sym_kkt.etree_raw(), ref_etree.as_slice());
    assert_eq!(got_counts, ref_counts);
}
