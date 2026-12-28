use super::*;
use crate::coo::Coo;

fn assert_valid_permutation(perm: &[usize], n: usize) {
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &v in perm {
        assert!(v < n, "vertex {v} out of range 0..{n}");
        assert!(!seen[v], "duplicate vertex {v}");
        seen[v] = true;
    }
}

#[test]
fn amd_and_colamd_produce_valid_bijections_and_defer_arrow_hub() {
    // 30x30 arrow matrix: hub at node 0!
    // Natural order causes O(n^2) fill-in (~435 entries); AMD & COLAMD must put node 0 LAST
    // (zero fill-in!).
    let n = 30;
    let mut coo = Coo::<f64, u32>::new(n, n);
    coo.push(0, 0, 100.0);
    for i in 1..n {
        coo.push(i, i, 10.0);
        coo.push(i, 0, 1.0);
        coo.push(0, i, 1.0);
    }
    let (mat, _) = coo.compile_csc().unwrap();

    let p_amd = amd_order(mat.pattern()).unwrap();
    let p_colamd = colamd_order(mat.pattern()).unwrap();
    let p_markowitz = markowitz_order(mat.pattern()).unwrap();

    for perm in [&p_amd, &p_colamd, &p_markowitz] {
        assert_valid_permutation(perm, n);
        // Hub node 0 must be deferred to the final 2 vertices (eliminating either of the
        // last 2 vertices produces zero fill-in!).
        assert!(
            perm[n - 2..].contains(&0),
            "hub node 0 was eliminated too early: {perm:?}"
        );
    }
}

#[test]
fn amd_and_colamd_handle_trivial_disconnected_dense_rails_meshes_and_cliques() {
    // 1. 0x0 and 1x1
    let empty = CompressedPattern::new(crate::Major::Col, 0, 0, vec![0u32], vec![]).unwrap();
    assert!(amd_order(&empty).unwrap().is_empty());
    assert!(colamd_order(&empty).unwrap().is_empty());

    let one = CompressedPattern::new(crate::Major::Col, 1, 1, vec![0u32, 1], vec![0]).unwrap();
    assert_eq!(amd_order(&one).unwrap(), vec![0]);
    assert_eq!(colamd_order(&one).unwrap(), vec![0]);

    // 2. Disconnected components + isolated vertices + dense power/ground rails
    let n_disc = 80usize;
    let mut coo_disc = Coo::<f64, u32>::new(n_disc, n_disc);
    for i in 0..n_disc {
        coo_disc.push(i, i, 4.0);
    }
    // Dense rail at node 3 connected to almost all vertices
    for i in 5..n_disc {
        coo_disc.push(3, i, -0.01);
        coo_disc.push(i, 3, -0.01);
    }
    // Disconnected 8-node cliques (e.g. multi-terminal subcircuit blocks)
    for base in [10usize, 25, 45] {
        for u in base..base + 8 {
            for v in base..base + 8 {
                if u != v {
                    coo_disc.push(u, v, -0.1);
                }
            }
        }
    }
    let (mat_disc, _) = coo_disc.compile_csc().unwrap();
    let p_amd_disc = amd_order(mat_disc.pattern()).unwrap();
    let p_col_disc = colamd_order(mat_disc.pattern()).unwrap();
    let p_mk_disc = markowitz_order(mat_disc.pattern()).unwrap();
    assert_valid_permutation(&p_amd_disc, n_disc);
    assert_valid_permutation(&p_col_disc, n_disc);
    assert_valid_permutation(&p_mk_disc, n_disc);
    // Dense rail node 3 (> dense_thresh) must be deferred to the very end!
    assert_eq!(*p_amd_disc.last().unwrap(), 3);
    assert_eq!(*p_col_disc.last().unwrap(), 3);
    assert_eq!(*p_mk_disc.last().unwrap(), 3);

    // 3. 64x64 5-point and 9-point 2D meshes (4,096 vertices)
    let side = 64usize;
    let n_mesh = side * side;
    for nine_pt in [false, true] {
        let mut coo = Coo::<f64, u32>::with_capacity(n_mesh, n_mesh, n_mesh * 9);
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
                if nine_pt && r + 1 < side && c + 1 < side {
                    coo.push(u, u + side + 1, -0.5);
                    coo.push(u + side + 1, u, -0.5);
                    coo.push(u + 1, u + side, -0.5);
                    coo.push(u + side, u + 1, -0.5);
                }
            }
        }
        let (mesh, _) = coo.compile_csc().unwrap();
        let p_amd = amd_order(mesh.pattern()).unwrap();
        let p_colamd = colamd_order(mesh.pattern()).unwrap();
        assert_valid_permutation(&p_amd, n_mesh);
        assert_valid_permutation(&p_colamd, n_mesh);
    }
}
