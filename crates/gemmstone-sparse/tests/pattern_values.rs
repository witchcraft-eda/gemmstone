//! Integration tests for shared `PatternValues`, `PatternSlots` direct-slot sparse LU updates,
//! and Markowitz/compact-tape refactorization.

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{ConjTrans, Executor, MemBuffer, MemStack, SolveError, StructureError};
use gemmstone_sparse::{
    Complex, Coo, LuOptions, Ordering, PatternBuilder, PatternSlots, RefactorStatus,
    SparseLuWorkspace, VectorViewMut,
};

#[test]
fn frequency_sweeps_share_real_and_complex_structure() {
    let mut builder = PatternBuilder::<u32>::new(2, 2);
    let b = builder.push(1, 1);
    let a = builder.push(0, 0);
    let duplicate = builder.push(0, 0);
    let (pattern, map) = builder.compile_csc().unwrap();
    assert_eq!(map.slot(a), map.slot(duplicate));
    let mut g = pattern.filled(0.0_f64);
    let mut c = pattern.filled(0.0_f64);
    for slot in [a, b] {
        g.try_stamp(map.slot(slot), 2.).unwrap();
        c.try_stamp(map.slot(slot), 0.25).unwrap();
    }
    let mut y = pattern.filled(Complex::from_cartesian(0., 0.));
    let mut scratch = gemmstone_sparse::MemBuffer::new(gemmstone_sparse::StackReq::EMPTY);
    let mut dc = SparseLuWorkspace::analyze(&pattern).unwrap();
    dc.factor(g.as_view(), &mut scratch).unwrap();
    let mut ac = dc.fork();
    for w in [0., 1., 1e4, 1e9] {
        y.zip_linear(&g, 1., &c, Complex::from_cartesian(0., w))
            .unwrap();
        let mut x = [Complex::from_cartesian(1., 0.); 2];
        ac.factor(y.as_view(), &mut scratch)
            .unwrap()
            .solve_slice_in_place(&mut x, gemmstone_sparse::Executor::Seq, &mut scratch)
            .unwrap();
        assert!((x[0] * y.values()[0] - 1.).norm() < 1e-14);
        assert!(std::ptr::eq(g.as_view().indices(), y.as_view().indices()));
    }
}
#[test]
fn mismatched_patterns_are_rejected_before_writing() {
    let mut builder = PatternBuilder::<usize>::new(2, 2);
    builder.push(1, 0);
    let (p, m) = builder.compile_csc().unwrap();
    let mut other = PatternBuilder::<usize>::new(2, 2);
    other.push(0, 1);
    let (q, _) = other.compile_csc().unwrap();
    let mut out = q.filled(5.);
    assert_eq!(
        out.try_stamp(m.slot(0), 2.),
        Err(StructureError::ForeignStampSlot)
    );
    assert_eq!(
        out.zip_linear(&p.filled(2.), 1., &q.filled(1.), 1.),
        Err(StructureError::PatternMismatch)
    );
    assert_eq!(out.values(), &[5.]);
    assert!(p.bind(vec![0.; 2]).is_err());
}

#[test]
fn factor_slots_unique_and_duplicate_match_standard_factor_bit_for_bit() {
    // Multi-block BTF matrix with singletons, off-diagonal coupling, and two nontrivial blocks.
    let n = 10;
    let mut coo = Coo::<f64, u32>::new(n, n);
    let mut src_slots = Vec::new();
    let mut arena = Vec::new();

    // Push a mix of unique and duplicate entries so we test both paths.
    let mut push_entry = |r: usize, c: usize, v: f64| {
        coo.push(r, c, v);
        let slot = arena.len() + 1; // sparse strided external arena
        arena.push(0.0);
        arena.push(v);
        src_slots.push(slot);
    };

    for blk in 0..2 {
        let base = blk * 4;

        for i in 0..4 {
            push_entry(base + i, base + i, 4.0 + (i + blk) as f64);

            if i + 1 < 4 {
                push_entry(base + i, base + i + 1, -0.75);
                push_entry(base + i + 1, base + i, -0.5);
            }
        }

        // Extra duplicate entry on the first diagonal of each block.
        push_entry(base, base, 1.25);
    }

    // Two singletons and off-diagonal BTF couplings.
    push_entry(8, 8, 3.5);
    push_entry(9, 9, 2.25);
    push_entry(0, 4, -0.2);
    push_entry(2, 8, 0.35);
    push_entry(5, 9, -0.4);

    let (mat, stamp_map) = coo.compile_csc().unwrap();
    let dup_slots = PatternSlots::from_stamp_map(mat.pattern(), &stamp_map, &src_slots).unwrap();
    assert!(!dup_slots.is_unique());

    // Build an equivalent unique 1-to-1 slot map (permuted external arena).
    let nnz = mat.nnz();
    let unique_perm: Vec<usize> = (0..nnz).map(|k| ((k * 7 + 3) % nnz) * 3 + 2).collect();
    let mut unique_arena = vec![f64::NAN; nnz * 3 + 2];
    for (k, &s) in unique_perm.iter().enumerate() {
        unique_arena[s] = mat.values()[k];
    }
    let unique_slots = PatternSlots::from_primary_slots(mat.pattern(), unique_perm).unwrap();
    assert!(unique_slots.is_unique());

    let opts = LuOptions::new(Ordering::Amd, true);
    let mut ws_ref =
        SparseLuWorkspace::<f64, u32>::analyze_with_options(mat.pattern(), opts).unwrap();
    let mut ws_uniq = ws_ref.fork::<f64>();
    let mut ws_dup = ws_ref.fork::<f64>();

    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();
    let req = ws_ref.factor_scratch_req(par_exec);
    let mut buf = MemBuffer::new(req);

    // 1. First factorization (unique, duplicate, and reference).
    let rhs_orig: Vec<f64> = (0..n).map(|i| 1.0 + 0.3 * i as f64).collect();
    let mut x_ref = rhs_orig.clone();
    let mut x_uniq = rhs_orig.clone();
    let mut x_dup = rhs_orig.clone();

    ws_ref
        .factor(mat.as_view(), (par_exec, MemStack::new(&mut buf)))
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_ref),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    ws_uniq
        .factor_slots(
            &unique_arena,
            &unique_slots,
            (par_exec, MemStack::new(&mut buf)),
        )
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_uniq),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    ws_dup
        .factor_slots(&arena, &dup_slots, (par_exec, MemStack::new(&mut buf)))
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_dup),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    assert_eq!(x_uniq, x_ref);
    assert_eq!(x_dup, x_ref);

    // 2. Warm refactor with perturbed values (Reused status, bit-identical parity).
    for v in &mut arena {
        *v *= 1.15;
    }
    let mut mat2 = mat.clone();
    dup_slots.gather_into_mat(&arena, &mut mat2).unwrap();
    for (k, &s) in unique_slots.primary_slots().iter().enumerate() {
        unique_arena[s] = mat2.values()[k];
    }

    let mut x_ref2 = rhs_orig.clone();
    let mut x_uniq2 = rhs_orig.clone();
    let mut x_dup2 = rhs_orig.clone();

    let f_ref2 = ws_ref
        .factor(mat2.as_view(), (par_exec, MemStack::new(&mut buf)))
        .unwrap();
    assert_eq!(f_ref2.status(), Some(RefactorStatus::Reused));
    f_ref2
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_ref2),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    let f_uniq2 = ws_uniq
        .factor_slots(
            &unique_arena,
            &unique_slots,
            (par_exec, MemStack::new(&mut buf)),
        )
        .unwrap();
    assert_eq!(f_uniq2.status(), Some(RefactorStatus::Reused));
    f_uniq2
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_uniq2),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    let f_dup2 = ws_dup
        .factor_slots(&arena, &dup_slots, (par_exec, MemStack::new(&mut buf)))
        .unwrap();
    assert_eq!(f_dup2.status(), Some(RefactorStatus::Reused));
    f_dup2
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_dup2),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    assert_eq!(x_uniq2, x_ref2);
    assert_eq!(x_dup2, x_ref2);

    // 3. Switching back and forth between `factor` and `factor_slots` on the same workspace,
    //    plus `reset_pivots_from`, must recompile scatter_pairs safely and stay bit-identical.
    let mut ws_mix = ws_ref.fork::<f64>();
    ws_mix.reset_pivots_from(ws_ref.current().unwrap()).unwrap();
    let mut x_mix = rhs_orig.clone();
    ws_mix
        .factor_slots(
            &unique_arena,
            &unique_slots,
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_mix),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    assert_eq!(x_mix, x_ref2);

    let mut x_mix_back = rhs_orig.clone();
    ws_mix
        .factor(mat2.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_mix_back),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
    assert_eq!(x_mix_back, x_ref2);

    // 4. Error checks: short slice and mismatched pattern fail cleanly without invalidating factors.
    assert!(matches!(
        ws_uniq.factor_slots(&unique_arena[..2], &unique_slots, &mut buf),
        Err(SolveError::Structure(
            StructureError::IndexOutOfBounds { .. }
        ))
    ));
    assert!(ws_uniq.current().is_some());

    let mut other_coo = Coo::<f64, u32>::new(2, 2);
    other_coo.push(0, 0, 1.0);
    other_coo.push(1, 1, 1.0);
    let (other_mat, _) = other_coo.compile_csc().unwrap();
    let other_slots = PatternSlots::from_primary_slots(other_mat.pattern(), vec![0, 1]).unwrap();
    assert_eq!(
        ws_uniq
            .factor_slots(&unique_arena, &other_slots, &mut buf)
            .unwrap_err(),
        SolveError::SymbolicMismatch
    );
    assert!(ws_uniq.current().is_some());
}

#[test]
fn markowitz_ordering_and_compact_tape_solve_asymmetric_mna_with_repivot() {
    // Asymmetric analog MNA-style 64-node circuit with unidirectional transconductance and
    // voltage-source saddle-point branches.
    let grid = 8usize;
    let nodes = grid * grid;
    let n = nodes + 2;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for r in 0..grid {
        for c in 0..grid {
            let u = r * grid + c;
            coo.push(u, u, 0.25 + ((u * 7) % 11) as f64 * 0.05);

            if c + 1 < grid {
                let v = u + 1;
                coo.push(u, u, 1.0);
                coo.push(v, v, 1.0);
                coo.push(u, v, -1.0);
                coo.push(v, u, -1.0);
                // Asymmetric transconductance coupling
                coo.push(v, u, 0.45);
            }

            if r + 1 < grid {
                let v = u + grid;
                coo.push(u, u, 0.8);
                coo.push(v, v, 0.8);
                coo.push(u, v, -0.8);
                coo.push(v, u, -0.8);
            }
        }
    }

    // Two voltage-source branches (zero diagonal saddle-point rows).
    coo.push(0, nodes, 1.0);
    coo.push(nodes, 0, 1.0);
    coo.push(nodes - 1, nodes + 1, 1.0);
    coo.push(nodes + 1, nodes - 1, 1.0);

    let (mat, _) = coo.compile_csc().unwrap();
    let opts_mk = LuOptions::new(Ordering::Markowitz, true);
    let opts_amd = LuOptions::new(Ordering::Amd, true);

    let mut ws_mk =
        SparseLuWorkspace::<f64, u32>::analyze_with_options(mat.pattern(), opts_mk).unwrap();
    let mut ws_amd =
        SparseLuWorkspace::<f64, u32>::analyze_with_options(mat.pattern(), opts_amd).unwrap();
    assert_eq!(ws_mk.symbolic().ordering(), Ordering::Markowitz);

    let mut buf = MemBuffer::new(
        ws_mk
            .factor_scratch_req(Executor::Seq)
            .or(ws_amd.factor_scratch_req(Executor::Seq)),
    );

    let rhs: Vec<f64> = (0..n).map(|i| 1.0 + 0.02 * i as f64).collect();
    let mut x_mk = rhs.clone();
    let mut x_amd = rhs.clone();

    ws_mk
        .factor(mat.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_mk),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    ws_amd
        .factor(mat.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_amd),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    for (a, b) in x_mk.iter().zip(&x_amd) {
        assert!(
            (a - b).abs() < 1e-12,
            "Markowitz vs AMD mismatch: {a} vs {b}"
        );
    }

    // Warm compact-tape refactor must hit `Reused` and match AMD accurately.
    let mut mat2 = mat.clone();
    for v in mat2.values_mut() {
        *v *= 1.3;
    }

    let mut x_mk2 = rhs.clone();
    let mut x_amd2 = rhs.clone();
    let f_mk2 = ws_mk
        .factor(mat2.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap();
    assert_eq!(f_mk2.status(), Some(RefactorStatus::Reused));
    f_mk2
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_mk2),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    ws_amd
        .factor(mat2.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap()
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_amd2),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

    for (a, b) in x_mk2.iter().zip(&x_amd2) {
        assert!(
            (a - b).abs() < 1e-12,
            "Compact tape refactor mismatch: {a} vs {b}"
        );
    }

    // Also test Complex<f64> compact tape refactor!
    let mut ws_c = ws_mk.fork::<Complex<f64>>();
    let mat_c_vals: Vec<_> = mat
        .values()
        .iter()
        .enumerate()
        .map(|(k, &v)| Complex::from_cartesian(v, 0.05 * ((k % 5) as f64 - 2.0)))
        .collect();
    let mat_c =
        gemmstone_sparse::CompressedMat::from_pattern_and_values(mat.pattern().clone(), mat_c_vals)
            .unwrap();
    let mut cbuf = MemBuffer::new(ws_c.factor_scratch_req(Executor::Seq));
    ws_c.factor(mat_c.as_view(), (Executor::Seq, MemStack::new(&mut cbuf)))
        .unwrap();
    let fc2 = ws_c
        .factor(mat_c.as_view(), (Executor::Seq, MemStack::new(&mut cbuf)))
        .unwrap();
    assert_eq!(fc2.status(), Some(RefactorStatus::Reused));
    let mut xc = vec![Complex::from_cartesian(1.0, -0.5); n];
    fc2.solve_vec_in_place(
        VectorViewMut::from_slice(&mut xc),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut cbuf),
    )
    .unwrap();
    assert!(xc.iter().all(|v| v.is_finite()));
}
