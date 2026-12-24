use crate::{
    ConjTrans, Coo, Executor::Seq, LuOptions, MemBuffer, MemStack, NumericLu, Ordering,
    RefactorStatus, SolveError, SymbolicLu, VectorViewMut,
};

fn retry_after_singular(values: [f64; 4], failed_step: usize) {
    let mut coo = Coo::<f64, u32>::new(2, 2);
    for row in 0..2 {
        for col in 0..2 {
            coo.push(row, col, if row == col { 2.0 } else { 1.0 });
        }
    }
    let (mut mat, _) = coo.compile_csc().unwrap();
    let opts = LuOptions::default();
    let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
    let mut mem = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Seq)
            .or(sym.refactor_scratch_req::<f64>(Seq))
            .or(sym.solve_scratch_req::<f64>(1, Seq)),
    );
    let mut lu = NumericLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    mat.values_mut().copy_from_slice(&values);
    assert_eq!(
        lu.refactor(
            mat.as_view(),
            &sym,
            opts.numeric,
            Seq,
            MemStack::new(&mut mem)
        ),
        Err(SolveError::singular(sym.col_perm()[failed_step] as usize))
    );
    let mut bad_rhs = [3., 3.];
    assert_eq!(
        lu.solve_vec_in_place(
            &sym,
            VectorViewMut::from_slice(&mut bad_rhs),
            ConjTrans::NoTrans,
            Seq,
            MemStack::new(&mut mem)
        ),
        Err(SolveError::InvalidFactorization)
    );
    assert_eq!(bad_rhs, [3., 3.]);
    assert_eq!(
        lu.estimate_rcond_1(&sym, 0., Seq, MemStack::new(&mut [])),
        Err(SolveError::InvalidFactorization)
    );
    mat.values_mut().copy_from_slice(&[2., 1., 1., 2.]);
    let status = lu
        .refactor(
            mat.as_view(),
            &sym,
            opts.numeric,
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
    assert_eq!(status, RefactorStatus::Repivoted);
    let mut x = [3., 3.];
    lu.solve_vec_in_place(
        &sym,
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    assert!(
        x.iter().all(|v| (v - 1.0).abs() < 1e-12),
        "{status:?} gave {x:?}, expected [1,1]"
    );
}

#[test]
fn retry_after_all_zeros() {
    retry_after_singular([0., 0., 0., 0.], 0)
}

#[test]
fn retry_after_zero_first_column() {
    retry_after_singular([0., 0., 1., 2.], 1)
}

#[test]
fn reject_another_symbolic_order_without_damaging_original_factors() {
    let n = 4;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for row in 0..n {
        coo.push(row, row, 10.0 + row as f64);
        if row > 0 {
            coo.push(0, row, 1.);
            coo.push(row, 0, 1.);
        }
    }
    let (mat, _) = coo.compile_csc().unwrap();
    let opts = LuOptions::default();
    let opts2 = LuOptions::new(Ordering::Natural, true);
    let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
    let sym2 = SymbolicLu::with_options(mat.pattern(), opts2.symbolic).unwrap();
    assert_ne!(sym.col_perm(), sym2.col_perm());
    let mut mem = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Seq)
            .or(sym2.refactor_scratch_req::<f64>(Seq))
            .or(sym2.solve_scratch_req::<f64>(1, Seq)),
    );
    let mut lu = NumericLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    let mut x = [13., 12., 13., 14.];
    assert_eq!(
        lu.solve_vec_in_place(
            &sym2,
            VectorViewMut::from_slice(&mut x),
            ConjTrans::NoTrans,
            Seq,
            MemStack::new(&mut mem)
        ),
        Err(SolveError::SymbolicMismatch)
    );
    assert_eq!(
        lu.refactor(
            mat.as_view(),
            &sym2,
            opts2.numeric,
            Seq,
            MemStack::new(&mut mem)
        ),
        Err(SolveError::SymbolicMismatch)
    );
    assert_eq!(
        lu.factor_into(
            mat.as_view(),
            &sym2,
            opts2.numeric,
            Seq,
            MemStack::new(&mut mem)
        ),
        Err(SolveError::SymbolicMismatch)
    );

    // Rejecting a plan before mutation must leave the original factors usable.
    lu.solve_vec_in_place(
        &sym.clone(),
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
}

#[test]
fn cancelled_fill_can_become_nonzero_on_reuse() {
    let n = 512;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for j in 0..n {
        coo.push(j, j, 2.);
    }
    for j in 1..3 {
        coo.push(j, 0, 1.);
        coo.push(0, j, 1.);
    }
    // Both positions cancel exactly after eliminating column zero.
    coo.push(1, 2, 0.5);
    coo.push(2, 1, 0.5);
    let (mut mat, _) = coo.compile_csc().unwrap();
    let opts = LuOptions::new(Ordering::Natural, false);
    let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
    let mut mem = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Seq)
            .or(sym.solve_scratch_req::<f64>(1, Seq)),
    );
    let mut lu = NumericLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    for a in mat.values_mut() {
        if *a == 0.5 {
            *a = 1.;
        }
    }
    assert_eq!(
        lu.refactor(
            mat.as_view(),
            &sym,
            opts.numeric,
            Seq,
            MemStack::new(&mut mem)
        ),
        Ok(RefactorStatus::Reused)
    );
    let mut x = vec![2.; n];
    x[..3].fill(4.);
    lu.solve_vec_in_place(
        &sym,
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
}

#[test]
fn zero_stamps_across_packed_panels_can_toggle_repeatedly() {
    // A dense leading square crosses several panels and exercises both
    // triangular and trailing updates. The rest of the block is diagonal.
    let (n, width) = (512, 96);
    let mut coo = Coo::<f64, u32>::new(n, n);
    for j in 0..n {
        coo.push(j, j, 128.);
        if j < width {
            for i in 0..width {
                if i != j {
                    coo.push(i, j, 0.);
                }
            }
        }
    }
    let (mut mat, _) = coo.compile_csc().unwrap();
    let opts = LuOptions::new(Ordering::Natural, false);
    let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
    let mut mem = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Seq)
            .or(sym.solve_scratch_req::<f64>(1, Seq)),
    );
    let mut lu = NumericLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    lu.freeze();
    for coupling in [-1., 0., 0.5] {
        for a in mat.values_mut() {
            if *a != 128. {
                *a = coupling;
            }
        }
        assert_eq!(
            lu.refactor(
                mat.as_view(),
                &sym,
                opts.numeric,
                Seq,
                MemStack::new(&mut mem)
            ),
            Ok(RefactorStatus::Reused)
        );
        let mut x = vec![128.; n];
        x[..width].fill(128. + (width - 1) as f64 * coupling);
        lu.solve_vec_in_place(
            &sym,
            VectorViewMut::from_slice(&mut x),
            ConjTrans::NoTrans,
            Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
        assert!(
            x.iter().all(|v| (v - 1.).abs() < 1e-12),
            "coupling = {coupling}, x[0] = {}",
            x[0]
        );
    }
}
