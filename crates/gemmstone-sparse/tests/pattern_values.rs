use gemmstone_core::StructureError;
use gemmstone_sparse::{Complex, PatternBuilder, SparseError, SparseLuWorkspace};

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
    let mut dc = SparseLuWorkspace::analyze(&pattern).unwrap();
    dc.factor(g.as_view()).unwrap();
    let mut ac = dc.fork();
    let mut scratch = gemmstone_sparse::MemBuffer::new(gemmstone_sparse::StackReq::EMPTY);
    for w in [0., 1., 1e4, 1e9] {
        y.zip_linear(&g, 1., &c, Complex::from_cartesian(0., w))
            .unwrap();
        let mut x = [Complex::from_cartesian(1., 0.); 2];
        ac.factor(y.as_view())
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
        Err(SparseError::Structure(StructureError::ForeignStampSlot))
    );
    assert_eq!(
        out.zip_linear(&p.filled(2.), 1., &q.filled(1.), 1.),
        Err(SparseError::Structure(StructureError::PatternMismatch))
    );
    assert_eq!(out.values(), &[5.]);
    assert!(p.bind(vec![0.; 2]).is_err());
}
