//! One integration test process owns the process-wide governor.
use gemmstone_core::{
    Complex, Executor, MatrixUnitGovernor, MatrixUnitLease, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, register_default_matrix_governor,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[derive(Debug)]
struct Governor {
    requests: AtomicUsize,
    returns: AtomicUsize,
}
static GOVERNOR: Governor = Governor {
    requests: AtomicUsize::new(0),
    returns: AtomicUsize::new(0),
};

impl MatrixUnitGovernor for Governor {
    fn try_acquire(&self) -> Option<MatrixUnitLease<'_>> {
        Some(MatrixUnitLease::new(self, false))
    }

    fn acquire_or_spill(&self, work: usize) -> Option<MatrixUnitLease<'_>> {
        assert_eq!(work, 16 * 16 * 16);
        // Let the first partition through and spill the second.
        if self.requests.fetch_add(1, Relaxed) == 0 {
            self.try_acquire()
        } else {
            None
        }
    }

    fn release(&self, _reentrant: bool) {
        self.returns.fetch_add(1, Relaxed);
    }
}

#[test]
fn complex_tiles_share_a_lease_and_spill_preserves_results() {
    register_default_matrix_governor(&GOVERNOR);
    let values = [Complex::new(1.0_f64, 1.0); 256];
    let a = MatrixView::from_row_major(&values, 16, 16).unwrap();
    let mut buffer = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(16, 16, 16, Executor::Seq));
    for _ in 0..2 {
        let mut y = [Complex::new(0., 0.); 256];
        gemm(
            a,
            a,
            MatrixViewMut::from_row_major(&mut y, 16, 16).unwrap(),
            Accum::Replace,
            Complex::new(1., 0.),
            Executor::Seq,
            MemStack::new(&mut buffer),
        )
        .unwrap();
        assert_eq!(y, [Complex::new(0., 32.); 256]);
    }
    assert_eq!(GOVERNOR.requests.load(Relaxed), 2);
    assert_eq!(GOVERNOR.returns.load(Relaxed), 1);
}
