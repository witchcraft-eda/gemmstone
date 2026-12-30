//! Strict counting-allocator (`alloc_count == 0`) tests for warm `GM26` preconditioner apply
//! paths in `gemmstone-sparse`:
//! - `BlockSaAmgPreconditioner` (V-cycle & W-cycle, Chebyshev & `ℓ₁`-Jacobi)
//! - `FieldSplitPreconditioner` (`Additive`, `Multiplicative`, `Full` LDU `DiagSchur`, `AmgSchur`,
//!   `Lsc`, `Pcd`)
//! - `BddcPreconditioner` (`Additive` & `Hybrid`)
//! - `GeneoRasPreconditioner` (`#[cfg(feature = "dense")]`, `HybridSymmetric`, `AdditiveSymmetric`,
//!   `RestrictedAdditive`)

use gemmstone_core::{Executor, MemBuffer, MemStack, Preconditioner, VectorView, VectorViewMut};
use gemmstone_sparse::{
    AmgOptions, BcsrMat, BddcMode, BddcOptions, BddcPreconditioner, BlockSaAmgCycle,
    BlockSaAmgOptions, BlockSaAmgPreconditioner, BlockSaSmoother, CholeskyOptions, CompressedMat,
    Coo, FieldSolverKind, FieldSplitMode, FieldSplitOptions, FieldSplitPreconditioner,
    FieldSplitSpec, LuOptions, PcdOperators, SchurApprox, SchurFactorType,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

#[cfg(feature = "dense")]
use gemmstone_sparse::{GeneoMode, GeneoRasOptions, GeneoRasPreconditioner};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }

        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }

        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if TRACK.load(SeqCst) {
            ALLOCATIONS.fetch_add(1, SeqCst);
        }

        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let out = f();
    TRACK.store(false, SeqCst);
    let count = ALLOCATIONS.load(SeqCst);

    assert_eq!(
        count, 0,
        "{label}: expected 0 heap allocations, got {count}"
    );

    out
}

fn build_2d_spd(side: usize, bs: usize) -> CompressedMat<f64, usize> {
    let nodes = side * side;
    let n = nodes * bs;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for j in 0..side {
        for i in 0..side {
            let u = j * side + i;

            for r in 0..bs {
                for c in 0..bs {
                    let v = if r == c { 6.0 } else { 0.15 };
                    coo.push(u * bs + r, u * bs + c, v);
                }
            }

            for opt in [
                (i > 0).then(|| u - 1),
                (i + 1 < side).then(|| u + 1),
                (j > 0).then(|| u - side),
                (j + 1 < side).then(|| u + side),
            ]
            .into_iter()
            .flatten()
            {
                for r in 0..bs {
                    coo.push(u * bs + r, opt * bs + r, -1.0);
                }
            }
        }
    }

    coo.compile_csr().unwrap().0
}

#[test]
fn warm_gm26_preconditioners_perform_zero_heap_allocations() {
    let exec = Executor::Seq;

    // 1. BlockSaAmgPreconditioner (V-cycle Chebyshev + W-cycle L1-Jacobi).
    let mat_b = build_2d_spd(8, 3);
    let bcsr = BcsrMat::<f64, usize, usize>::from_compressed(mat_b.as_view(), 3, 3).unwrap();
    let nb = bcsr.nrows();
    let r_b: Vec<f64> = (0..nb).map(|i| (i as f64 + 1.0).sin()).collect();
    let mut z_b = vec![0.0_f64; nb];

    for (label, opts) in [
        (
            "BlockSaAmg V-cycle Chebyshev",
            BlockSaAmgOptions::default().with_max_coarse_size(36),
        ),
        (
            "BlockSaAmg W-cycle L1-Jacobi",
            BlockSaAmgOptions::default()
                .with_cycle(BlockSaAmgCycle::WCycle)
                .with_smoother(BlockSaSmoother::L1Jacobi {
                    sweeps: 2,
                    damping: 1.0,
                })
                .with_max_coarse_size(36),
        ),
    ] {
        let pre = BlockSaAmgPreconditioner::build(&bcsr, opts, exec).unwrap();
        let mut buf = MemBuffer::new(pre.apply_scratch_req(exec));

        assert_zero_allocs(label, || {
            pre.apply(
                VectorView::from_slice(&r_b),
                VectorViewMut::from_slice(&mut z_b),
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
        });
    }

    // 2. FieldSplitPreconditioner (Additive, Multiplicative, Full-LDU DiagSchur, AmgSchur, Lsc, Pcd).
    let mat_fs = build_2d_spd(8, 1);
    let nf = mat_fs.nrows();
    let spec = FieldSplitSpec::from_block_sizes(&[40, nf - 40]).unwrap();
    let r_f: Vec<f64> = (0..nf).map(|i| (i as f64 + 0.5).cos()).collect();
    let mut z_f = vec![0.0_f64; nf];

    let mp = build_2d_spd(4, 1);
    let mut coo_p = Coo::<f64, usize>::new(nf - 40, nf - 40);

    for i in 0..(nf - 40) {
        coo_p.push(i, i, 4.0);

        if i + 1 < nf - 40 {
            coo_p.push(i, i + 1, -1.0);
            coo_p.push(i + 1, i, -1.0);
        }
    }

    let p_op = coo_p.compile_csr().unwrap().0;
    let _ = mp;

    for (label, mode, use_pcd) in [
        ("FieldSplit Additive", FieldSplitMode::Additive, false),
        (
            "FieldSplit Multiplicative",
            FieldSplitMode::Multiplicative,
            false,
        ),
        (
            "FieldSplit Full DiagSchur",
            FieldSplitMode::Schur {
                factor_type: SchurFactorType::Full,
                approx: SchurApprox::DiagSchur,
            },
            false,
        ),
        (
            "FieldSplit Full AmgSchur",
            FieldSplitMode::Schur {
                factor_type: SchurFactorType::Full,
                approx: SchurApprox::AmgSchur,
            },
            false,
        ),
        (
            "FieldSplit Full LSC",
            FieldSplitMode::Schur {
                factor_type: SchurFactorType::Full,
                approx: SchurApprox::Lsc,
            },
            false,
        ),
        (
            "FieldSplit Full PCD",
            FieldSplitMode::Schur {
                factor_type: SchurFactorType::Full,
                approx: SchurApprox::Pcd,
            },
            true,
        ),
    ] {
        let mut opts = FieldSplitOptions::<f64>::default()
            .with_mode(mode)
            .with_field_solvers(vec![
                FieldSolverKind::SparseCholesky(CholeskyOptions::default()),
                FieldSolverKind::SparseLu(LuOptions::default()),
            ])
            .with_schur_solver(FieldSolverKind::Amg(AmgOptions::default()));

        if use_pcd {
            opts = opts.with_pcd(PcdOperators::new(p_op.clone(), p_op.clone(), p_op.clone()));
        }

        let pre =
            FieldSplitPreconditioner::build(mat_fs.as_view(), spec.clone(), opts, exec).unwrap();
        let mut buf = MemBuffer::new(pre.apply_scratch_req(exec));

        assert_zero_allocs(label, || {
            pre.apply(
                VectorView::from_slice(&r_f),
                VectorViewMut::from_slice(&mut z_f),
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
        });
    }

    // 3. BddcPreconditioner (Additive & Hybrid).
    for (label, mode) in [
        ("BDDC Additive", BddcMode::Additive),
        ("BDDC Hybrid", BddcMode::Hybrid),
    ] {
        let pre = BddcPreconditioner::from_matrix(
            mat_fs.as_view(),
            BddcOptions::default()
                .with_num_subdomains(4)
                .with_mode(mode),
            exec,
        )
        .unwrap();
        let mut buf = MemBuffer::new(pre.apply_scratch_req(exec));

        assert_zero_allocs(label, || {
            pre.apply(
                VectorView::from_slice(&r_f),
                VectorViewMut::from_slice(&mut z_f),
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
        });
    }

    // 4. GeneoRasPreconditioner (when dense feature enabled).
    #[cfg(feature = "dense")]
    {
        for (label, mode) in [
            ("GenEO HybridSymmetric", GeneoMode::HybridSymmetric),
            ("GenEO AdditiveSymmetric", GeneoMode::AdditiveSymmetric),
            ("GenEO RestrictedAdditive", GeneoMode::RestrictedAdditive),
        ] {
            let pre = GeneoRasPreconditioner::setup(
                mat_fs.as_view(),
                GeneoRasOptions::default()
                    .with_num_subdomains(4)
                    .with_overlap(1)
                    .with_mode(mode),
                exec,
            )
            .unwrap();
            let mut buf = MemBuffer::new(pre.apply_scratch_req(exec));

            assert_zero_allocs(label, || {
                pre.apply(
                    VectorView::from_slice(&r_f),
                    VectorViewMut::from_slice(&mut z_f),
                    exec,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            });
        }
    }
}
