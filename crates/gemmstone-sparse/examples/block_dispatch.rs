//! Compare automatic sparse LU with the scalar-only scratch budget.
//! Run with cargo run --release -p gemmstone-sparse --example block_dispatch.
use gemmstone_core::{Executor, LANE_ALIGN, MemBuffer, MemStack, StackReq};
use gemmstone_sparse::{Coo, LuOptions, RefactorStatus, SparseLu, SymbolicLu};
use std::time::Instant;

fn main() {
    println!("problem           n    fill      factor (µs)    refactor (µs)");
    println!("                               auto   scalar    auto   scalar");
    for (name, side, dim) in [
        ("ladder", 1024usize, 1u32),
        ("mesh", 32, 2),
        ("mesh", 64, 2),
        ("volume", 10, 3),
        ("volume", 14, 3),
        ("dense", 256, 0),
        ("dense", 512, 0),
    ] {
        let n = side.pow(dim.max(1));
        let mut coo = Coo::<f64, u32>::new(n, n);
        for i in 0..n {
            if dim == 0 {
                for j in 0..n {
                    coo.push(i, j, if i == j { n as f64 + 1. } else { -1. });
                }
            } else {
                coo.push(i, i, 2. * dim as f64 + 1.);
                for j in 0..dim {
                    let stride = side.pow(j);
                    if (i / stride) % side != 0 {
                        coo.push(i, i - stride, -1.);
                        coo.push(i - stride, i, -1.);
                    }
                }
            }
        }
        let mat = coo.compile_csc().unwrap().0;
        let opts = LuOptions::default();
        let exec = Executor::Seq;
        let sym = SymbolicLu::new(mat.pattern()).unwrap();
        let scalar = StackReq::new_aligned::<f64>(n, LANE_ALIGN).and(StackReq::new::<usize>(6 * n));
        let run = |req| {
            let mut buf = MemBuffer::new(req);
            let mut lu = SparseLu::factor(
                mat.as_view(),
                &sym,
                opts.numeric,
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
            let fill = (lu.l_nnz() + lu.u_nnz()) / n;
            let mut factors = [0.; 5];
            let mut updates = [0.; 5];
            for (f, u) in factors.iter_mut().zip(&mut updates) {
                let t = Instant::now();
                lu = SparseLu::factor(
                    mat.as_view(),
                    &sym,
                    opts.numeric,
                    exec,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                *f = t.elapsed().as_secs_f64() * 1e6;
                let t = Instant::now();
                for _ in 0..5 {
                    lu = lu
                        .refactor(mat.as_view(), exec, MemStack::new(&mut buf))
                        .unwrap();
                    assert_eq!(lu.status(), Some(RefactorStatus::Reused));
                }
                *u = t.elapsed().as_secs_f64() * 2e5;
            }
            factors.sort_by(f64::total_cmp);
            updates.sort_by(f64::total_cmp);
            (factors[2], updates[2], fill)
        };
        let (f, r, fill) = run(sym.factor_scratch_req::<f64>(exec));
        let (sf, sr, _) = run(scalar);
        println!("{name:15} {n:4} {fill:6}  {f:8.1} {sf:8.1} {r:8.1} {sr:8.1}");
    }
}
