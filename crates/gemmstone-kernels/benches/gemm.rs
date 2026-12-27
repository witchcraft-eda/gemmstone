//! RUSTFLAGS='-C target-cpu=native' cargo bench -p gemmstone-kernels --bench gemm
//!
//! Set `GEMM_SIZES` to comma-separated square sizes or `MxKxN` triples.
//! `GEMM_LAYOUTS` defaults to `row,column,padded,both`. Set `GEMM_ALPHAS=1,0.75`
//! to compare unit and scaled products. The benchmark checks the result and
//! padding before timing each case.
use gemmstone_core::{
    Complex, ConjTrans, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};
use gemmstone_kernels::{
    Accum, Conj, f32_to_bf16_bits, f32_to_f16_bits, gemm, gemm_bf16_to_f32, gemm_f16_to_f32,
    gemm_scratch_req,
    panel::{axpy_contiguous, gemv, ger, scal},
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

fn strides(rows: usize, cols: usize, layout: &str) -> (isize, isize) {
    match layout {
        "row" => (cols.max(1) as isize, 1),
        "column" => (1, (rows + 11) as isize),
        "padded" => ((cols + 17) as isize, 1),
        "both" => ((2 * (3 * cols + 7)) as isize, 3),
        _ => panic!("unknown layout {layout}"),
    }
}

struct Fixture<T> {
    values: Vec<T>,
    strides: (isize, isize),
}

fn fixture<T: Copy>(
    rows: usize,
    cols: usize,
    layout: &str,
    padding: T,
    mut cell: impl FnMut(usize, usize) -> T,
) -> Fixture<T> {
    let (rs, cs) = strides(rows, cols, layout);
    let len = if rows == 0 || cols == 0 {
        0
    } else {
        (rows - 1) * (rs as usize) + (cols - 1) * (cs as usize) + 1
    };
    let mut values = vec![padding; len];
    for r in 0..rows {
        for c in 0..cols {
            values[r * (rs as usize) + c * (cs as usize)] = cell(r, c);
        }
    }
    Fixture {
        values,
        strides: (rs, cs),
    }
}

fn measure(mut f: impl FnMut()) -> (f64, f64, f64) {
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(25) {
        f();
    }
    let mut repeats = 1;
    loop {
        let t = Instant::now();
        for _ in 0..repeats {
            f();
        }
        if t.elapsed() >= Duration::from_millis(2) {
            break;
        }
        repeats *= 2;
    }
    let mut times = [0.0; 9];
    for ns in &mut times {
        let t = Instant::now();
        for _ in 0..repeats {
            f();
        }
        *ns = t.elapsed().as_secs_f64() * 1e9 / repeats as f64;
    }
    times.sort_by(f64::total_cmp);
    (times[4], times[0], times[8])
}

macro_rules! precision {
    ($run:ident, $scalar:ty) => {
        fn $run((m, k, n): (usize, usize, usize), layout: &str, alpha: $scalar) {
            let a = fixture(m, k, layout, <$scalar>::NAN, |r, p| {
                ((r * 7 + p * 13) % 47) as $scalar / 17.0 - 1.0
            });
            let b = fixture(k, n, layout, <$scalar>::NAN, |p, j| {
                ((p * 3 + j * 11) % 43) as $scalar / 19.0 - 1.0
            });
            let mut c = fixture(m, n, layout, -12345.0, |_, _| <$scalar>::NAN);
            let mut buf = MemBuffer::new(gemm_scratch_req::<$scalar>(m, k, n, Executor::Seq));

            let av = MatrixView::from_strided(&a.values, m, k, a.strides.0, a.strides.1).unwrap();
            let bv = MatrixView::from_strided(&b.values, k, n, b.strides.0, b.strides.1).unwrap();
            gemm(
                av,
                bv,
                MatrixViewMut::from_strided(&mut c.values, m, n, c.strides.0, c.strides.1).unwrap(),
                Accum::Replace,
                alpha,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();

            let mut used = vec![false; c.values.len()];
            for r in 0..m {
                for j in 0..n {
                    let mut expected = 0.0;
                    let mut magnitude = 0.0;
                    for p in 0..k {
                        let product = a.values
                            [r * (a.strides.0 as usize) + p * (a.strides.1 as usize)]
                            as f64
                            * b.values[p * (b.strides.0 as usize) + j * (b.strides.1 as usize)]
                                as f64;
                        let scaled = alpha as f64 * product;
                        expected += scaled;
                        magnitude += scaled.abs();
                    }
                    let index = r * (c.strides.0 as usize) + j * (c.strides.1 as usize);
                    used[index] = true;
                    let bound =
                        8.0 * <$scalar>::EPSILON as f64 * k.max(1) as f64 * magnitude + 1e-28;
                    assert!(
                        (c.values[index] as f64 - expected).abs() <= bound,
                        "{} {layout} {m}x{k}x{n} alpha={alpha} ({r},{j})",
                        stringify!($scalar)
                    );
                }
            }
            for (index, &v) in c.values.iter().enumerate() {
                if !used[index] {
                    assert_eq!(v, -12345.0);
                }
            }
            let (median, min, max) = measure(|| {
                let cv = MatrixViewMut::from_strided(
                    black_box(&mut c.values),
                    m,
                    n,
                    c.strides.0,
                    c.strides.1,
                )
                .unwrap();
                gemm(
                    black_box(av),
                    black_box(bv),
                    cv,
                    Accum::Replace,
                    black_box(alpha),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                black_box(&c.values);
            });
            let kernel = if alpha == 1.0 {
                "engine".to_string()
            } else {
                format!("engine(alpha={alpha})")
            };
            println!(
                "{},{layout},{m},{n},{k},{kernel},{median:.3},{min:.3},{max:.3},{:.3}",
                stringify!($scalar),
                2.0 * m as f64 * n as f64 * k as f64 / median
            );
        }
    };
}

precision!(run32, f32);
precision!(run64, f64);

fn run_lowprec((m, k, n): (usize, usize, usize), layout: &str, is_bf16: bool, exec: Executor<'_>) {
    let encode = if is_bf16 {
        f32_to_bf16_bits
    } else {
        f32_to_f16_bits
    };
    let a = fixture(m, k, layout, 0u16, |r, p| {
        encode(((r * 7 + p * 13) % 47) as f32 / 32.0 - 0.5)
    });
    let b = fixture(k, n, layout, 0u16, |p, j| {
        encode(((p * 3 + j * 11) % 43) as f32 / 32.0 - 0.5)
    });
    let mut c = fixture(m, n, layout, -12345.0_f32, |_, _| 0.0_f32);

    let av = MatrixView::from_strided(&a.values, m, k, a.strides.0, a.strides.1).unwrap();
    let bv = MatrixView::from_strided(&b.values, k, n, b.strides.0, b.strides.1).unwrap();

    let (median, min, max) = measure(|| {
        let cv =
            MatrixViewMut::from_strided(black_box(&mut c.values), m, n, c.strides.0, c.strides.1)
                .unwrap();

        if is_bf16 {
            gemm_bf16_to_f32(black_box(av), black_box(bv), cv, Accum::Replace, 1.0, exec).unwrap();
        } else {
            gemm_f16_to_f32(black_box(av), black_box(bv), cv, Accum::Replace, 1.0, exec).unwrap();
        }

        black_box(&c.values);
    });

    let label = if is_bf16 { "bf16" } else { "f16" };
    let tag = if exec.lanes() > 1 {
        format!("lowprec_{}t", exec.lanes())
    } else {
        "lowprec_1t".to_string()
    };
    println!(
        "{label},{layout},{m},{n},{k},{tag},{median:.3},{min:.3},{max:.3},{:.3}",
        2.0 * m as f64 * n as f64 * k as f64 / median
    );
}

fn bench_panel() {
    println!("\npanel_op,precision,shape,median_ns,gb_s,gflops");

    for &len in &[4096usize, 65536] {
        let x64 = vec![1.25_f64; len];
        let mut y64 = vec![0.5_f64; len];
        let (med, _, _) = measure(|| {
            axpy_contiguous(1.5_f64, black_box(&x64), black_box(&mut y64)).unwrap();
        });
        println!(
            "axpy,f64,{len},{med:.1},{:.2},{:.2}",
            (3.0 * (len * 8) as f64) / med,
            (2.0 * len as f64) / med
        );

        let (med, _, _) = measure(|| {
            scal(1.0001_f64, VectorViewMut::from_slice(black_box(&mut y64)));
        });
        println!(
            "scal,f64,{len},{med:.1},{:.2},{:.2}",
            (2.0 * (len * 8) as f64) / med,
            (len as f64) / med
        );

        let x32 = vec![1.25_f32; len];
        let mut y32 = vec![0.5_f32; len];
        let (med, _, _) = measure(|| {
            axpy_contiguous(1.5_f32, black_box(&x32), black_box(&mut y32)).unwrap();
        });
        println!(
            "axpy,f32,{len},{med:.1},{:.2},{:.2}",
            (3.0 * (len * 4) as f64) / med,
            (2.0 * len as f64) / med
        );

        let (med, _, _) = measure(|| {
            scal(1.0001_f32, VectorViewMut::from_slice(black_box(&mut y32)));
        });
        println!(
            "scal,f32,{len},{med:.1},{:.2},{:.2}",
            (2.0 * (len * 4) as f64) / med,
            (len as f64) / med
        );
    }

    for &n in &[512usize, 1024] {
        let a64 = vec![0.25_f64; n * n];
        let x64 = vec![1.0_f64; n];
        let mut y64 = vec![0.0_f64; n];

        let av_col = MatrixView::from_col_major(&a64, n, n).unwrap();
        let (med, _, _) = measure(|| {
            gemv(
                black_box(av_col),
                ConjTrans::NoTrans,
                VectorView::from_slice(black_box(&x64)),
                VectorViewMut::from_slice(black_box(&mut y64)),
                Accum::Replace,
                1.0,
            )
            .unwrap();
        });
        println!(
            "gemv_col,f64,{n}x{n},{med:.1},{:.2},{:.2}",
            ((n * n + 2 * n) * 8) as f64 / med,
            (2.0 * (n * n) as f64) / med
        );

        let av_row = MatrixView::from_row_major(&a64, n, n).unwrap();
        let (med, _, _) = measure(|| {
            gemv(
                black_box(av_row),
                ConjTrans::NoTrans,
                VectorView::from_slice(black_box(&x64)),
                VectorViewMut::from_slice(black_box(&mut y64)),
                Accum::Replace,
                1.0,
            )
            .unwrap();
        });
        println!(
            "gemv_row,f64,{n}x{n},{med:.1},{:.2},{:.2}",
            ((n * n + 2 * n) * 8) as f64 / med,
            (2.0 * (n * n) as f64) / med
        );

        let a32 = vec![0.25_f32; n * n];
        let x32 = vec![1.0_f32; n];
        let mut y32 = vec![0.0_f32; n];

        let av32_col = MatrixView::from_col_major(&a32, n, n).unwrap();
        let (med, _, _) = measure(|| {
            gemv(
                black_box(av32_col),
                ConjTrans::NoTrans,
                VectorView::from_slice(black_box(&x32)),
                VectorViewMut::from_slice(black_box(&mut y32)),
                Accum::Replace,
                1.0,
            )
            .unwrap();
        });
        println!(
            "gemv_col,f32,{n}x{n},{med:.1},{:.2},{:.2}",
            ((n * n + 2 * n) * 4) as f64 / med,
            (2.0 * (n * n) as f64) / med
        );

        let av32_row = MatrixView::from_row_major(&a32, n, n).unwrap();
        let (med, _, _) = measure(|| {
            gemv(
                black_box(av32_row),
                ConjTrans::NoTrans,
                VectorView::from_slice(black_box(&x32)),
                VectorViewMut::from_slice(black_box(&mut y32)),
                Accum::Replace,
                1.0,
            )
            .unwrap();
        });
        println!(
            "gemv_row,f32,{n}x{n},{med:.1},{:.2},{:.2}",
            ((n * n + 2 * n) * 4) as f64 / med,
            (2.0 * (n * n) as f64) / med
        );

        let ac64 = vec![Complex::from_cartesian(0.25_f64, -0.125); n * n];
        let xc64 = vec![Complex::from_cartesian(1.0_f64, 0.5); n];
        let mut yc64 = vec![Complex::from_cartesian(0.0_f64, 0.0); n];
        let avc_col = MatrixView::from_col_major(&ac64, n, n).unwrap();
        let (med, _, _) = measure(|| {
            gemv(
                black_box(avc_col),
                ConjTrans::NoTrans,
                VectorView::from_slice(black_box(&xc64)),
                VectorViewMut::from_slice(black_box(&mut yc64)),
                Accum::Replace,
                Complex::from_cartesian(1.0, 0.0),
            )
            .unwrap();
        });
        println!(
            "gemv_col,c64,{n}x{n},{med:.1},{:.2},{:.2}",
            ((n * n + 2 * n) * 16) as f64 / med,
            (8.0 * (n * n) as f64) / med
        );

        let mut g64 = vec![0.0_f64; n * n];
        let (med, _, _) = measure(|| {
            ger(
                1.0_f64,
                VectorView::from_slice(black_box(&x64)),
                VectorView::from_slice(black_box(&x64)),
                Conj::No,
                MatrixViewMut::from_row_major(black_box(&mut g64), n, n).unwrap(),
            )
            .unwrap();
        });
        println!(
            "ger_row,f64,{n}x{n},{med:.1},{:.2},{:.2}",
            (2.0 * (n * n) as f64 * 8.0) / med,
            (2.0 * (n * n) as f64) / med
        );
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
        }
        // SAFETY: set the calling thread's standard interactive QoS class.
        assert_eq!(unsafe { pthread_set_qos_class_self_np(0x21, 0) }, 0);
    }
    let sizes = std::env::var("GEMM_SIZES").unwrap_or_else(|_| "3,32,128,512".into());
    let layouts = std::env::var("GEMM_LAYOUTS").unwrap_or_else(|_| "row,column,padded,both".into());
    let alphas = std::env::var("GEMM_ALPHAS").unwrap_or_else(|_| "1".into());
    let lowprec = std::env::var("GEMM_LOWPREC").is_ok_and(|v| v == "1");
    let bf16_only = std::env::var("GEMM_BF16_ONLY").is_ok_and(|v| v == "1");
    let threads: usize = std::env::var("GEMM_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let pool = (threads > 1).then(|| cauldrun_scheduler::ThreadPool::new(threads));
    let exec = pool.as_ref().map_or(Executor::Seq, |p| p.executor());
    let panel = std::env::var("GEMM_PANEL").is_ok_and(|v| v == "1");
    let skip_fp = std::env::var("GEMM_SKIP_FP").is_ok_and(|v| v == "1");

    if !skip_fp || lowprec || bf16_only {
        println!("precision,layout,m,n,k,kernel,median_ns,min_ns,max_ns,gflops");
    }

    for value in sizes.split(',') {
        let dims: Vec<usize> = value
            .split('x')
            .map(|v| v.parse().expect("square size or MxKxN"))
            .collect();
        let shape = match dims.as_slice() {
            [d] => (*d, *d, *d),
            [m, k, n] => (*m, *k, *n),
            _ => panic!("invalid size {value}"),
        };

        for layout in layouts.split(',') {
            if !skip_fp {
                for value in alphas.split(',') {
                    run32(shape, layout, value.parse().expect("f32 scale"));
                    run64(shape, layout, value.parse().expect("f64 scale"));
                }
            }

            if bf16_only {
                run_lowprec(shape, layout, true, exec);
            } else if lowprec {
                run_lowprec(shape, layout, false, exec);
                run_lowprec(shape, layout, true, exec);
            }
        }
    }

    if panel {
        bench_panel();
    }
}
