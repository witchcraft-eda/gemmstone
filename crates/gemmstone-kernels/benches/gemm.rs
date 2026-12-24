//! RUSTFLAGS='-C target-cpu=native' cargo bench -p gemmstone-kernels --bench gemm
//!
//! Set `GEMM_SIZES` to comma-separated square sizes or `MxKxN` triples.
//! `GEMM_LAYOUTS` defaults to `row,column,padded,both`. Set `GEMM_ALPHAS=1,0.75`
//! to compare unit and scaled products. The benchmark checks the result and
//! padding before timing each case.
use gemmstone_core::{Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};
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
    println!("precision,layout,m,n,k,kernel,median_ns,min_ns,max_ns,gflops");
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
            for value in alphas.split(',') {
                run32(shape, layout, value.parse().expect("f32 scale"));
                run64(shape, layout, value.parse().expect("f64 scale"));
            }
        }
    }
}
