use super::*;
use cauldrun_metal::{checked_f64_to_ds, ds_to_f64, f64_to_ds};

#[test]
fn double_single_split_handles_range_and_special_values() {
    let pi = std::f64::consts::PI;
    let approx = ds_to_f64(checked_f64_to_ds(pi).unwrap());
    assert!((approx - pi).abs() < 1e-14);
    for sign in [1.0, -1.0] {
        for value in [sign * f64::INFINITY, sign * 1e40] {
            assert!(checked_f64_to_ds(value).is_none());
            assert_eq!(ds_to_f64(f64_to_ds(value)), sign * f64::INFINITY);
        }
        assert!(checked_f64_to_ds(sign * 1e-60).is_none());
        assert_eq!(
            ds_to_f64(f64_to_ds(sign * 1e-60)).to_bits(),
            (sign * 0.0).to_bits()
        );
        assert_eq!(
            ds_to_f64(checked_f64_to_ds(sign * 0.0).unwrap()).to_bits(),
            (sign * 0.0).to_bits()
        );
    }
    assert!(checked_f64_to_ds(f64::NAN).is_none());
    assert!(ds_to_f64(f64_to_ds(f64::NAN)).is_nan());
}

#[test]
fn validate_metal_sparse_indices_before_dispatch() {
    assert!(validate_csr_u32(2, &[0, 1, 2], &[0, 1], 2).is_ok());
    assert!(validate_csr_u32(2, &[0, 1, 2], &[0, 2], 2).is_err());
    assert!(validate_csr_u32(2, &[0, 3, 2], &[0, 1], 2).is_err());
    assert!(validate_csr_u32(2, &[0, 1, 2], &[0, 1], 1).is_err());
}

#[test]
fn shared_arena_zero_alloc_across_100_dispatches() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };
    let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
    let arena = SharedMetalArena::new(ctx);
    let n = 4096usize;

    for iter in 0..105 {
        let mut x = arena.lease::<f32>(n).expect("lease x");
        let mut y = arena.lease::<f32>(n).expect("lease y");
        if iter == 0 {
            for (i, s) in x.as_mut_slice::<f32>(n).iter_mut().enumerate() {
                *s = (i as f32) * 0.01 + 1.0;
            }
        }
        for s in y.as_mut_slice::<f32>(n).iter_mut() {
            *s = 2.0;
        }
        kernels
            .run_vec_axpby_f32(ctx, &x, &mut y, n, 3.0, 0.5)
            .expect("vec_axpby_f32");
        let got = y.as_slice::<f32>(n)[100];
        let exp = 3.0 * (100.0 * 0.01 + 1.0) + 0.5 * 2.0;
        if iter == 0 {
            assert!((got - exp).abs() < 1e-5);
        }
    }
    let st = arena.stats();
    assert_eq!(
        st.total_allocations, 2,
        "expected exactly 2 pooled MTLBuffers across 105 dispatches, got {st:?}"
    );
    assert!(
        st.total_reuses >= 200,
        "expected >= 200 zero-alloc buffer reuses, got {st:?}"
    );
}

#[test]
fn ds_float2_math_matches_rust_f64_within_1e13() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };
    let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
    let arena = SharedMetalArena::new(ctx);
    let n = 256usize;
    let mut a_buf = arena.lease::<[f32; 2]>(n).expect("a_buf");
    let mut b_buf = arena.lease::<[f32; 2]>(n).expect("b_buf");
    let out_buf = arena.lease::<[f32; 2]>(n).expect("out_buf");

    let mut a_f64 = Vec::with_capacity(n);
    let mut b_f64 = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let va = 0.05 + 40.0 * t; // positive domain for sqrt & log; also tests exp
        let vb = 1.2345678901234e-2 + 7.5 * (1.0 - t);
        a_f64.push(va);
        b_f64.push(vb);
        a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
        b_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(vb);
    }

    let count_u32 = n as u32;
    for (op, name) in [
        (0u32, "ds_add"),
        (1u32, "ds_sub"),
        (2u32, "ds_mul"),
        (3u32, "ds_div"),
        (4u32, "ds_sqrt"),
        (5u32, "ds_exp"),
        (6u32, "ds_log"),
    ] {
        if op == 5 {
            // Test ds_exp over full SPICE range [-40, +40] (staying inside float32 normal range)
            for (i, input) in a_f64.iter_mut().enumerate() {
                let t = (i as f64) / ((n - 1) as f64);
                let va = if i == n - 1 { 88.5 } else { -40.0 + 80.0 * t };
                *input = va;
                a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
            }
        } else if op == 6 {
            for (i, input) in a_f64.iter_mut().enumerate() {
                let t = (i as f64) / ((n - 1) as f64);
                let va = match i {
                    0 => 2.0_f64.powi(127),
                    1 => f64::from(f32::MAX),
                    2 => f64::from(f32::MIN_POSITIVE),
                    3 => 1.0 + 2.0_f64.powi(-30),
                    4 => 1.0 - 2.0_f64.powi(-30),
                    _ => 10.0_f64.powf(-10.0 + 20.0 * t),
                };
                *input = va;
                a_buf.as_mut_slice::<[f32; 2]>(n)[i] = f64_to_ds(va);
            }
        }
        // SAFETY: The two inputs and private output each hold n float2 elements.
        unsafe {
            ctx.dispatch_1d(
                &kernels.ds_float2_eval_test,
                &[
                    MetalBufferBinding::new(0, &a_buf),
                    MetalBufferBinding::new(1, &b_buf),
                    MetalBufferBinding::new(2, &out_buf),
                ],
                &[
                    MetalBytesBinding::from_pod(3, &count_u32),
                    MetalBytesBinding::from_pod(4, &op),
                ],
                n,
                0,
            )
        }
        .expect("dispatch ds_float2_eval_test");

        let out_s = out_buf.as_slice::<[f32; 2]>(n);
        let a_s = a_buf.as_slice::<[f32; 2]>(n);
        let b_s = b_buf.as_slice::<[f32; 2]>(n);
        let mut max_rel = 0.0_f64;
        for i in 0..n {
            let got = ds_to_f64(out_s[i]);
            // Reference evaluated in exact FP64 on the exact 48-bit DS input pair
            // (avoids conflating 48-bit input quantization under near-equal `a - b` cancellation).
            let xa = ds_to_f64(a_s[i]);
            let xb = ds_to_f64(b_s[i]);
            let want = match op {
                0 => xa + xb,
                1 => xa - xb,
                2 => xa * xb,
                3 => xa / xb,
                4 => xa.sqrt(),
                5 => xa.exp(),
                _ => xa.ln(),
            };
            let rel = (got - want).abs() / want.abs().max(1e-30);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-13,
                "{name}[{i}] (a={xa:.15e}): got={got:.15e} want={want:.15e} rel={rel:.3e}",
            );
        }
        eprintln!("{name}: max_rel vs FP64 = {max_rel:.3e}");
        assert!(max_rel < 1e-13);
    }
}

#[test]
fn csr_spmv_and_dot_reduce_match_cpu_f64() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };
    let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
    let arena = SharedMetalArena::new(ctx);
    let n = 2048usize;
    // 1D tridiagonal Laplacian CSR
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(3 * n);
    let mut vals = Vec::with_capacity(3 * n);
    row_ptr.push(0u32);
    for r in 0..n {
        if r > 0 {
            col_idx.push((r - 1) as u32);
            vals.push(-1.0_f32);
        }
        col_idx.push(r as u32);
        vals.push(2.5_f32);
        if r + 1 < n {
            col_idx.push((r + 1) as u32);
            vals.push(-1.0_f32);
        }
        row_ptr.push(col_idx.len() as u32);
    }
    let mut rp_b = arena.lease::<u32>(row_ptr.len()).unwrap();
    let mut ci_b = arena.lease::<u32>(col_idx.len()).unwrap();
    let mut va_b = arena.lease::<f32>(vals.len()).unwrap();
    let mut x_b = arena.lease::<f32>(n).unwrap();
    let mut y_b = arena.lease::<f32>(n).unwrap();
    rp_b.as_mut_slice::<u32>(row_ptr.len())
        .copy_from_slice(&row_ptr);
    ci_b.as_mut_slice::<u32>(col_idx.len())
        .copy_from_slice(&col_idx);
    va_b.as_mut_slice::<f32>(vals.len()).copy_from_slice(&vals);
    for (i, s) in x_b.as_mut_slice::<f32>(n).iter_mut().enumerate() {
        *s = ((i as f32) * 0.017).sin();
    }
    kernels
        .run_csr_spmv_f32(ctx, &rp_b, &ci_b, &va_b, &x_b, &mut y_b, n, 1.0, 0.0)
        .unwrap();
    let xs = x_b.as_slice::<f32>(n);
    let ys = y_b.as_slice::<f32>(n);
    let mut cpu_dot = 0.0_f64;
    for r in 0..n {
        let mut acc = 0.0_f64;
        for k in row_ptr[r] as usize..row_ptr[r + 1] as usize {
            acc += f64::from(vals[k]) * f64::from(xs[col_idx[k] as usize]);
        }
        assert!((f64::from(ys[r]) - acc).abs() < 1e-5);
        cpu_dot += f64::from(xs[r]) * f64::from(ys[r]);
    }
    let gpu_dot = kernels.run_dot_f32(&arena, &x_b, &y_b, n).unwrap();
    assert!(
        (gpu_dot - cpu_dot).abs() / cpu_dot.abs().max(1.0) < 1e-5,
        "dot mismatch: gpu={gpu_dot} cpu={cpu_dot}"
    );
}

#[test]
fn dot_reduce_threadgroup_size_rounds_down_to_power_of_two() {
    assert_eq!(dot_reduce_threadgroup_size(0), 0);
    assert_eq!(dot_reduce_threadgroup_size(1), 1);
    assert_eq!(dot_reduce_threadgroup_size(3), 2);
    assert_eq!(dot_reduce_threadgroup_size(24), 16);
    assert_eq!(dot_reduce_threadgroup_size(32), 32);
    assert_eq!(dot_reduce_threadgroup_size(96), 64);
    assert_eq!(dot_reduce_threadgroup_size(192), 128);
    assert_eq!(dot_reduce_threadgroup_size(255), 128);
    assert_eq!(dot_reduce_threadgroup_size(256), 256);
    assert_eq!(dot_reduce_threadgroup_size(384), 256);
    assert_eq!(dot_reduce_threadgroup_size(1024), 256);
}

#[test]
fn dot_reduce_f32_non_power_of_two_threadgroups_never_drop_elements() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };
    let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
    let arena = SharedMetalArena::new(ctx);
    let n = 577usize;
    let mut a = arena.lease::<f32>(n).expect("lease a");
    let mut b = arena.lease::<f32>(n).expect("lease b");
    let mut expected = 0.0_f64;
    for i in 0..n {
        let va = 1.0_f32 + ((i % 7) as f32) * 0.25;
        let vb = 0.5_f32 + ((i % 5) as f32) * 0.125;
        a.as_mut_slice::<f32>(n)[i] = va;
        b.as_mut_slice::<f32>(n)[i] = vb;
        expected += f64::from(va) * f64::from(vb);
    }

    let max_tg = kernels.dot_reduce_f32.max_threads_per_threadgroup();
    for tg in [1usize, 3, 5, 24, 48, 96, 192] {
        if tg > max_tg {
            continue;
        }
        let num_groups = n.div_ceil(tg);
        let partials = arena.lease::<f32>(num_groups).expect("lease partials");
        let n_u32 = n as u32;
        let smem_bytes = (tg * std::mem::size_of::<f32>()).next_multiple_of(16);
        // SAFETY: Buffers hold `n` inputs and `num_groups` private partial slots.
        unsafe {
            ctx.execute_batch(&[MetalDispatchSpec {
                pipeline: &kernels.dot_reduce_f32,
                buffers: &[
                    MetalBufferBinding::new(0, &a),
                    MetalBufferBinding::new(1, &b),
                    MetalBufferBinding::new(2, &partials),
                ],
                bytes: &[MetalBytesBinding::from_pod(3, &n_u32)],
                threadgroup_mem: &[(0, smem_bytes)],
                dispatch_by_threadgroups: true,
                grid: MtlSize::new_1d(num_groups),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: false,
            }])
        }
        .expect("dispatch dot_reduce_f32 with non-pow2 tg");
        let got: f64 = partials
            .as_slice::<f32>(num_groups)
            .iter()
            .map(|&v| f64::from(v))
            .sum();
        assert!(
            (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
            "dot_reduce_f32 dropped elements at tg={tg}: got={got}, expected={expected}"
        );
    }
}

#[test]
fn ds_mul_handles_infinity_and_overflow_without_nan() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };
    let kernels = MetalCoreKernels::global().expect("compile core MSL kernels");
    let arena = SharedMetalArena::new(ctx);
    let cases: [([f32; 2], [f32; 2]); 8] = [
        ([f32::INFINITY, 0.0], [2.5, 1e-8]),
        ([f32::NEG_INFINITY, 0.0], [2.5, 0.0]),
        ([f32::INFINITY, 0.0], [-2.5, -1e-8]),
        ([2.5, 1e-8], [f32::INFINITY, 0.0]),
        ([f32::INFINITY, 0.0], [f32::INFINITY, 0.0]),
        ([1e25_f32, 0.0], [1e25_f32, 0.0]),
        ([f32::INFINITY, 0.0], [0.0, 0.0]),
        ([f32::NAN, 0.0], [2.5, 0.0]),
    ];
    let n = cases.len();
    let mut a_buf = arena.lease::<[f32; 2]>(n).expect("a_buf");
    let mut b_buf = arena.lease::<[f32; 2]>(n).expect("b_buf");
    let out_buf = arena.lease::<[f32; 2]>(n).expect("out_buf");
    for (i, &(a, b)) in cases.iter().enumerate() {
        a_buf.as_mut_slice::<[f32; 2]>(n)[i] = a;
        b_buf.as_mut_slice::<[f32; 2]>(n)[i] = b;
    }
    let count_u32 = n as u32;
    let op = 2u32; // ds_mul
    // SAFETY: Buffers hold `n` `float2` elements and `out_buf` is privately leased.
    unsafe {
        ctx.dispatch_1d(
            &kernels.ds_float2_eval_test,
            &[
                MetalBufferBinding::new(0, &a_buf),
                MetalBufferBinding::new(1, &b_buf),
                MetalBufferBinding::new(2, &out_buf),
            ],
            &[
                MetalBytesBinding::from_pod(3, &count_u32),
                MetalBytesBinding::from_pod(4, &op),
            ],
            n,
            0,
        )
    }
    .expect("dispatch ds_mul special cases");

    let out = out_buf.as_slice::<[f32; 2]>(n);
    // (+inf) * (+2.5) = +inf
    assert_eq!(out[0], [f32::INFINITY, 0.0]);
    assert_eq!(ds_to_f64(out[0]), f64::INFINITY);
    // (-inf) * (+2.5) = -inf
    assert_eq!(out[1], [f32::NEG_INFINITY, 0.0]);
    assert_eq!(ds_to_f64(out[1]), f64::NEG_INFINITY);
    // (+inf) * (-2.5) = -inf
    assert_eq!(out[2], [f32::NEG_INFINITY, 0.0]);
    // (+2.5) * (+inf) = +inf
    assert_eq!(out[3], [f32::INFINITY, 0.0]);
    // (+inf) * (+inf) = +inf
    assert_eq!(out[4], [f32::INFINITY, 0.0]);
    // (1e25) * (1e25) overflows f32 to +inf without producing NaN
    assert_eq!(out[5], [f32::INFINITY, 0.0]);
    // (+inf) * 0 = NaN
    assert!(out[6][0].is_nan() && out[6][1] == 0.0);
    // NaN * finite = NaN
    assert!(out[7][0].is_nan() && out[7][1] == 0.0);
}
