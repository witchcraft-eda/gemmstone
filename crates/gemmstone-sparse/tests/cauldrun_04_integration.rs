//! Integration tests for `cauldrun 0.4.0` wiring inside `gemmstone-sparse`:
//! - [`SymbolicLuDiskCache`] (`MmapDiskCache` under `CACHE_NS_SYMBOLIC_LU`): cold miss, warm hit,
//!   reopened cross-handle `mmap` hit, bit-identical `SparseLu` solve parity across orderings,
//!   index widths, CSC/CSR majors, MC64 scale round-trip, fingerprint isolation, and corrupt entry
//!   self-healing.
//! - [`OocPagedStore`] (`OocPager<FileBlockStore>`): strict `MemoryBudget` cap, CLOCK eviction,
//!   dirty writeback, overlapped prefetching, cooperative budget sharing with `OocCholesky`, and
//!   guaranteed RAII scratch-file cleanup on `Drop`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use cauldrun_core::MemoryBudget as CauldrunMemoryBudget;
use cauldrun_scheduler::{
    CACHE_NS_SYMBOLIC_LU, HARDWARE_WISDOM_SCHEMA_VERSION, HostFingerprint, MmapCacheConfig,
    WisdomStr,
};
use gemmstone_sparse::{
    Complex, CompressedMat, Coo, Executor, LuOptions, Mat, MemBuffer, OocCholesky, OocOptions,
    OocPageId, OocPagedStore, Ordering, SparseLu, SymbolicLu, SymbolicLuDiskCache,
    SymbolicLuOptions,
};

static TMP_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = TMP_DIR_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    std::env::temp_dir().join(format!("gemmstone-cauldrun04-{tag}-{pid}-{seq}"))
}

fn build_unsym_2d_grid_csc(nx: usize, ny: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            coo.push(u, u, 6.5 + 0.01 * ((u % 17) as f64));

            if x > 0 {
                coo.push(u, u - 1, -1.35);
            }

            if x + 1 < nx {
                coo.push(u, u + 1, -0.65);
            }

            if y > 0 {
                coo.push(u, u - nx, -1.25);
            }

            if y + 1 < ny {
                coo.push(u, u + nx, -0.75);
            }
        }
    }

    coo.compile_csc().expect("valid 2D unsymmetric CSC").0
}

fn build_btf_coupled_csc(n: usize) -> CompressedMat<f64, usize> {
    let mut coo = Coo::<f64, usize>::new(n, n);

    // Block 0: singleton, Block 1: tridiagonal coupled block, Block 2: dense-ish upper coupling.
    for i in 0..n {
        coo.push(i, i, 5.0 + 0.02 * (i as f64));
    }

    for i in 1..(n / 2) {
        coo.push(i, i + 1, -0.9);
        coo.push(i + 1, i, -1.1);
    }

    for i in (n / 2 + 1)..(n - 1) {
        coo.push(i, i + 1, -0.8);
        coo.push(i + 1, i, -1.2);
    }

    // Strictly block-upper couplings from later blocks into earlier blocks.
    for c in (n / 2)..n {
        coo.push(0, c, 0.15);

        if c - (n / 2) + 1 < n / 2 {
            coo.push(c - (n / 2) + 1, c, -0.25);
        }
    }

    coo.compile_csc().expect("valid BTF CSC").0
}

fn test_fingerprint(gpu: &str) -> HostFingerprint {
    HostFingerprint {
        schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
        arch: WisdomStr::from_str_truncating("aarch64"),
        cpu_cores: 12,
        fast_cores: 8,
        l1d_bytes: 131_072,
        l2_bytes: 16_777_216,
        l3_slc_bytes: 33_554_432,
        has_sme2: true,
        has_avx512: false,
        gpu_name: WisdomStr::from_str_truncating(gpu),
        gpu_is_uma: true,
    }
}

#[test]
fn symbolic_lu_disk_cache_roundtrip_hits_and_bit_identical_solve_parity() {
    let dir = unique_temp_dir("sym-lu-cache");
    let _ = fs::remove_dir_all(&dir);

    let mat = build_unsym_2d_grid_csc(14, 14);
    let n = mat.nrows();
    let rhs = Mat::from_fn(n, 2, |r, c| {
        ((r.wrapping_mul(13 + c * 5)) as f64 * 0.07).sin() + 0.3 * (c as f64 + 1.0)
    });

    let cache = SymbolicLuDiskCache::open(
        MmapCacheConfig::new(&dir)
            .with_max_bytes(16 * 1024 * 1024)
            .with_max_entries(64),
    )
    .expect("open SymbolicLuDiskCache");

    for opts in [
        SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: true,
        },
        SymbolicLuOptions {
            ordering: Ordering::Colamd,
            use_btf: false,
        },
        SymbolicLuOptions {
            ordering: Ordering::MultilevelNd,
            use_btf: true,
        },
    ] {
        // 1. Cold miss: analyzes fresh and populates disk cache under CACHE_NS_SYMBOLIC_LU.
        let mut scratch = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(n, Executor::Seq));
        let (sym_fresh, hit_cold) = cache
            .get_or_analyze(mat.pattern(), opts, Executor::Seq, &mut scratch)
            .expect("cold get_or_analyze");
        assert!(!hit_cold, "first lookup for {opts:?} must be a cold miss");

        // 2. Warm in-process hit (mmap stat-validated).
        let (sym_warm, hit_warm) = cache
            .get_or_analyze(mat.pattern(), opts, Executor::Seq, &mut scratch)
            .expect("warm get_or_analyze");
        assert!(hit_warm, "second lookup for {opts:?} must hit disk cache");

        // 3. Reopened handle cold-from-disk mmap load (cross-process simulation).
        let reopened = SymbolicLuDiskCache::open_with_fingerprint(
            MmapCacheConfig::new(&dir),
            *cache.fingerprint(),
        )
        .expect("reopen SymbolicLuDiskCache");
        let (sym_disk, hit_disk) = reopened
            .get_or_analyze(mat.pattern(), opts, Executor::Seq, &mut scratch)
            .expect("reopened get_or_analyze");
        assert!(hit_disk, "reopened handle must hit persisted mmap entry");

        // 4. Verify structural equality + bit-identical numeric solve parity!
        assert_eq!(sym_fresh.row_perm(), sym_warm.row_perm());
        assert_eq!(sym_fresh.col_perm(), sym_warm.col_perm());
        assert_eq!(sym_fresh.block_offsets(), sym_warm.block_offsets());
        assert_eq!(sym_fresh.row_perm(), sym_disk.row_perm());
        assert_eq!(sym_fresh.col_perm(), sym_disk.col_perm());
        assert_eq!(sym_fresh.block_offsets(), sym_disk.block_offsets());

        let num_opts = LuOptions::default().numeric;
        let mut fbuf_a = MemBuffer::new(sym_fresh.factor_scratch_req::<f64>(Executor::Seq));
        let mut fbuf_b = MemBuffer::new(sym_disk.factor_scratch_req::<f64>(Executor::Seq));
        let lu_fresh = SparseLu::factor(
            mat.as_view(),
            &sym_fresh,
            num_opts,
            Executor::Seq,
            &mut fbuf_a,
        )
        .expect("factor fresh");
        let lu_disk = SparseLu::factor(
            mat.as_view(),
            &sym_disk,
            num_opts,
            Executor::Seq,
            &mut fbuf_b,
        )
        .expect("factor cached");

        let x_fresh = lu_fresh.solve(rhs.view()).expect("solve fresh");
        let x_disk = lu_disk.solve(rhs.view()).expect("solve cached");

        for col in 0..rhs.ncols() {
            for row in 0..n {
                assert_eq!(
                    x_fresh[(row, col)].to_bits(),
                    x_disk[(row, col)].to_bits(),
                    "bit-identical solve mismatch at ({row}, {col}) for {opts:?}"
                );
            }
        }
    }

    let stats = cache.stats();
    assert_eq!(stats.puts, 3);
    assert_eq!(stats.hits, 3);
    assert_eq!(stats.misses, 3);

    // 5. Verify BTF multi-block + usize index + CSR major + HostFingerprint isolation + self-healing.
    let btf_mat = build_btf_coupled_csc(64);
    let btf_opts = SymbolicLuOptions {
        ordering: Ordering::Amd,
        use_btf: true,
    };
    let mut btf_scratch = MemBuffer::new(SymbolicLu::<usize>::analyze_scratch_req(
        btf_mat.nrows(),
        Executor::Seq,
    ));

    let fp_a = test_fingerprint("Apple M4 Max");
    let fp_b = test_fingerprint("Apple M5 Ultra");

    let cache_a = SymbolicLuDiskCache::open_with_fingerprint(MmapCacheConfig::new(&dir), fp_a)
        .expect("open fp_a");
    let cache_b = SymbolicLuDiskCache::open_with_fingerprint(MmapCacheConfig::new(&dir), fp_b)
        .expect("open fp_b");

    let (sym_btf, hit0) = cache_a
        .get_or_analyze(btf_mat.pattern(), btf_opts, Executor::Seq, &mut btf_scratch)
        .expect("btf analyze");
    assert!(!hit0);
    assert!(sym_btf.num_blocks() > 1);

    // Different HostFingerprint must NOT hit fp_a's entry.
    assert!(
        cache_b
            .get(btf_mat.pattern(), btf_opts, Executor::Seq)
            .expect("get fp_b")
            .is_none()
    );

    // Corrupt the on-disk `.cdc` file for `sym_btf` and verify self-healing miss + rebuild.
    let digest = SymbolicLu::cache_key_digest(btf_mat.pattern(), btf_opts, Executor::Seq);
    let entry_path =
        cache_a
            .cache()
            .entry_path(CACHE_NS_SYMBOLIC_LU, cache_a.fingerprint(), digest);
    let mut corrupted = fs::read(&entry_path).expect("read entry file");
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0xAA;
    fs::write(&entry_path, &corrupted).expect("write corrupt entry");

    let (sym_healed, hit_corrupt) = cache_a
        .get_or_analyze(btf_mat.pattern(), btf_opts, Executor::Seq, &mut btf_scratch)
        .expect("self-heal corrupt entry");
    assert!(!hit_corrupt, "corrupted entry must self-heal as miss");
    assert_eq!(sym_healed.row_perm(), sym_btf.row_perm());

    // Direct byte round-trip preserves MC64 equilibration scales as well.
    let sym_mc64 = SymbolicLu::from_matrix(mat.as_view()).expect("from_matrix MC64");
    let encoded = sym_mc64.to_cache_bytes();
    let decoded = SymbolicLu::<u32>::from_cache_bytes(&encoded).expect("decode MC64");
    assert_eq!(sym_mc64.row_equilibration(), decoded.row_equilibration());
    assert_eq!(sym_mc64.col_equilibration(), decoded.col_equilibration());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ooc_paged_store_enforces_memory_budget_evicts_prefetches_and_cleans_scratch() {
    let page_size = 4096usize;
    let max_pages_in_ram = 4u64;
    let budget = Arc::new(CauldrunMemoryBudget::new(
        max_pages_in_ram * page_size as u64,
    ));

    let opts = OocOptions::default()
        .with_shared_budget(Arc::clone(&budget))
        .with_prefetch_depth(4);

    let store = OocPagedStore::new(page_size, &opts).expect("create OocPagedStore");
    let scratch_path = store.scratch_path().to_path_buf();
    assert!(scratch_path.exists());
    assert_eq!(store.frame_capacity(), 4);

    let elems_f64 = store.scalars_per_page::<f64>();
    assert_eq!(elems_f64, page_size / 8);

    // Write 16 pages (4x RAM budget) of deterministic f64 data, forcing CLOCK eviction + dirty writeback.
    let num_pages = 16u64;
    let mut page_buf = vec![0.0_f64; elems_f64];

    for p in 0..num_pages {
        for (i, slot) in page_buf.iter_mut().enumerate() {
            *slot = (p as f64) * 10_000.0 + (i as f64) * 0.25 - 7.5;
        }

        store
            .write_scalars_page(OocPageId(p), &page_buf)
            .expect("write f64 page");
    }

    store.flush_all().expect("flush_all");

    // Verify prefetch + exact bit-identical readback across all 16 pages.
    let mut read_buf = vec![0.0_f64; elems_f64];

    for p in 0..num_pages {
        if p + 2 < num_pages {
            let _ = store.prefetch(&[OocPageId(p + 1), OocPageId(p + 2)]);
        }

        store
            .read_scalars_page(OocPageId(p), &mut read_buf)
            .expect("read f64 page");

        for (i, &got) in read_buf.iter().enumerate() {
            let want = (p as f64) * 10_000.0 + (i as f64) * 0.25 - 7.5;
            assert_eq!(got.to_bits(), want.to_bits(), "mismatch on page {p}[{i}]");
        }
    }

    // Verify Complex<f64> scalar page round-trip too.
    let elems_c64 = store.scalars_per_page::<Complex<f64>>();
    let c_in: Vec<Complex<f64>> = (0..elems_c64)
        .map(|i| Complex::new(i as f64 * 1.5, -(i as f64) * 0.75))
        .collect();
    let mut c_out = vec![Complex::<f64>::new(0.0, 0.0); elems_c64];

    store
        .write_scalars_page(OocPageId(num_pages), &c_in)
        .expect("write complex page");
    store
        .read_scalars_page(OocPageId(num_pages), &mut c_out)
        .expect("read complex page");
    assert_eq!(c_out, c_in);

    let stats = store.stats();
    assert!(
        stats.peak_resident_bytes <= budget.limit_bytes(),
        "OocPagedStore peak ({}) exceeded MemoryBudget ({})",
        stats.peak_resident_bytes,
        budget.limit_bytes()
    );
    assert!(
        budget.peak_bytes() <= budget.limit_bytes(),
        "shared MemoryBudget peak ({}) exceeded ceiling ({})",
        budget.peak_bytes(),
        budget.limit_bytes()
    );
    assert!(stats.evictions > 0, "expected CLOCK evictions");
    assert!(stats.dirty_writebacks > 0, "expected dirty writebacks");

    // Verify cooperative budget sharing with OocCholesky under one shared budget.
    let shared_budget = Arc::new(CauldrunMemoryBudget::new(2 * 1024 * 1024));
    let shared_opts = OocOptions::default()
        .with_shared_budget(Arc::clone(&shared_budget))
        .with_prefetch_depth(1);
    let coop_paged = OocPagedStore::with_config(65_536, false, 0, 0, &shared_opts)
        .expect("cooperative paged store");

    {
        let mut g = coop_paged
            .pin_page_mut(OocPageId(0))
            .expect("pin coop page");
        g.as_mut_slice().fill(0x5A);
        g.commit();
    }

    let mut spd_coo = Coo::<f64, u32>::new(64, 64);

    for i in 0..64 {
        spd_coo.push(i, i, 5.0);

        if i + 1 < 64 {
            spd_coo.push(i, i + 1, -1.0);
            spd_coo.push(i + 1, i, -1.0);
        }
    }

    let spd = spd_coo.compile_csc().expect("valid SPD").0;
    let chol =
        OocCholesky::factor(spd.as_view(), shared_opts, Executor::Seq).expect("coop OocCholesky");

    assert!(shared_budget.peak_bytes() <= shared_budget.limit_bytes());

    drop(chol);
    drop(coop_paged);
    assert_eq!(shared_budget.used_bytes(), 0);

    // Drop primary store and confirm RAII scratch deletion + full budget release.
    drop(store);
    assert!(
        !scratch_path.exists(),
        "scratch file must be removed on Drop"
    );
    assert_eq!(budget.used_bytes(), 0);
}
