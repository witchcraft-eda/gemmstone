//! Multifrontal supernodal threshold Bunch–Kaufman `LDLᴴ` factorization (`MA57` / `SSIDS` style)
//! with delayed pivoting, blocked BLAS-3 `gemm_conj` Schur complement updates, and deterministic
//! elimination-tree parallelism via [`Executor::join`].
#![forbid(unsafe_code)]

use crate::cholesky::numeric::{
    DynamicBkFactor, LowerBkEntry, gather_entry_value, is_stable_2x2_duff_reid,
};
use crate::cholesky::symbolic::{MAX_SUPERNODE_WIDTH, NONE, SymbolicCholesky};
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::lu::ordering::amd_order_raw;
use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Executor, Float, KernelPreference, KernelScalar, Magnitude,
    MatrixView, MatrixViewMut, MemBuffer, MemStack, One, SolveError, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_kernels::{
    GemmBackendPolicy, GemmDispatchOptions, gemm_conj_with_options, gemm_scratch_req,
    panel::{axpy_contiguous, gemv},
};

/// Minimum matrix order to activate the multifrontal supernodal Bunch–Kaufman path.
const MIN_MULTIFRONTAL_BK_DIM: usize = 64;

/// Minimum average supernode width for automatic multifrontal BK dispatch when
/// `symbolic.supernodal_data()` was omitted (e.g. `SymbolicCholesky::analyze_indefinite`).
const MIN_MULTIFRONTAL_AVG_WIDTH: f64 = 3.0;

/// Left-looking dense panel width inside each frontal matrix (multiple of SIMD/SME2 tiles).
const PANEL_NB: usize = 48;

/// Vertical strip width for blocked lower-triangle BLAS-3 Schur complement updates.
const SCHUR_STRIP_WIDTH: usize = 64;

/// Trailing dimension above which blocked lower-triangle strips replace a single full GEMM.
const SCHUR_STRIP_THRESHOLD: usize = 96;

/// Minimum subtree FLOP estimate to fork a parallel elimination-tree branch via `Executor::join`.
const MIN_PAR_SUBTREE_WORK: usize = 80_000;

/// Minimum `nnz(L)` to parallelize per-column row remapping and sorting across `Executor::join`.
const MIN_PAR_SORT_NNZ: usize = 32_768;

/// Maximum binary fork depth over the supernode elimination tree (`2^6 = 64` tasks).
const MAX_PAR_DEPTH: usize = 6;

/// Relaxed supernode amalgamation width tiers (matching `symbolic.rs`).
const RELAX_WIDTH_SMALL: usize = 4;
const RELAX_WIDTH_MED: usize = 16;
const RELAX_WIDTH_LARGE: usize = 48;

/// Returns `true` when `symbolic` should dispatch dynamic Bunch–Kaufman pivoting to the
/// BLAS-3 multifrontal supernodal engine instead of the lightweight simplicial path.
#[inline]
pub(super) fn should_use_multifrontal_bk<I: SparseIndex>(symbolic: &SymbolicCholesky<I>) -> bool {
    let n = symbolic.nrows();

    if n < MIN_MULTIFRONTAL_BK_DIM {
        return false;
    }

    symbolic.supernodal_data().is_some()
        || (!symbolic.is_partitioned()
            && symbolic.dual_count() > 0
            && symbolic.avg_supernode_width() >= MIN_MULTIFRONTAL_AVG_WIDTH)
}

/// Supernode elimination tree topology and symbolic external row structure for multifrontal BK.
struct SnodeTree {
    col_ptrs: Vec<usize>,
    parent: Vec<usize>,
    child_ptrs: Vec<usize>,
    children: Vec<usize>,
    roots: Vec<usize>,
    subtree_work: Vec<usize>,
    ext_ptrs: Vec<usize>,
    ext_rows: Vec<usize>,
}

/// Read-only flat permuted lower-triangle CSC of `B = P A Pᵀ` (`row >= col`, strictly sorted
/// ascending per column) shared across parallel elimination-tree subtrees.
struct PermLowerCsc<T: KernelScalar> {
    col_ptrs: Vec<usize>,
    row_indices: Vec<usize>,
    values: Vec<T>,
}

/// Contribution block passed upward from a child supernode to its elimination-tree parent.
struct ChildContribution<T: KernelScalar> {
    /// Fully summed columns delayed from the child because no stable pivot was available there.
    delayed_cols: Vec<usize>,
    /// Strictly ascending non-fully-summed row indices of the child front.
    contrib_rows: Vec<usize>,
    /// Packed column-major lower-triangle contribution block of dimension `m_c × m_c`
    /// (`len == m_c * (m_c + 1) / 2`, column `j` has `m_c - j` entries starting at diagonal).
    contrib_vals: Vec<T>,
}

/// Eliminated `L` columns and `1 × 1` / `2 × 2` pivot blocks accumulated across a subtree in
/// deterministic DFS post-order.
struct SubtreeFactor<T: KernelScalar> {
    piv_cols: Vec<usize>,
    d: Vec<T::Real>,
    d_off: Vec<T>,
    pivot_size: Vec<u8>,
    num_2x2: usize,
    col_lens: Vec<usize>,
    l_rows: Vec<usize>,
    l_vals: Vec<T>,
}

impl<T: KernelScalar> SubtreeFactor<T> {
    fn new() -> Self {
        Self {
            piv_cols: Vec::new(),
            d: Vec::new(),
            d_off: Vec::new(),
            pivot_size: Vec::new(),
            num_2x2: 0,
            col_lens: Vec::new(),
            l_rows: Vec::new(),
            l_vals: Vec::new(),
        }
    }

    fn with_capacity(cols: usize, nnz: usize) -> Self {
        Self {
            piv_cols: Vec::with_capacity(cols),
            d: Vec::with_capacity(cols),
            d_off: Vec::with_capacity(cols),
            pivot_size: Vec::with_capacity(cols),
            num_2x2: 0,
            col_lens: Vec::with_capacity(cols),
            l_rows: Vec::with_capacity(nnz),
            l_vals: Vec::with_capacity(nnz),
        }
    }

    fn append(&mut self, mut other: Self) {
        self.piv_cols.append(&mut other.piv_cols);
        self.d.append(&mut other.d);
        self.d_off.append(&mut other.d_off);
        self.pivot_size.append(&mut other.pivot_size);
        self.num_2x2 += other.num_2x2;
        self.col_lens.append(&mut other.col_lens);
        self.l_rows.append(&mut other.l_rows);
        self.l_vals.append(&mut other.l_vals);
    }
}

/// Per-branch reusable dense frontal scratch buffers so sequential supernodes avoid repeated
/// heap allocations.
struct FrontScratch<T: KernelScalar> {
    front: Vec<T>,
    w_panel: Vec<T>,
    col_j: Vec<T>,
    col_r: Vec<T>,
    front_rows: Vec<usize>,
    map_buf: Vec<usize>,
    cand_buf: Vec<(T::Real, usize)>,
    panel_pivs: Vec<PanelPivot<T>>,
    gemm_buf: MemBuffer,
}

impl<T: KernelScalar> FrontScratch<T> {
    fn new() -> Self {
        Self {
            front: Vec::new(),
            w_panel: Vec::new(),
            col_j: Vec::new(),
            col_r: Vec::new(),
            front_rows: Vec::new(),
            map_buf: Vec::new(),
            cand_buf: Vec::new(),
            panel_pivs: Vec::with_capacity(PANEL_NB),
            gemm_buf: MemBuffer::new(StackReq::EMPTY),
        }
    }
}

/// Recorded pivot within the active panel `[p_start..p_end)` prior to emitting `L` columns.
#[derive(Clone, Copy)]
enum PanelPivot<T: KernelScalar> {
    One {
        local_col: usize,
        d0: T::Real,
    },
    Two {
        local_col: usize,
        d0: T::Real,
        d1: T::Real,
        e: T,
    },
}

/// Multifrontal supernodal threshold Bunch–Kaufman factorization `P A Pᵀ = L D Lᴴ` with delayed
/// pivoting, BLAS-3 `gemm_conj` Schur updates, and elimination-tree parallelism, writing into `bk`.
pub(super) fn factor_multifrontal_bk_into<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
    bk: &mut DynamicBkFactor<T>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let n = symbolic.nrows();
    let sym_perm = symbolic.perm();

    // 1. Validate diagonal Hermiticity across all permuted columns and determine whether a
    //    partitioned primal-before-dual KKT symbolic needs joint AMD re-ordering to avoid a
    //    dense trailing Schur complement.
    let re_order_joint_amd = symbolic.is_partitioned()
        && n >= MIN_MULTIFRONTAL_BK_DIM
        && symbolic.dual_count() >= 16
        && symbolic.ordering() == Ordering::Amd;

    let (tree, lower_a, re_perm, inv_re_perm, orig_perm) = if re_order_joint_amd {
        build_joint_amd_tree_and_lower(vals, symbolic, eps_imag_scale, exec)?
    } else {
        let lower_a = build_identity_lower_csc(vals, symbolic, eps_imag_scale, exec)?;
        let tree = build_snode_tree_from_symbolic(symbolic);
        let id_perm: Vec<usize> = (0..n).collect();
        let orig_perm: Vec<usize> = sym_perm.to_vec();

        (tree, lower_a, id_perm.clone(), id_perm, orig_perm)
    };

    // 2. Bottom-up multifrontal traversal across all elimination-tree roots.
    let est_nnz = symbolic.l_row_indices().len().saturating_add(n);
    let mut fac = SubtreeFactor::<T>::with_capacity(n, est_nnz);
    let mut scratch = FrontScratch::<T>::new();

    let _root_contribs = factor_children_slice(
        &tree.roots,
        &tree,
        &lower_a,
        &orig_perm,
        exec,
        0,
        &mut scratch,
        &mut fac,
    )?;

    debug_assert_eq!(fac.piv_cols.len(), n);

    // 3. Finalize `DynamicBkFactor<T>` in exact BK coordinates for `solve_bk_in_place` and
    //    zero-allocation `refactor_bk_fixed_pattern`.
    let mut inv_order = vec![NONE; n];
    for (k, &tree_col) in fac.piv_cols.iter().enumerate() {
        inv_order[tree_col] = k;
    }

    bk.perm.clear();
    bk.perm.reserve(n);
    for &tree_col in &fac.piv_cols {
        bk.perm.push(sym_perm[re_perm[tree_col]]);
    }

    bk.d.clear();
    bk.d.extend_from_slice(&fac.d);
    bk.d_off.clear();
    bk.d_off.extend_from_slice(&fac.d_off);
    bk.pivot_size.clear();
    bk.pivot_size.extend_from_slice(&fac.pivot_size);
    bk.num_2x2 = fac.num_2x2;

    bk.l_col_ptrs.clear();
    bk.l_col_ptrs.reserve(n + 1);
    bk.l_col_ptrs.push(0usize);

    let mut total_l = 0usize;
    for &len in &fac.col_lens {
        total_l += len;
        bk.l_col_ptrs.push(total_l);
    }

    bk.l_row_indices.resize(total_l, 0);
    bk.l_values.resize(total_l, T::ZERO);

    remap_and_sort_l_columns(
        0,
        n,
        &bk.l_col_ptrs,
        &fac.l_rows,
        &fac.l_vals,
        &inv_order,
        &mut bk.l_row_indices,
        &mut bk.l_values,
        exec,
    );

    // 4. Build pre-resolved lower-triangle input gather table in BK coordinates so subsequent
    //    `refactor` calls run left-looking `L D Lᴴ` with zero heap allocations.
    let mut lower_counts = vec![0usize; n];
    for col in 0..n {
        let bk_c = inv_order[inv_re_perm[col]];
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let bk_r = inv_order[inv_re_perm[entry.row.to_usize()]];
            lower_counts[bk_r.min(bk_c)] += 1;
        }
    }

    bk.a_lower_ptrs.clear();
    bk.a_lower_ptrs.reserve(n + 1);
    bk.a_lower_ptrs.push(0usize);

    let mut total_lower = 0usize;
    for &cnt in &lower_counts {
        total_lower += cnt;
        bk.a_lower_ptrs.push(total_lower);
    }

    bk.a_lower_entries.resize(
        total_lower,
        LowerBkEntry {
            row: 0,
            src_offset: 0,
            mirror_offset: NONE,
            conj: false,
            transpose_conj: false,
            is_diag: false,
        },
    );

    let mut lower_cur = bk.a_lower_ptrs[..n].to_vec();
    for col in 0..n {
        let bk_c = inv_order[inv_re_perm[col]];
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let bk_r = inv_order[inv_re_perm[entry.row.to_usize()]];
            let (dst_row, dst_col, transpose_conj, is_diag) = if bk_r == bk_c {
                (bk_r, bk_c, false, true)
            } else if bk_r > bk_c {
                (bk_r, bk_c, false, false)
            } else {
                (bk_c, bk_r, true, false)
            };

            let dst = lower_cur[dst_col];
            bk.a_lower_entries[dst] = LowerBkEntry {
                row: dst_row,
                src_offset: entry.src_offset,
                mirror_offset: entry.mirror_offset,
                conj: entry.conj,
                transpose_conj,
                is_diag,
            };
            lower_cur[dst_col] = dst + 1;
        }
    }
    debug_assert_eq!(lower_cur, bk.a_lower_ptrs[1..]);

    bk.scratch.reset_for_pivot_sizes(n, &bk.pivot_size);

    Ok(())
}

/// Validate diagonal Hermiticity and construct a read-only lower-triangle CSC of `B = P_sym A P_symᵀ`
/// in O(`n + nnz`), with strictly ascending row indices in every column.
fn build_identity_lower_csc<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
) -> Result<PermLowerCsc<T>, SolveError> {
    let n = symbolic.nrows();
    let mut diag_real = vec![T::Real::ZERO; n];
    let mut diag_imag = vec![T::Real::ZERO; n];
    let mut local_scale = vec![T::Real::ZERO; n];
    let mut col_counts = vec![0usize; n];

    for col in 0..n {
        if col.is_multiple_of(256) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]];
        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);

            if row == col {
                diag_real[col] = v.real();
                diag_imag[col] = v.imag();
                local_scale[col] = local_scale[col].max(v.real().abs());
            } else {
                let mag = v.abs();
                local_scale[row] = local_scale[row].max(mag);
                local_scale[col] = local_scale[col].max(mag);
            }

            col_counts[row] += 1;
        }
    }

    for k in 0..n {
        if diag_imag[k] != T::Real::ZERO {
            let imag_tol = eps_imag_scale * local_scale[k].max(diag_real[k].abs());
            if diag_imag[k].abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    let mut col_ptrs = Vec::with_capacity(n + 1);
    col_ptrs.push(0usize);

    let mut total = 0usize;
    for &cnt in &col_counts {
        total += cnt;
        col_ptrs.push(total);
    }

    let mut row_indices = vec![0usize; total];
    let mut values = vec![T::ZERO; total];
    let mut cursor = col_ptrs[..n].to_vec();

    // Sweeping `col` in ascending order guarantees `row_indices` in every lower column `c = row`
    // are strictly ascending (`col >= row`).
    for col in 0..n {
        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]];
        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);
            let lower_v = if row == col {
                T::from_real(v.real())
            } else {
                v.conj()
            };

            let dst = cursor[row];
            row_indices[dst] = col;
            values[dst] = lower_v;
            cursor[row] = dst + 1;
        }
    }
    debug_assert_eq!(cursor, col_ptrs[1..]);

    Ok(PermLowerCsc {
        col_ptrs,
        row_indices,
        values,
    })
}

/// Build `SnodeTree` directly from `symbolic.supernodal_data()` (when populated) or by
/// amalgamating supernodes in O(`n`) over `symbolic.etree_raw()` and `symbolic.l_col_ptrs()`.
fn build_snode_tree_from_symbolic<I: SparseIndex>(symbolic: &SymbolicCholesky<I>) -> SnodeTree {
    let n = symbolic.nrows();

    if let Some(sn) = symbolic.supernodal_data() {
        let num_snodes = sn.num_supernodes();
        let mut ext_ptrs = Vec::with_capacity(num_snodes + 1);
        let mut ext_rows = Vec::new();
        ext_ptrs.push(0usize);

        for s in 0..num_snodes {
            let w = sn.col_ptrs[s + 1] - sn.col_ptrs[s];
            let s_rows = &sn.rows[sn.row_ptrs[s]..sn.row_ptrs[s + 1]];
            ext_rows.extend_from_slice(&s_rows[w..]);
            ext_ptrs.push(ext_rows.len());
        }

        return finalize_snode_tree(sn.col_ptrs.clone(), sn.parent.clone(), ext_ptrs, ext_rows);
    }

    let etree = symbolic.etree_raw();
    let l_ptrs = symbolic.l_col_ptrs();
    let l_rows = symbolic.l_row_indices();

    let col_ptrs = amalgamate_supernodes_local(n, etree, l_ptrs);
    let num_snodes = col_ptrs.len().saturating_sub(1);

    let mut col_to_snode = vec![0usize; n];
    for s in 0..num_snodes {
        for slot in &mut col_to_snode[col_ptrs[s]..col_ptrs[s + 1]] {
            *slot = s;
        }
    }

    let mut parent = vec![NONE; num_snodes];
    for (s, slot) in parent.iter_mut().enumerate() {
        let last_col = col_ptrs[s + 1] - 1;
        let p_col = etree[last_col];
        if p_col != NONE {
            *slot = col_to_snode[p_col];
        }
    }

    let mut ext_ptrs = Vec::with_capacity(num_snodes + 1);
    let mut ext_rows = Vec::new();
    ext_ptrs.push(0usize);

    for s in 0..num_snodes {
        let last_col = col_ptrs[s + 1] - 1;
        let tail_start = l_ptrs[last_col];
        let tail_end = l_ptrs[last_col + 1];
        ext_rows.reserve(tail_end - tail_start);
        for &r_i in &l_rows[tail_start..tail_end] {
            ext_rows.push(r_i.to_usize());
        }
        ext_ptrs.push(ext_rows.len());
    }

    finalize_snode_tree(col_ptrs, parent, ext_ptrs, ext_rows)
}

/// Re-order a partitioned primal-before-dual KKT symbolic using joint AMD + post-ordered
/// elimination tree so zero-diagonal constraints pair locally inside small frontal matrices.
#[allow(clippy::type_complexity)]
fn build_joint_amd_tree_and_lower<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
) -> Result<
    (
        SnodeTree,
        PermLowerCsc<T>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
    ),
    SolveError,
> {
    let n = symbolic.nrows();
    let sym_perm = symbolic.perm();

    let mut diag_real = vec![T::Real::ZERO; n];
    let mut diag_imag = vec![T::Real::ZERO; n];
    let mut local_scale = vec![T::Real::ZERO; n];
    let mut deg = vec![0usize; n];

    for col in 0..n {
        if col.is_multiple_of(256) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]];
        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);

            if row == col {
                diag_real[col] = v.real();
                diag_imag[col] = v.imag();
                local_scale[col] = local_scale[col].max(v.real().abs());
            } else {
                let mag = v.abs();
                local_scale[row] = local_scale[row].max(mag);
                local_scale[col] = local_scale[col].max(mag);
                deg[row] += 1;
                deg[col] += 1;
            }
        }
    }

    for k in 0..n {
        if diag_imag[k] != T::Real::ZERO {
            let imag_tol = eps_imag_scale * local_scale[k].max(diag_real[k].abs());
            if diag_imag[k].abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    // Build symmetric adjacency for joint AMD.
    let mut g_ptrs = Vec::with_capacity(n + 1);
    g_ptrs.push(0usize);
    let mut total_deg = 0usize;
    for &d in &deg {
        total_deg += d;
        g_ptrs.push(total_deg);
    }

    let mut g_rows = vec![0usize; total_deg];
    let mut cur = g_ptrs[..n].to_vec();
    for col in 0..n {
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let row = entry.row.to_usize();
            if row != col {
                g_rows[cur[row]] = col;
                cur[row] += 1;
                g_rows[cur[col]] = row;
                cur[col] += 1;
            }
        }
    }

    let amd_p = amd_order_raw(n, &g_ptrs, &g_rows);
    let post = compute_etree_postorder(n, &g_ptrs, &g_rows, &amd_p);
    let re_perm: Vec<usize> = post.into_iter().map(|p| amd_p[p]).collect();

    let mut inv_re_perm = vec![0usize; n];
    for (u, &sym_col) in re_perm.iter().enumerate() {
        inv_re_perm[sym_col] = u;
    }

    let orig_perm: Vec<usize> = re_perm.iter().map(|&sc| sym_perm[sc]).collect();

    // Build permuted lower-triangle CSC and upper-triangle column lists for exact etree + L pattern.
    let mut lower_buckets: Vec<Vec<(usize, T)>> = vec![Vec::new(); n];
    let mut upper_buckets: Vec<Vec<usize>> = vec![Vec::new(); n];

    for col in 0..n {
        let nc = inv_re_perm[col];
        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let row = entry.row.to_usize();
            let nr = inv_re_perm[row];
            let v = gather_entry_value(vals, entry);

            if nr == nc {
                lower_buckets[nc].push((nr, T::from_real(v.real())));
            } else if nr > nc {
                lower_buckets[nc].push((nr, v));
                upper_buckets[nr].push(nc);
            } else {
                lower_buckets[nr].push((nc, v.conj()));
                upper_buckets[nc].push(nr);
            }
        }
    }

    let mut col_ptrs = Vec::with_capacity(n + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0usize);

    for bucket in &mut lower_buckets {
        bucket.sort_unstable_by_key(|&(r, _)| r);
        for &(r, v) in bucket.iter() {
            row_indices.push(r);
            values.push(v);
        }
        col_ptrs.push(row_indices.len());
    }

    let lower_a = PermLowerCsc {
        col_ptrs,
        row_indices,
        values,
    };

    // Exact elimination tree + symbolic L sparsity pattern (Davis `LDL_symbolic`).
    let mut etree = vec![NONE; n];
    let mut flag = vec![NONE; n];
    let mut l_counts = vec![0usize; n];

    for k in 0..n {
        flag[k] = k;
        for &r0 in &upper_buckets[k] {
            let mut i = r0;
            while i < k && flag[i] != k {
                if etree[i] == NONE {
                    etree[i] = k;
                }
                l_counts[i] += 1;
                flag[i] = k;
                i = etree[i];
            }
        }
    }

    let mut l_col_ptrs = Vec::with_capacity(n + 1);
    l_col_ptrs.push(0usize);
    let mut total_l = 0usize;
    for &cnt in &l_counts {
        total_l += cnt;
        l_col_ptrs.push(total_l);
    }

    let mut l_row_indices = vec![0usize; total_l];
    let mut l_cur = l_col_ptrs[..n].to_vec();
    flag.fill(NONE);

    for k in 0..n {
        flag[k] = k;
        for &r0 in &upper_buckets[k] {
            let mut i = r0;
            while i < k && flag[i] != k {
                l_row_indices[l_cur[i]] = k;
                l_cur[i] += 1;
                flag[i] = k;
                i = etree[i];
            }
        }
    }
    debug_assert_eq!(l_cur, l_col_ptrs[1..]);

    let snode_col_ptrs = amalgamate_supernodes_local(n, &etree, &l_col_ptrs);
    let num_snodes = snode_col_ptrs.len().saturating_sub(1);

    let mut col_to_snode = vec![0usize; n];
    for s in 0..num_snodes {
        for slot in &mut col_to_snode[snode_col_ptrs[s]..snode_col_ptrs[s + 1]] {
            *slot = s;
        }
    }

    let mut parent = vec![NONE; num_snodes];
    for (s, slot) in parent.iter_mut().enumerate() {
        let last_col = snode_col_ptrs[s + 1] - 1;
        let p_col = etree[last_col];
        if p_col != NONE {
            *slot = col_to_snode[p_col];
        }
    }

    let mut ext_ptrs = Vec::with_capacity(num_snodes + 1);
    let mut ext_rows = Vec::new();
    ext_ptrs.push(0usize);

    for s in 0..num_snodes {
        let last_col = snode_col_ptrs[s + 1] - 1;
        ext_rows.extend_from_slice(&l_row_indices[l_col_ptrs[last_col]..l_col_ptrs[last_col + 1]]);
        ext_ptrs.push(ext_rows.len());
    }

    let tree = finalize_snode_tree(snode_col_ptrs, parent, ext_ptrs, ext_rows);

    Ok((tree, lower_a, re_perm, inv_re_perm, orig_perm))
}

/// Iterative DFS post-order of the elimination tree of `P * (A + A^T) * P^T`.
fn compute_etree_postorder(
    n: usize,
    g_ptrs: &[usize],
    g_rows: &[usize],
    perm: &[usize],
) -> Vec<usize> {
    let mut inv_p = vec![0usize; n];
    for (k, &orig) in perm.iter().enumerate() {
        inv_p[orig] = k;
    }

    let mut up_counts = vec![0usize; n];
    for u_orig in 0..n {
        let u = inv_p[u_orig];
        for &v_orig in &g_rows[g_ptrs[u_orig]..g_ptrs[u_orig + 1]] {
            let v = inv_p[v_orig];
            if u < v {
                up_counts[v] += 1;
            }
        }
    }

    let mut up_ptrs = vec![0usize; n + 1];
    for k in 0..n {
        up_ptrs[k + 1] = up_ptrs[k] + up_counts[k];
    }

    let mut up_rows = vec![0usize; up_ptrs[n]];
    let mut cursor = up_ptrs[..n].to_vec();
    for u_orig in 0..n {
        let u = inv_p[u_orig];
        for &v_orig in &g_rows[g_ptrs[u_orig]..g_ptrs[u_orig + 1]] {
            let v = inv_p[v_orig];
            if u < v {
                up_rows[cursor[v]] = u;
                cursor[v] += 1;
            }
        }
    }

    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for k in 0..n {
        for &i in &up_rows[up_ptrs[k]..up_ptrs[k + 1]] {
            let mut r = i;
            while r != NONE && r < k {
                let next = ancestor[r];
                ancestor[r] = k;
                if next == NONE {
                    parent[r] = k;
                    break;
                }
                r = next;
            }
        }
    }

    let mut first_child = vec![NONE; n];
    let mut next_sib = vec![NONE; n];
    for j in (0..n).rev() {
        let p = parent[j];
        if p != NONE {
            next_sib[j] = first_child[p];
            first_child[p] = j;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut dfs_stack = Vec::with_capacity(n);
    let mut child_cursor = first_child;

    for (root, &p) in parent.iter().enumerate() {
        if p != NONE {
            continue;
        }
        dfs_stack.push(root);
        while let Some(&u) = dfs_stack.last() {
            let ch = child_cursor[u];
            if ch != NONE {
                child_cursor[u] = next_sib[ch];
                dfs_stack.push(ch);
            } else {
                dfs_stack.pop();
                post.push(u);
            }
        }
    }

    debug_assert_eq!(post.len(), n);
    post
}

/// Bottom-up fundamental + relaxed supernode amalgamation along connected etree subtrees.
fn amalgamate_supernodes_local(n: usize, etree: &[usize], l_col_ptrs: &[usize]) -> Vec<usize> {
    #[derive(Clone, Copy)]
    struct TempSnode {
        start: usize,
        end: usize,
        nz: usize,
        trap: usize,
    }

    if n == 0 {
        return vec![0];
    }

    let total_l_nnz = l_col_ptrs[n];
    let allow_relax = total_l_nnz > n.saturating_mul(2);
    let mut stack: Vec<TempSnode> = Vec::with_capacity(n);

    for j in 0..n {
        let h_c = l_col_ptrs[j + 1] - l_col_ptrs[j];
        let mut cur = TempSnode {
            start: j,
            end: j + 1,
            nz: 1 + h_c,
            trap: 1 + h_c,
        };

        while let Some(&top) = stack.last() {
            let p_top = etree[top.end - 1];
            if p_top == NONE || p_top < cur.start || p_top >= cur.end {
                break;
            }

            let new_w = cur.end - top.start;
            if new_w > MAX_SUPERNODE_WIDTH {
                break;
            }

            let h_cur = l_col_ptrs[cur.end] - l_col_ptrs[cur.end - 1];
            let new_trap = new_w * (new_w + 1) / 2 + new_w * h_cur;
            let new_nz = top.nz + cur.nz;
            let new_zeros = new_trap - new_nz;
            let added_zeros = new_trap.saturating_sub(top.trap + cur.trap);

            let allow_merge = added_zeros == 0
                || (allow_relax
                    && (new_w <= RELAX_WIDTH_SMALL
                        || (new_w <= RELAX_WIDTH_MED
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(80))
                        || (new_w <= RELAX_WIDTH_LARGE
                            && new_zeros.saturating_mul(100) <= new_trap.saturating_mul(15))
                        || new_zeros.saturating_mul(100) <= new_trap.saturating_mul(5)));

            if !allow_merge {
                break;
            }

            stack.pop();
            cur = TempSnode {
                start: top.start,
                end: cur.end,
                nz: new_nz,
                trap: new_trap,
            };
        }

        stack.push(cur);
    }

    let mut col_ptrs = Vec::with_capacity(stack.len() + 1);
    col_ptrs.push(0usize);
    for s in &stack {
        col_ptrs.push(s.end);
    }

    col_ptrs
}

/// Construct children CSR lists, root list, and bottom-up subtree FLOP estimates.
fn finalize_snode_tree(
    col_ptrs: Vec<usize>,
    parent: Vec<usize>,
    ext_ptrs: Vec<usize>,
    ext_rows: Vec<usize>,
) -> SnodeTree {
    let num_snodes = col_ptrs.len().saturating_sub(1);
    let mut child_counts = vec![0usize; num_snodes];
    let mut roots = Vec::new();

    for (s, &p) in parent.iter().enumerate() {
        if p == NONE {
            roots.push(s);
        } else {
            child_counts[p] += 1;
        }
    }

    let mut child_ptrs = Vec::with_capacity(num_snodes + 1);
    child_ptrs.push(0usize);
    let mut total_children = 0usize;
    for &cnt in &child_counts {
        total_children += cnt;
        child_ptrs.push(total_children);
    }

    let mut children = vec![0usize; total_children];
    let mut cur = child_ptrs[..num_snodes].to_vec();
    for (s, &p) in parent.iter().enumerate() {
        if p != NONE {
            children[cur[p]] = s;
            cur[p] += 1;
        }
    }

    // Bottom-up FLOP work estimate per subtree (valid because `parent[s] > s`).
    let mut subtree_work = vec![0usize; num_snodes];
    for s in 0..num_snodes {
        let w = col_ptrs[s + 1] - col_ptrs[s];
        let h = ext_ptrs[s + 1] - ext_ptrs[s];
        let m = w + h;
        let node_work = w.saturating_mul(m).saturating_mul(m);
        subtree_work[s] = subtree_work[s].saturating_add(node_work);

        let p = parent[s];
        if p != NONE {
            subtree_work[p] = subtree_work[p].saturating_add(subtree_work[s]);
        }
    }

    SnodeTree {
        col_ptrs,
        parent,
        child_ptrs,
        children,
        roots,
        subtree_work,
        ext_ptrs,
        ext_rows,
    }
}

/// Recursively factor a slice of sibling supernodes (or roots), splitting work-balanced halves
/// across `Executor::join` while preserving deterministic left-to-right merge order.
#[allow(clippy::too_many_arguments)]
fn factor_children_slice<T: KernelScalar>(
    kids: &[usize],
    tree: &SnodeTree,
    lower_a: &PermLowerCsc<T>,
    orig_perm: &[usize],
    exec: Executor<'_>,
    depth: usize,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<Vec<Option<ChildContribution<T>>>, SolveError> {
    if kids.is_empty() {
        return Ok(Vec::new());
    }

    if kids.len() == 1 {
        let cc = factor_snode_subtree(
            kids[0], tree, lower_a, orig_perm, exec, depth, scratch, out_fac,
        )?;
        return Ok(vec![cc]);
    }

    if exec.lanes() > 1 && depth < MAX_PAR_DEPTH {
        let total_work: usize = kids
            .iter()
            .fold(0usize, |acc, &c| acc.saturating_add(tree.subtree_work[c]));

        if total_work >= 2 * MIN_PAR_SUBTREE_WORK {
            let mut running = 0usize;
            let mut best_mid = 0usize;
            let mut best_imbalance = usize::MAX;

            for (i, &c) in kids.iter().enumerate().take(kids.len() - 1) {
                running = running.saturating_add(tree.subtree_work[c]);
                let right = total_work.saturating_sub(running);

                if running >= MIN_PAR_SUBTREE_WORK && right >= MIN_PAR_SUBTREE_WORK {
                    let imb = running.abs_diff(right);
                    if imb < best_imbalance {
                        best_imbalance = imb;
                        best_mid = i + 1;
                    }
                }
            }

            if best_mid > 0 {
                let (left_kids, right_kids) = kids.split_at(best_mid);
                let mut right_fac = SubtreeFactor::new();
                let mut right_scratch = FrontScratch::new();

                let (res_l, res_r) = exec.join(
                    MemStack::new(&mut []),
                    |el, _| {
                        factor_children_slice(
                            left_kids,
                            tree,
                            lower_a,
                            orig_perm,
                            el,
                            depth + 1,
                            scratch,
                            out_fac,
                        )
                    },
                    |er, _| {
                        factor_children_slice(
                            right_kids,
                            tree,
                            lower_a,
                            orig_perm,
                            er,
                            depth + 1,
                            &mut right_scratch,
                            &mut right_fac,
                        )
                    },
                );

                let mut contribs_l = res_l?;
                let contribs_r = res_r?;
                out_fac.append(right_fac);
                contribs_l.extend(contribs_r);

                return Ok(contribs_l);
            }
        }
    }

    let mut contribs = Vec::with_capacity(kids.len());
    for &c in kids {
        let cc = factor_snode_subtree(c, tree, lower_a, orig_perm, exec, depth, scratch, out_fac)?;
        contribs.push(cc);
    }

    Ok(contribs)
}

/// Bottom-up multifrontal factorization of the subtree rooted at supernode `s`.
#[allow(clippy::too_many_arguments)]
fn factor_snode_subtree<T: KernelScalar>(
    s: usize,
    tree: &SnodeTree,
    lower_a: &PermLowerCsc<T>,
    orig_perm: &[usize],
    exec: Executor<'_>,
    depth: usize,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<Option<ChildContribution<T>>, SolveError> {
    exec.check_cancelled()?;

    let kids = &tree.children[tree.child_ptrs[s]..tree.child_ptrs[s + 1]];
    let child_contribs = factor_children_slice(
        kids, tree, lower_a, orig_perm, exec, depth, scratch, out_fac,
    )?;

    let col_start = tree.col_ptrs[s];
    let col_end = tree.col_ptrs[s + 1];
    let w_orig = col_end - col_start;
    let ext_rows = &tree.ext_rows[tree.ext_ptrs[s]..tree.ext_ptrs[s + 1]];
    let k_ext = ext_rows.len();
    let is_root = tree.parent[s] == NONE;

    // 1. Assemble frontal index list: `fully_summed = [child delayed] ++ [col_start..col_end)`,
    //    followed by strictly ascending `ext_rows`.
    let total_delayed: usize = child_contribs
        .iter()
        .flatten()
        .map(|cc| cc.delayed_cols.len())
        .sum();
    let k_fs = total_delayed + w_orig;
    let m_f = k_fs + k_ext;

    scratch.front_rows.clear();
    scratch.front_rows.reserve(m_f);

    for cc in child_contribs.iter().flatten() {
        scratch.front_rows.extend_from_slice(&cc.delayed_cols);
    }
    scratch.front_rows.extend(col_start..col_end);
    scratch.front_rows.extend_from_slice(ext_rows);

    let front_len = m_f * m_f;
    if scratch.front.len() < front_len {
        scratch.front.resize(front_len, T::ZERO);
    }

    // Zero only the lower triangle of `front` (upper triangle is never read).
    for j in 0..m_f {
        scratch.front[j * m_f + j..(j + 1) * m_f].fill(T::ZERO);
    }

    // 2. Scatter original lower-triangle entries of `P A Pᵀ` owned by `col_start..col_end`.
    for local_c in 0..w_orig {
        let global_c = col_start + local_c;
        let fc = total_delayed + local_c;
        let col_dst = &mut scratch.front[fc * m_f..(fc + 1) * m_f];

        let mut ext_pos = 0usize;
        for pos in lower_a.col_ptrs[global_c]..lower_a.col_ptrs[global_c + 1] {
            let r = lower_a.row_indices[pos];
            let v = lower_a.values[pos];

            if r < col_end {
                let fr = total_delayed + (r - col_start);
                col_dst[fr] += v;
            } else {
                while ext_rows[ext_pos] < r {
                    ext_pos += 1;
                }
                debug_assert_eq!(ext_rows[ext_pos], r);
                col_dst[k_fs + ext_pos] += v;
                ext_pos += 1;
            }
        }
    }

    // 3. Extend-add every child's contribution block into the lower triangle of `front`,
    //    dropping each child immediately to minimize peak memory footprint.
    let mut delayed_offset = 0usize;
    for cc in child_contribs.into_iter().flatten() {
        let d_c = cc.delayed_cols.len();
        let u_c = cc.contrib_rows.len();
        let m_c = d_c + u_c;

        scratch.map_buf.clear();
        scratch.map_buf.reserve(m_c);

        for i in 0..d_c {
            scratch.map_buf.push(delayed_offset + i);
        }
        delayed_offset += d_c;

        // `cc.contrib_rows` is strictly sorted ascending and guaranteed to be a subset of
        // `[col_start..col_end) ++ ext_rows`.
        let mut ext_pos = 0usize;
        for &r in &cc.contrib_rows {
            if r < col_end {
                debug_assert!(r >= col_start);
                scratch.map_buf.push(total_delayed + (r - col_start));
            } else {
                while ext_rows[ext_pos] < r {
                    ext_pos += 1;
                }
                debug_assert_eq!(ext_rows[ext_pos], r);
                scratch.map_buf.push(k_fs + ext_pos);
                ext_pos += 1;
            }
        }

        // Because `map_buf` is strictly increasing, the child's packed lower triangle maps 1-to-1
        // into `front`'s lower triangle with zero transpose/conjugate flipping.
        let map = &scratch.map_buf[..m_c];
        let c_vals = &cc.contrib_vals;
        let mut src_off = 0usize;

        for j in 0..m_c {
            let dst_j = map[j];
            let col_len = m_c - j;
            let src_col = &c_vals[src_off..src_off + col_len];
            src_off += col_len;

            let dst_col = &mut scratch.front[dst_j * m_f..(dst_j + 1) * m_f];

            dst_col[dst_j] = T::from_real(dst_col[dst_j].real() + src_col[0].real());

            for k in 1..col_len {
                dst_col[map[j + k]] += src_col[k];
            }
        }
    }

    // 4. Factor fully summed columns `0..k_fs` via blocked threshold Bunch–Kaufman + BLAS-3
    //    Schur updates (and guaranteed Rook fallback on root supernodes if any columns remain).
    let allow_intra_par = depth == 0 && exec.lanes() > 1;
    let elim_count = factor_front_blocked_bk(
        m_f,
        k_fs,
        is_root,
        orig_perm,
        exec,
        allow_intra_par,
        scratch,
        out_fac,
    )?;

    // 5. Extract trailing contribution block `(elim_count..m_f) × (elim_count..m_f)` if this
    //    supernode has a parent and remaining uneliminated / external rows.
    if is_root {
        debug_assert_eq!(elim_count, m_f);
        return Ok(None);
    }

    let m_rem = m_f - elim_count;
    if m_rem == 0 {
        return Ok(None);
    }

    let delayed_cols = scratch.front_rows[elim_count..k_fs].to_vec();
    let contrib_rows = scratch.front_rows[k_fs..m_f].to_vec();
    let packed_len = m_rem * (m_rem + 1) / 2;
    let mut contrib_vals = Vec::with_capacity(packed_len);

    for j in 0..m_rem {
        let src_start = (elim_count + j) * m_f + elim_count + j;
        contrib_vals.extend_from_slice(&scratch.front[src_start..src_start + (m_rem - j)]);
    }

    Ok(Some(ChildContribution {
        delayed_cols,
        contrib_rows,
        contrib_vals,
    }))
}

/// Symmetrically swap indices `p < q` (`p_start <= j <= p < q < m_f`) across:
/// - `front_rows`,
/// - already-eliminated columns `p_start..j` of `front` and `0..(j - p_start)` of `w_panel`,
/// - the lower-triangular Hermitian active block `front[j..m_f, j..m_f]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn swap_active_front<T: KernelScalar>(
    p: usize,
    q: usize,
    p_start: usize,
    j: usize,
    m_f: usize,
    front: &mut [T],
    w_panel: &mut [T],
    front_rows: &mut [usize],
) {
    debug_assert!(p_start <= j && j <= p && p < q && q < m_f);

    front_rows.swap(p, q);

    // Permute rows `p` and `q` in all columns before `p` (both completed panel columns `p_start..j`
    // and uneliminated active columns `j..p`).
    for c in p_start..p {
        front.swap(c * m_f + p, c * m_f + q);
    }

    let p_w = j - p_start;
    for pc in 0..p_w {
        w_panel.swap(pc * m_f + p, pc * m_f + q);
    }

    // Diagonal swap.
    front.swap(p * m_f + p, q * m_f + q);

    // Off-diagonal `(q, p)` becomes `conj(old (q, p))`.
    if !T::IS_REAL {
        front[p * m_f + q] = front[p * m_f + q].conj();
    }

    // Indices strictly between `p` and `q`: `(k, p) <-> conj(q, k)`.
    if T::IS_REAL {
        for k in (p + 1)..q {
            front.swap(p * m_f + k, k * m_f + q);
        }
    } else {
        for k in (p + 1)..q {
            let a_kp = front[p * m_f + k];
            let a_qk = front[k * m_f + q];
            front[p * m_f + k] = a_qk.conj();
            front[k * m_f + q] = a_kp.conj();
        }
    }

    // Rows strictly below `q`: swap contiguous tails `(q+1..m_f)` between columns `p` and `q`.
    if q + 1 < m_f {
        let (left, right) = front.split_at_mut(q * m_f);
        let col_p = &mut left[p * m_f + q + 1..(p + 1) * m_f];
        let col_q = &mut right[q + 1..m_f];
        col_p.swap_with_slice(col_q);
    }
}

/// Compute up-to-date column `col` (`j <= col < m_f`) across active rows `j..m_f` by gathering
/// from lower-triangular Hermitian `front` and subtracting the current panel's left-looking
/// updates `L[j..m_f, p_start..j] * W[col, p_start..j]^H`.
#[allow(clippy::too_many_arguments)]
fn compute_updated_col<T: KernelScalar>(
    col: usize,
    j: usize,
    p_start: usize,
    m_f: usize,
    front: &[T],
    w_panel: &[T],
    out: &mut [T],
) -> Result<(), SolveError> {
    // 1. Gather Hermitian column `col` for rows `j..m_f` from lower-triangular `front`.
    if T::IS_REAL {
        for i in j..col {
            out[i] = front[i * m_f + col];
        }
    } else {
        for i in j..col {
            out[i] = front[i * m_f + col].conj();
        }
    }

    out[col] = T::from_real(front[col * m_f + col].real());

    if col + 1 < m_f {
        out[col + 1..m_f].copy_from_slice(&front[col * m_f + col + 1..(col + 1) * m_f]);
    }

    // 2. Subtract left-looking panel updates `L[j..m_f, p_start..j] * W[col, 0..p_w]^H`.
    let p_w = j - p_start;
    let len = m_f - j;

    if p_w > 0 && len > 0 {
        if p_w >= 4 && len >= 16 {
            let mut w_conj = [T::ZERO; PANEL_NB];
            for (pc, slot) in w_conj[..p_w].iter_mut().enumerate() {
                *slot = w_panel[pc * m_f + col].conj();
            }

            let l_panel = MatrixView::from_col_major(&front[p_start * m_f..j * m_f], m_f, p_w)?
                .slice(j..m_f, 0..p_w)?;

            gemv(
                l_panel,
                ConjTrans::NoTrans,
                VectorView::from_slice(&w_conj[..p_w]),
                VectorViewMut::from_slice(&mut out[j..m_f]),
                Accum::Add,
                -T::ONE,
            )?;
        } else {
            for pc in 0..p_w {
                let neg_w_conj = -w_panel[pc * m_f + col].conj();
                if neg_w_conj != T::ZERO {
                    let c = p_start + pc;
                    let l_col = &front[c * m_f + j..(c + 1) * m_f];
                    axpy_contiguous(neg_w_conj, l_col, &mut out[j..m_f])?;
                }
            }
        }
    }

    // Project diagonal to exact real and check finiteness.
    out[col] = T::from_real(out[col].real());

    for &v in &out[j..m_f] {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    Ok(())
}

/// Emit finalized `L` columns and pivot metadata for the completed panel `[p_start..p_end)`
/// into `out_fac` and apply the blocked BLAS-3 Schur complement update
/// `F_22 -= L_21 * W_21^H` to the lower triangle of `front[p_end..m_f, p_end..m_f]`.
#[allow(clippy::too_many_arguments)]
fn flush_panel_and_update_schur<T: KernelScalar>(
    p_start: usize,
    p_end: usize,
    m_f: usize,
    exec: Executor<'_>,
    allow_intra_par: bool,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<(), SolveError> {
    let p_w = p_end - p_start;
    if p_w == 0 {
        return Ok(());
    }

    // 1. Emit completed `L` columns for every pivot accepted in `[p_start..p_end)`.
    for &piv in &scratch.panel_pivs {
        match piv {
            PanelPivot::One { local_col, d0 } => {
                out_fac.piv_cols.push(scratch.front_rows[local_col]);
                out_fac.d.push(d0);
                out_fac.d_off.push(T::ZERO);
                out_fac.pivot_size.push(1);

                let start_row = local_col + 1;
                let tail_len = m_f - start_row;
                out_fac.col_lens.push(tail_len);

                if tail_len > 0 {
                    out_fac
                        .l_rows
                        .extend_from_slice(&scratch.front_rows[start_row..m_f]);
                    out_fac.l_vals.extend_from_slice(
                        &scratch.front[local_col * m_f + start_row..(local_col + 1) * m_f],
                    );
                }
            }
            PanelPivot::Two {
                local_col,
                d0,
                d1,
                e,
            } => {
                out_fac.piv_cols.push(scratch.front_rows[local_col]);
                out_fac.piv_cols.push(scratch.front_rows[local_col + 1]);
                out_fac.d.push(d0);
                out_fac.d.push(d1);
                out_fac.d_off.push(e);
                out_fac.d_off.push(T::ZERO);
                out_fac.pivot_size.push(2);
                out_fac.pivot_size.push(0);
                out_fac.num_2x2 += 1;

                let start_row = local_col + 2;
                let tail_len = m_f - start_row;
                out_fac.col_lens.push(tail_len);
                out_fac.col_lens.push(tail_len);

                if tail_len > 0 {
                    out_fac
                        .l_rows
                        .extend_from_slice(&scratch.front_rows[start_row..m_f]);
                    out_fac.l_vals.extend_from_slice(
                        &scratch.front[local_col * m_f + start_row..(local_col + 1) * m_f],
                    );

                    out_fac
                        .l_rows
                        .extend_from_slice(&scratch.front_rows[start_row..m_f]);
                    out_fac.l_vals.extend_from_slice(
                        &scratch.front[(local_col + 1) * m_f + start_row..(local_col + 2) * m_f],
                    );
                }
            }
        }
    }
    scratch.panel_pivs.clear();

    // 2. Apply BLAS-3 trailing Schur complement update `F_22 -= L_21 * W_21^H`.
    let rem = m_f - p_end;
    if rem == 0 {
        return Ok(());
    }

    // Inline lower-triangle rank-k update for tiny fronts where GEMM dispatch overhead dominates.
    if rem <= 12 || (p_w == 1 && rem <= 24) {
        let (left_front, right_front) = scratch.front.split_at_mut(p_end * m_f);

        for c_rel in 0..rem {
            let r_global = p_end + c_rel;
            let dst_col = &mut right_front[c_rel * m_f..(c_rel + 1) * m_f];

            for pc in 0..p_w {
                let neg_w_conj = -scratch.w_panel[pc * m_f + r_global].conj();
                if neg_w_conj == T::ZERO {
                    continue;
                }

                let l_col = &left_front[(p_start + pc) * m_f..(p_start + pc + 1) * m_f];
                dst_col[r_global] = T::from_real(
                    dst_col[r_global].real()
                        + KernelScalar::mul_fast(l_col[r_global], neg_w_conj).real(),
                );

                if r_global + 1 < m_f {
                    axpy_contiguous(
                        neg_w_conj,
                        &l_col[r_global + 1..m_f],
                        &mut dst_col[r_global + 1..m_f],
                    )?;
                }
            }

            if !dst_col[r_global].real().is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        return Ok(());
    }

    let gemm_exec = if allow_intra_par { exec } else { Executor::Seq };
    let backend = match gemm_exec.kernel_preference() {
        KernelPreference::Scalar => GemmBackendPolicy::ForceScalar,
        KernelPreference::Vector => GemmBackendPolicy::ForceVector,
        KernelPreference::MatrixUnit => GemmBackendPolicy::ForceSme2,
        KernelPreference::Auto => GemmBackendPolicy::Auto,
    };
    let gemm_opts = GemmDispatchOptions {
        backend,
        min_parallel_flops: None,
        max_parallel_lanes: if allow_intra_par { None } else { Some(1) },
    };

    let (left_front, right_front) = scratch.front.split_at_mut(p_end * m_f);
    let l21_full = MatrixView::from_col_major(&left_front[p_start * m_f..p_end * m_f], m_f, p_w)?
        .slice(p_end..m_f, 0..p_w)?;
    let w21_full = MatrixView::from_col_major(&scratch.w_panel[..p_w * m_f], m_f, p_w)?
        .slice(p_end..m_f, 0..p_w)?;
    let mut f22_full = MatrixViewMut::from_col_major(&mut right_front[..rem * m_f], m_f, rem)?
        .into_slice(p_end..m_f, 0..rem)?;

    if rem <= SCHUR_STRIP_THRESHOLD {
        let req = gemm_scratch_req::<T>(rem, p_w, rem, gemm_exec);
        if !MemStack::new(&mut scratch.gemm_buf).can_hold(req) {
            scratch.gemm_buf = MemBuffer::new(req);
        }

        gemm_conj_with_options(
            l21_full,
            Conj::No,
            w21_full.transpose(),
            Conj::Yes,
            f22_full,
            Accum::Add,
            -T::ONE,
            gemm_exec,
            gemm_opts,
            MemStack::new(&mut scratch.gemm_buf),
        )?;
    } else if allow_intra_par && rem >= 2 * SCHUR_STRIP_WIDTH {
        // Partition disjoint vertical lower-triangle strips across `exec.join` balanced by
        // strip FLOP weight so all threads update large root/separator fronts concurrently.
        let strip_opts = GemmDispatchOptions {
            backend,
            min_parallel_flops: None,
            max_parallel_lanes: Some(1),
        };

        schur_update_strips_par(
            0,
            rem,
            rem,
            p_w,
            l21_full,
            w21_full,
            f22_full,
            strip_opts,
            exec,
            &mut scratch.gemm_buf,
        )?;
    } else {
        // Blocked lower-triangle strips of width `SCHUR_STRIP_WIDTH` halve FLOPs while feeding
        // large contiguous panels to Apple SME2 / AVX-512 / NEON GEMM kernels.
        let req = gemm_scratch_req::<T>(rem, p_w, SCHUR_STRIP_WIDTH, gemm_exec);
        if !MemStack::new(&mut scratch.gemm_buf).can_hold(req) {
            scratch.gemm_buf = MemBuffer::new(req);
        }

        for col0 in (0..rem).step_by(SCHUR_STRIP_WIDTH) {
            let cw = SCHUR_STRIP_WIDTH.min(rem - col0);
            let l_strip = l21_full.slice(col0..rem, 0..p_w)?;
            let w_strip = w21_full.slice(col0..col0 + cw, 0..p_w)?;
            let f_strip = f22_full.reborrow().into_slice(col0..rem, col0..col0 + cw)?;

            gemm_conj_with_options(
                l_strip,
                Conj::No,
                w_strip.transpose(),
                Conj::Yes,
                f_strip,
                Accum::Add,
                -T::ONE,
                gemm_exec,
                gemm_opts,
                MemStack::new(&mut scratch.gemm_buf),
            )?;
        }
    }

    // Symmetrize diagonal entries of `F_22` to pure real and check finiteness.
    for r in p_end..m_f {
        let d_re = scratch.front[r * m_f + r].real();
        if !d_re.is_finite() {
            return Err(SolveError::NonFinite);
        }
        scratch.front[r * m_f + r] = T::from_real(d_re);
    }

    Ok(())
}

/// Apply an accepted `1 × 1` pivot at local column `j` inside panel starting at `p_start`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accept_panel_1x1<T: KernelScalar>(
    j: usize,
    p_start: usize,
    m_f: usize,
    orig_perm: &[usize],
    front: &mut [T],
    w_panel: &mut [T],
    col_j: &[T],
    front_rows: &[usize],
    panel_pivs: &mut Vec<PanelPivot<T>>,
) -> Result<(), SolveError> {
    let d0 = col_j[j].real();
    if d0 == T::Real::ZERO || !d0.is_finite() {
        return Err(SolveError::singular(orig_perm[front_rows[j]]));
    }

    let pc = j - p_start;
    let d0_t = T::from_real(d0);

    front[j * m_f + j] = T::ONE;
    w_panel[pc * m_f + j] = d0_t;

    for i in (j + 1)..m_f {
        let a_ij = col_j[i];
        let l_ij = KernelScalar::div_fast(a_ij, d0_t);
        if !l_ij.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        w_panel[pc * m_f + i] = a_ij;
        front[j * m_f + i] = l_ij;
    }

    panel_pivs.push(PanelPivot::One { local_col: j, d0 });

    Ok(())
}

/// Apply an accepted `2 × 2` Hermitian pivot at `(j, j + 1)` inside panel starting at `p_start`,
/// where `col_j` holds updated column `j` and `col_j1` holds updated column `j + 1`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accept_panel_2x2<T: KernelScalar>(
    j: usize,
    p_start: usize,
    m_f: usize,
    orig_perm: &[usize],
    front: &mut [T],
    w_panel: &mut [T],
    col_j: &[T],
    col_j1: &[T],
    front_rows: &[usize],
    panel_pivs: &mut Vec<PanelPivot<T>>,
) -> Result<(), SolveError> {
    let d0 = col_j[j].real();
    let d1 = col_j1[j + 1].real();
    let e = col_j[j + 1];

    let scale = d0.abs().max(d1.abs()).max(e.abs());
    if scale == T::Real::ZERO || !scale.is_finite() {
        return Err(SolveError::singular(orig_perm[front_rows[j]]));
    }

    let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
    let a_s = d0 * inv_s;
    let b_s = d1 * inv_s;
    let e_s = e.scale(inv_s);
    let det_s = a_s * b_s - e_s.abs_sq();
    if det_s == T::Real::ZERO || !det_s.is_finite() {
        return Err(SolveError::singular(orig_perm[front_rows[j]]));
    }

    let pc = j - p_start;
    let det_t = T::from_real(det_s);
    let scale_t = T::from_real(scale);

    front[j * m_f + j] = T::ONE;
    front[j * m_f + j + 1] = T::ZERO;
    front[(j + 1) * m_f + j + 1] = T::ONE;

    w_panel[pc * m_f + j] = T::from_real(d0);
    w_panel[pc * m_f + j + 1] = e;
    w_panel[(pc + 1) * m_f + j] = e.conj();
    w_panel[(pc + 1) * m_f + j + 1] = T::from_real(d1);

    for i in (j + 2)..m_f {
        let a0 = col_j[i];
        let a1 = col_j1[i];

        let num0 = Arithmetic::mul_add(-e_s, a1, a0.scale(b_s));
        let num1 = Arithmetic::mul_add(-e_s.conj(), a0, a1.scale(a_s));
        let l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_t), scale_t);
        let l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_t), scale_t);

        if !l0.is_finite() || !l1.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        w_panel[pc * m_f + i] = a0;
        w_panel[(pc + 1) * m_f + i] = a1;
        front[j * m_f + i] = l0;
        front[(j + 1) * m_f + i] = l1;
    }

    panel_pivs.push(PanelPivot::Two {
        local_col: j,
        d0,
        d1,
        e,
    });

    Ok(())
}

/// Blocked dense threshold Bunch–Kaufman factorization of the fully summed block `0..k_fs`
/// inside an `m_f × m_f` frontal matrix, returning the number of eliminated columns `elim_count`.
#[allow(clippy::too_many_arguments)]
fn factor_front_blocked_bk<T: KernelScalar>(
    m_f: usize,
    k_fs: usize,
    is_root: bool,
    orig_perm: &[usize],
    exec: Executor<'_>,
    allow_intra_par: bool,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<usize, SolveError> {
    if k_fs == 0 {
        return Ok(0);
    }

    let w_len = m_f * PANEL_NB;
    if scratch.w_panel.len() < w_len {
        scratch.w_panel.resize(w_len, T::ZERO);
    }
    if scratch.col_j.len() < m_f {
        scratch.col_j.resize(m_f, T::ZERO);
    }
    if scratch.col_r.len() < m_f {
        scratch.col_r.resize(m_f, T::ZERO);
    }

    let u_thresh = T::Real::from_f64(0.1);
    let det_cancel_guard = T::Real::from_f64(0.1);
    let partner_rel_min = T::Real::from_f64(0.25);

    let mut elim_count = 0usize;

    // Multi-pass threshold elimination: deferred columns remain in `[k_active..k_fs)`, receive
    // fresh BLAS-3 Schur updates from all eliminated columns in the pass, and are re-tested once
    // more whenever the pass made progress (eliminating newly filled-in KKT dual diagonals inside
    // the same front instead of delaying them upward).
    loop {
        let before = elim_count;
        let mut k_active = k_fs;

        while elim_count < k_active {
            let p_start = elim_count;
            let mut j = p_start;
            scratch.panel_pivs.clear();

            while j < k_active && (j - p_start) < PANEL_NB {
                compute_updated_col(
                    j,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_j,
                )?;

                let d_j = scratch.col_j[j].real();
                let mut col_max_all = T::Real::ZERO;
                let mut omega_fs_max = T::Real::ZERO;
                let mut r_fs_max = NONE;

                for (i, &val) in scratch.col_j[..m_f].iter().enumerate().skip(j + 1) {
                    let a = val.abs();
                    if a > col_max_all {
                        col_max_all = a;
                    }
                    if i < k_active && a > omega_fs_max {
                        omega_fs_max = a;
                        r_fs_max = i;
                    }
                }

                // Fully summed column identically zero across all active rows => exact singularity.
                if d_j == T::Real::ZERO && col_max_all == T::Real::ZERO {
                    return Err(SolveError::singular(orig_perm[scratch.front_rows[j]]));
                }

                // 1. Accept `1 × 1` threshold pivot at `j`.
                if col_max_all == T::Real::ZERO || d_j.abs() >= u_thresh * col_max_all {
                    accept_panel_1x1(
                        j,
                        p_start,
                        m_f,
                        orig_perm,
                        &mut scratch.front,
                        &mut scratch.w_panel,
                        &scratch.col_j,
                        &scratch.front_rows,
                        &mut scratch.panel_pivs,
                    )?;
                    j += 1;
                    continue;
                }

                // 2. Search strong candidate partner `r ∈ (j+1)..k_active` for a Duff–Reid `2 × 2`
                //    Hermitian pivot `(j, r)`. Never split a `2 × 2` pivot across panel boundaries.
                if r_fs_max != NONE && omega_fs_max > T::Real::ZERO {
                    if (j - p_start) + 2 > PANEL_NB {
                        break;
                    }

                    // Fast path: test `r_fs_max` directly first (succeeds immediately on >95% of
                    // KKT saddle pivots without allocating or sorting any candidate list).
                    let mut chosen_r = NONE;
                    let check_2x2 = |r: usize,
                                     col_j: &[T],
                                     col_r: &mut [T],
                                     front: &[T],
                                     w_panel: &[T]|
                     -> Result<bool, SolveError> {
                        compute_updated_col(r, j, p_start, m_f, front, w_panel, col_r)?;

                        let d_r = col_r[r].real();
                        let e_abs = col_j[r].abs();

                        let mut omega_j_ext = T::Real::ZERO;
                        let mut omega_r_ext = T::Real::ZERO;
                        for i in (j + 1)..m_f {
                            if i == r {
                                continue;
                            }
                            let aj = col_j[i].abs();
                            if aj > omega_j_ext {
                                omega_j_ext = aj;
                            }
                            let ar = col_r[i].abs();
                            if ar > omega_r_ext {
                                omega_r_ext = ar;
                            }
                        }

                        Ok(is_stable_2x2_duff_reid(
                            d_j,
                            d_r,
                            e_abs,
                            omega_j_ext,
                            omega_r_ext,
                            u_thresh,
                            det_cancel_guard,
                        ))
                    };

                    if check_2x2(
                        r_fs_max,
                        &scratch.col_j,
                        &mut scratch.col_r,
                        &scratch.front,
                        &scratch.w_panel,
                    )? {
                        chosen_r = r_fs_max;
                    } else {
                        // Scan up to 3 additional strong candidates in descending coupling order.
                        scratch.cand_buf.clear();
                        let min_cand = omega_fs_max * partner_rel_min;

                        for r in (j + 1)..k_active {
                            if r == r_fs_max {
                                continue;
                            }
                            let mag = scratch.col_j[r].abs();
                            if mag >= min_cand {
                                scratch.cand_buf.push((mag, r));
                            }
                        }

                        if scratch.cand_buf.len() > 1 {
                            scratch.cand_buf.sort_unstable_by(|a, b| {
                                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                            });
                        }

                        let max_extra = scratch.cand_buf.len().min(3);
                        for cand_idx in 0..max_extra {
                            let (_, r) = scratch.cand_buf[cand_idx];
                            if check_2x2(
                                r,
                                &scratch.col_j,
                                &mut scratch.col_r,
                                &scratch.front,
                                &scratch.w_panel,
                            )? {
                                chosen_r = r;
                                break;
                            }
                        }
                    }

                    if chosen_r != NONE {
                        if chosen_r != j + 1 {
                            swap_active_front(
                                j + 1,
                                chosen_r,
                                p_start,
                                j,
                                m_f,
                                &mut scratch.front,
                                &mut scratch.w_panel,
                                &mut scratch.front_rows,
                            );
                            scratch.col_j.swap(j + 1, chosen_r);
                            scratch.col_r.swap(j + 1, chosen_r);
                        }

                        accept_panel_2x2(
                            j,
                            p_start,
                            m_f,
                            orig_perm,
                            &mut scratch.front,
                            &mut scratch.w_panel,
                            &scratch.col_j,
                            &scratch.col_r,
                            &scratch.front_rows,
                            &mut scratch.panel_pivs,
                        )?;
                        j += 2;
                        continue;
                    }
                }

                // 3. Column `j` cannot be eliminated right now: defer it to `k_active - 1` so
                //    remaining columns in this front can still eliminate in BLAS-3 panels.
                k_active -= 1;
                if j < k_active {
                    swap_active_front(
                        j,
                        k_active,
                        p_start,
                        j,
                        m_f,
                        &mut scratch.front,
                        &mut scratch.w_panel,
                        &mut scratch.front_rows,
                    );
                }
            }

            if j > p_start {
                flush_panel_and_update_schur(
                    p_start,
                    j,
                    m_f,
                    exec,
                    allow_intra_par,
                    scratch,
                    out_fac,
                )?;
                elim_count = j;
            }
        }

        if elim_count == k_fs || elim_count == before {
            break;
        }
    }

    // 4. Root supernode fallback: if any columns remain at a root (`k_ext == 0`), finish them
    //    with guaranteed dense Hermitian Rook Bunch–Kaufman (`alpha = (1 + sqrt(17)) / 8`)
    //    inside the same blocked BLAS-3 panel framework.
    if is_root && elim_count < k_fs {
        debug_assert_eq!(m_f, k_fs);
        elim_count = factor_root_rook_bk(
            elim_count,
            m_f,
            orig_perm,
            exec,
            allow_intra_par,
            scratch,
            out_fac,
        )?;
    }

    Ok(elim_count)
}

/// Guaranteed dense Hermitian Rook Bunch–Kaufman (`alpha = (1 + sqrt(17)) / 8`) on the trailing
/// submatrix `[elim_start..m_f, elim_start..m_f]` of a root supernode, batched in BLAS-3 panels.
#[allow(clippy::too_many_arguments)]
fn factor_root_rook_bk<T: KernelScalar>(
    mut elim_count: usize,
    m_f: usize,
    orig_perm: &[usize],
    exec: Executor<'_>,
    allow_intra_par: bool,
    scratch: &mut FrontScratch<T>,
    out_fac: &mut SubtreeFactor<T>,
) -> Result<usize, SolveError> {
    let alpha_rook = T::Real::from_f64(0.640_388_203_202_207_6);
    let tie_tol = T::Real::ONE - T::Real::from_f64(1e-6);

    while elim_count < m_f {
        let p_start = elim_count;
        let mut j = p_start;
        scratch.panel_pivs.clear();

        while j < m_f && (j - p_start) < PANEL_NB {
            compute_updated_col(
                j,
                j,
                p_start,
                m_f,
                &scratch.front,
                &scratch.w_panel,
                &mut scratch.col_j,
            )?;

            let d_j = scratch.col_j[j].real();
            let mut omega_cur = T::Real::ZERO;
            let mut r_best = NONE;

            for (i, &val) in scratch.col_j[..m_f].iter().enumerate().skip(j + 1) {
                let a = val.abs();
                if a > omega_cur {
                    omega_cur = a;
                    r_best = i;
                }
            }

            if d_j == T::Real::ZERO && omega_cur == T::Real::ZERO {
                return Err(SolveError::singular(orig_perm[scratch.front_rows[j]]));
            }

            if omega_cur == T::Real::ZERO || d_j.abs() >= alpha_rook * omega_cur {
                accept_panel_1x1(
                    j,
                    p_start,
                    m_f,
                    orig_perm,
                    &mut scratch.front,
                    &mut scratch.w_panel,
                    &scratch.col_j,
                    &scratch.front_rows,
                    &mut scratch.panel_pivs,
                )?;
                j += 1;
                continue;
            }

            // Never split a potential `2 × 2` Rook pivot across panel boundaries.
            if (j - p_start) + 2 > PANEL_NB {
                break;
            }

            // Bounded Ashcraft–Grimes–Lewis Rook search starting from `cur = j`.
            let mut cur = j;
            let mut piv_1x1 = NONE;
            let mut piv_2x2 = (NONE, NONE);
            let max_steps = (m_f - j).saturating_add(1);

            for _ in 0..max_steps {
                compute_updated_col(
                    r_best,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_r,
                )?;

                let d_r = scratch.col_r[r_best].real();
                let mut omega_r = T::Real::ZERO;
                let mut s_best = NONE;

                for (i, &val) in scratch.col_r[..m_f].iter().enumerate().skip(j) {
                    if i == r_best {
                        continue;
                    }
                    let a = val.abs();
                    if a > omega_r {
                        omega_r = a;
                        s_best = i;
                    }
                }

                if d_r.abs() >= alpha_rook * omega_r {
                    piv_1x1 = r_best;
                    break;
                }

                if omega_cur >= tie_tol * omega_r || s_best == NONE {
                    piv_2x2 = (cur, r_best);
                    break;
                }

                cur = r_best;
                omega_cur = omega_r;
                r_best = s_best;
                std::mem::swap(&mut scratch.col_j, &mut scratch.col_r);
            }

            if piv_1x1 != NONE {
                if piv_1x1 != j {
                    swap_active_front(
                        j,
                        piv_1x1,
                        p_start,
                        j,
                        m_f,
                        &mut scratch.front,
                        &mut scratch.w_panel,
                        &mut scratch.front_rows,
                    );
                    scratch.col_r.swap(j, piv_1x1);
                }

                accept_panel_1x1(
                    j,
                    p_start,
                    m_f,
                    orig_perm,
                    &mut scratch.front,
                    &mut scratch.w_panel,
                    &scratch.col_r,
                    &scratch.front_rows,
                    &mut scratch.panel_pivs,
                )?;
                j += 1;
            } else {
                let (p0, mut p1) = piv_2x2;
                debug_assert!(p0 != NONE && p1 != NONE && p0 != p1);

                if p0 != j {
                    swap_active_front(
                        j,
                        p0,
                        p_start,
                        j,
                        m_f,
                        &mut scratch.front,
                        &mut scratch.w_panel,
                        &mut scratch.front_rows,
                    );
                    if p1 == j {
                        p1 = p0;
                    }
                }

                if p1 != j + 1 {
                    swap_active_front(
                        j + 1,
                        p1,
                        p_start,
                        j,
                        m_f,
                        &mut scratch.front,
                        &mut scratch.w_panel,
                        &mut scratch.front_rows,
                    );
                }

                // Recompute the two swapped columns cleanly so conjugation is exact after any
                // double-swap sequence.
                compute_updated_col(
                    j,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_j,
                )?;
                compute_updated_col(
                    j + 1,
                    j,
                    p_start,
                    m_f,
                    &scratch.front,
                    &scratch.w_panel,
                    &mut scratch.col_r,
                )?;

                accept_panel_2x2(
                    j,
                    p_start,
                    m_f,
                    orig_perm,
                    &mut scratch.front,
                    &mut scratch.w_panel,
                    &scratch.col_j,
                    &scratch.col_r,
                    &scratch.front_rows,
                    &mut scratch.panel_pivs,
                )?;
                j += 2;
            }
        }

        flush_panel_and_update_schur(p_start, j, m_f, exec, allow_intra_par, scratch, out_fac)?;
        elim_count = j;
    }

    Ok(elim_count)
}

/// Parallel divide-and-conquer execution of lower-triangle vertical Schur strips `[c_start..c_end)`
/// across disjoint column slices of `f22_slice` (`rem × (c_end - c_start)`).
#[allow(clippy::too_many_arguments)]
fn schur_update_strips_par<T: KernelScalar>(
    c_start: usize,
    c_end: usize,
    rem: usize,
    p_w: usize,
    l21_full: MatrixView<'_, T>,
    w21_full: MatrixView<'_, T>,
    mut f22_slice: MatrixViewMut<'_, T>,
    strip_opts: GemmDispatchOptions,
    exec: Executor<'_>,
    gemm_buf: &mut MemBuffer,
) -> Result<(), SolveError> {
    let width = c_end - c_start;

    if exec.lanes() > 1 && width > SCHUR_STRIP_WIDTH {
        // Choose a strip boundary `c_mid` splitting trapezoidal strip FLOP area roughly in half.
        let n_strips = width.div_ceil(SCHUR_STRIP_WIDTH);
        let mut total_area = 0usize;
        for s in 0..n_strips {
            let col0 = c_start + s * SCHUR_STRIP_WIDTH;
            let cw = SCHUR_STRIP_WIDTH.min(c_end - col0);
            total_area += (rem - col0) * cw;
        }

        let mut acc = 0usize;
        let mut best_rel = SCHUR_STRIP_WIDTH;
        let mut best_diff = usize::MAX;

        for s in 0..(n_strips - 1) {
            let col0 = c_start + s * SCHUR_STRIP_WIDTH;
            let cw = SCHUR_STRIP_WIDTH.min(c_end - col0);
            acc += (rem - col0) * cw;
            let right = total_area.saturating_sub(acc);
            let diff = acc.abs_diff(right);
            if diff < best_diff {
                best_diff = diff;
                best_rel = (s + 1) * SCHUR_STRIP_WIDTH;
            }
        }

        let c_mid = c_start + best_rel;
        let (f_left, f_right) = f22_slice.split_at_columns(best_rel)?;
        let mut right_buf = MemBuffer::new(StackReq::EMPTY);

        let (res_l, res_r) = exec.join(
            MemStack::new(&mut []),
            |el, _| {
                schur_update_strips_par(
                    c_start, c_mid, rem, p_w, l21_full, w21_full, f_left, strip_opts, el, gemm_buf,
                )
            },
            |er, _| {
                schur_update_strips_par(
                    c_mid,
                    c_end,
                    rem,
                    p_w,
                    l21_full,
                    w21_full,
                    f_right,
                    strip_opts,
                    er,
                    &mut right_buf,
                )
            },
        );
        res_l?;
        return res_r;
    }

    let max_rh = rem - c_start;
    let req = gemm_scratch_req::<T>(max_rh, p_w, SCHUR_STRIP_WIDTH.min(width), Executor::Seq);
    if !MemStack::new(gemm_buf).can_hold(req) {
        *gemm_buf = MemBuffer::new(req);
    }

    for rel0 in (0..width).step_by(SCHUR_STRIP_WIDTH) {
        let col0 = c_start + rel0;
        let cw = SCHUR_STRIP_WIDTH.min(width - rel0);
        let l_strip = l21_full.slice(col0..rem, 0..p_w)?;
        let w_strip = w21_full.slice(col0..col0 + cw, 0..p_w)?;
        let f_strip = f22_slice
            .reborrow()
            .into_slice(col0..rem, rel0..rel0 + cw)?;

        gemm_conj_with_options(
            l_strip,
            Conj::No,
            w_strip.transpose(),
            Conj::Yes,
            f_strip,
            Accum::Add,
            -T::ONE,
            exec,
            strip_opts,
            MemStack::new(gemm_buf),
        )?;
    }

    Ok(())
}

/// Remap emitted tree-coordinate `L` row indices into finalized BK elimination coordinates and
/// sort each column ascending, parallelizing across disjoint column slices when large.
#[allow(clippy::too_many_arguments)]
fn remap_and_sort_l_columns<T: KernelScalar>(
    col_start: usize,
    col_end: usize,
    l_col_ptrs: &[usize],
    src_rows: &[usize],
    src_vals: &[T],
    inv_order: &[usize],
    dst_rows: &mut [usize],
    dst_vals: &mut [T],
    exec: Executor<'_>,
) {
    let base_nnz = l_col_ptrs[col_start];
    let total_nnz = l_col_ptrs[col_end] - base_nnz;

    if exec.lanes() > 1 && col_end - col_start >= 64 && total_nnz >= 2 * MIN_PAR_SORT_NNZ {
        let target = base_nnz + total_nnz / 2;
        let mid = match l_col_ptrs[col_start..col_end].binary_search(&target) {
            Ok(rel) => col_start + rel,
            Err(rel) => col_start + rel,
        }
        .clamp(col_start + 1, col_end - 1);

        let split_nnz = l_col_ptrs[mid] - base_nnz;
        let (rows_l, rows_r) = dst_rows.split_at_mut(split_nnz);
        let (vals_l, vals_r) = dst_vals.split_at_mut(split_nnz);

        let _ = exec.join(
            MemStack::new(&mut []),
            |el, _| {
                remap_and_sort_l_columns(
                    col_start, mid, l_col_ptrs, src_rows, src_vals, inv_order, rows_l, vals_l, el,
                );
            },
            |er, _| {
                remap_and_sort_l_columns(
                    mid, col_end, l_col_ptrs, src_rows, src_vals, inv_order, rows_r, vals_r, er,
                );
            },
        );
        return;
    }

    let mut sort_buf: Vec<(usize, T)> = Vec::new();

    for j in col_start..col_end {
        let g_start = l_col_ptrs[j];
        let g_end = l_col_ptrs[j + 1];
        let len = g_end - g_start;

        if len == 0 {
            continue;
        }

        sort_buf.clear();
        for pos in g_start..g_end {
            let bk_r = inv_order[src_rows[pos]];
            debug_assert!(bk_r > j);
            sort_buf.push((bk_r, src_vals[pos]));
        }

        sort_buf.sort_unstable_by_key(|&(row, _)| row);

        let loc_start = g_start - base_nnz;
        for (offset, &(row, val)) in sort_buf.iter().enumerate() {
            dst_rows[loc_start + offset] = row;
            dst_vals[loc_start + offset] = val;
        }
    }
}
