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
    let est_nnz = symbolic.l_nnz().saturating_add(n);
    let mut fac = SubtreeFactor::<T>::with_capacity(n, est_nnz);
    let mut scratch = FrontScratch::<T>::new();

    let _root_contribs = factor_children_slice(
        &tree.roots,
        SubtreeCtx {
            tree: &tree,
            lower_a: &lower_a,
            orig_perm: &orig_perm,
        },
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
        RemapSource {
            l_col_ptrs: &bk.l_col_ptrs,
            src_rows: &fac.l_rows,
            src_vals: &fac.l_vals,
            inv_order: &inv_order,
        },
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

mod front;

use front::{RemapSource, SubtreeCtx, factor_children_slice, remap_and_sort_l_columns};
