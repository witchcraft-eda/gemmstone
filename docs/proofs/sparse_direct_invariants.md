# Sparse Direct Solver Invariants & Soundness Proofs

This note documents the graph-theoretic, numerical, and zero-allocation invariants enforced across `gemmstone-sparse` (`#![forbid(unsafe_code)]`).

---

## 1. BTF / Dulmage–Mendelsohn Soundness (`lu/btf.rs`)

Given a square $n \times n$ sparsity pattern $A$ (CSC), `btf_decompose` executes two stages:
1. **Maximum Transversal (`max_transversal`):** Finds a maximum-cardinality column-to-row matching $\pi$ via Duff's cheap greedy pass followed by augmenting-path DFS.
   - *Hall / Frobenius–König invariant:* `structural_rank == n` if and only if $A$ has a zero-free diagonal permutation $P_0 A$; otherwise $A$ is **structurally singular** for all numerical values, and `SymbolicLu::analyze` rejects it deterministically with `SolveError::Numeric(NumericError::Singular)` while reporting `unmatched_rows` and `unmatched_cols`.
2. **Iterative Tarjan Strongly Connected Components (SCC):** Constructs the directed graph $G = (V, E)$ on permuted matrix $B = P_0 A$ with edges $i \to j$ whenever $B_{ij} \ne 0$, and computes SCCs in reverse topological order.
   - *Block Upper Triangular invariant:* Permuting rows and columns symmetrically by the SCC order yields $P A Q$ with diagonal blocks $B_{bb}$ ($b = 0, \dots, K-1$) and **exact structural zeros** strictly below the block diagonal ($B_{ab} = 0$ for all $a > b$).
   - *Equivalence:* Every nonsingular block $B_{bb}$ can be ordered (AMD/COLAMD/RCM/Nested Dissection) and factored independently; `1 × 1` singletons (`num_singletons`) reduce to exact scalar division without LU fill-in; and off-diagonal blocks participate only in block backward substitution $x_a = B_{aa}^{-1}\!\left(b_a - \sum_{c > a} B_{ac} x_c\right)$.

---

## 2. MC64 Maximum-Product Weighted Transversal Scaling (`lu/btf.rs::max_product_transversal`)

When value-aware analysis (`SymbolicLu::analyze_matrix`) is invoked, `max_product_transversal` implements Duff–Koster `MC64` (JOB=5) shortest augmenting paths over transformed nonnegative edge weights:
$$c_{ij} = \log\!\left(\frac{c_j^{\max}}{|A_{ij}|}\right) \ge 0, \qquad c_j^{\max} = \max_i |A_{ij}| > 0.$$

**Linear-programming duality invariant:**
Maintaining dual potentials $(u_i, v_j)$ satisfying reduced-cost nonnegativity $c_{ij} - u_i - v_j \ge 0$ for all $(i, j)$ with equality on matched pairs $(i, \pi(i))$, exponentiating back via `scale_pow2` / $\exp$ yields positive diagonal scaling factors $(r_i, s_j)$:
$$r_i = \exp(u_i), \qquad s_j = \frac{\exp(v_j)}{c_j^{\max}},$$
satisfying:
1. $|r_i A_{ij} s_j| \le 1 + O(\varepsilon)$ for every matrix entry $(i, j)$, and
2. $|r_i A_{i,\pi(i)} s_{\pi(i)}| = 1 + O(\varepsilon)$ on every matched diagonal entry when `structural_rank == n`.

This places maximal-product entries on the diagonal before BTF/AMD ordering, preventing small-pivot blowup on unsymmetric circuit (MNA) and fluid-flow matrices.

---

## 3. Gilbert–Peierls Reachability & Zero-Allocation `SparseLu::refactor` (`lu/numeric.rs`, `lu/plan.rs`)

### 3.1 Left-Looking Gilbert–Peierls DFS Reachability
During column-$k$ factorization of a BTF block, solving the sparse lower-triangular system $L_{0..k, 0..k} x = a_k$ requires visiting only the vertices reachable from $\mathcal{S}(a_k) = \{i : a_{ik} \ne 0\}$ in the directed graph $G(L^T)$ (`j -> i` iff $L_{ij} \ne 0$).
- **Invariant (Gilbert–Peierls, *SIAM J. Matrix Anal. Appl.* 9(1), 1988):** An iterative post-order DFS from $\mathcal{S}(a_k)$ produces a topological ordering of the exact nonzero pattern $\mathcal{S}(x) = \operatorname{Reach}_{G(L^T)}(\mathcal{S}(a_k))$ in $O(\mathrm{flops}(x))$ time, independent of $n$.
- Partial pivoting selects the largest-magnitude entry in the active column subject to `pivot_tolerance` (default `0.01`, preferring the diagonal if $|x_k| \ge \tau \max_{i \ge k} |x_i|$ to preserve sparsity).

### 3.2 Zero-Allocation `refactor` & Pivot-Stability Guard
In nonlinear Newton-Raphson loops (`SparseLu::refactor` / `SparseLuWorkspace::factor`), the sparsity pattern and pivot permutation $(P, Q)$ from the prior factorization are locked:
- **Fast path (`RefactorStatus::Reused`):** Walks the existing CSC factor slots of $(L, U)$ in place using only `MemStack` scratch (`refactor_scratch_req`) with **zero heap allocations**.
- **Stability guard (`refactor_pivot_tolerance`, default `1e-12`):** At each column $k$, if the locked diagonal pivot satisfies
  $$|u_{kk}| < \max\!\left(\text{refactor\_pivot\_tolerance} \cdot \max_{i \ge k} |x_i|,\; \text{min\_pivot\_abs}\right)$$
  or is non-finite, the fast path aborts cleanly before corrupting caller outputs and triggers a full partial-pivoting refactorization (`RefactorStatus::Repivoted`), preserving $O(n \varepsilon)$ backward error even across operating-point regime switches.
- **Direct slot gathering (`PatternSlots`):** Maps device-stamped arenas directly into CSC value order with validated bounds (`0..arena.len()`), eliminating intermediate CSC rebuild copies.

---

## 4. Supernodal Elimination-Tree Amalgamation (`cholesky/symbolic.rs`, `cholesky/numeric.rs`)

### 4.1 Elimination Tree & Exact Lower-Factor Pattern
For a symmetric/Hermitian matrix $A$ with fill-reducing permutation $P$ (AMD, RCM, or Nested Dissection):
- The elimination tree parent is $\mathrm{parent}(j) = \min\{i > j : L_{ij} \ne 0\}$ (computed in $O(\mathrm{nnz}(A) \alpha(n))$ time via path compression).
- Post-ordering the elimination tree places every subtree on a contiguous column range `[start..end)`.
- Exact CSC column counts and row indices of $L$ are computed once in `SymbolicCholesky::analyze`.

### 4.2 Relaxed Supernode Amalgamation (Ashcraft–Grimes / CHOLMOD)
Fundamental supernodes group consecutive post-ordered columns $(j, j+1)$ whenever $\mathrm{parent}(j) = j+1$ and $\mathcal{S}(L_{:,j}) \setminus \{j\} = \mathcal{S}(L_{:,j+1})$ (zero fill-in). To expose dense Level-3 BLAS panels on 2D/3D PDE and structural meshes, `amalgamate_supernodes` merges parent/child supernodes up to `MAX_SUPERNODE_WIDTH = 64` using CHOLMOD-style tiered zero-fill tolerances (`RELAX_WIDTH_SMALL = 4`, `RELAX_WIDTH_MED = 16`, `RELAX_WIDTH_LARGE = 48` with relaxed explicit-zero ratios `0.80 / 0.15 / 0.05`, guarded by `total_l_nnz > 2 * n`).

**Soundness invariants:**
1. **Structural superset:** Every amalgamated supernode row set $\mathcal{R}_s$ is a superset of the union of the exact simplicial row sets of its constituent columns (`col_start..col_end`). Stored explicit zeros preserve exact arithmetic equivalence to simplicial Cholesky.
2. **Automatic dispatch threshold:** Supernodal BLAS-3 kernels (`herk` + `gemm_conj` + `potrf` + `trsm`) activate only when `n >= 16` and `avg_supernode_width >= 3.0`; tree-like or tiny graphs retain the low-overhead simplicial path.
3. **Lock-free parallel tree execution:** `SnodeParallelPlan` decomposes the post-ordered supernode tree into disjoint subtree ranges `[s_start..s_mid)` and `[s_mid..s_sep)` executed concurrently via `Executor::join` + `MemStack` lane fission (`MAX_ETREE_PARALLEL_DEPTH = 4`, up to 16 parallel leaf subtrees) with **zero mutexes** and **zero allocations** in `refactor`.
4. **`SparseLdlt` automatic $2 \times 2$ Bunch–Kaufman fallback:** On positive-definite or quasi-definite supernodes, static $1 \times 1$ $L D L^H$ block updates execute in BLAS-3; whenever a diagonal pivot fails threshold stability (e.g. zero-diagonal KKT saddle-point or indefinite Helmholtz systems), `SparseLdlt` seamlessly transitions to $1 \times 1$ / $2 \times 2$ Hermitian Bunch–Kaufman pivoting, preserving exact Sylvester inertia `(pos, neg, zero)` and $O(n \varepsilon)$ backward error.

---

## 5. Blocked Compact-WY Frontal `SparseQr` (`qr.rs`)

Given $A \in \mathbb{F}^{m \times n}$ ($m \ge n$, real or complex):
1. **Symbolic analysis (`SymbolicSparseQr::analyze`):** Orders columns via `COLAMD`, constructs the column elimination tree of $A^T A$ in $O(\mathrm{nnz}(A))$ time (without forming $A^T A$ explicitly!), post-orders the tree, and amalgamates contiguous pivot columns into supernodal column fronts (`MAX_FRONT_PIVOTS = 64`, `RELAX_SUBTREE_SIZE = 8`, `RELAX_CHAIN_MAX_WIDTH = 8`).
2. **Frontal Householder QR with Compact-WY (`QR_FRONT_BLOCK = 32`):** Each front assembles its original matrix rows plus compressed child contribution blocks into a dense front buffer, reflects pivot columns via Compact-WY Level-3 `gemm_conj` updates (for panels $\ge 4$, trailing cols $\ge 8$, rows $\ge 8$), stores the resulting rows of $R$ directly in flat CSR, zeros the reflector tails before propagating the remaining active rows as the parent's contribution block, and packs $(V, \tau)$ for implicit $Q^H$ application.

**Algebraic & numerical invariants:**
- **Orthogonality without forming $Q$:** Because every frontal update is an exact product of unitary Householder reflectors, $R$ satisfies
  $$R^H R = P^T A^H A P + O(\varepsilon \|A\|_F^2),$$
  and applying stored frontal reflectors to any RHS $b$ (single or multi-RHS via `solve_multi_rhs`) yields the exact least-squares normal-equation optimality $\|A^H (A x - b)\|_2 \le O(\varepsilon \|A\|_1 (\|r\|_2 + \|A\|_1 \|x\|_2 + \|b\|_2))$.
- **Rank detection:** Column $k$ is classified as numerically rank-deficient when $|R_{kk}| \le \tau_k$, where $\tau_k = \text{rank\_tolerance}$ if explicitly provided, else $\varepsilon \cdot m_{\text{nz}} \cdot \|A_{:,k}\|_\infty$. Default `SparseQr::factor` returns `NumericError::RankDeficient`; `SparseQrOptions::rank_revealing()` succeeds so `rank()`, `is_full_rank()`, and `r_factor()` can be inspected.
- **Zero-allocation warm refactorization:** `SparseQrWorkspace::factor_with_symbolic_options` reuses all pre-sized frontal, reflector, and `R`-value buffers with **zero heap allocations** across repeated numeric updates on a fixed sparsity pattern.

---

## 6. `BatchRefactorTape` Lockstep Equivalence (`lu/batch_tape.rs`)

`BatchRefactorTape` compiles a fixed nominal factorization $P A Q = L U$ into flat `#[repr(C)]` `u32` bytecode streams (`TapeDivOp`, `TapeFmaOp`, `TapeTriOp`) indexed over compacted structural + fill-in slots `0..num_slots`.

**Equivalence & safety invariants:**
1. **Exact operation equivalence:** Every step $k \in [0, n)$ executes the identical sequence of multiplier divisions $L_{ik} = a_{ik} / U_{kk}$ (`div_ops[div_ptr[k]..div_ptr[k+1]]`) and Schur-complement updates $a_{ij} \leftarrow a_{ij} - L_{ik} U_{kj}$ (`fma_ops[fma_ptr[k]..fma_ptr[k+1]]`) as pivoted sparse LU with locked permutations $(P, Q)$. Structural nonzeros of $A$ (including explicit zeros in the nominal matrix) are retained in the slot map so dynamically nonzero entries in any batch lane never drop out.
2. **Lockstep SoA layout & divergence detection:** Batch lanes are laid out in Structure-of-Arrays (`slots[slot * stride + lane]`, L1 cache-line slab width `SOA_SLAB_WIDTH = 16` `f64` lanes = 128 bytes). At every step $k$, every lane checks $|U_{kk}^{(\ell)}| < \text{min\_pivot}$ (default `DEFAULT_TAPE_MIN_PIVOT = 1e-18`) or non-finiteness; failing lanes are flagged in a status bitmask and routed cleanly to full-pivoting fallback without corrupting neighboring lanes.
3. **Deterministic CPU/GPU parity:** Because the bytecode records are plain `#[repr(C)]` `u32` structs, `gemmstone-metal::BatchedTapedLu` uploads the identical streams to Metal buffers, guaranteeing bit-equivalent structural execution between CPU SoA and Apple GPU batches.

---

## 7. Empirical Verification Cross-Check

All sparse direct invariants are continuously verified on **81 upstream SuiteSparse matrices** (`KLU/Matrix`, `CXSparse/Matrix`, `SPQR/Matrix`, `LDL/Matrix`) plus 3D `12 × 12 × 12` PDE meshes, KKT saddle-point systems, zero-diagonal `2 × 2` Bunch–Kaufman systems, and complex indefinite Helmholtz systems via `tools/gemmstone-oss-suites/run.sh sparse` (`0` failures), alongside dedicated zero-allocation tests in `crates/gemmstone-sparse/tests/eda_newton_allocations.rs`.
