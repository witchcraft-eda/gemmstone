# Phase-3 Numerical Soundness Proofs: Incremental Cholesky Updates/Downdates, Indefinite KKT `LDLᵀ`, and Complex-Symmetric (`A = Aᵀ`) Solvers

This note documents the backward-stability theorems, atomicity invariants, spectral preconditioner bounds, and complex-symmetric breakdown guards implemented in Sprint `GM14` across `gemmstone-dense` and `gemmstone-sparse` (both `#![forbid(unsafe_code)]`).

---

## 1. $O(N^2)$ Incremental Dense Cholesky Append, Rank-1 Update & Downdate (`gemmstone-dense/src/cholesky.rs`)

### 1.1 Block Row/Column Append (`append_rows_in_place`)
Given an existing Cholesky factorization $A_{11} = L_{11} L_{11}^H \in \mathbb{F}^{n \times n}$ ($L_{11}$ lower triangular with real positive diagonal) and an augmented Hermitian block matrix
$$A = \begin{bmatrix} A_{11} & A_{21}^H \\ A_{21} & A_{22} \end{bmatrix} \in \mathbb{F}^{(n+k) \times (n+k)},$$
the unique lower Cholesky factor $L = \begin{bmatrix} L_{11} & 0 \\ L_{21} & L_{22} \end{bmatrix}$ satisfies:
$$L_{21} L_{11}^H = A_{21}, \qquad L_{22} L_{22}^H = S := A_{22} - L_{21} L_{21}^H.$$
- **Complexity:** Solving $L_{21} L_{11}^H = A_{21}$ via `trsm` costs $k n^2$ flops, forming $S = A_{22} - L_{21} L_{21}^H$ costs $k^2 n$ flops, and factoring $S$ costs $\frac{1}{3} k^3$ flops—yielding $O(k n^2)$ vs. $O((n+k)^3/3)$ for full re-factorization ($> 20\times$–$100\times$ speedup at $n = 1000, k = 1$).
- **Backward Stability & Atomicity:** By standard triangular-solve and `herk` error analysis (Higham 2002, Ch. 8 & 10), the computed $\hat{L}_{21}, \hat{L}_{22}$ satisfy $\hat{L} \hat{L}^H = A + \Delta A$ with $|\Delta A| \le \gamma_{n+k} |\hat{L}| |\hat{L}^H|$. Because $S$ is factored **before** `self.factors` is resized, any non-positive-definite Schur complement returns `Err(SolveError::Numeric(NumericError::NotPositiveDefinite { pivot: n + j }))` leaving the original $n \times n$ factor bit-for-bit intact.

### 1.2 Unitary Givens Rank-1 Update (`rank1_update`)
To update $L L^H + \alpha v v^H$ ($\alpha \ge 0$, $w = \sqrt{\alpha} v$) in $O(n^2)$:
At step $k = 0, \dots, n - 1$, let $r_k = \operatorname{hypot}(L_{kk}, |w_k|) > 0$, $c_k = L_{kk} / r_k \in (0, 1]$, and $s_k = w_k / r_k \in \mathbb{F}$ so $c_k^2 + |s_k|^2 = 1$. Updating row $i > k$ via the $2 \times 2$ unitary transformation
$$\begin{bmatrix} L'_{ik} & w'_i \end{bmatrix} = \begin{bmatrix} L_{ik} & w_i \end{bmatrix} \begin{bmatrix} c_k & -s_k \\ \bar{s}_k & c_k \end{bmatrix}$$
preserves the Hermitian outer-product sum identically:
$$L'_{ik} \overline{L'_{jk}} + w'_i \overline{w'_j} = (c_k^2 + |s_k|^2)(L_{ik} \overline{L_{jk}} + w_i \overline{w_j}) = L_{ik} \overline{L_{jk}} + w_i \overline{w_j},$$
while setting $L'_{kk} = r_k \in \mathbb{R}_{>0}$ and annihilating $w'_k = 0$. Since every step applies an exact unitary $2 \times 2$ rotation, the update is unconditionally normwise backward stable: $\|\hat{L}_{\mathrm{new}} \hat{L}_{\mathrm{new}}^H - (L L^H + \alpha v v^H)\|_F \le c n u (\|L\|_F^2 + \alpha \|v\|_2^2)$.

### 1.3 Backward Orthogonal-Givens Rank-1 Downdate (`rank1_downdate`)
A naive forward hyperbolic rotation $L'_{ik} = (L_{ik} - \bar{s}_k w_i)/c_k$ suffers unbounded error amplification as $c_k \to 0$. `gemmstone-dense` instead implements the **LINPACK `dchdd` / Stewart (1979) / Bojanczyk–Brent–van Dooren–de Hoog (1987) backward orthogonal Givens downdate**:
1. Solve $L p = w := \sqrt{\alpha} v$ in $O(n^2)$ without mutating $L$.
2. **Exact Positive-Definiteness Criterion:**
   $$L L^H - w w^H = L (I - p p^H) L^H \succ 0 \iff \|p\|_2^2 < 1.$$
   Setting $\rho^2 = 1 - \|p\|_2^2$, if $\rho^2 \le 0$ (and no optional jitter floor is configured), the routine immediately returns `Err(NotPositiveDefinite)` leaving $L$ untouched.
3. Compute exact backward prefix norms $\alpha_n = \rho$, $\alpha_k = \operatorname{hypot}(\alpha_{k+1}, |p_k|)$ for $k = n - 1, \dots, 0$ (so $\alpha_0 = 1$).
4. Initialize $z = 0 \in \mathbb{F}^n$. For $k = n - 1$ down to $0$, form **strictly orthogonal** Givens parameters $c_k = \alpha_{k+1} / \alpha_k \in (0, 1]$ and $s_k = p_k / \alpha_k$ ($c_k^2 + |s_k|^2 = 1$), and update for $i = k, \dots, n - 1$:
   $$L'_{ik} = c_k L_{ik} - \bar{s}_k z_i, \qquad z'_i = s_k L_{ik} + c_k z_i.$$
- **Theorem (Stewart 1979; Björck–Park–Eldén 1994):** Because $L$ is lower triangular, $z_k = 0$ when column $k$ is processed, guaranteeing $L'_{kk} = c_k L_{kk} \in \mathbb{R}_{>0}$ automatically. Every step uses orthogonal rotations with bounded multipliers $|c_k|, |s_k| \le 1$, eliminating the hyperbolic $1/c_k$ blow-up and yielding backward error
  $$\|\hat{L}' \hat{L}'^H + w w^H - L L^H\|_F \le c n u \|L\|_F^2$$
  whenever $1 - \|p\|_2^2$ is well above machine epsilon.

---

## 2. Sparse Symmetric Indefinite Bunch–Kaufman `LDLᵀ` & Saddle-Point KKT Preconditioners (`gemmstone-sparse/src/kkt.rs`, `cholesky/`)

### 2.1 Sparse Bunch–Kaufman $1 \times 1$ / $2 \times 2$ Threshold Pivoting
For symmetric/Hermitian indefinite KKT matrices
$$\mathcal{K} = \begin{bmatrix} H & J^H \\ J & -C \end{bmatrix}, \qquad H = H^H,\; C = C^H \succeq 0,$$
where the lower-right block $-C$ may be identically zero (exact equality constraints), plain $1 \times 1$ `LDLᵀ` breaks down immediately on zero diagonals. `SparseLdlt` and `SparseKktSolver` use Bunch–Kaufman threshold symmetric pivoting ($\alpha_{\mathrm{BK}} = (1 + \sqrt{17})/8 \approx 0.6404$):
- At column $k$, let $\omega_1 = \max_{i > k} |a_{ik}|$ attained at row $r$ and $\omega_r = \max_{j \ne r} |a_{jr}|$.
- Choose $1 \times 1$ pivot at $k$ if $|a_{kk}| \ge \alpha_{\mathrm{BK}} \omega_1$, or $1 \times 1$ pivot at $r$ if $|a_{rr}| \ge \alpha_{\mathrm{BK}} \omega_r$ and $|a_{kk}| \omega_r \ge \alpha_{\mathrm{BK}} \omega_1^2$; otherwise take the $2 \times 2$ block $\begin{bmatrix} a_{kk} & a_{rk}^* \\ a_{rk} & a_{rr} \end{bmatrix}$ whose determinant satisfies $|a_{kk} a_{rr} - |a_{rk}|^2| \ge (1 - \alpha_{\mathrm{BK}}^2) \omega_1^2 > 0$ (guaranteed nonsingular and strictly indefinite with inertia $(1, 1, 0)$ whenever $a_{kk} a_{rr} \le 0$!).
- **Growth Factor Bound (Bunch & Kaufman 1977):** Element growth per step is bounded by $\le 2.57$ (matching partial-pivoted LU's factor of $2$), yielding $O(n \varepsilon)$ backward stability while preserving symmetry and exact Sylvester inertia $(n_+, n_-, n_0)$ directly from the signs of the $1 \times 1$ pivots and eigenvalues of each $2 \times 2$ block.

### 2.2 Spectral Clustering of Saddle-Point KKT Preconditioners
1. **Block-Diagonal HPD Preconditioner (`KktBlockDiagPreconditioner`, Murphy–Golub–Wathen 2000):**
   $$\mathcal{P}_{\mathrm{BD}} = \begin{bmatrix} \hat{H} & 0 \\ 0 & \hat{S} \end{bmatrix} \succ 0, \qquad \hat{S} = C + J \operatorname{diag}(|\operatorname{Re}(H_{ii})|)^{-1} J^H.$$
   When $\hat{H} = H$ and $\hat{S} = C + J H^{-1} J^H$ with $C = 0$, the preconditioned operator $\mathcal{P}_{\mathrm{BD}}^{-1} \mathcal{K}$ has **at most 3 distinct eigenvalues** $\{1, \frac{1 + \sqrt{5}}{2}, \frac{1 - \sqrt{5}}{2}\}$, guaranteeing rapid `Minres` convergence with preserved symmetry.
2. **Block-Triangular Preconditioner (`KktBlockTriangularPreconditioner`, Elman–Silvester–Wathen):**
   $$\mathcal{P}_{\mathrm{BT}} = \begin{bmatrix} \hat{H} & 0 \\ J & -\hat{S} \end{bmatrix}.$$
   With exact $\hat{H}, \hat{S}$, $\mathcal{P}_{\mathrm{BT}}^{-1} \mathcal{K} = \begin{bmatrix} I & H^{-1} J^H \\ 0 & I \end{bmatrix}$ has **all eigenvalues equal to $1$** with minimal polynomial degree $2$ (exact GMRES termination in $2$ iterations; with diagonal-inverse $\hat{S}$, rapid $O(1)$–$20$ iteration convergence).
3. **Indefinite Constraint Preconditioner (`KktConstraintPreconditioner`, Keller–Gould–Wathen 2000):**
   $$\mathcal{P}_{\mathrm{C}} = \begin{bmatrix} G & J^H \\ J & -C \end{bmatrix}, \qquad G = \operatorname{diag}(H).$$
   Every Krylov iterate satisfies the exact linearized constraint subspace $J x = g$ when $C = 0$, clustering all $2m$ constraint eigenvalues identically at $\lambda = 1$ and leaving only the projected Hessian eigenvalues on $\ker(J)$.

---

## 3. Complex-Symmetric (`A = Aᵀ`, Non-Hermitian) `LDLᵀ` & Breakdown Guards (`complex_symmetric.rs`)

### 3.1 Memory & FLOP Halving Over Unsymmetric Complex `LU`
Reciprocal RF networks ($Y(\omega) = G + j \omega C + (j \omega L)^{-1}$) and 3D-EM BEM/FEM impedance matrices satisfy $A = A^T$ with $A \ne A^H$. Factoring
$$P A P^T = L D L^T$$
without complex conjugation stores **only the lower triangle $L$** plus the block-diagonal symmetric factor $D$:
- **Storage:** $\operatorname{nnz}(L) \approx \frac{1}{2} \operatorname{nnz}(L_{\mathrm{LU}} + U_{\mathrm{LU}})$ (`~2×` lower memory).
- **FLOPs:** Supernodal trailing updates $A_t \leftarrow A_t - L_{s1} D_{ss} L_{s2}^T$ use unconjugated BLAS-3 `gemm_conj(..., Conj::No, ..., Conj::No, ...)` only on the lower triangle, halving factorization FLOPs relative to general complex `SparseLu`.
- **Transpose & Adjoint Reuse:**
  - `NoTrans` and `Trans` are identical ($A^T = A$).
  - `ConjTrans` solves $A^H x = \overline{A} x = b \iff A \overline{x} = \overline{b}$ by conjugating the right-hand side in place, applying the existing $P^T L^{-T} D^{-1} L^{-1} P$ solve, and conjugating the result in place with **zero extra memory or refactorization**.

### 3.2 Complex-Symmetric Breakdown Guard (Takagi / Non-Conjugated $2 \times 2$ Singularity)
Unlike Hermitian matrices where $d_1 d_2 - |e|^2 \le -|e|^2 < 0$ whenever $d_1 = d_2 = 0, e \ne 0$, a complex-symmetric $2 \times 2$ block $\begin{bmatrix} d_1 & e \\ e & d_2 \end{bmatrix}$ has determinant
$$\det(D_2) = d_1 d_2 - e^2,$$
which can **vanish identically** even when all entries are $O(1)$ (for example $d_1 = 1, d_2 = -1, e = i \implies d_1 d_2 - e^2 = -1 - (-1) = 0$). Likewise, an isotropic nonzero complex vector $u = [1, i]^T$ satisfies $u^T u = 0$.

Both dense `ComplexSymmetricLdlt` and sparse `SparseComplexSymmetricLdlt` enforce an explicit **complex-symmetric pivot-determinant guard**:
1. In the static supernodal $1 \times 1$ fast path, any diagonal pivot satisfying $|d_k| \le \tau_{\mathrm{piv}} \max_i |a_{ik}|$ triggers an immediate switch to dynamic Bunch–Kaufman $1 \times 1$ / $2 \times 2$ complex-symmetric pivoting (leaving no partially corrupted supernodes).
2. In Bunch–Kaufman / Rook $2 \times 2$ selection, a candidate pair $(k, r)$ is accepted **only if**
   $$|d_k d_r - e_{kr}^2| > \tau_{\det} \max(|d_k|, |d_r|, |e_{kr}|)^2.$$
   If a complex-symmetric cancellation trap occurs ($d_k d_r - e_{kr}^2 \approx 0$), the pivot search rejects the degenerate $2 \times 2$ pair and selects either a valid $1 \times 1$ pivot ($|d_k|$ or $|d_r| \ge \tau_{\mathrm{piv}} \omega$) or scans remaining trailing candidates for a non-singular $2 \times 2$ block before declaring `SolveError::Numeric(NumericError::Singular { pivot })`.
3. Every $2 \times 2$ complex-symmetric inverse uses scaled Smith/Kahan division (`checked_div_field`) to prevent intermediate overflow/underflow, certifying $O(n \varepsilon)$ backward error even on lossless resonant LC tanks and complex-symmetric breakdown traps.
