# Phase-2+ Numerical Soundness Proofs: Low-Rank $\mathcal{H}$-Matrices, Dense-Node Schur Splitting, Passivity-Preserving MOR, `GCRO-DR`, Woodbury Updates, 3-Precision GMRES-IR, and Rump Verified Enclosures

This note documents the mathematical invariants, error bounds, passivity proofs, and certification theorems underlying the Phase-2+ (`GM07`–`GM11`) extensions across `gemmstone-lowrank`, `gemmstone-dense`, `gemmstone-sparse`, `gemmstone-krylov`, `gemmstone-kernels`, `gemmstone-metal`, and `gemmstone-tensor`. Every algorithmic crate enforces `#![forbid(unsafe_code)]`; `unsafe` remains strictly quarantined to `gemmstone-kernels` (`SME2` `FMOPA`/`BFMOPA`), `gemmstone-metal` (`MetalFlight`, frontal BLAS-3), and `gemmstone-hip` with `#![deny(unsafe_op_in_unsafe_fn)]` and explicit `// SAFETY:` invariants.

---

## 1. Randomized Low-Rank, $\mathcal{H}$-Matrix `ACA+`, and `HSS` Compression (`gemmstone-lowrank`)

### 1.1 Randomized Range Finder & `rsvd` (`rsvd.rs`)
For $A \in \mathbb{F}^{m \times n}$, target rank $k$, oversampling $p \ge 4$, and $q$ subspace power iterations with QR orthonormalization at every pass (Halko–Martinsson–Tropp 2011, Algorithm 4.4):
$$Y_0 = A \Omega,\qquad Q_0 = \operatorname{qr}(Y_0),\qquad Z_j = \operatorname{qr}(A^H Q_{j-1}),\qquad Q_j = \operatorname{qr}(A Z_j).$$
Orthonormalizing between every $A$ and $A^H$ multiplication eliminates the $u \sigma_1^{2q}$ loss of small singular directions that would occur with unstabilized $(A A^H)^q A \Omega$. Letting $B = Q_q^H A = \tilde{U} \Sigma V^H$, the randomized approximation $\hat{A}_k = (Q_q \tilde{U}_k) \Sigma_k V_k^H$ satisfies the expected spectral error bound:
$$\mathbb{E}\!\left[\|A - \hat{A}_k\|_2\right] \le \left[1 + \sqrt{\frac{k}{p - 1}} + \frac{e \sqrt{k + p}}{p} \sqrt{\min(m, n) - k}\right]^{\frac{1}{2q + 1}} \sigma_{k + 1}(A).$$
For $q = 2$, the factor scales as $O(\min(m,n)^{1/10})$, driving $\hat{A}_k$ rapidly toward the Eckart–Young optimum $\sigma_{k+1}(A)$.

### 1.2 Shifted Stabilized Nyström SPD Approximation (`nystrom.rs`)
For Hermitian positive semi-definite $A = A^H \succeq 0$ and orthonormal sketch $\Omega \in \mathbb{F}^{n \times \ell}$ (Tropp–Yurtsever–Udell–Cevher 2017):
$$Y = A \Omega,\qquad \nu = \varepsilon \|Y\|_F,\qquad Y_\nu = Y + \nu \Omega,\qquad B = \Omega^H Y_\nu = C C^H,\qquad Z = Y_\nu C^{-H}.$$
Computing thin SVD $Z = U \hat{\Sigma} V^H$ and setting $\Lambda = \max(0, \hat{\Sigma}^2 - \nu I)$ yields the guaranteed Hermitian PSD rank-$\ell$ approximation $A_{\mathrm{nys}} = U \Lambda U^H \succeq 0$ without forming $A^2$. The damped Nyström preconditioner $(A_{\mathrm{nys}} + \mu I)^{-1}$ for $\mu > 0$ evaluates in $O(n \ell)$ via the exact Woodbury identity:
$$(U \Lambda U^H + \mu I)^{-1} = \mu^{-1} \left(I - U \operatorname{diag}\!\left(\frac{\lambda_i}{\lambda_i + \mu}\right) U^H\right) \succ 0.$$

### 1.3 Partially-Pivoted `ACA+`, Admissibility, and $\mathcal{H}$-LU (`aca.rs`, `hmatrix.rs`, `hss.rs`)
On an asymptotically smooth kernel $K(x, y)$ (e.g. Laplace $1/\|x - y\|$ or Helmholtz $e^{ikr}/r$) partitioned by a geometric cluster tree $(T_I, T_J)$ under strong admissibility:
$$\min\!\left(\operatorname{diam}(t), \operatorname{diam}(s)\right) \le \eta \, \operatorname{dist}(t, s),$$
the block $A|_{t \times s}$ admits exponential singular-value decay $\sigma_{r+1} \le C \left(\frac{\eta}{1 + \eta}\right)^r \|A|_{t \times s}\|_2$.

- **`ACA+` soundness:** Standard partially-pivoted ACA can terminate prematurely when the active pivot row vanishes identically even though nonzero blocks remain elsewhere. `aca_plus` maintains an auxiliary reference row and reference column outside the previously selected pivot set; convergence is declared only when BOTH the current cross norm satisfies $\|u_k\|_2 \|v_k\|_2 \le \varepsilon_{\mathrm{aca}} \|R_k\|_F$ AND the reference cross residual falls below $\varepsilon_{\mathrm{aca}} \|R_k\|_F$. Post-assembly thin-QR + $r \times r$ SVD recompression eliminates redundant cross directions while preserving $\|U V^H - \tilde{U}\tilde{V}^H\|_F \le \varepsilon_{\mathrm{trunc}} \|U V^H\|_F$.
- **$\mathcal{H}$-LU preconditioning:** Recursive $2 \times 2$ block elimination with formatted Schur truncation $S = A_{22} \ominus_{\varepsilon} (L_{21} U_{12})$ preserves the block-cluster hierarchy and produces a bounded-error approximate inverse $(L U)^{-1}$ usable both directly and as a zero-allocation `Preconditioner<T>` for `Gmres`/`BiCgStab`.
- **Nested `HSS` sweep:** Storing leaf bases $(D_t, U_t, V_t)$ and internal translation/generator matrices $(R_l, R_r, W_l, W_r, B_{lr}, B_{rl})$ yields exact $O(N r)$ matrix-vector products via one upward sweep ($g_t = W_l^H g_l + W_r^H g_r$) and one downward sweep ($f_l = R_l f_t + B_{lr} g_r$, $y_t = D_t x_t + U_t f_t$).

---

## 2. Matrix Functions & Algebraic Riccati Equations (`gemmstone-dense`)

### 2.1 Schur–Björck–Hammarling `sqrtm` & Inverse Scaling-and-Squaring `logm` (`matfun.rs`)
For square $A = Q T Q^H$ (real quasi-upper-triangular or complex upper-triangular Schur form):
- **`sqrtm`:** Each $1 \times 1$ diagonal block takes the principal branch ($\operatorname{Re}(u_{ii}) > 0$; negative real $1 \times 1$ blocks return `SolveError::OutOfRange` for real `T`). Each canonical real $2 \times 2$ block $\begin{bmatrix} a & b \\ c & a \end{bmatrix}$ ($bc < 0$, $\mu = \sqrt{-bc}$, $r = \operatorname{hypot}(a, \mu)$) has exact real principal square root $\begin{bmatrix} \alpha & b/(2\alpha) \\ c/(2\alpha) & \alpha \end{bmatrix}$ with cancellation-free $\alpha = \sqrt{(r + a)/2}$ for $a \ge 0$ and $\alpha = \mu / \sqrt{2(r - a)}$ for $a < 0$. Off-diagonal blocks satisfy the non-singular Sylvester recursion $U_{ii} U_{ij} + U_{ij} U_{jj} = T_{ij} - \sum_{k=i+1}^{j-1} U_{ik} U_{kj}$ solved via complete pivoting.
- **`logm`:** Takes $s$ principal Schur square roots until $\|T_s - I\|_1 \le 0.15$, then evaluates the diagonal $[m/m]$ Padé approximant of $\log(I + X)$ ($X = T_s - I$) via its exact $m$-point Gauss–Legendre partial-fraction representation on $[0, 1]$ (Higham 2008, Theorem 11.1):
  $$r_m(X) = \sum_{j=1}^{m} w_j X (I + t_j X)^{-1}.$$
  Because $t_j \in (0, 1)$ and $\|X\|_1 \le 0.15$, every factor $I + t_j X$ is strictly diagonally dominant ($\kappa_1 \le \frac{1.15}{0.85} < 1.36$) and preserves the Schur block structure. With $m = 8$ (16th-order accuracy), the truncation error is bounded by $O(0.15^{17}) < 10^{-14} \cdot 0.15^3 \ll \varepsilon_{64}$. Rescaling $L = 2^s r_m(X)$ and overwriting exact $1 \times 1$ and $2 \times 2$ diagonal blocks from original $T$ eliminates phase/logarithm cancellation.

### 2.2 Van Dooren Deflated QZ Riccati Solvers (`solve_care`, `solve_dare`, `riccati.rs`)
Both continuous-time ($A^H X + X A - X B R^{-1} B^H X + Q = 0$) and discrete-time ($A^H X A - X - A^H X B (R + B^H X B)^{-1} B^H X A + Q = 0$) algebraic Riccati equations are formulated via Van Dooren's $(2n + m) \times (2n + m)$ extended pencil $(M, N)$:
- **CARE:** $M = \begin{bmatrix} A & 0 & B \\ -Q & -A^H & 0 \\ 0 & B^H & R \end{bmatrix}$, $N = \begin{bmatrix} I & 0 & 0 \\ 0 & I & 0 \\ 0 & 0 & 0 \end{bmatrix}$; stable deflating subspace $\operatorname{Re}(\alpha / \beta) < 0$ ($\beta > 0$).
- **DARE:** $M = \begin{bmatrix} A & 0 & B \\ -Q & I & 0 \\ 0 & 0 & R \end{bmatrix}$, $N = \begin{bmatrix} I & 0 & 0 \\ 0 & A^H & 0 \\ 0 & -B^H & 0 \end{bmatrix}$; stable deflating subspace $|\alpha| < \beta$ ($\beta > 0$).

Compressing out the trailing $m$ columns via orthogonal `Qr` of $\begin{bmatrix} B \\ 0 \\ R \end{bmatrix}$ eliminates $u$ **without inverting $R$ or $A$** (allowing exact singular $A$ in deadbeat/delay DARE systems). Exact power-of-two balancing (`QzOptions::balance(true)`) preserves generalized eigenvalues while `GeneralizedSchur::reorder` (`TGSEN`) moves the $n$ stable generalized eigenvalues to the leading $n \times n$ block. Un-balancing $Z_{:, 0..n}$ by exact column powers of two yields $\begin{bmatrix} X_1 \\ X_2 \end{bmatrix}$ spanning the stable invariant subspace; solving $X X_1 = X_2$, Hermitian-symmetrizing $X \leftarrow \frac{1}{2}(X + X^H)$, and applying monotone-guarded Newton–Kleinman (CARE) / Newton–Hewer (DARE) polish certifies residuals $< 10^{-12}$ (typically $10^{-14}$–$10^{-15}$).

---

## 3. Dense-Node Schur Separation, Multifrontal Task-DAG & Adjoint Solves (`gemmstone-sparse`)

### 3.1 Bordered Block-Diagonal Schur Complement (`schur_border.rs`)
Partitioning global high-degree hub nodes $B$ (`VDD`, `VSS`, global clock/bias buses) from sparse interior nodes $I$ yields:
$$P A P^T = \begin{bmatrix} A_{ii} & A_{ib} \\ A_{bi} & A_{bb} \end{bmatrix} = \begin{bmatrix} I & 0 \\ A_{bi} A_{ii}^{-1} & I \end{bmatrix} \begin{bmatrix} A_{ii} & 0 \\ 0 & S \end{bmatrix} \begin{bmatrix} I & A_{ii}^{-1} A_{ib} \\ 0 & I \end{bmatrix}, \qquad S = A_{bb} - A_{bi} A_{ii}^{-1} A_{ib}.$$
- **Exactness & Fill-In Bound:** Removing $|B| \ll n$ dense hub nodes prevents degree-$O(n)$ cliques from forming during AMD/COLAMD elimination of $A_{ii}$ (measuring `4.81×` fewer factor entries on coupled subcircuit + 8-hub PDN benchmarks) while preserving exact backward stability $O(n \varepsilon)$.
- **Zero-Overhead Adjoint / Transpose Reuse:** Taking the transpose and conjugate transpose of the block LDU factorization directly yields:
  $$(P A P^T)^H = \begin{bmatrix} I & A_{bi}^H A_{ii}^{-H} \\ 0 & I \end{bmatrix} \begin{bmatrix} A_{ii}^H & 0 \\ 0 & S^H \end{bmatrix} \begin{bmatrix} I & 0 \\ A_{ib}^H A_{ii}^{-H} & I \end{bmatrix},$$
  allowing `NoTrans`, `Trans`, and `ConjTrans` solves using the **exact same** interior `SparseLu` and dense $S$ factors with zero refactorization.

### 3.2 Multifrontal Elimination-Tree Isolation (`lu/numeric/etree_par.rs`, `cholesky/symbolic.rs`, `qr.rs`)
- In post-ordered elimination trees (fork depth up to $6$, i.e. $64$ independent leaf subtrees), disjoint subtrees $T_L = [\text{start}, \text{mid})$ and $T_R = [\text{mid}, \text{sep})$ satisfy $A_{ij} = 0$ whenever $i \in T_L, j \in T_R$ or $i \in T_R, j \in T_L$.
- For unsymmetric `SparseLu`, subtree tasks restrict threshold partial pivoting strictly to their own interior row index sets against the full-column maximum magnitude; if any column fails the interior pivot threshold, that block falls back cleanly to sequential unrestricted pivoting, guaranteeing identical $O(n \varepsilon)$ backward stability with zero data races under `#![forbid(unsafe_code)]`.
- For Hermitian `SparseCholesky`/`SparseLdlt` ($A = A^H$), `ConjTrans` solves $A^H x = A x = b$ identically to `NoTrans`, whereas bilinear `Trans` solves $A^T x = \overline{A} x = b \iff x = \overline{A^{-1} \overline{b}}$ via zero-allocation in-place conjugation.
- For `BatchRefactorTape` ($P A Q = L U$), `Trans` solves $Q U^T L^T P x = b$ and `ConjTrans` solves $Q U^H L^H P x = b$ by reversing the recorded $U$ and $L$ op streams in place with zero heap allocations.

---

## 4. Passivity-Preserving Model-Order Reduction: `PRIMA`, `SPRIM`, and `Loewner` (`gemmstone-sparse::mor`)

### 4.1 `PRIMA` Congruence Passivity Proof (`mor/prima.rs`)
Consider a passive linear RLC / MNA network $C \dot{x} + G x = B u$, $y = B^H x$ where:
$$G + G^H \succeq 0, \qquad C = C^H \succeq 0.$$
Let $V \in \mathbb{F}^{n \times q}$ be an orthonormal Block-Arnoldi basis ($V^H V = I_q$, enforced to $\|V^H V - I\|_F < 10^{-13}$ via DGKS reorthogonalization) for the single- or multi-point Krylov space $\operatorname{span}\{(G + s_k C)^{-1} C, (G + s_k C)^{-1} B\}$. The congruence-projected reduced matrices are $\tilde{G} = V^H G V$, $\tilde{C} = V^H C V$, $\tilde{B} = V^H B$.

**Theorem (Odabasioglu–Celik–Pileggi 1998):** For every $z \in \mathbb{C}^q$ and every $\operatorname{Re}(s) \ge 0$, setting $w = V z \in \mathbb{C}^n$:
$$z^H (\tilde{G} + \tilde{G}^H) z = w^H (G + G^H) w \ge 0, \qquad z^H \tilde{C} z = w^H C w \ge 0.$$
Hence $\tilde{H}(s) = \tilde{B}^H (\tilde{G} + s \tilde{C})^{-1} \tilde{B}$ is positive real on $\operatorname{Re}(s) > 0$: for any $u \in \mathbb{C}^p$, letting $z = (\tilde{G} + s \tilde{C})^{-1} \tilde{B} u$,
$$u^H \left(\tilde{H}(s) + \tilde{H}(s)^H\right) u = z^H (\tilde{G} + \tilde{G}^H) z + 2 \operatorname{Re}(s)\, z^H \tilde{C} z \ge 0.$$
Thus `PRIMA` unconditionally preserves passivity regardless of truncation order $q$ or shift selection $s_k \ge 0$.

### 4.2 `SPRIM` Block-Structure & Double Moment Matching (`mor/sprim.rs`)
Splitting the Krylov basis $V = \begin{bmatrix} V_1 \\ V_2 \end{bmatrix}$ according to the $2 \times 2$ MNA voltage/current partition and orthonormalizing $V_1 \to Q_1$, $V_2 \to Q_2$ separately yields $\tilde{V} = \operatorname{blkdiag}(Q_1, Q_2)$ with $\operatorname{colspan}(V) \subseteq \operatorname{colspan}(\tilde{V})$.
- **Passivity & Reciprocity:** Congruence with $\tilde{V}$ preserves $\tilde{G} + \tilde{G}^H \succeq 0$, block-diagonal $\tilde{C} = \operatorname{blkdiag}(\tilde{C}_{11}, \tilde{C}_{22}) \succeq 0$, and skew-symmetric coupling $\tilde{G}_{21} = Q_2^H (-G_{12}^T) Q_1 = -\tilde{G}_{12}^T$.
- **Double Moment Matching (Freund 2004):** Because $\operatorname{colspan}(\tilde{V})$ contains both the left and right Krylov subspaces generated by the $2 \times 2$ reciprocal structure, `SPRIM` matches **$2\lfloor q / p \rfloor$ block moments** around $s_0$—twice as many as `PRIMA` for the same Krylov order $q$.

### 4.3 Data-Driven Tangential Loewner Realization (`mor/loewner.rs`)
Given disjoint left and right frequency samples $\{(\mu_i, \ell_i, v_i)\}$ and $\{(\lambda_j, r_j, w_j)\}$ with $v_i^H = \ell_i^H H(\mu_i)$ and $w_j = H(\lambda_j) r_j$, the Loewner and shifted-Loewner matrices
$$\mathbb{L}_{ij} = \frac{v_i^H r_j - \ell_i^H w_j}{\mu_i - \lambda_j}, \qquad \mathbb{L}_{s,ij} = \frac{\mu_i v_i^H r_j - \lambda_j \ell_i^H w_j}{\mu_i - \lambda_j}$$
satisfy the exact Sylvester identities $M \mathbb{L} - \mathbb{L} \Lambda = V R - L W$ and $\operatorname{rank}([\mathbb{L}, \mathbb{L}_s]) = \operatorname{rank}([\mathbb{L}; \mathbb{L}_s]) = n_{\min}$ (the exact minimal McMillan degree of any rational transfer function $H(s)$ whenever sample count exceeds $2 n_{\min}$, Mayo–Antoulas 2007). Truncating via thin SVD $Y_r, X_r$ yields $E_r = -Y_r^H \mathbb{L} X_r$, $A_r = -Y_r^H \mathbb{L}_s X_r$, $B_r = Y_r^H V$, $C_r = W X_r$ interpolating $H(s)$ exactly at the sample set; conjugate-pair ordering with unitary transformation $J = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 1 \\ -i & i \end{bmatrix}$ produces strictly real state-space matrices $(E_r, A_r, B_r, C_r) \in \mathbb{R}$.

---

## 5. `GCRO-DR` Subspace Recycling, `WoodburySolver`, and `SingularityWitness`

### 5.1 `GCRO-DR` Harmonic Ritz Recycling (`gemmstone-krylov/src/gcrodr.rs`)
Across a sequence of shifted or perturbed systems $A^{(s)} x^{(s)} = b^{(s)}$ (e.g. Newton steps or multi-tone Harmonic Balance sweeps), `GcroDr` maintains an approximate invariant subspace $U_k$ of dimension $k < m$ (Parks et al. 2006).
1. **Exact Basis Refresh on System Change:** Given $U_k$ from solve $s - 1$, `GcroDr` forms $W_k = A^{(s)} M^{-1} U_k$, computes QR $W_k = C_k R_k$, and sets $U_k \leftarrow U_k R_k^{-1}$. Thus $A^{(s)} M^{-1} U_k = C_k$ and $C_k^H C_k = I_k$ hold **identically** for the new operator $A^{(s)}$ prior to the first Arnoldi step.
2. **Minimum-Residual Deflation:** The initial update $x_0 \leftarrow x_0 + M^{-1} U_k (C_k^H r_0)$, $r_0 \leftarrow (I - C_k C_k^H) r_0$ minimizes $\|b^{(s)} - A^{(s)} x\|_2$ over $x_0 + \operatorname{span}(M^{-1} U_k)$ in $O(n k)$ flops.
3. **Augmented Arnoldi & Harmonic Ritz Extraction:** Running $m - k$ Arnoldi steps orthogonal to both $C_k$ and $V_{m-k}$ satisfies $A M^{-1} \hat{W}_m = \hat{V}_{m+1} \hat{G}_m$ with $\hat{V}_{m+1}^H \hat{V}_{m+1} = I_{m+1}$. Because $\hat{G}_m$ has full column rank, $\hat{G}_m^H \hat{G}_m = L L^H \succ 0$ is unconditionally HPD, reducing the generalized harmonic Ritz eigenproblem $\hat{G}_m^H \hat{G}_m p = \theta \hat{G}_m^H \hat{V}_{m+1}^H \hat{W}_m p$ to the standard eigenproblem $(L^{-1} \hat{B}_m L^{-H}) q = \theta^{-1} q$ whose $k$ largest-$|\theta^{-1}|$ eigenvectors yield the $k$ smallest-magnitude harmonic Ritz vectors—deflating the exact eigenvalues that govern GMRES stagnation.

### 5.2 Singularity-Free `WoodburySolver` Identity (`gemmstone-sparse/src/woodbury.rs`)
For an immutable base factorization of $A \in \mathbb{F}^{n \times n}$ and rank-$k$ update $A_{\mathrm{mod}} = A + U C V^H$ ($k \ll n$), precomputing $W = A^{-1} U$ and $M = I_k + C (V^H W)$ avoids inverting $C$ completely:
$$(A + U C V^H)^{-1} b = A^{-1} b - W M^{-1} C V^H A^{-1} b.$$
- **Proof:** Multiplying on the left by $A + U C V^H$ and setting $y = A^{-1} b$, $z = M^{-1} C V^H y$:
  $$(A + U C V^H)(y - W z) = b - U z + U C V^H y - U C V^H W z = b + U \left(C V^H y - (I_k + C V^H W) z\right) = b.$$
- **Adjoint & Transpose Identities:** Using the same factorization of $M$:
  $$(A^H + V C^H U^H)^{-1} b = A^{-H} b - A^{-H} V C^H M^{-H} (U^H A^{-H} b),$$
  $$(A^T + \overline{V} C^T U^T)^{-1} b = A^{-T} b - A^{-T} \overline{V} C^T M^{-T} (U^T A^{-T} b).$$
  Because $C^{-1}$ is never formed, toggling ideal switches off ($C_{ii} = 0$) or sweeping singular coupling matrices stays unconditionally well-posed whenever $A_{\mathrm{mod}}$ itself is non-singular.

### 5.3 `SingularityWitness` Shifted Inverse-Iteration Isolation (`singularity.rs`)
Let $A$ have singular value decomposition $A = \sum_{j=1}^n \sigma_j u_j v_j^H$ with $\sigma_n \ll \sigma_{n-1}$ (floating high-Z subnetwork or redundant KCL loop). For shifted operator $A_\sigma = A + \sigma I$ with $\sigma_n \ll |\sigma| \ll \sigma_{n-1}$, each inverse-iteration step amplifies the near-nullspace mode relative to non-null modes by a factor $\ge \frac{\sigma_{n-1}}{|\sigma|}$ (typically $10^{8}$–$10^{11}$ per step). After $p = 3$ solves with a single sparse `SparseLu` factorization (via `NoTrans` for $v$ and `ConjTrans` for $u$), non-null components are suppressed by $(\sigma / \sigma_{n-1})^3 \sim 10^{-24} < \varepsilon_{64}$, localizing exact floating subnetworks and KCL short loops to machine precision.

---

## 6. Carson–Higham 3-Precision GMRES-IR (`MixedLu`, `MixedCholesky`) & Apple Silicon SME2 `FMOPA`/`BFMOPA`

### 6.1 Scaling & 3-Precision Convergence Criterion (`gemmstone-kernels/src/lowprec.rs`, `gemmstone-dense/src/{mixed_lu.rs, mixed_cholesky.rs}`)
In Carson–Higham (2018) three-precision GMRES-IR with factorization precision $u_f \in \{u_{16} = 2^{-11}, u_{\mathrm{bf16}} = 2^{-8}, u_{32} = 2^{-24}\}$, working precision $u = u_{64} = 2^{-53}$, and compensated residual precision $u_r \le u_{64}^2$ (`ProductAccumulator`):
- **Range-safe scaling (Higham–Pranesh–Zounon 2019):** Damped $\sqrt{\cdot}$-Ruiz equilibration $D_r^{-1} A D_c^{-1}$ maps extreme multi-decade dynamic ranges into $[-1, 1]$, followed by global $\theta$-scaling ($\theta_{\max} = 0.1 \times 65504$ for `FP16` with overflow backoff) preventing both overflow ($> 65504$) and subnormal flush ($< 6.1 \times 10^{-5}$).
- **SME2 `FMOPA`/`BFMOPA` widening exactness:** On Apple Silicon (`SVL = 512` bits), `fmopa za.s, p0/m, p1/m, z.h, z.h` and `bfmopa za.s, p0/m, p1/m, z.h, z.h` perform 2-way widening dot products directly into `FP32` `ZA` tiles (`32 × 32` per 2×2 tile block), matching the `#![forbid(unsafe_code)]` portable `u16 -> f32` reference to $< 10^{-5}$ with zero `SVCR`/`TPIDR2_EL0` hazards.
- **Backward stability guarantee:** Because every solve verifies the **true** `FP64` componentwise backward error $\omega = \max_i \frac{|r_i|}{(|A||x| + |b|)_i}$ using extended-range `ProductAccumulator` residuals and transparently falls back to full `FP64` `Lu`/`Cholesky` whenever $\omega > 64 n \varepsilon_{64}$ (typically when $\kappa_\infty(A) \gtrsim u_f^{-1} u^{-1/2}$), returned solutions are **unconditionally certified** to $O(n \varepsilon_{64})$ backward error.

---

## 7. Mathematically Certified Rump `verifylss` / Krawczyk Enclosures (`feature = "verified"`) & `DoubleDouble` Oracles

### 7.1 Rump Fixed-Point Theorem for Linear Systems (`verified.rs`)
Given an interval (or point) linear system $[A] x = [b]$ with approximate solution $\tilde{x}$ and approximate inverse $R \approx A_{\mathrm{mid}}^{-1}$, define the Krawczyk operator on an interval vector $[Y] \in \mathbb{IR}^n$:
$$K([Y]) = [z] + [C] [Y], \qquad [z] \ni R([b] - [A]\tilde{x}), \qquad [C] \ni I - R [A],$$
where all inclusions are rigorously enforced via IEEE-754 outward-rounded `broomstick_interval::Interval<f64>` arithmetic accelerated by error-free `two_prod`/`two_sum` 3-word compensated accumulation (`|p| >= 1e-290` guard against subnormal loss of exactness).

**Theorem (Rump 1983, Theorem 2.1; Brouwer's Fixed-Point Theorem):**
If there exists a compact interval box $[Y] \in \mathbb{IR}^n$ such that strict componentwise interior inclusion holds:
$$K([Y])_i \subset \operatorname{int}([Y]_i) \qquad \forall\, i \in \{0, \dots, n - 1\},$$
then:
1. Every concrete matrix $A \in [A]$ is **mathematically guaranteed non-singular** (and $R$ is non-singular);
2. Every concrete solution $x^* = A^{-1} b$ ($A \in [A]$, $b \in [b]$) is **unique** and strictly satisfies
   $$x^* \in \tilde{x} + K([Y]).$$

*Proof sketch:* For any fixed $A \in [A], b \in [b]$, the affine map $g(e) = R(b - A\tilde{x}) + (I - R A) e$ maps $[Y]$ continuously into $K([Y]) \subset \operatorname{int}([Y])$. By Brouwer's fixed-point theorem, $g$ has a fixed point $e^* \in K([Y])$. Moreover, strict interior inclusion of a linear image implies $\rho(|I - R A|) < 1$, proving $R A = I - (I - R A)$ is invertible—hence both $R$ and $A$ are non-singular, and $R(b - A(\tilde{x} + e^*)) = 0 \implies A(\tilde{x} + e^*) = b$. $\square$

### 7.2 Certified Symmetric & General Eigenvalue Enclosures
- **Simple eigenpairs (`verify_eigenpair`):** Applies the interval Krawczyk operator to the $n \times n$ nonlinear system $F(u, \mu) = A(\tilde{v} + u) - (\tilde{\lambda} + \mu)(\tilde{v} + u) = 0$ with normalization $u_m = 0$ ($|\tilde{v}_m| = \|\tilde{v}\|_\infty$). Strict interior inclusion $K([Y]) \subset \operatorname{int}([Y])$ plus verified Jacobian contraction $\rho(|I - R F'([Y])|) < 1$ proves **both** exact eigenpair containment $(\lambda^*, v^*) \in (\tilde{\lambda} + [\mu], \tilde{v} + [u])$ **and** algebraic simplicity of $\lambda^*$.
- **Full symmetric spectrum (`verify_symmetric_eigen`):** Given approximate orthonormal columns $\tilde{V}$ with outward-rounded residual $\rho \ge \|A \tilde{V} - \tilde{V} \tilde{\Lambda}\|_F$ and orthogonality defect $\varepsilon \ge \|\tilde{V}^T \tilde{V} - I\|_F < 1$, the polar factor $Q = \tilde{V}(I + E)^{-1/2}$ is **exact** ($Q^T Q = I$) and satisfies the rigorous Weyl perturbation bound:
  $$|\lambda_k(A) - \tilde{\lambda}_k| \le \frac{\rho}{\sqrt{1 - \varepsilon}} + \sqrt{1 + \varepsilon}\, (\tilde{\lambda}_{\max} - \tilde{\lambda}_{\min}) \left(\frac{1}{\sqrt{1 - \varepsilon}} - 1\right),$$
  valid unconditionally even for multiple or $10^{-14}$-clustered eigenvalues (verified against an exact multi-precision integer Sturm sequence oracle on Wilkinson $W_{21}^+$).
- **General spectrum (`verify_general_eigenvalues`):** Applies outward-rounded interval Gershgorin / similarity bounds over real block-diagonalization (or balanced real Schur fallback for defective Jordan blocks), certifying every eigenvalue of $A$ lies in the union of the returned complex disks.

### 7.3 Extended-Precision `~105`-Bit `DoubleDouble` & Tensor Truncation Guarantees
- **`DoubleDouble` (`double_double.rs`):** Using `broomstick_core::DoubleDouble` ($\varepsilon_{\mathrm{dd}} \approx 2^{-105} \approx 2.47 \times 10^{-32}$), `DdLu`, `DdCholesky`, `DdQr`, Drmač–Veselić double-QR + one-sided Jacobi `DdSvd`, and Francis double-shift `DdSchur` achieve $< 10^{-30}$ relative reconstruction and orthogonality residuals even on Hilbert $H_{18}$ ($\kappa_2 \approx 2.22 \times 10^{25}$) and resolve Wilkinson $W_{21}^+$'s $7.16 \times 10^{-14}$ top eigenvalue gap to $> 31$ digits.
- **Tensor Truncation (`gemmstone-tensor`):**
  - **HOSVD / ST-HOSVD (`tucker.rs`):** Truncating each mode $k \in \{0, \dots, d-1\}$ at squared tail energy $\sum_{i > r_k} \sigma_i^2 \le \frac{\varepsilon^2}{d} \|\mathcal{X}\|_F^2$ guarantees $\|\mathcal{X} - \hat{\mathcal{X}}\|_F \le \varepsilon \|\mathcal{X}\|_F$ by Pythagorean orthogonality of the mode projections.
  - **Oseledets `TT-SVD` (`tt.rs`):** Truncating each of the $d - 1$ sequential SVDs at threshold $\delta = \frac{\varepsilon}{\sqrt{d - 1}} \|\mathcal{X}\|_F$ guarantees $\|\mathcal{X} - \mathcal{X}_{\mathrm{TT}}\|_F \le \sqrt{\sum_{k=1}^{d-1} \delta_k^2} \le \varepsilon \|\mathcal{X}\|_F$ (Oseledets 2011, Theorem 2.2).
