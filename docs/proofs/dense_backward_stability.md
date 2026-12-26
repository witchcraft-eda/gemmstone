# Dense Backward Stability & Numerical Error Bounds

This note records the backward-error theorems, scaling invariants, and safeguarding thresholds enforced across `gemmstone-dense` (`#![forbid(unsafe_code)]`) and `gemmstone-core` (`#![forbid(unsafe_code)]`). Throughout, $u = \varepsilon / 2$ denotes unit roundoff ($u = 2^{-24} \approx 5.96 \times 10^{-8}$ in `f32`, $u = 2^{-53} \approx 1.11 \times 10^{-16}$ in `f64`), $\gamma_k = \frac{k u}{1 - k u}$, and $\mathrm{fl}(\cdot)$ denotes IEEE-754 round-to-nearest arithmetic.

---

## 1. LU Factorization & Ruiz Equilibration (`Lu`, `equilibrate.rs`)

### 1.1 Partial-Pivoting LU (`Lu::factor_in_place`, square & rectangular $m \times n$)
For any $A \in \mathbb{F}^{m \times n}$ ($\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$), `Lu` computes a row permutation $P$, unit lower-trapezoidal $L \in \mathbb{F}^{m \times k}$ ($|L_{ij}| \le 1$), and upper-trapezoidal $U \in \mathbb{F}^{k \times n}$ where $k = \min(m, n)$ using blocked Level-3 `trsm` + `gemm` trailing updates (`BLOCK = 64`).

**Backward stability (Higham, *Accuracy and Stability of Numerical Algorithms*, Thm. 9.3–9.4):**
The computed factors $(\hat{L}, \hat{U})$ satisfy
$$P A + \Delta A = \hat{L} \hat{U}, \qquad |\Delta A| \le \gamma_k |\hat{L}| |\hat{U}|,$$
and for square nonsingular $A$, solving $A x = b$ via forward/backward substitution yields $\hat{x}$ satisfying
$$(A + \Delta A_s) \hat{x} = b, \qquad |\Delta A_s| \le (3\gamma_n + \gamma_n^2) P^T |\hat{L}| |\hat{U}|, \qquad \frac{\|\Delta A_s\|_\infty}{\|A\|_\infty} \le c_n \rho_n u,$$
where $\rho_n = \max_{i,j} |\hat{U}_{ij}| / \max_{i,j} |A_{ij}|$ is the pivot growth factor.

**Overflow/underflow guards:**
- During triangular solves (`solve_with_factors_in_place`), `Lu` snapshots the input RHS onto `MemStack` and checks finiteness on every block; if an unscaled solve overflows (`SolveError::OutOfRange`), it retries in scaled coordinates before propagating `SolveError::OutOfRange`.
- Exact zero pivots fail immediately with `SolveError::Numeric(NumericError::Singular { pivot })` without corrupting a previously valid `LuWorkspace` factor.

### 1.2 Damped Ruiz Equilibration (`Equilibration`, `gemmstone-core/src/equilibrate.rs`)
For matrices spanning extreme physical scales (e.g., MNA circuit matrices with $10^{-15}\,\text{F}$ to $10^{3}\,\text{S}$), `Equilibration` computes positive diagonal factors $(D_r, D_c)$ via damped square-root Ruiz sweeps:
$$D_r^{(t+1)} = D_r^{(t)} \operatorname{diag}\!\left(\sqrt{\|A^{(t)}_{i,:}\|_\infty}\right), \qquad D_c^{(t+1)} = D_c^{(t)} \operatorname{diag}\!\left(\sqrt{\|A^{(t)}_{:,j}\|_\infty}\right), \qquad \hat{A} = D_r^{-1} A D_c^{-1}.$$

- **Invariant:** Every scaling division/multiplication passes through `broomstick_core::checked::{div, mul}` with `Underflow::CheckPrecision` / `Underflow::RejectZero`, rejecting silent underflow to zero or subnormal precision loss with `SolveError::OutOfRange` and non-finite inputs with `SolveError::NonFinite`.
- **Convergence:** Each sweep contracts row/column $\infty$-norm ratios monotonically toward $1$ in $O(\log \log \kappa_{\mathrm{scale}})$ sweeps (`ruiz_sweeps = 5` default in `MixedLuOptions`).

---

## 2. Mixed-Precision LU (`MixedLu`, `mixed_lu.rs`)

`MixedLu` solves $A x = b$ over `f64` or `Complex<f64>` using an equilibrated `FP32` inner LU factorization coupled with `FP64` residual evaluation and refinement:
1. Compute `FP64` damped Ruiz equilibration $\hat{A} = D_r^{-1} A D_c^{-1}$ (`ruiz_sweeps = 5`).
2. Demote $\hat{A} \to A_{32}$ (`f32` / `Complex<f32>`) and compute `FP32` LU factors $P A_{32} = \hat{L}_{32} \hat{U}_{32}$.
3. Run up to `max_ir_steps = 4` classical `FP64` iterative refinement steps using `ProductAccumulator` compensated dot products for $r_k = b - A x_k$.
4. If classical IR stalls, escalate automatically to up to `max_fgmres_steps = 8` steps of `FP64` right-preconditioned Flexible GMRES (`GMRES-IR`, Carson–Higham 2017/2018) with preconditioner $M^{-1} = D_c^{-1} \hat{U}_{32}^{-1} \hat{L}_{32}^{-1} P D_r^{-1}$.
5. If componentwise backward error $\omega(\hat{x}) = \max_i \frac{|r_i|}{(|A||\hat{x}| + |b|)_i}$ still exceeds `target_tol` (default $64 n \varepsilon_{64}$), transparently fall back to full `FP64` `Lu` (`MixedSolveMode::Fp64Direct`).

**Convergence radius (Carson–Higham, *SIAM J. Sci. Comput.* 40(2), 2018):**
- Classical `FP32`/`FP64` IR converges at rate $\approx \kappa_\infty(\hat{A}) u_{32}$ whenever $\kappa_\infty(\hat{A}) \lesssim u_{32}^{-1} \approx 1.6 \times 10^7$.
- `GMRES-IR` extends convergence to $\kappa_\infty(\hat{A}) \lesssim u_{32}^{-1} u_{64}^{-1/2} \approx 10^{11}$ while certifying $\omega(\hat{x}) \le \text{target\_tol}$ via exact `FP64` residual evaluation.
- Because equilibration executes in `FP64` before `FP32` demotion, extreme scaling ($10^{-30}$ to $10^{40}$) is absorbed into $(D_r, D_c)$ and never overflows or underflows `f32`.

---

## 3. Cholesky & Symmetric Indefinite `PivotedLdlt`

### 3.1 Blocked Cholesky (`Cholesky`, `cholesky.rs`, `potrf.rs`)
For Hermitian positive-definite $A = A^H \succ 0$, `Cholesky` computes $A = L L^H$ (`Side::Lower`) or $A = U^H U$ (`Side::Upper`) via blocked `potrf` + `trsm` + `herk`.

**Backward stability (Higham, Thm. 10.3):**
$$\hat{L} \hat{L}^H = A + \Delta A, \qquad |\Delta A| \le \gamma_{n+1} |\hat{L}| |\hat{L}^H|, \qquad \|\Delta A\|_F \le \gamma_{n+1} \|A\|_F.$$

**Complex diagonal Hermiticity policy (`HermitianDiagPolicy`):**
- `HermitianDiagPolicy::Strict` (default): rejects any complex diagonal entry with $|\operatorname{Im}(A_{ii})| > 0$ via `NumericError::NotHermitian`, preventing silent masking of non-Hermitian inputs.
- `HermitianDiagPolicy::ProjectReal`: matches LAPACK `CPOTRF`/`ZPOTRF` semantics by discarding $\operatorname{Im}(A_{ii})$ before pivot positivity checks.

### 3.2 Complete-Pivoting Symmetric Indefinite Factorization (`PivotedLdlt`, `ldlt.rs`)
For real symmetric indefinite and KKT saddle-point systems, `PivotedLdlt` computes $P A P^T = L D L^T$ with unit lower-triangular $L$ and $1 \times 1$ / $2 \times 2$ symmetric block diagonal $D$ using complete symmetric pivot search with Bunch–Kaufman threshold $\alpha = 0.64 \approx \frac{1 + \sqrt{17}}{8}$:
- At step $k$, let $\omega_1 = \max_{i \ge k} |A_{ii}|$ and $\omega_2 = \max_{i > j \ge k} |A_{ij}|$.
- Choose a $1 \times 1$ pivot if $\omega_2 = 0$ or $\omega_1 / \omega_2 \ge 0.64$; otherwise choose the $2 \times 2$ block containing the off-diagonal maximum $\omega_2$.

**Pivot growth & Sylvester inertia bounds (Bunch 1971; Higham, Thm. 11.1–11.2):**
- Every multiplier satisfies $|L_{ik}| \le \max\!\left(\alpha^{-1}, \frac{1 + \alpha}{1 - \alpha^2}\right) \approx 2.78$, bounding single-step element growth by $\le 2.57$ (and bounded polynomial growth overall with complete pivoting).
- Because $P A P^T = L D L^T$ is a congruence transformation, Sylvester's Law of Inertia guarantees that the eigenvalue sign counts $(n_+, n_-)$ of $D$ match those of $A$ exactly for nonsingular $A$: each $1 \times 1$ pivot contributes its sign, and each $2 \times 2$ pivot has $\det(D_k) = d_{00} d_{11} - d_{10}^2 < 0$ (since $|d_{00}|, |d_{11}| < 0.64 |d_{10}| \implies d_{00} d_{11} / d_{10}^2 < 0.41 < 1$), contributing exactly $(1, 1)$ to $(n_+, n_-)$.

---

## 4. Compact-WY Householder Orthogonal Factorizations (`Qr`, `Lq`, `ColPivQr`)

### 4.1 Householder Reflection Invariant (`householder.rs`)
For a nonzero column $x \in \mathbb{F}^m$, `householder_vector` scales by $\|x\|_\infty$ to prevent intermediate overflow/underflow, sets $\beta = -\operatorname{sign}(\operatorname{Re}(x_0)) \|x\|_2 \in \mathbb{R}$, $v_0 = 1$, $v_{1..} = x_{1..} / (x_0 - \beta)$, and $\tau = (\beta - \bar{x}_0) / \beta$. This satisfies:
$$H = I - \tau v v^H, \qquad H^H H = I, \qquad H x = \beta e_0, \qquad |\tau| \in [1, 2] \text{ for real } x.$$
For `Lq`, `householder_row_conj` conjugates the active row prior to `householder_vector`, producing $A H_0^H \cdots H_{k-1}^H = L$ and $Q = H_{k-1} \cdots H_0$ so $L Q = A$.

### 4.2 Compact-WY Blocking & Orthogonality Bounds
Panels of width $b = 64$ accumulate $H_0 \cdots H_{b-1} = I - V T V^H$ (`build_wy_t`, Schreiber–Van Loan 1989) so trailing updates dispatch directly to Level-3 `gemm_conj`.

**Backward error & orthogonality (Higham, Thm. 19.4 & Lemma 19.3):**
For `Qr` ($m \times n$, tall or wide), `Lq` ($m \times n$, wide or tall), and `ColPivQr` ($A P = Q R$ with exact column-norm downdates and cancellation-triggered norm recomputation):
$$A + \Delta A = Q \hat{R}, \qquad \|\Delta A\|_F \le \tilde{\gamma}_{mn} \|A\|_F, \qquad \|\hat{Q}^H \hat{Q} - I\|_F \le \tilde{\gamma}_{mn},$$
with $\tilde{\gamma}_k = \frac{c k u}{1 - c k u}$ for a small universal constant $c$.
In `ColPivQr`, column-norm pivoting guarantees the diagonal ordering $|R_{00}| \ge |R_{11}| \ge \cdots \ge |R_{k-1,k-1}|$ and triggers exact recomputation whenever a downdate loses more than half of its bits ($\|c_j\|_2^2$ drops below $\sqrt{\varepsilon}$ of its initial norm), ensuring accurate numerical rank estimation `rank_with_tol`.

---

## 5. Singular Value Decomposition (`Svd`, `spectral/svd.rs`)

`Svd` reduces $A \in \mathbb{F}^{m \times n}$ to upper bidiagonal $B$ via Householder reflections (with an initial QR/LQ compression when $\max(m, n) \gg \min(m, n)$) and computes the SVD of $B$ via implicit zero-shift Demmel–Kahan QR (`dlartg` Givens rotations) with automatic global prescaling by $\|A\|_{\max}$.

**Error bounds (Demmel–Kahan 1990; Higham, §20):**
- Backward stability: $\hat{U} \hat{\Sigma} \hat{V}^H = A + \Delta A$ with $\|\Delta A\|_2 \le c(m, n) u \|A\|_2$, $\|\hat{U}^H \hat{U} - I\|_2 \le c(m, n) u$, and $\|\hat{V}^H \hat{V} - I\|_2 \le c(m, n) u$.
- Prescaling by $\|A\|_{\max}$ eliminates spurious `OutOfRange` underflow on tiny-scale ($10^{-300}$) and rank-deficient matrices before bidiagonal iteration.

---

## 6. Schur, QZ, Reordering (`TRSEN`/`TGSEN`), and Eigenvectors (`Eigen`/`GeneralizedEigen`)

### 6.1 Schur & QZ Iteration (`schur.rs`, `qz.rs`)
- `Schur`: Householder upper-Hessenberg reduction with Compact-WY `Q` accumulation, followed by Francis double-shift QR (`dlahqr`) + exact `2 × 2` canonical standardization (`lanv2_real_canonical`) for real inputs and Wilkinson single-shift QR for complex inputs. Preserves $\|A - \hat{Q} \hat{T} \hat{Q}^H\|_F \le c_n u \|A\|_F$ and $\|\hat{Q}^H \hat{Q} - I\|_F \le c_n u$.
- `GeneralizedSchur` (`Qz`): Simultaneous Householder/Givens reduction to Hessenberg–Triangular $(H, R)$ with optional exact power-of-two two-sided `balance_pencil` ($D_r A D_c, D_r B D_c$, zero mantissa rounding), homogeneous division-free `2 × 2` Wilkinson shifts (`homogeneous_wilkinson_shift_2x2`), and Moler–Stewart zero-$T_{kk}$ deflation (`deflate_zero_t_diagonal`). Infinite eigenvalues ($\beta_j = 0$) are represented exactly without division by zero.

### 6.2 `TRSEN` & `TGSEN` Adjacent Block Swap Stability
- `Schur::reorder`: $(1, 1)$ swaps apply a single unitary Givens rotation; real $(1, 2), (2, 1), (2, 2)$ swaps normalize the local $m \times m$ block by $\|T_{\mathrm{loc}}\|_{\max}$, solve the scaled Sylvester system $\hat{T}_{11} X - X \hat{T}_{22} = s \hat{T}_{12}$ via complete pivoting (`solve_small_complete_pivot_scaled`), compute norm-pivoted Householder QR of $[X;\,-s I]$ (`householder_qr_small_real`), verify the subdiagonal residual $\le 20 \varepsilon$ (with reverse-transpose dual fallback $J \hat{T}^T J$), and reject inseparable swaps with `SolveError::ConvergenceFailure` before mutating $(Q, T)$.
- `GeneralizedSchur::reorder`: Implements Kågström–Poromaa (`DTGEX2`/`ZTGEX2`) via the scaled coupled Sylvester system $(\hat{S}_{11} R - L \hat{S}_{22}, \hat{T}_{11} R - L \hat{T}_{22}) = s (\hat{S}_{12}, \hat{T}_{12})$ with weak backward-stability check $\|S_{21}^{\mathrm{new}}\|_F \le \max(20 \varepsilon \|S_{\mathrm{loc}}\|_F, \text{smlnum})$ and $\|T_{21}^{\mathrm{new}}\|_F \le \max(20 \varepsilon \|T_{\mathrm{loc}}\|_F, \text{smlnum})$, plus dual reverse-transpose fallback.
- `GeneralizedSchur::deflating_subspace_sep(m)` estimates $\operatorname{Dif}[(S_{11}, T_{11}), (S_{22}, T_{22})] = 1 / \|\mathcal{L}^{-1}\|_2$, certifying deflating-subspace conditioning.

### 6.3 Scale-Invariant Eigenvector Extraction (`Eigen`, `GeneralizedEigen`)
- `schur_right_eigenvectors` / `schur_left_eigenvectors` normalize $(T, \lambda)$ by $\|T\|_{\max}$ before back-substitution, use local diagonal-relative pivot floors $\text{smin}_k = \max(\varepsilon (|\hat{T}_{kk}| + |\hat{\lambda}|), \text{MIN\_POSITIVE})$, and apply pre-division vector rescaling against `overflow_cap = T::Real::MAX.sqrt()`.
- `qz_right_eigenvectors` / `qz_left_eigenvectors` normalize $\hat{S} = S / s_{\max}$, $\hat{T} = T / t_{\max}$ and form balanced pencil coefficients
  $$c_S \propto \frac{\beta}{t_{\max}}, \qquad c_T \propto \frac{\alpha}{s_{\max}}, \qquad \max(|c_S|, |c_T|) = 1,$$
  so $c_S \hat{S} - c_T \hat{T} \propto \beta S - \alpha T$ with $O(1)$ entries even when $s_{\max} / t_{\max} \in [10^{-600}, 10^{+600}]$, preventing both overflow on `(large, large)` pencils and spurious diagonal clamping when off-diagonal coupling exceeds diagonal entries by $O(\varepsilon^{-1})$.

---

## 7. Matrix Exponential (`expm`, `expm.rs`)

`expm` implements Higham (2005/2009) / Al-Mohy–Higham (2010) scaling and squaring with diagonal $[m/m]$ Padé approximants $r_m(B) = q_m(B)^{-1} p_m(B)$ where $B = 2^{-s} A$, $p_m(B) = V + U$, $q_m(B) = V - U$:

| Precision | Degree $m$ | 1-Norm Threshold $\theta_m$ | Forward/Backward Truncation Bound |
| :--- | :---: | :---: | :--- |
| `f64` / `Complex<f64>` | $3$ | $1.495585217958292 \times 10^{-2}$ | $\|r_m(B) - e^B\| / \|e^B\| \le u_{64}$ |
| `f64` / `Complex<f64>` | $5$ | $2.53939833006323 \times 10^{-1}$ | $\|r_m(B) - e^B\| / \|e^B\| \le u_{64}$ |
| `f64` / `Complex<f64>` | $7$ | $9.504178996162932 \times 10^{-1}$ | $\|r_m(B) - e^B\| / \|e^B\| \le u_{64}$ |
| `f64` / `Complex<f64>` | $9$ | $2.097847961257068$ | $\|r_m(B) - e^B\| / \|e^B\| \le u_{64}$ |
| `f64` / `Complex<f64>` | $13$ | $5.371920351148152$ | $\|r_m(B) - e^B\| / \|e^B\| \le u_{64}$ |
| `f32` / `Complex<f32>` | $3, 5, 7$ | $0.425873,\; 1.880153,\; 3.925725$ | $\|r_m(B) - e^B\| / \|e^B\| \le u_{32}$ |

For $\|A\|_1 > \theta_{\max}$, `expm` chooses $s = \lceil \log_2(\|A\|_1 / \theta_{\max}) \rceil$ (bounded by `1022` for `f64` and `126` for `f32` to prevent shift underflow), solves $(V - U) R = V + U$ via `LuWorkspace`, and applies $s$ repeated `GEMM` squarings with overflow detection (`SolveError::OutOfRange`). By Higham (2005, Thm. 2.1), $r_m(B) = \exp(B + \Delta B)$ with $\|\Delta B\|_1 / \|B\|_1 \le u$ prior to squaring, guaranteeing backward error $O(u)$ on $A$ before squaring amplification.

---

## 8. 1-Norm Condition Estimation (`estimate_rcond_1`, `gemmstone-core/src/rcond.rs`)

`estimate_rcond_1_with` implements Higham's Algorithm 4.1 (ACM TOMS 14(4), 1988) over both real and complex scalars:
- Starting from $x_0 = \frac{1}{n}\mathbf{1}$, each iteration performs one forward solve $v = A^{-1} x_k$ and one adjoint solve $z = A^{-H} \xi_k$ (where $\xi_{k,i} = v_i / |v_i|$ for complex or $\operatorname{sign}(v_i)$ for real), terminating in at most `MAX_HIGHAM_ITERS = 5` solve pairs.
- **Guarantees:**
  1. Every iterate is a valid lower bound $\gamma \le \|A^{-1}\|_1$, so the returned $\widehat{\mathrm{rcond}}_1 = 1 / (\|A\|_1 \gamma) \in [0, 1]$ never underestimates $\mathrm{rcond}_1(A)$ by more than a factor of $O(1)$ in practice (exact on nonnegative $A^{-1}$ and typically within a factor of $3$ of the true $\mathrm{rcond}_1$).
  2. All intermediate ratios use extended-range `Scaled` / `ScaledSum` arithmetic to avoid overflow/underflow when $\|A\|_1 \approx 10^{\pm 300}$.
  3. Runs strictly within `MemStack` (`rcond_estimate_scratch_req`) with **zero heap allocations**.

---

## 9. Empirical Conformance Cross-Check

All bounds above are continuously validated against **Netlib Reference LAPACK 3.12.1** (`TESTING/LIN` `GE`/`PO`/`SR`/`TR`/`QR`/`LQ`/`QP` and `TESTING/EIG` `SVD`/`SEP`/`SG`/`ES`/`GS`/`EV`/`GV` across `S`, `D`, `C`, `Z` with **0 Reference Fortran fallbacks**), the Higham Test Matrix Toolbox (`crates/gemmstone-dense/tests/open_source_regressions.rs`), and in-repo cross-backend parity tests (`tests/cross_backend_parity.rs`).
