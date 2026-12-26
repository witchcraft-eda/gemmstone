# Krylov Subspace & Matrix-Free Spectral Bounds

This note records the inner-product conventions, orthogonalization accuracy bounds, generalized-pencil invariance proofs, block-Krylov deflation invariants, and stopping-criterion guarantees enforced across `gemmstone-krylov` (`#![forbid(unsafe_code)]`, `no_std + alloc` compatible).

---

## 1. Complex-Hermitian Inner-Product Convention (`gemmstone-krylov/src/lib.rs`)

Across all Krylov linear solvers (`Cg`, `FlexibleCg`, `Minres`, `BiCgStab`, `Gmres`, `Fgmres`, `Lsqr`, `Lsmr`, `BlockCg`, `BlockGmres`) and matrix-free eigensolvers (`thick_restart_lanczos*`, `implicitly_restarted_arnoldi*`), the inner product is uniformly defined as the **physics / LAPACK Hermitian inner product** (conjugate-linear in the first argument, linear in the second):
$$\langle u, v \rangle = u^H v = \sum_{i=0}^{n-1} \overline{u_i} v_i, \qquad \|u\|_2 = \sqrt{\langle u, u \rangle}.$$

- **Overflow/underflow safety:** `inner_product`, `norm2`, and `inner_product_scaled_with_norms` use compensated / scaled accumulation (`broomstick_sum` / norm-scaled `Scaled` arithmetic) so vectors with entries near $10^{\pm 150}$ (`f64`) or $10^{\pm 20}$ (`f32`) do not overflow squaring or underflow to spurious zero.
- **Hermitian positivity checks (`check_hermitian_positive`):** In `Cg`, `FlexibleCg`, `Minres`, `BlockCg`, and $M$-orthogonal Lanczos, quadratic forms $p^H A p$ and $x^H M x$ verify both realness ($|\operatorname{Im}(z)| \le c \varepsilon \|x\| \|A x\|$) and positivity ($\operatorname{Re}(z) > 0$), returning `SolveError::Numeric(NumericError::NotPositiveDefinite)` or `NotHermitian` rather than dividing by zero or producing `NaN`.

---

## 2. DGKS Two-Pass Reorthogonalization Bounds (`arnoldi.rs`, `block_gmres.rs`, `eig.rs`)

Classical or Modified Gram–Schmidt alone loses orthogonality as $\kappa(V)$ grows ($\|V^H V - I\|_2$ can reach $O(1)$). `Gmres`, `Fgmres`, `BlockGmres`, `thick_restart_lanczos*`, and `implicitly_restarted_arnoldi*` apply the **Daniel–Gragg–Kaufman–Stewart (DGKS)** criterion with threshold $\eta = 1 / \sqrt{2} \approx 0.7071$ (`core::f64::consts::FRAC_1_SQRT_2`):
1. Compute first-pass projection $h^{(1)} = V_k^H w$, $w^{(1)} = w - V_k h^{(1)}$.
2. Test cancellation: if $\|w^{(1)}\|_2 < \eta \|w\|_2$ (equivalently, the projection cancelled more than $1/\sqrt{2}$ of the vector's norm), execute a second pass:
   $$\delta h = V_k^H w^{(1)}, \qquad w^{(2)} = w^{(1)} - V_k \delta h, \qquad h = h^{(1)} + \delta h.$$

**Theorem (Daniel–Gragg–Kaufman–Stewart 1976; Giraud–Langou–Rozložník 2005):**
Provided the input vector does not lie numerically in $\operatorname{span}(V_k)$ ($\|w^{(2)}\|_2 > c u \|w\|_2$), two-pass Gram–Schmidt with $\eta = 1/\sqrt{2}$ guarantees full machine-precision orthogonality:
$$\|V_{k+1}^H V_{k+1} - I\|_2 \le c_k u \qquad \left(c_k = O(k)\right),$$
preventing ghost Ritz values in Lanczos/Arnoldi and premature stagnation in GMRES/BlockGMRES.
- In `BlockGmres`, each column $j$ of the new Arnoldi block $W_k$ is orthogonalized against all previous blocks $V_0, \dots, V_k$ via conditional DGKS (`h_next < FRAC_1_SQRT_2 * w_norm`) and intra-block orthogonalized via two-pass DGKS, keeping hot-path FLOPs minimal when vectors are well-conditioned while strictly maintaining $\|V^H V - I\|_F = O(u)$.

---

## 3. $M$-Orthogonal Generalized Eigenproblem Invariance (`eig.rs`)

### 3.1 Generalized Hermitian Lanczos (`thick_restart_lanczos_generalized`)
For $A x = \lambda M x$ with $A = A^H$ and $M = M^H \succ 0$:
- **Standard mode ($M^{-1} A$):** The operator $S = M^{-1} A$ is self-adjoint with respect to the $M$-inner product $\langle u, v \rangle_M = u^H M v$:
  $$\langle S u, v \rangle_M = (M^{-1} A u)^H M v = u^H A^H M^{-1} M v = u^H A v = u^H M (M^{-1} A v) = \langle u, S v \rangle_M.$$
  Maintaining an $M$-orthonormal Lanczos basis $V_m^H M V_m = I_m$ (via two-pass DGKS in $\langle \cdot, \cdot \rangle_M$ caching both $V$ and $M V$ to halve $M$-applies!) produces a **real symmetric tridiagonal** projected matrix $T_m = V_m^H A V_m = V_m^H M (M^{-1} A V_m)$ whose Ritz pairs $(\theta_i, V_m y_i)$ satisfy the exact Rayleigh–Ritz optimality and residual identity
  $$\|A u_i - \theta_i M u_i\|_{M^{-1}} = |\beta_m| |e_m^T y_i|.$$
- **Shift-invert mode ($(A - \sigma M)^{-1} M$):** For interior eigenvalues near shift $\sigma \in \mathbb{R}$, $S_\sigma = (A - \sigma M)^{-1} M$ is likewise $M$-self-adjoint:
  $$\langle S_\sigma u, v \rangle_M = u^H M (A - \sigma M)^{-1} M v = \langle u, S_\sigma v \rangle_M.$$
  Largest-magnitude eigenvalues $\mu$ of $S_\sigma$ map bijectively to eigenvalues of $(A, M)$ closest to $\sigma$ via
  $$\lambda = \sigma + \frac{1}{\mu}, \qquad A u = \lambda M u.$$
  Wu–Simon thick restarting preserves the exact $M$-orthogonal Krylov–Lanczos relation $S V_k = V_k \operatorname{diag}(\theta_1, \dots, \theta_k) + f_m s^T$ across restarts.

### 3.2 Generalized Non-Symmetric Krylov–Schur Arnoldi (`implicitly_restarted_arnoldi_generalized`)
For general real or complex pencils $A x = \lambda B x$:
- **Standard mode:** Applies Krylov–Schur Arnoldi to $S = B^{-1} A$, recovering eigenpairs $(\lambda_i, u_i)$ directly.
- **Shift-invert mode:** Applies Krylov–Schur Arnoldi to $S_\sigma = (A - \sigma B)^{-1} B$ (for real or complex shift $\sigma$), selecting `LargestMagnitude` eigenvalues $\mu_i$ of $S_\sigma$ and mapping back $\lambda_i = \sigma + \mu_i^{-1}$, then verifying the true original-pencil residual $\|A u_i - \lambda_i B u_i\|_2$ against `tol * (|λ_i| ||B u_i||_2 + ||A u_i||_2)`!
- **Real-shift conjugate pairing:** When $(A, B, \sigma)$ are real, Krylov–Schur reordering keeps complex conjugate `2 × 2` Schur blocks intact across restarts so the Krylov basis remains strictly real.

---

## 4. Block Krylov Deflation Invariants (`block_cg.rs`, `block_gmres.rs`)

When solving multi-RHS systems $A X = B$ ($X, B \in \mathbb{F}^{n \times s}$) with linearly dependent or nearly collinear right-hand sides (or when individual RHS columns converge early):

### 4.1 Deflated `BlockCg` (`block_cg.rs`)
- Maintains an active column set of size $p \le s$.
- At each step, the residual block $R_k$ is checked column-wise against the stopping criterion; converged columns are locked and removed from the active set.
- The active search direction block $P_k$ and $A P_k$ undergo $A$-conjugate QR / Cholesky deflation (`P_k^H A P_k` diagonalization / Gram deflation): columns whose $A$-norm collapses below `deflation_tol` are deflated without singular $p \times p$ block solves, preventing breakdown when $\operatorname{rank}(R_k) < p$ while guaranteeing monotone $A$-energy minimization on every active column.

### 4.2 Deflated `BlockGmres` (`block_gmres.rs`)
- Builds a block Arnoldi basis $V_0, V_1, \dots, V_m$ with column-pivoted / norm-thresholded QR deflation: any candidate basis column whose post-DGKS residual norm drops below $\tau_{\mathrm{def}} = \max(\text{deflation\_tol}, 100 \varepsilon \|W_k\|_F)$ is dropped from the Krylov basis (shrinking block width $p_k \to p_{k+1} \le p_k$) while preserving the exact block Arnoldi identity
  $$A [V_0, \dots, V_{k-1}] = [V_0, \dots, V_k] \bar{H}_k.$$
- The upper block-Hessenberg least-squares problem $\min_Y \|\bar{H}_k Y - E_1 R_0\|_F$ is updated incrementally using unitary Householder/Givens triangularization, so the Frobenius and per-column residual norms are monotonically non-increasing across every inner step within a restart cycle.
- **Per-RHS convergence invariant:** `BlockIterativeOutcome::Converged` is returned if and only if **every** RHS column $j \in \{0, \dots, s-1\}$ independently satisfies its stopping tolerance.

---

## 5. Stopping Norms & Residual Guarantees (`StoppingNorm`, `IterativeOptions`)

Every Krylov solver supports both Euclidean (`StoppingNorm::L2`, default) and infinity-norm (`StoppingNorm::LInf`, critical for circuit KCL / physics componentwise convergence) stopping criteria:
$$\|r_k\|_\star \le \max\!\left(\text{atol},\; \text{rtol} \cdot \|b\|_\star\right), \qquad \star \in \{2, \infty\}.$$

**True-residual verification invariants:**
1. **No false convergence from recurrence drift:** When an implicit recurrence residual (`Cg`, `FlexibleCg`, `Minres`, `Gmres`, `Fgmres`, `BlockCg`, `BlockGmres`) crosses the tolerance threshold, the solver recomputes the **explicit true residual** $r = b - A x$ before returning `IterativeOutcome::Converged` (and in `FlexibleCg`, refreshes the explicit residual periodically every `RESIDUAL_REFRESH_PERIOD = 16` iterations).
2. **Must-use outcomes:** `IterativeOutcome` and `BlockIterativeOutcome` are annotated `#[must_use]` so callers must inspect convergence or call `.ensure_converged()?`.
3. **Zero-allocation hot paths:** All single-RHS `KrylovPlan` / `Cg` / `FlexibleCg` / `Minres` / `BiCgStab` / `Gmres` / `Fgmres` / `Lsqr` / `Lsmr` solves execute purely within caller-supplied `MemStack` scratch with **zero heap allocations** (verified under `GlobalAlloc` counting in `crates/gemmstone-krylov/tests/zero_alloc.rs` and Miri).

---

## 6. Empirical Oracle Cross-Check

All matrix-free Krylov eigensolvers (`thick_restart_lanczos`, `thick_restart_lanczos_generalized`, `implicitly_restarted_arnoldi`, `implicitly_restarted_arnoldi_generalized`) are verified directly against dense `HermitianEigen`, `GeneralizedHermitianEigen`, `Schur`, `Eigen`, `Qz`, and `GeneralizedEigen` reference spectra in `tests/spectral_oracles.rs` across real, complex, clustered, non-normal, and shift-invert interior problems.
