# gemmstone-lowrank

Randomized low-rank decompositions, Adaptive Cross Approximation (ACA+),
hierarchical matrices ($\mathcal{H}$-matrices) with approximate $\mathcal{H}$-LU
preconditioning, and Hierarchically Semi-Separable (HSS) compression over
`gemmstone-core` scalars (`f32`, `f64`, `Complex32`, `Complex64`).

All algorithms are implemented in safe Rust (`#![forbid(unsafe_code)]`), support
`no_std` with `alloc`, and interoperate directly with `gemmstone-core`'s
`LinOp` and `Preconditioner` traits.

## Capabilities

- **Deterministic PRNG (`rng`)**: SplitMix64-seeded Xoshiro256\*\* with
  Box–Muller Gaussian sampling for real (`N(0, 1)`) and circularly-symmetric
  complex (`CN(0, 1)`) test matrices.
- **Randomized Range Finder & SVD (`rsvd`)**: Halko–Martinsson–Tropp subspace
  iteration with intermediate QR stabilization for both dense views and
  matrix-free `LinOp` operators.
- **Stabilized Randomized Nyström (`nystrom`)**: Shifted Nyström low-rank SPD
  approximation and Woodbury-based SPD `NystromPreconditioner` for
  $(A + \mu I)^{-1}$.
- **Adaptive Cross Approximation (`aca`)**: Partially-pivoted ACA+ with
  reference-cross verification, incremental Frobenius norm tracking, and
  QR–SVD low-rank recompression (`LowRankBlock`).
- **Hierarchical Matrices & $\mathcal{H}$-LU (`hmatrix`)**: Geometric
  `ClusterTree`, strong/weak admissibility, lazy kernel assembly without
  materializing dense $N \times N$ matrices, `LinOp` application, formatted
  arithmetic, and recursive block $\mathcal{H}$-LU (`HMatrixLu`) implementing
  `Preconditioner`.
- **Hierarchically Semi-Separable Matrices (`hss`)**: Weak-admissibility
  nested-basis HSS compression with exact $O(N r)$ two-pass tree `LinOp`
  application (`NoTrans`, `Trans`, `ConjTrans`).
