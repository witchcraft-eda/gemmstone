Sparse assembly, direct solves and preconditioning. Enable `sparse`.

## Repeated solves

Build a matrix from triplets with `Coo`. Compile to compressed sparse
columns (CSC) for LU. Compilation sorts each column and sums duplicate
coordinates. Analyze the pattern once and factor each new set of values.

```rust
use gemmstone::{Coo, DirectWorkspace, Executor::Seq, SolveError, SparseLuWorkspace};

fn main() -> Result<(), SolveError> {
    let mut entries = Coo::<f64, u32>::new(2, 2);
    entries.try_push(0, 0, 2.0)?;
    entries.try_push(1, 1, 4.0)?;

    let (mut a, _) = entries.compile_csc()?;
    let mut solver = SparseLuWorkspace::analyze(a.pattern())?.into_solver(Seq);
    let mut x = [0.0; 2];

    solver.factor_and_solve_into(a.as_view(), &[6.0, 8.0], &mut x)?;
    assert_eq!(x, [3.0, 2.0]);

    a.values_mut().copy_from_slice(&[3.0, 2.0]);
    solver.factor_and_solve_into(a.as_view(), &[6.0, 8.0], &mut x)?;
    assert_eq!(x, [2.0, 4.0]);
    Ok(())
}
```

Keep the factor if only the right-hand side changes. Pass `&mut SolveWorkspace`
(or `&mut MemBuffer` / `(Executor, MemStack)`) to `workspace.factor(a.as_view(), ctx)`
when sharing temporary scratch across multiple solvers. Use `SolveWorkspace::prepared`
with the factor's scratch requirement for a fixed budget. These policies cover
temporary storage; repivoting can still require additional factor storage. A rejected
pattern leaves the previous factor intact. If a numeric update fails, reuse the
workspace for the next update.

## Custom ordering and pivots

Use `SymbolicLu::with_options` to choose ordering and block decomposition
once. Create a workspace for each scalar type or pivot policy.

```rust
use gemmstone::sparse::{
    Coo, NumericLuOptions, Ordering, SolveWorkspace, SymbolicLu, SymbolicLuOptions,
};

let mut entries = Coo::<f64, u32>::new(1, 1);
entries.try_push(0, 0, 2.0)?;
let (a, _) = entries.compile_csc()?;
let symbolic = SymbolicLu::with_options(
    a.pattern(),
    SymbolicLuOptions { ordering: Ordering::Natural, use_btf: false },
)?;

let mut workspace = symbolic.workspace(NumericLuOptions::default())?;
let mut ctx = SolveWorkspace::seq();
let factor = workspace.factor(a.as_view(), &mut ctx)?;
assert_eq!(factor.symbolic().nrows(), 1);
# Ok::<(), gemmstone::SolveError>(())
```

A singular pivot identifies the zero-based column of the input matrix,
even when the solver reorders columns within a block.

## Frequency sweeps

Use `PatternBuilder` to share one set of coordinates across real and complex
buffers. For each angular frequency, form `G + iωC` in the same output buffer.
Stamp slots belong to the pattern that produced them.

```rust
use gemmstone::{Complex64, PatternBuilder, SolveError, SolveWorkspace, SparseLuWorkspace};

fn main() -> Result<(), SolveError> {
    let mut builder = PatternBuilder::<u32>::new(1, 1);
    let diagonal = builder.try_push(0, 0)?;
    let (pattern, map) = builder.compile_csc()?;
    let mut g = pattern.filled(0.0_f64);
    let mut c = pattern.filled(0.0_f64);
    g.try_stamp(map.slot(diagonal), 2.0)?;
    c.try_stamp(map.slot(diagonal), 0.25)?;

    let mut y = pattern.filled(Complex64::new(0.0, 0.0));
    let mut workspace = SparseLuWorkspace::analyze(&pattern)?;
    let mut ctx = SolveWorkspace::seq();
    let mut voltage = [Complex64::new(0.0, 0.0)];

    for omega in [0.0, 1.0, 10.0] {
        y.zip_linear(&g, 1.0, &c, Complex64::new(0.0, omega))?;
        let lu = workspace.factor(y.as_view(), &mut ctx)?;
        ctx.solve_into(lu, &[Complex64::new(1.0, 0.0)], &mut voltage)?;

        assert!((voltage[0] * y.values()[0] - 1.0).norm() < 1e-14);
    }
    Ok(())
}
```

## Structured systems

- For symmetric or Hermitian inputs, provide one triangle or matching mirrored
  entries. Use `SparseCholeskyWorkspace` for positive definite systems and
  `SparseLdltWorkspace` for quasi-definite systems.
- For chains, use `BandLuWorkspace` or `BlockCsr::tridiagonal`. For general
  block patterns, `BlockLuWorkspace` caches the mapping to scalar CSC storage.
- For a linear network coupled to nonlinear devices, use `KronWorkspace`
  to eliminate the interior. Keep the condensed system while the interior
  and couplings stay fixed. Reduce each load with `reduce_rhs`, solve for the
  port variables and call `recover` to reconstruct the full solution.
- For matrix-free solves, check the returned `IterativeOutcome` or call
  `ensure_converged()` before using the iterate.
