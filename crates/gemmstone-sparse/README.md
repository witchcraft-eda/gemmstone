# gemmstone-sparse

Assemble sparse matrices from triplets, solve systems and reuse the sparsity
pattern when coefficients change.

```rust
use gemmstone_sparse::{Coo, SparseError, SparseLuWorkspace};

fn main() -> Result<(), SparseError> {
    let mut entries = Coo::<f64, u32>::new(2, 2);
    entries.try_push(0, 0, 2.0)?;
    entries.try_push(1, 1, 4.0)?;

    let (a, _) = entries.compile_csc()?;
    let mut workspace = SparseLuWorkspace::analyze(a.pattern())?;
    let mut x = [0.0; 2];

    workspace.factor(a.as_view())?.solve_into(&[6.0, 8.0], &mut x)?;
    assert_eq!(x, [3.0, 2.0]);
    Ok(())
}
```

Keep the factor for new right-hand sides. For frequency sweeps, compile
coordinates once with `PatternBuilder` and combine values with `zip_linear`.
