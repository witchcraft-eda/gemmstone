# gemmstone-fixed

Solve small real systems with pivoted LU and fixed-size arrays. The factor
retains the original matrix to check each solution without heap allocation.

```rust
use gemmstone_fixed::{Lu, SolveError};

fn main() -> Result<(), SolveError> {
    let lu = Lu::new([[2.0_f64, 0.0], [0.0, 4.0]])?;
    let mut x = [0.0; 2];

    lu.solve(&[6.0, 8.0], &mut x)?;
    assert_eq!(x, [3.0, 2.0]);
    Ok(())
}
```
