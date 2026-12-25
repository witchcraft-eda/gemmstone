# gemmstone-fixed

Solve small real or complex systems with pivoted LU and fixed-size arrays in
`#![no_std]` environments. By default the factor retains the original matrix to
verify componentwise backward error without heap allocation; use
`Lu::new_unchecked` when you want half the stack footprint without post-solve
validation.

```rust
use gemmstone_fixed::{Lu, SolveError};

fn main() -> Result<(), SolveError> {
    let lu = Lu::new([[2.0_f64, 0.0], [0.0, 4.0]])?;
    let x = lu.solve_array(&[6.0, 8.0])?;

    assert_eq!(x, [3.0, 2.0]);
    assert_eq!(lu.determinant(), 8.0);
    Ok(())
}
```
