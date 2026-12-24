# gemmstone #

Solve dense, sparse and matrix-free systems in Rust.

This is a preview and mostly vibe-coded so don't expect this to be the numerically stable thing known to man, once the API is locked down though the plan is to validate and work through the proofs.

This has only really been tested for performance on a M6 Mac Mini, while most other Linux and Apple Silicon systems are likely to work the performance is not going to be good.

- Only M4 and later have SME2 support, so previous systems won't be able to use those kernels.
- The GPU tuning is likely M6-specific, but probably works fine on other modern macOS systems.

```toml
[dependencies]
gemmstone = { git = "https://github.com/witchcraft-eda/gemmstone.git" }
```

The defaults are `dense`, `sparse` and `scheduler`, use `full` for all modules.

| Feature   | What it provides                                         |
|:--------- |:-------------------------------------------------------- |
| fixed     | Small real systems stored in arrays                      |
| matrix    | Owned matrices, columns and structured views             |
| kernels   | Accelerated products, rank updates and triangular solves |
| dense     | Direct solves, least squares and spectral decompositions |
| iterative | Matrix-free Krylov solvers                               |
| sparse    | Sparse assembly, direct solves, and preconditioners.     |
| scheduler | Thread pools, cancellation and work scheduling           |
| metal     | Apple GPU kernels and, with `sparse`, GPU operators      |

Add `serde` separately to serialize supported types in enabled modules.

## Development ##

For a local checkout, put [Broomstick](https://github.com/witchcraft-eda/broomstick)
beside `gemmstone`.

Run `cargo test --workspace --all-features` from this directory.

The [external test suites](tools/gemmstone-oss-suites/README.md) cover BLAS, LAPACK and SuiteSparse.

## License ##

The AGPL license is a placeholder, while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing ##

Until the license situation is clarified, we don't accept non-trivial patches but feel free to make a pull request and we can have that conversation together and resolve the license in the direction that you would like it to go.

### User Chip Designs, Scripts & Runtime Boundary Notice ##

- **User Data & Design Outputs:** Running `gemmstone` (directly or inside downstream solvers
  and services) on your circuits, meshes, matrices, or scientific datasets does **not**
  subject your designs, netlists, waveforms, or simulation outputs (`.sch`, `.cir`, `.va`,
  `.v`, `.raw`, `.csv`, `.gds`, `.cdl`, `.scs`, `.edareview`) to `AGPL-3.0-or-later`.
- **External Tools & Client Scripts:** Invoking tools backed by `gemmstone` over CLI, files,
  IPC, or via the `Apache-2.0` Python/Ruby client SDKs does **not** subject external user
  scripts to `AGPL-3.0-or-later`.
