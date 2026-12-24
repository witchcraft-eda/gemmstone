# gemmstone-metal

Run vector operations and sparse products on Apple GPUs using shared
CPU and GPU buffers. Check availability before choosing a backend.

```rust
use gemmstone_metal::MetalContext;

if let Some(device) = MetalContext::global() {
    println!("Using {}", device.device_name());
}
```

`global()` returns `None` if Metal is unavailable or disabled with
`GEMMSTONE_DISABLE_METAL=1`. Enable `sparse` to use `MetalCsrMatrix` and
`MetalAmgPreconditioner` with iterative solvers.
