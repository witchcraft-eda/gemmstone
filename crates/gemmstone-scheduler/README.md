# gemmstone-scheduler

Run linear algebra on a persistent CPU thread pool. Use `WorkScheduler`
for job priorities and cooperative cancellation.

```rust
use gemmstone_scheduler::{MemBuffer, MemStack, StackReq, ThreadPool};

let pool = ThreadPool::new(4);
let exec = pool.executor();
let per_lane = StackReq::new_aligned::<f64>(256, 128);
let mut buffer = MemBuffer::new(exec.fission_scratch_req(per_lane));

exec.fission_for_each(12, MemStack::new(&mut buffer), |i, _, stack| {
    let (values, _) = stack.make_aligned_uninit::<f64>(256, 128);
    values[0].write(i as f64);
});
```

The calling thread counts as one lane. Each lane reuses its scratch space
after the previous callback returns.
