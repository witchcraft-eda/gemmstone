
struct BatchedTapedParams {
    unsigned int n;
    unsigned int num_slots;
    unsigned int batch_size;
    unsigned int stride;
    unsigned int num_fwd_ops;
    float min_pivot_f32;
    unsigned int mode;
    unsigned int lds_slots;
    double min_pivot_f64;
};

static_assert(sizeof(uint2) == 8, "uint2 ABI size");
static_assert(sizeof(BatchedTapedParams) == 40, "BatchedTapedParams ABI size");

// Bank-conflict-free XOR swizzle for 32-lane wave32 split-planar LDS rows:
// `(row << 5) + (lane ^ (row & 31u))` maps lanes 0..31 bijectively across all 32 LDS banks.
__device__ __forceinline__ unsigned int lds_swiz32(unsigned int row, unsigned int lane) {
    return (row << 5) + (lane ^ (row & 31u));
}
