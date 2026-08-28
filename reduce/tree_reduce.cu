#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

template <int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float tree_reduce_sum(float val) {
#pragma unroll
    for(int off = kWarpSize >> 1; off >= 1; off >>= 1){
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    return val;
}

__global__ void tree_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int num_warps,
    int repeat
) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = global_tid >> 5;
    int lane = threadIdx.x & 31;

    if (warp_id >= num_warps) return;

    float base = x[warp_id * WARP_SIZE + lane];
    float acc = 0.0f;

#pragma unroll 1
    for (int r = 0; r < repeat; ++r) {
        float val = base;
        float sum = tree_reduce_sum(val);

        // tree reduce 中只有 lane0 的最终结果是完整 warp sum。
        if (lane == 0) {
            acc += sum;
        }
    }

    if (lane == 0) {
        y[warp_id] = acc;
    }
}

torch::Tensor tree_reduce(torch::Tensor x, int64_t repeat) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.numel() % WARP_SIZE == 0,
                "x.numel() must be divisible by 32");
    TORCH_CHECK(repeat > 0, "repeat must be > 0");

    const int num_warps = static_cast<int>(x.numel() / WARP_SIZE);
    auto y = torch::empty({num_warps}, x.options());

    constexpr int threads = 256;
    const int total_threads = num_warps * WARP_SIZE;
    const int blocks = (total_threads + threads - 1) / threads;

    tree_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        num_warps,
        static_cast<int>(repeat)
    );

    return y;
}

