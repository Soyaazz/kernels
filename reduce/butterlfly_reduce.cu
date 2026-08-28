#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

template <int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float butterfly_reduce_sum(float val) {
#pragma unroll
    for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, mask);
    }
    return val;
}

// 每个 warp 处理 32 个 float，输出一个 warp sum。
// repeat 用来放大 reduce 本身的开销，减少 kernel launch / global memory 的影响。
__global__ void butterfly_kernel(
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
        // 每轮都构造同样的 32 个输入值，避免上一轮的规约结果参与下一轮。
        float val = base;
        float sum = butterfly_reduce_sum(val);

        // butterfly 最终所有 lane 都拿到完整 sum，
        // 但为了与 tree reduce 的输出语义一致，只让 lane0 写结果。
        if (lane == 0) {
            acc += sum;
        }
    }

    if (lane == 0) {
        y[warp_id] = acc;
    }
}

template<unsigned int NUM_WARPS>
__global__ void butterfly_kernel_2one(const float* input, float* y, int N){
    __shared__ float leader[NUM_WARPS];

    int warp_id = threadIdx.x / 32;
    int lane = threadIdx % 32;
    int global_idx = threadIdx.x + blockDim.x * blockIdx.x;

    float sum = (global_idx < N) ? input[global_idx] : 0.f;
    
    sum = butterfly_reduce_sum<32>(sum);
    //收集当前block内每一个warp的规约
    if(lane == 0){
        leader[warp_id] = sum;
    }
    __syncthreads();
    sum = (lane < NUM_WARPS) ? leader[lane] : 0.f;

    if(warp_id == 0){
        sum = butterfly_reduce_sum<32>(sum);
    }
    if (warp_id == 0 && lane == 0){
        atomicAdd(y, sum);
    }

}

torch::Tensor butterfly_reduce(torch::Tensor x, int64_t repeat) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.numel() % WARP_SIZE == 0,
                "x.numel() must be divisible by 32");
    TORCH_CHECK(repeat > 0, "repeat must be > 0");

    const int num_warps = static_cast<int>(x.numel() / WARP_SIZE);
    

    constexpr int threads = 256; // 8 warps per CTA
    const int total_threads = num_warps * WARP_SIZE;
    const int blocks = (total_threads + threads - 1) / threads;
    
    auto y = torch::empty({num_warps}, x.options());
    butterfly_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        num_warps,
        static_cast<int>(repeat)
    );

    return y;
}