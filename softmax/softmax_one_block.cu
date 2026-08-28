#include<cuda_runtime.h>

/**
    还有一点问题，这里只支持单个block，失去了GPU的并行度，我们其实希望可以启动多个block

    思考：
    为了实现多个block，我们在规约的过程中需要获取局部的 max_i l_i
    而shared mem只能在同一个thread block中使用，所以我们需要将数据写入HBM来实现每一个block都可以获取其他，
    block的max 与 l
    也就是申请一个新的空间分别存每一个thread block的max与l,
    最后再进行一次reduce才可以。
*/

template<unsigned int kWarpSize = 32>
__device__ __forceinline__ float warp_reduce_max(float val){
    for(int off = kWarpSize >> 1; off >= 1; off >>= 1){
        val = fmaxf(__shfl_xor_sync(0xffffffff, val, off), val);
    }
    return val;
}

template<unsigned int kWarpSize = 32>
__device__ __forceinline__ float warp_reduce_sum(float val){
    for(int off = kWarpSize >> 1; off >= 1; off >>= 1){
        val += __shfl_xor_sync(0xffffffff, val, off);
    }
    return val;
}

template<unsigned int NUM_WARPS>
__global__ void softmax_kernel(const float* input, float* output, int N) {
    int tid = threadIdx.x + blockDim.x * blockIdx.x;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    __shared__ float max_nums[NUM_WARPS];
    __shared__ float local_sum[NUM_WARPS];
    __shared__ float block_max;
    __shared__ float block_sum;

    float thread_max = -INFINITY;
    #pragma unroll
    for(int i = tid; i < N; i += blockDim.x){
        thread_max = fmaxf(input[i], thread_max);
    }
    float warp_max = warp_reduce_max<32>(thread_max);

    if(lane == 0){
        //每一个warp的第一个线程对smem写入
        max_nums[warp] = warp < NUM_WARPS ? warp_max : -INFINITY;
    }
    __syncthreads();
    if (warp == 0){
        //第一个warp进行规约
        thread_max = lane < NUM_WARPS ? max_nums[lane] : -INFINITY;
        thread_max = warp_reduce_max<32>(thread_max);
        if (lane == 0) block_max = thread_max;
    }
    __syncthreads();
    //计算local_sum
    #pragma unroll
    float sum = 0.f;
    
    for(int i = tid;i < N; i+= blockDim.x){
        sum += __expf(input[i] - block_max);
    }

    float warp_sum = warp_reduce_sum<32>(sum);
    if (lane == 0){
        local_sum[warp] = warp < NUM_WARPS ? warp_sum : 0.f;
    }
    __syncthreads();

    if (warp == 0){
        warp_sum = lane < NUM_WARPS ? local_sum[lane] : 0.f;

        warp_sum = warp_reduce_sum<32>(warp_sum);
        if (lane == 0){
            block_sum = warp_sum;
        }
    }
    __syncthreads();

    //写入
    #pragma unroll
    for(int i = tid;i < N; i+= blockDim.x){
        output[i] = __expf(input[i] - block_max) / block_sum;
    }
}

