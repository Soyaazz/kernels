#include<stdio.h>
#include <torch/extension.h>

template<unsigned int BM, unsigned int BN, unsigned int BK>
__global__ void smem_native_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    //每一个线程块计算BM * BN大小的矩阵
    __shared__ float a_smem[BM][BK];
    __shared__ float b_smem[BK][BN];

    int num_tiles = (K + BK - 1) / BK;
    int tid = threadIdx.x + blockDim.x * threadIdx.y;
    int num_threads = blockDim.x * blockDim.y;
    float acc = 0.f;
    #pragma unroll
    for(int k = 0;k < num_tiles;++k){
        // load A
        #pragma unroll
        for(int i = 0; i < BK / BN; ++i){
            int local_idx = i * num_threads + tid;
            int a_row = local_idx / BK;
            int a_col = local_idx % BK;
            int global_a_row = BM * blockIdx.y + a_row;
            int global_a_col = k * BK + a_col;
            if (global_a_row < M && global_a_col < K){
                a_smem[a_row][a_col] = A[global_a_row * K + global_a_col];
            }else{
                a_smem[a_row][a_col] = 0.f;
            }
        }

        #pragma unroll
        for(int i = 0;i < BK / BM; ++i){
            int local_idx = tid + i * num_threads;
            int b_row = local_idx / BN;
            int b_col = local_idx % BN;

            int global_b_row = k * BK + b_row;
            int global_b_col = b_col + blockIdx.x * BN;

            if (global_b_row < K && global_b_col < N){
                b_smem[b_row][b_col] = B[global_b_row * N + global_b_col];
            }else{
                b_smem[b_row][b_col] = 0.f;
            }
        }

        __syncthreads();

        #pragma unroll
        for(int k = 0;k < BK;++k){
            acc += a_smem[threadIdx.y][k] * b_smem[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (blockIdx.x * BN + threadIdx.x < N && blockIdx.y * BM + threadIdx.y < M){
        C[blockIdx.x * BN + threadIdx.x + N *(blockIdx.y * BM + threadIdx.y)] = acc;
    }
}

torch::Tensor launch_smem_native_gemm(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda(), "a 必须是 CUDA Tensor");
    TORCH_CHECK(b.is_cuda(), "b 必须是 CUDA Tensor");
        
    int M = a.size(0);
    int N = b.size(1);
    int K = a.size(1);
    auto c = torch::zeros({M, N}, a.options());

    constexpr unsigned int BLOCK_SIZE = 32;
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    smem_native_gemm<BLOCK_SIZE, 32, 32><<<blocksPerGrid, threadsPerBlock>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M,
        N,
        K
    );


    return c;
}