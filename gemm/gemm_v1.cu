#include<stdio.h>
#include <torch/extension.h>

template<unsigned int BLOCK_SIZE>
__global__ void gemm_v1(const float* A, const float* B, float* C, const int M, const int N, const int K){
    int x = threadIdx.y + blockIdx.y * blockDim.y;
    int y = threadIdx.x + blockIdx.x * blockDim.x;

    float* A_start_ptr = (float*)A + blockDim.y * blockIdx.y * K;
    float* B_start_ptr = (float*)B + blockDim.x * blockIdx.x;

    __shared__ float a_shared[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float b_shared[BLOCK_SIZE][BLOCK_SIZE];

    int numTiles = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;

    float acc = 0.f;
    for(int i = 0;i < numTiles;i++){
        int k_a = i * BLOCK_SIZE + threadIdx.x;
        int k_b = i * BLOCK_SIZE + threadIdx.y;

        if(k_a < K && x < M){
            a_shared[threadIdx.y][threadIdx.x] = A_start_ptr[threadIdx.y * K + k_a];
        }else{
            a_shared[threadIdx.y][threadIdx.x] = 0.f;
        }
        
        if(k_b < K && y < N){
            b_shared[threadIdx.y][threadIdx.x] = B_start_ptr[k_b * N + threadIdx.x];
        }else{
            b_shared[threadIdx.y][threadIdx.x] = 0.f;
        }
        __syncthreads();
        
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            acc += a_shared[threadIdx.y][k] * b_shared[k][threadIdx.x];
        }
        __syncthreads();
    }
    
    if (x < M && y < N) {
        C[x * N + y] = acc;
    }
}

torch::Tensor launch_gemm_v1(torch::Tensor a, torch::Tensor b) {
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

    gemm_v1<BLOCK_SIZE><<<blocksPerGrid, threadsPerBlock>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M,
        N,
        K
    );


    return c;
}

