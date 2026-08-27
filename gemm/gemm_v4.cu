#include<stdio.h>
#include <torch/extension.h>

/**
    利用float4合并访存,
    在利用float4 合并访存的时候，由于A矩阵需要按 列 取，这里我们不能使用float4一次进行读取，
    那么可以考虑讲A矩阵读入 smem的时候进行一次转置，这样我们就可以实现按 行读取一次float4了
*/
template<unsigned int BM, unsigned int BN, unsigned int BK, unsigned int TM, unsigned int TN>
__global__ void gemm_v4(const float* A, const float* B, float* C, const int M, const int N, const int K){
    
    __shared__ float a_shared[BK][BM];
    __shared__ float b_shared[BK][BN];

    //暂存当前线程计算的结果
    float acc[TM][TN] = {0.f};
    float reg_a[TM];
    float reg_b[TN];

    //一维的线程索引 0-63
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int num_threads = (BM / TM) * (BN / TN); // 8个线程

    for(int bk = 0; bk < K; bk += BK){
        #pragma unroll
        for(int i = 0;i < (BM * BK) / ((BM / TM) * (BN / TN)) / 4;++i){
            int local_idx = tid + i * num_threads;
            int a_row = local_idx / (BK / 4);
            int a_col = (local_idx % (BK / 4)) * 4;
            
            int global_a_row = blockIdx.y * BM + a_row;
            int global_a_col = bk + a_col;

            float4 temp;
            if(global_a_col < K && global_a_row < M){
                temp = *reinterpret_cast<const float4*>(&A[global_a_row * K + global_a_col]);
            }else{
                temp = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            //写入
            a_shared[a_col + 0][a_row] = temp.x;
            a_shared[a_col + 1][a_row] = temp.y;
            a_shared[a_col + 2][a_row] = temp.z;
            a_shared[a_col + 3][a_row] = temp.w;
        }
        
        #pragma unroll
        for(int i = 0;i < (BN * BK) / ((BM / TM) * (BN / TN)) / 4;++i){
            int local_idx = (tid + i * num_threads) * 4;
            int b_col = local_idx % BN;
            int b_row = local_idx / BN;

            int global_b_col = blockIdx.x * BN + b_col;
            int global_b_row = bk + b_row;
            
            if (global_b_col < N && global_b_row < K){
                *reinterpret_cast<float4*>(&b_shared[b_row][b_col]) = *reinterpret_cast<const float4*>(&B[global_b_row * N + global_b_col]);
            }else{
                *reinterpret_cast<float4*>(&b_shared[b_row][b_col]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for(int i = 0;i < TM; i += 4){
                //a_shared的第k列
                // reg_a[i] = a_shared[threadIdx.y * TM + i][k];
                *reinterpret_cast<float4*>(&reg_a[i]) = *reinterpret_cast<const float4*>(&a_shared[k][threadIdx.y * TM + i]);
            }

            #pragma unroll
            for(int i = 0;i < TN;i += 4){
                *reinterpret_cast<float4*>(&reg_b[i]) = *reinterpret_cast<float4*>(&b_shared[k][threadIdx.x * TN + i]);
            }

            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    acc[m][n] += reg_a[m] * reg_b[n];
                }
            }
        }
        __syncthreads();
    }

    //写回矩阵
    #pragma unroll
    for(int m = 0; m < TM; ++m){
        int global_row = blockIdx.y * BM + threadIdx.y * TM + m;
        for(int n = 0;n < TN; n += 4){
            int global_col = blockIdx.x * BN + threadIdx.x * TN + n;
            if (global_row < M && global_col < N) {
                *reinterpret_cast<float4*>(&C[global_row * N + global_col]) = *reinterpret_cast<float4*>(&acc[m][n]);
            }
        }
    }

}

torch::Tensor launch_gemm_v4(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda(), "a 必须是 CUDA Tensor");
    TORCH_CHECK(b.is_cuda(), "b 必须是 CUDA Tensor");
    
    int M = a.size(0);
    int N = b.size(1);
    int K = a.size(1);
    auto c = torch::zeros({M, N}, a.options());

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int TM = 4;
    constexpr int TN = 4;

    dim3 threadsPerBlock(BN / TN, BM / TM);
    dim3 blocksPerGrid((N + BN - 1) / BN, (M + BM - 1) / BM);

    gemm_v4<BM, BN, BK, TM, TN><<<blocksPerGrid, threadsPerBlock>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M,
        N,
        K
    );


    return c;
}

