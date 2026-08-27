#include<stdio.h>
#include <torch/extension.h>

torch::Tensor launch_gemm_v1(torch::Tensor a, torch::Tensor b);
torch::Tensor launch_gemm_v2(torch::Tensor a, torch::Tensor b);
torch::Tensor launch_gemm_v3(torch::Tensor a, torch::Tensor b);
torch::Tensor launch_gemm_v4(torch::Tensor a, torch::Tensor b);
torch::Tensor launch_gemm_v5(torch::Tensor a, torch::Tensor b);
torch::Tensor launch_gemm_v6(torch::Tensor a, torch::Tensor b);
torch::Tensor launch_gemm_v7(torch::Tensor a, torch::Tensor b);
torch::Tensor launch_smem_native_gemm(torch::Tensor a, torch::Tensor b);



__global__ void gemm_v0(const float* A, const float* B, float* C, int M, int N, int K) 
{
    const int x = blockDim.x * blockIdx.x + threadIdx.x;
    const int y = blockDim.y * blockIdx.y + threadIdx.y;

    float* A_start_ptr = (float*)A + blockDim.y * blockIdx.y * K;
    float* B_start_ptr = (float*)B + blockDim.x * blockIdx.x;

    float acc = 0.f;
    if(x < N && y < M){
        for(int i = 0;i < K;i++){
            acc += A_start_ptr[threadIdx.y * K + i] * B_start_ptr[threadIdx.x + i * N];
        }
        C[x + y * N] = acc;
    }
}

torch::Tensor launch_gemm_v0(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda(), "a 必须是 CUDA Tensor");
    TORCH_CHECK(b.is_cuda(), "b 必须是 CUDA Tensor");
    
    int M = a.size(0);
    int N = b.size(1);
    int K = a.size(1);
    auto c = torch::zeros({M, N}, a.options());

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    gemm_v0<<<blocksPerGrid, threadsPerBlock>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M,
        N,
        K
    );

    return c;
}



PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_v0", &launch_gemm_v0, "gemm v0 impl");
    m.def("gemm_v1", &launch_gemm_v1, "gemm v1 impl");
    m.def("gemm_v2", &launch_gemm_v2, "gemm v2 impl");
    m.def("gemm_v3", &launch_gemm_v3, "gemm v3 impl");
    m.def("gemm_v4", &launch_gemm_v4, "gemm v4 impl");
    m.def("gemm_v5", &launch_gemm_v5, "gemm v5 impl");
    m.def("gemm_v6", &launch_gemm_v6, "gemm v6 impl");
    m.def("gemm_v7", &launch_gemm_v7, "gemm v7 impl");
    m.def("smem_native_gemm", &launch_smem_native_gemm, "native");
}