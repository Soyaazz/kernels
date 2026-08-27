#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT32(x) TORCH_CHECK(x.scalar_type() == torch::kFloat32, #x " must be float32")

__device__ __forceinline__ void cp_async_16B(float* smem_ptr, const float* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<float4*>(smem_ptr) = *reinterpret_cast<const float4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

// ============================================================
// GEMM v6 (cp.async + Double Buffer)
// ============================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v6(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    __shared__ float A_smem[2][BM][BK];
    __shared__ float B_smem[2][BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    constexpr int THREADS = (BM / TM) * (BN / TN);

    float acc[TM][TN] = {0.f};
    float reg_a[TM];
    float reg_b[TN];

    // --------------------------------------------------------
    // Step 1: Preload Tile 0
    // --------------------------------------------------------
    {
        // Load A Tile 0
        constexpr int A_ITERS = (BM * BK) / 4 / THREADS;
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            int vec_idx = tid + i * THREADS;
            int elem_idx = vec_idx * 4;
            int row = elem_idx / BK;
            int col = elem_idx % BK;

            int global_row = blockIdx.y * BM + row;
            int global_col = col;
            float* dst = &A_smem[0][row][col];

            if (global_row < M && global_col + 3 < K) {
                cp_async_16B(dst, A + global_row * K + global_col);
            } else {
                float tmp[4] = {0.f};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (global_row < M && global_col + j < K) tmp[j] = A[global_row * K + global_col + j];
                }
                *reinterpret_cast<float4*>(dst) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }

        // Load B Tile 0
        constexpr int B_ITERS = (BK * BN) / 4 / THREADS;
#pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {
            int vec_idx = tid + i * THREADS;
            int elem_idx = vec_idx * 4;
            int row = elem_idx / BN;
            int col = elem_idx % BN;

            int global_row = row;
            int global_col = blockIdx.x * BN + col;
            float* dst = &B_smem[0][row][col];

            if (global_row < K && global_col + 3 < N) {
                cp_async_16B(dst, B + global_row * N + global_col);
            } else {
                float tmp[4] = {0.f};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (global_row < K && global_col + j < N) tmp[j] = B[global_row * N + global_col + j];
                }
                *reinterpret_cast<float4*>(dst) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }

        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
    }

    // --------------------------------------------------------
    // Step 2: Main K Loop
    // --------------------------------------------------------
    int current_buffer = 0;

    for (int k_base = 0; k_base < K; k_base += BK) {
        int next_buffer = current_buffer ^ 1;

        // Prefetch next tile
        if (k_base + BK < K) {
            // A next tile
            constexpr int A_ITERS = (BM * BK) / 4 / THREADS;
#pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                int vec_idx = tid + i * THREADS;
                int elem_idx = vec_idx * 4;
                int row = elem_idx / BK;
                int col = elem_idx % BK;

                int global_row = blockIdx.y * BM + row;
                int global_col = k_base + BK + col;
                float* dst = &A_smem[next_buffer][row][col];

                if (global_row < M && global_col + 3 < K) {
                    cp_async_16B(dst, A + global_row * K + global_col);
                } else {
                    float tmp[4] = {0.f};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (global_row < M && global_col + j < K) tmp[j] = A[global_row * K + global_col + j];
                    }
                    *reinterpret_cast<float4*>(dst) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                }
            }

            // B next tile
            constexpr int B_ITERS = (BK * BN) / 4 / THREADS;
#pragma unroll
            for (int i = 0; i < B_ITERS; ++i) {
                int vec_idx = tid + i * THREADS;
                int elem_idx = vec_idx * 4;
                int row = elem_idx / BN;
                int col = elem_idx % BN;

                int global_row = k_base + BK + row;
                int global_col = blockIdx.x * BN + col;
                float* dst = &B_smem[next_buffer][row][col];

                if (global_row < K && global_col + 3 < N) {
                    cp_async_16B(dst, B + global_row * N + global_col);
                } else {
                    float tmp[4] = {0.f};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (global_row < K && global_col + j < N) tmp[j] = B[global_row * N + global_col + j];
                    }
                    *reinterpret_cast<float4*>(dst) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                }
            }

            cp_async_commit();
        }

        // Compute current tile
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                reg_a[m] = A_smem[current_buffer][ty * TM + m][k];
            }

#pragma unroll
            for (int n = 0; n < TN; n += 4) {
                float4 tmp = *reinterpret_cast<float4*>(&B_smem[current_buffer][k][tx * TN + n]);
                reg_b[n + 0] = tmp.x;
                reg_b[n + 1] = tmp.y;
                reg_b[n + 2] = tmp.z;
                reg_b[n + 3] = tmp.w;
            }

#pragma unroll
            for (int m = 0; m < TM; ++m) {
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    acc[m][n] += reg_a[m] * reg_b[n];
                }
            }
        }

        // Wait for next tile
        if (k_base + BK < K) {
            cp_async_wait_all();
            __syncthreads();
            current_buffer = next_buffer;
        }
    }

    // --------------------------------------------------------
    // Step 3: Store C
    // --------------------------------------------------------
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        int global_row = blockIdx.y * BM + ty * TM + m;

#pragma unroll
        for (int n = 0; n < TN; n += 4) {
            int global_col = blockIdx.x * BN + tx * TN + n;

            if (global_row < M && global_col + 3 < N) {
                float4 value = make_float4(acc[m][n + 0], acc[m][n + 1], acc[m][n + 2], acc[m][n + 3]);
                *reinterpret_cast<float4*>(&C[global_row * N + global_col]) = value;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (global_row < M && global_col + j < N) {
                        C[global_row * N + global_col + j] = acc[m][n + j];
                    }
                }
            }
        }
    }
}

// ============================================================
// Launcher
// ============================================================
torch::Tensor launch_gemm_v6(torch::Tensor a, torch::Tensor b) {
    CHECK_CUDA(a);
    CHECK_CUDA(b);
    CHECK_CONTIGUOUS(a);
    CHECK_CONTIGUOUS(b);
    CHECK_FLOAT32(a);
    CHECK_FLOAT32(b);

    TORCH_CHECK(a.dim() == 2, "a must be 2D");
    TORCH_CHECK(b.dim() == 2, "b must be 2D");

    int M = a.size(0);
    int K = a.size(1);
    TORCH_CHECK(b.size(0) == K, "A and B shape mismatch");
    int N = b.size(1);

    auto c = torch::zeros({M, N}, a.options());

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int TM = 8;
    constexpr int TN = 4;

    dim3 threads(BN / TN, BM / TM);
    dim3 blocks((N + BN - 1) / BN, (M + BM - 1) / BM);

    gemm_v6<BM, BN, BK, TM, TN><<<blocks, threads>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M, N, K
    );

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gemm_v6 launch failed: ", cudaGetErrorString(err));
    return c;
}