import os
import torch
from torch.utils.cpp_extension import load

# =====================================================================
# 0. 精度对齐设置 (关键)
# 关闭 TF32 (TensorFloat-32)，确保 PyTorch Baseline 使用纯 FP32 
# 计算，这样才能与你的自定义 CUDA 算子进行严格的 1e-3 精度比对。
# =====================================================================
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# =====================================================================
# 1. 编译并加载 CUDA 模块
# =====================================================================
cu_files = ["gemm_v0.cu", "gemm_v1.cu", "gemm_v2.cu", "gemm_v3.cu", "gemm_v4.cu", "gemm_v5.cu", "gemm_v6.cu", "gemm_v7.cu", "demo.cu"]

for file_path in cu_files:
    assert os.path.exists(file_path), f"未找到 CUDA 文件: {file_path}"

print("正在编译并加载 CUDA 模块...")
custom_module = load(
    name="custom_cuda_extension",
    sources=cu_files,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)
print("模块加载成功！\n")

# =====================================================================
# 2. CUDA 测速函数
# =====================================================================
def benchmark_func(func, args=(), warmup=25, reps=100):
    for _ in range(warmup):
        _ = func(*args)
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(reps):
        _ = func(*args)
    end_event.record()

    torch.cuda.synchronize()
    return start_event.elapsed_time(end_event) / reps

# =====================================================================
# 3. 横向对比主逻辑（含严格正确性校验）
# =====================================================================
def run_horizontal_benchmark():
    assert torch.cuda.is_available(), "必须在支持 CUDA 的设备上运行！"
    device = torch.device("cuda")

    # 测试 Shape 集合 (M, N, K)
    shapes = [
        (1, 4096, 4096),       # Decode B=1
        (1, 11008, 4096),      # Decode FFN
        (32, 4096, 4096),      # Decode B=32
        (128, 4096, 4096),     # Prefill Short
        (2048, 4096, 4096),    # Prefill Long
    ]

    kernels = {
        "PyTorch": lambda A, B: torch.matmul(A, B),
        "gemm_v0": lambda A, B: custom_module.gemm_v0(A, B),
        "gemm_v1": lambda A, B: custom_module.gemm_v1(A, B),
        "gemm_v2": lambda A, B: custom_module.gemm_v2(A, B),
        "gemm_v3": lambda A, B: custom_module.gemm_v3(A, B),
        "demo": lambda A, B: custom_module.smem_native_gemm(A, B),
    }

    # 动态构建表格样式 (加宽列以便完整显示 FAIL 的附带信息)
    col_width = 16
    header_cols = [f"{'Shape (M x N x K)':<20}"] + [f"{name + ' (ms)':<{col_width}}" for name in kernels.keys()]
    header_str = " | ".join(header_cols)
    divider = "-" * len(header_str)

    print(f"当前 GPU: {torch.cuda.get_device_name(0)}")
    print(divider)
    print(header_str)
    print(divider)

    for M, N, K in shapes:
        shape_str = f"{M} x {N} x {K}"
        row_cells = [f"{shape_str:<20}"]

        # 初始化输入数据
        A = torch.randn(M, K, device=device, dtype=torch.float32)
        B = torch.randn(K, N, device=device, dtype=torch.float32)

        # 1. 跑出基准正确结果 (PyTorch)
        ref_out = kernels["PyTorch"](A, B)

        # 2. 遍历测试每个算子
        
        for name, func in kernels.items():
            torch.cuda.empty_cache() # 强制刷新显存池
            if name == "PyTorch":
                # PyTorch 作为基准，直接测速
                t_ms = benchmark_func(func, args=(A, B))
                row_cells.append(f"{t_ms:<{col_width}.3f}")
                continue

            # 对自定义算子进行严格验证
            try:
                out = func(A, B)
                
                # 校验一：输出维度是否正确
                if out.shape != ref_out.shape:
                    cell_text = "FAIL (Shape)"
                else:
                    # 校验二：数值是否正确 (放宽一定误差以兼容浮点累加重排)
                    is_correct = torch.allclose(ref_out, out, rtol=1e-3, atol=1e-3)
                    if not is_correct:
                        max_diff = (ref_out - out).abs().max().item()
                        cell_text = f"FAIL (Diff:{max_diff:.2f})"
                    else:
                        # 只有通过了全部校验，才去测速并输出时间
                        t_ms = benchmark_func(func, args=(A, B))
                        cell_text = f"{t_ms:.3f}"
            
            except Exception as e:
                # 捕获 C++ 越界、段错误等严重异常
                cell_text = "ERROR (Crash)"

            row_cells.append(f"{cell_text:<{col_width}}")

        print(" | ".join(row_cells))

    print(divider)

if __name__ == "__main__":
    run_horizontal_benchmark()