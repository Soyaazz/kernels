import os
import torch
from torch.utils.cpp_extension import load

# =====================================================================
# 0. 基本设置
# =====================================================================
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# =====================================================================
# 1. 编译并加载 CUDA 模块
# =====================================================================
cu_files = ["kernels.cu"]

for file_path in cu_files:
    assert os.path.exists(file_path), f"未找到 CUDA 文件: {file_path}"

print("正在编译并加载 CUDA 模块...")
custom_module = load(
    name="warp_reduce_extension",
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
# 3. 横向对比主逻辑
# =====================================================================
def run_horizontal_benchmark():
    assert torch.cuda.is_available(), "必须在支持 CUDA 的设备上运行！"
    device = torch.device("cuda")

    # 每个 warp 处理 32 个 float
    # num_warps 越大，GPU 并行度越高
    test_cases = [
        256,
        1024,
        4096,
        16384,
        65536,
    ]

    # repeat 放大 shuffle reduce 本身的成本
    inner_repeat = 100

    kernels = {
        "Butterfly XOR": lambda X: custom_module.butterfly_reduce(X, inner_repeat),
        "Tree DOWN": lambda X: custom_module.tree_reduce(X, inner_repeat),
    }

    col_width = 20
    header_cols = [
        f"{'Num Warps':<14}",
        f"{'Num Elements':<16}",
    ] + [f"{name + ' (ms)':<{col_width}}" for name in kernels.keys()]
    header_str = " | ".join(header_cols)
    divider = "-" * len(header_str)

    print(f"当前 GPU: {torch.cuda.get_device_name(0)}")
    print(f"inner_repeat: {inner_repeat}")
    print(divider)
    print(header_str)
    print(divider)

    for num_warps in test_cases:
        num_elements = num_warps * 32
        X = torch.randn(
            num_elements,
            device=device,
            dtype=torch.float32,
        )

        row_cells = [
            f"{num_warps:<14}",
            f"{num_elements:<16}",
        ]

        # -------------------------------------------------------------
        # 正确性校验
        # PyTorch baseline:
        # 每 32 个元素为一组做 sum，再乘 inner_repeat
        # -------------------------------------------------------------
        ref_out = X.view(-1, 32).sum(dim=1) * inner_repeat

        for name, func in kernels.items():
            try:
                out = func(X)

                if out.shape != ref_out.shape:
                    cell_text = "FAIL (Shape)"
                else:
                    is_correct = torch.allclose(
                        ref_out,
                        out,
                        rtol=1e-4,
                        atol=1e-3,
                    )

                    if not is_correct:
                        max_diff = (ref_out - out).abs().max().item()
                        cell_text = f"FAIL (Diff:{max_diff:.3e})"
                    else:
                        t_ms = benchmark_func(func, args=(X,))
                        cell_text = f"{t_ms:.6f}"

            except Exception as e:
                print(f"\n{name} error: {e}")
                cell_text = "ERROR (Crash)"

            row_cells.append(f"{cell_text:<{col_width}}")

        print(" | ".join(row_cells))

    print(divider)

    # =================================================================
    # 4. 单个固定规模做更直观的速度比
    # =================================================================
    num_warps = 16384
    X = torch.randn(num_warps * 32, device=device, dtype=torch.float32)

    t_xor = benchmark_func(
        custom_module.butterfly_reduce,
        args=(X, inner_repeat),
        warmup=50,
        reps=200,
    )

    t_down = benchmark_func(
        custom_module.tree_reduce,
        args=(X, inner_repeat),
        warmup=50,
        reps=200,
    )

    print()
    print("固定规模对比:")
    print(f"Num Warps      : {num_warps}")
    print(f"Butterfly XOR  : {t_xor * 1000:.3f} us")
    print(f"Tree DOWN      : {t_down * 1000:.3f} us")
    print(f"XOR / DOWN     : {t_xor / t_down:.4f}x")


if __name__ == "__main__":
    run_horizontal_benchmark()