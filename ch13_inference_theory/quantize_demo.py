"""
第13章 模型量化与压缩 —— 量化原理演示
运行方式: python quantize_demo.py

本脚本覆盖:
- 浮点数精度对比（FP32/FP16/BF16/INT8/INT4）
- 简单量化实现
- 量化对模型质量的影响
- GGUF 量化使用指南
"""

import torch
import torch.nn as nn


def precision_comparison():
    """浮点数精度对比"""
    print("=" * 60)
    print("13.1 浮点数精度对比")
    print("=" * 60)

    # 模拟不同精度
    x = torch.tensor([0.1234567890, 3.14159265, -0.00001, 65504.0])

    precisions = [
        ("FP32", torch.float32, 4),
        ("FP16", torch.float16, 2),
        ("BF16", torch.bfloat16, 2),
    ]

    print(f"\n  原始值 (FP64): {x.tolist()}")
    for name, dtype, bytes_per in precisions:
        x_cast = x.to(dtype)
        error = (x.to(torch.float64) - x_cast.to(torch.float64)).abs().max().item()
        print(f"  {name} ({bytes_per}B/参数): {x_cast.tolist()}")
        print(f"    最大误差: {error:.2e}")

    # 模型大小估算
    print(f"\n  7B 模型不同精度的大小:")
    param_count = 7e9
    for name, _, bytes_per in precisions:
        size_gb = param_count * bytes_per / (1024 ** 3)
        print(f"    {name}: {size_gb:.1f} GB")

    print(f"    INT8 (1B/参数): {param_count * 1 / (1024 ** 3):.1f} GB")
    print(f"    INT4 (0.5B/参数): {param_count * 0.5 / (1024 ** 3):.1f} GB")
    print()


def simple_quantization():
    """简单量化实现"""
    print("=" * 60)
    print("13.2 量化原理：将浮点数映射到整数")
    print("=" * 60)

    def quantize_int8(tensor):
        """简单的 INT8 对称量化"""
        abs_max = tensor.abs().max()
        scale = abs_max / 127.0
        quantized = torch.round(tensor / scale).to(torch.int8)
        return quantized, scale

    def dequantize_int8(quantized, scale):
        """INT8 反量化"""
        return quantized.float() * scale

    # 模拟权重
    torch.manual_seed(42)
    weight = torch.randn(4, 4) * 0.5

    print(f"\n  原始权重 (FP32):")
    for row in weight.tolist():
        print(f"    [{', '.join(f'{v:>7.4f}' for v in row)}]")

    # 量化
    q_weight, scale = quantize_int8(weight)
    print(f"\n  量化后 (INT8), scale={scale:.6f}:")
    for row in q_weight.tolist():
        print(f"    [{', '.join(f'{v:>4d}' for v in row)}]")

    # 反量化
    dq_weight = dequantize_int8(q_weight, scale)
    error = (weight - dq_weight).abs()
    print(f"\n  反量化后:")
    for row in dq_weight.tolist():
        print(f"    [{', '.join(f'{v:>7.4f}' for v in row)}]")

    print(f"\n  量化误差:")
    print(f"    平均误差: {error.mean().item():.6f}")
    print(f"    最大误差: {error.max().item():.6f}")

    # 内存节省
    fp32_bytes = weight.numel() * 4
    int8_bytes = q_weight.numel() * 1 + 4  # +4 for scale
    print(f"\n  内存: FP32={fp32_bytes}B → INT8={int8_bytes}B (节省 {(1-int8_bytes/fp32_bytes)*100:.0f}%)")
    print()


def gguf_guide():
    """GGUF 量化使用指南"""
    print("=" * 60)
    print("13.3 GGUF 量化指南（Mac 推荐）")
    print("=" * 60)

    gguf_levels = [
        ("Q2_K", 2.5, "~2.7 GB", "较大", "极限压缩"),
        ("Q3_K_M", 3.5, "~3.3 GB", "中等", "性价比较低"),
        ("Q4_K_M", 4.5, "~4.1 GB", "很小", "★ 日常推荐"),
        ("Q5_K_M", 5.5, "~4.8 GB", "极小", "高质量"),
        ("Q6_K", 6.5, "~5.5 GB", "微小", "接近无损"),
        ("Q8_0", 8.0, "~7.2 GB", "几乎无", "最高质量"),
    ]

    print(f"\n  GGUF 量化等级（以 7B 模型为例）:")
    print(f"  {'等级':<10} {'位数':>5} {'大小':>10} {'质量损失':>8} {'推荐'}")
    print("  " + "-" * 50)
    for name, bits, size, loss, note in gguf_levels:
        print(f"  {name:<10} {bits:>4.1f}b {size:>10} {loss:>8} {note}")

    print(f"\n  使用方法:")
    print(f"  # 方式1: 使用 Ollama（最简单）")
    print(f"  ollama run qwen2.5:7b-instruct-q4_K_M")
    print(f"")
    print(f"  # 方式2: 使用 llama.cpp")
    print(f"  ./llama-cli -m qwen2.5-7b-q4_K_M.gguf -p 'Hello'")
    print(f"")
    print(f"  # 方式3: 使用 MLX（Apple 原生）")
    print(f"  mlx_lm.generate --model mlx-community/Qwen2.5-7B-Instruct-4bit")

    print(f"\n💡 Mac 上推荐 Q4_K_M: 质量损失很小，大小只有 FP16 的 ~30%")
    print()


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第13章 模型量化与压缩                                ║")
    print("║     让大模型在有限内存中高效运行                          ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    precision_comparison()
    simple_quantization()
    gguf_guide()

    print("=" * 60)
    print("✅ 量化演示完成！")
    print("   下一章: 第14章 推理部署实战")
    print("=" * 60)


if __name__ == "__main__":
    main()
