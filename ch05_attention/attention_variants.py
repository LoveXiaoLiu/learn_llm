"""
第5章 注意力机制 —— 注意力变体对比
运行方式: python attention_variants.py

本脚本覆盖:
- MHA vs MQA vs GQA 的参数量对比
- 不同头数配置的效果对比
- KV Cache 内存对比
- 注意力权重可视化
- 大模型实际配置参考
"""

import torch
import torch.nn as nn
import math
from dataclasses import dataclass


def attention_variants_comparison():
    """MHA vs MQA vs GQA 详细对比"""
    print("=" * 60)
    print("注意力变体参数量对比")
    print("=" * 60)

    @dataclass
    class Config:
        name: str
        d_model: int
        num_heads: int
        num_kv_heads: int

    # 模拟 7B 模型的配置
    configs = [
        Config("MHA",           3584, 28, 28),
        Config("GQA (g=7)",     3584, 28, 4),    # Qwen2.5-7B 实际配置
        Config("GQA (g=14)",    3584, 28, 2),
        Config("MQA",           3584, 28, 1),
    ]

    print(f"\n  模拟 7B 模型: d_model=3584, num_heads=28, head_dim=128")
    print()

    print(f"  {'变体':<16} {'Q头数':>6} {'KV头数':>6} {'Q参数':>12} {'KV参数':>12} "
          f"{'O参数':>12} {'总参数':>14} {'KV节省':>8}")
    print("  " + "-" * 90)

    mha_kv = None
    for cfg in configs:
        head_dim = cfg.d_model // cfg.num_heads

        # Q 投影参数: d_model × (num_heads × head_dim)
        q_params = cfg.d_model * (cfg.num_heads * head_dim)
        # KV 投影参数: d_model × (num_kv_heads × head_dim) × 2
        kv_params = cfg.d_model * (cfg.num_kv_heads * head_dim) * 2
        # O 投影参数: (num_heads × head_dim) × d_model
        o_params = (cfg.num_heads * head_dim) * cfg.d_model
        total = q_params + kv_params + o_params

        if mha_kv is None:
            mha_kv = kv_params
        saving = (1 - kv_params / mha_kv) * 100

        print(f"  {cfg.name:<16} {cfg.num_heads:>6} {cfg.num_kv_heads:>6} "
              f"{q_params:>12,} {kv_params:>12,} {o_params:>12,} "
              f"{total:>14,} {saving:>7.1f}%")

    print()


def kv_cache_memory_analysis():
    """KV Cache 内存分析"""
    print("=" * 60)
    print("KV Cache 内存分析")
    print("=" * 60)

    @dataclass
    class ModelConfig:
        name: str
        num_layers: int
        num_kv_heads: int
        head_dim: int

    models = [
        ModelConfig("Qwen2.5-0.5B", 24, 2, 64),
        ModelConfig("Qwen2.5-1.5B", 28, 2, 128),
        ModelConfig("Qwen2.5-7B", 28, 4, 128),
        ModelConfig("LLaMA-3-8B", 32, 8, 128),
        ModelConfig("Qwen2.5-72B", 80, 8, 128),
    ]

    seq_lengths = [1024, 4096, 8192, 32768, 131072]

    print(f"\n  KV Cache 内存 (FP16, 单位: MB)")
    print(f"  公式: 2 × layers × kv_heads × head_dim × seq_len × 2 bytes")
    print()

    header = f"  {'模型':<16}"
    for sl in seq_lengths:
        header += f"  {sl:>7}"
    print(header)
    print("  " + "-" * (16 + 9 * len(seq_lengths)))

    for model in models:
        row = f"  {model.name:<16}"
        for sl in seq_lengths:
            # 2 (K+V) × layers × kv_heads × head_dim × seq_len × 2 (bytes per fp16)
            mem_bytes = 2 * model.num_layers * model.num_kv_heads * model.head_dim * sl * 2
            mem_mb = mem_bytes / (1024 * 1024)
            if mem_mb >= 1024:
                row += f"  {mem_mb / 1024:>6.1f}G"
            else:
                row += f"  {mem_mb:>6.1f}M"
        print(row)

    print(f"\n💡 观察:")
    print(f"   - KV Cache 随序列长度线性增长")
    print(f"   - GQA 大幅减少了 KV Cache 内存（Qwen2.5-7B 只有 4 个 KV 头）")
    print(f"   - 长序列场景下 KV Cache 可能占据 GB 级内存")
    print()


def real_model_configs():
    """真实大模型的注意力配置"""
    print("=" * 60)
    print("真实大模型的注意力配置")
    print("=" * 60)

    models = [
        ("GPT-2", 768, 12, 12, 64, "MHA", "绝对位置"),
        ("BERT-base", 768, 12, 12, 64, "MHA", "绝对位置"),
        ("LLaMA-7B", 4096, 32, 32, 128, "MHA", "RoPE"),
        ("LLaMA-2-7B", 4096, 32, 32, 128, "MHA+GQA(70B)", "RoPE"),
        ("LLaMA-3-8B", 4096, 32, 8, 128, "GQA", "RoPE"),
        ("Mistral-7B", 4096, 32, 8, 128, "GQA+SWA", "RoPE"),
        ("Qwen2.5-0.5B", 896, 14, 2, 64, "GQA", "RoPE"),
        ("Qwen2.5-7B", 3584, 28, 4, 128, "GQA", "RoPE"),
        ("Qwen2.5-72B", 8192, 64, 8, 128, "GQA", "RoPE"),
    ]

    print(f"\n  {'模型':<16} {'d_model':>8} {'Q头':>5} {'KV头':>5} "
          f"{'head_dim':>9} {'注意力类型':<14} {'位置编码'}")
    print("  " + "-" * 75)

    for name, d, qh, kvh, hd, attn_type, pos_enc in models:
        print(f"  {name:<16} {d:>8} {qh:>5} {kvh:>5} {hd:>9} {attn_type:<14} {pos_enc}")

    print(f"\n💡 趋势:")
    print(f"   - 2023 年后的模型基本都使用 GQA + RoPE")
    print(f"   - head_dim 统一为 128（甚至更大）")
    print(f"   - KV 头数通常为 4-8，远小于 Q 头数")
    print()


def attention_weight_patterns():
    """可视化注意力权重模式"""
    print("=" * 60)
    print("注意力权重模式可视化")
    print("=" * 60)

    # 模拟不同的注意力模式
    seq_len = 8
    tokens = ["BOS", "今", "天", "天", "气", "真", "好", "EOS"]

    print(f"\n  序列: {tokens}")

    # 模式1: 局部注意力（关注相邻 Token）
    print(f"\n  模式1: 局部注意力（关注相邻 Token）")
    print(f"  {'':>6}", end="")
    for t in tokens:
        print(f"  {t:>4}", end="")
    print()
    for i in range(seq_len):
        print(f"  {tokens[i]:>4}:", end="")
        for j in range(seq_len):
            if j > i:  # 因果掩码
                val = 0.0
            elif abs(i - j) <= 1:
                val = 0.4 if i == j else 0.3
            else:
                val = 0.05
            # 归一化
            bar = "█" if val > 0.2 else "▒" if val > 0.03 else "░"
            print(f"  {bar:>4}", end="")
        print()

    # 模式2: 全局注意力（关注 BOS/关键词）
    print(f"\n  模式2: 全局注意力（关注句首/关键词）")
    print(f"  {'':>6}", end="")
    for t in tokens:
        print(f"  {t:>4}", end="")
    print()
    for i in range(seq_len):
        print(f"  {tokens[i]:>4}:", end="")
        for j in range(seq_len):
            if j > i:
                val = 0.0
            elif j == 0:
                val = 0.3  # 总是关注 BOS
            elif i == j:
                val = 0.2  # 关注自己
            else:
                val = 0.05
            bar = "█" if val > 0.2 else "▒" if val > 0.03 else "░"
            print(f"  {bar:>4}", end="")
        print()

    print(f"\n💡 不同的注意力头会学习不同的模式:")
    print(f"   - 有的头关注局部上下文（相邻词）")
    print(f"   - 有的头关注全局信息（句首 Token）")
    print(f"   - 有的头关注特定语法结构（主谓、动宾等）")
    print(f"   - 这就是多头注意力的价值所在！")
    print()


def flash_attention_demo():
    """FlashAttention 使用演示"""
    print("=" * 60)
    print("FlashAttention / PyTorch SDPA")
    print("=" * 60)

    print(f"\n  PyTorch 2.0+ 提供了 F.scaled_dot_product_attention")
    print(f"  它会自动选择最优实现:")
    print(f"    - FlashAttention (CUDA)")
    print(f"    - Memory-Efficient Attention")
    print(f"    - Math fallback (CPU/MPS)")
    print()

    batch, heads, seq_len, head_dim = 2, 8, 128, 64

    Q = torch.randn(batch, heads, seq_len, head_dim)
    K = torch.randn(batch, heads, seq_len, head_dim)
    V = torch.randn(batch, heads, seq_len, head_dim)

    # 使用 PyTorch 内置的 SDPA
    output = torch.nn.functional.scaled_dot_product_attention(
        Q, K, V,
        is_causal=True
    )
    print(f"  输入: Q/K/V = [{batch}, {heads}, {seq_len}, {head_dim}]")
    print(f"  输出: {output.shape}")

    # 手动实现对比
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
    mask = torch.tril(torch.ones(seq_len, seq_len))
    scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = torch.softmax(scores, dim=-1)
    output_manual = torch.matmul(weights, V)

    # 验证一致性
    diff = (output - output_manual).abs().max().item()
    print(f"\n  手动实现与 SDPA 的最大差异: {diff:.8f}")
    print(f"  一致性: {'✅ 通过' if diff < 1e-5 else '⚠️ 有微小差异（数值精度）'}")

    print(f"\n💡 在 Apple Silicon 上:")
    print(f"   - MPS 后端有自己的注意力优化")
    print(f"   - MLX 框架内置了针对 Apple GPU 优化的注意力实现")
    print(f"   - 第14章推理部署会详细讲解 Apple Silicon 上的优化策略")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第5章 注意力机制 —— 变体对比与分析                   ║")
    print("║     MHA/MQA/GQA 对比, KV Cache 分析, 真实模型配置       ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    attention_variants_comparison()
    kv_cache_memory_analysis()
    real_model_configs()
    attention_weight_patterns()
    flash_attention_demo()

    print("=" * 60)
    print("✅ 注意力变体对比分析完成！")
    print("   接下来运行 kv_cache_demo.py 观察 KV Cache 的实际加速效果")
    print("=" * 60)


if __name__ == "__main__":
    main()
