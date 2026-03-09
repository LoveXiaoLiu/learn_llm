"""
第5章 注意力机制 —— KV Cache 推理加速演示
运行方式: python kv_cache_demo.py

本脚本覆盖:
- 无 KV Cache 的自回归生成（重复计算）
- 有 KV Cache 的自回归生成（增量计算）
- 两者的速度对比
- KV Cache 内存开销分析
- Prefill + Decode 两阶段流程
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time


class SimpleAttentionNoCaching(nn.Module):
    """无 KV Cache 的注意力层（每次重新计算所有 K/V）"""

    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        """每次输入完整序列，重新计算所有 Q/K/V"""
        batch, seq_len, _ = x.shape

        Q = self.W_Q(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_K(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_V(x).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V)

        output = output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.W_O(output)


class SimpleAttentionWithCache(nn.Module):
    """有 KV Cache 的注意力层（增量计算）"""

    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None):
        """
        x: 新的 Token 嵌入 [batch, new_seq_len, d_model]
           prefill 阶段: new_seq_len = prompt_len
           decode 阶段: new_seq_len = 1
        kv_cache: (K_cached, V_cached) 或 None
        """
        batch, new_seq_len, _ = x.shape

        # 只计算新 Token 的 Q/K/V
        Q_new = self.W_Q(x).view(batch, new_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K_new = self.W_K(x).view(batch, new_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V_new = self.W_V(x).view(batch, new_seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 拼接缓存
        if kv_cache is not None:
            K_cached, V_cached = kv_cache
            K = torch.cat([K_cached, K_new], dim=2)  # [batch, heads, total_seq, head_dim]
            V = torch.cat([V_cached, V_new], dim=2)
        else:
            K, V = K_new, V_new

        # 更新缓存
        new_cache = (K.detach(), V.detach())

        # 计算注意力（Q 只有新 Token，K/V 包含所有历史）
        total_seq_len = K.size(2)
        scores = torch.matmul(Q_new, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 因果掩码
        if new_seq_len == 1:
            # decode 模式: 新 Token 可以看到所有之前的 Token
            pass  # 不需要掩码
        else:
            # prefill 模式: 标准因果掩码
            causal_mask = torch.tril(torch.ones(new_seq_len, total_seq_len, device=x.device))
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V)

        output = output.transpose(1, 2).contiguous().view(batch, new_seq_len, -1)
        return self.W_O(output), new_cache


def demo_kv_cache_mechanism():
    """演示 KV Cache 的工作机制"""
    print("=" * 60)
    print("KV Cache 工作机制")
    print("=" * 60)

    d_model = 32
    num_heads = 4
    batch_size = 1

    torch.manual_seed(42)

    # 使用相同权重初始化
    attn_no_cache = SimpleAttentionNoCaching(d_model, num_heads)
    attn_with_cache = SimpleAttentionWithCache(d_model, num_heads)

    # 复制权重
    attn_with_cache.W_Q.weight.data = attn_no_cache.W_Q.weight.data.clone()
    attn_with_cache.W_K.weight.data = attn_no_cache.W_K.weight.data.clone()
    attn_with_cache.W_V.weight.data = attn_no_cache.W_V.weight.data.clone()
    attn_with_cache.W_O.weight.data = attn_no_cache.W_O.weight.data.clone()

    # 模拟自回归生成
    prompt_len = 5
    generate_len = 3
    total_len = prompt_len + generate_len

    # 模拟嵌入序列
    embeddings = torch.randn(batch_size, total_len, d_model)

    print(f"\n  模拟序列: prompt_len={prompt_len}, generate_len={generate_len}")
    print(f"  d_model={d_model}, num_heads={num_heads}")

    # 方式1: 无 KV Cache（每步重新计算）
    print(f"\n--- 方式1: 无 KV Cache ---")
    for step in range(generate_len):
        current_len = prompt_len + step + 1
        x = embeddings[:, :current_len, :]  # 每次输入完整序列
        output = attn_no_cache(x)
        last_output = output[:, -1, :]  # 只取最后一个 Token 的输出
        print(f"  Step {step + 1}: 输入序列长度={current_len}, "
              f"计算 QKV 次数={current_len}, "
              f"注意力矩阵={current_len}×{current_len}")

    # 方式2: 有 KV Cache（增量计算）
    print(f"\n--- 方式2: 有 KV Cache ---")
    # Prefill 阶段
    x_prefill = embeddings[:, :prompt_len, :]
    output, cache = attn_with_cache(x_prefill, kv_cache=None)
    print(f"  Prefill: 输入长度={prompt_len}, 计算 QKV 次数={prompt_len}, "
          f"Cache K: {cache[0].shape}")

    # Decode 阶段
    for step in range(generate_len):
        pos = prompt_len + step
        x_new = embeddings[:, pos:pos + 1, :]  # 只输入 1 个新 Token
        output, cache = attn_with_cache(x_new, kv_cache=cache)
        total_cached = cache[0].size(2)
        print(f"  Decode Step {step + 1}: 输入长度=1, 计算 QKV 次数=1, "
              f"注意力: 1×{total_cached}, Cache K: {cache[0].shape}")

    # 验证两种方式的输出一致性
    print(f"\n--- 一致性验证 ---")
    # 重新运行，验证最后一步的输出
    full_input = embeddings[:, :total_len, :]
    out_no_cache = attn_no_cache(full_input)[:, -1, :]

    # 用 cache 方式
    out_prefill, cache = attn_with_cache(embeddings[:, :prompt_len, :])
    for step in range(generate_len):
        pos = prompt_len + step
        x_new = embeddings[:, pos:pos + 1, :]
        out_cached, cache = attn_with_cache(x_new, kv_cache=cache)

    diff = (out_no_cache - out_cached[:, 0, :]).abs().max().item()
    print(f"  两种方式最后一步输出的最大差异: {diff:.8f}")
    print(f"  一致性: {'✅ 通过' if diff < 1e-4 else '⚠️ 有差异'}")
    print()


def demo_kv_cache_speedup():
    """对比有无 KV Cache 的速度"""
    print("=" * 60)
    print("KV Cache 速度对比")
    print("=" * 60)

    d_model = 128
    num_heads = 8
    batch_size = 1
    prompt_len = 50
    generate_steps = 100

    torch.manual_seed(42)
    embeddings = torch.randn(batch_size, prompt_len + generate_steps, d_model)

    attn_no_cache = SimpleAttentionNoCaching(d_model, num_heads)
    attn_with_cache = SimpleAttentionWithCache(d_model, num_heads)

    # 复制权重
    attn_with_cache.W_Q.weight.data = attn_no_cache.W_Q.weight.data.clone()
    attn_with_cache.W_K.weight.data = attn_no_cache.W_K.weight.data.clone()
    attn_with_cache.W_V.weight.data = attn_no_cache.W_V.weight.data.clone()
    attn_with_cache.W_O.weight.data = attn_no_cache.W_O.weight.data.clone()

    print(f"\n  配置: d_model={d_model}, num_heads={num_heads}")
    print(f"  prompt_len={prompt_len}, generate_steps={generate_steps}")

    # 方式1: 无 KV Cache
    with torch.no_grad():
        start = time.perf_counter()
        for step in range(generate_steps):
            current_len = prompt_len + step + 1
            x = embeddings[:, :current_len, :]
            _ = attn_no_cache(x)
        time_no_cache = time.perf_counter() - start

    # 方式2: 有 KV Cache
    with torch.no_grad():
        start = time.perf_counter()
        # Prefill
        x_prefill = embeddings[:, :prompt_len, :]
        _, cache = attn_with_cache(x_prefill)
        # Decode
        for step in range(generate_steps):
            pos = prompt_len + step
            x_new = embeddings[:, pos:pos + 1, :]
            _, cache = attn_with_cache(x_new, kv_cache=cache)
        time_with_cache = time.perf_counter() - start

    speedup = time_no_cache / time_with_cache if time_with_cache > 0 else float('inf')

    print(f"\n  {'方式':<20} {'时间':>10} {'相对速度':>10}")
    print("  " + "-" * 45)
    print(f"  {'无 KV Cache':<20} {time_no_cache:>9.4f}s {'1.00x':>10}")
    print(f"  {'有 KV Cache':<20} {time_with_cache:>9.4f}s {f'{speedup:.2f}x':>10}")

    # 计算理论 FLOPs 对比
    print(f"\n--- 理论计算量对比 ---")
    # 无 cache: 每步计算 QKV 投影 + 注意力 for 整个序列
    flops_no_cache = sum(
        (prompt_len + i + 1) * d_model * d_model * 4  # QKV+O 投影
        + (prompt_len + i + 1) ** 2 * (d_model // num_heads) * num_heads  # 注意力
        for i in range(generate_steps)
    )
    # 有 cache: prefill + 每步只计算 1 个 Token
    flops_with_cache = (
            prompt_len * d_model * d_model * 4  # prefill QKV+O
            + prompt_len ** 2 * (d_model // num_heads) * num_heads  # prefill 注意力
            + sum(
        d_model * d_model * 4  # 单 Token QKV+O
        + (prompt_len + i + 1) * (d_model // num_heads) * num_heads  # 单 Token 注意力
        for i in range(generate_steps)
    )
    )

    ratio = flops_no_cache / flops_with_cache
    print(f"  无 Cache 总计算量: {flops_no_cache:>15,} FLOPs")
    print(f"  有 Cache 总计算量: {flops_with_cache:>15,} FLOPs")
    print(f"  理论加速比: {ratio:.2f}x")
    print(f"\n💡 KV Cache 的加速效果随生成长度增加而更明显")
    print(f"💡 代价是额外的内存占用（缓存所有 K/V 向量）")
    print()


def demo_prefill_decode_phases():
    """演示 Prefill + Decode 两阶段"""
    print("=" * 60)
    print("Prefill + Decode 两阶段流程")
    print("=" * 60)

    print(f"""
  自回归生成分为两个阶段:
  
  ┌───────────────────────────────────────┐
  │  Prefill 阶段（预填充）                │
  │                                       │
  │  输入: 完整 prompt                     │
  │  处理: 并行计算所有 Token 的 K/V       │
  │  缓存: 将 K/V 存入 Cache               │
  │  输出: 第一个生成 Token                │
  │  特点: 计算密集，可以充分利用并行性     │
  └───────────────┬───────────────────────┘
                  │
                  ▼
  ┌───────────────────────────────────────┐
  │  Decode 阶段（解码生成）               │
  │                                       │
  │  循环:                                 │
  │    输入: 上一步生成的 1 个 Token        │
  │    计算: 只算新 Token 的 Q/K/V         │
  │    拼接: K/V 与 Cache 拼接             │
  │    输出: 下一个 Token                  │
  │  特点: 内存受限（KV Cache 读取瓶颈）   │
  │  终止: 生成 EOS 或达到最大长度          │
  └───────────────────────────────────────┘

  性能特征:
  ┌─────────────────────────────────────┐
  │  阶段     │  瓶颈    │  关键指标    │
  ├───────────┼──────────┼─────────────┤
  │  Prefill  │  计算    │  TTFT       │
  │           │          │ (首Token延迟)│
  ├───────────┼──────────┼─────────────┤
  │  Decode   │  内存带宽 │  TPS        │
  │           │          │ (每秒Token数)│
  └───────────┴──────────┴─────────────┘
  
  💡 TTFT (Time To First Token): 首 Token 延迟
     - 取决于 prompt 长度和模型计算速度
     - 长 prompt 的 TTFT 可能需要数秒
  
  💡 TPS (Tokens Per Second): 生成速度
     - 在 Apple M3 Pro 上，Qwen2.5-7B 约 10-15 TPS
     - 主要瓶颈是 KV Cache 的内存读取速度
""")


def kv_cache_memory_calculator():
    """KV Cache 内存计算器"""
    print("=" * 60)
    print("KV Cache 内存计算器")
    print("=" * 60)

    def calc_kv_cache_memory(num_layers, num_kv_heads, head_dim, seq_len, dtype_bytes=2):
        """计算 KV Cache 内存（字节）"""
        return 2 * num_layers * num_kv_heads * head_dim * seq_len * dtype_bytes

    configs = {
        "Qwen2.5-0.5B": (24, 2, 64),
        "Qwen2.5-7B": (28, 4, 128),
        "LLaMA-3-8B": (32, 8, 128),
    }

    print(f"\n  不同模型在不同序列长度下的 KV Cache 内存 (FP16):")
    print()

    for model_name, (layers, kv_heads, head_dim) in configs.items():
        print(f"  {model_name} (layers={layers}, kv_heads={kv_heads}, head_dim={head_dim}):")
        for seq_len in [512, 1024, 2048, 4096, 8192]:
            mem = calc_kv_cache_memory(layers, kv_heads, head_dim, seq_len)
            mem_mb = mem / (1024 * 1024)
            print(f"    seq_len={seq_len:>5}: {mem_mb:>8.1f} MB")
        print()

    # Apple Silicon 内存预算
    print(f"  Apple Silicon 内存预算参考:")
    print(f"  ┌────────────────┬──────────┬───────────────────────┐")
    print(f"  │ 芯片            │ 总内存    │ 可用于 KV Cache       │")
    print(f"  ├────────────────┼──────────┼───────────────────────┤")
    print(f"  │ M3 Pro (18GB)  │  18 GB   │ ~2-4 GB               │")
    print(f"  │ M3 Pro (36GB)  │  36 GB   │ ~8-12 GB              │")
    print(f"  │ M3 Max (64GB)  │  64 GB   │ ~20-30 GB             │")
    print(f"  │ M4 Ultra(192GB)│ 192 GB   │ ~80-100 GB            │")
    print(f"  └────────────────┴──────────┴───────────────────────┘")
    print(f"  注: 模型权重本身也占用大量内存，KV Cache 是额外开销")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第5章 注意力机制 —— KV Cache 推理加速演示            ║")
    print("║     理解自回归生成的 Prefill + Decode 两阶段流程         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_kv_cache_mechanism()
    demo_kv_cache_speedup()
    demo_prefill_decode_phases()
    kv_cache_memory_calculator()

    print("=" * 60)
    print("✅ KV Cache 演示完成！")
    print()
    print("📚 第5章所有代码:")
    print("   attention_core.py      → 核心注意力实现（MHA/GQA/RoPE）")
    print("   attention_variants.py  → 注意力变体对比分析")
    print("   kv_cache_demo.py       → KV Cache 推理加速")
    print()
    print("   下一章: 第6章 构建完整的 Transformer 解码器")
    print("=" * 60)


if __name__ == "__main__":
    main()
