"""
第5章 注意力机制 —— 核心注意力实现
运行方式: python attention_core.py

本脚本覆盖:
- 缩放点积注意力（Scaled Dot-Product Attention）
- 因果掩码（Causal Mask）
- 多头注意力（MHA）
- 分组查询注意力（GQA）
- RoPE 旋转位置编码集成
- 完整的生产级注意力模块

所有实现从零手写，只依赖 PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass


# ============================================================
# 5.1 缩放点积注意力
# ============================================================

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力

    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    Args:
        Q: [..., seq_len_q, d_k]  查询向量
        K: [..., seq_len_k, d_k]  键向量
        V: [..., seq_len_k, d_v]  值向量
        mask: [..., seq_len_q, seq_len_k] 注意力掩码 (1=可见, 0=遮挡)

    Returns:
        output: [..., seq_len_q, d_v]
        weights: [..., seq_len_q, seq_len_k]
    """
    d_k = Q.size(-1)

    # Step 1: 计算注意力分数 Q @ K^T
    scores = torch.matmul(Q, K.transpose(-2, -1))  # [..., seq_q, seq_k]

    # Step 2: 缩放
    scores = scores / math.sqrt(d_k)

    # Step 3: 应用掩码
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 4: Softmax 归一化
    weights = F.softmax(scores, dim=-1)

    # Step 5: 加权求和 Value
    output = torch.matmul(weights, V)

    return output, weights


def demo_scaled_attention():
    """演示缩放点积注意力"""
    print("=" * 60)
    print("5.1 缩放点积注意力")
    print("=" * 60)

    torch.manual_seed(42)

    # 模拟 4 个 Token，每个 8 维
    seq_len, d_k = 4, 8
    tokens = ["我", "喜欢", "吃", "苹果"]

    Q = torch.randn(1, seq_len, d_k)
    K = torch.randn(1, seq_len, d_k)
    V = torch.randn(1, seq_len, d_k)

    output, weights = scaled_dot_product_attention(Q, K, V)

    print(f"\n  输入: {tokens}")
    print(f"  Q/K/V 形状: [{1}, {seq_len}, {d_k}]")
    print(f"  输出形状: {output.shape}")
    print(f"  注意力权重形状: {weights.shape}")

    # 可视化注意力权重
    print(f"\n  注意力权重矩阵（每行表示该 Token 对其他 Token 的关注程度）:")
    print(f"  {'':>8}", end="")
    for t in tokens:
        print(f"  {t:>6}", end="")
    print()

    w = weights[0]
    for i, token in enumerate(tokens):
        print(f"  {token:>6}:", end="")
        for j in range(seq_len):
            val = w[i][j].item()
            bar = "█" * int(val * 15)
            print(f"  {val:.3f}", end="")
        print()

    # 验证权重和为 1
    row_sums = weights.sum(dim=-1)
    print(f"\n  每行权重和: {row_sums[0].tolist()} (应全为 1.0)")

    # 展示缩放的重要性
    print(f"\n--- 为什么需要缩放？ ---")
    for dk in [8, 64, 512, 4096]:
        q = torch.randn(1, 1, dk)
        k = torch.randn(1, 1, dk)
        dot = (q @ k.transpose(-2, -1)).item()
        dot_scaled = dot / math.sqrt(dk)
        print(f"  d_k={dk:>4}: 原始点积={dot:>8.2f}, "
              f"缩放后={dot_scaled:>8.4f}, sqrt(d_k)={math.sqrt(dk):.2f}")

    print(f"\n💡 维度越大，点积越大 → softmax 输出越接近 one-hot → 梯度消失")
    print(f"💡 除以 sqrt(d_k) 保持方差稳定，让 softmax 工作在合理范围")
    print()


# ============================================================
# 5.2 因果掩码
# ============================================================

def create_causal_mask(seq_len, device='cpu'):
    """创建因果掩码（下三角矩阵）"""
    return torch.tril(torch.ones(seq_len, seq_len, device=device))


def demo_causal_mask():
    """演示因果掩码"""
    print("=" * 60)
    print("5.2 因果掩码（Causal Mask）")
    print("=" * 60)

    tokens = ["我", "喜欢", "吃", "苹果"]
    seq_len = len(tokens)

    mask = create_causal_mask(seq_len)

    print(f"\n  因果掩码（下三角矩阵）:")
    print(f"  {'':>8}", end="")
    for t in tokens:
        print(f"  {t}", end="")
    print()
    for i, token in enumerate(tokens):
        print(f"  {token:>6}:", end="")
        for j in range(seq_len):
            val = int(mask[i][j].item())
            symbol = " ✓" if val == 1 else " ✗"
            print(f"  {symbol}", end="")
        print()

    print(f"\n  ✓ = 可以看到, ✗ = 被遮挡")
    print(f"  每个 Token 只能看到自己和前面的 Token，不能偷看未来")

    # 展示因果掩码对注意力的影响
    torch.manual_seed(42)
    d_k = 8
    Q = torch.randn(1, seq_len, d_k)
    K = torch.randn(1, seq_len, d_k)
    V = torch.randn(1, seq_len, d_k)

    # 无掩码 vs 有因果掩码
    _, weights_no_mask = scaled_dot_product_attention(Q, K, V)
    _, weights_causal = scaled_dot_product_attention(Q, K, V, mask=mask)

    print(f"\n  无掩码时 '苹果' 的注意力: {[f'{w:.3f}' for w in weights_no_mask[0, 3].tolist()]}")
    print(f"  有掩码时 '苹果' 的注意力: {[f'{w:.3f}' for w in weights_causal[0, 3].tolist()]}")
    print(f"  → 因果掩码对最后一个 Token 无影响（它能看到所有之前的 Token）")

    print(f"\n  无掩码时 '喜欢' 的注意力: {[f'{w:.3f}' for w in weights_no_mask[0, 1].tolist()]}")
    print(f"  有掩码时 '喜欢' 的注意力: {[f'{w:.3f}' for w in weights_causal[0, 1].tolist()]}")
    print(f"  → '喜欢' 只能看到 '我' 和自己，后面的权重变为 0")
    print()


# ============================================================
# 5.3 多头注意力 (MHA)
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    标准多头注意力（Multi-Head Attention）

    将 d_model 维的向量拆分成 num_heads 个头，
    每个头独立计算注意力，最后合并输出。
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # QKV 投影矩阵
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        # 输出投影
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        """
        Args:
            x: [batch, seq_len, d_model]
            mask: [seq_len, seq_len]
        Returns:
            output: [batch, seq_len, d_model]
            weights: [batch, num_heads, seq_len, seq_len]
        """
        batch_size, seq_len, _ = x.shape

        # Step 1: QKV 投影
        Q = self.W_Q(x)  # [batch, seq_len, d_model]
        K = self.W_K(x)
        V = self.W_V(x)

        # Step 2: 拆分多头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # 现在形状: [batch, num_heads, seq_len, head_dim]

        # Step 3: 缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            # 扩展 mask 维度以匹配 [batch, num_heads, seq_len, seq_len]
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)

        # Step 4: 加权求和
        output = torch.matmul(weights, V)  # [batch, num_heads, seq_len, head_dim]

        # Step 5: 合并多头
        output = output.transpose(1, 2).contiguous()  # [batch, seq_len, num_heads, head_dim]
        output = output.view(batch_size, seq_len, self.d_model)  # [batch, seq_len, d_model]

        # Step 6: 输出投影
        output = self.W_O(output)

        return output, weights


def demo_multi_head_attention():
    """演示多头注意力"""
    print("=" * 60)
    print("5.3 多头注意力（MHA）")
    print("=" * 60)

    torch.manual_seed(42)

    d_model = 64
    num_heads = 8
    head_dim = d_model // num_heads
    batch_size = 2
    seq_len = 10

    mha = MultiHeadAttention(d_model, num_heads)

    x = torch.randn(batch_size, seq_len, d_model)
    mask = create_causal_mask(seq_len)

    output, weights = mha(x, mask=mask)

    print(f"\n  配置: d_model={d_model}, num_heads={num_heads}, head_dim={head_dim}")
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output.shape}")
    print(f"  注意力权重形状: {weights.shape}")

    # 参数量统计
    total_params = sum(p.numel() for p in mha.parameters())
    print(f"\n  参数量统计:")
    print(f"    W_Q: {d_model} × {d_model} = {d_model * d_model:,}")
    print(f"    W_K: {d_model} × {d_model} = {d_model * d_model:,}")
    print(f"    W_V: {d_model} × {d_model} = {d_model * d_model:,}")
    print(f"    W_O: {d_model} × {d_model} = {d_model * d_model:,}")
    print(f"    总计: {total_params:,} = 4 × d_model² = 4 × {d_model}² = {4 * d_model * d_model:,}")

    # 不同头的注意力模式
    print(f"\n  不同头的注意力模式（第一个Token 对其他 Token 的关注）:")
    for h in range(min(4, num_heads)):
        head_weights = weights[0, h, 0, :5].tolist()
        print(f"    Head {h}: {[f'{w:.3f}' for w in head_weights]}...")
    print(f"    → 不同的头学习了不同的注意力模式！")
    print()


# ============================================================
# 5.4 分组查询注意力 (GQA)
# ============================================================

class GroupedQueryAttention(nn.Module):
    """
    GQA (Grouped Query Attention)

    Q 有 num_heads 个头, K/V 只有 num_kv_heads 个头
    每 (num_heads / num_kv_heads) 个 Q 头共享一组 K/V
    
    特殊情况:
    - num_kv_heads == num_heads → 标准 MHA
    - num_kv_heads == 1 → MQA
    """

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        assert num_heads % num_kv_heads == 0, "num_heads 必须是 num_kv_heads 的整数倍"

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_heads // num_kv_heads
        self.head_dim = d_model // num_heads

        # Q 投影: 完整的 num_heads 个头
        self.W_Q = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        # K/V 投影: 只有 num_kv_heads 个头
        self.W_K = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.W_V = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        # 输出投影
        self.W_O = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

    def forward(self, x, mask=None):
        """
        Args:
            x: [batch, seq_len, d_model]
            mask: [seq_len, seq_len]
        Returns:
            output: [batch, seq_len, d_model]
            weights: [batch, num_heads, seq_len, seq_len]
        """
        batch_size, seq_len, _ = x.shape

        # QKV 投影
        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.W_K(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        V = self.W_V(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        # 转置: [batch, heads, seq_len, head_dim]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # GQA 核心: 扩展 K/V 以匹配 Q 的头数
        # [batch, num_kv_heads, seq_len, head_dim] → [batch, num_heads, seq_len, head_dim]
        K = K.repeat_interleave(self.num_groups, dim=1)
        V = V.repeat_interleave(self.num_groups, dim=1)

        # 注意力计算
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V)

        # 合并多头 + 输出投影
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, -1)
        output = self.W_O(output)

        return output, weights


def demo_gqa():
    """演示 GQA 及与 MHA/MQA 的对比"""
    print("=" * 60)
    print("5.4 分组查询注意力（GQA）")
    print("=" * 60)

    d_model = 64
    num_heads = 8
    seq_len = 10
    batch_size = 2

    configs = [
        ("MHA", num_heads, num_heads),
        ("GQA (4组)", num_heads, 4),
        ("GQA (2组)", num_heads, 2),
        ("MQA", num_heads, 1),
    ]

    print(f"\n  d_model={d_model}, num_heads={num_heads}")
    print(f"\n  {'方案':<14} {'Q头数':>6} {'KV头数':>6} {'参数量':>10} {'KV参数':>10} {'节省':>6}")
    print("  " + "-" * 58)

    x = torch.randn(batch_size, seq_len, d_model)
    mask = create_causal_mask(seq_len)

    for name, q_heads, kv_heads in configs:
        gqa = GroupedQueryAttention(d_model, q_heads, kv_heads)
        output, _ = gqa(x, mask=mask)

        total_params = sum(p.numel() for p in gqa.parameters())
        kv_params = sum(p.numel() for p in [gqa.W_K.weight, gqa.W_V.weight])
        mha_kv_params = 2 * d_model * d_model  # MHA 的 KV 参数量
        saving = (1 - kv_params / mha_kv_params) * 100

        print(f"  {name:<14} {q_heads:>6} {kv_heads:>6} {total_params:>10,} "
              f"{kv_params:>10,} {saving:>5.0f}%")

    # Qwen2.5-7B 的实际配置
    print(f"\n  Qwen2.5-7B 实际配置:")
    print(f"    d_model=3584, num_heads=28, num_kv_heads=4")
    print(f"    head_dim=128, 每 7 个 Q 头共享 1 组 KV")

    # KV Cache 内存对比
    print(f"\n  KV Cache 内存对比（seq_len=4096, FP16）:")
    head_dim = 128
    for name, kv_heads in [("MHA (28 KV头)", 28), ("GQA (4 KV头)", 4)]:
        # 每层: 2 (K+V) × kv_heads × seq_len × head_dim × 2 bytes
        mem_per_layer = 2 * kv_heads * 4096 * head_dim * 2
        mem_total = mem_per_layer * 28  # 28 层
        print(f"    {name}: {mem_total / 1024 / 1024:.1f} MB ({mem_per_layer / 1024:.1f} KB/层)")
    print()


# ============================================================
# 5.5 RoPE 旋转位置编码
# ============================================================

def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    """
    预计算 RoPE 的旋转频率

    Args:
        head_dim: 每个头的维度
        max_seq_len: 最大序列长度
        theta: 基础频率参数

    Returns:
        freqs_cos: [max_seq_len, head_dim // 2]
        freqs_sin: [max_seq_len, head_dim // 2]
    """
    # 计算每个维度对的频率
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    # 生成位置序列
    t = torch.arange(max_seq_len).float()
    # 外积: [max_seq_len, head_dim // 2]
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, freqs_cos, freqs_sin):
    """
    对 Q 或 K 应用旋转位置编码

    Args:
        x: [batch, seq_len, num_heads, head_dim]
        freqs_cos: [seq_len, head_dim // 2]
        freqs_sin: [seq_len, head_dim // 2]
    Returns:
        x_rotated: [batch, seq_len, num_heads, head_dim]
    """
    batch, seq_len, num_heads, head_dim = x.shape

    # 拆成成对维度: [batch, seq_len, num_heads, head_dim//2, 2]
    x_reshape = x.float().reshape(batch, seq_len, num_heads, -1, 2)
    x_real = x_reshape[..., 0]  # 实部
    x_imag = x_reshape[..., 1]  # 虚部

    # 调整频率形状
    cos = freqs_cos[:seq_len].unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, head_dim//2]
    sin = freqs_sin[:seq_len].unsqueeze(0).unsqueeze(2)

    # 旋转: (a+bi)(cosθ+sinθi) = (a·cosθ - b·sinθ) + (a·sinθ + b·cosθ)i
    out_real = x_real * cos - x_imag * sin
    out_imag = x_real * sin + x_imag * cos

    # 重新组合
    out = torch.stack([out_real, out_imag], dim=-1)
    out = out.reshape(batch, seq_len, num_heads, head_dim)

    return out.type_as(x)


def demo_rope():
    """演示 RoPE"""
    print("=" * 60)
    print("5.5 RoPE 旋转位置编码")
    print("=" * 60)

    head_dim = 8
    max_seq_len = 32
    freqs_cos, freqs_sin = precompute_rope_freqs(head_dim, max_seq_len)

    print(f"\n  head_dim={head_dim}, max_seq_len={max_seq_len}")
    print(f"  频率矩阵形状: {freqs_cos.shape}")

    # 展示 RoPE 的相对位置性质
    torch.manual_seed(42)
    batch, seq_len, num_heads = 1, 8, 2

    Q = torch.randn(batch, seq_len, num_heads, head_dim)
    K = torch.randn(batch, seq_len, num_heads, head_dim)

    Q_rope = apply_rope(Q, freqs_cos, freqs_sin)
    K_rope = apply_rope(K, freqs_cos, freqs_sin)

    print(f"\n  应用 RoPE 前后:")
    print(f"    Q 形状: {Q.shape} → {Q_rope.shape}")
    print(f"    Q[0,0,0,:4] 原始: {Q[0, 0, 0, :4].tolist()}")
    print(f"    Q[0,0,0,:4] 旋转: {Q_rope[0, 0, 0, :4].tolist()}")

    # 验证相对位置性质
    print(f"\n  RoPE 核心性质验证:")
    print(f"  Q[m]·K[n] 的值受 (m-n) 相对位置影响:")
    head_idx = 0
    for m, n in [(0, 0), (1, 1), (3, 3), (0, 1), (1, 2), (3, 4)]:
        if n < seq_len:
            dot = torch.dot(Q_rope[0, m, head_idx], K_rope[0, n, head_idx]).item()
            print(f"    Q[{m}]·K[{n}] (m-n={m - n:>2}): {dot:.4f}")
    print()


# ============================================================
# 5.8 完整的生产级注意力模块
# ============================================================

@dataclass
class AttentionConfig:
    """注意力模块配置"""
    hidden_dim: int = 64
    num_heads: int = 8
    num_kv_heads: int = 4
    max_seq_len: int = 256


class ProductionAttention(nn.Module):
    """
    生产级注意力模块

    集成: GQA + RoPE + KV Cache + 因果掩码
    兼容 Qwen2.5 / LLaMA 架构
    """

    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_dim // config.num_heads
        self.num_groups = self.num_heads // self.num_kv_heads

        # QKV + O 投影
        self.W_Q = nn.Linear(config.hidden_dim, self.num_heads * self.head_dim, bias=False)
        self.W_K = nn.Linear(config.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.W_V = nn.Linear(config.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.W_O = nn.Linear(self.num_heads * self.head_dim, config.hidden_dim, bias=False)

        # 预计算 RoPE 频率
        self.freqs_cos, self.freqs_sin = precompute_rope_freqs(
            self.head_dim, config.max_seq_len
        )

    def forward(self, x, start_pos=0, kv_cache=None):
        """
        完整前向传播

        Args:
            x: [batch, seq_len, hidden_dim]
            start_pos: 当前位置（用于 RoPE 和 KV Cache）
            kv_cache: (cached_K, cached_V) 或 None

        Returns:
            output: [batch, seq_len, hidden_dim]
            new_cache: (K, V) 更新后的缓存
        """
        batch, seq_len, _ = x.shape

        # 1. QKV 投影
        Q = self.W_Q(x).view(batch, seq_len, self.num_heads, self.head_dim)
        K = self.W_K(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        V = self.W_V(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)

        # 2. RoPE（作用在投影后的 Q, K 上）
        freqs_cos = self.freqs_cos[start_pos:start_pos + seq_len].to(x.device)
        freqs_sin = self.freqs_sin[start_pos:start_pos + seq_len].to(x.device)
        Q = apply_rope(Q, freqs_cos, freqs_sin)
        K = apply_rope(K, freqs_cos, freqs_sin)

        # 3. KV Cache
        if kv_cache is not None:
            K_cached, V_cached = kv_cache
            K = torch.cat([K_cached, K], dim=1)
            V = torch.cat([V_cached, V], dim=1)
        new_cache = (K.detach(), V.detach())

        # 4. GQA: 扩展 KV 头
        K_expanded = K.repeat_interleave(self.num_groups, dim=2)
        V_expanded = V.repeat_interleave(self.num_groups, dim=2)

        # 5. 转置为 [batch, heads, seq, head_dim]
        Q = Q.transpose(1, 2)
        K_expanded = K_expanded.transpose(1, 2)
        V_expanded = V_expanded.transpose(1, 2)

        # 6. 计算注意力分数
        total_seq_len = K_expanded.size(2)
        scores = torch.matmul(Q, K_expanded.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 7. 因果掩码
        causal_mask = torch.tril(
            torch.ones(seq_len, total_seq_len, device=x.device)
        )
        # 对于 decode 阶段（seq_len=1），掩码允许看到所有缓存的 Token
        if start_pos > 0 and seq_len == 1:
            causal_mask = torch.ones(1, total_seq_len, device=x.device)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, total_seq]
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V_expanded)

        # 8. 合并多头 + 输出投影
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch, seq_len, -1)
        output = self.W_O(output)

        return output, new_cache


def demo_production_attention():
    """演示生产级注意力模块"""
    print("=" * 60)
    print("5.8 生产级注意力模块（GQA + RoPE + KV Cache）")
    print("=" * 60)

    config = AttentionConfig(
        hidden_dim=64,
        num_heads=8,
        num_kv_heads=4,
        max_seq_len=256,
    )

    attn = ProductionAttention(config)
    total_params = sum(p.numel() for p in attn.parameters())

    print(f"\n  配置:")
    print(f"    hidden_dim={config.hidden_dim}")
    print(f"    num_heads={config.num_heads}, num_kv_heads={config.num_kv_heads}")
    print(f"    head_dim={config.hidden_dim // config.num_heads}")
    print(f"    参数量: {total_params:,}")

    torch.manual_seed(42)

    # Prefill 阶段
    print(f"\n--- Prefill 阶段 ---")
    x_prefill = torch.randn(1, 10, config.hidden_dim)
    output, cache = attn(x_prefill, start_pos=0, kv_cache=None)
    print(f"  输入: {x_prefill.shape}")
    print(f"  输出: {output.shape}")
    print(f"  KV Cache K: {cache[0].shape}, V: {cache[1].shape}")

    # Decode 阶段 (逐 Token 生成)
    print(f"\n--- Decode 阶段（逐 Token 生成）---")
    for step in range(3):
        x_decode = torch.randn(1, 1, config.hidden_dim)
        output, cache = attn(x_decode, start_pos=10 + step, kv_cache=cache)
        print(f"  Step {step + 1}: 输入 {x_decode.shape} → 输出 {output.shape}, "
              f"Cache K: {cache[0].shape}")

    print(f"\n💡 Prefill 阶段一次性处理整个提示词")
    print(f"💡 Decode 阶段每次只输入 1 个新 Token，借助 KV Cache 避免重复计算")
    print()


# ============================================================
# Main
# ============================================================

def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第5章 注意力机制 —— 核心实现                        ║")
    print("║     从缩放点积注意力到生产级 GQA + RoPE + KV Cache      ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_scaled_attention()
    demo_causal_mask()
    demo_multi_head_attention()
    demo_gqa()
    demo_rope()
    demo_production_attention()

    print("=" * 60)
    print("✅ 注意力机制核心实现演示完成！")
    print("   接下来运行 attention_variants.py 对比更多注意力变体")
    print("   或运行 kv_cache_demo.py 观察 KV Cache 的加速效果")
    print("=" * 60)


if __name__ == "__main__":
    main()
