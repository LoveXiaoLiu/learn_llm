"""
第6章 构建完整的 Transformer 解码器 —— 核心组件
运行方式: python transformer_block.py

本脚本覆盖:
- RMSNorm 归一化
- SwiGLU 前馈网络
- GQA 注意力层（带 RoPE + KV Cache）
- 完整的 Transformer Block (Pre-Norm)
- Transformer Block 的参数量分析
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass


# ============================================================
# 模型配置
# ============================================================

@dataclass
class ModelConfig:
    """Transformer 模型配置"""
    vocab_size: int = 1000        # 词表大小（演示用小词表）
    hidden_dim: int = 128         # 隐藏层维度
    intermediate_dim: int = 384   # FFN 中间维度 (≈ hidden_dim * 3)
    num_layers: int = 4           # Transformer Block 层数
    num_heads: int = 8            # 注意力头数
    num_kv_heads: int = 4         # KV 头数 (GQA)
    max_seq_len: int = 256        # 最大序列长度
    rope_theta: float = 10000.0   # RoPE 基础频率
    norm_eps: float = 1e-6        # RMSNorm epsilon


# Qwen2.5-0.5B 的真实配置
QWEN25_05B = ModelConfig(
    vocab_size=152064,
    hidden_dim=896,
    intermediate_dim=4864,
    num_layers=24,
    num_heads=14,
    num_kv_heads=2,
    max_seq_len=4096,
    rope_theta=1000000.0,
)


# ============================================================
# RMSNorm
# ============================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization

    LLaMA/Qwen 使用的归一化方式
    相比 LayerNorm: 去掉了减均值 (centering) 和加偏置 (bias)
    
    公式: RMSNorm(x) = x / sqrt(mean(x²) + eps) * weight
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 计算 RMS (Root Mean Square)
        rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + self.eps)
        # 归一化并乘以可学习的缩放参数
        return (x.float() / rms * self.weight).type_as(x)


def demo_rmsnorm():
    """演示 RMSNorm"""
    print("=" * 60)
    print("6.1 RMSNorm 归一化")
    print("=" * 60)

    hidden_dim = 8
    rmsnorm = RMSNorm(hidden_dim)
    layernorm = nn.LayerNorm(hidden_dim)

    x = torch.tensor([[10.0, -5.0, 3.0, 0.0, 7.0, -2.0, 1.0, 8.0]])

    out_rms = rmsnorm(x)
    out_ln = layernorm(x)

    print(f"\n  输入: {x[0].tolist()}")
    print(f"    均值={x.mean():.2f}, RMS={torch.sqrt(torch.mean(x ** 2)):.2f}")
    print(f"\n  RMSNorm:  {[f'{v:.3f}' for v in out_rms[0].tolist()]}")
    print(f"  LayerNorm: {[f'{v:.3f}' for v in out_ln[0].tolist()]}")

    # 验证 RMSNorm 的输出
    rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-6)
    manual = x / rms
    print(f"\n  手动计算: {[f'{v:.3f}' for v in manual[0].tolist()]}")
    print(f"  与 RMSNorm 一致: {torch.allclose(out_rms, manual, atol=1e-5)}")

    print(f"\n💡 RMSNorm vs LayerNorm:")
    print(f"   RMSNorm: 除以 sqrt(mean(x²)) → 只做缩放")
    print(f"   LayerNorm: 先减均值，再除标准差 → 平移 + 缩放")
    print(f"   RMSNorm 更简单高效，效果几乎一样")
    print()


# ============================================================
# SwiGLU 前馈网络
# ============================================================

class SwiGLUFFN(nn.Module):
    """
    SwiGLU 前馈网络 (LLaMA/Qwen 使用)

    标准 FFN: GELU(x @ W1) @ W2
    SwiGLU:   (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
    
    SwiGLU 引入门控机制，模型可以学习过滤特征
    """

    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.W_gate = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.W_up = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.W_down = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 门控路径: SiLU(x @ W_gate)
        gate = F.silu(self.W_gate(x))
        # 上投影: x @ W_up
        up = self.W_up(x)
        # 门控 + 下投影
        return self.W_down(gate * up)


class StandardFFN(nn.Module):
    """标准 FFN（用于对比）"""

    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.W2 = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.W2(F.gelu(self.W1(x)))


def demo_ffn():
    """演示 SwiGLU FFN"""
    print("=" * 60)
    print("6.2 前馈网络: 标准 FFN vs SwiGLU")
    print("=" * 60)

    hidden_dim = 128
    intermediate_dim = 384

    std_ffn = StandardFFN(hidden_dim, intermediate_dim)
    swiglu_ffn = SwiGLUFFN(hidden_dim, intermediate_dim)

    x = torch.randn(2, 10, hidden_dim)

    out_std = std_ffn(x)
    out_swiglu = swiglu_ffn(x)

    std_params = sum(p.numel() for p in std_ffn.parameters())
    swiglu_params = sum(p.numel() for p in swiglu_ffn.parameters())

    print(f"\n  配置: hidden_dim={hidden_dim}, intermediate_dim={intermediate_dim}")
    print(f"  输入: {x.shape}")
    print(f"  输出: {out_std.shape} (两者相同)")

    print(f"\n  {'类型':<16} {'权重矩阵数':>8} {'参数量':>10} {'结构'}")
    print("  " + "-" * 60)
    print(f"  {'标准 FFN':<16} {'2':>8} {std_params:>10,}  GELU(x@W1)@W2")
    print(f"  {'SwiGLU FFN':<16} {'3':>8} {swiglu_params:>10,}  (SiLU(x@W_gate)*(x@W_up))@W_down")

    print(f"\n  SiLU (Swish) 激活函数: SiLU(x) = x * sigmoid(x)")
    # 展示 SiLU 与其他激活函数的对比
    x_demo = torch.linspace(-3, 3, 7)
    print(f"\n  x:       {[f'{v:.1f}' for v in x_demo.tolist()]}")
    print(f"  ReLU(x): {[f'{v:.2f}' for v in F.relu(x_demo).tolist()]}")
    print(f"  GELU(x): {[f'{v:.2f}' for v in F.gelu(x_demo).tolist()]}")
    print(f"  SiLU(x): {[f'{v:.2f}' for v in F.silu(x_demo).tolist()]}")

    print(f"\n💡 SwiGLU 比标准 FFN 多 50% 参数，但效果更好（门控机制的优势）")
    print(f"💡 为保持总参数量一致，intermediate_dim 通常设为 hidden_dim × 8/3 ≈ 2.67×")
    print()


# ============================================================
# GQA 注意力层（带 RoPE + KV Cache）
# ============================================================

def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    """预计算 RoPE 频率"""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, freqs_cos, freqs_sin):
    """应用 RoPE 旋转位置编码"""
    batch, seq_len, num_heads, head_dim = x.shape
    x_reshape = x.float().reshape(batch, seq_len, num_heads, -1, 2)
    x_real, x_imag = x_reshape[..., 0], x_reshape[..., 1]

    cos = freqs_cos[:seq_len].unsqueeze(0).unsqueeze(2)
    sin = freqs_sin[:seq_len].unsqueeze(0).unsqueeze(2)

    out_real = x_real * cos - x_imag * sin
    out_imag = x_real * sin + x_imag * cos

    out = torch.stack([out_real, out_imag], dim=-1)
    return out.reshape(batch, seq_len, num_heads, head_dim).type_as(x)


class Attention(nn.Module):
    """
    GQA 注意力层 (带 RoPE + KV Cache)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_dim // config.num_heads
        self.num_groups = self.num_heads // self.num_kv_heads

        self.W_Q = nn.Linear(config.hidden_dim, self.num_heads * self.head_dim, bias=False)
        self.W_K = nn.Linear(config.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.W_V = nn.Linear(config.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.W_O = nn.Linear(self.num_heads * self.head_dim, config.hidden_dim, bias=False)

    def forward(self, x, freqs_cos, freqs_sin, mask=None, kv_cache=None):
        batch, seq_len, _ = x.shape

        Q = self.W_Q(x).view(batch, seq_len, self.num_heads, self.head_dim)
        K = self.W_K(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        V = self.W_V(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)

        # RoPE
        Q = apply_rope(Q, freqs_cos, freqs_sin)
        K = apply_rope(K, freqs_cos, freqs_sin)

        # KV Cache
        if kv_cache is not None:
            K_cached, V_cached = kv_cache
            K = torch.cat([K_cached, K], dim=1)
            V = torch.cat([V_cached, V], dim=1)
        new_cache = (K.detach(), V.detach())

        # GQA: 扩展 KV 头
        K_exp = K.repeat_interleave(self.num_groups, dim=2)
        V_exp = V.repeat_interleave(self.num_groups, dim=2)

        # 转置 → [batch, heads, seq, head_dim]
        Q = Q.transpose(1, 2)
        K_exp = K_exp.transpose(1, 2)
        V_exp = V_exp.transpose(1, 2)

        # 注意力计算
        total_len = K_exp.size(2)
        scores = torch.matmul(Q, K_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        else:
            # 默认因果掩码
            causal = torch.tril(torch.ones(seq_len, total_len, device=x.device))
            if kv_cache is not None and seq_len == 1:
                causal = torch.ones(1, total_len, device=x.device)
            scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V_exp)

        output = output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.W_O(output)

        return output, new_cache


# ============================================================
# 完整的 Transformer Block
# ============================================================

class TransformerBlock(nn.Module):
    """
    单个 Transformer Decoder Block (Pre-Norm 架构)

    结构:
    x → RMSNorm → Attention → + residual → RMSNorm → FFN → + residual → output
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.attention = Attention(config)
        self.ffn_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.ffn = SwiGLUFFN(config.hidden_dim, config.intermediate_dim)

    def forward(self, x, freqs_cos, freqs_sin, mask=None, kv_cache=None):
        """
        Args:
            x: [batch, seq_len, hidden_dim]
            freqs_cos/sin: RoPE 频率
            mask: 注意力掩码
            kv_cache: KV 缓存
        Returns:
            output: [batch, seq_len, hidden_dim]
            new_cache: 更新后的 KV Cache
        """
        # 注意力子层 + 残差连接
        residual = x
        x = self.attention_norm(x)
        x, new_cache = self.attention(x, freqs_cos, freqs_sin, mask, kv_cache)
        x = residual + x

        # FFN 子层 + 残差连接
        residual = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = residual + x

        return x, new_cache


def demo_transformer_block():
    """演示完整的 Transformer Block"""
    print("=" * 60)
    print("6.3 完整的 Transformer Block")
    print("=" * 60)

    config = ModelConfig()
    block = TransformerBlock(config)

    # 预计算 RoPE 频率
    head_dim = config.hidden_dim // config.num_heads
    freqs_cos, freqs_sin = precompute_rope_freqs(head_dim, config.max_seq_len, config.rope_theta)

    torch.manual_seed(42)
    batch_size, seq_len = 2, 10
    x = torch.randn(batch_size, seq_len, config.hidden_dim)

    # 前向传播
    output, cache = block(x, freqs_cos, freqs_sin)

    print(f"\n  配置:")
    print(f"    hidden_dim={config.hidden_dim}")
    print(f"    num_heads={config.num_heads}, num_kv_heads={config.num_kv_heads}")
    print(f"    intermediate_dim={config.intermediate_dim}")

    print(f"\n  数据流:")
    print(f"    输入:     {x.shape}")
    print(f"    → RMSNorm → Attention → + residual")
    print(f"    → RMSNorm → SwiGLU FFN → + residual")
    print(f"    输出:     {output.shape}")
    print(f"    KV Cache K: {cache[0].shape}, V: {cache[1].shape}")

    # 验证残差连接（输出和输入应该有一定的相似性）
    cos_sim = F.cosine_similarity(
        x.flatten().unsqueeze(0),
        output.flatten().unsqueeze(0)
    ).item()
    print(f"\n  输入-输出余弦相似度: {cos_sim:.4f}")
    print(f"  → 残差连接保证了输入信息不会完全丢失")

    # 参数量统计
    total_params = sum(p.numel() for p in block.parameters())
    attn_params = sum(p.numel() for p in block.attention.parameters())
    ffn_params = sum(p.numel() for p in block.ffn.parameters())
    norm_params = sum(p.numel() for p in block.attention_norm.parameters()) + \
                  sum(p.numel() for p in block.ffn_norm.parameters())

    print(f"\n  参数量统计:")
    print(f"    注意力层: {attn_params:>10,} ({attn_params / total_params * 100:.1f}%)")
    print(f"    FFN 层:   {ffn_params:>10,} ({ffn_params / total_params * 100:.1f}%)")
    print(f"    归一化:   {norm_params:>10,} ({norm_params / total_params * 100:.1f}%)")
    print(f"    总计:     {total_params:>10,}")
    print()


def demo_parameter_analysis():
    """大模型参数量分析"""
    print("=" * 60)
    print("6.5 参数量分析")
    print("=" * 60)

    models = [
        ("演示模型", ModelConfig()),
        ("Qwen2.5-0.5B", QWEN25_05B),
        ("Qwen2.5-7B", ModelConfig(
            vocab_size=152064, hidden_dim=3584, intermediate_dim=18944,
            num_layers=28, num_heads=28, num_kv_heads=4, max_seq_len=4096
        )),
    ]

    for name, config in models:
        head_dim = config.hidden_dim // config.num_heads

        # 嵌入层
        embed = config.vocab_size * config.hidden_dim

        # 每层注意力
        q_params = config.hidden_dim * (config.num_heads * head_dim)
        k_params = config.hidden_dim * (config.num_kv_heads * head_dim)
        v_params = config.hidden_dim * (config.num_kv_heads * head_dim)
        o_params = (config.num_heads * head_dim) * config.hidden_dim
        attn_per_layer = q_params + k_params + v_params + o_params

        # 每层 FFN
        ffn_per_layer = 3 * config.hidden_dim * config.intermediate_dim

        # 每层归一化
        norm_per_layer = 2 * config.hidden_dim

        # 每层总计
        block_per_layer = attn_per_layer + ffn_per_layer + norm_per_layer

        # 最终归一化 + LM Head
        final_norm = config.hidden_dim
        lm_head = config.hidden_dim * config.vocab_size

        # 总计
        total = embed + config.num_layers * block_per_layer + final_norm + lm_head

        print(f"\n  === {name} ===")
        print(f"  hidden_dim={config.hidden_dim}, layers={config.num_layers}, "
              f"heads={config.num_heads}, kv_heads={config.num_kv_heads}")
        print(f"  {'组件':<20} {'参数量':>14} {'占比':>8}")
        print("  " + "-" * 45)
        print(f"  {'嵌入层':<20} {embed:>14,} {embed / total * 100:>7.1f}%")
        print(f"  {'注意力(×{})'.format(config.num_layers):<20} "
              f"{attn_per_layer * config.num_layers:>14,} "
              f"{attn_per_layer * config.num_layers / total * 100:>7.1f}%")
        print(f"  {'FFN(×{})'.format(config.num_layers):<20} "
              f"{ffn_per_layer * config.num_layers:>14,} "
              f"{ffn_per_layer * config.num_layers / total * 100:>7.1f}%")
        print(f"  {'LM Head':<20} {lm_head:>14,} {lm_head / total * 100:>7.1f}%")
        print(f"  {'总计':<20} {total:>14,}")
        print(f"  {'≈':>22} {total / 1e9:.2f}B")

        # 内存估算
        fp16_mb = total * 2 / (1024 ** 2)
        int4_mb = total * 0.5 / (1024 ** 2)
        print(f"  内存: FP16={fp16_mb:.0f}MB, INT4={int4_mb:.0f}MB")

    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第6章 构建完整的 Transformer 解码器                  ║")
    print("║     组件实现: RMSNorm + SwiGLU + Attention + Block      ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_rmsnorm()
    demo_ffn()
    demo_transformer_block()
    demo_parameter_analysis()

    print("=" * 60)
    print("✅ Transformer Block 组件演示完成！")
    print("   接下来运行 mini_gpt.py 构建完整的模型并进行文本生成")
    print("=" * 60)


if __name__ == "__main__":
    main()
