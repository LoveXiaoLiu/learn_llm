"""
第6章 构建完整的 Transformer 解码器 —— 迷你 GPT 模型
运行方式: python mini_gpt.py

本脚本覆盖:
- 完整的 Transformer Decoder 模型
- 文本生成循环 (Prefill + Decode)
- 采样策略 (Greedy, Temperature, Top-K, Top-P)
- 用随机权重演示完整生成流程
- 模型配置与参数量统计
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass

# 从 transformer_block.py 导入组件
# 这里为了独立运行，重新定义关键组件
from transformer_block import (
    ModelConfig, RMSNorm, SwiGLUFFN, Attention,
    TransformerBlock, precompute_rope_freqs, QWEN25_05B,
)


# ============================================================
# 完整的 Transformer Decoder 模型
# ============================================================

class TransformerDecoder(nn.Module):
    """
    完整的 Transformer Decoder 模型 (GPT 架构)
    
    兼容 Qwen2.5 / LLaMA 架构:
    - Token Embedding
    - N × TransformerBlock (Pre-Norm, GQA, RoPE, SwiGLU)
    - Final RMSNorm
    - LM Head (线性投影到词表)
    - KV Cache 支持
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token 嵌入
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_dim)

        # N 个 Transformer Block
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])

        # 最终归一化
        self.final_norm = RMSNorm(config.hidden_dim, config.norm_eps)

        # LM Head: 隐藏状态 → 词表概率
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        # 预计算 RoPE 频率
        head_dim = config.hidden_dim // config.num_heads
        self.freqs_cos, self.freqs_sin = precompute_rope_freqs(
            head_dim, config.max_seq_len, config.rope_theta
        )

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """权重初始化"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, start_pos=0, kv_caches=None):
        """
        前向传播

        Args:
            token_ids: [batch, seq_len] Token ID 序列
            start_pos: RoPE/KV Cache 的起始位置
            kv_caches: 每层的 KV Cache 列表, 长度 = num_layers

        Returns:
            logits: [batch, seq_len, vocab_size] 每个位置的预测分数
            new_caches: 更新后的 KV Cache 列表
        """
        batch, seq_len = token_ids.shape

        # 1. Token 嵌入
        x = self.embedding(token_ids)  # [batch, seq_len, hidden_dim]

        # 2. 准备 RoPE 频率
        freqs_cos = self.freqs_cos[start_pos:start_pos + seq_len].to(x.device)
        freqs_sin = self.freqs_sin[start_pos:start_pos + seq_len].to(x.device)

        # 3. 通过 N 个 Transformer Block
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = block(x, freqs_cos, freqs_sin, kv_cache=cache)
            new_caches.append(new_cache)

        # 4. 最终归一化
        x = self.final_norm(x)

        # 5. LM Head
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]

        return logits, new_caches


# ============================================================
# 采样策略
# ============================================================

def greedy_sampling(logits):
    """贪心采样：选概率最高的 Token"""
    return logits.argmax(dim=-1)


def temperature_sampling(logits, temperature=1.0):
    """带温度的采样"""
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def top_k_sampling(logits, k=50, temperature=1.0):
    """Top-K 采样：只考虑概率最高的 K 个 Token"""
    logits = logits / temperature

    # 找到 top-k 的阈值
    top_k_values, _ = torch.topk(logits, k, dim=-1)
    min_top_k = top_k_values[:, -1].unsqueeze(-1)

    # 将低于阈值的 logits 设为 -inf
    logits = logits.masked_fill(logits < min_top_k, float('-inf'))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def top_p_sampling(logits, p=0.9, temperature=1.0):
    """
    Top-P (Nucleus) 采样：只考虑累积概率达到 P 的 Token
    """
    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)

    # 按概率降序排列
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)

    # 计算累积概率
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # 找到超过 p 的位置
    sorted_mask = cumulative_probs - sorted_probs > p
    sorted_probs[sorted_mask] = 0.0

    # 重新归一化
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

    # 采样
    next_token_sorted = torch.multinomial(sorted_probs, num_samples=1)
    next_token = sorted_indices.gather(-1, next_token_sorted).squeeze(-1)

    return next_token


# ============================================================
# 文本生成
# ============================================================

@torch.no_grad()
def generate(
    model,
    prompt_ids,
    max_new_tokens=50,
    temperature=0.8,
    top_p=0.9,
    eos_token_id=None,
    verbose=False,
):
    """
    自回归文本生成

    Args:
        model: TransformerDecoder 模型
        prompt_ids: [1, prompt_len] 提示词的 Token IDs
        max_new_tokens: 最大生成 Token 数
        temperature: 温度参数 (T=0 为贪心)
        top_p: Top-P 采样参数
        eos_token_id: EOS Token ID
        verbose: 是否打印每步详情

    Returns:
        generated_ids: 生成的 Token ID 列表
    """
    model.eval()

    batch_size, prompt_len = prompt_ids.shape
    generated_ids = []

    # === Prefill 阶段 ===
    logits, caches = model(prompt_ids, start_pos=0)

    if verbose:
        print(f"  Prefill: 处理 {prompt_len} 个 Token")

    # 取最后一个位置的 logits 来生成第一个新 Token
    next_logits = logits[:, -1, :]  # [batch, vocab_size]

    # === Decode 阶段 ===
    for step in range(max_new_tokens):
        # 采样下一个 Token
        if temperature == 0:
            next_token = greedy_sampling(next_logits)
        else:
            next_token = top_p_sampling(next_logits, p=top_p, temperature=temperature)

        # 检查 EOS
        if eos_token_id is not None and next_token.item() == eos_token_id:
            if verbose:
                print(f"  Step {step + 1}: 生成 EOS，停止")
            break

        generated_ids.append(next_token.item())

        if verbose:
            print(f"  Step {step + 1}: Token ID = {next_token.item()}")

        # 用新 Token 继续生成
        next_input = next_token.unsqueeze(0)  # [1, 1]
        logits, caches = model(next_input, start_pos=prompt_len + step, kv_caches=caches)
        next_logits = logits[:, -1, :]

    return generated_ids


# ============================================================
# 演示
# ============================================================

def demo_full_model():
    """演示完整的 Transformer Decoder 模型"""
    print("=" * 60)
    print("6.4 完整的 Transformer Decoder 模型")
    print("=" * 60)

    config = ModelConfig(
        vocab_size=1000,
        hidden_dim=128,
        intermediate_dim=384,
        num_layers=4,
        num_heads=8,
        num_kv_heads=4,
        max_seq_len=256,
    )

    model = TransformerDecoder(config)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n  模型配置:")
    print(f"    vocab_size={config.vocab_size}")
    print(f"    hidden_dim={config.hidden_dim}")
    print(f"    intermediate_dim={config.intermediate_dim}")
    print(f"    num_layers={config.num_layers}")
    print(f"    num_heads={config.num_heads}")
    print(f"    num_kv_heads={config.num_kv_heads}")

    print(f"\n  总参数量: {total_params:,}")
    print(f"  模型大小: {total_params * 4 / 1024 / 1024:.1f} MB (FP32)")

    # 前向传播测试
    torch.manual_seed(42)
    token_ids = torch.randint(0, config.vocab_size, (1, 10))
    logits, caches = model(token_ids)

    print(f"\n  前向传播:")
    print(f"    输入: {token_ids.shape}")
    print(f"    输出 logits: {logits.shape}")
    print(f"    输出表示: 每个位置预测下一个 Token 的概率分布（{config.vocab_size} 个候选）")

    # 取最后一个位置的预测
    last_logits = logits[0, -1, :]
    probs = F.softmax(last_logits, dim=-1)
    top5 = torch.topk(probs, 5)
    print(f"\n  最后位置的 Top-5 预测:")
    for i in range(5):
        print(f"    Token {top5.indices[i].item():>5}: 概率 {top5.values[i].item():.4f}")
    print(f"  (随机权重，所以预测是随机的)")
    print()


def demo_generation():
    """演示文本生成"""
    print("=" * 60)
    print("6.6 文本生成演示")
    print("=" * 60)

    config = ModelConfig(
        vocab_size=100,
        hidden_dim=64,
        intermediate_dim=192,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=128,
    )

    torch.manual_seed(42)
    model = TransformerDecoder(config)

    # 模拟 prompt
    prompt_ids = torch.tensor([[1, 5, 10, 20, 30]])  # 假设这是 "Hello world"

    print(f"\n  模型: {sum(p.numel() for p in model.parameters()):,} 参数")
    print(f"  Prompt IDs: {prompt_ids[0].tolist()}")
    print(f"\n  生成过程:")

    generated = generate(
        model, prompt_ids,
        max_new_tokens=10,
        temperature=0.8,
        top_p=0.9,
        verbose=True,
    )

    print(f"\n  生成的 Token IDs: {generated}")
    print(f"  完整序列: {prompt_ids[0].tolist() + generated}")
    print(f"\n  注意: 模型使用随机权重，所以生成的是随机 Token")
    print(f"  要生成有意义的文本，需要加载预训练权重（见 load_weights.py）")
    print()


def demo_sampling_strategies():
    """对比不同的采样策略"""
    print("=" * 60)
    print("6.6.1 采样策略对比")
    print("=" * 60)

    # 模拟一个 logits 分布
    torch.manual_seed(42)
    vocab_size = 20
    logits = torch.randn(1, vocab_size)
    # 让某些 Token 有更高的概率
    logits[0, 5] = 3.0   # "好的"
    logits[0, 8] = 2.5   # "可以"
    logits[0, 12] = 2.0  # "当然"

    probs = F.softmax(logits, dim=-1)
    print(f"\n  原始概率分布 (top-5):")
    top5 = torch.topk(probs[0], 5)
    for i in range(5):
        bar = "█" * int(top5.values[i].item() * 50)
        print(f"    Token {top5.indices[i].item():>3}: {top5.values[i].item():.4f} {bar}")

    # 对比不同策略
    strategies = [
        ("Greedy (T=0)", lambda l: greedy_sampling(l)),
        ("T=0.5 (确定)", lambda l: temperature_sampling(l, 0.5)),
        ("T=1.0 (标准)", lambda l: temperature_sampling(l, 1.0)),
        ("T=2.0 (随机)", lambda l: temperature_sampling(l, 2.0)),
        ("Top-K (K=5)", lambda l: top_k_sampling(l, k=5)),
        ("Top-P (P=0.9)", lambda l: top_p_sampling(l, p=0.9)),
    ]

    print(f"\n  各策略生成 20 次的结果:")
    for name, strategy in strategies:
        tokens = [strategy(logits).item() for _ in range(20)]
        unique = len(set(tokens))
        most_common = max(set(tokens), key=tokens.count)
        print(f"    {name:<20}: 结果={tokens[:10]}... "
              f"({unique} 种不同 Token, 最常见={most_common})")

    print(f"\n💡 采样策略选择指南:")
    print(f"   - 代码生成 → Greedy 或低温度 (T=0.1-0.3)")
    print(f"   - 对话 → Top-P (P=0.9) + 中等温度 (T=0.7-0.9)")
    print(f"   - 创意写作 → 高温度 (T=1.0-1.5) + Top-P")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第6章 构建完整的 Transformer 解码器                  ║")
    print("║     完整的迷你 GPT 模型: 前向传播 + 文本生成             ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_full_model()
    demo_generation()
    demo_sampling_strategies()

    print("=" * 60)
    print("✅ 迷你 GPT 模型演示完成！")
    print()
    print("📚 第6章所有代码:")
    print("   transformer_block.py → 核心组件 (RMSNorm/SwiGLU/Attention/Block)")
    print("   mini_gpt.py          → 完整模型 + 文本生成 + 采样策略")
    print("   load_weights.py      → 加载 HuggingFace 真实权重（可选）")
    print()
    print("   下一章: 第7章 预训练数据工程")
    print("=" * 60)


if __name__ == "__main__":
    main()
