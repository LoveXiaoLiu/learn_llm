"""
第3章 数学基础速览 —— 线性代数篇
运行方式: python math_basics.py

本脚本覆盖:
- 张量的创建与基本操作
- 矩阵乘法（Transformer 的核心运算）
- 向量点积与余弦相似度
- 多头注意力中的维度变换
- 低秩近似（LoRA 的数学基础）
"""

import torch
import torch.nn.functional as F


def tensor_basics():
    """3.1.1 标量、向量、矩阵、张量"""
    print("=" * 60)
    print("3.1.1 张量基础：大模型中的数据结构")
    print("=" * 60)

    # 标量 —— 0维张量
    lr = torch.tensor(3e-4)
    print(f"\n标量（学习率）: {lr}")
    print(f"  维度: {lr.dim()}, 形状: {lr.shape}")

    # 向量 —— 1维张量
    token_embedding = torch.randn(8)
    print(f"\n向量（Token 嵌入，8维简化版）:")
    print(f"  形状: {token_embedding.shape}")
    print(f"  值: {[f'{v:.3f}' for v in token_embedding.tolist()]}")

    # 矩阵 —— 2维张量
    weight = torch.randn(8, 8)
    print(f"\n矩阵（线性层权重）:")
    print(f"  形状: {weight.shape}")
    print(f"  元素总数: {weight.numel()}")

    # 3D 张量 —— 大模型中最常见的形状
    batch_size, seq_len, hidden_dim = 2, 4, 8
    hidden_states = torch.randn(batch_size, seq_len, hidden_dim)
    print(f"\n3D 张量（一个 batch 的隐藏状态）:")
    print(f"  形状: {hidden_states.shape}")
    print(f"  batch_size={batch_size}, seq_len={seq_len}, hidden_dim={hidden_dim}")

    # 4D 张量 —— 注意力权重
    num_heads = 2
    attn_weights = torch.randn(batch_size, num_heads, seq_len, seq_len)
    print(f"\n4D 张量（注意力权重）:")
    print(f"  形状: {attn_weights.shape}")
    print(f"  含义: [batch, num_heads, seq_len, seq_len]")

    # 大模型中的实际维度
    print(f"\n💡 大模型中的典型维度:")
    print(f"  LLaMA-7B:  hidden_dim=4096, num_heads=32, vocab_size=32000")
    print(f"  Qwen2.5-7B: hidden_dim=3584, num_heads=28, vocab_size=152064")
    print()


def matrix_multiplication():
    """3.1.2 矩阵乘法：大模型最核心的运算"""
    print("=" * 60)
    print("3.1.2 矩阵乘法：大模型最核心的运算")
    print("=" * 60)

    # 基本矩阵乘法
    A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    C = A @ B  # 等价于 torch.matmul(A, B)

    print(f"\n基本矩阵乘法:")
    print(f"  A ({A.shape}) @ B ({B.shape}) = C ({C.shape})")
    print(f"  A =\n{A}")
    print(f"  B =\n{B}")
    print(f"  C = A @ B =\n{C}")
    print(f"  验证 C[0,0] = 1×5 + 2×7 = {1*5 + 2*7}")

    # 模拟 Transformer 中的前馈网络（FFN）
    print(f"\n--- 模拟 Transformer FFN ---")
    batch_size, seq_len, hidden_dim = 2, 4, 8
    ffn_dim = 16  # 中间维度通常是 hidden_dim 的 4 倍

    x = torch.randn(batch_size, seq_len, hidden_dim)
    W_up = torch.randn(hidden_dim, ffn_dim)
    W_down = torch.randn(ffn_dim, hidden_dim)

    # FFN: 先升维再降维
    h = x @ W_up       # [2, 4, 8] @ [8, 16] → [2, 4, 16]
    output = h @ W_down  # [2, 4, 16] @ [16, 8] → [2, 4, 8]

    print(f"  输入 x:    {x.shape}")
    print(f"  升维 W_up: {W_up.shape}  → h = x @ W_up: {h.shape}")
    print(f"  降维 W_down: {W_down.shape} → output = h @ W_down: {output.shape}")
    print(f"  输入输出形状相同: {x.shape == output.shape} ✅")

    # 模拟 QKV 投影
    print(f"\n--- 模拟注意力 QKV 投影 ---")
    W_Q = torch.randn(hidden_dim, hidden_dim)
    W_K = torch.randn(hidden_dim, hidden_dim)
    W_V = torch.randn(hidden_dim, hidden_dim)

    Q = x @ W_Q  # [2, 4, 8] @ [8, 8] → [2, 4, 8]
    K = x @ W_K
    V = x @ W_V

    print(f"  Q = x @ W_Q: {Q.shape}")
    print(f"  K = x @ W_K: {K.shape}")
    print(f"  V = x @ W_V: {V.shape}")

    # 注意力分数 Q @ K^T
    attn_scores = Q @ K.transpose(-2, -1)  # [2, 4, 8] @ [2, 8, 4] → [2, 4, 4]
    print(f"  Attn = Q @ K^T: {attn_scores.shape}")
    print(f"  → 这是一个 [seq_len × seq_len] 的注意力矩阵，每个位置对所有位置的注意力分数")
    print()


def dot_product_and_similarity():
    """3.1.3 向量点积与相似度"""
    print("=" * 60)
    print("3.1.3 向量点积与余弦相似度")
    print("=" * 60)

    # 模拟词嵌入向量
    token_cat = torch.tensor([0.9, 0.1, 0.8, 0.2])    # "猫"
    token_dog = torch.tensor([0.85, 0.15, 0.75, 0.25])  # "狗"
    token_car = torch.tensor([0.1, 0.9, 0.2, 0.8])      # "汽车"

    # 点积
    dot_cat_dog = torch.dot(token_cat, token_dog)
    dot_cat_car = torch.dot(token_cat, token_car)

    # 余弦相似度
    cos_cat_dog = F.cosine_similarity(token_cat.unsqueeze(0), token_dog.unsqueeze(0))
    cos_cat_car = F.cosine_similarity(token_cat.unsqueeze(0), token_car.unsqueeze(0))

    print(f"\n词向量:")
    print(f"  '猫':   {token_cat.tolist()}")
    print(f"  '狗':   {token_dog.tolist()}")
    print(f"  '汽车': {token_car.tolist()}")

    print(f"\n点积（衡量相似度，受向量长度影响）:")
    print(f"  猫·狗: {dot_cat_dog:.4f}")
    print(f"  猫·车: {dot_cat_car:.4f}")

    print(f"\n余弦相似度（归一化，不受长度影响，范围 [-1, 1]）:")
    print(f"  cos(猫, 狗): {cos_cat_dog.item():.4f}")
    print(f"  cos(猫, 车): {cos_cat_car.item():.4f}")

    print(f"\n→ '猫'和'狗'更相似（都是动物），'猫'和'汽车'差异大")
    print(f"💡 注意力机制中 Q@K^T 本质上就是在计算每对 Token 之间的点积相似度")
    print()


def dimension_transforms():
    """3.1.4 转置与维度变换"""
    print("=" * 60)
    print("3.1.4 多头注意力中的维度变换")
    print("=" * 60)

    batch_size, seq_len, hidden_dim = 2, 4, 8
    num_heads = 2
    head_dim = hidden_dim // num_heads  # 8 / 2 = 4

    x = torch.randn(batch_size, seq_len, hidden_dim)
    print(f"\n原始隐藏状态: {x.shape}  [batch, seq_len, hidden_dim]")

    # Step 1: 拆分成多头
    x_multi = x.view(batch_size, seq_len, num_heads, head_dim)
    print(f"Step 1 - view 拆分多头: {x_multi.shape}  [batch, seq_len, num_heads, head_dim]")

    # Step 2: 交换维度，让每个头独立计算
    x_multi = x_multi.permute(0, 2, 1, 3)
    print(f"Step 2 - permute 交换: {x_multi.shape}  [batch, num_heads, seq_len, head_dim]")

    # Step 3: 计算注意力 Q @ K^T
    Q = K = V = x_multi
    K_T = K.transpose(-2, -1)
    print(f"Step 3 - K 转置: {K_T.shape}  [batch, num_heads, head_dim, seq_len]")

    attn = Q @ K_T
    print(f"Step 4 - Q @ K^T: {attn.shape}  [batch, num_heads, seq_len, seq_len]")

    # Step 5: Softmax + @ V
    import math
    attn = F.softmax(attn / math.sqrt(head_dim), dim=-1)
    output = attn @ V
    print(f"Step 5 - Attn @ V: {output.shape}  [batch, num_heads, seq_len, head_dim]")

    # Step 6: 合并多头
    output = output.permute(0, 2, 1, 3).contiguous()
    print(f"Step 6 - permute 回来: {output.shape}  [batch, seq_len, num_heads, head_dim]")

    output = output.view(batch_size, seq_len, hidden_dim)
    print(f"Step 7 - view 合并: {output.shape}  [batch, seq_len, hidden_dim]")

    print(f"\n💡 输入和输出形状完全相同 → 多个 Transformer Block 可以堆叠")
    print(f"💡 第5章会详细讲解整个注意力计算过程")
    print()


def low_rank_approximation():
    """3.1.5 低秩近似（LoRA 的数学基础）"""
    print("=" * 60)
    print("3.1.5 低秩近似：LoRA 的数学直觉")
    print("=" * 60)

    # 参数效率计算
    m, n = 4096, 4096
    r = 16

    original_params = m * n
    lora_params = r * (m + n)
    compression_ratio = original_params / lora_params

    print(f"\n=== LoRA 参数效率 ===")
    print(f"原始权重: {m} × {n} = {original_params:,} 参数")
    print(f"LoRA (r={r}): B({m}×{r}) + A({r}×{n}) = {lora_params:,} 参数")
    print(f"压缩比: {compression_ratio:.1f}x （只需原来的 {1/compression_ratio*100:.2f}% 参数）")

    # 用小维度演示 SVD 低秩近似
    print(f"\n=== SVD 低秩近似效果 ===")
    torch.manual_seed(42)
    m_small, n_small, r_small = 8, 8, 2

    # 创建一个"接近低秩"的矩阵
    W_true = (torch.randn(m_small, r_small) @ torch.randn(r_small, n_small)
              + 0.1 * torch.randn(m_small, n_small))

    U, S, Vh = torch.linalg.svd(W_true, full_matrices=False)

    print(f"奇异值: {[f'{s:.3f}' for s in S.tolist()]}")
    print(f"→ 前 2 个奇异值占主导，说明矩阵接近低秩")
    print()

    for rank in [1, 2, 4, 8]:
        W_approx = U[:, :rank] @ torch.diag(S[:rank]) @ Vh[:rank, :]
        error = torch.norm(W_true - W_approx) / torch.norm(W_true)
        bar = "█" * int((1 - error) * 30)
        print(f"  秩={rank} → 相对误差: {error:.4f}, 近似质量: {bar}")

    print(f"\n💡 微调时的参数增量通常是低秩的 → 小 r 就能很好地近似")
    print(f"💡 第 10-11 章会详细讲解 LoRA 的原理和实战")
    print()


def main():
    """运行所有线性代数示例"""
    print("╔══════════════════════════════════════════════════════╗")
    print("║     第3章 数学基础速览 —— 线性代数篇                  ║")
    print("║     大模型中 90% 的计算都是矩阵运算                   ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    tensor_basics()
    matrix_multiplication()
    dot_product_and_similarity()
    dimension_transforms()
    low_rank_approximation()

    print("=" * 60)
    print("✅ 线性代数基础演示完成！")
    print("   接下来运行 probability_basics.py 学习概率与信息论")
    print("=" * 60)


if __name__ == "__main__":
    main()
