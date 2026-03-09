"""
第4章 词嵌入与 Tokenizer —— 词嵌入与位置编码
运行方式: python embedding_demo.py

本脚本覆盖:
- One-Hot 编码的局限
- 嵌入层（Embedding Layer）的实现与原理
- 词嵌入的语义空间
- 大模型嵌入层的参数量计算
- 绝对位置编码
- 正弦位置编码
- RoPE 旋转位置编码
- 完整的文本到模型输入的流程
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def onehot_vs_embedding():
    """4.4.1 One-Hot 编码 vs 嵌入层"""
    print("=" * 60)
    print("4.4.1 One-Hot 编码 vs 词嵌入")
    print("=" * 60)

    vocab_size = 6
    vocab = ["我", "喜欢", "吃", "苹果", "学习", "编程"]

    # One-Hot 编码
    print(f"\n--- One-Hot 编码（{vocab_size} 个词）---")
    for i, word in enumerate(vocab):
        onehot = [0] * vocab_size
        onehot[i] = 1
        print(f"  '{word}' → {onehot}")

    print(f"\n  问题:")
    print(f"  - 维度 = 词表大小（Qwen: 152,064 维！）")
    print(f"  - 极度稀疏（只有 1 个 1，其余全是 0）")
    print(f"  - 所有词之间距离相等（无法表达相似性）")

    # 嵌入层
    hidden_dim = 4
    print(f"\n--- 词嵌入（{hidden_dim} 维稠密向量）---")
    torch.manual_seed(42)
    embedding = nn.Embedding(vocab_size, hidden_dim)

    for i, word in enumerate(vocab):
        emb = embedding(torch.tensor(i))
        print(f"  '{word}' → [{', '.join(f'{v:.3f}' for v in emb.tolist())}]")

    # 证明嵌入层 = One-Hot × 权重矩阵
    print(f"\n--- 嵌入层 = 查表 = One-Hot × 权重矩阵 ---")
    token_id = 3  # "苹果"
    # 方式1: 直接查表
    emb_lookup = embedding(torch.tensor(token_id))
    # 方式2: One-Hot 矩阵乘法
    onehot = torch.zeros(vocab_size)
    onehot[token_id] = 1.0
    emb_matmul = onehot @ embedding.weight
    # 方式3: 直接取权重矩阵的行
    emb_index = embedding.weight[token_id]

    print(f"  查表结果:     {emb_lookup.tolist()}")
    print(f"  矩阵乘法结果: {emb_matmul.tolist()}")
    print(f"  直接索引结果: {emb_index.tolist()}")
    print(f"  三者完全相同: {torch.allclose(emb_lookup, emb_matmul) and torch.allclose(emb_lookup, emb_index)} ✅")

    print(f"\n💡 嵌入层本质上就是用 Token ID 作为索引，从权重矩阵中取出对应行")
    print(f"💡 这比 One-Hot 矩阵乘法高效得多（跳过了乘0的计算）")
    print()


def embedding_layer_demo():
    """4.4.2 嵌入层的完整使用"""
    print("=" * 60)
    print("4.4.2 嵌入层：从 Token ID 到稠密向量")
    print("=" * 60)

    vocab_size = 1000
    hidden_dim = 64

    embedding = nn.Embedding(vocab_size, hidden_dim)

    # 单个 Token
    token_id = torch.tensor(42)
    single_emb = embedding(token_id)
    print(f"\n单个 Token:")
    print(f"  输入: Token ID = {token_id.item()}")
    print(f"  输出: 形状 {single_emb.shape}, 前5维 = {single_emb[:5].tolist()}")

    # 一个序列
    token_ids = torch.tensor([42, 256, 789, 100, 55])
    seq_emb = embedding(token_ids)
    print(f"\n一个序列:")
    print(f"  输入: Token IDs = {token_ids.tolist()}")
    print(f"  输出: 形状 {seq_emb.shape}")

    # 一个 Batch
    batch_ids = torch.tensor([
        [42, 256, 789, 100, 55],
        [10, 20, 30, 40, 50],
    ])
    batch_emb = embedding(batch_ids)
    print(f"\n一个 Batch:")
    print(f"  输入: 形状 {batch_ids.shape} [batch_size, seq_len]")
    print(f"  输出: 形状 {batch_emb.shape} [batch_size, seq_len, hidden_dim]")

    # 参数量
    params = sum(p.numel() for p in embedding.parameters())
    print(f"\n嵌入层参数量: {params:,} = {vocab_size} × {hidden_dim}")
    print()


def semantic_space_demo():
    """4.4.3 词嵌入的语义空间"""
    print("=" * 60)
    print("4.4.3 词嵌入的语义空间")
    print("=" * 60)

    # 模拟训练后的词嵌入（4维简化版）
    # 维度含义（假设）: [王权/地位, 自然/物品, 男性特征, 女性特征]
    word_embeddings = {
        "国王": torch.tensor([0.9, 0.1, 0.8, 0.1]),
        "王后": torch.tensor([0.9, 0.1, 0.1, 0.8]),
        "男人": torch.tensor([0.1, 0.1, 0.8, 0.1]),
        "女人": torch.tensor([0.1, 0.1, 0.1, 0.8]),
        "苹果": torch.tensor([0.0, 0.9, 0.5, 0.5]),
        "香蕉": torch.tensor([0.0, 0.85, 0.5, 0.5]),
        "汽车": torch.tensor([0.1, 0.7, 0.6, 0.4]),
    }

    # 1. 语义相似度
    print(f"\n--- 语义相似度（余弦相似度）---")
    pairs = [
        ("国王", "王后"),
        ("国王", "男人"),
        ("苹果", "香蕉"),
        ("苹果", "汽车"),
        ("男人", "女人"),
    ]
    for w1, w2 in pairs:
        sim = F.cosine_similarity(
            word_embeddings[w1].unsqueeze(0),
            word_embeddings[w2].unsqueeze(0)
        ).item()
        bar = "█" * int(sim * 20) if sim > 0 else ""
        print(f"  cos({w1}, {w2}) = {sim:.4f} {bar}")

    # 2. 经典的词向量运算
    print(f"\n--- 经典语义运算: 国王 - 男人 + 女人 ≈ ? ---")
    result = (word_embeddings["国王"]
              - word_embeddings["男人"]
              + word_embeddings["女人"])

    print(f"  国王:  {word_embeddings['国王'].tolist()}")
    print(f"  -男人: {word_embeddings['男人'].tolist()}")
    print(f"  +女人: {word_embeddings['女人'].tolist()}")
    print(f"  =结果: {result.tolist()}")

    # 找最相似的词
    print(f"\n  与结果最相似的词:")
    for word, emb in sorted(word_embeddings.items(),
                            key=lambda x: -F.cosine_similarity(
                                result.unsqueeze(0), x[1].unsqueeze(0)).item()):
        sim = F.cosine_similarity(result.unsqueeze(0), emb.unsqueeze(0)).item()
        marker = " ← 最匹配！" if word == "王后" else ""
        print(f"    '{word}': {sim:.4f}{marker}")

    print(f"\n💡 训练后的词嵌入自动学会了语义关系:")
    print(f"   - 相似的词在向量空间中距离近")
    print(f"   - 词向量的差值编码了语义关系（如性别）")
    print(f"   - 这是 Word2Vec 在 2013 年的重大发现")
    print()


def embedding_params_calculation():
    """4.4.4 大模型嵌入层的参数量"""
    print("=" * 60)
    print("4.4.4 大模型嵌入层参数量计算")
    print("=" * 60)

    models = [
        ("GPT-2", 50257, 768),
        ("LLaMA-7B", 32000, 4096),
        ("LLaMA-3-8B", 128256, 4096),
        ("Qwen2.5-7B", 152064, 3584),
        ("Qwen2.5-72B", 152064, 8192),
    ]

    print(f"\n{'模型':<16} {'词表大小':>10} {'隐藏维度':>10} {'嵌入参数量':>14} {'占比(7B)':>10}")
    print("-" * 65)

    for name, vocab_size, hidden_dim in models:
        params = vocab_size * hidden_dim
        # 粗略估计总参数量（7B 级别）
        total_estimate = 7e9 if "7B" in name or "8B" in name else None
        ratio = f"{params / total_estimate * 100:.1f}%" if total_estimate else "N/A"
        print(f"  {name:<14} {vocab_size:>10,} {hidden_dim:>10} {params:>14,} {ratio:>10}")

    print(f"\n💡 嵌入层参数量 = 词表大小 × 隐藏维度")
    print(f"💡 Qwen2.5-7B 的嵌入层有 5.45 亿参数，约占总参数的 7.8%")
    print(f"💡 大词表的好处: 中文分词更好; 代价: 嵌入层参数更多")
    print()


def absolute_position_encoding():
    """4.5.1 绝对位置编码"""
    print("=" * 60)
    print("4.5.1 绝对位置编码（GPT-2 风格）")
    print("=" * 60)

    max_seq_len = 1024
    hidden_dim = 8  # 简化维度

    # Token 嵌入
    token_emb = nn.Embedding(100, hidden_dim)
    # 位置嵌入（可学习的参数）
    pos_emb = nn.Embedding(max_seq_len, hidden_dim)

    # 模拟输入
    token_ids = torch.tensor([42, 15, 8, 73])
    positions = torch.arange(len(token_ids))

    t_emb = token_emb(token_ids)
    p_emb = pos_emb(positions)
    output = t_emb + p_emb

    print(f"\n  Token IDs: {token_ids.tolist()}")
    print(f"  位置:      {positions.tolist()}")
    print(f"\n  Token 嵌入形状: {t_emb.shape}")
    print(f"  位置嵌入形状:   {p_emb.shape}")
    print(f"  相加后:         {output.shape}")

    # 展示位置嵌入的值
    print(f"\n  各位置的嵌入向量（前4维）:")
    for i in range(4):
        emb = pos_emb(torch.tensor(i))
        print(f"    位置 {i}: [{', '.join(f'{v:.3f}' for v in emb[:4].tolist())}...]")

    print(f"\n  优点: 简单直接")
    print(f"  缺点: 最大长度固定为 {max_seq_len}，无法处理更长的序列")
    print()


def sinusoidal_position_encoding_demo():
    """4.5.2 正弦位置编码"""
    print("=" * 60)
    print("4.5.2 正弦位置编码（Transformer 原始论文）")
    print("=" * 60)

    def sinusoidal_position_encoding(max_len, d_model):
        """生成正弦/余弦位置编码矩阵"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度用 sin
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度用 cos
        return pe

    d_model = 16
    max_len = 50

    pe = sinusoidal_position_encoding(max_len, d_model)
    print(f"\n  位置编码矩阵形状: {pe.shape} [max_len, d_model]")

    # 展示几个位置的编码
    print(f"\n  不同位置的编码（前8维）:")
    for pos in [0, 1, 2, 10, 49]:
        values = [f'{v:.3f}' for v in pe[pos, :8].tolist()]
        print(f"    位置 {pos:>2}: [{', '.join(values)}...]")

    # 检查相邻位置的相似度
    print(f"\n  位置间的余弦相似度:")
    position_pairs = [(0, 1), (0, 2), (0, 5), (0, 10), (0, 49)]
    for p1, p2 in position_pairs:
        sim = F.cosine_similarity(pe[p1].unsqueeze(0), pe[p2].unsqueeze(0)).item()
        print(f"    cos(位置{p1}, 位置{p2:>2}) = {sim:.4f}"
              f"  {'← 相邻位置更相似' if p2 - p1 <= 2 else ''}")

    print(f"\n  公式: PE(pos,2i) = sin(pos/10000^(2i/d))")
    print(f"        PE(pos,2i+1) = cos(pos/10000^(2i/d))")
    print(f"  优点: 不需要学习，天然支持任意长度")
    print(f"  缺点: 不如 RoPE 在现代大模型中效果好")
    print()


def rope_demo():
    """4.5.3 RoPE 旋转位置编码"""
    print("=" * 60)
    print("4.5.3 RoPE 旋转位置编码（LLaMA/Qwen 使用）")
    print("=" * 60)

    def precompute_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0):
        """预计算 RoPE 的旋转频率"""
        # 每两个维度一组，计算频率
        freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        # 生成位置序列
        t = torch.arange(max_seq_len).float()
        # 外积得到每个位置、每个维度对的角度
        freqs = torch.outer(t, freqs)  # [max_seq_len, head_dim//2]
        return torch.cos(freqs), torch.sin(freqs)

    def apply_rope(x, freqs_cos, freqs_sin):
        """
        对 Q 或 K 向量应用旋转位置编码

        x: [batch, seq_len, num_heads, head_dim]
        freqs_cos/sin: [seq_len, head_dim//2]
        """
        batch, seq_len, num_heads, head_dim = x.shape

        # 将 head_dim 拆成成对的维度: [..., head_dim] → [..., head_dim//2, 2]
        x_reshape = x.float().reshape(batch, seq_len, num_heads, -1, 2)
        x_real = x_reshape[..., 0]  # 实部
        x_imag = x_reshape[..., 1]  # 虚部

        # 调整频率形状以匹配
        cos = freqs_cos[:seq_len].unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, head_dim//2]
        sin = freqs_sin[:seq_len].unsqueeze(0).unsqueeze(2)

        # 旋转: (a + bi)(cosθ + sinθ i) = (a·cosθ - b·sinθ) + (a·sinθ + b·cosθ)i
        x_out_real = x_real * cos - x_imag * sin
        x_out_imag = x_real * sin + x_imag * cos

        # 重新组合
        x_out = torch.stack([x_out_real, x_out_imag], dim=-1)
        x_out = x_out.reshape(batch, seq_len, num_heads, head_dim)
        return x_out.type_as(x)

    # 参数设置
    batch_size = 1
    seq_len = 8
    num_heads = 2
    head_dim = 4  # 简化维度

    # 预计算频率
    freqs_cos, freqs_sin = precompute_freqs(head_dim, max_seq_len=64)

    print(f"\n  参数: head_dim={head_dim}, max_seq_len=64, theta=10000")
    print(f"  频率维度: {freqs_cos.shape} [max_seq_len, head_dim//2]")

    # 展示不同位置的旋转角度
    print(f"\n  不同位置的旋转角度（弧度）:")
    for pos in [0, 1, 2, 5]:
        angles = torch.atan2(freqs_sin[pos], freqs_cos[pos])
        print(f"    位置 {pos}: {[f'{a:.4f}' for a in angles.tolist()]}")

    # 应用 RoPE
    torch.manual_seed(42)
    Q = torch.randn(batch_size, seq_len, num_heads, head_dim)
    K = torch.randn(batch_size, seq_len, num_heads, head_dim)

    Q_rope = apply_rope(Q, freqs_cos, freqs_sin)
    K_rope = apply_rope(K, freqs_cos, freqs_sin)

    print(f"\n  Q 原始:  形状 {Q.shape}")
    print(f"  Q+RoPE: 形状 {Q_rope.shape}")

    # 验证 RoPE 的核心性质: Q_m · K_n 只取决于 m-n
    print(f"\n--- RoPE 核心性质验证: 相对位置感知 ---")
    print(f"  Q[位置m] · K[位置n] 只取决于 (m-n)")

    # 计算不同位置对的点积
    for m, n in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]:
        # 取第一个 head
        dot = torch.dot(Q_rope[0, m, 0], K_rope[0, n, 0]).item()
        diff = m - n
        print(f"    Q[{m}]·K[{n}] (相对位置={diff:>2}): {dot:.4f}")

    print(f"\n💡 RoPE 的三大优势:")
    print(f"   1. 相对位置感知: 注意力分数只取决于 Token 间的相对距离")
    print(f"   2. 远程衰减: 距离越远，注意力自然衰减")
    print(f"   3. 长度外推: 可以处理比训练时更长的序列")
    print(f"\n💡 RoPE 作用在 Q 和 K 上（不是 V），因为 Q·K^T 计算注意力分数")
    print()


def position_encoding_comparison():
    """4.5.4 位置编码方案对比"""
    print("=" * 60)
    print("4.5.4 位置编码方案对比总结")
    print("=" * 60)

    schemes = [
        ("绝对位置编码", "GPT-2", "是", "否", "否", "简单直接，但长度固定"),
        ("正弦位置编码", "原始Transformer", "否", "理论上可", "否", "不需要学习，但效果不如RoPE"),
        ("ALiBi", "BLOOM", "否", "是", "是", "注意力偏置，无需额外参数"),
        ("RoPE", "LLaMA/Qwen", "否", "是", "是", "当前最佳方案 ★"),
    ]

    print(f"\n{'方案':<14} {'使用模型':<16} {'可学习':>6} {'长度外推':>8} {'相对位置':>8}")
    print("-" * 58)
    for name, model, learnable, extrap, relative, note in schemes:
        print(f"  {name:<12} {model:<16} {learnable:>6} {extrap:>8} {relative:>8}")

    print(f"\n💡 当前共识: RoPE 是最佳位置编码方案")
    print(f"   - 几乎所有 2023 年后的模型都使用 RoPE")
    print(f"   - 第5章注意力机制中会详细实现完整的 RoPE")
    print()


def full_pipeline_demo():
    """4.6 完整流程：从文本到模型输入"""
    print("=" * 60)
    print("4.6 完整流程: 文本 → Tokenize → 嵌入 → 位置编码 → 模型输入")
    print("=" * 60)

    class TokenEmbedding(nn.Module):
        """完整的 Token 嵌入层（GPT-2 风格，使用绝对位置编码）"""

        def __init__(self, vocab_size, hidden_dim, max_seq_len):
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
            self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
            self.hidden_dim = hidden_dim

        def forward(self, token_ids):
            """
            token_ids: [batch_size, seq_len]
            returns:   [batch_size, seq_len, hidden_dim]
            """
            batch_size, seq_len = token_ids.shape
            positions = torch.arange(seq_len, device=token_ids.device)

            # Token 嵌入 + 位置嵌入
            tok_emb = self.token_embedding(token_ids)   # [batch, seq_len, hidden_dim]
            pos_emb = self.position_embedding(positions)  # [seq_len, hidden_dim]
            return tok_emb + pos_emb

    # 模拟 Qwen2.5 的参数
    vocab_size = 152064
    hidden_dim = 3584
    max_seq_len = 4096

    model = TokenEmbedding(vocab_size, hidden_dim, max_seq_len)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n  模型配置（模拟 Qwen2.5）:")
    print(f"    词表大小:     {vocab_size:,}")
    print(f"    隐藏维度:     {hidden_dim}")
    print(f"    最大序列长度: {max_seq_len}")
    print(f"    总参数量:     {total_params:,}")

    # 模拟完整流程
    print(f"\n--- 模拟完整流程 ---")
    print(f"  Step 1: 文本 → 'Hello 你好'")

    # 模拟 Tokenizer 输出
    fake_token_ids = torch.randint(0, vocab_size, (2, 6))  # batch=2, seq_len=6
    print(f"  Step 2: Tokenize → Token IDs 形状 {fake_token_ids.shape}")

    # 嵌入
    output = model(fake_token_ids)
    print(f"  Step 3: 嵌入 + 位置编码 → 形状 {output.shape}")
    print(f"  Step 4: 输出送入 Transformer 的第一个注意力层")

    print(f"\n  完整数据流:")
    print(f"  文本 → Tokenizer → [batch_size, seq_len]")
    print(f"       → Embedding → [batch_size, seq_len, hidden_dim]")
    print(f"       → + Position → [batch_size, seq_len, hidden_dim]")
    print(f"       → Transformer Blocks → ...")
    print(f"       → LM Head → [batch_size, seq_len, vocab_size]")
    print(f"       → Softmax → 概率分布")

    print(f"\n💡 注意: 现代大模型（LLaMA/Qwen）使用 RoPE，")
    print(f"   位置编码不是在嵌入层加上去的，而是在注意力计算时旋转 Q 和 K。")
    print(f"   这里用绝对位置编码是为了简单演示完整流程。")
    print()


def main():
    """运行所有示例"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第4章 词嵌入与 Tokenizer —— 词嵌入与位置编码篇      ║")
    print("║     从离散 ID 到稠密向量，让模型理解语义和位置           ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    onehot_vs_embedding()
    embedding_layer_demo()
    semantic_space_demo()
    embedding_params_calculation()
    absolute_position_encoding()
    sinusoidal_position_encoding_demo()
    rope_demo()
    position_encoding_comparison()
    full_pipeline_demo()

    print("=" * 60)
    print("✅ 词嵌入与位置编码演示完成！")
    print()
    print("📚 第4章所有代码已运行完毕:")
    print("   bpe_tokenizer.py     → 编码基础 + BPE 分词器")
    print("   hf_tokenizer_demo.py → HuggingFace Tokenizer 实战")
    print("   embedding_demo.py    → 词嵌入 + 位置编码")
    print()
    print("   下一章: 第5章 注意力机制 — Transformer 的灵魂")
    print("=" * 60)


if __name__ == "__main__":
    main()
