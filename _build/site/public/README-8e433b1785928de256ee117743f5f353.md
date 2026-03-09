# 第3章 数学基础速览

> **本章目标**：快速回顾线性代数、概率论与信息论、微积分与优化中与大模型最相关的核心知识点，并用 PyTorch 代码验证每个数学概念。本章是"按需阅读"的——如果你对这些数学基础已经很熟悉，可以跳过直接进入第4章。

---

## 为什么需要数学基础？

大模型的每一个核心环节，都离不开数学：

| 数学领域 | 在大模型中的应用 | 涉及章节 |
|---------|----------------|---------|
| **线性代数** | 向量嵌入、矩阵乘法、注意力计算、模型参数 | 第4-6章 |
| **概率与信息论** | Softmax、交叉熵损失、采样策略、困惑度 | 第4-8章 |
| **微积分与优化** | 反向传播、梯度下降、学习率调度、LoRA | 第8-12章 |

> 💡 **本章策略**：不追求数学推导的完整性，只讲大模型中**真正会用到**的知识点。每个概念都配有代码，帮你建立直觉。

---

## 3.1 线性代数：大模型的"骨架"

> 大模型中 90% 以上的计算都是矩阵运算。理解线性代数，就理解了大模型的计算本质。

### 3.1.1 标量、向量、矩阵、张量

在深度学习中，我们用 **张量（Tensor）** 作为统一的数据结构：

| 类型 | 维度 | 数学表示 | 大模型中的例子 |
|------|------|---------|--------------|
| 标量 | 0维 | $x = 3.14$ | 学习率、损失值 |
| 向量 | 1维 | $\vec{x} \in \mathbb{R}^n$ | 一个 Token 的嵌入向量 |
| 矩阵 | 2维 | $X \in \mathbb{R}^{m \times n}$ | 权重矩阵、注意力分数矩阵 |
| 张量 | 3维+ | $X \in \mathbb{R}^{b \times s \times d}$ | 一个 batch 的隐藏状态 |

**大模型中的典型张量形状**：

```
输入 Token IDs:     [batch_size, seq_len]               → [2, 512]
嵌入后:             [batch_size, seq_len, hidden_dim]    → [2, 512, 4096]
注意力权重:         [batch_size, num_heads, seq_len, seq_len] → [2, 32, 512, 512]
输出 logits:        [batch_size, seq_len, vocab_size]    → [2, 512, 152064]
```

```python
"""
张量的基本操作
运行方式: python math_basics.py
详见本目录下的 math_basics.py 中的 tensor_basics() 函数
"""
import torch

# 标量
lr = torch.tensor(3e-4)
print(f"标量（学习率）: {lr}, 维度: {lr.dim()}, 形状: {lr.shape}")

# 向量 —— 一个 Token 的嵌入（简化为 8 维）
token_embedding = torch.randn(8)
print(f"向量（Token嵌入）: 形状 {token_embedding.shape}")

# 矩阵 —— 线性层的权重
weight = torch.randn(8, 8)
print(f"矩阵（权重）: 形状 {weight.shape}")

# 3D 张量 —— 一个 batch 的 Token 嵌入
# batch_size=2, seq_len=4, hidden_dim=8
hidden_states = torch.randn(2, 4, 8)
print(f"3D张量（隐藏状态）: 形状 {hidden_states.shape}")
```

### 3.1.2 矩阵乘法：大模型最核心的运算

Transformer 中的几乎所有操作都可以归结为 **矩阵乘法**：

$$Y = XW + b$$

其中 $X$ 是输入，$W$ 是权重矩阵，$b$ 是偏置。

**矩阵乘法的维度规则**：

$$X \in \mathbb{R}^{m \times k}, \quad W \in \mathbb{R}^{k \times n} \quad \Rightarrow \quad Y = XW \in \mathbb{R}^{m \times n}$$

> 📌 **关键**：两个矩阵能相乘的条件是——第一个矩阵的**列数**等于第二个矩阵的**行数**。

**在大模型中，矩阵乘法无处不在**：

```
1. Token 嵌入查找:        token_ids → embedding_matrix → 嵌入向量
2. 注意力 QKV 投影:       hidden @ W_Q, hidden @ W_K, hidden @ W_V
3. 注意力分数计算:        Q @ K^T
4. 前馈网络（FFN）:       hidden @ W_up, hidden @ W_down
5. 输出层（LM Head）:     hidden @ W_vocab → logits
```

```python
"""
矩阵乘法在 Transformer 中的应用
"""
import torch

# 模拟：一个 Token 经过线性层（简化维度）
batch_size, seq_len, hidden_dim = 2, 4, 8
ffn_dim = 16  # 前馈网络的中间维度通常是 hidden_dim 的 4 倍

# 输入：[batch_size, seq_len, hidden_dim]
x = torch.randn(batch_size, seq_len, hidden_dim)

# 权重矩阵：[hidden_dim, ffn_dim]
W_up = torch.randn(hidden_dim, ffn_dim)
W_down = torch.randn(ffn_dim, hidden_dim)

# 前馈网络：先升维再降维
h = x @ W_up       # [2, 4, 8] @ [8, 16] → [2, 4, 16]
output = h @ W_down  # [2, 4, 16] @ [16, 8] → [2, 4, 8]

print(f"输入形状:    {x.shape}")
print(f"升维后形状:  {h.shape}")
print(f"输出形状:    {output.shape}")
print(f"输入输出形状相同: {x.shape == output.shape}")
```

### 3.1.3 向量点积与相似度

**点积**（Dot Product）是衡量两个向量相似度的基本运算：

$$\vec{a} \cdot \vec{b} = \sum_{i=1}^{n} a_i b_i = \|\vec{a}\| \|\vec{b}\| \cos\theta$$

**在大模型中**，点积用于计算 **注意力分数**——衡量两个 Token 之间的相关程度：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中 $QK^T$ 就是查询向量和键向量之间的点积。

```python
"""
向量点积与余弦相似度
"""
import torch
import torch.nn.functional as F

# 模拟三个 Token 的嵌入向量（4维简化版）
token_cat = torch.tensor([0.9, 0.1, 0.8, 0.2])    # "猫"
token_dog = torch.tensor([0.85, 0.15, 0.75, 0.25])  # "狗"
token_car = torch.tensor([0.1, 0.9, 0.2, 0.8])      # "汽车"

# 点积
dot_cat_dog = torch.dot(token_cat, token_dog)
dot_cat_car = torch.dot(token_cat, token_car)

# 余弦相似度（消除向量长度的影响）
cos_cat_dog = F.cosine_similarity(token_cat.unsqueeze(0), token_dog.unsqueeze(0))
cos_cat_car = F.cosine_similarity(token_cat.unsqueeze(0), token_car.unsqueeze(0))

print("=== 向量相似度 ===")
print(f"猫·狗 点积: {dot_cat_dog:.4f}, 余弦相似度: {cos_cat_dog.item():.4f}")
print(f"猫·车 点积: {dot_cat_car:.4f}, 余弦相似度: {cos_cat_car.item():.4f}")
print(f"→ '猫'和'狗'更相似（语义接近），'猫'和'汽车'差异大")
```

### 3.1.4 转置与维度变换

大模型代码中频繁出现的维度操作：

| 操作 | PyTorch 方法 | 用途 |
|------|-------------|------|
| 转置 | `.T` / `.transpose()` | $QK^T$ 注意力计算 |
| 重塑 | `.view()` / `.reshape()` | 多头注意力拆分/合并 |
| 维度交换 | `.permute()` | 调整维度顺序 |
| 增加维度 | `.unsqueeze()` | 广播操作 |
| 删除维度 | `.squeeze()` | 去掉多余的维度 |

```python
"""
多头注意力中的维度变换（第5章核心内容的数学预览）
"""
import torch

batch_size, seq_len, hidden_dim = 2, 4, 8
num_heads = 2
head_dim = hidden_dim // num_heads  # 8 / 2 = 4

# 隐藏状态: [batch_size, seq_len, hidden_dim]
x = torch.randn(batch_size, seq_len, hidden_dim)
print(f"原始形状: {x.shape}")

# 拆分成多头: [batch_size, seq_len, num_heads, head_dim]
x_multi = x.view(batch_size, seq_len, num_heads, head_dim)
print(f"拆分多头: {x_multi.shape}")

# 交换维度: [batch_size, num_heads, seq_len, head_dim]
# 这样每个头可以独立计算注意力
x_multi = x_multi.permute(0, 2, 1, 3)
print(f"维度交换: {x_multi.shape}")

# 计算 Q @ K^T: 需要对最后一个维度转置
# K^T: [batch_size, num_heads, head_dim, seq_len]
K_T = x_multi.transpose(-2, -1)
print(f"K 转置后: {K_T.shape}")

# 注意力分数: [batch_size, num_heads, seq_len, seq_len]
attn = x_multi @ K_T
print(f"注意力矩阵: {attn.shape}")
```

### 3.1.5 特征值分解与低秩近似（LoRA 的数学基础）

**低秩分解** 是 LoRA 微调的核心数学思想：用两个小矩阵的乘积来近似一个大矩阵。

一个 $m \times n$ 的矩阵 $W$ 可以近似为：

$$W \approx BA, \quad B \in \mathbb{R}^{m \times r}, \quad A \in \mathbb{R}^{r \times n}$$

其中 $r \ll \min(m, n)$。这将参数量从 $mn$ 降低到 $r(m+n)$。

```python
"""
低秩近似：LoRA 的数学直觉
"""
import torch

# 模拟一个大的权重矩阵（如 LLaMA-7B 的 QKV 投影）
m, n = 4096, 4096  # 原始维度
r = 16              # LoRA 的秩（通常 8/16/32/64）

# 原始权重参数量
original_params = m * n
# LoRA 参数量
lora_params = r * (m + n)
compression_ratio = original_params / lora_params

print("=== LoRA 低秩分解的参数效率 ===")
print(f"原始权重矩阵: {m} × {n} = {original_params:,} 参数")
print(f"LoRA (r={r}): B({m}×{r}) + A({r}×{n}) = {lora_params:,} 参数")
print(f"压缩比: {compression_ratio:.1f}x")
print()

# 用小维度演示低秩近似的效果
torch.manual_seed(42)
m_small, n_small, r_small = 8, 8, 2

# 创建一个"接近低秩"的矩阵（模拟微调时的增量）
W_true = torch.randn(m_small, r_small) @ torch.randn(r_small, n_small) + 0.1 * torch.randn(m_small, n_small)

# 使用 SVD 分解
U, S, Vh = torch.linalg.svd(W_true, full_matrices=False)

# 不同秩的近似误差
for rank in [1, 2, 4, 8]:
    W_approx = U[:, :rank] @ torch.diag(S[:rank]) @ Vh[:rank, :]
    error = torch.norm(W_true - W_approx) / torch.norm(W_true)
    print(f"  秩={rank} 近似误差: {error:.4f}")

print()
print("💡 当增量矩阵本身接近低秩时（微调通常如此），很小的 r 就能达到很好的近似")
```

---

## 3.2 概率与信息论：大模型的"灵魂"

> 大模型本质上是一个概率模型——输出的是"下一个 Token"的概率分布。理解概率论，就理解了大模型的行为逻辑。

### 3.2.1 概率分布与条件概率

**概率分布**：对于一个离散随机变量（比如下一个 Token），概率分布告诉我们每个可能取值的概率：

$$P(x_i) \geq 0, \quad \sum_{i=1}^{N} P(x_i) = 1$$

**条件概率**：大模型的核心——给定上文，预测下一个 Token 的概率：

$$P(x_t | x_1, x_2, ..., x_{t-1})$$

**联合概率的链式法则**：一段文本的概率可以分解为逐步条件概率的乘积：

$$P(x_1, x_2, ..., x_n) = \prod_{t=1}^{n} P(x_t | x_1, ..., x_{t-1})$$

这正是自回归生成（auto-regressive generation）的数学基础。

```python
"""
自回归生成的概率计算
"""
import torch

# 模拟一个小词表的条件概率
# 假设我们的模型已经学会了一些简单的模式
# 词表: ["我", "喜欢", "吃", "苹果", "学习", "编程"]
vocab = ["我", "喜欢", "吃", "苹果", "学习", "编程"]

# 模拟模型输出的条件概率（简化版）
# P(token | "我")
p_given_我 = torch.tensor([0.0, 0.40, 0.05, 0.01, 0.35, 0.19])

# P(token | "我 喜欢")
p_given_我喜欢 = torch.tensor([0.0, 0.0, 0.35, 0.05, 0.30, 0.30])

# P(token | "我 喜欢 吃")
p_given_我喜欢吃 = torch.tensor([0.0, 0.0, 0.0, 0.70, 0.0, 0.30])

print("=== 自回归生成过程 ===")
print(f"P(token | '我'):")
for v, p in zip(vocab, p_given_我):
    bar = "█" * int(p * 30)
    print(f"  {v}: {p:.2f} {bar}")

# 计算 "我 喜欢 吃 苹果" 的联合概率
p_sequence = p_given_我[1] * p_given_我喜欢[2] * p_given_我喜欢吃[3]
print(f"\nP('我 喜欢 吃 苹果') = {p_given_我[1]:.2f} × {p_given_我喜欢[2]:.2f} × {p_given_我喜欢吃[3]:.2f} = {p_sequence:.4f}")
```

### 3.2.2 Softmax：从 logits 到概率

模型的最后一层输出的是 **logits**（原始分数），不是概率。需要通过 **Softmax** 函数将其转换为概率分布：

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{N} e^{z_j}}$$

**Softmax 的两个关键特性**：
1. 输出值在 $(0, 1)$ 之间，且所有值之和为 1 → 合法的概率分布
2. 保持顺序不变，但会放大差异 → 大的 logit 会得到更高的概率

```python
"""
Softmax 的实现与性质
"""
import torch
import torch.nn.functional as F

# 模型输出的原始 logits（假设词表大小为 6）
logits = torch.tensor([2.0, 1.0, 0.5, 3.0, -1.0, 0.0])
vocab = ["我", "喜欢", "吃", "苹果", "学习", "编程"]

# 手动实现 Softmax
def softmax_manual(z):
    """
    手动实现 Softmax，注意数值稳定性
    技巧：减去最大值防止 exp 溢出
    """
    z_shifted = z - z.max()  # 数值稳定性技巧
    exp_z = torch.exp(z_shifted)
    return exp_z / exp_z.sum()

# 对比手动实现和 PyTorch 实现
probs_manual = softmax_manual(logits)
probs_pytorch = F.softmax(logits, dim=-1)

print("=== Softmax: logits → 概率 ===")
print(f"{'Token':<6} {'logit':>8} {'概率(手动)':>10} {'概率(PyTorch)':>12}")
print("-" * 40)
for v, l, pm, pp in zip(vocab, logits, probs_manual, probs_pytorch):
    print(f"{v:<6} {l:>8.2f} {pm:>10.4f} {pp:>12.4f}")
print(f"{'概率之和':>14} {probs_manual.sum():>10.4f} {probs_pytorch.sum():>12.4f}")

# 温度参数的影响
print("\n=== 温度（Temperature）对 Softmax 的影响 ===")
for temp in [0.1, 0.5, 1.0, 2.0, 5.0]:
    probs = F.softmax(logits / temp, dim=-1)
    entropy = -(probs * torch.log(probs + 1e-9)).sum()
    top_prob = probs.max().item()
    print(f"T={temp:<4} → 最大概率: {top_prob:.4f}, 熵: {entropy:.4f}  {'← 更确定' if temp < 1 else '← 更随机' if temp > 1 else '← 标准'}")
```

> 💡 **温度参数**：在生成文本时，温度 $T$ 控制输出的"随机性"：
> - $T < 1$：概率分布更尖锐（更确定，倾向于高概率 Token）
> - $T = 1$：标准 Softmax
> - $T > 1$：概率分布更平坦（更随机，探索更多可能性）

### 3.2.3 交叉熵损失：训练大模型的"指南针"

**信息熵（Entropy）**：衡量一个概率分布的"不确定性"：

$$H(P) = -\sum_{i} P(x_i) \log P(x_i)$$

**交叉熵（Cross-Entropy）**：衡量预测分布 $Q$ 与真实分布 $P$ 之间的差距：

$$H(P, Q) = -\sum_{i} P(x_i) \log Q(x_i)$$

在语言模型训练中：
- $P$ 是真实分布（one-hot 编码的真实 Token）
- $Q$ 是模型预测的概率分布

$$\text{Loss} = -\log Q(x_{\text{true}})$$

> 📌 这就是为什么大模型训练时的损失函数叫 **"负对数似然（Negative Log-Likelihood）"**——本质上就是交叉熵。

```python
"""
交叉熵损失的直觉理解
"""
import torch
import torch.nn.functional as F

vocab = ["我", "喜欢", "吃", "苹果", "学习", "编程"]

# 场景1：模型预测得很准（"苹果" 概率高）
logits_good = torch.tensor([0.1, 0.2, 0.5, 5.0, -1.0, 0.1])

# 场景2：模型预测得很差（"苹果" 概率低）
logits_bad = torch.tensor([3.0, 2.0, 1.0, -2.0, 0.5, 1.5])

# 真实标签：正确答案是 "苹果"（索引 3）
target = torch.tensor(3)

# 计算交叉熵损失
loss_good = F.cross_entropy(logits_good.unsqueeze(0), target.unsqueeze(0))
loss_bad = F.cross_entropy(logits_bad.unsqueeze(0), target.unsqueeze(0))

# 手动验证
probs_good = F.softmax(logits_good, dim=-1)
probs_bad = F.softmax(logits_bad, dim=-1)
manual_loss_good = -torch.log(probs_good[3])
manual_loss_bad = -torch.log(probs_bad[3])

print("=== 交叉熵损失：预测好 vs 预测差 ===")
print(f"\n场景1（预测准确）:")
print(f"  P('苹果') = {probs_good[3]:.4f}")
print(f"  Loss = -log({probs_good[3]:.4f}) = {loss_good:.4f}")

print(f"\n场景2（预测错误）:")
print(f"  P('苹果') = {probs_bad[3]:.4f}")
print(f"  Loss = -log({probs_bad[3]:.4f}) = {loss_bad:.4f}")

print(f"\n→ 预测越准确，Loss 越低（{loss_good:.4f} < {loss_bad:.4f}）")
print(f"→ 训练目标就是最小化 Loss，即让模型越来越准确地预测正确的 Token")
```

### 3.2.4 困惑度（Perplexity）：评估语言模型的标准指标

困惑度是交叉熵的指数形式，是评估语言模型的最常用指标：

$$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N}\log P(x_i | x_{<i})\right)$$

**直觉理解**：困惑度可以理解为"模型在每个位置平均需要在多少个候选 Token 中做选择"。

- PPL = 1：模型完全确定下一个 Token（完美预测）
- PPL = 100：模型平均要在 100 个等概率的 Token 中猜
- PPL 越低，模型越好

```python
"""
困惑度的计算
"""
import torch
import math

def calculate_perplexity(log_probs: list[float]) -> float:
    """
    计算困惑度
    log_probs: 每个 Token 的对数概率 log P(x_i | x_{<i})
    """
    avg_log_prob = sum(log_probs) / len(log_probs)
    return math.exp(-avg_log_prob)

# 场景对比
# 好模型：对每个 Token 都给出较高的概率
good_model_probs = [0.8, 0.7, 0.9, 0.6, 0.85]  # 每个 Token 的预测概率
good_log_probs = [math.log(p) for p in good_model_probs]

# 差模型：对每个 Token 给出较低的概率
bad_model_probs = [0.1, 0.05, 0.2, 0.08, 0.15]
bad_log_probs = [math.log(p) for p in bad_model_probs]

ppl_good = calculate_perplexity(good_log_probs)
ppl_bad = calculate_perplexity(bad_log_probs)

print("=== 困惑度对比 ===")
print(f"好模型: 各 Token 概率 {good_model_probs} → PPL = {ppl_good:.2f}")
print(f"差模型: 各 Token 概率 {bad_model_probs} → PPL = {ppl_bad:.2f}")
print(f"\n💡 GPT-3 在测试集上的 PPL ≈ 20-30，意味着模型平均在 20-30 个 Token 中选择")
print(f"💡 PPL 是评估语言模型最重要的指标之一，后续第 8 章预训练时会反复用到")
```

### 3.2.5 KL 散度：衡量两个分布的差异

**KL 散度（Kullback-Leibler Divergence）** 衡量一个概率分布 $Q$ 相对于另一个分布 $P$ 的差异：

$$D_{KL}(P \| Q) = \sum_{i} P(x_i) \log \frac{P(x_i)}{Q(x_i)}$$

**在大模型中的应用**：
- **知识蒸馏**：让学生模型的输出分布接近教师模型
- **RLHF/DPO**：约束微调后的模型不要偏离原始模型太远
- **VAE 训练**：让潜在分布接近标准正态分布

```python
"""
KL 散度的直觉理解
"""
import torch
import torch.nn.functional as F

# 场景：RLHF 中约束微调模型不要偏离太远
# 原始模型的输出分布
p_original = torch.tensor([0.3, 0.25, 0.2, 0.15, 0.1])

# 微调后的分布1：轻微偏移
q_mild = torch.tensor([0.35, 0.25, 0.18, 0.12, 0.10])

# 微调后的分布2：严重偏移
q_severe = torch.tensor([0.80, 0.05, 0.05, 0.05, 0.05])

kl_mild = F.kl_div(q_mild.log(), p_original, reduction='sum')
kl_severe = F.kl_div(q_severe.log(), p_original, reduction='sum')

print("=== KL 散度：衡量分布偏移 ===")
print(f"原始分布:     {p_original.tolist()}")
print(f"轻微偏移:     {q_mild.tolist()} → KL = {kl_mild:.4f}")
print(f"严重偏移:     {q_severe.tolist()} → KL = {kl_severe:.4f}")
print(f"\n💡 RLHF 中会在奖励函数中加入 KL 惩罚项，防止模型输出偏离原始分布太远")
```

---

## 3.3 微积分与优化：大模型的"学习引擎"

> 模型如何从数据中"学习"？答案是：计算损失函数关于参数的梯度，然后沿梯度方向更新参数。这就是优化的过程。

### 3.3.1 导数与梯度

**导数**：函数在某一点的变化率。

$$f'(x) = \lim_{\Delta x \to 0} \frac{f(x + \Delta x) - f(x)}{\Delta x}$$

**梯度**：对于多元函数，梯度是一个向量，指向函数增长最快的方向：

$$\nabla_\theta L = \left[\frac{\partial L}{\partial \theta_1}, \frac{\partial L}{\partial \theta_2}, ..., \frac{\partial L}{\partial \theta_n}\right]$$

**在大模型中**：$L$ 是损失函数，$\theta$ 是模型的所有参数（可能有数十亿个）。

```python
"""
梯度的直觉理解 + PyTorch 自动微分
"""
import torch

# PyTorch 的自动微分 —— 计算梯度就是这么简单！
x = torch.tensor(2.0, requires_grad=True)

# 定义一个函数 f(x) = x^2 + 3x + 1
y = x**2 + 3*x + 1

# 自动计算梯度 dy/dx
y.backward()

print("=== PyTorch 自动微分 ===")
print(f"f(x) = x² + 3x + 1")
print(f"f(2) = {y.item():.1f}")
print(f"f'(x) = 2x + 3")
print(f"f'(2) = {x.grad.item():.1f}  （PyTorch 自动计算）")
print(f"手动验证: 2×2 + 3 = {2*2+3}")
print()

# 多元函数的梯度
w1 = torch.tensor(1.0, requires_grad=True)
w2 = torch.tensor(-2.0, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)

# 模拟一个简单的线性层 + 损失
x_input = torch.tensor(3.0)
y_true = torch.tensor(5.0)

# 前向传播
y_pred = w1 * x_input + w2 * x_input + b
loss = (y_pred - y_true) ** 2

# 反向传播
loss.backward()

print("=== 多参数梯度 ===")
print(f"预测值: {y_pred.item():.2f}, 真实值: {y_true.item():.2f}, 损失: {loss.item():.2f}")
print(f"∂Loss/∂w1 = {w1.grad.item():.4f}")
print(f"∂Loss/∂w2 = {w2.grad.item():.4f}")
print(f"∂Loss/∂b  = {b.grad.item():.4f}")
print(f"→ 梯度告诉我们：每个参数应该往哪个方向调整，以减小损失")
```

### 3.3.2 链式法则与反向传播

**链式法则**是反向传播算法的数学基础：

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}$$

大模型的前向传播是一系列嵌套函数的复合：

$$L = \text{CrossEntropy}(\text{softmax}(\text{Linear}(\text{Attention}(\text{Norm}(x)))))$$

反向传播通过链式法则，从损失函数出发，逐层计算每个参数的梯度：

```
前向传播: x → Norm → Attention → Linear → softmax → CrossEntropy → Loss
反向传播: Loss → ∂L/∂softmax → ∂L/∂Linear → ∂L/∂Attention → ∂L/∂Norm → ∂L/∂x
```

```python
"""
反向传播的可视化
"""
import torch

# 构建一个简单的 2 层网络
torch.manual_seed(42)

x = torch.tensor([[1.0, 2.0]], requires_grad=False)  # 输入
y_true = torch.tensor([[1.0]])                         # 真实值

# 两层线性变换（简化版的 Transformer）
W1 = torch.randn(2, 3, requires_grad=True)
W2 = torch.randn(3, 1, requires_grad=True)

# 前向传播
h = torch.relu(x @ W1)       # 第一层 + ReLU 激活
y_pred = h @ W2               # 第二层
loss = ((y_pred - y_true) ** 2).mean()  # MSE 损失

print("=== 反向传播过程 ===")
print(f"前向传播:")
print(f"  输入 x: {x.shape} → h = ReLU(x @ W1): {h.shape} → y = h @ W2: {y_pred.shape}")
print(f"  预测值: {y_pred.item():.4f}, 损失: {loss.item():.4f}")

# 反向传播
loss.backward()

print(f"\n反向传播（链式法则自动计算）:")
print(f"  W2 的梯度形状: {W2.grad.shape}, 值:\n{W2.grad}")
print(f"  W1 的梯度形状: {W1.grad.shape}, 值:\n{W1.grad}")
print(f"\n💡 PyTorch 的 autograd 引擎会自动完成反向传播，不需要手写链式法则！")
```

### 3.3.3 梯度下降与优化器

**梯度下降的核心思想**：沿着梯度的反方向更新参数，使损失不断减小。

$$\theta_{t+1} = \theta_t - \eta \cdot \nabla_\theta L$$

其中 $\eta$ 是学习率。

**SGD → Momentum → Adam 的演进**：

| 优化器 | 更新规则 | 特点 |
|--------|---------|------|
| SGD | $\theta -= \eta \nabla L$ | 最基础，可能震荡 |
| SGD + Momentum | 引入速度项 $v$ | 减少震荡，加速收敛 |
| Adam | 自适应学习率 + 动量 | 大模型标准配置 |
| AdamW | Adam + 权重衰减 | 目前大模型训练的首选 |

**Adam 的核心公式**：

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \quad \text{(一阶矩估计，动量)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \quad \text{(二阶矩估计，自适应学习率)}$$
$$\theta_{t+1} = \theta_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

```python
"""
梯度下降的可视化：寻找最优参数
"""
import torch

# 一个简单的优化问题：找到使 f(x) = (x-3)^2 + 1 最小的 x
# 最优解: x = 3, f(3) = 1

print("=== 梯度下降寻找最优解 ===")
print("目标: 最小化 f(x) = (x-3)² + 1, 最优解 x=3\n")

# 对比不同优化器
for opt_name, opt_class, kwargs in [
    ("SGD", torch.optim.SGD, {"lr": 0.1}),
    ("SGD+Momentum", torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}),
    ("Adam", torch.optim.Adam, {"lr": 0.1}),
]:
    x = torch.tensor([0.0], requires_grad=True)
    optimizer = opt_class([x], **kwargs)
    
    trajectory = [x.item()]
    for step in range(20):
        optimizer.zero_grad()
        loss = (x - 3) ** 2 + 1
        loss.backward()
        optimizer.step()
        trajectory.append(x.item())
    
    print(f"{opt_name:<16} → x={x.item():.4f}, f(x)={(x.item()-3)**2+1:.4f}, "
          f"前5步: {[f'{t:.2f}' for t in trajectory[:6]]}")

print()
print("💡 Adam 通常收敛最快，是训练大模型的标准选择")
print("💡 大模型训练中常用 AdamW（带权重衰减的 Adam），可以有效防止过拟合")
```

### 3.3.4 学习率调度：训练的"节奏"

大模型训练不使用固定学习率，而是按照一定的策略动态调整：

**主流策略：Warmup + Cosine Decay**

```
学习率
  ↑
  |     /\
  |    /  \
  |   /    \_____
  |  /            \____
  | /                   \___
  |/                         \_____
  +────────────────────────────────→ 训练步数
  |← warmup →|← cosine decay →|
```

1. **Warmup 阶段**：学习率从 0 线性增长到目标值，避免初始阶段梯度过大导致训练不稳定
2. **Cosine Decay 阶段**：学习率按余弦函数逐渐衰减，让模型在后期精细调整

$$\eta_t = \begin{cases} \eta_{\max} \cdot \frac{t}{T_{\text{warmup}}} & \text{if } t < T_{\text{warmup}} \\ \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\frac{t - T_{\text{warmup}}}{T_{\text{total}} - T_{\text{warmup}}} \pi)) & \text{otherwise} \end{cases}$$

```python
"""
学习率调度可视化
"""
import math

def cosine_lr_schedule(step, total_steps, warmup_steps, max_lr, min_lr=0):
    """Warmup + Cosine Decay 学习率调度"""
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    else:
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))

# 模拟 10000 步训练
total_steps = 10000
warmup_steps = 500
max_lr = 3e-4
min_lr = 1e-5

# 采样一些关键点
key_steps = [0, 100, 250, 500, 1000, 2500, 5000, 7500, 9000, 10000]
print("=== Warmup + Cosine Decay 学习率调度 ===")
print(f"配置: total_steps={total_steps}, warmup={warmup_steps}, max_lr={max_lr}, min_lr={min_lr}")
print()

for step in key_steps:
    lr = cosine_lr_schedule(step, total_steps, warmup_steps, max_lr, min_lr)
    bar = "█" * int(lr / max_lr * 40)
    phase = "warmup" if step < warmup_steps else "decay"
    print(f"  Step {step:>5} [{phase:>6}]: lr = {lr:.6f} {bar}")

print()
print("💡 这是 LLaMA、Qwen 等模型预训练时使用的标准学习率策略")
print("💡 第 8 章预训练实战中会直接使用这个调度器")
```

### 3.3.5 梯度消失与梯度爆炸

深层网络中，梯度通过链式法则逐层传播。如果每层的梯度 > 1，梯度会指数增长（**爆炸**）；如果 < 1，梯度会指数衰减（**消失**）。

**Transformer 如何解决这个问题**：

| 技术 | 解决的问题 | 原理 |
|------|-----------|------|
| **残差连接** | 梯度消失 | $y = f(x) + x$，梯度至少为 1 |
| **层归一化** | 训练不稳定 | 稳定每层的输入分布 |
| **梯度裁剪** | 梯度爆炸 | 限制梯度的最大范数 |
| **Pre-Norm** | 训练稳定性 | 归一化放在注意力/FFN 之前 |

```python
"""
残差连接如何帮助梯度传播
"""
import torch
import torch.nn as nn

# 模拟深层网络的梯度传播
torch.manual_seed(42)

depth = 50  # 50 层
hidden_dim = 64

# 无残差连接
x = torch.randn(1, hidden_dim, requires_grad=True)
h = x
for i in range(depth):
    W = torch.randn(hidden_dim, hidden_dim) * 0.01
    h = torch.tanh(h @ W)

loss_no_res = h.sum()
loss_no_res.backward()
grad_no_res = x.grad.norm().item()

# 有残差连接
x2 = torch.randn(1, hidden_dim, requires_grad=True)
h2 = x2
for i in range(depth):
    W = torch.randn(hidden_dim, hidden_dim) * 0.01
    h2 = h2 + torch.tanh(h2 @ W)  # 残差连接: y = f(x) + x

loss_res = h2.sum()
loss_res.backward()
grad_res = x2.grad.norm().item()

print("=== 残差连接 vs 无残差连接（50 层深度网络）===")
print(f"无残差连接 → 梯度范数: {grad_no_res:.2e}  {'← 梯度消失！' if grad_no_res < 1e-5 else ''}")
print(f"有残差连接 → 梯度范数: {grad_res:.2e}")
print(f"差异: {grad_res / (grad_no_res + 1e-30):.1f} 倍")
print(f"\n💡 残差连接是 Transformer 能堆叠上百层的关键！")
print(f"💡 LLaMA-7B 有 32 层，LLaMA-70B 有 80 层，都依赖残差连接保证梯度流动")
```

### 3.3.6 归一化（Normalization）

归一化让神经网络的训练更加稳定。大模型中常用两种归一化：

**LayerNorm（层归一化）**：
$$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta$$

**RMSNorm（均方根归一化）**——LLaMA/Qwen 的选择：
$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma$$

RMSNorm 去掉了均值偏移（$-\mu$ 和 $+\beta$），计算更简单，效果几乎一样。

```python
"""
LayerNorm vs RMSNorm
"""
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    """手写 RMSNorm（LLaMA 使用的归一化方式）"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight

# 对比两种归一化
hidden_dim = 8
x = torch.tensor([[10.0, -5.0, 3.0, 0.0, 7.0, -2.0, 1.0, 8.0]])

layer_norm = nn.LayerNorm(hidden_dim)
rms_norm = RMSNorm(hidden_dim)

out_ln = layer_norm(x)
out_rms = rms_norm(x)

print("=== LayerNorm vs RMSNorm ===")
print(f"输入:      {x[0].tolist()}")
print(f"  均值={x.mean():.2f}, 标准差={x.std():.2f}")
print(f"LayerNorm: {[f'{v:.3f}' for v in out_ln[0].tolist()]}")
print(f"RMSNorm:   {[f'{v:.3f}' for v in out_rms[0].tolist()]}")
print(f"\n💡 RMSNorm 比 LayerNorm 少了减均值和加偏置的步骤，计算量更少")
print(f"💡 LLaMA、Qwen 等现代模型都使用 RMSNorm + Pre-Norm 架构")
```

---

## 3.4 数学概念的大模型"全景连接"

最后，让我们把这一章的所有数学概念与大模型的具体环节对应起来：

```
大模型的完整生命周期中的数学

输入文本 "今天天气真"
    │
    ▼
┌─────────────┐
│  Tokenizer   │  ← 概率：BPE 分词基于频率统计
│  "今天/天气/真" │
└──────┬──────┘
       │ Token IDs: [256, 1024, 89]
       ▼
┌─────────────┐
│  Embedding   │  ← 线性代数：矩阵查表 → 向量
│  lookup      │
└──────┬──────┘
       │ [batch, seq_len, hidden_dim]
       ▼
┌─────────────────────────────────────────┐
│  Transformer Block × N                   │
│                                          │
│  ┌─────────────┐                        │
│  │  RMSNorm     │ ← 归一化               │
│  └──────┬──────┘                        │
│         ▼                               │
│  ┌─────────────┐                        │
│  │  Attention   │ ← 线性代数：Q@K^T + softmax + V │
│  │  Q = xW_Q    │   概率：softmax 输出注意力概率  │
│  │  K = xW_K    │                       │
│  │  V = xW_V    │                       │
│  └──────┬──────┘                        │
│         │ + 残差连接  ← 微积分：保证梯度流动  │
│         ▼                               │
│  ┌─────────────┐                        │
│  │  RMSNorm     │                       │
│  └──────┬──────┘                        │
│         ▼                               │
│  ┌─────────────┐                        │
│  │  FFN         │ ← 线性代数：两次矩阵乘法  │
│  │  SwiGLU      │   微积分：激活函数的梯度   │
│  └──────┬──────┘                        │
│         │ + 残差连接                      │
│         ▼                               │
└─────────────────────────────────────────┘
       │
       ▼
┌─────────────┐
│  LM Head     │  ← 线性代数：hidden @ W_vocab
│  → logits    │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Softmax     │  ← 概率：logits → 概率分布
│  → 概率分布   │
└──────┬──────┘
       │
       ▼
  P("好")=0.45, P("不")=0.20, ...

训练时：
  ← 交叉熵损失（概率论）
  ← 反向传播（微积分链式法则）
  ← AdamW 优化器（优化理论）
  ← 学习率调度（warmup + cosine decay）
```

---

## 📝 第3章练习题

1. **动手实践**：运行 `math_basics.py`，理解张量操作和矩阵乘法的维度规则
2. **动手实践**：运行 `probability_basics.py`，用不同的温度参数进行 Softmax 采样，观察输出的变化
3. **动手实践**：运行 `optimization_basics.py`，对比 SGD、Momentum、Adam 三种优化器的收敛速度
4. **思考题**：为什么大模型用 RMSNorm 而不是 LayerNorm？（提示：考虑计算效率和效果的平衡）
5. **思考题**：如果没有残差连接，一个 32 层的 Transformer 会遇到什么问题？
6. **拓展阅读**：
   - [3Blue1Brown 线性代数系列](https://www.3blue1brown.com/topics/linear-algebra) — 最好的线性代数可视化教程
   - [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528) — 深度学习中的矩阵微积分
   - [An Introduction to Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/) — 信息论直觉

### 下一章预告

> 📖 **第4章：词嵌入与 Tokenizer**
>
> 我们将深入理解大模型如何将文本转换为数字：从字符编码到 BPE 算法，从稀疏的 One-Hot 到稠密的词嵌入向量。这是理解大模型的第一步——如果模型不能"读懂"文本，一切都无从谈起。
