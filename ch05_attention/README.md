# 第5章 注意力机制：Transformer 的灵魂

> **本章目标**：从零实现完整的注意力机制——从最基础的缩放点积注意力开始，到多头注意力（MHA），再到分组查询注意力（GQA）和因果掩码（Causal Mask），最后加上 KV Cache 推理加速。完成本章后，你将能独立实现一个生产级的注意力模块。

---

## 为什么注意力机制是 Transformer 的灵魂？

在 Transformer 之前，序列模型（RNN/LSTM）逐个处理 Token，长距离依赖效果很差。注意力机制彻底改变了这一点：

| 特性 | RNN/LSTM | Transformer (注意力) |
|------|----------|---------------------|
| 处理方式 | 逐个 Token，顺序处理 | 所有 Token 同时交互 |
| 长距离依赖 | 困难（信息逐步衰减） | 容易（任意 Token 直接交互） |
| 并行化 | 不能并行 | 完全并行 |
| 计算复杂度 | $O(n)$ 时间，$O(1)$ 空间 | $O(n^2)$ 时间和空间 |

> 💡 **一句话理解注意力**：对于每个 Token，注意力机制帮它"看"到序列中所有其他 Token，并根据相关程度决定关注哪些 Token。

---

## 5.1 缩放点积注意力：一切的起点

> 注意力机制的核心公式只有一行，但蕴含着深刻的思想。

### 5.1.1 Query、Key、Value 的直觉

想象你在图书馆查资料：

- **Query（查询）**：你脑中的问题——"我想找关于机器学习的书"
- **Key（键）**：每本书的标签——"机器学习教材"、"烹饪指南"、"历史小说"
- **Value（值）**：每本书的实际内容

注意力的过程就是：

1. 用你的 **Query** 去匹配每本书的 **Key**
2. 匹配度高的书，给予更多的**注意力权重**
3. 最终结果是所有书的 **Value** 的加权平均

### 5.1.2 数学公式

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

分步理解：

| 步骤 | 操作 | 形状变化 | 含义 |
|------|------|---------|------|
| 1 | $QK^T$ | `[seq_len, d_k] × [d_k, seq_len]` → `[seq_len, seq_len]` | 计算所有 Token 对之间的相似度 |
| 2 | $\div \sqrt{d_k}$ | `[seq_len, seq_len]` | 缩放，防止点积过大导致 softmax 饱和 |
| 3 | softmax | `[seq_len, seq_len]` | 归一化为概率分布 |
| 4 | $\times V$ | `[seq_len, seq_len] × [seq_len, d_v]` → `[seq_len, d_v]` | 加权平均 Value |

> 📌 **为什么要除以 $\sqrt{d_k}$？** 当维度 $d_k$ 很大时，点积的值也会很大，导致 softmax 输出接近 one-hot（梯度接近 0）。除以 $\sqrt{d_k}$ 保持点积的方差为 1，让 softmax 工作在合理的范围内。

```python
"""
缩放点积注意力 —— 从零实现
运行方式: python attention_core.py
详见本目录下的 attention_core.py
"""
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力

    Args:
        Q: [batch, seq_len, d_k] 查询向量
        K: [batch, seq_len, d_k] 键向量
        V: [batch, seq_len, d_v] 值向量
        mask: [batch, seq_len, seq_len] 注意力掩码
    
    Returns:
        output: [batch, seq_len, d_v] 注意力输出
        weights: [batch, seq_len, seq_len] 注意力权重
    """
    d_k = Q.size(-1)
    
    # Step 1: Q @ K^T → 注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1))  # [batch, seq_len, seq_len]
    
    # Step 2: 缩放
    scores = scores / math.sqrt(d_k)
    
    # Step 3: 应用掩码（可选）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # Step 4: Softmax → 注意力权重
    weights = F.softmax(scores, dim=-1)
    
    # Step 5: 加权求和 Value
    output = torch.matmul(weights, V)  # [batch, seq_len, d_v]
    
    return output, weights
```

### 5.1.3 注意力权重的可视化

```python
"""
可视化注意力权重，理解 Token 之间如何"看"彼此
"""
# 模拟 "我 喜欢 吃 苹果" 四个 Token
# 经过注意力后，每个 Token 的注意力权重揭示了它关注的对象
# 例如 "吃" 可能会高度关注 "苹果"（动宾关系）
# "喜欢" 可能关注 "我"（主谓关系）和 "吃"（动词搭配）
```

---

## 5.2 因果掩码：让模型"不能偷看未来"

> 对于语言生成模型（GPT、LLaMA、Qwen），模型在预测第 $t$ 个 Token 时，只能看到前 $t-1$ 个 Token，不能偷看未来。这就是**因果掩码（Causal Mask）**。

### 5.2.1 为什么需要因果掩码？

在训练时，我们把整个序列一次性输入模型。但每个位置的 Token 只应该"看到"它之前的 Token：

```
"我 喜欢 吃 苹果"

位置0 "我":    只能看到 [我]
位置1 "喜欢":  只能看到 [我, 喜欢]
位置2 "吃":    只能看到 [我, 喜欢, 吃]
位置3 "苹果":  只能看到 [我, 喜欢, 吃, 苹果]
```

因果掩码是一个下三角矩阵：

$$\text{mask} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 1 \end{pmatrix}$$

掩码为 0 的位置，注意力分数被设置为 $-\infty$，经过 softmax 后变为 0（即完全不关注）。

```python
"""
因果掩码的实现
"""
import torch

def create_causal_mask(seq_len):
    """创建因果掩码（下三角矩阵）"""
    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask

# 可视化
seq_len = 4
mask = create_causal_mask(seq_len)
tokens = ["我", "喜欢", "吃", "苹果"]

print("因果掩码:")
print(f"     {'  '.join(tokens)}")
for i, token in enumerate(tokens):
    row = [f" {int(mask[i][j])}" for j in range(seq_len)]
    print(f"{token}  {'  '.join(row)}")
print(f"\n1 = 可以看到, 0 = 被遮挡")
```

### 5.2.2 因果注意力的完整实现

```python
"""
因果注意力 = 缩放点积注意力 + 因果掩码
"""
def causal_attention(Q, K, V):
    """带因果掩码的注意力"""
    seq_len = Q.size(1)
    
    # 创建因果掩码
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=Q.device))
    
    # 使用掩码计算注意力
    output, weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
    return output, weights
```

---

## 5.3 多头注意力（MHA）：让模型从多个角度"看"

> 单个注意力头只能捕捉一种关系模式。**多头注意力（Multi-Head Attention）** 让模型同时从多个不同的"视角"关注输入。

### 5.3.1 核心思想

将原始的 $d_{\text{model}}$ 维向量拆分成 $h$ 个头，每个头有 $d_k = d_{\text{model}} / h$ 维：

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W^O$$

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**维度变化流程**：

```
输入: [batch, seq_len, d_model]
  │
  ├─ Q = x @ W_Q → [batch, seq_len, d_model]
  ├─ K = x @ W_K → [batch, seq_len, d_model]  
  └─ V = x @ W_V → [batch, seq_len, d_model]
  │
  │ reshape + transpose
  ▼
  Q: [batch, num_heads, seq_len, head_dim]
  K: [batch, num_heads, seq_len, head_dim]
  V: [batch, num_heads, seq_len, head_dim]
  │
  │ 每个头独立计算注意力
  ▼
  output: [batch, num_heads, seq_len, head_dim]
  │
  │ transpose + reshape (concat)
  ▼
  output: [batch, seq_len, d_model]
  │
  │ @ W_O (输出投影)
  ▼
  output: [batch, seq_len, d_model]
```

### 5.3.2 完整实现

```python
"""
多头注意力（Multi-Head Attention）完整实现
详见本目录下的 attention_core.py
"""
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    """
    标准多头注意力（MHA）
    
    每个头独立地计算 Q、K、V 投影和注意力
    最终将所有头的输出拼接后通过输出投影
    """
    
    def __init__(self, d_model, num_heads):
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
        batch_size, seq_len, _ = x.shape
        
        # Step 1: QKV 投影
        Q = self.W_Q(x)  # [batch, seq_len, d_model]
        K = self.W_K(x)
        V = self.W_V(x)
        
        # Step 2: 拆分成多头
        # [batch, seq_len, d_model] → [batch, seq_len, num_heads, head_dim]
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # [batch, seq_len, num_heads, head_dim] → [batch, num_heads, seq_len, head_dim]
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Step 3: 缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        weights = torch.softmax(scores, dim=-1)
        
        # Step 4: 加权求和
        output = torch.matmul(weights, V)  # [batch, num_heads, seq_len, head_dim]
        
        # Step 5: 合并多头
        # [batch, num_heads, seq_len, head_dim] → [batch, seq_len, num_heads, head_dim]
        output = output.transpose(1, 2).contiguous()
        # [batch, seq_len, num_heads, head_dim] → [batch, seq_len, d_model]
        output = output.view(batch_size, seq_len, self.d_model)
        
        # Step 6: 输出投影
        output = self.W_O(output)
        
        return output, weights
```

### 5.3.3 多头注意力的参数量

| 模型 | d_model | num_heads | head_dim | 注意力参数量 |
|------|---------|-----------|----------|------------|
| GPT-2 | 768 | 12 | 64 | 2.36M |
| LLaMA-7B | 4096 | 32 | 128 | 67.1M |
| Qwen2.5-7B | 3584 | 28 | 128 | 51.4M |

> 每个 Transformer Block 有一个注意力层，参数量 = $4 \times d_{\text{model}}^2$（Q、K、V、O 四个投影矩阵）

---

## 5.4 分组查询注意力（GQA）：推理加速的关键

> **GQA（Grouped Query Attention）** 是 LLaMA-2/3 和 Qwen2.5 使用的注意力变体，通过减少 KV 头的数量来降低推理时的内存占用。

### 5.4.1 从 MHA 到 MQA 到 GQA

| 方案 | Q 头数 | K/V 头数 | 内存占用 | 效果 |
|------|--------|---------|---------|------|
| **MHA** | $h$ | $h$ | 最高 | 最好 |
| **MQA** | $h$ | 1 | 最低 | 可能下降 |
| **GQA** | $h$ | $h/g$ | 平衡 ✅ | 接近 MHA |

```
MHA (Multi-Head Attention):
Q头: [H1] [H2] [H3] [H4] [H5] [H6] [H7] [H8]
K头: [H1] [H2] [H3] [H4] [H5] [H6] [H7] [H8]
V头: [H1] [H2] [H3] [H4] [H5] [H6] [H7] [H8]
→ 每个 Q 头对应一个独立的 K/V 头

MQA (Multi-Query Attention):
Q头: [H1] [H2] [H3] [H4] [H5] [H6] [H7] [H8]
K头: [────────────── H1 ──────────────────]
V头: [────────────── H1 ──────────────────]
→ 所有 Q 头共享一个 K/V 头

GQA (Grouped Query Attention), 2 groups:
Q头: [H1] [H2] [H3] [H4] | [H5] [H6] [H7] [H8]
K头: [──── KV1 ──────────] | [──── KV2 ──────────]
V头: [──── KV1 ──────────] | [──── KV2 ──────────]
→ 每组 Q 头共享一个 K/V 头（LLaMA/Qwen 的选择）
```

### 5.4.2 GQA 的完整实现

```python
"""
分组查询注意力（GQA）实现
详见本目录下的 attention_core.py
"""
class GroupedQueryAttention(nn.Module):
    """
    GQA: Grouped Query Attention
    
    Q 有 num_heads 个头
    K/V 有 num_kv_heads 个头（num_kv_heads <= num_heads）
    每 (num_heads // num_kv_heads) 个 Q 头共享一组 K/V 头
    """
    
    def __init__(self, d_model, num_heads, num_kv_heads):
        super().__init__()
        assert num_heads % num_kv_heads == 0
        
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_heads // num_kv_heads  # 每组的 Q 头数
        self.head_dim = d_model // num_heads
        
        # Q 投影: 完整的 num_heads 个头
        self.W_Q = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        # K/V 投影: 只有 num_kv_heads 个头
        self.W_K = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.W_V = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        # 输出投影
        self.W_O = nn.Linear(num_heads * self.head_dim, d_model, bias=False)
```

### 5.4.3 GQA 的内存节省

```python
"""
GQA vs MHA 的 KV Cache 内存对比
"""
# Qwen2.5-7B 参数
d_model = 3584
num_heads = 28       # Q 头数
num_kv_heads = 4     # KV 头数（GQA）
head_dim = 128
seq_len = 4096       # 序列长度

# MHA: K/V 各有 num_heads 个头
mha_kv_memory = 2 * num_heads * seq_len * head_dim * 2  # ×2 for K+V, ×2 for float16
# GQA: K/V 只有 num_kv_heads 个头
gqa_kv_memory = 2 * num_kv_heads * seq_len * head_dim * 2

print(f"MHA KV Cache: {mha_kv_memory / 1024 / 1024:.1f} MB")
print(f"GQA KV Cache: {gqa_kv_memory / 1024 / 1024:.1f} MB")
print(f"节省: {(1 - gqa_kv_memory / mha_kv_memory) * 100:.0f}%")
```

---

## 5.5 RoPE 集成：在注意力中加入位置信息

> 第4章介绍了 RoPE 的数学原理，现在将它集成到注意力机制中。

### 5.5.1 RoPE 的作用位置

RoPE 作用在 Q 和 K 上，在计算注意力分数之前：

```
x → W_Q → Q → apply_rope(Q) → Q_rotated ─┐
                                            ├─→ Q_rotated @ K_rotated^T → 注意力分数
x → W_K → K → apply_rope(K) → K_rotated ─┘

x → W_V → V ─→ V  （V 不应用 RoPE）
```

### 5.5.2 带 RoPE 的注意力实现

```python
"""
带 RoPE 的注意力（LLaMA/Qwen 风格）
详见本目录下的 attention_core.py
"""
class RoPEAttention(nn.Module):
    """带旋转位置编码的 GQA 注意力（LLaMA/Qwen 架构）"""
    
    def __init__(self, d_model, num_heads, num_kv_heads, max_seq_len=4096):
        super().__init__()
        # ... 参数初始化 ...
        
        # 预计算 RoPE 频率
        self.freqs_cos, self.freqs_sin = self._precompute_rope_freqs(
            self.head_dim, max_seq_len
        )
    
    def forward(self, x, start_pos=0):
        # Q/K/V 投影
        Q, K, V = self.W_Q(x), self.W_K(x), self.W_V(x)
        
        # 拆分多头
        Q = Q.view(batch, seq_len, self.num_heads, self.head_dim)
        K = K.view(batch, seq_len, self.num_kv_heads, self.head_dim)
        
        # 对 Q 和 K 应用 RoPE（V 不需要）
        Q = apply_rope(Q, self.freqs_cos, self.freqs_sin, start_pos)
        K = apply_rope(K, self.freqs_cos, self.freqs_sin, start_pos)
        
        # 计算注意力...
```

---

## 5.6 KV Cache：推理时的加速利器

> 在自回归生成（一次生成一个 Token）时，每一步都需要重新计算所有之前 Token 的 K 和 V，这非常浪费。**KV Cache** 缓存已经计算过的 K/V，避免重复计算。

### 5.6.1 问题：重复计算

```
生成 "今天天气真好" 的过程:

Step 1: 输入 "今天"     → 计算 K1,V1 和 K2,V2    → 预测 "天气"
Step 2: 输入 "今天天气"  → 重新计算 K1,V1,K2,V2  → 计算 K3,V3 → 预测 "真"
Step 3: 输入 "今天天气真" → 重新计算 K1,V1,...K3,V3 → 计算 K4,V4 → 预测 "好"

问题: 每一步都重复计算之前所有 Token 的 K 和 V！
```

### 5.6.2 解决方案：KV Cache

```
Step 1: 输入 "今天"      → 计算并缓存 K1,V1,K2,V2  → 预测 "天气"
Step 2: 只输入 "天气"     → 计算 K3,V3, 拼接缓存     → 预测 "真"
Step 3: 只输入 "真"       → 计算 K4,V4, 拼接缓存     → 预测 "好"

每步只需要计算新 Token 的 K/V！
```

### 5.6.3 带 KV Cache 的注意力实现

```python
"""
带 KV Cache 的注意力实现
详见本目录下的 attention_core.py
"""
class CachedAttention(nn.Module):
    """支持 KV Cache 的注意力层"""
    
    def forward(self, x, start_pos, kv_cache=None):
        """
        x: [batch, seq_len, d_model]  (prefill 时 seq_len > 1, decode 时 seq_len = 1)
        start_pos: 当前生成到的位置
        kv_cache: (cached_K, cached_V) 或 None
        """
        Q = self.W_Q(x)
        K_new = self.W_K(x)
        V_new = self.W_V(x)
        
        # 应用 RoPE
        Q = apply_rope(Q, start_pos)
        K_new = apply_rope(K_new, start_pos)
        
        if kv_cache is not None:
            K_cached, V_cached = kv_cache
            # 拼接新旧 KV
            K = torch.cat([K_cached, K_new], dim=1)
            V = torch.cat([V_cached, V_new], dim=1)
        else:
            K, V = K_new, V_new
        
        # 更新缓存
        new_cache = (K, V)
        
        # 计算注意力（Q 只对最新的 Token，K/V 包含所有历史）
        output = scaled_dot_product_attention(Q, K, V, causal_mask)
        
        return output, new_cache
```

### 5.6.4 KV Cache 的内存开销

| 模型 | 层数 | KV头数 | head_dim | 序列长度 | KV Cache (FP16) |
|------|------|--------|----------|---------|----------------|
| Qwen2.5-0.5B | 24 | 2 | 64 | 2048 | 12.6 MB |
| Qwen2.5-7B | 28 | 4 | 128 | 4096 | 114.7 MB |
| LLaMA-3-8B | 32 | 8 | 128 | 8192 | 524.3 MB |

> 💡 KV Cache 内存 = 2 × 层数 × KV头数 × head_dim × 序列长度 × 字节数

---

## 5.7 FlashAttention：GPU 上的高效注意力

> FlashAttention 是一种 **IO 感知（IO-aware）** 的注意力算法，通过减少 GPU 高带宽内存（HBM）的读写次数来加速计算。

### 5.7.1 为什么标准注意力慢？

标准注意力的瓶颈不在计算，而在 **内存读写**：

```
标准注意力的内存操作:
1. 从 HBM 读取 Q, K    → 计算 S = QK^T       → 写回 HBM
2. 从 HBM 读取 S       → 计算 P = softmax(S)  → 写回 HBM
3. 从 HBM 读取 P, V    → 计算 O = PV          → 写回 HBM
                                                  ↑ 6 次 HBM 读写！

FlashAttention:
1. 从 HBM 读取 Q, K, V → 在 SRAM 中计算完整注意力 → 写回 O 到 HBM
                                                      ↑ 只有 2 次 HBM 读写！
```

### 5.7.2 在 PyTorch 中使用 FlashAttention

```python
"""
PyTorch 2.0+ 内置 FlashAttention 支持
"""
import torch
import torch.nn.functional as F

# PyTorch 2.0 提供了 scaled_dot_product_attention
# 它会自动选择最优实现（FlashAttention/Memory-Efficient/Math）
Q = torch.randn(2, 8, 128, 64)  # [batch, heads, seq_len, head_dim]
K = torch.randn(2, 8, 128, 64)
V = torch.randn(2, 8, 128, 64)

# 自动选择最优实现
output = F.scaled_dot_product_attention(
    Q, K, V,
    is_causal=True  # 自动应用因果掩码
)
print(f"输出形状: {output.shape}")
```

> 💡 **Apple Silicon 注意事项**：截至 2024 年，FlashAttention 原版只支持 NVIDIA GPU。在 Mac 上，PyTorch 的 MPS 后端有自己的优化路径。MLX 框架则内置了针对 Apple Silicon 优化的注意力实现。

---

## 5.8 完整的注意力模块：组装所有组件

让我们把所有组件组装在一起，实现一个生产级的注意力模块：

```python
"""
完整的注意力模块（Qwen2.5/LLaMA 风格）
运行方式: python attention_core.py
"""
class Attention(nn.Module):
    """
    生产级注意力模块
    
    集成: GQA + RoPE + KV Cache + 因果掩码
    兼容: Qwen2.5 和 LLaMA 架构
    """
    
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_dim // config.num_heads
        self.num_groups = self.num_heads // self.num_kv_heads
        
        self.W_Q = nn.Linear(config.hidden_dim, self.num_heads * self.head_dim, bias=False)
        self.W_K = nn.Linear(config.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.W_V = nn.Linear(config.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.W_O = nn.Linear(self.num_heads * self.head_dim, config.hidden_dim, bias=False)
    
    def forward(self, x, freqs_cos, freqs_sin, mask=None, cache=None):
        """完整的前向传播"""
        batch, seq_len, _ = x.shape
        
        # 1. QKV 投影
        Q = self.W_Q(x).view(batch, seq_len, self.num_heads, self.head_dim)
        K = self.W_K(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        V = self.W_V(x).view(batch, seq_len, self.num_kv_heads, self.head_dim)
        
        # 2. 应用 RoPE
        Q = apply_rope(Q, freqs_cos, freqs_sin)
        K = apply_rope(K, freqs_cos, freqs_sin)
        
        # 3. KV Cache
        if cache is not None:
            K = torch.cat([cache[0], K], dim=1)
            V = torch.cat([cache[1], V], dim=1)
        new_cache = (K, V)
        
        # 4. GQA: 扩展 KV 头以匹配 Q 头数
        K = K.repeat_interleave(self.num_groups, dim=2)
        V = V.repeat_interleave(self.num_groups, dim=2)
        
        # 5. 计算注意力
        Q = Q.transpose(1, 2)  # [batch, num_heads, seq_len, head_dim]
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(weights, V)
        
        # 6. 合并多头 + 输出投影
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.W_O(output)
        
        return output, new_cache
```

---

## 5.9 注意力机制的全景总结

```
注意力机制的演进:

缩放点积注意力 (2017)
    │
    ├─→ 多头注意力 MHA — 多角度关注
    │       │
    │       ├─→ MQA — 所有头共享 KV（节省内存）
    │       │
    │       └─→ GQA — 分组共享 KV（平衡方案）★ 当前主流
    │
    ├─→ 因果掩码 — 防止偷看未来
    │
    ├─→ RoPE — 旋转位置编码
    │
    ├─→ KV Cache — 避免重复计算
    │
    └─→ FlashAttention — IO 高效实现
```

| 技术 | 解决的问题 | 使用模型 |
|------|-----------|---------|
| MHA | 多角度关注 | GPT-2, BERT |
| GQA | 推理时 KV Cache 内存大 | LLaMA-2/3, Qwen2.5 |
| RoPE | 位置信息编码 | LLaMA, Qwen, Mistral |
| KV Cache | 自回归生成效率 | 所有生成式模型 |
| FlashAttention | GPU 内存带宽瓶颈 | 所有大规模训练 |
| 因果掩码 | 防止信息泄露 | 所有因果语言模型 |

---

## 📝 第5章练习题

1. **动手实践**：运行 `attention_core.py`，理解缩放点积注意力的计算流程和维度变化
2. **动手实践**：运行 `attention_variants.py`，对比 MHA、MQA、GQA 的参数量和内存占用
3. **动手实践**：运行 `kv_cache_demo.py`，观察有无 KV Cache 的推理速度差异
4. **思考题**：为什么 GQA 中 KV 头数通常设为 4 或 8，而不是 2 或 1？
5. **思考题**：如果序列长度从 4096 增加到 128K，KV Cache 的内存会增加多少倍？这对推理有什么影响？
6. **拓展阅读**：
   - [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) — 注意力机制的原始论文
   - [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — GQA 论文
   - [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.05198) — FlashAttention 论文

### 下一章预告

> 📖 **第6章：构建完整的 Transformer 解码器**
>
> 将注意力机制与前馈网络（FFN）、残差连接、层归一化组合在一起，从零构建一个完整的 Transformer Decoder Block。最终实现一个可以生成文本的迷你 GPT 模型。
