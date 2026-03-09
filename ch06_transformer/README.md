# 第6章 构建完整的 Transformer 解码器

> **本章目标**：将前面学到的所有组件——词嵌入、位置编码、注意力机制、前馈网络、归一化、残差连接——组装成一个完整的 Transformer Decoder。最终实现一个可以进行文本生成的迷你 GPT 模型，并加载 Qwen2.5 的真实权重进行推理。

---

## 从组件到系统：Transformer 的完整拼图

在前面的章节中，我们已经逐一实现了 Transformer 的所有组件：

| 组件 | 来源 | 作用 |
|------|------|------|
| Tokenizer | 第4章 | 文本 → Token IDs |
| 词嵌入 | 第4章 | Token IDs → 稠密向量 |
| RoPE 位置编码 | 第4-5章 | 让模型感知位置 |
| 多头注意力 (GQA) | 第5章 | Token 之间的交互 |
| KV Cache | 第5章 | 推理加速 |
| RMSNorm | 第3章 | 训练稳定性 |
| 前馈网络 (FFN) | 本章 | 非线性变换 |
| 残差连接 | 第3章 | 梯度流动 |

本章要做的，就是把这些组件 **按正确的顺序组装** 起来。

---

## 6.1 Transformer Block：基本构建单元

> 一个 Transformer 模型由多个相同的 Block 堆叠而成。每个 Block 包含一个注意力层和一个前馈网络层。

### 6.1.1 Block 的结构（Pre-Norm 架构）

现代大模型（LLaMA、Qwen）使用 **Pre-Norm** 架构，即归一化在子层之前：

```
输入 x
  │
  ├───────────────────────┐
  ▼                       │ 残差连接
  RMSNorm                 │
  │                       │
  ▼                       │
  注意力层 (GQA + RoPE)    │
  │                       │
  ▼                       │
  + ←────────────────────┘
  │
  ├───────────────────────┐
  ▼                       │ 残差连接
  RMSNorm                 │
  │                       │
  ▼                       │
  前馈网络 (SwiGLU FFN)    │
  │                       │
  ▼                       │
  + ←────────────────────┘
  │
  输出
```

**Pre-Norm vs Post-Norm**：

| 架构 | 归一化位置 | 使用模型 | 特点 |
|------|-----------|---------|------|
| Post-Norm | 子层之后 | BERT, GPT-2 | 原始 Transformer，训练不够稳定 |
| **Pre-Norm** | 子层之前 | LLaMA, Qwen | 训练更稳定，收敛更快 ★ |

### 6.1.2 RMSNorm 实现

```python
"""
RMSNorm: LLaMA/Qwen 使用的归一化方式
详见本目录下的 transformer_block.py
"""
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization
    相比 LayerNorm，去掉了减均值和加偏置，计算更高效
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight
```

---

## 6.2 前馈网络（FFN）：SwiGLU 激活

> FFN 是 Transformer Block 的另一半。它对每个 Token **独立地** 进行非线性变换（注意力层负责 Token 间交互，FFN 负责 Token 内变换）。

### 6.2.1 从标准 FFN 到 SwiGLU

**标准 FFN（GPT-2）**：

$$\text{FFN}(x) = \text{GELU}(xW_1 + b_1)W_2 + b_2$$

**SwiGLU FFN（LLaMA/Qwen）**：

$$\text{SwiGLU}(x) = (\text{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}}) \cdot W_{\text{down}}$$

其中 $\odot$ 是逐元素乘法，SiLU（也叫 Swish）= $x \cdot \sigma(x)$。

**SwiGLU 的优势**：引入了 **门控机制（Gating）**，模型可以学习"过滤"哪些特征应该通过。

### 6.2.2 SwiGLU 实现

```python
"""
SwiGLU 前馈网络
"""
class SwiGLUFFN(nn.Module):
    """
    SwiGLU 前馈网络（LLaMA/Qwen 使用）
    
    gate = SiLU(x @ W_gate)
    up   = x @ W_up
    output = (gate * up) @ W_down
    """
    
    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.W_gate = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.W_up = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.W_down = nn.Linear(intermediate_dim, hidden_dim, bias=False)
    
    def forward(self, x):
        gate = torch.nn.functional.silu(self.W_gate(x))  # SiLU 激活
        up = self.W_up(x)
        return self.W_down(gate * up)  # 门控 + 降维
```

### 6.2.3 FFN 的参数量

SwiGLU FFN 有 **三个** 权重矩阵（比标准 FFN 多一个门控矩阵）：

$$\text{参数量} = 3 \times \text{hidden\_dim} \times \text{intermediate\_dim}$$

| 模型 | hidden_dim | intermediate_dim | FFN 参数量 | 占 Block 比例 |
|------|-----------|-----------------|-----------|--------------|
| LLaMA-7B | 4096 | 11008 | 135.3M | ~67% |
| Qwen2.5-7B | 3584 | 18944 | 203.6M | ~80% |

> 💡 FFN 层的参数量通常占 Transformer Block 总参数的 **2/3 以上**！

---

## 6.3 完整的 Transformer Block

```python
"""
完整的 Transformer Decoder Block
详见本目录下的 transformer_block.py
"""
class TransformerBlock(nn.Module):
    """
    单个 Transformer Decoder Block (Pre-Norm 架构)
    
    结构:
    x → RMSNorm → Attention → + residual → RMSNorm → FFN → + residual → output
    """
    
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_dim)
        self.attention = Attention(config)
        self.ffn_norm = RMSNorm(config.hidden_dim)
        self.ffn = SwiGLUFFN(config.hidden_dim, config.intermediate_dim)
    
    def forward(self, x, freqs_cos, freqs_sin, mask=None, cache=None):
        # 注意力层 + 残差连接
        residual = x
        x = self.attention_norm(x)
        x, new_cache = self.attention(x, freqs_cos, freqs_sin, mask, cache)
        x = residual + x
        
        # FFN 层 + 残差连接
        residual = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = residual + x
        
        return x, new_cache
```

---

## 6.4 完整的 Transformer 模型

将所有组件组装成完整的模型：

```
Token IDs: [batch, seq_len]
    │
    ▼
┌─────────────────┐
│  Token Embedding │  → [batch, seq_len, hidden_dim]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Block 1         │  (RMSNorm → Attention → + → RMSNorm → FFN → +)
├─────────────────┤
│  Block 2         │
├─────────────────┤
│  ...             │
├─────────────────┤
│  Block N         │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  RMSNorm (final) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LM Head         │  → [batch, seq_len, vocab_size]
│  (线性投影)       │     logits（每个位置预测下一个 Token 的分数）
└─────────────────┘
```

### 6.4.1 模型配置

```python
"""
模型配置（对标 Qwen2.5 系列）
"""
from dataclasses import dataclass

@dataclass
class ModelConfig:
    """Transformer 模型配置"""
    vocab_size: int = 152064      # 词表大小
    hidden_dim: int = 896         # 隐藏层维度 (0.5B)
    intermediate_dim: int = 4864  # FFN 中间维度
    num_layers: int = 24          # Transformer Block 层数
    num_heads: int = 14           # 注意力头数
    num_kv_heads: int = 2         # KV 头数 (GQA)
    max_seq_len: int = 4096       # 最大序列长度
    rope_theta: float = 1000000.0 # RoPE 基础频率
    norm_eps: float = 1e-6        # RMSNorm epsilon

# 常见模型配置
QWEN25_05B = ModelConfig(
    vocab_size=152064, hidden_dim=896, intermediate_dim=4864,
    num_layers=24, num_heads=14, num_kv_heads=2, max_seq_len=4096,
)

QWEN25_7B = ModelConfig(
    vocab_size=152064, hidden_dim=3584, intermediate_dim=18944,
    num_layers=28, num_heads=28, num_kv_heads=4, max_seq_len=4096,
)
```

### 6.4.2 完整模型实现

```python
"""
完整的 Transformer Decoder 模型
运行方式: python mini_gpt.py
详见本目录下的 mini_gpt.py
"""
class TransformerDecoder(nn.Module):
    """
    完整的 Transformer Decoder（GPT 架构）
    
    兼容 Qwen2.5 / LLaMA 架构:
    - Pre-Norm (RMSNorm)
    - GQA (分组查询注意力)
    - RoPE (旋转位置编码)
    - SwiGLU FFN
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
        
        # LM Head: 将隐藏状态映射到词表
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        
        # 预计算 RoPE 频率
        self.freqs_cos, self.freqs_sin = precompute_rope_freqs(...)
    
    def forward(self, token_ids, start_pos=0, kv_caches=None):
        """
        Args:
            token_ids: [batch, seq_len]
            start_pos: 起始位置（用于 KV Cache）
            kv_caches: 每层的 KV Cache 列表
        
        Returns:
            logits: [batch, seq_len, vocab_size]
            new_caches: 更新后的 KV Cache 列表
        """
        # 1. Token 嵌入
        x = self.embedding(token_ids)  # [batch, seq_len, hidden_dim]
        
        # 2. 获取 RoPE 频率
        freqs_cos = self.freqs_cos[start_pos:start_pos + seq_len]
        freqs_sin = self.freqs_sin[start_pos:start_pos + seq_len]
        
        # 3. 通过 N 个 Transformer Block
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches else None
            x, new_cache = block(x, freqs_cos, freqs_sin, mask, cache)
            new_caches.append(new_cache)
        
        # 4. 最终归一化
        x = self.final_norm(x)
        
        # 5. 投影到词表（LM Head）
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]
        
        return logits, new_caches
```

---

## 6.5 参数量分析

### 6.5.1 各组件参数量

以 Qwen2.5-0.5B 为例（实际约 5 亿参数）：

```python
"""
参数量详细计算
"""
# Qwen2.5-0.5B 配置
vocab_size = 152064
hidden_dim = 896
intermediate_dim = 4864
num_layers = 24
num_heads = 14
num_kv_heads = 2
head_dim = hidden_dim // num_heads  # 64

# 嵌入层
embed_params = vocab_size * hidden_dim  # 136.2M

# 每个 Transformer Block
attention_params = (
    hidden_dim * (num_heads * head_dim)      # W_Q
    + hidden_dim * (num_kv_heads * head_dim)  # W_K
    + hidden_dim * (num_kv_heads * head_dim)  # W_V
    + (num_heads * head_dim) * hidden_dim      # W_O
)  # 1.03M

ffn_params = 3 * hidden_dim * intermediate_dim  # 13.1M

norm_params = 2 * hidden_dim  # 1.8K (两个 RMSNorm)

block_params = attention_params + ffn_params + norm_params

# 总参数
total = embed_params + num_layers * block_params + hidden_dim + vocab_size * hidden_dim

print(f"嵌入层: {embed_params / 1e6:.1f}M")
print(f"每层注意力: {attention_params / 1e6:.1f}M")
print(f"每层 FFN: {ffn_params / 1e6:.1f}M")
print(f"所有 Block: {num_layers * block_params / 1e6:.1f}M")
print(f"总计: ≈{total / 1e6:.0f}M")
```

### 6.5.2 模型大小与内存

| 模型 | 参数量 | FP32 | FP16 | INT8 | INT4 |
|------|--------|------|------|------|------|
| Qwen2.5-0.5B | 0.5B | 2.0 GB | 1.0 GB | 0.5 GB | 0.3 GB |
| Qwen2.5-1.5B | 1.5B | 6.0 GB | 3.0 GB | 1.5 GB | 0.8 GB |
| Qwen2.5-7B | 7.6B | 30.4 GB | 15.2 GB | 7.6 GB | 3.8 GB |
| LLaMA-3-8B | 8.0B | 32.0 GB | 16.0 GB | 8.0 GB | 4.0 GB |

> 💡 **M3 Pro 36GB**：可以舒适运行 Qwen2.5-7B 的 INT4 量化版本（约 4 GB 权重 + 几 GB KV Cache）

---

## 6.6 文本生成：让模型"说话"

### 6.6.1 采样策略

模型输出的是概率分布，我们需要从中选择下一个 Token：

| 策略 | 方法 | 特点 |
|------|------|------|
| **Greedy** | 选概率最高的 | 确定性，可能重复 |
| **Temperature** | 调整分布尖锐度 | T↑ 更随机，T↓ 更确定 |
| **Top-K** | 只考虑概率最高的 K 个 | 过滤低概率 Token |
| **Top-P (Nucleus)** | 只考虑累积概率达到 P 的 Token | 动态过滤 |

### 6.6.2 生成循环实现

```python
"""
文本生成的完整流程
详见本目录下的 mini_gpt.py
"""
@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=50, temperature=0.8, top_p=0.9):
    """
    自回归文本生成
    
    1. Prefill: 处理完整 prompt
    2. Decode: 逐步生成新 Token
    """
    # 编码 prompt
    token_ids = tokenizer.encode(prompt)
    token_ids = torch.tensor([token_ids])
    
    # Prefill 阶段
    logits, caches = model(token_ids, start_pos=0)
    
    generated = []
    for step in range(max_new_tokens):
        # 取最后一个位置的 logits
        next_logits = logits[:, -1, :] / temperature
        
        # Top-P 采样
        next_token = top_p_sampling(next_logits, top_p)
        
        # 检查是否生成了 EOS
        if next_token == tokenizer.eos_token_id:
            break
        
        generated.append(next_token.item())
        
        # Decode 阶段：只输入新 Token
        logits, caches = model(
            next_token.unsqueeze(0).unsqueeze(0),
            start_pos=len(token_ids[0]) + step,
            kv_caches=caches
        )
    
    return tokenizer.decode(generated)
```

### 6.6.3 Top-P 采样的实现

```python
def top_p_sampling(logits, p=0.9):
    """
    Top-P (Nucleus) 采样
    
    1. 对 logits 排序
    2. 计算累积概率
    3. 只保留累积概率 ≤ p 的 Token
    4. 从过滤后的分布中采样
    """
    probs = torch.softmax(logits, dim=-1)
    
    # 按概率降序排列
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    
    # 计算累积概率
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # 找到累积概率超过 p 的位置，将其概率设为 0
    sorted_mask = cumulative_probs - sorted_probs > p
    sorted_probs[sorted_mask] = 0.0
    
    # 重新归一化
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    
    # 采样
    next_token = sorted_indices.gather(
        -1, torch.multinomial(sorted_probs, num_samples=1)
    )
    
    return next_token.squeeze(-1)
```

---

## 6.7 加载 Qwen2.5 真实权重

### 6.7.1 权重映射

HuggingFace 模型的权重名和我们的实现可能不同，需要做映射：

```python
"""
从 HuggingFace 加载 Qwen2.5 权重到我们的模型
详见本目录下的 load_weights.py
"""
# HuggingFace Qwen2.5 的权重名映射
WEIGHT_MAP = {
    "model.embed_tokens.weight": "embedding.weight",
    "model.norm.weight": "final_norm.weight",
    "lm_head.weight": "lm_head.weight",
    # 每一层的映射
    "model.layers.{i}.self_attn.q_proj.weight": "blocks.{i}.attention.W_Q.weight",
    "model.layers.{i}.self_attn.k_proj.weight": "blocks.{i}.attention.W_K.weight",
    "model.layers.{i}.self_attn.v_proj.weight": "blocks.{i}.attention.W_V.weight",
    "model.layers.{i}.self_attn.o_proj.weight": "blocks.{i}.attention.W_O.weight",
    "model.layers.{i}.mlp.gate_proj.weight": "blocks.{i}.ffn.W_gate.weight",
    "model.layers.{i}.mlp.up_proj.weight": "blocks.{i}.ffn.W_up.weight",
    "model.layers.{i}.mlp.down_proj.weight": "blocks.{i}.ffn.W_down.weight",
    "model.layers.{i}.input_layernorm.weight": "blocks.{i}.attention_norm.weight",
    "model.layers.{i}.post_attention_layernorm.weight": "blocks.{i}.ffn_norm.weight",
}
```

### 6.7.2 推理测试

```python
"""
使用真实权重进行推理
"""
# 加载 Qwen2.5-0.5B 权重（约 1GB）
model = TransformerDecoder(QWEN25_05B)
load_hf_weights(model, "Qwen/Qwen2.5-0.5B")

# 生成文本
prompt = "大语言模型是"
result = generate(model, tokenizer, prompt, max_new_tokens=50)
print(f"输入: {prompt}")
print(f"输出: {result}")
```

---

## 6.8 Transformer 架构的全景总结

```
完整的 Transformer Decoder 架构 (Qwen2.5 / LLaMA)

┌────────────────────────────────────────────────┐
│                                                │
│  Token IDs  ──→  Embedding  ──→  x₀           │
│                                                │
│  ┌──────────────── Block 1 ────────────────┐   │
│  │  x₀ ─┬→ RMSNorm → GQA+RoPE → + ──┐    │   │
│  │       └─────────────────────────→ +     │   │
│  │                                   │     │   │
│  │     ─┬→ RMSNorm → SwiGLU FFN → + ──┐  │   │
│  │      └──────────────────────────→ +  │  │   │
│  │                                   x₁ │  │   │
│  └──────────────────────────────────────┘  │   │
│                                            │   │
│  ┌──────────────── Block 2 ────────────┐   │   │
│  │  ...（相同结构）                      │   │   │
│  └──────────────────────────────────────┘  │   │
│                                            │   │
│  ┌──────────────── Block N ────────────┐   │   │
│  │  ...                                │   │   │
│  └──────────────────────────────────────┘  │   │
│                                            │   │
│  xₙ ──→ RMSNorm ──→ LM Head ──→ logits    │   │
│                                            │   │
│  logits ──→ Softmax ──→ Top-P 采样 → Token  │   │
│                                            │   │
└────────────────────────────────────────────────┘
```

---

## 📝 第6章练习题

1. **动手实践**：运行 `transformer_block.py`，理解单个 Block 的数据流和维度变化
2. **动手实践**：运行 `mini_gpt.py`，用随机权重的迷你模型进行文本"生成"（输出是随机的，但流程完整）
3. **动手实践**（可选）：运行 `load_weights.py`，加载 Qwen2.5-0.5B 的真实权重进行推理
4. **思考题**：为什么 SwiGLU FFN 比标准 FFN 多一个权重矩阵，但效果更好？
5. **思考题**：如果把 Pre-Norm 改成 Post-Norm，训练会有什么变化？
6. **思考题**：LM Head 的权重和 Embedding 的权重可以共享吗？这样做的优缺点是什么？
7. **拓展阅读**：
   - [Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
   - [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
   - [Qwen2 Technical Report](https://arxiv.org/abs/2407.10671)

### 下一章预告

> 📖 **第7章：预训练数据工程**
>
> 有了模型架构，下一步就是准备训练数据。我们将学习如何收集、清洗、去重、混合训练数据，构建高质量的预训练语料。这是决定模型能力上限的关键步骤——"Garbage in, garbage out"。
