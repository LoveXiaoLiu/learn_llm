# 第4章 词嵌入与 Tokenizer

> **本章目标**：深入理解大模型如何将文本转换为数字——从字符编码到 BPE 分词算法，从稀疏的 One-Hot 到稠密的词嵌入向量，再到位置编码。完成本章后，你将能手写一个简化版 BPE 分词器，并掌握 HuggingFace Tokenizer 的完整用法。

---

## 为什么 Tokenizer 如此重要？

大模型只能处理数字，不能直接理解文本。**Tokenizer（分词器）** 就是文本世界和数字世界之间的桥梁：

```
"今天天气真好"  →  Tokenizer  →  [5765, 9080, 5765, 27384, 1517, 2364]  →  模型
     文本                              Token IDs                           数字
```

**Tokenizer 的质量直接影响模型性能**：

| 问题 | 影响 | 例子 |
|------|------|------|
| 词表太小 | 很多词要拆成多个 Token，效率低 | "unhappiness" → "un" + "hap" + "pi" + "ness" |
| 词表太大 | 嵌入层参数过多，训练困难 | 100万词表 × 4096维 = 40亿参数 |
| 中文支持差 | 每个字拆成多个 UTF-8 字节 | "我" → 3个Token（字节级） |
| 分词不合理 | 语义被切断，影响模型理解 | "北京大学" → "北" + "京大" + "学" |

> 💡 **Tokenizer 的设计是工程与科学的平衡**：词表大小、覆盖语言、分词粒度都需要精心权衡。

---

## 4.1 从字符到数字：编码基础

> 计算机只认识 0 和 1。在讨论 Tokenizer 之前，我们先理解文本在计算机中如何表示。

### 4.1.1 ASCII、Unicode 与 UTF-8

| 编码方案 | 范围 | 特点 |
|---------|------|------|
| ASCII | 0-127 | 只支持英文，1字节/字符 |
| Unicode | 0-1,114,111 | 为全球所有文字统一编号（码点） |
| UTF-8 | 变长 | Unicode 的编码方式，英文1字节，中文3字节 |

```python
"""
字符编码基础：理解文本在计算机中的表示
详见本目录下的 encoding_basics.py
"""
text = "Hello 你好 🤗"

for char in text:
    utf8_bytes = char.encode('utf-8')
    print(f"  '{char}' → Unicode: U+{ord(char):04X}, "
          f"UTF-8: {utf8_bytes.hex(' ')}, "
          f"字节数: {len(utf8_bytes)}")
```

**为什么这很重要？** 早期的一些模型（如 GPT-2）使用字节级（Byte-Level）BPE，直接在 UTF-8 字节上操作。这意味着一个中文字符 "我" 会被编码为 3 个字节 Token，效率很低。现代模型（LLaMA、Qwen）的 Tokenizer 做了大量优化来改善这个问题。

### 4.1.2 从文本到数字的三种策略

| 策略 | 粒度 | 词表大小 | 优缺点 |
|------|------|---------|--------|
| **字符级** | 单个字符 | ~几百 | 词表小，但序列太长 |
| **词级** | 完整单词 | ~几十万 | 语义完整，但 OOV 问题严重 |
| **子词级** | 子词片段 | ~3万-15万 | 平衡！当前主流方案 |

> 📌 **子词分词（Subword Tokenization）** 是目前所有主流大模型的选择。它的核心思想是：**常见的词保持完整，罕见的词拆成更小的、常见的片段**。

```python
"""
三种分词策略的对比
"""
text_en = "unhappiness is uncomfortable"
text_cn = "自然语言处理是人工智能的核心"

# 字符级
char_tokens = list(text_en)
print(f"字符级: {char_tokens}")
print(f"  Token 数: {len(char_tokens)}")

# 词级
word_tokens = text_en.split()
print(f"词级: {word_tokens}")
print(f"  Token 数: {len(word_tokens)}")

# 子词级（模拟）
subword_tokens = ["un", "happiness", " is", " un", "comfort", "able"]
print(f"子词级: {subword_tokens}")
print(f"  Token 数: {len(subword_tokens)}")
print(f"  → 'unhappiness' 被拆成 'un' + 'happiness'，保留了语义")
```

---

## 4.2 BPE 算法：现代 Tokenizer 的核心

> **BPE（Byte Pair Encoding）** 是当前使用最广泛的子词分词算法。GPT、LLaMA、Qwen 都使用 BPE 或其变体。

### 4.2.1 BPE 的核心思想

BPE 的原理非常简单：

1. **初始化**：将文本拆成最小单元（字符或字节）
2. **统计**：找出相邻 Token 对中出现频率最高的那对
3. **合并**：将最高频的 Token 对合并为一个新 Token
4. **重复**：回到第 2 步，直到达到目标词表大小

```
训练语料: "low lower lowest"

Step 0 (初始): l o w _ l o w e r _ l o w e s t
统计最高频对: (l, o) 出现 3 次

Step 1: lo w _ lo w e r _ lo w e s t
统计最高频对: (lo, w) 出现 3 次

Step 2: low _ low e r _ low e s t
统计最高频对: (low, e) 出现 2 次

Step 3: low _ lowe r _ lowe s t
...

最终词表: [l, o, w, e, r, s, t, _, lo, low, lowe, lower, lowest]
```

### 4.2.2 手写 BPE 分词器

```python
"""
从零实现 BPE（Byte Pair Encoding）分词器
这是理解所有现代 Tokenizer 的基础

运行方式: python bpe_tokenizer.py
详见本目录下的 bpe_tokenizer.py
"""
from collections import Counter

class SimpleBPE:
    """
    简化版 BPE 分词器
    完整实现训练和编码/解码流程
    """
    
    def __init__(self):
        self.merges = {}      # 合并规则: (token_a, token_b) → new_token
        self.vocab = {}       # 词表: token → id
    
    def train(self, corpus: list[str], num_merges: int = 20):
        """
        BPE 训练过程:
        1. 将语料拆成字符序列
        2. 反复合并最高频的相邻 Token 对
        """
        # Step 1: 统计词频，将每个词拆成字符序列
        word_freqs = Counter()
        for text in corpus:
            for word in text.split():
                # 在词尾加 '</w>' 标记词的边界
                word_freqs[' '.join(list(word)) + ' </w>'] += 1
        
        print(f"初始词频: {dict(word_freqs)}")
        print()
        
        # Step 2: 反复合并最高频 pair
        for i in range(num_merges):
            # 统计所有相邻 pair 的频率
            pair_freqs = Counter()
            for word, freq in word_freqs.items():
                tokens = word.split()
                for j in range(len(tokens) - 1):
                    pair_freqs[(tokens[j], tokens[j+1])] += freq
            
            if not pair_freqs:
                break
            
            # 找最高频 pair
            best_pair = pair_freqs.most_common(1)[0]
            pair, freq = best_pair
            
            if freq < 2:  # 频率太低就停止
                break
            
            print(f"Step {i+1}: 合并 {pair} (频率={freq})")
            
            # 执行合并
            self.merges[pair] = pair[0] + pair[1]
            new_word_freqs = Counter()
            for word, f in word_freqs.items():
                new_word = word.replace(f'{pair[0]} {pair[1]}', 
                                       f'{pair[0]}{pair[1]}')
                new_word_freqs[new_word] = f
            word_freqs = new_word_freqs
        
        # 构建词表
        all_tokens = set()
        for word in word_freqs:
            for token in word.split():
                all_tokens.add(token)
        
        self.vocab = {token: idx for idx, token in enumerate(sorted(all_tokens))}
        print(f"\n最终词表 ({len(self.vocab)} 个 Token):")
        for token, idx in self.vocab.items():
            print(f"  [{idx:3d}] '{token}'")
    
    def tokenize(self, text: str) -> list[str]:
        """对输入文本进行 BPE 分词"""
        tokens_list = []
        for word in text.split():
            tokens = list(word) + ['</w>']
            
            # 按照训练时的合并顺序，依次应用合并规则
            for pair, merged in self.merges.items():
                i = 0
                while i < len(tokens) - 1:
                    if tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                        tokens = tokens[:i] + [merged] + tokens[i+2:]
                    else:
                        i += 1
            tokens_list.extend(tokens)
        
        return tokens_list
    
    def encode(self, text: str) -> list[int]:
        """文本 → Token IDs"""
        tokens = self.tokenize(text)
        return [self.vocab.get(t, 0) for t in tokens]
    
    def decode(self, ids: list[int]) -> str:
        """Token IDs → 文本"""
        id_to_token = {v: k for k, v in self.vocab.items()}
        tokens = [id_to_token.get(i, '?') for i in ids]
        text = ''.join(tokens).replace('</w>', ' ')
        return text.strip()
```

### 4.2.3 BPE 的变体

| 变体 | 使用模型 | 特点 |
|------|---------|------|
| **标准 BPE** | GPT-2 | 字节级操作，不需要 UNK Token |
| **WordPiece** | BERT | 用似然度选择合并对，而非频率 |
| **Unigram** | T5, XLNet | 从大词表开始，逐步删减 |
| **SentencePiece** | LLaMA, Qwen | 支持 BPE 和 Unigram，直接在原始文本上训练 |

> 📌 **SentencePiece** 是目前最主流的 Tokenizer 实现。它不需要预先分词（no pre-tokenization），可以直接处理原始文本，对中文等语言更友好。

---

## 4.3 HuggingFace Tokenizer 实战

> 理解了 BPE 原理后，让我们来看看工业级 Tokenizer 是怎么工作的。

### 4.3.1 加载和使用 Tokenizer

```python
"""
HuggingFace Tokenizer 完整用法
运行方式: python hf_tokenizer_demo.py
详见本目录下的 hf_tokenizer_demo.py
"""
from transformers import AutoTokenizer

# 加载 Qwen2.5 的 Tokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

# 基本的编码/解码
text = "今天天气真好，我想出去走走。"
token_ids = tokenizer.encode(text)
tokens = tokenizer.tokenize(text)
decoded = tokenizer.decode(token_ids)

print(f"原始文本:  {text}")
print(f"Token 列表: {tokens}")
print(f"Token IDs:  {token_ids}")
print(f"解码还原:  {decoded}")
```

### 4.3.2 深入理解 Tokenizer 的输出

```python
"""
Tokenizer 输出详解：input_ids, attention_mask, special tokens
"""
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

text = "大语言模型很有趣"

# 完整的编码输出
encoded = tokenizer(text, return_tensors="pt")
print(f"input_ids:      {encoded['input_ids']}")
print(f"attention_mask: {encoded['attention_mask']}")

# 特殊 Token
print(f"\n特殊 Token:")
print(f"  BOS (句首): id={tokenizer.bos_token_id}, token='{tokenizer.bos_token}'")
print(f"  EOS (句尾): id={tokenizer.eos_token_id}, token='{tokenizer.eos_token}'")
print(f"  PAD (填充): id={tokenizer.pad_token_id}, token='{tokenizer.pad_token}'")

# 词表信息
print(f"\n词表大小: {tokenizer.vocab_size}")
print(f"模型最大长度: {tokenizer.model_max_length}")
```

### 4.3.3 对比不同模型的 Tokenizer

**不同模型的 Tokenizer 差异巨大**，直接影响模型对不同语言的处理效率：

```python
"""
对比不同模型 Tokenizer 的分词效果
"""
# 对比 Qwen、LLaMA 等模型对同一文本的分词差异
text_cn = "自然语言处理是人工智能领域最重要的方向之一"
text_en = "Natural language processing is one of the most important areas in AI"
text_code = "def hello_world():\n    print('Hello, World!')"

# 对比各模型的 Token 数量
# Qwen 对中文更友好（中文 Token 更多，分词更合理）
# LLaMA 的中文 Token 较少，中文效率较低
```

### 4.3.4 Batch 处理与 Padding

```python
"""
批量处理文本：Padding 和 Truncation
"""
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

# 不同长度的文本
texts = [
    "短文本",
    "这是一个稍微长一点的文本",
    "这是一个更长的文本，用来演示 Tokenizer 的 padding 和 truncation 功能",
]

# 方式1：padding 到最长
batch = tokenizer(texts, padding=True, return_tensors="pt")
print(f"Padding 后形状: {batch['input_ids'].shape}")
print(f"Attention Mask:\n{batch['attention_mask']}")

# 方式2：padding + truncation 到固定长度
batch_fixed = tokenizer(texts, padding="max_length", max_length=20, 
                        truncation=True, return_tensors="pt")
print(f"\n固定长度后形状: {batch_fixed['input_ids'].shape}")
```

### 4.3.5 Chat Template：对话格式

现代大模型都有特定的对话模板格式：

```python
"""
Chat Template：对话格式的 Tokenizer 处理
这是 SFT（指令微调）的基础
"""
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

messages = [
    {"role": "system", "content": "你是一个有帮助的助手。"},
    {"role": "user", "content": "什么是大语言模型？"},
    {"role": "assistant", "content": "大语言模型是一种基于 Transformer 架构的神经网络模型..."}
]

# 应用 Chat Template
formatted = tokenizer.apply_chat_template(messages, tokenize=False)
print("格式化后的文本:")
print(formatted)

# 直接 tokenize
token_ids = tokenizer.apply_chat_template(messages, tokenize=True)
print(f"\nToken 数量: {len(token_ids)}")
```

---

## 4.4 词嵌入：从离散 ID 到稠密向量

> Token ID 只是一个整数编号，模型无法从中提取任何语义信息。**词嵌入（Word Embedding）** 将离散的 Token ID 转换为稠密的连续向量，赋予每个 Token 以"含义"。

### 4.4.1 One-Hot 编码的局限

最简单的方法是用 One-Hot 向量表示每个 Token：

$$\text{"猫"} = [0, 0, ..., 1, 0, ..., 0] \in \mathbb{R}^{|V|}$$

**问题**：
- 向量维度 = 词表大小（Qwen 词表 15 万维！）
- 所有词之间的距离相等（无法表达语义相似性）
- 极度稀疏，浪费空间

### 4.4.2 嵌入层（Embedding Layer）

嵌入层本质上是一个 **查表操作**：维护一个形状为 `[vocab_size, hidden_dim]` 的权重矩阵，用 Token ID 作为索引取出对应的行。

$$E(x_i) = W_{\text{embed}}[x_i] \in \mathbb{R}^{d}$$

```python
"""
词嵌入的实现：从 One-Hot 到查表操作
运行方式: python embedding_demo.py
详见本目录下的 embedding_demo.py
"""
import torch
import torch.nn as nn

vocab_size = 1000    # 词表大小
hidden_dim = 64      # 嵌入维度

# 创建嵌入层
embedding = nn.Embedding(vocab_size, hidden_dim)

# Token IDs
token_ids = torch.tensor([42, 256, 789])  # 3 个 Token

# 查表得到嵌入向量
embeddings = embedding(token_ids)  # [3, 64]

print(f"输入 Token IDs: {token_ids}")
print(f"嵌入向量形状: {embeddings.shape}")
print(f"每个 Token 被映射为一个 {hidden_dim} 维的稠密向量")
```

**嵌入层 = 矩阵乘法的等价形式**：

$$\text{One-Hot}(x_i) \times W_{\text{embed}} = W_{\text{embed}}[x_i]$$

One-Hot 向量与权重矩阵相乘，等价于直接取权重矩阵的第 $x_i$ 行。所以嵌入层实际上就是一种高效的矩阵乘法。

### 4.4.3 词嵌入的语义空间

训练后的词嵌入具有丰富的语义信息：

```python
"""
可视化词嵌入的语义关系
"""
import torch
import torch.nn.functional as F

# 模拟训练后的词嵌入（简化为 4 维）
word_embeddings = {
    "国王": torch.tensor([0.9, 0.8, 0.1, 0.2]),
    "王后": torch.tensor([0.9, 0.8, 0.9, 0.8]),
    "男人": torch.tensor([0.1, 0.2, 0.1, 0.2]),
    "女人": torch.tensor([0.1, 0.2, 0.9, 0.8]),
    "苹果": torch.tensor([0.3, 0.9, 0.5, 0.5]),
    "香蕉": torch.tensor([0.3, 0.85, 0.5, 0.5]),
}

# 验证经典关系：king - man + woman ≈ queen
result = (word_embeddings["国王"] 
          - word_embeddings["男人"] 
          + word_embeddings["女人"])

print("=== 词嵌入的语义运算 ===")
print(f"国王 - 男人 + 女人 = {result.tolist()}")
print(f"王后 = {word_embeddings['王后'].tolist()}")

# 计算最相似的词
best_match = None
best_sim = -1
for word, emb in word_embeddings.items():
    sim = F.cosine_similarity(result.unsqueeze(0), emb.unsqueeze(0)).item()
    if sim > best_sim:
        best_sim = sim
        best_match = word
print(f"最相似的词: '{best_match}' (余弦相似度: {best_sim:.4f})")
```

### 4.4.4 大模型中嵌入层的参数量

| 模型 | 词表大小 | 隐藏维度 | 嵌入层参数量 |
|------|---------|---------|------------|
| GPT-2 | 50,257 | 768 | 38.6M |
| LLaMA-7B | 32,000 | 4,096 | 131.1M |
| Qwen2.5-7B | 152,064 | 3,584 | 545.0M |

> 💡 Qwen2.5 的嵌入层就有 5.45 亿参数！这也是为什么词表设计很重要——词表越大，嵌入层参数越多。

---

## 4.5 位置编码：让模型知道 Token 的顺序

> 注意力机制本身是 **置换不变的**（permutation invariant）——打乱 Token 顺序不影响输出。但语序对语言意义重大："猫吃鱼"和"鱼吃猫"完全不同！**位置编码（Positional Encoding）** 就是告诉模型每个 Token 的位置信息。

### 4.5.1 绝对位置编码（GPT-2）

最简单的方式：为每个位置学习一个位置向量。

$$h_i = E(x_i) + P_i$$

其中 $E(x_i)$ 是 Token 嵌入，$P_i$ 是第 $i$ 个位置的位置嵌入。

```python
"""
绝对位置编码
"""
import torch
import torch.nn as nn

max_seq_len = 1024
hidden_dim = 64

# Token 嵌入
token_embedding = nn.Embedding(1000, hidden_dim)

# 位置嵌入（和 Token 嵌入一样，也是一个可学习的查表矩阵）
position_embedding = nn.Embedding(max_seq_len, hidden_dim)

# 输入
token_ids = torch.tensor([42, 256, 789, 100])
positions = torch.arange(len(token_ids))  # [0, 1, 2, 3]

# Token 嵌入 + 位置嵌入
output = token_embedding(token_ids) + position_embedding(positions)
print(f"Token 嵌入: {token_embedding(token_ids).shape}")
print(f"位置嵌入: {position_embedding(positions).shape}")
print(f"相加后: {output.shape}")
```

**缺点**：无法处理超过训练时最大长度的序列（位置嵌入只学到 `max_seq_len` 个位置）。

### 4.5.2 正弦位置编码（Transformer 原始论文）

使用正弦和余弦函数生成位置编码，不需要学习：

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

```python
"""
正弦位置编码的实现与可视化
"""
import torch
import math

def sinusoidal_position_encoding(max_len, d_model):
    """生成正弦位置编码矩阵"""
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, d_model, 2).float() 
                        * (-math.log(10000.0) / d_model))
    
    pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
    pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度
    return pe

pe = sinusoidal_position_encoding(max_len=100, d_model=64)
print(f"位置编码矩阵形状: {pe.shape}")
print(f"位置 0 的编码: {pe[0, :8].tolist()}")
print(f"位置 1 的编码: {pe[1, :8].tolist()}")
```

### 4.5.3 旋转位置编码 RoPE（LLaMA/Qwen 的选择）

**RoPE（Rotary Position Embedding）** 是当前最主流的位置编码方案，由苏剑林提出。

**核心思想**：不是把位置编码"加到"嵌入上，而是用旋转矩阵对 Q、K 向量进行旋转。位置信息编码在向量的"旋转角度"中。

**数学表达**（2D 简化版）：

$$\text{RoPE}(\vec{q}, m) = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} q_0 \\ q_1 \end{pmatrix}$$

**RoPE 的优势**：
1. **相对位置感知**：$Q_m \cdot K_n$ 只取决于 $m-n$（相对位置）
2. **远程衰减**：距离越远，注意力自然衰减
3. **长度外推**：天然支持比训练时更长的序列

```python
"""
RoPE 旋转位置编码的实现
运行方式: python embedding_demo.py
详见本目录下的 embedding_demo.py
"""
import torch

def apply_rope(x, freqs_cos, freqs_sin):
    """
    应用 RoPE 旋转位置编码
    x: [batch, seq_len, num_heads, head_dim]
    """
    # 将 head_dim 拆成成对的维度
    x_reshape = x.float().reshape(*x.shape[:-1], -1, 2)
    x_real = x_reshape[..., 0]  # 实部
    x_imag = x_reshape[..., 1]  # 虚部
    
    # 旋转操作: (a + bi) * (cos θ + sin θ i)
    x_out_real = x_real * freqs_cos - x_imag * freqs_sin
    x_out_imag = x_real * freqs_sin + x_imag * freqs_cos
    
    # 重新组合
    x_out = torch.stack([x_out_real, x_out_imag], dim=-1)
    x_out = x_out.reshape(*x.shape)
    return x_out.type_as(x)

def precompute_freqs(head_dim, max_seq_len, theta=10000.0):
    """预计算 RoPE 的频率"""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len)
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)
```

### 4.5.4 位置编码对比总结

| 方案 | 使用模型 | 是否可学习 | 长度外推 | 相对位置 |
|------|---------|-----------|---------|---------|
| 绝对位置编码 | GPT-2 | ✅ | ❌ | ❌ |
| 正弦位置编码 | Transformer原版 | ❌ | ⚠️ 理论上可以 | ❌ |
| ALiBi | BLOOM | ❌ | ✅ | ✅ |
| **RoPE** | LLaMA, Qwen | ❌ | ✅ | ✅ |

> 💡 **当前共识**：RoPE 是最佳的位置编码方案，几乎所有现代大模型都在使用它。我们会在第5章注意力机制中详细实现完整的 RoPE。

---

## 4.6 完整流程：从文本到模型输入

让我们把整个流程串起来，理解一段文本是如何变成模型可以处理的张量：

```
"今天天气真好"
     │
     ▼
┌─────────────────────┐
│  1. Tokenizer 分词    │
│  → ["今天", "天气",   │
│     "真", "好"]       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  2. 查词表得到 ID      │
│  → [5765, 9080,      │
│     5765, 2364]       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  3. 嵌入查表           │
│  → [4, hidden_dim]   │
│     稠密向量矩阵       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  4. 加上位置编码        │
│  → [4, hidden_dim]   │
│     包含位置信息        │
└──────────┬──────────┘
           │
           ▼
      送入 Transformer
```

```python
"""
完整流程演示：文本 → 模型输入张量
"""
import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    """完整的 Token 嵌入层（简化版）"""
    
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
        seq_len = token_ids.shape[1]
        positions = torch.arange(seq_len, device=token_ids.device)
        
        # Token 嵌入 + 位置嵌入
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        return x

# 使用
model = TokenEmbedding(vocab_size=152064, hidden_dim=3584, max_seq_len=4096)

# 模拟一个 batch 的输入
token_ids = torch.randint(0, 152064, (2, 10))  # batch=2, seq_len=10
output = model(token_ids)

print(f"输入 Token IDs: {token_ids.shape}")
print(f"输出嵌入:       {output.shape}")
print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
```

---

## 📝 第4章练习题

1. **动手实践**：运行 `bpe_tokenizer.py`，在自定义语料上训练一个 BPE 分词器，观察合并过程
2. **动手实践**：运行 `hf_tokenizer_demo.py`，对比 Qwen 和 LLaMA 的 Tokenizer 对中英文的处理效率
3. **动手实践**：运行 `embedding_demo.py`，理解词嵌入和位置编码的实现
4. **思考题**：为什么 Qwen2.5 的词表（152K）比 LLaMA 的词表（32K）大这么多？这对中文处理有什么影响？
5. **思考题**：为什么 RoPE 是作用在 Q 和 K 上，而不是直接加到嵌入向量上？
6. **拓展阅读**：
   - [SentencePiece 官方仓库](https://github.com/google/sentencepiece) — 工业级 Tokenizer 实现
   - [The Illustrated Word2Vec](https://jalammar.github.io/illustrated-word2vec/) — 词嵌入可视化
   - [RoPE 原始论文](https://arxiv.org/abs/2104.09864) — 旋转位置编码

### 下一章预告

> 📖 **第5章：注意力机制 — Transformer 的灵魂**
>
> 我们将从零实现完整的注意力机制：从最基础的缩放点积注意力开始，到多头注意力（MHA），再到 GQA（分组查询注意力）和因果掩码。这是理解 Transformer 最核心的一章。
