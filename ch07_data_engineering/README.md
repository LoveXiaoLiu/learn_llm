# 第7章 预训练数据工程

> **本章目标**：掌握预训练数据的完整处理流程——从数据收集、清洗、去重到 Tokenize 和打包。理解数据质量对模型性能的决定性影响。完成本章后，你将能构建一个适合在 Mac 上进行小规模预训练的高质量数据集。

---

## 为什么数据工程如此重要？

> **"Garbage in, garbage out"** —— 数据质量决定模型质量的上限。

| 因素 | 影响 |
|------|------|
| 数据量 | 更多数据 → 模型知识更丰富（但有收益递减点） |
| 数据质量 | 低质量数据 → 模型学到错误模式、幻觉更多 |
| 数据多样性 | 单一领域 → 模型能力偏科 |
| 数据配比 | 不同语言/领域的比例影响模型在各方面的表现 |

**数据规模参考**：

| 模型 | 训练 Token 数 | 数据来源 |
|------|-------------|---------|
| GPT-3 (2020) | 300B | 网页、书籍、维基百科 |
| LLaMA (2023) | 1.4T | 网页、代码、论文、维基 |
| LLaMA-2 (2023) | 2T | 更大规模网页数据 |
| Qwen2.5 (2024) | 18T | 网页、代码、数学、多语言 |

> 💡 **我们的实践目标**：不追求 TB 级数据，而是构建一个 **百MB 级的高质量中文语料**，用于在 Mac 上进行小规模预训练实验。

---

## 7.1 数据来源：从哪里获取训练数据？

### 7.1.1 常用开源数据集

| 数据集 | 语言 | 规模 | 特点 | 适用场景 |
|--------|------|------|------|---------|
| **Wikipedia** | 多语言 | ~20GB (中文) | 高质量百科 | 基础知识 |
| **Common Crawl** | 多语言 | PB 级 | 网页爬虫 | 大规模预训练 |
| **The Stack** | 代码 | ~6TB | 开源代码 | 代码能力 |
| **CulturaX** | 多语言 | ~6TB | 清洗后的CC | 多语言预训练 |
| **Wanjuan** | 中文 | ~600GB | 万卷数据集 | 中文预训练 |
| **SkyPile** | 中文 | ~600GB | 天工数据 | 中文预训练 |
| **TinyStories** | 英文 | ~2GB | 儿童故事 | 小模型实验 |

### 7.1.2 使用 HuggingFace Datasets

```python
"""
从 HuggingFace 加载数据集
运行方式: python data_loading.py
详见本目录下的 data_loading.py
"""
from datasets import load_dataset

# 加载维基百科数据集
# 这是预训练数据的典型来源之一
wiki = load_dataset("wikipedia", "20220301.zh", split="train", streaming=True)

# 流式加载（不会一次性下载全部数据）
for i, example in enumerate(wiki):
    print(f"标题: {example['title']}")
    print(f"内容前100字: {example['text'][:100]}...")
    if i >= 2:
        break
```

---

## 7.2 数据清洗：从噪声到高质量

> 原始网页数据充满噪声——广告、导航栏、乱码、重复内容。清洗是数据工程最核心也最耗时的环节。

### 7.2.1 清洗流水线

```
原始文本
  │
  ├─→ 语言检测 → 过滤非目标语言
  ├─→ 长度过滤 → 去掉太短/太长的文档
  ├─→ 质量评分 → 去掉低质量文本
  ├─→ 敏感内容过滤 → 去掉有害内容
  ├─→ 去重 → 去掉重复文档/段落
  └─→ 规范化 → 统一格式
  │
  清洗后的文本
```

### 7.2.2 常用清洗规则

```python
"""
文本清洗规则实现
详见本目录下的 data_cleaning.py
"""
import re

def clean_text(text: str) -> str | None:
    """
    对单个文本进行清洗
    返回清洗后的文本，或 None（表示应该丢弃）
    """
    # 1. 基本清理
    text = text.strip()
    
    # 2. 长度过滤（太短的通常是噪声）
    if len(text) < 50:
        return None
    
    # 3. 去除 HTML 标签
    text = re.sub(r'<[^>]+>', '', text)
    
    # 4. 去除连续的特殊字符
    text = re.sub(r'[^\w\s\u4e00-\u9fff。，！？；：""''（）【】、,.!?;:\'\"()\[\]]{3,}', '', text)
    
    # 5. 去除多余空白
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # 6. 质量启发式规则
    # 6a. 如果标点符号比例太低，可能不是正常文本
    punct_count = len(re.findall(r'[。，！？；：,.!?;:]', text))
    if len(text) > 100 and punct_count / len(text) < 0.005:
        return None
    
    # 6b. 如果数字比例太高，可能是表格/数据
    digit_count = len(re.findall(r'\d', text))
    if len(text) > 100 and digit_count / len(text) > 0.5:
        return None
    
    # 6c. 如果重复行太多
    lines = text.split('\n')
    unique_lines = set(lines)
    if len(lines) > 5 and len(unique_lines) / len(lines) < 0.5:
        return None
    
    return text
```

### 7.2.3 质量评估指标

| 指标 | 方法 | 阈值（参考） |
|------|------|------------|
| 文本长度 | `len(text)` | > 50 字符 |
| 标点比例 | 标点数/总字符 | > 0.5% |
| 数字比例 | 数字数/总字符 | < 50% |
| 重复行比 | 唯一行/总行数 | > 50% |
| 困惑度 | 用小模型打分 | < 阈值（需要实验确定） |
| n-gram 重复率 | 重复 n-gram / 总 n-gram | < 30% |

---

## 7.3 数据去重：避免模型"死记硬背"

> 重复数据会导致模型过拟合到特定文本，生成时出现重复输出。

### 7.3.1 去重策略

| 方法 | 粒度 | 原理 | 优缺点 |
|------|------|------|--------|
| **精确去重** | 文档级 | 哈希比较 | 简单但只去完全相同 |
| **MinHash LSH** | 文档级 | 近似相似度 | 可去近似重复 |
| **n-gram 去重** | 段落级 | 重复 n-gram | 去掉段落级重复 |
| **Suffix Array** | 子串级 | 后缀数组 | 最精确但计算量大 |

### 7.3.2 MinHash 去重实现

```python
"""
MinHash 近似去重
详见本目录下的 data_cleaning.py
"""
import hashlib

def get_ngrams(text: str, n: int = 5) -> set:
    """提取文本的 n-gram 集合"""
    words = text.split()
    return set(tuple(words[i:i+n]) for i in range(len(words) - n + 1))

def minhash_signature(ngrams: set, num_hashes: int = 128) -> list:
    """计算 MinHash 签名"""
    signatures = []
    for i in range(num_hashes):
        min_hash = float('inf')
        for ngram in ngrams:
            # 使用不同的哈希函数
            h = int(hashlib.md5(
                (str(i) + str(ngram)).encode()
            ).hexdigest(), 16)
            min_hash = min(min_hash, h)
        signatures.append(min_hash)
    return signatures

def jaccard_from_minhash(sig1: list, sig2: list) -> float:
    """从 MinHash 签名估算 Jaccard 相似度"""
    return sum(a == b for a, b in zip(sig1, sig2)) / len(sig1)
```

---

## 7.4 Tokenize 与打包：准备模型输入

> 清洗和去重后的文本还不能直接用于训练。需要经过 Tokenize（转换为 Token ID）和打包（组织成固定长度的序列）。

### 7.4.1 Tokenize 流程

```python
"""
批量 Tokenize 文本
"""
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

def tokenize_text(text: str) -> list[int]:
    """将文本转换为 Token ID 序列"""
    return tokenizer.encode(text, add_special_tokens=False)
```

### 7.4.2 序列打包（Packing）

训练时需要固定长度的序列。**打包** 是将多个短文档拼接成固定长度序列的过程：

```
文档1: [Token1, Token2, ..., Token50]
文档2: [Token1, Token2, ..., Token30]
文档3: [Token1, Token2, ..., Token100]

打包后（max_length=128）:
序列1: [Doc1_Tokens | EOS | Doc2_Tokens | EOS | Doc3_Tokens_前48个]
序列2: [Doc3_Tokens_后52个 | EOS | ...]
```

```python
"""
序列打包实现
详见本目录下的 data_packing.py
"""
def pack_sequences(token_ids_list, max_length, eos_token_id):
    """
    将多个文档的 Token 序列打包成固定长度
    
    Args:
        token_ids_list: 多个文档的 Token ID 列表
        max_length: 目标序列长度
        eos_token_id: EOS Token ID
    
    Returns:
        packed: 打包后的序列列表，每个长度 = max_length
    """
    packed = []
    current_sequence = []
    
    for token_ids in token_ids_list:
        # 在文档末尾添加 EOS
        doc_with_eos = token_ids + [eos_token_id]
        
        for token in doc_with_eos:
            current_sequence.append(token)
            
            if len(current_sequence) == max_length:
                packed.append(current_sequence)
                current_sequence = []
    
    # 丢弃最后一个不完整的序列
    return packed
```

### 7.4.3 保存为训练格式

```python
"""
保存为 PyTorch 可直接加载的格式
"""
import torch
import numpy as np

def save_packed_dataset(packed_sequences, output_path):
    """将打包后的数据保存为内存映射文件"""
    data = np.array(packed_sequences, dtype=np.uint16)  # Token ID < 65536
    
    # 保存为 .bin 文件（内存映射，支持大文件）
    data.tofile(output_path)
    
    print(f"保存完成: {output_path}")
    print(f"  序列数: {len(packed_sequences)}")
    print(f"  序列长度: {len(packed_sequences[0])}")
    print(f"  文件大小: {data.nbytes / 1024 / 1024:.1f} MB")
```

---

## 7.5 数据混合策略

### 7.5.1 数据配比

大模型通常混合多种数据源进行训练：

```python
"""
数据混合配比示例
"""
data_mix = {
    "中文网页":     0.30,  # 30%
    "英文网页":     0.25,  # 25%
    "代码":         0.20,  # 20%
    "中文百科":     0.10,  # 10%
    "英文百科":     0.05,  # 5%
    "数学":         0.05,  # 5%
    "对话/论坛":    0.05,  # 5%
}
```

### 7.5.2 采样策略

- **均匀采样**：按原始比例采样，数据量大的来源被采样更多
- **温度采样**：用温度参数调节，提升小数据源的采样概率
- **按比例上采样**：对重要但较少的数据源（如数学、代码）进行上采样

$$P_i' = \frac{P_i^{1/T}}{\sum_j P_j^{1/T}}$$

---

## 7.6 端到端数据处理流水线

```python
"""
完整的数据处理流水线
运行方式: python data_pipeline.py
详见本目录下的 data_pipeline.py
"""
# 完整流程:
# 1. 加载数据
# 2. 清洗
# 3. 去重
# 4. Tokenize
# 5. 打包
# 6. 保存
```

### 流水线流程图

```
┌──────────────────────────────────────────────────┐
│                 数据处理流水线                      │
│                                                    │
│  原始数据 ─→ 清洗 ─→ 去重 ─→ Tokenize ─→ 打包    │
│                                                    │
│  WikiText │     │        │       │          │      │
│  网页文本  │     │  长度   │ MinHash│ BPE    │ 拼接  │
│  代码     │     │  质量   │  LSH  │        │ 定长  │
│          │     │  格式   │       │        │       │
│          ▼     ▼         ▼       ▼        ▼       │
│                                                    │
│  输出: train.bin (内存映射文件)                      │
│  格式: [seq1][seq2][seq3]...                        │
│  每个序列: max_length 个 uint16 Token IDs           │
└──────────────────────────────────────────────────┘
```

---

## 7.7 Mac 上的实践建议

在 Apple M3 Pro (36GB) 上进行预训练实验的数据建议：

| 场景 | 推荐数据量 | Token 数 | 训练时间（估计） |
|------|-----------|---------|----------------|
| 快速实验 | 10MB | ~5M | 几分钟 |
| 小规模预训练 | 100MB | ~50M | 1-2 小时 |
| 认真预训练 | 1GB | ~500M | 半天到一天 |
| 完整实验 | 5-10GB | ~2-5B | 几天 |

> 💡 **推荐策略**：先用小数据集（10MB）调通全流程，确认代码正确后再扩大数据量。

---

## 📝 第7章练习题

1. **动手实践**：运行 `data_loading.py`，从 HuggingFace 加载一个中文数据集
2. **动手实践**：运行 `data_cleaning.py`，对样例文本进行清洗，观察过滤效果
3. **动手实践**：运行 `data_pipeline.py`，完成端到端数据处理，生成可用于训练的 `.bin` 文件
4. **思考题**：为什么需要在文档之间插入 EOS Token？不插入会怎样？
5. **思考题**：数据配比如何影响模型能力？如果想让模型特别擅长写代码，应该怎么调整？
6. **拓展阅读**：
   - [The RefinedWeb Dataset for Falcon LLM](https://arxiv.org/abs/2306.01116) — 数据清洗最佳实践
   - [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) — 数据重复与模型性能
   - [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) — 去重的重要性

### 下一章预告

> 📖 **第8章：预训练实战**
>
> 数据准备就绪！接下来我们将在 Mac 上实际训练一个小型语言模型——配置训练超参、实现训练循环、监控损失曲线、保存 checkpoint。这将是全书第一次完整的模型训练。
