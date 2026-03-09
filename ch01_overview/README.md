# 第1章 大语言模型全景图

> **本章目标**：建立对大语言模型（LLM）的全局认知，理解它从何而来、如何工作、为何强大，以及我们即将踏上的学习旅程。

---

## 1.1 从规则到统计到神经网络：NLP 简史

自然语言处理（NLP）的发展可以粗略划分为三个阶段。理解这段历史，有助于我们理解大模型为什么会以今天的形态出现。

### 1.1.1 规则时代（1950s - 1990s）

早期的 NLP 系统依赖人工编写的规则。语言学家们试图用语法规则和词典来"教"计算机理解语言。

**典型代表**：
- **ELIZA（1966）**：MIT 的 Joseph Weizenbaum 开发的聊天程序，通过模式匹配和模板替换来模拟心理治疗师。它不"理解"语言，只是机械地进行文本替换。
- **专家系统**：基于 if-else 规则的问答系统

**核心问题**：语言太复杂、太灵活，规则永远写不完。一个简单的"他很牛"和"这头牛很壮"，"牛"的含义就完全不同。

```python
# 规则时代的"NLP"——模式匹配
# 这就是 ELIZA 的核心思想
def eliza_respond(user_input: str) -> str:
    """
    ELIZA 风格的简单模式匹配对话
    体验最早期的"人机对话"是怎么实现的
    """
    user_input = user_input.lower().strip()
    
    # 基于关键词的规则匹配
    rules = [
        ("我觉得", "为什么你觉得{rest}？"),
        ("我是", "你为什么说你是{rest}？"),
        ("我不", "为什么你不{rest}？"),
        ("为什么", "你觉得为什么呢？"),
        ("你好", "你好！今天感觉怎么样？"),
    ]
    
    for keyword, response_template in rules:
        if keyword in user_input:
            rest = user_input.split(keyword, 1)[1].strip()
            return response_template.format(rest=rest)
    
    return "能再详细说说吗？"

# 试试看
test_inputs = ["我觉得压力很大", "我是一个程序员", "你好", "今天天气不错"]
for inp in test_inputs:
    print(f"用户: {inp}")
    print(f"ELIZA: {eliza_respond(inp)}")
    print()
```

**运行这段代码**，你会发现它能"对话"，但完全不理解你在说什么。这就是规则时代的局限。

### 1.1.2 统计时代（1990s - 2013）

研究者们开始用概率和统计的方法来处理语言。核心思想是：**从大量文本数据中学习语言的统计规律**。

**核心概念 —— n-gram 语言模型**：

一句话出现的概率 = 每个词在给定前文条件下出现的概率之积。

$$P(w_1, w_2, ..., w_n) = \prod_{i=1}^{n} P(w_i | w_1, ..., w_{i-1})$$

由于计算 $P(w_i | w_1, ..., w_{i-1})$ 需要的数据量太大，n-gram 做了一个简化假设：**一个词的出现只取决于前 n-1 个词**。

- **Bigram（2-gram）**：$P(w_i | w_{i-1})$ — "吃"后面大概率跟"饭"、"菜"
- **Trigram（3-gram）**：$P(w_i | w_{i-2}, w_{i-1})$ — "我想吃"后面大概率跟"饭"

```python
"""
统计时代的语言模型 —— Bigram 模型
从文本中统计词的共现频率，用概率来预测下一个词
"""
from collections import defaultdict, Counter
import random

class BigramLanguageModel:
    """
    Bigram 语言模型
    核心思想：P(下一个词 | 当前词) = count(当前词, 下一个词) / count(当前词)
    """
    
    def __init__(self):
        # bigram_counts[w1][w2] = w1 后面紧跟 w2 的次数
        self.bigram_counts = defaultdict(Counter)
        # 每个词出现的总次数
        self.unigram_counts = Counter()
    
    def train(self, corpus: list[str]):
        """
        训练：统计语料中所有 bigram 的频率
        corpus: 句子列表，每个句子是一个字符串
        """
        for sentence in corpus:
            words = ["<BOS>"] + sentence.split() + ["<EOS>"]  # 添加句首和句尾标记
            for i in range(len(words) - 1):
                self.bigram_counts[words[i]][words[i + 1]] += 1
                self.unigram_counts[words[i]] += 1
    
    def probability(self, word: str, context: str) -> float:
        """计算 P(word | context)"""
        if self.unigram_counts[context] == 0:
            return 0.0
        return self.bigram_counts[context][word] / self.unigram_counts[context]
    
    def generate(self, max_length: int = 20) -> str:
        """基于概率采样，生成文本"""
        words = []
        current = "<BOS>"
        
        for _ in range(max_length):
            # 获取当前词后面所有可能的下一个词及其频率
            next_word_counts = self.bigram_counts[current]
            if not next_word_counts:
                break
            
            # 按概率采样
            candidates = list(next_word_counts.keys())
            weights = list(next_word_counts.values())
            next_word = random.choices(candidates, weights=weights, k=1)[0]
            
            if next_word == "<EOS>":
                break
            words.append(next_word)
            current = next_word
        
        return " ".join(words)
    
    def perplexity(self, sentence: str) -> float:
        """
        计算困惑度（Perplexity）
        困惑度越低，说明模型对这句话越"不惊讶"，即预测能力越强
        PPL = exp(-1/N * sum(log P(w_i | w_{i-1})))
        """
        import math
        words = ["<BOS>"] + sentence.split() + ["<EOS>"]
        log_prob_sum = 0
        n = len(words) - 1
        
        for i in range(1, len(words)):
            prob = self.probability(words[i], words[i - 1])
            if prob == 0:
                return float('inf')  # 遇到未见过的 bigram，困惑度无穷大
            log_prob_sum += math.log(prob)
        
        return math.exp(-log_prob_sum / n)


# ---- 训练和测试 ----
# 构造一个简单的中文语料（用空格分词，模拟分词后的结果）
corpus = [
    "我 喜欢 吃 苹果",
    "我 喜欢 吃 香蕉",
    "他 喜欢 看 电影",
    "她 喜欢 听 音乐",
    "我 不 喜欢 下雨 天",
    "今天 天气 很 好",
    "明天 天气 不 好",
    "我 想 吃 火锅",
    "他 想 看 书",
    "她 想 听 歌",
    "我 今天 很 开心",
    "他 今天 不 开心",
]

model = BigramLanguageModel()
model.train(corpus)

# 查看一些概率
print("=== Bigram 概率 ===")
print(f"P(吃 | 喜欢) = {model.probability('吃', '喜欢'):.3f}")
print(f"P(看 | 喜欢) = {model.probability('看', '喜欢'):.3f}")
print(f"P(听 | 喜欢) = {model.probability('听', '喜欢'):.3f}")
print(f"P(苹果 | 吃) = {model.probability('苹果', '吃'):.3f}")
print()

# 生成一些句子
print("=== 生成文本 ===")
for i in range(5):
    print(f"  生成 {i+1}: {model.generate()}")

# 计算困惑度
print("=== 困惑度（越低越好）===")
print(f"PPL('我 喜欢 吃 苹果') = {model.perplexity('我 喜欢 吃 苹果'):.2f}")
print(f"PPL('我 喜欢 吃 火锅') = {model.perplexity('我 喜欢 吃 火锅'):.2f}")
print(f"PPL('苹果 吃 我 喜欢') = {model.perplexity('苹果 吃 我 喜欢'):.2f}")  # 语序不对，困惑度应更高
```

**关键洞察**：统计方法的致命弱点是 **数据稀疏** 和 **无法建模长距离依赖**。当 n 很大时，n-gram 的组合数呈指数增长，大部分组合在语料中从未出现。

### 1.1.3 神经网络时代（2013 - 2017）

Word2Vec（2013）的出现是 NLP 的分水岭。它证明了一个惊人的发现：**词可以被表示为稠密的向量，而且这些向量具有语义含义**。

$$\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}$$

随后 RNN、LSTM、Seq2Seq+Attention 等模型纷纷登场，NLP 进入深度学习时代。但这些模型仍有明显缺陷：
- RNN/LSTM 无法并行，训练慢
- 长序列中信息容易丢失（梯度消失/爆炸）

### 1.1.4 Transformer 时代（2017 - 至今）

2017 年，Google 发表了论文 **"Attention is All You Need"**，提出了 **Transformer** 架构。这是 NLP 历史上最重要的论文之一。

Transformer 的两大核心创新：
1. **自注意力机制（Self-Attention）**：每个词可以直接"看到"句子中的所有其他词，一步建模长距离依赖
2. **完全并行化**：抛弃了 RNN 的序列结构，可以并行处理所有 Token

从此，三条技术路线分道扬镳：

| 架构 | 代表模型 | 核心特点 | 典型应用 |
|------|---------|---------|---------|
| **Encoder-Only** | BERT | 双向理解 | 文本分类、NER |
| **Decoder-Only** | GPT 系列 | 自回归生成 | 对话、代码生成 |
| **Encoder-Decoder** | T5, BART | 编码+解码 | 翻译、摘要 |

> 📌 **本书重点关注 Decoder-Only 架构**，这是当今所有主流大模型（GPT-4、LLaMA、Qwen、DeepSeek）采用的架构。

---

## 1.2 大模型的核心思想：预测下一个 Token

大语言模型的本质其实非常简单：

> **给定一段已有的文本，预测下一个最可能出现的 Token。**

这被称为 **Next Token Prediction**（下一个 Token 预测）。

### 1.2.1 什么是 Token？

Token 不完全等同于"词"。它是模型处理文本的最小单位。

```python
"""
理解 Token：文本被如何切分？
不同模型的 Tokenizer 切分方式不同
"""

def demonstrate_tokenization():
    """展示 Token 的概念"""
    
    # 方法1：最简单的按字符切分
    text = "Hello World"
    char_tokens = list(text)
    print(f"字符级切分: {char_tokens}")
    print(f"  Token 数: {len(char_tokens)}")
    print()
    
    # 方法2：按空格/词切分
    word_tokens = text.split()
    print(f"词级切分: {word_tokens}")
    print(f"  Token 数: {len(word_tokens)}")
    print()
    
    # 方法3：子词切分（现代 LLM 使用的方式）
    # 这里我们模拟 BPE 的效果
    text_cn = "我喜欢学习大模型"
    print(f"中文文本: '{text_cn}'")
    print(f"  如果按字切分: {list(text_cn)}")
    print(f"  实际 LLM 可能切分为: ['我', '喜欢', '学习', '大', '模型']")
    print(f"  （具体取决于 Tokenizer 的词表）")

demonstrate_tokenization()
```

### 1.2.2 Next Token Prediction 的数学表达

给定已有的 Token 序列 $x_1, x_2, ..., x_{t-1}$，模型需要输出一个概率分布，预测下一个 Token $x_t$ 是词表中哪个词的概率最大：

$$P(x_t | x_1, x_2, ..., x_{t-1}; \theta)$$

其中 $\theta$ 是模型的参数。整个"预训练"过程就是在海量文本上优化这些参数，使模型尽可能准确地预测下一个 Token。

```python
"""
Next Token Prediction 的直觉理解
"""

def next_token_prediction_demo():
    """
    模拟 LLM 的核心工作原理：
    输入一段文本，输出下一个 Token 的概率分布
    """
    # 假设我们的模型已经学会了中文
    # 输入: "今天天气真"
    # 模型输出每个可能的下一个 Token 的概率：
    
    input_text = "今天天气真"
    
    next_token_probs = {
        "好":   0.45,  # 最高概率
        "不":   0.20,  # "真不好"
        "的":   0.10,  # "真的..."
        "热":   0.08,
        "冷":   0.05,
        "棒":   0.04,  # "真棒"
        "差":   0.03,
        "...":  0.05,  # 其他所有 Token 共享剩余概率
    }
    
    print(f"输入文本: '{input_text}'")
    print(f"模型预测下一个 Token 的概率分布:")
    print("-" * 35)
    for token, prob in sorted(next_token_probs.items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 50)
        print(f"  '{token}': {prob:.2f} {bar}")
    
    print()
    print("💡 关键理解:")
    print("  1. 模型输出的是整个词表上的概率分布")
    print("  2. 选择哪个 Token 取决于解码策略（贪心/采样/Top-K/Top-P）")
    print("  3. 生成文本 = 反复执行这个过程（自回归）")

next_token_prediction_demo()
```

### 1.2.3 为什么 "预测下一个词" 能产生智能？

这是一个深刻的问题。表面上看，预测下一个词只是一个简单的统计任务，但随着模型规模的增大和训练数据的丰富，模型被迫学会：

1. **语法规则** — 为了正确预测，必须理解语法
2. **事实知识** — "法国的首都是__"，必须知道答案是"巴黎"
3. **推理能力** — "如果 A > B，B > C，那么 A __ C"，必须推理出 ">"
4. **编程能力** — 预测代码的下一行需要理解编程逻辑
5. **情感理解** — 在不同语境下选择不同的表达

> 🧠 **Ilya Sutskever**（OpenAI 联合创始人）的观点："预测下一个 Token 本质上就是在压缩世界的信息。一个足够好的预测器，必须理解产生这些文本的底层现实。"

---

## 1.3 GPT / LLaMA / Qwen 等主流架构概览

现在让我们认识一下当今最重要的大模型家族：

### 1.3.1 GPT 系列（OpenAI）

| 模型 | 发布时间 | 参数量 | 关键创新 |
|------|---------|--------|---------|
| GPT-1 | 2018.06 | 117M | 首次证明"预训练+微调"范式的有效性 |
| GPT-2 | 2019.02 | 1.5B | 证明了规模扩大带来质的飞跃，"太危险不敢开源" |
| GPT-3 | 2020.05 | 175B | In-Context Learning（上下文学习），Few-Shot 能力涌现 |
| GPT-3.5/ChatGPT | 2022.11 | ~175B | RLHF 对齐技术，引爆全球 AI 热潮 |
| GPT-4 | 2023.03 | 未公开 | 多模态，推理能力大幅提升 |
| GPT-4o | 2024.05 | 未公开 | 原生多模态（文本+图像+音频） |

### 1.3.2 LLaMA 系列（Meta）

Meta 的 LLaMA 系列是开源大模型的标杆：

| 模型 | 发布时间 | 参数量 | 关键特点 |
|------|---------|--------|---------|
| LLaMA 1 | 2023.02 | 7B/13B/33B/65B | 开源引爆了社区热情 |
| LLaMA 2 | 2023.07 | 7B/13B/70B | 更长上下文（4K），GQA 注意力 |
| LLaMA 3 | 2024.04 | 8B/70B | 更好的 Tokenizer，128K 上下文 |
| LLaMA 3.1 | 2024.07 | 8B/70B/405B | 首个开源的 400B+ 模型 |

**LLaMA 的技术贡献**（我们在后续章节会逐一实现）：
- **RoPE**（旋转位置编码）→ 第4章
- **GQA**（分组查询注意力）→ 第5章
- **RMSNorm**（均方根归一化）→ 第6章
- **SwiGLU**（激活函数）→ 第6章

### 1.3.3 Qwen 系列（阿里通义）

Qwen 是当前中文能力最强的开源模型之一，也是我们后续微调实战的首选：

| 模型 | 参数量 | 上下文 | 特点 |
|------|--------|--------|------|
| Qwen2.5 | 0.5B/1.5B/3B/7B/14B/32B/72B | 128K | 中英文能力均衡，工具调用强 |
| Qwen2.5-Coder | 同上 | 128K | 代码能力突出 |
| QwQ | 32B | 128K | 推理增强，类似 o1 |

### 1.3.4 DeepSeek 系列（深度求索）

| 模型 | 参数量 | 关键创新 |
|------|--------|---------|
| DeepSeek-V2 | 236B (21B 激活) | MLA（多头潜在注意力），大幅降低推理成本 |
| DeepSeek-V3 | 671B (37B 激活) | MoE 架构，训练成本仅 $5.5M |
| DeepSeek-R1 | 671B (37B 激活) | 强化学习驱动的推理能力，思维链 |

### 1.3.5 其他重要模型

- **Mistral/Mixtral**（法国 Mistral AI）：高效的 MoE 架构
- **Claude**（Anthropic）：RLHF 对齐标杆
- **Gemini**（Google）：原生多模态
- **GLM-4**（智谱 AI）：中文能力优秀

```python
"""
动手体验：用 HuggingFace 查看模型信息
了解不同模型的架构差异
"""

def compare_model_architectures():
    """
    对比主流模型的架构配置
    （这些信息来自各模型的 config.json）
    """
    models = {
        "GPT-2 (124M)": {
            "隐藏维度": 768,
            "注意力头数": 12,
            "层数": 12,
            "词表大小": 50257,
            "最大长度": 1024,
            "位置编码": "绝对位置编码",
            "归一化": "LayerNorm (Post-Norm)",
            "激活函数": "GELU",
            "注意力类型": "MHA",
        },
        "LLaMA-2-7B": {
            "隐藏维度": 4096,
            "注意力头数": 32,
            "层数": 32,
            "词表大小": 32000,
            "最大长度": 4096,
            "位置编码": "RoPE",
            "归一化": "RMSNorm (Pre-Norm)",
            "激活函数": "SwiGLU",
            "注意力类型": "GQA (KV头=32)",
        },
        "Qwen2.5-7B": {
            "隐藏维度": 3584,
            "注意力头数": 28,
            "层数": 28,
            "词表大小": 152064,
            "最大长度": 131072,
            "位置编码": "RoPE",
            "归一化": "RMSNorm (Pre-Norm)",
            "激活函数": "SwiGLU",
            "注意力类型": "GQA (KV头=4)",
        },
    }
    
    print("=" * 70)
    print("主流大模型架构对比")
    print("=" * 70)
    
    # 获取所有配置项
    keys = list(models["GPT-2 (124M)"].keys())
    
    # 打印表头
    header = f"{'配置项':<20}"
    for model_name in models:
        header += f"{model_name:<20}"
    print(header)
    print("-" * 70)
    
    # 打印每行
    for key in keys:
        row = f"{key:<20}"
        for model_name in models:
            value = str(models[model_name][key])
            row += f"{value:<20}"
        print(row)
    
    print()
    print("💡 关键观察:")
    print("  1. 现代模型都采用 RoPE 替代了绝对位置编码")
    print("  2. RMSNorm + Pre-Norm 成为标准配置")
    print("  3. SwiGLU 激活函数替代了 GELU")
    print("  4. GQA 替代了标准 MHA，减少 KV Cache 开销")
    print("  5. 词表大小越来越大（更好的多语言支持）")
    print("  6. 上下文窗口从 1K 扩展到 128K+")

compare_model_architectures()
```

---

## 1.4 大模型的能力涌现与规模定律（Scaling Law）

### 1.4.1 Scaling Law（规模定律）

2020 年 OpenAI 发表了一篇影响深远的论文，发现了大模型训练中的 **幂律关系**：

$$L(N, D, C) \propto N^{-\alpha_N} + D^{-\alpha_D} + C^{-\alpha_C}$$

其中：
- $L$ — 模型的损失值（Loss）
- $N$ — 模型参数量
- $D$ — 训练数据量（Token 数）
- $C$ — 计算量（FLOPs）

**核心发现**：
1. 模型越大、数据越多、训练越久，损失越低（性能越好）
2. 三者存在最优配比关系，单独增加某一个会遇到瓶颈
3. 性能提升是 **平滑且可预测** 的

```python
"""
可视化 Scaling Law
展示参数量与模型性能的幂律关系
"""
import math

def visualize_scaling_law():
    """
    模拟 Scaling Law 的效果
    实际数据来自 Kaplan et al., 2020
    """
    # 模拟不同参数量下的损失值（简化的幂律关系）
    param_counts = [1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12]  # 1M 到 1T
    alpha = 0.076  # 幂律指数（来自论文）
    
    losses = [3.5 * (n ** (-alpha)) for n in param_counts]
    
    print("=" * 55)
    print("Scaling Law: 参数量 vs 损失值")
    print("=" * 55)
    
    param_labels = ["1M", "10M", "100M", "1B", "10B", "100B", "1T"]
    
    for label, loss in zip(param_labels, losses):
        bar_len = int((3.0 - loss) * 80)  # 反向映射，损失越低柱越长
        bar = "█" * max(bar_len, 1)
        print(f"  {label:>5} 参数 | Loss={loss:.4f} | {bar}")
    
    print()
    print("💡 关键理解:")
    print("  1. 参数量每增加 10 倍，Loss 平滑下降")
    print("  2. 但下降速度越来越慢（对数关系）")
    print("  3. 这就是为什么大公司要训练越来越大的模型")
    print("  4. 同时也解释了为什么 7B 模型对大多数任务已经足够好")

visualize_scaling_law()
```

### 1.4.2 能力涌现（Emergent Abilities）

当模型规模超过某个阈值时，会突然出现一些小模型完全不具备的能力：

| 能力 | 出现阈值（约） | 说明 |
|------|--------------|------|
| 少样本学习（Few-Shot） | ~10B | 仅通过几个示例就能学会新任务 |
| 思维链推理（CoT） | ~60B | "让我们一步一步思考" |
| 代码生成 | ~10B | 根据自然语言描述编写代码 |
| 数学推理 | ~30B | 多步数学推理 |
| 指令遵循 | ~10B | 理解并遵循复杂指令 |

> ⚠️ **注意**：关于"涌现能力"是否真的存在，学术界有争议。有研究认为，这可能只是评测指标选择导致的"阶梯效应"，实际能力提升是连续的。但从实用角度看，大模型确实在超过一定规模后表现出质的飞跃。

---

## 1.5 本书的技术路线图

经过前面的介绍，你应该对大模型有了一个全局认知。接下来的章节，我们将按照以下路线图，在你的 Mac 上一步步实践：

```
第1章  ← 你在这里！全景认知
  ↓
第2章  环境搭建（让 MPS/MLX 跑起来）
  ↓
第3章  数学基础（为后续推导打基础）
  ↓
第4章  Tokenizer（文本如何变成数字）
  ↓
第5章  注意力机制（Transformer 的灵魂）  ★ 核心
  ↓
第6章  完整 Transformer（组装所有零件）
  ↓
第7章  预训练数据（喂给模型的"食物"）
  ↓
第8章  预训练实战（从零训练小模型）  ★ 核心
  ↓
第9章  分布式训练（了解工业级方案）
  ↓
第10章 微调理论（LoRA 的数学原理）
  ↓
第11章 微调实战（LoRA 微调 7B 模型）  ★ 核心
  ↓
第12章 人类对齐（RLHF / DPO）
  ↓
第13章 推理优化（KV Cache / 量化）
  ↓
第14章 推理部署（Ollama / MLX）  ★ 核心
  ↓
第15章 RAG 应用
  ↓
第16章 Agent 应用
  ↓
第17章 评估与安全
```

### 我们在第1章学到了什么？

1. **NLP 发展史**：从规则→统计→神经网络→Transformer，每次范式转换都带来质的飞跃
2. **大模型核心思想**：预测下一个 Token（Next Token Prediction），简单到令人难以置信，但正是这个简单的目标驱动模型学会了语言的一切
3. **主流模型家族**：GPT、LLaMA、Qwen、DeepSeek 等，以及它们的关键技术创新
4. **Scaling Law**：模型性能与规模的幂律关系，以及能力涌现现象
5. **学习路线图**：接下来 17 章的全景规划

### 下一章预告

> 📖 **第2章：环境搭建 — 让你的 Mac 成为 AI 工作站**
> 
> 我们将配置 Python 环境、验证 MPS 加速、安装 MLX 框架，并运行第一个大模型推理示例。完成本章后，你的开发环境就完全就绪了。

---

## 📝 第1章练习题

1. **动手实践**：运行本章的 ELIZA 和 Bigram 代码，观察它们的局限性
2. **思考题**：为什么 Decoder-Only 架构成为了大模型的主流，而不是 Encoder-Only 或 Encoder-Decoder？
3. **查阅资料**：去 HuggingFace 上找到 Qwen2.5-7B 的 `config.json`，看看它的具体配置（隐藏维度、层数、注意力头数等）
4. **拓展阅读**：
   - [Attention is All You Need](https://arxiv.org/abs/1706.03762) — Transformer 原始论文
   - [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Scaling Law 论文
   - [Andrej Karpathy: Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) — 强烈推荐
