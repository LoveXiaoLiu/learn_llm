# 附录

## A. Python 与 PyTorch 速查

### A.1 Python 常用语法

```python
# 列表推导式
squares = [x**2 for x in range(10)]

# 字典推导式
word_counts = {word: len(word) for word in ["hello", "world"]}

# f-string 格式化
name, score = "模型A", 0.95
print(f"{name} 的准确率: {score:.2%}")

# dataclass（配置类的推荐写法）
from dataclasses import dataclass

@dataclass
class Config:
    hidden_dim: int = 768
    num_layers: int = 12
```

### A.2 PyTorch 常用操作

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 张量创建
x = torch.randn(2, 3, 4)       # 随机正态分布
y = torch.zeros(2, 3)           # 全零
z = torch.arange(10)            # 0-9

# 形状操作
x.view(2, 12)                   # 重塑
x.reshape(6, 4)                 # 重塑（更安全）
x.permute(0, 2, 1)             # 转置
x.unsqueeze(0)                  # 增加维度
x.squeeze()                     # 去除大小为1的维度

# 常用层
nn.Linear(768, 768)             # 线性层
nn.Embedding(50000, 768)        # 嵌入层
nn.LayerNorm(768)               # 层归一化
nn.Dropout(0.1)                 # Dropout

# 损失函数
F.cross_entropy(logits, labels)  # 交叉熵
F.mse_loss(pred, target)        # 均方误差

# 优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# 设备管理
device = torch.device("mps")   # Apple GPU
model = model.to(device)
x = x.to(device)
```

### A.3 HuggingFace 常用操作

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# 加载模型和 Tokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")

# 生成文本
inputs = tokenizer("Hello", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0]))
```

---

## B. 数学符号速查

| 符号 | 含义 | 上下文 |
|------|------|--------|
| $d$ | 隐藏维度 | hidden_dim |
| $V$ | 词表大小 | vocab_size |
| $L$ | 层数 | num_layers |
| $h$ | 注意力头数 | num_heads |
| $d_k$ | 每个头的维度 | $d / h$ |
| $Q, K, V$ | 查询/键/值 | 注意力机制 |
| $\sigma$ | Sigmoid 函数 | |
| $\text{softmax}$ | 归一化指数 | 注意力权重 |
| $\|\|\cdot\|\|$ | 范数 | 梯度裁剪 |
| $\mathcal{L}$ | 损失函数 | 训练目标 |

---

## C. 常见问题（FAQ）

### C.1 环境问题

**Q: Mac 上 PyTorch MPS 报错怎么办？**
A: 确保 macOS ≥ 13.0，PyTorch ≥ 2.0。某些操作 MPS 暂不支持，会自动回退到 CPU。

**Q: HuggingFace 下载太慢？**
A: 设置镜像 `export HF_ENDPOINT=https://hf-mirror.com`

### C.2 训练问题

**Q: Loss 不下降？**
A: 检查学习率（可能太大/太小）、数据加载是否正确、模型是否正确初始化。

**Q: 显存不够？**
A: 减小 batch_size、使用梯度累积、使用混合精度、使用 QLoRA。

### C.3 推理问题

**Q: Mac 上跑大模型很慢？**
A: 使用量化模型（Q4_K_M），使用 MLX 或 llama.cpp 框架。

---

## D. 推荐资源

### 论文

| 论文 | 年份 | 重要性 |
|------|------|--------|
| Attention Is All You Need | 2017 | ★★★★★ Transformer 原始论文 |
| BERT | 2018 | ★★★★ 预训练范式 |
| GPT-2 / GPT-3 | 2019/2020 | ★★★★★ 大语言模型 |
| LoRA | 2021 | ★★★★ 参数高效微调 |
| LLaMA | 2023 | ★★★★★ 开源大模型 |
| DPO | 2023 | ★★★★ 直接偏好优化 |

### 在线资源

- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — 最好的 Transformer 可视化教程
- [Andrej Karpathy - Let's build GPT](https://youtu.be/kCc8FmEb1nY) — 从零构建 GPT 视频
- [HuggingFace NLP Course](https://huggingface.co/learn/nlp-course) — 官方 NLP 教程
- [LLM Visualization](https://bbycroft.net/llm) — 交互式 LLM 可视化

### 开源项目

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — Mac 上的推理首选
- [MLX](https://github.com/ml-explore/mlx) — Apple 官方 ML 框架
- [Ollama](https://ollama.ai) — 最简单的本地大模型
- [nanoGPT](https://github.com/karpathy/nanoGPT) — 最小的 GPT 实现
