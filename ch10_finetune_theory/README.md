# 第10章 微调方法论

> **本章目标**：理解预训练模型微调的各种方法——从全参数微调到参数高效微调（PEFT），重点掌握 LoRA 和 QLoRA 的原理与实现。

---

## 为什么需要微调？

预训练模型学会了"说话"（语言能力），但还不会"听话"（遵循指令）。微调让模型：
- 理解和遵循人类指令
- 适应特定任务/领域
- 输出更符合期望的格式

## 10.1 全参数微调（Full Fine-Tuning）

更新所有参数：
- **优点**：效果最好
- **缺点**：内存需求与预训练相同，7B 模型需要 ~60GB

## 10.2 LoRA：低秩适配

> **LoRA (Low-Rank Adaptation)** 是目前最流行的参数高效微调方法。

### 核心思想

冻结原始权重 $W$，只训练两个小矩阵 $A$ 和 $B$：

$$W' = W + \Delta W = W + BA$$

其中 $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times d}, r \ll d$

```python
"""
LoRA 实现
运行方式: python lora_demo.py
"""
class LoRALinear(nn.Module):
    def __init__(self, original_layer, rank=16, alpha=32):
        super().__init__()
        self.original = original_layer
        self.original.weight.requires_grad = False
        
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank
    
    def forward(self, x):
        original_output = self.original(x)
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return original_output + lora_output
```

### LoRA 参数效率

| 模型 | 全参数 | LoRA (r=16) | 节省 |
|------|--------|------------|------|
| 7B | 7B | ~20M | 99.7% |
| 13B | 13B | ~40M | 99.7% |
| 70B | 70B | ~160M | 99.8% |

## 10.3 QLoRA：量化 + LoRA

> 在 4-bit 量化的基础模型上应用 LoRA，进一步减少内存：

| 方法 | 7B 模型内存 | 训练参数 |
|------|-----------|---------|
| 全参数微调 | ~60 GB | 7B |
| LoRA | ~16 GB | ~20M |
| **QLoRA** | **~6 GB** | ~20M |

> 💡 QLoRA 让 7B 模型可以在 Mac M3 Pro 36GB 上微调！

## 10.4 其他 PEFT 方法

| 方法 | 原理 | 特点 |
|------|------|------|
| Prefix Tuning | 在输入前添加可学习的前缀 | 不修改模型 |
| Adapter | 在层间插入小型网络 | 推理有额外开销 |
| **LoRA** | 低秩分解权重增量 | 推理可合并，无额外开销 ★ |
| IA³ | 学习缩放向量 | 参数更少 |

---

## 📝 第10章练习题

1. **动手实践**：运行 `lora_demo.py`，理解 LoRA 的参数量和实现
2. **思考题**：LoRA 的秩 $r$ 设为多大合适？太大和太小各有什么问题？
3. **思考题**：为什么 LoRA 通常只应用在注意力层的 Q/V 矩阵上？

### 下一章预告

> 📖 **第11章：指令微调（SFT）实战**
>
> 用 LoRA 在 Mac 上微调 Qwen2.5-0.5B，让它学会遵循指令。
