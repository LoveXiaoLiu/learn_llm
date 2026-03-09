# 第8章 预训练实战

> **本章目标**：在 Mac (Apple M3 Pro) 上完成一次完整的语言模型预训练——配置训练超参数、实现训练循环、监控损失曲线、保存和加载 checkpoint。这是全书第一次完整的模型训练体验。

---

## 从理论到实践：训练一个语言模型

前面我们已经：
- ✅ 实现了完整的 Transformer 模型（第6章）
- ✅ 准备了训练数据（第7章）

现在万事俱备，开始训练！

---

## 8.1 训练超参数

### 8.1.1 关键超参数

| 超参数 | 典型值 | 说明 |
|--------|--------|------|
| **学习率 (lr)** | 3e-4 ~ 1e-3 | 小模型可以用较大学习率 |
| **Batch Size** | 4 ~ 64 | 受内存限制 |
| **梯度累积步数** | 1 ~ 16 | 模拟更大的 batch size |
| **训练步数/Epoch** | 取决于数据量 | 小数据集可多次遍历 |
| **Warmup 步数** | 总步数的 5-10% | 稳定初始训练 |
| **权重衰减** | 0.01 ~ 0.1 | 防止过拟合 |
| **梯度裁剪** | 1.0 | 防止梯度爆炸 |
| **序列长度** | 512 ~ 2048 | 受内存限制 |

### 8.1.2 Mac 上的推荐配置

```python
"""
Mac M3 Pro (36GB) 预训练推荐配置
"""
# 小规模实验配置
SMALL_CONFIG = {
    "model_dim": 512,
    "num_layers": 8,
    "num_heads": 8,
    "batch_size": 8,
    "seq_length": 512,
    "learning_rate": 5e-4,
    "total_steps": 5000,
    "warmup_steps": 500,
}

# 中等规模配置
MEDIUM_CONFIG = {
    "model_dim": 768,
    "num_layers": 12,
    "num_heads": 12,
    "batch_size": 4,
    "seq_length": 1024,
    "learning_rate": 3e-4,
    "total_steps": 20000,
    "warmup_steps": 1000,
}
```

---

## 8.2 数据加载器

### 8.2.1 训练数据集

```python
"""
预训练数据集和数据加载器
运行方式: python pretrain.py
详见本目录下的 pretrain.py
"""
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class PretrainDataset(Dataset):
    """
    预训练数据集
    
    从打包好的 .bin 文件加载数据
    每个样本是一个固定长度的 Token 序列
    """
    
    def __init__(self, data_path, seq_length):
        self.data = np.fromfile(data_path, dtype=np.uint16)
        self.seq_length = seq_length
        self.num_samples = len(self.data) // seq_length
        self.data = self.data[:self.num_samples * seq_length]
        self.data = self.data.reshape(self.num_samples, seq_length)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        tokens = torch.tensor(self.data[idx], dtype=torch.long)
        # 输入: tokens[:-1], 目标: tokens[1:]
        x = tokens[:-1]     # 输入序列
        y = tokens[1:]       # 目标序列（右移一位）
        return x, y
```

### 8.2.2 输入和目标的关系

```
序列:    [今天] [天气] [真] [好] [。]
输入 x:  [今天] [天气] [真] [好]
目标 y:  [天气] [真]   [好] [。]

训练目标：给定 x[i]，预测 y[i]
即：给定前面的 Token，预测下一个 Token
```

---

## 8.3 训练循环

### 8.3.1 完整的训练循环

```python
"""
预训练循环核心代码
"""
def train_step(model, batch, optimizer, scaler=None):
    """单步训练"""
    x, y = batch
    
    # 前向传播
    logits, _ = model(x)
    
    # 计算损失
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),  # [batch*seq_len, vocab_size]
        y.view(-1),                        # [batch*seq_len]
    )
    
    # 反向传播
    loss.backward()
    
    # 梯度裁剪
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    # 更新参数
    optimizer.step()
    optimizer.zero_grad()
    
    return loss.item()
```

### 8.3.2 学习率调度

```python
def get_lr(step, total_steps, warmup_steps, max_lr, min_lr=1e-6):
    """Warmup + Cosine Decay 学习率调度"""
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    else:
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
```

### 8.3.3 Checkpoint 保存与加载

```python
def save_checkpoint(model, optimizer, step, loss, path):
    """保存训练检查点"""
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)

def load_checkpoint(path, model, optimizer=None):
    """加载训练检查点"""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['step'], checkpoint['loss']
```

---

## 8.4 训练监控

### 8.4.1 关键指标

| 指标 | 含义 | 正常范围 |
|------|------|---------|
| **训练 Loss** | 交叉熵损失 | 应该持续下降 |
| **困惑度 (PPL)** | exp(loss) | 从几千降到几十 |
| **学习率** | 当前学习率 | warmup 后应下降 |
| **梯度范数** | 参数梯度大小 | 应该保持稳定 |
| **Token/秒** | 训练速度 | Mac 上 ~10K-100K |

### 8.4.2 损失曲线分析

```
正常的训练曲线:
Loss ↑
  |  \
  |   \___
  |       \____
  |            \_______
  |                    \________
  +──────────────────────────────→ Steps
     快速下降    稳定下降     收敛

异常的训练曲线:
Loss ↑                     Loss ↑
  |  ____                    |    /\  /\
  | /    \_/\  ← Loss 震荡    |   /  \/  \  ← Loss 爆炸
  |           \               |  /
  +──────────→               +──→
  原因: lr太大                 原因: 梯度爆炸
```

---

## 8.5 Apple Silicon 优化

### 8.5.1 MPS 后端

```python
"""
Apple Silicon GPU 加速
"""
import torch

# 检查 MPS 是否可用
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("使用 Apple GPU (MPS)")
else:
    device = torch.device("cpu")
    print("使用 CPU")

model = model.to(device)
```

### 8.5.2 混合精度训练

```python
"""
混合精度训练（节省内存，加速计算）
"""
# PyTorch 的 autocast 会自动选择合适的精度
with torch.autocast(device_type='mps', dtype=torch.float16):
    logits, _ = model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
```

### 8.5.3 性能估算

| 模型大小 | 参数量 | Mac M3 Pro Token/s | 训练 100M Token |
|---------|--------|-------------------|----------------|
| Tiny | ~10M | ~50K | ~30 分钟 |
| Small | ~50M | ~20K | ~1.5 小时 |
| Medium | ~150M | ~8K | ~3.5 小时 |
| Base | ~350M | ~3K | ~9 小时 |

---

## 8.6 完整预训练脚本

```python
"""
完整的预训练脚本
运行方式: python pretrain.py

这个脚本可以:
1. 使用第7章生成的数据进行预训练
2. 如果没有数据，自动生成随机数据进行演示
3. 支持 MPS 加速
4. 支持梯度累积
5. 自动保存 checkpoint
"""
```

---

## 📝 第8章练习题

1. **动手实践**：运行 `pretrain.py`，观察损失曲线的下降趋势
2. **动手实践**：尝试修改学习率和 batch size，观察对训练的影响
3. **动手实践**：用第7章的数据处理流水线准备真实数据，然后进行预训练
4. **思考题**：为什么预训练的 loss 通常不会降到 0？最低能到多少？
5. **思考题**：梯度累积是如何模拟大 batch size 的？它有什么局限性？
6. **拓展阅读**：
   - [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — 缩放定律
   - [Chinchilla: Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — 最优训练配置

### 下一章预告

> 📖 **第9章：分布式训练原理（拓展阅读）**
>
> 在单机上训练小模型后，我们来了解工业界如何在多 GPU/多机上训练数十亿参数的大模型——数据并行、模型并行、流水线并行、ZeRO 优化。
