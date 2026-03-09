# 第12章 人类对齐：RLHF 与 DPO

> **本章目标**：理解如何让大模型的输出更符合人类偏好——从 RLHF 的基本原理到更实用的 DPO 方法，并在 Mac 上实践 DPO 训练。

---

## 为什么需要对齐？

SFT 后的模型会"听话"（遵循指令），但可能：
- 输出有害内容
- 编造事实（幻觉）
- 回答质量不稳定

**对齐（Alignment）** 让模型的输出更安全、更有帮助、更诚实。

## 12.1 RLHF（基于人类反馈的强化学习）

### 三阶段流程

```
阶段1: SFT    → 训练基础模型遵循指令
阶段2: RM     → 训练奖励模型评分
阶段3: PPO    → 用强化学习优化策略模型
```

### 奖励模型

```python
# 偏好数据: (prompt, chosen_response, rejected_response)
# chosen 是人类标注的更好回答，rejected 是较差的回答

# 奖励模型训练目标:
# R(chosen) > R(rejected)
loss = -log(sigmoid(R(chosen) - R(rejected)))
```

## 12.2 DPO（直接偏好优化）

> DPO 直接从偏好数据学习，不需要单独训练奖励模型，更简单高效。

$$\mathcal{L}_{\text{DPO}} = -\log\sigma\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)$$

```python
"""
DPO 训练
运行方式: python dpo_train.py
"""
from trl import DPOTrainer, DPOConfig

# DPO 比 RLHF (PPO) 简单得多:
# 1. 不需要奖励模型
# 2. 不需要强化学习
# 3. 训练稳定性更好
```

## 12.3 RLHF vs DPO 对比

| 特性 | RLHF (PPO) | DPO |
|------|-----------|-----|
| 需要奖励模型 | ✅ | ❌ |
| 训练复杂度 | 高 | 低 |
| 内存需求 | 4个模型 | 2个模型 |
| 训练稳定性 | 较差 | 较好 |
| 效果 | 好 | 接近 RLHF |
| **Mac 可行性** | 困难 | ✅ 可行 |

## 12.4 其他对齐方法

- **ORPO**：不需要参考模型
- **SimPO**：简化的偏好优化
- **KTO**：只需要好/坏标签，不需要成对数据

---

## 📝 第12章练习题

1. **动手实践**：运行 `dpo_train.py`，在 Mac 上用 DPO 对齐模型
2. **思考题**：DPO 中的 β 参数有什么作用？设大和设小各有什么影响？

### 下一章预告

> 📖 **第13章：模型量化与压缩**
