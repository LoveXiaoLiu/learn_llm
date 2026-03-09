"""
第3章 数学基础速览 —— 微积分与优化篇
运行方式: python optimization_basics.py

本脚本覆盖:
- 自动微分与梯度计算
- 链式法则与反向传播
- 梯度下降与优化器对比（SGD / Momentum / Adam）
- 学习率调度（Warmup + Cosine Decay）
- 残差连接与梯度流
- LayerNorm vs RMSNorm
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def autograd_demo():
    """3.3.1 导数与梯度"""
    print("=" * 60)
    print("3.3.1 PyTorch 自动微分：梯度计算就是这么简单")
    print("=" * 60)

    # 单变量函数的导数
    x = torch.tensor(2.0, requires_grad=True)
    y = x**2 + 3*x + 1  # f(x) = x² + 3x + 1

    y.backward()

    print(f"\n--- 单变量函数 ---")
    print(f"f(x) = x² + 3x + 1")
    print(f"f(2) = {y.item():.1f}")
    print(f"f'(x) = 2x + 3")
    print(f"f'(2) = {x.grad.item():.1f}  （PyTorch 自动计算）")
    print(f"手动验证: 2×2 + 3 = {2*2+3}")

    # 多参数梯度：模拟一个简单的线性层
    print(f"\n--- 多参数梯度（模拟线性层训练）---")
    w = torch.tensor(0.5, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    x_data = torch.tensor([1.0, 2.0, 3.0])
    y_true = torch.tensor([2.0, 4.0, 6.0])  # 真实规律: y = 2x

    # 前向传播
    y_pred = w * x_data + b
    loss = ((y_pred - y_true) ** 2).mean()  # MSE 损失

    # 反向传播
    loss.backward()

    print(f"当前参数: w={w.item():.2f}, b={b.item():.2f}")
    print(f"预测: {[f'{v:.2f}' for v in y_pred.tolist()]}")
    print(f"真实: {[f'{v:.2f}' for v in y_true.tolist()]}")
    print(f"MSE 损失: {loss.item():.4f}")
    print(f"∂Loss/∂w = {w.grad.item():.4f}  （负值 → w 应该增大）")
    print(f"∂Loss/∂b = {b.grad.item():.4f}")
    print(f"\n💡 PyTorch 的 autograd 引擎会追踪所有计算，自动完成反向传播！")
    print()


def backpropagation_demo():
    """3.3.2 链式法则与反向传播"""
    print("=" * 60)
    print("3.3.2 反向传播：链式法则的自动化")
    print("=" * 60)

    torch.manual_seed(42)

    # 构建一个简单的 2 层网络
    x = torch.tensor([[1.0, 2.0]])
    y_true = torch.tensor([[1.0]])

    W1 = torch.randn(2, 3, requires_grad=True)
    W2 = torch.randn(3, 1, requires_grad=True)

    # 前向传播
    h = torch.relu(x @ W1)       # 第一层 + ReLU
    y_pred = h @ W2               # 第二层
    loss = ((y_pred - y_true) ** 2).mean()

    print(f"\n前向传播:")
    print(f"  x {x.shape} → h = ReLU(x @ W1) {h.shape} → y = h @ W2 {y_pred.shape}")
    print(f"  预测: {y_pred.item():.4f}, 真实: {y_true.item():.4f}")
    print(f"  损失: {loss.item():.4f}")

    # 反向传播
    loss.backward()

    print(f"\n反向传播（链式法则自动计算）:")
    print(f"  W2 梯度范数: {W2.grad.norm().item():.4f}")
    print(f"  W1 梯度范数: {W1.grad.norm().item():.4f}")

    print(f"\n前向: x → [W1] → h → [W2] → y → Loss")
    print(f"反向: x ← [∂L/∂W1] ← h ← [∂L/∂W2] ← y ← ∂L/∂y")
    print(f"\n💡 无论模型有多少层（LLaMA-7B 有 32 层），PyTorch 都能自动反向传播")
    print()


def optimizer_comparison():
    """3.3.3 梯度下降与优化器"""
    print("=" * 60)
    print("3.3.3 优化器对比：SGD vs Momentum vs Adam")
    print("=" * 60)

    print(f"\n目标: 最小化 f(x, y) = (x-3)² + (y+2)², 最优解: (3, -2)")
    print()

    optimizers_config = [
        ("SGD (lr=0.1)", torch.optim.SGD, {"lr": 0.1}),
        ("SGD+Momentum (lr=0.1, m=0.9)", torch.optim.SGD, {"lr": 0.1, "momentum": 0.9}),
        ("Adam (lr=0.1)", torch.optim.Adam, {"lr": 0.1}),
        ("Adam (lr=0.01)", torch.optim.Adam, {"lr": 0.01}),
        ("AdamW (lr=0.1)", torch.optim.AdamW, {"lr": 0.1}),
    ]

    print(f"{'优化器':<30} {'最终x':>8} {'最终y':>8} {'f(x,y)':>10} {'收敛步数':>8}")
    print("-" * 70)

    for name, opt_class, kwargs in optimizers_config:
        x = torch.tensor([0.0], requires_grad=True)
        y = torch.tensor([0.0], requires_grad=True)
        optimizer = opt_class([x, y], **kwargs)

        converged_step = 50
        for step in range(50):
            optimizer.zero_grad()
            loss = (x - 3) ** 2 + (y + 2) ** 2
            loss.backward()
            optimizer.step()

            if loss.item() < 0.001 and converged_step == 50:
                converged_step = step + 1

        final_loss = (x.item() - 3) ** 2 + (y.item() + 2) ** 2
        print(f"  {name:<28} {x.item():>8.4f} {y.item():>8.4f} {final_loss:>10.6f} {converged_step:>8}")

    print(f"\n💡 Adam/AdamW 是训练大模型的标准选择:")
    print(f"  - 自适应学习率: 不同参数使用不同的有效学习率")
    print(f"  - 动量项: 加速收敛，减少震荡")
    print(f"  - AdamW 在 Adam 基础上加了权重衰减（正则化），是目前首选")
    print()


def lr_schedule_demo():
    """3.3.4 学习率调度"""
    print("=" * 60)
    print("3.3.4 学习率调度：Warmup + Cosine Decay")
    print("=" * 60)

    def cosine_lr_schedule(step, total_steps, warmup_steps, max_lr, min_lr=0):
        if step < warmup_steps:
            return max_lr * step / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))

    total_steps = 10000
    warmup_steps = 500
    max_lr = 3e-4
    min_lr = 1e-5

    print(f"\n配置: total_steps={total_steps}, warmup={warmup_steps}")
    print(f"       max_lr={max_lr}, min_lr={min_lr}")

    # 采样关键点
    key_steps = [0, 100, 250, 500, 1000, 2000, 3000, 5000, 7000, 9000, 10000]
    print(f"\n{'步数':>6}  {'阶段':>8}  {'学习率':>12}  可视化")
    print("-" * 60)

    for step in key_steps:
        lr = cosine_lr_schedule(step, total_steps, warmup_steps, max_lr, min_lr)
        phase = "warmup" if step < warmup_steps else "decay"
        bar = "█" * int(lr / max_lr * 40)
        print(f"  {step:>5}  {phase:>8}  {lr:>12.6f}  {bar}")

    # ASCII 艺术展示学习率曲线
    print(f"\n学习率变化曲线:")
    print(f"  lr")
    print(f"  ↑")
    rows = 8
    cols = 50
    for row in range(rows, -1, -1):
        threshold = max_lr * row / rows
        line = "  │"
        for col in range(cols):
            step = int(col / cols * total_steps)
            lr = cosine_lr_schedule(step, total_steps, warmup_steps, max_lr, min_lr)
            if abs(lr - threshold) < max_lr / rows / 2:
                line += "█"
            elif lr > threshold:
                line += " "
            else:
                line += " "
        print(line)
    print(f"  └{'─' * cols}→ steps")
    print(f"   0{' ' * (warmup_steps * cols // total_steps - 1)}↑{' ' * (cols - warmup_steps * cols // total_steps - 3)}{total_steps}")
    print(f"   {' ' * (warmup_steps * cols // total_steps)}warmup结束")

    print(f"\n💡 LLaMA 训练配置: warmup=2000步, max_lr=3e-4, cosine decay")
    print(f"💡 第 8 章预训练实战中会直接使用这个调度策略")
    print()


def residual_connection_demo():
    """3.3.5 梯度消失与残差连接"""
    print("=" * 60)
    print("3.3.5 残差连接：深层网络的梯度救星")
    print("=" * 60)

    torch.manual_seed(42)
    depth = 50
    hidden_dim = 64

    print(f"\n实验: {depth} 层深度网络，对比有/无残差连接的梯度传播")

    # 无残差连接
    x1 = torch.randn(1, hidden_dim, requires_grad=True)
    h = x1
    for _ in range(depth):
        W = torch.randn(hidden_dim, hidden_dim) * 0.01
        h = torch.tanh(h @ W)
    loss1 = h.sum()
    loss1.backward()
    grad_no_res = x1.grad.norm().item()

    # 有残差连接
    x2 = torch.randn(1, hidden_dim, requires_grad=True)
    h = x2
    for _ in range(depth):
        W = torch.randn(hidden_dim, hidden_dim) * 0.01
        h = h + torch.tanh(h @ W)  # y = f(x) + x
    loss2 = h.sum()
    loss2.backward()
    grad_res = x2.grad.norm().item()

    print(f"\n{'方式':<20} {'梯度范数':>15} 状态")
    print("-" * 55)
    print(f"  {'无残差连接':<18} {grad_no_res:>15.2e} {'← 梯度消失！' if grad_no_res < 1e-5 else ''}")
    print(f"  {'有残差连接':<18} {grad_res:>15.2e} {'← 梯度正常传播 ✅' if grad_res > 1e-2 else ''}")

    if grad_no_res > 0:
        print(f"\n  差异: {grad_res / grad_no_res:.1f} 倍")

    print(f"\n残差连接的数学原理:")
    print(f"  y = f(x) + x")
    print(f"  ∂y/∂x = ∂f(x)/∂x + 1")
    print(f"  → 即使 ∂f/∂x 很小，梯度至少有 1（来自跳跃连接）")

    print(f"\n💡 LLaMA-7B 有 32 层、LLaMA-70B 有 80 层")
    print(f"💡 没有残差连接，这些深层模型根本无法训练！")
    print()


def normalization_demo():
    """3.3.6 归一化（LayerNorm vs RMSNorm）"""
    print("=" * 60)
    print("3.3.6 归一化：LayerNorm vs RMSNorm")
    print("=" * 60)

    class RMSNorm(nn.Module):
        """手写 RMSNorm（LLaMA/Qwen 使用的归一化方式）"""
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
            return x / rms * self.weight

    hidden_dim = 8
    x = torch.tensor([[10.0, -5.0, 3.0, 0.0, 7.0, -2.0, 1.0, 8.0]])

    layer_norm = nn.LayerNorm(hidden_dim)
    rms_norm = RMSNorm(hidden_dim)

    out_ln = layer_norm(x)
    out_rms = rms_norm(x)

    print(f"\n输入: {x[0].tolist()}")
    print(f"  均值: {x.mean().item():.2f}, 标准差: {x.std().item():.2f}")

    print(f"\nLayerNorm 输出: {[f'{v:.3f}' for v in out_ln[0].tolist()]}")
    print(f"  公式: (x - mean) / sqrt(var + eps) * γ + β")
    print(f"  需要计算: 均值、方差、减均值、除标准差、缩放、偏移")

    print(f"\nRMSNorm 输出:   {[f'{v:.3f}' for v in out_rms[0].tolist()]}")
    print(f"  公式: x / sqrt(mean(x²) + eps) * γ")
    print(f"  需要计算: 均方根、除以 RMS、缩放")

    # 计算量对比
    print(f"\n--- 计算量对比 ---")
    print(f"  LayerNorm: 需要 2 次 reduce（均值+方差）+ 减均值 + 缩放 + 偏移")
    print(f"  RMSNorm:   需要 1 次 reduce（均方根）+ 缩放")
    print(f"  → RMSNorm 少了约 30% 的计算量，效果几乎无损")

    # Pre-Norm vs Post-Norm
    print(f"\n--- Pre-Norm vs Post-Norm ---")
    print(f"  Post-Norm (GPT-2): output = Norm(x + Attention(x))")
    print(f"  Pre-Norm  (LLaMA): output = x + Attention(Norm(x))")
    print(f"  → Pre-Norm 训练更稳定，已成为现代大模型的标准")

    print(f"\n💡 现代大模型标配: RMSNorm + Pre-Norm")
    print(f"💡 第 6 章构建 Transformer 时会手写 RMSNorm")
    print()


def main():
    """运行所有优化相关示例"""
    print("╔══════════════════════════════════════════════════════╗")
    print("║     第3章 数学基础速览 —— 微积分与优化篇              ║")
    print("║     模型如何从数据中学习？梯度下降是核心              ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    autograd_demo()
    backpropagation_demo()
    optimizer_comparison()
    lr_schedule_demo()
    residual_connection_demo()
    normalization_demo()

    print("=" * 60)
    print("✅ 微积分与优化基础演示完成！")
    print()
    print("📚 第3章所有代码已运行完毕")
    print("   math_basics.py        → 线性代数")
    print("   probability_basics.py → 概率与信息论")
    print("   optimization_basics.py → 微积分与优化")
    print()
    print("   下一章: 第4章 词嵌入与 Tokenizer")
    print("=" * 60)


if __name__ == "__main__":
    main()
