"""
第10章 微调方法论 —— LoRA 实现演示
运行方式: python lora_demo.py

本脚本覆盖:
- LoRA 的核心原理与实现
- 参数量对比（全参数 vs LoRA）
- LoRA 的合并（Merge）操作
- 对不同 rank 的效果分析
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LoRALinear(nn.Module):
    """
    LoRA (Low-Rank Adaptation) 线性层

    核心思想: W' = W + ΔW = W + B @ A
    其中 A ∈ R^{r × d_in}, B ∈ R^{d_out × r}, r ≪ min(d_in, d_out)

    训练时只更新 A 和 B，冻结原始权重 W
    推理时可以合并: W' = W + B @ A，无额外开销
    """

    def __init__(self, original_layer: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.original = original_layer
        self.original.weight.requires_grad = False  # 冻结原始权重
        if self.original.bias is not None:
            self.original.bias.requires_grad = False

        in_features = original_layer.in_features
        out_features = original_layer.out_features

        # LoRA 的两个低秩矩阵
        # A: 用 Kaiming 初始化
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * (1 / math.sqrt(rank)))
        # B: 用零初始化（保证初始时 ΔW = 0）
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # 缩放因子
        self.scaling = alpha / rank
        self.rank = rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始输出
        original_output = self.original(x)
        # LoRA 增量: x @ A^T @ B^T * scaling
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return original_output + lora_output

    def merge(self):
        """将 LoRA 权重合并到原始权重中（推理用）"""
        with torch.no_grad():
            self.original.weight += (self.lora_B @ self.lora_A) * self.scaling
        return self.original

    @property
    def num_trainable_params(self):
        return self.lora_A.numel() + self.lora_B.numel()


def apply_lora_to_model(model: nn.Module, rank: int = 16, alpha: float = 32.0,
                        target_modules: list = None):
    """
    对模型中的指定线性层应用 LoRA

    Args:
        model: 原始模型
        rank: LoRA 秩
        alpha: 缩放系数
        target_modules: 要应用 LoRA 的模块名（如 ["q_proj", "v_proj"]）
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    lora_layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # 检查是否是目标模块
            should_apply = any(target in name for target in target_modules)
            if should_apply:
                lora_layer = LoRALinear(module, rank=rank, alpha=alpha)
                lora_layers[name] = lora_layer

    # 替换模块
    for name, lora_layer in lora_layers.items():
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], lora_layer)

    return lora_layers


def demo_lora_basic():
    """LoRA 基本演示"""
    print("=" * 60)
    print("10.2 LoRA 核心实现")
    print("=" * 60)

    # 创建一个原始线性层
    in_features, out_features = 4096, 4096
    original = nn.Linear(in_features, out_features, bias=False)
    original_params = sum(p.numel() for p in original.parameters())

    print(f"\n  原始线性层: {in_features} × {out_features}")
    print(f"  原始参数量: {original_params:,}")

    # 对比不同 rank 的 LoRA
    print(f"\n  {'Rank':>6} {'LoRA参数量':>14} {'参数比例':>10} {'节省':>10}")
    print("  " + "-" * 45)

    for rank in [4, 8, 16, 32, 64, 128]:
        lora = LoRALinear(nn.Linear(in_features, out_features, bias=False), rank=rank)
        lora_params = lora.num_trainable_params
        ratio = lora_params / original_params * 100
        saving = (1 - lora_params / original_params) * 100
        print(f"  {rank:>6} {lora_params:>14,} {ratio:>9.2f}% {saving:>9.1f}%")

    print(f"\n💡 rank=16 时，LoRA 只需要原始参数的 ~0.8%!")
    print()


def demo_lora_forward():
    """LoRA 前向传播演示"""
    print("=" * 60)
    print("LoRA 前向传播验证")
    print("=" * 60)

    torch.manual_seed(42)
    original = nn.Linear(64, 64, bias=False)
    lora = LoRALinear(original, rank=8, alpha=16)

    x = torch.randn(2, 10, 64)  # [batch, seq_len, dim]

    # 初始时 LoRA 输出 = 原始输出（因为 B 初始化为 0）
    with torch.no_grad():
        original_out = original(x)
        lora_out = lora(x)

    diff = (original_out - lora_out).abs().max().item()
    print(f"\n  初始化时，LoRA 输出与原始输出的差距: {diff:.2e}")
    print(f"  差距为 0，因为 lora_B 初始化为零矩阵 → ΔW = B @ A = 0")

    # 模拟训练（随机更新 A 和 B）
    lora.lora_B.data = torch.randn_like(lora.lora_B) * 0.1
    with torch.no_grad():
        lora_out_after = lora(x)

    diff_after = (original_out - lora_out_after).abs().max().item()
    print(f"\n  训练后（B 不再为零），差距: {diff_after:.4f}")
    print(f"  LoRA 引入了参数增量 ΔW = B @ A")
    print()


def demo_lora_merge():
    """LoRA 权重合并演示"""
    print("=" * 60)
    print("LoRA 权重合并（推理优化）")
    print("=" * 60)

    torch.manual_seed(42)
    original = nn.Linear(64, 64, bias=False)
    lora = LoRALinear(original, rank=8, alpha=16)

    # 模拟训练后的 LoRA 权重
    lora.lora_A.data = torch.randn_like(lora.lora_A) * 0.1
    lora.lora_B.data = torch.randn_like(lora.lora_B) * 0.1

    x = torch.randn(2, 10, 64)

    # 合并前：需要额外的 LoRA 计算
    with torch.no_grad():
        out_before_merge = lora(x)

    # 合并 LoRA 到原始权重
    merged_layer = lora.merge()

    # 合并后：只需要一次矩阵乘法
    with torch.no_grad():
        out_after_merge = merged_layer(x)

    diff = (out_before_merge - out_after_merge).abs().max().item()
    print(f"\n  合并前后输出差异: {diff:.2e}")
    print(f"  差异为 0（数值精度范围内），说明合并正确 ✅")
    print(f"\n💡 合并后推理时无额外计算开销，速度与原始模型相同！")
    print()


def demo_lora_on_model():
    """对完整模型应用 LoRA"""
    print("=" * 60)
    print("对完整模型应用 LoRA")
    print("=" * 60)

    # 模拟一个简单的 Transformer 模型
    class SimpleAttention(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

    class SimpleBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.attention = SimpleAttention(dim)
            self.ffn_gate = nn.Linear(dim, dim * 4, bias=False)
            self.ffn_up = nn.Linear(dim, dim * 4, bias=False)
            self.ffn_down = nn.Linear(dim * 4, dim, bias=False)

    class SimpleModel(nn.Module):
        def __init__(self, dim=512, num_layers=12):
            super().__init__()
            self.blocks = nn.ModuleList([SimpleBlock(dim) for _ in range(num_layers)])

    model = SimpleModel(dim=512, num_layers=12)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n  模型: 12层, dim=512")
    print(f"  总参数量: {total_params:,} ({total_params / 1e6:.1f}M)")

    # 应用 LoRA
    lora_layers = apply_lora_to_model(model, rank=16, target_modules=["q_proj", "v_proj"])

    # 统计可训练参数
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total_params - trainable

    print(f"\n  应用 LoRA 后:")
    print(f"    LoRA 层数: {len(lora_layers)}")
    print(f"    可训练参数: {trainable:,} ({trainable / 1e6:.1f}M)")
    print(f"    冻结参数:   {frozen:,} ({frozen / 1e6:.1f}M)")
    print(f"    可训练比例: {trainable / total_params:.2%}")

    # 模拟大模型的参数量
    print(f"\n  大模型 LoRA 参数量估算 (rank=16):")
    for name, dim, layers in [("7B", 4096, 32), ("13B", 5120, 40), ("70B", 8192, 80)]:
        lora_params = 2 * dim * 16 * 2 * layers  # A+B, rank=16, q_proj+v_proj, layers
        print(f"    {name}: LoRA参数 ~{lora_params / 1e6:.0f}M "
              f"(原始参数的 ~{lora_params / (int(name.replace('B', '')) * 1e9) * 100:.2f}%)")

    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第10章 微调方法论 —— LoRA 实现演示                   ║")
    print("║     理解参数高效微调的核心方法                            ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_lora_basic()
    demo_lora_forward()
    demo_lora_merge()
    demo_lora_on_model()

    print("=" * 60)
    print("✅ LoRA 演示完成！")
    print()
    print("📚 关键要点:")
    print("   1. LoRA 只训练两个小矩阵 A 和 B，参数量减少 99%+")
    print("   2. B 初始化为零，保证初始时不改变原始模型行为")
    print("   3. 推理时可将 LoRA 合并到原始权重，无额外开销")
    print("   4. 通常只对 Q/V 矩阵应用 LoRA，效果最好")
    print()
    print("   下一章: 第11章 SFT 实战（实际用 LoRA 微调 Qwen2.5）")
    print("=" * 60)


if __name__ == "__main__":
    main()
