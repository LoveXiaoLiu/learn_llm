"""
第3章 数学基础速览 —— 概率与信息论篇
运行方式: python probability_basics.py

本脚本覆盖:
- 自回归生成的概率计算
- Softmax 函数与温度参数
- 交叉熵损失函数
- 困惑度（Perplexity）
- KL 散度
"""

import torch
import torch.nn.functional as F
import math


def autoregressive_probability():
    """3.2.1 自回归生成的概率计算"""
    print("=" * 60)
    print("3.2.1 概率分布与条件概率")
    print("=" * 60)

    vocab = ["我", "喜欢", "吃", "苹果", "学习", "编程"]

    # 模拟模型输出的条件概率
    p_given_我 = torch.tensor([0.0, 0.40, 0.05, 0.01, 0.35, 0.19])
    p_given_我喜欢 = torch.tensor([0.0, 0.0, 0.35, 0.05, 0.30, 0.30])
    p_given_我喜欢吃 = torch.tensor([0.0, 0.0, 0.0, 0.70, 0.0, 0.30])

    print(f"\n自回归生成过程（逐步预测下一个 Token）:")
    print(f"\nStep 1: 输入 '<BOS>'，预测第一个词 '我'（假设已确定）")

    print(f"\nStep 2: P(token | '我'):")
    for v, p in zip(vocab, p_given_我):
        if p > 0:
            bar = "█" * int(p * 40)
            print(f"  '{v}': {p:.2f} {bar}")

    print(f"\nStep 3: P(token | '我 喜欢'):")
    for v, p in zip(vocab, p_given_我喜欢):
        if p > 0:
            bar = "█" * int(p * 40)
            print(f"  '{v}': {p:.2f} {bar}")

    print(f"\nStep 4: P(token | '我 喜欢 吃'):")
    for v, p in zip(vocab, p_given_我喜欢吃):
        if p > 0:
            bar = "█" * int(p * 40)
            print(f"  '{v}': {p:.2f} {bar}")

    # 计算联合概率
    p_sequence = p_given_我[1] * p_given_我喜欢[2] * p_given_我喜欢吃[3]
    print(f"\n链式法则计算联合概率:")
    print(f"P('我 喜欢 吃 苹果')")
    print(f"= P('喜欢'|'我') × P('吃'|'我 喜欢') × P('苹果'|'我 喜欢 吃')")
    print(f"= {p_given_我[1]:.2f} × {p_given_我喜欢[2]:.2f} × {p_given_我喜欢吃[3]:.2f}")
    print(f"= {p_sequence:.4f}")
    print(f"\n💡 这就是大模型生成文本的核心：逐步预测，每步选择一个 Token")
    print()


def softmax_demo():
    """3.2.2 Softmax：从 logits 到概率"""
    print("=" * 60)
    print("3.2.2 Softmax：从 logits 到概率分布")
    print("=" * 60)

    logits = torch.tensor([2.0, 1.0, 0.5, 3.0, -1.0, 0.0])
    vocab = ["我", "喜欢", "吃", "苹果", "学习", "编程"]

    # 手动实现 Softmax（数值稳定版）
    def softmax_manual(z):
        z_shifted = z - z.max()  # 减去最大值防止 exp 溢出
        exp_z = torch.exp(z_shifted)
        return exp_z / exp_z.sum()

    probs_manual = softmax_manual(logits)
    probs_pytorch = F.softmax(logits, dim=-1)

    print(f"\n模型输出的原始 logits → Softmax → 概率分布:")
    print(f"\n{'Token':<8} {'logit':>8} {'概率':>10}")
    print("-" * 30)
    for v, l, p in zip(vocab, logits, probs_pytorch):
        bar = "█" * int(p * 40)
        print(f"  {v:<6} {l:>8.2f} {p:>10.4f} {bar}")
    print(f"  {'概率之和':>14} {probs_pytorch.sum():>10.4f}")

    # 验证手动实现和 PyTorch 实现一致
    assert torch.allclose(probs_manual, probs_pytorch, atol=1e-6), "手动实现与 PyTorch 不一致！"
    print(f"\n✅ 手动实现与 PyTorch 实现结果一致")

    # 温度参数
    print(f"\n--- 温度（Temperature）对 Softmax 的影响 ---")
    print(f"{'温度T':<8} {'最大概率':>10} {'熵(不确定性)':>14}  效果")
    print("-" * 55)

    for temp in [0.1, 0.5, 1.0, 2.0, 5.0]:
        probs = F.softmax(logits / temp, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-9)).sum()
        top_prob = probs.max().item()
        effect = "很确定（接近贪心）" if temp < 0.5 else "较确定" if temp < 1 else "标准" if temp == 1 else "较随机" if temp < 3 else "很随机（接近均匀）"
        print(f"  T={temp:<5} {top_prob:>10.4f} {entropy:>14.4f}  ← {effect}")

    print(f"\n💡 温度越低 → 分布越尖锐 → 输出越确定（创意低）")
    print(f"💡 温度越高 → 分布越平坦 → 输出越随机（创意高）")
    print(f"💡 ChatGPT 的 temperature 参数就是控制这个")
    print()


def cross_entropy_demo():
    """3.2.3 交叉熵损失：训练大模型的'指南针'"""
    print("=" * 60)
    print("3.2.3 交叉熵损失：大模型训练的目标函数")
    print("=" * 60)

    vocab = ["我", "喜欢", "吃", "苹果", "学习", "编程"]
    target = torch.tensor(3)  # 正确答案是 "苹果"（索引 3）

    # 场景1：好的预测
    logits_good = torch.tensor([0.1, 0.2, 0.5, 5.0, -1.0, 0.1])
    # 场景2：差的预测
    logits_bad = torch.tensor([3.0, 2.0, 1.0, -2.0, 0.5, 1.5])

    probs_good = F.softmax(logits_good, dim=-1)
    probs_bad = F.softmax(logits_bad, dim=-1)

    loss_good = F.cross_entropy(logits_good.unsqueeze(0), target.unsqueeze(0))
    loss_bad = F.cross_entropy(logits_bad.unsqueeze(0), target.unsqueeze(0))

    print(f"\n正确答案: '{vocab[target]}' (索引 {target})")

    print(f"\n场景1 — 预测准确（logits 让 '苹果' 分数最高）:")
    for v, l, p in zip(vocab, logits_good, probs_good):
        marker = " ← 正确答案" if v == "苹果" else ""
        print(f"  '{v}': logit={l:.1f}, prob={p:.4f}{marker}")
    print(f"  Loss = -log(P('苹果')) = -log({probs_good[3]:.4f}) = {loss_good:.4f}")

    print(f"\n场景2 — 预测错误（logits 让 '我' 分数最高）:")
    for v, l, p in zip(vocab, logits_bad, probs_bad):
        marker = " ← 正确答案" if v == "苹果" else ""
        print(f"  '{v}': logit={l:.1f}, prob={p:.4f}{marker}")
    print(f"  Loss = -log(P('苹果')) = -log({probs_bad[3]:.4f}) = {loss_bad:.4f}")

    print(f"\n对比: Loss(好预测)={loss_good:.4f} << Loss(差预测)={loss_bad:.4f}")
    print(f"→ 训练目标: 最小化 Loss → 让模型越来越准确地预测正确 Token")

    # 完整序列的交叉熵
    print(f"\n--- 完整序列的交叉熵损失 ---")
    # 模拟一个小序列: "我 喜欢 吃 苹果"
    # 模型预测每个位置的 logits
    seq_logits = torch.randn(1, 4, 6)  # [batch=1, seq_len=4, vocab=6]
    seq_logits[0, 0, 0] = 5.0  # 第1个位置偏向 "我"
    seq_logits[0, 1, 1] = 5.0  # 第2个位置偏向 "喜欢"
    seq_logits[0, 2, 2] = 5.0  # 第3个位置偏向 "吃"
    seq_logits[0, 3, 3] = 5.0  # 第4个位置偏向 "苹果"

    seq_targets = torch.tensor([[0, 1, 2, 3]])  # "我 喜欢 吃 苹果"
    seq_loss = F.cross_entropy(seq_logits.view(-1, 6), seq_targets.view(-1))

    print(f"序列 '我 喜欢 吃 苹果' 的平均交叉熵: {seq_loss:.4f}")
    print(f"💡 预训练时，模型对整个语料库计算这个损失并最小化它")
    print()


def perplexity_demo():
    """3.2.4 困惑度（Perplexity）"""
    print("=" * 60)
    print("3.2.4 困惑度：评估语言模型的标准指标")
    print("=" * 60)

    def calculate_perplexity(probs: list[float]) -> float:
        """根据每个 Token 的预测概率计算困惑度"""
        log_probs = [math.log(p) for p in probs]
        avg_log_prob = sum(log_probs) / len(log_probs)
        return math.exp(-avg_log_prob)

    # 场景对比
    scenarios = [
        ("好模型（每个 Token 概率高）", [0.8, 0.7, 0.9, 0.6, 0.85]),
        ("中等模型", [0.3, 0.25, 0.4, 0.2, 0.35]),
        ("差模型（每个 Token 概率低）", [0.1, 0.05, 0.2, 0.08, 0.15]),
        ("完美模型（假设）", [0.99, 0.99, 0.99, 0.99, 0.99]),
    ]

    print(f"\n困惑度 = 模型平均要在多少个候选中做选择（越低越好）")
    print(f"\n{'模型':<25} {'各Token概率':<35} {'PPL':>8}")
    print("-" * 72)

    for name, probs in scenarios:
        ppl = calculate_perplexity(probs)
        print(f"  {name:<23} {str(probs):<35} {ppl:>8.2f}")

    print(f"\n💡 参考值:")
    print(f"  GPT-2 (1.5B) 在 WikiText: PPL ≈ 29")
    print(f"  GPT-3 (175B): PPL ≈ 20")
    print(f"  LLaMA-2-7B: PPL ≈ 5-7 (不同测试集)")
    print(f"  PPL = 1 意味着完美预测，现实中不可能达到")
    print()


def kl_divergence_demo():
    """3.2.5 KL 散度"""
    print("=" * 60)
    print("3.2.5 KL 散度：衡量两个分布的差异")
    print("=" * 60)

    # 教师模型和学生模型的输出分布对比
    vocab = ["Token_A", "Token_B", "Token_C", "Token_D", "Token_E"]

    # 原始/教师模型的分布
    p_teacher = torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10])

    # 不同程度的偏移
    distributions = [
        ("相同分布", torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10])),
        ("轻微偏移", torch.tensor([0.35, 0.25, 0.18, 0.12, 0.10])),
        ("中等偏移", torch.tensor([0.50, 0.20, 0.15, 0.10, 0.05])),
        ("严重偏移", torch.tensor([0.80, 0.05, 0.05, 0.05, 0.05])),
        ("完全均匀", torch.tensor([0.20, 0.20, 0.20, 0.20, 0.20])),
    ]

    print(f"\n原始分布: {p_teacher.tolist()}")
    print(f"\n{'分布描述':<14} {'KL散度':>10}  分布")
    print("-" * 65)

    for name, q in distributions:
        # KL(P || Q): 以教师分布为基准
        kl = F.kl_div(q.log(), p_teacher, reduction='sum')
        bar = "█" * int(kl * 20) if kl > 0.001 else "·"
        print(f"  {name:<12} {kl:>10.4f}  {q.tolist()} {bar}")

    print(f"\n💡 KL 散度在大模型中的应用:")
    print(f"  1. 知识蒸馏: 让学生模型的输出接近教师模型")
    print(f"  2. RLHF: 加入 KL 惩罚防止模型偏离太远")
    print(f"  3. DPO: 直接优化偏好对，内含 KL 约束")
    print()


def main():
    """运行所有概率论示例"""
    print("╔══════════════════════════════════════════════════════╗")
    print("║     第3章 数学基础速览 —— 概率与信息论篇              ║")
    print("║     大模型是概率模型，理解概率就理解了模型行为          ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    autoregressive_probability()
    softmax_demo()
    cross_entropy_demo()
    perplexity_demo()
    kl_divergence_demo()

    print("=" * 60)
    print("✅ 概率与信息论基础演示完成！")
    print("   接下来运行 optimization_basics.py 学习微积分与优化")
    print("=" * 60)


if __name__ == "__main__":
    main()
