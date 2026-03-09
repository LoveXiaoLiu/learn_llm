"""
第12章 人类对齐 —— DPO 训练演示
运行方式: python dpo_train.py

本脚本覆盖:
- DPO (Direct Preference Optimization) 原理
- 偏好数据格式
- DPO 损失函数实现
- 使用 TRL 进行 DPO 训练
"""

import torch
import torch.nn.functional as F
import math


def dpo_loss_demo():
    """DPO 损失函数原理演示"""
    print("=" * 60)
    print("12.2 DPO 损失函数")
    print("=" * 60)

    def dpo_loss(policy_chosen_logps, policy_rejected_logps,
                 ref_chosen_logps, ref_rejected_logps, beta=0.1):
        """
        DPO 损失函数

        L_DPO = -log σ(β * (log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)))

        Args:
            policy_chosen_logps: 策略模型对 chosen 的 log 概率
            policy_rejected_logps: 策略模型对 rejected 的 log 概率
            ref_chosen_logps: 参考模型对 chosen 的 log 概率
            ref_rejected_logps: 参考模型对 rejected 的 log 概率
            beta: 温度参数，控制偏离参考模型的程度
        """
        # 策略模型相对于参考模型的 log ratio
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)

        # DPO 损失
        loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

        # 统计信息
        chosen_reward = chosen_rewards.mean().item()
        rejected_reward = rejected_rewards.mean().item()
        reward_margin = (chosen_rewards - rejected_rewards).mean().item()
        accuracy = (chosen_rewards > rejected_rewards).float().mean().item()

        return loss, {
            'chosen_reward': chosen_reward,
            'rejected_reward': rejected_reward,
            'reward_margin': reward_margin,
            'accuracy': accuracy,
        }

    # 模拟不同训练阶段的 log 概率
    print(f"\n  DPO 公式:")
    print(f"  L = -log σ(β · [log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)])")
    print(f"  其中 y_w = chosen (更好的回答), y_l = rejected (较差的回答)")

    # 训练前：策略模型 ≈ 参考模型
    print(f"\n--- 训练前（策略 ≈ 参考）---")
    loss, stats = dpo_loss(
        policy_chosen_logps=torch.tensor([-2.0, -1.8, -2.2]),
        policy_rejected_logps=torch.tensor([-2.1, -1.9, -2.3]),
        ref_chosen_logps=torch.tensor([-2.0, -1.8, -2.2]),
        ref_rejected_logps=torch.tensor([-2.1, -1.9, -2.3]),
    )
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Chosen 奖励: {stats['chosen_reward']:.4f}")
    print(f"  Rejected 奖励: {stats['rejected_reward']:.4f}")
    print(f"  准确率: {stats['accuracy']:.2%}")

    # 训练后：策略模型学会了偏好
    print(f"\n--- 训练后（策略学会了偏好）---")
    loss, stats = dpo_loss(
        policy_chosen_logps=torch.tensor([-1.5, -1.3, -1.7]),  # chosen 概率变高
        policy_rejected_logps=torch.tensor([-2.8, -2.5, -3.0]),  # rejected 概率变低
        ref_chosen_logps=torch.tensor([-2.0, -1.8, -2.2]),
        ref_rejected_logps=torch.tensor([-2.1, -1.9, -2.3]),
    )
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Chosen 奖励: {stats['chosen_reward']:.4f}")
    print(f"  Rejected 奖励: {stats['rejected_reward']:.4f}")
    print(f"  奖励差距: {stats['reward_margin']:.4f}")
    print(f"  准确率: {stats['accuracy']:.2%}")

    # β 参数的影响
    print(f"\n--- β 参数的影响 ---")
    for beta in [0.05, 0.1, 0.2, 0.5, 1.0]:
        loss, stats = dpo_loss(
            policy_chosen_logps=torch.tensor([-1.5]),
            policy_rejected_logps=torch.tensor([-2.8]),
            ref_chosen_logps=torch.tensor([-2.0]),
            ref_rejected_logps=torch.tensor([-2.1]),
            beta=beta,
        )
        print(f"  β={beta:<4}: Loss={loss.item():.4f}, Margin={stats['reward_margin']:.4f}")

    print(f"\n💡 β 越大 → 策略模型越不敢偏离参考模型（更保守）")
    print(f"💡 β 越小 → 策略模型可以更大幅度偏离（更激进）")
    print()


def preference_data_demo():
    """偏好数据格式"""
    print("=" * 60)
    print("12.2.1 偏好数据格式")
    print("=" * 60)

    preference_data = [
        {
            "prompt": "什么是机器学习？",
            "chosen": "机器学习是人工智能的一个子领域，它使计算机系统能够从数据中自动学习和改进，"
                      "而不需要被显式编程。常见的方法包括监督学习、无监督学习和强化学习。",
            "rejected": "机器学习就是让机器学习。"
        },
        {
            "prompt": "推荐一本Python入门书",
            "chosen": "推荐《Python编程：从入门到实践》（Eric Matthes 著）。这本书从基础语法开始，"
                      "逐步深入到项目实践，包括 Web 开发和数据可视化项目，非常适合初学者。",
            "rejected": "随便买本就行，都差不多。反正看不看都一样。"
        },
    ]

    print(f"\n  偏好数据示例 ({len(preference_data)} 条):")
    for i, item in enumerate(preference_data):
        print(f"\n  [{i + 1}]")
        print(f"    Prompt:   {item['prompt']}")
        print(f"    Chosen:   {item['chosen'][:60]}...")
        print(f"    Rejected: {item['rejected'][:60]}...")

    print(f"\n💡 偏好数据的关键:")
    print(f"   - chosen 和 rejected 回答同一个 prompt")
    print(f"   - chosen 是人类标注的更好回答")
    print(f"   - rejected 是较差的回答")
    print(f"   - 质量差距越大，模型学得越快")
    print()


def rlhf_vs_dpo_comparison():
    """RLHF vs DPO 对比"""
    print("=" * 60)
    print("12.3 RLHF vs DPO 对比")
    print("=" * 60)

    print(f"""
  ┌─────────────────┬──────────────────┬──────────────────┐
  │ 特性             │ RLHF (PPO)       │ DPO              │
  ├─────────────────┼──────────────────┼──────────────────┤
  │ 需要奖励模型     │ ✅ 是             │ ❌ 否             │
  │ 训练阶段         │ 3阶段            │ 1阶段            │
  │ 训练复杂度       │ 高（4个模型）     │ 低（2个模型）     │
  │ 内存需求         │ 很高             │ 中等             │
  │ 训练稳定性       │ 较差             │ 较好             │
  │ 超参数敏感性     │ 高               │ 低               │
  │ 效果             │ 好               │ 接近 RLHF        │
  │ Mac 可行性       │ ❌ 困难           │ ✅ 可行           │
  └─────────────────┴──────────────────┴──────────────────┘

  RLHF 需要同时维护:
    1. SFT 模型 (策略)
    2. 参考模型 (旧策略)
    3. 奖励模型
    4. 价值函数模型

  DPO 只需要:
    1. 策略模型
    2. 参考模型 (冻结)
    """)

    print(f"💡 DPO 是目前开源社区最主流的对齐方法")
    print(f"💡 在 Mac 上，推荐用 DPO + LoRA 进行对齐实验")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第12章 人类对齐 —— DPO 训练演示                      ║")
    print("║     理解和实现直接偏好优化                                ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    preference_data_demo()
    dpo_loss_demo()
    rlhf_vs_dpo_comparison()

    print("=" * 60)
    print("✅ DPO 演示完成！")
    print()
    print("📚 关键要点:")
    print("   1. DPO 直接从偏好数据学习，不需要奖励模型")
    print("   2. 损失函数鼓励 chosen 的概率↑，rejected 的概率↓")
    print("   3. β 参数控制偏离参考模型的程度")
    print("   4. 在 Mac 上用 DPO + LoRA 即可进行对齐实验")
    print("=" * 60)


if __name__ == "__main__":
    main()
