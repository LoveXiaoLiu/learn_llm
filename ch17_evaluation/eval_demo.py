"""
第17章 评估与基准测试 —— 模型评估演示
运行方式: python eval_demo.py

本脚本覆盖:
- 困惑度（Perplexity）计算
- 简单的 QA 评估
- 模型对比框架
- 评估指标说明
"""

import torch
import torch.nn.functional as F
import math


def perplexity_demo():
    """困惑度计算演示"""
    print("=" * 60)
    print("17.3 困惑度（Perplexity）计算")
    print("=" * 60)

    # 模拟模型的 loss
    losses = [6.5, 5.2, 4.1, 3.5, 3.0, 2.8, 2.6, 2.5, 2.45, 2.4]

    print(f"\n  训练过程中的 Loss 和 PPL 变化:")
    print(f"  {'Step':>6} {'Loss':>8} {'PPL':>10} {'PPL 可视化'}")
    print("  " + "-" * 50)

    for i, loss in enumerate(losses):
        ppl = math.exp(loss)
        bar = "█" * min(int(ppl / 10), 50)
        print(f"  {(i+1)*100:>6} {loss:>8.2f} {ppl:>10.1f} {bar}")

    print(f"\n  PPL 解读:")
    print(f"  - PPL = exp(Loss)")
    print(f"  - PPL 越低，模型对文本的预测越好")
    print(f"  - PPL=1 表示完美预测（不可能达到）")
    print(f"  - GPT-3 175B 在 WikiText 上 PPL ≈ 20")
    print(f"  - Qwen2.5-7B 在通用测试集上 PPL ≈ 10-15")
    print()


def benchmark_overview():
    """评估基准概览"""
    print("=" * 60)
    print("17.2 主要评估基准")
    print("=" * 60)

    benchmarks = [
        {
            "name": "MMLU",
            "type": "知识理解",
            "description": "57 个学科领域的选择题",
            "metric": "准确率",
            "example": "Q: 光的速度约为? A) 3×10⁸ m/s B) 3×10⁶ m/s ...",
            "baselines": {"GPT-4": "86.4%", "Qwen2.5-72B": "85.3%", "LLaMA-3-70B": "82.0%"},
        },
        {
            "name": "HumanEval",
            "type": "代码生成",
            "description": "164 道编程题",
            "metric": "pass@1",
            "example": "def fibonacci(n): 写出函数体...",
            "baselines": {"GPT-4": "67.0%", "Qwen2.5-72B": "65.5%", "LLaMA-3-70B": "50.0%"},
        },
        {
            "name": "GSM8K",
            "type": "数学推理",
            "description": "8500 道小学数学应用题",
            "metric": "准确率",
            "example": "小明有5个苹果，给了小红2个，又买了3个...",
            "baselines": {"GPT-4": "92.0%", "Qwen2.5-72B": "90.2%", "LLaMA-3-70B": "83.0%"},
        },
        {
            "name": "C-Eval",
            "type": "中文能力",
            "description": "52 个中文学科的选择题",
            "metric": "准确率",
            "example": "Q: 中国最长的河流是? A) 长江 B) 黄河 ...",
            "baselines": {"GPT-4": "68.7%", "Qwen2.5-72B": "89.5%", "LLaMA-3-70B": "67.5%"},
        },
    ]

    for bench in benchmarks:
        print(f"\n  === {bench['name']} ({bench['type']}) ===")
        print(f"    描述: {bench['description']}")
        print(f"    指标: {bench['metric']}")
        print(f"    示例: {bench['example'][:50]}...")
        print(f"    基线分数:")
        for model, score in bench['baselines'].items():
            bar = "█" * int(float(score.rstrip('%')) / 3)
            print(f"      {model:<18}: {score:>6} {bar}")

    print(f"\n💡 评估建议:")
    print(f"   - 不要只看单一指标，多维度评估更全面")
    print(f"   - 同一基准不同 Prompt 格式可能差异很大")
    print(f"   - Chatbot Arena 的人类评估被认为最可靠")
    print()


def simple_eval_framework():
    """简单评估框架"""
    print("=" * 60)
    print("17.4 简单评估框架")
    print("=" * 60)

    class SimpleEvaluator:
        """简单的模型评估器"""

        def __init__(self):
            self.results = {}

        def eval_qa(self, model_answers: list[str], gold_answers: list[str]) -> dict:
            """评估问答准确率"""
            correct = 0
            total = len(gold_answers)

            for pred, gold in zip(model_answers, gold_answers):
                if gold.lower() in pred.lower():
                    correct += 1

            accuracy = correct / total if total > 0 else 0
            return {"accuracy": accuracy, "correct": correct, "total": total}

        def eval_generation_quality(self, texts: list[str]) -> dict:
            """评估生成文本的基本质量"""
            total_length = 0
            has_repetition = 0

            for text in texts:
                total_length += len(text)
                # 检查重复
                words = text.split()
                if len(words) > 5:
                    for i in range(len(words) - 4):
                        ngram = tuple(words[i:i + 4])
                        count = sum(1 for j in range(len(words) - 4)
                                    if tuple(words[j:j + 4]) == ngram)
                        if count > 2:
                            has_repetition += 1
                            break

            avg_length = total_length / len(texts) if texts else 0
            repetition_rate = has_repetition / len(texts) if texts else 0

            return {
                "avg_length": avg_length,
                "repetition_rate": repetition_rate,
                "num_samples": len(texts),
            }

    # 模拟评估
    evaluator = SimpleEvaluator()

    # QA 评估
    model_answers = [
        "Transformer 是一种基于注意力机制的神经网络架构",
        "Python 是一种编程语言",
        "地球到月球的距离大约是38万公里",
        "水的化学式是 H2O",
        "光速约为每秒30万公里",
    ]
    gold_answers = [
        "注意力机制",
        "编程语言",
        "38万公里",
        "H2O",
        "30万公里",
    ]

    qa_result = evaluator.eval_qa(model_answers, gold_answers)
    print(f"\n  QA 评估结果:")
    print(f"    准确率: {qa_result['accuracy']:.2%} ({qa_result['correct']}/{qa_result['total']})")

    # 生成质量评估
    gen_texts = [
        "人工智能是计算机科学的一个重要分支，它致力于开发能够模拟人类智能的系统。",
        "深度学习使用多层神经网络来学习数据的层次化表示。",
        "大语言模型通过大规模文本预训练获得强大的语言理解和生成能力。",
    ]

    gen_result = evaluator.eval_generation_quality(gen_texts)
    print(f"\n  生成质量评估:")
    print(f"    平均长度: {gen_result['avg_length']:.0f} 字符")
    print(f"    重复率:   {gen_result['repetition_rate']:.2%}")
    print(f"    样本数:   {gen_result['num_samples']}")
    print()


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第17章 评估与基准测试                                 ║")
    print("║     科学地评估大模型的性能                                ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    perplexity_demo()
    benchmark_overview()
    simple_eval_framework()

    print("=" * 60)
    print("✅ 评估演示完成！")
    print()
    print("🎉 恭喜！你已经完成了《动手学大语言模型》的所有章节！")
    print()
    print("📚 全书回顾:")
    print("   第1-3章:  入门篇 — 全景图、环境搭建、数学基础")
    print("   第4-6章:  核心篇 — Tokenizer、注意力机制、Transformer")
    print("   第7-9章:  预训练篇 — 数据工程、预训练实战、分布式")
    print("   第10-12章: 微调篇 — LoRA、SFT、RLHF/DPO")
    print("   第13-17章: 应用篇 — 量化、推理、RAG、Agent、评估")
    print("=" * 60)


if __name__ == "__main__":
    main()
