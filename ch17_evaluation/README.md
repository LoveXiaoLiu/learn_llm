# 第17章 评估与基准测试

> **本章目标**：学习如何科学地评估大模型的性能——从自动化基准测试到人工评估，理解各种评估指标和排行榜的含义。

---

## 为什么评估很重要？

> "If you can't measure it, you can't improve it." —— Peter Drucker

模型好不好，不能只凭感觉。系统化的评估帮助我们：
- 对比不同模型/方法的效果
- 发现模型的弱点
- 指导改进方向

## 17.1 评估维度

| 维度 | 评估内容 | 代表性基准 |
|------|---------|-----------|
| 语言理解 | 阅读理解、推理 | MMLU, C-Eval |
| 代码能力 | 代码生成、调试 | HumanEval, MBPP |
| 数学能力 | 数学推理 | GSM8K, MATH |
| 对话能力 | 指令遵循、多轮对话 | MT-Bench, AlpacaEval |
| 安全性 | 有害内容拒绝 | TruthfulQA |
| 中文能力 | 中文理解与生成 | C-Eval, CMMLU |

## 17.2 主要基准测试

### MMLU（Massive Multitask Language Understanding）

- 57 个学科领域的选择题
- 涵盖 STEM、人文、社科等
- 评估通用知识水平

### HumanEval

- 164 道编程题
- 测试代码生成的正确性
- 使用 pass@k 指标

### MT-Bench

- 80 道多轮对话题
- 由 GPT-4 打分（1-10 分）
- 评估对话质量

## 17.3 评估工具

```python
"""
使用 lm-evaluation-harness 评估模型
运行方式: python eval_demo.py
"""
# 安装: pip install lm-eval

# 评估 MMLU
# lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B \
#   --tasks mmlu --batch_size 8

# 评估 HumanEval
# lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B \
#   --tasks humaneval --batch_size 1
```

## 17.4 自定义评估

```python
"""
自定义评估流程
"""
class SimpleEvaluator:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def evaluate_qa(self, questions, answers):
        """评估问答准确率"""
        correct = 0
        for q, a in zip(questions, answers):
            response = self.generate(q)
            if self.check_answer(response, a):
                correct += 1
        return correct / len(questions)
    
    def evaluate_perplexity(self, texts):
        """评估困惑度"""
        # PPL 越低说明模型对文本的预测越准确
        pass
```

## 17.5 评估陷阱

| 陷阱 | 说明 | 应对 |
|------|------|------|
| 数据泄露 | 测试数据在训练集中 | 使用新的测试集 |
| Prompt 敏感 | 微小的 Prompt 变化影响大 | 多种 Prompt 取平均 |
| 指标片面 | 单一指标不能反映全貌 | 多维度评估 |
| 评估偏见 | GPT-4 打分倾向长回答 | 结合人工评估 |

## 17.6 模型排行榜

| 排行榜 | 关注点 | 网址 |
|--------|--------|------|
| Open LLM Leaderboard | 开源模型综合排名 | HuggingFace |
| Chatbot Arena | 人类偏好排名 | lmsys.org |
| C-Eval | 中文能力 | cevalbenchmark.com |
| SuperCLUE | 中文综合 | superclue.ai |

---

## 📝 第17章练习题

1. **动手实践**：运行 `eval_demo.py`，评估你在第11章微调的模型
2. **思考题**：为什么 Chatbot Arena 被认为是最可靠的评估方法？

---

## 🎉 全书总结

恭喜你完成了《动手学大语言模型》的全部内容！

回顾我们的学习旅程：

| 阶段 | 章节 | 核心内容 |
|------|------|---------|
| 入门篇 | 1-3 | 全景图、环境、数学基础 |
| 核心篇 | 4-6 | Tokenizer、注意力机制、Transformer |
| 预训练篇 | 7-9 | 数据工程、预训练实战、分布式 |
| 微调篇 | 10-12 | LoRA、SFT、RLHF/DPO |
| 应用篇 | 13-17 | 量化、推理、RAG、Agent、评估 |

你现在已经具备了从零理解和实践大语言模型的完整知识体系。继续探索吧！🚀
