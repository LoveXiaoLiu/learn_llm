"""
第1章 - 示例 2：Bigram 语言模型
================================

统计时代的 NLP 代表：通过统计词的共现频率来预测下一个词。
这是理解现代大模型"预测下一个 Token"思想的最佳起点。

核心思想：
    P(下一个词 | 当前词) = count(当前词, 下一个词) / count(当前词)

运行方式:
    python bigram_model.py

你将看到：
    1. Bigram 概率统计
    2. 基于概率的文本生成
    3. 困惑度（Perplexity）评估
"""

from collections import defaultdict, Counter
import random
import math


class BigramLanguageModel:
    """
    Bigram 语言模型
    
    这是最简单的语言模型之一。它假设：
    下一个词只取决于当前词（马尔可夫假设，阶数=1）
    
    P(w1, w2, ..., wn) ≈ ∏ P(wi | w_{i-1})
    """
    
    def __init__(self):
        # bigram_counts[w1][w2] = w1 后面紧跟 w2 的次数
        self.bigram_counts: dict[str, Counter] = defaultdict(Counter)
        # 每个词作为上文出现的总次数
        self.unigram_counts: Counter = Counter()
        # 词表
        self.vocab: set = set()
    
    def train(self, corpus: list[str]):
        """
        训练：统计语料中所有 bigram 的频率
        
        Args:
            corpus: 句子列表，每个句子是已分词的字符串（词之间用空格分隔）
        """
        for sentence in corpus:
            # <BOS> = Beginning of Sentence（句子开始标记）
            # <EOS> = End of Sentence（句子结束标记）
            words = ["<BOS>"] + sentence.split() + ["<EOS>"]
            
            for word in words:
                self.vocab.add(word)
            
            for i in range(len(words) - 1):
                self.bigram_counts[words[i]][words[i + 1]] += 1
                self.unigram_counts[words[i]] += 1
        
        print(f"训练完成！")
        print(f"  语料句数: {len(corpus)}")
        print(f"  词表大小: {len(self.vocab)}")
        print(f"  Bigram 类型数: {sum(len(v) for v in self.bigram_counts.values())}")
    
    def probability(self, word: str, context: str) -> float:
        """
        计算条件概率 P(word | context)
        
        Args:
            word: 目标词
            context: 上下文词（前一个词）
        
        Returns:
            条件概率值
        """
        if self.unigram_counts[context] == 0:
            return 0.0
        return self.bigram_counts[context][word] / self.unigram_counts[context]
    
    def top_predictions(self, context: str, k: int = 5) -> list[tuple[str, float]]:
        """
        给定上下文，返回概率最高的 k 个下一个词
        
        这就是大模型做的事情的简化版本！
        大模型的 context 更长，概率分布也更精确。
        """
        next_word_counts = self.bigram_counts[context]
        total = self.unigram_counts[context]
        
        if total == 0:
            return []
        
        predictions = [
            (word, count / total) 
            for word, count in next_word_counts.most_common(k)
        ]
        return predictions
    
    def generate(self, max_length: int = 20, temperature: float = 1.0) -> str:
        """
        基于概率采样，自回归地生成文本
        
        这个过程和 GPT 等大模型的生成过程本质上是一样的：
        1. 从 <BOS> 开始
        2. 根据当前词预测下一个词的概率分布
        3. 从分布中采样一个词
        4. 重复直到生成 <EOS> 或达到最大长度
        
        Args:
            max_length: 最大生成长度
            temperature: 温度参数（>1 更随机，<1 更确定，=1 原始分布）
        """
        words = []
        current = "<BOS>"
        
        for _ in range(max_length):
            next_word_counts = self.bigram_counts[current]
            if not next_word_counts:
                break
            
            # 应用温度参数（这和大模型推理时的 temperature 是同一个概念！）
            candidates = list(next_word_counts.keys())
            weights = [count ** (1.0 / temperature) for count in next_word_counts.values()]
            
            # 按概率采样
            next_word = random.choices(candidates, weights=weights, k=1)[0]
            
            if next_word == "<EOS>":
                break
            words.append(next_word)
            current = next_word
        
        return " ".join(words)
    
    def perplexity(self, sentence: str) -> float:
        """
        计算困惑度（Perplexity, PPL）
        
        困惑度是语言模型最重要的评估指标之一：
        - PPL 越低，说明模型对这句话越"不惊讶"，即预测能力越强
        - PPL = 1 意味着模型能完美预测每个词
        - PPL = 词表大小 意味着模型和随机猜测一样
        
        数学公式：
            PPL = exp(-1/N × Σ log P(wi | w_{i-1}))
        
        这个指标在后续预训练章节中会反复出现！
        """
        words = ["<BOS>"] + sentence.split() + ["<EOS>"]
        log_prob_sum = 0.0
        n = len(words) - 1
        
        for i in range(1, len(words)):
            prob = self.probability(words[i], words[i - 1])
            if prob == 0:
                return float('inf')  # 遇到未见过的 bigram，困惑度无穷大
            log_prob_sum += math.log(prob)
        
        return math.exp(-log_prob_sum / n)


def main():
    """主函数：训练 Bigram 模型并展示其能力和局限"""
    
    print("=" * 60)
    print("📖 Bigram 语言模型 —— 统计时代的 NLP")
    print("=" * 60)
    print()
    
    # ========== 1. 准备训练语料 ==========
    # 用空格分词，模拟分词后的中文文本
    corpus = [
        "我 喜欢 吃 苹果",
        "我 喜欢 吃 香蕉",
        "我 喜欢 吃 火锅",
        "他 喜欢 看 电影",
        "她 喜欢 听 音乐",
        "我 不 喜欢 下雨天",
        "今天 天气 很 好",
        "明天 天气 不 好",
        "我 想 吃 火锅",
        "他 想 看 书",
        "她 想 听 歌",
        "我 今天 很 开心",
        "他 今天 不 开心",
        "我 喜欢 学习 编程",
        "他 喜欢 学习 数学",
        "学习 大模型 很 有趣",
        "大模型 可以 生成 文本",
        "文本 生成 是 大模型 的 核心 能力",
        "我 想 学习 大模型",
        "大模型 的 训练 需要 大量 数据",
    ]
    
    # ========== 2. 训练模型 ==========
    print("【步骤 1】训练 Bigram 模型")
    print("-" * 40)
    model = BigramLanguageModel()
    model.train(corpus)
    print()
    
    # ========== 3. 查看概率分布 ==========
    print("【步骤 2】查看 Bigram 条件概率")
    print("-" * 40)
    
    # 展示一些有趣的概率
    contexts = ["喜欢", "吃", "想", "大模型", "今天"]
    for ctx in contexts:
        predictions = model.top_predictions(ctx, k=5)
        if predictions:
            print(f"\n  P(? | '{ctx}') 的 Top 预测:")
            for word, prob in predictions:
                bar = "█" * int(prob * 40)
                print(f"    '{word}': {prob:.3f} {bar}")
    print()
    
    # ========== 4. 生成文本 ==========
    print("【步骤 3】生成文本（自回归采样）")
    print("-" * 40)
    
    print("\n  温度 = 0.5（更保守/确定性）:")
    for i in range(5):
        text = model.generate(temperature=0.5)
        print(f"    生成 {i+1}: {text}")
    
    print("\n  温度 = 1.0（原始分布）:")
    for i in range(5):
        text = model.generate(temperature=1.0)
        print(f"    生成 {i+1}: {text}")
    
    print("\n  温度 = 2.0（更随机/多样）:")
    for i in range(5):
        text = model.generate(temperature=2.0)
        print(f"    生成 {i+1}: {text}")
    print()
    
    # ========== 5. 评估困惑度 ==========
    print("【步骤 4】评估困惑度（Perplexity）")
    print("-" * 40)
    
    test_sentences = [
        ("我 喜欢 吃 苹果", "训练集中的句子（应该 PPL 低）"),
        ("我 喜欢 吃 火锅", "训练集中的句子（应该 PPL 低）"),
        ("我 想 学习 大模型", "训练集中的句子（应该 PPL 低）"),
        ("他 喜欢 看 电影", "训练集中的句子（应该 PPL 低）"),
        ("苹果 吃 我 喜欢", "语序颠倒（应该 PPL 高）"),
        ("今天 苹果 学习 听", "无意义组合（应该 PPL 很高或无穷）"),
    ]
    
    for sentence, desc in test_sentences:
        ppl = model.perplexity(sentence)
        ppl_str = f"{ppl:.2f}" if ppl != float('inf') else "∞（包含未见过的 bigram）"
        print(f"  PPL = {ppl_str:>10}  |  '{sentence}'  ({desc})")
    
    print()
    
    # ========== 6. 总结 ==========
    print("=" * 60)
    print("💡 关键总结")
    print("=" * 60)
    print("""
    1. Bigram 模型的核心：P(下一个词 | 当前词) = 频率统计
    
    2. 和大模型的关系：
       - 大模型也是预测"下一个 Token"，只是上下文更长
       - Temperature 采样策略完全一致
       - PPL（困惑度）是通用评估指标
    
    3. Bigram 的致命缺陷：
       - 只看前 1 个词，无法理解长距离依赖
       - 数据稀疏：大量 bigram 在训练集中从未出现
       - 无法泛化：没见过的就不会
    
    4. 这些缺陷正是 Transformer / 大模型要解决的问题！
       → 自注意力机制让每个词看到所有上下文
       → 大规模参数存储丰富的语言知识
       → 泛化能力让模型处理未见过的输入
    """)


if __name__ == "__main__":
    random.seed(42)  # 固定随机种子，便于复现
    main()
