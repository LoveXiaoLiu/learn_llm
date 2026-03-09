"""
第4章 词嵌入与 Tokenizer —— 编码基础与 BPE 分词器
运行方式: python bpe_tokenizer.py

本脚本覆盖:
- 字符编码基础（ASCII、Unicode、UTF-8）
- 三种分词策略对比
- 从零手写 BPE 分词器
- BPE 训练与编码/解码完整流程
"""

from collections import Counter


def encoding_basics():
    """4.1 从字符到数字：编码基础"""
    print("=" * 60)
    print("4.1.1 字符编码基础：ASCII、Unicode、UTF-8")
    print("=" * 60)

    examples = [
        ("英文", "Hello"),
        ("中文", "你好世界"),
        ("Emoji", "🤗🚀"),
        ("混合", "AI大模型"),
    ]

    for category, text in examples:
        print(f"\n--- {category}: '{text}' ---")
        total_bytes = 0
        for char in text:
            utf8_bytes = char.encode('utf-8')
            total_bytes += len(utf8_bytes)
            print(f"  '{char}' → Unicode: U+{ord(char):04X}, "
                  f"UTF-8: {utf8_bytes.hex(' ')}, "
                  f"字节数: {len(utf8_bytes)}")
        print(f"  总字节数: {total_bytes}")

    print(f"\n💡 关键发现:")
    print(f"  - 英文字母: 1 字节/字符")
    print(f"  - 中文字符: 3 字节/字符")
    print(f"  - Emoji:    4 字节/字符")
    print(f"  - 如果用字节级 Tokenizer，一个中文字需要 3 个 Token！")
    print()


def tokenization_strategies():
    """4.1.2 三种分词策略的对比"""
    print("=" * 60)
    print("4.1.2 三种分词策略对比")
    print("=" * 60)

    # 英文示例
    text_en = "unhappiness is uncomfortable"
    print(f"\n英文: '{text_en}'")

    # 字符级
    char_tokens = list(text_en)
    print(f"  字符级: {char_tokens}")
    print(f"    Token 数: {len(char_tokens)}")

    # 词级
    word_tokens = text_en.split()
    print(f"  词级:   {word_tokens}")
    print(f"    Token 数: {len(word_tokens)}")

    # 子词级（模拟 BPE 效果）
    subword_tokens = ["un", "happiness", "Ġis", "Ġun", "comfort", "able"]
    print(f"  子词级: {subword_tokens}")
    print(f"    Token 数: {len(subword_tokens)}")
    print(f"    → 'unhappiness' 拆成 'un' + 'happiness'，保留语素信息")

    # 中文示例
    text_cn = "自然语言处理是人工智能的核心"
    print(f"\n中文: '{text_cn}'")

    char_tokens_cn = list(text_cn)
    print(f"  字符级: {char_tokens_cn}")
    print(f"    Token 数: {len(char_tokens_cn)}")

    subword_tokens_cn = ["自然", "语言", "处理", "是", "人工", "智能", "的", "核心"]
    print(f"  子词级: {subword_tokens_cn}")
    print(f"    Token 数: {len(subword_tokens_cn)}")
    print(f"    → 中文子词分词类似于分词器的效果，比字符级更高效")

    # 对比表格
    print(f"\n{'策略':<10} {'词表大小':<12} {'序列长度':<10} {'OOV问题':<10} {'语义保持':<10}")
    print("-" * 55)
    print(f"{'字符级':<10} {'~几百':<12} {'很长':<10} {'无':<10} {'差':<10}")
    print(f"{'词级':<10} {'~几十万':<12} {'短':<10} {'严重':<10} {'好':<10}")
    print(f"{'子词级':<10} {'~3万-15万':<12} {'适中':<10} {'极少':<10} {'较好':<10}")

    print(f"\n💡 子词分词是当前所有主流大模型的选择:")
    print(f"   - 常见词保持完整 → 效率高")
    print(f"   - 罕见词拆成小片段 → 避免 OOV")
    print(f"   - 词表大小可控 → 参数量合理")
    print()


class SimpleBPE:
    """
    4.2 从零实现 BPE 分词器

    Byte Pair Encoding (BPE) 算法:
    1. 初始化: 将所有词拆成字符序列
    2. 统计: 找出最高频的相邻 Token 对
    3. 合并: 将最高频对合并为新 Token
    4. 重复: 直到达到目标词表大小
    """

    def __init__(self):
        self.merges = {}       # 合并规则: (token_a, token_b) → merged_token
        self.merge_order = []  # 合并顺序（用于 tokenize）
        self.vocab = {}        # 词表: token → id

    def train(self, corpus: list[str], num_merges: int = 20, verbose: bool = True):
        """
        BPE 训练过程

        Args:
            corpus: 训练文本列表
            num_merges: 最大合并次数
            verbose: 是否打印详细过程
        """
        # Step 1: 统计词频，将每个词拆成字符序列
        word_freqs = Counter()
        for text in corpus:
            for word in text.strip().split():
                # 用空格分隔字符，末尾加 </w> 标记词边界
                char_seq = ' '.join(list(word)) + ' </w>'
                word_freqs[char_seq] += 1

        if verbose:
            print("初始状态（词 → 字符序列 + 频率）:")
            for word, freq in word_freqs.most_common(10):
                print(f"  '{word}' : {freq}")
            print()

        # Step 2: 反复合并最高频 pair
        for step in range(num_merges):
            # 统计所有相邻 pair 的频率
            pair_freqs = Counter()
            for word, freq in word_freqs.items():
                tokens = word.split()
                for j in range(len(tokens) - 1):
                    pair_freqs[(tokens[j], tokens[j + 1])] += freq

            if not pair_freqs:
                if verbose:
                    print(f"没有更多可合并的 pair，停止。")
                break

            # 找出最高频 pair
            best_pair = pair_freqs.most_common(1)[0]
            pair, freq = best_pair

            if freq < 2:
                if verbose:
                    print(f"最高频 pair 频率 < 2，停止。")
                break

            merged = pair[0] + pair[1]
            if verbose:
                print(f"Step {step + 1:>2}: 合并 ('{pair[0]}', '{pair[1]}') → "
                      f"'{merged}' (频率={freq})")

            # 记录合并规则
            self.merges[pair] = merged
            self.merge_order.append(pair)

            # 在所有词中执行合并
            new_word_freqs = Counter()
            for word, f in word_freqs.items():
                new_word = word.replace(f'{pair[0]} {pair[1]}', merged)
                new_word_freqs[new_word] = f
            word_freqs = new_word_freqs

        # 构建最终词表
        all_tokens = set()
        for word in word_freqs:
            for token in word.split():
                all_tokens.add(token)

        # 添加所有基本字符（确保能处理任何输入）
        for text in corpus:
            for char in text:
                if char != ' ':
                    all_tokens.add(char)
        all_tokens.add('</w>')

        self.vocab = {token: idx for idx, token in enumerate(sorted(all_tokens))}

        if verbose:
            print(f"\n最终词表 ({len(self.vocab)} 个 Token):")
            for token, idx in self.vocab.items():
                print(f"  [{idx:3d}] '{token}'")
            print()

    def tokenize(self, text: str) -> list[str]:
        """
        对输入文本进行 BPE 分词

        流程:
        1. 将每个词拆成字符
        2. 按训练时的合并顺序，依次尝试合并
        """
        all_tokens = []
        for word in text.strip().split():
            tokens = list(word) + ['</w>']

            # 按照训练时的合并顺序，依次应用合并规则
            for pair in self.merge_order:
                i = 0
                while i < len(tokens) - 1:
                    if tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                        tokens = tokens[:i] + [self.merges[pair]] + tokens[i + 2:]
                    else:
                        i += 1
            all_tokens.extend(tokens)

        return all_tokens

    def encode(self, text: str) -> list[int]:
        """文本 → Token IDs"""
        tokens = self.tokenize(text)
        return [self.vocab.get(t, 0) for t in tokens]

    def decode(self, ids: list[int]) -> str:
        """Token IDs → 文本"""
        id_to_token = {v: k for k, v in self.vocab.items()}
        tokens = [id_to_token.get(i, '?') for i in ids]
        text = ''.join(tokens).replace('</w>', ' ')
        return text.strip()


def bpe_demo():
    """BPE 分词器完整演示"""
    print("=" * 60)
    print("4.2 BPE 分词器：从零实现")
    print("=" * 60)
    print()

    # 训练语料
    corpus = [
        "low lower lowest",
        "new newer newest",
        "show showed showing",
        "low low low lower",
        "new new newer newest",
    ]

    print("训练语料:")
    for text in corpus:
        print(f"  '{text}'")
    print()

    # 训练 BPE
    bpe = SimpleBPE()
    bpe.train(corpus, num_merges=15)

    # 测试分词
    test_texts = [
        "low",
        "lower",
        "lowest",
        "newer",
        "showed",
        "slow",      # 未见过的词
        "newest",
    ]

    print("=" * 60)
    print("分词测试")
    print("=" * 60)

    for text in test_texts:
        tokens = bpe.tokenize(text)
        ids = bpe.encode(text)
        decoded = bpe.decode(ids)
        print(f"\n  输入: '{text}'")
        print(f"  Token: {tokens}")
        print(f"  IDs:   {ids}")
        print(f"  解码:  '{decoded}'")

    # 验证编码-解码一致性
    print(f"\n--- 编码-解码一致性验证 ---")
    for text in test_texts:
        ids = bpe.encode(text)
        decoded = bpe.decode(ids)
        match = "✅" if decoded == text else "❌"
        print(f"  '{text}' → {ids} → '{decoded}' {match}")


def bpe_vs_variants():
    """4.2.3 BPE 变体对比"""
    print()
    print("=" * 60)
    print("4.2.3 BPE 变体对比")
    print("=" * 60)

    variants = [
        ("标准 BPE", "GPT-2, GPT-3", "按频率合并，字节级操作"),
        ("WordPiece", "BERT", "按似然度合并，使用 ## 前缀"),
        ("Unigram", "T5, XLNet", "从大词表开始，逐步删减"),
        ("SentencePiece", "LLaMA, Qwen", "支持 BPE/Unigram，直接处理原文"),
    ]

    print(f"\n{'变体':<16} {'使用模型':<20} {'特点'}")
    print("-" * 70)
    for name, models, desc in variants:
        print(f"  {name:<14} {models:<20} {desc}")

    print(f"\n💡 SentencePiece 是目前工业界最常用的 Tokenizer:")
    print(f"   - 不需要预分词，直接处理原始文本")
    print(f"   - 对中文、日文等非空格分隔语言更友好")
    print(f"   - LLaMA 和 Qwen 都使用 SentencePiece")
    print()


def main():
    """运行所有示例"""
    print("╔══════════════════════════════════════════════════════╗")
    print("║     第4章 词嵌入与 Tokenizer —— 编码与 BPE 篇       ║")
    print("║     理解文本如何变成数字                              ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    encoding_basics()
    tokenization_strategies()
    bpe_demo()
    bpe_vs_variants()

    print("=" * 60)
    print("✅ 编码基础与 BPE 分词器演示完成！")
    print("   接下来运行 hf_tokenizer_demo.py 学习 HuggingFace Tokenizer")
    print("=" * 60)


if __name__ == "__main__":
    main()
