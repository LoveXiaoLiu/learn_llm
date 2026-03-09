"""
第7章 预训练数据工程 —— 数据清洗与去重
运行方式: python data_cleaning.py

本脚本覆盖:
- 文本清洗规则实现
- 质量评估指标
- MinHash 近似去重
- 清洗效果统计
"""

import re
import hashlib
from collections import Counter


# ============================================================
# 7.2 文本清洗
# ============================================================

def clean_text(text: str, min_length: int = 50) -> str | None:
    """
    对单个文本进行清洗

    Args:
        text: 原始文本
        min_length: 最小文本长度

    Returns:
        清洗后的文本，或 None（表示应该丢弃）
    """
    if not text or not isinstance(text, str):
        return None

    # 1. 基本清理
    text = text.strip()

    # 2. 去除 HTML 标签
    text = re.sub(r'<[^>]+>', '', text)

    # 3. 去除 URL
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)

    # 4. 去除邮箱
    text = re.sub(r'\S+@\S+\.\S+', '', text)

    # 5. 去除连续特殊字符（3个以上）
    text = re.sub(r'[^\w\s\u4e00-\u9fff。，！？；：""''（）【】、,.!?;:\'\"()\[\]\-]{3,}', ' ', text)

    # 6. 规范空白字符
    text = re.sub(r'[ \t]+', ' ', text)  # 多个空格合并为一个
    text = re.sub(r'\n{3,}', '\n\n', text)  # 多个空行合并为两个
    text = text.strip()

    # 7. 长度过滤
    if len(text) < min_length:
        return None

    # 8. 质量检查
    quality = assess_quality(text)
    if not quality['pass']:
        return None

    return text


def assess_quality(text: str) -> dict:
    """
    评估文本质量

    Returns:
        dict: 包含各项指标和是否通过
    """
    total_chars = len(text)
    if total_chars == 0:
        return {'pass': False, 'reason': '空文本'}

    # 标点符号比例
    punct_chars = len(re.findall(r'[。，！？；：,.!?;:\-]', text))
    punct_ratio = punct_chars / total_chars

    # 数字比例
    digit_chars = len(re.findall(r'\d', text))
    digit_ratio = digit_chars / total_chars

    # 中文字符比例（用于中文文本质量检测）
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    chinese_ratio = chinese_chars / total_chars

    # 英文字母比例
    alpha_chars = len(re.findall(r'[a-zA-Z]', text))
    alpha_ratio = alpha_chars / total_chars

    # 重复行比例
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    if len(lines) > 3:
        unique_lines = set(lines)
        unique_ratio = len(unique_lines) / len(lines)
    else:
        unique_ratio = 1.0

    # n-gram 重复率
    words = text.split()
    if len(words) > 10:
        ngram_dup_ratio = calculate_ngram_repetition(words, n=5)
    else:
        ngram_dup_ratio = 0.0

    # 综合判断
    reasons = []
    passed = True

    # 标点太少（可能不是正常文本）
    if total_chars > 100 and punct_ratio < 0.003:
        reasons.append(f'标点比例过低({punct_ratio:.4f})')
        passed = False

    # 数字太多（可能是表格/数据）
    if digit_ratio > 0.5:
        reasons.append(f'数字比例过高({digit_ratio:.2f})')
        passed = False

    # 重复行太多
    if unique_ratio < 0.5:
        reasons.append(f'重复行过多(唯一率{unique_ratio:.2f})')
        passed = False

    # n-gram 重复率过高
    if ngram_dup_ratio > 0.3:
        reasons.append(f'n-gram重复率过高({ngram_dup_ratio:.2f})')
        passed = False

    return {
        'pass': passed,
        'reason': '; '.join(reasons) if reasons else 'OK',
        'punct_ratio': punct_ratio,
        'digit_ratio': digit_ratio,
        'chinese_ratio': chinese_ratio,
        'alpha_ratio': alpha_ratio,
        'unique_line_ratio': unique_ratio,
        'ngram_dup_ratio': ngram_dup_ratio,
    }


def calculate_ngram_repetition(words: list, n: int = 5) -> float:
    """计算 n-gram 重复率"""
    if len(words) < n:
        return 0.0

    ngrams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    total = len(ngrams)
    unique = len(set(ngrams))

    if total == 0:
        return 0.0

    return 1 - unique / total


def demo_cleaning():
    """演示文本清洗"""
    print("=" * 60)
    print("7.2 文本清洗规则演示")
    print("=" * 60)

    test_cases = [
        (
            "正常文本",
            "人工智能（Artificial Intelligence，简称AI）是计算机科学的一个分支，"
            "致力于开发能够模拟、延伸和扩展人的智能的理论、方法、技术及应用系统。"
            "近年来，随着深度学习技术的突破，人工智能在各领域取得了显著进展。"
        ),
        (
            "包含HTML",
            "<html><body><p>这是一段包含 <b>HTML 标签</b> 的文本。</p>"
            "<div class='ad'>广告内容</div>"
            "人工智能是一个重要的研究方向，涉及机器学习、深度学习等技术。"
            "它的应用范围非常广泛，包括自然语言处理、计算机视觉等。</body></html>"
        ),
        (
            "包含URL",
            "请访问 https://www.example.com/page?id=123 获取更多信息。"
            "人工智能技术正在改变世界。更多详情请联系 contact@ai-lab.org。"
            "深度学习是人工智能的核心技术之一，已在多个领域取得突破。"
        ),
        (
            "文本太短",
            "你好世界"
        ),
        (
            "数字过多",
            "12345678901234567890 " * 20
        ),
        (
            "重复行",
            "这是一行文本。\n" * 20
        ),
        (
            "无标点",
            "这是一段没有任何标点符号的文本它读起来很不自然因为中文如果没有标点符号"
            "就很难断句理解所以这种文本通常质量不高应该被过滤掉避免影响模型训练效果"
        ),
    ]

    passed = 0
    filtered = 0

    for name, text in test_cases:
        result = clean_text(text)
        quality = assess_quality(text)

        if result is not None:
            status = "✅ 通过"
            passed += 1
        else:
            status = "❌ 过滤"
            filtered += 1

        print(f"\n  [{name}] {status}")
        print(f"    原始长度: {len(text)} 字符")
        if result:
            print(f"    清洗后: {len(result)} 字符")
            print(f"    内容: {result[:80]}...")
        print(f"    质量: {quality['reason']}")
        if not quality['pass']:
            for key in ['punct_ratio', 'digit_ratio', 'unique_line_ratio', 'ngram_dup_ratio']:
                if key in quality:
                    print(f"      {key}: {quality[key]:.4f}")

    print(f"\n  统计: {passed} 通过, {filtered} 过滤 (共 {len(test_cases)} 条)")
    print()


# ============================================================
# 7.3 数据去重
# ============================================================

def get_ngrams(text: str, n: int = 5) -> set:
    """提取文本的 n-gram 集合（用于 MinHash）"""
    words = text.split()
    if len(words) < n:
        return set()
    return set(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def minhash_signature(ngrams: set, num_hashes: int = 128) -> list:
    """
    计算 MinHash 签名

    Args:
        ngrams: n-gram 集合
        num_hashes: 哈希函数数量（越多越准确，但越慢）

    Returns:
        签名列表
    """
    if not ngrams:
        return [float('inf')] * num_hashes

    signatures = []
    for i in range(num_hashes):
        min_hash = float('inf')
        for ngram in ngrams:
            h = int(hashlib.md5(
                (str(i) + str(ngram)).encode('utf-8')
            ).hexdigest(), 16) % (2 ** 32)
            min_hash = min(min_hash, h)
        signatures.append(min_hash)
    return signatures


def jaccard_similarity(set1: set, set2: set) -> float:
    """计算 Jaccard 相似度（精确值）"""
    if not set1 or not set2:
        return 0.0
    intersection = set1 & set2
    union = set1 | set2
    return len(intersection) / len(union)


def minhash_jaccard(sig1: list, sig2: list) -> float:
    """从 MinHash 签名估算 Jaccard 相似度"""
    return sum(a == b for a, b in zip(sig1, sig2)) / len(sig1)


def deduplicate_texts(texts: list[str], threshold: float = 0.8, num_hashes: int = 128) -> list[str]:
    """
    使用 MinHash 对文本进行近似去重

    Args:
        texts: 文本列表
        threshold: Jaccard 相似度阈值
        num_hashes: MinHash 哈希函数数量

    Returns:
        去重后的文本列表
    """
    print(f"  正在计算 MinHash 签名...")
    ngrams_list = [get_ngrams(text) for text in texts]
    signatures = [minhash_signature(ng, num_hashes) for ng in ngrams_list]

    # 标记重复文档
    is_duplicate = [False] * len(texts)

    print(f"  正在比较文档对...")
    for i in range(len(texts)):
        if is_duplicate[i]:
            continue
        for j in range(i + 1, len(texts)):
            if is_duplicate[j]:
                continue
            # 用 MinHash 估算相似度
            sim = minhash_jaccard(signatures[i], signatures[j])
            if sim >= threshold:
                is_duplicate[j] = True
                print(f"    文档 {j} 与文档 {i} 重复 (相似度={sim:.3f})")

    result = [text for text, dup in zip(texts, is_duplicate) if not dup]
    return result


def demo_deduplication():
    """演示去重"""
    print("=" * 60)
    print("7.3 数据去重（MinHash）")
    print("=" * 60)

    # 模拟带有重复的文档集
    texts = [
        "人工智能是计算机科学的一个分支，致力于开发能够模拟人类智能的系统。它的研究范围包括机器学习、深度学习、自然语言处理等多个领域。",
        "深度学习是机器学习的一个子领域，使用多层神经网络来学习数据的层次化表示。近年来在图像识别和自然语言处理中取得了突破性进展。",
        "人工智能是计算机科学的一个分支，致力于开发能够模拟人类智能的系统。它的研究范围包括机器学习、深度学习、自然语言处理等多个领域。",  # 完全重复
        "人工智能是计算机科学的重要分支，致力于开发能够模仿人类智能的系统。研究范围包括机器学习、深度学习、自然语言处理等领域。",  # 近似重复
        "Transformer 是一种基于注意力机制的神经网络架构，由 Google 在 2017 年提出。它彻底改变了自然语言处理领域的发展方向。",
    ]

    print(f"\n  原始文档数: {len(texts)}")
    for i, text in enumerate(texts):
        print(f"    [{i}] ({len(text)}字) {text[:60]}...")

    # 精确去重
    print(f"\n--- 精确去重（哈希比较）---")
    seen_hashes = set()
    exact_dedup = []
    for text in texts:
        h = hashlib.md5(text.encode('utf-8')).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            exact_dedup.append(text)
    print(f"  精确去重后: {len(exact_dedup)} 篇 (去掉了 {len(texts) - len(exact_dedup)} 篇完全重复)")

    # MinHash 近似去重
    print(f"\n--- MinHash 近似去重 ---")
    # 先展示相似度矩阵
    print(f"\n  文档间 Jaccard 相似度矩阵:")
    ngrams_list = [get_ngrams(text) for text in texts]

    print(f"  {'':>6}", end="")
    for i in range(len(texts)):
        print(f"  [{i}]  ", end="")
    print()

    for i in range(len(texts)):
        print(f"  [{i}]  ", end="")
        for j in range(len(texts)):
            sim = jaccard_similarity(ngrams_list[i], ngrams_list[j])
            print(f"  {sim:.2f} ", end="")
        print()

    # 执行去重
    deduped = deduplicate_texts(texts, threshold=0.5)
    print(f"\n  MinHash 去重后: {len(deduped)} 篇")
    for i, text in enumerate(deduped):
        print(f"    [{i}] {text[:60]}...")

    print(f"\n💡 MinHash 的优势:")
    print(f"   - 时间复杂度: O(n × num_hashes) 而非 O(n²)")
    print(f"   - 可以检测近似重复（不仅是完全相同）")
    print(f"   - 通过 LSH（局部敏感哈希）可进一步加速")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第7章 预训练数据工程 —— 数据清洗与去重               ║")
    print("║     构建高质量预训练数据                                 ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_cleaning()
    demo_deduplication()

    print("=" * 60)
    print("✅ 数据清洗与去重演示完成！")
    print("   接下来运行 data_pipeline.py 完成端到端数据处理")
    print("=" * 60)


if __name__ == "__main__":
    main()
