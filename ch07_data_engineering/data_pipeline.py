"""
第7章 预训练数据工程 —— 端到端数据处理流水线
运行方式: python data_pipeline.py

本脚本覆盖:
- 完整的数据处理流水线（加载→清洗→去重→Tokenize→打包→保存）
- 序列打包（Packing）
- 数据混合策略
- 训练数据格式
- 数据集统计与验证
"""

import os
import hashlib
import numpy as np
from pathlib import Path

from data_cleaning import clean_text, deduplicate_texts


# ============================================================
# 7.4 Tokenize 与打包
# ============================================================

def tokenize_texts(texts: list[str], tokenizer) -> list[list[int]]:
    """
    批量 Tokenize 文本

    Args:
        texts: 清洗后的文本列表
        tokenizer: HuggingFace Tokenizer

    Returns:
        Token ID 列表的列表
    """
    token_ids_list = []
    total_tokens = 0

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        token_ids_list.append(ids)
        total_tokens += len(ids)

    return token_ids_list, total_tokens


def pack_sequences(
    token_ids_list: list[list[int]],
    max_length: int,
    eos_token_id: int,
) -> list[list[int]]:
    """
    将多个文档的 Token 序列打包成固定长度

    文档之间用 EOS Token 分隔:
    [Doc1_tokens] [EOS] [Doc2_tokens] [EOS] [Doc3_tokens...]

    Args:
        token_ids_list: 多个文档的 Token ID 列表
        max_length: 目标序列长度
        eos_token_id: EOS Token ID

    Returns:
        打包后的序列列表，每个长度 = max_length
    """
    packed = []
    current_sequence = []

    for token_ids in token_ids_list:
        # 在文档末尾添加 EOS
        doc_with_eos = token_ids + [eos_token_id]

        for token in doc_with_eos:
            current_sequence.append(token)

            if len(current_sequence) == max_length:
                packed.append(current_sequence)
                current_sequence = []

    # 丢弃最后一个不完整的序列（避免 padding 的复杂性）
    # 在大规模预训练中，这样丢弃的数据量可以忽略不计
    if current_sequence:
        # 可选: 用 EOS 填充到 max_length
        # current_sequence += [eos_token_id] * (max_length - len(current_sequence))
        # packed.append(current_sequence)
        pass

    return packed


def save_binary_dataset(packed_sequences: list[list[int]], output_path: str):
    """
    保存为二进制格式（支持内存映射）

    格式: 连续的 uint16 数组
    每 max_length 个 uint16 为一个训练样本
    """
    data = np.array(packed_sequences, dtype=np.uint16)
    data.tofile(output_path)

    file_size = os.path.getsize(output_path)
    return {
        'path': output_path,
        'num_sequences': len(packed_sequences),
        'seq_length': len(packed_sequences[0]) if packed_sequences else 0,
        'file_size_mb': file_size / (1024 * 1024),
        'total_tokens': data.size,
    }


def load_binary_dataset(path: str, seq_length: int) -> np.ndarray:
    """
    加载二进制数据集（内存映射模式）

    Returns:
        形状为 [num_sequences, seq_length] 的数组
    """
    data = np.fromfile(path, dtype=np.uint16)
    num_sequences = len(data) // seq_length
    data = data[:num_sequences * seq_length]
    return data.reshape(num_sequences, seq_length)


# ============================================================
# 7.5 数据混合
# ============================================================

def data_mix_demo():
    """数据混合策略演示"""
    print("=" * 60)
    print("7.5 数据混合策略")
    print("=" * 60)

    data_mix = {
        "中文网页": {"ratio": 0.30, "tokens": "5.4T"},
        "英文网页": {"ratio": 0.25, "tokens": "4.5T"},
        "代码":     {"ratio": 0.20, "tokens": "3.6T"},
        "中文百科": {"ratio": 0.10, "tokens": "1.8T"},
        "英文百科": {"ratio": 0.05, "tokens": "0.9T"},
        "数学":     {"ratio": 0.05, "tokens": "0.9T"},
        "对话":     {"ratio": 0.05, "tokens": "0.9T"},
    }

    print(f"\n  典型预训练数据配比 (参考 Qwen 风格):")
    print(f"  {'数据源':<12} {'比例':>6} {'Token数':>8}")
    print("  " + "-" * 30)
    for source, info in data_mix.items():
        bar = "█" * int(info['ratio'] * 40)
        print(f"  {source:<12} {info['ratio']:>5.0%} {info['tokens']:>8} {bar}")

    # 温度采样调节
    import math

    print(f"\n  温度采样调节（提升小数据源的采样概率）:")
    raw_ratios = [v['ratio'] for v in data_mix.values()]
    sources = list(data_mix.keys())

    for temp in [0.5, 0.7, 1.0, 1.5]:
        adjusted = [r ** (1 / temp) for r in raw_ratios]
        total = sum(adjusted)
        adjusted = [r / total for r in adjusted]

        print(f"\n  T={temp}:")
        for source, orig, adj in zip(sources, raw_ratios, adjusted):
            change = "↑" if adj > orig else "↓" if adj < orig else "="
            print(f"    {source:<10}: {orig:.0%} → {adj:.0%} {change}")

    print(f"\n💡 T < 1: 放大小数据源的比例（如数学、代码）")
    print(f"💡 T > 1: 缩小小数据源的比例，让大数据源占主导")
    print(f"💡 T = 1: 保持原始比例")
    print()


# ============================================================
# 7.6 端到端流水线
# ============================================================

def run_pipeline():
    """运行完整的数据处理流水线"""
    print("=" * 60)
    print("7.6 端到端数据处理流水线")
    print("=" * 60)

    # === Step 1: 准备样例数据 ===
    print(f"\n  Step 1: 准备样例数据")
    sample_texts = [
        "人工智能（Artificial Intelligence，简称AI）是计算机科学的一个分支，"
        "致力于开发能够模拟、延伸和扩展人的智能的理论、方法、技术及应用系统。"
        "人工智能的研究始于1956年达特茅斯会议。",

        "大语言模型（Large Language Model，简称LLM）是一种基于Transformer架构的"
        "神经网络模型，通过在大规模文本数据上进行预训练来学习语言的统计规律。"
        "代表性的大语言模型包括GPT系列、LLaMA系列、Qwen系列等。",

        "深度学习是机器学习的一个重要分支，它使用多层神经网络来自动学习数据的"
        "层次化表示。深度学习在图像识别、语音识别、自然语言处理等领域取得了"
        "突破性进展，推动了人工智能的快速发展。",

        "自然语言处理（NLP）是人工智能的核心子领域之一，研究如何让计算机理解、"
        "生成和分析人类语言。近年来，基于Transformer的预训练语言模型极大地提升了"
        "NLP任务的性能水平。",

        "Transformer是由Google在2017年提出的神经网络架构。与传统的RNN不同，"
        "Transformer完全基于注意力机制（Attention），能够并行处理序列中的所有位置。"
        "这种架构已成为自然语言处理和计算机视觉等领域的主流选择。",

        "<html><p>这是一段低质量的HTML文本</p></html>",  # 应该被过滤

        "你好",  # 太短，应该被过滤

        "人工智能（Artificial Intelligence，简称AI）是计算机科学的一个分支，"
        "致力于开发能够模拟、延伸和扩展人的智能的理论、方法、技术及应用系统。"
        "人工智能的研究始于1956年达特茅斯会议。",  # 与第一条重复

        "注意力机制是Transformer的核心组件。它允许模型在处理每个Token时，"
        "能够选择性地关注输入序列中的其他位置。多头注意力进一步增强了模型的"
        "表达能力，让不同的注意力头学习不同的关系模式。",
    ]

    print(f"  原始文档数: {len(sample_texts)}")

    # === Step 2: 清洗 ===
    print(f"\n  Step 2: 文本清洗")
    cleaned_texts = []
    filtered_count = 0
    for text in sample_texts:
        result = clean_text(text)
        if result is not None:
            cleaned_texts.append(result)
        else:
            filtered_count += 1

    print(f"  清洗后: {len(cleaned_texts)} 篇 (过滤 {filtered_count} 篇)")

    # === Step 3: 去重 ===
    print(f"\n  Step 3: 去重")
    deduped_texts = deduplicate_texts(cleaned_texts, threshold=0.5, num_hashes=64)
    dup_count = len(cleaned_texts) - len(deduped_texts)
    print(f"  去重后: {len(deduped_texts)} 篇 (去除 {dup_count} 篇重复)")

    # === Step 4: Tokenize ===
    print(f"\n  Step 4: Tokenize")

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
        eos_token_id = tokenizer.eos_token_id or 0
    except Exception:
        print(f"  ⚠️ 无法加载 Tokenizer，使用简单的字符级 Tokenize")
        tokenizer = None
        eos_token_id = 0

    if tokenizer:
        token_ids_list, total_tokens = tokenize_texts(deduped_texts, tokenizer)
    else:
        # 简单的字符级 fallback
        token_ids_list = [[ord(c) % 1000 for c in text] for text in deduped_texts]
        total_tokens = sum(len(ids) for ids in token_ids_list)

    print(f"  总 Token 数: {total_tokens:,}")
    for i, ids in enumerate(token_ids_list):
        print(f"    文档 {i}: {len(ids)} tokens")

    # === Step 5: 打包 ===
    print(f"\n  Step 5: 序列打包")
    max_length = 128  # 演示用较短的序列
    packed = pack_sequences(token_ids_list, max_length, eos_token_id)
    print(f"  打包后: {len(packed)} 个序列 × {max_length} tokens")

    if packed:
        # 展示第一个打包序列
        first_seq = packed[0]
        eos_positions = [i for i, t in enumerate(first_seq) if t == eos_token_id]
        print(f"  第一个序列的 EOS 位置: {eos_positions}")
        if tokenizer:
            decoded = tokenizer.decode(first_seq[:50])
            print(f"  前50个Token解码: '{decoded[:100]}...'")

    # === Step 6: 保存 ===
    print(f"\n  Step 6: 保存")
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = str(output_dir / "train.bin")

    if packed:
        stats = save_binary_dataset(packed, output_path)
        print(f"  保存路径: {stats['path']}")
        print(f"  序列数: {stats['num_sequences']}")
        print(f"  序列长度: {stats['seq_length']}")
        print(f"  总 Token 数: {stats['total_tokens']:,}")
        print(f"  文件大小: {stats['file_size_mb']:.2f} MB")

        # 验证：重新加载并检查
        print(f"\n  验证: 重新加载数据")
        loaded = load_binary_dataset(output_path, max_length)
        print(f"  加载形状: {loaded.shape}")
        print(f"  第一个序列前10个Token: {loaded[0, :10].tolist()}")
        print(f"  一致性: {'✅' if list(loaded[0]) == packed[0] else '❌'}")
    else:
        print(f"  ⚠️ 没有打包的序列可保存")

    # 流水线统计
    print(f"\n" + "=" * 60)
    print(f"  流水线统计:")
    print(f"  ┌──────────────┬───────────┐")
    print(f"  │ 步骤          │ 文档/序列数 │")
    print(f"  ├──────────────┼───────────┤")
    print(f"  │ 原始数据      │ {len(sample_texts):>9} │")
    print(f"  │ 清洗后        │ {len(cleaned_texts):>9} │")
    print(f"  │ 去重后        │ {len(deduped_texts):>9} │")
    print(f"  │ 打包后(序列)  │ {len(packed):>9} │")
    print(f"  │ 总Token数     │ {total_tokens:>9,} │")
    print(f"  └──────────────┴───────────┘")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第7章 预训练数据工程 —— 端到端流水线                  ║")
    print("║     加载 → 清洗 → 去重 → Tokenize → 打包 → 保存         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    run_pipeline()
    data_mix_demo()

    print("=" * 60)
    print("✅ 数据处理流水线演示完成！")
    print()
    print("📚 第7章所有代码:")
    print("   data_loading.py  → 数据加载与探索")
    print("   data_cleaning.py → 清洗规则 + MinHash 去重")
    print("   data_pipeline.py → 端到端流水线")
    print()
    print("   下一章: 第8章 预训练实战")
    print("=" * 60)


if __name__ == "__main__":
    main()
