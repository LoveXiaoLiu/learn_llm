"""
第7章 预训练数据工程 —— 数据加载
运行方式: python data_loading.py

本脚本覆盖:
- 从 HuggingFace Datasets 加载数据
- 流式加载（适合大数据集）
- 数据集基本探索
- 多种数据源对比

⚠️ 注意: 部分数据集较大，首次运行需要下载
"""

import os


def load_wiki_sample():
    """加载维基百科样例数据"""
    print("=" * 60)
    print("7.1.2 从 HuggingFace 加载数据集")
    print("=" * 60)

    try:
        from datasets import load_dataset
    except ImportError:
        print("\n  ❌ 请先安装 datasets: pip install datasets")
        return

    # 使用 wikipedia 数据集的中文部分（流式加载）
    print(f"\n  加载中文维基百科（流式模式，不下载全部数据）...")

    try:
        wiki = load_dataset(
            "wikipedia", "20220301.zh",
            split="train",
            streaming=True,
            trust_remote_code=True,
        )

        print(f"\n  前 3 篇文章:")
        for i, example in enumerate(wiki):
            title = example.get('title', 'N/A')
            text = example.get('text', '')
            word_count = len(text)
            print(f"\n  [{i + 1}] 标题: {title}")
            print(f"      长度: {word_count} 字")
            print(f"      内容: {text[:150]}...")
            if i >= 2:
                break

    except Exception as e:
        print(f"  ⚠️ 加载维基百科失败: {e}")
        print(f"  尝试加载替代数据集...")
        load_alternative_dataset()


def load_alternative_dataset():
    """加载替代数据集（网络问题时使用）"""
    try:
        from datasets import load_dataset

        # TinyStories 是一个轻量级数据集，下载快
        print(f"\n  加载 TinyStories 数据集...")
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

        for i, example in enumerate(ds):
            text = example.get('text', '')
            print(f"\n  [{i + 1}] 长度: {len(text)} 字符")
            print(f"      内容: {text[:150]}...")
            if i >= 2:
                break

    except Exception as e:
        print(f"  ⚠️ 加载替代数据集也失败: {e}")
        print(f"  使用本地模拟数据继续演示")
        demo_with_local_data()


def demo_with_local_data():
    """使用本地模拟数据演示"""
    print(f"\n--- 使用本地模拟数据 ---")

    sample_texts = [
        {
            "title": "人工智能",
            "text": "人工智能（Artificial Intelligence，简称AI）是计算机科学的一个分支，"
                    "致力于开发能够模拟、延伸和扩展人的智能的理论、方法、技术及应用系统。"
                    "人工智能的研究始于1956年达特茅斯会议，此后经历了多次发展高潮和低谷。"
                    "近年来，随着深度学习技术的突破，人工智能在图像识别、自然语言处理、"
                    "自动驾驶等领域取得了显著进展。",
        },
        {
            "title": "大语言模型",
            "text": "大语言模型（Large Language Model，简称LLM）是一种基于Transformer架构的"
                    "神经网络模型，通过在大规模文本数据上进行预训练来学习语言的统计规律。"
                    "代表性的大语言模型包括GPT系列、LLaMA系列、Qwen系列等。"
                    "这些模型具有强大的文本理解和生成能力，能够执行翻译、摘要、问答、"
                    "代码生成等多种任务。",
        },
        {
            "title": "Transformer",
            "text": "Transformer是由Google在2017年提出的一种神经网络架构。"
                    "与传统的循环神经网络（RNN）不同，Transformer完全基于注意力机制，"
                    "能够并行处理序列中的所有位置，大大提高了训练效率。"
                    "Transformer已成为自然语言处理领域的主流架构，"
                    "并被广泛应用于计算机视觉等其他领域。",
        },
    ]

    for i, doc in enumerate(sample_texts):
        print(f"\n  [{i + 1}] 标题: {doc['title']}")
        print(f"      长度: {len(doc['text'])} 字")
        print(f"      内容: {doc['text'][:150]}...")

    return sample_texts


def dataset_statistics():
    """数据集统计信息"""
    print()
    print("=" * 60)
    print("常用预训练数据集统计")
    print("=" * 60)

    datasets_info = [
        ("Wikipedia (中文)", "~2GB", "~4M 篇", "高质量百科", "开源"),
        ("Common Crawl", "~PB级", "数十亿网页", "网页爬虫", "开源"),
        ("The Stack v2", "~6TB", "多种编程语言", "代码", "开源"),
        ("CulturaX", "~6.3TB", "167种语言", "清洗后CC", "开源"),
        ("Wanjuan (万卷)", "~600GB", "中文多领域", "中文预训练", "开源"),
        ("SkyPile (天工)", "~600GB", "中文网页", "中文预训练", "开源"),
        ("TinyStories", "~2GB", "英文儿童故事", "小模型实验", "开源"),
        ("RedPajama-v2", "~30TB", "多语言网页", "开放复现", "开源"),
    ]

    print(f"\n  {'数据集':<22} {'规模':>8} {'内容':>14} {'用途':>14} {'许可'}")
    print("  " + "-" * 72)
    for name, size, content, usage, license_ in datasets_info:
        print(f"  {name:<22} {size:>8} {content:>14} {usage:>14} {license_}")

    # Mac 上的实践建议
    print(f"\n  Mac 上的实践建议（M3 Pro 36GB）:")
    print(f"  ┌─────────────┬──────────┬───────────┬──────────────────┐")
    print(f"  │ 场景         │ 数据量    │ Token 数   │ 训练时间（估计）  │")
    print(f"  ├─────────────┼──────────┼───────────┼──────────────────┤")
    print(f"  │ 快速实验     │  10 MB   │   ~5M     │ 几分钟           │")
    print(f"  │ 小规模预训练 │  100 MB  │   ~50M    │ 1-2 小时         │")
    print(f"  │ 认真预训练   │  1 GB    │   ~500M   │ 半天到一天       │")
    print(f"  │ 完整实验     │  5-10 GB │   ~2-5B   │ 几天             │")
    print(f"  └─────────────┴──────────┴───────────┴──────────────────┘")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第7章 预训练数据工程 —— 数据加载                     ║")
    print("║     从 HuggingFace 加载和探索训练数据                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    load_wiki_sample()
    dataset_statistics()

    print("=" * 60)
    print("✅ 数据加载演示完成！")
    print("   接下来运行 data_cleaning.py 学习数据清洗")
    print("=" * 60)


if __name__ == "__main__":
    main()
