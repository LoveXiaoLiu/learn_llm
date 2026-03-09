"""
第1章 - 示例 3：主流大模型架构对比 & Next Token Prediction 理解
================================================================

通过对比 GPT-2、LLaMA-2、Qwen2.5 等模型的架构配置，
直观感受大模型从 2018 到 2024 年的演进路线。

同时通过简单的代码演示，理解 Next Token Prediction 的核心思想。

运行方式:
    python model_overview.py

无需 GPU，无需安装额外依赖。
"""


def demonstrate_tokenization():
    """
    展示 Token 的概念
    Token 是大模型处理文本的最小单位，不完全等同于"词"
    """
    print("=" * 60)
    print("📖 理解 Token：文本是如何被切分的？")
    print("=" * 60)
    print()
    
    text_en = "Hello, I love large language models!"
    text_cn = "我喜欢学习大语言模型"
    
    # 方法1：字符级切分
    print("【方法1】字符级切分（Character-level）")
    char_tokens = list(text_en)
    print(f"  英文: '{text_en}'")
    print(f"  切分: {char_tokens}")
    print(f"  Token 数: {len(char_tokens)}")
    print()
    
    # 方法2：词级切分
    print("【方法2】词级切分（Word-level）")
    word_tokens = text_en.split()
    print(f"  英文: '{text_en}'")
    print(f"  切分: {word_tokens}")
    print(f"  Token 数: {len(word_tokens)}")
    print()
    
    # 方法3：子词切分（现代 LLM 使用）
    print("【方法3】子词切分（Subword-level）— 现代 LLM 的方式")
    print(f"  英文: '{text_en}'")
    print(f"  可能切分为: ['Hello', ',', ' I', ' love', ' large', ' language', ' models', '!']")
    print(f"  中文: '{text_cn}'")
    print(f"  可能切分为: ['我', '喜欢', '学习', '大', '语言', '模型']")
    print(f"  （具体取决于模型的 Tokenizer 和词表）")
    print()
    
    print("💡 关键理解:")
    print("  1. 不同的切分方式会影响模型的能力和效率")
    print("  2. 子词切分是平衡词表大小和覆盖率的最佳方案")
    print("  3. 中文通常按字或常用词组切分")
    print("  4. 我们在第4章会深入学习 BPE 等分词算法")
    print()


def next_token_prediction_demo():
    """
    模拟大模型的核心工作原理：Next Token Prediction
    
    核心思想：给定一段文本，预测下一个最可能的 Token
    整个预训练过程就是在优化这个预测能力
    """
    print("=" * 60)
    print("🎯 Next Token Prediction — 大模型的核心思想")
    print("=" * 60)
    print()
    
    # 示例1：简单的续写
    examples = [
        {
            "input": "今天天气真",
            "predictions": {
                "好":   0.45,
                "不":   0.20,
                "的":   0.10,
                "热":   0.08,
                "冷":   0.05,
                "棒":   0.04,
                "差":   0.03,
                "其他": 0.05,
            }
        },
        {
            "input": "法国的首都是",
            "predictions": {
                "巴黎":   0.85,
                "一个":   0.05,
                "法国":   0.03,
                "欧洲":   0.02,
                "世界":   0.02,
                "其他":   0.03,
            }
        },
        {
            "input": "1 + 1 =",
            "predictions": {
                "2":     0.90,
                " 2":    0.05,
                "二":    0.02,
                "two":   0.01,
                "其他":  0.02,
            }
        },
    ]
    
    for i, example in enumerate(examples, 1):
        input_text = example["input"]
        predictions = example["predictions"]
        
        print(f"  示例 {i}: 输入 = '{input_text}'")
        print(f"  {'Token':<8} {'概率':<8} {'分布'}")
        print(f"  {'-'*40}")
        
        for token, prob in sorted(predictions.items(), key=lambda x: -x[1]):
            bar = "█" * int(prob * 40)
            print(f"  '{token}'{'':>{6-len(token.encode('utf-8'))//2}} {prob:.2f}     {bar}")
        print()
    
    print("💡 关键理解:")
    print("  1. 模型输出的是整个词表上的概率分布（通常 3~15 万个 Token）")
    print("  2. 概率最高的 Token 不一定被选中（取决于解码策略）")
    print("  3. 生成一段文本 = 反复执行 Next Token Prediction（自回归）")
    print("  4. 事实知识（如'法国首都'）被编码在模型参数中")
    print("  5. 预训练的目标：让模型在海量文本上学会做这件事")
    print()


def compare_model_architectures():
    """
    对比主流大模型的架构配置
    直观感受 2018 → 2024 年的技术演进
    """
    print("=" * 70)
    print("📊 主流大模型架构对比（2018 → 2024）")
    print("=" * 70)
    print()
    
    models = {
        "GPT-2 (2019)": {
            "参数量": "124M",
            "隐藏维度": 768,
            "注意力头数": 12,
            "KV头数": 12,
            "层数": 12,
            "词表大小": 50257,
            "最大上下文": "1K",
            "位置编码": "绝对位置",
            "归一化": "LayerNorm (Post)",
            "激活函数": "GELU",
            "注意力类型": "MHA",
        },
        "LLaMA-2 (2023)": {
            "参数量": "7B",
            "隐藏维度": 4096,
            "注意力头数": 32,
            "KV头数": 32,
            "层数": 32,
            "词表大小": 32000,
            "最大上下文": "4K",
            "位置编码": "RoPE",
            "归一化": "RMSNorm (Pre)",
            "激活函数": "SwiGLU",
            "注意力类型": "MHA→GQA",
        },
        "Qwen2.5 (2024)": {
            "参数量": "7B",
            "隐藏维度": 3584,
            "注意力头数": 28,
            "KV头数": 4,
            "层数": 28,
            "词表大小": 152064,
            "最大上下文": "128K",
            "位置编码": "RoPE",
            "归一化": "RMSNorm (Pre)",
            "激活函数": "SwiGLU",
            "注意力类型": "GQA",
        },
    }
    
    # 打印对比表
    keys = list(models["GPT-2 (2019)"].keys())
    model_names = list(models.keys())
    
    # 表头
    header = f"{'配置项':<14}"
    for name in model_names:
        header += f"{name:>18}"
    print(header)
    print("-" * 68)
    
    # 数据行
    for key in keys:
        row = f"{key:<14}"
        for name in model_names:
            value = str(models[name][key])
            row += f"{value:>18}"
        print(row)
    
    print()
    
    # 演进趋势分析
    print("📈 技术演进趋势:")
    print("-" * 50)
    evolution = [
        ("位置编码", "绝对位置编码 → RoPE（旋转位置编码）",
         "RoPE 支持外推到更长的上下文"),
        ("归一化", "Post-Norm LayerNorm → Pre-Norm RMSNorm",
         "训练更稳定，计算更高效"),
        ("激活函数", "GELU → SwiGLU",
         "更好的非线性表达能力"),
        ("注意力", "MHA → GQA（分组查询注意力）",
         "大幅减少 KV Cache 内存，加速推理"),
        ("词表大小", "50K → 150K+",
         "更好的多语言支持，中文不再吃亏"),
        ("上下文长度", "1K → 128K+",
         "处理更长的文档和对话"),
    ]
    
    for aspect, trend, reason in evolution:
        print(f"\n  {aspect}:")
        print(f"    趋势: {trend}")
        print(f"    原因: {reason}")
    
    print()
    print("💡 这些演进中的每个技术细节，我们都会在后续章节中逐一实现！")
    print("  - RoPE → 第4章")
    print("  - 注意力机制（MHA/GQA）→ 第5章")
    print("  - RMSNorm / SwiGLU → 第6章")
    print()


def scaling_law_demo():
    """
    可视化 Scaling Law
    展示"模型越大，性能越好"的定量关系
    """
    print("=" * 60)
    print("📈 Scaling Law（规模定律）")
    print("=" * 60)
    print()
    
    print("核心发现（OpenAI, 2020）:")
    print("  模型的损失值（Loss）与参数量 N、数据量 D、计算量 C")
    print("  之间存在幂律关系：L ∝ N^(-α)")
    print()
    
    # 模拟不同规模模型的性能
    models_data = [
        ("10M",    10e6,    "GPT-2 Tiny（教学用）"),
        ("100M",   100e6,   "nanoGPT（本书预训练目标）"),
        ("1B",     1e9,     "TinyLlama / Phi-2"),
        ("7B",     7e9,     "LLaMA-2-7B / Qwen2.5-7B（本书微调目标）"),
        ("13B",    13e9,    "LLaMA-2-13B"),
        ("70B",    70e9,    "LLaMA-2-70B"),
        ("175B",   175e9,   "GPT-3"),
        ("540B",   540e9,   "PaLM"),
        ("1.8T",   1.8e12,  "GPT-4（推测）"),
    ]
    
    alpha = 0.076  # 幂律指数
    base_loss = 4.5
    
    print(f"{'模型规模':>8}  {'Loss':>7}  {'可视化':<40}  {'代表模型'}")
    print("-" * 90)
    
    for label, params, desc in models_data:
        loss = base_loss * (params ** (-alpha))
        bar_len = int((0.5 - loss) * 200)  # 映射到柱状图
        bar_len = max(1, min(bar_len, 40))
        bar = "█" * bar_len
        
        # 标记本书涉及的模型
        marker = ""
        if "本书" in desc:
            marker = " ⭐"
        
        print(f"  {label:>6}  {loss:>7.4f}  {bar:<40}  {desc}{marker}")
    
    print()
    print("💡 关键理解:")
    print("  1. 参数量每增加 10 倍，Loss 平滑下降（但速度递减）")
    print("  2. 这就是大公司疯狂堆算力的科学依据")
    print("  3. 但也说明：7B 模型对于大多数任务已经'足够好'")
    print("  4. 本书的目标：100M 预训练学原理，7B 微调学实践")
    print()
    
    # 涌现能力
    print("=" * 60)
    print("🌟 能力涌现（Emergent Abilities）")
    print("=" * 60)
    print()
    print("当模型超过一定规模后，会突然出现小模型不具备的能力：")
    print()
    
    abilities = [
        ("少样本学习", "~10B",  "██████████░░░░░░░░░░",  "几个示例就能学会新任务"),
        ("思维链推理", "~60B",  "████████████████████",  "'让我们一步步思考'"),
        ("代码生成",   "~10B",  "██████████░░░░░░░░░░",  "根据自然语言写代码"),
        ("数学推理",   "~30B",  "███████████████░░░░░",  "多步数学推理"),
        ("指令遵循",   "~10B",  "██████████░░░░░░░░░░",  "理解复杂的任务指令"),
    ]
    
    print(f"  {'能力':<12} {'阈值':>6}  {'规模要求':<22} {'说明'}")
    print(f"  {'-'*65}")
    for ability, threshold, bar, desc in abilities:
        print(f"  {ability:<12} {threshold:>6}  {bar:<22} {desc}")
    
    print()
    print("  注意：关于'涌现'是否真实存在，学术界有争议。")
    print("  但从实用角度看，大模型确实在超过一定规模后表现出质的飞跃。")
    print()


def roadmap():
    """打印本书的学习路线图"""
    print("=" * 60)
    print("🗺️ 本书学习路线图")
    print("=" * 60)
    print()
    
    chapters = [
        ("第1章",  "大语言模型全景图",    "★", True,  "← 你在这里！"),
        ("第2章",  "环境搭建",           " ", False, "让 MPS/MLX 跑起来"),
        ("第3章",  "数学基础速览",        " ", False, "线性代数 / 概率论"),
        ("第4章",  "词嵌入与 Tokenizer",  " ", False, "BPE / RoPE"),
        ("第5章",  "注意力机制",          "★", False, "Transformer 的灵魂"),
        ("第6章",  "完整 Transformer",    " ", False, "组装 Mini-LLaMA"),
        ("第7章",  "预训练数据工程",       " ", False, "数据清洗与处理"),
        ("第8章",  "预训练实战",           "★", False, "从零训练小模型"),
        ("第9章",  "分布式训练",           " ", False, "了解工业级方案"),
        ("第10章", "微调方法论",           " ", False, "LoRA 的数学原理"),
        ("第11章", "微调实战",            "★", False, "LoRA 微调 7B 模型"),
        ("第12章", "人类对齐",            " ", False, "RLHF / DPO"),
        ("第13章", "推理优化原理",         " ", False, "KV Cache / 量化"),
        ("第14章", "推理部署实战",         "★", False, "Ollama / MLX"),
        ("第15章", "RAG 应用",            " ", False, "检索增强生成"),
        ("第16章", "Agent 应用",          " ", False, "工具使用 / MCP"),
        ("第17章", "评估与安全",           " ", False, "基准测试 / 红队"),
    ]
    
    for ch, title, star, current, desc in chapters:
        marker = "📍" if current else "  "
        star_marker = "⭐" if star == "★" else "  "
        connector = "│" if ch != "第17章" else " "
        print(f"  {marker} {star_marker} {ch} {title}")
        print(f"       {connector}     └─ {desc}")
    
    print()
    print("  ⭐ = 核心章节（全书最重要的部分）")
    print()


def main():
    """主函数"""
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  第1章 大语言模型全景图 — 配套代码                       ║")
    print("║  《动手学大语言模型：基于 Apple Silicon 的全流程实战》     ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    
    # 1. Token 概念
    demonstrate_tokenization()
    
    # 2. Next Token Prediction
    next_token_prediction_demo()
    
    # 3. 模型架构对比
    compare_model_architectures()
    
    # 4. Scaling Law
    scaling_law_demo()
    
    # 5. 路线图
    roadmap()
    
    print("=" * 60)
    print("✅ 第1章学习完成！")
    print("=" * 60)
    print()
    print("你已经了解了:")
    print("  ✓ NLP 从规则到统计到神经网络的演进历史")
    print("  ✓ 大模型的核心思想：Next Token Prediction")
    print("  ✓ GPT/LLaMA/Qwen 等主流模型的架构差异")
    print("  ✓ Scaling Law 和能力涌现")
    print()
    print("下一步:")
    print("  → 运行 eliza_demo.py 体验规则时代的 NLP")
    print("  → 运行 bigram_model.py 理解统计语言模型")
    print("  → 准备进入第2章：环境搭建！")
    print()


if __name__ == "__main__":
    main()
