"""
第2章 - 示例 3：验证 HuggingFace 生态
=======================================

验证 HuggingFace Transformers、Datasets、Tokenizers 等
核心组件是否正确安装，并通过实际操作理解它们的用法。

这是后续所有章节（特别是微调和推理）的基础设施。

运行方式:
    python verify_huggingface.py

前置条件:
    pip install transformers datasets tokenizers accelerate
    pip install torch sentencepiece protobuf
"""

import time
import sys
import os


def check_installations():
    """检查所有 HuggingFace 相关包的安装状态"""
    print("=" * 60)
    print("📦 步骤 1/5：检查 HuggingFace 生态安装")
    print("=" * 60)
    print()
    
    packages = {
        "transformers": "模型加载与推理",
        "datasets": "数据集加载与处理",
        "tokenizers": "分词器（Rust 实现）",
        "accelerate": "分布式训练工具",
        "peft": "参数高效微调（LoRA）",
        "trl": "强化学习训练（RLHF/DPO）",
        "sentencepiece": "分词器后端",
    }
    
    all_ok = True
    for pkg_name, description in packages.items():
        try:
            pkg = __import__(pkg_name)
            version = getattr(pkg, "__version__", "未知")
            print(f"  ✅ {pkg_name:<16} v{version:<12} ({description})")
        except ImportError:
            print(f"  ❌ {pkg_name:<16} 未安装         ({description})")
            all_ok = False
    
    print()
    
    if not all_ok:
        print("  ⚠️ 部分包未安装，请运行：")
        print("  pip install transformers datasets tokenizers accelerate peft trl sentencepiece")
        print()
    
    return all_ok


def explore_tokenizer():
    """
    体验 Tokenizer：理解文本如何变成数字
    
    Tokenizer 是连接"人类语言"和"模型计算"的桥梁。
    这是第4章的预热内容。
    """
    print("=" * 60)
    print("🔤 步骤 2/5：体验 Tokenizer")
    print("=" * 60)
    print()
    
    try:
        from transformers import AutoTokenizer
        
        # 使用 Qwen2.5 的 Tokenizer（不需要下载整个模型，只下载 Tokenizer）
        print("  加载 Qwen2.5 的 Tokenizer...")
        print("  （首次运行需要下载，很小只有几 MB）")
        print()
        
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-0.5B-Instruct",
            trust_remote_code=True
        )
        
        print(f"  ✅ Tokenizer 加载成功！")
        print(f"  词表大小: {tokenizer.vocab_size:,} 个 Token")
        print(f"  模型最大长度: {tokenizer.model_max_length:,} Tokens")
        print()
        
        # ---- 编码（文本 → Token ID） ----
        print("  【编码：文本 → Token IDs】")
        print(f"  {'-'*50}")
        
        test_texts = [
            "Hello World",
            "你好，世界！",
            "我正在学习大语言模型",
            "Apple M3 Pro 是一颗很棒的芯片",
            "def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
        ]
        
        for text in test_texts:
            token_ids = tokenizer.encode(text)
            tokens = tokenizer.tokenize(text)
            print(f"\n  文本: '{text}'")
            print(f"  Tokens: {tokens}")
            print(f"  Token IDs: {token_ids}")
            print(f"  Token 数量: {len(token_ids)}")
        
        print()
        
        # ---- 解码（Token ID → 文本） ----
        print("  【解码：Token IDs → 文本】")
        print(f"  {'-'*50}")
        
        token_ids = tokenizer.encode("大模型很有趣")
        decoded = tokenizer.decode(token_ids)
        print(f"  Token IDs: {token_ids}")
        print(f"  解码结果: '{decoded}'")
        print()
        
        # ---- 特殊 Token ----
        print("  【特殊 Token】")
        print(f"  {'-'*50}")
        print(f"  BOS Token (句子开始): '{tokenizer.bos_token}' (ID: {tokenizer.bos_token_id})")
        print(f"  EOS Token (句子结束): '{tokenizer.eos_token}' (ID: {tokenizer.eos_token_id})")
        print(f"  PAD Token (填充): '{tokenizer.pad_token}' (ID: {tokenizer.pad_token_id})")
        print()
        
        # ---- 中英文 Token 效率对比 ----
        print("  【中英文 Token 效率对比】")
        print(f"  {'-'*50}")
        
        en_text = "Large language models are very interesting and powerful"
        cn_text = "大语言模型非常有趣且强大"
        
        en_tokens = tokenizer.tokenize(en_text)
        cn_tokens = tokenizer.tokenize(cn_text)
        
        print(f"  英文 ({len(en_text)} 字符): {len(en_tokens)} tokens")
        print(f"    → {en_tokens}")
        print(f"  中文 ({len(cn_text)} 字符): {len(cn_tokens)} tokens")
        print(f"    → {cn_tokens}")
        print()
        print("  💡 观察：同样的语义，中文通常需要更少的 Token。")
        print("     Qwen 的 Tokenizer 对中文做了特别优化（词表中有大量中文子词）。")
        print()
        
    except Exception as e:
        print(f"  ⚠️ Tokenizer 加载失败: {e}")
        print()
        print("  可能的原因：")
        print("  1. 网络无法访问 HuggingFace（设置镜像: export HF_ENDPOINT=https://hf-mirror.com）")
        print("  2. transformers 包未安装")
        print()


def explore_datasets():
    """
    体验 Datasets 库：高效加载和处理数据
    """
    print("=" * 60)
    print("📊 步骤 3/5：体验 Datasets 库")
    print("=" * 60)
    print()
    
    try:
        from datasets import Dataset, Features, Value
        
        # 创建一个本地数据集（不需要网络）
        print("  【创建本地数据集】")
        
        data = {
            "instruction": [
                "请介绍一下 Python 编程语言",
                "什么是机器学习？",
                "解释一下 Transformer 架构",
                "如何安装 PyTorch？",
                "什么是注意力机制？",
            ],
            "output": [
                "Python 是一种高级编程语言，以简洁的语法和丰富的库著称...",
                "机器学习是人工智能的一个子领域，让计算机从数据中学习规律...",
                "Transformer 是一种基于自注意力机制的神经网络架构...",
                "可以使用 pip install torch 来安装 PyTorch...",
                "注意力机制让模型能够选择性地关注输入中最重要的部分...",
            ],
            "category": ["编程", "AI", "AI", "编程", "AI"],
        }
        
        dataset = Dataset.from_dict(data)
        
        print(f"  ✅ 数据集创建成功！")
        print(f"  样本数量: {len(dataset)}")
        print(f"  字段: {dataset.column_names}")
        print(f"  第一条数据:")
        print(f"    instruction: {dataset[0]['instruction']}")
        print(f"    output: {dataset[0]['output'][:50]}...")
        print()
        
        # ---- 数据集操作 ----
        print("  【数据集操作】")
        
        # 过滤
        ai_dataset = dataset.filter(lambda x: x["category"] == "AI")
        print(f"  过滤 category='AI': {len(ai_dataset)} 条")
        
        # Map 操作
        def add_length(example):
            example["output_length"] = len(example["output"])
            return example
        
        dataset = dataset.map(add_length)
        print(f"  Map 添加长度字段: {dataset[0]['output_length']} 字符")
        
        # 数据集分割
        split_dataset = dataset.train_test_split(test_size=0.2, seed=42)
        print(f"  训练集: {len(split_dataset['train'])} 条")
        print(f"  测试集: {len(split_dataset['test'])} 条")
        
        # 保存和加载
        save_path = "/tmp/llm_book_test_dataset"
        dataset.save_to_disk(save_path)
        print(f"  数据集已保存到: {save_path}")
        
        from datasets import load_from_disk
        loaded = load_from_disk(save_path)
        print(f"  从磁盘加载: {len(loaded)} 条 ✓")
        
        print()
        print("  💡 Datasets 库的优势：")
        print("     - 内存映射（Memory Mapping）：数据不全部加载到内存")
        print("     - Apache Arrow 格式：高效的列式存储")
        print("     - 内置缓存：重复操作不会重新计算")
        print("     - 第 7、11 章会大量使用")
        print()
        
    except ImportError:
        print("  ⚠️ datasets 包未安装")
        print("  pip install datasets")
        print()


def explore_model_loading():
    """
    体验模型加载和推理
    使用 pipeline 快速体验大模型
    """
    print("=" * 60)
    print("🤖 步骤 4/5：体验模型加载（可选，需要下载模型）")
    print("=" * 60)
    print()
    
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"  使用设备: {device}")
        print()
        
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        
        print(f"  加载模型: {model_name}")
        print("  （首次运行需要下载，约 1GB，请耐心等待）")
        print()
        
        # 加载 Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        
        # 加载模型（FP16 精度，适合 Apple Silicon）
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=device,
            trust_remote_code=True,
        )
        
        print(f"  ✅ 模型加载成功！")
        print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"  模型大小: ~{sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2:.0f} MB")
        print(f"  模型设备: {next(model.parameters()).device}")
        print()
        
        # ---- 查看模型架构（简略） ----
        print("  【模型架构概览】")
        print(f"  {'-'*50}")
        
        # 提取关键配置
        config = model.config
        print(f"  架构: {config.architectures[0] if hasattr(config, 'architectures') else 'Unknown'}")
        print(f"  隐藏维度: {config.hidden_size}")
        print(f"  注意力头数: {config.num_attention_heads}")
        print(f"  KV 头数: {config.num_key_value_heads}")
        print(f"  层数: {config.num_hidden_layers}")
        print(f"  词表大小: {config.vocab_size}")
        print(f"  最大位置: {config.max_position_embeddings}")
        print()
        
        # ---- 生成文本 ----
        print("  【文本生成测试】")
        print(f"  {'-'*50}")
        
        prompts = [
            "请用简单的语言解释什么是人工智能",
            "写一首关于编程的五言绝句",
        ]
        
        for prompt in prompts:
            # 构造对话格式
            messages = [
                {"role": "system", "content": "你是一个有帮助的助手。请简洁回答。"},
                {"role": "user", "content": prompt}
            ]
            
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            inputs = tokenizer(text, return_tensors="pt").to(device)
            
            start = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                )
            elapsed = time.perf_counter() - start
            
            # 只取生成的新 Token
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True)
            
            tokens_generated = len(new_tokens)
            tokens_per_sec = tokens_generated / elapsed if elapsed > 0 else 0
            
            print(f"\n  📝 Prompt: {prompt}")
            print(f"  🤖 Response: {response}")
            print(f"  ⏱️ {tokens_generated} tokens, {elapsed:.2f}s, {tokens_per_sec:.1f} tokens/s")
        
        print()
        
        # ---- 展示 apply_chat_template ----
        print("  【对话模板（Chat Template）】")
        print(f"  {'-'*50}")
        print("  不同模型使用不同的对话格式，apply_chat_template 自动处理：")
        print()
        
        messages = [
            {"role": "system", "content": "你是一个助手"},
            {"role": "user", "content": "你好"},
        ]
        
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print(f"  输入 messages: {messages}")
        print(f"  格式化后:")
        for line in formatted.split('\n'):
            print(f"    {line}")
        print()
        print("  💡 第 11 章微调时，对话模板是关键！格式错误会导致微调效果很差。")
        print()
        
    except Exception as e:
        print(f"  ⚠️ 模型加载/推理失败: {e}")
        print()
        print("  这是可选步骤，跳过不影响学习。")
        print("  常见原因：网络问题、内存不足")
        print("  解决方案：export HF_ENDPOINT=https://hf-mirror.com")
        print()


def show_ecosystem_map():
    """展示 HuggingFace 生态地图"""
    print("=" * 60)
    print("🗺️ 步骤 5/5：HuggingFace 生态全景")
    print("=" * 60)
    print()
    
    ecosystem = """
    ┌─────────────────────────────────────────────────────────┐
    │                   HuggingFace 生态                       │
    ├─────────────────────────────────────────────────────────┤
    │                                                         │
    │  🌐 HuggingFace Hub                                     │
    │  ├── Models (80 万+ 模型)                                │
    │  ├── Datasets (10 万+ 数据集)                            │
    │  └── Spaces (在线 Demo)                                  │
    │                                                         │
    │  📦 核心库                                               │
    │  ├── transformers   → 模型加载/推理/训练 (第4-14章)       │
    │  ├── datasets       → 数据加载/处理 (第7,11章)            │
    │  ├── tokenizers     → 分词器 (第4章)                      │
    │  └── accelerate     → 训练加速 (第8,9章)                  │
    │                                                         │
    │  🔧 微调库                                               │
    │  ├── peft           → LoRA/QLoRA 微调 (第10,11章)         │
    │  └── trl            → RLHF/DPO 训练 (第12章)             │
    │                                                         │
    │  📊 评估库                                               │
    │  └── evaluate       → 评估指标 (第17章)                   │
    │                                                         │
    └─────────────────────────────────────────────────────────┘
    """
    print(ecosystem)
    
    print("  本书与 HuggingFace 生态的对应关系：")
    print(f"  {'-'*50}")
    
    mapping = [
        ("第4章  Tokenizer", "transformers.AutoTokenizer, tokenizers"),
        ("第5-6章 模型构建", "transformers 模型源码参考"),
        ("第7章  数据工程", "datasets 库加载和处理数据"),
        ("第8章  预训练", "transformers.Trainer + accelerate"),
        ("第10章 LoRA 原理", "peft.LoraConfig"),
        ("第11章 微调实战", "peft + transformers + datasets"),
        ("第12章 RLHF/DPO", "trl.DPOTrainer"),
        ("第14章 推理部署", "transformers.pipeline + 量化"),
        ("第17章 评估", "evaluate 库"),
    ]
    
    for chapter, library in mapping:
        print(f"  {chapter:<20} → {library}")
    
    print()


def summary():
    """输出总结"""
    print("=" * 60)
    print("✅ HuggingFace 生态验证完成")
    print("=" * 60)
    print()
    
    checks = []
    
    try:
        import transformers
        checks.append(("transformers", True))
    except ImportError:
        checks.append(("transformers", False))
    
    try:
        import datasets
        checks.append(("datasets", True))
    except ImportError:
        checks.append(("datasets", False))
    
    try:
        import peft
        checks.append(("peft", True))
    except ImportError:
        checks.append(("peft", False))
    
    all_ok = all(ok for _, ok in checks)
    
    if all_ok:
        print("  🎉 HuggingFace 核心组件全部就绪！")
    else:
        print("  ⚠️ 部分组件缺失，请参考上方提示安装")
    
    for name, ok in checks:
        status = "✓" if ok else "✗"
        print(f"  {status} {name}")
    
    print()
    print("=" * 60)
    print("🎊 第2章全部验证完成！")
    print("=" * 60)
    print()
    print("  你的 AI 工作站已经搭建完成：")
    print("  ✓ PyTorch + MPS (Apple GPU 加速)")
    print("  ✓ MLX (Apple 原生 ML 框架)")
    print("  ✓ HuggingFace 全家桶 (模型/数据/微调)")
    print()
    print("  下一步：进入第3章，快速回顾数学基础")
    print("  （如果数学基础扎实，可以跳到第4章 Tokenizer）")
    print()


def main():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  第2章 验证 HuggingFace 生态                             ║")
    print("║  《动手学大语言模型：基于 Apple Silicon 的全流程实战》     ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    
    # 步骤1：检查安装
    check_installations()
    
    # 步骤2：Tokenizer 体验
    explore_tokenizer()
    
    # 步骤3：Datasets 体验
    explore_datasets()
    
    # 步骤4：模型加载（可选）
    # 默认执行，如果想跳过可以注释掉
    explore_model_loading()
    
    # 步骤5：生态地图
    show_ecosystem_map()
    
    # 总结
    summary()


if __name__ == "__main__":
    main()
