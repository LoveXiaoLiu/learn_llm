"""
第4章 词嵌入与 Tokenizer —— HuggingFace Tokenizer 实战
运行方式: python hf_tokenizer_demo.py

本脚本覆盖:
- 加载和使用 HuggingFace Tokenizer
- Tokenizer 输出详解（input_ids, attention_mask, special tokens）
- 对比不同模型的 Tokenizer
- Batch 处理与 Padding
- Chat Template 对话格式

⚠️ 注意: 本脚本需要网络连接下载模型的 Tokenizer（首次运行约几MB）
如果下载慢，请设置镜像: export HF_ENDPOINT=https://hf-mirror.com
"""

import os


def check_tokenizer_available(model_name: str) -> bool:
    """检查 Tokenizer 是否可用"""
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        return True
    except Exception as e:
        print(f"  ⚠️ 无法加载 {model_name} 的 Tokenizer: {e}")
        print(f"  提示: 请检查网络连接或设置 HF 镜像")
        return False


def basic_tokenizer_usage():
    """4.3.1 加载和使用 Tokenizer"""
    print("=" * 60)
    print("4.3.1 HuggingFace Tokenizer 基本用法")
    print("=" * 60)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  ❌ 请先安装 transformers: pip install transformers")
        return

    model_name = "Qwen/Qwen2.5-0.5B"
    print(f"\n加载 Tokenizer: {model_name}")

    if not check_tokenizer_available(model_name):
        return

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 基本编码/解码
    texts = [
        "今天天气真好，我想出去走走。",
        "Hello, how are you today?",
        "def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
    ]

    for text in texts:
        tokens = tokenizer.tokenize(text)
        token_ids = tokenizer.encode(text)
        decoded = tokenizer.decode(token_ids, skip_special_tokens=True)

        print(f"\n  原始文本: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        print(f"  Token 列表 ({len(tokens)}): {tokens[:15]}{'...' if len(tokens) > 15 else ''}")
        print(f"  Token IDs ({len(token_ids)}): {token_ids[:15]}{'...' if len(token_ids) > 15 else ''}")
        print(f"  解码还原: '{decoded[:50]}{'...' if len(decoded) > 50 else ''}'")

    # 词表信息
    print(f"\n--- Tokenizer 信息 ---")
    print(f"  词表大小: {tokenizer.vocab_size:,}")
    print(f"  模型最大长度: {tokenizer.model_max_length:,}")
    print(f"  Tokenizer 类型: {type(tokenizer).__name__}")
    print()


def tokenizer_output_details():
    """4.3.2 深入理解 Tokenizer 的输出"""
    print("=" * 60)
    print("4.3.2 Tokenizer 输出详解")
    print("=" * 60)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  ❌ 请先安装 transformers: pip install transformers")
        return

    model_name = "Qwen/Qwen2.5-0.5B"
    if not check_tokenizer_available(model_name):
        return

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    text = "大语言模型很有趣"
    print(f"\n输入文本: '{text}'")

    # 方式1: tokenizer.encode() — 只返回 IDs
    ids = tokenizer.encode(text)
    print(f"\ntokenizer.encode():")
    print(f"  Token IDs: {ids}")

    # 方式2: tokenizer() — 返回完整的编码结果
    encoded = tokenizer(text, return_tensors="pt")
    print(f"\ntokenizer() 完整输出:")
    print(f"  input_ids:      {encoded['input_ids'].tolist()}")
    print(f"  attention_mask: {encoded['attention_mask'].tolist()}")

    # Token ID ↔ Token 文本的映射
    print(f"\nToken ID 到文本的映射:")
    for token_id in ids:
        token_text = tokenizer.decode([token_id])
        print(f"  ID {token_id:>6} → '{token_text}'")

    # 特殊 Token
    print(f"\n特殊 Token:")
    special_tokens = [
        ("BOS (句首)", tokenizer.bos_token_id, tokenizer.bos_token),
        ("EOS (句尾)", tokenizer.eos_token_id, tokenizer.eos_token),
        ("PAD (填充)", tokenizer.pad_token_id, 
         tokenizer.pad_token if tokenizer.pad_token else "未设置"),
        ("UNK (未知)", tokenizer.unk_token_id,
         tokenizer.unk_token if tokenizer.unk_token else "未设置"),
    ]
    for name, tid, token in special_tokens:
        print(f"  {name}: id={tid}, token='{token}'")

    print()


def compare_tokenizers():
    """4.3.3 对比不同模型的 Tokenizer"""
    print("=" * 60)
    print("4.3.3 对比不同模型的 Tokenizer")
    print("=" * 60)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  ❌ 请先安装 transformers: pip install transformers")
        return

    # 待对比的模型
    model_names = [
        ("Qwen2.5", "Qwen/Qwen2.5-0.5B"),
        # 如果有更多模型可以在这里添加
    ]

    # 加载可用的 Tokenizer
    tokenizers = {}
    for display_name, model_name in model_names:
        try:
            tokenizers[display_name] = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True
            )
            print(f"  ✅ 已加载 {display_name}")
        except Exception:
            print(f"  ⚠️ 跳过 {display_name}（无法加载）")

    if not tokenizers:
        print("  没有可用的 Tokenizer，跳过对比")
        return

    # 测试文本
    test_texts = {
        "中文": "自然语言处理是人工智能领域最重要的方向之一",
        "英文": "Natural language processing is one of the most important areas in AI",
        "代码": "def hello_world():\n    print('Hello, World!')",
        "数学": "E = mc^2, where m is mass and c is the speed of light",
        "混合": "用Python实现一个快速排序算法，时间复杂度O(nlogn)",
    }

    print(f"\n{'文本类型':<8}", end="")
    for name in tokenizers:
        print(f"  {name + ' Token数':<16}", end="")
    print("  文本")
    print("-" * 80)

    for category, text in test_texts.items():
        print(f"  {category:<6}", end="")
        for name, tok in tokenizers.items():
            tokens = tok.tokenize(text)
            print(f"  {len(tokens):<16}", end="")
        short_text = text[:30] + "..." if len(text) > 30 else text
        print(f"  {short_text}")

    # 展示中文分词细节
    print(f"\n--- 中文分词细节 ---")
    text_cn = "自然语言处理"
    for name, tok in tokenizers.items():
        tokens = tok.tokenize(text_cn)
        print(f"  {name}: '{text_cn}' → {tokens}")

    print(f"\n💡 对比发现:")
    print(f"   - Qwen 词表大(152K)，对中文分词更友好（更少的 Token）")
    print(f"   - Token 数越少 → 模型处理效率越高，能处理的文本越长")
    print()


def batch_processing():
    """4.3.4 Batch 处理与 Padding"""
    print("=" * 60)
    print("4.3.4 Batch 处理: Padding 与 Truncation")
    print("=" * 60)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  ❌ 请先安装 transformers: pip install transformers")
        return

    model_name = "Qwen/Qwen2.5-0.5B"
    if not check_tokenizer_available(model_name):
        return

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 确保有 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 不同长度的文本
    texts = [
        "短文本",
        "这是一个稍微长一点的文本",
        "这是一个更长的文本，用来演示 Tokenizer 的 padding 和 truncation 功能，可以看到不同策略的效果",
    ]

    print(f"\n输入文本:")
    for i, text in enumerate(texts):
        tokens = tokenizer.tokenize(text)
        print(f"  [{i}] ({len(tokens):>2} tokens) '{text}'")

    # 方式1: 不做 padding
    print(f"\n--- 方式1: 不做 padding ---")
    for i, text in enumerate(texts):
        ids = tokenizer.encode(text)
        print(f"  [{i}] 长度={len(ids):>2}: {ids}")

    # 方式2: padding 到最长
    print(f"\n--- 方式2: padding 到 batch 最长 ---")
    batch = tokenizer(texts, padding=True, return_tensors="pt")
    print(f"  input_ids 形状: {batch['input_ids'].shape}")
    for i in range(len(texts)):
        ids = batch['input_ids'][i].tolist()
        mask = batch['attention_mask'][i].tolist()
        print(f"  [{i}] IDs:  {ids[:20]}{'...' if len(ids) > 20 else ''}")
        print(f"      Mask: {mask[:20]}{'...' if len(mask) > 20 else ''}")

    # 方式3: padding + truncation 到固定长度
    max_length = 15
    print(f"\n--- 方式3: padding + truncation 到固定长度 (max_length={max_length}) ---")
    batch_fixed = tokenizer(
        texts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt"
    )
    print(f"  input_ids 形状: {batch_fixed['input_ids'].shape}")
    for i in range(len(texts)):
        ids = batch_fixed['input_ids'][i].tolist()
        mask = batch_fixed['attention_mask'][i].tolist()
        real_tokens = sum(mask)
        print(f"  [{i}] IDs:  {ids}")
        print(f"      Mask: {mask}  (有效 Token: {real_tokens})")

    print(f"\n💡 关键理解:")
    print(f"   - padding: 短序列补齐到相同长度（用 pad_token_id 填充）")
    print(f"   - truncation: 长序列截断到最大长度")
    print(f"   - attention_mask: 1=真实Token, 0=padding（模型应忽略）")
    print(f"   - 训练时必须对齐 batch 中所有序列的长度")
    print()


def chat_template_demo():
    """4.3.5 Chat Template 对话格式"""
    print("=" * 60)
    print("4.3.5 Chat Template: 对话格式的 Token 化")
    print("=" * 60)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  ❌ 请先安装 transformers: pip install transformers")
        return

    # 使用 Instruct 版本（有 Chat Template）
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"\n加载 Tokenizer: {model_name}")

    if not check_tokenizer_available(model_name):
        return

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 构造对话
    messages = [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "什么是大语言模型？"},
        {"role": "assistant", "content": "大语言模型（LLM）是一种基于 Transformer 架构的深度学习模型，通过在大规模文本数据上训练来理解和生成人类语言。"},
    ]

    # 方式1: 只格式化，不 tokenize
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    print(f"\n--- 格式化后的文本 ---")
    print(formatted)

    # 方式2: 格式化 + tokenize
    token_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    print(f"\n--- Tokenize 统计 ---")
    print(f"  总 Token 数: {len(token_ids)}")

    # 展示各部分的 Token 数
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        content_tokens = tokenizer.encode(content)
        print(f"  {role:<12} 内容 Token 数: {len(content_tokens)}")

    # 添加生成提示（用于推理）
    token_ids_gen = tokenizer.apply_chat_template(
        messages[:2],  # 只有 system + user
        tokenize=True,
        add_generation_prompt=True
    )
    print(f"\n--- 推理模式（add_generation_prompt=True）---")
    print(f"  输入 Token 数: {len(token_ids_gen)}")
    # 解码末尾几个 Token 看看生成提示长什么样
    tail = tokenizer.decode(token_ids_gen[-10:])
    print(f"  末尾内容: '...{tail}'")

    print(f"\n💡 Chat Template 的作用:")
    print(f"   - 将多轮对话格式化为模型能理解的格式")
    print(f"   - 不同模型有不同的模板（<|im_start|>, [INST], <|begin_of_text|> 等）")
    print(f"   - SFT（第11章）和推理（第14章）都需要正确使用 Chat Template")
    print()


def main():
    """运行所有示例"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第4章 词嵌入与 Tokenizer —— HuggingFace 实战篇      ║")
    print("║     工业级 Tokenizer 的完整用法                          ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    basic_tokenizer_usage()
    tokenizer_output_details()
    compare_tokenizers()
    batch_processing()
    chat_template_demo()

    print("=" * 60)
    print("✅ HuggingFace Tokenizer 实战演示完成！")
    print("   接下来运行 embedding_demo.py 学习词嵌入与位置编码")
    print("=" * 60)


if __name__ == "__main__":
    main()
