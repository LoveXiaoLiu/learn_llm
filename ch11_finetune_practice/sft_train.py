"""
第11章 指令微调（SFT）实战
运行方式: python sft_train.py

本脚本覆盖:
- SFT 数据格式处理
- 使用 HuggingFace + PEFT 进行 LoRA 微调
- 训练配置
- 微调后测试

⚠️ 注意: 需要安装 transformers, peft, trl, datasets
pip install transformers peft trl datasets
"""

import os
import torch
from pathlib import Path


def prepare_sft_data():
    """准备 SFT 训练数据"""
    print("=" * 60)
    print("11.1 SFT 数据准备")
    print("=" * 60)

    # 示例训练数据（实际应用中从数据集加载）
    train_data = [
        {
            "messages": [
                {"role": "system", "content": "你是一个有帮助的助手。"},
                {"role": "user", "content": "什么是人工智能？"},
                {"role": "assistant", "content": "人工智能（AI）是计算机科学的一个分支，"
                 "致力于创建能够模拟人类智能行为的系统。它包括机器学习、深度学习、"
                 "自然语言处理等多个子领域。"}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "你是一个有帮助的助手。"},
                {"role": "user", "content": "帮我写一个 Python 的冒泡排序"},
                {"role": "assistant", "content": "以下是 Python 实现的冒泡排序：\n\n"
                 "```python\ndef bubble_sort(arr):\n    n = len(arr)\n"
                 "    for i in range(n):\n        for j in range(0, n-i-1):\n"
                 "            if arr[j] > arr[j+1]:\n"
                 "                arr[j], arr[j+1] = arr[j+1], arr[j]\n"
                 "    return arr\n```\n\n这个算法的时间复杂度是 O(n²)。"}
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "你是一个有帮助的助手。"},
                {"role": "user", "content": "用一句话解释量子计算"},
                {"role": "assistant", "content": "量子计算利用量子力学的叠加态和纠缠态，"
                 "使得量子比特能同时表示 0 和 1，从而在特定问题上实现指数级的计算加速。"}
            ]
        },
    ]

    print(f"\n  示例数据: {len(train_data)} 条对话")
    for i, item in enumerate(train_data):
        msgs = item["messages"]
        user_msg = [m for m in msgs if m["role"] == "user"][0]["content"]
        asst_msg = [m for m in msgs if m["role"] == "assistant"][0]["content"]
        print(f"\n  [{i + 1}]")
        print(f"    User: {user_msg[:50]}...")
        print(f"    Assistant: {asst_msg[:50]}...")

    return train_data


def sft_with_peft():
    """使用 HuggingFace + PEFT 进行 LoRA 微调"""
    print()
    print("=" * 60)
    print("11.3 LoRA 微调 Qwen2.5-0.5B")
    print("=" * 60)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from peft import LoraConfig, get_peft_model
    except ImportError:
        print("\n  ❌ 请安装必要的包:")
        print("     pip install transformers peft trl datasets")
        demo_sft_config()
        return

    model_name = "Qwen/Qwen2.5-0.5B"
    print(f"\n  加载模型: {model_name}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32, trust_remote_code=True
        )
    except Exception as e:
        print(f"  ⚠️ 加载模型失败: {e}")
        demo_sft_config()
        return

    # 模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量: {total_params:,}")

    # 配置 LoRA
    lora_config = LoraConfig(
        r=16,                    # 秩
        lora_alpha=32,           # 缩放系数
        target_modules=[         # 应用 LoRA 的层
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )

    # 应用 LoRA
    model = get_peft_model(model, lora_config)
    print(f"\n  LoRA 配置:")
    model.print_trainable_parameters()

    # 训练参数
    output_dir = str(Path(__file__).parent / "sft_output")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.1,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        fp16=False,
        remove_unused_columns=False,
        report_to="none",
    )

    print(f"\n  训练配置:")
    print(f"    Epochs: {training_args.num_train_epochs}")
    print(f"    Batch Size: {training_args.per_device_train_batch_size}")
    print(f"    Gradient Accumulation: {training_args.gradient_accumulation_steps}")
    print(f"    有效 Batch Size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"    Learning Rate: {training_args.learning_rate}")
    print(f"    输出目录: {output_dir}")

    # 准备训练数据
    train_data = prepare_sft_data()

    # 将数据转换为训练格式
    def format_data(examples):
        texts = []
        for item in examples:
            text = tokenizer.apply_chat_template(
                item["messages"], tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
        return texts

    formatted = format_data(train_data)
    print(f"\n  格式化后的第一条数据:")
    print(f"  {formatted[0][:200]}...")

    # 注: 完整训练需要更多数据（数千条）
    # 这里仅演示流程
    print(f"\n  ⚠️ 示例数据量太少（{len(train_data)}条），仅演示流程")
    print(f"  实际微调建议使用 1000+ 条高质量对话数据")
    print()


def demo_sft_config():
    """展示 SFT 配置（不需要下载模型）"""
    print(f"\n--- SFT 训练配置参考 ---")

    configs = {
        "Qwen2.5-0.5B + LoRA": {
            "模型": "Qwen/Qwen2.5-0.5B",
            "LoRA rank": 16,
            "LoRA alpha": 32,
            "目标模块": "q,k,v,o,gate,up,down",
            "Batch Size": "2 × 4 (累积)",
            "学习率": "2e-4",
            "Epochs": 3,
            "预计内存": "~4 GB",
            "预计时间(1K数据)": "~15 分钟",
        },
        "Qwen2.5-7B + QLoRA": {
            "模型": "Qwen/Qwen2.5-7B",
            "量化": "4-bit (NF4)",
            "LoRA rank": 16,
            "LoRA alpha": 32,
            "目标模块": "q,v",
            "Batch Size": "1 × 8 (累积)",
            "学习率": "1e-4",
            "Epochs": 2,
            "预计内存": "~12 GB",
            "预计时间(1K数据)": "~1 小时",
        },
    }

    for name, cfg in configs.items():
        print(f"\n  === {name} ===")
        for key, value in cfg.items():
            print(f"    {key}: {value}")


def main():
    """运行 SFT 演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第11章 指令微调（SFT）实战                           ║")
    print("║     使用 LoRA 微调 Qwen2.5-0.5B                         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    sft_with_peft()

    print("=" * 60)
    print("✅ SFT 演示完成！")
    print()
    print("📚 下一步:")
    print("   1. 准备更多的 SFT 训练数据（推荐 1000+ 条）")
    print("   2. 运行完整的训练流程")
    print("   3. 第12章: 学习 DPO 进一步对齐模型")
    print("=" * 60)


if __name__ == "__main__":
    main()
