# 第11章 指令微调（SFT）实战

> **本章目标**：使用 LoRA 在 Mac 上微调 Qwen2.5-0.5B，让它学会遵循指令。完成本章后，你将拥有一个自己微调的对话模型。

---

## 11.1 SFT 数据格式

### 指令微调数据的标准格式

```json
{
    "messages": [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "什么是大语言模型？"},
        {"role": "assistant", "content": "大语言模型是一种基于Transformer架构..."}
    ]
}
```

### 11.1.1 常用 SFT 数据集

| 数据集 | 语言 | 规模 | 特点 |
|--------|------|------|------|
| Alpaca | 英文 | 52K | GPT-4 生成 |
| BELLE | 中文 | 1M+ | 中文指令 |
| ShareGPT | 多语言 | 90K | 真实对话 |
| OpenAssistant | 多语言 | 66K | 人工标注 |

## 11.2 数据处理

```python
"""
SFT 数据处理: 将对话格式转换为训练格式
运行方式: python sft_train.py
"""
# Chat Template 处理
# 只对 assistant 的回复计算 loss（不对 user 输入计算 loss）
```

## 11.3 使用 HuggingFace + PEFT 微调

```python
"""
使用 transformers + peft 库进行 LoRA 微调
"""
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

# 加载模型
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")

# 配置 LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

# 应用 LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出: trainable params: 3,407,872 || all params: 497,710,080 || trainable%: 0.6849%
```

## 11.4 训练配置

```python
training_args = TrainingArguments(
    output_dir="./sft_output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_ratio=0.1,
    logging_steps=10,
    save_steps=100,
    fp16=False,  # Mac 上用 float32
)
```

## 11.5 评估与测试

微调完成后，测试模型的指令遵循能力。

---

## 📝 第11章练习题

1. **动手实践**：运行 `sft_train.py`，在 Mac 上用 LoRA 微调 Qwen2.5-0.5B
2. **动手实践**：尝试不同的 LoRA rank (8/16/32)，观察效果差异
3. **思考题**：为什么 SFT 只对 assistant 的回复计算 loss？

### 下一章预告

> 📖 **第12章：人类对齐：RLHF 与 DPO**
