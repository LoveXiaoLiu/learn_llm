"""
第6章 构建完整的 Transformer 解码器 —— 加载 HuggingFace 权重
运行方式: python load_weights.py

本脚本覆盖:
- 从 HuggingFace 加载 Qwen2.5-0.5B 权重到我们的自定义模型
- 权重名映射
- 用真实权重进行推理

⚠️ 注意: 本脚本需要下载 Qwen2.5-0.5B 模型权重（约 1GB）
如果下载慢，请设置镜像: export HF_ENDPOINT=https://hf-mirror.com
"""

import torch
import torch.nn.functional as F
import os

from transformer_block import ModelConfig, QWEN25_05B
from mini_gpt import TransformerDecoder, generate, top_p_sampling


def build_weight_map(num_layers: int) -> dict:
    """
    构建 HuggingFace → 自定义模型的权重名映射

    HuggingFace Qwen2.5 权重名格式:
        model.embed_tokens.weight
        model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
        model.layers.{i}.mlp.{gate,up,down}_proj.weight
        model.layers.{i}.input_layernorm.weight
        model.layers.{i}.post_attention_layernorm.weight
        model.norm.weight
        lm_head.weight
    """
    weight_map = {
        "model.embed_tokens.weight": "embedding.weight",
        "model.norm.weight": "final_norm.weight",
        "lm_head.weight": "lm_head.weight",
    }

    for i in range(num_layers):
        layer_map = {
            f"model.layers.{i}.self_attn.q_proj.weight": f"blocks.{i}.attention.W_Q.weight",
            f"model.layers.{i}.self_attn.k_proj.weight": f"blocks.{i}.attention.W_K.weight",
            f"model.layers.{i}.self_attn.v_proj.weight": f"blocks.{i}.attention.W_V.weight",
            f"model.layers.{i}.self_attn.o_proj.weight": f"blocks.{i}.attention.W_O.weight",
            f"model.layers.{i}.mlp.gate_proj.weight": f"blocks.{i}.ffn.W_gate.weight",
            f"model.layers.{i}.mlp.up_proj.weight": f"blocks.{i}.ffn.W_up.weight",
            f"model.layers.{i}.mlp.down_proj.weight": f"blocks.{i}.ffn.W_down.weight",
            f"model.layers.{i}.input_layernorm.weight": f"blocks.{i}.attention_norm.weight",
            f"model.layers.{i}.post_attention_layernorm.weight": f"blocks.{i}.ffn_norm.weight",
        }
        weight_map.update(layer_map)

    return weight_map


def load_hf_weights(model: TransformerDecoder, model_name: str = "Qwen/Qwen2.5-0.5B"):
    """
    从 HuggingFace 加载权重到自定义模型

    Args:
        model: 我们实现的 TransformerDecoder
        model_name: HuggingFace 模型名称
    """
    try:
        from transformers import AutoModelForCausalLM
    except ImportError:
        print("❌ 请先安装 transformers: pip install transformers")
        return False

    print(f"📦 加载 HuggingFace 模型: {model_name}")
    print(f"   这可能需要几分钟（首次下载约 1GB）...")

    try:
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32, trust_remote_code=True
        )
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        print(f"   提示: 请检查网络连接或设置 HF_ENDPOINT 环境变量")
        return False

    # 获取 HuggingFace 模型的 state_dict
    hf_state_dict = hf_model.state_dict()

    # 构建权重映射
    weight_map = build_weight_map(model.config.num_layers)

    # 加载权重
    our_state_dict = model.state_dict()
    loaded = 0
    skipped = 0

    for hf_name, our_name in weight_map.items():
        if hf_name in hf_state_dict and our_name in our_state_dict:
            hf_weight = hf_state_dict[hf_name]
            our_weight = our_state_dict[our_name]

            if hf_weight.shape == our_weight.shape:
                our_state_dict[our_name] = hf_weight
                loaded += 1
            else:
                print(f"  ⚠️ 形状不匹配: {hf_name} {hf_weight.shape} vs {our_name} {our_weight.shape}")
                skipped += 1
        else:
            if hf_name not in hf_state_dict:
                print(f"  ⚠️ HF 模型中没有: {hf_name}")
            if our_name not in our_state_dict:
                print(f"  ⚠️ 我们的模型中没有: {our_name}")
            skipped += 1

    model.load_state_dict(our_state_dict)
    print(f"\n✅ 权重加载完成: {loaded} 个权重加载, {skipped} 个跳过")

    # 清理 HF 模型释放内存
    del hf_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return True


def demo_real_inference():
    """使用真实权重进行推理"""
    print("=" * 60)
    print("6.7 加载 Qwen2.5-0.5B 真实权重并推理")
    print("=" * 60)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("\n❌ 请先安装 transformers: pip install transformers")
        return

    # 创建模型
    config = QWEN25_05B
    print(f"\n  创建模型: Qwen2.5-0.5B")
    print(f"    hidden_dim={config.hidden_dim}, layers={config.num_layers}")
    print(f"    num_heads={config.num_heads}, num_kv_heads={config.num_kv_heads}")

    model = TransformerDecoder(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    参数量: {total_params:,} ({total_params / 1e9:.2f}B)")

    # 加载权重
    success = load_hf_weights(model, "Qwen/Qwen2.5-0.5B")
    if not success:
        print("\n  无法加载权重，跳过推理演示")
        return

    # 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)

    # 生成测试
    prompts = [
        "大语言模型是",
        "人工智能的未来",
        "Python编程语言",
    ]

    print(f"\n--- 生成测试 ---")
    model.eval()

    for prompt in prompts:
        token_ids = tokenizer.encode(prompt)
        prompt_tensor = torch.tensor([token_ids])

        generated_ids = generate(
            model, prompt_tensor,
            max_new_tokens=30,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=tokenizer.eos_token_id,
        )

        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        print(f"\n  输入: '{prompt}'")
        print(f"  生成: '{generated_text}'")

    print()


def demo_weight_mapping():
    """展示权重映射关系"""
    print("=" * 60)
    print("6.7.1 权重名映射")
    print("=" * 60)

    weight_map = build_weight_map(num_layers=2)

    print(f"\n  HuggingFace Qwen2.5 → 自定义模型 权重映射（前2层）:")
    print(f"  {'HuggingFace 权重名':<55} {'自定义模型权重名'}")
    print("  " + "-" * 90)

    for hf_name, our_name in sorted(weight_map.items()):
        print(f"  {hf_name:<55} {our_name}")

    print(f"\n  总映射数 (24层模型): {len(build_weight_map(24))}")
    print(f"\n💡 权重映射是连接 HuggingFace 生态和自定义实现的关键")
    print(f"💡 只要模型架构兼容，就能复用预训练权重")
    print()


def main():
    """运行所有演示"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第6章 构建完整的 Transformer 解码器                  ║")
    print("║     加载 HuggingFace 权重 + 真实推理                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_weight_mapping()

    # 真实推理需要下载模型，用户可以选择跳过
    print("=" * 60)
    print("是否下载 Qwen2.5-0.5B 并进行真实推理？")
    print("这需要约 1GB 磁盘空间和网络连接。")
    print("=" * 60)

    try:
        choice = input("输入 y 继续，其他键跳过: ").strip().lower()
        if choice == 'y':
            demo_real_inference()
        else:
            print("跳过真实推理演示。")
    except EOFError:
        print("跳过真实推理演示（非交互环境）。")

    print()
    print("=" * 60)
    print("✅ 权重加载演示完成！")
    print()
    print("📚 第6章总结:")
    print("   我们从零构建了一个完整的 Transformer Decoder:")
    print("   - RMSNorm + GQA + RoPE + SwiGLU + 残差连接")
    print("   - Prefill + Decode 两阶段生成")
    print("   - Greedy/Top-K/Top-P 采样策略")
    print("   - HuggingFace 权重加载")
    print()
    print("   至此，'核心篇'完结！")
    print("   下一章: 第7章 预训练数据工程")
    print("=" * 60)


if __name__ == "__main__":
    main()
