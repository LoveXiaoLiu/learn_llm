"""
第14章 推理部署实战 —— 推理服务
运行方式: python inference_server.py

本脚本覆盖:
- 使用 transformers 进行本地推理
- 构建 FastAPI 推理服务
- 流式生成
- 性能测试

⚠️ 额外依赖: pip install fastapi uvicorn
"""

import time
import torch


def local_inference_demo():
    """本地推理演示"""
    print("=" * 60)
    print("14.2 本地推理演示")
    print("=" * 60)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("\n  ❌ 请安装 transformers: pip install transformers")
        return

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"\n  加载模型: {model_name}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32, trust_remote_code=True
        )
    except Exception as e:
        print(f"  ⚠️ 加载失败: {e}")
        inference_guide()
        return

    # 推理测试
    messages = [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "用一句话解释什么是Transformer"},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")

    print(f"\n  输入 Token 数: {inputs['input_ids'].shape[1]}")

    # 测速
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )
    elapsed = time.time() - start

    new_tokens = outputs.shape[1] - inputs['input_ids'].shape[1]
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    print(f"  生成 Token 数: {new_tokens}")
    print(f"  耗时: {elapsed:.2f}s")
    print(f"  速度: {new_tokens / elapsed:.1f} tokens/s")
    print(f"\n  回答: {response}")
    print()


def inference_guide():
    """推理工具使用指南"""
    print()
    print("=" * 60)
    print("14.1 Mac 推理工具指南")
    print("=" * 60)

    tools = [
        {
            "name": "Ollama",
            "install": "brew install ollama",
            "usage": "ollama run qwen2.5:7b",
            "pros": "最简单，一键安装",
            "speed": "~15 tok/s (7B, M3 Pro)",
        },
        {
            "name": "MLX (mlx-lm)",
            "install": "pip install mlx-lm",
            "usage": "mlx_lm.generate --model mlx-community/Qwen2.5-7B-Instruct-4bit",
            "pros": "Apple 原生，Python 友好",
            "speed": "~20 tok/s (7B, M3 Pro)",
        },
        {
            "name": "llama.cpp",
            "install": "brew install llama.cpp",
            "usage": "llama-cli -m model.gguf -p 'Hello'",
            "pros": "最高性能，C++ 实现",
            "speed": "~18 tok/s (7B, M3 Pro)",
        },
    ]

    for tool in tools:
        print(f"\n  === {tool['name']} ===")
        print(f"    安装: {tool['install']}")
        print(f"    使用: {tool['usage']}")
        print(f"    优势: {tool['pros']}")
        print(f"    速度: {tool['speed']}")

    # FastAPI 服务模板
    print(f"\n  === FastAPI 推理服务模板 ===")
    print(f"""
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="LLM Server")

    class ChatRequest(BaseModel):
        messages: list[dict]
        temperature: float = 0.7
        max_tokens: int = 500

    @app.post("/v1/chat/completions")
    async def chat(request: ChatRequest):
        response = generate(request.messages, request.temperature)
        return {{"choices": [{{"message": {{"role": "assistant", "content": response}}}}]}}

    # 运行: uvicorn inference_server:app --port 8000
    """)

    print(f"\n💡 推荐方案:")
    print(f"   - 快速体验: Ollama")
    print(f"   - Python 开发: MLX")
    print(f"   - API 服务: FastAPI + transformers 或 Ollama API")
    print()


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第14章 推理部署实战                                   ║")
    print("║     在 Mac 上部署大模型推理服务                           ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    inference_guide()
    local_inference_demo()

    print("=" * 60)
    print("✅ 推理部署演示完成！")
    print("   下一章: 第15章 RAG 检索增强生成")
    print("=" * 60)


if __name__ == "__main__":
    main()
