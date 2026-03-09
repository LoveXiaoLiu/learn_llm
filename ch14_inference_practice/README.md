# 第14章 推理部署实战

> **本章目标**：在 Mac 上部署大模型推理服务——使用 MLX、llama.cpp、Ollama 等工具，实现本地高效推理，并构建一个完整的 API 服务。

---

## 14.1 Mac 推理工具生态

| 工具 | 特点 | 推荐场景 |
|------|------|---------|
| **MLX** | Apple 官方，原生 Metal | Python 开发者 |
| **llama.cpp** | C++ 实现，极致性能 | 高性能推理 |
| **Ollama** | 一键安装，最简单 | 快速体验 |
| **LM Studio** | 图形界面 | 非技术用户 |
| **vLLM** | 高吞吐量 | 服务器部署 |

## 14.2 MLX 推理

```python
"""
使用 MLX 进行推理
运行方式: python inference_mlx.py
"""
from mlx_lm import load, generate

# 加载量化模型
model, tokenizer = load("mlx-community/Qwen2.5-7B-Instruct-4bit")

# 生成
messages = [{"role": "user", "content": "解释什么是大语言模型"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
response = generate(model, tokenizer, prompt=prompt, max_tokens=500)
print(response)
```

## 14.3 Ollama 推理

```bash
# 安装 Ollama
brew install ollama

# 运行模型
ollama run qwen2.5:7b

# Ollama 提供 OpenAI 兼容 API
# http://localhost:11434/v1/chat/completions
```

## 14.4 构建 API 服务

```python
"""
使用 FastAPI 构建推理服务
运行方式: python inference_server.py
"""
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="LLM Inference Server")

class ChatRequest(BaseModel):
    messages: list[dict]
    temperature: float = 0.7
    max_tokens: int = 500

@app.post("/v1/chat/completions")
async def chat(request: ChatRequest):
    # 调用模型生成回复
    response = generate_response(request.messages, request.temperature)
    return {"choices": [{"message": {"role": "assistant", "content": response}}]}
```

## 14.5 推理性能优化

| 优化技术 | 原理 | 提速效果 |
|---------|------|---------|
| KV Cache | 缓存历史 K/V | ~10x |
| 量化 | 减少计算量 | ~2-4x |
| 投机采样 | 小模型草稿+大模型验证 | ~2x |
| 连续批处理 | 动态合并请求 | ~3x (服务器) |

## 14.6 Mac 推理速度参考

| 模型 | 量化 | M3 Pro (tok/s) | M4 Max (tok/s) |
|------|------|---------------|----------------|
| Qwen2.5-0.5B | FP16 | ~80 | ~120 |
| Qwen2.5-7B | Q4_K | ~15 | ~30 |
| Qwen2.5-14B | Q4_K | ~8 | ~18 |
| LLaMA-3-70B | Q4_K | N/A | ~5 |

---

## 📝 第14章练习题

1. **动手实践**：使用 MLX 或 Ollama 在本地运行 Qwen2.5-7B
2. **动手实践**：运行 `inference_server.py`，构建本地 API 服务
3. **思考题**：投机采样（Speculative Decoding）是如何加速推理的？

### 下一章预告

> 📖 **第15章：RAG 检索增强生成**
