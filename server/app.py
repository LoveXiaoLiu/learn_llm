"""
LLM 推理服务 - FastAPI 应用
支持: 对话补全、流式生成、健康检查
"""

import os
import time
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


# ==================== 全局模型 ====================
model = None
tokenizer = None

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    """加载模型到内存"""
    global model, tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[启动] 加载模型: {MODEL_NAME}")
    print(f"[启动] 设备: {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto" if DEVICE == "cuda" else None,
        trust_remote_code=True,
    )
    if DEVICE == "cpu":
        model = model.to(DEVICE)

    model.eval()
    print(f"[启动] 模型加载完成")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期: 启动时加载模型"""
    load_model()
    yield


# ==================== FastAPI 应用 ====================
app = FastAPI(
    title="LLM Inference Server",
    description="基于 Hugging Face Transformers 的大模型推理服务",
    version="1.0.0",
    lifespan=lifespan,
)


# ==================== 数据模型 ====================
class Message(BaseModel):
    role: str = Field(..., description="角色: system/user/assistant")
    content: str = Field(..., description="消息内容")


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., description="对话消息列表")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = Field(default=False, description="是否流式返回")


class ChatResponse(BaseModel):
    id: str
    model: str
    choices: list[dict]
    usage: dict


# ==================== 接口 ====================
@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "device": DEVICE,
    }


@app.get("/v1/models")
async def list_models():
    """列出可用模型"""
    return {
        "data": [{"id": MODEL_NAME, "object": "model"}]
    }


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    """对话补全接口（兼容 OpenAI 格式）"""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    # 构建输入
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    input_len = inputs["input_ids"].shape[1]

    # 生成
    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=request.temperature > 0,
        )
    elapsed = time.time() - start

    # 解码
    new_tokens = outputs.shape[1] - input_len
    response_text = tokenizer.decode(
        outputs[0][input_len:], skip_special_tokens=True
    )

    return ChatResponse(
        id=f"chatcmpl-{int(time.time())}",
        model=MODEL_NAME,
        choices=[{
            "index": 0,
            "message": {"role": "assistant", "content": response_text},
            "finish_reason": "stop",
        }],
        usage={
            "prompt_tokens": input_len,
            "completion_tokens": new_tokens,
            "total_tokens": input_len + new_tokens,
            "elapsed_seconds": round(elapsed, 2),
        },
    )
