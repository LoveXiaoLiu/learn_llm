# ============================================================
# 生产环境 Dockerfile - LLM 推理服务
# 基于 ch14 inference_server 构建 FastAPI 推理 API
# ============================================================

# --- 阶段1: 基础镜像 ---
FROM python:3.10-slim AS base

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# --- 阶段2: 安装 Python 依赖 ---
FROM base AS deps

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# --- 阶段3: 最终镜像 ---
FROM deps AS runtime

# 创建非 root 用户
RUN useradd -m -s /bin/bash appuser

# 复制项目代码
COPY . /app

# Hugging Face 缓存目录（挂载卷或预下载）
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface
RUN mkdir -p /app/.cache/huggingface && chown -R appuser:appuser /app

USER appuser

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
