#!/bin/bash
# ============================================================
# Docker 部署脚本
# 用法:
#   ./deploy.sh build         构建镜像
#   ./deploy.sh up            启动服务 (CPU)
#   ./deploy.sh up-gpu        启动服务 (GPU)
#   ./deploy.sh down          停止服务
#   ./deploy.sh logs          查看日志
#   ./deploy.sh test          测试接口
#   ./deploy.sh download      预下载模型到缓存
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# 颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

info()  { echo -e "${BLUE}[INFO]${NC} $1"; }
ok()    { echo -e "${GREEN}[OK]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 默认模型（可通过环境变量覆盖）
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"

# ==================== 命令 ====================

cmd_build() {
    info "构建 Docker 镜像..."
    docker compose build
    ok "镜像构建完成"
}

cmd_build_gpu() {
    info "构建 GPU Docker 镜像..."
    docker compose --profile gpu build
    ok "GPU 镜像构建完成"
}

cmd_up() {
    info "启动服务 (CPU 模式)..."
    info "模型: $MODEL_NAME"
    docker compose up -d
    ok "服务已启动"
    echo ""
    info "API 地址: http://localhost:8005"
    info "健康检查: http://localhost:8005/health"
    info "查看日志: ./deploy.sh logs"
}

cmd_up_gpu() {
    info "启动服务 (GPU 模式)..."
    export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
    info "模型: $MODEL_NAME"
    docker compose --profile gpu up -d
    ok "GPU 服务已启动"
    echo ""
    info "API 地址: http://localhost:8005"
}

cmd_down() {
    info "停止服务..."
    docker compose --profile gpu down
    ok "服务已停止"
}

cmd_logs() {
    docker compose logs -f --tail=100
}

cmd_test() {
    info "测试推理接口..."
    echo ""

    # 健康检查
    info "1. 健康检查"
    curl -s http://localhost:8000/health | python3 -m json.tool 2>/dev/null || {
        error "服务未启动，请先运行: ./deploy.sh up"
        exit 1
    }
    echo ""

    # 对话测试
    info "2. 对话测试"
    curl -s -X POST http://localhost:8000/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{
            "messages": [
                {"role": "system", "content": "你是一个有帮助的助手。"},
                {"role": "user", "content": "用一句话解释什么是大语言模型"}
            ],
            "temperature": 0.7,
            "max_tokens": 100
        }' | python3 -m json.tool

    echo ""
    ok "测试完成"
}

cmd_download() {
    info "预下载模型: $MODEL_NAME"
    info "模型将缓存到 Docker Volume 中..."
    docker compose run --rm llm-server python3 -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
model_name = os.environ.get('MODEL_NAME', 'Qwen/Qwen2.5-0.5B-Instruct')
print(f'下载模型: {model_name}')
AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
print('下载完成!')
"
    ok "模型预下载完成"
}

cmd_status() {
    info "服务状态:"
    docker compose ps
}

# ==================== 主逻辑 ====================
case "${1:-help}" in
    build)      cmd_build ;;
    build-gpu)  cmd_build_gpu ;;
    up)         cmd_up ;;
    up-gpu)     cmd_up_gpu ;;
    down)       cmd_down ;;
    logs)       cmd_logs ;;
    test)       cmd_test ;;
    download)   cmd_download ;;
    status)     cmd_status ;;
    help|-h|--help)
        echo ""
        echo "用法: ./deploy.sh <命令>"
        echo ""
        echo "命令:"
        echo "  build          构建 Docker 镜像 (CPU)"
        echo "  build-gpu      构建 Docker 镜像 (GPU)"
        echo "  up             启动服务 (CPU 模式)"
        echo "  up-gpu         启动服务 (GPU 模式)"
        echo "  down           停止所有服务"
        echo "  logs           查看实时日志"
        echo "  status         查看服务状态"
        echo "  test           测试 API 接口"
        echo "  download       预下载模型到缓存"
        echo ""
        echo "环境变量:"
        echo "  MODEL_NAME     指定模型 (默认: Qwen/Qwen2.5-0.5B-Instruct)"
        echo "  HF_ENDPOINT    HF 镜像地址 (国内: https://hf-mirror.com)"
        echo ""
        echo "示例:"
        echo "  ./deploy.sh build && ./deploy.sh up     # 构建并启动"
        echo "  ./deploy.sh test                        # 测试接口"
        echo "  MODEL_NAME=Qwen/Qwen2.5-7B-Instruct ./deploy.sh up-gpu  # GPU 部署大模型"
        echo "  HF_ENDPOINT=https://hf-mirror.com ./deploy.sh download   # 国内下载"
        echo ""
        ;;
    *)
        error "未知命令: $1"
        echo "运行 ./deploy.sh help 查看帮助"
        exit 1
        ;;
esac
