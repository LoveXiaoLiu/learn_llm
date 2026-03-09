#!/bin/bash
# ============================================================
# Jupyter Book 2.x 构建与预览脚本
# 《动手学大语言模型：基于 Apple Silicon 的全流程实战》
# ============================================================

set -e

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # 无颜色

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  📖 动手学大语言模型 — Jupyter Book 构建工具              ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# 获取项目根目录（脚本所在目录）
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# ----------------------------------------------------------
# 功能函数
# ----------------------------------------------------------

install_deps() {
    echo -e "${YELLOW}📦 安装 Jupyter Book 2.x 依赖...${NC}"
    pip install jupyter-book
    echo -e "${GREEN}✅ 依赖安装完成${NC}"
    echo ""
}

build_book() {
    echo -e "${YELLOW}🔨 开始构建 Jupyter Book...${NC}"
    echo ""

    # 清理旧的构建产物
    if [ -d "_build" ]; then
        echo "  🧹 清理旧的构建产物..."
        rm -rf _build
    fi

    # 构建 HTML
    jupyter-book build --html

    echo ""
    echo -e "${GREEN}✅ 构建完成！${NC}"
    echo ""
    echo "  📂 输出目录: ${PROJECT_DIR}/_build/html/"
    echo "  🌐 预览方式: ./build_book.sh preview  (启动 HTTP 服务器)"
    echo "  🚀 实时预览: ./build_book.sh start    (支持热更新)"
    echo ""
    echo -e "  ${RED}⚠️  注意：不能直接用浏览器打开 index.html，需要通过 HTTP 服务器访问${NC}"
    echo ""
}

preview_book() {
    echo -e "${YELLOW}🌐 启动本地预览服务器...${NC}"

    BUILD_DIR="${PROJECT_DIR}/_build/html"

    if [ ! -d "$BUILD_DIR" ]; then
        echo -e "${RED}❌ 尚未构建，请先运行: ./build_book.sh build${NC}"
        exit 1
    fi

    echo ""
    echo "  📖 在浏览器中打开: http://localhost:8000"
    echo "  ⏹  按 Ctrl+C 停止服务器"
    echo ""

    cd "$BUILD_DIR"
    python -m http.server 8000
}

open_book() {
    BUILD_DIR="${PROJECT_DIR}/_build/html"

    if [ ! -d "$BUILD_DIR" ]; then
        echo -e "${RED}❌ 尚未构建，请先运行: ./build_book.sh build${NC}"
        exit 1
    fi

    echo -e "${GREEN}🌐 启动 HTTP 服务器并打开浏览器...${NC}"
    echo ""
    echo "  📖 在浏览器中打开: http://localhost:8000"
    echo "  ⏹  按 Ctrl+C 停止服务器"
    echo ""

    # 后台启动服务器，等待 1 秒后打开浏览器
    cd "$BUILD_DIR"
    python -m http.server 8000 &
    SERVER_PID=$!
    sleep 1
    open "http://localhost:8000"

    # 等待用户按 Ctrl+C 停止
    trap "kill $SERVER_PID 2>/dev/null; exit 0" INT
    wait $SERVER_PID
}

start_book() {
    echo -e "${YELLOW}🚀 启动 MyST 实时预览服务器（支持热更新）...${NC}"
    echo ""
    echo "  📖 在浏览器中打开: http://localhost:3000"
    echo "  ⏹  按 Ctrl+C 停止服务器"
    echo ""

    jupyter-book start
}

show_help() {
    echo "用法: ./build_book.sh [命令]"
    echo ""
    echo "命令:"
    echo "  install   安装 Jupyter Book 2.x 依赖"
    echo "  build     构建书籍静态网站"
    echo "  preview   启动本地 HTTP 服务器预览构建产物 (http://localhost:8000)"
    echo "  start     启动 MyST 实时预览服务器，支持热更新 (http://localhost:3000)"
    echo "  open      构建 + 启动 HTTP 服务器 + 打开浏览器"
    echo "  all       安装依赖 + 构建 + 启动服务器 + 打开浏览器"
    echo "  help      显示此帮助信息"
    echo ""
    echo "示例:"
    echo "  ./build_book.sh all       # 一键完成所有步骤"
    echo "  ./build_book.sh start     # 实时预览（推荐写作时使用）"
    echo "  ./build_book.sh build     # 仅重新构建"
    echo "  ./build_book.sh preview   # 启动本地 HTTP 服务器预览"
}

# ----------------------------------------------------------
# 主逻辑
# ----------------------------------------------------------

case "${1:-help}" in
    install)
        install_deps
        ;;
    build)
        build_book
        ;;
    preview)
        preview_book
        ;;
    start)
        start_book
        ;;
    open)
        build_book
        open_book
        ;;
    all)
        install_deps
        build_book
        open_book
        ;;
    help|*)
        show_help
        ;;
esac
