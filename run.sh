#!/bin/bash
# ============================================================
# 本地快捷启动脚本
# 用法: ./run.sh [章节号] [脚本名]
# 示例: ./run.sh 1 eliza     # 运行 ch01 的 eliza_demo.py
#       ./run.sh 14           # 运行 ch14 的推理服务
#       ./run.sh list         # 列出所有可运行的脚本
#       ./run.sh setup        # 初始化环境
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
PYTHON="python3"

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

# ==================== 环境初始化 ====================
setup_env() {
    info "初始化 Python 虚拟环境..."

    if [ ! -d "$VENV_DIR" ]; then
        $PYTHON -m venv "$VENV_DIR"
        ok "虚拟环境创建成功: $VENV_DIR"
    else
        ok "虚拟环境已存在"
    fi

    source "$VENV_DIR/bin/activate"
    info "安装依赖..."
    pip install --upgrade pip -q
    pip install -r "$PROJECT_DIR/requirements.txt" -q
    ok "依赖安装完成！"

    info "环境信息:"
    echo "  Python: $(python --version)"
    echo "  Pip: $(pip --version | awk '{print $2}')"
    echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo '未安装')"
    echo "  MPS 可用: $(python -c 'import torch; print(torch.backends.mps.is_available())' 2>/dev/null || echo 'N/A')"
}

# ==================== 激活环境 ====================
activate_env() {
    if [ -d "$VENV_DIR" ]; then
        source "$VENV_DIR/bin/activate"
    else
        warn "虚拟环境不存在，先运行: ./run.sh setup"
        exit 1
    fi
}

# ==================== 列出所有脚本 ====================
list_scripts() {
    echo ""
    echo "=========================================="
    echo "  可运行的章节脚本"
    echo "=========================================="
    echo ""

    for dir in "$PROJECT_DIR"/ch*/; do
        [ -d "$dir" ] || continue
        chapter=$(basename "$dir")
        ch_num="${chapter#ch}"
        ch_num="${ch_num%%_*}"

        echo -e "${BLUE}[$chapter]${NC}"
        for py in "$dir"*.py; do
            [ -f "$py" ] || continue
            script_name=$(basename "$py" .py)
            # 提取脚本第一行注释作为描述
            desc=$(head -5 "$py" | grep -E "^(第|#)" | head -1 | sed 's/^[# ]*//' | sed 's/"""//g')
            echo "  ./run.sh $ch_num $script_name    # $desc"
        done
        echo ""
    done
}

# ==================== 查找并运行脚本 ====================
run_script() {
    local ch_num="$1"
    local script_name="$2"

    # 补零：1 -> 01
    local ch_padded=$(printf "%02d" "$ch_num")

    # 查找章节目录
    local ch_dir
    ch_dir=$(find "$PROJECT_DIR" -maxdepth 1 -type d -name "ch${ch_padded}_*" | head -1)

    if [ -z "$ch_dir" ]; then
        error "未找到第 ${ch_num} 章的目录"
        list_scripts
        exit 1
    fi

    # 如果没指定脚本名，列出该章节的脚本
    if [ -z "$script_name" ]; then
        info "第 ${ch_num} 章可用脚本:"
        for py in "$ch_dir"/*.py; do
            [ -f "$py" ] || continue
            echo "  $(basename "$py" .py)"
        done
        echo ""
        echo "用法: ./run.sh $ch_num <脚本名>"
        return
    fi

    # 模糊匹配脚本文件
    local py_file
    py_file=$(find "$ch_dir" -name "*${script_name}*.py" | head -1)

    if [ -z "$py_file" ]; then
        error "未找到脚本: ${script_name} (在 $ch_dir 中)"
        exit 1
    fi

    activate_env

    ok "运行: $py_file"
    echo "=========================================="
    python "$py_file"
}

# ==================== 主逻辑 ====================
case "${1:-help}" in
    setup)
        setup_env
        ;;
    list)
        list_scripts
        ;;
    help|-h|--help)
        echo ""
        echo "用法: ./run.sh <命令>"
        echo ""
        echo "命令:"
        echo "  setup              初始化虚拟环境并安装依赖"
        echo "  list               列出所有可运行的脚本"
        echo "  <章节号>            列出该章节的脚本"
        echo "  <章节号> <脚本名>   运行指定脚本"
        echo ""
        echo "示例:"
        echo "  ./run.sh setup           # 初始化环境"
        echo "  ./run.sh list            # 查看所有脚本"
        echo "  ./run.sh 1 eliza         # 运行第1章 eliza_demo"
        echo "  ./run.sh 1 bigram        # 运行第1章 bigram_model"
        echo "  ./run.sh 14              # 查看第14章可用脚本"
        echo "  ./run.sh 14 inference    # 运行推理服务"
        echo ""
        ;;
    *)
        if [[ "$1" =~ ^[0-9]+$ ]]; then
            run_script "$1" "$2"
        else
            error "未知命令: $1"
            echo "运行 ./run.sh help 查看帮助"
            exit 1
        fi
        ;;
esac
