# 第2章 环境搭建：让你的 Mac 成为 AI 工作站

> **本章目标**：在 Apple Silicon Mac 上搭建完整的大模型开发环境，理解 MPS 和 MLX 加速原理，安装并验证 PyTorch、MLX、HuggingFace 全家桶，确保后续章节所有代码都能顺利运行。

---

## 2.1 Apple Silicon 的统一内存架构与 MPS 加速

### 2.1.1 为什么 Apple Silicon 适合学习大模型？

传统 PC 上，CPU 和 GPU 各有独立的内存（DRAM 和 VRAM）。数据在 CPU 内存和 GPU 显存之间来回拷贝，是一个巨大的性能瓶颈。而且消费级显卡（如 RTX 4090）通常只有 24GB 显存，严重限制了能运行的模型大小。

Apple Silicon（M1/M2/M3/M4 系列）采用了 **统一内存架构（Unified Memory Architecture, UMA）**：

```
┌──────────────────────────────────────────────────┐
│                   Apple M3 Pro                    │
│                                                   │
│  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
│  │ CPU 核心  │  │ GPU 核心  │  │ Neural Engine │  │
│  │ (高性能+  │  │ (18 核)   │  │  (16 核)      │  │
│  │  高效核心) │  │          │  │               │  │
│  └─────┬─────┘  └─────┬────┘  └──────┬────────┘  │
│        │              │              │            │
│        └──────────────┼──────────────┘            │
│                       │                           │
│              ┌────────▼────────┐                  │
│              │   统一内存 36GB   │                 │
│              │  (CPU/GPU 共享)   │                │
│              │  带宽: 150GB/s    │                 │
│              └─────────────────┘                  │
│                                                   │
└──────────────────────────────────────────────────┘
```

**UMA 的三大优势**：

| 优势 | 说明 | 对大模型的意义 |
|------|------|---------------|
| **无需数据拷贝** | CPU 和 GPU 访问同一片内存 | 加载模型零开销 |
| **大内存可用** | 36GB 全部可用于 GPU 计算 | 能跑 7B 甚至 13B 模型 |
| **低功耗** | 不需要独立显卡的高功耗 | 笔记本就能跑大模型 |

**与 NVIDIA GPU 的对比**：

| 指标 | M3 Pro (36GB) | RTX 4090 (24GB) | 说明 |
|------|--------------|-----------------|------|
| 可用显存 | 36GB (统一内存) | 24GB VRAM | M3 Pro 内存更大 |
| FP16 算力 | ~7 TFLOPS | ~165 TFLOPS | NVIDIA 算力碾压 |
| 内存带宽 | 150 GB/s | 1008 GB/s | NVIDIA 带宽更高 |
| 功耗 | ~30W | ~450W | M3 Pro 功耗极低 |
| 价格 | 笔记本自带 | ￥16000+ | M3 Pro 性价比高 |

**结论**：Apple Silicon 不适合训练超大模型（算力不够），但非常适合：
- ✅ 学习和理解大模型原理（训练小模型）
- ✅ 微调 7B 级别模型（LoRA/QLoRA）
- ✅ 本地推理和部署（MLX/llama.cpp 优化很好）
- ✅ 开发和调试 AI 应用

### 2.1.2 MPS（Metal Performance Shaders）

MPS 是 Apple 提供的 GPU 加速框架，PyTorch 从 1.12 版本开始支持 MPS 后端。

**MPS 的工作原理**：
```
PyTorch 代码 → MPS 后端 → Metal API → Apple GPU 硬件
```

它将 PyTorch 的张量运算映射到 Apple 的 Metal GPU 指令上，让你不需要 CUDA 也能享受 GPU 加速。

### 2.1.3 MLX —— Apple 的原生 ML 框架

2023 年底，Apple 推出了 **MLX** 框架，专门为 Apple Silicon 设计：

| 对比 | PyTorch + MPS | MLX |
|------|-------------|-----|
| 开发者 | Meta | Apple |
| 设计目标 | 通用 ML 框架 | Apple Silicon 专用 |
| 内存管理 | 需要手动 `.to("mps")` | 自动利用统一内存，惰性求值 |
| API 风格 | PyTorch 风格 | 类似 NumPy/PyTorch |
| 生态 | 最丰富 | 快速增长中 |
| 推荐场景 | 学习、开发、兼容性 | 推理、微调、Mac 专属优化 |

> 📌 **本书策略**：以 PyTorch + MPS 为主线（通用性强），MLX 作为补充（Apple 专属优化）。

---

## 2.2 Python 环境配置

### 2.2.1 安装 Miniforge（推荐）

Miniforge 是 Conda 的一个轻量级发行版，对 Apple Silicon 原生支持最好。

```bash
# 方式1：使用 Homebrew 安装（推荐）
brew install miniforge

# 方式2：手动下载安装
# 访问 https://github.com/conda-forge/miniforge/releases
# 下载 Miniforge3-MacOSX-arm64.sh
bash Miniforge3-MacOSX-arm64.sh
```

> ⚠️ **重要**：不要使用 Anaconda 或 Miniconda 的 x86 版本！必须确保是 arm64 原生版本，否则所有计算都会通过 Rosetta 2 转译，性能大打折扣。

安装完成后，**必须先初始化 shell 集成**：
```bash
# 初始化 conda（zsh 是 macOS 默认 shell）
conda init zsh

# 重新加载配置（或者关闭终端重新打开）
source ~/.zshrc
```

> ⚠️ 如果跳过这一步，直接运行 `conda activate` 会报错：
> `CondaError: Run 'conda init' before 'conda activate'`
> 这是因为 conda 需要在 shell 中注入初始化脚本才能切换环境。

验证安装：
```bash
# 检查 conda 版本
conda --version

# 确认是 arm64 原生版本
python -c "import platform; print(platform.machine())"
# 应该输出: arm64
```

### 2.2.2 创建专用虚拟环境

```bash
# 创建名为 llm 的环境，使用 Python 3.11
conda create -n llm python=3.11 -y

# 激活环境
conda activate llm

# 验证 Python 版本
python --version
# Python 3.11.x

# 验证是 arm64 原生
python -c "import platform; print(f'架构: {platform.machine()}, 系统: {platform.system()}')"
# 架构: arm64, 系统: Darwin
```

> 💡 **为什么选 Python 3.11？**
> - 3.11 对比 3.10 有 10-60% 的性能提升
> - 所有主流 ML 库都已支持 3.11
> - 3.12 目前部分库兼容性还有问题（持续改善中）

### 2.2.3 安装核心依赖

```bash
# 确保在 llm 环境中
conda activate llm

# 1. 安装 PyTorch（MPS 支持已内置）
pip install torch torchvision torchaudio

# 2. 安装 HuggingFace 生态
pip install transformers datasets accelerate tokenizers

# 3. 安装微调相关
pip install peft trl

# 4. 安装 MLX（Apple Silicon 专用）
pip install mlx mlx-lm

# 5. 安装工具类
pip install sentencepiece protobuf
pip install matplotlib seaborn wandb
pip install jupyter ipywidgets
pip install tqdm numpy pandas

# 或者一键安装（使用项目根目录的 requirements.txt）
pip install -r requirements.txt
```

---

## 2.3 PyTorch MPS 后端验证

这是最关键的一步。运行以下代码验证 PyTorch 能正确使用 Apple GPU：

```python
# 运行方式: python verify_pytorch_mps.py
# 详见本目录下的 verify_pytorch_mps.py
```

**你应该看到的输出**（关键部分）：
```
✅ MPS 可用！PyTorch 可以使用 Apple GPU 加速
设备信息:
  PyTorch 版本: 2.x.x
  MPS 设备可用: True
  MPS 设备已构建: True

GPU 加速测试:
  矩阵大小: 4096 x 4096
  CPU 耗时: x.xxxx 秒
  MPS 耗时: x.xxxx 秒
  加速比: x.xx 倍
```

如果 MPS 不可用，请参考 2.6 节的常见问题排查。

---

## 2.4 MLX 框架安装与初体验

### 2.4.1 MLX 简介

MLX 是 Apple 机器学习研究团队于 2023 年 12 月开源的框架，核心特点：

1. **惰性求值（Lazy Evaluation）**：计算图在真正需要结果时才执行
2. **统一内存**：数组存在共享内存中，CPU 和 GPU 操作无需数据迁移
3. **可组合的函数变换**：自动微分、自动向量化、计算图优化
4. **动态图**：和 PyTorch 一样的动态图机制，方便调试

### 2.4.2 MLX vs NumPy vs PyTorch

```python
# 运行方式: python verify_mlx.py
# 详见本目录下的 verify_mlx.py
```

### 2.4.3 用 MLX 运行大模型推理

MLX 生态中有一个非常方便的库 `mlx-lm`，可以直接在 Mac 上运行主流大模型：

```bash
# 安装（如果还没装）
pip install mlx-lm

# 命令行快速体验（会自动下载模型）
mlx_lm.generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
                --prompt "请用一句话解释什么是大语言模型" \
                --max-tokens 100
```

> 💡 首次运行会下载模型文件（约 400MB），请确保网络通畅。如果访问 HuggingFace 有困难，可以设置镜像（见 2.6 节）。

---

## 2.5 HuggingFace 生态介绍

HuggingFace 是大模型领域最重要的开源生态，可以类比为"AI 界的 GitHub"。我们将在后续章节中大量使用。

### 2.5.1 核心组件

```
HuggingFace 生态
├── 🤗 Hub          # 模型/数据集托管平台（类似 GitHub）
├── transformers     # 模型库（加载/推理/训练）
├── datasets         # 数据集库（加载/处理/缓存）
├── tokenizers       # 分词器库（Rust 实现，速度快）
├── accelerate       # 分布式训练工具
├── peft             # 参数高效微调（LoRA 等）
├── trl              # 强化学习训练（RLHF/DPO）
└── evaluate         # 评估指标库
```

### 2.5.2 Transformers 库核心概念

Transformers 库有三个最重要的类：

| 类 | 用途 | 示例 |
|---|------|------|
| `AutoTokenizer` | 加载分词器 | 将文本转为 Token ID |
| `AutoModel` / `AutoModelForCausalLM` | 加载模型 | 语言模型推理 |
| `pipeline` | 一键推理 | 文本生成、分类、翻译等 |

```python
# 运行方式: python verify_huggingface.py
# 详见本目录下的 verify_huggingface.py
```

### 2.5.3 Datasets 库

```python
from datasets import load_dataset

# 加载知名数据集（以 Alpaca 为例）
# dataset = load_dataset("tatsu-lab/alpaca")

# 加载本地数据
# dataset = load_dataset("json", data_files="my_data.jsonl")
```

### 2.5.4 PEFT 库（LoRA 微调）

```python
from peft import LoraConfig, get_peft_model

# 这是后续第 11 章的核心内容
# LoRA 的本质是冻结原模型，只训练一个低秩矩阵
# lora_config = LoraConfig(r=16, lora_alpha=32, ...)
```

---

## 2.6 常见问题排查

### 问题 1：MPS 不可用

**症状**：`torch.backends.mps.is_available()` 返回 `False`

**解决方案**：
```bash
# 1. 确认 macOS 版本 >= 12.3
sw_vers

# 2. 确认 PyTorch 版本 >= 1.12
python -c "import torch; print(torch.__version__)"

# 3. 重新安装 PyTorch（确保是 arm64 版本）
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio
```

### 问题 2：HuggingFace 下载慢或无法连接

**解决方案：使用镜像**：
```bash
# 方式1：设置环境变量（推荐）
export HF_ENDPOINT=https://hf-mirror.com

# 方式2：写入 shell 配置文件（永久生效）
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.zshrc
source ~/.zshrc

# 方式3：在 Python 代码中设置
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
```

### 问题 3：MPS 运行时报错 "not implemented for MPS"

**症状**：某些 PyTorch 算子在 MPS 上尚未实现

**解决方案**：
```python
# 将不支持的操作回退到 CPU
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# 或者在代码中只把支持的部分放到 MPS
# 大部分常用操作已经支持，这个问题在新版 PyTorch 中越来越少见
```

### 问题 4：内存不足 (OOM)

**症状**：运行大模型时系统卡死或进程被杀

**解决方案**：
```python
# 1. 使用量化模型（后续第 13 章详细讲）
# 4-bit 量化的 7B 模型约需 4-5GB
# 8-bit 量化的 7B 模型约需 8-9GB

# 2. 减小 batch_size
# 3. 使用梯度累积代替大 batch
# 4. 关闭不必要的应用释放内存
```

### 问题 5：import mlx 报错

**解决方案**：
```bash
# MLX 只支持 Apple Silicon Mac
# 确认芯片架构
uname -m  # 应该输出 arm64

# 重新安装
pip uninstall mlx mlx-lm
pip install mlx mlx-lm
```

---

## 📝 第2章练习题

1. **动手实践**：运行 `verify_pytorch_mps.py`，记录你的 MPS 加速比
2. **动手实践**：运行 `verify_mlx.py`，对比 MLX 和 NumPy 的性能差异
3. **动手实践**：运行 `verify_huggingface.py`，使用 HuggingFace 加载一个模型并生成文本
4. **思考题**：为什么 Apple 要单独开发 MLX，而不是直接优化 PyTorch 的 MPS 后端？
5. **拓展阅读**：
   - [Apple MLX 官方文档](https://ml-explore.github.io/mlx/)
   - [PyTorch MPS 后端文档](https://pytorch.org/docs/stable/notes/mps.html)
   - [HuggingFace 文档](https://huggingface.co/docs)

### 下一章预告

> 📖 **第3章：数学基础速览**
> 
> 我们将快速回顾线性代数、概率论和微积分中与大模型最相关的知识点，并用代码验证每个数学公式。这一章是"按需阅读"的——如果你对数学基础已经很熟悉，可以跳过直接进入第4章。
