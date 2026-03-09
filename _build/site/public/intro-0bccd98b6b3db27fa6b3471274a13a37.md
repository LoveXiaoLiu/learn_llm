# 📖 动手学大语言模型

> **基于 Apple Silicon 的全流程实战**

:::{tip} 欢迎
从零到一，在 Mac 上跑通大模型**预训练、微调与部署**的完整流程。
:::

## 🎯 本书定位

- **目标读者**：有 Python 基础、想深入理解大模型的开发者 / 研究者
- **核心卖点**：在消费级硬件（Apple M3 Pro 36GB）上实践大模型全流程
- **风格**：理论 + 实战并重，每章都有可运行的完整代码

## 💻 硬件环境

| 项目 | 配置 |
|------|------|
| 芯片 | Apple M3 Pro |
| 内存 | 36GB（CPU / GPU 统一内存） |
| 系统 | macOS |

## 📚 全书结构

本书分为 **6 大部分、17 章 + 附录**，覆盖大模型全流程：

### 第一部分 · 基础篇 — 理解大模型的底层逻辑
- 第1章 大语言模型全景图
- 第2章 环境搭建：让你的 Mac 成为 AI 工作站
- 第3章 数学基础速览

### 第二部分 · 核心篇 — 从零手写 Transformer
- 第4章 词嵌入与 Tokenizer
- 第5章 注意力机制：Transformer 的灵魂
- 第6章 构建完整的 Transformer 解码器

### 第三部分 · 预训练篇 — 让模型学会"说话"
- 第7章 预训练数据工程
- 第8章 预训练实战
- 第9章 分布式训练原理（拓展阅读）

### 第四部分 · 微调篇 — 让模型"听话"
- 第10章 微调方法论
- 第11章 指令微调（SFT）实战
- 第12章 人类对齐：RLHF 与 DPO

### 第五部分 · 推理篇 — 让模型高效运行
- 第13章 推理优化原理
- 第14章 推理部署实战

### 第六部分 · 应用篇 — 构建 AI 应用
- 第15章 RAG：检索增强生成
- 第16章 Agent：让大模型使用工具
- 第17章 模型评估与安全

## 🚀 快速开始

```bash
# 克隆仓库
git clone <repo-url>
cd huggingface_llm

# 创建虚拟环境
conda create -n llm python=3.11
conda activate llm

# 安装依赖
pip install -r requirements.txt

# 安装 Jupyter Book 2.x（用于构建网站）
pip install jupyter-book

# 本地构建
jupyter-book build --html
```

构建完成后打开 `_build/html/index.html` 即可在浏览器中查看。

## 📝 许可证

本书内容及代码仅供学习交流使用。
