# 第16章 Agent 智能体

> **本章目标**：让大模型不只是"回答问题"，而是能够使用工具、执行多步推理、完成复杂任务的智能体（Agent）。

---

## 从对话到行动

| 模式 | 能力 | 例子 |
|------|------|------|
| 对话 | 只能回答 | "明天天气怎样？"→"我不知道，我没有实时信息" |
| **Agent** | 调用工具 | "明天天气怎样？"→ 调用天气API → "明天晴，25°C" |

## 16.1 Agent 核心概念

### ReAct 框架

```
Thought: 用户想知道明天的天气，我需要调用天气 API
Action: call_weather_api(city="北京", date="tomorrow")
Observation: {"temp": 25, "condition": "晴"}
Thought: 我已经获得了天气信息，可以回答了
Answer: 明天北京天气晴朗，气温25°C。
```

### Agent 架构

```
┌─────────────────────────────────────────┐
│                Agent                     │
│  ┌─────────┐   ┌─────────────────────┐  │
│  │  LLM    │ ← │ System Prompt       │  │
│  │ (大脑)  │   │ + 工具描述          │  │
│  └────┬────┘   └─────────────────────┘  │
│       │                                   │
│       ▼                                   │
│  ┌─────────────────────────────────────┐ │
│  │        工具集 (Tools)                │ │
│  │  🔍 搜索  📊 计算  📁 文件  🌐 API │ │
│  └─────────────────────────────────────┘ │
└─────────────────────────────────────────┘
```

## 16.2 Function Calling

```python
"""
实现简单的 Function Calling Agent
运行方式: python agent_demo.py
"""
tools = [
    {
        "name": "calculate",
        "description": "执行数学计算",
        "parameters": {"expression": "数学表达式字符串"}
    },
    {
        "name": "search",
        "description": "搜索信息",
        "parameters": {"query": "搜索关键词"}
    }
]

# LLM 根据工具描述决定调用哪个工具
# 然后解析工具返回结果，继续推理
```

## 16.3 多步推理

复杂任务需要多步推理：

```
问题: "比较 Apple 和 Microsoft 今天的股价"

Step 1: search("Apple stock price today") → $178.50
Step 2: search("Microsoft stock price today") → $415.30
Step 3: calculate("415.30 - 178.50") → $236.80
Step 4: 综合回答
```

## 16.4 主流 Agent 框架

| 框架 | 特点 | 适用场景 |
|------|------|---------|
| **LangChain** | 功能最全 | 复杂应用 |
| **LlamaIndex** | 数据为中心 | RAG + Agent |
| **AutoGPT** | 全自动 | 探索性任务 |
| **CrewAI** | 多 Agent 协作 | 团队任务 |

## 16.5 在 Mac 上构建 Agent

```python
"""
使用本地模型构建 Agent
"""
# 使用 Ollama 提供本地 LLM
# 结合 LangChain 构建工具调用链
# 全部在 Mac 本地运行，无需 API Key
```

---

## 📝 第16章练习题

1. **动手实践**：运行 `agent_demo.py`，构建一个能使用计算器和搜索的 Agent
2. **思考题**：Agent 的可靠性如何保证？如果 LLM 调用了错误的工具怎么办？

### 下一章预告

> 📖 **第17章：评估与基准测试**
