"""
第16章 Agent 智能体 —— 工具调用 Agent 演示
运行方式: python agent_demo.py

本脚本覆盖:
- ReAct 推理框架
- 工具定义与调用
- 简单的 Agent 循环
- 多步推理

不依赖 LangChain，从零实现简单 Agent
"""

import json
import math
import re
from datetime import datetime


# ============================================================
# 工具定义
# ============================================================

def tool_calculator(expression: str) -> str:
    """数学计算工具"""
    try:
        # 安全地计算数学表达式
        allowed_names = {"abs": abs, "round": round, "min": min, "max": max,
                         "pow": pow, "sqrt": math.sqrt, "pi": math.pi, "e": math.e}
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"计算结果: {expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"


def tool_get_time() -> str:
    """获取当前时间"""
    now = datetime.now()
    return f"当前时间: {now.strftime('%Y年%m月%d日 %H:%M:%S')}"


def tool_search(query: str) -> str:
    """模拟搜索工具（实际应调用搜索API）"""
    # 模拟搜索结果
    mock_results = {
        "transformer": "Transformer 是一种基于注意力机制的神经网络架构，由 Google 在 2017 年提出。",
        "python": "Python 是一种高级编程语言，以简洁和可读性著称。最新版本是 Python 3.12。",
        "apple": "Apple Inc. 是一家美国科技公司，市值约 3 万亿美元。",
        "大模型": "大语言模型（LLM）是基于 Transformer 的神经网络，通过大规模数据预训练获得语言能力。",
    }

    for key, result in mock_results.items():
        if key.lower() in query.lower():
            return f"搜索结果: {result}"
    return f"搜索 '{query}': 未找到相关结果"


def tool_string_length(text: str) -> str:
    """计算字符串长度"""
    return f"字符串 '{text[:20]}...' 的长度是 {len(text)} 个字符"


# 工具注册表
TOOLS = {
    "calculator": {
        "function": tool_calculator,
        "description": "执行数学计算。输入数学表达式字符串。",
        "parameters": {"expression": "数学表达式，如 '2 + 3 * 4'"},
    },
    "get_time": {
        "function": tool_get_time,
        "description": "获取当前日期和时间。无需输入参数。",
        "parameters": {},
    },
    "search": {
        "function": tool_search,
        "description": "搜索信息。输入搜索关键词。",
        "parameters": {"query": "搜索关键词"},
    },
    "string_length": {
        "function": tool_string_length,
        "description": "计算字符串的字符数。输入要计算长度的文本。",
        "parameters": {"text": "要计算长度的文本"},
    },
}


# ============================================================
# Agent 核心逻辑
# ============================================================

class SimpleAgent:
    """
    简单的 ReAct Agent

    ReAct 循环:
    1. Thought: 思考下一步该做什么
    2. Action: 调用工具
    3. Observation: 获取工具返回结果
    4. 重复直到得到最终答案
    """

    def __init__(self, tools: dict, max_steps: int = 5):
        self.tools = tools
        self.max_steps = max_steps

    def _build_system_prompt(self) -> str:
        """构建包含工具描述的系统提示"""
        tool_descriptions = []
        for name, info in self.tools.items():
            params = json.dumps(info["parameters"], ensure_ascii=False)
            tool_descriptions.append(
                f"- {name}: {info['description']} 参数: {params}"
            )

        return f"""你是一个能使用工具的 AI 助手。

可用工具:
{chr(10).join(tool_descriptions)}

请按以下格式思考和行动:
Thought: [你的思考]
Action: [工具名称]
Action Input: [工具参数]

获得工具返回后继续思考，直到得到最终答案:
Final Answer: [最终回答]"""

    def _simulate_llm(self, question: str, history: list) -> dict:
        """
        模拟 LLM 的推理（实际应调用真正的 LLM）

        这里用规则模拟，展示 Agent 的工作流程
        """
        question_lower = question.lower()

        # 如果已经有足够的观察结果，给出最终答案
        if len(history) >= 2:
            observations = [h["observation"] for h in history if "observation" in h]
            return {
                "type": "final",
                "answer": f"根据查询结果，{' '.join(observations)}"
            }

        # 根据问题类型选择工具
        if any(word in question_lower for word in ["计算", "加", "减", "乘", "除", "多少"]):
            # 提取数学表达式
            nums = re.findall(r'\d+', question)
            if "加" in question and len(nums) >= 2:
                expr = f"{nums[0]} + {nums[1]}"
            elif "乘" in question and len(nums) >= 2:
                expr = f"{nums[0]} * {nums[1]}"
            else:
                expr = " + ".join(nums) if nums else "0"
            return {"type": "action", "tool": "calculator", "input": expr}

        elif any(word in question_lower for word in ["时间", "日期", "几点", "今天"]):
            return {"type": "action", "tool": "get_time", "input": ""}

        elif any(word in question_lower for word in ["搜索", "什么是", "介绍"]):
            # 提取搜索关键词
            for key in ["什么是", "介绍"]:
                if key in question:
                    query = question.split(key)[-1].strip().rstrip("？?")
                    return {"type": "action", "tool": "search", "input": query}
            return {"type": "action", "tool": "search", "input": question}

        elif "长度" in question_lower or "字数" in question_lower:
            text = re.search(r'["""](.*?)["""]', question)
            if text:
                return {"type": "action", "tool": "string_length", "input": text.group(1)}

        # 默认直接回答
        return {"type": "final", "answer": f"这个问题我需要更多信息来回答: {question}"}

    def run(self, question: str, verbose: bool = True) -> str:
        """
        运行 Agent

        Args:
            question: 用户问题
            verbose: 是否打印详细过程

        Returns:
            最终回答
        """
        if verbose:
            print(f"\n  🤔 用户问题: {question}")

        history = []

        for step in range(self.max_steps):
            # LLM 思考
            response = self._simulate_llm(question, history)

            if response["type"] == "final":
                if verbose:
                    print(f"\n  Step {step + 1} - Final Answer:")
                    print(f"    💬 {response['answer']}")
                return response["answer"]

            elif response["type"] == "action":
                tool_name = response["tool"]
                tool_input = response["input"]

                if verbose:
                    print(f"\n  Step {step + 1}:")
                    print(f"    🧠 Thought: 需要使用 {tool_name} 工具")
                    print(f"    🔧 Action: {tool_name}({tool_input!r})")

                # 调用工具
                if tool_name in self.tools:
                    tool_func = self.tools[tool_name]["function"]
                    if tool_input:
                        observation = tool_func(tool_input)
                    else:
                        observation = tool_func()
                else:
                    observation = f"错误: 工具 '{tool_name}' 不存在"

                if verbose:
                    print(f"    👁️ Observation: {observation}")

                history.append({
                    "tool": tool_name,
                    "input": tool_input,
                    "observation": observation,
                })

        return "达到最大步数，无法完成任务"


def demo_agent():
    """Agent 演示"""
    print("=" * 60)
    print("16.2 ReAct Agent 演示")
    print("=" * 60)

    agent = SimpleAgent(TOOLS, max_steps=5)

    questions = [
        "现在几点了？",
        "计算 123 加 456 等于多少",
        "什么是大模型？",
        "搜索 Transformer 的介绍",
    ]

    for question in questions:
        print(f"\n{'─' * 50}")
        answer = agent.run(question, verbose=True)
    print()


def demo_tools():
    """工具注册表展示"""
    print("=" * 60)
    print("16.1 工具定义")
    print("=" * 60)

    print(f"\n  注册的工具:")
    for name, info in TOOLS.items():
        print(f"\n    🔧 {name}")
        print(f"       描述: {info['description']}")
        if info['parameters']:
            print(f"       参数: {info['parameters']}")
    print()


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第16章 Agent 智能体                                   ║")
    print("║     让大模型使用工具、执行多步推理                         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    demo_tools()
    demo_agent()

    print("=" * 60)
    print("✅ Agent 演示完成！")
    print()
    print("💡 实际应用中，_simulate_llm 应该替换为真正的 LLM 调用")
    print("   可以使用 Ollama API 或 transformers 作为后端")
    print()
    print("   下一章: 第17章 评估与基准测试")
    print("=" * 60)


if __name__ == "__main__":
    main()
