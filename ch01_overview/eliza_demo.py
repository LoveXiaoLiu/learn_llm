"""
第1章 - 示例 1：ELIZA 风格的规则对话系统
===========================================

体验 NLP 最早期的"人机对话"是如何实现的。
ELIZA（1966）通过简单的模式匹配和文本替换来模拟对话，
它不"理解"语言，只是机械地响应关键词。

运行方式:
    python eliza_demo.py

你可以进入交互模式和 ELIZA 对话，输入 "退出" 结束。
"""


def eliza_respond(user_input: str) -> str:
    """
    ELIZA 风格的简单模式匹配对话
    
    工作原理：
    1. 将用户输入转为小写
    2. 按优先级遍历关键词规则
    3. 匹配到关键词后，用模板生成回复
    4. 如果没有匹配到，使用默认回复
    """
    user_input = user_input.strip()
    
    # 基于关键词的规则匹配（按优先级排列）
    rules = [
        # (关键词, 回复模板)
        # {rest} 会被替换为关键词后面的内容
        ("我觉得", "为什么你觉得{rest}？"),
        ("我认为", "你为什么这样认为呢？让我们深入聊聊{rest}。"),
        ("我是", "你为什么说你是{rest}？这让你感觉怎么样？"),
        ("我不", "为什么你不{rest}？"),
        ("我想", "如果你{rest}了，会怎么样呢？"),
        ("我喜欢", "{rest}有什么特别吸引你的地方吗？"),
        ("我讨厌", "你为什么讨厌{rest}？这种感觉从什么时候开始的？"),
        ("我害怕", "面对{rest}，你通常会怎么应对？"),
        ("因为", "'因为{rest}'——你确定这是真正的原因吗？"),
        ("对不起", "请不要道歉，继续说。"),
        ("你好", "你好！今天感觉怎么样？"),
        ("为什么", "你觉得为什么呢？试着说说你的想法。"),
        ("怎么", "你对此有什么自己的看法吗？"),
        ("是的", "你似乎很确定。能再多说说吗？"),
        ("不是", "为什么你这样否定呢？"),
    ]
    
    for keyword, response_template in rules:
        if keyword in user_input:
            rest = user_input.split(keyword, 1)[1].strip()
            if not rest:
                rest = "这件事"
            return response_template.format(rest=rest)
    
    # 默认回复（当没有关键词匹配时）
    import random
    default_responses = [
        "能再详细说说吗？",
        "这很有意思，继续说。",
        "你对此有什么感受？",
        "为什么你会提到这个？",
        "让我们换个角度想想这个问题。",
        "嗯，我在听，请继续。",
        "你能举个例子吗？",
    ]
    return random.choice(default_responses)


def demo_mode():
    """演示模式：展示预设的对话"""
    print("=" * 50)
    print("📖 ELIZA 演示模式")
    print("   展示规则时代的 NLP 是如何工作的")
    print("=" * 50)
    print()
    
    test_inputs = [
        "你好",
        "我觉得压力很大",
        "我是一个程序员",
        "我不想上班",
        "我想学习大模型",
        "因为大模型很有趣",
        "今天天气不错",
    ]
    
    for inp in test_inputs:
        print(f"  👤 用户: {inp}")
        print(f"  🤖 ELIZA: {eliza_respond(inp)}")
        print()
    
    print("💡 关键观察:")
    print("  1. ELIZA 只是在做关键词匹配和文本替换")
    print("  2. 它完全不'理解'你在说什么")
    print("  3. 但在简单场景下，它确实能给人一种'在对话'的错觉")
    print("  4. 这就是规则时代的局限——规则永远写不完")
    print()


def interactive_mode():
    """交互模式：和 ELIZA 实时对话"""
    print("=" * 50)
    print("🗣️ ELIZA 交互模式")
    print("   输入 '退出' 结束对话")
    print("=" * 50)
    print()
    print("ELIZA: 你好！我是 ELIZA，一个 1966 年的聊天程序。")
    print("       今天你想聊些什么？")
    print()
    
    while True:
        user_input = input("👤 你: ").strip()
        if not user_input:
            continue
        if user_input in ("退出", "exit", "quit", "q"):
            print("ELIZA: 谢谢你的对话，再见！")
            break
        print(f"🤖 ELIZA: {eliza_respond(user_input)}")
        print()


if __name__ == "__main__":
    # 先运行演示模式
    demo_mode()
    
    # 然后进入交互模式
    print("-" * 50)
    print("现在进入交互模式，你可以和 ELIZA 自由对话：")
    print("-" * 50)
    print()
    interactive_mode()
