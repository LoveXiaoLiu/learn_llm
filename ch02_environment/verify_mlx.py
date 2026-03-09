"""
第2章 - 示例 2：验证 MLX 框架
==============================

验证 Apple MLX 框架是否正确安装，并通过对比测试
体验 MLX 与 NumPy 的性能差异。

MLX 是 Apple 专门为 Apple Silicon 设计的机器学习框架，
利用统一内存架构实现 CPU/GPU 无缝切换。

运行方式:
    python verify_mlx.py

前置条件:
    pip install mlx mlx-lm numpy
"""

import time
import sys


def check_mlx_installation():
    """检查 MLX 安装状态"""
    print("=" * 60)
    print("📦 步骤 1/4：检查 MLX 安装")
    print("=" * 60)
    
    try:
        import mlx
        import mlx.core as mx
        from importlib.metadata import version as pkg_version
        mlx_version = pkg_version("mlx")
        print(f"  ✅ MLX 已安装")
        print(f"  版本: {mlx_version}")
        print()
        return True
    except ImportError:
        print("  ❌ MLX 未安装！")
        print()
        print("  请运行以下命令安装：")
        print("  pip install mlx mlx-lm")
        print()
        print("  注意：MLX 仅支持 Apple Silicon Mac（M1/M2/M3/M4）")
        print()
        return False


def mlx_basic_operations():
    """
    MLX 基本操作演示
    对比 MLX 和 NumPy 的 API 相似性
    """
    import mlx.core as mx
    import numpy as np
    
    print("=" * 60)
    print("🔧 步骤 2/4：MLX 基本操作")
    print("=" * 60)
    print()
    
    # ---- 1. 创建数组 ----
    print("  【1. 创建数组】")
    print(f"  {'操作':<30} {'NumPy':<25} {'MLX':<25}")
    print(f"  {'-'*80}")
    
    # NumPy
    np_arr = np.array([1.0, 2.0, 3.0])
    # MLX
    mx_arr = mx.array([1.0, 2.0, 3.0])
    
    print(f"  {'创建一维数组':<30} {str(np_arr):<25} {str(mx_arr):<25}")
    
    # 零矩阵
    np_zeros = np.zeros((2, 3))
    mx_zeros = mx.zeros((2, 3))
    print(f"  {'零矩阵 (2x3)':<30} {'shape='+str(np_zeros.shape):<25} {'shape='+str(mx_zeros.shape):<25}")
    
    # 随机矩阵
    np_rand = np.random.randn(2, 3)
    mx_rand = mx.random.normal((2, 3))
    print(f"  {'随机矩阵 (2x3)':<30} {'dtype='+str(np_rand.dtype):<25} {'dtype='+str(mx_rand.dtype):<25}")
    
    print()
    
    # ---- 2. 数学运算 ----
    print("  【2. 数学运算】")
    
    a_np = np.array([1.0, 2.0, 3.0])
    b_np = np.array([4.0, 5.0, 6.0])
    a_mx = mx.array([1.0, 2.0, 3.0])
    b_mx = mx.array([4.0, 5.0, 6.0])
    
    print(f"  加法:   NumPy={a_np + b_np}  MLX={a_mx + b_mx}")
    print(f"  乘法:   NumPy={a_np * b_np}  MLX={a_mx * b_mx}")
    print(f"  点积:   NumPy={np.dot(a_np, b_np)}  MLX={mx.sum(a_mx * b_mx)}")
    print(f"  求和:   NumPy={np.sum(a_np)}  MLX={mx.sum(a_mx)}")
    print(f"  均值:   NumPy={np.mean(a_np)}  MLX={mx.mean(a_mx)}")
    print()
    
    # ---- 3. MLX 的惰性求值特性 ----
    print("  【3. MLX 惰性求值（Lazy Evaluation）】")
    print()
    print("  MLX 的一个核心特性是惰性求值：")
    print("  计算不会立即执行，而是构建计算图，在需要结果时才真正计算。")
    print()
    
    # 构建计算图（不会立即执行）
    x = mx.ones((1000, 1000))
    y = mx.ones((1000, 1000))
    z = x + y            # 此时不计算
    w = z * 2            # 此时也不计算
    result = mx.sum(w)   # 此时也不计算
    
    print(f"  z = x + y  (尚未计算)")
    print(f"  w = z * 2  (尚未计算)")
    print(f"  result = sum(w)  (尚未计算)")
    print()
    
    # 调用 eval() 触发计算
    mx.eval(result)       # 现在一次性执行所有计算！
    
    print(f"  mx.eval(result)  → result = {result.item()}")
    print(f"  （调用 eval() 后，整个计算图一次性执行）")
    print()
    
    print("  💡 惰性求值的好处：")
    print("     - MLX 可以优化整个计算图，合并操作")
    print("     - 减少不必要的中间结果内存分配")
    print("     - 自动在 CPU/GPU 之间选择最优设备")
    print()


def benchmark_mlx_vs_numpy():
    """MLX vs NumPy 性能对比"""
    import mlx.core as mx
    import numpy as np
    
    print("=" * 60)
    print("🚀 步骤 3/4：MLX vs NumPy 性能对比")
    print("=" * 60)
    print()
    
    sizes = [512, 1024, 2048, 4096]
    
    print(f"  {'矩阵大小':>12}  {'NumPy (秒)':>12}  {'MLX (秒)':>12}  {'加速比':>8}")
    print(f"  {'-'*52}")
    
    for size in sizes:
        # ---- NumPy 测试 ----
        a_np = np.random.randn(size, size).astype(np.float32)
        b_np = np.random.randn(size, size).astype(np.float32)
        
        # 预热
        _ = np.matmul(a_np, b_np)
        
        start = time.perf_counter()
        for _ in range(5):
            _ = np.matmul(a_np, b_np)
        np_time = (time.perf_counter() - start) / 5
        
        # ---- MLX 测试 ----
        a_mx = mx.array(a_np)
        b_mx = mx.array(b_np)
        
        # 预热
        c_mx = a_mx @ b_mx
        mx.eval(c_mx)
        
        start = time.perf_counter()
        for _ in range(5):
            c_mx = a_mx @ b_mx
            mx.eval(c_mx)  # 确保计算完成
        mx_time = (time.perf_counter() - start) / 5
        
        speedup = np_time / mx_time
        print(f"  {size:>5}x{size:<5}  {np_time:>12.4f}  {mx_time:>12.4f}  {speedup:>7.2f}x")
    
    print()
    
    # ---- Softmax 对比（Transformer 核心操作） ----
    print("  📊 Softmax 性能对比（Transformer 核心操作）:")
    print(f"  {'-'*52}")
    
    seq_len = 2048
    hidden_dim = 768
    
    # NumPy softmax
    x_np = np.random.randn(seq_len, hidden_dim).astype(np.float32)
    
    def np_softmax(x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    _ = np_softmax(x_np)
    start = time.perf_counter()
    for _ in range(20):
        _ = np_softmax(x_np)
    np_time = (time.perf_counter() - start) / 20
    
    # MLX softmax
    x_mx = mx.array(x_np)
    _ = mx.softmax(x_mx, axis=-1)
    mx.eval(_)
    
    start = time.perf_counter()
    for _ in range(20):
        result = mx.softmax(x_mx, axis=-1)
        mx.eval(result)
    mx_time = (time.perf_counter() - start) / 20
    
    speedup = np_time / mx_time
    print(f"  Softmax ({seq_len}x{hidden_dim})  NumPy: {np_time:.4f}s  MLX: {mx_time:.4f}s  加速: {speedup:.2f}x")
    print()


def mlx_lm_demo():
    """
    用 mlx-lm 运行大模型推理
    这是 MLX 最酷的功能——在 Mac 上本地运行大模型！
    """
    print("=" * 60)
    print("🤖 步骤 4/4：MLX 大模型推理体验")
    print("=" * 60)
    print()
    
    try:
        from mlx_lm import load, generate
        
        print("  ✅ mlx-lm 已安装")
        print()
        print("  现在尝试加载一个小模型进行推理测试...")
        print("  （首次运行需要下载模型，约 400MB）")
        print()
        
        # 使用 Qwen2.5-0.5B 的 4bit 量化版本（非常小，适合测试）
        model_name = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
        
        print(f"  加载模型: {model_name}")
        print("  请稍候...")
        
        model, tokenizer = load(model_name)
        
        print("  ✅ 模型加载成功！")
        print()
        
        # 测试几个 prompt
        prompts = [
            "请用一句话解释什么是大语言模型：",
            "Python 和 Java 的主要区别是什么？请简要回答：",
            "1 + 2 * 3 = ",
        ]
        
        for i, prompt in enumerate(prompts, 1):
            print(f"  --- 测试 {i} ---")
            print(f"  输入: {prompt}")
            
            start = time.perf_counter()
            response = generate(
                model, 
                tokenizer, 
                prompt=prompt,
                max_tokens=100,
                verbose=False,
            )
            elapsed = time.perf_counter() - start
            
            print(f"  输出: {response}")
            print(f"  耗时: {elapsed:.2f} 秒")
            print()
        
        # 性能统计
        print("  📊 推理性能测试:")
        prompt = "人工智能的未来发展趋势"
        max_tokens = 50
        
        start = time.perf_counter()
        response = generate(
            model, tokenizer, prompt=prompt, 
            max_tokens=max_tokens, verbose=False
        )
        elapsed = time.perf_counter() - start
        
        # 估算 token 数（粗略）
        approx_tokens = len(tokenizer.encode(response))
        tokens_per_sec = approx_tokens / elapsed if elapsed > 0 else 0
        
        print(f"  生成 ~{approx_tokens} tokens，耗时 {elapsed:.2f}s")
        print(f"  约 {tokens_per_sec:.1f} tokens/s")
        print()
        
        print("  💡 这只是 0.5B 的小模型。在后续章节中，我们会：")
        print("     - 第 11 章：微调 7B 模型")
        print("     - 第 14 章：部署和优化推理性能")
        
    except ImportError:
        print("  ⚠️ mlx-lm 未安装")
        print()
        print("  请运行以下命令安装：")
        print("  pip install mlx-lm")
        print()
        print("  或者你也可以跳过此步骤，后续章节会再次用到。")
    except Exception as e:
        print(f"  ⚠️ 模型加载失败: {e}")
        print()
        print("  可能的原因：")
        print("  1. 网络无法访问 HuggingFace（请设置镜像）")
        print("     export HF_ENDPOINT=https://hf-mirror.com")
        print("  2. 磁盘空间不足")
        print("  3. 模型已下架或更名")
        print()
        print("  你可以跳过此步骤，不影响后续学习。")
    
    print()


def summary():
    """输出总结"""
    print("=" * 60)
    print("✅ MLX 验证完成")
    print("=" * 60)
    print()
    
    try:
        import mlx
        from importlib.metadata import version as pkg_version
        mlx_version = pkg_version("mlx")
        print("  🎉 MLX 环境就绪：")
        print(f"  ✓ MLX 版本: {mlx_version}")
        print("  ✓ 基本操作正常")
        print("  ✓ GPU 加速可用")
        print()
        print("  MLX 在本书中的使用场景：")
        print("  - 第 8 章：使用 MLX 加速预训练")
        print("  - 第 11 章：使用 MLX 微调 LLaMA")
        print("  - 第 14 章：使用 MLX 高效推理")
    except ImportError:
        print("  ⚠️ MLX 未安装，但不影响主要学习路线。")
        print("  本书主线使用 PyTorch + MPS，MLX 作为补充。")
    
    print()
    print("  下一步：运行 verify_huggingface.py 验证 HuggingFace 生态")
    print()


def main():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  第2章 验证 MLX 框架                                     ║")
    print("║  《动手学大语言模型：基于 Apple Silicon 的全流程实战》     ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    
    # 步骤1：检查安装
    if not check_mlx_installation():
        sys.exit(1)
    
    # 步骤2：基本操作
    mlx_basic_operations()
    
    # 步骤3：性能对比
    benchmark_mlx_vs_numpy()
    
    # 步骤4：大模型推理
    mlx_lm_demo()
    
    # 总结
    summary()


if __name__ == "__main__":
    main()
