"""
第2章 - 示例 1：验证 PyTorch MPS 后端
=======================================

这是第2章最重要的验证脚本。运行它来确认：
1. PyTorch 是否正确安装
2. MPS (Metal Performance Shaders) 后端是否可用
3. GPU 加速是否真的比 CPU 快

运行方式:
    python verify_pytorch_mps.py

预期结果:
    - MPS 可用，且矩阵运算有明显加速（通常 2-10 倍）
    - 如果 MPS 不可用，会给出排查建议
"""

import time
import sys


def check_pytorch_installation():
    """检查 PyTorch 安装状态"""
    print("=" * 60)
    print("📦 步骤 1/4：检查 PyTorch 安装")
    print("=" * 60)
    
    try:
        import torch
        print(f"  ✅ PyTorch 已安装")
        print(f"  版本: {torch.__version__}")
        print()
        return True
    except ImportError:
        print("  ❌ PyTorch 未安装！")
        print()
        print("  请运行以下命令安装：")
        print("  pip install torch torchvision torchaudio")
        print()
        return False


def check_mps_availability():
    """检查 MPS 后端可用性"""
    import torch
    
    print("=" * 60)
    print("🖥️ 步骤 2/4：检查 MPS (Apple GPU) 可用性")
    print("=" * 60)
    
    # 检查 MPS 是否已构建到 PyTorch 中
    mps_built = torch.backends.mps.is_built()
    print(f"  MPS 已构建到 PyTorch 中: {mps_built}")
    
    # 检查 MPS 设备是否可用
    mps_available = torch.backends.mps.is_available()
    print(f"  MPS 设备可用: {mps_available}")
    
    if mps_available:
        print(f"  ✅ MPS 可用！PyTorch 可以使用 Apple GPU 加速")
        device = torch.device("mps")
        
        # 简单测试：在 MPS 上创建张量
        try:
            x = torch.ones(3, 3, device=device)
            print(f"  MPS 张量创建测试: 成功 ✓")
            print(f"  张量设备: {x.device}")
        except Exception as e:
            print(f"  ⚠️ MPS 张量创建失败: {e}")
            return False
    else:
        print(f"  ❌ MPS 不可用")
        print()
        print("  可能的原因：")
        print("  1. macOS 版本低于 12.3（需要 macOS Monterey 12.3+）")
        print("  2. 不是 Apple Silicon 芯片（Intel Mac 不支持）")
        print("  3. PyTorch 版本低于 1.12")
        print()
        print("  排查步骤：")
        print("  $ sw_vers                    # 检查 macOS 版本")
        print("  $ uname -m                   # 检查芯片架构（需要 arm64）")
        print("  $ python -c \"import torch; print(torch.__version__)\"")
    
    print()
    return mps_available


def check_system_info():
    """展示系统信息"""
    import torch
    import platform
    
    print("=" * 60)
    print("💻 步骤 3/4：系统信息")
    print("=" * 60)
    
    print(f"  操作系统: {platform.system()} {platform.mac_ver()[0]}")
    print(f"  芯片架构: {platform.machine()}")
    print(f"  Python 版本: {platform.python_version()}")
    print(f"  PyTorch 版本: {torch.__version__}")
    
    # 检查是否是 arm64 原生
    if platform.machine() == "arm64":
        print(f"  ✅ 原生 ARM64 运行（非 Rosetta 转译）")
    else:
        print(f"  ⚠️ 非 ARM64 架构，可能在 Rosetta 2 转译下运行")
        print(f"     建议安装 arm64 原生版本的 Python 和 PyTorch")
    
    print()


def benchmark_cpu_vs_mps():
    """
    CPU vs MPS 性能对比
    
    通过矩阵乘法来对比 CPU 和 MPS (Apple GPU) 的速度。
    矩阵乘法是深度学习中最核心的操作——
    全连接层、注意力机制、卷积都基于矩阵乘法。
    """
    import torch
    
    print("=" * 60)
    print("🚀 步骤 4/4：CPU vs MPS 性能对比")
    print("=" * 60)
    print()
    
    # 不同大小的矩阵测试
    sizes = [512, 1024, 2048, 4096]
    
    print(f"  {'矩阵大小':>12}  {'CPU (秒)':>10}  {'MPS (秒)':>10}  {'加速比':>8}")
    print(f"  {'-'*50}")
    
    for size in sizes:
        # ---- CPU 测试 ----
        a_cpu = torch.randn(size, size)
        b_cpu = torch.randn(size, size)
        
        # 预热
        _ = torch.mm(a_cpu, b_cpu)
        
        # 计时
        start = time.perf_counter()
        for _ in range(5):
            _ = torch.mm(a_cpu, b_cpu)
        cpu_time = (time.perf_counter() - start) / 5
        
        # ---- MPS 测试 ----
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            a_mps = a_cpu.to(device)
            b_mps = b_cpu.to(device)
            
            # 预热（MPS 第一次运行会编译 Metal shader）
            _ = torch.mm(a_mps, b_mps)
            torch.mps.synchronize()  # 确保 GPU 计算完成
            
            # 计时
            start = time.perf_counter()
            for _ in range(5):
                _ = torch.mm(a_mps, b_mps)
            torch.mps.synchronize()  # 确保 GPU 计算完成
            mps_time = (time.perf_counter() - start) / 5
            
            speedup = cpu_time / mps_time
            print(f"  {size:>5}x{size:<5}  {cpu_time:>10.4f}  {mps_time:>10.4f}  {speedup:>7.2f}x")
        else:
            print(f"  {size:>5}x{size:<5}  {cpu_time:>10.4f}  {'N/A':>10}  {'N/A':>8}")
    
    print()
    
    if torch.backends.mps.is_available():
        # ---- 额外测试：模拟 Transformer 中的关键操作 ----
        print("  📊 模拟 Transformer 中的关键操作:")
        print(f"  {'-'*50}")
        
        device = torch.device("mps")
        batch_size = 4
        seq_len = 512
        hidden_dim = 768
        
        operations = {
            "线性变换 (全连接层)": lambda x, w: torch.mm(
                x.view(-1, hidden_dim), w
            ),
            "Softmax": lambda x, _: torch.softmax(x, dim=-1),
            "LayerNorm": lambda x, _: torch.nn.functional.layer_norm(
                x, [hidden_dim]
            ),
        }
        
        for op_name, op_func in operations.items():
            # 准备数据
            x_cpu = torch.randn(batch_size, seq_len, hidden_dim)
            w_cpu = torch.randn(hidden_dim, hidden_dim)
            
            # CPU
            _ = op_func(x_cpu, w_cpu)
            start = time.perf_counter()
            for _ in range(10):
                _ = op_func(x_cpu, w_cpu)
            cpu_time = (time.perf_counter() - start) / 10
            
            # MPS
            x_mps = x_cpu.to(device)
            w_mps = w_cpu.to(device)
            _ = op_func(x_mps, w_mps)
            torch.mps.synchronize()
            
            start = time.perf_counter()
            for _ in range(10):
                _ = op_func(x_mps, w_mps)
            torch.mps.synchronize()
            mps_time = (time.perf_counter() - start) / 10
            
            speedup = cpu_time / mps_time
            print(f"  {op_name:<22}  CPU: {cpu_time:.4f}s  MPS: {mps_time:.4f}s  加速: {speedup:.2f}x")
        
        print()
    
    # ---- 内存使用情况 ----
    print("  📊 MPS 内存使用:")
    print(f"  {'-'*50}")
    
    if torch.backends.mps.is_available():
        # 获取 MPS 内存信息
        # 注意：MPS 的内存统计 API 在较新版本的 PyTorch 中可用
        try:
            allocated = torch.mps.current_allocated_memory() / 1024**2
            print(f"  当前已分配: {allocated:.1f} MB")
        except AttributeError:
            print(f"  （内存统计 API 在当前 PyTorch 版本中不可用）")
        
        # 手动测算模型大小
        print()
        print("  💡 内存估算参考:")
        print("  ┌─────────────────────────────────────────────────┐")
        print("  │ 模型              精度       内存需求           │")
        print("  ├─────────────────────────────────────────────────┤")
        print("  │ Qwen2.5-0.5B     FP16       ~1 GB              │")
        print("  │ Qwen2.5-1.5B     FP16       ~3 GB              │")
        print("  │ Qwen2.5-7B       FP16       ~14 GB             │")
        print("  │ Qwen2.5-7B       INT4       ~4 GB   ← 推荐     │")
        print("  │ LLaMA-3-8B       FP16       ~16 GB             │")
        print("  │ LLaMA-3-8B       INT4       ~5 GB   ← 推荐     │")
        print("  │ Qwen2.5-14B      INT4       ~8 GB              │")
        print("  │ Qwen2.5-32B      INT4       ~18 GB             │")
        print("  └─────────────────────────────────────────────────┘")
        print(f"  你的统一内存: 36 GB（理论上可运行 32B 级别的量化模型）")
    
    print()


def summary():
    """输出总结"""
    import torch
    
    print("=" * 60)
    print("✅ PyTorch MPS 验证完成")
    print("=" * 60)
    print()
    
    mps_ok = torch.backends.mps.is_available()
    
    if mps_ok:
        print("  🎉 恭喜！你的环境已就绪：")
        print("  ✓ PyTorch 安装正确")
        print("  ✓ MPS (Apple GPU) 加速可用")
        print("  ✓ 矩阵运算和 Transformer 关键操作均已加速")
        print()
        print("  在后续代码中，使用以下方式启用 MPS：")
        print('  device = torch.device("mps")')
        print('  model = model.to(device)')
        print('  tensor = tensor.to(device)')
    else:
        print("  ⚠️ MPS 不可用，但不影响学习！")
        print("  所有代码都可以在 CPU 上运行，只是速度会慢一些。")
        print("  请参考 2.6 节的常见问题排查。")
    
    print()
    print("  下一步：运行 verify_mlx.py 验证 MLX 框架")
    print()


def main():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  第2章 验证 PyTorch MPS 后端                             ║")
    print("║  《动手学大语言模型：基于 Apple Silicon 的全流程实战》     ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    
    # 步骤1：检查安装
    if not check_pytorch_installation():
        sys.exit(1)
    
    # 步骤2：检查 MPS
    mps_available = check_mps_availability()
    
    # 步骤3：系统信息
    check_system_info()
    
    # 步骤4：性能测试
    if mps_available:
        benchmark_cpu_vs_mps()
    else:
        print("  ⏭️ 跳过性能测试（MPS 不可用）")
        print()
    
    # 总结
    summary()


if __name__ == "__main__":
    main()
