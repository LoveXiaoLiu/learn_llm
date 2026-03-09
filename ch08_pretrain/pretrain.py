"""
第8章 预训练实战 —— 完整预训练脚本
运行方式: python pretrain.py

本脚本覆盖:
- 完整的预训练循环
- 数据加载（支持第7章的 .bin 文件或自动生成随机数据）
- Warmup + Cosine Decay 学习率调度
- 梯度累积
- 梯度裁剪
- Checkpoint 保存与恢复
- Apple Silicon MPS 加速
- 训练监控（Loss, PPL, 速度）
- 文本生成评估

可以直接运行，不需要预先准备数据（会自动生成演示数据）
"""

import os
import sys
import math
import time
import numpy as np
from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# 添加上一章的路径以导入模型
sys.path.insert(0, str(Path(__file__).parent.parent / "ch06_transformer"))
try:
    from transformer_block import ModelConfig, RMSNorm, SwiGLUFFN, Attention, TransformerBlock, precompute_rope_freqs
    from mini_gpt import TransformerDecoder, generate, top_p_sampling
    HAS_MODEL = True
except ImportError:
    HAS_MODEL = False
    print("⚠️ 无法导入第6章的模型，将使用内置的简化模型")


# ============================================================
# 训练配置
# ============================================================

@dataclass
class TrainConfig:
    """训练超参数配置"""
    # 模型配置
    vocab_size: int = 1000        # 词表大小（演示用小词表）
    hidden_dim: int = 256         # 隐藏层维度
    intermediate_dim: int = 768   # FFN 中间维度
    num_layers: int = 6           # 层数
    num_heads: int = 8            # 注意力头数
    num_kv_heads: int = 4         # KV 头数
    max_seq_len: int = 256        # 最大序列长度

    # 训练配置
    batch_size: int = 8           # 批次大小
    seq_length: int = 128         # 训练序列长度
    learning_rate: float = 5e-4   # 最大学习率
    min_lr: float = 1e-6          # 最小学习率
    weight_decay: float = 0.01    # 权重衰减
    total_steps: int = 2000       # 总训练步数
    warmup_steps: int = 200       # Warmup 步数
    grad_clip: float = 1.0        # 梯度裁剪阈值
    grad_accumulation: int = 1    # 梯度累积步数

    # 日志与保存
    log_interval: int = 50        # 每 N 步打印一次
    eval_interval: int = 500      # 每 N 步评估一次
    save_interval: int = 500      # 每 N 步保存一次
    output_dir: str = "output"    # 输出目录


# ============================================================
# 数据集
# ============================================================

class PretrainDataset(Dataset):
    """
    预训练数据集

    支持两种模式:
    1. 从 .bin 文件加载（第7章生成的数据）
    2. 随机生成数据（用于演示）
    """

    def __init__(self, data_path: str = None, seq_length: int = 128,
                 vocab_size: int = 1000, num_samples: int = 10000):
        self.seq_length = seq_length

        if data_path and os.path.exists(data_path):
            # 从文件加载
            self.data = np.fromfile(data_path, dtype=np.uint16)
            self.num_samples = len(self.data) // (seq_length)
            self.data = self.data[:self.num_samples * seq_length]
            self.data = self.data.reshape(self.num_samples, seq_length)
            self.mode = "file"
        else:
            # 随机生成
            self.data = np.random.randint(
                0, vocab_size, (num_samples, seq_length), dtype=np.uint16
            )
            self.num_samples = num_samples
            self.mode = "random"

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        tokens = torch.tensor(self.data[idx], dtype=torch.long)
        x = tokens[:-1]   # 输入: [0, seq_len-2]
        y = tokens[1:]     # 目标: [1, seq_len-1]
        return x, y


# ============================================================
# 简化模型（当无法导入第6章代码时使用）
# ============================================================

if not HAS_MODEL:
    class SimpleTransformer(nn.Module):
        """简化版 Transformer（用于独立运行本脚本）"""
        def __init__(self, config):
            super().__init__()
            self.embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
            self.pos_embedding = nn.Embedding(config.max_seq_len, config.hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_dim,
                nhead=config.num_heads,
                dim_feedforward=config.intermediate_dim,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, config.num_layers)
            self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        def forward(self, x, **kwargs):
            b, s = x.shape
            pos = torch.arange(s, device=x.device)
            x = self.embedding(x) + self.pos_embedding(pos)
            mask = nn.Transformer.generate_square_subsequent_mask(s, device=x.device)
            x = self.transformer(x, mask=mask, is_causal=True)
            logits = self.lm_head(x)
            return logits, None


# ============================================================
# 学习率调度
# ============================================================

def get_lr(step: int, config: TrainConfig) -> float:
    """Warmup + Cosine Decay 学习率调度"""
    if step < config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    else:
        progress = (step - config.warmup_steps) / (config.total_steps - config.warmup_steps)
        return config.min_lr + 0.5 * (config.learning_rate - config.min_lr) * (
            1 + math.cos(math.pi * progress)
        )


# ============================================================
# Checkpoint 管理
# ============================================================

def save_checkpoint(model, optimizer, step, loss, config):
    """保存训练检查点"""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"checkpoint_step{step}.pt"

    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': config,
    }, path)

    print(f"  💾 Checkpoint 已保存: {path}")
    return str(path)


def load_checkpoint(path, model, optimizer=None):
    """加载训练检查点"""
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint.get('step', 0), checkpoint.get('loss', float('inf'))


# ============================================================
# 设备选择
# ============================================================

def get_device():
    """选择最佳计算设备"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


# ============================================================
# 训练主函数
# ============================================================

def train(config: TrainConfig = None):
    """
    完整的预训练流程

    Args:
        config: 训练配置，为 None 时使用默认配置
    """
    if config is None:
        config = TrainConfig()

    device = get_device()
    print(f"\n{'=' * 60}")
    print(f"  预训练配置")
    print(f"{'=' * 60}")
    print(f"  设备: {device}")
    print(f"  模型: hidden_dim={config.hidden_dim}, layers={config.num_layers}, "
          f"heads={config.num_heads}")
    print(f"  训练: batch_size={config.batch_size}, seq_length={config.seq_length}, "
          f"lr={config.learning_rate}")
    print(f"  总步数: {config.total_steps}, warmup: {config.warmup_steps}")

    # ---- 1. 创建模型 ----
    model_config = ModelConfig(
        vocab_size=config.vocab_size,
        hidden_dim=config.hidden_dim,
        intermediate_dim=config.intermediate_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        num_kv_heads=config.num_kv_heads,
        max_seq_len=config.max_seq_len,
    ) if HAS_MODEL else config

    if HAS_MODEL:
        model = TransformerDecoder(model_config)
    else:
        model = SimpleTransformer(config)

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  模型参数量: {total_params:,} ({total_params / 1e6:.1f}M)")
    print(f"  模型大小: {total_params * 4 / 1024 / 1024:.1f} MB (FP32)")

    # ---- 2. 创建数据集 ----
    # 检查是否有第7章生成的数据
    data_path = str(Path(__file__).parent.parent / "ch07_data_engineering" / "output" / "train.bin")

    if os.path.exists(data_path):
        print(f"\n  ✅ 找到训练数据: {data_path}")
        dataset = PretrainDataset(data_path, config.seq_length)
    else:
        print(f"\n  ⚠️ 未找到训练数据，生成随机数据用于演示")
        dataset = PretrainDataset(
            seq_length=config.seq_length,
            vocab_size=config.vocab_size,
            num_samples=config.total_steps * config.batch_size * 2,
        )

    print(f"  数据模式: {dataset.mode}")
    print(f"  样本数: {len(dataset):,}")
    print(f"  总 Token 数: {len(dataset) * config.seq_length:,}")

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )

    # ---- 3. 创建优化器 ----
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )

    # ---- 4. 训练循环 ----
    print(f"\n{'=' * 60}")
    print(f"  开始训练！")
    print(f"{'=' * 60}")

    model.train()
    data_iter = iter(dataloader)
    total_loss = 0.0
    total_tokens = 0
    best_loss = float('inf')
    start_time = time.time()
    log_start_time = time.time()

    for step in range(1, config.total_steps + 1):
        # 获取数据
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)

        # 更新学习率
        lr = get_lr(step, config)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 前向传播
        logits, _ = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
        )

        # 梯度累积
        loss_scaled = loss / config.grad_accumulation
        loss_scaled.backward()

        if step % config.grad_accumulation == 0:
            # 梯度裁剪
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip
            )

            # 更新参数
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()
        total_tokens += x.numel()

        # ---- 日志 ----
        if step % config.log_interval == 0:
            avg_loss = total_loss / config.log_interval
            ppl = math.exp(min(avg_loss, 20))  # 防止溢出
            elapsed = time.time() - log_start_time
            tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0

            print(f"  Step {step:>5}/{config.total_steps} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"PPL: {ppl:.1f} | "
                  f"LR: {lr:.2e} | "
                  f"Tokens/s: {tokens_per_sec:.0f}")

            total_loss = 0.0
            total_tokens = 0
            log_start_time = time.time()

        # ---- 评估 ----
        if step % config.eval_interval == 0:
            model.eval()
            eval_loss = evaluate(model, dataloader, device, num_batches=10)
            eval_ppl = math.exp(min(eval_loss, 20))
            print(f"\n  📊 评估 Step {step}: Loss={eval_loss:.4f}, PPL={eval_ppl:.1f}")

            if eval_loss < best_loss:
                best_loss = eval_loss
                print(f"  🎉 新的最佳 Loss!")

            # 生成样例文本
            sample_generate(model, config, device)
            model.train()
            print()

        # ---- 保存 Checkpoint ----
        if step % config.save_interval == 0:
            save_checkpoint(model, optimizer, step, loss.item(), config)

    # ---- 训练结束 ----
    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  ✅ 训练完成！")
    print(f"  总步数: {config.total_steps}")
    print(f"  总时间: {total_time:.1f} 秒 ({total_time / 60:.1f} 分钟)")
    print(f"  最佳 Loss: {best_loss:.4f}")
    print(f"{'=' * 60}")

    # 最终保存
    save_checkpoint(model, optimizer, config.total_steps, best_loss, config)

    return model


@torch.no_grad()
def evaluate(model, dataloader, device, num_batches=10):
    """评估模型"""
    total_loss = 0.0
    count = 0

    data_iter = iter(dataloader)
    for _ in range(num_batches):
        try:
            x, y = next(data_iter)
        except StopIteration:
            break

        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
        )
        total_loss += loss.item()
        count += 1

    return total_loss / max(count, 1)


@torch.no_grad()
def sample_generate(model, config, device, prompt_length=5, max_new_tokens=20):
    """生成样例文本（用于监控训练效果）"""
    model.eval()

    # 随机 prompt
    prompt = torch.randint(0, config.vocab_size, (1, prompt_length), device=device)

    if HAS_MODEL:
        generated_ids = generate(
            model, prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_p=0.9,
        )
        all_ids = prompt[0].tolist() + generated_ids
    else:
        # 简化版生成
        x = prompt
        generated = []
        for _ in range(max_new_tokens):
            logits, _ = model(x)
            next_logits = logits[:, -1, :] / 0.8
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            generated.append(next_token.item())
            x = torch.cat([x, next_token], dim=1)
            if x.size(1) > config.max_seq_len - 1:
                break
        all_ids = prompt[0].tolist() + generated

    print(f"  📝 生成样例: {all_ids[:30]}{'...' if len(all_ids) > 30 else ''}")


# ============================================================
# 主函数
# ============================================================

def main():
    """运行预训练"""
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     第8章 预训练实战                                     ║")
    print("║     在 Mac 上训练一个语言模型                            ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # 默认配置（适合快速演示）
    config = TrainConfig(
        vocab_size=1000,
        hidden_dim=256,
        intermediate_dim=768,
        num_layers=6,
        num_heads=8,
        num_kv_heads=4,
        max_seq_len=256,
        batch_size=8,
        seq_length=128,
        learning_rate=5e-4,
        total_steps=500,      # 演示用较少步数
        warmup_steps=50,
        log_interval=25,
        eval_interval=100,
        save_interval=250,
        output_dir=str(Path(__file__).parent / "output"),
    )

    model = train(config)

    print(f"\n📚 第8章预训练完成！")
    print(f"   输出目录: {config.output_dir}")
    print(f"   下一步: 第9章了解分布式训练原理，或跳到第10章学习微调方法")


if __name__ == "__main__":
    main()
