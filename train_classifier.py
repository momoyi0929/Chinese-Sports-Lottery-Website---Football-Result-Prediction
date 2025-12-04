"""
分类模型训练脚本
基于回归模型导出的embedding训练分类器
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict

from src.models import MultiMarketClassifier
from src.utils.losses import FocalLoss, ClassBalancedWeights
from src.utils.metrics import compute_accuracy


class EmbeddingDataset(Dataset):
    """Embedding数据集"""
    
    def __init__(self, Z, y_clss):
        self.Z = Z
        self.y_clss = y_clss
    
    def __len__(self):
        return len(self.Z)
    
    def __getitem__(self, idx):
        item = {"Z": torch.tensor(self.Z[idx], dtype=torch.float32)}
        for market, y_cls in self.y_clss.items():
            item[f"y_cls_{market}"] = torch.tensor(y_cls[idx], dtype=torch.long)
        return item


def build_heads_cfg(y_clss: Dict[str, np.ndarray]) -> Dict[str, int]:
    """根据标签构建各玩法类别数，跳过无有效标签的玩法"""
    heads_cfg: Dict[str, int] = {}
    for market, y_cls in y_clss.items():
        valid = y_cls[y_cls >= 0]
        if len(valid) == 0:
            print(f"⚠️  跳过玩法 {market}: 无有效标签")
            continue
        heads_cfg[market] = int(valid.max()) + 1
    return heads_cfg


def log_market_distribution(
    tag: str,
    indices: np.ndarray,
    y_clss: Dict[str, np.ndarray],
    heads_cfg: Dict[str, int]
):
    """打印各玩法的样本数与类别分布"""
    print(f"   {tag}样本数: {len(indices)}")
    for market in heads_cfg.keys():
        y = y_clss[market][indices]
        valid = y[y >= 0]
        if len(valid) == 0:
            print(f"      {market}: 无有效标签")
            continue
        counts = np.bincount(valid, minlength=heads_cfg[market])
        missing = [str(i) for i, c in enumerate(counts) if c == 0]
        warn = f" (⚠️ 缺少类别: {','.join(missing)})" if missing else ""
        print(f"      {market}: 有效 {len(valid)}, 分布 {counts.tolist()}{warn}")


def main():
    parser = argparse.ArgumentParser(description="训练分类模型")
    parser.add_argument("--emb", type=str, required=True, help="Embedding NPZ路径")
    parser.add_argument("--save_dir", type=str, default="runs/classifier", help="模型保存目录")
    parser.add_argument("--epochs", type=int, default=120, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=256, help="批次大小")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--val_size", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--width", type=int, default=256, help="分类器backbone宽度")
    parser.add_argument("--gamma", type=float, default=1.5, help="Focal Loss gamma")
    parser.add_argument("--label_smoothing", type=float, default=0.02, help="Focal Loss标签平滑系数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 加载embedding数据
    print("📦 加载embedding数据...")
    data = np.load(args.emb, allow_pickle=True)
    Z = data["Z"].astype(np.float32)
    N, D = Z.shape
    print(f"   Embedding形状: {N} 样本, {D} 维度")
    
    # 提取分类标签
    y_clss = {}
    for key in data.files:
        if key.startswith("y_cls_"):
            market = key.replace("y_cls_", "")
            y_clss[market] = data[key].astype(np.int64)
    
    # 确定各玩法的类别数（过滤无效玩法）
    heads_cfg = build_heads_cfg(y_clss)
    if len(heads_cfg) == 0:
        print("❌ 没有可训练的玩法（标签全部缺失）")
        return
    print(f"   玩法配置: {heads_cfg}")
    
    # 划分训练集和验证集
    rng = np.random.default_rng(args.seed)
    indices = np.arange(N)
    rng.shuffle(indices)
    n_val = int(args.val_size * N)
    n_val = min(max(n_val, 1), N - 1)  # 确保训练/验证都非空
    val_idx, train_idx = indices[:n_val], indices[n_val:]
    log_market_distribution("训练集", train_idx, y_clss, heads_cfg)
    log_market_distribution("验证集", val_idx, y_clss, heads_cfg)
    
    train_dataset = EmbeddingDataset(
        Z[train_idx],
        {mk: y[train_idx] for mk, y in y_clss.items() if mk in heads_cfg}
    )
    val_dataset = EmbeddingDataset(
        Z[val_idx],
        {mk: y[val_idx] for mk, y in y_clss.items() if mk in heads_cfg}
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1024, shuffle=False, drop_last=False
    )
    
    # 创建模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用设备: {device}")
    
    model = MultiMarketClassifier(
        input_dim=D,
        heads_cfg=heads_cfg,
        width=args.width
    ).to(device)
    
    # 计算类别权重
    cls_weights = {}
    for market in heads_cfg.keys():
        y_cls = y_clss[market]
        cls_weights[market] = ClassBalancedWeights.compute(
            y_cls, heads_cfg[market]
        ).to(device)
    
    # 玩法权重（防止大类主导）
    market_weights = {}
    for market, ncls in heads_cfg.items():
        neff = (y_clss[market] >= 0).sum()
        market_weights[market] = 1.0 / (np.log(ncls + 1.5) * np.sqrt(max(neff, 1)))
    
    # 归一化玩法权重
    avg_weight = np.mean(list(market_weights.values()))
    market_weights = {mk: w / avg_weight for mk, w in market_weights.items()}
    
    # 损失函数和优化器
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    # EMA权重
    ema = {n: p.clone().detach() for n, p in model.named_parameters()}
    
    def update_ema(mu=0.999):
        for n, p in model.named_parameters():
            if p.requires_grad:
                ema[n].mul_(mu).add_(p.data, alpha=1 - mu)
    
    # 训练循环
    print("🚀 开始训练...")
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_steps = 0
        train_market_loss: Dict[str, float] = {mk: 0.0 for mk in heads_cfg}
        train_market_steps: Dict[str, int] = {mk: 0 for mk in heads_cfg}
        
        for batch in train_loader:
            Z = batch["Z"].to(device)
            outputs = model(Z)
            
            loss = 0.0
            for market in heads_cfg.keys():
                logits = outputs[market]
                target = batch[f"y_cls_{market}"].to(device)
                alpha = cls_weights[market]
                
                criterion = FocalLoss(
                    gamma=args.gamma,
                    label_smoothing=args.label_smoothing,
                    alpha=alpha
                )
                l = criterion(logits, target)
                loss += market_weights[market] * l

                if (target >= 0).any():
                    train_market_loss[market] += l.item()
                    train_market_steps[market] += 1
            
            loss = loss / len(heads_cfg)
            
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema()
            
            train_loss += loss.item()
            train_steps += 1
        
        train_loss /= max(1, train_steps)
        scheduler.step()
        train_market_msg = ", ".join([
            f"{mk}:{(train_market_loss[mk] / max(1, train_market_steps[mk])):.4f}"
            for mk in heads_cfg.keys()
        ])
        
        # 验证阶段（使用EMA权重）
        backup = {n: p.clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(ema[n])
        
        model.eval()
        val_loss = 0.0
        val_steps = 0
        val_market_loss: Dict[str, float] = {mk: 0.0 for mk in heads_cfg}
        val_market_steps: Dict[str, int] = {mk: 0 for mk in heads_cfg}
        val_market_acc: Dict[str, float] = {mk: 0.0 for mk in heads_cfg}
        
        with torch.no_grad():
            for batch in val_loader:
                Z = batch["Z"].to(device)
                outputs = model(Z)
                
                loss = 0.0
                for market in heads_cfg.keys():
                    logits = outputs[market]
                    target = batch[f"y_cls_{market}"].to(device)
                    alpha = cls_weights[market]
                    
                    criterion = FocalLoss(
                        gamma=args.gamma,
                        label_smoothing=args.label_smoothing,
                        alpha=alpha
                    )
                    l = criterion(logits, target)
                    loss += market_weights[market] * l

                    if (target >= 0).any():
                        val_market_loss[market] += l.item()
                        val_market_steps[market] += 1
                        val_market_acc[market] += compute_accuracy(logits, target)
                
                loss = loss / len(heads_cfg)
                val_loss += loss.item()
                val_steps += 1
        
        val_loss /= max(1, val_steps)
        val_market_msg = ", ".join([
            f"{mk}:{(val_market_loss[mk] / max(1, val_market_steps[mk])):.4f}"
            for mk in heads_cfg.keys()
        ])
        val_acc_msg = ", ".join([
            f"{mk}:{(val_market_acc[mk] / max(1, val_market_steps[mk])):.3f}"
            for mk in heads_cfg.keys()
        ])
        
        # 恢复参数
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data.copy_(backup[n])
        
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"   训练分市场loss: {train_market_msg}")
        print(f"   验证分市场loss: {val_market_msg}")
        print(f"   验证分市场acc:  {val_acc_msg}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model": model.state_dict(),
                "heads_cfg": heads_cfg,
            }, os.path.join(args.save_dir, "best.pt"))
            print(f"   ✅ 保存最佳模型 (Val Loss: {val_loss:.4f})")
    
    print(f"\n✅ 训练完成！模型保存在: {os.path.join(args.save_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
