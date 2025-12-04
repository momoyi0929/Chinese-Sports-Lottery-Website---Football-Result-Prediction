"""
回归模型训练脚本
训练模型预测各玩法的赔率
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict

from src.models import MultiMarketRegressor
from src.data.loader import DataLoader as DataLoaderUtil, Standardizer
from src.utils.losses import RegressionLoss


def summarize_market_samples(masks: Dict[str, np.ndarray]) -> str:
    """格式化各玩法的有效样本数量"""
    parts = []
    for market, mask in masks.items():
        parts.append(f"{market}:{int(mask.sum())}")
    return ", ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="训练回归模型")
    parser.add_argument("--npz", type=str, required=True, help="训练数据NPZ路径")
    parser.add_argument("--save_dir", type=str, default="runs/regression", help="模型保存目录")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--val_size", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--hidden_dim", type=int, default=256, help="GRU隐藏维度")
    parser.add_argument("--num_layers", type=int, default=3, help="GRU层数")
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 加载数据
    print("📦 加载数据...")
    dataset_info = DataLoaderUtil.load_npz(args.npz)
    N, L, F = dataset_info.X.shape
    print(f"   数据形状: {N} 样本, {L} 序列长度, {F} 特征维度")
    print(f"   各玩法有效样本: {summarize_market_samples(dataset_info.masks)}")
    
    # 确定各玩法的输出维度
    market_out = {mk: v.shape[1] for mk, v in dataset_info.y_regs.items()}
    print(f"   玩法配置: {market_out}")
    
    # 划分训练集和验证集
    train_idx, val_idx = DataLoaderUtil.train_val_split(
        dataset_info, args.val_size, args.seed
    )
    print(f"   训练集: {len(train_idx)} 样本, 验证集: {len(val_idx)} 样本")
    
    # 创建数据集和数据加载器
    train_dataset, val_dataset, scaler = DataLoaderUtil.create_datasets(
        dataset_info, train_idx, val_idx
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size * 2, shuffle=False, drop_last=False
    )
    
    # 创建模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用设备: {device}")
    
    model = MultiMarketRegressor(
        input_dim=F,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads_cfg=market_out
    ).to(device)
    
    # 损失函数和优化器
    criterion = RegressionLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    # 训练循环
    print("🚀 开始训练...")
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_steps = 0
        train_market_loss: Dict[str, float] = {mk: 0.0 for mk in market_out}
        train_market_steps: Dict[str, int] = {mk: 0 for mk in market_out}
        
        for batch in train_loader:
            X = batch["X"].to(device)
            
            # 前向传播
            outputs, _ = model(X)
            
            # 计算损失
            loss = 0.0
            for market in market_out.keys():
                pred = outputs[market]
                target = batch[f"y_reg_{market}"].to(device)
                mask = batch[f"mask_{market}"].to(device)
                l = criterion(pred, target, mask)
                loss += l

                # 仅在该玩法有有效样本时统计
                if mask.sum().item() > 0:
                    train_market_loss[market] += l.item()
                    train_market_steps[market] += 1
            
            loss = loss / len(market_out)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_steps += 1
        
        train_loss /= max(1, train_steps)
        scheduler.step()

        train_market_msg = ", ".join([
            f"{mk}:{(train_market_loss[mk] / max(1, train_market_steps[mk])):.4f}"
            for mk in market_out.keys()
        ])
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_steps = 0
        val_market_loss: Dict[str, float] = {mk: 0.0 for mk in market_out}
        val_market_steps: Dict[str, int] = {mk: 0 for mk in market_out}
        
        with torch.no_grad():
            for batch in val_loader:
                X = batch["X"].to(device)
                outputs, _ = model(X)
                
                loss = 0.0
                for market in market_out.keys():
                    pred = outputs[market]
                    target = batch[f"y_reg_{market}"].to(device)
                    mask = batch[f"mask_{market}"].to(device)
                    l = criterion(pred, target, mask)
                    loss += l
                    if mask.sum().item() > 0:
                        val_market_loss[market] += l.item()
                        val_market_steps[market] += 1
                
                loss = loss / len(market_out)
                val_loss += loss.item()
                val_steps += 1
        
        val_loss /= max(1, val_steps)
        val_market_msg = ", ".join([
            f"{mk}:{(val_market_loss[mk] / max(1, val_market_steps[mk])):.4f}"
            for mk in market_out.keys()
        ])
        
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"   训练分市场loss: {train_market_msg}")
        print(f"   验证分市场loss: {val_market_msg}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model": model.state_dict(),
                "scaler_mean": scaler.mean,
                "scaler_std": scaler.std,
                "market_out": market_out,
            }, os.path.join(args.save_dir, "best.pt"))
            print(f"   ✅ 保存最佳模型 (Val Loss: {val_loss:.4f})")
    
    print(f"\n✅ 训练完成！模型保存在: {os.path.join(args.save_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
