"""
回归预测脚本
使用训练好的回归模型预测赔率
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
import pandas as pd

from src.models import MultiMarketRegressor
from src.data.loader import DataLoader as DataLoaderUtil, Standardizer
from src.data.dataset import FootballDataset

# 玩法与选项顺序映射（与训练时一致），中文表述
MARKET_OPTIONS = {
    "had": ["胜", "平", "负"],
    "hhad": ["胜", "平", "负"],
    "ttg": ["0", "1", "2", "3", "4", "5", "6", "7+"],
    "crs": [
        "1:0", "2:0", "2:1", "3:0", "3:1", "3:2", "4:0", "4:1", "4:2", "5:0", "5:1", "胜其它",
        "0:0", "1:1", "2:2", "3:3", "平其它",
        "0:1", "0:2", "1:2", "0:3", "1:3", "2:3", "0:4", "1:4", "2:4", "0:5", "1:5", "2:5", "负其它"
    ],
    "hafu": ["胜胜", "胜平", "胜负", "平胜", "平平", "平负", "负胜", "负平", "负负"],
}

# 玩法名称（中文）
MARKET_NAMES = {
    "had": "胜平负",
    "hhad": "让球胜平负",
    "ttg": "总进球数",
    "crs": "比分",
    "hafu": "半全场",
}


def export_odds_csv(mids: np.ndarray, predictions: dict, out_npz: str):
    """
    将NPZ格式的赔率预测导出为易读CSV
    """
    rows = []
    for i, mid in enumerate(mids):
        for market, opts in MARKET_OPTIONS.items():
            if market not in predictions:
                continue
            arr = predictions[market][i]
            for opt, val in zip(opts, arr):
                rows.append({
                    "mid": int(mid),
                    "market": MARKET_NAMES.get(market, market),
                    "option": opt,
                    "odds": float(val),
                })
    if not rows:
        print("⚠️  未找到可导出的赔率结果")
        return None
    df = pd.DataFrame(rows)
    out_csv = out_npz.rsplit(".", 1)[0] + ".csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"✅ 赔率CSV已生成: {out_csv} (行数: {len(df)})")
    return out_csv


def main():
    parser = argparse.ArgumentParser(description="回归预测")
    parser.add_argument("--npz", type=str, required=True, help="预测数据NPZ路径")
    parser.add_argument("--ckpt", type=str, required=True, help="模型权重路径")
    parser.add_argument("--out", type=str, default="outputs/predicted_odds.npz", help="输出路径")
    args = parser.parse_args()
    
    # 加载数据
    print("📦 加载数据...")
    dataset_info = DataLoaderUtil.load_npz(args.npz)
    N, L, F = dataset_info.X.shape
    print(f"   数据形状: {N} 样本")
    
    # 加载模型
    print("📥 加载模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    
    market_out = ckpt["market_out"]
    model = MultiMarketRegressor(
        input_dim=F,
        hidden_dim=256,
        num_layers=3,
        heads_cfg=market_out
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    
    # 标准化
    scaler = Standardizer()
    scaler.mean = ckpt["scaler_mean"]
    scaler.std = ckpt["scaler_std"]
    X_std = scaler.transform(dataset_info.X)
    
    # 创建数据集和数据加载器
    dataset = FootballDataset(
        X=X_std,
        mids=dataset_info.mids,
        y_regs=dataset_info.y_regs,
        masks=dataset_info.masks
    )
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    
    # 预测
    print("🔮 开始预测...")
    predictions = {market: [] for market in market_out.keys()}
    mids_list = []
    
    with torch.no_grad():
        for batch in loader:
            X = batch["X"].to(device)
            mids = batch["mid"]
            
            outputs, _ = model(X)
            
            for market in market_out.keys():
                predictions[market].append(outputs[market].cpu().numpy())
            mids_list.extend(mids.tolist())
    
    # 合并结果
    predictions = {
        market: np.vstack(preds) for market, preds in predictions.items()
    }
    
    # 保存
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        mids=np.array(mids_list),
        **{f"pred_{market}": pred for market, pred in predictions.items()}
    )
    
    print(f"✅ 预测完成！结果保存在: {args.out}")
    
    # 额外导出CSV，方便查看各玩法赔率
    export_odds_csv(np.array(mids_list), predictions, args.out)


if __name__ == "__main__":
    main()
