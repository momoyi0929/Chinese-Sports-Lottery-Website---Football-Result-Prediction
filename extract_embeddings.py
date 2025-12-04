"""
提取Embedding脚本
从回归模型中提取特征向量供分类器使用
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models import MultiMarketRegressor
from src.data.loader import DataLoader as DataLoaderUtil, Standardizer
from src.data.dataset import FootballDataset


def main():
    parser = argparse.ArgumentParser(description="提取Embedding")
    parser.add_argument("--npz", type=str, required=True, help="数据NPZ路径")
    parser.add_argument("--ckpt", type=str, required=True, help="回归模型权重路径")
    parser.add_argument("--out", type=str, default="outputs/embeddings.npz", help="输出路径")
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
        y_clss=dataset_info.y_clss,
        masks=dataset_info.masks
    )
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    
    # 提取embedding
    print("🔍 提取Embedding...")
    embeddings = []
    mids_list = []
    y_clss_dict = {market: [] for market in dataset_info.y_clss.keys()}
    
    with torch.no_grad():
        for batch in loader:
            X = batch["X"].to(device)
            mids = batch["mid"]
            
            _, Z = model(X)  # 只取embedding，不要回归输出
            
            embeddings.append(Z.cpu().numpy())
            mids_list.extend(mids.tolist())
            
            # 保存分类标签（如果有）
            for market in dataset_info.y_clss.keys():
                if f"y_cls_{market}" in batch:
                    y_clss_dict[market].append(batch[f"y_cls_{market}"].numpy())
    
    # 合并结果
    Z = np.vstack(embeddings)
    mids_array = np.array(mids_list)
    
    # 保存
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_dict = {
        "Z": Z,
        "mids": mids_array,
        "source_npz": np.array(args.npz),
        "n_samples": np.array([len(Z)], dtype=np.int64)
    }
    
    # 如果有分类标签，也保存
    for market, y_cls_list in y_clss_dict.items():
        if len(y_cls_list) > 0:
            save_dict[f"y_cls_{market}"] = np.concatenate(y_cls_list)
    
    np.savez_compressed(args.out, **save_dict)
    
    print(f"✅ Embedding提取完成！")
    print(f"   Embedding形状: {Z.shape}")
    print(f"   保存路径: {args.out}")


if __name__ == "__main__":
    main()
