"""
分类预测脚本
使用训练好的分类模型预测赛果
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import Dataset, DataLoader

from src.models import MultiMarketClassifier

# 玩法名称映射（英文转中文）
MARKET_NAMES = {
    "had": "胜平负",
    "hhad": "让球胜平负",
    "ttg": "总进球数",
    "crs": "比分",
    "hafu": "半全场",
}

# 玩法标签映射（全中文）
MARKET_LABELS = {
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


class EmbeddingDataset(Dataset):
    """Embedding数据集"""
    
    def __init__(self, Z, mids):
        self.Z = Z
        self.mids = mids
    
    def __len__(self):
        return len(self.Z)
    
    def __getitem__(self, idx):
        return {
            "Z": torch.tensor(self.Z[idx], dtype=torch.float32),
            "mid": int(self.mids[idx])
        }


def main():
    parser = argparse.ArgumentParser(description="分类预测")
    parser.add_argument("--emb", type=str, required=True, help="Embedding NPZ路径")
    parser.add_argument("--ckpt", type=str, required=True, help="模型权重路径")
    parser.add_argument("--out", type=str, default="outputs/predicted_labels.csv", help="输出路径")
    parser.add_argument("--topk", type=int, default=3, help="Top-K预测数量")
    args = parser.parse_args()
    
    # 加载embedding数据
    print("📦 加载embedding数据...")
    data = np.load(args.emb, allow_pickle=True)
    Z = data["Z"].astype(np.float32)
    mids = data["mids"]
    print(f"   Embedding形状: {len(Z)} 样本")
    
    # 加载模型
    print("📥 加载模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    
    heads_cfg = ckpt["heads_cfg"]
    model = MultiMarketClassifier(
        input_dim=Z.shape[1],
        heads_cfg=heads_cfg
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    
    # 创建数据集和数据加载器
    dataset = EmbeddingDataset(Z, mids)
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    
    # 预测
    print("🔮 开始预测...")
    rows = []
    
    with torch.no_grad():
        for batch in loader:
            Z_batch = batch["Z"].to(device)
            mids_batch = batch["mid"]
            
            outputs = model(Z_batch)
            
            for market, logits in outputs.items():
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                labels = MARKET_LABELS.get(market, [f"opt{j}" for j in range(probs.shape[1])])
                
                for i in range(probs.shape[0]):
                    mid = mids_batch[i]
                    p = probs[i]
                    top_idx = np.argsort(-p)[:args.topk]
                    top_labels = [labels[j] if j < len(labels) else f"opt{j}" for j in top_idx]
                    top_probs = [float(p[j]) for j in top_idx]
                    
                    rows.append({
                        "mid": mid,
                        "market": MARKET_NAMES.get(market, market),
                        "pred_label": top_labels[0],
                        "pred_prob": top_probs[0],
                        "topk_labels": "|".join(top_labels),
                        "topk_probs": "|".join([f"{x:.4f}" for x in top_probs])
                    })
    
    # 保存
    if len(rows) == 0:
        print("⚠️  警告: 没有预测结果")
        return
    
    # 创建DataFrame
    df = pd.DataFrame(rows)
    
    # 确保mid是数值类型
    df['mid'] = df['mid'].astype(int)
    
    # 使用简单的排序，避免categorical问题
    # 先按mid排序，再按market排序
    try:
        df = df.sort_values(by=["mid", "market"], kind='mergesort')
    except (ValueError, TypeError) as e:
        # 如果排序失败，使用Python内置排序
        print(f"⚠️  使用备用排序方法: {e}")
        rows_sorted = sorted(rows, key=lambda x: (int(x['mid']), str(x['market'])))
        df = pd.DataFrame(rows_sorted)
    
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    
    print(f"✅ 预测完成！结果保存在: {args.out}")
    print(f"   共 {len(df)} 条预测结果")
    print("\n前10条预测结果:")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

