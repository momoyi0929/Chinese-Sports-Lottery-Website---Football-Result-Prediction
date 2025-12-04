"""
数据集类
PyTorch Dataset实现
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, Optional


class FootballDataset(Dataset):
    """
    足球预测数据集
    支持回归和分类任务
    """
    
    def __init__(
        self,
        X: np.ndarray,
        mids: np.ndarray,
        y_regs: Optional[Dict[str, np.ndarray]] = None,
        y_clss: Optional[Dict[str, np.ndarray]] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
        indices: Optional[np.ndarray] = None,
    ):
        """
        Args:
            X: (N, L, F) 输入序列
            mids: (N,) 比赛ID
            y_regs: dict，回归标签，如 {"had": (N, 3), "ttg": (N, 8)}
            y_clss: dict，分类标签，如 {"had": (N,), "ttg": (N,)}
            masks: dict，掩码，如 {"had": (N,), "ttg": (N,)}
            indices: 可选，用于选择子集
        """
        self.X = X
        self.mids = mids
        
        if indices is not None:
            self.X = self.X[indices]
            self.mids = self.mids[indices]
            if y_regs is not None:
                y_regs = {k: v[indices] for k, v in y_regs.items()}
            if y_clss is not None:
                y_clss = {k: v[indices] for k, v in y_clss.items()}
            if masks is not None:
                masks = {k: v[indices] for k, v in masks.items()}
        
        self.y_regs = y_regs or {}
        self.y_clss = y_clss or {}
        self.masks = masks or {}
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回一个样本
        
        Returns:
            dict包含:
                - "X": (L, F) 输入序列
                - "mid": 比赛ID
                - "y_reg_{market}": 回归标签（如果存在）
                - "y_cls_{market}": 分类标签（如果存在）
                - "mask_{market}": 掩码（如果存在）
        """
        item = {
            "X": torch.tensor(self.X[idx], dtype=torch.float32),
            "mid": int(self.mids[idx])
        }
        
        # 添加回归标签
        for market, y_reg in self.y_regs.items():
            item[f"y_reg_{market}"] = torch.tensor(y_reg[idx], dtype=torch.float32)
        
        # 添加分类标签
        for market, y_cls in self.y_clss.items():
            item[f"y_cls_{market}"] = torch.tensor(y_cls[idx], dtype=torch.long)
        
        # 添加掩码
        for market, mask in self.masks.items():
            item[f"mask_{market}"] = torch.tensor(mask[idx], dtype=torch.float32)
        
        return item

