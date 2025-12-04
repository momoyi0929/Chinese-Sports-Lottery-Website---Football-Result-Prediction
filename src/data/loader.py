"""
数据加载工具
从NPZ文件加载数据，并提供标准化功能
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
from sklearn.model_selection import train_test_split

from .dataset import FootballDataset


@dataclass
class DatasetInfo:
    """数据集信息"""
    X: np.ndarray
    mids: np.ndarray
    y_regs: Dict[str, np.ndarray]
    y_clss: Dict[str, np.ndarray]
    masks: Dict[str, np.ndarray]


class Standardizer:
    """标准化器（按训练集统计）"""
    
    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
    
    def fit(self, X: np.ndarray):
        """
        拟合标准化参数（使用训练集）
        Args:
            X: (N, L, F) 训练数据
        """
        # 将 (N, L, F) 展平为 (N*L, F)
        X_flat = X.reshape(-1, X.shape[-1])
        self.mean = X_flat.mean(axis=0)
        self.std = X_flat.std(axis=0)
        # 防止除零
        self.std[self.std < 1e-8] = 1.0
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        标准化数据
        Args:
            X: (N, L, F) 输入数据
        Returns:
            X_std: (N, L, F) 标准化后的数据
        """
        if self.mean is None or self.std is None:
            raise ValueError("Standardizer尚未fit，请先调用fit方法")
        return (X - self.mean) / self.std


class DataLoader:
    """数据加载器"""
    
    @staticmethod
    def load_npz(npz_path: str) -> DatasetInfo:
        """
        从NPZ文件加载数据
        
        Args:
            npz_path: NPZ文件路径
        
        Returns:
            DatasetInfo对象
        """
        data = np.load(npz_path, allow_pickle=True)
        
        X = data["X"].astype(np.float32)
        mids = data["mids"]
        
        # 提取回归标签
        y_regs = {}
        for key in data.files:
            if key.startswith("y_reg_"):
                market = key.replace("y_reg_", "")
                y_regs[market] = data[key].astype(np.float32)
        
        # 提取分类标签
        y_clss = {}
        for key in data.files:
            if key.startswith("y_cls_"):
                market = key.replace("y_cls_", "")
                y_clss[market] = data[key].astype(np.int32)
        
        # 提取掩码
        masks = {}
        for key in data.files:
            if key.startswith("mask_"):
                market = key.replace("mask_", "")
                masks[market] = data[key].astype(np.int8)
        
        return DatasetInfo(
            X=X,
            mids=mids,
            y_regs=y_regs,
            y_clss=y_clss,
            masks=masks
        )
    
    @staticmethod
    def train_val_split(
        dataset_info: DatasetInfo,
        val_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        划分训练集和验证集
        
        Args:
            dataset_info: 数据集信息
            val_size: 验证集比例
            random_state: 随机种子
        
        Returns:
            (train_indices, val_indices)
        """
        N = len(dataset_info.X)
        indices = np.arange(N)
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=random_state,
            shuffle=True
        )
        return train_idx, val_idx
    
    @staticmethod
    def create_datasets(
        dataset_info: DatasetInfo,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        scaler: Optional[Standardizer] = None
    ) -> Tuple[FootballDataset, FootballDataset, Optional[Standardizer]]:
        """
        创建训练集和验证集Dataset对象
        
        Args:
            dataset_info: 数据集信息
            train_idx: 训练集索引
            val_idx: 验证集索引
            scaler: 可选的标准化器（如果为None，会从训练集fit一个新的）
        
        Returns:
            (train_dataset, val_dataset, scaler)
        """
        # 标准化
        if scaler is None:
            scaler = Standardizer()
            scaler.fit(dataset_info.X[train_idx])
        
        X_std = scaler.transform(dataset_info.X)
        
        # 创建数据集
        train_dataset = FootballDataset(
            X=X_std,
            mids=dataset_info.mids,
            y_regs=dataset_info.y_regs,
            y_clss=dataset_info.y_clss,
            masks=dataset_info.masks,
            indices=train_idx
        )
        
        val_dataset = FootballDataset(
            X=X_std,
            mids=dataset_info.mids,
            y_regs=dataset_info.y_regs,
            y_clss=dataset_info.y_clss,
            masks=dataset_info.masks,
            indices=val_idx
        )
        
        return train_dataset, val_dataset, scaler

