"""
多玩法分类器
基于特征向量，为每个玩法进行分类预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = self.dropout(h)
        h = self.fc2(h)
        return self.ln(x + h)  # 残差连接


class MultiSampleDropout(nn.Module):
    """多样本Dropout（提升泛化能力）"""
    
    def __init__(self, p: float = 0.5, n_samples: int = 5):
        super().__init__()
        self.p = p
        self.n_samples = n_samples
        self.dropout = nn.Dropout(p)
    
    def forward(self, x: torch.Tensor, head: nn.Module) -> torch.Tensor:
        """
        Args:
            x: 输入特征
            head: 分类头
        Returns:
            多个dropout样本的平均输出
        """
        outputs = []
        for _ in range(self.n_samples):
            outputs.append(head(self.dropout(x)))
        return torch.stack(outputs, dim=0).mean(dim=0)


class MarketHead(nn.Module):
    """单个玩法的分类头"""
    
    def __init__(self, input_dim: int, num_classes: int, msd_samples: int = 5):
        super().__init__()
        # 预处理层
        self.pre = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.LayerNorm(input_dim)
        )
        # 残差块
        self.residual = ResidualBlock(input_dim)
        # 分类层
        self.cls = nn.Linear(input_dim, num_classes)
        # 多样本Dropout
        self.msd = MultiSampleDropout(0.2, msd_samples)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        x = self.residual(x)
        return self.msd(x, self.cls)


class MultiMarketClassifier(nn.Module):
    """
    多玩法分类器
    共享backbone + 每个玩法独立的分类头
    """
    
    def __init__(
        self,
        input_dim: int,
        heads_cfg: Dict[str, int],
        width: int = 256,
    ):
        """
        Args:
            input_dim: 输入特征维度（通常是编码器的输出维度）
            heads_cfg: 各玩法的类别数，如 {"had": 3, "ttg": 8}
            width: backbone的宽度
        """
        super().__init__()
        
        # 共享backbone
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.GELU(),
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.LayerNorm(width),
        )
        
        # 为每个玩法创建分类头
        self.heads = nn.ModuleDict({
            market: MarketHead(width, num_classes)
            for market, num_classes in heads_cfg.items()
        })
    
    def forward(self, Z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            Z: (B, D) 输入特征向量
        Returns:
            outputs: dict，每个玩法的logits，如 {"had": (B, 3), "ttg": (B, 8)}
        """
        # Backbone特征提取
        h = self.backbone(Z)  # (B, width)
        
        # 各玩法分类
        outputs = {}
        for market, head in self.heads.items():
            outputs[market] = head(h)
        
        return outputs

