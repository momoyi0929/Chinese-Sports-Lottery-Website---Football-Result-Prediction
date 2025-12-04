"""
多玩法回归器
基于共享编码器，为每个玩法预测赔率
"""

import torch
import torch.nn as nn
from typing import Dict

from .encoder import SequenceEncoder


class MultiMarketRegressor(nn.Module):
    """
    多玩法回归模型
    共享编码器 + 每个玩法独立的回归头
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        heads_cfg: Dict[str, int] = None,
        dropout: float = 0.2,
    ):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dim: GRU隐藏层维度
            num_layers: GRU层数
            heads_cfg: 各玩法的输出维度，如 {"had": 3, "ttg": 8}
            dropout: Dropout比率
        """
        super().__init__()
        
        if heads_cfg is None:
            heads_cfg = {}
        
        # 共享编码器
        self.encoder = SequenceEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        )
        
        enc_dim = self.encoder.enc_dim
        
        # 为每个玩法创建回归头
        self.heads = nn.ModuleDict()
        for market, out_dim in heads_cfg.items():
            self.heads[market] = nn.Sequential(
                nn.Linear(enc_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, out_dim)
            )
        
        # 确保输出为正数（赔率必须>0）
        self.softplus = nn.Softplus()
        self.eps = 1e-3
    
    def forward(self, X: torch.Tensor):
        """
        Args:
            X: (B, L, F) 输入序列
        Returns:
            outputs: dict，每个玩法的预测赔率，如 {"had": (B, 3), "ttg": (B, 8)}
            Z: (B, D) 编码后的特征向量
        """
        # 编码
        Z = self.encoder(X)  # (B, D)
        
        # 各玩法回归
        outputs = {}
        for market, head in self.heads.items():
            y = head(Z)  # (B, out_dim)
            y = self.softplus(y) + self.eps  # 确保为正数
            outputs[market] = y
        
        return outputs, Z

