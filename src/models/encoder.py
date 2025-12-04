"""
序列编码器
使用GRU + Transformer对赔率序列进行编码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """注意力池化层"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.scale = dim ** 0.5
    
    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """
        Args:
            H: (B, L, D) 序列特征
        Returns:
            z: (B, D) 池化后的特征
        """
        # 计算注意力权重
        attn_scores = (H @ self.query.transpose(-1, -2)) / self.scale  # (B, L, 1)
        attn_weights = F.softmax(attn_scores.squeeze(-1), dim=1)  # (B, L)
        
        # 加权求和
        z = (H * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B, D)
        return z


class SequenceEncoder(nn.Module):
    """
    序列编码器
    使用双向GRU + Transformer编码器处理时间序列
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.2,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
    ):
        super().__init__()
        
        # 双向GRU编码器
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # GRU输出维度（双向）
        enc_dim = hidden_dim * 2
        
        # Transformer编码器（增强序列建模能力）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=transformer_heads,
            batch_first=True,
            dropout=0.1,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers
        )
        
        # 注意力池化
        self.attention_pool = AttentionPooling(enc_dim)
        
        # 输出投影层
        self.output_proj = nn.Linear(enc_dim, enc_dim)
        
        self.enc_dim = enc_dim
    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X: (B, L, F) 输入序列，B=batch_size, L=seq_len, F=feature_dim
        Returns:
            Z: (B, D) 编码后的特征向量，D=enc_dim
        """
        # GRU编码
        H, _ = self.gru(X)  # (B, L, 2*hidden_dim)
        
        # Transformer增强
        H = self.transformer(H)  # (B, L, 2*hidden_dim)
        
        # 注意力池化
        Z = self.attention_pool(H)  # (B, 2*hidden_dim)
        
        # 输出投影
        Z = self.output_proj(Z)  # (B, 2*hidden_dim)
        
        return Z

