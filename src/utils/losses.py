"""
损失函数模块
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class RegressionLoss(nn.Module):
    """回归损失（Huber Loss in log space）"""
    
    def __init__(self):
        super().__init__()
        self.huber = nn.SmoothL1Loss()
        self.eps = 1e-6
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: (B, K) 预测值
            target: (B, K) 真实值
            mask: (B,) 掩码（1表示有效，0表示无效）
        Returns:
            loss: 标量
        """
        m = mask.bool()
        if m.sum() == 0:
            return pred.sum() * 0.0
        
        # 在log空间计算Huber损失（更适合赔率）
        pred_log = torch.log(pred[m] + self.eps)
        target_log = torch.log(target[m] + self.eps)
        
        return self.huber(pred_log, target_log)


class FocalLoss(nn.Module):
    """Focal Loss with Label Smoothing"""
    
    def __init__(
        self,
        gamma: float = 1.5,
        label_smoothing: float = 0.02,
        alpha: Optional[torch.Tensor] = None
    ):
        """
        Args:
            gamma: Focal Loss的gamma参数
            label_smoothing: 标签平滑系数
            alpha: 类别权重（可选）
        """
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.alpha = alpha
    
    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            logits: (B, C) 模型输出
            target: (B,) 真实标签（可能包含-1表示无效）
        Returns:
            loss: 标量
        """
        # 过滤无效样本
        mask = target >= 0
        if mask.sum() == 0:
            return logits.sum() * 0.0
        
        logits = logits[mask]
        target = target[mask]
        C = logits.size(1)
        
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        
        if self.label_smoothing > 0:
            # 标签平滑
            smooth_target = torch.full_like(logits, self.label_smoothing / (C - 1))
            smooth_target.scatter_(1, target.view(-1, 1), 1 - self.label_smoothing)
            
            pt = (smooth_target * p).sum(1)
            base_loss = -(smooth_target * logp).sum(1)
            loss = ((1 - pt) ** self.gamma) * base_loss
        else:
            # 标准Focal Loss
            pt = p.gather(1, target.view(-1, 1)).squeeze(1)
            ce = F.nll_loss(logp, target, weight=self.alpha, reduction='none')
            loss = ((1 - pt) ** self.gamma) * ce
        
        # 应用类别权重
        if self.alpha is not None and self.label_smoothing > 0:
            aw = self.alpha[target]
            loss = loss * aw
        
        return loss.mean()


class ClassBalancedWeights:
    """Class-Balanced权重计算（Cui et al.）"""
    
    @staticmethod
    def compute(
        y: np.ndarray,
        num_classes: int,
        beta: float = 0.999
    ) -> torch.Tensor:
        """
        计算类别平衡权重
        
        Args:
            y: (N,) 标签数组（可能包含-1表示无效）
            num_classes: 类别数
            beta: 有效样本数计算的beta参数
        
        Returns:
            weights: (num_classes,) 类别权重
        """
        # 过滤无效标签
        valid_y = y[y >= 0]
        if len(valid_y) == 0:
            return torch.ones(num_classes, dtype=torch.float32)
        
        # 计算每个类别的样本数
        counts = np.bincount(valid_y, minlength=num_classes).astype(np.float64)
        
        # 计算有效样本数
        eff_num = (1 - np.power(beta, counts)) / (1 - beta)
        
        # 计算权重
        weights = 1.0 / np.maximum(eff_num, 1e-6)
        
        # 归一化到均值1
        weights = weights / weights.mean()
        
        return torch.tensor(weights, dtype=torch.float32)

