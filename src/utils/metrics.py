"""
评估指标模块
"""

import numpy as np
import torch


def compute_accuracy(
    logits: torch.Tensor,
    target: torch.Tensor
) -> float:
    """
    计算分类准确率
    
    Args:
        logits: (B, C) 模型输出
        target: (B,) 真实标签（可能包含-1表示无效）
    
    Returns:
        accuracy: 准确率（0-1之间）
    """
    mask = target >= 0
    if mask.sum() == 0:
        return 0.0
    
    pred = logits[mask].argmax(dim=1)
    true = target[mask]
    
    return (pred == true).float().mean().item()

