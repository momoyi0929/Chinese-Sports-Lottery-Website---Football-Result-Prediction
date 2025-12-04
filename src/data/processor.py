"""
数据预处理模块
将CSV文件转换为模型可用的NPZ格式
"""

import os
import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class MarketConfig:
    """玩法配置"""
    options: List[str]  # 选项列表，如 ["H", "D", "A"]
    extra_cols: List[str]  # 额外列，如 ["goal_line"]


class DataProcessor:
    """
    数据处理器
    将多个玩法的CSV文件转换为统一的NPZ格式
    """
    
    # 玩法配置
    MARKET_CONFIGS = {
        "had": MarketConfig(
            options=["H", "D", "A"],
            extra_cols=[]
        ),
        "hhad": MarketConfig(
            options=["H", "D", "A"],
            extra_cols=["goal_line"]
        ),
        "ttg": MarketConfig(
            options=["0", "1", "2", "3", "4", "5", "6", "7+"],
            extra_cols=[]
        ),
        "crs": MarketConfig(
            options=[
                "1:0", "2:0", "2:1", "3:0", "3:1", "3:2", "4:0", "4:1", "4:2", "5:0", "5:1", "胜其它",
                "0:0", "1:1", "2:2", "3:3", "平其它",
                "0:1", "0:2", "1:2", "0:3", "1:3", "2:3", "0:4", "1:4", "2:4", "0:5", "1:5", "2:5", "负其它"
            ],
            extra_cols=[]
        ),
        "hafu": MarketConfig(
            options=["胜胜", "胜平", "胜负", "平胜", "平平", "平负", "负胜", "负平", "负负"],
            extra_cols=[]
        ),
    }
    
    def __init__(self, seq_len: int = 12):
        """
        Args:
            seq_len: 序列长度（每个样本包含多少帧）
        """
        self.seq_len = seq_len
    
    @staticmethod
    def _to_datetime(s: pd.Series) -> pd.Series:
        """转换为datetime类型"""
        return pd.to_datetime(s, errors="coerce")
    
    @staticmethod
    def _normalize_result_label(x: str) -> str:
        """标准化赛果标签"""
        x = str(x).strip()
        mapping = {
            "H": "胜", "D": "平", "A": "负",
            "home": "胜", "draw": "平", "away": "负",
            "Win": "胜", "Draw": "平", "Lose": "负"
        }
        if x in mapping:
            return mapping[x]
        # 移除前缀数字
        return re.sub(r"^\s*\(?[+-]?\d+(\.\d+)?\)?\s*", "", x)
    
    @staticmethod
    def _compute_overround(odds_arr: np.ndarray) -> float:
        """计算过盘率（overround）"""
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(odds_arr > 0, 1.0 / odds_arr, 0.0)
        return float(np.nansum(inv) - 1.0)
    
    def _pad_trunc_seq(self, arr: np.ndarray) -> np.ndarray:
        """
        填充或截断序列到固定长度
        - 如果长度 >= seq_len: 取最后seq_len帧
        - 如果长度 < seq_len: 用第一帧填充
        - 如果为空: 返回全0数组
        """
        if arr.shape[0] >= self.seq_len:
            return arr[-self.seq_len:]
        if arr.shape[0] == 0:
            return np.zeros((self.seq_len, arr.shape[1]), dtype=float)
        # 用第一帧填充
        pad = np.repeat(arr[:1], self.seq_len - arr.shape[0], axis=0)
        return np.vstack([pad, arr])
    
    def _load_market_data(
        self,
        csv_path: str,
        market: str,
        cfg: MarketConfig
    ) -> Dict[int, Dict]:
        """
        加载单个玩法的数据
        
        Returns:
            dict: {mid: {"seq": array, "y_close": array, "last_time": datetime}}
        """
        if not os.path.exists(csv_path):
            print(f"[警告] 文件不存在: {csv_path}")
            return {}
        
        df = pd.read_csv(csv_path)
        
        # 转换时间列
        for col in ["published_at", "kickoff", "fetched_at"]:
            if col in df.columns:
                df[col] = self._to_datetime(df[col])
        
        # 列名规范化（尝试大小写匹配）
        rename = {}
        for opt in cfg.options:
            if opt not in df.columns:
                for variant in [opt.upper(), opt.lower(), opt.capitalize()]:
                    if variant in df.columns:
                        rename[variant] = opt
                        break
        if rename:
            df = df.rename(columns=rename)
        
        # 保留需要的列
        keep_cols = ["mid", "published_at"] + \
                   [c for c in cfg.options if c in df.columns] + \
                   [e for e in cfg.extra_cols if e in df.columns]
        df = df.dropna(subset=["mid", "published_at"])
        df = df[keep_cols].sort_values(["mid", "published_at"])
        
        opt_cols = [c for c in cfg.options if c in df.columns]
        if len(opt_cols) == 0:
            print(f"[警告] {market} 没有可用的选项列")
            return {}
        
        # 按比赛ID分组，构造序列
        market_dict = {}
        for mid, group in df.groupby("mid"):
            group = group.sort_values("published_at")
            
            # 最后一条作为收盘价（y_close）
            last_row = group.iloc[-1]
            y_close = np.array([
                float(last_row.get(c, np.nan)) if np.isfinite(float(last_row.get(c, np.nan))) else 0.0
                for c in opt_cols
            ], dtype=float)
            
            # 前面的行作为序列
            seq_rows = group.iloc[:-1] if len(group) > 1 else group.iloc[:0]
            if len(seq_rows) == 0:
                seq_rows = group.iloc[[-1]]  # 至少保留一条
            
            frames = []
            for _, row in seq_rows.iterrows():
                # 赔率
                odds = np.array([
                    float(row.get(c, np.nan)) if np.isfinite(float(row.get(c, np.nan))) else 0.0
                    for c in opt_cols
                ], dtype=float)
                
                # 过盘率
                overround = self._compute_overround(odds)
                
                # 额外列
                extras = np.array([
                    float(row.get(e, np.nan)) if np.isfinite(float(row.get(e, np.nan))) else 0.0
                    for e in cfg.extra_cols
                ], dtype=float)
                
                # 拼接特征向量
                vec = np.concatenate([odds, [overround], extras])
                frames.append(vec)
            
            market_dict[mid] = {
                "seq": np.array(frames, dtype=float),
                "y_close": y_close,
                "last_time": last_row["published_at"]
            }
        
        return market_dict
    
    def _load_labels(self, result_path: str) -> Dict[str, Dict[int, str]]:
        """加载赛果标签"""
        if not os.path.exists(result_path):
            return {}
        
        df = pd.read_csv(result_path)
        labels = {}
        
        # 为每个玩法创建标签映射
        for market, cfg in self.MARKET_CONFIGS.items():
            # 匹配游戏类型
            game_names = {
                "had": ["胜平负", "1x2", "had", "HAD"],
                "hhad": ["让球胜平负", "hhad", "HHAD"],
                "ttg": ["总进球", "ttg", "TTG"],
                "crs": ["比分", "crs", "CRS"],
                "hafu": ["半全场胜平负", "hafu", "HAFU"],
            }
            
            games = game_names.get(market, [])
            market_df = df[df["game"].astype(str).isin(games)]
            
            if len(market_df) == 0:
                continue
            
            # 创建mid -> label映射
            label_map = {}
            for _, row in market_df.iterrows():
                mid = row["mid"]
                label = str(row["result_label"]).strip()
                
                # 标准化标签
                if market in ["had", "hhad"]:
                    label = self._normalize_result_label(label)
                else:
                    label = label.strip()
                
                label_map[mid] = label
            
            labels[market] = label_map
        
        return labels
    
    def process_train_data(
        self,
        data_dir: str,
        output_path: str = None
    ) -> str:
        """
        处理训练数据（包含标签）
        
        Args:
            data_dir: 数据目录，应包含 had.csv, hhad.csv, ttg.csv, crs.csv, hafu.csv, result.csv
            output_path: 输出NPZ文件路径
        
        Returns:
            输出文件路径
        """
        if output_path is None:
            output_path = os.path.join(data_dir, f"train_dataset_{self.seq_len}.npz")
        
        # 加载各玩法数据
        market_data = {}
        all_mids = set()
        
        for market, cfg in self.MARKET_CONFIGS.items():
            csv_path = os.path.join(data_dir, f"{market}.csv")
            data = self._load_market_data(csv_path, market, cfg)
            market_data[market] = data
            all_mids.update(data.keys())
        
        all_mids = sorted(list(all_mids))
        
        # 加载标签
        result_path = os.path.join(data_dir, "result.csv")
        labels = self._load_labels(result_path)
        
        # 计算特征维度
        feat_dims = {}
        start_idx = {}
        pos = 0
        for market, cfg in self.MARKET_CONFIGS.items():
            if market not in market_data:
                continue
            dim = len(cfg.options) + 1 + len(cfg.extra_cols)  # 赔率 + 过盘率 + 额外列
            feat_dims[market] = dim
            start_idx[market] = pos
            pos += dim
        
        total_feat_dim = sum(feat_dims.values())
        
        # 初始化数组
        N = len(all_mids)
        X = np.zeros((N, self.seq_len, total_feat_dim), dtype=np.float32)
        y_reg = {market: np.full((N, len(cfg.options)), np.nan, dtype=np.float32)
                for market, cfg in self.MARKET_CONFIGS.items() if market in market_data}
        y_cls = {market: -1 * np.ones((N,), dtype=np.int32)
                for market in self.MARKET_CONFIGS.keys() if market in market_data}
        masks = {market: np.zeros((N,), dtype=np.int8)
                for market in self.MARKET_CONFIGS.keys() if market in market_data}
        
        # 填充数据
        for i, mid in enumerate(all_mids):
            for market, cfg in self.MARKET_CONFIGS.items():
                if market not in market_data or mid not in market_data[market]:
                    continue
                
                data = market_data[market][mid]
                s = start_idx[market]
                d = feat_dims[market]
                
                # 序列
                seq = self._pad_trunc_seq(data["seq"])
                X[i, :, s:s+d] = seq
                
                # 收盘价（回归标签）
                y_reg[market][i] = data["y_close"]
                
                # 分类标签
                if market in labels and mid in labels[market]:
                    label = labels[market][mid]
                    if market in ["had", "hhad"]:
                        label_to_idx = {"胜": 0, "平": 1, "负": 2}
                    else:
                        label_to_idx = {opt: idx for idx, opt in enumerate(cfg.options)}
                    
                    if label in label_to_idx:
                        y_cls[market][i] = label_to_idx[label]
                
                masks[market][i] = 1
        
        # 保存
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.savez_compressed(
            output_path,
            X=X,
            mids=np.array(all_mids),
            **{f"y_reg_{market}": y_reg[market] for market in y_reg},
            **{f"y_cls_{market}": y_cls[market] for market in y_cls},
            **{f"mask_{market}": masks[market] for market in masks}
        )
        
        print(f"✅ 训练数据已保存: {output_path}")
        print(f"   样本数: {N}, 序列长度: {self.seq_len}, 特征维度: {total_feat_dim}")
        
        return output_path
    
    def process_predict_data(
        self,
        data_dir: str,
        output_path: str = None
    ) -> str:
        """
        处理待预测数据（无标签）
        
        Args:
            data_dir: 数据目录
            output_path: 输出NPZ文件路径
        
        Returns:
            输出文件路径
        """
        if output_path is None:
            output_path = os.path.join(data_dir, f"predict_dataset_{self.seq_len}.npz")
        
        # 加载各玩法数据（与训练数据相同的逻辑）
        market_data = {}
        all_mids = set()
        
        for market, cfg in self.MARKET_CONFIGS.items():
            csv_path = os.path.join(data_dir, f"{market}.csv")
            data = self._load_market_data(csv_path, market, cfg)
            market_data[market] = data
            all_mids.update(data.keys())
        
        all_mids = sorted(list(all_mids))
        
        # 计算特征维度
        feat_dims = {}
        start_idx = {}
        pos = 0
        for market, cfg in self.MARKET_CONFIGS.items():
            if market not in market_data:
                continue
            dim = len(cfg.options) + 1 + len(cfg.extra_cols)
            feat_dims[market] = dim
            start_idx[market] = pos
            pos += dim
        
        total_feat_dim = sum(feat_dims.values())
        
        # 初始化数组
        N = len(all_mids)
        X = np.zeros((N, self.seq_len, total_feat_dim), dtype=np.float32)
        y_reg = {market: np.zeros((N, len(cfg.options)), dtype=np.float32)
                for market, cfg in self.MARKET_CONFIGS.items() if market in market_data}
        masks = {market: np.zeros((N,), dtype=np.int8)
                for market in self.MARKET_CONFIGS.keys() if market in market_data}
        
        # 填充数据
        for i, mid in enumerate(all_mids):
            for market, cfg in self.MARKET_CONFIGS.items():
                if market not in market_data or mid not in market_data[market]:
                    continue
                
                data = market_data[market][mid]
                s = start_idx[market]
                d = feat_dims[market]
                
                # 序列
                seq = self._pad_trunc_seq(data["seq"])
                X[i, :, s:s+d] = seq
                
                # y_reg仅用于占位（确定维度）
                y_reg[market][i] = data["y_close"]
                masks[market][i] = 1
        
        # 保存
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.savez_compressed(
            output_path,
            X=X,
            mids=np.array(all_mids),
            **{f"y_reg_{market}": y_reg[market] for market in y_reg},
            **{f"mask_{market}": masks[market] for market in masks}
        )
        
        print(f"✅ 预测数据已保存: {output_path}")
        print(f"   样本数: {N}, 序列长度: {self.seq_len}, 特征维度: {total_feat_dim}")
        
        return output_path

