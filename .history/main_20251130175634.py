"""
足球预测系统 - 主程序
集成训练和预测功能，方便客户使用
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np


class Config:
    """配置管理类"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        default_config = {
            "data": {
                "train_npz": None,
                "predict_npz": None,
                "train_csv_dir": "data/train",
                "predict_csv_dir": "data/future",
            },
            "model": {
                "regression": {
                    "save_dir": "runs/regression",
                    "epochs": 120,
                    "batch_size": 64,
                    "lr": 3e-4,
                    "val_size": 0.2,
                    "hidden_dim": 256,
                    "num_layers": 3,
                },
                "classifier": {
                    "save_dir": "runs/classifier",
                    "epochs": 120,
                    "batch_size": 256,
                    "lr": 3e-4,
                    "val_size": 0.2,
                    "width": 256,
                    "gamma": 1.5,
                    "label_smoothing": 0.02,
                }
            },
            "output": {
                "embeddings_dir": "outputs/embeddings",
                "predictions_dir": "outputs/predictions",
            },
            "seq_len": 12,
            "seed": 42,
        }
        
        # 确保seq_len不为None
        if default_config.get("seq_len") is None:
            default_config["seq_len"] = 12
        
        if self.config_path and os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                user_config = json.load(f)
            # 合并配置
            self._merge_dict(default_config, user_config)
        
        # 确保关键配置不为None
        if default_config.get("seq_len") is None:
            default_config["seq_len"] = 12
        if default_config.get("seed") is None:
            default_config["seed"] = 42
        
        return default_config
    
    @staticmethod
    def _merge_dict(base: dict, update: dict):
        """递归合并字典"""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                Config._merge_dict(base[key], value)
            else:
                base[key] = value
    
    def get(self, *args, default=None):
        """
        获取配置值
        
        Args:
            *args: 配置键路径，如 ("model", "regression")，最后一个参数如果是字典且没有使用default参数，会被忽略
            default: 默认值（如果配置不存在或为None）
        
        Returns:
            配置值或默认值
        """
        # 分离keys和可能的default值
        keys = []
        for arg in args:
            # 如果参数是字典且default参数未设置，可能是误传的default值，忽略它
            if isinstance(arg, dict) and default is None:
                default = arg
            else:
                keys.append(arg)
        
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default
        # 如果值是None（JSON中的null），返回default
        return default if value is None else value
    
    def save_template(self, path: str):
        """保存配置模板"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
        print(f"✅ 配置模板已保存到: {path}")


class FootballPredictionSystem:
    """足球预测系统主类"""
    
    def __init__(self, config: Config):
        self.config = config
        self.project_root = Path(__file__).parent

    def _is_embedding_stale(self, emb_path: str, npz_path: str) -> bool:
        """
        判断Embedding文件是否与指定NPZ匹配
        - 若不存在 / 无source_npz字段 / mids数与NPZ不一致，则视为过期
        """
        if not os.path.exists(emb_path):
            return True
        try:
            emb = np.load(emb_path, allow_pickle=True)
            source_npz = str(emb.get("source_npz", "") or "")
            emb_mids = emb.get("mids", None)
            emb_n = len(emb_mids) if emb_mids is not None else -1
        except Exception:
            return True

        try:
            with np.load(npz_path, allow_pickle=True) as data:
                npz_mids = data.get("mids", None)
                npz_n = len(npz_mids) if npz_mids is not None else -1
        except Exception:
            npz_n = -1

        if not source_npz or os.path.abspath(source_npz) != os.path.abspath(npz_path):
            return True
        if emb_n != -1 and npz_n != -1 and emb_n != npz_n:
            return True
        return False
    
    def _run_command(self, cmd: str, description: str) -> bool:
        """运行命令并显示进度"""
        print(f"\n{'='*60}")
        print(f"📌 {description}")
        print(f"{'='*60}")
        print(f"执行命令: {cmd}")
        print()
        
        result = os.system(cmd)
        if result != 0:
            print(f"\n❌ {description} 失败 (退出码: {result})")
            return False
        
        print(f"\n✅ {description} 完成")
        return True
    
    def process_data(self, mode: str = "train") -> bool:
        """处理数据"""
        if mode == "train":
            data_dir = self.config.get("data", "train_csv_dir", default="data/train") or "data/train"
            output = self.config.get("data", "train_npz")
        else:
            data_dir = self.config.get("data", "predict_csv_dir", default="data/future") or "data/future"
            output = self.config.get("data", "predict_npz")
        
        if not data_dir or not os.path.exists(data_dir):
            print(f"❌ 数据目录不存在: {data_dir}")
            return False
        
        # 获取seq_len，确保不是None
        seq_len = self.config.get('seq_len', 12) or 12
        
        cmd = f"python process_data.py --data_dir {data_dir} --mode {mode} --seq_len {seq_len}"
        if output:
            cmd += f" --output {output}"
        
        return self._run_command(cmd, f"处理{mode}数据")
    
    def train_regression(self) -> bool:
        """训练回归模型"""
        train_npz = self.config.get("data", "train_npz")
        if not train_npz or not os.path.exists(train_npz):
            print("❌ 训练数据NPZ文件不存在，请先处理数据")
            return False
        
        model_cfg = self.config.get("model", "regression", default={})
        seed = self.config.get('seed', 42) or 42
        cmd = (
            f"python train_regression.py "
            f"--npz {train_npz} "
            f"--save_dir {model_cfg.get('save_dir', 'runs/regression')} "
            f"--epochs {model_cfg.get('epochs', 10)} "
            f"--batch_size {model_cfg.get('batch_size', 64)} "
            f"--lr {model_cfg.get('lr', 3e-4)} "
            f"--val_size {model_cfg.get('val_size', 0.2)} "
            f"--hidden_dim {model_cfg.get('hidden_dim', 256)} "
            f"--num_layers {model_cfg.get('num_layers', 3)} "
            f"--seed {seed}"
        )
        
        return self._run_command(cmd, "训练回归模型")
    
    def extract_embeddings(self, npz_path: str, output_path: str) -> bool:
        """提取Embedding"""
        model_cfg = self.config.get("model", "regression", default={})
        ckpt_path = os.path.join(
            model_cfg.get("save_dir", "runs/regression"),
            "best.pt"
        )
        
        if not os.path.exists(ckpt_path):
            print(f"❌ 模型文件不存在: {ckpt_path}")
            return False
        
        cmd = (
            f"python extract_embeddings.py "
            f"--npz {npz_path} "
            f"--ckpt {ckpt_path} "
            f"--out {output_path}"
        )
        
        return self._run_command(cmd, "提取Embedding")
    
    def train_classifier(self) -> bool:
        """训练分类模型"""
        train_npz = self.config.get("data", "train_npz")
        if not train_npz:
            print("❌ 训练数据路径未配置")
            return False
        
        embeddings_dir = self.config.get("output", "embeddings_dir", default="outputs/embeddings") or "outputs/embeddings"
        os.makedirs(embeddings_dir, exist_ok=True)
        emb_path = os.path.join(embeddings_dir, "train_embeddings.npz")
        
        # 如果embedding不存在或已过期，先提取
        if self._is_embedding_stale(emb_path, train_npz):
            print("📦 Embedding不存在或已过期，正在提取...")
            if not self.extract_embeddings(train_npz, emb_path):
                return False
        
        model_cfg = self.config.get("model", "classifier", default={})
        seed = self.config.get('seed', 42) or 42
        cmd = (
            f"python train_classifier.py "
            f"--emb {emb_path} "
            f"--save_dir {model_cfg.get('save_dir', 'runs/classifier')} "
            f"--epochs {model_cfg.get('epochs', 120)} "
            f"--batch_size {model_cfg.get('batch_size', 256)} "
            f"--lr {model_cfg.get('lr', 3e-4)} "
            f"--val_size {model_cfg.get('val_size', 0.2)} "
            f"--width {model_cfg.get('width', 256)} "
            f"--gamma {model_cfg.get('gamma', 1.5)} "
            f"--label_smoothing {model_cfg.get('label_smoothing', 0.02)} "
            f"--seed {seed}"
        )
        
        return self._run_command(cmd, "训练分类模型")
    
    def predict_regression(self) -> bool:
        """回归预测"""
        predict_npz = self.config.get("data", "predict_npz")
        if not predict_npz or not os.path.exists(predict_npz):
            print("❌ 预测数据NPZ文件不存在")
            return False
        
        predictions_dir = self.config.get("output", "predictions_dir", default="outputs/predictions") or "outputs/predictions"
        os.makedirs(predictions_dir, exist_ok=True)
        output_path = os.path.join(predictions_dir, "predicted_odds.npz")
        
        model_cfg = self.config.get("model", "regression", default={})
        ckpt_path = os.path.join(
            model_cfg.get("save_dir", "runs/regression"),
            "best.pt"
        )
        
        if not os.path.exists(ckpt_path):
            print(f"❌ 模型文件不存在: {ckpt_path}")
            return False
        
        cmd = (
            f"python predict_regression.py "
            f"--npz {predict_npz} "
            f"--ckpt {ckpt_path} "
            f"--out {output_path}"
        )
        
        return self._run_command(cmd, "回归预测")
    
    def predict_classifier(self) -> bool:
        """分类预测"""
        predict_npz = self.config.get("data", "predict_npz")
        if not predict_npz or not os.path.exists(predict_npz):
            print("❌ 预测数据NPZ文件不存在")
            return False
        
        embeddings_dir = self.config.get("output", "embeddings_dir", default="outputs/embeddings") or "outputs/embeddings"
        predictions_dir = self.config.get("output", "predictions_dir", default="outputs/predictions") or "outputs/predictions"
        os.makedirs(embeddings_dir, exist_ok=True)
        os.makedirs(predictions_dir, exist_ok=True)
        
        # 提取预测数据的embedding
        future_emb_path = os.path.join(embeddings_dir, "future_embeddings.npz")
        if self._is_embedding_stale(future_emb_path, predict_npz):
            print("📦 提取预测数据的Embedding...")
            if not self.extract_embeddings(predict_npz, future_emb_path):
                return False
        
        # 分类预测
        model_cfg = self.config.get("model", "classifier", default={})
        ckpt_path = os.path.join(
            model_cfg.get("save_dir", "runs/classifier"),
            "best.pt"
        )
        
        if not os.path.exists(ckpt_path):
            print(f"❌ 分类模型文件不存在: {ckpt_path}")
            return False
        
        output_path = os.path.join(predictions_dir, "predicted_labels.csv")
        cmd = (
            f"python predict_classifier.py "
            f"--emb {future_emb_path} "
            f"--ckpt {ckpt_path} "
            f"--out {output_path} "
            f"--topk 3"
        )
        
        return self._run_command(cmd, "分类预测")
    
    def train_all(self) -> bool:
        """训练所有模型"""
        print("\n" + "="*60)
        print("🚀 开始训练流程")
        print("="*60)
        
        # 1. 处理数据（如果需要）
        train_npz = self.config.get("data", "train_npz")
        if not train_npz or not os.path.exists(train_npz):
            print("\n📦 训练数据不存在，开始处理数据...")
            if not self.process_data("train"):
                return False
            # 更新配置中的路径
            train_npz = self.config.get("data", "train_npz")
            if not train_npz:
                # 使用默认路径
                seq_len = self.config.get('seq_len', 12) or 12
                train_csv_dir = self.config.get("data", "train_csv_dir", "data/train") or "data/train"
                train_npz = os.path.join(train_csv_dir, f"train_dataset_{seq_len}.npz")
                self.config.config["data"]["train_npz"] = train_npz
        
        # 2. 训练回归模型
        if not self.train_regression():
            return False
        
        # 3. 训练分类模型
        if not self.train_classifier():
            return False
        
        print("\n" + "="*60)
        print("✅ 所有模型训练完成！")
        print("="*60)
        return True
    
    def predict_all(self) -> bool:
        """执行所有预测"""
        print("\n" + "="*60)
        print("🔮 开始预测流程")
        print("="*60)
        
        # 1. 处理预测数据（如果需要）
        predict_npz = self.config.get("data", "predict_npz")
        if not predict_npz or not os.path.exists(predict_npz):
            print("\n📦 预测数据不存在，开始处理数据...")
            if not self.process_data("predict"):
                return False
            # 更新配置中的路径
            predict_npz = self.config.get("data", "predict_npz")
            if not predict_npz:
                seq_len = self.config.get('seq_len', 12) or 12
                predict_csv_dir = self.config.get("data", "predict_csv_dir", "data/future") or "data/future"
                predict_npz = os.path.join(predict_csv_dir, f"predict_dataset_{seq_len}.npz")
                self.config.config["data"]["predict_npz"] = predict_npz
        
        # 2. 回归预测
        if not self.predict_regression():
            return False
        
        # 3. 分类预测
        if not self.predict_classifier():
            return False
        
        print("\n" + "="*60)
        print("✅ 所有预测完成！")
        print("="*60)
        predictions_dir = self.config.get('output', 'predictions_dir', default='outputs/predictions') or 'outputs/predictions'
        print(f"\n预测结果保存在: {predictions_dir}")
        return True


def main():
    parser = argparse.ArgumentParser(
        description="足球预测系统 - 集成主程序",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 生成配置模板
  python main.py --init-config
  
  # 训练所有模型
  python main.py --train
  
  # 执行预测
  python main.py --predict
  
  # 完整流程（训练+预测）
  python main.py --run-all
  
  # 使用自定义配置
  python main.py --config config.json --train
        """
    )
    
    parser.add_argument("--config", type=str, help="配置文件路径（JSON格式）")
    parser.add_argument("--init-config", action="store_true", help="生成配置模板文件")
    parser.add_argument("--train", action="store_true", help="训练所有模型")
    parser.add_argument("--predict", action="store_true", help="执行预测")
    parser.add_argument("--run-all", action="store_true", help="完整流程（训练+预测）")
    parser.add_argument("--process-data", choices=["train", "predict"], help="处理数据")
    
    args = parser.parse_args()
    
    # 生成配置模板
    if args.init_config:
        config = Config()
        config.save_template("config.json")
        print("\n💡 提示: 编辑 config.json 文件来配置系统参数")
        return
    
    # 加载配置
    config = Config(args.config)
    system = FootballPredictionSystem(config)
    
    # 执行操作
    if args.run_all:
        success = system.train_all() and system.predict_all()
    elif args.train:
        success = system.train_all()
    elif args.predict:
        success = system.predict_all()
    elif args.process_data:
        success = system.process_data(args.process_data)
    else:
        parser.print_help()
        print("\n💡 提示: 使用 --init-config 生成配置文件")
        success = False
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
