"""
数据预处理脚本
将CSV文件转换为NPZ格式
"""

import argparse
from src.data.processor import DataProcessor


def main():
    parser = argparse.ArgumentParser(description="数据预处理")
    parser.add_argument("--data_dir", type=str, required=True, help="数据目录（包含CSV文件）")
    parser.add_argument("--output", type=str, default=None, help="输出NPZ路径（可选）")
    parser.add_argument("--seq_len", type=int, default=12, help="序列长度")
    parser.add_argument("--mode", type=str, choices=["train", "predict"], default="train",
                       help="模式：train（包含标签）或predict（无标签）")
    args = parser.parse_args()
    
    processor = DataProcessor(seq_len=args.seq_len)
    
    if args.mode == "train":
        output_path = processor.process_train_data(args.data_dir, args.output)
    else:
        output_path = processor.process_predict_data(args.data_dir, args.output)
    
    print(f"\n✅ 处理完成！输出文件: {output_path}")


if __name__ == "__main__":
    main()

