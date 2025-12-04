#!/bin/bash
# 快速开始脚本 - 使用原项目数据

set -e  # 遇到错误立即退出

echo "=========================================="
echo "  足球预测系统 - 快速开始"
echo "=========================================="
echo ""

# 检查是否在正确的目录
if [ ! -f "train_regression.py" ]; then
    echo "❌ 错误: 请在项目根目录运行此脚本"
    exit 1
fi

# 检查Python环境
if ! command -v python &> /dev/null; then
    echo "❌ 错误: 未找到Python，请先安装Python"
    exit 1
fi

# 检查原项目数据是否存在
ORIGINAL_DATA="../Final_bonus_predict_backup/data/train/train_dataset_12.npz"
if [ ! -f "$ORIGINAL_DATA" ]; then
    echo "⚠️  警告: 未找到原项目数据: $ORIGINAL_DATA"
    echo "   请确保原项目数据存在，或使用 --npz 参数指定数据路径"
    read -p "是否继续？(y/n): " continue_choice
    if [ "$continue_choice" != "y" ] && [ "$continue_choice" != "Y" ]; then
        exit 1
    fi
fi

echo "📦 步骤1: 训练回归模型..."
python train_regression.py \
    --npz "$ORIGINAL_DATA" \
    --save_dir runs/regression \
    --epochs 10 \
    --batch_size 64

if [ $? -ne 0 ]; then
    echo "❌ 回归训练失败"
    exit 1
fi
echo "✅ 回归模型训练完成"
echo ""

echo "📦 步骤2: 提取Embedding..."
python extract_embeddings.py \
    --npz "$ORIGINAL_DATA" \
    --ckpt runs/regression/best.pt \
    --out outputs/train_embeddings.npz

if [ $? -ne 0 ]; then
    echo "❌ Embedding提取失败"
    exit 1
fi
echo "✅ Embedding提取完成"
echo ""

echo "📦 步骤3: 训练分类模型..."
python train_classifier.py \
    --emb outputs/train_embeddings.npz \
    --save_dir runs/classifier \
    --epochs 120 \
    --batch_size 256

if [ $? -ne 0 ]; then
    echo "❌ 分类训练失败"
    exit 1
fi
echo "✅ 分类模型训练完成"
echo ""

# 检查是否有预测数据
PREDICT_DATA="../Final_bonus_predict_backup/data/future/future_seq12.npz"
if [ -f "$PREDICT_DATA" ]; then
    read -p "是否进行预测? (y/n，默认y): " do_predict
    do_predict=${do_predict:-y}
    
    if [ "$do_predict" = "y" ] || [ "$do_predict" = "Y" ]; then
        echo "🔮 步骤4: 回归预测..."
        python predict_regression.py \
            --npz "$PREDICT_DATA" \
            --ckpt runs/regression/best.pt \
            --out outputs/predicted_odds.npz
        
        echo "🔮 步骤5: 提取预测数据的Embedding..."
        python extract_embeddings.py \
            --npz "$PREDICT_DATA" \
            --ckpt runs/regression/best.pt \
            --out outputs/future_embeddings.npz
        
        echo "🔮 步骤6: 分类预测..."
        python predict_classifier.py \
            --emb outputs/future_embeddings.npz \
            --ckpt runs/classifier/best.pt \
            --out outputs/predicted_labels.csv \
            --topk 3
        
        if [ $? -eq 0 ]; then
            echo "✅ 预测完成！"
            echo ""
            echo "预测结果保存在:"
            echo "  - outputs/predicted_odds.npz (回归预测)"
            echo "  - outputs/predicted_labels.csv (分类预测)"
        fi
    fi
else
    echo "ℹ️  未找到预测数据，跳过预测步骤"
    echo "   预测数据路径: $PREDICT_DATA"
fi

echo ""
echo "=========================================="
echo "  完成！"
echo "=========================================="
echo ""
echo "模型保存在:"
echo "  - runs/regression/best.pt"
echo "  - runs/classifier/best.pt"
echo ""
echo "查看详细说明: cat 运行指南.md"

