#!/bin/bash
# 一键启动脚本

echo "=========================================="
echo "  足球预测系统 - 一键启动"
echo "=========================================="
echo ""

# 检查Python
if ! command -v python &> /dev/null; then
    echo "❌ 错误: 未找到Python"
    exit 1
fi

# 检查配置文件
if [ ! -f "config.json" ]; then
    echo "📝 生成配置文件..."
    python main.py --init-config
    echo ""
    echo "⚠️  请编辑 config.json 文件，设置数据路径"
    echo "   然后再次运行此脚本"
    exit 0
fi

# 运行系统
echo "🚀 启动系统..."
python main.py --config config.json --run-all

echo ""
echo "=========================================="
echo "  完成！"
echo "=========================================="

