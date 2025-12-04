#!/bin/bash
# 启动 Streamlit 界面（双击或终端运行）

set -e
cd "$(dirname "$0")"

echo "启动 Streamlit 界面..."
python -m streamlit run app.py
