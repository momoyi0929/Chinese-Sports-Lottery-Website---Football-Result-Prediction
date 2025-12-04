@echo off
rem 启动 Streamlit 界面（Windows 双击可用）
cd /d "%~dp0"
echo 启动 Streamlit 界面...
python -m streamlit run app.py
pause
