# 足球预测一键工具（最终版）

面向业务同事的端到端方案：一键采集 → 数据合并 → 训练 → 预测 → 下载结果。可用网页界面（推荐）或命令行。

## 环境准备
- Python 3.9+
- 安装依赖：
  ```bash
  pip install -r requirements.txt
  python -m playwright install chromium   # 仅首次
  ```

## 选项 A：网页界面（推荐）
1) 启动：`streamlit run app.py`
2) 采集：在文本框粘贴 mids（每行一个），点击
   - “爬取并合并到训练集” → 写入 `data/train`
   - “爬取并合并到预测集” → 写入 `data/future`
3) 训练：可勾选“自定义训练参数”调整 epochs、batch_size、lr 等，点击“开始训练”，日志实时显示。
4) 预测：点击“开始预测”，日志实时显示。
5) 下载：在“下载预测结果”里选择文件（默认 `outputs/predictions`），点击下载。

## 选项 B：命令行速查
- 爬虫并合并到训练集：
  ```bash
  python main.py --crawl-train --mids-file mids.txt --base-interval 10 --jitter 0.4
  ```
- 爬虫并合并到预测集：
  ```bash
  python main.py --crawl-future --mids-file mids_future.txt --base-interval 10 --jitter 0.4
  ```
- 训练：`python main.py --train`
- 预测：`python main.py --predict`
- 一键全流程：`python main.py --run-all`

## 选项 C：给开发者的命令行/脚本集成（详细）
全部功能都挂在 `main.py`，便于被其他程序调用：
- 生成配置模板：`python main.py --init-config`（生成 config.json，可手动编辑）
- 仅处理数据：`python main.py --process-data train` 或 `--process-data predict`
- 爬虫：
  - 指定 mids 字符串：`python main.py --crawl-train --mids 1001,1002 --base-interval 10 --jitter 0.4`
  - 指定 mids 文件：`python main.py --crawl-future --mids-file mids.txt`
  - 参数解释：`--base-interval` 间隔秒，`--jitter` 抖动比例，`--spider-outdir` 输出目录（默认 sporttery_dump）
  - 结果：自动转换为六个 CSV 并合并进 `data/train` 或 `data/future`
- 训练：`python main.py --train --config config.json`
  - 读取 config 里的模型超参；如需修改可临时改 config 或用 Streamlit 界面自定义。
- 预测：`python main.py --predict --config config.json`
  - 读取 `data/predict_npz` 或在缺失时自动调用 `process_data` 生成 NPZ；输出到 `output.predictions_dir`
- 全流程：`python main.py --run-all --config config.json`（先训练再预测）

与其他代码集成时，可直接用 `subprocess.run` 调用上述命令；如需要改配置，可在运行前动态写一个临时 JSON 配置文件传给 `--config`。

## 选项 D：一键启动脚本（给非技术用户）
- 启动网页界面  
  - macOS/Linux：双击或终端运行 `./start_app.sh`  
  - Windows：双击 `start_app.bat`
- 一键训练+预测（命令行版）  
  - macOS/Linux：`./start.sh`  
  - Windows：`python main.py --run-all`（如需生成配置先 `python main.py --init-config`）

## 配置说明
- 主配置：`config.json`（可复制 `config.json.example`）  
- 关键项：
  - `data.train_csv_dir` / `data.predict_csv_dir`: CSV 目录
  - `output.embeddings_dir` / `output.predictions_dir`: 输出目录
  - `model.regression` / `model.classifier`: 训练超参
  - `seq_len`, `seed`
- 网页界面自定义参数会写入临时配置文件，不会修改原配置。

## 数据与结果
- 爬虫输出：`sporttery_dump/`（原始 JSONL 及转换后的六个 CSV）
- 训练数据：`data/train`（合并后的 had/hhad/ttg/hafu/crs/result）
- 预测数据：`data/future`（同上结构）
- Embedding：`outputs/embeddings`
- 预测结果：
  - 赔率：`outputs/predictions/predicted_odds.npz` + `predicted_odds.csv`（中文玩法/选项）
  - 分类：`outputs/predictions/predicted_labels.csv`

## 常见问题
- Playwright 报找不到浏览器：运行 `python -m playwright install chromium`
- 爬虫被拦截/AccessDeny：更换网络/代理，必要时携带浏览器 Cookie。
