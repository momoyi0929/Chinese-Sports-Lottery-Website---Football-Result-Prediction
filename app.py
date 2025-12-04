"""
简易可视化界面
- 采集: 输入 mids，点击按钮运行爬虫并合并到 train/future 目录
- 训练: 运行 main.py --train
- 预测: 运行 main.py --predict

运行方法:
  streamlit run app.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import streamlit as st


REPO_ROOT = Path(__file__).parent.resolve()
DEFAULT_CONFIG = REPO_ROOT / "config.json"


def write_mids_file(mids_text: str, name: str) -> Path:
    """将用户输入的mids写入临时文件"""
    mids = [line.strip() for line in mids_text.splitlines() if line.strip()]
    if not mids:
        raise ValueError("请先输入至少一个 mid")
    path = REPO_ROOT / name
    path.write_text("\n".join(mids), encoding="utf-8")
    return path


def run_cmd(cmd: List[str]) -> Tuple[int, str]:
    """执行命令并返回(退出码, 输出)"""
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out


def run_cmd_stream(cmd: List[str]) -> Tuple[int, str]:
    """
    按行流式输出，便于观看训练/爬虫过程
    """
    placeholder = st.empty()
    output_lines: List[str] = []

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="ignore",
        )
    except Exception as e:
        return 1, f"启动命令失败: {e}"

    if proc.stdout:
        for line in proc.stdout:
            output_lines.append(line)
            placeholder.code("".join(output_lines), language="bash")
    proc.wait()
    code = proc.returncode
    return code, "".join(output_lines)


def load_config(path: str) -> Dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_overridden_config(base_path: str, overrides: Dict) -> Path:
    """
    将 overrides 合并到 base config，写临时文件并返回路径
    """
    base_cfg = load_config(base_path)

    def merge(a: Dict, b: Dict):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                merge(a[k], v)
            else:
                a[k] = v

    merge(base_cfg, overrides)
    tmp = tempfile.NamedTemporaryFile(
        suffix=".json", prefix="tmp_cfg_", delete=False, dir=REPO_ROOT
    )
    Path(tmp.name).write_text(json.dumps(base_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return Path(tmp.name)


def render_output(desc: str, code: int, out: str):
    st.markdown(f"**{desc}** | 退出码: `{code}`")
    if out.strip():
        st.code(out, language="bash")


st.set_page_config(page_title="足球预测一键工具", layout="wide")
st.title("足球预测一键工具")

with st.sidebar:
    st.header("通用配置")
    config_path = st.text_input("配置文件路径", str(DEFAULT_CONFIG))
    spider_outdir = st.text_input("爬虫输出目录", "sporttery_dump")
    base_interval = st.number_input("爬虫基准间隔 (秒)", min_value=3.0, value=12.0, step=1.0)
    jitter = st.number_input("爬虫抖动比例", min_value=0.0, max_value=1.0, value=0.4, step=0.05)

st.subheader("① 采集数据（爬虫并合并）")
mids_text = st.text_area("输入 mids（每行一个）", height=120, placeholder="如：\n1025070\n1011000\n2035673")
col1, col2 = st.columns(2)

with col1:
    if st.button("爬取并合并到训练集", use_container_width=True):
        try:
            mids_file = write_mids_file(mids_text, "temp_mids_train.txt")
            cmd = [
                sys.executable,
                "main.py",
                "--config",
                config_path,
                "--crawl-train",
                "--mids-file",
                str(mids_file),
                "--base-interval",
                str(base_interval),
                "--jitter",
                str(jitter),
                "--spider-outdir",
                spider_outdir,
            ]
            code, out = run_cmd_stream(cmd)
            render_output("爬虫(训练)", code, out)
        except Exception as e:
            st.error(f"执行失败: {e}")

with col2:
    if st.button("爬取并合并到预测集", use_container_width=True):
        try:
            mids_file = write_mids_file(mids_text, "temp_mids_future.txt")
            cmd = [
                sys.executable,
                "main.py",
                "--config",
                config_path,
                "--crawl-future",
                "--mids-file",
                str(mids_file),
                "--base-interval",
                str(base_interval),
                "--jitter",
                str(jitter),
                "--spider-outdir",
                spider_outdir,
            ]
            code, out = run_cmd_stream(cmd)
            render_output("爬虫(预测)", code, out)
        except Exception as e:
            st.error(f"执行失败: {e}")

st.subheader("② 训练模型")
base_cfg = load_config(config_path)
reg_cfg = base_cfg.get("model", {}).get("regression", {})
cls_cfg = base_cfg.get("model", {}).get("classifier", {})

use_custom = st.checkbox("自定义训练参数", value=False)
if use_custom:
    with st.expander("回归模型参数", expanded=True):
        reg_epochs = st.number_input("回归 epochs", 1, 500, int(reg_cfg.get("epochs", 120)))
        reg_batch = st.number_input("回归 batch_size", 8, 4096, int(reg_cfg.get("batch_size", 64)))
        reg_lr = st.number_input("回归 lr", 1e-6, 1.0, float(reg_cfg.get("lr", 3e-4)), format="%.6f")
        reg_hidden = st.number_input("回归 hidden_dim", 16, 1024, int(reg_cfg.get("hidden_dim", 256)))
        reg_layers = st.number_input("回归 num_layers", 1, 8, int(reg_cfg.get("num_layers", 3)))
        reg_val = st.number_input("回归 val_size", 0.05, 0.9, float(reg_cfg.get("val_size", 0.2)), format="%.2f")
    with st.expander("分类模型参数", expanded=True):
        cls_epochs = st.number_input("分类 epochs", 1, 500, int(cls_cfg.get("epochs", 120)))
        cls_batch = st.number_input("分类 batch_size", 8, 4096, int(cls_cfg.get("batch_size", 256)))
        cls_lr = st.number_input("分类 lr", 1e-6, 1.0, float(cls_cfg.get("lr", 3e-4)), format="%.6f")
        cls_width = st.number_input("分类 width", 16, 1024, int(cls_cfg.get("width", 256)))
        cls_gamma = st.number_input("分类 focal gamma", 0.0, 5.0, float(cls_cfg.get("gamma", 1.5)), format="%.2f")
        cls_ls = st.number_input("分类 label_smoothing", 0.0, 0.5, float(cls_cfg.get("label_smoothing", 0.02)), format="%.3f")
        cls_val = st.number_input("分类 val_size", 0.05, 0.9, float(cls_cfg.get("val_size", 0.2)), format="%.2f")

if st.button("开始训练", use_container_width=True):
    cfg_path_for_run = Path(config_path)
    if use_custom:
        overrides = {
            "model": {
                "regression": {
                    "epochs": int(reg_epochs),
                    "batch_size": int(reg_batch),
                    "lr": float(reg_lr),
                    "hidden_dim": int(reg_hidden),
                    "num_layers": int(reg_layers),
                    "val_size": float(reg_val),
                },
                "classifier": {
                    "epochs": int(cls_epochs),
                    "batch_size": int(cls_batch),
                    "lr": float(cls_lr),
                    "width": int(cls_width),
                    "gamma": float(cls_gamma),
                    "label_smoothing": float(cls_ls),
                    "val_size": float(cls_val),
                },
            }
        }
        cfg_path_for_run = build_overridden_config(config_path, overrides)

    cmd = [sys.executable, "main.py", "--config", str(cfg_path_for_run), "--train"]
    code, out = run_cmd_stream(cmd)
    render_output("训练", code, out)

st.subheader("③ 预测未来数据")
if st.button("开始预测", use_container_width=True):
    cmd = [sys.executable, "main.py", "--config", config_path, "--predict"]
    code, out = run_cmd_stream(cmd)
    render_output("预测", code, out)

st.subheader("④ 下载预测结果")
pred_dir = Path(load_config(config_path).get("output", {}).get("predictions_dir", "outputs/predictions"))
pred_dir = (REPO_ROOT / pred_dir).resolve()
if pred_dir.exists():
    files = [p for p in pred_dir.iterdir() if p.is_file()]
    if files:
        names = [p.name for p in files]
        choice = st.selectbox("选择要下载的文件", names)
        selected = pred_dir / choice
        data = selected.read_bytes()
        st.download_button(
            "下载选中文件",
            data=data,
            file_name=choice,
            mime="application/octet-stream",
            use_container_width=True,
        )
        st.caption(f"文件路径: {selected}")
    else:
        st.info(f"目录 {pred_dir} 暂无文件。请先运行预测。")
else:
    st.info(f"预测目录不存在: {pred_dir}。请先运行预测。")
