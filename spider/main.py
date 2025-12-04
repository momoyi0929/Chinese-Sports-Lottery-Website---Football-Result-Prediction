#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
crawl_sporttery_5000.py

用途：批量抓取 m.sporttery.cn/mjc/zqgdjjv1/?mid={MID} 页面背后的 JSON 数据，适合 5,000 个不同 mid。
特点：
- 先对一个 seed mid 用 Playwright 抓包，自动发现带有 mid 参数的 JSON 接口（API 模板）
- 之后直接用 requests 串行访问这些 JSON 接口（轻量，不再频繁渲染页面）
- 单 IP 串行、带抖动的节流（默认基准 12s，±40% 抖动）
- 指数退避（遇到 429/503/403 等）
- 断点续跑（已完成的 mid 记录在 .done 文件里）
- 输出：
  1) JSON Lines（每行一个 MID 聚合结果）
  2) 完整聚合 JSON（可选，跑完自动汇总）

依赖：
  pip install playwright>=1.45 requests>=2.31
  python -m playwright install chromium

示例：
  python crawl_sporttery_5000.py --mids 1001,1002,1003
  python crawl_sporttery_5000.py --mids-file mids.txt --base-interval 15 --jitter 0.5
"""

import argparse
import asyncio
import json
import random
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse

import requests
from requests.adapters import HTTPAdapter, Retry

from playwright.async_api import async_playwright


SEED_URL_TEMPLATE = "https://m.sporttery.cn/mjc/zqgdjjv1/?mid={mid}"
DEFAULT_OUTDIR = Path("sporttery_dump")
JSONL_FILE = "sporttery_all.jsonl"
AGG_FILE = "sporttery_all.json"
DONE_FILE = "done_mids.txt"
API_TEMPLATES_FILE = "api_templates.json"


@dataclass
class Cfg:
    base_interval: float = 15.0
    jitter: float = 0.4
    max_backoff: int = 300  # seconds
    user_agent: Optional[str] = None
    locale: str = "zh-CN"
    timezone_id: str = "Asia/Shanghai"
    seed_mid: Optional[str] = None


def polite_sleep(cfg: Cfg):
    sec = cfg.base_interval * (1 + random.uniform(-cfg.jitter, cfg.jitter))
    sec = max(3.0, sec)
    time.sleep(sec)


def build_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST"]),
        raise_on_status=False,
    )
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.mount("http://", HTTPAdapter(max_retries=retries))
    s.headers.update({
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Connection": "keep-alive",
        "Referer": "https://m.sporttery.cn/",
    })
    return s


def replace_mid_in_url(url: str, new_mid: str) -> Optional[str]:
    """
    将 URL 中的 mid 参数替换为 new_mid；如果没有 mid 参数但看起来像某些JSON接口，可直接返回 None。
    """
    try:
        p = urlparse(url)
        p = urlparse(url)
        q = dict(parse_qsl(p.query, keep_blank_values=True))
        if "mid" not in q:
            return None
        q["mid"] = str(new_mid)
        new_query = urlencode(q, doseq=True)
        return urlunparse((p.scheme, p.netloc, p.path, p.params, new_query, p.fragment))
    except Exception:
        return None


async def discover_api_templates(seed_mid: str, cfg: Cfg, outdir: Path) -> List[str]:
    """
    使用 Playwright 打开 seed mid 页面，捕获所有 JSON 响应；
    从中提取包含 mid 参数的 URL 模板（把 mid 替换为 {mid}）；
    将模板写入 outdir/API_TEMPLATES_FILE，返回模板列表。
    """
    outdir.mkdir(parents=True, exist_ok=True)
    captured: List[Dict[str, Any]] = []

    async with async_playwright() as p:
        iPhone = p.devices["iPhone 13 Pro"]
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            **iPhone,
            locale=cfg.locale,
            timezone_id=cfg.timezone_id,
            extra_http_headers={
                "Referer": "https://m.sporttery.cn/",
                "Accept-Language": "zh-CN,zh;q=0.9",
            },
        )
        page = await context.new_page()

        def looks_like_json(headers: Dict[str, str], url: str) -> bool:
            ct = headers.get("content-type", "")
            if "application/json" in ct or "text/json" in ct:
                return True
            if url.lower().endswith(".json"):
                return True
            return False

        async def on_response(resp):
            try:
                if looks_like_json(dict(resp.headers), resp.url):
                    try:
                        body = await resp.json()
                    except Exception:
                        body = {"_raw_text": await resp.text()}
                    captured.append({
                        "url": resp.url,
                        "status": resp.status,
                        "headers": dict(resp.headers),
                        "body": body,
                    })
            except Exception:
                pass

        page.on("response", on_response)
        target = SEED_URL_TEMPLATE.format(mid=seed_mid)
        await page.goto(target, wait_until="networkidle", timeout=90_000)
        # 触发懒加载
        for _ in range(4):
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(1200)
        await page.wait_for_timeout(1500)

        await context.close()
        await browser.close()

    # 从 captured 中提取包含 mid 参数的 URL 模板
    templates: List[str] = []
    seen = set()
    for item in captured:
        url = item["url"]
        p = urlparse(url)
        q = dict(parse_qsl(p.query, keep_blank_values=True))
        if "mid" in q:
            q["mid"] = "{mid}"
            tmpl = urlunparse((p.scheme, p.netloc, p.path, p.params, urlencode(q, doseq=True), p.fragment))
            if tmpl not in seen:
                seen.add(tmpl)
                templates.append(tmpl)

    # 兜底：如果未发现任何模板，保留整页 HTML 的抓取方式（但这会很慢）
    meta = {
        "seed_mid": seed_mid,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "templates": templates,
        "note": "若 templates 为空，说明接口是通过其他方式加载，后续将退回 Playwright 抓取每个 mid。"
    }
    (outdir / API_TEMPLATES_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return templates


def fetch_one_mid_by_templates(session: requests.Session, mid: str, templates: List[str]) -> Dict[str, Any]:
    """
    直接请求模板接口，聚合结果。
    返回：{"mid": mid, "ok": bool, "apis": [...], "errors": [...]}。
    """
    apis = []
    errors = []
    for tmpl in templates:
        url = replace_mid_in_url(tmpl, mid)
        if not url:
            continue
        try:
            r = session.get(url, timeout=20)
            status = r.status_code
            data: Any
            try:
                data = r.json()
            except Exception:
                data = {"_raw_text": r.text}
            apis.append({"template": tmpl, "final_url": url, "status": status, "body": data})
            # 若收到明确的风控/频率提示，可在此解析并上抛
            if status in (429, 403, 503):
                errors.append({"url": url, "status": status, "msg": "rate-limited or forbidden"})
        except requests.RequestException as e:
            errors.append({"url": url, "error": repr(e)})
    return {"mid": mid, "ok": len(apis) > 0, "apis": apis, "errors": errors}


async def fetch_one_mid_by_render(mid: str, cfg: Cfg) -> Dict[str, Any]:
    """
    兜底方案：用 Playwright 渲染该 mid 页面，收集所有 JSON。
    """
    captured: List[Dict[str, Any]] = []
    async with async_playwright() as p:
        iPhone = p.devices["iPhone 13 Pro"]
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            **iPhone,
            locale=cfg.locale,
            timezone_id=cfg.timezone_id,
            extra_http_headers={
                "Referer": "https://m.sporttery.cn/",
                "Accept-Language": "zh-CN,zh;q=0.9",
            },
        )
        page = await context.new_page()

        def looks_like_json(headers: Dict[str, str], url: str) -> bool:
            ct = headers.get("content-type", "")
            if "application/json" in ct or "text/json" in ct:
                return True
            if url.lower().endswith(".json"):
                return True
            return False

        async def on_response(resp):
            try:
                if looks_like_json(dict(resp.headers), resp.url):
                    try:
                        body = await resp.json()
                    except Exception:
                        body = {"_raw_text": await resp.text()}
                    captured.append({
                        "url": resp.url,
                        "status": resp.status,
                        "headers": dict(resp.headers),
                        "body": body,
                    })
            except Exception:
                pass

        page.on("response", on_response)
        target = SEED_URL_TEMPLATE.format(mid=mid)
        await page.goto(target, wait_until="networkidle", timeout=90_000)
        for _ in range(4):
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(1200)
        await page.wait_for_timeout(1500)

        html = await page.content()
        await context.close()
        await browser.close()

    return {"mid": mid, "ok": len(captured) > 0, "apis": captured, "html": html}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mids", help="以逗号分隔的一组 mid", default="")
    parser.add_argument("--mids-file", help="包含 mid 的文本文件（每行一个）", default="")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help="输出目录")
    parser.add_argument("--seed-mid", default="", help="用于发现 API 模板的 seed mid（默认取列表第一个）")
    parser.add_argument("--base-interval", type=float, default=12.0, help="基准间隔秒")
    parser.add_argument("--jitter", type=float, default=0.4, help="抖动比例（0.4 表示±40%）")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = Cfg(base_interval=args.base_interval, jitter=args.jitter)

    # 读取 mids
    mids: List[str] = []
    if args.mids:
        mids.extend([x.strip() for x in args.mids.split(",") if x.strip()])
    if args.mids_file:
        for line in Path(args.mids_file).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                mids.append(s)
    mids = [m for m in mids if m]
    if not mids:
        print("请通过 --mids 或 --mids-file 提供至少一个 mid")
        sys.exit(1)

    # 断点续跑：加载已完成列表
    done_path = outdir / DONE_FILE
    done: set[str] = set()
    if done_path.exists():
        done.update({line.strip() for line in done_path.read_text(encoding="utf-8").splitlines() if line.strip()})

    # 发现 API 模板（若已有记录则复用）
    templates_meta_path = outdir / API_TEMPLATES_FILE
    if templates_meta_path.exists():
        meta = json.loads(templates_meta_path.read_text(encoding="utf-8"))
        templates = meta.get("templates", [])
    else:
        seed_mid = args.seed_mid or mids[0]
        cfg.seed_mid = seed_mid
        print(f"[discover] 使用 seed_mid={seed_mid} 发现 API 模板...")
        templates = asyncio.run(discover_api_templates(seed_mid, cfg, outdir))
        print(f"[discover] 发现 {len(templates)} 个模板，已写入 {templates_meta_path}")

    # 输出文件（JSONL 先流式写入）
    jsonl_path = outdir / JSONL_FILE
    jsonl_fp = open(jsonl_path, "a", encoding="utf-8")

    session = build_session()

    # 串行抓取每个 mid
    total = len(mids)
    processed = 0
    for mid in mids:
        if mid in done:
            processed += 1
            continue

        start = time.time()
        start = time.time()
        result: Dict[str, Any]

        if templates:
            result = fetch_one_mid_by_templates(session, mid, templates)
            # 如果模板请求失败或返回异常状态，退回渲染抓取
            need_fallback = (not result["ok"]) or any(
                (e.get("status") in (429, 403, 503) for e in result.get("errors", []))
            )
            if need_fallback:
                print(f"[fallback] mid={mid} 模板失败/受限，改用渲染抓取...")
                result = asyncio.run(fetch_one_mid_by_render(mid, cfg))
        else:
            # 没有模板，直接渲染抓取
            result = asyncio.run(fetch_one_mid_by_render(mid, cfg))

        result["fetched_at"] = datetime.now(timezone.utc).isoformat()

        # 写入 JSONL
        jsonl_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
        jsonl_fp.flush()

        # 更新 done
        with open(done_path, "a", encoding="utf-8") as df:
            df.write(mid + "\n")
        done.add(mid)

        processed += 1
        elapsed = time.time() - start
        pct = processed * 100 / total
        print(f"[{processed}/{total} {pct:.2f}%] mid={mid} 用时 {elapsed:.1f}s  |  下一次前休眠中...")

        # 节流
        polite_sleep(cfg)

    jsonl_fp.close()

    # 汇总成一个大的 JSON（可选）
    try:
        all_rows = [(outdir / JSONL_FILE).read_text(encoding="utf-8").splitlines()]
        agg: List[Any] = [json.loads(line) for line in all_rows[0] if line.strip()]
        (outdir / AGG_FILE).write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] 已输出：\n - {jsonl_path}\n - {outdir / AGG_FILE}\n - {done_path}")
    except Exception as e:
        print(f"[warn] 汇总失败（JSONL 仍可用）：{e}")

if __name__ == "__main__":
    main()
