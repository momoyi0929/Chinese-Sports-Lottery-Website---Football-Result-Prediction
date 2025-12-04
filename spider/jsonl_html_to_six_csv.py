#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jsonl_html_to_six_csv.py

从 JSONL 逐行读取，解析每行 JSON 的 "html" 字段，导出六个 CSV：
- had.csv   : 胜平负（列：H,D,A；每行一个发布时间）
- hhad.csv  : 让球胜平负（列：goal_line,H,D,A；每行一个发布时间）
- ttg.csv   : 总进球（列：0,1,2,3,4,5,6,7+；每行一个发布时间）
- hafu.csv  : 半全场（九宫格列；每行一个发布时间）
- crs.csv   : 比分（常见比分+“胜其它/平其它/负其它”列；每行一个发布时间）
- result.csv: 开奖结果快照（无发布时间）

所有 CSV 均包含通用元信息列：
mid,fetched_at,league,match_num,home_team,away_team,kickoff,full_time_score

用法：
  python jsonl_html_to_six_csv.py INPUT.jsonl OUTPUT_DIR
"""

import sys
import os
import json
import csv
import re
from bs4 import BeautifulSoup

TIME_PREFIX = "发布时间："

# ------------------- 基础工具 -------------------

def _text(el):
    return (el.get_text(strip=True) if el else "").strip()

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def open_csv(path, headers):
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=headers)
    w.writeheader()
    return f, w

# ------------------- HTML 解析 -------------------

def parse_header(soup: BeautifulSoup):
    """顶部：联赛、场次编号、主客队、开球时间、全场比分"""
    header = {}
    top = soup.select_one("#lszl_1220 .m-matchData-team")
    if not top:
        return header

    left = top.select_one(".left span")
    right = top.select_one(".right")
    home = _text(left) if left else ""
    away = _text(right) if right else ""
    away = re.sub(r"^\s*", "", away)

    mid_blk = top.select_one(".middle")
    match_num = ""
    league = ""
    kickoff = ""
    full_score = ""
    if mid_blk:
        mt = mid_blk.select_one(".matchTime")
        if mt:
            spans = mt.find_all("span")
            if spans:
                match_num = _text(spans[0])
            league_link = mt.select_one("a")
            if league_link:
                league = _text(league_link).rstrip(">")

        score = mid_blk.select_one(".m-score")
        if score:
            l = score.select_one(".m-score-left")
            r = score.select_one(".m-score-right")
            if l and r:
                full_score = f"{_text(l)}:{_text(r)}"

        kt = mid_blk.select_one(".matchTime2")
        kickoff = _text(kt)

    header.update({
        "league": league,
        "match_num": match_num,
        "home_team": home,
        "away_team": away,
        "kickoff": kickoff,
        "full_time_score": full_score
    })
    return header

def parse_result_table(soup: BeautifulSoup):
    """开奖结果小表（无发布时间）"""
    out = []
    box = soup.select_one("#match_rs .m-lotteryResult-table")
    if not box:
        return out
    rows = box.select(".m-lotteryResult-td")
    for row in rows:
        game = _text(row.select_one(".left"))
        result = _text(row.select_one(".middle")).replace("\xa0", " ").strip()
        odds = _text(row.select_one(".right"))
        out.append({"game": game, "result_label": result, "odds": odds})
    return out

def parse_had(soup: BeautifulSoup):
    """胜平负时间线（含发布时间、H/D/A 三列）"""
    data = []
    ul = soup.select_one("#had")
    if not ul:
        return data
    lis = ul.find_all("li")
    for li in lis:
        if "u-tt1" in li.get("class", []):
            continue
        ts = _text(li.find("i"))
        spans = li.find_all("span")
        if len(spans) >= 3:
            data.append({
                "published_at": ts,
                "H": _text(spans[0]),
                "D": _text(spans[1]),
                "A": _text(spans[2])
            })
    return data

def parse_hhad(soup: BeautifulSoup):
    """让球胜平负：先取让球数，再取时间线（H/D/A 三列）"""
    result = {"goal_line": "", "timeline": []}
    title = soup.select_one('div.m-his2:has(#hhad) .m-title .left')
    if title:
        m = re.search(r'（([+\-]?\d+)）', _text(title))
        if m:
            result["goal_line"] = m.group(1)

    ul = soup.select_one("#hhad")
    if not ul:
        return result
    for li in ul.find_all("li"):
        if "u-tt1" in li.get("class", []):
            continue
        ts = _text(li.find("i"))
        spans = li.find_all("span")
        if len(spans) >= 3:
            result["timeline"].append({
                "published_at": ts,
                "H": _text(spans[0]),
                "D": _text(spans[1]),
                "A": _text(spans[2])
            })
    return result

def _collect_time_blocks(section_root: BeautifulSoup):
    """抓取像 CRS/TTG/HAFU 这种“发布时间 + UL 列表”的时间块"""
    blocks = []
    times = section_root.select(".m-time")
    for tm in times:
        pub = _text(tm).replace(TIME_PREFIX, "").strip()
        ul = None
        sib = tm.find_next_sibling()
        while sib:
            if getattr(sib, "name", None) == "ul" and "m-data" in (sib.get("class") or []):
                ul = sib
                break
            sib = sib.find_next_sibling()
        if ul:
            blocks.append((pub, ul))
    return blocks

def parse_crs(soup: BeautifulSoup):
    """比分：多时间点，每个时间点有若干（比分->赔率）"""
    out = []
    root = soup.select_one("#crs")
    if not root:
        return out
    for published_at, ul in _collect_time_blocks(root):
        rows = []
        for li in ul.find_all("li"):
            if "u-line" in (li.get("class") or []):
                continue
            p_score = li.select_one(".u-tt2")
            p_odds = li.select_one(".u-odds")
            if p_score and p_odds:
                rows.append({"score": _text(p_score), "odds": _text(p_odds)})
        out.append({"published_at": published_at, "rows": rows})
    return out

def parse_ttg(soup: BeautifulSoup):
    """总进球：多时间点，每个时间点固定选项集合（0..7+）"""
    out = []
    root = soup.select_one("#ttg")
    if not root:
        return out
    for published_at, ul in _collect_time_blocks(root):
        items = []
        for li in ul.find_all("li"):
            p_n = li.select_one(".u-tt2")
            p_odds = li.select_one(".u-odds")
            if p_n and p_odds:
                items.append({"ttg": _text(p_n), "odds": _text(p_odds)})
        out.append({"published_at": published_at, "items": items})
    return out

def parse_hafu(soup: BeautifulSoup):
    """半全场：多时间点，固定九宫格"""
    out = []
    root = soup.select_one("#hafu")
    if not root:
        return out
    for published_at, ul in _collect_time_blocks(root):
        items = []
        for li in ul.find_all("li"):
            p_c = li.select_one(".u-tt2")
            p_odds = li.select_one(".u-odds")
            if p_c and p_odds:
                items.append({"combo": _text(p_c), "odds": _text(p_odds)})
        out.append({"published_at": published_at, "items": items})
    return out

def parse_html_to_struct(html: str):
    soup = BeautifulSoup(html, "lxml")
    return {
        "header": parse_header(soup),
        "result_table": parse_result_table(soup),
        "had_history": parse_had(soup),
        "hhad_history": parse_hhad(soup),
        "crs_history": parse_crs(soup),
        "ttg_history": parse_ttg(soup),
        "hafu_history": parse_hafu(soup),
    }

# ------------------- CSV 模板 -------------------

META_COLS = [
    "mid","fetched_at","league","match_num","home_team","away_team","kickoff","full_time_score"
]

HAD_COLS  = META_COLS + ["published_at","H","D","A"]
HHAD_COLS = META_COLS + ["goal_line","published_at","H","D","A"]
TTG_KEYS  = ["0","1","2","3","4","5","6","7+"]
TTG_COLS  = META_COLS + ["published_at"] + TTG_KEYS
HAFU_KEYS = ["胜胜","胜平","胜负","平胜","平平","平负","负胜","负平","负负"]
HAFU_COLS = META_COLS + ["published_at"] + HAFU_KEYS
CRS_KEYS  = [
    # 主胜
    "1:0","2:0","2:1","3:0","3:1","3:2","4:0","4:1","4:2","5:0","5:1","5:2","胜其它",
    # 平
    "0:0","1:1","2:2","3:3","平其它",
    # 主负
    "0:1","0:2","1:2","0:3","1:3","2:3","0:4","1:4","2:4","0:5","1:5","2:5","负其它"
]
CRS_COLS  = META_COLS + ["published_at"] + CRS_KEYS
RESULT_COLS = META_COLS + ["game","result_label","odds"]  # 无发布时间

def meta_row(mid, fetched_at, header):
    return {
        "mid": mid or "",
        "fetched_at": fetched_at or "",
        "league": header.get("league",""),
        "match_num": header.get("match_num",""),
        "home_team": header.get("home_team",""),
        "away_team": header.get("away_team",""),
        "kickoff": header.get("kickoff",""),
        "full_time_score": header.get("full_time_score",""),
    }

# ------------------- 主流程 -------------------

def main():
    if len(sys.argv) < 3:
        print("用法：python jsonl_html_to_six_csv.py INPUT.jsonl OUTPUT_DIR", file=sys.stderr)
        sys.exit(1)

    in_path = sys.argv[1]
    out_dir = sys.argv[2]
    ensure_dir(out_dir)

    # 打开所有 CSV
    had_f,  had_w  = open_csv(os.path.join(out_dir,"had.csv"),   HAD_COLS)
    hhad_f, hhad_w = open_csv(os.path.join(out_dir,"hhad.csv"),  HHAD_COLS)
    ttg_f,  ttg_w  = open_csv(os.path.join(out_dir,"ttg.csv"),   TTG_COLS)
    hafu_f, hafu_w = open_csv(os.path.join(out_dir,"hafu.csv"),  HAFU_COLS)
    crs_f,  crs_w  = open_csv(os.path.join(out_dir,"crs.csv"),   CRS_COLS)
    res_f,  res_w  = open_csv(os.path.join(out_dir,"result.csv"),RESULT_COLS)

    # 输入
    if in_path != "-":
        inf = open(in_path, "r", encoding="utf-8", errors="ignore")
        close_in = True
    else:
        inf = sys.stdin
        close_in = False

    parsed_cnt, failed_cnt = 0, 0

    try:
        for line_no, line in enumerate(inf, 1):
            line = line.strip()
            if not line:
                continue

            try:
                rec = json.loads(line)
            except Exception:
                failed_cnt += 1
                continue

            html = rec.get("html","")
            if not html:
                # 该行没有 html，跳过
                continue

            mid = rec.get("mid") or rec.get("sportteryMatchId")
            fetched_at = rec.get("fetched_at") or rec.get("fetchedAt")

            try:
                parsed = parse_html_to_struct(html)
            except Exception:
                failed_cnt += 1
                continue

            header = parsed.get("header", {}) or {}
            meta = meta_row(mid, fetched_at, header)

            # result.csv
            for row in parsed.get("result_table", []) or []:
                out = {**meta}
                out["game"] = row.get("game","")
                out["result_label"] = row.get("result_label","")
                out["odds"] = row.get("odds","")
                res_w.writerow(out)

            # had.csv
            for item in parsed.get("had_history", []) or []:
                out = {**meta, "published_at": item.get("published_at","")}
                out["H"] = item.get("H","")
                out["D"] = item.get("D","")
                out["A"] = item.get("A","")
                had_w.writerow(out)

            # hhad.csv
            hhad = parsed.get("hhad_history", {}) or {}
            gl = hhad.get("goal_line","")
            for item in hhad.get("timeline", []) or []:
                out = {**meta, "goal_line": gl, "published_at": item.get("published_at","")}
                out["H"] = item.get("H","")
                out["D"] = item.get("D","")
                out["A"] = item.get("A","")
                hhad_w.writerow(out)

            # ttg.csv
            for block in parsed.get("ttg_history", []) or []:
                out = {**meta, "published_at": block.get("published_at","")}
                for k in TTG_KEYS:
                    out[k] = ""
                for it in block.get("items", []) or []:
                    key = it.get("ttg","")
                    odds = it.get("odds","")
                    if key in out:
                        out[key] = odds
                ttg_w.writerow(out)

            # hafu.csv
            for block in parsed.get("hafu_history", []) or []:
                out = {**meta, "published_at": block.get("published_at","")}
                for k in HAFU_KEYS:
                    out[k] = ""
                for it in block.get("items", []) or []:
                    key = it.get("combo","")
                    odds = it.get("odds","")
                    if key in out:
                        out[key] = odds
                hafu_w.writerow(out)

            # crs.csv
            for block in parsed.get("crs_history", []) or []:
                out = {**meta, "published_at": block.get("published_at","")}
                for k in CRS_KEYS:
                    out[k] = ""
                for r in block.get("rows", []) or []:
                    sc = r.get("score","")
                    odds = r.get("odds","")
                    if sc in out:
                        out[sc] = odds
                crs_w.writerow(out)

            parsed_cnt += 1

    finally:
        if close_in:
            inf.close()
        had_f.close(); hhad_f.close(); ttg_f.close(); hafu_f.close(); crs_f.close(); res_f.close()

    print(f"[done] parsed_records={parsed_cnt}, failed_lines={failed_cnt}", file=sys.stderr)

if __name__ == "__main__":
    main()
