#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv

RESULT_FILE = "24_25data/result.csv"
OTHER_FILES = ["24_25data/had.csv", "24_25data/hhad.csv", "24_25data/ttg.csv", "24_25data/hafu.csv", "24_25data/crs.csv"]

# 1. 收集 result.csv 中所有 mid
with open(RESULT_FILE, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    valid_mids = {row["mid"] for row in reader if row.get("mid")}

# 2. 过滤其他文件：只保留 mid 在 valid_mids 里的行
for path in OTHER_FILES:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [r for r in reader if r.get("mid") in valid_mids]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

print("Done.")
