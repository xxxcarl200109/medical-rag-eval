#!/usr/bin/env python3
"""拉取 ChatMed 中文医疗问答数据集到 data/。

数据来源：
    https://huggingface.co/datasets/michaelwzhu/ChatMed_Consult_Dataset
    许可：CC BY-NC 4.0（非商业）

为什么脚本拉取而不是直接放进仓库：
    1) 17MB 体积，且许可为 NC —— 放在公开仓库里不合适
    2) 别人想换语料时，改一行 URL 就行

用法：
    python scripts/prepare_corpus.py                    # 拉全部三份
    python scripts/prepare_corpus.py --limit 1000       # 只拉前 N 条（试跑）
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

# HuggingFace datasets-server 直链（无需 API key）
HF_API = "https://datasets-server.huggingface.co/rows"

# 三个分片在 ChatMed 数据集里的配置名 → 本地文件名
SOURCES = [
    ("dialog", "dialog.jsonl", "中医药 / 药品类问答，约 20000 条"),
    ("train", "train.jsonl", "真实用户提问场景，约 5000 条"),
    ("data", "data.jsonl", "通用医疗咨询，约 1000 条"),
]


def fetch_split(config: str, limit: int = 0, offset: int = 0) -> list[dict]:
    """从 HF datasets-server 拉一个 split 的全部行。"""
    rows: list[dict] = []
    length = 100
    while True:
        url = (
            f"{HF_API}?dataset=michaelwzhu/ChatMed_Consult_Dataset"
            f"&config={config}&split=train&offset={offset + len(rows)}&length={length}"
        )
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if "rows" not in payload:
            err = payload.get("error", payload)
            print(f"❌ 拉取 {config} 失败：{err}", file=sys.stderr)
            print("   可能是数据集路径变了，或需要手动下载：", file=sys.stderr)
            print(f"   https://huggingface.co/datasets/michaelwzhu/ChatMed_Consult_Dataset",
                  file=sys.stderr)
            sys.exit(1)

        batch = payload["rows"]
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < length:
            break
        if limit and len(rows) >= limit:
            break
    return rows[:limit] if limit else rows


def to_qa(rec: dict) -> dict | None:
    """把 HF 返回的 record 规整成 {"query":..., "response":...}。"""
    row = rec.get("row", rec)
    q = (row.get("question") or row.get("query") or row.get("instruction") or "").strip()
    a = (row.get("answer") or row.get("response") or row.get("output") or "").strip()
    if not q or not a:
        return None
    return {"query": q, "response": a}


def main() -> None:
    ap = argparse.ArgumentParser(description="拉取 ChatMed 医疗问答数据集")
    ap.add_argument("--limit", type=int, default=0, help="每个分片最多拉多少条（0 = 全部）")
    ap.add_argument("--out", default=str(DATA_DIR), help="输出目录，默认 data/")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for config, filename, desc in SOURCES:
        target = out_dir / filename
        if target.exists() and target.stat().st_size > 0:
            print(f"✓ {filename} 已存在（{target.stat().st_size / 1024 / 1024:.1f}MB），跳过")
            continue

        print(f"↓ 拉取 {config} —— {desc}")
        try:
            recs = fetch_split(config, limit=args.limit)
        except Exception as exc:  # noqa: BLE001
            print(f"❌ {filename} 拉取失败：{exc}", file=sys.stderr)
            sys.exit(1)

        n = 0
        with target.open("w", encoding="utf-8") as f:
            for rec in recs:
                qa = to_qa(rec)
                if qa:
                    f.write(json.dumps(qa, ensure_ascii=False) + "\n")
                    n += 1
        print(f"  → {filename}: {n} 条（{target.stat().st_size / 1024 / 1024:.1f}MB）")

    print("\n✅ 完成。下一步：建库 → python scripts/build_db.py --limit 2000")


if __name__ == "__main__":
    main()
