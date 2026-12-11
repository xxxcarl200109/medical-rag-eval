#!/usr/bin/env python3
"""从 data/*.jsonl 建 Milvus 知识库（embedding 走智谱 API）。

用法：
    export ZHIPU_API_KEY=sk-xxx        # 必须
    python scripts/build_db.py --limit 2000    # 先小样本试跑
    python scripts/build_db.py                  # 全量（约 26000 条）

⚠️ 全量 embedding 要几十分钟并产生费用 —— 先用 --limit 试跑。
⚠️ Milvus Lite 单进程独占：建库/评测期间不要有别的进程开同一个 .db。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data"

DEFAULT_SOURCES = ["data.jsonl", "train.jsonl", "dialog.jsonl"]

EMBED_MODEL = os.getenv("ZHIPU_EMBEDDING_MODEL", "embedding-3")
EMBED_DIM = 1024


def load_jsonl(paths: list[Path], limit: int = 0) -> list[tuple[str, dict]]:
    """读多个 jsonl，返回 [(source_filename, record)]。"""
    out: list[tuple[str, dict]] = []
    for p in paths:
        if not p.exists():
            print(f"⚠️  跳过不存在的 {p.name}（先跑 prepare_corpus.py）")
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out.append((p.name, rec))
                if limit and len(out) >= limit:
                    return out
    return out


def embed_texts(texts: list[str]) -> list[list[float]]:
    """调智谱 embedding API，返回向量列表。"""
    key = os.getenv("ZHIPU_API_KEY", "")
    if not key:
        print("❌ 缺少 ZHIPU_API_KEY —— export ZHIPU_API_KEY=sk-xxx", file=sys.stderr)
        sys.exit(1)

    import httpx

    url = "https://open.bigmodel.cn/api/paas/v4/embeddings"
    headers = {"Authorization": f"Bearer {key}"}
    payload = {"model": EMBED_MODEL, "input": texts}

    with httpx.Client(timeout=120) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            print(f"❌ embedding 失败 {resp.status_code}: {resp.text[:300]}", file=sys.stderr)
            sys.exit(1)
        data = resp.json()
    return [item["embedding"] for item in data["data"]]


def main() -> None:
    ap = argparse.ArgumentParser(description="从 jsonl 语料建 Milvus 库")
    ap.add_argument("--limit", type=int, default=0, help="最多处理多少条（0 = 全部）")
    ap.add_argument("--batch", type=int, default=32, help="每次 embedding 的批大小")
    ap.add_argument("--drop-existing", action="store_true", help="先删同名集合再重建")
    args = ap.parse_args()

    sources = [DATA_DIR / s for s in DEFAULT_SOURCES]
    records = load_jsonl(sources, limit=args.limit)
    if not records:
        print("❌ 没有读到任何数据 —— 先跑 scripts/prepare_corpus.py", file=sys.stderr)
        sys.exit(1)

    print(f"载入 {len(records)} 条记录，开始 embedding（模型 {EMBED_MODEL}）…")

    from pymilvus import MilvusClient, DataType

    from core.config import MILVUS_LOCAL_URI, MILVUS_COLLECTION

    client = MilvusClient(uri=MILVUS_LOCAL_URI)
    if client.has_collection(MILVUS_COLLECTION):
        if args.drop_existing:
            print(f"⚠️  删除已有集合 {MILVUS_COLLECTION}")
            client.drop_collection(MILVUS_COLLECTION)
        else:
            print(f"⚠️  集合 {MILVUS_COLLECTION} 已存在 —— 加 --drop-existing 重建，或直接跑评测")
            return

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("text", DataType.VARCHAR, max_length=8192)
    schema.add_field("source", DataType.VARCHAR, max_length=64)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBED_DIM)

    idx_params = client.prepare_index_params()
    idx_params.add_index(field_name="vector", index_type="IVF_FLAT", metric_type="IP")

    client.create_collection(
        collection_name=MILVUS_COLLECTION,
        schema=schema,
        index_params=idx_params,
    )

    t0 = time.time()
    inserted = 0
    for i in range(0, len(records), args.batch):
        chunk = records[i:i + args.batch]
        texts = [f"{r.get('query', '')}\n{r.get('response', '')}"[:8000] for _, r in chunk]
        try:
            vectors = embed_texts(texts)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"\n❌ 第 {i} 批 embedding 失败：{exc}", file=sys.stderr)
            sys.exit(1)

        rows = []
        for j, ((src_name, rec), vec) in enumerate(zip(chunk, vectors)):
            rows.append({
                "id": i + j,
                "doc_id": uuid.uuid5(uuid.NAMESPACE_URL, f"{src_name}:{i + j}").hex[:32],
                "text": f"{rec.get('query', '')}\n{rec.get('response', '')}"[:8192],
                "source": src_name,
                "chunk_index": i + j,
                "vector": vec,
            })
        client.insert(collection_name=MILVUS_COLLECTION, data=rows)
        inserted += len(rows)
        done = inserted / len(records)
        elapsed = time.time() - t0
        eta = elapsed / done * (1 - done) if done else 0
        print(f"  {inserted}/{len(records)} ({done:.1%})  已用 {elapsed:.0f}s  预计剩余 {eta:.0f}s")

    client.flush(MILVUS_COLLECTION)
    print(f"\n✅ 建库完成：{inserted} 条 → {MILVUS_COLLECTION}")
    print("   下一步： python eval/run_recall_matrix.py --rounds 2")


if __name__ == "__main__":
    main()
