# core/config.py
# ─────────────────────────────────────────────────────────────
# 公开仓库版的配置（从私有项目的 core/config.py 抽出最小依赖面）
#
# 为什么单独有这个文件：
#   原始 eval 代码从项目的 core.config import 4 个符号。那个 config
#   里有 200 行，且读取大量 API Key —— 不能进公开仓库。
#   这里只保留评测真正需要的东西，全部走环境变量，无任何密钥。
#
# 只需要的 4 个符号：
#   MILVUS_LOCAL_URI / MILVUS_LOCAL_ANCIENT_URI / MILVUS_PERF_CONFIG / ANCIENT_BOOKS_CONFIG
# ─────────────────────────────────────────────────────────────
from __future__ import annotations

import os
from pathlib import Path

# ── 数据目录（默认在仓库根下，运行时覆盖）────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent

MILVUS_DB_PATH = REPO_ROOT / "data" / "milvus_agent.db"
ANCIENT_MILVUS_DB_PATH = REPO_ROOT / "data" / "milvus_ancient.db"

MILVUS_LOCAL_URI = os.getenv("MILVUS_LOCAL_URI", str(MILVUS_DB_PATH))
MILVUS_LOCAL_ANCIENT_URI = os.getenv("MILVUS_LOCAL_ANCIENT_URI", str(ANCIENT_MILVUS_DB_PATH))

MILVUS_USER = os.getenv("MILVUS_USER", "")
MILVUS_PASSWD = os.getenv("MILVUS_PASSWD", "")

MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "agent_knowledge")
MILVUS_ANCIENT_COLLECTION = os.getenv("MILVUS_ANCIENT_COLLECTION", "ancient_books_knowledge")

# ── 检索性能配置 ──────────────────────────────────────────────
# ⚠️ fetch_k 与 default_top_k 是两个不同的旋钮，别混：
#    default_top_k —— 最终取几条进 prompt（评测口径的 K）
#    fetch_k       —— 每路（dense / BM25）预取多少条进 RRF 排序池
#
# ⚠️ langchain_milvus 的 _collection_hybrid_search 默认 fetch_k=4，
#    而 similarity_search 不透传该参数 → 不显式传的话每路只预取 4 条。
#    本仓库统一显式传 fetch_k=20（候选池 = 2×20 = 40）。
MILVUS_PERF_CONFIG = {
    "default_top_k": 8,        # ← 评测口径的 K = 8
    "fetch_k": 20,             # 每路预取池
    "rerank_enabled": True,
    "candidate_k": 24,
    "image_gate_min_score": 0.40,
    "reflection_min_relevance": 0.40,
    "rerank_min_score": float(os.getenv("RERANK_MIN_SCORE", "0.40")),
    "safety_enabled": True,
    "safety_emergency_enabled": True,
    "safety_prohibited_enabled": True,
    "metadata_filter_enabled": True,
    "metadata_filter_population": False,
    "max_concurrent_requests": 8,
    "request_timeout_seconds": 90,
    "collection_name": MILVUS_COLLECTION,
    "consistency_level": "Bounded",
    "dense_index_params": {
        "metric_type": "IP",
        "index_type": "IVF_FLAT",
    },
    "sparse_index_params": {
        "metric_type": "BM25",
        "index_type": "SPARSE_INVERTED_INDEX",
        "params": {"drop_ratio_build": 0},
    },
    "dense_search_params": {
        "metric_type": "IP",
        "params": {"nprobe": 10},
    },
    "sparse_search_params": {
        "metric_type": "BM25",
        "params": {"drop_ratio_build": 0},
    },
    "ranker_params": {"k": 60},
    "ranker_type": "rrf",
}

# ── 中医古籍 Collection（与现代医学知识隔离）────────────────────
ANCIENT_BOOKS_CONFIG = {
    "default_top_k": 8,
    "fetch_k": 20,
    "rerank_enabled": True,
    "candidate_k": 24,
    "collection_name": MILVUS_ANCIENT_COLLECTION,
    "consistency_level": "Eventually",
    "dense_index_params": {
        "metric_type": "IP",
        "index_type": "IVF_FLAT",
    },
    "sparse_index_params": {
        "metric_type": "BM25",
        "index_type": "SPARSE_INVERTED_INDEX",
        "params": {"drop_ratio_build": 0},
    },
    "dense_search_params": {
        "metric_type": "IP",
        "params": {"nprobe": 10},
    },
    "sparse_search_params": {
        "metric_type": "BM25",
        "params": {"drop_ratio_build": 0},
    },
    "ranker_params": {"k": 60},
    "ranker_type": "rrf",
}
