"""召回策略矩阵测试台 —— 组件层。

把「召回策略」拆成三段可自由组合的管道：

    通道（channels） → 融合（fusion） → 后处理（post）

通道负责「各取各的候选」，融合负责「合成一个有序列表」，
后处理负责「重排 / 截断 / 过滤」。

为什么自己写融合而不用 Milvus 原生 hybrid_search：
  ① 原生 hybrid_search 的 RRF / Weighted 只能配同一集合的固定两路，
     没法把「古籍库 + 现代库」「多路 dense」混进来；
  ② 实测 BM25 的分数是**负数且无界**（如 -30.66），dense 的 IP 是 0~1，
     直接把两路分数相加会让 BM25 路完全主导 —— 所以融合必须做
     秩归一化（RRF）或通道内 min-max 归一化（weighted）；
  ③ 分通道才能分别统计每路的耗时与贡献。

⚠️ 本模块直接用 pymilvus 原生 API，不用 langchain_milvus 封装：
   实测 langchain_milvus 传单个 search_params 时仍会误走 hybrid 路径
   （报 "weighted merge requires 1 weights, got 2"），
   且 vector_field=["sparse"] 会触发 "unknown field 'vector_1' for create_index"。

⚠️ **过滤参数名在两层不一样**，别混：
   · pymilvus  MilvusClient.search(...)        → `filter="source_type == '药品说明书'"`
   · langchain_milvus similarity_search(...)  → `expr="..."`（传 filter= 会被 **kwargs 静默吞掉）
   本模块用的是 pymilvus 那层，所以写 `filter=`。
"""
from __future__ import annotations

import asyncio
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pymilvus import MilvusClient

from core.config import (
    ANCIENT_BOOKS_CONFIG,
    MILVUS_LOCAL_ANCIENT_URI,
    MILVUS_LOCAL_URI,
    MILVUS_PERF_CONFIG,
)

# 文档标识：(source 文件名, chunk_index 行号) —— 语料行与 Milvus 文档 1:1
DocKey = Tuple[str, int]

DEFAULT_OUTPUT_FIELDS = [
    "text", "doc_id", "source", "chunk_index",
    "source_type", "evidence_level", "applicable_population",
]


@dataclass
class Hit:
    """一条召回结果。"""
    key: DocKey
    text: str
    score: float
    channel: str = ""
    rank: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return str(self.meta.get("doc_id", ""))


@dataclass
class ChannelConfig:
    """一个召回通道的配置。"""
    name: str                    # dense / sparse / multi_query / step_back / cross_corpus
    weight: float = 1.0          # 融合时的权重
    fetch_k: int = 20            # 该通道取多少条候选
    params: Dict[str, Any] = field(default_factory=dict)


# ═════════════════════════════════════════════════════════════
# 查询上下文 —— 一次 query 的共享缓存
# ═════════════════════════════════════════════════════════════
class QueryContext:
    """同一 query 在所有组合 / 所有轮次间共享的中间结果。

    为什么要缓存：
      · embedding 每次调用约 0.1~0.3s，一个组合跑 18 个 query 就是好几秒；
      · multi_query / step_back 要调 LLM 生成改写题，更贵。
    矩阵测试里同一个 query 会被 N 个组合 × M 轮反复用到，
    不缓存的话时间全花在重复请求上（而且会烧 API 额度）。
    """

    def __init__(self, qid: str, question: str):
        self.qid = qid
        self.question = question
        self._vector: Optional[List[float]] = None
        self._rewrites: Optional[List[str]] = None
        self._stepback: Optional[str] = None

    def vector(self, embedder) -> List[float]:
        if self._vector is None:
            self._vector = embedder.embed_query(self.question)
        return self._vector

    async def rewrites(self, llm) -> List[str]:
        """multi_query 用的改写题（LLM 生成，失败时降级为原问题）。

        ⚠️ 必须是 async —— 内部调 LLM 是异步的。
        （之前写成同步方法，把 coroutine 存进了缓存，
          结果 `list(coroutine)` 报 "coroutine object is not iterable"，
          multi_query 通道 18 题全 0 却没有任何明显报错。）
        """
        if self._rewrites is None:
            self._rewrites = await _generate_rewrites(llm, self.question)
        return self._rewrites

    async def stepback(self, llm) -> str:
        """step_back 用的上位问题（失败时降级为原问题）。"""
        if self._stepback is None:
            self._stepback = await _generate_stepback(llm, self.question)
        return self._stepback


# ═════════════════════════════════════════════════════════════
# LLM 辅助（multi_query / step_back）
# ═════════════════════════════════════════════════════════════
_REWRITE_SYS = (
    "你是检索查询改写助手。针对给定问题，生成 3 个语义等价但用词不同的检索查询，"
    "覆盖不同表达方式（口语/术语/症状描述）。只输出 3 行，每行一个查询，不要编号、不要解释。"
)
_REWRITE_USER = "原始问题：{q}\n请生成 3 个改写后的检索查询："

_STEPBACK_SYS = (
    "你擅长把具体问题抽象成上位概念。针对给定的医疗问题，"
    "输出 1 个更宽泛的上位问题（用于先检索宏观知识再定位细节）。"
    "只输出这 1 个问题，不要解释。"
)
_STEPBACK_USER = "原始问题：{q}\n上位问题："


async def _llm_ask(llm, system: str, user: str) -> str:
    if llm is None:
        return ""
    try:
        resp = await llm.chat.completions.create(
            model=llm_model_name(),
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            stream=False,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:      # 改写失败不该让整个矩阵跑挂
        print(f"  ⚠️ LLM 调用失败（降级为原问题）：{type(e).__name__}: {e}")
        return ""


def llm_model_name() -> str:
    from core.model import get_llm_model_name
    return get_llm_model_name(stream=False)


async def _generate_rewrites(llm, question: str) -> List[str]:
    txt = await _llm_ask(llm, _REWRITE_SYS, _REWRITE_USER.format(q=question))
    out = []
    for line in txt.splitlines():
        line = line.strip().lstrip("-·•0123456789.、 ").strip()
        if line and line != question and len(line) > 1:
            out.append(line)
    return out[:3]


async def _generate_stepback(llm, question: str) -> str:
    txt = await _llm_ask(llm, _STEPBACK_SYS, _STEPBACK_USER.format(q=question))
    txt = txt.splitlines()[0].strip() if txt else ""
    return txt if txt else question


# ═════════════════════════════════════════════════════════════
# 通道实现
# ═════════════════════════════════════════════════════════════
class BaseChannel:
    """通道基类。子类只需实现 `_search`。"""

    def __init__(self, cfg: ChannelConfig, client: MilvusClient,
                 collection: str, embedder, llm=None):
        self.cfg = cfg
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.llm = llm

    async def retrieve(self, qctx: QueryContext, expr: str = "") -> List[Hit]:
        return await self._search(qctx, expr)

    async def _search(self, qctx: QueryContext, expr: str) -> List[Hit]:
        raise NotImplementedError


def _hits_from_result(res, channel: str) -> List[Hit]:
    """把 pymilvus 的 SearchResult 转成 Hit 列表。

    ⚠️ pymilvus 3.x 的返回结构：
       res 是 SearchResult（可迭代，每个元素对应一个 query），
       res[0] 是 HybridHits（可迭代，每个元素是 Hit 字典）。
       Hit 字典的键是 'pk' / 'distance' / 'entity'（**不是 'id'**）。
    """
    rows = res[0] if isinstance(res, (list, tuple)) and len(res) else res
    out: List[Hit] = []
    for i, h in enumerate(rows or []):
        ent = h.get("entity") or {}
        src = str(ent.get("source", "") or "")
        cidx = ent.get("chunk_index")
        try:
            cidx = int(cidx)
        except (TypeError, ValueError):
            cidx = -1
        out.append(Hit(
            key=(src, cidx),
            text=str(ent.get("text", "") or ""),
            score=float(h.get("distance", 0.0)),
            channel=channel,
            rank=i + 1,
            meta=dict(ent),
        ))
    return out


class DenseChannel(BaseChannel):
    """稠密向量单路检索（IVF_FLAT + IP）。"""

    async def _search(self, qctx, expr) -> List[Hit]:
        vec = qctx.vector(self.embedder)
        nprobe = int(self.cfg.params.get("nprobe", 10))
        res = self.client.search(
            self.collection, data=[vec], anns_field="dense",
            limit=self.cfg.fetch_k,
            search_params={"metric_type": "IP", "params": {"nprobe": nprobe}},
            filter=expr or "",
            output_fields=DEFAULT_OUTPUT_FIELDS,
        )
        return _hits_from_result(res, self.cfg.name)


class SparseChannel(BaseChannel):
    """BM25 稀疏单路检索（传原始文本给 Milvus 的 BM25 函数）。"""

    async def _search(self, qctx, expr) -> List[Hit]:
        res = self.client.search(
            self.collection, data=[qctx.question], anns_field="sparse",
            limit=self.cfg.fetch_k,
            search_params={"metric_type": "BM25"},
            filter=expr or "",
            output_fields=DEFAULT_OUTPUT_FIELDS,
        )
        return _hits_from_result(res, self.cfg.name)


class MultiQueryChannel(BaseChannel):
    """RAG-Fusion：LLM 生成 N 个改写题，各走 dense，通道内 RRF 融合。

    这是讲义《RAG 精确召回策略》里的 fusion 策略。
    """

    async def _search(self, qctx, expr) -> List[Hit]:
        queries = [qctx.question] + list(await qctx.rewrites(self.llm))
        per = max(5, self.cfg.fetch_k // max(len(queries), 1))
        nprobe = int(self.cfg.params.get("nprobe", 10))

        branches: List[List[Hit]] = []
        for q in queries:
            vec = (self.embedder.embed_query(q) if q != qctx.question
                   else qctx.vector(self.embedder))
            res = self.client.search(
                self.collection, data=[vec], anns_field="dense", limit=per,
                search_params={"metric_type": "IP", "params": {"nprobe": nprobe}},
                filter=expr or "", output_fields=DEFAULT_OUTPUT_FIELDS,
            )
            hits = _hits_from_result(res, self.cfg.name)
            if hits:
                branches.append(hits)

        if not branches:
            return []
        return fuse_rrf(branches, k=60)[: self.cfg.fetch_k]


class StepBackChannel(BaseChannel):
    """step-back：先用上位问题检索宏观知识，再和原问题结果融合。

    讲义 part3 的策略。目的是当用户问得太具体时，先命中大方向。
    """

    async def _search(self, qctx, expr) -> List[Hit]:
        upper = await qctx.stepback(self.llm)
        nprobe = int(self.cfg.params.get("nprobe", 10))
        branches: List[List[Hit]] = []

        for q in (upper, qctx.question):
            vec = (self.embedder.embed_query(q) if q != qctx.question
                   else qctx.vector(self.embedder))
            res = self.client.search(
                self.collection, data=[vec], anns_field="dense",
                limit=max(5, self.cfg.fetch_k // 2),
                search_params={"metric_type": "IP", "params": {"nprobe": nprobe}},
                filter=expr or "", output_fields=DEFAULT_OUTPUT_FIELDS,
            )
            hits = _hits_from_result(res, self.cfg.name)
            if hits:
                branches.append(hits)

        if not branches:
            return []
        return fuse_rrf(branches, k=60)[: self.cfg.fetch_k]


class CrossCorpusChannel(BaseChannel):
    """跨库召回：现代医学库 + 中医古籍库各走 dense，通道内 RRF 融合。

    本项目采用双 Collection 隔离（现代医学 / 古籍），
    这条通道检验「不路由、硬混合」和「先路由再单库搜」的差异。
    """

    def __init__(self, cfg, client, collection, embedder, llm=None,
                 ancient_client: Optional[MilvusClient] = None):
        super().__init__(cfg, client, collection, embedder, llm)
        self.ancient_client = ancient_client

    async def _search(self, qctx, expr) -> List[Hit]:
        vec = qctx.vector(self.embedder)
        nprobe = int(self.cfg.params.get("nprobe", 10))
        branches: List[List[Hit]] = []

        res = self.client.search(
            self.collection, data=[vec], anns_field="dense",
            limit=self.cfg.fetch_k,
            search_params={"metric_type": "IP", "params": {"nprobe": nprobe}},
            filter=expr or "", output_fields=DEFAULT_OUTPUT_FIELDS,
        )
        h = _hits_from_result(res, self.cfg.name)
        if h:
            branches.append(h)

        if self.ancient_client is not None:
            res2 = self.ancient_client.search(
                ANCIENT_BOOKS_CONFIG["collection_name"], data=[vec],
                anns_field="dense", limit=self.cfg.fetch_k,
                search_params={"metric_type": "IP", "params": {"nprobe": nprobe}},
                output_fields=["text", "doc_id", "source", "chunk_index"],
            )
            h2 = _hits_from_result(res2, self.cfg.name)
            if h2:
                branches.append(h2)

        if not branches:
            return []
        return fuse_rrf(branches, k=60)[: self.cfg.fetch_k]


class RandomChannel(BaseChannel):
    """随机基线 —— 用来验证「召回率这个指标本身有没有区分度」。

    如果随机基线的召回率和正经策略差不多，说明指标测不出好坏，
    整套矩阵结论都不可信。IR 评测里的标准做法。
    """

    def __init__(self, cfg, client, collection, embedder, llm=None):
        super().__init__(cfg, client, collection, embedder, llm)
        self._total = 0

    async def _search(self, qctx, expr) -> List[Hit]:
        if not self._total:
            stats = self.client.get_collection_stats(self.collection)
            self._total = int(stats.get("row_count", 0)) or 1
        start = random.randint(0, max(self._total - self.cfg.fetch_k - 1, 0))
        rows = self.client.query(
            self.collection, filter=f'pk >= {start}',
            limit=self.cfg.fetch_k,
            output_fields=DEFAULT_OUTPUT_FIELDS,
        )
        out: List[Hit] = []
        for i, ent in enumerate(rows or []):
            try:
                cidx = int(ent.get("chunk_index", -1))
            except (TypeError, ValueError):
                cidx = -1
            out.append(Hit(
                key=(str(ent.get("source", "") or ""), cidx),
                text=str(ent.get("text", "") or ""),
                score=0.0, channel=self.cfg.name, rank=i + 1,
                meta=dict(ent),
            ))
        return out


CHANNEL_TYPES = {
    "dense": DenseChannel,
    "sparse": SparseChannel,
    "multi_query": MultiQueryChannel,
    "step_back": StepBackChannel,
    "cross_corpus": CrossCorpusChannel,
    "random": RandomChannel,
}


def build_channel(cfg: ChannelConfig, client, collection, embedder, llm=None,
                  ancient_client=None) -> BaseChannel:
    cls = CHANNEL_TYPES.get(cfg.name)
    if cls is None:
        raise ValueError(f"未知通道类型：{cfg.name}（可选：{', '.join(CHANNEL_TYPES)}）")
    if cls is CrossCorpusChannel:
        return cls(cfg, client, collection, embedder, llm, ancient_client)
    return cls(cfg, client, collection, embedder, llm)


# ═════════════════════════════════════════════════════════════
# 融合器
# ═════════════════════════════════════════════════════════════
def fuse_rrf(branches: Sequence[Sequence[Hit]], k: int = 60) -> List[Hit]:
    """Reciprocal Rank Fusion —— 只看排名，不看分数。

    score = Σ 1/(k + rank)。为什么不用原始分数：
    BM25 分数是负数无界，dense 的 IP 是 0~1，量纲完全不同，
    直接加权相加会让某一路完全主导。RRF 天然免疫这个问题。
    """
    acc: Dict[DocKey, Hit] = {}
    scores: Dict[DocKey, float] = {}
    for br in branches:
        for h in br:
            if h.key not in acc:
                acc[h.key] = h
            scores[h.key] = scores.get(h.key, 0.0) + 1.0 / (k + max(h.rank, 1))
    out = sorted(acc.values(), key=lambda h: -scores[h.key])
    for i, h in enumerate(out):
        h.score = round(scores[h.key], 6)
        h.rank = i + 1
    return out


def fuse_weighted(branches: Sequence[Sequence[Hit]],
                  weights: Optional[Sequence[float]] = None) -> List[Hit]:
    """加权求和融合 —— 但必须先做**通道内 min-max 归一化**。

    不归一化直接加权是错的：BM25 可能是 -30 ~ -5，dense 是 0.2 ~ 0.7，
    两者相加时 BM25 路会压倒 dense 路。
    归一化后每路都落在 [0,1]，权重才有可比意义。
    """
    weights = list(weights or [1.0] * len(branches))
    acc: Dict[DocKey, Hit] = {}
    scores: Dict[DocKey, float] = {}

    for br, w in zip(branches, weights):
        if not br:
            continue
        raw = [h.score for h in br]
        lo, hi = min(raw), max(raw)
        span = (hi - lo) or 1.0
        for h in br:
            norm = (h.score - lo) / span
            if h.key not in acc:
                acc[h.key] = h
            scores[h.key] = scores.get(h.key, 0.0) + w * norm

    out = sorted(acc.values(), key=lambda h: -scores[h.key])
    for i, h in enumerate(out):
        h.score = round(scores[h.key], 6)
        h.rank = i + 1
    return out


def fuse_interleave(branches: Sequence[Sequence[Hit]]) -> List[Hit]:
    """轮转交错融合 —— 保证每路都有机会进前列，但完全不用分数。"""
    acc: Dict[DocKey, Hit] = {}
    order: List[DocKey] = []
    queues = [list(br) for br in branches if br]
    maxlen = max((len(q) for q in queues), default=0)
    for i in range(maxlen):
        for q in queues:
            if i < len(q):
                h = q[i]
                if h.key not in acc:
                    acc[h.key] = h
                    order.append(h.key)
    out = [acc[k] for k in order]
    for i, h in enumerate(out):
        h.rank = i + 1
    return out


FUSERS = {
    "rrf": fuse_rrf,
    "weighted": fuse_weighted,
    "interleave": fuse_interleave,
}


def fuse(branches: Sequence[Sequence[Hit]], ftype: str = "rrf",
         k: int = 60, weights: Optional[Sequence[float]] = None) -> List[Hit]:
    fn = FUSERS.get(ftype)
    if fn is None:
        raise ValueError(f"未知融合器：{ftype}（可选：{', '.join(FUSERS)}）")
    if ftype == "rrf":
        return fn(branches, k=k)
    if ftype == "weighted":
        return fn(branches, weights)
    return fn(branches)


# ═════════════════════════════════════════════════════════════
# 后处理
# ═════════════════════════════════════════════════════════════
async def apply_rerank_with_query(hits: List[Hit], query: str, top_n: int,
                                  min_score: float, embedder) -> List[Hit]:
    """带真实 query 的精排（保留文本与元数据）。"""
    if not hits:
        return []
    from langchain_core.documents import Document
    from agents.reranker import EmbeddingReranker

    docs = [Document(page_content=h.text, metadata=h.meta) for h in hits]
    rr = EmbeddingReranker(top_n=top_n, embeddings=embedder, min_score=min_score)
    ranked = await rr.rerank(query, docs)
    out: List[Hit] = []
    for d in ranked:
        src = str(d.metadata.get("source", "") or "")
        try:
            cidx = int(d.metadata.get("chunk_index", -1))
        except (TypeError, ValueError):
            cidx = -1
        out.append(Hit(
            key=(src, cidx),
            text=d.page_content or "",
            score=0.0, channel=hits[0].channel if hits else "", rank=0,
            meta=dict(d.metadata),
        ))
    for i, h in enumerate(out):
        h.rank = i + 1
    return out


def truncate_chars(hits: List[Hit], budget: int) -> List[Hit]:
    """按字符预算截断（模拟进 prompt 的 token 成本）。"""
    if budget <= 0:
        return hits
    out, used = [], 0
    for h in hits:
        remain = budget - used
        if remain <= 0:
            break
        h.text = h.text[:remain]
        used += len(h.text)
        out.append(h)
    return out
