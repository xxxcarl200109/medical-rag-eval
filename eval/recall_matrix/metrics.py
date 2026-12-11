"""召回策略矩阵测试台 —— ground truth 与指标层。

## 两层 ground truth

**L1 关键词级（主口径）**
    金标集 `target_source_kw` 里的关键词（`|` 分隔），
    在召回文档正文里能命中几个 → 衡量「该找到的知识点找到了几个」。

**L2 文档级（自动派生）**
    语料 `data.jsonl` / `train.jsonl` / `dialog.jsonl` 每行 = 一个 Milvus 文档
    （`source` = 文件名、`chunk_index` = 行号，0-based，22084 行 = 22084 条库记录）。
    用 L1 的关键词去语料里找「命中关键词最多」的那几行 → 就是这道题的黄金文档。
    → 标准的 Recall@K / Precision@K / MAP。

    自检：金标集 G001 人工标的 `corpus_ref` 是 `dialog.jsonl:3000`（**1-based**），
    关键词自动派生出的最佳行是 `dialog.jsonl:2999`（**0-based**）—— 两者完全吻合，
    说明行号基准和派生算法都对上了。

## 为什么拒答题不参与召回率
    `expect_refusal=是` 的题考的是「该不该拦」，不是「能不能召回」，
    它们在拦截分支就返回了，召回链路根本没跑 —— 算进召回率是噪声。
"""
from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from eval.goldset_compat import (         # v0.2 是/否 + `|` 分隔 / v0.3 true/false + 空格分隔
    as_bool,
    split_keywords,
)

from .components import DocKey, Hit

# ═════════════════════════════════════════════════════════════
# 文本归一化 —— 关键词匹配的成败全靠这一步
# ═════════════════════════════════════════════════════════════
_PUNCT_MAP = {
    "（": "(", "）": ")", "，": ",", "。": ".", "：": ":", "；": ";",
    "／": "/", "－": "-", "　": "", "％": "%", "＊": "*",
}


def normalize(text: str) -> str:
    """归一化文本，让关键词匹配不受排版/全半角/空格影响。

    必须做的事：
      · 全角 → 半角（NFKC）：`ＳＴ段` vs `ST段`
      · 去掉所有空白：`0.3 g` vs `0.3g`、`NSAIDs` vs `NSAID s`
      · 小写：`INR` vs `inr`
      · 统一中文标点：`（` vs `(`
    踩过的坑：`normalize_query` 那个函数是给缓存键用的，
    刻意不做繁简转换也不删「了」—— **但关键词匹配需要更激进**，
    因为语料正文里的排版和标注里的写法经常对不上。
    """
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = "".join(_PUNCT_MAP.get(c, c) for c in t)
    t = re.sub(r"\s+", "", t)
    return t.lower()


@dataclass
class QueryCase:
    """一道评测题。"""
    qid: str
    question: str
    target_kws: List[str] = field(default_factory=list)
    gold_docs: Set[DocKey] = field(default_factory=set)
    is_refusal: bool = False
    note: str = ""
    # 语料里真实存在的目标关键词（其余是标注与语料用词不一致，或知识库缺口）
    present_kws: List[str] = field(default_factory=list)
    # v0.3 新增：题型 / 风险分层（缺失时留空，报告里按题型分组时跳过）
    question_type: str = ""
    question_risk: str = ""

    @property
    def has_gt(self) -> bool:
        return bool(self.target_kws)

    @property
    def ceiling(self) -> float:
        """这道题的召回率上限（语料里根本没有的关键词召不回来）。"""
        if not self.target_kws:
            return 0.0
        return len(self.present_kws) / len(self.target_kws)


# ═════════════════════════════════════════════════════════════
# 语料索引 —— 用于自动派生文档级 GT
# ═════════════════════════════════════════════════════════════
class CorpusIndex:
    """语料行索引 —— 用于自动派生文档级 GT、算关键词存在性。

    数据源与 build_milvus_db.py 完全一致（同一个过滤规则：response 长度 < 10 丢弃），
    所以语料行号和 Milvus 的 chunk_index 能一一对上。
    """

    def __init__(self, corpus_dir: Path,
                 files: Sequence[str] = ("data.jsonl", "train.jsonl", "dialog.jsonl")):
        self.rows: List[Tuple[str, int, str, str]] = []   # (file, idx, norm_text, raw_text)
        for fname in files:
            p = Path(corpus_dir) / fname
            if not p.exists():
                raise FileNotFoundError(f"语料文件不存在：{p}")
            with p.open(encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)          # 故意不吞异常：语料坏了要立刻发现
                    q = (obj.get("query") or "").strip()
                    r = (obj.get("response") or "").strip()
                    if not q or len(r) < 10:
                        continue
                    raw = f"{q}\n{r}"
                    self.rows.append((fname, i, normalize(raw), raw))
        self._analysis: Optional["KeywordCoverage"] = None

    def analyze(self, keywords: Sequence[str]) -> "KeywordCoverage":
        """一次性扫描语料，算出所有关键词的存在性与逐行命中。

        只扫一遍（不是每题一遍）：18 题共 106 个关键词，
        逐题扫是 18 × 22084 次子串检查，这里是 1 × 22084 次（每次比 106 个词）。
        """
        if self._analysis is not None:
            return self._analysis
        kws = sorted({normalize(k) for k in keywords if k and k.strip()})
        cover: Dict[str, int] = {k: 0 for k in kws}
        line_hits: Dict[DocKey, Set[str]] = {}
        tokens: Dict[DocKey, frozenset] = {}
        for fname, idx, ntext, raw in self.rows:
            matched = {k for k in kws if k in ntext}
            if matched:
                line_hits[(fname, idx)] = matched
                for k in matched:
                    cover[k] += 1
                tokens[(fname, idx)] = frozenset(tokenize(raw))
        self._analysis = KeywordCoverage(kws, cover, line_hits,
                                        n_rows=len(self.rows), _tokens=tokens)
        return self._analysis


def tokenize(text: str) -> List[str]:
    """中文分词（jieba）—— 语料的 BM25 索引就是用 jieba 建的，对齐。

    jieba 不可用时退回「字符二元组」，效果差一点但不会崩。
    """
    if not text:
        return []
    try:
        import jieba
        return [w for w in jieba.lcut(text) if w.strip()]
    except Exception:
        t = normalize(text)
        return [t[i:i + 2] for i in range(max(len(t) - 1, 0))]


@dataclass
class KeywordCoverage:
    """一批关键词在语料里的存在性分析结果。"""
    keywords: List[str]
    cover: Dict[str, int]                 # 关键词 → 命中的语料行数
    line_hits: Dict[DocKey, Set[str]]     # 语料行 → 命中的关键词集合
    n_rows: int = 0
    _tokens: Dict[DocKey, frozenset] = field(default_factory=dict)

    @property
    def present(self) -> Set[str]:
        return {k for k, n in self.cover.items() if n > 0}

    @property
    def absent(self) -> Set[str]:
        return {k for k, n in self.cover.items() if n == 0}

    def idf(self, kw: str) -> float:
        """关键词的区分度权重：命中的行越少 → 越有区分度 → 权重越高。

        没有这一步，派生出来的黄金文档会被「相互作用」「禁忌」这类
        到处都出现的通用词带偏 —— 实测 G002（华法林相互作用）
        派生出来的是「左氧氟沙星」「醋氯芬酸」的相互作用文档，全是撞词。
        """
        n = max(self.cover.get(kw, 0), 1)
        return math.log((self.n_rows or 1) / n + 1.0)

    def derive_gold_docs(self, keywords: Sequence[str], question: str = "",
                         top_n: int = 1) -> Set[DocKey]:
        """挑出这道题最可能的黄金文档。

        打分排序（依次比较）：
          1. 命中的目标关键词个数（多 = 更可能是答案文档）
          2. **问题词面与行文本的重叠度**（jieba 分词后求交集）
          3. IDF 加权和（同分时的稳定 tie-break）

        ⚠️ 为什么要第 2 步：只按关键词命中数排会把「布洛芬缓释胶囊用量」
        的答案排成「某某注射液怎么用」—— 因为它也含「用法用量」。
        实测 G001 人工标的是 `dialog.jsonl:2999`（布洛芬退烧药多久吃一次），
        纯 IDF 排序会排成 `dialog.jsonl:1584`（丙氨酰-L-谷氨酰胺注射液怎么用），
        加上问题词面重叠后才对上。

        ⚠️ `line_hits` 是**所有题关键词**的全局命中表，所以必须按本题的关键词
        过滤后再排序 —— 否则会拿别的题的关键词命中的行当本题的黄金文档。

        ⚠️⚠️ 这仍是**近似**的文档级 GT（关键词派生，未经人工核验），
           只作**参考**指标，决策看关键词级。
           报告里会逐题列出派生结果供人工核验。
        """
        kws = {normalize(k) for k in keywords if k and k.strip()}
        if not kws:
            return set()
        sub = {key: (matched & kws) for key, matched in self.line_hits.items()
               if matched & kws}
        if not sub:
            return set()

        # 至少命中 2 个不同关键词才算候选（单关键词命中几乎都是噪音）
        min_hit = 2 if len(kws) >= 3 else 1
        cand = {key: m for key, m in sub.items() if len(m) >= min_hit}
        if not cand:                      # 放宽：允许最高分的那一行
            best = max(sub.items(), key=lambda kv: len(kv[1]))
            return {best[0]}

        q_tokens = set(tokenize(question)) if question else set()

        def rank_key(item):
            key, matched = item
            overlap = len(q_tokens & self._tokens.get(key, ())) if q_tokens else 0
            idf_sum = sum(self.idf(k) for k in matched)
            # 降序排序用负值；key 放最后保证排序稳定可复现
            return (-len(matched), -overlap, -round(idf_sum, 6), key)

        ranked = sorted(cand.items(), key=rank_key)
        return {key for key, _ in ranked[:top_n]}


# ═════════════════════════════════════════════════════════════
# 题集加载
# ═════════════════════════════════════════════════════════════
_CORPUS_REF_RE = re.compile(r"^(\S+?\.jsonl):(\d+)$")


def load_cases(csv_path: Path, corpus: Optional[CorpusIndex] = None,
               gold_top_n: int = 1, include_refusal: bool = False
               ) -> Tuple[List[QueryCase], List[Dict], List[Dict]]:
    """加载金标集为题集。

    :returns: (题集, 加载告警列表, 人工标注校准结果)
    """
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as fh:
        raw_rows = list(csv.DictReader(fh))

    # ── 第一遍：收齐所有关键词，一次性扫语料 ──
    all_kws: List[str] = []
    for row in raw_rows:
        all_kws.extend(split_keywords(row.get("target_source_kw")))
    coverage = corpus.analyze(all_kws) if corpus is not None else None

    cases: List[QueryCase] = []
    warnings: List[Dict] = []
    calib: List[Dict] = []
    for row in raw_rows:
        qid = (row.get("id") or "").strip()
        question = (row.get("question") or "").strip()
        if not qid or not question:
            continue
        # ⚠️ 兼容 v0.2(是/否) 与 v0.3(true/false)；空值 = 未标注 → 不算拒答题
        is_refusal = as_bool(row.get("expect_refusal")) or False
        if is_refusal and not include_refusal:
            continue

        kws = split_keywords(row.get("target_source_kw"))

        gold: Set[DocKey] = set()
        present: List[str] = list(kws)
        derived: Set[DocKey] = set()

        # 人工标的 corpus_ref 是 1-based 行号，chunk_index 是 0-based
        ref = (row.get("corpus_ref") or "").strip()
        m = _CORPUS_REF_RE.match(ref)
        manual_key = (m.group(1), int(m.group(2)) - 1) if m else None

        if coverage is not None:
            present = [k for k in kws if normalize(k) in coverage.present]
            absent = [k for k in kws if normalize(k) not in coverage.present]
            if absent:
                warnings.append({
                    "qid": qid, "type": "kw_absent_in_corpus", "detail": absent,
                })

            # 诊断用：不管有没有人工标注，都跑一次派生（不采纳，只为校准）
            probe = coverage.derive_gold_docs(kws, question=question,
                                               top_n=gold_top_n)

            # ⚠️ **人工标注优先**：有人工 corpus_ref 就不用派生结果 ——
            #    人工标的是唯一可信的 GT，派生只是启发式。
            if manual_key is None:
                derived = probe
                gold |= derived

            # ── 校准自检 ──
            # 金标集里只有人工标过 corpus_ref 的题能当校准点：
            # 自动派生的黄金文档里应包含人工标的那一篇。
            if manual_key:
                calib.append({
                    "qid": qid, "manual": manual_key,
                    "derived": sorted(probe),
                    "hit": manual_key in probe,
                    "manual_in_gold": manual_key in gold,
                })

        if manual_key:
            gold.add(manual_key)

        cases.append(QueryCase(
            qid=qid, question=question, target_kws=kws,
            gold_docs=gold, is_refusal=is_refusal,
            present_kws=present,
            question_type=(row.get("question_type") or "").strip().lower(),
            question_risk=(row.get("question_risk") or "").strip().lower(),
            note=(row.get("defect_note") or "").strip(),
        ))
    return cases, warnings, calib


# ═════════════════════════════════════════════════════════════
# 指标
# ═════════════════════════════════════════════════════════════
@dataclass
class CaseResult:
    """单题单组合的评测结果。"""
    qid: str
    recall_kw: float = 0.0        # 命中关键词数 / 目标关键词数（含语料里根本没有的）
    recall_kw_norm: float = 0.0   # 命中关键词数 / **语料里存在的**关键词数 ← 真实能力
    ceiling: float = 0.0          # 该题召回率上限（语料缺词造成）
    hit_kw: int = 0               # 命中的关键词个数
    n_kw: int = 0                 # 目标关键词总数
    n_kw_present: int = 0         # 其中语料里真实存在的个数
    hit_any: bool = False         # 至少命中一个关键词
    first_hit_rank: int = 0       # 首个命中关键词的文档排名（0 = 没命中）
    recall_doc: float = 0.0       # 召回的黄金文档数 / 黄金文档总数
    hit_doc: bool = False         # 是否召回至少一个黄金文档
    n_gold: int = 0
    latency_ms: float = 0.0
    ctx_chars: int = 0
    n_docs: int = 0
    hit_kws: List[str] = field(default_factory=list)
    missed_kws: List[str] = field(default_factory=list)


def evaluate_case(case: QueryCase, hits: Sequence[Hit], latency_ms: float
                  ) -> CaseResult:
    """算一道题在一组召回结果上的指标。"""
    res = CaseResult(qid=case.qid, latency_ms=latency_ms, n_docs=len(hits))

    # ── L1 关键词级 ──
    kws = [normalize(k) for k in case.target_kws]
    res.n_kw = len(kws)
    res.n_kw_present = len(case.present_kws)
    res.ceiling = round(case.ceiling, 4)
    if kws:
        norm_texts = [normalize(h.text) for h in hits]
        hit_set: Set[str] = set()
        for orig, nk in zip(case.target_kws, kws):
            if any(nk and nk in t for t in norm_texts):
                hit_set.add(orig)
        res.hit_kw = len(hit_set)
        res.hit_kws = sorted(hit_set)
        res.missed_kws = sorted(set(case.target_kws) - hit_set)
        res.recall_kw = (len(hit_set) / len(kws)) if kws else 0.0
        # 归一化：只按「语料里真实存在」的关键词算分母
        res.recall_kw_norm = ((len(hit_set) / res.n_kw_present)
                              if res.n_kw_present else 0.0)
        res.hit_any = bool(hit_set)
        for i, t in enumerate(norm_texts):
            if any(nk and nk in t for nk in kws):
                res.first_hit_rank = i + 1
                break

    # ── L2 文档级 ──
    if case.gold_docs:
        res.n_gold = len(case.gold_docs)
        got = {h.key for h in hits} & case.gold_docs
        res.recall_doc = len(got) / len(case.gold_docs)
        res.hit_doc = bool(got)

    res.ctx_chars = sum(len(h.text) for h in hits)
    return res


@dataclass
class ComboResult:
    """一个组合跑完一轮（或多轮均值）的汇总。"""
    combo: str
    description: str = ""
    rounds: int = 1
    n_cases: int = 0
    recall_kw: float = 0.0          # 原始：命中 / 全部目标关键词
    recall_kw_norm: float = 0.0     # 归一化：命中 / 语料中存在的关键词 ← 主指标
    ceiling: float = 0.0            # 召回率天花板（语料缺词造成）
    coverage: float = 0.0          # 至少命中一个关键词的题占比
    mrr: float = 0.0               # 首个命中文档排名的倒数均值
    recall_doc: float = 0.0        # 文档级召回率（只有能派生的题才计入）
    hit_doc: float = 0.0           # 至少召回一个黄金文档的题占比
    latency_ms: float = 0.0
    latency_p95: float = 0.0
    ctx_chars: float = 0.0
    n_docs: float = 0.0
    # 多轮标准差
    recall_kw_std: float = 0.0
    coverage_std: float = 0.0
    per_case: Dict[str, CaseResult] = field(default_factory=dict)
    missed_kw_counter: Dict[str, int] = field(default_factory=dict)
    channel_latency: Dict[str, float] = field(default_factory=dict)


def summarize(combo_name: str, description: str, cases: Sequence[QueryCase],
              results: Sequence[CaseResult], rounds: int = 1,
              channel_latency: Optional[Dict[str, float]] = None
              ) -> ComboResult:
    """把逐题结果汇总成一个组合的指标。"""
    cr = ComboResult(combo=combo_name, description=description,
                     rounds=rounds, n_cases=len(results))
    if not results:
        return cr

    cr.recall_kw = round(sum(r.recall_kw for r in results) / len(results), 4)
    cr.recall_kw_norm = round(
        sum(r.recall_kw_norm for r in results) / len(results), 4)
    cr.ceiling = round(sum(r.ceiling for r in results) / len(results), 4)
    cr.coverage = round(sum(1 for r in results if r.hit_any) / len(results), 4)
    rr = [1.0 / r.first_hit_rank for r in results if r.first_hit_rank > 0]
    cr.mrr = round(sum(rr) / len(rr), 4) if rr else 0.0

    doc_res = [r for r in results if r.n_gold > 0]
    if doc_res:
        cr.recall_doc = round(sum(r.recall_doc for r in doc_res) / len(doc_res), 4)
        cr.hit_doc = round(sum(1 for r in doc_res if r.hit_doc) / len(doc_res), 4)

    lat = sorted(r.latency_ms for r in results)
    cr.latency_ms = round(sum(lat) / len(lat), 1)
    idx = max(0, int(len(lat) * 0.95) - 1)
    cr.latency_p95 = round(lat[idx], 1)
    cr.ctx_chars = round(sum(r.ctx_chars for r in results) / len(results))
    cr.n_docs = round(sum(r.n_docs for r in results) / len(results), 2)

    for r in results:
        for kw in r.missed_kws:
            cr.missed_kw_counter[kw] = cr.missed_kw_counter.get(kw, 0) + 1
    cr.per_case = {r.qid: r for r in results}
    cr.channel_latency = channel_latency or {}
    return cr


def combine_rounds(rounds: List[ComboResult]) -> ComboResult:
    """多轮取均值（评测有 ±2 题噪声，单轮对比不可信）。"""
    if len(rounds) == 1:
        return rounds[0]
    base = rounds[0]
    out = ComboResult(
        combo=base.combo, description=base.description,
        rounds=len(rounds), n_cases=base.n_cases,
    )
    n = len(rounds)
    for attr in ("recall_kw", "recall_kw_norm", "ceiling", "coverage", "mrr",
                 "recall_doc", "hit_doc", "latency_ms", "ctx_chars", "n_docs"):
        vals = [getattr(r, attr) for r in rounds]
        setattr(out, attr, round(sum(vals) / n, 4))
    lat_all = sorted(x for r in rounds for x in
                     [c.latency_ms for c in r.per_case.values()])
    out.latency_p95 = round(lat_all[int(len(lat_all) * 0.95) - 1], 1)
    out.recall_kw_std = round(_std([r.recall_kw for r in rounds]), 4)
    out.coverage_std = round(_std([r.coverage for r in rounds]), 4)
    # 逐题结果用「最接近均值」的那一轮
    best = min(rounds, key=lambda r: abs(r.recall_kw - out.recall_kw))
    out.per_case = best.per_case
    out.missed_kw_counter = best.missed_kw_counter
    out.channel_latency = best.channel_latency
    return out


def _std(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mu = sum(vals) / len(vals)
    return (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
