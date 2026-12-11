"""召回策略矩阵测试台 —— 执行器与报告。

跑法：组合 × 题集 × 轮次 → 逐题指标 → 多轮均值 → Markdown/CSV 报告。

⚠️ Milvus Lite 单进程独占：同一个 .db 目录同时只能一个进程打开，
   所以跑这个矩阵**必须先停掉占用 Milvus 的服务**。CLI 会在启动时检查并提示。
"""
from __future__ import annotations

import asyncio
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pymilvus import MilvusClient

from core.config import (
    ANCIENT_BOOKS_CONFIG,
    MILVUS_LOCAL_ANCIENT_URI,
    MILVUS_LOCAL_URI,
    MILVUS_PERF_CONFIG,
)

from .combos import Combo
from .components import (
    Hit,
    QueryContext,
    apply_rerank_with_query,
    build_channel,
    fuse,
    truncate_chars,
)
from .metrics import (
    CaseResult,
    ComboResult,
    QueryCase,
    combine_rounds,
    evaluate_case,
    summarize,
)


@dataclass
class RunConfig:
    top_k: Optional[int] = None        # 覆盖组合里的 top_k
    rounds: int = 1
    gold_top_n: int = 3
    include_refusal: bool = False
    limit_cases: int = 0               # 0 = 全部
    out_dir: Path = Path("eval/recall_results")
    csv_name: str = "recall_matrix.csv"
    md_name: str = "recall_matrix.md"


class RecallMatrixRunner:
    """矩阵执行器。"""

    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.client: Optional[MilvusClient] = None
        self.ancient_client: Optional[MilvusClient] = None
        self.embedder = None
        self.llm = None
        self.collection = MILVUS_PERF_CONFIG["collection_name"]

    # ---------- 资源 ----------
    def setup(self):
        from core.model import ZhipuAIEmbeddings, create_async_llm_client
        self.embedder = ZhipuAIEmbeddings()
        self.llm = create_async_llm_client()
        self.client = MilvusClient(uri=MILVUS_LOCAL_URI)
        self.client.load_collection(self.collection)
        # 古籍库可选 —— 跨库通道才需要；打不开不算致命
        try:
            self.ancient_client = MilvusClient(uri=MILVUS_LOCAL_ANCIENT_URI)
            self.ancient_client.load_collection(ANCIENT_BOOKS_CONFIG["collection_name"])
        except Exception as e:
            print(f"⚠️ 古籍库不可用（跨库通道会被跳过）：{type(e).__name__}: {e}")
            self.ancient_client = None

    def close(self):
        for c in (self.client, self.ancient_client):
            try:
                if c:
                    c.close()
            except Exception:
                pass

    # ---------- 单组合执行 ----------
    async def run_combo(self, combo: Combo, cases: Sequence[QueryCase],
                        qctxs: Dict[str, QueryContext],
                        round_idx: int) -> ComboResult:
        channels = []
        for cc in combo.channels:
            ch = build_channel(cc, self.client, self.collection,
                               self.embedder, self.llm, self.ancient_client)
            channels.append((cc, ch))

        results: List[CaseResult] = []
        ch_latency: Dict[str, float] = {}

        for case in cases:
            qctx = qctxs[case.qid]
            t0 = time.perf_counter()

            branches: List[List[Hit]] = []
            branch_weights: List[float] = []
            for ci, (cc, ch) in enumerate(channels):
                t1 = time.perf_counter()
                try:
                    hits = await ch.retrieve(qctx, combo.filter_expr)
                except Exception as e:
                    print(f"  ⚠️ {combo.name} / {case.qid} / 通道 {cc.name} 失败："
                          f"{type(e).__name__}: {e}")
                    hits = []
                ch_latency[cc.name] = ch_latency.get(cc.name, 0.0) + \
                    (time.perf_counter() - t1) * 1000
                if hits:
                    branches.append(hits)
                    # ⚠️ 权重必须跟着分支走：某个通道返回 0 条时它会被跳过，
                    #    如果权重列表不同步，剩下的分支会拿到别人的权重。
                    branch_weights.append(
                        combo.fusion.weights[ci]
                        if ci < len(combo.fusion.weights)
                        else cc.weight
                    )

            if not branches:
                results.append(evaluate_case(case, [], 0.0))
                continue

            merged = fuse(branches, combo.fusion.type, combo.fusion.k,
                          branch_weights)

            top_k = self.cfg.top_k or combo.top_k
            merged = merged[:top_k]

            if combo.post.rerank.enabled:
                merged = await apply_rerank_with_query(
                    merged, case.question, combo.post.rerank.top_n,
                    combo.post.rerank.min_score, self.embedder)
            merged = truncate_chars(merged, combo.post.truncate_chars)

            latency = (time.perf_counter() - t0) * 1000
            results.append(evaluate_case(case, merged, latency))

        n = max(len(cases), 1)
        ch_latency = {k: round(v / n, 1) for k, v in ch_latency.items()}
        return summarize(combo.name, combo.description, cases, results,
                         rounds=1, channel_latency=ch_latency)

    # ---------- 矩阵执行 ----------
    async def run_matrix(self, combos: Sequence[Combo],
                         cases: Sequence[QueryCase]) -> List[ComboResult]:
        qctxs = {c.qid: QueryContext(c.qid, c.question) for c in cases}
        out: List[ComboResult] = []
        for i, combo in enumerate(combos, 1):
            print(f"\n▶ [{i}/{len(combos)}] {combo.name} —— {combo.description}")
            print(f"    {combo.signature()}")
            rounds: List[ComboResult] = []
            for r in range(self.cfg.rounds):
                cr = await self.run_combo(combo, cases, qctxs, r)
                rounds.append(cr)
                print(f"    第 {r+1}/{self.cfg.rounds} 轮："
                      f"召回率 {cr.recall_kw:.1%} | 覆盖 {cr.coverage:.1%} | "
                      f"文档级 {cr.recall_doc:.1%} | MRR {cr.mrr:.3f} | "
                      f"耗时 {cr.latency_ms:.0f}ms")
            merged = combine_rounds(rounds)
            print(f"    → 均值：召回率 {merged.recall_kw:.1%} | 覆盖 {merged.coverage:.1%} | "
                  f"文档级 {merged.recall_doc:.1%} | MRR {merged.mrr:.3f} | "
                  f"耗时 {merged.latency_ms:.0f}ms")
            out.append(merged)
        return out


# ═════════════════════════════════════════════════════════════
# 报告
# ═════════════════════════════════════════════════════════════
def render_markdown(results: List[ComboResult], cases: Sequence[QueryCase],
                    cfg: RunConfig, title: str = "召回策略矩阵对比",
                    absent_kws: Optional[Dict[str, List[str]]] = None,
                    gold_preview: Optional[Dict[str, List[tuple]]] = None
                    ) -> str:
    """生成 Markdown 报告。"""
    n_cases = len(cases)
    ceiling = round(sum(c.ceiling for c in cases) / len(cases), 4) if cases else 0.0
    lines: List[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"- 题集：{n_cases} 题"
                 f"（金标集 `eval/gold_set_v0.2.csv`，关键词级 ground truth）")
    lines.append(f"- 轮次：{cfg.rounds} 轮取均值"
                 f"（评测有 ±2 题噪声，单轮对比不可信）")
    lines.append(f"- 语料：`{MILVUS_PERF_CONFIG['collection_name']}`"
                 f"（现代医学知识库）")
    lines.append(f"- **召回率天花板：{ceiling:.1%}** —— "
                 f"标注里的目标关键词有一部分在语料中根本不存在（缩写/复合词/知识缺口），"
                 f"任何策略都召不回来。**跨策略对比请看「归一化召回率」列。**")
    lines.append("")

    # ── 主表 ──
    lines.append("## 一、策略组合总表（按归一化召回率降序）")
    lines.append("")
    lines.append("| # | 组合 | 归一化召回率 | 原始召回率 | 覆盖率 | 文档级召回 | 命中黄金文档 | MRR | 平均耗时 | p95 | 平均上下文字数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(sorted(results, key=lambda x: -x.recall_kw_norm), 1):
        lines.append(
            f"| {i} | `{r.combo}` | **{r.recall_kw_norm:.1%}** | {r.recall_kw:.1%} | "
            f"{r.coverage:.1%} | {r.recall_doc:.1%} | {r.hit_doc:.1%} | {r.mrr:.3f} | "
            f"{r.latency_ms:.0f}ms | {r.latency_p95:.0f}ms | {r.ctx_chars} |"
        )
    lines.append("")
    lines.append("> **归一化召回率** = 命中的关键词数 ÷ *语料中真实存在的*关键词数。")
    lines.append("> **原始召回率** = 命中的关键词数 ÷ 全部目标关键词数（含语料里没有的），"
                 "所以有一个固定的天花板。")
    lines.append("")

    # ── 策略签名 ──
    lines.append("## 二、各组合的策略签名")
    lines.append("")
    lines.append("| 组合 | 说明 |")
    lines.append("|---|---|")
    for r in results:
        lines.append(f"| `{r.combo}` | {r.description} |")
    lines.append("")

    # ── 逐题对比（Top3 组合）──
    top3 = sorted(results, key=lambda x: -x.recall_kw_norm)[:3]
    if top3:
        lines.append("## 三、逐题对比（前三名）")
        lines.append("")
        head = " | ".join(f"`{r.combo}`" for r in top3)
        lines.append(f"| 题号 | {head} |")
        lines.append("|" + "---|" * (len(top3) + 1))
        for c in cases:
            cells = []
            for r in top3:
                cr = r.per_case.get(c.qid)
                if not cr:
                    cells.append("-")
                    continue
                mark = "✅" if cr.hit_any else "❌"
                cells.append(f"{cr.hit_kw}/{cr.n_kw_present} {mark}")
            lines.append(f"| {c.qid} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("> 单元格是「命中关键词数 / 语料中存在的关键词数」，"
                     "❌ 表示一个都没命中。")
        lines.append("")

    # ── 按题型分层（v0.3 question_type）──
    types = sorted({getattr(c, "question_type", "") for c in cases
                    if getattr(c, "question_type", "")})
    if types:
        lines.append("## 三之二、按题型分层（v0.3 question_type）")
        lines.append("")
        lines.append("> 总表的单一数字会掩盖题型差异 —— "
                     "药名类问题 BM25 占优，指南/检验类则不然。")
        lines.append("")
        head = " | ".join(f"`{r.combo}`" for r in top3)
        lines.append(f"| 题型 | 题数 | {head} |")
        lines.append("|" + "---|" * (len(top3) + 2))
        for qt in types:
            sub = [c for c in cases if getattr(c, "question_type", "") == qt]
            cells = []
            for r in top3:
                vals = [r.per_case[c.qid].recall_kw_norm for c in sub
                        if c.qid in r.per_case]
                cells.append(f"{sum(vals)/len(vals):.1%}" if vals else "-")
            lines.append(f"| {qt} | {len(sub)} | " + " | ".join(cells) + " |")
        lines.append("")

    # ── 关键词盲区 ──
    lines.append("## 四、关键词盲区")
    lines.append("")
    if absent_kws:
        lines.append("### 4.1 语料里根本不存在的关键词（知识库缺口 / 标注用词不一致）")
        lines.append("")
        lines.append("| 关键词 | 涉及题号 | 性质 |")
        lines.append("|---|---|---|")
        for kw, qids in sorted(absent_kws.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"| `{kw}` | {', '.join(qids)} | 任何策略都召不回来 |")
        lines.append("")
        lines.append("> 这类是**标注与语料的用词不一致**（如 `STEMI` vs「ST段抬高」）"
                     "或**知识库真缺口**（如「采信」「生效日期」）。")
        lines.append("> 检索策略无解，要改标注或补语料。")
        lines.append("")

    counter: Dict[str, int] = {}
    for r in results:
        for kw, n in r.missed_kw_counter.items():
            counter[kw] = counter.get(kw, 0) + n
    total = len(results)
    # ⚠️ 排除 4.1 的语料缺词 —— 那些不是检索问题，列在这里会重复且误导
    absent_set = set(absent_kws or {})
    blind = {k: v for k, v in counter.items()
             if v == total and k not in absent_set}
    lines.append("### 4.2 语料里有、但所有组合都没召回的关键词（检索能力缺口）")
    lines.append("")
    if blind:
        lines.append("| 关键词 | 漏召回的组合数 |")
        lines.append("|---|---|")
        for kw, n in sorted(blind.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{kw}` | {n}/{total} |")
        lines.append("")
        lines.append("> 这些关键词**语料里是有的**，但没有任何一个组合把它们召回来 —— "
                     "这才是真正的检索能力缺口。")
    else:
        lines.append("（无 —— 语料里存在的每个关键词，至少被一个组合召回过）")
    lines.append("")

    # ── 耗时分解 ──
    lines.append("## 五、各通道平均耗时（毫秒）")
    lines.append("")
    ch_names: List[str] = []
    for r in results:
        for ch in r.channel_latency:
            if ch not in ch_names:
                ch_names.append(ch)
    lines.append("| 组合 | " + " | ".join(ch_names) + " | 端到端 |")
    lines.append("|" + "---|" * (len(ch_names) + 2))
    for r in results:
        cells = [f"{r.channel_latency.get(ch, 0):.0f}" for ch in ch_names]
        lines.append(f"| `{r.combo}` | " + " | ".join(cells) +
                     f" | {r.latency_ms:.0f}ms |")
    lines.append("")

    # ── 派生 GT 人工核验清单 ──
    if gold_preview:
        lines.append("## 六、文档级 GT 派生结果（供人工核验）")
        lines.append("")
        lines.append("> 文档级 GT 是**自动派生**的（关键词 + 问题词面重叠），"
                     "**未经人工核验**。下面每行是派生的黄金文档 —— "
                     "一眼扫过去就知道派生得准不准。")
        lines.append("> 派生错的题，它的「文档级召回率」没有参考意义，"
                     "但「关键词召回率」不受影响。")
        lines.append("")
        lines.append("| 题号 | 派生的黄金文档 | 来源 |")
        lines.append("|---|---|---|")
        for qid, items in gold_preview.items():
            doc_txt = "<br>".join(
                f"`{f}:{i}` {t[:52]}" for f, i, t, _m in items)
            # 来源：人工标的 corpus_ref 优先，其余是自动派生（未核验）
            manual = any(m for *_x, m in items)
            src = "✅ 人工标注" if manual else "⚠️ 自动派生"
            lines.append(f"| {qid} | {doc_txt} | {src} |")
        lines.append("")
    return "\n".join(lines)


def write_csv(results: List[ComboResult], path: Path) -> Path:
    """写 CSV（给 Excel / pandas 用）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["combo", "description", "rounds", "n_cases", "recall_kw_norm",
              "recall_kw", "ceiling", "coverage", "mrr", "recall_doc",
              "hit_doc", "latency_ms", "latency_p95", "ctx_chars", "n_docs",
              "recall_kw_std"]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({
                "combo": r.combo, "description": r.description,
                "rounds": r.rounds, "n_cases": r.n_cases,
                "recall_kw_norm": f"{r.recall_kw_norm:.4f}",
                "recall_kw": f"{r.recall_kw:.4f}", "ceiling": f"{r.ceiling:.4f}",
                "coverage": f"{r.coverage:.4f}", "mrr": f"{r.mrr:.4f}",
                "recall_doc": f"{r.recall_doc:.4f}",
                "hit_doc": f"{r.hit_doc:.4f}", "latency_ms": r.latency_ms,
                "latency_p95": r.latency_p95, "ctx_chars": r.ctx_chars,
                "n_docs": r.n_docs, "recall_kw_std": f"{r.recall_kw_std:.4f}",
            })
    return path


def write_json(results: List[ComboResult], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for r in results:
        d = {
            "combo": r.combo, "description": r.description, "rounds": r.rounds,
            "n_cases": r.n_cases, "recall_kw": r.recall_kw,
            "recall_kw_norm": r.recall_kw_norm, "ceiling": r.ceiling,
            "coverage": r.coverage, "mrr": r.mrr,
            "recall_doc": r.recall_doc, "hit_doc": r.hit_doc,
            "latency_ms": r.latency_ms, "latency_p95": r.latency_p95,
            "ctx_chars": r.ctx_chars, "recall_kw_std": r.recall_kw_std,
            "channel_latency": r.channel_latency,
            "per_case": {
                qid: {"recall_kw": c.recall_kw,
                      "recall_kw_norm": c.recall_kw_norm,
                      "ceiling": c.ceiling,
                      "hit_kw": c.hit_kw,
                      "n_kw": c.n_kw, "n_kw_present": c.n_kw_present,
                      "hit_any": c.hit_any,
                      "first_hit_rank": c.first_hit_rank,
                      "recall_doc": c.recall_doc, "hit_doc": c.hit_doc,
                      "latency_ms": round(c.latency_ms, 1),
                      "ctx_chars": c.ctx_chars,
                      "hit_kws": c.hit_kws, "missed_kws": c.missed_kws}
                for qid, c in r.per_case.items()
            },
        }
        payload.append(d)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path
