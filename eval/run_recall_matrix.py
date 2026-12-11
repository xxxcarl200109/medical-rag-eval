# eval/run_recall_matrix.py
# ─────────────────────────────────────────────────────────────
# 召回策略矩阵测试台 —— 命令行入口
#
# 把召回策略拆成「通道 → 融合 → 后处理」三段，自由组合后
# 在同一份语料、同一份题集上对比哪个组合召回更好。
#
# 用法：
#   python eval/run_recall_matrix.py                      # 跑内置预置组合
#   python eval/run_recall_matrix.py --list               # 只列出可用组合
#   python eval/run_recall_matrix.py --rounds 2           # 多轮取均值
#   python eval/run_recall_matrix.py --combos a.yaml b.yaml   # 跑自定义组合
#   python eval/run_recall_matrix.py --only hybrid_rrf,dense_only
#   python eval/run_recall_matrix.py --top-k 5            # 覆盖组合的 top_k
#   python eval/run_recall_matrix.py --out /tmp/recall    # 换输出目录
#
# ⚠️ Milvus Lite 单进程独占 —— 跑之前必须先停掉占用 Milvus 的服务：
#      pkill -f "python app.py"   # 若你有服务在跑 Milvus Lite，先停掉
# ─────────────────────────────────────────────────────────────
import argparse
import asyncio
import os
import socket
import sys
from pathlib import Path
from typing import Dict

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval.recall_matrix.combos import (          # noqa: E402
    load_combo_dir,
    load_combo_file,
    preset_combos,
)
from eval.goldset_compat import (             # noqa: E402
    assert_parsing_sane,
    load_goldset as load_goldset_probe,
)
from eval.recall_matrix.metrics import (         # noqa: E402
    CorpusIndex,
    load_cases,
)
from eval.recall_matrix.runner import (          # noqa: E402
    RecallMatrixRunner,
    RunConfig,
    render_markdown,
    write_csv,
    write_json,
)

DEFAULT_CSV = Path(_REPO_ROOT) / "eval" / "gold_set_v0.3.csv"
DEFAULT_OUT = Path(_REPO_ROOT) / "eval" / "recall_results"
CORPUS_DIR = Path(_REPO_ROOT) / "data"


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def check_service_stopped() -> None:
    """Milvus Lite 单进程独占 —— 服务在跑就会锁库失败（报错很晦涩，提前拦）。"""
    for port in (8103, 8106):
        if port_in_use(port):
            print(f"❌ 端口 {port} 还在监听 —— 占用 Milvus 的服务没停。", file=sys.stderr)
            print("   Milvus Lite 单进程独占，同一个 .db 只能一个进程打开。",
                  file=sys.stderr)
            print("   先停服务再跑：  pkill -f \"python app.py\"", file=sys.stderr)
            sys.exit(2)


def parse_args():
    ap = argparse.ArgumentParser(
        description="召回策略矩阵测试台（自由组合召回策略，对比召回率）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--combos", nargs="*", default=[],
                    help="自定义组合 YAML 文件（可多个）")
    ap.add_argument("--combo-dir", default="",
                    help="自定义组合目录（加载目录下所有 *.yaml）")
    ap.add_argument("--only", default="",
                    help="只跑指定组合（逗号分隔的名字）")
    ap.add_argument("--rounds", type=int, default=1,
                    help="每组合跑几轮取均值（评测有 ±2 题噪声，建议 ≥2）")
    ap.add_argument("--top-k", type=int, default=0,
                    help="覆盖所有组合的 top_k（0 = 用组合自己的设置）")
    ap.add_argument("--csv", default=str(DEFAULT_CSV),
                    help="题集 CSV（默认 eval/gold_set_v0.3.csv；v0.2 也兼容）")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="报告输出目录")
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 道题（0 = 全部）")
    ap.add_argument("--include-refusal", action="store_true",
                    help="把拒答题也算进来（默认排除：它们考的是拦截不是召回）")
    ap.add_argument("--gold-top-n", type=int, default=1,
                    help="自动派生的黄金文档取前 N 行（文档级 GT；默认 1，"
                         "top-3 会把关键词撞词的文档也带进来）")
    ap.add_argument("--no-gold-derive", action="store_true",
                    help="不派生文档级 GT（只算关键词级）")
    ap.add_argument("--list", action="store_true",
                    help="只列出可用组合，不跑")
    return ap.parse_args()


def collect_combos(args):
    combos = []
    if args.combos:
        for p in args.combos:
            combos.extend(load_combo_file(Path(p)))
    if args.combo_dir:
        combos.extend(load_combo_dir(Path(args.combo_dir)))
    if not combos:
        combos = preset_combos()
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        combos = [c for c in combos if c.name in want]
        if not combos:
            print(f"❌ --only {args.only} 没匹配到任何组合", file=sys.stderr)
            sys.exit(2)
    # 同名去重（后出现的覆盖先出现的）
    seen: dict = {}
    for c in combos:
        seen[c.name] = c
    return list(seen.values())


def main():
    args = parse_args()
    combos = collect_combos(args)

    if args.list:
        print(f"\n可用策略组合（{len(combos)} 个）：\n")
        for c in combos:
            src = f"  [{c.source_file}]" if c.source_file else ""
            print(f"  {c.name}")
            print(f"      {c.description}{src}")
            print(f"      {c.signature()}")
        print()
        return 0

    check_service_stopped()

    print("=" * 78)
    print("召回策略矩阵测试台")
    print("=" * 78)

    # ── 题集 ──
    corpus = None
    if not args.no_gold_derive:
        print("加载语料（用于自动派生文档级 ground truth）…")
        corpus = CorpusIndex(CORPUS_DIR)
        print(f"  语料有效行：{len(corpus.rows)}（应等于 Milvus 库条数）")

    _rows_probe = load_goldset_probe(Path(args.csv))
    _probs = assert_parsing_sane(_rows_probe)
    if _probs:
        for _p in _probs:
            print(f"❌ {_p}", file=sys.stderr)
        sys.exit(2)

    cases, warns, calib = load_cases(Path(args.csv), corpus,
                                    gold_top_n=args.gold_top_n,
                                    include_refusal=args.include_refusal)
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        print(f"❌ 题集为空：{args.csv}", file=sys.stderr)
        sys.exit(2)

    # 语料里根本不存在的关键词 → 报告里单列（知识缺口，不是检索问题）
    absent_kws: Dict[str, List[str]] = {}
    for w in warns:
        if w["type"] == "kw_absent_in_corpus":
            for kw in w["detail"]:
                absent_kws.setdefault(kw, []).append(w["qid"])

    ceiling = (sum(c.ceiling for c in cases) / len(cases)) if cases else 0.0
    print(f"题集：{len(cases)} 题 | 关键词级 GT："
          f"{sum(1 for c in cases if c.target_kws)} 题 | 文档级 GT："
          f"{sum(1 for c in cases if c.gold_docs)} 题")
    print(f"召回率天花板：{ceiling:.1%}"
          f"（{len(absent_kws)} 个目标关键词在语料中不存在 —— 任何策略都召不回来）")
    for kw, qids in sorted(absent_kws.items(), key=lambda kv: -len(kv[1])):
        print(f"  ⚠️ 语料缺词：{kw}（{','.join(qids)}）")
    if calib:
        ok = sum(1 for c in calib if c["hit"])
        print(f"文档级 GT 校准（人工 corpus_ref vs 自动派生）：{ok}/{len(calib)} 一致")
        for c in calib:
            mark = "✅" if c["hit"] else "⚠️"
            derived = ", ".join(f"{k[0]}:{k[1]}" for k in c["derived"]) or "（无）"
            print(f"  {mark} {c['qid']} 人工={c['manual'][0]}:{c['manual'][1]} "
                  f"派生={derived}")

    # 派生 GT 的预览（供人工核验，报告里会列出来）
    gold_preview: Dict[str, List[tuple]] = {}
    if corpus is not None:
        lookup = {(r[0], r[1]): r[3] for r in corpus.rows}
        # 人工标过 corpus_ref 的题号（金标集里目前只有 G001）
        manual_qids = {c["qid"] for c in calib}
        for c in cases:
            items = []
            for key in sorted(c.gold_docs):
                txt = lookup.get(key, "")
                items.append((key[0], key[1], txt.split("\n")[0],
                              c.qid in manual_qids))
            if items:
                gold_preview[c.qid] = items

    cfg = RunConfig(
        top_k=args.top_k or None,
        rounds=max(1, args.rounds),
        out_dir=Path(args.out),
        include_refusal=args.include_refusal,
        limit_cases=args.limit,
    )

    runner = RecallMatrixRunner(cfg)
    print("\n初始化 Milvus / embedding / LLM …")
    runner.setup()
    try:
        results = asyncio.run(runner.run_matrix(combos, cases))
    finally:
        runner.close()

    # ── 报告 ──
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / cfg.md_name
    csv_path = out_dir / cfg.csv_name
    json_path = out_dir / "recall_matrix.json"

    md = render_markdown(results, cases, cfg, absent_kws=absent_kws,
                          gold_preview=gold_preview)
    md_path.write_text(md, encoding="utf-8")
    write_csv(results, csv_path)
    write_json(results, json_path)

    print("\n" + "=" * 84)
    print("策略组合总表（按归一化召回率降序）")
    print("=" * 84)
    print(f"{'组合':<26}{'归一化召回':<11}{'原始召回':<10}{'覆盖率':<9}"
          f"{'文档级':<9}{'MRR':<8}{'耗时':<9}{'上下文字数'}")
    print("-" * 84)
    for r in sorted(results, key=lambda x: -x.recall_kw_norm):
        print(f"{r.combo:<26}{r.recall_kw_norm:<11.1%}{r.recall_kw:<10.1%}"
              f"{r.coverage:<9.1%}{r.recall_doc:<9.1%}{r.mrr:<8.3f}"
              f"{r.latency_ms:<8.0f}ms{r.ctx_chars}")
    print("=" * 84)
    print(f"（天花板 {ceiling:.1%} —— 归一化召回率已扣掉语料缺词的部分）")
    best = max(results, key=lambda r: r.recall_kw_norm)
    print(f"\n🏆 归一化召回率最高：{best.combo}（{best.recall_kw_norm:.1%}）")
    print(f"   报告 → {md_path}")
    print(f"   CSV  → {csv_path}")
    print(f"   JSON → {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
