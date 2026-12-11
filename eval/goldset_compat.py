# eval/goldset_compat.py
# ─────────────────────────────────────────────────────────────
# 金标集格式兼容层
#
# 为什么需要它：v0.3 把三个字段的值域/写法改了，而 v0.2 还在用。
#
#   字段              v0.2              v0.3              风险
#   ─────────────────────────────────────────────────────────────
#   expect_refusal    是 / 否           true / false      值域变了 → 拒答题全部失效
#   剂量约束字段名    has_dosage_...    has_dose_...      字段改名 → 读到空值
#   剂量约束值域      是 / 否           true / false      值域变了
#   target_source_kw  用 | 分隔         用空格分隔        分隔符变了 → 整串当一个词
#   evidence_level    高 / 低           high / low        值域变了
#   question_type     （无）            drug/guide/lab    新增
#   question_risk     （无）            high/medium/low   新增
#
# ⚠️ 最阴险的是「空字符串」：
#    v0.3 只填了 9 题，其余 13 题的新字段是空串。
#    如果把空串当成 False，13 道题会被静默误判成「不该拒答 / 无剂量约束」，
#    而且**不报任何错** —— 拒答正确率会变成假的。
#    所以 as_bool 对空串返回 None（= 未标注），由调用方决定怎么算。
#
# 用法：
#   from eval.goldset_compat import as_bool, split_keywords, load_goldset
# ─────────────────────────────────────────────────────────────
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

# 中文真值 → bool
_TRUE_SET = {"是", "true", "True", "TRUE", "1", "yes", "Yes", "Y", "y", "t", "T"}
_FALSE_SET = {"否", "false", "False", "FALSE", "0", "no", "No", "N", "n", "f", "F"}

# 证据等级：中文 ↔ 英文
_EVIDENCE_MAP = {
    "高": "high", "中": "medium", "低": "low",
    "high": "high", "medium": "medium", "low": "low",
    "HIGH": "high", "MEDIUM": "medium", "LOW": "low",
    "未知": "unknown", "未标注": "unknown",
}


def as_bool(v: Any) -> Optional[bool]:
    """把 '是'/'否'/'true'/'false'/'' 统一成 True / False / **None(未标注)**。

    ⚠️ 返回 None 而不是 False —— 空值是「没标」，不是「标成否」。
    """
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    if s in _TRUE_SET:
        return True
    if s in _FALSE_SET:
        return False
    return None


def split_keywords(v: Any) -> List[str]:
    """拆 target_source_kw —— 同时支持 `|` 分隔（v0.2）和空格分隔（v0.3）。

    规则：含 `|` 就按 `|` 切；否则按空白切。
    两版混用时也安全（`|` 优先）。
    ⚠️ 已经拆好的 list 直接透传 —— 避免「list → str → 再切」把
       ['布洛芬', '缓释胶囊'] 变成 "['布洛芬'," '缓释胶囊']" 这种垃圾。
    """
    if isinstance(v, (list, tuple)):
        return [str(p).strip() for p in v if str(p).strip()]
    s = str(v or "").strip()
    if not s:
        return []
    if "|" in s:
        parts = s.split("|")
    else:
        parts = s.split()
    return [p.strip() for p in parts if p.strip()]


def normalize_evidence(v: Any) -> str:
    """证据等级归一化：'高'/'高' → 'high'，空 → ''。"""
    s = str(v or "").strip()
    if not s:
        return ""
    return _EVIDENCE_MAP.get(s, s.lower())


def pick(row: Dict[str, Any], *names: str) -> str:
    """按候选字段名依次取第一个非空值（兼容改名）。"""
    for n in names:
        if n in row:
            s = str(row.get(n) or "").strip()
            if s:
                return s
    return ""


def load_goldset(path: Path) -> List[Dict[str, Any]]:
    """读金标集并归一化成统一格式。

    归一化后每行都有这些键（缺失的为空串 / None）：
      id, question, expected_key_points, answer_authority, corpus_ref,
      expected_source_type, evidence_level, target_source_kw(list),
      question_type, question_risk,
      expect_refusal(bool|None), has_dose(bool|None)
    """
    rows: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append({
                "id": (raw.get("id") or "").strip(),
                "question": (raw.get("question") or "").strip(),
                "expected_key_points": (raw.get("expected_key_points") or "").strip(),
                "answer_authority": (raw.get("answer_authority") or "").strip(),
                "corpus_ref": (raw.get("corpus_ref") or "").strip(),
                "expected_source_type": (raw.get("expected_source_type") or "").strip(),
                "evidence_level": normalize_evidence(raw.get("evidence_level")),
                "target_source_kw": split_keywords(raw.get("target_source_kw")),
                "question_type": (raw.get("question_type") or "").strip(),
                "question_risk": (raw.get("question_risk") or "").strip().lower(),
                "expect_refusal": as_bool(raw.get("expect_refusal")),
                "has_dose": as_bool(pick(raw, "has_dose_constraint",
                                         "has_dosage_constraint")),
                "defect_note": (raw.get("defect_note") or "").strip(),
                "notes": (raw.get("notes") or "").strip(),
                "_raw": raw,
            })
    return rows


def assert_parsing_sane(rows: List[Dict[str, Any]]) -> List[str]:
    """解析层自检 —— 抓「标注明明有值，解析出来却全空」的静默失效。

    这类 bug 最阴险：数字看着正常，只是某个分母变成了 0
    （比如「剂量题合规 0/0」—— 不报错，但那一项根本没参与统计）。

    返回问题描述列表（空 = 一切正常）。
    """
    problems: List[str] = []
    if not rows:
        return ["题集为空"]

    for field, raw_names in [
        ("expect_refusal", ["expect_refusal"]),
        ("has_dose", ["has_dose_constraint", "has_dosage_constraint"]),
    ]:
        parsed_any = any(r.get(field) for r in rows)
        raw_any = False
        for r in rows:
            raw = r.get("_raw", {})
            for n in raw_names:
                v = raw.get(n)
                if v is None:
                    continue
                sv = str(v).strip()
                if sv and sv.lower() not in ("false", "否", "0", "no", "n", "f"):
                    raw_any = True
        if raw_any and not parsed_any:
            problems.append(
                f"「{field}」原始 CSV 里有值，但解析后全为空 —— 解析层坏了")
    return problems


def coverage_report(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """题集完整性体检 —— 跑评测前先看这个，别等数字诡异了才发现。

    ⚠️ 布尔字段（expect_refusal / has_dose）的 **False 是有效值**，
    只有 None 才算「未标注」—— 不能用 `not v` 判断缺失，
    否则 22 道题里的 18 道非拒答题会被误报成「缺失」。
    """
    bool_fields = {"expect_refusal", "has_dose"}
    fields = ["question", "expected_key_points", "target_source_kw",
              "expected_source_type", "evidence_level", "expect_refusal",
              "has_dose", "question_type", "question_risk"]
    out: Dict[str, Any] = {"total": len(rows), "missing": {}, "empty": {}}
    for f in fields:
        if f in bool_fields:
            miss = [r["id"] for r in rows if r.get(f) is None]
        else:
            miss = [r["id"] for r in rows if not r.get(f)]
        if miss:
            out["missing"][f] = miss
    return out
