"""召回策略矩阵测试台 —— 策略组合模型。

一个「组合」= 通道列表 + 融合器 + 后处理 + 过滤 + top_k。

组合可以用 YAML 描述（可自由组合、可版本化、可放进迭代文档），
也可以用内置预置集。CLI 两边都支持。

YAML 格式：

```yaml
name: hybrid_rrf_rerank
description: 稠密+BM25 双路，RRF 融合，embedding 精排
channels:
  - {name: dense, weight: 1.0, fetch_k: 20, params: {nprobe: 10}}
  - {name: sparse, weight: 1.0, fetch_k: 20}
fusion:
  type: rrf          # rrf / weighted / interleave
  k: 60              # rrf 的常数
filter_expr: ""     # Milvus 前过滤表达式（如 'source_type == "药品说明书"'）
post:
  rerank:
    enabled: true
    top_n: 8
    min_score: 0.40
  truncate_chars: 0  # >0 时按字符预算截断（模拟进 prompt 的成本）
top_k: 8
```
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .components import ChannelConfig


@dataclass
class FusionConfig:
    type: str = "rrf"            # rrf / weighted / interleave
    k: int = 60                  # rrf 常数
    weights: List[float] = field(default_factory=list)   # weighted 时用；为空则用通道自身的 weight


@dataclass
class RerankConfig:
    enabled: bool = False
    top_n: int = 8
    min_score: float = 0.0


@dataclass
class PostConfig:
    rerank: RerankConfig = field(default_factory=RerankConfig)
    truncate_chars: int = 0


@dataclass
class Combo:
    """一个可执行的策略组合。"""
    name: str
    description: str = ""
    channels: List[ChannelConfig] = field(default_factory=list)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    filter_expr: str = ""
    post: PostConfig = field(default_factory=PostConfig)
    top_k: int = 8
    source_file: str = ""        # 来自哪个 YAML（内置预置为空）

    def signature(self) -> str:
        """一行可读的策略摘要（报告里用）。"""
        chs = "+".join(
            f"{c.name}(w={c.weight:g},k={c.fetch_k})" for c in self.channels
        )
        parts = [f"{chs} → {self.fusion.type}"]
        if self.post.rerank.enabled:
            parts.append(f"rerank(n={self.post.rerank.top_n},"
                         f"min={self.post.rerank.min_score})")
        if self.filter_expr:
            parts.append(f"filter[{self.filter_expr[:24]}]")
        if self.post.truncate_chars:
            parts.append(f"trunc({self.post.truncate_chars})")
        parts.append(f"top{self.top_k}")
        return " ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "channels": [
                {"name": c.name, "weight": c.weight,
                 "fetch_k": c.fetch_k, "params": c.params}
                for c in self.channels
            ],
            "fusion": {"type": self.fusion.type, "k": self.fusion.k,
                       "weights": self.fusion.weights},
            "filter_expr": self.filter_expr,
            "post": {
                "rerank": {"enabled": self.post.rerank.enabled,
                           "top_n": self.post.rerank.top_n,
                           "min_score": self.post.rerank.min_score},
                "truncate_chars": self.post.truncate_chars,
            },
            "top_k": self.top_k,
        }


# ═════════════════════════════════════════════════════════════
# YAML 加载
# ═════════════════════════════════════════════════════════════
def _parse_yaml(text: str) -> Any:
    """极简 YAML 解析 —— 只支持本项目需要的子集。

    不引 PyYAML 依赖（requirements.txt 里没有），也不引 pyyaml 的坑。
    支持：嵌套 dict、list（`- ` 项）、行内 dict（`{a: 1, b: 2}`）、
          字符串/数字/布尔/null。
    """
    try:
        import yaml           # 装了就用，没装走下面的兜底
        return yaml.safe_load(text)
    except ImportError:
        pass
    return _mini_yaml(text)


def _coerce(v: str) -> Any:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    low = v.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none", "~", ""):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _mini_yaml(text: str) -> Any:
    """够用的 YAML 子集解析器（缩进敏感）。"""
    lines = []
    for raw in text.splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        lines.append((indent, raw.strip()))

    pos = [0]

    def parse_block(min_indent: int):
        # 先看是 list 还是 dict
        if pos[0] >= len(lines):
            return None
        indent, content = lines[pos[0]]
        if content.startswith("- "):
            return parse_list(indent)
        return parse_dict(indent)

    def parse_list(indent: int):
        items = []
        while pos[0] < len(lines):
            ind, content = lines[pos[0]]
            if ind < indent or not content.startswith("- "):
                break
            pos[0] += 1
            body = content[2:].strip()
            if body.startswith("{"):
                items.append(_parse_inline_dict(body))
            elif ":" in body and not body.startswith(("'", '"')):
                # `- name: dense` 这种：后面可能还有同缩进的续行
                sub = {}
                k, _, v = body.partition(":")
                sub[k.strip()] = _coerce(v)
                base = ind + 2
                while pos[0] < len(lines) and lines[pos[0]][0] >= base \
                        and not lines[pos[0]][1].startswith("- "):
                    ind2, c2 = lines[pos[0]]
                    pos[0] += 1
                    k2, _, v2 = c2.partition(":")
                    sub[k2.strip()] = _coerce(v2)
                items.append(sub)
            else:
                items.append(_coerce(body))
        return items

    def parse_dict(indent: int):
        out: Dict[str, Any] = {}
        while pos[0] < len(lines):
            ind, content = lines[pos[0]]
            if ind < indent:
                break
            if content.startswith("- "):
                break
            pos[0] += 1
            key, _, val = content.partition(":")
            key = key.strip()
            val = val.strip()
            if val == "":
                # 可能是嵌套结构
                if pos[0] < len(lines) and lines[pos[0]][0] > ind:
                    out[key] = parse_block(lines[pos[0]][0])
                else:
                    out[key] = None
            elif val.startswith("{"):
                out[key] = _parse_inline_dict(val)
            else:
                out[key] = _coerce(val)
        return out

    return parse_block(0)


def _parse_inline_dict(s: str) -> Dict[str, Any]:
    """解析 `{a: 1, b: "x, y"}` 这种行内 dict。"""
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    out: Dict[str, Any] = {}
    depth = 0
    cur = ""
    parts = []
    in_q = False
    for ch in s:
        if ch == '"':
            in_q = not in_q
        if ch == "," and depth == 0 and not in_q:
            parts.append(cur)
            cur = ""
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        cur += ch
    if cur.strip():
        parts.append(cur)
    for p in parts:
        k, _, v = p.partition(":")
        if k.strip():
            out[k.strip()] = _coerce(v)
    return out


def combo_from_dict(d: Dict[str, Any], source_file: str = "") -> Combo:
    """从 dict 构造组合。"""
    if not isinstance(d, dict):
        raise ValueError(f"组合定义必须是 dict：{d!r}")
    name = str(d.get("name") or "").strip()
    if not name:
        raise ValueError("组合缺少 name 字段")

    channels: List[ChannelConfig] = []
    for c in (d.get("channels") or []):
        if isinstance(c, str):
            c = {"name": c}
        if not isinstance(c, dict):
            raise ValueError(f"{name}: channel 定义必须是 dict：{c!r}")
        cname = str(c.get("name") or "").strip()
        if not cname:
            raise ValueError(f"{name}: channel 缺少 name")
        channels.append(ChannelConfig(
            name=cname,
            weight=float(c.get("weight", 1.0)),
            fetch_k=int(c.get("fetch_k", 20)),
            params=dict(c.get("params") or {}),
        ))
    if not channels:
        raise ValueError(f"{name}: 至少要有一个 channel")

    f = d.get("fusion") or {}
    if isinstance(f, str):
        f = {"type": f}
    fusion = FusionConfig(
        type=str(f.get("type", "rrf")).strip(),
        k=int(f.get("k", 60)),
        weights=[float(x) for x in (f.get("weights") or [])],
    )

    post_raw = d.get("post") or {}
    rr_raw = post_raw.get("rerank") or {}
    if isinstance(rr_raw, bool):
        rr_raw = {"enabled": rr_raw}
    rerank = RerankConfig(
        enabled=bool(rr_raw.get("enabled", False)),
        top_n=int(rr_raw.get("top_n", 8)),
        min_score=float(rr_raw.get("min_score", 0.0)),
    )
    post = PostConfig(
        rerank=rerank,
        truncate_chars=int(post_raw.get("truncate_chars", 0)),
    )

    return Combo(
        name=name,
        description=str(d.get("description") or "").strip(),
        channels=channels,
        fusion=fusion,
        filter_expr=str(d.get("filter_expr") or "").strip(),
        post=post,
        top_k=int(d.get("top_k", 8)),
        source_file=source_file,
    )


def load_combo_file(path: Path) -> List[Combo]:
    """从一个 YAML 文件加载组合（支持单条或 `combos:` 列表两种写法）。"""
    text = Path(path).read_text(encoding="utf-8")
    data = _parse_yaml(text)
    out: List[Combo] = []
    if isinstance(data, dict) and "combos" in data:
        for item in data["combos"]:
            out.append(combo_from_dict(item, str(path)))
    elif isinstance(data, list):
        for item in data:
            out.append(combo_from_dict(item, str(path)))
    elif isinstance(data, dict):
        out.append(combo_from_dict(data, str(path)))
    else:
        raise ValueError(f"{path}: 无法识别的 YAML 结构")
    return out


def load_combo_dir(path: Path) -> List[Combo]:
    """加载目录下所有 YAML 组合（按文件名排序，保证顺序稳定）。"""
    out: List[Combo] = []
    for p in sorted(Path(path).glob("*.y*ml")):
        out.extend(load_combo_file(p))
    return out


# ═════════════════════════════════════════════════════════════
# 内置预置组合
# ═════════════════════════════════════════════════════════════
def _c(name, weight=1.0, fetch_k=20, **params) -> ChannelConfig:
    return ChannelConfig(name=name, weight=weight, fetch_k=fetch_k, params=params)


def preset_combos() -> List[Combo]:
    """开箱即用的策略集 —— 覆盖「单路 / 双路 / 融合方式 / 精排 / 参数」五个维度。"""
    combos: List[Combo] = []

    # ── ⓪ 随机基线（验证指标有区分度，不是真的策略）──
    combos.append(Combo(
        name="random_baseline",
        description="随机取文档 —— 对照组，用来确认召回率指标真的能区分好坏",
        channels=[_c("random", fetch_k=20)],
        top_k=8,
    ))

    # ── ① 单路基线 ──
    combos.append(Combo(
        name="dense_only",
        description="纯稠密向量检索（IVF_FLAT+IP），nprobe=10",
        channels=[_c("dense", fetch_k=20, nprobe=10)],
        top_k=8,
    ))
    combos.append(Combo(
        name="sparse_only",
        description="纯 BM25 关键词检索（jieba 分词）",
        channels=[_c("sparse", fetch_k=20)],
        top_k=8,
    ))

    # ── ② 双路融合方式对比 ──
    combos.append(Combo(
        name="hybrid_rrf",
        description="稠密+BM25 双路，RRF 融合（秩融合，抗量纲差异）",
        channels=[_c("dense", fetch_k=20, nprobe=10), _c("sparse", fetch_k=20)],
        fusion=FusionConfig(type="rrf", k=60),
        top_k=8,
    ))
    combos.append(Combo(
        name="hybrid_weighted",
        description="稠密+BM25 双路，加权求和（通道内 min-max 归一化后加权）",
        channels=[_c("dense", weight=0.6, fetch_k=20, nprobe=10),
                  _c("sparse", weight=0.4, fetch_k=20)],
        fusion=FusionConfig(type="weighted"),
        top_k=8,
    ))
    combos.append(Combo(
        name="hybrid_interleave",
        description="稠密+BM25 双路，轮转交错（完全不用分数）",
        channels=[_c("dense", fetch_k=20, nprobe=10), _c("sparse", fetch_k=20)],
        fusion=FusionConfig(type="interleave"),
        top_k=8,
    ))

    # ── ③ 融合器之外的「查询侧」策略 ──
    combos.append(Combo(
        name="multi_query_rrf",
        description="RAG-Fusion：LLM 生成 3 个改写题多路 dense + RRF",
        channels=[_c("multi_query", fetch_k=20, nprobe=10)],
        top_k=8,
    ))
    combos.append(Combo(
        name="step_back_rrf",
        description="step-back：上位问题 + 原问题双路 dense + RRF",
        channels=[_c("step_back", fetch_k=20, nprobe=10)],
        top_k=8,
    ))
    combos.append(Combo(
        name="cross_corpus_rrf",
        description="跨库硬混合：现代医学库 + 中医古籍库双路 dense + RRF",
        channels=[_c("cross_corpus", fetch_k=20, nprobe=10)],
        top_k=8,
    ))

    # ── ④ 后处理：精排开关（当前生产配置的复现）──
    combos.append(Combo(
        name="hybrid_rrf_rerank",
        description="双路 RRF + embedding 二阶段精排（min_score=0.40，生产同款）",
        channels=[_c("dense", fetch_k=20, nprobe=10), _c("sparse", fetch_k=20)],
        fusion=FusionConfig(type="rrf", k=60),
        post=PostConfig(rerank=RerankConfig(enabled=True, top_n=8, min_score=0.40)),
        top_k=8,
    ))
    combos.append(Combo(
        name="dense_only_rerank",
        description="纯稠密 + embedding 精排",
        channels=[_c("dense", fetch_k=20, nprobe=10)],
        post=PostConfig(rerank=RerankConfig(enabled=True, top_n=8, min_score=0.40)),
        top_k=8,
    ))

    # ── ⑤ 参数敏感性：fetch_k / nprobe ──
    combos.append(Combo(
        name="hybrid_rrf_fetch8",
        description="双路 RRF，但 fetch_k 降到 8（候选池变小）",
        channels=[_c("dense", fetch_k=8, nprobe=10), _c("sparse", fetch_k=8)],
        fusion=FusionConfig(type="rrf", k=60),
        top_k=8,
    ))
    combos.append(Combo(
        name="hybrid_rrf_fetch40",
        description="双路 RRF，fetch_k 提到 40（候选池变大）",
        channels=[_c("dense", fetch_k=40, nprobe=10), _c("sparse", fetch_k=40)],
        fusion=FusionConfig(type="rrf", k=60),
        top_k=8,
    ))
    combos.append(Combo(
        name="dense_only_nprobe32",
        description="纯稠密，nprobe 从 10 提到 32（更深的图搜索）",
        channels=[_c("dense", fetch_k=20, nprobe=32)],
        top_k=8,
    ))

    # ── ⑥ 前过滤 ──
    combos.append(Combo(
        name="hybrid_rrf_filter_drug",
        description="双路 RRF + source_type 前过滤（只留药品说明书/指南）",
        channels=[_c("dense", fetch_k=20, nprobe=10), _c("sparse", fetch_k=20)],
        fusion=FusionConfig(type="rrf", k=60),
        filter_expr='source_type in ["药品说明书", "药品说明书/临床指南", '
                    '"临床指南/诊疗规范", "临床诊疗指南", "临床用药规范"]',
        top_k=8,
    ))

    return combos
