"""召回策略矩阵测试台。

用途：把「召回策略」拆成通道 / 融合 / 后处理三段可自由组合的管道，
在同一份语料、同一份题集上对比不同组合的召回表现。

入口：`python eval/run_recall_matrix.py`

⚠️ Milvus Lite 单进程独占 —— 跑之前先停掉占用 Milvus 的服务。
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)

__all__ = ["components", "combos", "metrics", "runner"]
