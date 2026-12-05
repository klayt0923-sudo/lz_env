"""`q25_A` / `q25_B` 独立计算与隔离审计（v3.1.4 §3.3、§8）。

规则（替代旧的数值不等判据）
    · 两分位数**各自独立计算**，各自记录：
          value / n_samples / source / rounds / predictor / subset_def
          hash_of_sorted_pairs   = sha256 over [(query_id, margin)] **按 query_id 排序**
          query_id_set_sha256    = sha256 over sorted(query_id)
    · 判定只看**子集隔离**：`n_intersection == 0`
    · `q25_A == q25_B`（数值巧合）**不算失败**
    · `hash_of_sorted_pairs` 相同 → 两次计算用了同一数组 → **失败**

仅读非封存区的内层 OOF 预测；本模块不访问 `val_agent` / `Y` / `test_frozen`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from . import canonical

SUBSET_DEFINITIONS = {
    "q25_A": "cv_a1_wrong AND label_in_top5",
    "q25_B": "cv_a1_correct",
}


@dataclass(frozen=True)
class QuantileRecord:
    name: str
    value: float
    n_samples: int
    source: str
    rounds: int
    predictor: str
    subset_def: str
    hash_of_sorted_pairs: str
    query_id_set_sha256: str
    computed_at: str

    def to_dict(self) -> dict:
        return {
            "value": self.value,
            "n_samples": self.n_samples,
            "source": self.source,
            "rounds": self.rounds,
            "predictor": self.predictor,
            "subset_def": self.subset_def,
            "hash_of_sorted_pairs": self.hash_of_sorted_pairs,
            "query_id_set_sha256": self.query_id_set_sha256,
            "computed_at": self.computed_at,
        }


def _hash_sorted_pairs(query_ids: Sequence[int], margins: Sequence[float]) -> str:
    order = np.argsort(np.asarray(query_ids), kind="stable")
    pairs = [
        [int(np.asarray(query_ids)[i]), canonical.round_sig(float(np.asarray(margins)[i]))]
        for i in order
    ]
    return canonical.sha256_of(pairs)


def _hash_id_set(query_ids: Sequence[int]) -> str:
    return canonical.sha256_of(sorted(int(q) for q in query_ids))


def compute_q25(
    *,
    name: str,
    query_ids: Sequence[int],
    margins: Sequence[float],
    mask: Sequence[bool],
    source: str,
    rounds: int = 3,
    predictor: str = "cv_a1_inner",
    computed_at: str = "",
    q: float = 0.25,
) -> QuantileRecord:
    """在 mask 选中的子集上计算分位数并生成审计记录。"""
    if name not in SUBSET_DEFINITIONS:
        raise ValueError(f"unknown quantile name {name!r}")
    qid = np.asarray(query_ids, dtype=np.int64)
    mrg = np.asarray(margins, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if qid.shape != mrg.shape or qid.shape != m.shape:
        raise ValueError("query_ids / margins / mask length mismatch")
    sel_q, sel_m = qid[m], mrg[m]
    if sel_q.size == 0:
        raise ValueError(f"{name}: empty subset")
    value = float(np.quantile(sel_m, q, method="linear"))
    return QuantileRecord(
        name=name,
        value=canonical.round_sig(value),
        n_samples=int(sel_q.size),
        source=source,
        rounds=rounds,
        predictor=predictor,
        subset_def=SUBSET_DEFINITIONS[name],
        hash_of_sorted_pairs=_hash_sorted_pairs(sel_q, sel_m),
        query_id_set_sha256=_hash_id_set(sel_q),
        computed_at=computed_at,
    )


def subset_masks(
    *,
    a1_pred: Sequence[int],
    label: Sequence[int],
    a1_top5: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (mask_A, mask_B)：
    A = {A1 错 ∧ 真类∈Top-5}；B = {A1 对}。二者在定义上互斥。"""
    a1 = np.asarray(a1_pred)
    y = np.asarray(label)
    in_top5 = np.array([int(y[i]) in set(int(c) for c in a1_top5[i]) for i in range(len(y))], dtype=bool)
    correct = a1 == y
    return (~correct) & in_top5, correct


def check_disjoint(a: QuantileRecord, b: QuantileRecord) -> dict:
    """子集隔离检查（**唯一**的 q25 判定）。"""
    same_pairs = a.hash_of_sorted_pairs == b.hash_of_sorted_pairs
    same_ids = a.query_id_set_sha256 == b.query_id_set_sha256
    return {
        "hash_of_sorted_pairs_equal": same_pairs,
        "query_id_set_equal": same_ids,
        "n_intersection": None,          # 仅凭哈希无法计数，需调用方提供 id 集合
        "pass": (not same_pairs) and (not same_ids),
    }


def audit(
    *,
    query_ids: Sequence[int],
    margins: Sequence[float],
    a1_pred: Sequence[int],
    label: Sequence[int],
    a1_top5: Sequence[Sequence[int]],
    source: str,
    rounds: int = 3,
    computed_at: str = "",
) -> dict:
    """完整审计：两个独立分位 + 交集计数 + 判定。"""
    mask_a, mask_b = subset_masks(a1_pred=a1_pred, label=label, a1_top5=a1_top5)
    rec_a = compute_q25(name="q25_A", query_ids=query_ids, margins=margins, mask=mask_a,
                        source=source, rounds=rounds, computed_at=computed_at)
    rec_b = compute_q25(name="q25_B", query_ids=query_ids, margins=margins, mask=mask_b,
                        source=source, rounds=rounds, computed_at=computed_at)
    qid = np.asarray(query_ids, dtype=np.int64)
    set_a, set_b = set(qid[mask_a].tolist()), set(qid[mask_b].tolist())
    inter = set_a & set_b
    disjoint = len(inter) == 0
    same_pairs = rec_a.hash_of_sorted_pairs == rec_b.hash_of_sorted_pairs
    same_ids = rec_a.query_id_set_sha256 == rec_b.query_id_set_sha256
    numeric_equal = rec_a.value == rec_b.value
    passed = disjoint and not same_pairs and not same_ids
    return {
        "q25_A": rec_a.to_dict(),
        "q25_B": rec_b.to_dict(),
        "q25_disjoint_check": {"disjoint": disjoint, "n_intersection": len(inter)},
        "checks": {
            "disjoint": disjoint,
            "hash_of_sorted_pairs_distinct": not same_pairs,
            "query_id_set_distinct": not same_ids,
            "numeric_equal_allowed": numeric_equal,   # 记录事实，**不作为失败条件**
        },
        "pass": passed,
    }
