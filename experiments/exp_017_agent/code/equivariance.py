"""候选排列等变性 / Query-Support 互换一致性（规格 §6.1、§6.2）。

两项检验**分别报告**：
    · 6.1 Candidate Permutation Equivariance：5 候选全排列（120 种）
          卡片级：映射回原序后 patch_pairs / scores 逐字节相同
          决策级：argmax 一致率 ≥ 0.99
    · 6.2 Query/Support Swap Consistency：|r_free(A→B) − r_free(B→A)| ≤ 1e-6
          （r_pos 与方向相关，**不要求**对称）

本模块只用 numpy 合成张量，**不触碰 GPU**。
"""

from __future__ import annotations

import itertools
from typing import Callable, Sequence

import numpy as np

from . import canonical
from .card_builder import chamfer_r_free, similarity_matrix


# --------------------------------------------------------------------------
# 6.1 候选置换等变
# --------------------------------------------------------------------------
def all_permutations(n: int = 5) -> list[tuple[int, ...]]:
    return list(itertools.permutations(range(n)))


def card_equivariance(
    build_fn: Callable[[Sequence[int]], dict],
    n_candidates: int = 5,
) -> dict:
    """`build_fn(order)` 返回 {candidate_id: (patch_pairs, scores)}。

    对 120 种排列调用，再把结果映射回候选 id 比较。
    """
    base_order = tuple(range(n_candidates))
    base = build_fn(base_order)
    mismatches: list[dict] = []
    perms = all_permutations(n_candidates)
    for perm in perms:
        got = build_fn(perm)
        for cid, (pairs, scores) in base.items():
            g_pairs, g_scores = got[cid]
            if [list(p) for p in g_pairs] != [list(p) for p in g_pairs]:
                pass
            if [tuple(p) for p in g_pairs] != [tuple(p) for p in pairs]:
                mismatches.append({"candidate": cid, "field": "patch_pairs", "perm": perm})
            if canonical.sha256_of(dict(g_scores)) != canonical.sha256_of(dict(scores)):
                mismatches.append({"candidate": cid, "field": "scores", "perm": perm})
    return {
        "n_permutations": len(perms),
        "n_mismatch": len(mismatches),
        "examples": mismatches[:5],
        "pass": not mismatches,
    }


def decision_equivariance(
    decide_fn: Callable[[Sequence[int]], int],
    n_candidates: int = 5,
    threshold: float = 0.99,
) -> dict:
    """`decide_fn(order)` 返回所选候选的**原始 id**；比较 120 种排列下的选择是否一致。"""
    base = decide_fn(tuple(range(n_candidates)))
    agree = 0
    perms = all_permutations(n_candidates)
    for perm in perms:
        if decide_fn(perm) == base:
            agree += 1
    rate = agree / len(perms)
    return {
        "n_permutations": len(perms),
        "base_choice": base,
        "agree": agree,
        "rate": rate,
        "threshold": threshold,
        "pass": rate >= threshold,
    }


# --------------------------------------------------------------------------
# 6.2 Query / Support 互换
# --------------------------------------------------------------------------
def r_free_asymmetric(q: np.ndarray, s: np.ndarray) -> float:
    S = similarity_matrix(q, s)
    return 0.5 * (float(S.max(axis=1).mean()) + float(S.max(axis=0).mean()))


def swap_consistency(q: np.ndarray, s: np.ndarray, tol: float = 1e-6) -> dict:
    forward = chamfer_r_free([similarity_matrix(q, s)])
    backward = chamfer_r_free([similarity_matrix(s, q)])
    diff = abs(forward - backward)
    return {
        "r_free_forward": forward,
        "r_free_backward": backward,
        "abs_diff": diff,
        "tol": tol,
        "pass": diff <= tol,
    }


# --------------------------------------------------------------------------
# 合成数据工具（测试与离线自测用）
# --------------------------------------------------------------------------
def make_patches(rng: np.random.Generator, n: int = 256, d: int = 768) -> np.ndarray:
    return rng.normal(size=(n, d)).astype(np.float32)


def make_support_set(rng: np.random.Generator, k: int = 5, n: int = 256, d: int = 768) -> list[np.ndarray]:
    return [make_patches(rng, n, d) for _ in range(k)]


def plant_correspondence(
    rng: np.random.Generator, q: np.ndarray, s: np.ndarray, n_pairs: int = 3, noise: float = 0.05
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """在 support 中植入 n_pairs 个与 query 强对应的 patch，返回 (s2, pairs)。"""
    s2 = s.copy()
    pairs = []
    qi = rng.choice(q.shape[0], size=n_pairs, replace=False)
    sj = rng.choice(s2.shape[0], size=n_pairs, replace=False)
    for a, b in zip(qi, sj):
        s2[b] = q[a] + noise * rng.normal(size=q.shape[1]).astype(np.float32)
        pairs.append((int(a), int(b)))
    return s2, pairs
