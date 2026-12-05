"""A1 —— 工具成本剖面（纯 CPU / 真实尺寸输入）。

目的：把 `T_tools(k)` 从 `ESTIMATED` 变成实测，供 `T_agent(k,r) = k·T_qwen(r) + T_tools` 使用。

测的四类动作（与规格 §5.1 对应）：
    ACT-RETRIEVE  支持样本检索（列表索引 + 哈希）
    ACT-LOCAL     证据卡生成（裁 28px→bicubic×3→84px→overlay→PNG→sha256）+ 互近邻匹配
    ACT-VERIFY    三路冲突（d_ch / d_rk / d_sc）
    ACT-STOP      终态构造（纯 Python，可忽略）

输入为**真实尺寸**的合成数据（224×224 uint8 图、256×768 float32 patch 特征），
尺寸与真实一致，因此计时可代表真实路径；不使用任何数据集或封存区。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))       # experiments/

from exp_017_agent.code import card_builder as cb  # noqa: E402
from exp_017_agent.code import canonical, replayer  # noqa: E402

N_REPEAT = 50
N_WARMUP = 5


def _timeit(fn, n=N_REPEAT, warmup=N_WARMUP) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(ts)
    return {
        "n": n,
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(arr.mean()), 4),
    }


def main() -> int:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    imgs = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(5)]
    q = rng.normal(size=(256, 768)).astype(np.float32)
    sups = [rng.normal(size=(256, 768)).astype(np.float32) for _ in range(5)]
    for qi, sj in [(10, 20), (80, 90), (200, 210)]:
        sups[0][sj] = q[qi] + 0.01 * rng.normal(size=768).astype(np.float32)

    out: dict = {"status": "OK", "n_repeat": N_REPEAT, "n_warmup": N_WARMUP}

    # ---- ACT-RETRIEVE：索引 + 哈希（5 个 support id） ----
    def retrieve():
        ids = (0, 2, 4)
        canonical.sha256_of({"action": "ACT-RETRIEVE", "support_ids": list(ids)})

    out["retrieve"] = _timeit(retrieve)

    # ---- ACT-LOCAL 分解 ----
    sims = [cb.similarity_matrix(q, s) for s in sups]

    def match_only():
        cb.select_pairs(sims)

    out["local_match_only"] = _timeit(match_only)

    def crop_only():
        cb.upsample(cb.crop_patch(img, 10))

    out["local_crop_upsample"] = _timeit(crop_only)

    qcrop = cb.upsample(cb.crop_patch(img, 10))

    def overlay_only():
        cb.render_overlay(qcrop, 10, 10)

    out["local_overlay"] = _timeit(overlay_only)

    def png_only():
        cb.encode_png(qcrop)

    out["local_png_encode_1img"] = _timeit(png_only)

    # 完整卡片（含 3 图 + 哈希）
    def full_card():
        cb.build_card(
            query_id=1, candidate=0, evidence_id="E" + "a" * 32,
            query_img=img, support_imgs=imgs, query_patches=q, support_patches=sups,
            scores={"a1_score": 0.8, "a1_margin": 0.1},
            feature_version="a1probe", tool_version="a1probe",
        )

    out["local_full_card"] = _timeit(full_card, n=30)

    # ---- ACT-VERIFY：三路冲突 ----
    e1 = {"mean_patch_vec": rng.normal(size=768).astype(np.float32), "rank": 0, "scalar": 0.4}
    e2 = {"mean_patch_vec": rng.normal(size=768).astype(np.float32), "rank": 2, "scalar": 0.5}

    def verify():
        a, b = e1["mean_patch_vec"], e2["mean_patch_vec"]
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        _ = 1.0 - cos
        _ = abs(e1["rank"] - e2["rank"]) / 4.0
        _ = abs(e1["scalar"] - e2["scalar"])

    out["verify"] = _timeit(verify)

    # ---- ACT-STOP：终态构造 ----
    def stop():
        replayer.route_terminal(p_cal=0.4, a1_margin=0.1, tau_hi=0.8, tau_lo=0.4, delta=0.1,
                                budget_left=0, steps_left=2, tokens_left=1000, evidence_count=2)

    out["stop"] = _timeit(stop)

    # ---- Evidence 去重（store 命中路径） ----
    store = replayer.EvidenceStore(tool_version="a1probe")
    store.get_or_create(action="ACT-LOCAL", candidate=1, query_id=1, support_ids=[0],
                        action_params={"candidate": 1}, kind="LOCAL_MATCH",
                        scalar=0.1, created_step=0, cost=0.1)

    def dedup():
        store.get_or_create(action="ACT-LOCAL", candidate=1, query_id=1, support_ids=[0],
                            action_params={"candidate": 1}, kind="LOCAL_MATCH",
                            scalar=0.1, created_step=0, cost=0.1)

    out["dedup_hit"] = _timeit(dedup)

    # ---- 汇总：每个动作的 T_tools ----
    t_local = (out["local_match_only"]["p50_ms"] + out["local_full_card"]["p50_ms"]
               + out["dedup_hit"]["p50_ms"])
    out["T_tools_ms"] = {
        "ACT-RETRIEVE": out["retrieve"]["p50_ms"],
        "ACT-LOCAL": round(t_local, 4),
        "ACT-VERIFY": out["verify"]["p50_ms"],
        "ACT-STOP": out["stop"]["p50_ms"],
    }
    out["T_tools_breakdown_ACT_LOCAL"] = {
        "match_only": out["local_match_only"]["p50_ms"],
        "full_card_3img": out["local_full_card"]["p50_ms"],
        "dedup_hit": out["dedup_hit"]["p50_ms"],
    }
    out["note"] = ("合成数据但与真实输入同尺寸（224x224 图 / 256x768 patch）；"
                   "不含 I/O 与 DINO 前向（特征来自缓存，符合规格的冻结缓存口径）")

    outp = HERE / "a1_tool_profile.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["T_tools_ms"], indent=2, ensure_ascii=False))
    print("breakdown:", json.dumps(out["T_tools_breakdown_ACT_LOCAL"], ensure_ascii=False))
    print("wrote", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
