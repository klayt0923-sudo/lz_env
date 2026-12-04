#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_004 Stage E：冻结 `tool_library_frozen_v1.json`（为 exp_005 的 Agent 做零泄漏交接）。

只读 exp_002/003/004 的结果 JSON，不触碰任何封存分区。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments")
    ap.add_argument("--out", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results/tool_library_frozen_v1.json")
    args = ap.parse_args()

    root = Path(args.root)
    e2 = load(root / "exp_002_comparator_and_gate3/exp002_summary.json") or {}
    e3a = load(root / "exp_003_complementary_evidence_probes/results/stage23_final.json") or {}
    e3o = load(root / "exp_003_complementary_evidence_probes/results/tool_oracle.json") or {}
    e4a = load(root / "exp_004_mllm_lora_and_ensemble_audit/results/stage_a_ensemble.json") or {}
    e4f = load(root / "exp_004_mllm_lora_and_ensemble_audit/results/stage_c_gatef.json") or {}
    e4probe = load(root / "exp_004_mllm_lora_and_ensemble_audit/results/stage_b_probe.json") or {}

    tools: Dict[str, dict] = {}

    def add(name: str, **kw):
        tools[name] = {"status": "active", **kw}

    add("B0_rgb224", family="cv", view="rgb", resolution=224,
        checkpoint="checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt",
        eval_top1=0.8083, eval_macro_f1=0.7245, cost=1.0, latency_ms=6.9,
        note="冻结基线，所有融合的锚点")
    add("S1_gray224", family="cv", view="gray", resolution=224,
        checkpoint="checkpoints/exp_003/S1/best_val_rank_tune.pt",
        eval_top1=0.8134, eval_macro_f1=0.7363, cost=1.0, latency_ms=6.9,
        note="灰度微调专精；B0 灰度直推仅 0.8077，说明增益来自灰度微调而非去色本身")
    add("S3_struct224", family="cv", view="rgb+struct", resolution=224,
        checkpoint="checkpoints/exp_003/S3/best_val_rank_tune.pt",
        eval_top1=0.8058, eval_macro_f1=0.7347, cost=1.1, latency_ms=7.4,
        note="尾部 F1 0.7109 全场最高，适合作为尾部专家")
    add("HR2_336", family="cv", view="rgb", resolution=336,
        checkpoint="checkpoints/exp_003/HR2-336/best_val_rank_tune.pt",
        eval_top1=0.8033, eval_macro_f1=0.7287, cost=2.1, latency_ms=14.5,
        note="仅在 96–160 与 >256 分辨率桶占优；>256 样本仅 18 张，结论不稳")
    add("A0_s3407", family="cv", view="rgb", resolution=224,
        checkpoint="checkpoints/exp_001c/A0_80_full_s3407/best_val_macro_f1.pt",
        eval_top1=0.7862, eval_macro_f1=0.6864, cost=1.0, latency_ms=6.9,
        note="独立随机种子，供 E2/E3 普通集成对照")

    # 已淘汰工具
    retired = {
        "prototype_query_comparator": {"status": "retired", "reason": "exp_002 负结果 + exp_003 D1/D2 证明近随机（0.42）",
                                       "evidence": "exp_002 acc_wrong=0.4125; exp_003 stage0"},
        "S2_structure_only": {"status": "retired", "reason": "exp_003 S2 单模 0.7136 垫底，结构视图单独无益",
                              "evidence": "exp_003 stage23_final"},
        "A1_no_train_matching": {"status": "retired", "reason": "exp_003 P0–P3 全部 α*=0（1-SE）",
                                 "evidence": "exp_003 stage1_a1"},
        "patch_shuffle_or_mask": {"status": "retired", "reason": "D3/D4 与 B1 完全一致，说明旧比较器不用空间结构",
                                  "evidence": "exp_003 stage0"},
    }

    mllm = {"status": "pending", "family": "mllm", "base": "Qwen2.5-VL-3B-Instruct",
            "adapter": "checkpoints/exp_004_lora/best_pair_dev_adapter",
            "pixels": 196, "vision_tokens": (e4probe.get("196px", {}) or {}).get("vision_tokens_mean"),
            "latency_ms": (e4probe.get("196px", {}) or {}).get("latency_ms_mean"),
            "probe_zero_shot_acc": (e4probe.get("196px", {}) or {}).get("zero_shot_acc"),
            "eval": e4f}
    if e4f:
        accs = [v.get("acc") for k, v in e4f.items() if isinstance(v, dict) and v.get("acc") is not None]
        mllm["status"] = "active" if (accs and max(accs) >= 0.60) else "retired"
        mllm["max_eval_acc"] = max(accs) if accs else None

    lib = {
        "version": "tool_library_frozen_v1",
        "created_for": "exp_005_hierarchical_budget_agent",
        "sealed_splits_untouched": ["agent_train", "val_agent", "test_frozen"],
        "dev_eval_set": "val_rank_eval (1,581) — Development Evaluation Set",
        "bucket_manifest": "experiments/exp_004_mllm_lora_and_ensemble_audit/results/bucket_manifest.csv",
        "tools": tools,
        "retired_tools": retired,
        "mllm_tool": mllm,
        "fusion": {
            "recipe": "温度标定后概率平均；双工具可用 5 折 source-group CV + 1-SE 选 g",
            "tier3_mass_preserving": "p'[C] = m_C * ((1-g)*p_t[C]/m_C + g*p_M)；候选外质量不变，Σp'=1",
            "evidence": {"E0-E8": e4a.get("ensembles"), "oracle": e4a.get("oracle")},
        },
        "cost_units": {"B0": 1.0, "S1": 1.0, "S3": 1.1, "HR2-336": 2.1, "MLLM_LoRA": 18.0},
        "notes": [
            "exp_003 Oracle 六工具并集 0.8621（+5.38pp over B0）是本轮 Agent 的收益上界",
            "exp_004 E4（B0+S1 跨视图）0.8172/0.7370，略优于同视图 E1/E2；但 3× 时 E7 与 E3 打平（0.8159）",
            "1-SE 规则下多数融合 g*=0：融合增益在统计上不稳健，Agent 必须做样本级条件选择而非全局融合",
        ],
    }
    Path(args.out).write_text(json.dumps(lib, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[E] → {args.out}  tools={list(tools)}  mllm={mllm['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
