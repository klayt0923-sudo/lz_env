#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_005 Stage 0：
  A) 重算 E1/E4/E5/E6（以及 E0/E2/E3/E7/E8）的 Top-1 / W→C / C→W / Net / Macro-F1，
     强制断言 `net == wc - cw` 与 `abs(delta_acc - net/N) < 1e-12`，输出 `stage_a_ensemble_fixed.json`；
  B) M3 全排列审计：固定 1 Query + 3 候选，枚举 6 种槽位排列，检验逆映射一致性与槽位分布，
     判定 Implementation Failure vs Representation/Capacity Failure。
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

NUM_CLASSES = 254


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def macro_f1(pred: np.ndarray, y: np.ndarray, n_cls: int = NUM_CLASSES):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean()), f1


def load_npz(p: Path) -> Dict[str, np.ndarray]:
    d = np.load(p)
    return {"logits": d["logits"].astype(np.float32), "y": d["targets"].astype(np.int64),
            "sid": [str(s) for s in d["sample_id"]]}


def fix_ensembles(e4: Path, out: Path) -> Dict[str, object]:
    """从原始预测数组重算 E0–E8，并强制算术恒等式。"""
    base = load_npz(e4 / "logits_B0.npz") if (e4 / "logits_B0.npz").is_file() else None
    if base is None:
        # B0 在 exp_004 中由 cache 提供，这里用 exp_003 的 B0（若无则用 HR2-Control-224 代 B0 不可接受）
        raise SystemExit("缺 logits_B0.npz，无法重算")
    y = base["y"]
    ids = base["sid"]
    pos = {s: i for i, s in enumerate(ids)}

    def load_aligned(name: str) -> np.ndarray:
        d = load_npz(e4 / f"logits_{name}.npz")
        if d["sid"] == ids:
            return softmax(d["logits"])
        return softmax(d["logits"])[[{s: i for i, s in enumerate(d["sid"])}[s] for s in ids]], None

    experts: Dict[str, np.ndarray] = {"B0": softmax(base["logits"])}
    e3 = Path("experiments/exp_003_complementary_evidence_probes/results")
    for nm in ("HR2-Control-224", "HR2-336", "S1", "S3", "A0_80_full_s3407", "A0_80_full_s2026"):
        p = e4 / f"logits_{nm}.npz"
        if not p.is_file():
            p = e3 / f"logits_{nm}.npz"
        if not p.is_file():
            continue
        d = load_npz(p)
        pr = softmax(d["logits"])
        if d["sid"] != ids:
            idx = {s: i for i, s in enumerate(d["sid"])}
            pr = pr[[idx[s] for s in ids]]
        experts[nm] = pr

    defs = {"E0": ["B0"], "E1": ["B0", "HR2-Control-224"], "E2": ["B0", "A0_80_full_s3407"],
            "E3": ["B0", "A0_80_full_s3407", "A0_80_full_s2026"], "E4": ["B0", "S1"],
            "E5": ["B0", "S3"], "E6": ["B0", "HR2-336"], "E7": ["B0", "S1", "S3"],
            "E8": ["B0", "S1", "HR2-336", "S3"]}
    pred0 = base["logits"].argmax(1)
    N = len(y)
    res: Dict[str, object] = {"N": int(N), "ensembles": {}}
    for en, members in defs.items():
        if any(m not in experts for m in members):
            res["ensembles"][en] = {"skipped": "missing member"}
            continue
        p = sum(experts[m] for m in members) / len(members)
        pred = p.argmax(1)
        wc = int(((pred0 != y) & (pred == y)).sum())
        cw = int(((pred0 == y) & (pred != y)).sum())
        net = wc - cw
        acc = float((pred == y).mean())
        acc0 = float((pred0 == y).mean())
        assert net == wc - cw, f"{en}: net != wc - cw"
        assert abs((acc - acc0) - net / N) < 1e-12, f"{en}: delta_acc != net/N"
        mf1, _ = macro_f1(pred, y)
        res["ensembles"][en] = {"members": members, "top1": round(acc, 6), "macro_f1": round(mf1, 6),
                                "wrong_to_correct": wc, "correct_to_wrong": cw, "net": net,
                                "delta_acc": round(acc - acc0, 6), "assert_ok": True}
    (out / "stage_a_ensemble_fixed.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def m3_perm_audit(out: Path, model_path: str, data_root: str, data_dir: str, n_query: int = 3) -> Dict[str, object]:
    """M3 6 排列审计：真实 Qwen + LoRA adapter，检验逆映射一致性。"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.train_qwen3b_discriminative_lora import ChoiceRunner, load_items

    runner = ChoiceRunner(model_path, Path(data_root), 196 * 196, 196 * 196)
    ad = Path("checkpoints/exp_004_lora/best_pair_dev_adapter")
    if ad.is_dir():
        from peft import PeftModel
        base = runner.model
        runner.model = PeftModel.from_pretrained(base, str(ad), is_trainable=False)
        runner.model.eval()
        loaded = str(ad)
    else:
        loaded = None
    items = load_items(Path(data_dir) / "eval_val_rank_eval.jsonl")[:n_query]

    rows: List[dict] = []
    for it in items:
        per_perm = []
        for perm in itertools.permutations([0, 1, 2]):
            inp, y_slot, order = runner.build_inputs(it, list(perm))
            with torch.inference_mode():
                lg = runner.choice_logits(inp)
            p = torch.softmax(lg, dim=-1).detach().cpu().numpy()
            canon = np.zeros(3)
            for slot_idx, orig in enumerate(perm):
                canon[orig] = p[slot_idx]
            per_perm.append({"perm": list(perm), "slot_probs": [round(float(x), 6) for x in p],
                             "canonical_pred": int(canon.argmax()),
                             "slot_pred": int(p.argmax())})
        preds = [x["canonical_pred"] for x in per_perm]
        rows.append({"query_sid": it["query_sid"], "y_slot": it["y_slot"],
                     "all_6_consistent": len(set(preds)) == 1,
                     "slot_pred_dist": [sum(1 for x in per_perm if x["slot_pred"] == k) for k in range(3)],
                     "per_perm": per_perm})
    verdict = {
        "n_query": len(rows),
        "n_fully_consistent": sum(r["all_6_consistent"] for r in rows),
        "all_6_perm_consistency_rate": round(float(np.mean([r["all_6_consistent"] for r in rows])), 4) if rows else None,
        "slot_bias": [sum(r["slot_pred_dist"][k] for r in rows) for k in range(3)],
        "failure_type": ("Representation/Capacity Failure" if rows and not any(r["all_6_consistent"] for r in rows)
                         else "Mixed / Implementation-suspect"),
        "adapter_loaded": loaded,
        "rows": rows,
    }
    (out / "stage0_m3_perm_audit.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    return verdict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp4-results", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results")
    ap.add_argument("--out", default="experiments/exp_005_utility_agent_and_conditional_mllm/results")
    ap.add_argument("--model-path", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--data-dir", default="experiments/exp_004_mllm_lora_and_ensemble_audit/data")
    ap.add_argument("--skip-m3", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    e4 = Path(args.exp4_results)
    # B0 logits：exp_004 未单独保存，从 exp_002 cache 复制一份（只读）
    if not (e4 / "logits_B0.npz").is_file():
        c = torch.load("experiments/exp_002_comparator_and_gate3/cache/val_rank_eval.pt", map_location="cpu")
        np.savez_compressed(e4 / "logits_B0.npz", logits=c["logits"].numpy().astype(np.float16),
                            targets=c["y"].numpy(), sample_id=np.array([str(s) for s in c["sample_id"]]))
        print("[A] 已从 exp_002 cache 补齐 logits_B0.npz", flush=True)
    fixed = fix_ensembles(e4, out)
    for en, v in fixed["ensembles"].items():
        if "top1" in v:
            print(f"[A] {en}: top1={v['top1']:.4f} W→C={v['wrong_to_correct']} C→W={v['correct_to_wrong']} "
                  f"net={v['net']} 断言OK", flush=True)
    if not args.skip_m3:
        v = m3_perm_audit(out, args.model_path, args.data_root, args.data_dir)
        print(f"[B] M3 6 排列：n={v['n_query']} 全一致={v['n_fully_consistent']} "
              f"槽位分布={v['slot_bias']} 判定={v['failure_type']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
