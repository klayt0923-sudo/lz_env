"""EXP020 Step1：划分清单 + C+ 协议覆盖率 + 超参预登记（纯 CPU）+ 修正 b7/spec 笔误。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020")
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = ["X", "G", "H", "L"]
K5 = 5


def main() -> int:
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    y_img = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    labels = c3["labels"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])
    qy = y_img[qry]
    qgrp = grp[qry]
    qsrc = src[qry]

    cls_car = {}
    for _, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_car.setdefault(int(y_img[i]), {}).setdefault(src[i], []).append(int(i))

    manifest = {"protocol": "C+ : 内层支持集仅由 2 个内层训练来源构建；不可训练类如实记录、不借图",
                "n_queries": int(len(qry)), "n_classes": int(len(labels)),
                "outer_folds": {}, "inner_rounds": [], "hash": {}}

    # 外层
    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        outer_ids = np.flatnonzero(fo == k)
        outer_grp = set(qgrp[outer_ids].tolist())
        ref, missing = {}, []
        for c in labels.tolist():
            pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in dev], [])))
            pool = [i for i in pool if grp[i] not in outer_grp]
            if len(pool) < K5:
                missing.append(int(c))
            ref[int(c)] = pool[:K5]
        sup_ids = sorted({i for v in ref.values() for i in v})
        sup_grp = set(grp[sup_ids].tolist())
        train_ids = np.flatnonzero(np.isin(fo, dev) & ~np.isin(qgrp, list(sup_grp)))
        val_ids = np.array([], dtype=np.int64)
        manifest["outer_folds"][k] = {
            "dev_sources": dev,
            "outer_query_ids_n": int(len(outer_ids)),
            "train_query_ids_n": int(len(train_ids)),
            "support_ids_n": len(sup_ids),
            "support_classes_missing_5shot": missing,
            "class_freq_outer": {str(c): int((qy[outer_ids] == c).sum()) for c in labels.tolist()},
            "class_freq_train": {str(c): int((qy[train_ids] == c).sum()) for c in labels.tolist()},
            "source_counts_outer": {s: int((qsrc[outer_ids] == s).sum()) for s in SOURCES},
            "assertions": {
                "support_x_outer_ids": int(len(set(sup_ids) & set(qry[outer_ids].tolist()))),
                "support_x_outer_groups": int(len(sup_grp & outer_grp)),
                "support_x_train_ids": int(len(set(sup_ids) & set(qry[train_ids].tolist()))),
                "support_x_train_groups": int(len(sup_grp & set(qgrp[train_ids].tolist()))),
                "train_x_outer_ids": int(len(set(qry[train_ids].tolist()) & set(qry[outer_ids].tolist()))),
            },
        }
        h = hashlib.sha256(json.dumps({"sup": sup_ids, "train": sorted(qry[train_ids].tolist()),
                                       "outer": sorted(qry[outer_ids].tolist())}).encode()).hexdigest()
        manifest["hash"][f"outer_{k}"] = h

    # 内层（C+：支持集仅 2 训练来源）
    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        outer_grp = set(qgrp[fo == k].tolist())
        for s_in in dev:
            tr_src = [s for s in dev if s != s_in]
            val_ids = np.flatnonzero(fo == s_in)
            val_grp = set(qgrp[val_ids].tolist())
            ref, missing = {}, []
            for c in labels.tolist():
                pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in tr_src], [])))
                pool = [i for i in pool if grp[i] not in outer_grp and grp[i] not in val_grp]
                if len(pool) < K5:
                    missing.append(int(c))
                ref[int(c)] = pool[:K5]
            sup_ids = sorted({i for v in ref.values() for i in v})
            sup_grp = set(grp[sup_ids].tolist())
            pool_ids = np.flatnonzero(np.isin(fo, tr_src))
            train_ids = np.array([q for q in pool_ids if qgrp[q] not in sup_grp], dtype=np.int64)
            present = set(qy[train_ids].tolist())
            C_train = {int(c) for c in labels.tolist() if int((qy[train_ids] == c).sum()) >= 1}
            C_val = set(qy[val_ids].tolist())
            C_eval = C_train & C_val
            manifest["inner_rounds"].append({
                "outer": k, "inner_val": s_in, "inner_train_sources": tr_src,
                "n_train_query": int(len(train_ids)),
                "n_val_query": int(len(val_ids)),
                "support_ids_n": len(sup_ids),
                "support_classes_missing_5shot": missing,
                "n_classes_trainable": len(C_train),
                "n_classes_present_in_val": len(C_val),
                "C_eval_n": len(C_eval),
                "C_eval_coverage": round(len(C_eval) / len(labels), 4),
                "classes_untrainable_but_in_val": sorted(C_val - C_train),
                "assertions": {
                    "support_x_val_ids": int(len(set(sup_ids) & set(qry[val_ids].tolist()))),
                    "support_x_val_groups": int(len(sup_grp & val_grp)),
                    "support_x_outer_ids": int(len(set(sup_ids) & set(qry[fo == k].tolist()))),
                    "support_x_train_ids": int(len(set(sup_ids) & set(qry[train_ids].tolist()))),
                    "train_x_val_ids": int(len(set(qry[train_ids].tolist()) & set(qry[val_ids].tolist()))),
                },
            })

    # 外层 3 轮 C_eval 并集
    for k in SOURCES:
        rounds = [r for r in manifest["inner_rounds"] if r["outer"] == k]
        union = set().union(*[{int(c) for c in labels.tolist()
                               if int(json.dumps(r).count("")) or True} for r in []] ) if False else set()
        # 重新按真实集合计算
        sets = []
        for r in rounds:
            sets.append(set(labels.tolist()) - set(r["support_classes_missing_5shot"]) - set(r["classes_untrainable_but_in_val"]))
        u = set.intersection(*sets) if sets else set()
        manifest["outer_folds"][k]["C_eval_union_3rounds_n"] = len(u)
        manifest["outer_folds"][k]["C_eval_union_3rounds_coverage"] = round(len(u) / len(labels), 4)

    manifest["red_lines"] = [
        "Support ∩ Train Query（id+group）", "Support ∩ Val Query（id+group）",
        "Support ∩ Outer Query", "Support 不参与梯度", "Support 不参与自监督",
        "Support 不参与蒸馏", "Support 不参与频次统计", "Support 不参与早停/阈值",
        "预处理统计仅用训练集", "Outer Query 不参与超参选择"]

    (OUT / "exp020_split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cfg = {
        "arms": ["E0", "E1-r4", "E1-r8", "E2"],
        "seeds": [42, 43, 44],
        "outer_folds": SOURCES,
        "lora_targets": ["blocks.11.attn.qkv", "blocks.11.attn.proj"],
        "lora_alpha": 16, "lora_dropout": 0.05, "weight_decay": 0.01,
        "lr_head": 1e-3, "lr_lora": 5e-4, "batch_size": 32, "epochs": 12,
        "early_stop": {"metric": "inner_C_eval_macro_f1", "patience": 3, "min_delta": 1e-3},
        "lambda_cc_grid": [0.1, 0.3, 0.5, 1.0], "tau": 0.07,
        "freeze": ["patch_embed", "blocks.0..10", "blocks.11 非 LoRA 权重", "norm(final LayerNorm)"],
        "head_params": {"cls": 768 * 118 + 118, "metric": 768 * 128 + 128},
        "lora_params": {"r4": 4 * (768 + 2304) + 4 * (768 + 768),
                        "r8": 8 * (768 + 2304) + 8 * (768 + 768)},
        "no_logit_adjust": True, "no_focal": True, "no_triplet": True, "no_external_modules": True,
    }
    (OUT / "exp020_stage1_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")

    print("outer folds:")
    for k, v in manifest["outer_folds"].items():
        print(f"  {k}: outer={v['outer_query_ids_n']} train={v['train_query_ids_n']} sup={v['support_ids_n']} "
              f"C_eval_union={v['C_eval_union_3rounds_n']}/118 | assertions={v['assertions']}")
    print("inner rounds coverage:", [r["C_eval_coverage"] for r in manifest["inner_rounds"]])
    bad = [r for r in manifest["inner_rounds"] if any(v != 0 for kk, v in r["assertions"].items()
                                                      if kk.endswith("_ids") or kk.endswith("_groups"))]
    print("assertion violations:", len(bad))
    print("head params:", cfg["head_params"], "lora:", cfg["lora_params"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
