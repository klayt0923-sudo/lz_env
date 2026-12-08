"""EXP020 Stage0：内层支持集隔离可行性 + DINOv2 LoRA 模块名核验（纯 CPU）。"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp019a")
SOURCES = ["X", "G", "H", "L"]
K5 = 5


def inner_support_feasibility():
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    y = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    labels = c3["labels"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])

    cls_car = {}
    for _, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_car.setdefault(int(y[i]), {}).setdefault(src[i], []).append(int(i))

    rounds = []
    for s_out in SOURCES:
        dev = [s for s in SOURCES if s != s_out]
        outer_grp = set(grp[qry[fo == s_out]].tolist())
        for s_in in dev:
            tr = [s for s in dev if s != s_in]
            val_grp = set(grp[qry[fo == s_in]].tolist())
            ref, missing = {}, []
            for c in labels.tolist():
                pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in tr], [])))
                pool = [i for i in pool if grp[i] not in outer_grp and grp[i] not in val_grp]
                if len(pool) < K5:
                    missing.append(int(c))
                ref[int(c)] = pool[:K5]
            trainable = [c for c in labels.tolist() if len(ref[int(c)]) == K5]
            rounds.append({
                "outer": s_out, "inner_val": s_in, "inner_train_sources": tr,
                "n_classes_total": int(len(labels)),
                "n_trainable_classes": len(trainable),
                "n_missing": len(missing),
                "missing_classes": missing,
                "coverage": round(len(trainable) / len(labels), 4),
                "support_ids": int(len({i for v in ref.values() for i in v})),
            })
    common = None
    for r in rounds:
        s = set(c for c in labels.tolist() if r["n_trainable_classes"])
    # 共同可评估类别 = 12 轮都能建 5-shot 的类
    sets = []
    for r in rounds:
        miss = set(r["missing_classes"])
        sets.append(set(labels.tolist()) - miss)
    common = set.intersection(*sets) if sets else set()
    return {"protocol": "两套支持集：外层 S_{-k} 与内层按 2 训练来源重建，互不相同",
            "rounds": rounds,
            "common_evaluable_classes": {
                "n": len(common),
                "coverage": round(len(common) / len(labels), 4),
                "missing_from_common": sorted(set(labels.tolist()) - common)},
            "verdict": ("PASS" if len(common) >= 110 else
                        "CONDITIONAL" if len(common) >= 100 else "FAIL")}


def dinov2_modules():
    import timm
    import torch
    m = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0,
                          img_size=224, dynamic_img_size=True)
    m.eval()
    mp = 'timm:vit_base_patch14_reg4_dinov2.lvd142m' 
    names = {}
    for n, _ in m.named_modules():
        if n.count(".") <= 2:
            names[n] = True
    blk = [n for n in names if n.startswith("encoder.layer.11") or n.startswith("layers.11")]
    attn = sorted({n.split(".")[-1] for n in m.named_modules()
                   if ("layer.11" in n or "layers.11" in n) and n.split(".")[-1] in
                   ("query", "key", "value", "q_proj", "k_proj", "v_proj", "qkv", "proj", "fc1", "fc2", "dense")})
    n_params = sum(p.numel() for p in m.parameters())
    linears = [(n, tuple(p.shape)) for n, p in m.named_modules()
               if isinstance(p, torch.nn.Linear) and ("layer.11" in n or "layers.11" in n)]
    return {"model_path": mp, "n_params_total": int(n_params),
            "last_block_module_names": sorted(blk)[:20],
            "last_block_leaf_names": attn,
            "last_block_linears": [{"name": n, "shape": list(s)} for n, s in linears],
            "lora_recommendation": [n for n, _ in linears]}


def main() -> int:
    out = {"inner_support": inner_support_feasibility(), "dinov2": dinov2_modules()}
    (OUT / "exp020_stage0_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    s = out["inner_support"]
    print("=== 内层支持集（2 训练来源重建） ===")
    for r in s["rounds"]:
        print(f"  outer={r['outer']} val={r['inner_val']} train={r['inner_train_sources']} "
              f"trainable={r['n_trainable_classes']}/118 missing={r['n_missing']} "
              f"ids={r['support_ids']}")
    print("  common evaluable:", s["common_evaluable_classes"])
    print("  verdict:", s["verdict"])
    print("=== DINOv2 ===")
    d = out["dinov2"]
    print("  params:", d.get("n_params_total"))
    print("  last-block linears:", [x["name"] for x in d.get("last_block_linears", [])])
    print("  leaves:", d.get("last_block_leaf_names"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
