"""Step 1 · O1 组隔离 CPU 硬审计（协议：Fixed-Support, Nested Query-Source LOCO Protocol）。

对每个外层留出来源 k：
  S_{-k} = 仅来自其余 3 个开发来源的 118 类 × 5-shot 参考库（确定性构建，不按 M0 表现重选）
校验：
  ① Support IDs ∩ Outer Query IDs = ∅；Support Groups ∩ Outer Query Groups = ∅
  ② Support IDs ∩ Inner-Val Query IDs = ∅；Support Groups ∩ Inner-Val Query Groups = ∅
     若与内层开发查询池冲突 → 允许从内层池排除并记录
输出 o1_reference_query_disjoint_audit.json
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp019a")
SOURCES = ["X", "G", "H", "L"]
K5 = 5


def main() -> int:
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    y = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    path = np.asarray([str(p) for p in D["path"]])
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    labels = c3["labels"].astype(np.int64)
    qry_idx = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])

    # 每类每载体的全部候选支撑图（来自冻结 5-shot 资产）
    cls_car = defaultdict(lambda: defaultdict(list))
    for fname, info in folds.items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_car[int(y[i])][src[i]].append(int(i))
    for c in cls_car:
        for s in cls_car[c]:
            cls_car[c][s] = sorted(set(cls_car[c][s]))

    audit = {
        "protocol": "Fixed-Support, Nested Query-Source LOCO Protocol",
        "protocol_caveat": "固定 5-shot 参考库 S_{-k} 仅取自 3 个开发来源；内层验证来源的图像可出现在参考库中，"
                           "但参考库属评测定义、不参与任何拟合。不得称为 Strict Source-Disjoint Training。",
        "n_queries": int(len(y)), "n_classes": int(len(labels)),
        "per_outer": {},
    }

    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        outer_grp_all = set(grp[qry_idx[fo == k].tolist()].tolist())
        ref, missing = {}, []
        for c in labels.tolist():
            pool = []
            for s in dev:
                pool += cls_car[int(c)].get(s, [])
            pool = sorted(pool)
            # 硬约束：支撑 group 不得出现在外层查询 group 中（不删减外层评测集）
            pool_ok = [i for i in pool if grp[i] not in outer_grp_all]
            if len(pool_ok) < K5:
                missing.append({"class": int(c), "n_available": len(pool),
                                "n_after_group_filter": len(pool_ok)})
            ref[int(c)] = pool_ok[:K5]
        sup_ids = np.asarray(sorted({i for v in ref.values() for i in v}), dtype=np.int64)
        sup_grp = set(grp[sup_ids].tolist())

        outer_ids = set(qry_idx[fo == k].tolist())
        outer_grp = set(grp[list(outer_ids)].tolist())

        inner_val = {}
        for s_in in dev:
            ids = set(qry_idx[fo == s_in].tolist())
            gs = set(grp[list(ids)].tolist())
            conflict_ids = ids & set(sup_ids.tolist())
            conflict_grps = gs & sup_grp
            kept = ids - conflict_ids
            kept = {i for i in kept if grp[i] not in sup_grp}
            inner_val[s_in] = {
                "n_queries_before": len(ids),
                "n_excluded_id_conflict": len(conflict_ids),
                "n_excluded_group_conflict": len(ids) - len(conflict_ids) - len(kept),
                "n_queries_after": len(kept),
                "id_overlap_after": len(kept & set(sup_ids.tolist())),
                "group_overlap_after": len({grp[i] for i in kept} & sup_grp),
                "pass_after_exclusion": (len(kept & set(sup_ids.tolist())) == 0
                                          and len({grp[i] for i in kept} & sup_grp) == 0),
            }

        # 内层开发查询池排除（与参考库 group 冲突者）
        dev_ids = set().union(*[set(qry_idx[fo == s].tolist()) for s in dev])
        dev_grp = {i: grp[i] for i in dev_ids}
        excl = sorted([i for i in dev_ids if dev_grp[i] in sup_grp])

        sha = hashlib.sha256(
            json.dumps({str(c): ref[c] for c in sorted(ref)}, sort_keys=True).encode()).hexdigest()

        audit["per_outer"][k] = {
            "outer_source": k, "dev_sources": dev,
            "reference_library": {
                "n_classes": len(ref),
                "classes_with_5shot": int(sum(1 for v in ref.values() if len(v) == K5)),
                "missing_classes": missing,
                "support_ids_unique": int(len(sup_ids)),
                "support_groups_unique": int(len(sup_grp)),
                "sha256": sha,
                "per_class_sizes": {str(c): len(ref[c]) for c in sorted(ref)},
            },
            "outer_checks": {
                "n_outer_queries": len(outer_ids),
                "id_overlap": len(outer_ids & set(sup_ids.tolist())),
                "group_overlap": len(outer_grp & sup_grp),
                "pass": (len(outer_ids & set(sup_ids.tolist())) == 0 and len(outer_grp & sup_grp) == 0),
            },
            "inner_val_checks": inner_val,
            "inner_pool_exclusion": {
                "inner_pool_before": len(dev_ids),
                "excluded_for_group_conflict": len(excl),
                "inner_pool_after": len(dev_ids) - len(excl),
                "excluded_ids_sample": excl[:20],
            },
        }

    gates = {
        "all_outer_pass": all(v["outer_checks"]["pass"] for v in audit["per_outer"].values()),
        "all_inner_val_pass_after_exclusion": all(vv["pass_after_exclusion"]
                                      for v in audit["per_outer"].values()
                                      for vv in v["inner_val_checks"].values()),
        "all_classes_have_5shot": all(not v["reference_library"]["missing_classes"]
                                      for v in audit["per_outer"].values()),
    }
    gates["verdict"] = "PASS" if all(gates[k] for k in
                                     ("all_outer_pass", "all_inner_val_pass_after_exclusion",
                                      "all_classes_have_5shot")) else "FAIL"
    audit["gates"] = gates
    audit["metadata_corrections"] = {
        "class_108_support_by_carrier": {"X": len(cls_car[108].get("X", [])),
                                         "G": len(cls_car[108].get("G", [])),
                                         "H": len(cls_car[108].get("H", [])),
                                         "L": len(cls_car[108].get("L", []))},
        "class_98_support_by_carrier": {"X": len(cls_car[98].get("X", [])),
                                        "G": len(cls_car[98].get("G", [])),
                                        "H": len(cls_car[98].get("H", [])),
                                        "L": len(cls_car[98].get("L", []))},
        "blocked_rounds_missing_any": "4/12",
        "rounds_not_5shot_complete": "10/12",
    }

    (OUT / "o1_reference_query_disjoint_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(audit["gates"], ensure_ascii=False, indent=2))
    print("class 98:", audit["metadata_corrections"]["class_98_support_by_carrier"])
    print("class 108:", audit["metadata_corrections"]["class_108_support_by_carrier"])
    for k, v in audit["per_outer"].items():
        rl = v["reference_library"]
        print(f"outer={k} dev={v['dev_sources']} sup_ids={rl['support_ids_unique']} "
              f"missing={len(rl['missing_classes'])} outer_overlap={v['outer_checks']['id_overlap']}/"
              f"{v['outer_checks']['group_overlap']} inner_pool_excl={v['inner_pool_exclusion']['excluded_for_group_conflict']}")
    return 0 if gates["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
