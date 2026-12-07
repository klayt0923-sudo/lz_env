"""EXP019-A Stage 1 · P0-1 上游候选池与支撑集来源追溯审计（纯 CPU，只读）

硬门控：内层每轮只剩 2 个训练来源时，118 类是否都能构建**合法**支撑集？
  · 合法 = 支撑图来源 ∈ 内层训练来源集合，且与 query group 不相交
  · 严禁静默跳过 / 严禁借外层图 / 严禁改冻结外层支持集

输出：candidate_support_provenance.json + nested_split_audit.json 所需的统计
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp019a")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    print("dinov2.npz keys:", list(D.keys()))
    y = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    path = np.asarray([str(p) for p in D["path"]])
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())

    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    labels = c3["labels"].astype(np.int64)

    report = {"phase": "P0-1 provenance", "checks": {}}

    # ---------- ① 每个折的支撑集来源构成 ----------
    fold_sup_src = {}
    class_sup_by_fold = {}
    for fname, info in folds.items():
        sup = np.asarray(info["sup"], dtype=np.int64)
        srcs = Counter(src[sup].tolist())
        fold_sup_src[fname] = {k: int(v) for k, v in srcs.items()}
        by_cls = defaultdict(list)
        for i in sup:
            by_cls[int(y[i])].append(int(i))
        class_sup_by_fold[fname] = by_cls

    report["checks"]["fold_support_source_composition"] = fold_sup_src

    # ---------- ② 每折 query 的来源构成 ----------
    # 折标签由 query 的来源决定
    qry_src_by_fold = {}
    for fname in folds:
        # 用 c3 的 fold 字段反推更稳；这里先看支撑来源，query 用下面 c3 的 fold
        pass
    fo = np.asarray([str(x) for x in c3["fold"]])
    fold_qry_src = {f: {k: int(v) for k, v in Counter(src[c3["qry_idx"][fo == f]].tolist()).items()}
                    for f in sorted(set(fo.tolist()))}
    report["checks"]["fold_query_source_composition"] = fold_qry_src

    # ---------- ③ 类 × 来源 的支撑可用性 ----------
    cls_src_sup = defaultdict(lambda: defaultdict(list))
    for fname, by_cls in class_sup_by_fold.items():
        for c, idxs in by_cls.items():
            for i in idxs:
                cls_src_sup[c][src[i]].append((fname, i))

    carriers = sorted({s for f in fold_sup_src for s in fold_sup_src[f]})
    report["checks"]["carriers_in_support"] = carriers
    availability = {}
    for c in labels.tolist():
        availability[int(c)] = {car: len(cls_src_sup[int(c)].get(car, [])) for car in carriers}
    report["checks"]["class_support_availability_by_carrier"] = availability

    # ---------- ④ 内层 2 来源可行性（核心门控） ----------
    SOURCES = ["X", "G", "H", "L"]
    feasibility = []
    for s_out in SOURCES:
        dev = [s for s in SOURCES if s != s_out]
        for s_in in dev:
            train_src = [s for s in dev if s != s_in]
            # 每类可用支撑：来源 ∈ train_src
            ok1, ok5, bad = 0, 0, []
            for c in labels.tolist():
                n_sup = sum(len(cls_src_sup[int(c)].get(s, [])) for s in train_src)
                if n_sup >= 1:
                    ok1 += 1
                if n_sup >= 5:
                    ok5 += 1
                else:
                    bad.append({"class": int(c), "n_sup_available": int(n_sup),
                                "by_carrier": {s: len(cls_src_sup[int(c)].get(s, [])) for s in SOURCES}})
            feasibility.append({
                "outer_held": s_out, "inner_val": s_in, "inner_train_sources": train_src,
                "n_classes": len(labels),
                "classes_with_ge1_support": ok1,
                "classes_with_ge5_support": ok5,
                "classes_missing_5shot": bad[:20],
                "n_classes_missing_5shot": len(bad),
            })
    report["checks"]["inner_two_source_feasibility"] = feasibility

    gate_5 = all(f["n_classes_missing_5shot"] == 0 for f in feasibility)
    gate_1 = all(f["classes_with_ge1_support"] == len(labels) for f in feasibility)
    report["gate"] = {
        "all_classes_have_5shot_from_inner_train_sources": bool(gate_5),
        "all_classes_have_ge1_support_from_inner_train_sources": bool(gate_1),
        "verdict": "PASS" if gate_1 else "STOP",
    }

    (OUT / "candidate_support_provenance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report["checks"]["fold_support_source_composition"], ensure_ascii=False))
    print(json.dumps(report["checks"]["fold_query_source_composition"], ensure_ascii=False))
    print()
    print(f"{'outer':>6} {'inner_val':>10} {'train_src':>16} {'>=1 sup':>8} {'>=5 sup':>8} {'missing5':>9}")
    for f in feasibility:
        print(f"{f['outer_held']:>6} {f['inner_val']:>10} {str(f['inner_train_sources']):>16} "
              f"{f['classes_with_ge1_support']:>8} {f['classes_with_ge5_support']:>8} "
              f"{f['n_classes_missing_5shot']:>9}")
    print()
    print("GATE:", report["gate"]["verdict"])
    return 0 if gate_1 else 2


if __name__ == "__main__":
    raise SystemExit(main())
