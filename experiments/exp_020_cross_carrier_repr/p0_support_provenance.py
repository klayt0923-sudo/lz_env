"""6 个极端稀缺/零查询类的 5-shot support 完整溯源 + 隔离检查（纯 CPU）。

输出 `h_support_provenance.json`：对 `廣(107) / 斤(126) / 解(209) / 會(135) / 具(38) / 守(90)`
逐折给出：
  * 5-shot support 的 **image_id 清单**（exp_008 缓存的行号，与 dev 查询同一 id 空间）与相对路径；
  * **来源分布**（必须全部落在该折的 3 个开发来源内，不得出现外层折来源）；
  * **group_id 清单**；
  * **隔离检查**：support ∩ 外层查询（image_id / group_id 双零）、support ∩ 训练查询（双零）、
    support 内部 group 是否互不相同。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

import stage1_v2 as S1

W = S1.W
SOURCES = S1.SOURCES
FOCUS = [107, 126, 209, 135, 38, 90]


def main() -> int:
    sd = S1.load_split_raw()
    split = S1.reconstruct_splits(sd)
    y_img, src_img, grp_img, paths = sd["y_img"], sd["src_img"], sd["grp_img"], sd["paths"]
    qry, qy = sd["qry"], sd["qy"]      # 位置 -> D 空间 image_id；位置的标签用 qy
    names = json.loads((W / "class_names_118.json").read_text(encoding="utf-8"))["names"]

    res = {"focus_classes": [{"class_id": c, "char": names.get(str(c), "?")} for c in FOCUS],
           "meta": {"id_space": "exp_008 dinov2.npz 行号（与 dev 查询 qry_idx 同一空间）",
                    "support_definition": "每类每折固定 5 张 group-disjoint support，"
                                          "由 folds_5shot_cache.json 提供，只从该折的开发来源池挑选",
                    "zero_gradient_red_line": "support 全程只用于闭式评测，不参与任何梯度/早停/超参"},
           "by_fold": {}}

    for k in SOURCES:
        dev = split["outer"][k]["dev"]
        sup = np.asarray(split["outer"][k]["sup_ids"], dtype=np.int64)
        outer_pos = np.asarray(split["outer"][k]["outer_ids"], dtype=np.int64)
        train_pos = np.asarray(split["outer"][k]["train_ids"], dtype=np.int64)
        outer_img_ids = set(qry[outer_pos].tolist())
        train_img_ids = set(qry[train_pos].tolist())
        outer_ids = outer_img_ids
        train_ids = train_img_ids
        outer_groups = {str(grp_img[i]) for i in outer_img_ids}
        train_groups = {str(grp_img[i]) for i in train_img_ids}
        blk = {"dev_sources": dev, "n_support_total": int(len(sup)), "classes": {}}
        for c in FOCUS:
            ids = [int(i) for i in sup.tolist() if int(y_img[i]) == int(c)]
            srcs = Counter(str(src_img[i]) for i in ids)
            grps = [str(grp_img[i]) for i in ids]
            blk["classes"][str(c)] = {
                "char": names.get(str(c), "?"),
                "n_support": len(ids),
                "support_image_ids": ids,
                "support_rel_paths": [str(paths[i]) for i in ids],
                "source_distribution": dict(srcs),
                "group_ids": grps,
                "n_distinct_groups": len(set(grps)),
                "all_groups_distinct": bool(len(set(grps)) == len(grps)),
                "all_sources_in_dev": bool(set(srcs) <= set(dev)),
                "isolation": {
                    "support_x_outer_image_ids": len(set(ids) & outer_ids),
                    "support_x_outer_group_ids": len(set(grps) & outer_groups),
                    "support_x_train_image_ids": len(set(ids) & train_ids),
                    "support_x_train_group_ids": len(set(grps) & train_groups),
                },
                "queries_in_train_fold": int((qy[train_pos] == int(c)).sum()),
                "queries_in_outer_fold": int((qy[outer_pos] == int(c)).sum()),
            }
        # 折级汇总：所有 118 类的 support 隔离必须全零
        blk["fold_isolation_summary"] = {
            "support_x_outer_image_ids": len(set(int(i) for i in sup.tolist()) & outer_ids),
            "support_x_outer_group_ids": len({str(grp_img[i]) for i in sup.tolist()} & outer_groups),
            "support_x_train_image_ids": len(set(int(i) for i in sup.tolist()) & train_ids),
            "support_x_train_group_ids": len({str(grp_img[i]) for i in sup.tolist()} & train_groups),
        }
        res["by_fold"][k] = blk

    # 结论：这 6 类在 4 折里的 support 是否都齐 5 张、是否都只来自开发来源、是否都隔离干净
    checks = {}
    for k in SOURCES:
        for c in FOCUS:
            r = res["by_fold"][k]["classes"][str(c)]
            tag = f"{k}/{c}"
            checks[tag] = {"n5": r["n_support"] == 5, "dev_only": r["all_sources_in_dev"],
                           "groups_distinct": r["all_groups_distinct"],
                           "isolated": all(v == 0 for v in r["isolation"].values())}
    res["checks"] = {
        "all_have_5_support": all(v["n5"] for v in checks.values()),
        "all_support_from_dev_sources_only": all(v["dev_only"] for v in checks.values()),
        "all_support_groups_distinct": all(v["groups_distinct"] for v in checks.values()),
        "all_isolation_zero": all(v["isolated"] for v in checks.values()),
        "per_fold_class": checks,
    }
    res["verdict"] = "PASS" if all([res["checks"]["all_have_5_support"],
                                    res["checks"]["all_support_from_dev_sources_only"],
                                    res["checks"]["all_support_groups_distinct"],
                                    res["checks"]["all_isolation_zero"]]) else "FAIL"

    (W / "h_support_provenance.json").write_text(
        json.dumps(S1.jsonable(res), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res["checks"].items() if k != "per_fold_class"},
                     ensure_ascii=False, indent=2))
    print("\n[H 折 6 类 support]")
    for c in FOCUS:
        r = res["by_fold"]["H"]["classes"][str(c)]
        print(f"  {c:3d} {r['char']}: n={r['n_support']} 来源={r['source_distribution']} "
              f"groups={r['n_distinct_groups']} 训练查询={r['queries_in_train_fold']} "
              f"评测查询={r['queries_in_outer_fold']} isolation={r['isolation']}")
    print("\n折级隔离：", json.dumps(res["by_fold"]["H"]["fold_isolation_summary"], ensure_ascii=False))
    print("VERDICT:", res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
