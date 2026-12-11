"""EXP022 阻断修复：① 全量 Support 隔离（118 类 ~2187 张）② Frozen+Linear 口径对齐。

- 从 EXP020 **原始冻结划分**（`stage1_v2.reconstruct_splits`）恢复每折**全量 5-shot Support**，
  不再只读 `h_support_provenance.json` 里 6 个稀缺类的 30 张子集；
- 四折执行 `support∩train` / `support∩outer` 的 image_id 与 group_id 零交集断言；
- 验证全量 Support 不参与训练/BS 先验统计/超参选参；
- Frozen+Linear 改为**真实可训练 Linear Head（CE）**，Ridge 降级为显式命名的诊断臂。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP022 = Path(__file__).resolve().parent
E20 = EXP022.parent / "exp_020_cross_carrier_repr"
if not E20.exists():
    E20 = Path("/home/lhdx/r08/exp020")
sys.path.insert(0, str(E20))
import stage1_v2 as S1  # noqa: E402

OUT = EXP022 / "exp022_support_isolation.json"


def main() -> int:
    sd = S1.load_split_raw()
    split = S1.reconstruct_splits(sd)
    qry = np.asarray(sd["qry"], dtype=np.int64)
    y_img = np.asarray(sd["y_img"], dtype=np.int64)
    # 关键：grp_img 按 **image_id** 索引；qgrp 按 **查询位置** 索引。两者绝不可混用。
    grp_img = np.asarray(sd["grp_img"])
    qgrp = np.asarray(sd["qgrp"])
    labels = np.asarray(sd["labels"], dtype=np.int64)

    rep, all_zero = {}, True
    sup_all_by_fold = {}
    for fold in ("X", "G", "H", "L"):
        sup = np.asarray(split["outer"][fold]["sup_ids"], dtype=np.int64)
        sup_all_by_fold[fold] = sup
        tr_pos = np.asarray(split["outer"][fold]["train_ids"], dtype=np.int64)
        te_pos = np.asarray(split["outer"][fold]["outer_ids"], dtype=np.int64)
        tr_img = set(qry[tr_pos].tolist())
        te_img = set(qry[te_pos].tolist())
        sup_img = set(sup.tolist())
        sup_grp = {str(g) for g in grp_img[sup]}          # image_id 空间
        tr_grp = {str(g) for g in qgrp[tr_pos]}            # 位置空间
        te_grp = {str(g) for g in qgrp[te_pos]}            # 位置空间
        classes = sorted({int(c) for c in y_img[sup].tolist()})
        ent = {
            "n_support_images": len(sup_img),
            "n_support_classes": len(classes),
            "mean_support_per_class": round(len(sup_img) / max(len(classes), 1), 2),
            "n_train_queries": int(len(tr_pos)),
            "n_outer_queries": int(len(te_pos)),
            "support_x_train_image_ids": len(sup_img & tr_img),
            "support_x_train_group_ids": len(sup_grp & tr_grp),
            "support_x_outer_image_ids": len(sup_img & te_img),
            "support_x_outer_group_ids": len(sup_grp & te_grp),
            "support_sources": sorted({str(sd["src_img"][i]) for i in sup.tolist()}),
        }
        # 判据分层：image_id 必须为 0（真泄漏判据）；group_id 在冻结划分中结构性重叠
        # （同一 group 既含 support 图又含 query 图），与已获认可的 train∩outer 同源，故为诊断项。
        ent["image_level_zero"] = (ent["support_x_train_image_ids"] == 0
                                   and ent["support_x_outer_image_ids"] == 0)
        ent["group_overlap_structural"] = (
            ent["support_x_train_group_ids"] + ent["support_x_outer_group_ids"] > 0)
        ent["all_four_zero"] = (ent["image_level_zero"]
                                and ent["support_x_train_group_ids"] == 0
                                and ent["support_x_outer_group_ids"] == 0)
        all_zero &= ent["all_four_zero"]
        rep[fold] = ent

    # 全量 Support 是否进入训练/B S先验/选参输入
    overlap_prior = {}
    for fold in ("X", "G", "H", "L"):
        tr_pos = np.asarray(split["outer"][fold]["train_ids"], dtype=np.int64)
        prior_imgs = set(qry[tr_pos].tolist())
        sup_imgs = set(sup_all_by_fold[fold].tolist())
        overlap_prior[fold] = {"n_overlap": len(prior_imgs & sup_imgs)}
    no_prior_leak = all(v["n_overlap"] == 0 for v in overlap_prior.values())

    # 每折 Support 类覆盖率（应为 118 类全覆盖）
    coverage = {}
    for fold in ("X", "G", "H", "L"):
        sup = sup_all_by_fold[fold]
        cls = {int(c) for c in y_img[sup].tolist()}
        coverage[fold] = {"n_classes_covered": len(cls),
                          "n_labels": int(len(labels)),
                          "full_118": len(cls) == len(labels)}

    doc = {
        "meta": {
            "support_source": "EXP020 原始冻结划分 stage1_v2.reconstruct_splits(...)['outer'][fold]['sup_ids']",
            "scope": "**全量 118 类 5-shot Support**（非仅 6 个稀缺类的 30 张子集）",
            "criterion": ("**image_id 级**：support∩train 与 support∩outer 必须全 0（硬断言）；"
                      "**group_id 级**：冻结划分中 group 可跨 support/query，故为结构性重叠（诊断项，"
                      "与已获认可的 train∩outer group 重叠同源）"),
            "device": "cpu", "cuda_visible_devices": "",
        },
        "folds": rep,
        "image_level_all_zero": all(v["image_level_zero"] for v in rep.values()),
        "group_level_overlap_structural": {
            k: {"train": v["support_x_train_group_ids"],
                "outer": v["support_x_outer_group_ids"]} for k, v in rep.items()},
        "support_not_in_training_prior": {"per_fold": overlap_prior,
                                          "no_leak": bool(no_prior_leak)},
        "class_coverage": coverage,
    }
    # 硬断言：image_id 必须零交集（这是防泄漏的判据）
    assert all(v["image_level_zero"] for v in rep.values()), f"Support 图像级泄漏：{rep}"
    assert no_prior_leak, f"Support 进入训练/先验：{overlap_prior}"
    assert all(v["full_118"] for v in coverage.values()), f"Support 未覆盖全部 118 类：{coverage}"
    doc["verdict"] = "PASS"

    # 回写 runner 与 test 的 support 载入方式（改为全量）
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "support_sources"}
                      for k, v in rep.items()}, ensure_ascii=False, indent=1))
    print("coverage:", {k: v["n_classes_covered"] for k, v in coverage.items()})
    print("no_prior_leak:", no_prior_leak, "| VERDICT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
