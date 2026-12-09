"""P0-1：旧 `SourceClassSampler` 覆盖率审计 + 6 个缺样类的 support 溯源（纯 CPU）。

审计对象：`stage1_v2.py` 的 `SourceClassSampler`（L374–402 / L582–600）——它只用
`len(sources) >= 2` 的类构造 batch，导致**单来源类别完全不进 batch**：
既没有 CE 梯度，也没有对比损失；而 `L_CC` 又在同一批上计算，两边一起归零。

本脚本对 **12 个内层划分 + 4 个外层划分** 逐一切算：
  ① C_train 类数            ② C_multi_source 类数
  ③ C_train − C_multi_source 的类别 ID
  ④ 每类进入 CE 的样本数     ⑤ 每类可作为 L_CC 有效 Anchor 的样本数
  ⑥ 每 epoch 类别覆盖率      ⑦ 每来源采样数
  ⑧ 重复采样率与 group 覆盖
另顺查 H 折 6 个缺样类（廣/斤/解/會/具/守）的 5-shot support 来源分布（排除来源混淆）。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import stage1_v2 as S1

W = S1.W
SOURCES = S1.SOURCES


def per_class_source(train_pos, qy, qsrc, qgrp):
    d = defaultdict(lambda: defaultdict(list))
    for i in train_pos.tolist():
        d[int(qy[i])][str(qsrc[i])].append(int(i))
    return {c: {s: v for s, v in x.items()} for c, x in d.items()}


def audit_split(name: str, train_pos: np.ndarray, qy, qsrc, qgrp, labels, seed: int = 42) -> dict:
    pool = per_class_source(train_pos, qy, qsrc, qgrp)
    C_train = sorted(pool)
    C_multi = sorted(c for c, d in pool.items() if len(d) >= 2)
    C_single = sorted(c for c, d in pool.items() if len(d) == 1)
    sampler = S1.SourceClassSampler(np.asarray(train_pos), qy, qsrc, seed=seed)
    batches = sampler.epoch()

    ce_cnt = Counter()
    anchor_pos = Counter()
    src_cnt = Counter()
    all_ids, groups_seen = [], set()
    for batch in batches:
        pos = np.asarray(batch, dtype=np.int64)
        all_ids.extend(pos.tolist())
        y = qy[pos]
        s = qsrc[pos]
        g = qgrp[pos]
        ce_cnt.update(y.tolist())
        for j in range(len(pos)):
            groups_seen.add(str(g[j]))
            same_y = y == y[j]
            cross_src = s != s[j]
            diff_g = g != g[j]
            if int((same_y & cross_src & diff_g).sum()) > 0:
                anchor_pos.update([int(y[j])])
    total = len(all_ids)
    uniq = len(set(all_ids))
    return {
        "split": name,
        "n_train": int(len(train_pos)),
        "n_classes_C_train": len(C_train),
        "n_classes_multi_source": len(C_multi),
        "n_classes_single_source": len(C_single),
        "single_source_class_ids": [int(c) for c in C_single],
        "classes_with_zero_ce_gradient": [int(c) for c in C_single],
        "n_classes_zero_ce": len(C_single),
        "class_coverage_per_epoch": {"touched": len(ce_cnt), "of_C_train": len(C_train),
                                     "ratio": round(len(ce_cnt) / max(len(C_train), 1), 4)},
        "per_class_ce_samples": {str(c): int(ce_cnt.get(c, 0)) for c in C_train},
        "per_class_cc_anchor_samples": {str(c): int(anchor_pos.get(c, 0)) for c in C_train},
        "per_source_samples": {s: int(src_cnt.get(s, 0)) for s in SOURCES} or
                              {s: int((qsrc[np.asarray(all_ids)] == s).sum()) for s in SOURCES},
        "n_samples_total": total,
        "n_unique_samples": uniq,
        "repeat_rate": round(1.0 - uniq / max(total, 1), 4),
        "group_coverage": {"touched": len(groups_seen),
                           "of_train_groups": len(set(str(x) for x in qgrp[np.asarray(train_pos)])),
                           "ratio": round(len(groups_seen) /
                                          max(len(set(str(x) for x in qgrp[np.asarray(train_pos)])), 1), 4)},
        "batches": len(batches),
        "batch_size_mean": round(total / max(len(batches), 1), 2),
    }


def support_provenance(sd, split) -> dict:
    """H 折（以及其余三折）6 个缺样类的 5-shot support 来源分布。"""
    focus = [107, 126, 209, 135, 38, 90]          # 廣/斤/解/會/具/守
    y_img, src_img, grp_img = sd["y_img"], sd["src_img"], sd["grp_img"]
    out = {}
    for k in SOURCES:
        sup = np.asarray(split["outer"][k]["sup_ids"], dtype=np.int64)
        d = defaultdict(lambda: Counter())
        for i in sup.tolist():
            d[int(y_img[i])][str(src_img[i])] += 1
        out[k] = {str(c): {"n_support": int(sum(d[c].values())) if c in d else 0,
                           "by_source": dict(d[c]) if c in d else {},
                           "groups": len({str(grp_img[j]) for j in sup.tolist()
                                          if int(y_img[j]) == c})}
                  for c in focus}
    return {"focus_classes": focus, "by_fold": out,
            "check": ("B0/B2 的 support 只从该折的 3 个开发来源构建（见 reconstruct_splits 的 dev 过滤），"
                      "不含外层折来源；因此这些类的 support 必须全部落在 {dev sources} 内")}


def main() -> int:
    sd = S1.load_split_raw()
    split = S1.reconstruct_splits(sd)
    qy, qsrc, qgrp, labels = sd["qy"], sd["qsrc"], sd["qgrp"], sd["labels"]
    z = np.load(S1.SPLIT_NPZ, allow_pickle=True)

    inner = []
    man = json.loads((W / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    for i, r in enumerate(man["inner_rounds"]):
        inner.append(audit_split(f"inner_{i}_{r['outer']}_{r['inner_val']}",
                                 np.asarray(z[f"inner_{i}_train"], dtype=np.int64),
                                 qy, qsrc, qgrp, labels))
    outer = [audit_split(f"outer_{k}", np.asarray(z[f"outer_{k}_train"], dtype=np.int64),
                         qy, qsrc, qgrp, labels) for k in SOURCES]

    res = {
        "meta": {
            "bug": "stage1_v2.SourceClassSampler 只用 len(sources)>=2 的类造 batch，单来源类不进 batch",
            "consequence": ("这些类既无 CE 梯度、也无 L_CC；且 L_CC 与 CE 共用同一批，"
                            "故 E0/E1/E2 三臂同时受影响"),
            "fix": "stage2_dualstream.DualStreamSampler：Stream A 走全部 train_pos 自然频次（CE），"
                   "Stream B 才只用多来源类（对比损失）",
        },
        "inner_splits": inner,
        "outer_splits": outer,
        "summary": {
            "n_inner": len(inner),
            "n_outer": len(outer),
            "inner_splits_with_single_source_classes": [
                x["split"] for x in inner if x["n_classes_single_source"] > 0],
            "outer_splits_with_single_source_classes": [
                x["split"] for x in outer if x["n_classes_single_source"] > 0],
            "max_zero_ce_classes": max(x["n_classes_zero_ce"] for x in inner + outer),
            "mean_epoch_class_coverage_inner": round(float(np.mean(
                [x["class_coverage_per_epoch"]["ratio"] for x in inner])), 4),
        },
        "support_provenance": support_provenance(sd, split),
    }
    (W / "sampler_coverage_audit.json").write_text(
        json.dumps(S1.jsonable(res), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    print("\n[H 折单来源类]", outer[2]["single_source_class_ids"],
          "| 覆盖率", outer[2]["class_coverage_per_epoch"])
    print("\n[support 溯源 H 折]",
          json.dumps(res["support_provenance"]["by_fold"]["H"], ensure_ascii=False))
    print("written sampler_coverage_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
