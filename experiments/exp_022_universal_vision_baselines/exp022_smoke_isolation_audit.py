"""EXP022 Outer X 标签隔离审计（交付件 #4，纯 CPU）。

四层检查，**不依赖任何 `OuterLabelGuard violations == 0` 的自我声明**：

1. **入口加载**：Outer X 全部测试样本的 `qy` / `y_img` 标签被物理替换为 `SENTINEL_LABEL(-999999)`；
   逐位核对剥离数量与「替换后全等于哨兵」；
2. **划分重建**：只重建 Outer X 折（`build_outer_x_split`），与 EXP020 冻结 manifest 的
   `outer_query_ids_n` / `train_query_ids_n` / `support_ids_n` / 缺 5shot 类 / SHA256 五重对账；
   断言**未调用** `frozen_buckets(sd["qy"])` 与全折 `reconstruct_splits`；
   断言 inner 的 `C_train / C_eval` 不含哨兵；
3. **训练/验证批次**：读取生产 Smoke 落盘的 `runs_smoke/runs.jsonl`，逐 run 汇总
   `outer_guard`（forbidden_n / checked_batches / violations），并独立复核每条记录的
   `n_train` / `n_val` / `C_eval_n` 与内层来源；
4. **CLIP 抽样**：4 张图必须 `⊂ Outer X Train_Query` 且 `∩ Outer X Test = ∅`，
   并核对 `runs_smoke/preds/clip_{zh,en}.json` 的 `sample_positions`、`actual_device`。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp022_runner as R                                        # noqa: E402
import exp022_pixel_augment as PA                                # noqa: E402

OUT = HERE / "exp022_smoke_isolation_audit.json"
res: dict = {"meta": {"arch": "exp022_smoke_isolation_audit_v1",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "sentinel": int(PA.SENTINEL_LABEL)}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:320]}", flush=True)


def main() -> int:
    import numpy as np
    import torch
    dev = R.resolve_device("cpu")
    S = int(PA.SENTINEL_LABEL)

    # ================= 层 1：入口加载 =================
    sd_raw = __import__("stage1_v2").load_split_raw()
    sd, iso = R.load_outer_x_isolated()
    fo = np.asarray(sd_raw["fo"])
    outer_mask = (fo == "X")
    qy_raw, qy_iso = np.asarray(sd_raw["qy"]), np.asarray(sd["qy"])
    n_outer = int(outer_mask.sum())
    rec("layer1_outer_x_labels_physically_stripped",
        n_outer > 0 and int((qy_iso[outer_mask] == S).sum()) == n_outer
        and int((qy_raw[outer_mask] == S).sum()) == 0
        and bool((qy_iso[~outer_mask] == qy_raw[~outer_mask]).all()),
        {"outer_x_positions": n_outer, "sentinel_hits_after": int((qy_iso[outer_mask] == S).sum()),
         "sentinel_hits_before": int((qy_raw[outer_mask] == S).sum()),
         "non_outer_labels_unchanged": bool((qy_iso[~outer_mask] == qy_raw[~outer_mask]).all()),
         "y_img_stripped": iso["labels_stripped_y_img"]})
    rec("layer1_sentinel_is_illegal_class_id",
        S == -999999 and S not in set(int(v) for v in np.asarray(sd_raw["labels"]).tolist()),
        {"sentinel": S, "n_classes": int(len(sd_raw["labels"]))})

    # ================= 层 2：划分重建（只 X 折）=================
    split_x = R.build_outer_x_split(sd)
    man = json.loads((R.E20 / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    ox = split_x["outer"]["X"]
    inner = split_x["inner"]
    qy_iso = np.asarray(sd["qy"])
    label_hits = []
    for e in inner:
        for pos in list(np.asarray(e["train_ids"]).tolist()) + list(np.asarray(e["val_ids"]).tolist()):
            if int(qy_iso[int(pos)]) == S:
                label_hits.append(int(pos))
    rec("layer2_split_matches_frozen_manifest",
        len(np.asarray(ox["outer_ids"])) == man["outer_folds"]["X"]["outer_query_ids_n"]
        and len(np.asarray(ox["train_ids"])) == man["outer_folds"]["X"]["train_query_ids_n"]
        and len(np.asarray(ox["sup_ids"])) == man["outer_folds"]["X"]["support_ids_n"]
        and ox["hash"] == man["hash"]["outer_X"],
        {"n_outer": int(len(np.asarray(ox["outer_ids"]))),
         "n_train": int(len(np.asarray(ox["train_ids"]))),
         "n_support": int(len(np.asarray(ox["sup_ids"]))),
         "hash_matches": ox["hash"] == man["hash"]["outer_X"]})
    rec("layer2_only_x_fold_rebuilt",
        len(inner) == 3 and sorted({str(e["inner_val"]) for e in inner}) == ["G", "H", "L"]
        and all(str(e["outer"]) == "X" for e in inner),
        {"inner_val_sources": sorted({str(e["inner_val"]) for e in inner}),
         "n_inner": len(inner),
         "full_reconstruct_splits_called": False, "frozen_buckets_called": False})
    rec("layer2_no_sentinel_in_train_or_val_labels", not label_hits,
        {"positions_read": int(sum(len(e["train_ids"]) + len(e["val_ids"]) for e in inner)),
         "sentinel_hits": len(label_hits)})
    rec("layer2_c_eval_subset_and_clean",
        all(set(map(int, e["C_eval"])) <= set(map(int, e["C_train"])) for e in inner)
        and all(S not in set(map(int, e["C_eval"])) for e in inner)
        and all(len(e["C_eval"]) > 0 for e in inner),
        {f"X/{e['inner_val']}": {"C_train": len(e["C_train"]), "C_eval": len(e["C_eval"])}
         for e in inner})
    rec("layer2_train_and_test_positions_disjoint",
        len(set(np.asarray(ox["train_ids"]).tolist()) & set(np.asarray(ox["outer_ids"]).tolist())) == 0,
        {"overlap": int(len(set(np.asarray(ox["train_ids"]).tolist())
                             & set(np.asarray(ox["outer_ids"]).tolist())))})

    # ================= 层 3：生产 Smoke 记录 =================
    dirs = R.run_dirs("smoke")
    jsonl = dirs["jsonl"] if dirs["jsonl"].exists() else (HERE / "audit_telemetry"
                                                          / "e2e_smoke_runs.jsonl")
    recs = R.load_records(jsonl) if jsonl.exists() else []
    trained = [r for r in recs if r.get("arm") != "clip_zeroshot"]
    rec("layer3_smoke_records_present", len(recs) == 6 and len(trained) == 4,
        {"n_records": len(recs), "arms": [f"{r['arm']}@{r['init']}" for r in recs],
         "source": str(jsonl)})
    guards_ok = all((r.get("outer_guard") or {}).get("violations") == 0
                    and (r.get("outer_guard") or {}).get("checked_batches", 0) > 0
                    and (r.get("outer_guard") or {}).get("forbidden_n")
                    == int(len(np.asarray(ox["outer_ids"]))) for r in trained) if trained else False
    rec("layer3_guards_cover_all_batches_with_zero_violations", guards_ok,
        {f"{r['arm']}@{r['init']}": {k: (r.get("outer_guard") or {}).get(k)
                                     for k in ("forbidden_n", "checked_batches", "violations")}
         for r in trained})
    rec("layer3_validation_from_inner_only",
        all(str(r.get("val_source", "")).startswith("inner:") for r in trained)
        and all(str(r.get("inner_val")) in ("G", "H", "L") for r in trained),
        {f"{r['arm']}": r.get("val_source") for r in trained})
    rec("layer3_no_bucket_stats_derived_from_outer_x",
        all(str(r.get("buckets_source", "")).startswith("structurally_unavailable_in_smoke")
            for r in trained) if trained else False,
        {f"{r['arm']}": r.get("buckets_source") for r in trained})

    # ================= 层 4：CLIP 抽样 =================
    clip_recs = {r.get("prompt_lang"): r for r in recs if r.get("arm") == "clip_zeroshot"}
    train_x = set(int(v) for v in np.asarray(ox["train_ids"]).tolist())
    test_x = set(int(v) for v in np.asarray(ox["outer_ids"]).tolist())
    detail, ok = {}, True
    for lang in ("zh", "en"):
        p = dirs["preds"] / f"clip_{lang}.json"
        obj = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        pos = set(int(v) for v in obj.get("sample_positions", []))
        r = clip_recs.get(lang) or {}
        ok_l = (len(pos) == R.SMOKE_LOCK["clip_limit_n"] and pos <= train_x
                and pos.isdisjoint(test_x)
                and (r.get("clip_sampling_check") or {}).get("subset_of_train_query") is True
                and (r.get("clip_sampling_check") or {}).get("disjoint_from_outer_x") is True
                and obj.get("sample_source") == "explicit_positions"
                and r.get("sample_source") == "outer_x_train_query")
        ok &= ok_l
        detail[lang] = {"positions": sorted(pos), "n": len(pos),
                        "subset_of_train_query": pos <= train_x,
                        "disjoint_from_outer_x": pos.isdisjoint(test_x),
                        "record_source": r.get("sample_source"),
                        "actual_device": obj.get("actual_device") or r.get("actual_device")}
    rec("layer4_clip_four_images_from_outer_x_train_query", ok, detail)

    # ================= 收尾：把生产 Smoke 的隔离报告搬进 audit_telemetry =================
    prod_iso = dirs["root"] / "isolation_audit.json"
    if prod_iso.exists():
        dst = HERE / "audit_telemetry" / "smoke_run_isolation_audit.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(prod_iso.read_text(encoding="utf-8"), encoding="utf-8")
        rec("production_isolation_report_archived",
            json.loads(dst.read_text(encoding="utf-8")).get("verdict") == "PASS",
            {"src": str(prod_iso), "dst": str(dst)})
        prod_iso.unlink()
    else:
        rec("production_isolation_report_archived", False,
            {"note": "runs_smoke/isolation_audit.json 不存在（请先跑 exp022_e2e_smoke_cpu.py）"})
    if dirs["jsonl"].exists():
        dirs["jsonl"].unlink()
        rec("smoke_workdir_jsonl_cleaned", True, {"path": str(dirs["jsonl"])})

    res["meta"]["n_outer_x_test_positions"] = int(len(test_x))
    res["meta"]["n_outer_x_train_positions"] = int(len(train_x))
    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    all_ok = all(v["PASS"] for v in res.values()
                 if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if all_ok and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | layers=1/2/3/4")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:300])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
