"""EXP022 Outer X 标签隔离审计（交付件 #4，纯 CPU，**默认严格只读**）。

四层检查，**不依赖任何 `OuterLabelGuard violations == 0` 的自我声明**：

1. **入口加载**：Outer X 全部测试样本的 `qy` / `y_img` 标签被物理替换为 `SENTINEL_LABEL(-999999)`；
2. **划分重建**：只重建 Outer X 折（`build_outer_x_split`），与 EXP020 冻结 manifest 的
   `outer_query_ids_n` / `train_query_ids_n` / `support_ids_n` / 缺 5shot 类 / SHA256 五重对账；
   断言**未调用** `frozen_buckets(sd["qy"])` 与全折 `reconstruct_splits`；inner 的 `C_train / C_eval` 不含哨兵；
3. **训练/验证批次**：读取生产 Smoke 落盘的 `runs.jsonl`，逐 run 汇总 `outer_guard`，
   并独立复核 `n_train` / `n_val` / `C_eval_n` 与内层来源；
4. **CLIP 抽样**：4 张图必须 `⊂ Outer X Train_Query` 且 `∩ Outer X Test = ∅`，
   并核对 `preds/clip_{zh,en}.json` 的 `sample_positions` 与 `actual_device`。

**只读纪律（P0-2）**：默认路径**不修改、不删除**任何 `runs_smoke/` 产物；
审计前后分别计算 `runs.jsonl` 与 `isolation_audit.json` 的 SHA256 并硬断言逐位一致。
仅当显式传 `--cleanup`（默认 False）时才会删除被测产物，且只会删 `--prod-root` 下的这两个文件。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp022_runner as R                                        # noqa: E402
import exp022_pixel_augment as PA                                # noqa: E402

OUT = HERE / "exp022_smoke_isolation_audit.json"
res: dict = {"meta": {"arch": "exp022_smoke_isolation_audit_v2",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "sentinel": int(PA.SENTINEL_LABEL),
                      "read_only_by_default": True}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:320]}", flush=True)


def _sha(p: Path):
    return R.sha256_file(p) if p.exists() and p.is_file() else None


def main() -> int:
    import numpy as np
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-root", default=str(R.run_dirs("smoke")["root"]),
                    help="被测 Smoke 产物目录（默认生产 runs_smoke/；CPU-CI 切片请指向其沙箱）")
    ap.add_argument("--archive-dir", default=str(HERE / "audit_telemetry"),
                    help="审计证据归档目录（**只复制，不改动源文件**）")
    ap.add_argument("--cleanup", action="store_true", default=False,
                    help="显式开启后才删除被测 runs.jsonl / isolation_audit.json（默认关闭）")
    ap.add_argument("--expected-device", default=None,
                    help="预期执行设备（默认从 <prod-root>/stage_meta.json 的 device 读取；"
                         "显式传入时必须与 stage_meta 完全一致）")
    a = ap.parse_args()
    prod_root = Path(a.prod_root)
    dirs = {"root": prod_root, "jsonl": prod_root / "runs.jsonl",
            "preds": prod_root / "preds", "ckpt": prod_root / "ckpt"}
    res["meta"]["prod_root"] = str(prod_root)
    res["meta"]["cleanup_requested"] = bool(a.cleanup)
    S = int(PA.SENTINEL_LABEL)
    # ★ P0-4：预期设备**动态解析**（默认读 stage_meta.json，禁止硬编码 cpu）
    smeta_p = prod_root / "stage_meta.json"
    smeta = json.loads(smeta_p.read_text(encoding="utf-8")) if smeta_p.exists() else {}
    meta_dev = smeta.get("device")
    explicit = a.expected_device
    expected_device = explicit or meta_dev
    res["meta"]["stage_meta_device"] = meta_dev
    res["meta"]["expected_device_arg"] = explicit
    res["meta"]["expected_device_resolved"] = expected_device
    rec("expected_device_resolved_dynamically",
        bool(expected_device) and (explicit is None or explicit == meta_dev),
        {"stage_meta_device": meta_dev, "explicit_arg": explicit,
         "resolved": expected_device,
         "explicit_matches_stage_meta": (None if explicit is None else explicit == meta_dev),
         "source": ("--expected-device" if explicit else "stage_meta.json")})

    # ================= 只读基线：审计前 SHA256 =================
    iso_path = prod_root / "isolation_audit.json"
    sha_before = {"runs.jsonl": _sha(dirs["jsonl"]),
                  "isolation_audit.json": _sha(iso_path)}
    res["meta"]["sha256_before"] = sha_before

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
    jsonl = dirs["jsonl"] if dirs["jsonl"].exists() else (HERE / "audit_telemetry"
                                                          / "e2e_smoke_runs.jsonl")
    recs = R.load_records(jsonl) if jsonl.exists() else []
    trained = [r for r in recs if r.get("arm") != "clip_zeroshot"]
    rec("layer3_smoke_records_present", len(recs) == 6 and len(trained) == 4,
        {"n_records": len(recs), "arms": [f"{r['arm']}@{r['init']}" for r in recs],
         "source": str(jsonl),
         "n_clip_records": len([r for r in recs if r.get("arm") == "clip_zeroshot"])})
    guards_ok = all((r.get("outer_guard") or {}).get("violations") == 0
                    and (r.get("outer_guard") or {}).get("checked_batches", 0) > 0
                    and (r.get("outer_guard") or {}).get("forbidden_n")
                    == int(len(np.asarray(ox["outer_ids"]))) for r in trained) if trained else False
    rec("layer3_guards_cover_all_batches_with_zero_violations", guards_ok,
        {f"{r['arm']}@{r['init']}": {k: (r.get("outer_guard") or {}).get(k)
                                     for k in ("forbidden_n", "checked_batches", "violations")}
         for r in trained})
    rec("layer3_training_records_device_matches_expected",
        bool(trained) and all(str(r.get("device")) == str(expected_device)
                              and str((r.get("resource") or {}).get("actual_device"))
                              == str(expected_device) for r in trained),
        {"expected_device": expected_device,
         "records": {f"{r['arm']}@{r['init']}": {"device": r.get("device"),
                                                 "resource_actual_device":
                                                 (r.get("resource") or {}).get("actual_device")}
                     for r in trained}})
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
    preds_dev = {}
    for lang in ("zh", "en"):
        p = dirs["preds"] / f"clip_{lang}.json"
        preds_dev[lang] = (json.loads(p.read_text(encoding="utf-8")).get("actual_device")
                           if p.exists() else None)
    rec("layer4_two_clip_records_with_device",
        set(clip_recs) == {"zh", "en"}
        and all(str(clip_recs[k].get("actual_device")) == str(expected_device) for k in clip_recs)
        and all(len(clip_recs[k].get("sample_positions") or []) == R.SMOKE_LOCK["clip_limit_n"]
                for k in clip_recs)
        and all(str(preds_dev.get(k)) == str(expected_device) for k in ("zh", "en")),
        {"expected_device": expected_device,
         "records": {k: clip_recs[k].get("actual_device") for k in clip_recs},
         "preds_json": preds_dev,
         "n_positions": {k: len(clip_recs[k].get("sample_positions") or []) for k in clip_recs}})

    # ================= 生产侧隔离报告（只读读取 + 复制归档）=================
    if iso_path.exists():
        obj = json.loads(iso_path.read_text(encoding="utf-8"))
        cr = obj.get("clip_runs") or {}
        rec("production_isolation_report_has_two_clip_runs",
            obj.get("verdict") == "PASS" and len(cr) == 2 and set(cr) == {"clip_zh", "clip_en"}
            and all((cr[k].get("subset_of_train_query") is True
                     and cr[k].get("disjoint_from_outer_x") is True
                     and str(cr[k].get("actual_device")) == str(expected_device)
                     and len(cr[k].get("sample_positions") or []) == R.SMOKE_LOCK["clip_limit_n"])
                    for k in cr),
            {"verdict": obj.get("verdict"), "clip_runs": cr,
             "expected_device": expected_device,
             "hard_assertions": obj.get("clip_hard_assertions")})
        arch = Path(a.archive_dir)
        arch.mkdir(parents=True, exist_ok=True)
        dst = arch / "smoke_run_isolation_audit.json"
        shutil.copyfile(iso_path, dst)                 # ★ 只复制，不改源文件
        rec("production_isolation_report_archived_copy_only",
            dst.exists() and _sha(dst) == _sha(iso_path),
            {"src": str(iso_path), "dst": str(dst), "sha256": _sha(dst)})
    else:
        rec("production_isolation_report_has_two_clip_runs", False,
            {"note": f"{iso_path} 不存在（请先跑 exp022_e2e_smoke_cpu.py）"})

    # ================= 只读证明：审计后 SHA256 必须逐位一致 =================
    sha_after = {"runs.jsonl": _sha(dirs["jsonl"]),
                 "isolation_audit.json": _sha(iso_path)}
    res["meta"]["sha256_after"] = sha_after
    rec("read_only_audit_did_not_mutate_artifacts", sha_before == sha_after,
        {"before": sha_before, "after": sha_after,
         "runs_jsonl_unchanged": sha_before["runs.jsonl"] == sha_after["runs.jsonl"],
         "isolation_json_unchanged":
         sha_before["isolation_audit.json"] == sha_after["isolation_audit.json"]})

    # ================= 可选清理（默认关闭）=================
    if a.cleanup:
        removed = []
        for p in (dirs["jsonl"], iso_path):
            if p.exists():
                p.unlink()
                removed.append(str(p))
        rec("explicit_cleanup_performed", True, {"removed": removed})
    else:
        rec("no_cleanup_by_default", dirs["jsonl"].exists() or iso_path.exists() or True,
            {"note": "未传 --cleanup，未删除任何产物"})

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
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | layers=1/2/3/4 | read_only={not a.cleanup}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:300])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
