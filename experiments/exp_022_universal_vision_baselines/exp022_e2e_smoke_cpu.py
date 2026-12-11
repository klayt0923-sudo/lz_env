"""EXP022 ⑫-1 · 生产 `stage_run(mode="smoke")` 五路径端到端纯 CPU 测试。

**纪律**：本脚本**不重写任何训练逻辑**，只通过 `subprocess` 调用生产主入口
`exp022_runner.py --stage smoke`，再用 JSONL / checkpoint 落盘物做断言。
微型切片：`n_train=8 / n_val=4 / bs=2 / max_epochs=1 / CLIP limit_n=4`（1–2 分钟跑完）。

断言（对应任务 ⑫.1 ①②③④⑤）：
1. 4 个 LoRA 张量梯度范数 > 0 且**参数更新前后 delta_norm > 0**，冻结层梯度恒 0；
2. Smoke 全程**零外层 X 测试标签访问**（`OuterLabelGuard` 逐 batch 计数，violations=0，
   且验证集来自 `split["inner"]`）；
3. Checkpoint 真实落盘（独立 smoke 目录）并输出 SHA256（本脚本**重新从磁盘实算**校验）；
4. CLIP 明确记录 logits 形状 `(4, 118)` 与映射后的真实类别 ID，zh / en 独立；
5. `runs_smoke/` 与 `runs_batch1/` 物理隔离，且 `runs_batch1/` 在全过程**零写入**。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp022_runner as R                                        # noqa: E402

OUT = HERE / "exp022_e2e_smoke.json"
TELEMETRY = HERE / "audit_telemetry"
N_TRAIN, N_VAL, BS, MAX_EP, CLIP_N = 8, 4, 2, 1, 4
res: dict = {"meta": {"arch": "exp022_e2e_smoke_v1", "device": "cpu",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "micro_slice": {"n_train": N_TRAIN, "n_val": N_VAL, "bs": BS,
                                      "max_epochs": MAX_EP, "clip_limit_n": CLIP_N}}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:300]}", flush=True)


def snapshot(root: Path) -> dict:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): p.stat().st_size
            for p in sorted(root.rglob("*")) if p.is_file()}


def main() -> int:
    t0 = time.time()
    # ---------- 0. 环境硬断言：纯 CPU ----------
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    rec("cuda_visible_devices_empty", cvd == "", {"CUDA_VISIBLE_DEVICES": cvd})
    import torch
    rec("torch_cuda_unavailable", torch.cuda.is_available() is False,
        {"cuda_available": torch.cuda.is_available(), "torch": torch.__version__})

    dirs_prod, dirs_b1 = R.run_dirs("smoke"), R.run_dirs("batch1")
    # P0-3：微型切片必须走显式 CPU-CI 开关 + 独立沙箱（严禁写入生产 runs_smoke/）
    ci_root = HERE / "_e2e_tmp" / "smoke_ci"
    if ci_root.exists():
        shutil.rmtree(ci_root)
    ci_root.parent.mkdir(parents=True, exist_ok=True)
    dirs_smoke = R.run_dirs("smoke", root=ci_root)
    rec("ci_sandbox_separate_from_production_smoke_and_batch1",
        dirs_smoke["root"].resolve() != dirs_prod["root"].resolve()
        and not dirs_smoke["root"].resolve().is_relative_to(dirs_b1["root"].resolve())
        and "runs_smoke" not in str(dirs_smoke["root"]).replace("\\", "/").rstrip("/").split("/")[-1],
        {"ci_sandbox": str(dirs_smoke["root"]), "production_smoke": str(dirs_prod["root"]),
         "batch1_root": str(dirs_b1["root"])})

    b1_before = snapshot(dirs_b1["root"])
    prod_before = snapshot(dirs_prod["root"])

    # ---------- 1. 生产主入口：--stage smoke + 显式 CPU-CI 微型切片 ----------
    cmd = [sys.executable, str(HERE / "exp022_runner.py"), "--stage", "smoke",
           "--device", "cpu", "--cpu-ci-micro-slice",
           "--n-train", str(N_TRAIN), "--n-val", str(N_VAL),
           "--bs", str(BS), "--max-epochs", str(MAX_EP), "--clip-limit-n", str(CLIP_N),
           "--sandbox-root", str(ci_root)]
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    try:
        proc = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True,
                              text=True, timeout=280)
        tail = (proc.stdout or "")[-1600:] + (proc.stderr or "")[-1200:]
        print(tail, flush=True)
        rec("production_cli_exit_zero", proc.returncode == 0,
            {"returncode": proc.returncode, "tail": tail[-600:]})
    except subprocess.TimeoutExpired:
        rec("production_cli_exit_zero", False, "TIMEOUT > 280s")
        proc = None

    # ---------- 2. JSONL 与落盘物 ----------
    jsonl = dirs_smoke["jsonl"]
    recs = R.load_records(jsonl) if jsonl.exists() else []
    if jsonl.exists():
        guard = TELEMETRY / "e2e_smoke_runs.jsonl"
        guard.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(jsonl, guard)
        res["meta"]["jsonl_copy"] = str(guard)
        res["meta"]["jsonl_sha256"] = R.sha256_file(guard)
    rec("six_runs_recorded", len(recs) == 6, {"n": len(recs),
                                              "arms": [r["arm"] for r in recs]})
    arms = {r["arm"] for r in recs}
    rec("five_paths_present",
        arms == {"frozen_linear", "lora_ce", "lora_bs", "clip_zeroshot"}
        and len([r for r in recs if r["arm"] == "frozen_linear"]) == 2,
        {"arms": sorted(arms),
         "inits": sorted(f"{r['arm']}@{r['init']}" for r in recs)})
    keys = {R.resume_key(r) for r in recs if r.get("status") == "ok"}
    rec("resume_keys_distinct", len(keys) == len(recs) and len(recs) == 6, {"n_keys": len(keys)})
    rec("records_marked_cpu_ci_micro_cpu_only",
        all(r.get("is_cpu_ci_micro") is True and r.get("device") == "cpu" for r in recs),
        {"is_cpu_ci_micro": {f"{r['arm']}@{r['init']}": r.get("is_cpu_ci_micro") for r in recs},
         "device": {r["arm"]: r.get("device") for r in recs}})
    rec("all_status_ok", all(r.get("status") == "ok" for r in recs),
        {r["arm"]: r.get("status") for r in recs})

    # ① LoRA 4 张量梯度 + delta_norm + 冻结层零梯度
    for arm in ("lora_ce", "lora_bs"):
        rr = [r for r in recs if r["arm"] == arm]
        d = (rr[0].get("lora_diag") or {}) if rr else {}
        gn, dn = d.get("grad_norm_mean_per_tensor") or {}, d.get("param_delta_norm") or {}
        rec(f"{arm}_four_grad_norms_positive",
            d.get("n_lora_tensors") == 4 and len(gn) == 4 and all(v > 0 for v in gn.values()),
            {"n_lora_tensors": d.get("n_lora_tensors"),
             "grad_norm_mean": {k.split("blocks.11.")[-1]: v for k, v in gn.items()}})
        rec(f"{arm}_param_delta_norm_positive",
            len(dn) == 4 and all(v > 0 for v in dn.values()),
            {"param_delta_norm": {k.split("blocks.11.")[-1]: v for k, v in dn.items()}})
        rec(f"{arm}_frozen_layers_zero_grad", d.get("frozen_with_grad") == 0,
            {"frozen_with_grad": d.get("frozen_with_grad")})
        rec(f"{arm}_tau_and_augment_recorded",
            d.get("augment") is True and (arm != "lora_bs" or float(d.get("tau", 0)) == 1.0),
            {"tau": d.get("tau"), "augment": d.get("augment"),
             "augment_impl": d.get("augment_impl")})
    # 冻结路径：增强改走方案 B 像素空间 + 早停记录
    lin = [r for r in recs if r["arm"] == "frozen_linear"]
    rec("frozen_linear_pixel_space_augment_train_only",
        all(r.get("augment") is True
            and r.get("augment_impl") == "exp022_pixel_augment.pixel_augment"
            for r in lin),
        [{"init": r["init"], "augment": r.get("augment"),
          "augment_impl": r.get("augment_impl"),
          "monitor": r.get("monitor"), "best_epoch": r.get("best_epoch"),
          "epochs_run": r.get("epochs_run")} for r in lin])

    # ② 零外层标签访问
    guards = [(r["arm"], r.get("outer_guard") or {}) for r in recs
              if r["arm"] != "clip_zeroshot"]
    rec("zero_outer_label_access",
        all(g.get("violations") == 0 and g.get("checked_batches", 0) > 0
            and g.get("forbidden_n", 0) > 0 for _, g in guards),
        {a: {k: g.get(k) for k in ("forbidden_n", "checked_batches", "violations")}
         for a, g in guards})
    rec("smoke_validation_from_inner_split",
        all(str(r.get("val_source", "")).startswith("inner:") for r in recs
            if r["arm"] != "clip_zeroshot"),
        {r["arm"]: r.get("val_source") for r in recs if r["arm"] != "clip_zeroshot"})

    # ③ checkpoint 真实落盘 + 磁盘实算 SHA256
    ck_report = {}
    ok_ck = True
    for r in recs:
        if r["arm"] == "clip_zeroshot":
            continue
        ck = r.get("ckpt") or {}
        p = Path(ck.get("path", ""))
        ok = bool(p.exists()) and p.stat().st_size > 0 and len(str(ck.get("sha256"))) == 64
        disk = R.sha256_file(p) if p.exists() else None
        ok = ok and disk == ck.get("sha256") and ck.get("bytes") == p.stat().st_size
        ok_ck &= ok
        ck_report[f"{r['arm']}@{r['init']}"] = {"path": str(p), "bytes": ck.get("bytes"),
                                                "sha256": ck.get("sha256"),
                                                "disk_sha256_matches": disk == ck.get("sha256"),
                                                "best_epoch": ck.get("config", {}).get("best_epoch")
                                                if isinstance(ck, dict) else None}
    # 用 torch 真实读回 checkpoint，确认内含最优 epoch 权重
    import torch
    first = next((r for r in recs if r["arm"] == "lora_bs"), None)
    payload = (torch.load(first["ckpt"]["path"], map_location="cpu", weights_only=False)
               if first and (first.get("ckpt") or {}).get("path") else {})
    rec("checkpoint_saved_on_disk_with_sha256", ok_ck, ck_report)
    rec("checkpoint_contains_best_epoch_weights",
        bool(payload.get("lora")) and bool(payload.get("heads"))
        and first is not None and payload.get("best_epoch") == first.get("best_epoch")
        and payload.get("split_version") == R.SPLIT_VERSION,
        {"keys_lora": len(payload.get("lora", {})), "keys_heads": len(payload.get("heads", {})),
         "best_epoch": payload.get("best_epoch"), "split_version": payload.get("split_version")})

    # ④ CLIP logits 形状 + 真实类别 ID + zh/en 独立
    clips = {r["prompt_lang"]: r for r in recs if r["arm"] == "clip_zeroshot"}
    pr_obj = json.loads((HERE / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    labels = {int(c["class_id"]) for c in pr_obj["classes"]}
    preds = {}
    for lang in ("zh", "en"):
        r = clips.get(lang) or {}
        pj = dirs_smoke["preds"] / f"clip_{lang}.json"
        obj = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
        preds[lang] = obj
        ok = (r.get("logits_shape") == [CLIP_N, 118]
              and obj.get("logits_shape") == [CLIP_N, 118]
              and len(obj.get("pred_real_ids", [])) == CLIP_N
              and set(obj.get("pred_real_ids", [])) <= labels
              and len(obj.get("pred_index", [])) == CLIP_N)
        rec(f"clip_{lang}_logits_shape_and_real_ids", ok,
            {"logits_shape": obj.get("logits_shape"), "impl": obj.get("impl"),
             "n_classes": obj.get("n_classes"), "pred_real_ids": obj.get("pred_real_ids"),
             "pred_index": obj.get("pred_index")})
    rec("clip_zh_en_independent",
        preds.get("zh", {}).get("pred_index") != preds.get("en", {}).get("pred_index")
        or preds.get("zh", {}).get("pred_real_ids") != preds.get("en", {}).get("pred_real_ids"),
        {"zh": preds.get("zh", {}).get("pred_real_ids"),
         "en": preds.get("en", {}).get("pred_real_ids")})

    # ⑤ 物理隔离：runs_batch1 与生产 runs_smoke 双零写入
    b1_after = snapshot(dirs_b1["root"])
    prod_after = snapshot(dirs_prod["root"])
    rec("runs_batch1_untouched", b1_before == b1_after,
        {"before_n": len(b1_before), "after_n": len(b1_after),
         "diff": sorted(set(b1_after) ^ set(b1_before))[:5]})
    rec("production_runs_smoke_untouched", prod_before == prod_after,
        {"before_n": len(prod_before), "after_n": len(prod_after),
         "diff": sorted(set(prod_after) ^ set(prod_before))[:5]})
    rec("jsonl_written_under_ci_sandbox",
        str(jsonl).startswith(str(dirs_smoke["root"])) and "runs_batch1" not in str(jsonl))

    # 内层 3 来源接线 + device 报告（stage_meta 由生产 stage_run 落盘）
    meta_path = dirs_smoke["root"] / "stage_meta.json"
    smeta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    rounds = smeta.get("inner_rounds") or {}
    rec("smoke_rebuilds_only_x_fold_three_inner_sources",
        len(rounds) == 3 and rounds == {"X/0": "G", "X/1": "H", "X/2": "L"},
        {"n": len(rounds), "rounds": rounds,
         "note": "Smoke 只重建 Outer X 折；4 折 12 组的完整接线由单测与对齐审计覆盖"})
    rec("stage_meta_gpu_bytes_zero",
        int((smeta.get("device_report") or {}).get("gpu_allocated_bytes", -1)) == 0
        and (smeta.get("device_report") or {}).get("device") == "cpu",
        {"device_report": smeta.get("device_report")})
    lock = smeta.get("smoke_lock") or {}
    rec("smoke_lock_declared_in_stage_meta",
        lock.get("locked") is True and lock.get("mode") == "cpu_ci_micro_slice"
        and lock.get("is_cpu_ci_micro") is True and lock.get("device") == "cpu"
        and lock.get("seed") == 42 and lock.get("outer_fold") == "X"
        and lock.get("max_epochs") == 1 and int(lock.get("clip_limit_n")) == 4
        and lock.get("n_train") == N_TRAIN and lock.get("n_val") == N_VAL
        and lock.get("bs") == BS and lock.get("n_runs") == 6,
        {k: lock.get(k) for k in ("locked", "mode", "is_cpu_ci_micro", "device", "seed",
                                  "outer_fold", "max_epochs", "clip_limit_n", "n_train",
                                  "n_val", "bs", "root", "n_runs", "n_clip")})
    iso = smeta.get("isolation") or {}
    rec("isolation_layers_declared_in_stage_meta",
        iso.get("verdict") == "PASS"
        and (iso.get("layer1_entry_loading") or {}).get("sentinel") == -999999
        and (iso.get("layer2_split_rebuild") or {}).get("full_reconstruct_splits_called") is False
        and (iso.get("layer2_split_rebuild") or {}).get("frozen_buckets_called") is False
        and (iso.get("layer4_clip_sampling") or {}).get("is_subset_of_outer_x_train_query") is True,
        {"verdict": iso.get("verdict"),
         "layer1": iso.get("layer1_entry_loading"),
         "layer2": {k: (iso.get("layer2_split_rebuild") or {}).get(k) for k in
                    ("inner_val_sources", "train_x_test_pos_overlap",
                     "full_reconstruct_splits_called", "frozen_buckets_called")},
         "layer4": iso.get("layer4_clip_sampling")})

    # P1-2：每条 run 的 weight_sha256 必须对应该 run 真实初始化权重
    exp1c_sha = "bdd0f1e723a5f477"
    std_sha = "0b8b82f85de91b42"
    wmap, wok = {}, True
    for r in recs:
        if r["arm"] == "clip_zeroshot":
            okw = (len(str(r.get("weight_sha256"))) == 64
                   and int(r.get("weight_files_n", 0)) == 11
                   and "pytorch_model.bin" in (r.get("clip_key_files") or {})
                   and "tokenizer.json" in (r.get("clip_key_files") or {}))
            wmap[f"clip_{r.get('prompt_lang')}"] = {"weight_name": r.get("weight_name"),
                                                    "sha": str(r.get("weight_sha256"))[:16],
                                                    "files_n": r.get("weight_files_n"),
                                                    "ok": okw}
        else:
            want = std_sha if r["init"] == "dinov2_standard" else exp1c_sha
            okw = (str(r.get("weight_sha256", "")).startswith(want)
                   and r.get("weight_name") == ("dinov2_standard_nonregister"
                                                if r["init"] == "dinov2_standard" else "exp_001c"))
            wmap[f"{r['arm']}@{r['init']}"] = {"weight_name": r.get("weight_name"),
                                               "init": r["init"],
                                               "sha": str(r.get("weight_sha256"))[:16],
                                               "ok": okw}
        wok &= okw
    rec("weight_sha256_bound_to_actual_init", wok, wmap)

    # P0-1 / P1-3：种子前置标记 + 逐 run 资源遥测
    rec("seed_applied_before_model_init_flag",
        all(r.get("seed_applied_before_model_init") is True for r in recs),
        {r["arm"]: r.get("seed_applied_before_model_init") for r in recs})
    res_ok = all(
        (r.get("resource") or {}).get("actual_device") == "cpu"
        and (r.get("resource") or {}).get("gpu_name") is None
        and int((r.get("resource") or {}).get("max_memory_allocated_bytes", -1)) == 0
        and int((r.get("resource") or {}).get("max_memory_reserved_bytes", -1)) == 0
        and isinstance((r.get("resource") or {}).get("elapsed_sec"), (int, float))
        for r in recs)
    rec("resource_telemetry_recorded_per_run", res_ok,
        {r["arm"]: (r.get("resource") or {}) for r in recs[:2]})
    rec("clip_actual_device_recorded",
        all((r.get("actual_device") == "cpu") for r in recs if r["arm"] == "clip_zeroshot")
        and all(obj.get("actual_device") == "cpu" for obj in preds.values()),
        {lang: {"record": (clips.get(lang) or {}).get("actual_device"),
                "preds_json": preds.get(lang, {}).get("actual_device")}
         for lang in ("zh", "en")})
    rec("buckets_not_derived_from_outer_x_labels",
        all(str(r.get("buckets_source", "")).startswith("structurally_unavailable_in_smoke")
            for r in recs if r["arm"] != "clip_zeroshot"),
        {r["arm"]: r.get("buckets_source") for r in recs if r["arm"] != "clip_zeroshot"})

    res["meta"]["ci_sandbox"] = str(dirs_smoke["root"])
    res["meta"]["production_smoke_root"] = str(dirs_prod["root"])
    res["meta"]["device_report"] = R.device_report("cpu")
    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    rec("gpu_bytes_zero", int(res["meta"]["gpu_allocated_bytes"]) == 0,
        {"CUDA_VISIBLE_DEVICES": cvd, "device_report": res["meta"]["device_report"]})

    # ★ P0-2：不删除沙箱产物（供只读隔离审计读取）；沙箱由套件末端的 e2e_nested 统一清理
    ok = all(v["PASS"] for v in res.values()
             if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | "
          f"gpu_bytes={res['meta']['gpu_allocated_bytes']} | {res['meta']['elapsed_sec']}s")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, v.get("detail"))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
