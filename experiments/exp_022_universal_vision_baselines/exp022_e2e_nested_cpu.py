"""EXP022 ⑫-2 · 嵌套 `inner → select → outer` 微型端到端纯 CPU 测试（独立临时沙箱）。

**纪律**：不重写任何训练/选参逻辑。全部通过生产主入口
`exp022_runner.py --stage inner|outer` 在临时沙箱内真跑，再用产物做断言。

覆盖：
* 单折微型 inner：`lora_bs`，2 个候选超参（`tau=0.5` / `tau=1.0`，覆盖非零 tau）× 3 轮
  → 6 条 JSONL（十元组恢复键 + hyperparams + `C_eval` Macro-F1 + best_epoch + ckpt SHA256）；
* 自动选参：`select_inner_params` 由 JSONL 独立选 `(lr_head, tau*, best_epoch)`，
  并与生产落盘的 `selection.json` 逐位一致；
* outer：真实加载选定参数训练 + **从磁盘 checkpoint 重建**做推理 + 纯文本预测导出；
* 负向：删空 / 删一轮内层记录 → outer **立即 fail-closed**（非零退出、无记录、无 ckpt、无默认回退）；
* 早停：`max_epochs=3 / patience=1` 的 frozen_linear 微型 run → `triggered=True` 且可由
  JSONL 逐轮分数完整复算 `best_epoch` / 停止轮；
* 收尾：删除临时沙箱，`runs_batch1/` 零写入，工作树零残留。
"""

from __future__ import annotations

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

OUT = HERE / "exp022_e2e_nested.json"
TMP = HERE / "_e2e_tmp"
N_TRAIN, N_VAL, BS = 8, 4, 2
TAUS = (0.5, 1.0)
LR = 1e-3
res: dict = {"meta": {"arch": "exp022_e2e_nested_v1", "device": "cpu",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "micro_slice": {"n_train": N_TRAIN, "n_val": N_VAL, "bs": BS,
                                      "max_epochs": 1, "taus": list(TAUS), "lr_head": LR},
                      "sandbox": str(TMP)}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:320]}", flush=True)


def snapshot(root: Path) -> dict:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): p.stat().st_size
            for p in sorted(root.rglob("*")) if p.is_file()}


def run_cli(args, timeout=280) -> tuple:
    cmd = [sys.executable, str(HERE / "exp022_runner.py"), *args]
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True,
                          text=True, timeout=timeout)
    print((proc.stdout or "")[-2000:], flush=True)
    if proc.returncode != 0:
        print("--- STDERR ---\n" + (proc.stderr or "")[-1500:], flush=True)
    return proc, (proc.stdout or "") + (proc.stderr or ""), round(time.time() - t0, 1)


def mini_config(cases: list) -> dict:
    return {"meta": {"arch": "exp022_e2e_nested_mini_v1",
                     "note": "微型切片配置：仅用于 E2E，不进入正式 runs_batch1"},
            "arms": {k: R.ARMS[k] for k in {c["arm"] for c in cases}},
            "batch1": [], "batch2": {"enabled": False, "arms": []},
            "protocol": {"seeds": [42], "sources": ["X"], "inner_rounds": 3,
                         "max_epochs": max(c["max_epochs"] for c in cases),
                         "patience": 1, "bs": BS, "bs_tau_reuse_forbidden": True},
            "smoke": {"seed": 42, "outer_fold": "X", "max_epochs": 1},
            "n_runs": len(cases), "n_smoke_runs": 0,
            "runs": cases, "smoke_runs": []}


def inner_cases() -> list:
    out = []
    for tau in TAUS:
        for rnd in range(3):
            out.append({"arm": "lora_bs", "init": "exp_001c", "seed": 42, "stage": "inner",
                        "outer_fold": "X", "inner_round": rnd,
                        "hyperparams": {"lr_head": LR, "tau": tau}, "max_epochs": 1})
    return out


def outer_case() -> dict:
    return {"arm": "lora_bs", "init": "exp_001c", "seed": 42, "stage": "outer",
            "outer_fold": "X", "inner_round": -1,
            "hyperparams": {"from_inner_selection": True}, "max_epochs": 1}


def main() -> int:
    t0 = time.time()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    rec("cuda_visible_devices_empty", cvd == "", {"CUDA_VISIBLE_DEVICES": cvd})
    import torch
    rec("torch_cuda_unavailable", torch.cuda.is_available() is False,
        {"cuda_available": torch.cuda.is_available()})
    dirs_b1 = R.run_dirs("batch1")
    b1_before = snapshot(dirs_b1["root"])

    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    cases = inner_cases() + [outer_case()]
    cfg_path = TMP / "mini_config.json"
    cfg_path.write_text(json.dumps(mini_config(cases), ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
    rec("tmp_sandbox_created_and_outside_batch1",
        TMP.exists() and TMP.resolve() != dirs_b1["root"].resolve()
        and not TMP.resolve().is_relative_to(dirs_b1["root"].resolve()),
        {"tmp": str(TMP), "batch1": str(dirs_b1["root"])})

    # ================= 1. 生产 inner（单折 2 候选 × 3 轮）=================
    inner_dir = TMP / "nested"
    proc, out, sec = run_cli(["--stage", "inner", "--config", str(cfg_path),
                              "--n-train", str(N_TRAIN), "--n-val", str(N_VAL),
                              "--bs", str(BS), "--max-epochs", "1", "--patience", "1",
                              "--sandbox-root", str(inner_dir), "--save-inner-ckpt"])
    rec("inner_cli_exit_zero", proc.returncode == 0,
        {"returncode": proc.returncode, "seconds": sec})
    jsonl = inner_dir / "runs.jsonl"
    inner_recs = [r for r in (R.load_records(jsonl) if jsonl.exists() else [])
                  if r.get("stage") == "inner" and r.get("status") == "ok"]
    rec("inner_six_records", len(inner_recs) == 6, {"n": len(inner_recs)})
    need = ("stage", "arm", "init", "seed", "outer_fold", "inner_round", "hyperparams",
            "max_epochs", "weight_sha256", "split_version")
    rec("inner_ten_tuple_key_complete",
        inner_recs and all(all(k in r for k in need) for r in inner_recs)
        and all(len(str(r["weight_sha256"])) == 64 for r in inner_recs),
        {"n": len(inner_recs), "sample_keys": sorted(inner_recs[0].keys())[:12]
         if inner_recs else []})
    rec("inner_three_val_sources",
        sorted({r["inner_val"] for r in inner_recs}) == ["G", "H", "L"]
        and sorted({r["inner_round"] for r in inner_recs}) == [0, 1, 2]
        and all(str(r["val_source"]) == f"inner:{r['inner_val']}" for r in inner_recs),
        {r["inner_round"]: r["inner_val"] for r in inner_recs})
    rec("inner_c_eval_macro_f1_recorded",
        all(r.get("score") is not None and r.get("C_eval_n", 0) > 0
            and r.get("c_eval_n") == r.get("C_eval_n") for r in inner_recs)
        and all(any("macro_f1_subset" in (c.get("c_eval") or {}) for c in r["curve"])
                for r in inner_recs),
        [{"round": r["inner_round"], "tau": r["hyperparams"]["tau"], "val": r["inner_val"],
          "score": r["score"], "C_eval_n": r["C_eval_n"], "best_epoch": r["best_epoch"]}
         for r in inner_recs])
    rec("inner_two_tau_candidates_nonzero",
        len({float(r["hyperparams"]["tau"]) for r in inner_recs}) == 2
        and all(float(r["hyperparams"]["tau"]) > 0 for r in inner_recs),
        sorted({r["hyperparams"]["tau"] for r in inner_recs}))
    ck_ok, ck_detail = True, {}
    for r in inner_recs:
        ck = r.get("ckpt") or {}
        p = Path(ck.get("path", ""))
        ok = bool(p.exists()) and R.sha256_file(p) == ck.get("sha256")
        ck_ok &= ok
        ck_detail[f"r{r['inner_round']}_tau{r['hyperparams']['tau']}"] = {
            "sha256": ck.get("sha256"), "bytes": ck.get("bytes"), "disk_match": ok}
    rec("inner_best_epoch_ckpt_saved", ck_ok, ck_detail)

    # ================= 2. 独立选参（仅凭 JSONL）=================
    sel = R.select_inner_params(R.load_records(jsonl), "lora_bs", 42, "exp_001c", "X")
    rec("selection_from_jsonl_only",
        sel["source"] == "inner_jsonl" and sel["n_records"] == 6
        and sel["tau_star"] in TAUS and float(sel["tau_star"]) > 0
        and abs(float(sel["lr_head"]) - LR) < 1e-12
        and sel["best_epoch"] == 1 and sel["bs_tau_reuse_forbidden"] is True,
        {"tau_star": sel["tau_star"], "lr_head": sel["lr_head"],
         "best_epoch": sel["best_epoch"], "mean_score": sel["mean_score"],
         "tau_means": sel["tau_selection"]["tau_means"], "epoch_means": sel["epoch_means"],
         "source": sel["source"]})
    sj = inner_dir / "selection.json"
    sj_obj = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
    stored = (sj_obj.get("selections") or {}).get("lora_bs@exp_001c|s42|X") or {}
    rec("selection_json_matches_recompute",
        stored.get("tau_star") == sel["tau_star"]
        and abs(float(stored.get("lr_head", -1)) - sel["lr_head"]) < 1e-12
        and stored.get("best_epoch") == sel["best_epoch"]
        and stored.get("n_records") == 6,
        {"stored": {k: stored.get(k) for k in ("tau_star", "lr_head", "best_epoch",
                                               "n_records")}, "path": str(sj)})

    # ================= 3. 生产 outer（真实加载选定参数）=================
    pre_sha = R.sha256_file(jsonl)
    proc, out, sec = run_cli(["--stage", "outer", "--config", str(cfg_path),
                              "--n-train", str(N_TRAIN), "--n-val", str(N_VAL),
                              "--bs", str(BS), "--max-epochs", "1",
                              "--sandbox-root", str(inner_dir)])
    rec("outer_cli_exit_zero", proc.returncode == 0,
        {"returncode": proc.returncode, "seconds": sec})
    all_recs = R.load_records(jsonl)
    outer_recs = [r for r in all_recs if r.get("stage") == "outer" and r.get("status") == "ok"]
    o = outer_recs[0] if outer_recs else {}
    rec("outer_single_record", len(outer_recs) == 1, {"n": len(outer_recs)})
    osel = o.get("selected") or {}
    rec("outer_params_from_inner_jsonl",
        osel.get("source") == "inner_jsonl"
        and osel.get("tau_star") == sel["tau_star"]
        and abs(float(osel.get("lr_head", -1)) - sel["lr_head"]) < 1e-12
        and osel.get("best_epoch") == sel["best_epoch"]
        and osel.get("inner_jsonl_sha256") == pre_sha
        and osel.get("n_records") == 6,
        {"tau_star": osel.get("tau_star"), "lr_head": osel.get("lr_head"),
         "best_epoch": osel.get("best_epoch"),
         "jsonl_sha256_matches": osel.get("inner_jsonl_sha256") == pre_sha})
    rec("outer_actually_used_selected_params",
        abs(float((o.get("hyperparams_resolved") or {}).get("tau", -1)) - sel["tau_star"]) < 1e-12
        and abs(float((o.get("hyperparams_resolved") or {}).get("lr_head", -1))
                - sel["lr_head"]) < 1e-12
        and abs(float((o.get("lora_diag") or {}).get("tau", -1)) - sel["tau_star"]) < 1e-12
        and abs(float((o.get("lora_diag") or {}).get("lr_head", -1)) - sel["lr_head"]) < 1e-12,
        {"resolved": o.get("hyperparams_resolved"),
         "lora_diag": {k: (o.get("lora_diag") or {}).get(k)
                       for k in ("tau", "lr_head", "augment")}})
    rec("outer_no_validation_zero_label_access",
        o.get("n_val") is None
        and str(o.get("val_source")) == "none(outer_train_no_validation)"
        and (o.get("outer_guard") or {}).get("violations") == 0
        and (o.get("outer_guard") or {}).get("checked_batches", 0) > 0
        and o.get("outer_label_access_during_training") == 0
        and int(o.get("epochs_run", -1)) == int(sel["best_epoch"]),
        {"n_val": o.get("n_val"), "val_source": o.get("val_source"),
         "guard": o.get("outer_guard"), "epochs_run": o.get("epochs_run")})
    rec("all_runs_bound_to_exp001c_weights",
        all(str(r.get("weight_sha256", "")).startswith("bdd0f1e723a5f477")
            and r.get("weight_name") == "exp_001c" for r in all_recs),
        {"n": len(all_recs),
         "sha": sorted({str(r.get("weight_sha256"))[:16] for r in all_recs})})
    rec("seed_applied_before_model_init_flag",
        all(r.get("seed_applied_before_model_init") is True for r in all_recs), {})
    rec("resource_telemetry_and_pixel_augment_recorded",
        all((r.get("resource") or {}).get("actual_device") == "cpu"
            and int((r.get("resource") or {}).get("max_memory_allocated_bytes", -1)) == 0
            for r in all_recs)
        and all(r.get("augment") is True
                and r.get("augment_impl") == "exp022_pixel_augment.pixel_augment"
                for r in all_recs),
        {"resource_sample": (all_recs[0].get("resource") or {}) if all_recs else {},
         "augment_impl": sorted({r.get("augment_impl") for r in all_recs})})
    ck = o.get("ckpt") or {}
    ck_p = Path(ck.get("path", "") or "/nonexistent_outer_ckpt.pt")
    rec("outer_ckpt_on_disk_sha256",
        ck_p.is_file() and R.sha256_file(ck_p) == ck.get("sha256")
        and ck.get("bytes") == ck_p.stat().st_size if ck_p.is_file() else False,
        {"path": str(ck_p), "bytes": ck.get("bytes"), "sha256": ck.get("sha256")})
    inf = o.get("outer_infer") or {}
    rec("outer_inference_reloaded_from_disk_ckpt",
        str(inf.get("loaded_from_ckpt", "")) == str(ck_p)
        and inf.get("ckpt_sha256") == ck.get("sha256")
        and inf.get("augment") is False and inf.get("n") == N_VAL,
        {"loaded_from_ckpt": inf.get("loaded_from_ckpt"),
         "ckpt_best_epoch": inf.get("ckpt_best_epoch"),
         "ckpt_config_hyperparams": inf.get("ckpt_config_hyperparams")})
    pred_p = Path(str(o.get("preds_path") or "/nonexistent_preds.tsv"))
    lines = pred_p.read_text(encoding="utf-8").splitlines() if pred_p.is_file() else []
    rec("outer_text_preds_exported",
        pred_p.is_file() and len(lines) == N_VAL + 1
        and lines[0].split("\t") == ["position", "image_id", "image_path",
                                     "pred_class_id", "true_class_id", "correct"]
        and o.get("preds_sha256") == R.sha256_file(pred_p),
        {"path": str(pred_p), "n_rows": len(lines) - 1, "header": lines[0] if lines else None,
         "sha256": o.get("preds_sha256")})
    mb = o.get("outer_metrics") or {}
    rec("outer_metrics_after_training",
        mb.get("n") == N_VAL and 0.0 <= float(mb.get("macro_f1", -1)) <= 1.0
        and "per_source" in mb,
        {k: mb.get(k) for k in ("n", "top1", "macro_f1", "macro_f1_subset")})

    # ================= 4. 负向：fail-closed 不许静默回退 =================
    def prep_neg(name: str, keep) -> Path:
        d = TMP / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "cfg.json").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
        with (d / "runs.jsonl").open("w", encoding="utf-8") as f:
            for line in jsonl.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if keep(r):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return d

    neg1 = prep_neg("neg_missing", lambda r: False)          # 只剩空 JSONL：内层记录全删
    before = snapshot(neg1)
    proc, out, _ = run_cli(["--stage", "outer", "--config", str(neg1 / "cfg.json"),
                            "--n-train", str(N_TRAIN), "--n-val", str(N_VAL), "--bs", str(BS),
                            "--max-epochs", "1", "--sandbox-root", str(neg1)])
    after = snapshot(neg1)
    msg1 = [ln for ln in out.splitlines() if "内层" in ln][-1:]
    rec("neg_missing_inner_fails_closed",
        proc.returncode != 0 and any("内层记录缺失" in m for m in msg1),
        {"returncode": proc.returncode, "message": msg1})
    rec("neg_missing_wrote_no_record_no_ckpt",
        (neg1 / "runs.jsonl").stat().st_size == 0
        and not (list((neg1 / "ckpt").glob("*.pt")) if (neg1 / "ckpt").exists() else []),
        {"jsonl_bytes": (neg1 / "runs.jsonl").stat().st_size,
         "ckpt_files": len(list((neg1 / "ckpt").glob("*.pt")))
         if (neg1 / "ckpt").exists() else 0,
         "files_created": sorted(set(after) - set(before))[:3]})

    drop = {"tau": 1.0, "round": 1}
    neg2 = prep_neg("neg_incomplete",
                    lambda r: r.get("stage") == "inner"
                    and not (float((r.get("hyperparams") or {}).get("tau", -1)) == drop["tau"]
                             and int(r.get("inner_round", -1)) == drop["round"]))
    proc, out, _ = run_cli(["--stage", "outer", "--config", str(neg2 / "cfg.json"),
                            "--n-train", str(N_TRAIN), "--n-val", str(N_VAL), "--bs", str(BS),
                            "--max-epochs", "1", "--sandbox-root", str(neg2)])
    msg2 = [ln for ln in out.splitlines() if "内层" in ln][-1:]
    rec("neg_incomplete_rounds_fails_closed",
        proc.returncode != 0 and any("内层记录不完整" in m for m in msg2),
        {"returncode": proc.returncode, "dropped": drop, "message": msg2})
    rec("neg_fail_closed_before_any_training",
        proc.returncode != 0 and "[batch1/outer]" not in out
        and not (list((neg2 / "ckpt").glob("*.pt")) if (neg2 / "ckpt").exists() else []),
        {"note": "选参失败即终止：未构建模型、未训练、未写默认超参记录",
         "train_lines": [ln for ln in out.splitlines() if "[batch1/outer]" in ln][:2],
         "ckpt_files": len(list((neg2 / "ckpt").glob("*.pt")))
         if (neg2 / "ckpt").exists() else 0})

    # ================= 5. 早停（max_epochs=3 / patience=1，逐轮可复算）=================
    early_dir = TMP / "early"
    early_cfg = TMP / "early_config.json"
    early_cfg.write_text(json.dumps(mini_config([
        {"arm": "frozen_linear", "init": "exp_001c", "seed": 42, "stage": "inner",
         "outer_fold": "X", "inner_round": 1, "hyperparams": {"lr_head": 1e-6},
         "max_epochs": 3}]), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    proc, out, sec = run_cli(["--stage", "inner", "--config", str(early_cfg),
                              "--n-train", str(N_TRAIN), "--n-val", str(N_VAL),
                              "--bs", str(BS), "--max-epochs", "3", "--patience", "1",
                              "--sandbox-root", str(early_dir), "--save-inner-ckpt"])
    erecs = R.load_records(early_dir / "runs.jsonl") if (early_dir / "runs.jsonl").exists() else []
    e = erecs[0] if erecs else {}
    scores = [c.get("score") for c in (e.get("curve") or [])]
    rep = R.replay_early_stop(scores, patience=1, min_delta=1e-3) if scores else {}
    es = e.get("early_stop") or {}
    rec("early_stop_wired_and_replayable",
        proc.returncode == 0 and bool(e)
        and es.get("patience") == 1 and len(es.get("trace") or []) == int(e.get("epochs_run", -1))
        and [t["score"] for t in (es.get("trace") or [])] == scores
        and rep.get("best_epoch") == int(e.get("best_epoch"))
        and rep.get("stop_epoch") == int(e.get("epochs_run"))
        and bool(es.get("triggered")) == bool(rep.get("triggered"))
        and int(e.get("best_epoch", 0)) >= 1
        and e.get("restored_best") is True,
        {"seconds": sec, "scores": scores, "best_epoch": e.get("best_epoch"),
         "epochs_run": e.get("epochs_run"), "triggered": es.get("triggered"),
         "patience": es.get("patience"), "n_trace": len(es.get("trace") or []),
         "replay": {k: rep.get(k) for k in ("best_epoch", "stop_epoch", "triggered")},
         "monitor": e.get("monitor"), "augment": e.get("augment"),
         "restored_best": e.get("restored_best"), "best_score": e.get("score")})
    ck = e.get("ckpt") or {}
    ck_p = Path(ck.get("path", "") or "/nonexistent_checkpoint.pt")
    import torch
    payload = torch.load(ck_p, map_location="cpu", weights_only=False) if ck_p.is_file() else {}
    rec("early_stop_best_weights_saved",
        ck_p.is_file() and R.sha256_file(ck_p) == ck.get("sha256")
        and payload.get("best_epoch") == e.get("best_epoch")
        and str(payload.get("monitor")) == str(e.get("monitor")),
        {"path": str(ck_p), "ckpt_best_epoch": payload.get("best_epoch"),
         "record_best_epoch": e.get("best_epoch"),
         "ckpt_monitor": payload.get("monitor")})

    # ================= 6. 收尾：沙箱清理 + batch1 零写入 =================
    shutil.rmtree(TMP, ignore_errors=True)
    rec("tmp_sandbox_removed", not TMP.exists(), {"tmp": str(TMP)})
    b1_after = snapshot(dirs_b1["root"])
    rec("runs_batch1_untouched", b1_before == b1_after,
        {"before_n": len(b1_before), "after_n": len(b1_after),
         "diff": sorted(set(b1_after) ^ set(b1_before))[:5]})
    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    res["meta"]["device_report"] = R.device_report("cpu")
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    rec("gpu_bytes_zero", int(res["meta"]["gpu_allocated_bytes"]) == 0,
        {"device_report": res["meta"]["device_report"]})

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
