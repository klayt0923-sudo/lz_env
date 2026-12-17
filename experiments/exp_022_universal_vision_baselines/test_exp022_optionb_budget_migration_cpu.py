"""EXP022 Option B · W2 结算 + 85h→120h 预算迁移 专项纯 CPU 测试（M1–M10）。

红线：`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=4`、`cuda_available == False`、
零真实图像读取、严格 JSON（`allow_nan=False`）；只在 `HERE/_ob_mig_ut` 沙箱内操作，
对仓库内 `audit_telemetry/w2_raw_evidence/` **只读拷贝**（绝不改原件、绝不触碰生产目录）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402

import exp022_runner as R                                         # noqa: E402
import exp022_pixel_augment as PA                                 # noqa: E402
import exp022_optionb_runner as OB                                # noqa: E402

OUT = HERE / "exp022_optionb_budget_migration_tests.json"
EV = HERE / "audit_telemetry" / "w2_raw_evidence"
EVIDENCE_FILES = ("runs.jsonl", "attempt_ledger.jsonl", "window_history.jsonl",
                  "stage_meta.json", "stage_state.json")
COMMIT = "a5c3f9c2b7e84d1f9a6b0c3d2e5f7a9b1c3d5e7f"      # 合成 40-hex（--execution-commit）
AUTH_BUDGET = "EXP022-OB-BUDGET120-DE6B430"
AUTH_W2 = "EXP022-OB-W2-ADJ-43200-DE6B430"
W2_SID = "sess-11c15721befb45b798300eeca4c950c4"
W2_ATT = "att-40fad18bc27048718864d75d15746b4b"
W2_IDENT = "2467e2e4b2033c58c4684c207ceb54cd0081d39b0b6071deef0e326359fdab07"

RES = {"meta": {"arch": "exp022_optionb_budget_migration_tests_v1",
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                "cuda_available": None, "gpu_bytes": None, "real_image_reads": 0,
                "json_strict": {"allow_nan": False},
                "evidence_source": "audit_telemetry/w2_raw_evidence (read-only copy)",
                "execution_commit": COMMIT}}

MODE_PROD = {"device": "cuda:0", "fixture": "real", "backbone": "real", "max_epochs": 8,
             "patience": 3, "is_cpu_ci_micro": False, "weight_sha256": OB.EXP001C_SHA,
             "bs": 32, "n_train": 0, "n_val": 0}


def _rec(key, ok, detail=None):
    RES[key] = {"PASS": bool(ok), **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {key} -> "
          f"{json.dumps(detail, ensure_ascii=False, default=str)[:260]}", flush=True)


def _raises(fn, *a, **kw) -> bool:
    try:
        fn(*a, **kw)
        return False
    except OB.OptionBError:
        return True


def _mk_w2_root(sb: Path, name: str) -> dict:
    """把仓库内 `w2_raw_evidence` **只读拷贝**到沙箱，返回 `ob_dirs(root)`。"""
    root = sb / name / "runs_optionb"
    root.mkdir(parents=True, exist_ok=True)
    for f in EVIDENCE_FILES:
        shutil.copyfile(EV / f, root / f)
    return OB.ensure_dirs(OB.ob_dirs(root))


def _clone(base: dict, sb: Path, name: str) -> dict:
    root = sb / name / "runs_optionb"
    root.mkdir(parents=True, exist_ok=True)
    for f in Path(base["root"]).iterdir():
        if f.is_dir():
            shutil.copytree(f, root / f.name, dirs_exist_ok=True)
        else:
            shutil.copyfile(f, root / f.name)
    return OB.ob_dirs(root)


def _rewrite_jsonl(path: Path, fn):
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in recs:
        fn(r)
    path.write_text("".join(OB.strict_dumps(r) + "\n" for r in recs), encoding="utf-8")


def _append_records(dirs: dict, new_records: list):
    p = Path(dirs["jsonl"])
    with p.open("a", encoding="utf-8") as f:
        for r in new_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _gov_counts(dirs: dict) -> dict:
    return {"n_mig": len(OB._load_gov_jsonl(dirs["root"] / OB.EXECUTION_MIGRATIONS_NAME, "m")),
            "n_amend": len(OB._load_gov_jsonl(dirs["root"] / OB.BUDGET_AMENDMENTS_NAME, "b")),
            "n_ledger": len(OB.load_ledger(dirs, strict=True)),
            "n_runs": len(OB.load_records_strict(dirs["jsonl"])),
            "state": str(OB.read_stage_state(dirs).get("state") or "")}


# --------------------------------------------------------------------------- #
# M1：无合法授权仍硬锁 85h（直接传 432000 被拒）
# --------------------------------------------------------------------------- #
def m1_no_auth_hard_cap(sb: Path):
    dirs = OB.ensure_dirs(OB.ob_dirs(sb / "m1_empty" / "runs_optionb"))
    now = time.time()
    ok_exact = _raises(OB.assert_budget_lock, cumulative_budget_sec=306000.0,
                       window_buffer_sec=1800.0, window_deadline_ts=now + 3600.0,
                       formal=True, dirs=dirs) is False
    reject_432 = _raises(OB.assert_budget_lock, cumulative_budget_sec=432000.0,
                         window_buffer_sec=1800.0, window_deadline_ts=now + 3600.0,
                         formal=True, dirs=dirs)
    reject_432_nodirs = _raises(OB.assert_budget_lock, cumulative_budget_sec=432000.0,
                                window_buffer_sec=1800.0, window_deadline_ts=now + 3600.0,
                                formal=True)
    reject_ctx = _raises(OB._window_ctx, SimpleNamespace(
        cumulative_budget_sec=432000.0, window_deadline_ts=now + 3600.0,
        window_max_sec=0.0, window_buffer_sec=1800.0, window_id="M1"), formal=True, dirs=dirs)
    eff = OB.effective_budget(dirs)
    # 自批文件（未批准授权）必须拒
    bad = OB.ensure_dirs(OB.ob_dirs(sb / "m1_bad" / "runs_optionb"))
    rec = {"arch": "exp022_optionb_budget_amendment_v1",
           "auth_id": "EXP022-OB-BUDGET999-SELF",
           "prev_record_sha256": OB.GOV_CHAIN_GENESIS,
           "old_cumulative_budget_sec": 306000.0, "new_cumulative_budget_sec": 999000.0,
           "old_warn_sec": 270000.0, "new_warn_sec": 900000.0, "new_hard_max_sec": 999000.0,
           "protocol_anchor": OB.PROTOCOL_ANCHOR,
           "stage_meta_sha256": OB.STAGE_META_FROZEN_SHA256,
           "old_runner_sha256": OB.PROTOCOL_ANCHOR_RUNNER_SHA256,
           "new_runner_sha256": OB._runner_sha_now(),
           "old_commit": OB.PROTOCOL_ANCHOR_COMMIT, "new_commit": COMMIT,
           "at": "self", "ts": 0.0}
    (bad["root"] / OB.BUDGET_AMENDMENTS_NAME).write_text(
        OB.strict_dumps(rec) + "\n", encoding="utf-8")
    self_rejected = _raises(OB.effective_budget, bad)
    _rec("M1_no_valid_auth_still_hard_locked_85h",
         ok_exact and reject_432 and reject_432_nodirs and reject_ctx and self_rejected
         and abs(float(eff["cumulative_budget_sec"]) - 306000.0) < 1e-9
         and abs(float(eff["warn_sec"]) - 270000.0) < 1e-9
         and eff["source"] == "frozen_default",
         {"exact_306000_ok": ok_exact, "reject_432000": reject_432,
          "reject_432000_without_dirs": reject_432_nodirs,
          "reject_432000_window_ctx": reject_ctx,
          "self_approved_amendment_rejected": self_rejected, "effective": eff})


# --------------------------------------------------------------------------- #
# M2：合法授权后有效上限 120h / 预警 110h
# --------------------------------------------------------------------------- #
def m2_valid_auth_120h(sb: Path):
    dirs = _mk_w2_root(sb, "m2")
    rep = OB.reconcile_w2(dirs, execution_commit=COMMIT)
    eff = OB.effective_budget(dirs)
    now = time.time()
    ok_432 = _raises(OB.assert_budget_lock, cumulative_budget_sec=432000.0,
                     window_buffer_sec=1800.0, window_deadline_ts=now + 3600.0,
                     formal=True, dirs=dirs) is False
    over_432 = _raises(OB.assert_budget_lock, cumulative_budget_sec=432001.0,
                       window_buffer_sec=1800.0, window_deadline_ts=now + 3600.0,
                       formal=True, dirs=dirs)
    ctx = OB._window_ctx(SimpleNamespace(cumulative_budget_sec=None,
                                         window_deadline_ts=now + 3600.0,
                                         window_max_sec=0.0, window_buffer_sec=1800.0,
                                         window_id="M2"), formal=True, dirs=dirs)
    _rec("M2_valid_auth_effective_cap_120h_warn_110h",
         rep.get("verdict") == "PASS"
         and abs(float(eff["cumulative_budget_sec"]) - 432000.0) < 1e-9
         and abs(float(eff["warn_sec"]) - 396000.0) < 1e-9
         and eff["amendment_auth_id"] == AUTH_BUDGET and eff["source"] == "approved_amendment"
         and ok_432 and over_432 and abs(float(ctx["budget_sec"]) - 432000.0) < 1e-9
         and abs(float(ctx["warn_sec"]) - 396000.0) < 1e-9
         and ctx["budget_source"] == "approved_amendment",
         {"effective": eff, "accept_432000": ok_432, "reject_432001": over_432,
          "ctx_budget_sec": ctx["budget_sec"], "ctx_warn_sec": ctx["warn_sec"],
          "ctx_budget_source": ctx["budget_source"]})


# --------------------------------------------------------------------------- #
# M3：真实 w2_raw_evidence 副本的 362 条全部识别跳过
# --------------------------------------------------------------------------- #
def m3_real_362_all_done(sb: Path):
    dirs = _mk_w2_root(sb, "m3")
    rep = OB.reconcile_w2(dirs, execution_commit=COMMIT)
    done = OB.load_done_ob(dirs["jsonl"], dirs["root"], expect=OB.expect_from_mode(MODE_PROD))
    pre = OB.resume_preflight(dirs, OB.load_config(), MODE_PROD, "inner")
    _rec("M3_real_w2_evidence_362_all_recognized_and_skipped",
         len(done) == 362 and pre["n_ok"] == 362 and pre["n_inner_ok"] == 362
         and pre["n_expected_inner"] == 576 and not pre["quarantined"]
         and not pre["recovered"]["moved"] and rep["report"]["n_inner_done"] == 362,
         {"n_done": len(done), "preflight": {k: pre[k] for k in
          ("n_ok", "n_inner_ok", "n_outer_ok", "n_expected_inner", "n_expected_outer")},
          "quarantined": pre["quarantined"]})


# --------------------------------------------------------------------------- #
# M4：下一条待跑精确匹配 e3_supcon s42 L r0 lr=5e-4 tau=1.0（run_identity）
# --------------------------------------------------------------------------- #
def m4_next_run_exact(sb: Path):
    dirs = _mk_w2_root(sb, "m4")
    rep = OB.reconcile_w2(dirs, execution_commit=COMMIT)
    cfg = OB.load_config()
    nxt = OB._pending_inner_first(dirs, cfg, MODE_PROD)
    _rec("M4_next_pending_exact_e3_supcon_s42_L_r0_lr5e-4_tau1.0",
         nxt is not None and nxt["arm"] == "e3_supcon" and nxt["seed"] == 42
         and nxt["outer_fold"] == "L" and nxt["inner_round"] == 0
         and abs(float(nxt["hyperparams"]["lr_head"]) - 5e-4) < 1e-12
         and abs(float(nxt["hyperparams"]["tau"]) - 1.0) < 1e-12
         and nxt["run_identity"] == W2_IDENT and nxt["run_uid"] == W2_IDENT[:24]
         and rep["report"]["next_inner"]["run_identity"] == W2_IDENT
         and rep["report"]["n_inner_pending"] == 214
         and rep["report"]["n_outer_pending"] == 24
         and rep["report"]["open_attempts"] == 0,
         {"next": nxt, "n_inner_pending": rep["report"]["n_inner_pending"],
          "n_outer_pending": rep["report"]["n_outer_pending"],
          "open_attempts": rep["report"]["open_attempts"]})


# --------------------------------------------------------------------------- #
# M5：结算后有效累计精确 220558.843 s；跨时空晚重启不污染 W2 计时
# --------------------------------------------------------------------------- #
def m5_billing_exact(sb: Path):
    dirs = _mk_w2_root(sb, "m5")
    OB.reconcile_w2(dirs, execution_commit=COMMIT)
    u1 = OB.session_usage_sec(dirs, est_sec=900.0)
    u2 = OB.session_usage_sec(dirs, est_sec=900.0, now=time.time() + 3 * 86400.0)
    u3 = OB.session_usage_sec(dirs, est_sec=900.0, now=time.time() - 86400.0)
    u4 = OB.cumulative_used_sec([], dirs)
    states = {d["session_id"]: d["state"] for d in u1["details"]}
    _rec("M5_settled_cumulative_exact_220558_843_late_restart_clean",
         abs(u1["used_sec"] - 220558.843) < 1e-3
         and abs(u2["used_sec"] - 220558.843) < 1e-3
         and abs(u3["used_sec"] - 220558.843) < 1e-3
         and abs(u4 - 220558.843) < 1e-3
         and u1["n_settled"] == 1 and states.get(W2_SID) == "manually_settled"
         and u1["n_adjudicated"] == 0 and abs(u1["current_sec"]) < 1e-6,
         {"used_sec": u1["used_sec"], "used_now_plus_3d": u2["used_sec"],
          "used_now_minus_1d": u3["used_sec"], "cumulative_used_sec": u4,
          "n_settled": u1["n_settled"], "n_adjudicated": u1["n_adjudicated"],
          "session_states": states, "settled": u1["settled"]})


# --------------------------------------------------------------------------- #
# M6：重复执行结算/迁移幂等（不重复计费；CLI 同样幂等）
# --------------------------------------------------------------------------- #
def m6_idempotent(sb: Path):
    dirs = _mk_w2_root(sb, "m6")
    r1 = OB.reconcile_w2(dirs, execution_commit=COMMIT)
    s1 = _gov_counts(dirs)
    r2 = OB.reconcile_w2(dirs, execution_commit=COMMIT)
    s2 = _gov_counts(dirs)
    r3 = OB.reconcile_w2(dirs, execution_commit=COMMIT, stop_after_step=2)
    s3 = _gov_counts(dirs)
    u = OB.session_usage_sec(dirs, est_sec=900.0)
    # CLI（子进程）两次 —— 全新拷贝
    d_cli = _mk_w2_root(sb, "m6_cli")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    cli = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "exp022_optionb_runner.py", "--stage",
                            "reconcile-w2", "--prod-root", str(d_cli["root"]),
                            "--execution-commit", COMMIT],
                           cwd=str(HERE), capture_output=True, text=True, env=env, timeout=600)
        out = (p.stdout or "").strip()
        cli.append({"rc": p.returncode, "starts_json": out.startswith("{"),
                    "verdict_pass": '"verdict": "PASS"' in out.replace("'", '"'),
                    "tail": out[-120:]})
    s_cli = _gov_counts(d_cli)
    _rec("M6_repeat_reconcile_and_cli_idempotent_no_double_billing",
         r1["verdict"] == "PASS" and r2["verdict"] == "PASS"
         and r3["verdict"] == "PARTIAL" and s1 == s2 == s3 == s_cli
         and s1["n_mig"] == 1 and s1["n_amend"] == 1 and s1["n_ledger"] == 729
         and s1["n_runs"] == 362 and abs(u["used_sec"] - 220558.843) < 1e-3
         and all(c["rc"] == 0 and c["starts_json"] and c["verdict_pass"] for c in cli),
         {"counts": s1, "used_sec": u["used_sec"], "cli": cli})


# --------------------------------------------------------------------------- #
# M7：篡改授权 / 历史账本 / stage_meta / 执行版本 → Fail-Closed
# --------------------------------------------------------------------------- #
def m7_tamper_fail_closed(sb: Path):
    base = _mk_w2_root(sb, "m7_base")
    OB.reconcile_w2(base, execution_commit=COMMIT)
    res = {}

    d = _clone(base, sb, "m7_auth")
    _rewrite_jsonl(d["root"] / OB.BUDGET_AMENDMENTS_NAME,
                   lambda r: r.update(auth_id="EXP022-OB-BUDGET120-FAKE"))
    res["auth_id_tampered_rejected"] = _raises(OB.effective_budget, d)

    d = _clone(base, sb, "m7_value")
    _rewrite_jsonl(d["root"] / OB.BUDGET_AMENDMENTS_NAME,
                   lambda r: r.update(new_cumulative_budget_sec=480000.0))
    res["amendment_value_tampered_rejected"] = _raises(OB.effective_budget, d)

    d = _clone(base, sb, "m7_ledger")
    _rewrite_jsonl(d["root"] / OB.LEDGER_NAME,
                   lambda r: r.update(session_wall_sec=123.0)
                   if r.get("event") == "SESSION_END" else None)
    res["ledger_history_tampered_rejected"] = _raises(OB.load_execution_migrations, d)

    d = _clone(base, sb, "m7_stage_meta")
    smp = d["root"] / "stage_meta.json"
    doc = json.loads(smp.read_text(encoding="utf-8"))
    doc["env"]["precision"] = "bf16"
    smp.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    res["stage_meta_tampered_rejected"] = (
        _raises(OB.load_execution_migrations, d) and _raises(OB._reconcile_w2_precheck, d))

    d = _clone(base, sb, "m7_exec")
    _rewrite_jsonl(d["root"] / OB.EXECUTION_MIGRATIONS_NAME,
                   lambda r: r.update(new_runner_sha256="0" * 64))
    res["execution_version_tampered_rejected"] = _raises(OB.load_execution_migrations, d)

    d = _clone(base, sb, "m7_chain")
    _rewrite_jsonl(d["root"] / OB.BUDGET_AMENDMENTS_NAME,
                   lambda r: r.update(prev_record_sha256="0" * 64))
    res["chain_broken_rejected"] = _raises(OB.effective_budget, d)

    d = _clone(base, sb, "m7_commit")
    _rewrite_jsonl(d["root"] / OB.EXECUTION_MIGRATIONS_NAME,
                   lambda r: r.update(new_commit="not-a-commit"))
    res["execution_commit_malformed_rejected"] = _raises(OB.load_execution_migrations, d)

    _rec("M7_tamper_authorization_ledger_stage_meta_execution_all_fail_closed",
         all(bool(v) for v in res.values()), res)


# --------------------------------------------------------------------------- #
# 混合执行版本：362 真实（ed09cbb）+ 214 合成（新 runner）
# --------------------------------------------------------------------------- #
def _synth_inner(present_records: list, cfg: dict, dirs: dict, mode: dict) -> list:
    have: dict = {}
    for r in present_records:
        if r.get("status") == "ok" and r.get("stage") == "inner":
            h = r.get("hyperparams") or {}
            have.setdefault((r["arm"], int(r["seed"]), str(r["outer_fold"])), set()).add(
                (round(float(h["lr_head"]), 10), round(float(h["tau"]), 10),
                 int(r["inner_round"])))
    meta = OB.execution_metadata(dirs)
    add, i = [], 0
    for r in OB.enumerate_runs_ob(cfg):
        if r["stage"] != "inner":
            continue
        key = (r["arm"], int(r["seed"]), str(r["outer_fold"]))
        got = (round(float(r["hyperparams"]["lr_head"]), 10),
               round(float(r["hyperparams"]["tau"]), 10), int(r["inner_round"]))
        if got in have.get(key, set()):
            continue
        base = OB.record_base(cfg, stage="inner", arm=r["arm"], seed=r["seed"],
                              fold=r["outer_fold"], rnd=r["inner_round"],
                              hyper=r["hyperparams"], mode=mode, device=mode["device"])
        dev = [s for s in R.SOURCES if s not in (r["outer_fold"],)]
        i += 1
        base.update(meta)
        base.update({"status": "ok", "n_train": 3548, "n_val": 2426,
                     "inner_val": dev[int(r["inner_round"]) % len(dev)],
                     "C_train_n": 6, "C_eval_n": 6, "C_eval": [0, 1],
                     "curve": [{"epoch": 1, "score": 0.60}, {"epoch": 2, "score": 0.66}],
                     "best_epoch": 2, "epochs_run": 2, "epochs_budget": 8,
                     "score": round(0.70 + 0.01 * (i % 9), 6),
                     "early_stop": {"triggered": False}, "restored_best": True,
                     "monitor": "inner_C_eval_macro_f1", "stopped_early": False,
                     "lora_diag": {}, "aux_diag": {}, "batch_id_hashes": [],
                     "schedule_hash": "synth_mig", "outer_guard": {
                         "violations": 0, "positions_by_stream": {"A": 1, "B": 1}},
                     "resource": {"actual_device": "cuda:0", "gpu_name": "synthetic"},
                     "backbone_meta": {}, "augment": True,
                     "augment_impl": "exp022_pixel_augment.pixel_augment",
                     "device": "cuda:0"})
        base["run_identity"] = OB.canonical_run_identity(base)
        add.append(base)
    return add


def _select_all(records: list, cfg: dict) -> tuple:
    sels, fails = {}, []
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            for fold in cfg["sources"]:
                k = f"{arm}|s{seed}|{fold}"
                try:
                    sels[k] = OB.select_inner_params_ob(records, arm, seed, cfg["init"], fold,
                                                        mode="production")
                except Exception as e:                                  # noqa: BLE001
                    fails.append(f"{k}: {type(e).__name__}: {e}"[:200])
    return sels, fails


# --------------------------------------------------------------------------- #
# M8：混合执行版本 576 条正确完成 24 组 select_inner_params_ob
# --------------------------------------------------------------------------- #
def m8_mixed_576_select24(sb: Path):
    dirs = _mk_w2_root(sb, "m8")
    OB.reconcile_w2(dirs, execution_commit=COMMIT)
    cfg = OB.load_config()
    real = OB.load_records_strict(dirs["jsonl"])
    add = _synth_inner(real, cfg, dirs, MODE_PROD)
    _append_records(dirs, add)
    all_recs = OB.load_records_strict(dirs["jsonl"])
    inner = [r for r in all_recs if r.get("status") == "ok" and r.get("stage") == "inner"]
    sels, fails = _select_all(all_recs, cfg)
    n_real_inner = len([r for r in real if r.get("status") == "ok" and r.get("stage") == "inner"])
    _rec("M8_mixed_exec_versions_576_select24_groups",
         len(add) == 214 and len(inner) == 576 and n_real_inner == 362
         and len(sels) == 24 and not fails
         and all(int(v["n_records"]) == 24 for v in sels.values())
         and all(v["protocol_hash"] == OB.PROTOCOL_ANCHOR for v in sels.values()),
         {"n_synthetic_added": len(add), "n_inner": len(inner),
          "n_real_inner": n_real_inner, "n_groups_ok": len(sels), "fails": fails[:4],
          "sample": {k: {kk: v[kk] for kk in ("lr_head", "tau", "best_epoch", "mean_score")}
                     for k, v in list(sels.items())[:2]}})


# --------------------------------------------------------------------------- #
# M9：混合执行版本完整 600 条通过最终审计（isolation-audit full 模式）
# --------------------------------------------------------------------------- #
def m9_mixed_600_full_audit(sb: Path):
    dirs = _mk_w2_root(sb, "m9")
    OB.reconcile_w2(dirs, execution_commit=COMMIT)
    cfg = OB.load_config()
    real = OB.load_records_strict(dirs["jsonl"])
    add = _synth_inner(real, cfg, dirs, MODE_PROD)
    _append_records(dirs, add)
    all_recs = OB.load_records_strict(dirs["jsonl"])
    sel_doc = OB.write_selection_ob(dirs, all_recs, cfg, mode="production")
    sd = OB.load_dataset("synthetic", 192, seed=0)
    split, idx = OB.make_split_ob(sd, "synthetic")
    meta = OB.execution_metadata(dirs)
    qy = np.asarray(sd["qy"])
    outer_added = 0
    for r in OB.enumerate_runs_ob(cfg):
        if r["stage"] != "outer":
            continue
        k = f"{r['arm']}|s{r['seed']}|{r['outer_fold']}"
        ent = (sel_doc.get("selections") or {}).get(k) or {}
        if "error" in ent or "lr_head" not in ent:
            raise OB.OptionBError(f"selection 缺条目/为错误：{k}")
        hp = {"lr_head": float(ent["lr_head"]), "tau": float(ent["tau"]),
              "from_inner_selection": True}
        m = dict(MODE_PROD, max_epochs=int(ent["best_epoch"]))
        base = OB.record_base(cfg, stage="outer", arm=r["arm"], seed=r["seed"],
                              fold=r["outer_fold"], rnd=-1, hyper=hp, mode=m, device=m["device"])
        base.update(meta)
        base.update({"status": "ok",
                     "n_train": int(OB.OUTER_TRAIN_ANCHOR[r["outer_fold"]]), "n_val": 0,
                     "inner_val": None, "C_train_n": 6, "C_eval_n": 0, "C_eval": [],
                     "curve": [{"epoch": 1, "score": 0.62}], "best_epoch": 1,
                     "epochs_run": 1, "epochs_budget": int(ent["best_epoch"]),
                     "score": 0.62, "early_stop": {"triggered": False}, "restored_best": True,
                     "monitor": "inner_C_eval_macro_f1", "stopped_early": False,
                     "lora_diag": {}, "aux_diag": {}, "batch_id_hashes": [],
                     "schedule_hash": "synth_mig_outer", "outer_guard": {
                         "violations": 0, "positions_by_stream": {"A": 1, "B": 1}},
                     "resource": {"actual_device": "cuda:0", "gpu_name": "synthetic"},
                     "backbone_meta": {}, "augment": True,
                     "augment_impl": "exp022_pixel_augment.pixel_augment", "device": "cuda:0"})
        base["run_identity"] = OB.canonical_run_identity(base)
        ck = Path(dirs["ckpt"]) / OB.artifact_ckpt_name(base)
        payload = {"state": {"lora": {}, "heads": {}},
                   "config": {kk: base.get(kk) for kk in OB.CKPT_IDENTITY_FIELDS},
                   "lora_r": 8, "heads_metric": True, "best_epoch": int(base["best_epoch"]),
                   "augment": True, "split_version": R.SPLIT_VERSION,
                   "run_identity": base["run_identity"]}
        R.save_ckpt(ck, payload)
        base["ckpt"] = {"path": str(ck), "bytes": int(ck.stat().st_size),
                        "sha256": R.sha256_file(ck), "run_identity": base["run_identity"]}
        base["ckpt_path"], base["ckpt_sha256"] = base["ckpt"]["path"], base["ckpt"]["sha256"]
        ent_o = OB.build_entries_ob(sd, r["outer_fold"], -1, fixture="synthetic",
                                    idx=idx, split=split)["outer"]
        lines = ["pos\tpred_index\tpred_real_id\ttrue_real_id"]
        for pos in np.asarray(ent_o["outer_ids"]).tolist():
            lines.append(f"{int(pos)}\t0\t{int(qy[int(pos)])}\t{int(qy[int(pos)])}")
        p = Path(dirs["preds"]) / OB.artifact_preds_name(base)
        p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        base["preds"] = {"path": str(p), "bytes": int(p.stat().st_size),
                         "sha256": R.sha256_file(p), "n": int(len(ent_o["outer_ids"]))}
        base["pred_path"], base["pred_sha256"] = base["preds"]["path"], base["preds"]["sha256"]
        base["run_identity"] = OB.canonical_run_identity(base)
        _append_records(dirs, [base])
        outer_added += 1
    ns = SimpleNamespace(prod_root=str(dirs["root"]), fixture="synthetic", n_synth=192,
                         expected_device="cuda:0", cleanup=False, report_out=None,
                         overwrite_report=True)
    rc = OB.stage_isolation_audit(ns)
    rep_p = Path(dirs["root"]) / "isolation_audit_report.json"
    rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
    checks = rep.get("checks") or {}
    _rec("M9_mixed_600_full_final_audit_pass",
         rc == 0 and rep.get("verdict") == "PASS" and outer_added == 24
         and (rep.get("meta") or {}).get("mode") == "full"
         and (rep.get("counts") or {}).get("n_ok") == 600,
         {"rc": rc, "verdict": rep.get("verdict"), "mode": (rep.get("meta") or {}).get("mode"),
          "n_ok": (rep.get("counts") or {}).get("n_ok"),
          "n_checks": len(checks),
          "failed_checks": [k for k, v in checks.items() if not v][:8]})


# --------------------------------------------------------------------------- #
# M10：6 步中任意一步中断后重跑 → 安全幂等恢复
# --------------------------------------------------------------------------- #
def m10_interrupt_resume_idempotent(sb: Path):
    ref = _mk_w2_root(sb, "m10_ref")
    ref_rep = OB.reconcile_w2(ref, execution_commit=COMMIT)
    ref_sig = _gov_counts(ref)
    ref_used = OB.session_usage_sec(ref, est_sec=900.0)["used_sec"]
    cases, all_ok = {}, True
    for k in (1, 2, 3, 4, 5):
        d = _mk_w2_root(sb, f"m10_k{k}")
        part = OB.reconcile_w2(d, execution_commit=COMMIT, stop_after_step=k)
        mid = _gov_counts(d)
        fin = OB.reconcile_w2(d, execution_commit=COMMIT)
        sig = _gov_counts(d)
        used = OB.session_usage_sec(d, est_sec=900.0)["used_sec"]
        okk = (part.get("verdict") == "PARTIAL" and part.get("stopped_after_step") == k
               and fin.get("verdict") == "PASS" and sig == ref_sig
               and abs(used - ref_used) < 1e-3 and abs(used - 220558.843) < 1e-3
               and (fin.get("report") or {}).get("n_inner_pending") == 214
               and (fin.get("report") or {}).get("open_attempts") == 0)
        cases[f"interrupt_after_step_{k}"] = {
            "partial": part.get("verdict"), "mid": mid, "final": sig,
            "used_sec": used, "ok": bool(okk)}
        all_ok &= bool(okk)
    _rec("M10_interrupt_any_step_then_rerun_idempotent_resume",
         all_ok and ref_rep.get("verdict") == "PASS",
         {"reference": ref_sig, "reference_used_sec": ref_used, "cases": cases})


def main() -> int:
    print("=== EXP022 Option B · W2 结算 + 85h→120h 预算迁移（M1–M10）纯 CPU 测试 ===",
          flush=True)
    torch.set_num_threads(4)
    assert torch.cuda.is_available() is False
    RES["meta"]["cuda_available"] = False
    sb = HERE / "_ob_mig_ut"
    if sb.exists():
        shutil.rmtree(sb)
    sb.mkdir(parents=True)
    old_sb = os.environ.get("EXP022_OB_SANDBOX_ROOT")
    old_cfg = os.environ.pop("EXP022_OB_CONFIG", None)
    old_img = os.environ.pop("EXP022_OB_IMG_CACHE", None)
    os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sb)
    orig = PA.load_real_u8

    def _boom(*a, **k):
        raise AssertionError("测试禁止调用 PA.load_real_u8（真实图像缓存）")

    PA.load_real_u8 = _boom
    try:
        m1_no_auth_hard_cap(sb)
        m2_valid_auth_120h(sb)
        m3_real_362_all_done(sb)
        m4_next_run_exact(sb)
        m5_billing_exact(sb)
        m6_idempotent(sb)
        m7_tamper_fail_closed(sb)
        m8_mixed_576_select24(sb)
        m9_mixed_600_full_audit(sb)
        m10_interrupt_resume_idempotent(sb)
    finally:
        PA.load_real_u8 = orig
        shutil.rmtree(sb, ignore_errors=True)
        if old_sb is None:
            os.environ.pop("EXP022_OB_SANDBOX_ROOT", None)
        else:
            os.environ["EXP022_OB_SANDBOX_ROOT"] = old_sb
        if old_cfg is not None:
            os.environ["EXP022_OB_CONFIG"] = old_cfg
        if old_img is not None:
            os.environ["EXP022_OB_IMG_CACHE"] = old_img
    RES["meta"]["real_image_reads"] = OB.REAL_READ_COUNTER["calls"]
    RES["meta"]["gpu_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    n = sum(1 for v in RES.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in RES.values() if isinstance(v, dict) and v.get("PASS"))
    RES["verdict"] = "PASS" if (nok == n == 10 and RES["meta"]["real_image_reads"] == 0) \
        else "FAIL"
    OUT.write_text(json.dumps(RES, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                   encoding="utf-8")
    print(f"\n{nok}/{n} PASS | VERDICT={RES['verdict']} | "
          f"real_image_reads={RES['meta']['real_image_reads']} "
          f"| gpu_bytes={RES['meta']['gpu_bytes']}", flush=True)
    for k, v in RES.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:400])
    return 0 if RES["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
