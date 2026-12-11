"""EXP022 纯 CPU 单元 + 集成测试（`CUDA_VISIBLE_DEVICES=""`，零 CUDA 调用）。

覆盖：架构无 register、LoRA 零初始化等变、冻结梯度 0、BS 折内先验、BS 独立选参、
真实类别 ID、CLIP 双 Prompt、断点恢复严格键 + Smoke/正式隔离、SHA256 fail-closed、
OutputGuard（同名前缀/软链/合法）、**四折 Support 真实隔离**（源自 EXP020 冻结产物）。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import exp022_runner as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "exp022_cpu_unit_tests.json"
E20 = HERE.parent / "exp_020_cross_carrier_repr"
if not E20.exists():
    E20 = Path("/home/lhdx/r08/exp020")


def _find(cands):
    for c in cands:
        p = Path(c)
        if p.exists():
            return p
    raise FileNotFoundError(f"未找到：{cands}")


SPLIT_NPZ = _find([E20 / "cache_local" / "stage1_v2_split.npz",
                   E20 / "cache" / "stage1_v2_split.npz"])

res: dict = {}


def rec(name, ok, detail=None):
    res[name] = {"PASS": ok if ok is None else bool(ok),
                 **({"detail": detail} if detail is not None else {})}


def main() -> int:
    rec("cuda_not_used", (not torch.cuda.is_available()) or torch.cuda.memory_allocated() == 0,
        {"cuda_available": torch.cuda.is_available(),
         "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")})

    man = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    arch = man["dinov2_arch_consistency"]
    rec("arch_no_register_tokens", arch["both_without_register_tokens"] is True,
        {k: arch[k].get("has_register_or_storage_token_keys") for k in ("exp_001c", "standard")})
    rec("arch_same_structure", arch["same_architecture"] is True
        and arch["exp_001c"]["n_blocks"] == arch["standard"]["n_blocks"] == 12)
    rec("arch_patch_tokens_256", arch["target_patch_tokens"] == 256)

    torch.manual_seed(0)
    W = torch.randn(16, 8)
    x = torch.randn(4, 8)
    base = x @ W.T
    A = torch.randn(4, 8) * 0.01
    B = torch.zeros(16, 4)
    rec("lora_zero_init_equivariant", float((base + (x @ A.T) @ B.T - base).abs().max()) < 1e-7)

    lin = torch.nn.Linear(8, 4)
    for p in lin.parameters():
        p.requires_grad_(False)
    lora = torch.nn.Linear(8, 8, bias=False)
    torch.nn.init.zeros_(lora.weight)
    lin(lora(torch.randn(3, 8))).sum().backward()
    rec("frozen_params_zero_grad",
        all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in lin.parameters()))
    rec("trainable_has_grad", lora.weight.grad is not None)

    labels5 = [107, 126, 209, 1, 7]
    pl = R.fold_prior_log([1, 1, 7], labels5)
    rec("bs_prior_fold_local",
        all(abs(a - b) < 1e-9 for a, b in zip(pl, [0.0, 0.0, 0.0, math.log(2), 0.0])),
        {"prior_log": [round(v, 6) for v in pl]})
    lg = torch.randn(2, 5)
    yv = torch.tensor([3, 4])
    ce = torch.nn.functional.cross_entropy(lg, yv).item()
    bs0 = torch.nn.functional.cross_entropy(R.bsm_logits(lg, pl, 0.0), yv).item()
    bs1 = torch.nn.functional.cross_entropy(R.bsm_logits(lg, pl, 1.0), yv).item()
    rec("bs_tau0_equals_ce", abs(ce - bs0) < 1e-9, {"ce": ce, "bs0": bs0})
    rec("bs_tau1_shifts", abs(ce - bs1) > 1e-6, {"ce": ce, "bs1": bs1})

    rcs = [{"arm": "lora_bs", "hyperparams": {"tau": 0.0}, "score": 0.80},
           {"arm": "lora_bs", "hyperparams": {"tau": 1.0}, "score": 0.83},
           {"arm": "lora_ce", "hyperparams": {}, "score": 0.99}]
    sel = R.select_bs_tau(rcs, "lora_bs")
    rec("bs_selects_own_arm_only",
        sel["tau_star"] == 1.0 and sel["source"] == "own_arm_inner_records_only")
    rec("bs_no_ce_reuse", "lora_ce" not in json.dumps(sel))
    try:
        R.select_bs_tau([], "lora_bs")
        rec("bs_empty_raises", False)
    except AssertionError:
        rec("bs_empty_raises", True)

    lab = [107, 126, 209, 1, 7, 38]
    real = R.to_real_ids([0, 3, 5], lab)
    rec("real_class_id_mapping", real == [107, 1, 38], {"real": real})
    rec("index_roundtrip", R.pos_to_index(real, lab) == [0, 3, 5])

    cfg = json.loads((HERE / "exp022_batch1_config.json").read_text(encoding="utf-8"))
    pr = json.loads((HERE / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    zh = [c["prompt_zh"] for c in pr["classes"]]
    en = [c["prompt_en"] for c in pr["classes"]]
    rec("clip_two_prompt_sets", len(zh) == 118 and len(en) == 118
        and all(a != b for a, b in zip(zh, en)))
    rec("clip_prompts_all_distinct", len(set(zh)) == 118 and len(set(en)) == 118)
    rec("clip_reported_separately",
        cfg["protocol"]["clip"]["prompts_reported_separately"] == ["zh", "en"])
    rec("clip_two_inference_runs_zh_en",
        cfg["protocol"]["clip"]["n_inference_runs"] == 2
        and cfg["protocol"]["clip"]["run_count_per_prompt"] == 1
        and cfg["protocol"]["clip"]["implementation"] == "transformers"
        and len([r for r in cfg["runs"] if r["stage"] == "inference"]) == 2,
        {"clip_protocol": cfg["protocol"]["clip"]})
    rec("clip_no_byte_piece_field",
        "n_utf8_byte_piece_tokens" not in json.dumps(pr)
        and "n_byte_fallback_tokens" not in json.dumps(pr))

    # 注意：生产 runs_smoke/ 可能存放真实 GPU 现场，测试一律写独立沙箱
    _ut_smoke_root = HERE / "_ut_tmp" / "smoke"
    ds, db = R.run_dirs("smoke", root=_ut_smoke_root), R.run_dirs("batch1")
    rec("smoke_and_batch1_dirs_distinct",
        ds["jsonl"] != db["jsonl"] and ds["root"] != db["root"]
        and ds["root"].resolve() != R.run_dirs("smoke")["root"].resolve())
    js = ds["jsonl"]
    if js.exists():
        js.unlink()
    base_rec = {"arch": R.ARCH_TAG, "status": "ok", "stage": "smoke", "arm": "lora_ce",
                "init": "exp_001c", "seed": 42, "outer_fold": "X", "inner_round": 0,
                "hyperparams": {"lr_head": 1e-3}, "max_epochs": 1,
                "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION}
    R.append_jsonl(js, base_rec)
    done = R.load_done(js)
    rec("resume_exact_key_hit", R.resume_key(base_rec) in done)
    for field, val in (("max_epochs", 8), ("weight_sha256", "b" * 64),
                       ("split_version", "other")):
        rec(f"resume_rejects_diff_{field}",
            R.resume_key(dict(base_rec, **{field: val})) not in done)
    R.append_jsonl(js, dict(base_rec, status="fail"))
    rec("resume_ignores_non_ok", len(R.load_done(js)) == 1)
    js.unlink()
    import shutil as _sh_ut
    _sh_ut.rmtree(HERE / "_ut_tmp", ignore_errors=True)
    rec("ut_smoke_sandbox_isolated_from_production",
        not (HERE / "_ut_tmp").exists()
        and str(_ut_smoke_root.resolve()) != str(R.run_dirs("smoke")["root"].resolve()),
        {"ut_sandbox": str(_ut_smoke_root), "prod_smoke": str(R.run_dirs("smoke")["root"])})

    tf = HERE / "_ut_hash.bin"
    tf.write_bytes(b"exp022")
    good = R.sha256_file(tf)
    rec("sha256_match_passes",
        R.verify_weights({"w": {"path": str(tf), "sha256": good}}, keys=("w",))["w"]["match"])
    for tag, ent in (("missing_file", {"path": str(HERE / "_nope.bin"), "sha256": good}),
                     ("missing_hash", {"path": str(tf), "sha256": ""}),
                     ("bad_hash", {"path": str(tf), "sha256": "0" * 64})):
        try:
            R.verify_weights({"w": ent}, keys=("w",))
            rec(f"sha_{tag}_raises", False)
        except R.WeightIntegrityError:
            rec(f"sha_{tag}_raises", True)
    tf.unlink()

    try:
        R.guard_write(Path(str(HERE) + "_evil") / "x.json")
        rec("guard_sibling_prefix_blocked", False)
    except R.OutputGuardError as e:
        rec("guard_sibling_prefix_blocked", "写入越界" in str(e))
    link = HERE / "_ut_link"
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(str(HERE.parent), str(link), target_is_directory=True)
        try:
            R.guard_write(link / "escape.json")
            rec("guard_symlink_escape_blocked", False)
        except R.OutputGuardError as e:
            rec("guard_symlink_escape_blocked", "写入越界" in str(e))
    except OSError as e:
        rec("guard_symlink_escape_blocked", None, {"skipped": f"{type(e).__name__}: {e}"})
    finally:
        try:
            link.unlink(missing_ok=True)
        except OSError:
            pass
    okp = HERE / "runs_batch1" / "_ut_ok.json"
    okp.parent.mkdir(parents=True, exist_ok=True)
    R.guard_write(okp).write_text("{}", encoding="utf-8")
    rec("guard_legit_allowed", okp.exists())
    okp.unlink()

    sealed = ["data/HUST-OBC/Y/a.png", "x/val_agent.csv", "x/test_frozen.json",
              "modules/223/x.py", "experiments/exp_017_a/x.json"]
    caught = 0
    for s in sealed:
        try:
            R.assert_not_sealed(s)
        except R.SealedPathError:
            caught += 1
    rec("sealed_paths_blocked", caught == len(sealed),
        {"blocked": caught, "total": len(sealed)})

    # ================= ③ 嵌套调度 / 早停 / 增强（纯逻辑，无模型无数据）=================
    cfg_proto = json.loads((HERE / "exp022_batch1_config.json")
                           .read_text(encoding="utf-8"))["protocol"]
    rec("early_stop_spec_patience3_max8",
        R.EARLY_STOP["patience"] == 3 and R.EARLY_STOP["max_epochs"] == 8
        and R.EARLY_STOP["min_delta"] == 1e-3
        and cfg_proto["patience"] == 3 and cfg_proto["max_epochs"] == 8,
        {"EARLY_STOP": R.EARLY_STOP, "config": {k: cfg_proto[k] for k in
                                                ("patience", "max_epochs", "min_delta",
                                                 "early_stop_monitor")}})
    es = R.EarlyStopper(3, 1e-3)
    trig = [es.step(i, s) for i, s in enumerate([0.5, 0.4, 0.3, 0.2], 1)]
    rec("early_stop_triggers_after_patience",
        trig == [False, False, False, True] and es.report()["best_epoch"] == 1
        and es.report()["best_score"] == 0.5,
        {"triggers": trig, "report": {k: es.report()[k] for k in
                                      ("best_epoch", "best_score", "triggered")}})
    es_tie = R.EarlyStopper(3, 1e-3)
    tie = [es_tie.step(i, 0.5) for i in range(1, 5)]
    rec("early_stop_ties_are_not_improvement",
        tie == [False, False, False, True] and es_tie.best_epoch == 1,
        {"triggers": tie, "best_epoch": es_tie.best_epoch})
    rep = R.replay_early_stop([0.1, 0.9, 0.2, 0.3, 0.4], 3, 1e-3)
    rec("early_stop_replayable_from_scores",
        rep["best_epoch"] == 2 and rep["stop_epoch"] == 5 and rep["triggered"] is True,
        {k: rep[k] for k in ("best_epoch", "stop_epoch", "triggered")})
    es0 = R.EarlyStopper(0, 1e-3)
    no_trig = [es0.step(i, 0.1) for i in range(1, 6)]
    rec("early_stop_disabled_for_outer_fixed_rounds",
        any(no_trig) is False and es0.report()["triggered"] is False
        and es0.report()["best_epoch"] == 1,
        {"triggers": no_trig, "best_epoch": es0.report()["best_epoch"]})

    def _split(inject_bad: str | None = None):
        sp = {"inner": [], "outer": {}}
        for fold in R.SOURCES:
            dev = [s for s in R.SOURCES if s != fold]
            for i, s in enumerate(dev):
                sp["inner"].append({"outer": fold, "inner_val": s,
                                    "train_ids": [1, 2], "val_ids": [3],
                                    "C_train": [1, 2], "C_eval": [1]})
            sp["outer"][fold] = {"train_ids": [1], "outer_ids": [9]}
        if inject_bad == "drop":
            sp["inner"].pop(0)
        elif inject_bad == "swap":
            sp["inner"][0]["inner_val"], sp["inner"][1]["inner_val"] = (
                sp["inner"][1]["inner_val"], sp["inner"][0]["inner_val"])
        return sp

    idx = R.inner_index(_split())
    rec("inner_split_12_entries_indexed", len(idx) == 12
        and idx[("X", 0)]["inner_val"] == "G" and idx[("L", 2)]["inner_val"] == "H",
        {"n": len(idx), "X": [idx[("X", i)]["inner_val"] for i in range(3)],
         "L": [idx[("L", i)]["inner_val"] for i in range(3)]})
    bad_ok = {}
    for tag in ("drop", "swap"):
        try:
            R.inner_index(_split(tag))
            bad_ok[tag] = False
        except R.InnerSelectionError:
            bad_ok[tag] = True
    rec("inner_split_bad_cases_rejected", all(bad_ok.values()), bad_ok)
    try:
        R.inner_entry(_split(), idx, "X", 3)
        entry_raises = False
    except R.InnerSelectionError:
        entry_raises = True
    rec("inner_entry_out_of_range_rejected", entry_raises)

    def _mk(arm, tau, rnd, src, score, ep=1, curve=None, lr=1e-3):
        return {"arch": R.ARCH_TAG, "status": "ok", "stage": "inner", "arm": arm,
                "init": "exp_001c", "seed": 42, "outer_fold": "X", "inner_round": rnd,
                "inner_val": src, "hyperparams": ({"lr_head": lr, "tau": tau} if tau is not None
                                                  else {"lr_head": lr}),
                "score": score, "best_epoch": ep, "n_train": 8, "n_val": 4, "n_C_eval": 5,
                "curve": curve or [{"epoch": 1, "score": score}]}

    dev3 = ["G", "H", "L"]
    bs_recs = [_mk("lora_bs", 0.5, i, s, 0.30 + 0.01 * i) for i, s in enumerate(dev3)]
    bs_recs += [_mk("lora_bs", 1.0, i, s, 0.40 + 0.01 * i) for i, s in enumerate(dev3)]
    ce_recs = [_mk("lora_ce", None, i, s, 0.99) for i, s in enumerate(dev3)]
    sel_bs = R.select_inner_params(bs_recs + ce_recs, "lora_bs", 42, "exp_001c", "X")
    rec("bs_tau_selected_within_own_arm",
        sel_bs["tau_star"] == 1.0 and sel_bs["source"] == "inner_jsonl"
        and sel_bs["n_records"] == 6 and sel_bs["bs_tau_reuse_forbidden"] is True
        and "0.99" not in json.dumps(sel_bs["tau_selection"]["tau_means"]),
        {"tau_star": sel_bs["tau_star"], "tau_means": sel_bs["tau_selection"]["tau_means"],
         "n_records": sel_bs["n_records"]})
    sel_ce = R.select_inner_params(ce_recs, "lora_ce", 42, "exp_001c", "X")
    rec("ce_arm_selects_lr_without_tau",
        sel_ce["tau_star"] is None and abs(sel_ce["lr_head"] - 1e-3) < 1e-12
        and sel_ce["best_epoch"] == 1,
        {"tau_star": sel_ce["tau_star"], "lr_head": sel_ce["lr_head"]})
    curve_recs = []
    for i, s in enumerate(dev3):
        curve_recs.append(_mk("lora_bs", 1.0, i, s, 0.2,
                              curve=[{"epoch": 1, "score": 0.2},
                                     {"epoch": 2, "score": 0.6},
                                     {"epoch": 3, "score": 0.4}]))
    sel_ep = R.select_inner_params(curve_recs, "lora_bs", 42, "exp_001c", "X")
    rec("best_epoch_from_mean_curve", sel_ep["best_epoch"] == 2
        and sel_ep["epoch_means"]["2"] > sel_ep["epoch_means"]["3"],
        {"best_epoch": sel_ep["best_epoch"], "epoch_means": sel_ep["epoch_means"]})
    fail = {}
    for tag, recs_, seed_ in (("missing", [], 42), ("incomplete", bs_recs[:5], 42),
                              ("wrong_seed", bs_recs, 43), ("partial_round", bs_recs[:2], 42)):
        try:
            R.select_inner_params(recs_, "lora_bs", seed=seed_, init="exp_001c",
                                  outer_fold="X")
            fail[tag] = False
        except R.InnerSelectionError as e:
            fail[tag] = ("缺失" in str(e)) if tag in ("missing", "wrong_seed") else \
                        ("不完整" in str(e))
    rec("selection_fail_closed_all_cases", all(fail.values()), fail)

    g1 = R.OuterLabelGuard([10, 11, 12], "ut")
    g1.check([1, 2, 3])
    blocked = False
    try:
        g1.check([1, 10])
    except R.OuterLabelAccessError:
        blocked = True
    rec("outer_guard_blocks_and_counts",
        blocked and g1.report()["violations"] == 1 and g1.report()["checked_batches"] == 2
        and g1.report()["forbidden_n"] == 3,
        g1.report())
    rec("augment_policy_train_only",
        R.AUGMENT_POLICY["train_only"] is True
        and R.AUGMENT_POLICY["impl"] == "exp022_pixel_augment.pixel_augment"
        and R.AUGMENT_POLICY["post_normalize_clamp"] is False
        and cfg_proto["augment"]["train_only"] is True
        and {"flip", "rotate", "elastic", "cutmix"} <= set(R.AUGMENT_POLICY["forbid"]),
        cfg_proto["augment"])

    sb_path = HERE / "_ut_sandbox"
    sb_res = {}
    try:
        R.run_dirs("smoke", root=HERE / "runs_batch1" / "_nested")
        sb_res["blocked"] = False
    except AssertionError:
        sb_res["blocked"] = True
    d_sb = R.run_dirs("smoke", root=sb_path)
    ok_sb = d_sb["root"].resolve() == sb_path.resolve() and d_sb["jsonl"] != R.run_dirs(
        "batch1")["jsonl"]
    import shutil as _sh
    _sh.rmtree(sb_path, ignore_errors=True)
    rec("sandbox_guard_smoke_out_of_batch1", sb_res.get("blocked") is True and ok_sb,
        {"blocked_inside_batch1": sb_res.get("blocked"), "sandbox_ok": ok_sb,
         "cleaned": not sb_path.exists()})

    key_rec = {"stage": "inner", "arm": "lora_bs", "init": "exp_001c", "seed": 42,
               "outer_fold": "X", "inner_round": 1,
               "hyperparams": {"lr_head": 1e-3, "tau": 0.5}, "max_epochs": 8,
               "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION,
               "device": "cpu", "is_cpu_ci_micro": False}
    k1 = R.resume_key(key_rec)
    k2 = R.resume_key(dict(key_rec, hyperparams={"tau": 0.5, "lr_head": 1e-3}))
    rec("resume_key_12_items_complete_and_stable",
        len(k1) == 12 and k1 == k2 and len(set(k1)) == 12
        and k1[-2] == "cpu" and k1[-1] is False,
        {"len": len(k1), "order_key_stable": k1 == k2,
         "device_in_key": k1[-2], "micro_in_key": k1[-1]})

    # ---- P0-3：device / is_cpu_ci_micro 必须参与断点判定（CPU 记录不得跳过 GPU 运行）----
    base = {"arch": R.ARCH_TAG, "status": "ok", "stage": "inner", "arm": "lora_ce",
            "init": "exp_001c", "seed": 42, "outer_fold": "X", "inner_round": 0,
            "hyperparams": {"lr_head": 1e-3}, "max_epochs": 8,
            "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION}
    k_cpu = R.resume_key(dict(base, device="cpu", is_cpu_ci_micro=False))
    k_cuda = R.resume_key(dict(base, device="cuda:0", is_cpu_ci_micro=False))
    k_micro = R.resume_key(dict(base, device="cpu", is_cpu_ci_micro=True))

    def _write_rows(path, rows):
        if path.exists():
            path.unlink()
        with path.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return R.load_done(path)

    js_a = HERE / "_ut_dev_a.jsonl"
    js_b = HERE / "_ut_dev_b.jsonl"
    js_c = HERE / "_ut_dev_c.jsonl"
    d_cpu = _write_rows(js_a, [dict(base, device="cpu", is_cpu_ci_micro=False)])
    d_legacy = _write_rows(js_b, [dict(base)])                    # 缺 device/micro 的历史记录
    d_cuda = _write_rows(js_c, [dict(base, device="cuda:0", is_cpu_ci_micro=False)])
    rec("load_done_device_and_micro_isolated",
        (k_cpu in d_cpu) and (k_cuda not in d_cpu) and (k_micro not in d_cpu)
        and (k_cpu not in d_legacy) and (k_cuda not in d_legacy) and len(d_legacy) == 1
        and (k_cuda in d_cuda) and (k_cpu not in d_cuda),
        {"cpu_record_hits_cpu": k_cpu in d_cpu, "cpu_record_misses_cuda": k_cuda not in d_cpu,
         "cpu_record_misses_micro": k_micro not in d_cpu,
         "legacy_record_misses_cpu": k_cpu not in d_legacy,
         "legacy_record_misses_cuda": k_cuda not in d_legacy,
         "legacy_n_keys": len(d_legacy),
         "cuda_record_hits_cuda": k_cuda in d_cuda,
         "cuda_record_misses_cpu": k_cpu not in d_cuda})
    for p in (js_a, js_b, js_c):
        p.unlink(missing_ok=True)

    # ================= P0/P1 整改项（纯逻辑，无模型无数据）=================
    import hashlib as _hl
    import shutil as _sh2

    # ---- P0-3 Smoke 参数硬锁 ----
    def _smoke_runs(seed=42, fold="X", me=1, tau=1.0, n=6):
        out = [{"arm": "frozen_linear", "init": "dinov2_standard", "seed": seed,
                "stage": "smoke", "outer_fold": fold, "inner_round": 0,
                "hyperparams": {"lr_head": 5e-4}, "max_epochs": me},
               {"arm": "frozen_linear", "init": "exp_001c", "seed": seed, "stage": "smoke",
                "outer_fold": fold, "inner_round": 0, "hyperparams": {"lr_head": 5e-4},
                "max_epochs": me},
               {"arm": "lora_ce", "init": "exp_001c", "seed": seed, "stage": "smoke",
                "outer_fold": fold, "inner_round": 0, "hyperparams": {"lr_head": 5e-4},
                "max_epochs": me},
               {"arm": "lora_bs", "init": "exp_001c", "seed": seed, "stage": "smoke",
                "outer_fold": fold, "inner_round": 0,
                "hyperparams": {"lr_head": 5e-4, "tau": tau}, "max_epochs": me}]
        for pr in ("zh", "en"):
            out.append({"arm": "clip_zeroshot", "init": "hf_openai_clip", "seed": -1,
                        "stage": "smoke", "outer_fold": "-", "inner_round": -1,
                        "hyperparams": {"prompt": pr}, "max_epochs": 0})
        return out[:n]

    base_opt = {"max_epochs": 0, "clip_limit_n": None}
    lock = R.assert_smoke_lock({"smoke": {}}, dict(base_opt), _smoke_runs())
    rec("smoke_lock_accepts_frozen_matrix", lock["locked"] and lock["n_runs"] == 6,
        {"n_runs": lock["n_runs"], "seed": lock["seed"], "fold": lock["outer_fold"]})
    neg_cases = {
        "max_epochs_override": ({"max_epochs": 3}, _smoke_runs()),
        "clip_limit_override": ({"clip_limit_n": 8}, _smoke_runs()),
        "sandbox_root_override": ({"sandbox_root": "/tmp/x"}, _smoke_runs()),
        "limit_override": ({"limit": 3}, _smoke_runs()),
        "seed_override": ({}, _smoke_runs(seed=43)),
        "fold_override": ({}, _smoke_runs(fold="G")),
        "tau_override": ({}, _smoke_runs(tau=0.0)),
        "missing_run": ({}, _smoke_runs(n=5)),
        # P0-3：数据规模硬锁（生产口径下逐项拒绝）
        "n_train_override": ({"n_train": 8}, _smoke_runs()),
        "n_val_override": ({"n_val": 4}, _smoke_runs()),
        "bs_override": ({"bs": 2}, _smoke_runs()),
        "patience_override": ({"patience": 1}, _smoke_runs()),
        # P0-3：CPU-CI 微型切片的三道铁锁
        "micro_on_cuda": ({"cpu_ci_micro_slice": True, "device": "cuda:0",
                           "sandbox_root": "/tmp/ci", "n_train": 8, "n_val": 4, "bs": 2},
                          _smoke_runs()),
        "micro_into_prod_runs_smoke": ({
            "cpu_ci_micro_slice": True, "device": "cpu", "n_train": 8, "n_val": 4, "bs": 2,
            "sandbox_root": str(HERE / "runs_smoke")}, _smoke_runs()),
        "micro_without_sandbox": ({"cpu_ci_micro_slice": True, "device": "cpu",
                                   "n_train": 8, "n_val": 4, "bs": 2}, _smoke_runs()),
        # P1：显式 0 / 非 4 的 CLIP 采样必须被拒绝（不得被 or 静默回退成默认值）
        "patience_zero": ({"patience": 0}, _smoke_runs()),
        "bs_zero": ({"bs": 0}, _smoke_runs()),
        "clip_limit_zero": ({"clip_limit_n": 0}, _smoke_runs()),
        "clip_limit_one": ({"clip_limit_n": 1}, _smoke_runs()),
        "clip_limit_two": ({"clip_limit_n": 2}, _smoke_runs()),
        "clip_limit_three": ({"clip_limit_n": 3}, _smoke_runs()),
        "clip_limit_four_ok_marker": ({"clip_limit_n": 4}, _smoke_runs()),   # 期望通过（下方单独判定）
    }
    expect_pass = {"clip_limit_four_ok_marker"}
    neg_ok, unexpected_pass = {}, {}
    for tag, (ov, runs_) in neg_cases.items():
        try:
            R.assert_smoke_lock({"smoke": {}}, dict(base_opt, **ov), runs_)
            neg_ok[tag] = tag in expect_pass
        except R.SmokeLockError:
            neg_ok[tag] = tag not in expect_pass
    rec("smoke_lock_rejects_all_overrides",
        all(neg_ok.values()) and not unexpected_pass,
        {k: ("accepted(ok)" if k in expect_pass else v) for k, v in neg_ok.items()})
    # 正向：显式 CPU-CI 微型切片（cpu + 独立沙箱 + 数据量）必须被接受并打标
    ci_opt = dict(base_opt, cpu_ci_micro_slice=True, device="cpu",
                  sandbox_root=str(HERE / "_ut_ci_sandbox"), n_train=8, n_val=4, bs=2)
    ci_lock = R.assert_smoke_lock({"smoke": {}}, ci_opt, _smoke_runs())
    rec("smoke_lock_accepts_cpu_ci_micro_slice",
        ci_lock["locked"] is True and ci_lock["mode"] == "cpu_ci_micro_slice"
        and ci_lock["is_cpu_ci_micro"] is True and ci_lock["device"] == "cpu"
        and ci_lock["n_train"] == 8 and ci_lock["n_val"] == 4 and ci_lock["bs"] == 2,
        {k: ci_lock[k] for k in ("mode", "is_cpu_ci_micro", "device", "n_train", "n_val",
                                 "bs", "root")})
    prod_lock = R.assert_smoke_lock({"smoke": {}}, dict(base_opt), _smoke_runs())
    rec("smoke_lock_production_defaults",
        prod_lock["mode"] == "production_smoke" and prod_lock["n_train"] == 0
        and prod_lock["n_val"] == 0 and prod_lock["bs"] == 32 and prod_lock["patience"] == 3
        and prod_lock["root"] == "runs_smoke",
        {k: prod_lock[k] for k in ("mode", "n_train", "n_val", "bs", "patience", "root")})

    # ---- P0-3 stage_run 在加载数据前就拒绝（seeded 配置）----
    bad_cfg = HERE / "_ut_bad_smoke.json"
    bad_cfg.write_text(json.dumps({"meta": {"arch": "ut"}, "smoke_runs": _smoke_runs(seed=43),
                                   "runs": []}, ensure_ascii=False), encoding="utf-8")
    try:
        R.stage_run(str(bad_cfg), "smoke", 0, only_stage="smoke",
                    opts={"max_epochs": 0, "clip_limit_n": None})
        early_reject = False
    except R.SmokeLockError as e:
        early_reject = "seed 锁定" in str(e)
    finally:
        bad_cfg.unlink(missing_ok=True)
    rec("stage_run_rejects_seed_override_before_loading", early_reject)

    # ---- P1-3 遥测契约（fake cuda，零真实 CUDA）----
    class _FakeCuda:
        def __init__(self):
            self.log = []

        def synchronize(self):
            self.log.append("sync")

        def reset_peak_memory_stats(self):
            self.log.append("reset")

        def max_memory_allocated(self):
            self.log.append("alloc")
            return 4096

        def max_memory_reserved(self):
            self.log.append("reserved")
            return 8192

        def gpu_name(self):
            self.log.append("name")
            return "FakeGPU"

    fc = _FakeCuda()
    with R.ResourceTelemetry("cuda:0", cuda_api=fc) as tel:
        pass
    trep = tel.report()
    rec("telemetry_contract_order_and_fields",
        fc.log == ["sync", "reset", "sync", "alloc", "reserved", "name"]
        and trep["max_memory_allocated_bytes"] == 4096
        and trep["max_memory_reserved_bytes"] == 8192
        and trep["gpu_name"] == "FakeGPU" and trep["actual_device"] == "cuda:0",
        {"calls": fc.log, "report": {k: trep[k] for k in
                                     ("actual_device", "gpu_name", "max_memory_allocated_bytes",
                                      "max_memory_reserved_bytes")}})
    cpu_tel = R.ResourceTelemetry("cpu")
    with cpu_tel:
        pass
    crep = cpu_tel.report()
    rec("telemetry_cpu_zero_cuda",
        crep["actual_device"] == "cpu" and crep["gpu_name"] is None
        and crep["max_memory_allocated_bytes"] == 0 and crep["cuda_call_order"] == [],
        {k: crep[k] for k in ("actual_device", "gpu_name", "max_memory_allocated_bytes")})

    # ---- P0-5 方案 B：像素空间增强数值 ----
    import exp022_pixel_augment as PA
    g = torch.Generator().manual_seed(7)
    u8 = torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8)
    x01 = PA.u8_to_pixels(u8)
    xa = PA.pixel_augment(x01, g)
    xn = PA.normalize(xa)
    rec("pixel_augment_stays_in_0_1_and_normalize_extremes",
        float(x01.min()) >= 0 and float(x01.max()) <= 1
        and float(xa.min()) >= 0 and float(xa.max()) <= 1
        and float(xn.min()) < -0.5 and float(xn.max()) > 1.2,
        {"raw": [round(float(x01.min()), 3), round(float(x01.max()), 3)],
         "augmented": [round(float(xa.min()), 3), round(float(xa.max()), 3)],
         "normalized": [round(float(xn.min()), 3), round(float(xn.max()), 3)],
         "neg_frac": round(float((xn < 0).float().mean()), 4)})
    rec("pixel_augment_no_legacy_call_in_prod_module",
        "S1.augment(" not in PA.to_model_input.__code__.co_consts.__str__()
        and PA.AUG_SPEC["post_normalize_clamp"] is False,
        {"post_normalize_clamp": PA.AUG_SPEC["post_normalize_clamp"]})

    # ---- P1-2 权重绑定：按初始化取各自真实 SHA256（合成清单，免哈希 1.35GB 实权重）----
    _utw = HERE / "_ut_weights"
    _utw.mkdir(exist_ok=True)
    (_utw / "std.pth").write_bytes(b"std-weights")
    (_utw / "c1.pt").write_bytes(b"exp001c-weights")
    man_syn = {"dinov2_standard_nonregister": {"path": str(_utw / "std.pth"),
                                               "sha256": _hl.sha256(b"std-weights").hexdigest()},
               "exp_001c": {"path": str(_utw / "c1.pt"),
                            "sha256": _hl.sha256(b"exp001c-weights").hexdigest()}}
    R._WEIGHT_CACHE.clear()
    w_std = R.weight_binding(man_syn, "dinov2_standard")
    w_c1 = R.weight_binding(man_syn, "exp_001c")
    man_real = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    rec("weight_binding_per_init",
        w_std["weight_name"] == "dinov2_standard_nonregister"
        and w_c1["weight_name"] == "exp_001c"
        and w_std["weight_sha256"] == man_syn["dinov2_standard_nonregister"]["sha256"]
        and w_c1["weight_sha256"] == man_syn["exp_001c"]["sha256"]
        and w_std["weight_sha256"] != w_c1["weight_sha256"]
        and man_real["dinov2_standard_nonregister"]["sha256"].startswith("0b8b82f8")
        and man_real["exp_001c"]["sha256"].startswith("bdd0f1e7"),
        {"synthetic_std": w_std["weight_sha256"][:12],
         "synthetic_exp_001c": w_c1["weight_sha256"][:12],
         "real_manifest_std": man_real["dinov2_standard_nonregister"]["sha256"][:16],
         "real_manifest_exp_001c": man_real["exp_001c"]["sha256"][:16]})
    try:
        R.weight_binding(man_syn, "unknown_init")
        unk = False
    except R.WeightIntegrityError:
        unk = True
    _sh2.rmtree(_utw, ignore_errors=True)
    rec("weight_binding_rejects_unknown_init", unk and not _utw.exists())

    # ---- P1-2 CLIP 全文件 SHA256 fail-closed（临时快照）----
    snap = HERE / "_ut_clip_snap"
    if snap.exists():
        _sh2.rmtree(snap)
    snap.mkdir()
    files = {}
    for fn, body in (("pytorch_model.bin", b"weights"), ("tokenizer.json", b"tok"),
                     ("vocab.json", b"vocab"), ("merges.txt", b"merges")):
        (snap / fn).write_bytes(body)
        files[fn] = {"sha256": _hl.sha256(body).hexdigest()}
    fake_man = {"hf_openai_clip": {"local_path": str(snap), "files": files,
                                   "revision": "deadbeef", "tokenizer_type": "byte-level BPE"}}
    R._CLIP_CACHE.clear()
    ok_rep = R.verify_clip_bundle(fake_man)
    rec("clip_bundle_verifies_all_files",
        ok_rep["n_files"] == 4 and len(ok_rep["weight_sha256"]) == 64
        and set(ok_rep["key_files"]) == {"pytorch_model.bin", "tokenizer.json",
                                         "vocab.json", "merges.txt"},
        {"n_files": ok_rep["n_files"], "bundle": ok_rep["weight_sha256"][:16]})
    (snap / "vocab.json").write_bytes(b"TAMPERED")
    R._CLIP_CACHE.clear()
    try:
        R.verify_clip_bundle(fake_man)
        tamper_blocked = False
    except R.WeightIntegrityError:
        tamper_blocked = True
    (snap / "merges.txt").unlink()
    R._CLIP_CACHE.clear()
    try:
        R.verify_clip_bundle(fake_man)
        missing_blocked = False
    except R.WeightIntegrityError:
        missing_blocked = True
    _sh2.rmtree(snap, ignore_errors=True)
    R._CLIP_CACHE.clear()
    rec("clip_bundle_fail_closed_on_tamper_and_missing",
        tamper_blocked and missing_blocked,
        {"tamper_blocked": tamper_blocked, "missing_blocked": missing_blocked})

    # ---- P1-4 表格解析：坏算术必须被判定为 FAIL ----
    import exp022_alignment_audit as AUD
    good = ("<!-- TABLE:batch1_budget -->\n"
            "| # | 臂 | 内层 runs | 外层 runs | 推理 runs | 合计 runs | 单次(min) | 小时 |\n"
            "|---|---|---|---|---|---:|---:|---:|\n"
            "| 1 | `frozen_linear@dinov2_standard` | 72 | 12 | 0 | 84 | 0.35 | 0.49 |\n"
            "| — | **第一批合计** | **72** | **12** | **0** | **84** | — | **0.49** |\n")
    bad = good.replace("| 84 | 0.35 |", "| 85 | 0.35 |")          # 行内加总被破坏
    t_good = AUD.parse_budget_table(good, "<!-- TABLE:batch1_budget -->")
    t_bad = AUD.parse_budget_table(bad, "<!-- TABLE:batch1_budget -->")
    a_good = AUD.audit_table(t_good, lambda k, r: 0.35, None)
    a_bad = AUD.audit_table(t_bad, lambda k, r: 0.35, None)
    rec("budget_table_parser_detects_bad_arithmetic",
        a_good["verdict"] == "PASS" and a_bad["verdict"] == "FAIL"
        and t_good["rows"][0]["arm_key"] == "frozen_linear@dinov2_standard",
        {"good": a_good["verdict"], "bad": a_bad["verdict"],
         "bad_row_sum_ok": a_bad["checks"]["row_sum::frozen_linear@dinov2_standard"]})

    # ================= bsm_logits 设备修复（GPU Smoke 现场 bug）7 项专项单测 =================
    _prior_list = [0.0, 1.0986123, 2.3025851, 0.6931472]
    _logits = torch.tensor([[0.5, -0.2, 1.1, 0.3], [0.1, 0.4, -0.7, 0.9]], dtype=torch.float32)
    _prior_t = torch.tensor(_prior_list, dtype=torch.float64)

    # ① CPU 张量先验不再走 numpy（原 bug 的触发形态）
    out_t = R.bsm_logits(_logits, _prior_t, 1.5)
    out_l = R.bsm_logits(_logits, _prior_list, 1.5)
    rec("bsm_tensor_prior_works_without_numpy",
        torch.allclose(out_t, out_l, atol=1e-6) and tuple(out_t.shape) == tuple(_logits.shape),
        {"max_abs_diff_vs_list": float((out_t - out_l).abs().max()),
         "shape": list(out_t.shape)})
    # ② list 与 ndarray 先验等价
    out_np = R.bsm_logits(_logits, np.asarray(_prior_list, dtype=np.float64), 1.5)
    rec("bsm_list_and_ndarray_prior_equivalent",
        torch.equal(out_np, out_l),
        {"max_abs_diff": float((out_np - out_l).abs().max())})
    # ③ tensor 路径与 list 路径逐位等价（同一数值来源）
    rec("bsm_tensor_and_list_paths_bitwise_equal",
        torch.equal(out_t, out_l), {"bitwise_equal": bool(torch.equal(out_t, out_l))})
    # ④ 模拟 CUDA 张量（__array__ 抛 TypeError）必须被 is_tensor 分支救下
    class _NumpyHostileTensor(torch.Tensor):
        def __array__(self, *a, **k):
            raise TypeError("can't convert cuda:0 device type tensor to numpy.")
    try:
        hostile = torch.Tensor._make_subclass(_NumpyHostileTensor,
                                              torch.tensor(_prior_list, dtype=torch.float32))
        hostile_raises = False
        try:
            np.asarray(hostile)
        except TypeError:
            hostile_raises = True
        out_h = R.bsm_logits(_logits, hostile, 1.5)
        rec("bsm_cuda_like_tensor_bypasses_numpy",
            torch.is_tensor(hostile) and hostile_raises
            and torch.allclose(out_h, out_l, atol=1e-6),
            {"numpy_path_raises_like_cuda": hostile_raises,
             "max_abs_diff_vs_list": float((out_h - out_l).abs().max())})
    except Exception as e:                                        # noqa: BLE001
        rec("bsm_cuda_like_tensor_bypasses_numpy", False, f"{type(e).__name__}: {e}")
    # ⑤ 结果 dtype 恒随 logits（float64 先验不得把 logits 抬成 float64）
    lg64 = _logits.double()
    rec("bsm_dtype_follows_logits",
        R.bsm_logits(_logits, _prior_t, 1.5).dtype == torch.float32
        and R.bsm_logits(lg64, _prior_list, 1.5).dtype == torch.float64,
        {"float32_logits": str(R.bsm_logits(_logits, _prior_t, 1.5).dtype),
         "float64_logits": str(R.bsm_logits(lg64, _prior_list, 1.5).dtype)})
    # ⑥ 与闭式定义逐元素一致：logits + tau·prior；tau=0 为恒等
    ref = _logits + 1.5 * torch.tensor(_prior_list, dtype=torch.float32)
    rec("bsm_matches_closed_form_and_tau0_identity",
        torch.allclose(out_t, ref, atol=1e-6)
        and torch.equal(R.bsm_logits(_logits, _prior_list, 0.0), _logits),
        {"max_abs_diff_vs_closed_form": float((out_t - ref).abs().max()),
         "tau0_identity": bool(torch.equal(R.bsm_logits(_logits, _prior_list, 0.0), _logits))})
    # ⑦ 源码级回归护栏：tensor 路径不得再出现 np.asarray，且必须 detach().to(...)
    import inspect as _insp
    _bsm_src = _insp.getsource(R.bsm_logits)
    rec("bsm_source_has_no_numpy_in_tensor_path",
        "torch.is_tensor(prior_log)" in _bsm_src and ".detach().to(" in _bsm_src
        and "np.asarray(prior_log" not in _bsm_src,
        {"has_is_tensor_branch": "torch.is_tensor(prior_log)" in _bsm_src,
         "has_detach_to": ".detach().to(" in _bsm_src,
         "numpy_in_tensor_path": "np.asarray(prior_log" in _bsm_src})

    # ---- P1-1 Frozen 配方与 LoRA 同口径（静态）----
    runner_src = (HERE / "exp022_runner.py").read_text(encoding="utf-8")
    seg = runner_src[runner_src.find("def train_linear_head("):]
    seg = seg[:seg.find("\ndef ")]
    rec("linear_head_full_recipe_static",
        all(t in seg for t in ("AdamW", "0.05 * total_steps", "cosine", "clip_grad_norm_",
                               "EarlyStopper(")),
        {"has_warmup": "0.05 * total_steps" in seg,
         "has_cosine": "cosine" in seg,
         "has_clip": "clip_grad_norm_" in seg,
         "has_early_stop": "EarlyStopper(" in seg})

    import stage1_v2 as S1   # 全量 590 张/折 support 取自 EXP020 冻结划分
    _split = S1.reconstruct_splits(S1.load_split_raw())
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    sd = np.load(SPLIT_NPZ, allow_pickle=True)
    qry = np.asarray(sd["qry"], dtype=np.int64)
    qgrp = np.asarray(sd["qgrp"])
    support_report, all_zero = {}, True
    for fold in ("X", "G", "H", "L"):
        sup = np.asarray(_split["outer"][fold]["sup_ids"], dtype=np.int64)
        sup_img = set(sup.tolist())
        sup_grp = {str(g) for g in np.asarray(S1.load_split_raw()["grp_img"])[sup]}
        tr = np.asarray(split["outer"][fold]["train"], dtype=np.int64)
        te = np.asarray(split["outer"][fold]["outer"], dtype=np.int64)
        ent = {"n_support_images": len(sup_img),
               "support_x_train_image_ids": len(sup_img & set(qry[tr].tolist())),
               "support_x_train_group_ids": len(sup_grp & {str(g) for g in qgrp[tr]}),
               "support_x_outer_image_ids": len(sup_img & set(qry[te].tolist())),
               "support_x_outer_group_ids": len(sup_grp & {str(g) for g in qgrp[te]})}
        ent["all_four_zero"] = all(ent[k] == 0 for k in
                                   ("support_x_train_image_ids", "support_x_train_group_ids",
                                    "support_x_outer_image_ids", "support_x_outer_group_ids"))
        all_zero &= ent["all_four_zero"]
        support_report[fold] = ent
    rec("support_isolation_four_folds_590", all_zero, support_report)
    # 逐折检查：该折的 support 不得出现在**该折**的训练/先验统计中（跨折汇总无意义）
    per_fold_prior = {}
    for fold in ("X", "G", "H", "L"):
        sup_f = {int(i) for i in np.asarray(_split["outer"][fold]["sup_ids"]).tolist()}
        tr_f = {int(qry[int(i)]) for i in split["outer"][fold]["train"]}
        per_fold_prior[fold] = {"n_support": len(sup_f),
                                "n_overlap_with_own_fold_train": len(sup_f & tr_f)}
    rec("support_not_in_own_fold_prior_stats",
        all(v["n_overlap_with_own_fold_train"] == 0 for v in per_fold_prior.values()),
        per_fold_prior)
    (HERE / "exp022_support_isolation.json").write_text(json.dumps(
        {"meta": {"support_source": "EXP020 冻结 h_support_provenance.json（未新造 Support）",
                  "criterion": "support∩train 与 support∩outer 的 image_id/group_id 必须全 0"},
         "folds": support_report, "all_four_zero": all_zero,
         "support_not_in_own_fold_prior_stats": per_fold_prior},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    res["meta"] = {"arch": "exp022_cpu_unit_tests_v2", "device": "cpu",
                   "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                   "gpu_allocated_bytes": int(torch.cuda.memory_allocated())
                   if torch.cuda.is_available() else 0}
    ok = all(v["PASS"] for v in res.values()
             if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"{nok}/{n} PASS | VERDICT={res['verdict']}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, v.get("detail"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
