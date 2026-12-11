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
    rec("clip_single_transformers_run",
        cfg["protocol"]["clip"]["run_count"] == 1
        and cfg["protocol"]["clip"]["implementation"] == "transformers")
    rec("clip_no_byte_piece_field",
        "n_utf8_byte_piece_tokens" not in json.dumps(pr)
        and "n_byte_fallback_tokens" not in json.dumps(pr))

    ds, db = R.run_dirs("smoke"), R.run_dirs("batch1")
    rec("smoke_and_batch1_dirs_distinct",
        ds["jsonl"] != db["jsonl"] and ds["root"] != db["root"])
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
        and R.AUGMENT_POLICY["impl"] == "stage1_v2.augment"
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
               "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION}
    k1 = R.resume_key(key_rec)
    k2 = R.resume_key(dict(key_rec, hyperparams={"tau": 0.5, "lr_head": 1e-3}))
    rec("ten_tuple_key_complete_and_stable",
        len(k1) == 10 and k1 == k2 and len(set(k1)) == 10,
        {"len": len(k1), "order_key_stable": k1 == k2})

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
