"""EXP022 Option B 生产级 **纯合成 CPU** 单测（12 类中的 11 类；第 8 类 CLI E2E 见 exp022_optionb_e2e_cpu.py）。

红线：`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=4`、`cuda_available == False`；
**全程零真实图像读取**（硬断言 `PA.load_real_u8` 调用计数 == 0），全部使用内存合成 u8 图像与内存标签/字符串 group。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import torch.nn.functional as F                                   # noqa: E402

import exp022_runner as R                                         # noqa: E402
import exp022_pixel_augment as PA                                 # noqa: E402
import exp022_optionb_runner as OB                                # noqa: E402

OUT = HERE / "exp022_optionb_cpu_unit_tests.json"
res = {"meta": {"arch": "exp022_optionb_cpu_unit_tests_v2",
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                "cuda_available": None, "gpu_bytes": None, "real_image_reads": 0}}


PROD_SHA = OB.EXP001C_SHA


def _ck_payload(rec_dict, *, state=None, best_epoch=None):
    """构造**完整内嵌身份**的 ckpt 载荷（W5.1-7：缺任一字段即 FAIL）。"""
    return {"state": state if state is not None else {"lora": {}, "heads": {}},
            "config": {k: rec_dict.get(k) for k in OB.CKPT_IDENTITY_FIELDS},
            "lora_r": 8, "heads_metric": True,
            "best_epoch": int(rec_dict.get("best_epoch") if best_epoch is None else best_epoch),
            "split_version": str(rec_dict.get("split_version") or R.SPLIT_VERSION),
            "run_identity": OB.canonical_run_identity(rec_dict),
            "augment": True}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok), **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> {json.dumps(detail, ensure_ascii=False)[:240]}", flush=True)


def _sd(n=192, seed=0):
    return OB.load_dataset("synthetic", n, seed=seed)


def _tiny(n=192, seed=0):
    sd = _sd(n, seed)
    g = OB.group_codes(sd)
    return sd, g, list(sd["labels"])


# 1) 数学等价 -----------------------------------------------------------------
def t_math():
    torch.manual_seed(0)
    logits, y = torch.randn(6, 5), torch.tensor([0, 1, 2, 3, 4, 0])
    prior = torch.log(torch.arange(1.0, 6.0))
    l0, ce = OB.l_bs_ob(logits, y, prior, 0.0), F.cross_entropy(logits, y)
    l1 = OB.l_bs_ob(logits, y, prior, 1.0)
    lg = logits.clone().requires_grad_(True)
    OB.l_bs_ob(lg, y, prior, 1.0).backward()
    rec("math_bs_forward_grad", torch.equal(l0, ce) and float(l1) != float(ce)
        and bool(torch.isfinite(lg.grad).all()) and float(lg.grad.abs().sum()) > 0,
        {"tau0_bitwise_ce": bool(torch.equal(l0, ce)), "tau1": round(float(l1), 6),
         "grad_finite": bool(torch.isfinite(lg.grad).all())})

    z = F.normalize(torch.randn(4, 8), dim=-1).requires_grad_(True)
    yy, gg = torch.tensor([0, 0, 1, 1]), torch.tensor([10, 20, 10, 20])
    loss, d = OB.l_supcon(z, yy, gg, 0.07)
    loss.backward()
    sim = (z.detach() @ z.detach().t()) / 0.07
    same_y, same_g = yy[:, None] == yy[None, :], gg[:, None] == gg[None, :]
    eye = torch.eye(4, dtype=torch.bool)
    pos = same_y & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    lp = F.log_softmax(sim.masked_fill(~(pos | neg), -1e4), dim=-1)
    npos = pos.sum(1)
    ref = -((lp * pos).sum(1) / npos.clamp_min(1))[npos > 0].mean()
    z2 = F.normalize(torch.randn(5, 8), dim=-1).requires_grad_(True)
    l_np, d_np = OB.l_supcon(z2, torch.arange(5), torch.arange(5) + 100, 0.07)
    l_np.backward()
    rec("math_supcon_closed_form_and_no_pos",
        abs(float(loss) - float(ref)) < 1e-6 and int(d["n_pos_pairs"]) == 4
        and float(l_np) == 0.0 and d_np["no_pos_batch"] == 1.0
        and bool(torch.isfinite(z2.grad).all()),
        {"loss": round(float(loss), 8), "ref": round(float(ref), 8),
         "no_pos_loss": float(l_np), "no_pos_grad_finite": bool(torch.isfinite(z2.grad).all())})

    # e3_nocontrast：Stream B 走 CE
    sd, g, labels = _tiny()
    m = OB.build_model_ob("exp_001c", "cpu", backbone_kind="tiny", seed=7)[2]
    rec("math_nocontrast_aux_is_ce", OB.ARM_AUX["e3_nocontrast"] == "ce"
        and OB.ARM_AUX["e3_supcon"] == "supcon", {"arm_aux": OB.ARM_AUX, "mount": m["mount"]})


# 2) 双流匹配 ----------------------------------------------------------------
def t_dual_match():
    sd, g, labels = _tiny()
    ent = OB.build_entries_ob(sd, "X", 0, fixture="synthetic")["inner"]
    a = OB.build_schedule(ent["train_ids"], sd["qy"], sd["qsrc"], 42, 2)
    b = OB.build_schedule(ent["train_ids"], sd["qy"], sd["qsrc"], 42, 2)
    c = OB.build_schedule(ent["train_ids"], sd["qy"], sd["qsrc"], 43, 2)
    rec("dual_arm_schedule_bitwise_shared",
        a["schedule_hash"] == b["schedule_hash"] and a["schedule_hash"] != c["schedule_hash"]
        and [e["batch_id_hash"] for e in a["epochs"]] == [e["batch_id_hash"] for e in b["epochs"]]
        and [e["n_batches"] for e in a["epochs"]] == [e["n_batches"] for e in b["epochs"]],
        {"hash": a["schedule_hash"][:16], "n_batches": [e["n_batches"] for e in a["epochs"]],
         "same_seed_equal": a["schedule_hash"] == b["schedule_hash"],
         "diff_seed_differs": a["schedule_hash"] != c["schedule_hash"]})


# 3) group 编码 ---------------------------------------------------------------
def t_group():
    sd = _sd()
    gc = OB.group_codes(sd)
    same = [int(sd["qy"][i]) for i in range(len(sd["qy"]))]
    rec("group_string_encoding_deterministic",
        gc.dtype == np.int64 and int(gc.min()) >= 0 and len(set(gc.tolist())) > 1
        and all(isinstance(str(v), str) for v in sd["qgrp"].tolist()[:3])
        and any(not str(v).isdigit() for v in sd["qgrp"].tolist()),
        {"n_unique": len(set(gc.tolist())), "sample_groups": sd["qgrp"].tolist()[:3],
         "codes": gc.tolist()[:3]})
    bad = dict(sd)
    bad.pop("qgrp")
    ok = False
    try:
        OB.group_codes(bad)
    except OB.OptionBError:
        ok = True
    rec("group_missing_fail_closed", ok, {"raised": ok})


# 4) 真实生产接口（real _build 解包 + dual_view concat 单次前向） ---------------
def t_build_interface():
    sd, g, labels = _tiny(n=192)
    bb, heads, meta = OB.build_model_ob("exp_001c", "cpu", backbone_kind="tiny", seed=42)
    prov = OB.make_provider("synthetic", sd, seed=42)
    fa, fb = OB.dual_view_features(bb, prov, np.arange(4), np.arange(4, 8), "cpu",
                                   R.make_generator(1, "cpu"), R.make_generator(2, "cpu"))
    lg, z = heads(fa)
    rec("build_unpacks_tuple_and_concat_single_forward",
        isinstance(meta, dict) and meta["init"] == "exp_001c" and fa.shape == (4, 768)
        and fb.shape == (4, 768) and lg.shape == (4, 118) and z.shape == (4, 128)
        and abs(float(z.norm(dim=-1).mean()) - 1.0) < 1e-5,
        {"fa": list(fa.shape), "logits": list(lg.shape), "metric": list(z.shape),
         "l2_normalized": round(float(z.norm(dim=-1).mean()), 6),
         "mount": meta["mount"]})


# 5) 内层验证：早停回滚 + 24 条矩阵 ------------------------------------------
def t_inner_and_matrix():
    sd, g, labels = _tiny()
    ent = OB.build_entries_ob(sd, "X", 0, fixture="synthetic")["inner"]
    sch = OB.build_schedule(ent["train_ids"], sd["qy"], sd["qsrc"], 42, 8)
    bb, heads, _ = OB.build_model_ob("exp_001c", "cpu", backbone_kind="tiny", seed=42, n_cls=len(labels))
    cfg = {"arm": "e3_supcon", "init": "exp_001c", "seed": 42, "device": "cpu",
           "hyperparams": {"lr_head": 1e-3, "tau": 1.0}, "max_epochs": 3, "patience": 1,
           "min_delta": 5.0, "augment": True}
    out = OB.train_arm(cfg, bb, heads, sch, OB.make_provider("synthetic", sd, 0), sd, g, labels,
                       guard=None, va_pos=ent["val_ids"], buckets={}, c_eval=(list(ent["C_eval"]) or None))
    rec("inner_early_stop_and_rollback",
        out["epochs_run"] <= 3 and out["restored_best"] is True
        and out["lora_diag"]["n_lora_tensors"] == 4 and out["lora_diag"]["frozen_with_grad"] == 0,
        {"epochs_run": out["epochs_run"], "restored_best": out["restored_best"],
         "best_epoch": out["best_epoch"], "n_lora": out["lora_diag"]["n_lora_tensors"],
         "aux": out["aux_diag"]})

    cfg8 = dict(cfg)
    recs, n = [], 0
    for lr in (5e-4, 1e-3):
        for tau in (0.0, 0.5, 1.0, 1.5):
            for rnd in range(3):
                n += 1
                recs.append({"status": "ok", "stage": "inner", "arch": OB.ARCH_TAG_OB,
                             "arm": "e3_supcon", "init": "exp_001c", "seed": 42,
                             "outer_fold": "X", "inner_round": rnd,
                             "hyperparams": {"lr_head": lr, "tau": tau},
                             "inner_val": ["G", "H", "L"][rnd], "score": 0.5 + 0.01 * n,
                             "best_epoch": 3, "device": "cpu", "is_cpu_ci_micro": False,
                             "protocol_hash": OB.protocol_hash(),
                             "curve": [{"epoch": 1, "score": 0.4}, {"epoch": 2, "score": 0.5}],
                             "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION,
                             "max_epochs": 8, "fixture": "synthetic", "backbone": "tiny"})
    sel = OB.select_inner_params_ob(recs, "e3_supcon", 42, "exp_001c", "X", mode="cpu_ci")
    bad = [r for r in recs if r["inner_round"] != 2]
    ok_fail = False
    try:
        OB.select_inner_params_ob(bad, "e3_supcon", 42, "exp_001c", "X", mode="cpu_ci")
    except R.InnerSelectionError:
        ok_fail = True
    rec("selection_matrix_24_records_fail_closed",
        sel["n_records"] == 24 and sel["n_combos_required"] == 8 and ok_fail
        and sel["hyperparams"]["tau"] in (0.0, 0.5, 1.0, 1.5),
        {"n_records": sel["n_records"], "tau*": sel["hyperparams"]["tau"],
         "lr*": sel["lr_head"], "best_epoch": sel["best_epoch"],
         "incomplete_matrix_rejected": ok_fail})


# 6) 外层：零验证 + 固定轮数 + ckpt 重载推理 ---------------------------------
def t_outer(tmp):
    sd, g, labels = _tiny(n=192)
    dirs = OB.ensure_dirs(OB.ob_dirs(tmp / "runs_optionb"))
    mode = {"device": "cpu", "fixture": "synthetic", "backbone": "tiny", "max_epochs": 2,
            "patience": 3, "is_cpu_ci_micro": False, "weight_sha256": "a" * 64,
            "weight_name": "synthetic"}
    base = OB.record_base({"init": "exp_001c"}, stage="outer", arm="e3_supcon", seed=42,
                          fold="X", rnd=-1, hyper={"lr_head": 1e-3, "tau": 1.0,
                                                   "from_inner_selection": True},
                          mode=mode, device="cpu")
    recx = OB.run_one(base, keys={}, dirs=dirs, mode_cfg=mode, fixture="synthetic",
                      backbone_kind="tiny", provider=OB.make_provider("synthetic", sd, 0),
                      sd=sd, gcodes=g, labels=labels, save_ckpt=True)
    ck = R.load_ckpt(Path(recx["ckpt"]["path"]))
    _, _, _ = ck, recx["ckpt"]["sha256"], recx["ckpt"]["bytes"]
    rec("outer_zero_val_ckpt_reload",
        recx["n_val"] == 0 and recx["epochs_run"] == 2
        and R.sha256_file(Path(recx["ckpt"]["path"])) == recx["ckpt"]["sha256"]
        and ck["lora_r"] == 8 and ck["config"]["arm"] == "e3_supcon",
        {"n_val": recx["n_val"], "epochs_run": recx["epochs_run"],
         "ckpt_sha": recx["ckpt"]["sha256"][:16], "ckpt_bytes": recx["ckpt"]["bytes"]})


# 7) 断点恢复 / 指纹 ---------------------------------------------------------
def t_resume(tmp):
    dirs = OB.ensure_dirs(OB.ob_dirs(tmp / "runs_optionb"))
    base = {"arch": OB.ARCH_TAG_OB, "status": "ok", "stage": "inner", "arm": "e3_supcon",
            "init": "exp_001c", "seed": 42, "outer_fold": "X", "inner_round": 0,
            "hyperparams": {"lr_head": 1e-3, "tau": 1.0}, "max_epochs": 8,
            "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION, "score": 0.5,
            "protocol_hash": OB.protocol_hash()}
    R.append_jsonl(dirs["jsonl"], dict(base, device="cpu", is_cpu_ci_micro=False))
    R.append_jsonl(dirs["jsonl"], dict(base, device="cuda:0", is_cpu_ci_micro=False))
    R.append_jsonl(dirs["jsonl"], dict(base, device="cpu", is_cpu_ci_micro=False,
                                       protocol_hash="deadbeef"))
    # W5.2-7.2：旧协议记录**不再静默跳过** ⇒ 直接 Fail-Closed
    proto_raise = False
    try:
        OB.load_done_ob(dirs["jsonl"])
    except OB.OptionBError as e:
        proto_raise = "protocol_hash" in str(e)
    dirs2 = OB.ensure_dirs(OB.ob_dirs(tmp / "runs_optionb_clean"))
    R.append_jsonl(dirs2["jsonl"], dict(base, device="cpu", is_cpu_ci_micro=False))
    R.append_jsonl(dirs2["jsonl"], dict(base, device="cuda:0", is_cpu_ci_micro=False))
    done = OB.load_done_ob(dirs2["jsonl"])
    k_cpu = OB.resume_key_ob(dict(base, device="cpu", is_cpu_ci_micro=False))
    k_cuda = OB.resume_key_ob(dict(base, device="cuda:0", is_cpu_ci_micro=False))
    k_bad = OB.resume_key_ob(dict(base, device="cpu", protocol_hash="deadbeef"))
    rec("resume_key_device_and_fingerprint_isolation",
        len(done) == 2 and k_cpu in done and k_cuda in done and k_bad not in done
        and len(k_cpu) == 13 and proto_raise,
        {"n_done": len(done), "key_len": len(k_cpu), "cpu_hit": k_cpu in done,
         "cuda_miss": k_cuda not in done, "stale_protocol_fail_closed": proto_raise})


# 9) Smoke 硬锁负向矩阵 ------------------------------------------------------
def t_smoke_lock():
    cfg = OB.load_config()
    base = {"device": "cuda:0", "n_train": 0, "n_val": 0, "bs": 32, "patience": 3,
            "max_epochs": 0, "seed": 42, "outer_fold": "X", "inner_val": "G",
            "smoke_tau": 1.0}
    ok_lock = OB.assert_smoke_lock_ob(dict(base), cfg)
    cases = {"bs_override": {"bs": 2}, "patience_zero": {"patience": 0},
             "max_epochs_3": {"max_epochs": 3}, "n_train": {"n_train": 8},
             "n_val": {"n_val": 4}, "seed_43": {"seed": 43}, "fold_G": {"outer_fold": "G"},
             "tau_0": {"smoke_tau": 0.0}, "limit": {"limit": 3},
             "micro_on_cuda": {"cpu_ci_micro_slice": True, "sandbox_root": str(HERE / "_x"),
                               "n_train": 8, "n_val": 4},
             "micro_prod": {"cpu_ci_micro_slice": True, "device": "cpu",
                            "sandbox_root": str(HERE / "runs_optionb"), "n_train": 8, "n_val": 4},
             "micro_no_root": {"cpu_ci_micro_slice": True, "device": "cpu",
                               "n_train": 8, "n_val": 4},
             "prod_with_root": {"sandbox_root": str(HERE / "_x")}}
    got = {}
    for k, ov in cases.items():
        try:
            OB.assert_smoke_lock_ob(dict(base, **ov), cfg)
            got[k] = False
        except OB.SmokeLockErrorOB:
            got[k] = True
    rec("smoke_lock_rejects_all_overrides",
        ok_lock["locked"] and ok_lock["n_runs"] == 2 and all(got.values()), got)


# 10) 输出安全 ---------------------------------------------------------------
def t_paths():
    oks = []
    for bad in (HERE / "runs_optionb_evil", HERE / "runs_batch1" / "x",
                HERE / "runs_smoke" / "x", HERE.parent / "exp_020_cross_carrier_repr" / "x"):
        try:
            OB.ob_dirs(bad)
            oks.append(False)
        except OB.OptionBError:
            oks.append(True)
    try:
        OB.guard_ob(HERE / "runs_optionb" / ".." / "runs_batch1" / "x", HERE / "runs_optionb")
        oks.append(False)
    except OB.OptionBError:
        oks.append(True)
    try:
        OB.guard_ob(HERE / "runs_smoke" / "x", HERE / "runs_optionb")
        oks.append(False)
    except OB.OptionBError:
        oks.append(True)
    good = OB.ob_dirs(HERE / "runs_optionb")
    rec("output_path_escape_rejected",
        all(oks) and good["root"].name == "runs_optionb",
        {"n_cases": len(oks), "all_rejected": all(oks), "good_root": str(good["root"])})


# 11) 双流数据隔离 -----------------------------------------------------------
def t_stream_isolation():
    sd, g, labels = _tiny()
    ent = OB.build_entries_ob(sd, "X", 0, fixture="synthetic")["inner"]
    _out = OB.build_entries_ob(sd, "X", -1, fixture="synthetic")["outer"]
    guard = OB.OuterGuardOB(forbidden=_out["outer_ids"].tolist())
    guard.check("A", ent["train_ids"][:4].tolist())
    guard.check("B", ent["train_ids"][:4].tolist())
    rep = guard.report()
    hit_a = hit_b = False
    for stream in ("A", "B"):
        try:
            guard.check(stream, [int(_out["outer_ids"][0])])
        except OB.OptionBError:
            if stream == "A":
                hit_a = True
            else:
                hit_b = True
    rec("both_streams_forbidden_positions_blocked",
        hit_a and hit_b and rep["violations"] == 0 and rep["checked_batches"] == 2
        and rep["forbidden_streams"] == ["A", "B"],
        {"stream_a_blocked": hit_a, "stream_b_blocked": hit_b,
         "report": rep})


# 12) 合成 provider 与零真实读取 ---------------------------------------------
def t_provider():
    sd = _sd(n=24)
    prov = OB.make_provider("synthetic", sd, seed=0)
    a, b = prov([0, 1]), prov([0, 1])
    rec("synthetic_provider_deterministic_zero_real_reads",
        bool(torch.equal(a, b)) and a.dtype == torch.uint8 and tuple(a.shape) == (2, 224, 224)
        and OB.REAL_READ_COUNTER["calls"] == 0,
        {"shape": list(a.shape), "dtype": str(a.dtype), "real_reads": OB.REAL_READ_COUNTER["calls"]})



# Wave 1 定向正/负测（P0-1 划分 + P0-4.1 权重身份） ---------------------------------
def t_wave1():
    from types import SimpleNamespace
    sd = _sd(n=48)
    pack = OB.build_entries_ob(sd, "X", -1, fixture="synthetic")
    ok_out = pack["meta"]
    neg_missing = False
    try:
        bad = dict(pack["outer"])
        fo = np.asarray(sd["fo"])
        keep = [i for i in bad["train_ids"].tolist() if str(fo[i]) != "G"]
        bad["train_ids"] = np.asarray(keep, dtype=np.int64)
        OB.validate_entry_ob(bad, "X", sd, kind="outer", fixture="synthetic")
    except OB.OptionBError:
        neg_missing = True
    neg_anchor = False
    try:
        OB.validate_entry_ob(dict(pack["outer"]), "X", sd, kind="outer", fixture="real")
    except OB.OptionBError:
        neg_anchor = True
    rec("wave1_outer_3_sources_and_fail_closed",
        ok_out["n_train"] > 0 and len(ok_out["train_sources"]) == 3 and ok_out["n_val"] == 0
        and neg_missing and neg_anchor,
        {"train_sources": ok_out["train_sources"], "n_val": ok_out["n_val"],
         "missing_source_rejected": neg_missing, "wrong_anchor_rejected": neg_anchor})

    inner = OB.build_entries_ob(sd, "X", 0, fixture="synthetic")
    rec("wave1_inner_sources_2_and_disjoint",
        len(inner["meta"]["train_sources"]) == 2
        and inner["inner"]["inner_val"] not in inner["meta"]["train_sources"]
        and inner["inner"]["C_eval"],
        {"inner_val": inner["inner"]["inner_val"], "train_sources": inner["meta"]["train_sources"],
         "n_val": inner["meta"]["n_val"]})

    orig_wb = R.weight_binding
    called = {"n": 0}
    def _boom(*a, **k):
        called["n"] += 1
        raise AssertionError("合成模式严禁调用 R.weight_binding")
    R.weight_binding = _boom
    try:
        a = SimpleNamespace(device="cpu", max_epochs=0, patience=3)
        m_syn = OB._mode_cfg(a, stage="smoke", fixture="synthetic", backbone="tiny", is_micro=True)
    finally:
        R.weight_binding = orig_wb
    rec("wave1_synthetic_weight_identity_isolated",
        called["n"] == 0 and m_syn["weight_name"] == "synthetic_tiny_backbone"
        and len(m_syn["weight_sha256"]) == 64 and m_syn["synthetic_weight_identity"] is True,
        {"weight_binding_calls": called["n"], "weight_name": m_syn["weight_name"],
         "sha_len": len(m_syn["weight_sha256"])})

    orig_wb2 = R.weight_binding
    R.weight_binding = lambda man, init: {"weight_name": "exp_001c", "weight_sha256": "b" * 64,
                                          "weight_path": "x"}
    try:
        a = SimpleNamespace(device="cpu", max_epochs=0, patience=3)
        m_real = OB._mode_cfg(a, stage="inner", fixture="real", backbone="real", is_micro=False)
    finally:
        R.weight_binding = orig_wb2
    rec("wave1_real_weight_binding_keys",
        m_real["weight_name"] == "exp_001c" and m_real["weight_sha256"] == "b" * 64
        and m_real["synthetic_weight_identity"] is False,
        {"weight_name": m_real["weight_name"], "sha_prefix": m_real["weight_sha256"][:8],
         "synthetic_flag": m_real["synthetic_weight_identity"]})


# Wave 2 定向正/负测（P0-2 provider-aware + P0-3 递归比较） ---------------------------
def t_wave2(tmp):
    sd, g, labels = _tiny(n=192)
    bb, heads, _ = OB.build_model_ob("exp_001c", "cpu", backbone_kind="tiny", seed=42,
                                     n_cls=len(labels))
    prov = OB.make_provider("synthetic", sd, 0)
    out = OB.predict_positions_ob(bb, heads, prov, np.arange(8), labels, "cpu")
    rec("wave2_provider_aware_predict",
        out["n"] == 8 and out["provider_aware"] is True and out["augment"] is False
        and set(int(v) for v in out["pred_real_ids"]) <= set(labels),
        {"n": out["n"], "pred_head": out["pred_real_ids"][:4]})

    OB.install_real_read_guard()
    neg = {}
    import stage1_v2 as _S1
    for tag, fn in (("R.predict_positions", lambda: R.predict_positions(bb, heads, np.arange(4), labels, "cpu")),
                    ("PA.load_real_u8", lambda: PA.load_real_u8(np.arange(4))),
                    ("np.load(IMG_CACHE)", lambda: np.load(str(_S1.IMG_CACHE), mmap_mode="r"))):
        try:
            fn(); neg[tag] = False
        except Exception:
            neg[tag] = True
    rr = OB.reads_report()
    rec("wave2_negative_2_real_read_blocked",
        all(neg.values()) and rr["blocked_real_read_attempts"] >= 3
        and rr["real_image_reads"] >= 2 and rr["real_split_reads"] >= 1,
        {"blocked": neg, "reads": rr})

    sub = tmp / "ck"
    for d in ("a", "b", "c", "empty"):
        (sub / d).mkdir(parents=True, exist_ok=True)

    def _save(d, scale, arms=OB.ARMS):
        torch.manual_seed(1000)
        for arm in arms:
            payload = {"state": {"lora": {t_: (torch.randn(4, 4) * scale) for t_ in OB.LORA_TENSORS},
                                 "heads": {"cls.weight": torch.randn(6, 8) * scale,
                                           "metric.weight": torch.randn(128, 8) * scale}},
                       "config": {"arm": arm, "seed": 42}, "lora_r": 8,
                       "heads_metric": True, "best_epoch": 1}
            R.save_ckpt(OB.guard_ob(d / f"{arm}.pt", tmp), payload)
    _save(sub / "a", 1.0); _save(sub / "b", 1.0); _save(sub / "c", 2.0)
    same = OB.compare_checkpoints_ob(sub / "a", sub / "b", expect_same=True)
    diff = OB.compare_checkpoints_ob(sub / "a", sub / "c", expect_same=False)
    rec("wave2_recursive_compare_same_and_diff",
        same["n_tensors_compared"] >= 12 and same["max_abs_diff"] == 0.0
        and diff["max_abs_diff"] > 0.0
        and any("qkv.lora_A" in n for n in same["compared_tensor_names"])
        and any("heads.metric.weight" in n for n in same["compared_tensor_names"]),
        {"n_tensors": same["n_tensors_compared"], "max_same": same["max_abs_diff"],
         "max_diff": round(diff["max_abs_diff"], 4),
         "names_head": same["compared_tensor_names"][:3]})

    for arm in OB.ARMS:
        R.save_ckpt(OB.guard_ob(sub / "empty" / f"{arm}.pt", tmp),
                    {"state": {"lora": {}, "heads": {}}, "config": {"arm": arm}, "lora_r": 8})
    ok_neg = False
    try:
        OB.compare_checkpoints_ob(sub / "empty", sub / "empty", expect_same=True)
    except OB.OptionBError:
        ok_neg = True
    rec("wave2_negative_3_zero_tensor_rejected", ok_neg, {"raised": ok_neg})


# Wave 3 定向正/负测（P0-4.2/4.3/4.4） -----------------------------------------------
def _mk_inner(arm="e3_supcon", seed=42, fold="X", device="cpu", fixture="synthetic",
              backbone="tiny", lrs=(5e-4, 1e-3), taus=(0.0, 0.5, 1.0, 1.5), rounds=3,
              ph=None, me=8, sha=None):
    dev = [s for s in R.SOURCES if s != fold]
    out, n = [], 0
    for lr in lrs:
        for ta in taus:
            for rnd in range(rounds):
                n += 1
                out.append({"status": "ok", "stage": "inner", "arch": OB.ARCH_TAG_OB,
                            "arm": arm, "init": "exp_001c", "seed": seed, "outer_fold": fold,
                            "inner_round": rnd, "hyperparams": {"lr_head": float(lr), "tau": float(ta)},
                            "inner_val": dev[rnd % len(dev)], "score": 0.5 + 0.001 * n,
                            "best_epoch": 3, "device": device, "is_cpu_ci_micro": False,
                            "protocol_hash": ph if ph is not None else OB.protocol_hash(),
                            "curve": [{"epoch": 1, "score": 0.4}, {"epoch": 2, "score": 0.5}],
                            "weight_sha256": sha or PROD_SHA,
                            "split_version": R.SPLIT_VERSION, "precision": "fp32",
                            "max_epochs": me, "fixture": fixture, "backbone": backbone})
    return out


def t_wave3(tmp):
    recs = _mk_inner()
    sel = OB.select_inner_params_ob(recs, "e3_supcon", 42, "exp_001c", "X", mode="cpu_ci")
    rec("wave3_exact_24_matrix_ok",
        sel["n_records"] == 24 and sel["mode"] == "cpu_ci"
        and sel["global_consistency"]["n_global_checked"] == 24
        and sel["n_combos_required"] == 8,
        {"n": sel["n_records"], "combos": sel["n_combos_required"], "lr*": sel["lr_head"],
         "tau*": sel["tau"], "best_epoch": sel["best_epoch"]})

    bad_grid = _mk_inner(taus=(0.1, 0.2, 0.3, 0.4))          # 负测 #4：错误候选集
    n4 = False
    try:
        OB.select_inner_params_ob(bad_grid, "e3_supcon", 42, "exp_001c", "X", mode="cpu_ci")
    except R.InnerSelectionError:
        n4 = True
    rec("wave3_negative_4_wrong_grid_rejected", n4, {"raised": n4})

    mixed = _mk_inner(device="cuda:0", fixture="real", backbone="real")
    for r in mixed[:3]:
        r["device"] = "cpu"                                   # 组内一致但全局混设备
    n5 = False
    try:
        OB.select_inner_params_ob(mixed, "e3_supcon", 42, "exp_001c", "X", mode="production")
    except R.InnerSelectionError:
        n5 = True
    ok_prod = OB.select_inner_params_ob(mixed[3:], "e3_supcon", 42, "exp_001c", "X",
                                        mode="production") if False else None
    prod = _mk_inner(device="cuda:0", fixture="real", backbone="real")
    ok_prod = OB.select_inner_params_ob(prod, "e3_supcon", 42, "exp_001c", "X", mode="production")
    rec("wave3_negative_5_mixed_device_rejected",
        n5 and ok_prod["mode"] == "production"
        and ok_prod["global_consistency"]["devices"] == ["cuda:0"],
        {"mixed_rejected": n5, "prod_mode_devices": ok_prod["global_consistency"]["devices"]})

    dirs = OB.ensure_dirs(OB.ob_dirs(tmp / "w3" / "runs_optionb"))
    for r in recs:
        R.append_jsonl(dirs["jsonl"], r)
    cfg = OB.load_config()
    doc = OB.write_selection_ob(dirs, R.load_records(dirs["jsonl"]), cfg, mode="cpu_ci")
    first = OB.resolve_outer_selection_ob(dirs, "e3_supcon", 42, "X", mode="cpu_ci")
    with dirs["jsonl"].open("a", encoding="utf-8") as f:      # 负测 #6：JSONL 变更 ⇒ 哈希失配
        f.write(json.dumps(dict(recs[0], score=0.99)) + "\n")
    n6 = False
    try:
        OB.resolve_outer_selection_ob(dirs, "e3_supcon", 42, "X", mode="cpu_ci")
    except R.InnerSelectionError:
        n6 = True
    rec("wave3_negative_6_stale_selection_rejected",
        n6 and doc["meta"]["inner_jsonl_sha256"] and first["lr_head"] in (5e-4, 1e-3),
        {"stale_rejected": n6, "selection_sha": doc["meta"]["inner_jsonl_sha256"][:16],
         "reverified_lr": first["lr_head"], "reverified_tau": first["tau"]})


# Wave 3b 定向正/负测（P0-4.5 全产物恢复 + P0-5 三模式隔离） ---------------------------
def t_wave3b(tmp):
    d = tmp / "w3b" / "runs_optionb"
    dirs = OB.ensure_dirs(OB.ob_dirs(d))
    pred = dirs["preds"] / "o.tsv"
    pred.write_text("pos\tpred\n0\t1\n", encoding="utf-8")
    base = {"arch": OB.ARCH_TAG_OB, "status": "ok", "stage": "smoke", "arm": "e3_supcon",
            "init": "exp_001c", "seed": 42, "outer_fold": "X", "inner_round": 0,
            "hyperparams": {"lr_head": 1e-3, "tau": 1.0}, "max_epochs": 1,
            "weight_sha256": PROD_SHA, "split_version": R.SPLIT_VERSION, "device": "cpu",
            "is_cpu_ci_micro": True, "protocol_hash": OB.protocol_hash(),
            "precision": "fp32", "best_epoch": 1}
    pk = dirs["ckpt"] / "smoke_x.pt"
    R.save_ckpt(OB.guard_ob(pk, dirs["root"]), _ck_payload(base))
    base["ckpt"] = {"path": str(pk), "sha256": R.sha256_file(pk)}
    R.append_jsonl(dirs["jsonl"], base)
    k_ok = OB.resume_key_ob(base)
    done1 = OB.load_done_ob(dirs["jsonl"])
    pk.write_bytes(pk.read_bytes() + b"tamper")            # 负测 #7a：ckpt 被篡改
    done2 = OB.load_done_ob(dirs["jsonl"])
    rec("wave3b_negative_7a_ckpt_tamper_rejected",
        (k_ok in done1) and (k_ok not in done2),
        {"hit_before": k_ok in done1, "hit_after_tamper": k_ok in done2})

    d2 = tmp / "w3b2" / "runs_optionb"
    dirs2 = OB.ensure_dirs(OB.ob_dirs(d2))
    pred2 = dirs2["preds"] / "o.tsv"
    pred2.write_text("pos\tpred\n0\t1\n", encoding="utf-8")
    # Wave5a/F1：outer 记录必须同时具备有效 ckpt + preds
    ck2 = dirs2["ckpt"] / "o_outer.pt"
    orec = dict(base, stage="outer", inner_round=-1, max_epochs=8, best_epoch=1,
                pred_path=str(pred2), pred_sha256=R.sha256_file(pred2))
    R.save_ckpt(OB.guard_ob(ck2, dirs2["root"]), _ck_payload(orec))
    orec["ckpt"] = {"path": str(ck2), "bytes": ck2.stat().st_size,
                    "sha256": R.sha256_file(ck2)}
    R.append_jsonl(dirs2["jsonl"], orec)
    k_o = OB.resume_key_ob(orec)
    d_ok = OB.load_done_ob(dirs2["jsonl"])
    pred2.write_text("pos\tpred\n0\t2\n", encoding="utf-8")   # 负测 #7b：预测被篡改
    d_bad = OB.load_done_ob(dirs2["jsonl"])
    pred2.unlink()                                              # 负测 #7c：预测被删除
    d_missing = OB.load_done_ob(dirs2["jsonl"])
    rec("wave3b_negative_7b_preds_tamper_and_missing",
        (k_o in d_ok) and (k_o not in d_bad) and (k_o not in d_missing),
        {"ok": k_o in d_ok, "after_tamper": k_o in d_bad, "after_delete": k_o in d_missing})

    d3 = tmp / "w3b3" / "runs_optionb"
    dirs3 = OB.ensure_dirs(OB.ob_dirs(d3))
    R.append_jsonl(dirs3["jsonl"], dict(orec, pred_path=None, pred_sha256=None))
    R.append_jsonl(dirs3["jsonl"], dict(orec, pred_path=None, pred_sha256=None))
    dup = False
    try:
        OB.load_done_ob(dirs3["jsonl"])
    except OB.OptionBError:
        dup = True
    rec("wave3b_negative_7d_duplicate_ok_rejected", dup, {"raised": dup})

    cfg = OB.load_config()
    lock_base = {"device": "cuda:0", "bs": 32, "patience": 3, "seed": 42,
                 "outer_fold": "X", "inner_val": "G", "smoke_tau": 1.0}
    n_syn = n_tiny = False
    try:
        OB.assert_smoke_lock_ob(dict(lock_base, fixture="synthetic"), cfg)
    except OB.SmokeLockErrorOB:
        n_syn = True
    try:
        OB.assert_smoke_lock_ob(dict(lock_base, backbone="tiny"), cfg)
    except OB.SmokeLockErrorOB:
        n_tiny = True
    ok_real = OB.assert_smoke_lock_ob(dict(lock_base, fixture="real", backbone="real"), cfg)
    rec("wave3b_p05_1_smoke_rejects_synthetic_tiny",
        n_syn and n_tiny and ok_real["locked"] is True,
        {"synthetic_rejected": n_syn, "tiny_rejected": n_tiny})

    import os as _os
    old_env = _os.environ.get("EXP022_OB_CONFIG")
    _os.environ["EXP022_OB_CONFIG"] = str(tmp / "evil_cfg.json")
    n_env = False
    try:
        OB.guard_config_override(production=True)
    except OB.OptionBError:
        n_env = True
    OB.guard_config_override(production=False)
    if old_env is None:
        _os.environ.pop("EXP022_OB_CONFIG", None)
    else:
        _os.environ["EXP022_OB_CONFIG"] = old_env
    rec("wave3b_p05_2_env_override_rejected", n_env, {"rejected": n_env})

    rec("wave3b_p05_5_max_epochs_normalized",
        OB.norm_max_epochs(0) == 8 and OB.norm_max_epochs(0, smoke=True) == 1
        and OB.norm_max_epochs(5) == 5,
        {"production": OB.norm_max_epochs(0), "smoke": OB.norm_max_epochs(0, smoke=True)})


# Wave 3c 定向（P0-5 #3/#4/#6 + Smoke 防覆盖） ---------------------------------------
def t_wave3c(tmp):
    from types import SimpleNamespace
    import os as _os
    A = SimpleNamespace
    old = _os.environ.get("EXP022_OB_CONFIG")
    _os.environ["EXP022_OB_CONFIG"] = str(tmp / "evil.json")
    n_smoke_env = False
    try:
        A2 = A(cpu_ci_micro_slice=False, fixture="synthetic", backbone="tiny", device="cpu",
               bs=32, patience=3, max_epochs=0, seed=42, fold="X", inner_val="G", limit=0,
               n_train=0, n_val=0, sandbox_root=None)
        OB.stage_smoke(A2)
    except Exception:
        n_smoke_env = True
    if old is None:
        _os.environ.pop("EXP022_OB_CONFIG", None)
    else:
        _os.environ["EXP022_OB_CONFIG"] = old
    rec("wave3c_smoke_env_override_blocked", n_smoke_env, {"rejected": n_smoke_env})

    def _entry(**kw):
        base = dict(cpu_ci_micro_slice=False, device="cpu", fixture="real", backbone="real",
                    limit=0, n_train=0, n_val=0)
        base.update(kw)
        return OB.assert_mode_entry(A(**base), "inner")
    rejects = {}
    for tag, kw in (("cpu", {"device": "cpu"}), ("synthetic", {"fixture": "synthetic"}),
                    ("tiny", {"backbone": "tiny"}), ("limit", {"limit": 1})):
        try:
            _entry(**kw)
            rejects[tag] = False
        except Exception:
            rejects[tag] = True
    _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(OB.OUT_ROOT)
    ci_prod_root = False
    try:
        _entry(cpu_ci_micro_slice=True, device="cpu", fixture="synthetic", backbone="tiny")
    except Exception:
        ci_prod_root = True
    _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(tmp)
    d = OB.ensure_dirs(OB.ob_dirs(tmp / "w3c" / "runs_optionb"))
    R.append_jsonl(d["jsonl"], {"arch": OB.ARCH_TAG_OB, "status": "ok", "stage": "outer",
                                "arm": "e3_supcon", "init": "exp_001c", "seed": 42,
                                "outer_fold": "X", "inner_round": -1, "hyperparams": {},
                                "max_epochs": 8, "weight_sha256": "a" * 64,
                                "split_version": R.SPLIT_VERSION, "device": "cpu",
                                "is_cpu_ci_micro": True, "protocol_hash": OB.protocol_hash()})
    count_fail = False
    try:
        OB.assert_stage_complete(d, "outer", want=24, per_arm=12)
    except OB.OptionBError:
        count_fail = True
    rec("wave3c_formal_inner_outer_entry_and_count_guards",
        all(rejects.values()) and ci_prod_root and count_fail,
        {"entry_rejects": rejects, "ci_prod_root_rejected": ci_prod_root,
         "insufficient_count_rejected": count_fail})

    ok_auth = OB._check_root(OB.OUT_ROOT)
    import tempfile as _tf
    forged = Path(_tf.gettempdir()) / "forged_ob" / "runs_optionb"
    forged2 = Path(_tf.gettempdir()) / "forged_ob" / "runs_optionb_smoke"
    forged.mkdir(parents=True, exist_ok=True)
    forged2.mkdir(parents=True, exist_ok=True)
    r1 = r2 = False
    try:
        OB._check_root(forged)
    except Exception:
        r1 = True
    try:
        OB._check_root(forged2)
    except Exception:
        r2 = True
    sb = tmp / "sb" / "runs_optionb_ci"
    _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sb)
    sb_ok = False
    try:
        OB._check_root(sb)
        sb_ok = True
    except Exception:
        sb_ok = False
    _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(tmp)
    rec("wave3c_check_root_strict_abs_whitelist",
        r1 and r2 and sb_ok,
        {"forged_runs_optionb_rejected": r1, "forged_smoke_rejected": r2,
         "sandbox_allowed": sb_ok})

    sd, g, labels = _tiny(n=192)
    dirs = OB.ensure_dirs(OB.ob_dirs(tmp / "w3c2" / "runs_optionb"))
    mode = {"device": "cpu", "fixture": "synthetic", "backbone": "tiny", "max_epochs": 1,
            "patience": 3, "is_cpu_ci_micro": True, "weight_sha256": "b" * 64,
            "weight_name": "synthetic_tiny_backbone", "bs": 2, "n_train": 12, "n_val": 6}
    base = OB.record_base({"init": "exp_001c"}, stage="inner", arm="e3_supcon", seed=42,
                          fold="X", rnd=0, hyper={"lr_head": 1e-3, "tau": 1.0},
                          mode=mode, device="cpu")
    r = OB.run_one(base, keys={}, dirs=dirs, mode_cfg=mode, fixture="synthetic",
                   backbone_kind="tiny", provider=OB.make_provider("synthetic", sd, 0),
                   sd=sd, gcodes=g, labels=labels, save_ckpt=False)
    fo = np.asarray(sd["fo"])
    tr_srcs = sorted({str(fo[i]) for i in OB.stratified_subset(
        np.arange(len(sd["qy"])), fo, 12).tolist()})
    rec("wave3c_cpu_ci_stratified_truncation_and_p13_strict",
        r["n_train"] == 12 and r["n_val"] == 6
        and r["lora_diag"]["n_lora_tensors"] == 4
        and all(v["grad_mean"] > 0 and v["delta_norm"] > 0
                for v in r["lora_diag"]["lora_tensors"].values())
        and r["lora_diag"]["frozen_with_grad"] == 0 and len(tr_srcs) == 4,
        {"n_train": r["n_train"], "n_val": r["n_val"], "bs": mode["bs"],
         "trunc_sources": tr_srcs,
         "lora": {k.split(".")[-2]: {"grad": v["grad_mean"], "delta": v["delta_norm"]}
                  for k, v in r["lora_diag"]["lora_tensors"].items()}})


# Wave 3d 定向（P0-6 四项 + 负测 #8） ------------------------------------------------
def _mk_ob_dir(tmp, name, arms=("e3_nocontrast", "e3_supcon"), n_per_arm=12,
               stage="outer", folds=("X",), device="cuda:0", fixture="synthetic",
               with_ckpt=None, with_preds=None, guard_violations=0, guard_streams=("A", "B"),
               with_stage_meta=True):
    """审计夹具。Wave5a/F1：outer 记录默认必须带 ckpt+preds（可用 with_* 覆盖）。"""
    root = tmp / name / "runs_optionb"
    dirs = OB.ensure_dirs(OB.ob_dirs(root))
    if with_ckpt is None:
        with_ckpt = (stage == "outer")
    if with_preds is None:
        with_preds = (stage == "outer")
    for arm in arms:
        for i in range(n_per_arm):
            fold = folds[i % len(folds)]
            rec = {"arch": OB.ARCH_TAG_OB, "status": "ok", "stage": stage, "arm": arm,
                   "init": "exp_001c", "seed": 42, "outer_fold": fold,
                   "inner_round": 0 if stage == "inner" else -1,
                   "hyperparams": {"lr_head": float(1e-3 + 1e-9 * i), "tau": 1.0},
                   "max_epochs": 8,
                   "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION,
                   "device": device, "is_cpu_ci_micro": False, "fixture": fixture,
                   "backbone": "tiny", "protocol_hash": OB.protocol_hash(), "score": 0.5,
                   "precision": "fp32", "best_epoch": 1,
                   # M3：审计要求的外层闸门 / 资源遥测字段（真实 run_one 记录必带）
                   "outer_guard": {"forbidden_n": 1, "checked_batches": 3,
                                   "violations": int(guard_violations),
                                   "positions_by_stream": {s: (32 if s in guard_streams else 0)
                                                           for s in ("A", "B", "VAL")}},
                   "resource": {"actual_device": device, "peak_memory_source": "cpu_no_cuda"}}
            if with_ckpt:
                ck = dirs["ckpt"] / f"{arm}_{fold}_{i}.pt"
                R.save_ckpt(OB.guard_ob(ck, dirs["root"]), _ck_payload(rec))
                rec["ckpt"] = {"path": str(ck), "bytes": ck.stat().st_size,
                               "sha256": R.sha256_file(ck)}
                rec["ckpt_path"], rec["ckpt_sha256"] = rec["ckpt"]["path"], rec["ckpt"]["sha256"]
            if with_preds:
                pf = dirs["preds"] / f"{arm}_{fold}_{i}.tsv"
                pf.write_text("pos\tpred_index\tpred_real_id\ttrue_real_id\n0\t1\t2\t2\n",
                              encoding="utf-8")
                rec["preds"] = {"path": str(pf), "bytes": pf.stat().st_size,
                                "sha256": R.sha256_file(pf), "n": 1}
                rec["pred_path"] = rec["preds"]["path"]
                rec["pred_sha256"] = rec["preds"]["sha256"]
            R.append_jsonl(dirs["jsonl"], rec)
    if with_stage_meta:
        (dirs["root"] / "stage_meta.json").write_text(
            json.dumps({"device": device, "mode": "test"}) + "\n", encoding="utf-8")
    return dirs


def t_wave3d(tmp):
    import os as _os
    from types import SimpleNamespace as NS
    cfg = OB.load_config()
    mini = json.loads(json.dumps(cfg))
    mini["sources"] = ["X"]
    mini["seeds"] = [42]
    mini["inner_rounds"] = [0, 1, 2]
    mp = tmp / "cfg_w3d.json"
    mp.write_text(json.dumps(mini), encoding="utf-8")
    _os.environ["EXP022_OB_CONFIG"] = str(mp)

    d = _mk_ob_dir(tmp, "main", n_per_arm=1, stage="outer", folds=("X",), device="cpu")
    A = NS(prod_root=str(d["root"]), fixture="synthetic", n_synth=192, expected_device="cpu",
           cleanup=False, overwrite_report=False, report_out=None)
    res = OB.stage_isolation_audit(A)
    rep = json.loads((d["root"] / "isolation_audit_report.json").read_text(encoding="utf-8"))
    rec("wave3d_readonly_post_write_sha_and_no_overwrite",
        res == 0 and rep["checks"]["post_write_evidence_unchanged"] is True
        and rep["meta"]["sha_after"] == rep["meta"]["sha_before"],
        {"rc": res, "post_write_unchanged": rep["checks"]["post_write_evidence_unchanged"],
         "n_evidence": len(rep["meta"]["sha_before"])})
    no_overwrite = False
    try:
        OB.stage_isolation_audit(NS(prod_root=str(d["root"]), fixture="synthetic", n_synth=192,
                                    expected_device="cpu", cleanup=False,
                                    overwrite_report=False, report_out=None))
    except OB.OptionBError:
        no_overwrite = True
    rec("wave3d_report_no_overwrite_rejected", no_overwrite, {"rejected": no_overwrite})

    d2 = _mk_ob_dir(tmp, "single_arm", arms=("e3_supcon",), n_per_arm=1, device="cpu")
    rc8 = OB.stage_isolation_audit(NS(prod_root=str(d2["root"]), fixture="synthetic", n_synth=192,
                                      expected_device="cpu", cleanup=False,
                                      overwrite_report=True, report_out=str(d2["root"] / "rep.json")))
    rec("wave3d_negative_8_incomplete_dual_arm_rejected", rc8 != 0, {"rc": rc8})

    d3 = _mk_ob_dir(tmp, "dev_conflict", n_per_arm=1, device="cuda:0")
    rc_dev = OB.stage_isolation_audit(NS(prod_root=str(d3["root"]), fixture="synthetic", n_synth=192,
                                         expected_device="cpu", cleanup=False,
                                         overwrite_report=True, report_out=str(d3["root"] / "rep.json")))
    rec("wave3d_device_conflict_fails", rc_dev != 0, {"rc": rc_dev})

    rep2 = json.loads((d3["root"] / "rep.json").read_text(encoding="utf-8"))
    rec("wave3d_fold_set_and_mode_counts_boolean_gates",
        rep2["checks"]["n_ok_exact"] is True and rep2["checks"]["both_arms_present"] is True
        and rep2["checks"]["fold_set_matches"] is True
        and rep2["checks"]["stage_meta_device_matches_expected"] is False,
        {"counts": rep2["counts"], "fold_ok": rep2["checks"]["fold_set_matches"],
         "device_conflict_detected":
         rep2["checks"]["stage_meta_device_matches_expected"] is False})

    rep3 = json.loads((d["root"] / "isolation_audit_report.json").read_text(encoding="utf-8"))
    rec("wave3d_physical_sentinel_pos_and_neg",
        rep3["sentinel"]["violations"] == 0 and rep3["checks"]["no_sentinel_leak"] is True
        and rep3["sentinel"]["positions_checked"] > 0,
        {"violations": rep3["sentinel"]["violations"],
         "positions_checked": rep3["sentinel"]["positions_checked"]})
    _os.pop("EXP022_OB_CONFIG", None) if hasattr(_os, "pop") else _os.environ.pop("EXP022_OB_CONFIG", None)

# Wave 4.1 定向（M1 真实划分入口 / M2 Smoke 单折隔离接线 / M3 审计产物核验） -----------------
def _mk_smoke_dir(tmp, name, *, with_stage_meta=True, ckpt_mode="ok",
                  guard_violations=0, guard_streams=("A", "B"), resource_device="cpu",
                  protocol_hash=None):
    """Smoke 模式审计夹具：2 条 stage=smoke 记录（双臂），ckpt 可缺/可篡改。"""
    root = tmp / name / "runs_optionb_smoke_ut"
    dirs = OB.ensure_dirs(OB.ob_dirs(root))
    for arm in OB.ARMS:
        rec = {"arch": OB.ARCH_TAG_OB, "status": "ok", "stage": "smoke", "arm": arm,
               "init": "exp_001c", "seed": 42, "outer_fold": "X", "inner_round": 0,
               "hyperparams": {"lr_head": 1e-3, "tau": 1.0}, "max_epochs": 1,
               "weight_sha256": PROD_SHA, "split_version": R.SPLIT_VERSION, "device": "cpu",
               "is_cpu_ci_micro": True, "fixture": "synthetic", "backbone": "tiny",
               "protocol_hash": protocol_hash or OB.protocol_hash(), "score": 0.5,
               "precision": "fp32", "best_epoch": 1,
               "outer_guard": {"forbidden_n": 1, "checked_batches": 2,
                               "violations": int(guard_violations),
                               "positions_by_stream": {s: (16 if s in guard_streams else 0)
                                                       for s in ("A", "B", "VAL")}},
               "resource": {"actual_device": resource_device}}
        ck = dirs["ckpt"] / f"smoke_{arm}.pt"
        R.save_ckpt(OB.guard_ob(ck, dirs["root"]), _ck_payload(rec))
        sha = R.sha256_file(ck)
        path = str(ck) if ckpt_mode != "missing" else str(dirs["ckpt"] / f"absent_{arm}.pt")
        rec["ckpt"] = {"path": path,
                       "bytes": (Path(path).stat().st_size if Path(path).is_file() else 0),
                       "sha256": sha}
        R.append_jsonl(dirs["jsonl"], rec)
    if ckpt_mode == "tamper":
        for arm in OB.ARMS:
            p = dirs["ckpt"] / f"smoke_{arm}.pt"
            p.write_bytes(p.read_bytes() + b"tamper")
    if with_stage_meta:
        (root / "stage_meta.json").write_text(
            json.dumps({"device": "cpu", "mode": "cpu_ci_micro_slice",
                        "smoke_isolation": {"fold": "X", "sentinel": int(PA.SENTINEL_LABEL)}})
            + "\n", encoding="utf-8")
    return dirs


def t_wave41(tmp):
    import os as _os
    from types import SimpleNamespace as NS

    def _A(prod, expected="cpu", report=None):
        return NS(prod_root=str(prod), fixture="synthetic", n_synth=192,
                  expected_device=expected, cleanup=False, overwrite_report=True,
                  report_out=(str(report) if report else None))

    # ---------- M1：真实划分入口必须走 stage1_v2.reconstruct_splits 且缺失即 Fail-Closed ----
    import stage1_v2 as S1
    sd, g, labels = _tiny(n=192)
    syn = OB._synthetic_split(sd)
    real_shape = {
        "outer": {k: dict(dev=[s for s in R.SOURCES if s != k], **v)
                  for k, v in syn["outer"].items()},
        "inner": [{"outer": e["outer_fold"], "inner_val": e["inner_val"],
                   "train_ids": e["train_ids"], "val_ids": e["val_ids"],
                   "C_train": e["C_train"], "C_eval": e["C_eval"]} for e in syn["inner"]]}
    orig_rs = getattr(S1, "reconstruct_splits", None)
    calls = {"n": 0}

    def _fake_rs(sd_):
        calls["n"] += 1
        return real_shape

    half = missing = False
    idx_r = {}
    S1.reconstruct_splits = _fake_rs
    try:
        _split_r, idx_r = OB.make_split_ob(sd, "real")
        try:
            OB.build_entries_ob(sd, "X", 0, fixture="real", split=real_shape, idx=None)
        except OB.OptionBError:
            half = True
        del S1.reconstruct_splits
        try:
            OB.make_split_ob(sd, "real")
        except OB.OptionBError:
            missing = True
    finally:
        if orig_rs is not None:
            S1.reconstruct_splits = orig_rs
    rec("wave41_m1_real_split_calls_stage1_v2_and_fails_closed",
        calls["n"] == 1 and len(idx_r) == 12 and ("X", 0) in idx_r and half and missing,
        {"stage1_v2_calls": calls["n"], "idx_groups": len(idx_r),
         "half_injection_rejected": half, "missing_entry_rejected": missing})

    # ---------- M2a：Smoke 单折隔离契约（2728 / 3548 / 2426 / G） -------------------------
    S = int(PA.SENTINEL_LABEL)
    n_x, n_g, n_hl = 2728, 2426, 3548
    fo = np.array(["X"] * n_x + ["G"] * n_g + ["H"] * (n_hl // 2) + ["L"] * (n_hl - n_hl // 2))
    qy = np.zeros(fo.size, dtype=np.int64)
    qy[:n_x] = S                                            # Outer X 标签已哨兵化
    sd_iso = {"fo": fo, "qy": qy}
    x_ids = np.arange(0, n_x, dtype=np.int64)
    g_ids = np.arange(n_x, n_x + n_g, dtype=np.int64)
    hl_ids = np.arange(n_x + n_g, fo.size, dtype=np.int64)
    outer_train = np.arange(n_x, n_x + 5957, dtype=np.int64)
    split_iso = {"outer": {"X": {"train_ids": outer_train, "outer_ids": x_ids}},
                 "inner": [{"outer": "X", "inner_val": "G", "train_ids": hl_ids,
                            "val_ids": g_ids, "C_train": [0, 1, 2], "C_eval": [0, 1]},
                           {"outer": "X", "inner_val": "H", "train_ids": hl_ids,
                            "val_ids": np.arange(n_x + n_g, n_x + n_g + 100),
                            "C_train": [0, 1, 2], "C_eval": [0, 1]},
                           {"outer": "X", "inner_val": "L", "train_ids": hl_ids,
                            "val_ids": np.arange(n_x + n_g + 100, n_x + n_g + 200),
                            "C_train": [0, 1, 2], "C_eval": [0, 1]}]}
    idx_iso = R.inner_index(split_iso, folds=["X"])
    iso_meta = {"outer_x_query_positions": n_x, "sentinel": S}
    rep_iso = OB.assert_smoke_iso_contract(sd_iso, split_iso, idx_iso, iso_meta, "X")
    split_bad = {"outer": split_iso["outer"],
                 "inner": [dict(e, train_ids=np.asarray(e["train_ids"])[:-1])
                           if e["inner_val"] == "G" else e for e in split_iso["inner"]]}
    bad_cnt = False
    try:
        OB.assert_smoke_iso_contract(sd_iso, split_bad, R.inner_index(split_bad, folds=["X"]),
                                     iso_meta, "X")
    except OB.OptionBError:
        bad_cnt = True
    rec("wave41_m2_smoke_iso_contract_2728_3548_2426_G",
        rep_iso["contract"] == "PASS" and rep_iso["outer_x_query_positions"] == 2728
        and rep_iso["inner_train_ids_n"] == 3548 and rep_iso["inner_val_ids_n"] == 2426
        and rep_iso["inner_val_source"] == "G"
        and rep_iso["outer_x_all_labels_sentinelized"] is True and bad_cnt,
        {"contract": rep_iso["contract"], "outer_x": rep_iso["outer_x_query_positions"],
         "inner_train": rep_iso["inner_train_ids_n"], "inner_val": rep_iso["inner_val_ids_n"],
         "inner_val_source": rep_iso["inner_val_source"], "count_mismatch_rejected": bad_cnt})

    # ---------- M2b：接线顺序 load → build(X) → inner_index(folds=["X"]) -----------------
    order = []
    o_load, o_build, o_idx = R.load_outer_x_isolated, R.build_outer_x_split, R.inner_index

    def _f_load(sentinel=None):
        order.append("load")
        return sd_iso, dict(iso_meta)

    def _f_build(sd_, fold="X"):
        order.append(f"build:{fold}")
        return split_iso

    def _f_idx(split_, folds=None):
        order.append(f"idx:{folds}")
        return o_idx(split_, folds=folds)

    R.load_outer_x_isolated, R.build_outer_x_split, R.inner_index = _f_load, _f_build, _f_idx
    try:
        sd_w, sp_w, ix_w, meta_w = OB.smoke_split_isolated("X")
    finally:
        R.load_outer_x_isolated, R.build_outer_x_split, R.inner_index = o_load, o_build, o_idx
    rec("wave41_m2_smoke_isolated_wiring_order_and_folds",
        order == ["load", "build:X", "idx:['X']"] and sd_w is sd_iso and sp_w is split_iso
        and len(ix_w) == 3 and int(meta_w["outer_x_query_positions"]) == 2728,
        {"order": order, "n_inner_groups": len(ix_w)})

    # ---------- M2c：run_one 复用注入的 split/idx，绝不内部重建 ---------------------------
    sd2, g2, lab2 = _tiny(n=192)
    split_s, idx_s = OB.make_split_ob(sd2, "synthetic")
    dirs_one = OB.ensure_dirs(OB.ob_dirs(tmp / "w41_runone" / "runs_optionb"))
    mode_one = {"device": "cpu", "fixture": "synthetic", "backbone": "tiny", "max_epochs": 1,
                "patience": 3, "is_cpu_ci_micro": True, "weight_sha256": "b" * 64,
                "weight_name": "synthetic_tiny_backbone", "bs": 2, "n_train": 12, "n_val": 6}
    base_one = OB.record_base({"init": "exp_001c"}, stage="inner", arm="e3_supcon", seed=42,
                              fold="X", rnd=0, hyper={"lr_head": 1e-3, "tau": 1.0},
                              mode=mode_one, device="cpu")
    o_mk = OB.make_split_ob

    def _boom_mk(*a, **k):
        raise AssertionError("run_one 内部重新重建了全折划分（M2 隔离契约被破坏）")

    ok_inject = no_inject = False
    try:
        OB.make_split_ob = _boom_mk
        r_ok = OB.run_one(base_one, keys={}, dirs=dirs_one, mode_cfg=mode_one,
                          fixture="synthetic", backbone_kind="tiny",
                          provider=OB.make_provider("synthetic", sd2, 0), sd=sd2,
                          gcodes=g2, labels=lab2, save_ckpt=False, split=split_s, idx=idx_s)
        ok_inject = r_ok["status"] == "ok" and r_ok["n_train"] > 0
        try:
            OB.run_one(base_one, keys={}, dirs=dirs_one, mode_cfg=mode_one,
                       fixture="synthetic", backbone_kind="tiny",
                       provider=OB.make_provider("synthetic", sd2, 0), sd=sd2,
                       gcodes=g2, labels=lab2, save_ckpt=False)
        except AssertionError:
            no_inject = True
    finally:
        OB.make_split_ob = o_mk
    rec("wave41_m2_run_one_reuses_injected_split", ok_inject and no_inject,
        {"injected_ok": ok_inject, "rebuild_detected_when_absent": no_inject})

    # ---------- M3：Smoke 审计必须带 stage_meta / 两个有效 ckpt ---------------------------
    d_nometa = _mk_smoke_dir(tmp, "m3_nometa", with_stage_meta=False)
    no_meta = False
    try:
        OB.stage_isolation_audit(_A(d_nometa["root"], "cpu",
                                    d_nometa["root"] / "rep_nometa.json"))
    except OB.OptionBError:
        no_meta = True
    rec("wave41_m3_smoke_requires_stage_meta", no_meta, {"rejected": no_meta})

    d_ok = _mk_smoke_dir(tmp, "m3_ok")
    rep_ok_path = d_ok["root"] / "rep_ok.json"
    rc_ok = OB.stage_isolation_audit(_A(d_ok["root"], "cpu", rep_ok_path))
    doc_ok = json.loads(rep_ok_path.read_text(encoding="utf-8"))
    rec("wave41_m3_smoke_audit_pass_with_two_valid_ckpt",
        rc_ok == 0 and doc_ok["verdict"] == "PASS"
        and doc_ok["checks"]["smoke_two_valid_ckpt"] is True
        and doc_ok["checks"]["required_ckpt_sha256_matches"] is True
        and doc_ok["checks"]["stage_meta_present"] is True
        and doc_ok["checks"]["both_streams_checked"] is True
        and doc_ok["checks"]["protocol_hash_matches"] is True
        and doc_ok["counts"]["artifacts"]["ckpt_seen"] == 2,
        {"rc": rc_ok, "ckpt_seen": doc_ok["counts"]["artifacts"]["ckpt_seen"],
         "checks_ok": sum(1 for v in doc_ok["checks"].values() if v),
         "checks_total": len(doc_ok["checks"])})

    # ---------- M3 负向：ckpt 缺失 / 被篡改 ----------------------------------------------
    d_miss = _mk_smoke_dir(tmp, "m3_missing", ckpt_mode="missing")
    rc_miss = OB.stage_isolation_audit(_A(d_miss["root"], "cpu", d_miss["root"] / "r.json"))
    doc_miss = json.loads((d_miss["root"] / "r.json").read_text(encoding="utf-8"))
    d_tamp = _mk_smoke_dir(tmp, "m3_tamper", ckpt_mode="tamper")
    rc_tamp = OB.stage_isolation_audit(_A(d_tamp["root"], "cpu", d_tamp["root"] / "r.json"))
    doc_tamp = json.loads((d_tamp["root"] / "r.json").read_text(encoding="utf-8"))
    rec("wave41_m3_negative_ckpt_missing_and_tampered_rejected",
        rc_miss != 0 and doc_miss["checks"]["required_ckpt_present"] is False
        and rc_tamp != 0 and doc_tamp["checks"]["required_ckpt_sha256_matches"] is False,
        {"missing_rc": rc_miss, "missing_flag": doc_miss["checks"]["required_ckpt_present"],
         "tamper_rc": rc_tamp, "tamper_flag": doc_tamp["checks"]["required_ckpt_sha256_matches"]})

    # ---------- M3 负向：外层闸门 / 双流 / 设备 / 协议指纹 --------------------------------
    d_g = _mk_smoke_dir(tmp, "m3_guard", guard_violations=1)
    rc_g = OB.stage_isolation_audit(_A(d_g["root"], "cpu", d_g["root"] / "r.json"))
    doc_g = json.loads((d_g["root"] / "r.json").read_text(encoding="utf-8"))
    d_s = _mk_smoke_dir(tmp, "m3_stream", guard_streams=("A",))
    rc_s = OB.stage_isolation_audit(_A(d_s["root"], "cpu", d_s["root"] / "r.json"))
    doc_s = json.loads((d_s["root"] / "r.json").read_text(encoding="utf-8"))
    d_r = _mk_smoke_dir(tmp, "m3_dev", resource_device="cuda:0")
    rc_r = OB.stage_isolation_audit(_A(d_r["root"], "cpu", d_r["root"] / "r.json"))
    doc_r = json.loads((d_r["root"] / "r.json").read_text(encoding="utf-8"))
    d_p = _mk_smoke_dir(tmp, "m3_proto", protocol_hash="deadbeef")
    rc_p = OB.stage_isolation_audit(_A(d_p["root"], "cpu", d_p["root"] / "r.json"))
    doc_p = json.loads((d_p["root"] / "r.json").read_text(encoding="utf-8"))
    rec("wave41_m3_negative_guard_stream_device_protocol_rejected",
        rc_g != 0 and doc_g["checks"]["outer_guard_zero_violations"] is False
        and rc_s != 0 and doc_s["checks"]["both_streams_checked"] is False
        and rc_r != 0 and doc_r["checks"]["resource_actual_device_matches"] is False
        and rc_p != 0 and doc_p["checks"]["protocol_hash_matches"] is False,
        {"guard": doc_g["checks"]["outer_guard_zero_violations"],
         "streams": doc_s["checks"]["both_streams_checked"],
         "device": doc_r["checks"]["resource_actual_device_matches"],
         "protocol": doc_p["checks"]["protocol_hash_matches"]})

    # ---------- M3 负向：正式 Outer 强制 preds（ckpt 齐备仍应 FAIL） ----------------------
    cfg4 = json.loads(json.dumps(OB.load_config()))
    cfg4["sources"] = ["X", "G", "H", "L"]
    cfg4["seeds"] = [42, 43, 44]
    p4 = tmp / "cfg_outer4.json"
    p4.write_text(json.dumps(cfg4, ensure_ascii=False), encoding="utf-8")
    old_cfg = _os.environ.get("EXP022_OB_CONFIG")
    _os.environ["EXP022_OB_CONFIG"] = str(p4)
    try:
        d_o = _mk_ob_dir(tmp, "m3_outer_preds", n_per_arm=12,
                         folds=("X", "G", "H", "L"), device="cpu", with_ckpt=True,
                         with_preds=False)
        rc_o = OB.stage_isolation_audit(_A(d_o["root"], "cpu", d_o["root"] / "r.json"))
        doc_o = json.loads((d_o["root"] / "r.json").read_text(encoding="utf-8"))
    finally:
        if old_cfg is None:
            _os.environ.pop("EXP022_OB_CONFIG", None)
        else:
            _os.environ["EXP022_OB_CONFIG"] = old_cfg
    rec("wave41_m3_negative_formal_outer_requires_preds",
        rc_o != 0 and doc_o["meta"]["mode"] == "outer"
        and doc_o["checks"]["required_preds_present"] is False
        and doc_o["checks"]["required_ckpt_present"] is True
        and doc_o["checks"]["required_ckpt_sha256_matches"] is True
        and doc_o["checks"]["both_arms_present"] is True,
        {"mode": doc_o["meta"]["mode"], "rc": rc_o,
         "preds": doc_o["checks"]["required_preds_present"],
         "ckpt": doc_o["checks"]["required_ckpt_present"],
         "ckpt_sha": doc_o["checks"]["required_ckpt_sha256_matches"]})


# Wave 5b：GPT 指定的 15 项生产恢复专项测试 -------------------------------------------
def _w5b_ns(**kw):
    from types import SimpleNamespace
    base = dict(cpu_ci_micro_slice=True, device="cpu", fixture="synthetic", backbone="tiny",
                limit=0, n_synth=192, n_train=0, n_val=0, bs=None, patience=3, max_epochs=0,
                seed=42, fold="X", inner_val="G", save_inner_ckpt=False, sandbox_root=None,
                window_id="", window_deadline_ts=0.0, window_max_sec=0.0,
                window_buffer_sec=1800.0, cumulative_budget_sec=306000.0)
    base.update(kw)
    return SimpleNamespace(**base)


def _w5b_fake_run_one(base, **kw):
    """确定性伪 run（产物内容 = run identity）：只测恢复/窗口/预算/事务逻辑，零训练。

    Wave5.1：产物升级为**真实 ckpt（完整内嵌身份）**，outer 额外落 preds，使
    `verify_record_artifacts` 的完整身份核验可被真正驱动（不再用裸字节冒充 .pt）。
    """
    dirs = kw["dirs"]
    ident = OB.canonical_run_identity(base)
    fold = str(base["outer_fold"])
    dev = [s for s in R.SOURCES if s != fold]
    rnd = int(base.get("inner_round", -1))
    score = round(int(ident[:8], 16) % 10000 / 10000.0, 6)
    rec = dict(base, status="ok", score=score, epochs_run=1, epochs_budget=1, best_epoch=1,
               inner_val=(dev[rnd % len(dev)] if rnd >= 0 else None),
               C_train_n=1, C_eval_n=0, n_train=8, n_val=0, C_eval=[],
               curve=[{"epoch": 1, "score": score}], split_version=R.SPLIT_VERSION,
               precision="fp32",
               outer_guard={"forbidden_n": 0, "checked_batches": 1, "violations": 0,
                            "positions_by_stream": {"A": 1, "B": 1, "VAL": 0}},
               resource={"actual_device": base.get("device") or "cpu"},
               timing_breakdown={"wall_sec": 0.001})
    # 与原夹具一致：**始终**落 ckpt（save_ckpt 参数不影响伪 run 的产物，便于跨窗口等价性比对）
    if True:
        ck = Path(dirs["ckpt"]) / OB.artifact_ckpt_name(rec)
        if ck.exists():
            ck.unlink()
        info = R.save_ckpt(OB.guard_ob(ck, dirs["root"]), _ck_payload(rec))
        rec["ckpt"] = {"path": str(ck), "bytes": info["bytes"], "sha256": info["sha256"]}
        rec["ckpt_path"], rec["ckpt_sha256"] = rec["ckpt"]["path"], rec["ckpt"]["sha256"]
    if str(rec.get("stage")) == "outer":
        pf = Path(dirs["preds"]) / OB.artifact_preds_name(rec)
        if pf.exists():
            pf.unlink()
        blob = ("pos\tpred_index\tpred_real_id\ttrue_real_id\n"
                "0\t1\t2\t2\n").encode("utf-8")
        info_p = OB.atomic_write_bytes(pf, blob)
        rec["preds"] = {"path": str(pf), "bytes": info_p["bytes"],
                        "sha256": info_p["sha256"], "n": 1}
        rec["pred_path"], rec["pred_sha256"] = rec["preds"]["path"], rec["preds"]["sha256"]
    return rec


def _w5b_ids(d):
    p = Path(d) / "runs.jsonl"
    return sorted(OB.task_identity(r) for r in R.load_records(p)) if p.exists() else []


def t_wave5b(tmp):
    import os as _os
    from types import SimpleNamespace as NS
    r5 = {}
    _LIM, _MID = 52, 26          # mini cfg inner 每臂 24 条：limit>=26 才覆盖双臂
    cfg_s = json.loads(json.dumps(OB.load_config()))
    cfg_s["sources"], cfg_s["seeds"] = ["X"], [42]
    p_s = tmp / "w5b_cfg_stage.json"
    p_s.write_text(json.dumps(cfg_s, ensure_ascii=False), encoding="utf-8")
    _os.environ["EXP022_OB_CONFIG"] = str(p_s)
    _LIM = min(_LIM, len([r for r in OB.enumerate_runs_ob(cfg_s) if r["stage"] == "inner"]))
    sb0 = tmp / "w5b"
    sb0.mkdir(parents=True, exist_ok=True)
    old_sandbox = _os.environ.get("EXP022_OB_SANDBOX_ROOT")
    old_cfg_env = _os.environ.get("EXP022_OB_CONFIG")
    orig_run_one = OB.run_one
    OB.run_one = _w5b_fake_run_one
    try:
        # ---- (1) 分窗口等价性 / (2) 恢复不重复 / (3) 孤立事务隔离 ----
        sbA, sbB = sb0 / "full", sb0 / "paused"
        _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sbA)
        rc_full = OB.stage_inner(_w5b_ns(limit=_LIM, window_id="W_full"))
        _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sbB)
        rc_p1 = OB.stage_inner(_w5b_ns(limit=_MID, window_id="W1"))
        rc_p2 = OB.stage_inner(_w5b_ns(limit=_LIM, window_id="W2"))
        idsA, idsB = _w5b_ids(sbA), _w5b_ids(sbB)
        recsA = sorted(R.load_records(Path(sbA) / "runs.jsonl"), key=OB.task_identity)
        recsB = sorted(R.load_records(Path(sbB) / "runs.jsonl"), key=OB.task_identity)
        same_res = all(a.get("score") == b.get("score")
                       and a["ckpt"]["sha256"] == b["ckpt"]["sha256"]
                       for a, b in zip(recsA, recsB))
        rec("wave5b_1_window_equivalence",
            rc_full == 0 and rc_p1 == 0 and rc_p2 == 0 and idsA == idsB
            and len(idsA) == _LIM and same_res,
            {"n_full": len(recsA), "n_paused": len(recsB), "same_ids": idsA == idsB,
             "same_results": same_res})
        rc_re = OB.stage_inner(_w5b_ns(limit=_LIM, window_id="W3"))
        rec("wave5b_2_resume_no_duplicate",
            rc_re == 0 and len(_w5b_ids(sbB)) == _LIM
            and len(R.load_records(Path(sbB) / "runs.jsonl")) == _LIM,
            {"n_after_rerun": len(R.load_records(Path(sbB) / "runs.jsonl"))})
        orph = Path(sbB) / "ckpt" / "orphan.partial"
        orph.write_bytes(b"partial-bytes")
        rc_or = OB.stage_inner(_w5b_ns(limit=_LIM, window_id="W4"))
        qd = sorted((Path(sbB) / "quarantine").glob("*orphan.partial")) \
            if (Path(sbB) / "quarantine").is_dir() else []
        rec("wave5b_3_orphan_quarantine_and_rerun",
            rc_or == 0 and bool(qd) and not orph.exists(),
            {"quarantined": [p.name for p in qd], "orphan_removed": not orph.exists()})

        # ---- (13) 单窗口预算停止 / (14) 累计预算停止 ----
        sbW, sbC = sb0 / "win", sb0 / "cum"
        _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sbW)
        rc_win = OB.stage_inner(_w5b_ns(limit=_LIM, window_max_sec=1.0, window_id="W_win"))
        win_hist = OB.load_window_history({"root": sbW})
        sbW_recs = len(_w5b_ids(sbW))
        _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sbC)
        rc_cum = OB.stage_inner(_w5b_ns(limit=_LIM, cumulative_budget_sec=1.0, window_id="W_cum"))
        cum_hist = OB.load_window_history({"root": sbC})
        r5["win"], r5["cum"] = win_hist[-1] if win_hist else {}, cum_hist[-1] if cum_hist else {}
        rec("wave5b_13_window_budget_pause",
            rc_win == 0 and sbW_recs == 0 and bool(win_hist)
            and win_hist[-1].get("stop_reason") == OB.STOP_WINDOW
            and win_hist[-1].get("exit_code") == 0,
            {"rc": rc_win, "n_runs": sbW_recs,
             "stop_reason": (win_hist[-1].get("stop_reason") if win_hist else None)})
        rec("wave5b_14_cumulative_budget_pause",
            rc_cum == 0 and len(_w5b_ids(sbC)) == 0 and bool(cum_hist)
            and cum_hist[-1].get("stop_reason") == OB.STOP_CUMULATIVE,
            {"rc": rc_cum, "stop_reason": (cum_hist[-1].get("stop_reason") if cum_hist else None),
             "budget_h": (cum_hist[-1].get("cumulative_budget_h") if cum_hist else None)})

        # ---- (4) 产物缺失/篡改 ⇒ 恢复预检 Fail-Closed ----
        cfg_m = json.loads(json.dumps(OB.load_config()))
        cfg_m["sources"], cfg_m["seeds"] = ["X"], [42]
        p_m = tmp / "w5b_cfg_mini.json"
        p_m.write_text(json.dumps(cfg_m, ensure_ascii=False), encoding="utf-8")
        _os.environ["EXP022_OB_CONFIG"] = str(p_m)
        _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sb0)
        cfg_m = OB.load_config()
        dR = OB.ensure_dirs(OB.ob_dirs(sb0 / "preflight" / "runs_optionb"))
        mode_r = {"device": "cpu", "fixture": "synthetic", "backbone": "tiny", "max_epochs": 8,
                  "patience": 3, "is_cpu_ci_micro": False, "weight_sha256": "a" * 64,
                  "weight_name": "w", "bs": 32}
        # W5.1-1：Outer 预检要求「完整 Inner 矩阵」先行落账（此处 = 48 条 mini 矩阵）
        for r in [x for x in OB.enumerate_runs_ob(cfg_m) if x["stage"] == "inner"]:
            irec = OB.record_base(cfg_m, stage="inner", arm=r["arm"], seed=r["seed"],
                                  fold=r["outer_fold"], rnd=r["inner_round"],
                                  hyper=r["hyperparams"], mode=mode_r, device="cpu")
            irec.update({"status": "ok", "score": 0.5, "best_epoch": 1,
                         "inner_val": [s for s in R.SOURCES if s != r["outer_fold"]]
                         [int(r["inner_round"]) % 3],
                         "n_train": 8, "n_val": 4,
                         "curve": [{"epoch": 1, "score": 0.5}]})
            R.append_jsonl(dR["jsonl"], irec)
        outs = [r for r in OB.enumerate_runs_ob(cfg_m) if r["stage"] == "outer"]
        for r in outs:
            base = OB.record_base(cfg_m, stage="outer", arm=r["arm"], seed=r["seed"],
                                  fold=r["outer_fold"], rnd=-1,
                                  hyper={"lr_head": 1e-3, "tau": 1.0,
                                         "from_inner_selection": True},
                                  mode=mode_r, device="cpu")
            base["best_epoch"] = 1
            base["n_train"] = 8
            base["n_val"] = 0
            base["curve"] = [{"epoch": 1, "score": 0.5}]
            ck = Path(dR["ckpt"]) / OB.artifact_ckpt_name(base)
            R.save_ckpt(OB.guard_ob(ck, dR["root"]), _ck_payload(base))
            pf = Path(dR["preds"]) / OB.artifact_preds_name(base)
            pf.write_text("position\tpred_class_id\ttrue_class_id\tcorrect\n0\t1\t1\t1\n",
                          encoding="utf-8")
            base["ckpt"] = {"path": str(ck), "bytes": ck.stat().st_size,
                            "sha256": R.sha256_file(ck)}
            base["preds"] = {"path": str(pf), "bytes": pf.stat().st_size,
                             "sha256": R.sha256_file(pf), "n": 1}
            base.update({"status": "ok", "arch": OB.ARCH_TAG_OB})
            R.append_jsonl(dR["jsonl"], base)
        ok_pf = True
        try:
            OB.resume_preflight(dR, cfg_m, mode_r, "outer")
        except Exception:                                              # noqa: BLE001
            ok_pf = False
        first = [x for x in R.load_records(dR["jsonl"]) if x.get("stage") == "outer"][0]
        Path(first["ckpt"]["path"]).unlink()
        bad_missing = False
        try:
            OB.resume_preflight(dR, cfg_m, mode_r, "outer")
        except OB.OptionBError:
            bad_missing = True
        pred_p = Path(first["preds"]["path"])
        pred_p.write_bytes(pred_p.read_bytes() + b"tamper")
        bad_tamper = False
        try:
            OB.resume_preflight(dR, cfg_m, mode_r, "outer")
        except OB.OptionBError:
            bad_tamper = True
        rec("wave5b_4_resume_preflight_fail_closed",
            ok_pf and bad_missing and bad_tamper,
            {"clean_ok": ok_pf, "missing_rejected": bad_missing, "tamper_rejected": bad_tamper})

        # ---- (5) ckpt 文件名防碰撞 ----
        b1 = OB.record_base(cfg_m, stage="inner", arm="e3_supcon", seed=42, fold="X", rnd=0,
                            hyper={"lr_head": 5e-4, "tau": 0.0}, mode=mode_r, device="cpu")
        b2 = dict(b1, hyperparams={"lr_head": 1e-3, "tau": 1.5})
        n1, n2 = OB.artifact_ckpt_name(b1), OB.artifact_ckpt_name(b2)
        rec("wave5b_5_ckpt_name_collision_free",
            n1 != n2 and n1.endswith(".pt")
            and n1.split("_")[-1][:16] != n2.split("_")[-1][:16]
            and len(OB.canonical_run_identity(b1)[:OB.IDENTITY_HEX]) == 16,
            {"name1": n1, "name2": n2})

        # ---- (6)(7) stage_meta 漂移 / 权重与环境漂移 ⇒ 拒恢复 ----
        orig_wb = R.weight_binding
        R.weight_binding = lambda man, init: {"weight_name": "exp_001c",
                                              "weight_sha256": "b" * 64, "weight_path": "x"}
        try:
            _os.environ.pop("EXP022_OB_CONFIG", None)
            cfg0 = OB.load_config()
            mode0 = {"device": "cuda:0", "bs": 32, "max_epochs": 8, "patience": 3}
            doc0 = OB.build_formal_stage_meta(cfg0, mode0, "W0")
            same_ok = True
            try:
                OB.assert_stage_meta_frozen(json.loads(json.dumps(doc0)), cfg0, mode0)
            except Exception:                                          # noqa: BLE001
                same_ok = False
            d6 = json.loads(json.dumps(doc0))
            d6["runner"]["sha256"] = "0" * 64
            d6["config"]["task_matrix_inner"] = "1" * 64
            r6 = False
            try:
                OB.assert_stage_meta_frozen(d6, cfg0, mode0)
            except OB.OptionBError:
                r6 = True
            d7 = json.loads(json.dumps(doc0))
            d7["assets"]["weight_sha256"] = "2" * 64
            d7["env"]["deps"]["torch"] = "0.0.0-stub"
            r7 = False
            try:
                OB.assert_stage_meta_frozen(d7, cfg0, mode0)
            except OB.OptionBError:
                r7 = True
        finally:
            R.weight_binding = orig_wb
        rec("wave5b_6_stage_meta_drift_rejected", same_ok and r6,
            {"clean_pass": same_ok, "runner_or_matrix_drift_rejected": r6})
        rec("wave5b_7_env_weight_drift_rejected", r7,
            {"weight_or_dep_drift_rejected": r7})

        # ---- (8) 错误任务身份 ⇒ 拒验收 ----
        cfg2 = json.loads(json.dumps(cfg_m))
        cfg2["inner_rounds"] = [0]
        cfg2["grid"]["hyperparams"]["lr_head"] = [1e-3]
        cfg2["grid"]["hyperparams"]["tau"] = [1.0]
        p2 = tmp / "w5b_cfg_2.json"
        p2.write_text(json.dumps(cfg2, ensure_ascii=False), encoding="utf-8")
        _os.environ["EXP022_OB_CONFIG"] = str(p2)
        cfg2 = OB.load_config()
        dI = OB.ensure_dirs(OB.ob_dirs(sb0 / "ident" / "runs_optionb"))
        inner_runs = [r for r in OB.enumerate_runs_ob(cfg2) if r["stage"] == "inner"]
        for r in inner_runs:
            base = OB.record_base(cfg2, stage="inner", arm=r["arm"], seed=r["seed"],
                                 fold=r["outer_fold"], rnd=r["inner_round"],
                                 hyper=r["hyperparams"], mode=mode_r, device="cpu")
            base.update({"status": "ok", "score": 0.5})
            R.append_jsonl(dI["jsonl"], base)
        ok8 = True
        try:
            OB.assert_stage_complete(dI, "inner", want=len(inner_runs), per_arm=None,
                                     cfg=cfg2, strict_identity=True)
        except Exception:                                              # noqa: BLE001
            ok8 = False
        extra = dict(R.load_records(dI["jsonl"])[0], seed=99,
                     hyperparams={"lr_head": 1e-3, "tau": 1.0})
        R.append_jsonl(dI["jsonl"], extra)
        bad_unexp = False
        try:
            OB.assert_stage_complete(dI, "inner", want=len(inner_runs), per_arm=None,
                                     cfg=cfg2, strict_identity=True)
        except OB.OptionBError:
            bad_unexp = True
        rec("wave5b_8_identity_gate_rejects_unexpected",
            ok8 and bad_unexp and len(inner_runs) == 2,
            {"n_matrix": len(inner_runs), "clean_pass": ok8, "unexpected_rejected": bad_unexp})

        # ---- (9) 陈旧 selection ⇒ 拒 Outer ----
        dS = OB.ensure_dirs(OB.ob_dirs(sb0 / "sel" / "runs_optionb"))
        doc_sel = {"meta": {"arch": OB.ARCH_TAG_OB + "_selection",
                            "protocol_fingerprint": OB.protocol_fingerprint(),
                            "protocol_hash": OB.protocol_hash(),
                            "inner_jsonl_digest_scheme": "inner_records_v2",
                            "inner_jsonl_sha256": OB.inner_jsonl_digest(dS),
                            "task_matrix_inner": "deadbeef",
                            "task_matrix_outer": OB.task_matrix_fingerprint(OB.load_config(), "outer")},
                   "selections": {}}
        dS["selection"].write_text(json.dumps(doc_sel, ensure_ascii=False), encoding="utf-8")
        bad9 = False
        try:
            OB.resolve_outer_selection_ob(dS, "e3_supcon", 42, "X", mode="cpu_ci")
        except R.InnerSelectionError:
            bad9 = True
        rec("wave5b_9_stale_selection_matrix_fingerprint_rejected", bad9,
            {"matrix_fingerprint_drift_rejected": bad9})

        # ---- (10) Inner 无 ckpt ⇒ full/inner 审计 PASS ----
        cfg4 = json.loads((HERE / "exp022_optionb_config.json").read_text(encoding="utf-8"))
        cfg4["sources"], cfg4["seeds"] = ["X", "G", "H", "L"], [42, 43, 44]
        p4 = tmp / "w5b_cfg_4.json"
        p4.write_text(json.dumps(cfg4, ensure_ascii=False), encoding="utf-8")
        _os.environ["EXP022_OB_CONFIG"] = str(p4)
        cfg4 = OB.load_config()
        dIM = OB.ensure_dirs(OB.ob_dirs(sb0 / "inner_full" / "runs_optionb"))
        n_in = 0
        for arm in OB.ARMS:
            for seed in cfg4["seeds"]:
                for fold in cfg4["sources"]:
                    for rnd in cfg4["inner_rounds"]:
                        for lr in cfg4["grid"]["hyperparams"]["lr_head"]:
                            for ta in cfg4["grid"]["hyperparams"]["tau"]:
                                n_in += 1
                                R.append_jsonl(dIM["jsonl"], {
                                    "arch": OB.ARCH_TAG_OB, "status": "ok", "stage": "inner",
                                    "arm": arm, "init": cfg4["init"], "seed": int(seed),
                                    "outer_fold": fold, "inner_round": int(rnd),
                                    "hyperparams": {"lr_head": float(lr), "tau": float(ta)},
                                    "max_epochs": 8, "weight_sha256": "a" * 64,
                                    "split_version": R.SPLIT_VERSION, "device": "cpu",
                                    "is_cpu_ci_micro": False, "fixture": "synthetic",
                                    "backbone": "tiny", "protocol_hash": OB.protocol_hash(),
                                    "score": 0.5,
                                    "outer_guard": {"forbidden_n": 0, "checked_batches": 1,
                                                    "violations": 0,
                                                    "positions_by_stream": {"A": 1, "B": 1,
                                                                            "VAL": 1}},
                                    "resource": {"actual_device": "cpu"}})
        rc10 = OB.stage_isolation_audit(NS(prod_root=str(dIM["root"]), fixture="synthetic",
                                           n_synth=192, expected_device="cpu", cleanup=False,
                                           overwrite_report=True,
                                           report_out=str(dIM["root"] / "rep.json")))
        doc10 = json.loads((dIM["root"] / "rep.json").read_text(encoding="utf-8"))
        rec("wave5b_10_inner_without_ckpt_passes_audit",
            rc10 == 0 and n_in == 576 and doc10["meta"]["mode"] == "inner"
            and doc10["checks"]["required_ckpt_present"] is True
            and doc10["counts"]["artifacts"]["ckpt_seen"] == 0,
            {"rc": rc10, "n_records": n_in, "mode": doc10["meta"]["mode"],
             "ckpt_seen": doc10["counts"]["artifacts"]["ckpt_seen"]})

        # ---- (11) Outer 缺 ckpt ⇒ 审计 FAIL ----
        dOM = OB.ensure_dirs(OB.ob_dirs(sb0 / "outer_missing" / "runs_optionb"))
        n_o = 0
        for arm in OB.ARMS:
            for seed in cfg4["seeds"]:
                for fold in cfg4["sources"]:
                    n_o += 1
                    dOM["jsonl"].parent.mkdir(parents=True, exist_ok=True)
                    pf = Path(dOM["preds"]) / f"p_{arm}_{seed}_{fold}.tsv"
                    pf.write_text("position\tpred_class_id\ttrue_class_id\tcorrect\n0\t1\t1\t1\n",
                                  encoding="utf-8")
                    R.append_jsonl(dOM["jsonl"], {
                        "arch": OB.ARCH_TAG_OB, "status": "ok", "stage": "outer", "arm": arm,
                        "init": cfg4["init"], "seed": int(seed), "outer_fold": fold,
                        "inner_round": -1,
                        "hyperparams": {"lr_head": 1e-3, "tau": 1.0,
                                        "from_inner_selection": True},
                        "max_epochs": 8, "weight_sha256": "a" * 64,
                        "split_version": R.SPLIT_VERSION, "device": "cpu",
                        "is_cpu_ci_micro": False, "fixture": "synthetic",
                        "backbone": "tiny", "protocol_hash": OB.protocol_hash(), "score": 0.5,
                        "preds": {"path": str(pf), "bytes": pf.stat().st_size,
                                  "sha256": R.sha256_file(pf), "n": 1},
                        "outer_guard": {"forbidden_n": 0, "checked_batches": 1, "violations": 0,
                                        "positions_by_stream": {"A": 1, "B": 1, "VAL": 0}},
                        "resource": {"actual_device": "cpu"}})
        rc11 = OB.stage_isolation_audit(NS(prod_root=str(dOM["root"]), fixture="synthetic",
                                           n_synth=192, expected_device="cpu", cleanup=False,
                                           overwrite_report=True,
                                           report_out=str(dOM["root"] / "rep.json")))
        doc11 = json.loads((dOM["root"] / "rep.json").read_text(encoding="utf-8"))
        rec("wave5b_11_outer_missing_ckpt_fails_audit",
            rc11 != 0 and n_o == 24 and doc11["checks"]["required_ckpt_present"] is False
            and doc11["checks"]["required_preds_present"] is True,
            {"rc": rc11, "n_records": n_o,
             "ckpt_flag": doc11["checks"]["required_ckpt_present"],
             "preds_flag": doc11["checks"]["required_preds_present"]})

        # ---- (12) 双写入者被拒绝 ----
        import fcntl
        dL = OB.ensure_dirs(OB.ob_dirs(sb0 / "lock" / "runs_optionb"))
        lp = Path(dL["root"]) / OB.LOCK_NAME
        fh = lp.open("a+", encoding="utf-8")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        dup_rejected = False
        try:
            with OB.single_writer_lock(dL["root"]):
                pass
        except OB.OptionBError:
            dup_rejected = True
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()
        solo_ok = False
        with OB.single_writer_lock(dL["root"]):
            solo_ok = True
        rec("wave5b_12_single_writer_lock_rejects_second",
            dup_rejected and solo_ok, {"second_writer_rejected": dup_rejected,
                                       "solo_acquire_ok": solo_ok})

        # ---- (15) 跨进程完整复现（>=12 张量；同种子 0.0 / 异种子 >0） ----
        import hashlib
        import subprocess
        def _state_hash(seed):
            bb, heads, _ = OB.build_model_ob("exp_001c", "cpu", backbone_kind="tiny", seed=seed)
            st = R._clone_state(bb, heads)
            h = hashlib.sha256()
            for grp in ("lora", "heads"):
                for k, v in sorted(st[grp].items()):
                    h.update((k + "|").encode())
                    h.update(v.numpy().tobytes())
            return h.hexdigest(), st
        h_local, st_local = _state_hash(42)
        _h43, st43 = _state_hash(43)
        stub = (
            "import sys,hashlib;sys.path.insert(0,{here!r});"
            "import exp022_runner as R, exp022_optionb_runner as OB;"
            "bb,heads,_=OB.build_model_ob('exp_001c','cpu',backbone_kind='tiny',seed=42);"
            "st=R._clone_state(bb,heads);h=hashlib.sha256();"
            "\nfor grp in ('lora','heads'):\n"
            "    for k,v in sorted(st[grp].items()):\n"
            "        h.update((k+'|').encode());h.update(v.numpy().tobytes())\n"
            "print(h.hexdigest())").format(here=str(HERE))
        out = subprocess.run([sys.executable, "-c", stub], capture_output=True, text=True,
                             cwd=str(HERE), timeout=600)
        h_remote = (out.stdout or "").strip().splitlines()[-1] if out.stdout else ""
        ckdir = sb0 / "repro"
        for nm, st in (("a", st_local), ("b", st_local), ("c", st43)):
            dd = ckdir / nm
            dd.mkdir(parents=True, exist_ok=True)
            for arm in OB.ARMS:
                R.save_ckpt(dd / f"{arm}.pt",
                            {"state": st, "config": {"arm": arm}, "lora_r": 8})
        same = OB.compare_checkpoints_ob(ckdir / "a", ckdir / "b", expect_same=True)
        diff = OB.compare_checkpoints_ob(ckdir / "a", ckdir / "c", expect_same=False)
        rec("wave5b_15_cross_process_reproducibility",
            h_remote == h_local and same["max_abs_diff"] == 0.0
            and same["n_tensors_compared"] >= 12 and diff["max_abs_diff"] > 0.0,
            {"cross_process_state_hash_equal": h_remote == h_local,
             "n_tensors": same["n_tensors_compared"], "same": same["max_abs_diff"],
             "diff": round(float(diff["max_abs_diff"]), 8)})
    finally:
        OB.run_one = orig_run_one
        if old_sandbox is None:
            _os.environ.pop("EXP022_OB_SANDBOX_ROOT", None)
        else:
            _os.environ["EXP022_OB_SANDBOX_ROOT"] = old_sandbox
        if old_cfg_env is None:
            _os.environ.pop("EXP022_OB_CONFIG", None)
        else:
            _os.environ["EXP022_OB_CONFIG"] = old_cfg_env


# =====================================================================================
# Wave 5.1：7 项修复的 16 项专项测试（原 67 项保留 → 83/83）
# 纯 CPU / 全合成 / 零真实图像·划分·权重读取；所有门禁走生产函数，不绕过任何断言。
# =====================================================================================
PROD_MODE = {"device": "cuda:0", "fixture": "real", "backbone": "real", "max_epochs": 8,
             "patience": 3, "is_cpu_ci_micro": False, "weight_sha256": OB.EXP001C_SHA,
             "weight_name": "exp_001c", "bs": 32, "n_train": 0, "n_val": 0}
CI_MODE = {"device": "cpu", "fixture": "synthetic", "backbone": "tiny", "max_epochs": 8,
           "patience": 3, "is_cpu_ci_micro": True, "weight_sha256": "b" * 64,
           "weight_name": "synthetic_tiny_backbone", "bs": 2, "n_train": 0, "n_val": 0}


def _w51_write_records(jsonl, records):
    p = Path(jsonl)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _w51_inner_rec(cfg, r, mode=None):
    mode = mode or PROD_MODE
    rec_d = OB.record_base(cfg, stage="inner", arm=r["arm"], seed=r["seed"],
                           fold=r["outer_fold"], rnd=r["inner_round"],
                           hyper=r["hyperparams"], mode=mode, device=mode["device"])
    dev = [s for s in R.SOURCES if s != r["outer_fold"]]
    rec_d.update({"status": "ok", "score": 0.5, "best_epoch": 1,
                  "inner_val": dev[int(r["inner_round"]) % len(dev)],
                  "n_train": 3548, "n_val": 2426,
                  "curve": [{"epoch": 1, "score": 0.5}]})
    return rec_d


def _w51_outer_rec(cfg, r, dirs, mode=None, *, best_epoch=2, hyper=None):
    mode = dict(mode or PROD_MODE, max_epochs=int(best_epoch))
    base = OB.record_base(cfg, stage="outer", arm=r["arm"], seed=r["seed"],
                          fold=r["outer_fold"], rnd=-1,
                          hyper=hyper or {"lr_head": 5e-4, "tau": 0.5,
                                          "from_inner_selection": True},
                          mode=mode, device=mode["device"])
    base["best_epoch"] = int(best_epoch)
    base["n_train"] = int(OB.OUTER_TRAIN_ANCHOR.get(str(r["outer_fold"]), 8))
    base["n_val"] = 0
    base["curve"] = [{"epoch": 1, "score": 0.5}]
    ck = Path(dirs["ckpt"]) / OB.artifact_ckpt_name(base)
    info = R.save_ckpt(OB.guard_ob(ck, dirs["root"]), _ck_payload(base))
    pf = Path(dirs["preds"]) / OB.artifact_preds_name(base)
    info_p = OB.atomic_write_bytes(pf, b"pos\tpred_index\tpred_real_id\ttrue_real_id\n"
                                       b"0\t1\t2\t2\n")
    base.update({"status": "ok", "score": 0.5,
                 "ckpt": {"path": str(ck), "bytes": info["bytes"], "sha256": info["sha256"]},
                 "preds": {"path": str(pf), "bytes": info_p["bytes"],
                           "sha256": info_p["sha256"], "n": 1}})
    base["ckpt_path"], base["ckpt_sha256"] = base["ckpt"]["path"], base["ckpt"]["sha256"]
    base["pred_path"], base["pred_sha256"] = base["preds"]["path"], base["preds"]["sha256"]
    return base


def _w51_pf_dir(tmp, name, n_inner=None, n_outer=0, cfg=None):
    """构造「576/N Outer 混合预检」目录（inner 无产物，outer 需完整 ckpt+preds）。"""
    cfg = cfg or OB.load_config()
    dirs = OB.ensure_dirs(OB.ob_dirs(tmp / name / "runs_optionb"))
    inner_runs = [r for r in OB.enumerate_runs_ob(cfg) if r["stage"] == "inner"]
    outer_runs = [r for r in OB.enumerate_runs_ob(cfg) if r["stage"] == "outer"]
    if n_inner is None:
        n_inner = len(inner_runs)
    _w51_write_records(dirs["jsonl"], [_w51_inner_rec(cfg, r) for r in inner_runs[:int(n_inner)]])
    for r in outer_runs[:int(n_outer)]:
        R.append_jsonl(dirs["jsonl"], _w51_outer_rec(cfg, r, dirs))
    return dirs, cfg, outer_runs


def t_wave51_preflight(tmp):
    """W5.1-1：跨阶段预检（576+0 / 576+12 / 575+0 / 576+1 unexpected）。"""
    mode = {"device": "cuda:0", "fixture": "real", "backbone": "real", "max_epochs": 8,
            "patience": 3, "is_cpu_ci_micro": False, "weight_sha256": OB.EXP001C_SHA,
            "bs": 32, "n_train": 0, "n_val": 0}
    d0, cfg, outer_runs = _w51_pf_dir(tmp, "w51_pf_576_0", n_outer=0)
    r0 = OB.resume_preflight(d0, cfg, mode, "outer")
    rec("wave51_1_outer_preflight_576_0_pass",
        r0["n_inner_ok"] == 576 and r0["n_outer_ok"] == 0
        and r0["n_expected_inner"] == 576,
        {"n_inner": r0["n_inner_ok"], "n_outer": r0["n_outer_ok"],
         "expected_inner": r0["n_expected_inner"]})
    d1, cfg1, _o = _w51_pf_dir(tmp, "w51_pf_576_12", n_outer=12)
    r1 = OB.resume_preflight(d1, cfg1, mode, "outer")
    rec("wave51_2_outer_preflight_576_12_pass",
        r1["n_inner_ok"] == 576 and r1["n_outer_ok"] == 12 and r1["stage"] == "outer",
        {"n_inner": r1["n_inner_ok"], "n_outer": r1["n_outer_ok"], "stage": r1["stage"]})
    d2, cfg2, _o2 = _w51_pf_dir(tmp, "w51_pf_575_0", n_inner=575, n_outer=0)
    bad575 = False
    try:
        OB.resume_preflight(d2, cfg2, mode, "outer")
    except OB.OptionBError as e:
        bad575 = "完整 Inner" in str(e) or "576" in str(e)
    rec("wave51_3_outer_preflight_575_0_fail", bad575,
        {"incomplete_inner_rejected": bad575})
    d3, cfg3, outer3 = _w51_pf_dir(tmp, "w51_pf_576_1", n_outer=0)
    odd = _w51_outer_rec(cfg3, dict(outer3[0], seed=99), d3)
    R.append_jsonl(d3["jsonl"], odd)
    bad_unexp = False
    try:
        OB.resume_preflight(d3, cfg3, mode, "outer")
    except OB.OptionBError as e:
        bad_unexp = "不属于预登记矩阵" in str(e)
    rec("wave51_4_outer_preflight_576_1_unexpected_fail", bad_unexp,
        {"unexpected_outer_rejected": bad_unexp})


def t_wave51_stage_meta_drift(tmp):
    """W5.1-3：stage_meta 冻结的 5 项**单项**漂移负测（每次仅改 1 个字段）。"""
    import os as _os
    cfg = OB.load_config()
    mode0 = {"device": "cuda:0", "bs": 32, "max_epochs": 8, "patience": 3}
    import stage1_v2 as _S1c
    cache = tmp / "w51_imgcache.npy"
    np.save(cache, np.zeros((6, 224, 224, 3), dtype=np.uint8))
    old_env_cache = _os.environ.pop("EXP022_OB_IMG_CACHE", None)
    old_s1_cache = _S1c.IMG_CACHE
    old_wb = R.weight_binding
    _S1c.IMG_CACHE = str(cache)          # W5.2-7.1：正式禁止 env 覆盖 ⇒ 测试注入模块属性
    R.weight_binding = lambda man, init: {"weight_name": "exp_001c",
                                          "weight_sha256": OB.EXP001C_SHA,
                                          "weight_path": "<mock>"}
    try:
        doc = OB.build_formal_stage_meta(cfg, mode0, "W51")
        same_ok = True
        try:
            OB.assert_stage_meta_frozen(json.loads(json.dumps(doc)), cfg, mode0)
        except Exception:                                              # noqa: BLE001
            same_ok = False
        cache_fp = ((doc.get("assets") or {}).get("image_cache") or {}).get("fingerprint_sha256")
        gpu_id = (doc.get("env") or {}).get("gpu_identity") or {}

        def _drift(mut):
            d = json.loads(json.dumps(doc))
            mut(d)
            try:
                OB.assert_stage_meta_frozen(d, cfg, mode0)
                return False
            except OB.OptionBError:
                return True

        r_torch = _drift(lambda d: d["env"]["deps"].__setitem__("torch", "0.0.0-stub"))
        r_cuda = _drift(lambda d: d["env"].__setitem__("cuda_visible_devices", "1"))
        r_devmap = _drift(lambda d: d["env"]["device_map"].__setitem__("runner_device", "cpu"))
        r_cache = _drift(lambda d: d["assets"]["image_cache"].__setitem__(
            "fingerprint_sha256", "0" * 64))
        r_gpu = _drift(lambda d: d["env"]["gpu_identity"].__setitem__(
            "pci_bus_id", "00000000:FF:00.0"))
        r_budget = _drift(lambda d: d["budget"].__setitem__("cumulative_budget_sec", 1.0))
        r_weight = _drift(lambda d: d["assets"].__setitem__("weight_sha256", "9" * 64))
    finally:
        R.weight_binding = old_wb
        _S1c.IMG_CACHE = old_s1_cache
        if old_env_cache is not None:
            _os.environ["EXP022_OB_IMG_CACHE"] = old_env_cache
    rec("wave51_5_drift_torch_version_fail", same_ok and r_torch and r_weight,
        {"clean_pass": same_ok, "torch_drift_rejected": r_torch,
         "weight_drift_rejected": r_weight})
    rec("wave51_6_drift_cuda_mapping_fail", r_cuda and r_devmap,
        {"cuda_visible_devices_drift_rejected": r_cuda,
         "device_map_drift_rejected": r_devmap})
    rec("wave51_7_drift_image_cache_fingerprint_fail", r_cache,
        {"image_cache_fingerprint": str(cache_fp)[:16], "drift_rejected": r_cache})
    rec("wave51_8_drift_physical_gpu_identity_fail", r_gpu,
        {"gpu_uuid": str(gpu_id.get("uuid"))[:24], "drift_rejected": r_gpu})
    rec("wave51_9_drift_cumulative_budget_cap_fail", r_budget,
        {"budget_hard_max": OB.BUDGET_HARD_MAX_SEC, "drift_rejected": r_budget})


def _w51_base(stage, arm, seed, fold, rnd, *, device="cpu", hyper=None):
    return OB.record_base({"init": "exp_001c"}, stage=stage, arm=arm, seed=seed, fold=fold,
                          rnd=rnd, hyper=hyper or {"lr_head": 1e-3, "tau": 1.0},
                          mode=CI_MODE, device=device)


def t_wave51_recovery(tmp):
    """W5.1-5：三种中断点的事务恢复（归档孤立产物 + 同 seed 重跑成功）。"""
    mode_ci = CI_MODE

    # ---- (10) 临时 ckpt 未提交：.tmp 归档；stage 级同 seed 重跑 ----
    import os as _os
    dA = OB.ensure_dirs(OB.ob_dirs(tmp / "w51_tr_tmp" / "runs_optionb"))
    cfg_s = json.loads(json.dumps(OB.load_config()))
    cfg_s["sources"], cfg_s["seeds"] = ["X"], [42]
    cfg_s["grid"]["hyperparams"]["lr_head"] = [1e-3]
    cfg_s["grid"]["hyperparams"]["tau"] = [1.0]
    cfg_s["inner_rounds"] = [0]
    p_s = tmp / "w51_cfg_mini.json"
    p_s.write_text(json.dumps(cfg_s, ensure_ascii=False), encoding="utf-8")
    old_cfg = _os.environ.get("EXP022_OB_CONFIG")
    old_sb = _os.environ.get("EXP022_OB_SANDBOX_ROOT")
    _os.environ["EXP022_OB_CONFIG"] = str(p_s)
    _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(dA["root"])
    # 用**真实 stage_inner 口径**的 mode 反推 run identity（否则重跑产物名不一致）
    mode_a = OB._mode_cfg(_w5b_ns(), stage="inner", fixture="synthetic", backbone="tiny",
                          is_micro=False)
    bA = OB.record_base(cfg_s, stage="inner", arm="e3_supcon", seed=42, fold="X", rnd=0,
                        hyper={"lr_head": 1e-3, "tau": 1.0}, mode=mode_a, device="cpu")
    ckA = Path(dA["ckpt"]) / OB.artifact_ckpt_name(bA)
    tmpA = ckA.with_name(ckA.name + ".tmp")
    tmpA.write_bytes(b"half-written-bytes")
    uidA = OB.canonical_run_identity(bA)[:24]
    OB.ledger_append(dA, OB.EV_RUN_START, run_uid=uidA, stage="inner", arm=bA["arm"],
                     seed=bA["seed"], outer_fold=bA["outer_fold"],
                     inner_round=bA["inner_round"], ckpt_path=str(ckA))
    infoA = OB.recover_transactions(dA)
    qA = sorted((Path(dA["root"]) / "quarantine").glob("*")) \
        if (Path(dA["root"]) / "quarantine").is_dir() else []
    # stage 级同 seed 重跑（真实写 ckpt；失败/中断已按流逝时间入账）
    orig_run = OB.run_one
    OB.run_one = _w5b_fake_run_one
    try:
        rcA = OB.stage_inner(_w5b_ns(limit=0, save_inner_ckpt=True, window_id="W51R"))
    finally:
        OB.run_one = orig_run
        if old_cfg is None:
            _os.environ.pop("EXP022_OB_CONFIG", None)
        else:
            _os.environ["EXP022_OB_CONFIG"] = old_cfg
        if old_sb is None:
            _os.environ.pop("EXP022_OB_SANDBOX_ROOT", None)
        else:
            _os.environ["EXP022_OB_SANDBOX_ROOT"] = old_sb
    recsA = R.load_records(dA["jsonl"])
    recA = [x for x in recsA if OB.canonical_run_identity(dict(x))[:24] == uidA]
    okA = bool(recA) and OB.verify_record_artifacts(dict(recA[0]), dA["root"])["ok"] and ckA.is_file()
    rec("wave51_10_recover_tmp_ckpt_quarantine_and_rerun_same_seed",
        infoA["n_moved"] >= 1 and not tmpA.exists() and bool(qA) and rcA == 0 and okA
        and not OB.ledger_open_run_starts(dA),
        {"n_moved": infoA["n_moved"], "quarantined": [p.name for p in qA][:3],
         "rc_rerun": rcA, "same_seed_artifact_ok": okA, "n_records": len(recsA)})

    # ---- (11) ckpt 已提交、preds 未提交 ----
    dB = OB.ensure_dirs(OB.ob_dirs(tmp / "w51_tr_ckpt" / "runs_optionb"))
    bB = _w51_base("outer", "e3_supcon", 42, "X", -1,
                   hyper={"lr_head": 1e-3, "tau": 1.0, "from_inner_selection": True})
    bB["best_epoch"] = 1
    ckB = Path(dB["ckpt"]) / OB.artifact_ckpt_name(bB)
    pB = Path(dB["preds"]) / OB.artifact_preds_name(bB)
    R.save_ckpt(OB.guard_ob(ckB, dB["root"]), _ck_payload(bB))
    inoB = OB.ledger_append(dB, OB.EV_RUN_START, run_uid=OB.canonical_run_identity(bB)[:24],
                            stage="outer", ckpt_path=str(ckB), preds_path=str(pB))
    infoB = OB.recover_transactions(dB)
    ckpt_archived = not ckB.exists()                  # 重跑前判定（重跑会重新落同名产物）
    qB = sorted((Path(dB["root"]) / "quarantine").glob("*")) \
        if (Path(dB["root"]) / "quarantine").is_dir() else []
    recB_ = _w5b_fake_run_one(bB, dirs=dB, save_ckpt=True)
    OB.ledger_append(dB, OB.EV_RUN_COMMIT,
                     run_uid=str(inoB.get("run_uid")), stage="outer",
                     wall_sec=float(recB_["timing_breakdown"]["wall_sec"]),
                     ckpt_path=recB_["ckpt_path"], preds_path=recB_["pred_path"])
    R.append_jsonl(dB["jsonl"], recB_)
    vB = OB.verify_record_artifacts(recB_, dB["root"])
    rec("wave51_11_recover_committed_ckpt_missing_preds",
        infoB["n_moved"] >= 1 and ckpt_archived and bool(qB)
        and ckB.is_file() and pB.is_file() and vB["ok"],
        {"n_moved": infoB["n_moved"], "archived_ckpt": ckpt_archived,
         "quarantined": [p.name for p in qB][:3], "rerun_ok": vB["ok"]})

    # ---- (12) 双产物已提交、jsonl 未写 ----
    dC = OB.ensure_dirs(OB.ob_dirs(tmp / "w51_tr_both" / "runs_optionb"))
    bC = _w51_base("outer", "e3_nocontrast", 43, "G", -1,
                   hyper={"lr_head": 5e-4, "tau": 0.5, "from_inner_selection": True})
    bC["best_epoch"] = 1
    ckC = Path(dC["ckpt"]) / OB.artifact_ckpt_name(bC)
    pC = Path(dC["preds"]) / OB.artifact_preds_name(bC)
    R.save_ckpt(OB.guard_ob(ckC, dC["root"]), _ck_payload(bC))
    pC.write_bytes(b"pos\tpred_index\tpred_real_id\ttrue_real_id\n0\t1\t2\t2\n")
    inoC = OB.ledger_append(dC, OB.EV_RUN_START,
                            run_uid=OB.canonical_run_identity(bC)[:24], stage="outer",
                            ckpt_path=str(ckC), preds_path=str(pC))
    infoC = OB.recover_transactions(dC)
    qC = sorted((Path(dC["root"]) / "quarantine").glob("*")) \
        if (Path(dC["root"]) / "quarantine").is_dir() else []
    recC_ = _w5b_fake_run_one(bC, dirs=dC, save_ckpt=True)
    OB.ledger_append(dC, OB.EV_RUN_COMMIT, run_uid=str(inoC.get("run_uid")), stage="outer",
                     wall_sec=float(recC_["timing_breakdown"]["wall_sec"]),
                     ckpt_path=recC_["ckpt_path"], preds_path=recC_["pred_path"])
    R.append_jsonl(dC["jsonl"], recC_)
    vC = OB.verify_record_artifacts(recC_, dC["root"])
    rec("wave51_12_recover_both_artifacts_without_jsonl",
        infoC["n_moved"] >= 2 and len(qC) >= 2 and ckC.is_file() and pC.is_file()
        and vC["ok"] and len(R.load_records(dC["jsonl"])) == 1,
        {"n_moved": infoC["n_moved"], "n_quarantined": len(qC),
         "rerun_ok": vC["ok"], "n_jsonl": len(R.load_records(dC["jsonl"]))})


def t_wave51_ledger_budget(tmp):
    """W5.1-2 / W5.1-4：账本计费（失败/中断/重启）、预算硬锁、损坏 JSONL 拒收。"""
    import os as _os
    dL = OB.ensure_dirs(OB.ob_dirs(tmp / "w51_ledger" / "runs_optionb"))
    now = time.time()
    sid = "sess-w51-13"
    OB.ledger_append(dL, OB.EV_SESSION_START, session_id=sid, stage="inner", window_id="L1",
                     ts=now - 330, session_start_ts=now - 330)
    OB.ledger_append(dL, OB.EV_RUN_START, attempt_id="att-r1", session_id=sid,
                     run_uid="r1", stage="inner", ts=now - 300)
    OB.ledger_append(dL, OB.EV_RUN_FAIL, attempt_id="att-r1", session_id=sid,
                     run_uid="r1", stage="inner", wall_sec=100.0)
    OB.ledger_append(dL, OB.EV_RUN_START, attempt_id="att-r2", session_id=sid,
                     run_uid="r2", stage="inner", ts=now - 240)
    OB.ledger_append(dL, OB.EV_RUN_INTERRUPTED, attempt_id="att-r2", session_id=sid,
                     run_uid="r2", stage="inner", wall_sec=50.0)
    OB.ledger_append(dL, OB.EV_RUN_START, attempt_id="att-r3", session_id=sid,
                     run_uid="r3", stage="inner", ts=now - 30)
    used, has = OB.ledger_usage_sec(dL, est_sec=900.0, now=now)
    add = time.time() - now
    OB.ledger_append(dL, OB.EV_SESSION_END, session_id=sid, stage="inner", exit_kind="ok",
                     session_wall_sec=180.0 + add, ts=now + add)
    sess = OB.session_usage_sec(dL, now=now + add)
    used_all = OB.cumulative_used_sec([], dL)
    rec("wave51_13_failed_and_interrupted_counted_in_budget",
        has and abs(used - 180.0) < 1.0 and abs(sess["used_sec"] - (180.0 + add)) < 1.0
        and abs(used_all - (180.0 + add)) < 1.0
        and len(OB.ledger_open_run_starts(dL)) == 1,
        {"run_telemetry_sec": round(used, 3), "session_used_sec": round(sess["used_sec"], 3),
         "cumulative_used_sec": round(used_all, 3),
         "open_after": len(OB.ledger_open_run_starts(dL))})

    bad = {}
    cases = {"zero": dict(cumulative_budget_sec=0.0), "over": dict(cumulative_budget_sec=400000.0),
             "nan": dict(cumulative_budget_sec=float("nan")),
             "inf": dict(window_deadline_ts=float("inf")),
             "small_buffer": dict(window_buffer_sec=60.0),
             "no_deadline": dict(window_max_sec=0.0, window_deadline_ts=0.0)}
    for k, ov in cases.items():
        kw = dict(cumulative_budget_sec=306000.0, window_buffer_sec=1800.0,
                  window_deadline_ts=time.time() + 3600.0, formal=True)
        kw.update(ov)
        try:
            OB.assert_budget_lock(**kw)
            bad[k] = False
        except OB.OptionBError:
            bad[k] = True
    ok_lock = bool(OB.assert_budget_lock(cumulative_budget_sec=3600.0,
                                         window_buffer_sec=1800.0,
                                         window_deadline_ts=time.time() + 3600.0, formal=True))
    from types import SimpleNamespace as _NS
    ctx_reject = False
    try:
        OB._window_ctx(_NS(cumulative_budget_sec=400000.0, window_buffer_sec=1800.0,
                           window_deadline_ts=time.time() + 3600.0, window_max_sec=0.0,
                           window_id="X"), formal=True)
    except OB.OptionBError:
        ctx_reject = True
    rec("wave51_14_budget_out_of_range_rejected", all(bad.values()) and ok_lock and ctx_reject,
        {"rejects": bad, "clean_lock_ok": ok_lock, "window_ctx_rejected": ctx_reject})

    dJ = OB.ensure_dirs(OB.ob_dirs(tmp / "w51_corrupt" / "runs_optionb"))
    good = _w51_inner_rec(OB.load_config(),
                          {"arm": "e3_supcon", "seed": 42, "outer_fold": "X",
                           "inner_round": 0, "hyperparams": {"lr_head": 1e-3, "tau": 1.0}},
                          mode=PROD_MODE)
    _w51_write_records(dJ["jsonl"], [good])
    with Path(dJ["jsonl"]).open("a", encoding="utf-8") as f:
        f.write('{"arch": "exp022_optionb_e3supcon_v1", "stage": "inner", "sta\n')
    strict_reject = prefl_reject = complete_reject = False
    try:
        OB.load_records_strict(dJ["jsonl"])
    except OB.OptionBError:
        strict_reject = True
    try:
        OB.resume_preflight(dJ, OB.load_config(), {"device": "cuda:0"}, "outer")
    except OB.OptionBError:
        prefl_reject = True
    try:
        OB.assert_stage_complete(dJ, "inner", want=576, per_arm=288, cfg=OB.load_config(),
                                 strict_identity=True)
    except OB.OptionBError:
        complete_reject = True
    rec("wave51_15_corrupt_jsonl_rejected",
        strict_reject and prefl_reject and complete_reject,
        {"strict_reader": strict_reject, "preflight": prefl_reject,
         "stage_complete": complete_reject})


# ---------------- 正式生产契约 E2E（不绕过 resume_preflight / 门禁） ------------------
CONTRACT_SIZES = {"X": 2728, "G": 6268, "H": 5396, "L": 7811}
N_CLS_CONTRACT = 118


def _w51_contract_dataset():
    fo = np.concatenate([np.array([s] * n, dtype=object)
                         for s, n in CONTRACT_SIZES.items()])
    n = int(fo.size)
    qy = (np.arange(n) % N_CLS_CONTRACT).astype(np.int64)
    return {"qy": qy, "fo": fo,
            "qgrp": np.array([f"grp{i % 211}" for i in range(n)], dtype=object),
            "qsrc": np.array([f"src-{f}" for f in fo], dtype=object),
            "qry": np.arange(n, dtype=np.int64),
            "labels": list(range(N_CLS_CONTRACT)), "y_img": qy.copy(), "n": n,
            "fixture": "synthetic"}


def _w51_contract_split(sd):
    fo = np.asarray(sd["fo"])
    qy = np.asarray(sd["qy"])
    by = {s: np.where(fo == s)[0] for s in R.SOURCES}
    split = {"outer": {}, "inner": []}
    for fold in R.SOURCES:
        dev = [s for s in R.SOURCES if s != fold]
        need = int(OB.OUTER_TRAIN_ANCHOR[fold])
        picks, k = [], 0
        while len(picks) < need:
            src = by[dev[k % len(dev)]]
            step = k // len(dev)
            if step < int(src.size):
                picks.append(int(src[step]))
            k += 1
            if k > need * 8:
                break
        split["outer"][fold] = {"train_ids": np.asarray(sorted(picks), dtype=np.int64),
                                "outer_ids": np.asarray(by[fold], dtype=np.int64)}
        for rnd, iv in enumerate(dev):
            tr = np.sort(np.concatenate([by[s] for s in dev if s != iv]))
            va = np.asarray(by[iv], dtype=np.int64)
            c_tr = sorted({int(qy[i]) for i in tr.tolist()})
            split["inner"].append({"outer_fold": fold, "inner_round": rnd, "inner_val": iv,
                                   "train_ids": tr, "val_ids": va, "C_train": c_tr,
                                   "C_eval": sorted({int(qy[i]) for i in va.tolist()} & set(c_tr))})
    idx = {(e["outer_fold"], e["inner_round"]): e for e in split["inner"]}
    return split, idx


def t_wave51_contract_e2e(tmp):
    """W5.1 生产契约 E2E：stage_meta 冻结 → 正式 Inner 预检 → 多窗口暂停恢复 → 576 Inner
    → 正式 Select → 正式 Outer 混合预检 → 24 Outer → 600-run 完整审计。

    **不绕过任何门禁**：`resume_preflight` / `assert_mode_entry` / `assert_formal_gpu_lock` /
    `assert_budget_lock` / `assert_stage_complete` / `single_writer_lock` / 状态机 全部走生产实现；
    仅把「资产与算力」替换为合成数据 + mock 权重/设备（真实/授权资产在 CPU 上不可用）。
    """
    import os as _os
    from types import SimpleNamespace as NS
    root = OB.OUT_ROOT
    if Path(root).exists():
        raise AssertionError(f"契约 E2E 要求干净树（拒绝污染既有正式目录）：{root}")
    sb = tmp / "w51_contract"
    sb.mkdir(parents=True, exist_ok=True)
    cache = sb / "imgcache.npy"
    np.save(cache, np.zeros((8, 224, 224, 3), dtype=np.uint8))
    saved_env = {k: _os.environ.get(k) for k in
                 ("EXP022_OB_CONFIG", "EXP022_OB_SANDBOX_ROOT", "EXP022_OB_IMG_CACHE",
                  "EXP022_OB_SIM_FORMAL_GPU", "EXP022_OB_SIM_CVD",
                  "EXP022_OB_GPU_IDENTITY_JSON")}
    for k in ("EXP022_OB_CONFIG", "EXP022_OB_GPU_IDENTITY_JSON", "EXP022_OB_IMG_CACHE"):
        _os.environ.pop(k, None)                             # W5.2-7.1：正式禁 env 覆盖缓存
    import stage1_v2 as _S1c
    o_s1_img = _S1c.IMG_CACHE
    _S1c.IMG_CACHE = str(cache)                              # 资产 mock：仅替换缓存路径
    _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(sb)          # 仅供 _check_root/沙箱白名单
    _os.environ["EXP022_OB_SIM_FORMAL_GPU"] = "1"
    _os.environ["EXP022_OB_SIM_CVD"] = "0"
    sd = _w51_contract_dataset()
    split, idx = _w51_contract_split(sd)
    o_load, o_split, o_prov = OB.load_dataset, OB.make_split_ob, OB.make_provider
    o_run, o_build, o_pred = OB.run_one, OB.build_model_ob, OB.predict_positions_ob
    o_wb, o_res = R.weight_binding, R.resolve_device
    model_cache = {}

    def _tiny(seed):
        if seed not in model_cache:
            model_cache[seed] = o_build("exp_001c", "cpu", "tiny", seed=int(seed),
                                        n_cls=N_CLS_CONTRACT)
        return model_cache[seed]

    def _build_patched(init, dev, backbone_kind="real", seed=0, n_cls=None, **kw):
        bb, heads, meta = _tiny(seed) if n_cls in (None, N_CLS_CONTRACT) else \
            o_build(init, "cpu", "tiny", seed=int(seed), n_cls=n_cls)
        return bb, heads, meta

    def _predict_patched(bb, heads, provider, positions, labels, device="cpu", bs=32):
        pos = np.asarray(positions, dtype=np.int64)
        idxv = (pos % len(labels)).astype(np.int64)
        return {"n": int(pos.size), "pred_index": idxv,
                "pred_real_ids": [int(labels[int(i)]) for i in idxv],
                "provider_aware": True, "augment": False}

    def _run_patched(base, **kw):
        dirs = kw["dirs"]
        ident = OB.canonical_run_identity(base)
        dev = [s for s in R.SOURCES if s != base["outer_fold"]]
        rnd = int(base.get("inner_round", -1))
        score = round(int(ident[:8], 16) % 1000 / 1000.0, 6)
        out = dict(base, status="ok", score=score, epochs_run=1, epochs_budget=1,
                   best_epoch=1, inner_val=(dev[rnd % len(dev)] if rnd >= 0 else None),
                   C_train_n=N_CLS_CONTRACT, C_eval_n=N_CLS_CONTRACT, C_eval=[],
                   n_train=int(split["outer"][base["outer_fold"]]["train_ids"].size),
                   n_val=0, curve=[{"epoch": 1, "score": score}],
                   split_version=R.SPLIT_VERSION, precision="fp32",
                   outer_guard={"forbidden_n": 1, "checked_batches": 2, "violations": 0,
                                "positions_by_stream": {"A": 8, "B": 8, "VAL": 0}},
                   resource={"actual_device": base["device"],
                             "peak_memory_source": "cpu_no_cuda"},
                   timing_breakdown={"wall_sec": 10.0})
        if kw.get("save_ckpt"):
            bb, heads, _m = _tiny(base["seed"])
            ck = Path(dirs["ckpt"]) / OB.artifact_ckpt_name(out)
            payload = _ck_payload(out, state=R._clone_state(bb, heads))
            info = R.save_ckpt(OB.guard_ob(ck, dirs["root"]), payload)
            out["ckpt"] = {"path": str(ck), "bytes": info["bytes"], "sha256": info["sha256"]}
            out["ckpt_path"], out["ckpt_sha256"] = out["ckpt"]["path"], out["ckpt"]["sha256"]
        return out

    def _ns(**kw):
        base = dict(cpu_ci_micro_slice=False, device="cuda:0", fixture="real",
                    backbone="real", limit=0, n_synth=0, n_train=0, n_val=0, bs=None,
                    patience=3, max_epochs=0, seed=42, fold="X", inner_val="G",
                    save_inner_ckpt=False, sandbox_root=None, window_id="",
                    window_deadline_ts=time.time() + 7200.0, window_max_sec=0.0,
                    window_buffer_sec=1800.0, cumulative_budget_sec=36000.0)
        base.update(kw)
        return NS(**base)

    R.weight_binding = lambda man, init: {"weight_name": "exp_001c",
                                          "weight_sha256": OB.EXP001C_SHA,
                                          "weight_path": "<mock>"}
    R.resolve_device = lambda d: "cuda:0"
    OB.load_dataset = lambda fixture="real", n_synth=0, seed=0: sd
    OB.make_split_ob = lambda sd_, fixture="real": (split, idx)
    OB.make_provider = lambda kind, sd_, seed=0: o_prov("synthetic", sd_, seed)
    OB.build_model_ob = _build_patched
    OB.predict_positions_ob = _predict_patched
    OB.run_one = _run_patched
    st1 = st2 = st3 = st4 = {}
    rc = {}
    try:
        dirs = OB.ensure_dirs(OB.ob_dirs(root))
        # ---- 「窗口 0」预置：3 条已完成 Inner + 1 个已闭环会话 ----
        # 作用：① 让 est 基线来自真实记录（而非 1035 s 缺省）；② 驱动 W5.2-T3 会话级计费。
        cfg_prod = OB.load_config()
        mode_prod = {"device": "cuda:0", "fixture": "real", "backbone": "real",
                     "max_epochs": 8, "patience": 3, "is_cpu_ci_micro": False,
                     "weight_sha256": OB.EXP001C_SHA, "weight_name": "exp_001c",
                     "bs": 32, "n_train": 0, "n_val": 0}
        sid_pw = "sess-w52-prewarm"
        t_pw = time.time() - 300.0
        OB.ledger_append(dirs, OB.EV_SESSION_START, session_id=sid_pw, stage="inner",
                         window_id="W52-PREWARM", session_start_ts=t_pw, ts=t_pw)
        for rr in [x for x in OB.enumerate_runs_ob(cfg_prod) if x["stage"] == "inner"][:3]:
            bpw = OB.record_base(cfg_prod, stage="inner", arm=rr["arm"], seed=rr["seed"],
                                 fold=rr["outer_fold"], rnd=rr["inner_round"],
                                 hyper=rr["hyperparams"], mode=mode_prod, device="cuda:0")
            uid_pw = OB.canonical_run_identity(bpw)[:24]
            att_pw = OB.new_attempt_id()
            OB.ledger_append(dirs, OB.EV_RUN_START, attempt_id=att_pw, run_uid=uid_pw,
                             run_identity=OB.canonical_run_identity(bpw),
                             session_id=sid_pw, stage="inner", ts=t_pw + 1)
            rec_pw = _run_patched(bpw, dirs=dirs, save_ckpt=False)
            OB.append_jsonl_durable(dirs["jsonl"], rec_pw)
            OB.ledger_append(dirs, OB.EV_RUN_COMMIT, attempt_id=att_pw, run_uid=uid_pw,
                             session_id=sid_pw, stage="inner", wall_sec=0.001, ts=t_pw + 2)
        OB.ledger_append(dirs, OB.EV_SESSION_END, session_id=sid_pw, stage="inner",
                         exit_kind="ok", session_wall_sec=60.0, ts=t_pw + 60)
        rc["inner_w1"] = OB.stage_inner(_ns(window_id="W51-1",
                                          cumulative_budget_sec=60.15))
        st1 = OB.read_stage_state(dirs)
        n_after_w1 = len([x for x in R.load_records(dirs["jsonl"])
                          if x.get("stage") == "inner"])
        rc["inner_w2"] = OB.stage_inner(_ns(window_id="W51-2", limit=0,
                                          cumulative_budget_sec=36000.0))
        st2 = OB.read_stage_state(dirs)
        n_inner = len([x for x in R.load_records(dirs["jsonl"]) if x.get("stage") == "inner"])
        rc["select"] = OB.stage_select(_ns(window_id="W51-S"))
        st3 = OB.read_stage_state(dirs)
        rc["outer"] = OB.stage_outer(_ns(window_id="W51-O"))
        st4 = OB.read_stage_state(dirs)
        rep_path = dirs["root"] / "audit_contract.json"
        rc["audit"] = OB.stage_isolation_audit(NS(prod_root=str(dirs["root"]),
                                                  fixture="synthetic", n_synth=0,
                                                  expected_device="cuda:0", cleanup=False,
                                                  overwrite_report=True,
                                                  report_out=str(rep_path)))
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        n_outer = len([x for x in R.load_records(dirs["jsonl"]) if x.get("stage") == "outer"])
        hist = OB.load_window_history(dirs)
        sel_doc = json.loads(Path(dirs["selection"]).read_text(encoding="utf-8"))
    finally:
        OB.load_dataset, OB.make_split_ob, OB.make_provider = o_load, o_split, o_prov
        OB.run_one, OB.build_model_ob, OB.predict_positions_ob = o_run, o_build, o_pred
        R.weight_binding, R.resolve_device = o_wb, o_res
        _S1c.IMG_CACHE = o_s1_img
        for k, v in saved_env.items():
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v
        if Path(root).exists():
            shutil.rmtree(root, ignore_errors=True)          # 契约 E2E 的自建目录，退出即清
    ok = (rc.get("inner_w1") == 0 and rc.get("inner_w2") == 0 and rc.get("select") == 0
          and rc.get("outer") == 0 and rc.get("audit") == 0
          and st1.get("state") == OB.S_PAUSED_CUMULATIVE
          and 1 <= n_after_w1 < 576
          and st2.get("state") == OB.S_INNER_COMPLETE and n_inner == 576
          and st3.get("state") == OB.S_INNER_COMPLETE
          and st4.get("state") == OB.S_OUTER_COMPLETE and n_outer == 24
          and rep.get("verdict") == "PASS" and rep["meta"]["mode"] == "full"
          and rep["checks"].get("all_record_artifacts_valid") is True
          and rep["checks"].get("full_identity_576_24") is True
          and rep["checks"].get("full_outer_hparams_match_selection") is True
          and rep["checks"].get("full_preds_rows_match_fold") is True
          and rep["counts"]["n_ok"] == 600 and len(sel_doc["selections"]) == 24
          and len(hist) == 3)
    rec("wave51_16_formal_production_contract_e2e", bool(ok),
        {"rc": rc, "state_w1": st1.get("state"), "n_inner_after_w1": n_after_w1,
         "state_w2": st2.get("state"), "n_inner": n_inner,
         "state_out": st4.get("state"), "n_outer": n_outer,
         "audit_verdict": (rep.get("verdict") if rc.get("audit") is not None else None),
         "audit_mode": rep.get("meta", {}).get("mode"),
         "n_ok": rep.get("counts", {}).get("n_ok"),
         "n_selection": len(sel_doc.get("selections") or {}),
         "window_entries": len(hist),
         "failed_checks": [k for k, v in (rep.get("checks") or {}).items() if not v][:6]})


def t_wave51(tmp):
    import os as _os
    old_cfg = _os.environ.pop("EXP022_OB_CONFIG", None)      # 用生产配置（576/24 矩阵）
    try:
        t_wave51_preflight(tmp)
        t_wave51_stage_meta_drift(tmp)
        t_wave51_recovery(tmp)
        t_wave51_ledger_budget(tmp)
        t_wave51_contract_e2e(tmp)
    finally:
        if old_cfg is None:
            _os.environ.pop("EXP022_OB_CONFIG", None)
        else:
            _os.environ["EXP022_OB_CONFIG"] = old_cfg


# =====================================================================================
# Wave 5.2：T1/T2/T3 + 7.1/7.2 故障注入专项测试（原 83 项全保留）
# =====================================================================================
def _w52_rewrite_records(jsonl, records):
    p = Path(jsonl)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def t_wave52_attempts(tmp):
    """W5.2-T1：同任务「失败 → 中断 → 成功」三次尝试，attempt_id 精确配对。"""
    dA = OB.ensure_dirs(OB.ob_dirs(tmp / "w52_att" / "runs_optionb"))
    base = _w51_base("inner", "e3_supcon", 42, "X", 0)
    ident = OB.canonical_run_identity(base)
    uid = ident[:24]
    sid = "sess-w52-t1"
    now = time.time()
    OB.ledger_append(dA, OB.EV_SESSION_START, session_id=sid, stage="inner",
                     window_id="W52-T1", session_start_ts=now - 120, ts=now - 120)
    a1 = OB.new_attempt_id()                                   # ① 失败
    OB.ledger_append(dA, OB.EV_RUN_START, attempt_id=a1, run_uid=uid, run_identity=ident,
                     session_id=sid, stage="inner", ts=now - 100)
    OB.ledger_append(dA, OB.EV_RUN_FAIL, attempt_id=a1, run_uid=uid, session_id=sid,
                     stage="inner", wall_sec=20.0)
    a2 = OB.new_attempt_id()                                   # ② 异常中断（未闭）
    OB.ledger_append(dA, OB.EV_RUN_START, attempt_id=a2, run_uid=uid, run_identity=ident,
                     session_id=sid, stage="inner", ts=now - 60)
    opens_before = [str(e.get("attempt_id")) for e in OB.ledger_open_run_starts(dA)]
    info = OB.recover_transactions(dA)                          # 恢复识别第 2 次未闭尝试
    opens_after = OB.ledger_open_run_starts(dA)
    a3 = OB.new_attempt_id()                                   # ③ 成功
    OB.ledger_append(dA, OB.EV_RUN_START, attempt_id=a3, run_uid=uid, run_identity=ident,
                     session_id=sid, stage="inner", ts=now - 5)
    recx = _w5b_fake_run_one(base, dirs=dA)
    OB.append_jsonl_durable(dA["jsonl"], recx)
    OB.ledger_append(dA, OB.EV_RUN_COMMIT, attempt_id=a3, run_uid=uid, session_id=sid,
                     stage="inner", wall_sec=float(recx["timing_breakdown"]["wall_sec"]))
    OB.ledger_append(dA, OB.EV_SESSION_END, session_id=sid, stage="inner",
                     exit_kind="ok", session_wall_sec=120.0, ts=now)
    ok_recs = [r for r in R.load_records(dA["jsonl"]) if r.get("status") == "ok"]
    run_used, has = OB.ledger_usage_sec(dA, est_sec=900.0)
    sess = OB.session_usage_sec(dA, now=now)
    rec("wave52_1_attempt_id_isolates_retry_interrupt_and_success",
        opens_before == [a2] and opens_after == [] and len(ok_recs) == 1
        and info["n_recovered_commit"] == 0 and has and run_used >= 70.0
        and abs(sess["used_sec"] - 120.0) < 1.0
        and len({r.get("run_identity") for r in ok_recs}) == 1,
        {"open_before": opens_before, "second_attempt_id_preserved": opens_before == [a2],
         "open_after": len(opens_after), "n_ok": len(ok_recs),
         "run_telemetry_sec": round(run_used, 3),
         "session_used_sec": round(sess["used_sec"], 3),
         "attempts": [a1, a2, a3]})


def t_wave52_durable_recovery(tmp):
    """W5.2-T2：已写 JSONL、未写 RUN_COMMIT ⇒ 恢复补记 commit、保留产物、不重训。"""
    dB = OB.ensure_dirs(OB.ob_dirs(tmp / "w52_t2" / "runs_optionb"))
    baseB = _w51_base("outer", "e3_supcon", 42, "X", -1,
                      hyper={"lr_head": 1e-3, "tau": 1.0, "from_inner_selection": True})
    baseB["best_epoch"] = 1
    identB = OB.canonical_run_identity(baseB)
    uidB = identB[:24]
    attB = OB.new_attempt_id()
    sidB = "sess-w52-t2"
    OB.ledger_append(dB, OB.EV_SESSION_START, session_id=sidB, stage="outer",
                     session_start_ts=time.time() - 60)
    recB = _w5b_fake_run_one(baseB, dirs=dB)
    OB.ledger_append(dB, OB.EV_RUN_START, attempt_id=attB, run_uid=uidB, run_identity=identB,
                     session_id=sidB, stage="outer", ckpt_path=recB["ckpt_path"],
                     preds_path=recB["pred_path"])
    OB.append_jsonl_durable(dB["jsonl"], recB)                    # 崩溃点：JSONL 已落，无 COMMIT
    ck_sha_before = R.sha256_file(Path(recB["ckpt_path"]))
    pr_sha_before = R.sha256_file(Path(recB["pred_path"]))
    info = OB.recover_transactions(dB)
    ck_sha_after = R.sha256_file(Path(recB["ckpt_path"]))
    pr_sha_after = R.sha256_file(Path(recB["pred_path"]))
    qdir = Path(dB["root"]) / "quarantine"
    q_files = sorted(x.name for x in qdir.glob("*")) if qdir.is_dir() else []
    v = OB.verify_record_artifacts(dict(recB), dB["root"])
    # ---- ② 负测：成功记录存在但产物缺失 ⇒ Fail-Closed 保留现场 ----
    dC = OB.ensure_dirs(OB.ob_dirs(tmp / "w52_t2_neg" / "runs_optionb"))
    baseC = dict(baseB, arm="e3_nocontrast")
    identC = OB.canonical_run_identity(baseC)
    attC = OB.new_attempt_id()
    recC = _w5b_fake_run_one(baseC, dirs=dC)
    OB.ledger_append(dC, OB.EV_RUN_START, attempt_id=attC, run_uid=identC[:24],
                     run_identity=identC, session_id="sess-w52-t2n", stage="outer",
                     ckpt_path=recC["ckpt_path"], preds_path=recC["pred_path"])
    OB.append_jsonl_durable(dC["jsonl"], recC)
    Path(recC["ckpt_path"]).unlink()                              # 人为制造「产物缺失」
    fail_closed = False
    try:
        OB.recover_transactions(dC)
    except OB.OptionBError as e:
        fail_closed = "保留现场" in str(e) or "产物缺失" in str(e)
    qdir_c = Path(dC["root"]) / "quarantine"
    q_files_c = sorted(x.name for x in qdir_c.glob("*")) if qdir_c.is_dir() else []
    preds_kept = Path(recC["pred_path"]).is_file()
    rec("wave52_2_durable_jsonl_recovered_commit_no_retrain",
        info["n_recovered_commit"] == 1 and info["recovered_commits"][0]["retrained"] is False
        and ck_sha_before == ck_sha_after and pr_sha_before == pr_sha_after
        and not q_files and v["ok"] and len(R.load_records(dB["jsonl"])) == 1
        and not OB.ledger_open_run_starts(dB)
        and fail_closed and not q_files_c and preds_kept,
        {"n_recovered_commit": info["n_recovered_commit"],
         "retrained": info["recovered_commits"][0]["retrained"] if info["recovered_commits"] else None,
         "ckpt_sha_stable": ck_sha_before == ck_sha_after,
         "preds_sha_stable": pr_sha_before == pr_sha_after,
         "quarantined": q_files, "rerun_vs_kept_ok": v["ok"],
         "missing_artifact_fail_closed": fail_closed,
         "neg_quarantined": q_files_c, "neg_preds_kept": preds_kept})


def t_wave52_session_billing(tmp):
    """W5.2-T3：会话级累计计费（已闭环 + 当前会话；无 1350 s 截断；无可信心跳 ⇒ Fail-Closed）。"""
    import os as _os
    now = time.time()
    dS = OB.ensure_dirs(OB.ob_dirs(tmp / "w52_sess" / "runs_optionb"))
    sid1 = "sess-w52-closed"
    OB.ledger_append(dS, OB.EV_SESSION_START, session_id=sid1, stage="inner",
                     session_start_ts=now - 5000, ts=now - 5000)
    OB.ledger_append(dS, OB.EV_RUN_START, attempt_id="att-s1", session_id=sid1,
                     stage="inner", ts=now - 4000)
    OB.ledger_append(dS, OB.EV_RUN_FAIL, attempt_id="att-s1", session_id=sid1,
                     stage="inner", wall_sec=120.0, ts=now - 3900)
    OB.ledger_append(dS, OB.EV_SESSION_END, session_id=sid1, stage="inner",
                     exit_kind="ok", session_wall_sec=3600.0, ts=now - 1400)
    sid2 = "sess-w52-current"
    OB.ledger_append(dS, OB.EV_SESSION_START, session_id=sid2, stage="inner",
                     session_start_ts=now - 100, ts=now - 100)
    old_active = dict(OB._ACTIVE_SESSION)
    OB._ACTIVE_SESSION.update({"session_id": sid2, "start_ts": now - 100, "stage": "inner"})
    try:
        info1 = OB.session_usage_sec(dS, est_sec=900.0, now=now)
        used1 = OB.cumulative_used_sec([], dS)
        # 旧未闭环会话：有可信心跳 ⇒ 按「心跳-开始 + 估计」保守核定，**不受 1350 s 截断**
        sid3 = "sess-w52-legacy"
        OB.ledger_append(dS, OB.EV_SESSION_START, session_id=sid3, stage="inner",
                         session_start_ts=now - 9000, ts=now - 9000)
        OB.ledger_append(dS, OB.EV_RUN_COMMIT, attempt_id="att-s3", session_id=sid3,
                         stage="inner", wall_sec=1.0, ts=now - 3000)
        info2 = OB.session_usage_sec(dS, est_sec=900.0, now=now)
    finally:
        OB._ACTIVE_SESSION.update(old_active)
    legacy = [d for d in info2["adjudicated"] if d["session_id"] == sid3]
    legacy_sec = float(legacy[0]["wall_sec"]) if legacy else 0.0
    # 无可信心跳的旧会话 ⇒ BudgetUncertainError（Fail-Closed）
    dU = OB.ensure_dirs(OB.ob_dirs(tmp / "w52_sess_uncertain" / "runs_optionb"))
    sid4 = "sess-w52-noheartbeat"
    OB.ledger_append(dU, OB.EV_SESSION_START, session_id=sid4, stage="inner",
                     session_start_ts=now - 4000, ts=now - 4000)
    uncertain = False
    try:
        OB.session_usage_sec(dU, est_sec=900.0, now=now)
    except OB.BudgetUncertainError:
        uncertain = True
    old_sb = _os.environ.get("EXP022_OB_SANDBOX_ROOT")
    _os.environ["EXP022_OB_SANDBOX_ROOT"] = str(dU["root"])
    try:
        paused_rc = OB.stage_inner(_w5b_ns(limit=0, window_id="W52-U",
                                          cumulative_budget_sec=306000.0))
    finally:
        if old_sb is None:
            _os.environ.pop("EXP022_OB_SANDBOX_ROOT", None)
        else:
            _os.environ["EXP022_OB_SANDBOX_ROOT"] = old_sb
    st_doc = OB.read_stage_state(dU) if OB.state_path(dU).exists() else {}
    rec("wave52_3_session_level_billing_no_1350_cap",
        abs(info1["used_sec"] - 3700.0) < 1.0 and abs(used1 - 3700.0) < 1.0
        and info1["n_closed"] == 1 and info1["n_current"] == 1
        and legacy_sec > 1350.0 and abs(legacy_sec - min(6000.0 + 900.0, 9000.0)) < 1.0
        and uncertain and paused_rc == 0
        and str(st_doc.get("state")) == OB.S_PAUSED_CUMULATIVE
        and str(st_doc.get("stop_reason")) == "cumulative_budget_uncertain",
        {"closed_plus_current": round(info1["used_sec"], 3),
         "cumulative_used_sec": round(used1, 3),
         "legacy_adjudicated_sec": round(legacy_sec, 3),
         "no_1350_cap": legacy_sec > 1350.0, "uncertain_raises": uncertain,
         "stage_pause_rc": paused_rc, "stage_state": st_doc.get("state"),
         "stage_stop_reason": st_doc.get("stop_reason")})


def t_wave52_asset_and_protocol_gate(tmp):
    """W5.2-7.1 / 7.2：正式禁 env 覆盖缓存 + 独立只读资产预检 + 记录级协议/权重负测。"""
    import os as _os
    import subprocess
    # ---- 7.1a：正式模式设 EXP022_OB_IMG_CACHE ⇒ 拒绝 ----
    fake = tmp / "w52_fake_cache.npy"
    np.save(fake, np.zeros((2, 224, 224, 3), dtype=np.uint8))
    old_env = _os.environ.get("EXP022_OB_IMG_CACHE")
    _os.environ["EXP022_OB_IMG_CACHE"] = str(fake)
    try:
        env_rejected = False
        try:
            OB.assert_formal_asset_lock()
        except OB.OptionBError as e:
            env_rejected = "禁止 EXP022_OB_IMG_CACHE" in str(e)
        try:
            import exp022_optionb_asset_preflight as AP
        except Exception:                                              # noqa: BLE001
            AP = None
        ap_rejected = False
        if AP is not None:
            pth, src, why = AP.resolve_img_cache(False)
            ap_rejected = pth is None and "禁止 EXP022_OB_IMG_CACHE" in why
            pth2, src2, _w2 = AP.resolve_img_cache(True)
            ci_ok = pth2 is not None and str(pth2) == str(fake)
        else:
            ci_ok = False
        # 独立只读预检 CLI（--cpu-ci：允许合成缓存；只哈希文件字节）
        out_json = tmp / "w52_asset_preflight.json"
        p = subprocess.run([sys.executable, "exp022_optionb_asset_preflight.py", "--cpu-ci",
                            "--json", str(out_json), "--no-full-sha256"],
                           cwd=str(HERE), capture_output=True, text=True, timeout=300)
        ap_doc = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
        small = tmp / "w52_hash_probe.bin"
        small.write_bytes(b"exp022-w52")
        sha_ok = (AP is not None and AP.file_sha256(small)
                  == __import__("hashlib").sha256(b"exp022-w52").hexdigest())
    finally:
        if old_env is None:
            _os.environ.pop("EXP022_OB_IMG_CACHE", None)
        else:
            _os.environ["EXP022_OB_IMG_CACHE"] = old_env
    formal_ok = False
    formal_err = ""
    try:
        info = OB.assert_formal_asset_lock()
        formal_ok = bool(info.get("img_cache_bytes")) and bool(info.get("split_manifest"))
    except OB.OptionBError as e:
        formal_err = str(e)[:160]
    # ---- 7.2：记录级协议/权重负测（resume_preflight + load_done_ob 均须报错）----
    mode = {"device": "cuda:0", "fixture": "real", "backbone": "real", "max_epochs": 8,
            "patience": 3, "is_cpu_ci_micro": False, "weight_sha256": OB.EXP001C_SHA,
            "bs": 32, "n_train": 0, "n_val": 0}
    dP, cfgP, _o = _w51_pf_dir(tmp, "w52_pf_proto", n_outer=0)
    recs = R.load_records(dP["jsonl"])
    proto_recs = json.loads(json.dumps(recs))
    proto_recs[0]["protocol_hash"] = "deadbeef"
    _w52_rewrite_records(dP["jsonl"], proto_recs)
    proto_reject = done_reject = False
    try:
        OB.resume_preflight(dP, cfgP, mode, "outer")
    except OB.OptionBError as e:
        proto_reject = "protocol_hash" in str(e)
    try:
        OB.load_done_ob(dP["jsonl"], dP["root"], expect=OB.expect_from_mode(mode))
    except OB.OptionBError as e:
        done_reject = "protocol_hash" in str(e)
    dW, cfgW, _o2 = _w51_pf_dir(tmp, "w52_pf_weight", n_outer=0)
    wrecs = json.loads(json.dumps(R.load_records(dW["jsonl"])))
    wrecs[1]["weight_sha256"] = "c" * 64
    _w52_rewrite_records(dW["jsonl"], wrecs)
    weight_reject = False
    try:
        OB.resume_preflight(dW, cfgW, mode, "outer")
    except OB.OptionBError as e:
        weight_reject = "权重 SHA256" in str(e) or "weight_sha256" in str(e)
    rec("wave52_4_formal_imgcache_lock_and_record_consistency_gate",
        env_rejected and ap_rejected and ci_ok and sha_ok and p.returncode == 0
        and ap_doc.get("verdict") == "PASS" and formal_ok
        and proto_reject and done_reject and weight_reject,
        {"env_override_rejected": env_rejected, "asset_preflight_env_rejected": ap_rejected,
         "cpu_ci_env_allowed": ci_ok, "full_file_sha256_helper_ok": sha_ok,
         "asset_preflight_rc": p.returncode, "asset_preflight_verdict": ap_doc.get("verdict"),
         "formal_asset_lock": formal_ok, "formal_err": formal_err,
         "protocol_rejected_by_preflight": proto_reject,
         "protocol_rejected_by_load_done": done_reject,
         "weight_rejected": weight_reject})


def t_wave52(tmp):
    import os as _os
    old_cfg = _os.environ.pop("EXP022_OB_CONFIG", None)      # 生产配置（576/24 矩阵）
    try:
        t_wave52_attempts(tmp)
        t_wave52_durable_recovery(tmp)
        t_wave52_session_billing(tmp)
        t_wave52_asset_and_protocol_gate(tmp)
    finally:
        if old_cfg is None:
            _os.environ.pop("EXP022_OB_CONFIG", None)
        else:
            _os.environ["EXP022_OB_CONFIG"] = old_cfg


def main() -> int:
    import tempfile
    print("=== EXP022 Option B 生产级纯合成 CPU 单测 ===", flush=True)
    torch.set_num_threads(4)
    assert torch.cuda.is_available() is False
    res["meta"]["cuda_available"] = False
    orig = PA.load_real_u8
    def _boom(*a, **k):
        raise AssertionError("测试禁止调用 PA.load_real_u8（真实图像缓存）")
    PA.load_real_u8 = _boom
    try:
        tmp = HERE / "_ob_ut"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        os.environ["EXP022_OB_SANDBOX_ROOT"] = str(tmp)      # 测试沙箱统一白名单
        t_math(); t_dual_match(); t_group(); t_build_interface()
        t_inner_and_matrix(); t_outer(tmp); t_resume(tmp); t_smoke_lock(); t_paths()
        t_stream_isolation(); t_provider(); t_wave1(); t_wave2(tmp); t_wave3(tmp); t_wave3b(tmp); t_wave3c(tmp); t_wave3d(tmp)
        t_wave41(tmp)
        t_wave5b(tmp)
        t_wave51(tmp)
        t_wave52(tmp)
    finally:
        PA.load_real_u8 = orig
        shutil.rmtree(HERE / "_ob_ut", ignore_errors=True)
    res["meta"]["real_image_reads"] = OB.REAL_READ_COUNTER["calls"]
    res["meta"]["gpu_bytes"] = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    res["verdict"] = "PASS" if nok == n and res["meta"]["real_image_reads"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | real_image_reads={res['meta']['real_image_reads']} "
          f"| gpu_bytes={res['meta']['gpu_bytes']}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:300])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
