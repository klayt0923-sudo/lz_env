#!/usr/bin/env python3
"""Batch 2 P1 纯 CPU 校验（CUDA_VISIBLE_DEVICES=""）：dry-run 矩阵 + 合成 E2E + guard + resume + 严格 JSON。"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="p1_cpu_test_"))
os.environ["EXP022_P1_ROOT"] = str(TMP)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import exp022_b2_p1_runner as RN  # noqa: E402

RESULTS = {}


def rec(key, ok, detail):
    RESULTS[key] = {"ok": bool(ok), "detail": detail}
    print(("  [PASS] " if ok else "  [FAIL] ") + key + " -> " + json.dumps(detail, ensure_ascii=False)[:300])


def tiny_hook():
    def factory(method, dev):
        bb = RN.TinyBackbone(768)
        head = RN.Head(768, 118).to(dev)
        info = {"init": "tiny_test", "backbone": "tiny_test", "params_backbone_total":
                int(sum(p.numel() for p in bb.parameters())),
                "params_head": int(sum(p.numel() for p in head.parameters())),
                "params_trainable": int(sum(p.numel() for p in bb.parameters())
                                        + sum(p.numel() for p in head.parameters())),
                "lora_trainable_params": None, "full_sft": False,
                "norm_mean": [0.485, 0.456, 0.406], "norm_std": [0.229, 0.224, 0.225],
                "pool": "tiny", "feat_dim": 768, "clip_512_proj": False, "clip_family": False}
        for p in bb.parameters():
            p.requires_grad_(True)
        return bb, head, info, ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    return factory


def u8_hook(seed=0):
    st = {"rng": np.random.default_rng(seed)}

    def h(positions):
        n = len(positions)
        return torch.from_numpy(st["rng"].integers(0, 256, size=(n, 224, 224), dtype=np.uint8))
    return h


def fake_data(n_per_fold=24, n_val=8, n_outer=6):
    sd = dict(RN.S1.load_split_raw())
    labels = np.asarray(sd["labels"]).astype(np.int64)
    n_cls = len(labels)
    rng = np.random.default_rng(7)
    n = n_per_fold * 4 + n_val * 4 + n_outer * 4
    qy = labels[rng.integers(0, n_cls, size=n)]
    fo = np.array(["X", "G", "H", "L"][:1] * n, dtype=object)
    for i in range(n):
        fo[i] = ["X", "G", "H", "L"][i % 4]
    inner_idx = {}
    outer = {}
    base = 0
    for f in ["X", "G", "H", "L"]:
        tr = list(range(base, base + n_per_fold)); base += n_per_fold
        va = list(range(base, base + n_val)); base += n_val
        te = list(range(base, base + n_outer)); base += n_outer
        outer[f] = {"train_ids": tr + va, "outer_ids": te}
        for r in range(3):
            inner_idx[(f, r)] = {"train_ids": tr, "val_ids": va, "C_eval": labels.tolist()[:20],
                                 "inner_val": ["G", "H", "L"][r]}
    buckets = {"head": labels.tolist()[:40], "medium": labels.tolist()[40:80], "tail": labels.tolist()[80:]}
    class D:
        pass
    d = D()
    d.qy = qy; d.fo = fo; d.labels = labels; d.buckets = buckets
    d.inner_idx = inner_idx; d.outer = outer; d.n_cls = n_cls
    d.c_eval = lambda fold, rnd: inner_idx[(str(fold), int(rnd))]["C_eval"]
    return d



# --------------------------------------------------------------------------- #
# 新增：p1_v2_fixed 热修复回归（种子顺序 / 选参防绕过 / Batch1 分层选参 / OOM 奇微批 / Summary 严检 / Smoke 隔离）
# --------------------------------------------------------------------------- #
def _mk_inner(method, seed, fold, combo, rnd, score, curve=None, status="ok", ev=None):
    ev = RN.EXEC_VERSION if ev is None else ev
    return {"method": method, "stage": "inner", "seed": int(seed), "outer_fold": fold,
            "inner_round": int(rnd), "combo": combo, "hyperparams": combo, "status": status,
            "exec_version": ev, "score": float(score),
            "curve": curve or [{"epoch": 1, "score": float(score)}], "rkey": f"k_{seed}_{fold}_{rnd}_{id(combo)}"}


def _full_inner_recs(method, pairs, seed=42, fold="X"):
    recs = []
    for combo, sc in pairs:
        for rnd in range(3):
            recs.append(_mk_inner(method, seed, fold, combo, rnd, sc))
    return recs


def test_seed_order():
    RN._MODEL_HOOK = None; RN._U8_HOOK = None; RN._DATA_HOOK = None
    import gc
    def build(seed):
        m, h, inf, norm = RN.build_model("dinov2_std_lora_ce", "cpu", seed=seed)
        out = (inf.get("init_lora_sha256"), inf.get("init_head_sha256"))
        del m, h; gc.collect()
        return out
    torch.manual_seed(12345); torch.randn(1000)
    a = build(42)
    torch.manual_seed(777); torch.randn(5000); torch.rand(333)
    b = build(42)
    torch.manual_seed(1); torch.rand(9999)
    c = build(42)
    d = build(43)
    ok = (a[0] is not None and a == b == c and d[0] != a[0] and d[1] != a[1])
    rec("t7_seed_order_reproducible_hashes", ok,
        {"seed42_calls_equal": a == b == c, "seed43_differs": d != a,
         "lora_sha_head8": (a[0] or "")[:8], "head_sha_head8": (a[1] or "")[:8]})


def test_selection_guards():
    method = "dinov2_std_lora_ce"
    grid = RN.BY[method][4]
    good = _full_inner_recs(method, [(c, 0.6 + 0.01 * i) for i, c in enumerate(grid)])
    sel = RN.select_group(method, good, 42, "X")
    ok0 = sel["combo"] == grid[-1] and sel["best_epoch"] == 1 and "joint_argmax_diagnostic" in sel
    # 1) missing candidate
    r1 = [r for r in good if RN._combo_key(r["combo"]) == RN._combo_key(grid[0])]
    e1 = None
    try:
        RN.select_group(method, r1, 42, "X")
    except RN.SelectionError as e:
        e1 = str(e)
    # 2) duplicate round
    r2 = list(good) + [dict(good[0], inner_round=0)]
    e2 = None
    try:
        RN.select_group(method, r2, 42, "X")
    except RN.SelectionError as e:
        e2 = str(e)
    # 3) failed record
    r3 = [dict(r) for r in good]; r3[0]["status"] = "fail"
    e3 = None
    try:
        RN.select_group(method, r3, 42, "X")
    except RN.SelectionError as e:
        e3 = str(e)
    # 4) old exec_version
    r4 = [dict(r, exec_version="p1_v1_old") for r in good]
    e4 = None
    try:
        RN.select_group(method, r4, 42, "X")
    except RN.SelectionError as e:
        e4 = str(e)
    rec("t8_selection_rejects_missing_dup_fail_oldver",
        ok0 and "MISSING_CANDIDATE" in (e1 or "") and "BAD_ROUNDS" in (e2 or "")
        and ("MISSING_CANDIDATE" in (e3 or "") or "BAD_ROUNDS" in (e3 or ""))
        and "OLD_VERSION_RECORDS" in (e4 or ""),
        {"valid_ok": ok0, "missing": (e1 or "")[:60], "dup": (e2 or "")[:60],
         "fail": (e3 or "")[:60], "oldver": (e4 or "")[:60]})
    # 5) tampered selection cache → Fail-Closed
    old_jsonl = RN.JSONL; old_sel = RN.SEL
    try:
        RN.JSONL = TMP / "sel_test_runs.jsonl"
        recs_all = []
        for seed in RN.SEEDS:
            for fold in RN.FOLDS:
                recs_all += _full_inner_recs(method, [(c, 0.6 + 0.01 * i) for i, c in enumerate(grid)],
                                             seed=seed, fold=fold)
        RN.SEL = TMP / "sel_test.json"
        if RN.SEL.exists():
            RN.SEL.unlink()
        groups_ok = RN.verify_or_write_selection(method, recs_all)
        doc = json.loads(RN.SEL.read_text(encoding="utf-8"))
        g = doc[method]["groups"]
        first_k = next(iter(g))
        tampered = dict(g[first_k])
        tampered["combo"] = {"lr_head": 0.777}
        tampered["best_epoch"] = 99
        g[first_k] = tampered
        RN.jdump(doc, RN.SEL)
        e5 = None
        try:
            RN.verify_or_write_selection(method, recs_all)
        except RN.SelectionError as e:
            e5 = str(e)
        rec("t9_selection_cache_tamper_fail_closed", "SELECTION_CACHE_TAMPER" in (e5 or "") and len(groups_ok) == 12,
            {"groups": len(groups_ok), "tamper_msg": (e5 or "")[:70]})
    finally:
        RN.JSONL = old_jsonl; RN.SEL = old_sel


def test_batch1_hierarchical():
    method = "dinov2_std_lora_bs"
    # 8 combos: tau0 0.60/0.60 ; tau0.5 0.70/0.72 ; tau1.0 0.60/0.80 ; tau1.5 0.60/0.60
    sc = {
        RN._combo_key({"lr_head": 5e-4, "tau": 0.0}): 0.60,
        RN._combo_key({"lr_head": 1e-3, "tau": 0.0}): 0.60,
        RN._combo_key({"lr_head": 5e-4, "tau": 0.5}): 0.70,
        RN._combo_key({"lr_head": 1e-3, "tau": 0.5}): 0.72,
        RN._combo_key({"lr_head": 5e-4, "tau": 1.0}): 0.60,
        RN._combo_key({"lr_head": 1e-3, "tau": 1.0}): 0.80,
        RN._combo_key({"lr_head": 5e-4, "tau": 1.5}): 0.60,
        RN._combo_key({"lr_head": 1e-3, "tau": 1.5}): 0.60,
    }
    recs = []
    for ck, s in sc.items():
        combo = json.loads(ck)
        for rnd in range(3):
            curve = [{"epoch": 1, "score": s}, {"epoch": 2, "score": s}, {"epoch": 3, "score": s + (0.01 if combo["tau"] == 0.5 else 0.0)}]
            recs.append(_mk_inner(method, 42, "X", combo, rnd, s, curve=curve))
    sel = RN.select_group(method, recs, 42, "X")
    diag = sel["joint_argmax_diagnostic"]
    ok = (sel["combo"] == {"lr_head": 1e-3, "tau": 0.5}
          and diag.get("tau_star") == 0.5
          and diag.get("joint_best_combo") == {"lr_head": 1e-3, "tau": 1.0}
          and diag.get("hierarchical_equals_joint") is False
          and sel["best_epoch"] == 3)
    rec("t10_batch1_hierarchical_tau_then_lr_then_epoch", ok,
        {"combo": sel["combo"], "best_epoch": sel["best_epoch"], "tau_star": diag.get("tau_star"),
         "joint_best": diag.get("joint_best_combo"), "equals_joint": diag.get("hierarchical_equals_joint")})


class _CountAdamW(torch.optim.AdamW):
    steps = 0
    def step(self, *a, **k):
        _CountAdamW.steps += 1
        return super().step(*a, **k)


def test_accum_and_warmup():
    RN._MODEL_HOOK = tiny_hook(); RN._U8_HOOK = u8_hook(31); RN._DATA_HOOK = None
    D = fake_data()
    RN._RM_LABELS = [int(x) for x in D.labels.tolist()]
    bb, head, info, norm = RN._MODEL_HOOK("dinov2_std_lora_ce", "cpu")
    for p in bb.parameters():
        p.requires_grad_(True)
    tr = np.asarray(D.inner_idx[("X", 0)]["train_ids"][:5], dtype=np.int64)     # 5 样本
    old_adam = torch.optim.AdamW
    torch.optim.AdamW = _CountAdamW
    _CountAdamW.steps = 0
    try:
        res = RN.train_run("dinov2_std_lora_ce", bb, head, tr, None, D, "cpu", 42, 1,
                           {"lr_head": 1e-3}, norm, micro_bs=2, accum=2)
        steps1 = _CountAdamW.steps
        grads_cleared = all(p.grad is None for p in list(bb.parameters()) + list(head.parameters()))
        # warmup 5% 校验：tr=20, micro_bs=2, accum=1 → n_steps_ep=10, epochs=10 → total=100, warm=5
        tr2 = np.asarray(D.inner_idx[("X", 0)]["train_ids"][:20], dtype=np.int64)
        _CountAdamW.steps = 0
        res2 = RN.train_run("dinov2_std_lora_ce", bb, head, tr2, None, D, "cpu", 42, 10,
                            {"lr_head": 1e-3}, norm, micro_bs=2, accum=1)
        steps2 = _CountAdamW.steps
    finally:
        torch.optim.AdamW = old_adam
    ok = (steps1 == 2 and grads_cleared and res["n_steps_ep"] == 2
          and res["warmup_steps"] == 1 and res["total_steps"] == 2
          and res2["total_steps"] == 100 and res2["warmup_steps"] == 5 and steps2 == 100)
    rec("t11_oom_odd_microbatch_and_warmup_5pct", ok,
        {"micro_batches": 3, "accum": 2, "adam_steps": steps1, "expected_steps": 2,
         "grads_cleared": grads_cleared, "warmup2": res2["warmup_steps"], "total2": res2["total_steps"],
         "steps2": steps2})


def test_summary_strict():
    D = RN.Data()                       # 真实冻结 split/labels（不读图像缓存）
    method = "dinov2_std_lora_ce"
    grid = RN.BY[method][4]
    n_combo = len(grid)
    tmpdir = TMP / "sumtest"; tmpdir.mkdir(parents=True, exist_ok=True)
    preds_dir = tmpdir / "preds"; preds_dir.mkdir(parents=True, exist_ok=True)

    def make_doc(pairstr):
        old_jsonl, old_preds = RN.JSONL, RN.PREDS
        recs = []
        # inner 记录（精确数量）
        for seed in RN.SEEDS:
            for fold in RN.FOLDS:
                for rnd in range(3):
                    for combo in grid:
                        recs.append({"method": method, "stage": "inner", "seed": seed, "outer_fold": fold,
                                     "inner_round": rnd, "combo": combo, "status": "ok",
                                     "exec_version": RN.EXEC_VERSION, "score": 1.0,
                                     "rkey": RN.run_key(method, "inner", seed, fold, rnd, combo, 8, "cpu")})
        files = []
        for seed in RN.SEEDS:
            for fold in RN.FOLDS:
                te = np.asarray([int(x) for x in D.outer[fold]["outer_ids"]], dtype=np.int64)
                path = preds_dir / f"p1_{method}_s{seed}_{fold}.tsv"
                lines = ["pos\tpred_index\tpred_real_id\ttrue_real_id"]
                idx_map = {int(c): i for i, c in enumerate(D.labels.tolist())}
                for p in te:
                    true_real = int(D.qy[p]); pidx = idx_map[true_real]
                    lines.append(f"{int(p)}\t{pidx}\t{true_real}\t{true_real}")
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                rec = {"method": method, "stage": "outer", "seed": seed, "outer_fold": fold,
                       "inner_round": -1, "combo": grid[0], "status": "ok",
                       "exec_version": RN.EXEC_VERSION,
                       "preds": {"path": str(path), "n": int(len(te)), "sha256": RN.sha_file(path)},
                       "model_info": {"params_trainable": 1, "params_backbone_total": 1, "params_head": 1},
                       "resource": {"max_memory_allocated_bytes": 0}, "infer_ms_per_img": 1.0,
                       "wall_sec": 1.0,
                       "rkey": RN.run_key(method, "outer", seed, fold, -1, grid[0], 1, "cpu")}
                recs.append(rec)
                files.append(path)
        if pairstr == "dup_pair":
            recs[-1]["seed"] = recs[-2]["seed"]; recs[-1]["outer_fold"] = recs[-2]["outer_fold"]
        if pairstr == "missing_inner":
            for i, r in enumerate(recs):
                if r["stage"] == "inner":
                    del recs[i]; break
        if pairstr == "trunc_pred":
            p = files[0]; ls = p.read_text(encoding="utf-8").splitlines(); p.write_text("\n".join(ls[:-1]) + "\n", encoding="utf-8")
        if pairstr == "sha_tamper":
            for r in recs:
                if r["stage"] == "outer":
                    r["preds"]["sha256"] = "0" * 64; break
        if pairstr == "label_tamper":
            p = files[0]; ls = p.read_text(encoding="utf-8").splitlines()
            c = ls[1].split("\t"); c[1] = str((int(c[1]) + 1) % 118); ls[1] = "\t".join(c)
            p.write_text("\n".join(ls) + "\n", encoding="utf-8")
            # 同时更新记录的 sha 以隔离"映射一致性"检查
            for r in recs:
                if r["stage"] == "outer" and r["preds"]["path"] == str(p):
                    r["preds"]["sha256"] = RN.sha_file(p)
        RN.JSONL = tmpdir / f"runs_{pairstr}.jsonl"
        RN.JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        try:
            s = RN.summary(method, D)
        finally:
            RN.JSONL, RN.PREDS = old_jsonl, old_preds
        return s
    good = make_doc("good")
    bads = {k: make_doc(k) for k in ("dup_pair", "missing_inner", "trunc_pred", "sha_tamper", "label_tamper")}
    ok = (good.get("complete") is True and good.get("n_outer") == 12 and good.get("n_inner") == 4 * 3 * 3 * n_combo
          and all(v.get("complete") is False for v in bads.values()))
    rec("t12_summary_strict_completeness", ok,
        {"good_complete": good.get("complete"), "good_checks": good.get("checks"),
         "bad": {k: {"complete": v.get("complete"), "checks": {kk: vv for kk, vv in (v.get("checks") or {}).items() if not vv}}
                 for k, v in bads.items()}})


def test_smoke_isolation():
    RN._MODEL_HOOK = tiny_hook(); RN._DATA_HOOK = lambda: _SMOKE_D
    seen = set()
    def u_h(positions):
        seen.update(int(p) for p in positions)
        return u8_hook(51)(positions)
    RN._U8_HOOK = u_h
    D = _SMOKE_D
    RN._RM_LABELS = [int(x) for x in D.labels.tolist()]
    outer_ids = set(int(x) for x in D.outer["X"]["outer_ids"])
    c_eval_ref = D.c_eval("X", 0)
    calls = []
    orig_q = RN.R._score_block
    def wrap(pred, true, labels, buckets, c_eval=None):
        calls.append(c_eval)
        return orig_q(pred, true, labels, buckets, c_eval)
    RN.R._score_block = wrap
    out_json = TMP / "smoke_test.json"
    old_logs = RN.LOGS
    RN.LOGS = TMP
    try:
        # 只跑 1 个方法（scoped），避免 tiny 训练 6 次耗时
        old_methods = RN.METHODS
        RN.METHODS = ["dinov2_std_lora_ce"]
        rc = RN.smoke("cpu")
        RN.METHODS = old_methods
    finally:
        RN.R._score_block = orig_q
        RN.LOGS = old_logs
    sm = json.loads((TMP / "smoke_p1.json").read_text(encoding="utf-8"))
    c = (sm.get("configs") or {}).get("dinov2_std_lora_ce") or {}
    ok = (len(seen & outer_ids) == 0
          and int(c.get("guard_violations_probe", -1)) == 0
          and int(c.get("guard_checked_batches", 0)) > 0
          and c.get("c_eval_used") is True and c.get("outer_accessed") is False
          and len(calls) > 0 and all(x == c_eval_ref for x in calls))
    rec("t13_smoke_inner_val_only_real_guard_c_eval", ok,
        {"rc": rc, "outer_positions_seen": len(seen & outer_ids),
         "guard_violations": c.get("guard_violations_probe"),
         "guard_checked_batches": c.get("guard_checked_batches"),
         "c_eval_calls": len(calls), "c_eval_all_match": all(x == c_eval_ref for x in calls),
         "val_macro_f1": c.get("val_macro_f1")})


_SMOKE_D = None

def main():
    global _SMOKE_D
    print("== Batch 2 P1 CPU tests ==")
    _SMOKE_D = fake_data()
    # --- t1 dry-run matrix
    r = RN.dry_run_matrix()
    rec("t1_dry_run_matrix", r["ok"] and r["total_inner"] == 648 and r["total_outer"] == 72
        and r["n_runs"] == 720 and r["total_select_groups"] == 72,
        {k: r[k] for k in ("n_runs", "total_inner", "total_outer", "total_select_groups")})
    per = {k: (v["n_inner"], v["n_outer"], v["n_total"]) for k, v in r["per_config"].items()}
    rec("t1b_per_config_counts", per == {
        "dinov2_std_lora_ce": (72, 12, 84), "dinov2_std_lora_bs": (288, 12, 300),
        "convnext_base": (72, 12, 84), "swin_base": (72, 12, 84), "clip_vit_b16": (72, 12, 84),
        "dinov2_exp001c_full_ft": (72, 12, 84)}, per)
    # --- t2 synthetic E2E (tiny backbone + random u8) for dinov2_std_lora_ce
    RN._MODEL_HOOK = tiny_hook()
    RN._U8_HOOK = u8_hook(11)
    D = fake_data()
    RN._RM_LABELS = [int(x) for x in D.labels.tolist()]
    RN._DATA_HOOK = lambda: D
    old_seeds, old_folds = RN.SEEDS, RN.FOLDS
    RN.SEEDS, RN.FOLDS = [42], ["X"]
    rc = RN.run_method("dinov2_std_lora_ce", "cpu", 0.0, 0)
    recs = RN.load_recs()
    n_in = sum(1 for x in recs if x["stage"] == "inner")
    n_out = sum(1 for x in recs if x["stage"] == "outer")
    pred_files = sorted(Path(RN.PREDS).glob("p1_dinov2_std_lora_ce_*.tsv")) if Path(RN.PREDS).is_dir() else []
    rows_ok = True
    if len(pred_files) == 1:
        for p in pred_files:
            ls = p.read_text(encoding="utf-8").splitlines()
            rows_ok &= (ls[0] == "pos\tpred_index\tpred_real_id\ttrue_real_id" and len(ls) - 1 == 6)
    else:
        rows_ok = False
    rec("t2_e2e_inner_select_outer", rc == 0 and n_in == 6 and n_out == 1 and len(pred_files) == 1
        and rows_ok, {"rc": rc, "n_inner": n_in, "n_outer": n_out, "pred_files": len(pred_files),
                      "rows1x6": rows_ok})
    selok = RN.SEL.is_file() and len(json.loads(RN.SEL.read_text(encoding="utf-8"))
                                    .get("dinov2_std_lora_ce", {}).get("groups", {})) == 1
    rec("t2b_select_group", selok, {"selection_exists": RN.SEL.is_file()})
    s = RN.summary("dinov2_std_lora_ce", D)
    rec("t2c_summary", s.get("n_outer") == 1 and s.get("complete") is False,
        {"complete": s.get("complete"), "n_outer": s.get("n_outer")})
    # --- t3 resume（保持 scoped 作用域）: rerun -> no new records
    before = len(RN.load_recs())
    rc2 = RN.run_method("dinov2_std_lora_ce", "cpu", 0.0, 0)
    after = len(RN.load_recs())
    rec("t3_resume_skips_done", rc2 == 0 and after == before, {"before": before, "after": after})
    # --- t4 strict JSON: allow_nan=False + no NaN in records
    strict_ok = True
    for ln in RN.JSONL.read_text(encoding="utf-8").splitlines():
        if "NaN" in ln or "Infinity" in ln:
            strict_ok = False
        json.loads(ln)
    raised = False
    try:
        RN.jdump({"x": float("nan")}, TMP / "bad.json")
    except ValueError:
        raised = True
    rec("t4_strict_json", strict_ok and raised, {"no_nan_in_jsonl": strict_ok, "jdump_rejects_nan": raised})
    # --- t5 outer guard: inject outer test id into inner train -> RuntimeError
    D2 = fake_data()
    bad_id = int(D2.outer["X"]["outer_ids"][0])
    D2.inner_idx[("X", 0)]["train_ids"] = list(D2.inner_idx[("X", 0)]["train_ids"]) + [bad_id]
    RN._RM_LABELS = [int(x) for x in D2.labels.tolist()]
    g_raised = False
    try:
        RN.run_single("dinov2_std_lora_ce", "inner", 42, "X", 0,
                      RN.BY["dinov2_std_lora_ce"][4][0], D2, "cpu", 1)
    except RuntimeError as e:
        g_raised = "OUTER GUARD VIOLATION" in str(e)
    rec("t5_outer_guard_blocks_leak", g_raised, {"raised": g_raised})
    # --- t6 pending_plan respects done
    recs = RN.load_recs()
    pend = RN.pending_plan("dinov2_std_lora_ce", D, recs, device="cpu")
    rec("t6_pending_plan_empty_after_done", len(pend) == 0, {"pending_inner": len(pend)})
    RN._DATA_HOOK = None
    RN.SEEDS, RN.FOLDS = old_seeds, old_folds
    # --- 新增热修复回归 ---
    for fn in (test_selection_guards, test_batch1_hierarchical, test_accum_and_warmup,
               test_summary_strict, test_smoke_isolation, test_seed_order):
        try:
            fn()
        except Exception as e:                                        # noqa: BLE001
            import traceback; traceback.print_exc()
            rec("t_" + fn.__name__ + "_EXC", False, {"error": repr(e)[:200]})
    # --- t7 cleanup
    shutil.rmtree(TMP, ignore_errors=True)
    allok = all(v["ok"] for v in RESULTS.values())
    out = {"suite": "b2_p1_cpu_tests", "n_checks": len(RESULTS), "n_pass": sum(1 for v in RESULTS.values() if v["ok"]),
           "all_pass": allok, "results": RESULTS}
    outdir = HERE / "logs"
    outdir.mkdir(exist_ok=True)
    (outdir / "cpu_tests_p1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                                             encoding="utf-8")
    print(f"\n{out['n_pass']}/{out['n_checks']} PASS | VERDICT={'PASS' if allok else 'FAIL'}")
    return 0 if allok else 2


if __name__ == "__main__":
    raise SystemExit(main())
