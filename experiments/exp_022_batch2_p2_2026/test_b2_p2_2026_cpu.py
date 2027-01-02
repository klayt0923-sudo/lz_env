#!/usr/bin/env python3
"""P2-2026 纯 CPU 全量回归（微型合成 ViT + 真实冻结 split 索引；零 GPU/零真实图像）。"""
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="p2_2026_test_"))
os.environ["EXP022_P2_ROOT"] = str(TMP)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import exp022_b2_p2_2026_runner as RN  # noqa: E402
import p2_2026_methods as M  # noqa: E402

RESULTS = {}


def rec(key, ok, detail):
    RESULTS[key] = {"ok": bool(ok), "detail": detail}
    print(("  [PASS] " if ok else "  [FAIL] ") + key + " -> " + json.dumps(detail, ensure_ascii=False)[:300])


def synth_u8(positions):
    out = []
    for p in positions:
        rng = np.random.default_rng(int(p) + 13)
        img = np.full((224, 224), 250, dtype=np.int16)
        img += rng.integers(-6, 7, size=(224, 224), dtype=np.int16).astype(np.int16)
        if int(p) % 3 == 0:
            img[104:116, 30:190] = 40
        elif int(p) % 3 == 1:
            img[110:112, 70:130] = 40
        else:
            yy, xx = np.mgrid[0:224, 0:224]
            img = np.where(img > 190, img + (((yy // 8 + xx // 8) % 2) * 2 - 1) * 22, img)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return torch.from_numpy(np.stack(out))


def small_D():
    D = RN.Data()                       # 真实冻结 split/labels（不读图像缓存）
    for f in RN.FOLDS:
        for r in range(3):
            D.inner_idx[(f, r)]["train_ids"] = np.asarray(list(D.inner_idx[(f, r)]["train_ids"])[:20], dtype=np.int64)
            D.inner_idx[(f, r)]["val_ids"] = np.asarray(list(D.inner_idx[(f, r)]["val_ids"])[:8], dtype=np.int64)
    D.outer["X"]["outer_ids"] = np.asarray(list(D.outer["X"]["outer_ids"])[:12], dtype=np.int64)
    return D


def main():
    print("== P2-2026 CPU tests ==")
    RN._TINY = lambda dev: RN.TinyP2VFM(dim=768, grid=16, patch=14, seed=999)
    RN._U8 = synth_u8
    D = small_D()
    Dreal = RN.Data()
    RN._DATA_HOOK = lambda: D

    # t1 420 dry-run
    r = RN.dry_run_matrix()
    per = {k: (v["n_inner"], v["n_outer"], v["n_total"]) for k, v in r["per_method"].items()}
    rec("t1_dry_run_420", r["ok"] and r["total_inner"] == 360 and r["total_outer"] == 60
        and r["n_runs"] == 420 and r["total_select_groups"] == 60
        and per == {m: (72, 12, 84) for m in RN.METHODS}, {"n_runs": r["n_runs"], "per": per})

    # t2 5 方法前向/反向全有限（tiny 微型 ViT, 1 epoch inner）
    recs_m = {}
    ok_fin = True
    for m in RN.METHODS:
        rc = RN.train_single(m, "inner", 42, "X", 0, RN.GRID[m][0], D, "cpu", epochs=1,
                             c_eval=D.c_eval("X", 0))
        recs_m[m] = rc
        ok_fin &= all(math.isfinite(c["loss"]) for c in rc["curve"]) and rc["score"] is not None
        ok_fin &= (rc["outer_guard"]["violations"] == 0 and rc["outer_guard"]["checked_batches"] > 0
                   and rc["outer_guard"]["label_checks"] >= 1)
        ok_fin &= bool(rc["trainable_params"] > 0 and rc["init_sha256"])
    rec("t2_five_methods_forward_backward_finite", ok_fin,
        {m: {"score": round(float(recs_m[m]["score"]), 4), "loss": recs_m[m]["curve"][-1]["loss"],
             "trainable": recs_m[m]["trainable_params"]} for m in RN.METHODS})

    # t3 soma / lift merge_weights 误差 < 1e-5
    md_soma = recs_m["soma"].get("merge_max_abs_diff")
    md_lift = recs_m["lift_plus"].get("merge_max_abs_diff")
    rec("t3_merge_weights_lt_1e-5",
        md_soma is not None and md_soma < 1e-5 and md_lift is not None and md_lift < 1e-5,
        {"soma_merge_diff": md_soma, "lift_merge_diff": md_lift})

    # t4 TTR hook 真实生效且零新增参数
    ts = recs_m["ttr"].get("ttr_stats") or {}
    ttr_ok = (ts.get("hook_calls", 0) >= 1 and ts.get("added_params") == 0
              and ts.get("intervened_tokens", 0) >= 1)
    rec("t4_ttr_hook_active_zero_params", ttr_ok, ts)

    # t5 OuterGuard 图像+标签双拦截
    D2 = small_D()
    bad = int(next(iter(D2.outer["X"]["outer_ids"])))
    g1 = RN.OuterGuard(D2.outer["X"]["outer_ids"])
    r_img = r_lab = False
    try:
        RN.guard_load_u8(np.asarray([bad]), g1)
    except RuntimeError as e:
        r_img = "OUTER GUARD VIOLATION" in str(e)
    g2 = RN.OuterGuard(D2.outer["X"]["outer_ids"])
    try:
        RN.guarded_labels(D2, [bad], g2)
    except RuntimeError as e:
        r_lab = "OUTER GUARD VIOLATION" in str(e)
    rec("t5_outer_guard_image_and_label", r_img and r_lab, {"image_blocked": r_img, "label_blocked": r_lab})

    # t6 种子顺序无关 init SHA（5 方法，两次构建 + RNG 扰动/交错顺序）
    seed_ok = True; sha_detail = {}
    for m in RN.METHODS:
        torch.manual_seed(123); torch.randn(4096)
        a = RN.build_method(m, RN.GRID[m][0], 42, "cpu", D)["info"]
        torch.manual_seed(999); torch.randn(9000); torch.rand(777)
        _ = RN.build_method("soma", RN.GRID["soma"][0], 42, "cpu", D)
        b = RN.build_method(m, RN.GRID[m][0], 42, "cpu", D)["info"]
        ok = (a["init_sha256"] == b["init_sha256"] and a["init_head_sha256"] == b["init_head_sha256"]
              and a["init_lora_or_adapter_sha256"] == b["init_lora_or_adapter_sha256"] and len(a["init_sha256"]) == 64)
        seed_ok &= ok
        sha_detail[m] = {"equal": ok, "init8": a["init_sha256"][:8], "head8": a["init_head_sha256"][:8]}
    rec("t6_seed_order_independent_init_sha", seed_ok, sha_detail)

    # t7 选参防篡改 Fail-Closed（缺候选/重复轮次/旧版本/缓存篡改）
    old_sel = RN.SEL
    _old_seeds7, _old_folds7 = RN.SEEDS, RN.FOLDS
    RN.SEEDS, RN.FOLDS = [42], ["X"]
    TMPDIR = TMP / "seltest"; TMPDIR.mkdir(parents=True, exist_ok=True)
    RN.SEL = TMPDIR / "sel.json"
    method = "soma"; grid = RN.GRID[method]
    def mk_recs():
        rr = []
        for c in grid:
            for rnd in range(3):
                rr.append({"method": method, "stage": "inner", "seed": 42, "outer_fold": "X",
                           "inner_round": rnd, "combo": c, "status": "ok", "exec_version": RN.EXEC_VERSION,
                           "score": 0.5 + 0.01 * rnd, "curve": [{"epoch": 1, "score": 0.5 + 0.01 * rnd}],
                           "rkey": f"k_{c}_{rnd}"})
        return rr
    base = mk_recs()
    ok_sel = RN.select_group(method, base, 42, "X")["combo"] == grid[0]
    errs = {}
    for name, mutant in {
        "missing": [r for r in base if r["combo"] != grid[0]],
        "dup": base + [dict(base[0], inner_round=0)],
        "oldver": [dict(r, exec_version="old") for r in base],
    }.items():
        try:
            RN.select_group(method, mutant, 42, "X"); errs[name] = None
        except RN.SelectionError as e:
            errs[name] = str(e)[:50]
    RN.verify_or_write_selection(method, base)
    doc = json.loads(RN.SEL.read_text(encoding="utf-8")); doc[method]["groups"]["s42|X"]["combo"] = {"rank": 99}
    RN.jdump(doc, RN.SEL)
    err_t = None
    try:
        RN.verify_or_write_selection(method, base)
    except RN.SelectionError as e:
        err_t = str(e)[:70]
    RN.SEL = old_sel
    RN.SEEDS, RN.FOLDS = _old_seeds7, _old_folds7
    rec("t7_selection_fail_closed", ok_sel and "MISSING_CANDIDATE" in (errs["missing"] or "")
        and "BAD_ROUNDS" in (errs["dup"] or "") and "OLD_VERSION_RECORDS" in (errs["oldver"] or "")
        and "SELECTION_CACHE_TAMPER" in (err_t or ""),
        {"valid": ok_sel, "errs": errs, "tamper": err_t})

    # t8 累积不等长微批（16+4）样本等权：梯度与整批参考一致
    torch.manual_seed(7)
    Wt = torch.randn(20, 7, requires_grad=True); yt = torch.randint(0, 7, (20,))
    F.cross_entropy(Wt, yt).backward(); g_ref = Wt.grad.clone(); Wt.grad = None
    l1 = F.cross_entropy(Wt[:16], yt[:16]); l2 = F.cross_entropy(Wt[16:], yt[16:])
    (l1 * RN.accum_loss_scale(16, 20) + l2 * RN.accum_loss_scale(4, 20)).backward()
    md = float((g_ref - Wt.grad).abs().max())
    rec("t8_accum_sample_weight_equal", md < 1e-6, {"max_abs_grad_diff": md,
                                                     "scale16": RN.accum_loss_scale(16, 20),
                                                     "scale4": RN.accum_loss_scale(4, 20)})

    # t9 Summary 严检（真实冻结 split/labels 合成 72+12 记录与 12 份 preds）
    tmpd = TMP / "sumtest"; tmpd.mkdir(parents=True, exist_ok=True)
    preds_dir = tmpd / "preds"; preds_dir.mkdir(exist_ok=True)
    method = "soma"; grid = RN.GRID[method]
    idx_map = {int(c): i for i, c in enumerate(Dreal.labels.tolist())}
    def build_summary_recs():
        rr = []
        for seed in RN.SEEDS:
            for fold in RN.FOLDS:
                for rnd in range(3):
                    for c in grid:
                        rr.append({"method": method, "stage": "inner", "seed": seed, "outer_fold": fold,
                                   "inner_round": rnd, "combo": c, "status": "ok",
                                   "exec_version": RN.EXEC_VERSION, "score": 1.0, "curve": [{"epoch": 1, "score": 1.0}],
                                   "rkey": RN.run_key(method, "inner", seed, fold, rnd, c, 8, "cpu")})
        files = []
        for seed in RN.SEEDS:
            for fold in RN.FOLDS:
                te = np.asarray([int(x) for x in Dreal.outer[fold]["outer_ids"]], dtype=np.int64)
                path = preds_dir / f"p2_{method}_s{seed}_{fold}.tsv"
                ls = ["pos\tpred_index\tpred_real_id\ttrue_real_id"]
                for p in te:
                    tr_ = int(Dreal.qy[p]); pi_ = idx_map[tr_]
                    ls.append(f"{int(p)}\t{pi_}\t{tr_}\t{tr_}")
                path.write_text("\n".join(ls) + "\n", encoding="utf-8")
                rr.append({"method": method, "stage": "outer", "seed": seed, "outer_fold": fold,
                           "inner_round": -1, "combo": grid[0], "status": "ok",
                           "exec_version": RN.EXEC_VERSION,
                           "preds": {"path": str(path), "n": int(len(te)), "sha256": RN.sha_file(path)},
                           "model_info": {}, "trainable_params": 1, "infer_extra_params": 0,
                           "infer_ms_per_img": 1.0, "peak_alloc_GiB": 0.0,
                           "rkey": RN.run_key(method, "outer", seed, fold, -1, grid[0], 1, "cpu")})
                files.append(path)
        return rr, files
    good_recs, files = build_summary_recs()
    good = RN.summary(method, Dreal, recs=good_recs)
    bads = {}
    def mut(name):
        rr, fl = build_summary_recs()
        if name == "dup_pair":
            rr[-1]["seed"] = rr[-2]["seed"]; rr[-1]["outer_fold"] = rr[-2]["outer_fold"]
            for r in rr:
                if r["stage"] == "outer" and r is rr[-1]:
                    r["preds"] = dict(r["preds"])
        elif name == "missing_inner":
            for i, r in enumerate(rr):
                if r["stage"] == "inner":
                    del rr[i]; break
        elif name == "trunc_pred":
            p = fl[0]; ls = p.read_text(encoding="utf-8").splitlines(); p.write_text("\n".join(ls[:-1]) + "\n", encoding="utf-8")
        elif name == "sha_tamper":
            for r in rr:
                if r["stage"] == "outer":
                    r["preds"]["sha256"] = "0" * 64; break
        elif name == "label_tamper":
            p = fl[0]; ls = p.read_text(encoding="utf-8").splitlines()
            c = ls[1].split("\t"); c[2] = str((int(c[2]) + 1) % 118); ls[1] = "\t".join(c)
            p.write_text("\n".join(ls) + "\n", encoding="utf-8")
            for r in rr:
                if r["stage"] == "outer" and r["preds"]["path"] == str(p):
                    r["preds"]["sha256"] = RN.sha_file(p)
        elif name == "neg_index":
            p = fl[0]; ls = p.read_text(encoding="utf-8").splitlines()
            c = ls[1].split("\t"); c[1] = "-1"; ls[1] = "\t".join(c)
            p.write_text("\n".join(ls) + "\n", encoding="utf-8")
            for r in rr:
                if r["stage"] == "outer" and r["preds"]["path"] == str(p):
                    r["preds"]["sha256"] = RN.sha_file(p)
        return RN.summary(method, Dreal, recs=rr)
    for nm in ("dup_pair", "missing_inner", "trunc_pred", "sha_tamper", "label_tamper", "neg_index"):
        bads[nm] = mut(nm)
    ok_sum = good.get("complete") is True and all(b.get("complete") is False for b in bads.values())
    rec("t9_summary_strict_6_negatives", ok_sum,
        {"good_complete": good.get("complete"), "good_checks": good.get("checks"),
         "bad_complete": {k: v.get("complete") for k, v in bads.items()}})

    # t10 严格 JSON
    strict_ok = True
    if RN.JSONL.is_file():
        for ln in RN.JSONL.read_text(encoding="utf-8").splitlines():
            if "NaN" in ln or "Infinity" in ln:
                strict_ok = False
            json.loads(ln)
    raised_nan = False
    try:
        RN.jdump({"x": float("nan")}, TMP / "bad.json")
    except ValueError:
        raised_nan = True
    rec("t10_strict_json", strict_ok and raised_nan, {"jsonl_clean": strict_ok, "jdump_rejects_nan": raised_nan})

    # t11 scoped E2E：5 方法 Inner→Select→Outer 闭环 + resume 跳过
    old_seeds, old_folds = RN.SEEDS, RN.FOLDS
    old_tr, old_va, old_ep = RN._TRAIN_LIMIT, RN._VAL_LIMIT, RN._EPOCHS
    RN.SEEDS, RN.FOLDS = [42], ["X"]
    RN._TRAIN_LIMIT, RN._VAL_LIMIT, RN._EPOCHS = 16, 8, 1
    rc_all = {}
    n_before = len(RN.load_recs())
    for m in RN.METHODS:
        rc_all[m] = RN.run_method(m, "cpu", 0.0, 0)
    recs_e2e = RN.load_recs()
    new_recs = recs_e2e[n_before:]
    per_m = {m: {"inner": sum(1 for r in new_recs if r["method"] == m and r["stage"] == "inner"),
                 "outer": sum(1 for r in new_recs if r["method"] == m and r["stage"] == "outer")}
             for m in RN.METHODS}
    pred_files = sorted(RN.PREDS.glob("p2_*_s42_X.tsv")) if RN.PREDS.is_dir() else []
    rows_ok = len(pred_files) == 5
    for pf in pred_files:
        ls = pf.read_text(encoding="utf-8").splitlines()
        rows_ok &= (ls[0] == "pos\tpred_index\tpred_real_id\ttrue_real_id" and len(ls) - 1 == 12)
        rows_ok &= all(0 <= int(l.split("\t")[1]) < 118 for l in ls[1:])
    sel_doc = json.loads(RN.SEL.read_text(encoding="utf-8"))
    sel_ok = all(m in sel_doc and len(sel_doc[m].get("groups", {})) == 1 for m in RN.METHODS)
    n_mid = len(RN.load_recs())
    rc_resume = RN.run_method("soma", "cpu", 0.0, 0)
    n_after = len(RN.load_recs())
    rec("t11_e2e_5methods_select_outer_resume", all(v == 0 for v in rc_all.values())
        and per_m == {m: {"inner": 6, "outer": 1} for m in RN.METHODS}
        and rows_ok and sel_ok and rc_resume == 0 and n_after == n_mid,
        {"rc": rc_all, "per_method": per_m, "pred_files": len(pred_files), "rows_ok": rows_ok,
         "selection_5x1": sel_ok, "resume_no_new": n_after == n_mid})
    RN.SEEDS, RN.FOLDS = old_seeds, old_folds
    RN._TRAIN_LIMIT, RN._VAL_LIMIT, RN._EPOCHS = old_tr, old_va, old_ep

    allok = all(v["ok"] for v in RESULTS.values())
    out = {"suite": "b2_p2_2026_cpu_tests", "n_checks": len(RESULTS),
           "n_pass": sum(1 for v in RESULTS.values() if v["ok"]), "all_pass": allok,
           "torch": torch.__version__, "numpy": np.__version__, "results": RESULTS}
    (HERE / "artifacts").mkdir(parents=True, exist_ok=True)
    (HERE / "artifacts" / "cpu_tests_p2_2026.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n{out['n_pass']}/{out['n_checks']} PASS | VERDICT={'PASS' if allok else 'FAIL'}")
    shutil.rmtree(TMP, ignore_errors=True)
    return 0 if allok else 2


if __name__ == "__main__":
    raise SystemExit(main())
