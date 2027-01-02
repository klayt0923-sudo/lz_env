#!/usr/bin/env python3
"""exp022_vfm2026_probe_runner.py 纯 CPU 合成 E2E 回归（微型 ViT + 真实冻结 split 索引；零 GPU/零真实图像）。"""
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="vfm_probe_test_"))
os.environ["EXP022_VFM_ROOT"] = str(TMP)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import exp022_vfm2026_probe_runner as RN  # noqa: E402
import vfm2026_modules as V  # noqa: E402

RESULTS = {}


def rec(key, ok, detail):
    RESULTS[key] = {"ok": bool(ok), "detail": detail}
    print(("  [PASS] " if ok else "  [FAIL] ") + key + " -> " + json.dumps(detail, ensure_ascii=False)[:300])


def tiny_hook():
    def h(dev):
        return RN.TinyVFM(dim=768, grid=16, patch=14, seed=999)
    return h


_SEEN = set()


def synth_u8(positions):
    """按位置生成结构化合成图：清晰粗笔画 / 稀疏细线 / 高频底纹 三类轮换；记录被访问的位置。"""
    out = []
    for p in positions:
        _SEEN.add(int(p))
        rng = np.random.default_rng(int(p) + 7)
        img = np.full((224, 224), 250, dtype=np.int16)
        img += rng.integers(-6, 7, size=(224, 224), dtype=np.int16).astype(np.int16)
        mode = int(p) % 3
        if mode == 0:                       # 清晰粗笔画
            img[104:116, 30:190] = 40
        elif mode == 1:                     # 稀疏细线
            img[110:112, 70:130] = 40
        else:                               # 高频底纹（棋盘）
            yy, xx = np.mgrid[0:224, 0:224]
            chk = (((yy // 8 + xx // 8) % 2) * 2 - 1) * 22
            img = np.where(img > 190, img + chk, img)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return torch.from_numpy(np.stack(out))


def main():
    global _u8
    print("== VFM-2026 probe runner CPU E2E tests ==")
    RN._TINY = tiny_hook()
    RN._U8 = synth_u8
    RN._TRAIN_LIMIT = 72
    RN._VAL_LIMIT = 40
    RN._PER_CLASS = 16
    RN._EPOCHS = 1
    D = RN.Data()                               # 真实冻结 split/labels（不读图像缓存）
    RN._DATA_HOOK = lambda: D
    outer_all = set()
    for f in ["X", "G", "H", "L"]:
        outer_all |= D.outer_ids(f)

    # ---- 1. token-diag E2E
    _SEEN.clear()
    diag = RN.stage_token_diag("cpu", TMP / "token_diag.json")
    g_ok = True; checked = 0
    for f in ["X", "G", "H", "L"]:
        fd = diag["folds"][f]
        g_ok &= (fd["guard"]["violations"] == 0 and fd["guard"]["checked_batches"] > 0)
        checked += fd["guard"]["checked_batches"]
        fd_ok = all(k in fd["categories"] for k in
                    ["clear_stroke", "sparse_stroke", "real_hf_texture", "single_source_tail",
                     "synth_bg_texture", "synth_periodic_stripes", "synth_noise", "pure_random_noise"])
        fd_ok &= isinstance(fd.get("dc_collapse_check"), dict) and "no_dc_collapse" in fd["dc_collapse_check"]
        fd_ok &= int(fd["guard"].get("label_checks", 0)) >= 1
        g_ok &= fd_ok
    seen_diag = set(_SEEN)
    rec("t1_token_diag_e2e", g_ok and checked > 0,
        {"folds": len(diag["folds"]), "guard_checked_total": checked,
         "outer_positions_seen": len(seen_diag & outer_all),
         "has_polarity": all(k in diag["polarity"] for k in ["X", "G", "H", "L"]),
         "cotegories_ok": g_ok,
         "polarity_X": (diag["polarity"]["X"].get("purifier_polarity_pass")
                        if "X" in diag["polarity"] else None)})
    # ---- 2. OuterGuard 真实拦截（真实 Data：把 outer id 注入 inner train r0 → 必须抛错）
    D2 = RN.Data()
    trx = [int(x) for x in D2.inner_train("X", 0)]
    bad = next(iter(D2.outer_ids("X")))
    trx[0] = bad
    D2.inner_idx[("X", 0)]["train_ids"] = np.asarray(trx, dtype=np.int64)
    RN._DATA_HOOK = lambda: D2
    raised = False; msg = ""
    try:
        RN.stage_token_diag("cpu", TMP / "token_diag_bad.json")
    except RuntimeError as e:
        raised = "OUTER GUARD VIOLATION" in str(e); msg = str(e)[:100]
    RN._DATA_HOOK = lambda: D
    rec("t2_outer_guard_intercepts_outer_id", raised, {"raised": raised, "msg": msg})
    # ---- 3. 5-arm fast-probe E2E
    _SEEN.clear()
    doc = RN.stage_fast_probe("cpu", TMP / "probe_runs.jsonl")
    lines = [json.loads(l) for l in (TMP / "probe_runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    arm_ok = (len(lines) == 10 and set((r["arm"], r["fold"]) for r in lines) ==
              {(a, f) for a in RN.ARMS for f in ["X", "L"]})
    finite_ok = True; guard_ok = True; merge_ok = True
    for r in lines:
        for c in r["curve"]:
            finite_ok &= (math.isfinite(c["loss"]) and math.isfinite(c["val_macro_f1"])
                          and (c["val_tail30_f1"] is None or math.isfinite(c["val_tail30_f1"])))
        guard_ok &= (r["outer_guard"]["violations"] == 0 and r["outer_guard"]["checked_batches"] > 0
                     and int(r["outer_guard"].get("label_checks", 0)) >= 1)
        finite_ok &= all(k in r for k in ("peak_alloc_GiB", "peak_reserved_GiB", "infer_ms_per_img",
                                           "micro_bs", "grad_accum", "init_sha256", "init_head_sha256"))
        finite_ok &= (r.get("micro_bs") == 32 and r.get("grad_accum") == 1)
        if r["arm"] != "arm0_lora_bs":
            merge_ok &= (r["merge_max_abs_diff"] is not None and r["merge_max_abs_diff"] < 1e-5)
        else:
            merge_ok &= (r["merge_max_abs_diff"] is None)
    seen_probe = set(_SEEN)
    rec("t3_fast_probe_5arm_e2e", arm_ok and finite_ok and guard_ok,
        {"n_runs": len(lines), "arms": sorted(set(r["arm"] for r in lines)),
         "finite_all": finite_ok, "guard_all_ok": guard_ok,
         "outer_positions_seen": len(seen_probe & outer_all)})
    rec("t4_merge_weights_forward_consistency", merge_ok,
        {"merge_max_abs_diffs": {f"{r['arm']}|{r['fold']}": r["merge_max_abs_diff"] for r in lines[:5]},
         "lt_1e-5": merge_ok})
    # trainable params ordering & inference extra params
    def tp(arm):
        return [r["trainable_params"] for r in lines if r["arm"] == arm][0]
    def ie(arm):
        return [r["infer_extra_params_after_merge"] for r in lines if r["arm"] == arm][0]
    order_ok = tp("arm4_full_vfm2026") > tp("arm3_ortho_purify_cal_bs") == tp("arm2_ortho_purify_bs") >= tp("arm1_ortho_bs")
    ie_ok = (ie("arm0_lora_bs") > 0 and ie("arm1_ortho_bs") == 0 and ie("arm2_ortho_purify_bs") == 1539
             and ie("arm3_ortho_purify_cal_bs") == 1539 and ie("arm4_full_vfm2026") == 1539)
    rec("t5_trainable_and_infer_extra_params", order_ok and ie_ok,
        {"trainable": {a: tp(a) for a in RN.ARMS},
         "infer_extra": {a: ie(a) for a in RN.ARMS}})
    # ---- 6. calibrator：仅当前折 Inner / 零推理参数
    cal_ok = True; cal_detail = {}
    for r in lines:
        if r["arm"] in ("arm3_ortho_purify_cal_bs", "arm4_full_vfm2026"):
            c = r.get("calibrator") or {}
            ok = (c.get("scope_fold") == r["fold"] and c.get("scope_round") == 0
                  and c.get("n_inference_params") == 0 and c.get("outer_guard_checked", 0) >= 1
                  and c.get("n_samples") == r["n_train"])
            cal_ok &= ok
            cal_detail[f"{r['arm']}|{r['fold']}"] = {k: c.get(k) for k in
                                                      ["scope_fold", "scope_round", "n_samples", "n_inference_params",
                                                       "outer_guard_checked", "n_tail_classes_present"]}
    rec("t6_calibrator_inner_only_zero_inference_params", cal_ok, cal_detail)
    # ---- 7. seed/order 无关 init SHA（arm0/1/2/4 各构建两次，含 RNG 扰动与顺序 swap）
    seed_ok = True; sha_detail = {}; heads = {}
    def build(armname):
        torch.manual_seed(123); torch.randn(4096)
        pk = RN.build_arm(armname, 42, "cpu", D, "X", 0)
        return (pk["init_sha256"], pk["head_sha256"], pk["adapter_or_lora_sha256"])
    for armname in RN.ARMS:
        a = build(armname)
        torch.manual_seed(999); torch.randn(9000); torch.rand(777)
        _ = RN.build_arm("arm1_ortho_bs", 42, "cpu", D, "X", 0)      # 顺序干扰（不同臂构建）
        b = build(armname)
        ok = (a == b and len(a[0]) == 64 and len(a[1]) == 64)
        seed_ok &= ok
        heads[armname] = a[1]
        sha_detail[armname] = {"equal": a == b, "init8": a[0][:8], "head8": a[1][:8],
                               "adapter8": (a[2] or "")[:8]}
    shared_head = len(set(heads.values())) == 1
    rec("t7_seed_order_independent_init_sha", seed_ok and shared_head,
        {"detail": sha_detail, "all_5_arms_shared_head_sha": shared_head, "head_sha": list(set(heads.values()))[0][:12]})
    # ---- 8. strict JSON
    strict_ok = True
    for l in (TMP / "probe_runs.jsonl").read_text(encoding="utf-8").splitlines():
        if "NaN" in l or "Infinity" in l:
            strict_ok = False
        json.loads(l)
    td = json.loads((TMP / "token_diag.json").read_text(encoding="utf-8"))
    strict_ok &= ("NaN" not in json.dumps(td))
    raised_nan = False
    try:
        RN.jdump({"x": float("nan")}, TMP / "bad.json")
    except ValueError:
        raised_nan = True
    rec("t8_strict_json_allow_nan_false", strict_ok and raised_nan,
        {"jsonl_clean": strict_ok, "jdump_rejects_nan": raised_nan})

    # ---- 9. OuterGuard 拦截标签读取（真实 OuterGuard：outer id 进入 guarded_labels → 必报错）
    D3 = RN.Data()
    bad_out = next(iter(D3.outer_ids("X")))
    raised_lab = False; msg_lab = ""
    try:
        RN.guarded_labels(D3, [bad_out], V.OuterGuard(D3.outer_ids("X")))
    except RuntimeError as e:
        raised_lab = "OUTER GUARD VIOLATION" in str(e); msg_lab = str(e)[:90]
    rec("t9_outer_guard_intercepts_label_read", raised_lab,
        {"raised": raised_lab, "msg": msg_lab})
    # ---- 10. 累积不等长微批（16+4）按样本等权：梯度与整批 20 参考完全一致
    torch.manual_seed(7)
    Wt = torch.randn(20, 7, requires_grad=True)
    yt = torch.randint(0, 7, (20,))
    ref = torch.nn.functional.cross_entropy(Wt, yt)
    ref.backward(); g_ref = Wt.grad.clone()
    Wt.grad = None
    l1 = torch.nn.functional.cross_entropy(Wt[:16], yt[:16])
    l2 = torch.nn.functional.cross_entropy(Wt[16:], yt[16:])
    loss_acc = l1 * RN.accum_loss_scale(16, 20) + l2 * RN.accum_loss_scale(4, 20)
    loss_acc.backward()
    g_acc = Wt.grad
    md = float((g_ref - g_acc).abs().max())
    rec("t10_accum_sample_weighted_loss_equal", md < 1e-6,
        {"max_abs_grad_diff": md, "scale16": RN.accum_loss_scale(16, 20),
         "scale4": RN.accum_loss_scale(4, 20)})
    # ---- 11. 累积不等长微批窗口 flush（20 样本，micro=16, accum=2 → 恰 1 次 optimizer.step）
    class _CAdamW(torch.optim.AdamW):
        steps = 0
        def step(self, *a, **k):
            _CAdamW.steps += 1
            return super().step(*a, **k)
    RN._TRAIN_LIMIT = 20; RN._VAL_LIMIT = 8
    old_adam = torch.optim.AdamW
    torch.optim.AdamW = _CAdamW
    _CAdamW.steps = 0
    try:
        rec_acc = RN.train_arm("arm1_ortho_bs", "X", RN.Data(), "cpu", 1, log=False,
                               micro_bs=16, accum=2)
        steps_acc = _CAdamW.steps
    finally:
        torch.optim.AdamW = old_adam
        RN._TRAIN_LIMIT = 72; RN._VAL_LIMIT = 40
    rec("t11_accum_window_flush_odd_microbatch", steps_acc == 1 and rec_acc["grad_accum"] == 2
        and rec_acc["micro_bs"] == 16 and rec_acc["outer_guard"]["violations"] == 0,
        {"adam_steps": steps_acc, "expected": 1, "grad_accum": rec_acc["grad_accum"],
         "micro_bs": rec_acc["micro_bs"], "n_train": rec_acc["n_train"]})

    # ---- 12. Arm4 grad_accum=2 必须被断言拒绝
    old_tr, old_va = RN._TRAIN_LIMIT, RN._VAL_LIMIT
    RN._TRAIN_LIMIT = 20; RN._VAL_LIMIT = 8
    arm4_raised = False; arm4_msg = ""
    try:
        RN.train_arm("arm4_full_vfm2026", "X", RN.Data(), "cpu", 1, log=False, micro_bs=16, accum=2)
    except AssertionError as e:
        arm4_raised = "ARM4_GRAD_ACCUM_MUST_BE_1" in str(e); arm4_msg = str(e)[:80]
    RN._TRAIN_LIMIT, RN._VAL_LIMIT = old_tr, old_va
    rec("t12_arm4_grad_accum_assert", arm4_raised, {"raised": arm4_raised, "msg": arm4_msg})
    # ---- 13. 预测路径范围断言拦截负索引/越界
    def _raises(v):
        try:
            RN._assert_pred_range(v, 118); return False
        except AssertionError:
            return True
    rec("t13_pred_range_assert_blocks_neg_and_oob",
        _raises([-1, 5]) and _raises([0, 118]) and RN._assert_pred_range([0, 117], 118),
        {"neg_blocked": _raises([-1, 5]), "oob_blocked": _raises([0, 118]), "valid_ok": True})
    # ---- 14/15. P0-1 非连续 real_id 映射 + 非空尾类增强反传；P0-3 Outer 标签扰动不变性
    Dreal = RN.Data()
    labs = Dreal.labels
    ids4 = [int(labs[0]), int(labs[10]), int(labs[40]), int(labs[110])]
    has_high = bool(max(ids4) > 118)
    N = 28
    qy_arr = np.asarray([ids4[i % 4] for i in range(N)], dtype=np.int64)
    fo_arr = np.asarray(["s%d" % (i % 2) for i in range(N)], dtype=object)
    class DF: pass
    Df = DF(); Df.labels = labs; Df.qy = qy_arr; Df.fo = fo_arr; Df.n_cls = 118
    Df.buckets = {"head": labs.tolist()[:40], "medium": labs.tolist()[40:80], "tail": labs.tolist()[80:]}
    pkg14 = RN.build_arm("arm3_ortho_purify_cal_bs", 42, "cpu", Df, "X", 0)
    tr_pos = np.arange(24, dtype=np.int64)
    guard0 = V.OuterGuard(set(range(24, 28)))
    cf_x, cf_y, meta14 = RN._calibrate_for_train(Df, "X", pkg14, guard0, qy_arr[:24], tr_pos, seed=42)
    tail_cls = meta14["tail_classes"]; n_tail = meta14["n_tail_augmented"]
    map_ok = cf_x is not None and cf_y is not None and len(cf_y) == 8 * n_tail
    if map_ok:
        for j, mi in enumerate(cf_y.tolist()):
            if not (0 <= mi < 118):
                map_ok = False
            if int(labs[mi]) not in tail_cls:
                map_ok = False
    grad_ok = False
    if map_ok:
        logits14 = pkg14["head"](cf_x)
        loss14 = torch.nn.functional.cross_entropy(logits14, cf_y)
        loss14.backward()
        grad_ok = (bool(torch.isfinite(loss14)) and pkg14["head"].weight.grad is not None
                   and bool(torch.isfinite(pkg14["head"].weight.grad).all())
                   and float(pkg14["head"].weight.grad.abs().sum()) > 0)
    rec("t14_p0_1_noncontiguous_ids_tail_augment_backward",
        has_high and map_ok and n_tail >= 1 and grad_ok,
        {"has_real_id_gt_118": has_high, "tail_classes": tail_cls, "n_tail_augmented": n_tail,
         "n_counterfactual": meta14["n_counterfactual"], "cf_y_in_range": map_ok, "backward_finite": grad_ok})
    # P0-3：仅修改 Outer 位置标签 + buckets，Inner Train/Val 不变 → cal_fit_sha256 / tail_classes 逐字节不变
    qy2 = qy_arr.copy()
    qy2[24:28] = [ids4[0], ids4[1], ids4[2], ids4[3]]
    Df2 = DF(); Df2.labels = labs; Df2.qy = qy2; Df2.fo = fo_arr; Df2.n_cls = 118
    Df2.buckets = {"head": labs.tolist()[40:80], "medium": labs.tolist()[:40], "tail": labs.tolist()[80:][::-1]}
    pkg15 = RN.build_arm("arm3_ortho_purify_cal_bs", 42, "cpu", Df2, "X", 0)
    cf_x2, cf_y2, meta15 = RN._calibrate_for_train(Df2, "X", pkg15, V.OuterGuard(set(range(24, 28))),
                                                   qy2[:24], tr_pos, seed=42)
    inv_ok = (meta14["cal_fit_sha256"] == meta15["cal_fit_sha256"]
              and meta14["tail_classes"] == meta15["tail_classes"]
              and bool(torch.equal(cf_x, cf_x2)) and bool(torch.equal(cf_y, cf_y2)))
    rec("t15_p0_3_outer_label_perturbation_invariance", inv_ok,
        {"sha_equal": meta14["cal_fit_sha256"] == meta15["cal_fit_sha256"],
         "tail_equal": meta14["tail_classes"] == meta15["tail_classes"],
         "cf_equal": bool(torch.equal(cf_x, cf_x2)), "sha8": meta14["cal_fit_sha256"][:8]})
    # ---- 16. Tail-30 验证曲线非全 None
    all_t30 = [c.get("val_tail30_f1") for r in lines for c in r["curve"]]
    t30_ok = len(all_t30) > 0 and all(v is not None for v in all_t30)
    rec("t16_tail30_curve_not_all_none", t30_ok, {"n_points": len(all_t30),
                                                  "any_nonzero": any(float(v or 0) > 0 for v in all_t30),
                                                  "all_numeric": t30_ok})
    allok = all(v["ok"] for v in RESULTS.values())
    out = {"suite": "vfm2026_probe_cpu_tests", "n_checks": len(RESULTS),
           "n_pass": sum(1 for v in RESULTS.values() if v["ok"]), "all_pass": allok,
           "torch": torch.__version__, "numpy": np.__version__, "results": RESULTS}
    (HERE / "artifacts").mkdir(parents=True, exist_ok=True)
    (HERE / "artifacts" / "probe_runner_cpu_tests.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n{out['n_pass']}/{out['n_checks']} PASS | VERDICT={'PASS' if allok else 'FAIL'}")
    shutil.rmtree(TMP, ignore_errors=True)
    return 0 if allok else 2


if __name__ == "__main__":
    raise SystemExit(main())
