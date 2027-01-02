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


def main():
    print("== Batch 2 P1 CPU tests ==")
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
