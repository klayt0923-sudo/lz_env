#!/usr/bin/env python3
"""audit_p1_readonly.py · EXP022 Batch 2 P1 生产审计（只读；不改 Runner、不碰 GPU、不写 runs/）。

硬校验（对应任务 a–d）：
 a) 版本一致性：runner_sha256==335a251c…（冻结）、exec_version==p1_v2_fixed、rkey 唯一、split_version 与冻结 manifest 一致；
 b) OOM 回退：统计 grad_accum>1 / micro_bs!=32 记录并列出（预期 0）；
 c) Inner 曲线与选参：候选网格完整、每候选唯一 3 轮 {0,1,2}、epoch 连续且<=max_epochs、
    loss/score 全有限、早停回放与记录一致；从原始记录全量重推选参与磁盘缓存逐字段一致；
 d) Outer 与预测：lr/tau/epoch 严格等于重推选参；12 份 preds SHA256/行数精确对齐冻结划分（2728/2426/3289/888）；
    所有 pred_index 满足 0<=pred_index<118；pos/true_real/pred_real 标签映射精确一致。
未跑完的配置允许标记 IN_PROGRESS；任何已落盘记录的异常都会记入 errors。
输出严格 JSON（allow_nan=False）。只读：仅写出 --out 指定的报告文件。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

ROOT_DEFAULT = Path("/home/lhdx/r08/exp022_batch2_p1")
EXPECT_RUNNER_SHA = "335a251c4d9bbcc6dffe938ab1b7757a8980ab18d2a6a451297ecd7f2d9bc76d"
EXPECT_EXEC = "p1_v2_fixed"
EXPECT_SPLIT_VERSION = "exp020_frozen_source_loco_v1"
EXPECT_MANIFEST_SHA = "bf18021ee0bd0e09bbc9cb628a9a7defeb227fbe03f7a68bc7e52a4274702ead"
SEEDS = [42, 43, 44]
FOLDS = ["X", "G", "H", "L"]
FOLD_ROWS = {"X": 2728, "G": 2426, "H": 3289, "L": 888}
N_CLS = 118
MIN_DELTA = 0.001
# 与 exp022_b2_p1_runner.CONFIGS 完全一致的冻结矩阵（方法 -> (max_epochs, patience, grid)）
CONFIGS = {
    "dinov2_std_lora_ce": (8, 3, [{"lr_head": 5e-4}, {"lr_head": 1e-3}]),
    "dinov2_std_lora_bs": (8, 3, [{"lr_head": lr, "tau": tau} for lr in (5e-4, 1e-3)
                                  for tau in (0.0, 0.5, 1.0, 1.5)]),
    "convnext_base": (15, 4, [{"lr_backbone": 3e-5}, {"lr_backbone": 1e-4}]),
    "swin_base": (15, 4, [{"lr_backbone": 3e-5}, {"lr_backbone": 1e-4}]),
    "clip_vit_b16": (15, 4, [{"lr_backbone": 3e-5}, {"lr_backbone": 1e-4}]),
    "dinov2_exp001c_full_ft": (12, 3, [{"lr_backbone": 1e-5}, {"lr_backbone": 3e-5}]),
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def ck(c):
    return json.dumps(c, sort_keys=True)


def early_stop_replay(scores, patience, min_delta=MIN_DELTA):
    best = -float("inf"); best_epoch = 0; bad = 0; trace = []
    stopped = False
    for ep, s in enumerate(scores, 1):
        trace.append(ep)
        if s is not None and s > best + min_delta:
            best = float(s); best_epoch = ep; bad = 0
        else:
            bad += 1
        if patience > 0 and bad >= patience:
            stopped = True
            break
    return {"best_epoch": best_epoch, "best_score": (None if best_epoch == 0 else best),
            "stopped_early": stopped, "epochs_run": len(trace)}


def select_group(method, recs, seed, fold):
    """与 runner 同序的选参重推（只读；records 需已按版本/状态过滤）。"""
    ep_max, pat, grid = CONFIGS[method]
    by = {}
    for c in grid:
        k = ck(c)
        rs = [r for r in recs if r.get("method") == method and r.get("stage") == "inner"
              and int(r.get("seed", -1)) == int(seed) and r.get("outer_fold") == fold
              and r.get("status") == "ok" and r.get("exec_version") == EXPECT_EXEC
              and ck(r.get("combo") or {}) == k]
        if not rs:
            raise ValueError(f"MISSING_CANDIDATE {method} s{seed} {fold} {c}")
        rounds = sorted(int(r.get("inner_round", -1)) for r in rs)
        if len(rs) != 3 or rounds != [0, 1, 2]:
            raise ValueError(f"BAD_ROUNDS {method} s{seed} {fold} {c} rounds={rounds}")
        if any(r.get("score") is None for r in rs):
            raise ValueError(f"MISSING_SCORE {method} s{seed} {fold} {c}")
        by[k] = sorted(rs, key=lambda r: int(r["inner_round"]))
    means = {k: float(sum(float(r["score"]) for r in rs) / 3.0) for k, rs in by.items()}

    def lr_of(k):
        c = json.loads(k)
        return float(c.get("lr_head", c.get("lr_backbone", 0.0)))
    joint = max(means, key=lambda k: (means[k], -lr_of(k)))
    diag = {"joint_best_combo": json.loads(joint), "joint_best_mean": round(means[joint], 6)}
    if method == "dinov2_std_lora_bs":
        by_tau = defaultdict(list)
        for k, rs in by.items():
            by_tau[float(json.loads(k).get("tau", 0.0))].extend(float(r["score"]) for r in rs)
        tau_means = {t: float(sum(v) / len(v)) for t, v in by_tau.items()}
        tau_star = max(tau_means, key=lambda t: (tau_means[t], -t))
        cand = [k for k in means if float(json.loads(k).get("tau", 0.0)) == tau_star]
        if not cand:
            raise ValueError(f"NO_CANDIDATE_FOR_TAU {tau_star}")
        h = max(cand, key=lambda k: (means[k], -lr_of(k)))
        diag.update({"tau_star": tau_star, "tau_means": {str(k): round(v, 7) for k, v in tau_means.items()},
                     "hierarchical_best_combo": json.loads(h), "hierarchical_best_mean": round(means[h], 6),
                     "hierarchical_equals_joint": bool(h == joint)})
    else:
        h = joint
    ep = defaultdict(list)
    for r in by[h]:
        for c in (r.get("curve") or []):
            if c.get("score") is not None:
                ep[int(c["epoch"])].append(float(c["score"]))
    mean_ep = {e: float(sum(v) / len(v)) for e, v in ep.items()}
    if not mean_ep:
        raise ValueError(f"NO_EPOCH_CURVE {method} s{seed} {fold}")
    be = max(mean_ep, key=lambda e: (mean_ep[e], -e))
    return {"combo": json.loads(h), "combo_key": h, "combo_mean_score": round(means[h], 6),
            "best_epoch": int(be), "mean_score_at_best": round(mean_ep[be], 6),
            "joint_argmax_diagnostic": diag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    out_p = Path(a.out) if a.out else (root / "audit_p1_readonly_report.json")
    runs = root / "runs"
    jsonl = runs / "runs.jsonl"
    preds_dir = runs / "preds"
    errors = []
    warnings = []

    def E(msg):
        errors.append(msg)

    # ---------- frozen assets / split ----------
    old = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
    e20 = old.parent / "exp_020_cross_carrier_repr"
    sys.path.insert(0, str(old)); sys.path.insert(0, str(e20))
    import numpy as np  # noqa: E402
    import stage1_v2 as S1  # noqa: E402
    import exp022_runner as R  # noqa: E402
    man_p = Path(S1.MANIFEST)
    man_sha = sha_file(man_p) if man_p.is_file() else None
    if man_sha != EXPECT_MANIFEST_SHA:
        E(f"SPLIT_MANIFEST_SHA mismatch: {man_sha} != {EXPECT_MANIFEST_SHA}")
    if str(R.SPLIT_VERSION) != EXPECT_SPLIT_VERSION:
        E(f"split_version mismatch: {R.SPLIT_VERSION}")
    sd = dict(S1.load_split_raw())
    qy = np.asarray(sd["qy"]).astype(np.int64)
    labels = np.asarray(sd["labels"]).astype(np.int64)
    split = S1.reconstruct_splits(sd)
    outer_ids = {f: set(int(x) for x in R.outer_entry(split, f)["outer_ids"]) for f in FOLDS}
    inner_val_ids = {(f, r): set(int(x) for x in R.inner_index(split)[(f, r)]["val_ids"])
                     for f in FOLDS for r in range(3)}

    # ---------- load records ----------
    recs = []
    if jsonl.is_file():
        for i, ln in enumerate(jsonl.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            try:
                recs.append(json.loads(ln))
            except Exception as e:                                    # noqa: BLE001
                E(f"JSONL_PARSE line={i+1}: {e}")
    else:
        warnings.append("runs.jsonl not found")
    runner_path = root / "exp022_b2_p1_runner.py"
    runner_sha_now = sha_file(runner_path) if runner_path.is_file() else None
    if runner_sha_now != EXPECT_RUNNER_SHA:
        E(f"RUNNER_SHA_CHANGED: {runner_sha_now} != {EXPECT_RUNNER_SHA}")

    # ---------- (a) environment / version consistency ----------
    rkeys = defaultdict(int)
    for i, r in enumerate(recs):
        if r.get("runner_sha256") != EXPECT_RUNNER_SHA:
            E(f"runner_sha256_mismatch rec#{i} {r.get('method')} {r.get('stage')}: {r.get('runner_sha256')}")
        if r.get("exec_version") != EXPECT_EXEC:
            E(f"exec_version_mismatch rec#{i}: {r.get('exec_version')}")
        rkeys[r.get("rkey")] += 1
        if r.get("split_version") != EXPECT_SPLIT_VERSION:
            E(f"split_version_mismatch rec#{i}: {r.get('split_version')}")
    dup_rk = [k for k, v in rkeys.items() if v > 1]
    for k in dup_rk:
        E(f"DUPLICATE_RKEY x{rkeys[k]}: {str(k)[:80]}")

    # ---------- (b) OOM fallback ----------
    oom = [r for r in recs if int(r.get("grad_accum", 1) or 1) > 1 or int(r.get("micro_bs", 32) or 32) != 32]
    oom_list = [{"method": r.get("method"), "stage": r.get("stage"), "seed": r.get("seed"),
                 "fold": r.get("outer_fold"), "round": r.get("inner_round"),
                 "micro_bs": r.get("micro_bs"), "grad_accum": r.get("grad_accum")} for r in oom]

    # ---------- (c) inner record checks + selection recompute ----------
    inner_ok_count = 0; outer_ok_count = 0
    methods = {}
    for method, (ep_max, pat, grid) in CONFIGS.items():
        mrecs = [r for r in recs if r.get("method") == method]
        if not mrecs:
            methods[method] = {"status": "NOT_STARTED", "n_inner": 0, "n_outer": 0}
            continue
        inner = [r for r in mrecs if r.get("stage") == "inner"]
        outer = [r for r in mrecs if r.get("stage") == "outer"]
        for i, r in enumerate(inner):
            tag = f"inner {method} s{r.get('seed')} {r.get('outer_fold')} r{r.get('inner_round')} combo={r.get('combo')}"
            cv = r.get("curve")
            if not isinstance(cv, list) or len(cv) == 0:
                E(f"BAD_CURVE {tag}: empty"); continue
            eps = [int(c.get("epoch", -1)) for c in cv]
            if eps != list(range(1, len(cv) + 1)):
                E(f"EPOCH_NOT_CONSECUTIVE {tag}: {eps}")
            if len(cv) > ep_max:
                E(f"EPOCH_EXCEEDS_MAX {tag}: {len(cv)} > {ep_max}")
            if int(r.get("epochs_run", -1)) != len(cv):
                E(f"EPOCHS_RUN_MISMATCH {tag}: {r.get('epochs_run')} != {len(cv)}")
            for c in cv:
                if not math.isfinite(float(c.get("loss", float("nan")))):
                    E(f"NONFINITE_LOSS {tag} ep{c.get('epoch')}")
                if c.get("score") is not None and not math.isfinite(float(c["score"])):
                    E(f"NONFINITE_SCORE {tag} ep{c.get('epoch')}")
            if any(c.get("score") is None for c in cv):
                E(f"MISSING_EPOCH_SCORE {tag}")
            scores = [c.get("score") for c in cv]
            rep = early_stop_replay(scores, pat)
            if rep["epochs_run"] != len(cv):
                E(f"EARLY_STOP_EPOCHS_MISMATCH {tag}: replay={rep['epochs_run']} rec={len(cv)}")
            if bool(rep["stopped_early"]) != bool(r.get("stopped_early")):
                E(f"EARLY_STOP_FLAG_MISMATCH {tag}: replay={rep['stopped_early']} rec={r.get('stopped_early')}")
            if int(rep["best_epoch"]) != int(r.get("best_epoch", -1)):
                E(f"BEST_EPOCH_MISMATCH {tag}: replay={rep['best_epoch']} rec={r.get('best_epoch')}")
            if rep["best_score"] is not None and r.get("score") is not None:
                if abs(float(rep["best_score"]) - float(r["score"])) > 1e-9:
                    E(f"SCORE_MISMATCH {tag}: replay={rep['best_score']} rec={r['score']}")
            inner_ok_count += 1
        # also validate any inner record whose combo isn't in the frozen grid
        grid_keys = {ck(c) for c in grid}
        for r in inner:
            if ck(r.get("combo") or {}) not in grid_keys:
                E(f"UNKNOWN_COMBO {method} inner combo={r.get('combo')}")
        # allowed epochs per combo (must be ep_max for inner runs)
        for r in inner:
            if int(r.get("max_epochs", -1)) != ep_max:
                E(f"MAX_EPOCHS_MISMATCH {method} inner: {r.get('max_epochs')} != {ep_max}")
        # group completeness & selection recompute
        g_complete = True; groups = {}
        for seed in SEEDS:
            for fold in FOLDS:
                try:
                    groups[f"s{seed}|{fold}"] = select_group(method, inner, seed, fold)
                except ValueError as e:
                    g_complete = False
                    if outer or (root / "selection_p1.json").is_file() or list((runs).glob("selection_*.json")):
                        # 若已进入选参/outer 或存在缓存却组不完整 → 记录异常
                        if any(r.get("outer_fold") == fold and r.get("seed") == seed for r in outer):
                            E(f"INCOMPLETE_GROUP_FOR_OUTER {method} s{seed} {fold}: {e}")
                except Exception as e:                                # noqa: BLE001
                    E(f"SELECT_RECOMPUTE_ERROR {method} s{seed} {fold}: {e}")
        sel_file = None
        cand_files = [root / "selection_p1.json"] + sorted(runs.glob("selection_*.json")) + sorted(root.glob("selection_*.json"))
        for cf in cand_files:
            if cf.is_file():
                sel_file = cf
                break
        sel_ok = None
        if sel_file is not None and g_complete:
            try:
                doc = json.loads(sel_file.read_text(encoding="utf-8"))
            except Exception as e:                                    # noqa: BLE001
                E(f"SELECTION_CACHE_UNREADABLE {sel_file}: {e}"); doc = {}
            g_disk = (doc.get(method) or {}).get("groups")
            if g_disk is None:
                if outer:
                    E(f"SELECTION_MISSING_FOR_OUTER {method} in {sel_file}")
                sel_ok = None
            else:
                if g_disk != groups:
                    bad_keys = [k for k in set(g_disk) | set(groups) if g_disk.get(k) != groups.get(k)]
                    E(f"SELECTION_CACHE_TAMPER {method}: diff_groups={bad_keys[:6]}")
                    sel_ok = False
                else:
                    sel_ok = True
        elif sel_file is not None and not g_complete:
            sel_ok = None
        # outer checks (d)
        for i, r in enumerate(outer):
            tag = f"outer {method} s{r.get('seed')} {r.get('outer_fold')}"
            seed, fold = int(r.get("seed", -1)), r.get("outer_fold")
            # curve / fixed-epoch checks
            cv = r.get("curve") or []
            eps = [int(c.get("epoch", -1)) for c in cv]
            if eps != list(range(1, len(cv) + 1)):
                E(f"OUTER_EPOCH_NOT_CONSECUTIVE {tag}: {eps}")
            if len(cv) == 0 or len(cv) > ep_max:
                E(f"OUTER_EPOCHS_INVALID {tag}: {len(cv)}")
            if int(r.get("epochs_run", -1)) != len(cv):
                E(f"OUTER_EPOCHS_RUN_MISMATCH {tag}")
            if int(r.get("best_epoch", -1)) != len(cv) or int(r.get("max_epochs", -1)) != len(cv):
                E(f"OUTER_FIXED_EPOCH_MISMATCH {tag}: best_epoch={r.get('best_epoch')} max_epochs={r.get('max_epochs')} curve={len(cv)}")
            if bool(r.get("stopped_early")):
                E(f"OUTER_STOPPED_EARLY {tag}")
            for c in cv:
                if not math.isfinite(float(c.get("loss", float("nan")))):
                    E(f"OUTER_NONFINITE_LOSS {tag}")
                if c.get("score") is not None:
                    E(f"OUTER_CURVE_HAS_SCORE {tag} ep{c.get('epoch')}")
            # selection equality
            g = groups.get(f"s{seed}|{fold}")
            if g is not None:
                if ck(r.get("combo") or {}) != ck(g["combo"]):
                    E(f"OUTER_COMBO_MISMATCH {tag}: rec={r.get('combo')} sel={g['combo']}")
                if int(r.get("best_epoch", -1)) != int(g["best_epoch"]):
                    E(f"OUTER_EPOCH_MISMATCH {tag}: rec={r.get('best_epoch')} sel={g['best_epoch']}")
            else:
                E(f"OUTER_WITHOUT_SELECTION {tag}")
            # preds checks
            pr = r.get("preds") or {}
            pp = Path(pr.get("path", ""))
            if not pp.is_file():
                E(f"PREDS_FILE_MISSING {tag}: {pp}"); continue
            if pr.get("sha256") != sha_file(pp):
                E(f"PREDS_SHA_MISMATCH {tag}")
            ls = pp.read_text(encoding="utf-8").splitlines()
            if len(ls) == 0 or ls[0] != "pos\tpred_index\tpred_real_id\ttrue_real_id":
                E(f"PREDS_HEADER_BAD {tag}")
            body = ls[1:]
            exp_n = FOLD_ROWS.get(fold, -1)
            if len(body) != exp_n:
                E(f"PREDS_ROWS_MISMATCH {tag}: {len(body)} != {exp_n}")
            if int(pr.get("n", -1)) != len(body):
                E(f"PREDS_N_FIELD_MISMATCH {tag}: {pr.get('n')} != {len(body)}")
            ps, pidx, preal, treal = [], [], [], []
            bad_idx = 0; bad_map = 0
            for ln in body:
                c = ln.split("\t")
                if len(c) != 4:
                    E(f"PREDS_COLUMNS_BAD {tag}"); break
                p_, i_, rr_, tt_ = int(c[0]), int(c[1]), int(c[2]), int(c[3])
                ps.append(p_); pidx.append(i_); preal.append(rr_); treal.append(tt_)
                if not (0 <= i_ < N_CLS):
                    bad_idx += 1
            if bad_idx:
                E(f"PREDS_BAD_PRED_INDEX {tag}: {bad_idx}")
            if len(ps) == len(body) and len(body) == exp_n:
                if set(ps) != outer_ids[fold] or len(set(ps)) != len(ps):
                    E(f"PREDS_POS_MISMATCH {tag}")
                for p_, i_, rr_, tt_ in zip(ps, pidx, preal, treal):
                    if not (0 <= i_ < N_CLS):
                        continue
                    if int(qy[p_]) != tt_:
                        bad_map += 1
                    if int(labels[i_]) != rr_:
                        bad_map += 1
                if bad_map:
                    E(f"PREDS_LABEL_MAP_MISMATCH {tag}: {bad_map}")
            outer_ok_count += 1
        n_inner_expected = 4 * 3 * 3 * len(grid)
        full_inner = len(inner) == n_inner_expected and g_complete and sel_ok is True
        pairs = {(int(r.get("seed", -1)), r.get("outer_fold")) for r in outer}
        full_outer = len(outer) == 12 and pairs == {(s, f) for s in SEEDS for f in FOLDS} and \
            all(int(r.get("best_epoch", -1)) == int(groups.get(f"s{r['seed']}|{r['outer_fold']}", {}).get("best_epoch", -999)) for r in outer if groups.get(f"s{r['seed']}|{r['outer_fold']}"))
        if full_inner and full_outer:
            status = "COMPLETE"
        elif errors:
            status = "ERROR" if any(True for _ in errors) else "IN_PROGRESS"
        else:
            status = "IN_PROGRESS"
        methods[method] = {"status": status, "n_inner": len(inner), "n_inner_expected": n_inner_expected,
                           "n_outer": len(outer), "inner_complete": bool(full_inner),
                           "selection_cache_file": (str(sel_file) if sel_file is not None else None),
                           "selection_cache_match": sel_ok,
                           "outer_complete": bool(full_outer)}
    ok = len(errors) == 0
    report = {
        "meta": {"script": "audit_p1_readonly.py", "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "root": str(root), "read_only": True,
                 "runner_sha256_expected": EXPECT_RUNNER_SHA, "runner_sha256_actual": runner_sha_now,
                 "exec_version_expected": EXPECT_EXEC, "split_version_expected": EXPECT_SPLIT_VERSION,
                 "split_manifest_sha": man_sha, "split_manifest_sha_expected": EXPECT_MANIFEST_SHA,
                 "frozen_fold_rows": FOLD_ROWS, "n_cls": N_CLS},
        "summary": {"ok": bool(ok), "n_errors": len(errors), "n_warnings": len(warnings),
                    "n_records": len(recs), "inner_records_checked": inner_ok_count,
                    "outer_records_checked": outer_ok_count,
                    "grad_accum_gt1_count": len(oom_list), "oom_fallback_tasks": oom_list,
                    "methods": {k: v["status"] for k, v in methods.items()},
                    "methods_detail": methods},
        "checks": {"runner_sha_unchanged": runner_sha_now == EXPECT_RUNNER_SHA,
                   "all_exec_version_current": all(r.get("exec_version") == EXPECT_EXEC for r in recs),
                   "all_runner_sha_match": all(r.get("runner_sha256") == EXPECT_RUNNER_SHA for r in recs),
                   "rkey_unique": len(dup_rk) == 0,
                   "split_manifest_ok": man_sha == EXPECT_MANIFEST_SHA,
                   "grad_accum_gt1_zero": len(oom_list) == 0},
        "errors": errors, "warnings": warnings,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_p) + ".tmp"
    Path(tmp).write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                         encoding="utf-8")
    import os
    os.replace(tmp, out_p)
    print(json.dumps(report["summary"], ensure_ascii=False)[:900])
    print("audit_ok =", ok, "n_errors =", len(errors), "wrote", out_p)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
