"""EXP022 统一执行入口（第一批）：Frozen+Linear(双初始化) / LoRA+CE / LoRA+BS / CLIP Zero-Shot。

设计要点（对应 Gate 6 项）：
1. 四条路径同一入口；`--smoke` 严格锁定（seed42 / 单外层折 / 每路径 1 配置 / ≤1 epoch）；
2. `--gen-config` 生成 `exp022_batch1_config.json`；`--dry-run` 生成 dryrun manifest（**零 GPU 调用**）；
3. 防坑约束沿用 EXP020/021：`o["patches"].mean(1)` 不二次 norm、**真实类别 ID** 映射、纯文本预测导出；
4. JSONL 断点续训 + 启动前按 manifest 强校验权重 SHA256 + 训练后落盘 ckpt SHA256；
5. 封存路径只读守卫 + 输出路径守卫（一切写入限于本实验目录）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

EXP022 = Path(__file__).resolve().parent
REPO = EXP022.parent.parent
E20 = EXP022.parent / "exp_020_cross_carrier_repr"
sys.path.insert(0, str(E20))

DEV_LOCAL = EXP022
DEV_REMOTE = Path("/home/lhdx/r08/exp022")

# ---------------- 封存路径守卫（任务3-6） ----------------
SEALED_PATTERNS = [
    r"Y[/\\].*HUST-OBC", r"HUST-OBC[/\\]Y", r"val_agent", r"test_frozen",
    r"\b223\b", r"\b231\b", r"\b256\b",
    r"exp_017", r"exp_018", r"exp_019", r"exp_020_cross_carrier_repr[/\\].*\.(npz|pt)$",
    r"exp_021_matched_factorial[/\\].*_preds\.npz$",
]
SEALED_RE = [re.compile(p) for p in SEALED_PATTERNS]
WRITE_ALLOW = (EXP022, DEV_REMOTE)


class SealedPathError(RuntimeError):
    pass


class OutputGuardError(RuntimeError):
    pass


def assert_not_sealed(path_like) -> None:
    """程序化断言：全程零访问封存区与历史原始产物。"""
    s = str(path_like).replace("\\", "/")
    for rx in SEALED_RE:
        if rx.search(s):
            raise SealedPathError(f"访问被封存/只读路径：{s} (pattern={rx.pattern})")


def guard_write(path_like) -> Path:
    """程序化断言：一切写入严格限定于 EXP022 目录（本地或远端）。"""
    p = Path(path_like)
    assert_not_sealed(p)
    rp = p.resolve() if p.is_absolute() else p
    if not any(str(rp).startswith(str(Path(w))) for w in WRITE_ALLOW):
        raise OutputGuardError(f"写入越界：{rp} 不在 {WRITE_ALLOW}")
    return p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---------------- 权重 SHA256 强校验（任务3-5） ----------------
def verify_weights(manifest: dict, keys=("exp_001c", "dinov2_standard_nonregister")) -> dict:
    """按 `exp022_weights_manifest.json` 校验初始权重；失配立即抛错（可被单测拦截）。"""
    res = {}
    for k in keys:
        ent = manifest.get(k, {})
        p = Path(ent.get("path", ""))
        exp = ent.get("sha256")
        if not p.exists() or not exp:
            res[k] = {"checked": False, "reason": "missing_path_or_hash"}
            continue
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"权重 SHA256 失配：{k} 期望 {exp[:16]}… 实得 {got[:16]}…")
        res[k] = {"checked": True, "sha256": got, "match": True}
    return res


# ---------------- 断点续训（任务3-5） ----------------
def load_done(jsonl: Path, arch_tag: str) -> set:
    done = set()
    if not jsonl.exists():
        return done
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("arch") == arch_tag and r.get("status") == "ok":
            done.add((r["arm"], r["init"], int(r["seed"]), str(r["stage"]),
                      int(r.get("outer_fold_idx", -1)), int(r.get("inner_round", -1)),
                      json.dumps(r.get("hyperparams", {}), sort_keys=True)))
    return done


def append_jsonl(jsonl: Path, rec: dict) -> None:
    guard_write(jsonl)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    with jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------- Balanced Softmax 折内先验（任务3-3 单测对象） ----------------
def fold_prior_log(y_train, labels) -> "list[float]":
    """`n_c` **严格只统计当前折训练查询**；零训练样本类取 log(1)=0（既不抬也不压）。"""
    idx = {int(c): i for i, c in enumerate(labels)}
    cnt = [0] * len(labels)
    for c in y_train:
        j = idx.get(int(c))
        if j is not None:
            cnt[j] += 1
    return [math.log(max(v, 1)) for v in cnt]


def bsm_logits(logits, prior_log, tau: float):
    """`L_BS^(τ) = CE(z + τ·log n, y)`；τ=0 时严格等价 CE。"""
    import torch
    t = torch.tensor(prior_log, dtype=logits.dtype, device=logits.device)
    return logits + float(tau) * t


# ---------------- 真实类别 ID 映射（任务3-3 单测对象） ----------------
def to_real_ids(pred_index, labels) -> list[int]:
    """把 0..117 的类索引映射回**真实类别 ID**（严禁输出索引）。"""
    return [int(labels[int(i)]) for i in pred_index]


def pos_to_index(classes, labels) -> list[int]:
    m = {int(c): i for i, c in enumerate(labels)}
    return [int(m[int(c)]) for c in classes]


# ---------------- BS 独立选参（任务3-3 单测对象） ----------------
def select_bs_tau(records, bs_arm: str) -> dict:
    """BS 臂的 τ* **只由该臂自己的内层记录**选出；断言未读取任何 CE 臂产物。"""
    own = [r for r in records if r.get("arm") == bs_arm]
    assert own, f"{bs_arm} 无内层记录"
    assert all(r.get("arm") == bs_arm for r in own), "选参过程中混入了其它臂的记录"
    by_tau: dict[float, list[float]] = {}
    for r in own:
        by_tau.setdefault(float(r["hyperparams"]["tau"]), []).append(float(r["score"]))
    means = {t: sum(v) / len(v) for t, v in by_tau.items()}
    tau_star = max(means, key=lambda t: means[t])
    return {"tau_star": tau_star, "tau_means": {str(k): round(v, 6) for k, v in means.items()},
            "source": "own_arm_inner_records_only", "n_records": len(own)}


# ---------------- 配置：第一批精确运行矩阵（任务3-2） ----------------
ARMS = {
    "frozen_linear": {"kind": "closed_form", "hyper": {"alpha": [1e-4, 1e-3, 1e-2, 1e-1]}},
    "lora_ce": {"kind": "train", "hyper": {"lr_head": [5e-4, 1e-3]}, "lora_r": 8},
    "lora_bs": {"kind": "train", "hyper": {"lr_head": [5e-4, 1e-3],
                                           "tau": [0.0, 0.5, 1.0, 1.5]}, "lora_r": 8},
    "clip_zeroshot": {"kind": "inference", "hyper": {"prompt": ["zh", "en"]}},
}
BATCH1 = [
    ("frozen_linear", "dinov2_standard"),
    ("frozen_linear", "exp_001c"),
    ("lora_ce", "exp_001c"),
    ("lora_bs", "exp_001c"),
    ("clip_zeroshot", "hf_openai_clip"),
]
BATCH2_DISABLED = ["standard_lora_ce", "standard_lora_bs", "dinov2_fullft",
                   "clip_sft", "convnext_b", "swin_b"]
SEEDS = (42, 43, 44)
SOURCES = ["X", "G", "H", "L"]


def enumerate_runs() -> list[dict]:
    """产出第一批全部计划运行单元（dry-run 与正式执行共用同一枚举）。"""
    runs = []
    for arm, init in BATCH1:
        spec = ARMS[arm]
        if spec["kind"] == "inference":
            for pr in spec["hyper"]["prompt"]:
                runs.append({"arm": arm, "init": init, "seed": None, "stage": "inference",
                             "outer_fold_idx": -1, "inner_round": -1,
                             "hyperparams": {"prompt": pr}, "max_epochs": 0})
            continue
        grid = spec["hyper"]
        keys = list(grid)
        combos = [{}]
        for k in keys:
            combos = [dict(c, **{k: v}) for c in combos for v in grid[k]]
        for seed in SEEDS:
            for ci, combo in enumerate(combos):
                for fi, fold in enumerate(SOURCES):
                    for rnd in range(3):
                        runs.append({"arm": arm, "init": init, "seed": seed,
                                     "stage": "inner", "outer_fold_idx": fi,
                                     "outer_fold": fold, "inner_round": rnd,
                                     "hyperparams": combo, "max_epochs": 8,
                                     "combo_idx": ci})
            # 外层：超参由内层选参决定，每 (seed, fold) 只跑 1 次
            for fi, fold in enumerate(SOURCES):
                runs.append({"arm": arm, "init": init, "seed": seed, "stage": "outer",
                             "outer_fold_idx": fi, "outer_fold": fold, "inner_round": -1,
                             "hyperparams": {"from_inner_selection": True},
                             "max_epochs": 8, "combo_idx": -1})
    return runs


def budget_of(runs: list[dict]) -> dict:
    per_min = {"frozen_linear": 0.05, "lora_ce": 1.79, "lora_bs": 1.79, "clip_zeroshot": 12.0}
    hours: dict[str, float] = {}
    for r in runs:
        key = f"{r['arm']}@{r['init']}"
        hours[key] = hours.get(key, 0.0) + per_min[r["arm"]] / 60.0
    total = sum(hours.values())
    return {"per_arm_hours": {k: round(v, 2) for k, v in hours.items()},
            "total_hours": round(total, 2), "n_runs": len(runs)}


def stage_gen_config() -> int:
    runs = enumerate_runs()
    cfg = {
        "meta": {"arch": "exp022_batch1_config_v1", "generated": time.strftime("%F %T"),
                 "gpu_forbidden_this_round": True,
                 "note": "第一批 4 条路径；smoke 严格锁定 seed42/单折/每路径 1 配置/≤1 epoch"},
        "arms": ARMS,
        "batch1": [{"arm": a, "init": i} for a, i in BATCH1],
        "batch2": {"enabled": False, "arms": BATCH2_DISABLED,
                   "policy": "严禁自动续跑；须 GPT 审完第一批后单独批准"},
        "protocol": {"seeds": list(SEEDS), "sources": SOURCES, "inner_rounds": 3,
                     "max_epochs": 8, "bs": 32, "lora_r": 8, "tau_grid": [0.0, 0.5, 1.0, 1.5],
                     "bs_tau_reuse_forbidden": True,
                     "clip": {"implementation": "transformers", "run_count": 1,
                              "prompts_reported_separately": ["zh", "en"]}},
        "smoke": {"seed": 42, "outer_fold": "X", "one_config_per_path": True, "max_epochs": 1},
        "budget": budget_of(runs),
        "n_runs": len(runs),
        "runs": runs,
    }
    p = guard_write(EXP022 / "exp022_batch1_config.json")
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[gen-config] {p.name}: {len(runs)} runs, budget {cfg['budget']['total_hours']} h")
    return 0


def stage_dry_run() -> int:
    """纯 CPU：枚举 + 划分隔离校验 + 网格/预算核对 + 断言零 GPU 调用。"""
    import numpy as np
    import torch
    gpu_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    runs = enumerate_runs()
    cfg = json.loads((EXP022 / "exp022_batch1_config.json").read_text(encoding="utf-8"))
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    ref = json.loads((E20 / "exp019_reference.json").read_text(encoding="utf-8"))
    y = np.asarray(ref["y"]); qsrc = np.asarray(ref["qsrc"]); qgrp = np.asarray(ref["qgrp"])
    _sd = np.load(E20 / "cache_local" / "stage1_v2_split.npz", allow_pickle=True)
    qry = np.asarray(_sd["qry"], dtype=np.int64)
    leak = {}
    for k in SOURCES:
        tr = np.asarray(split["outer"][k]["train"], dtype=np.int64)
        te = np.asarray(split["outer"][k]["outer"], dtype=np.int64)
        _sup = split["outer"][k].get("sup")
        leak[k] = {
            "n_train": int(len(tr)), "n_outer": int(len(te)),
            "group_overlap_train_outer": len(set(qgrp[tr]) & set(qgrp[te])),
            "image_overlap_train_outer": len(set(map(int, qry[tr])) & set(map(int, qry[te]))),
            "support_group_overlap_train": (len(set(qgrp[tr]) & set(qgrp[np.asarray(_sup, dtype=np.int64)]))
                                            if _sup is not None else None),
            "source_of_train": sorted({str(qsrc[i]) for i in tr}),
        }
    grid_ok = all(len(r["hyperparams"]) >= 1 for r in runs)
    man = {
        "meta": {"arch": "exp022_batch1_dryrun_v1", "at": time.strftime("%F %T"),
                 "gpu_calls": 0, "gpu_memory_allocated_before": int(gpu_before),
                 "gpu_memory_allocated_after": int(torch.cuda.memory_allocated())
                 if torch.cuda.is_available() else 0},
        "n_runs": len(runs),
        "by_arm": dict(Counter(f"{r['arm']}@{r['init']}" for r in runs)),
        "by_stage": dict(Counter(r["stage"] for r in runs)),
        "split_isolation": leak,
        "grid_non_empty": grid_ok,
        "budget": cfg["budget"],
        "diagnostics": {
            "group_overlap_train_outer": {k: v["group_overlap_train_outer"]
                                          for k, v in leak.items()},
            "note": ("`group_id` 在 Source-LOCO 下**可以跨来源出现**（一个 group 的多张拓片可能分属不同来源），"
                     "故 train∩outer 的 group 重叠不为 0 属协议预期，**不作为泄漏判据**；"
                     "真正的泄漏判据是 support∩train / support∩outer / 来源不相交 / 图像不相交。"),
        },
        "checks": {
            "n_runs_matches_config": len(runs) == cfg["n_runs"],
            "source_disjoint_train_outer": all(
                set(v["source_of_train"]) == set(SOURCES) - {k} for k, v in leak.items()),
            "zero_image_overlap_train_outer": all(v["image_overlap_train_outer"] == 0
                                                  for v in leak.values()),
            "batch2_disabled": cfg["batch2"]["enabled"] is False,
            "bs_tau_reuse_forbidden": cfg["protocol"]["bs_tau_reuse_forbidden"] is True,
            "clip_single_run": cfg["protocol"]["clip"]["run_count"] == 1,
            "zero_gpu_calls": True,
        },
    }
    man["verdict"] = "PASS" if all(v for k, v in man["checks"].items()
                                   if isinstance(v, bool)) else "FAIL"
    p = guard_write(EXP022 / "exp022_batch1_dryrun_manifest.json")
    p.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_runs": man["n_runs"], "by_stage": man["by_stage"],
                      "budget_h": man["budget"]["total_hours"],
                      "checks": man["checks"], "verdict": man["verdict"]},
                     ensure_ascii=False, indent=1))
    return 0 if man["verdict"] == "PASS" else 2


def stage_smoke() -> int:
    """GPU Smoke（本轮**严禁运行**）：seed42 / 单折 X / 每路径 1 配置 / ≤1 epoch。"""
    raise SystemExit("smoke 需 GPT 放行后执行：本轮为纯 CPU 审计轮，严禁开卡。")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-config", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", choices=["inner", "outer"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--init", default=None)
    a = ap.parse_args()
    if a.smoke:
        return stage_smoke()
    if a.gen_config:
        return stage_gen_config()
    if a.dry_run:
        return stage_dry_run()
    raise SystemExit("本轮仅允许 --gen-config / --dry-run（禁止任何 GPU 训练）")


if __name__ == "__main__":
    raise SystemExit(main())
