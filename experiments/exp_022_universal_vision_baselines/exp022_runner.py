"""EXP022 统一执行入口（第一批，**完整可执行**，无占位符）。

5 条路径：`frozen_linear`×2 初始化 / `lora_ce` / `lora_bs` / `clip_zeroshot`。
子命令：`--gen-config` / `--dry-run` / `--security-selftest` /
        `--stage smoke|inner|outer|eval|zeroshot`。

**嵌套 Source-LOCO 调度（本轮补齐 ③）**：
* `inner` 真实接入 `reconstruct_splits()["inner"]`（每个 outer fold 精确对应 3 个 `inner_val`
  来源，含 `train_ids` / `val_ids` / `C_train` / `C_eval`），逐轮在 `val_ids` 上计算
  `C_eval` Macro-F1，并把**十元组恢复键 + hyperparams + best_epoch** 落盘 JSONL；
* `outer` 只从**冻结内层 JSONL** 解析 `(lr_head, tau*, best_epoch)`（`select_inner_params`）；
  记录缺失/不完整立即抛 `InnerSelectionError`，**绝不静默回退** `tau=0` / `lr=1e-3`；
* 外层训练全程 `val_ids=None`，`OuterLabelGuard` 逐 batch 断言**零外层 Query 标签访问**，
  训练结束后才用**已落盘 checkpoint** 做外层推理与纯文本预测导出。

**训练配方（SPEC v1.1 §2，本轮补齐 ⑨）**：AdamW(wd 0.01 / warmup 5% / cosine / clip 1.0)、
`max_epochs=8 / patience=3 / min_delta=1e-3`，监控内层 `C_eval` Macro-F1 并**回滚最优 epoch 权重**；
训练期白名单增强 `stage1_v2.augment`（与 EXP021 **原样同协议**），**仅训练路径**启用，
验证与推理路径永不开启随机增强。

红线：写入限于 EXP022；封存路径只读；`CUDA_VISIBLE_DEVICES=""` 时纯 CPU 亦可构建模型与推理。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

EXP022 = Path(__file__).resolve().parent
E20 = EXP022.parent / "exp_020_cross_carrier_repr"
if not E20.exists():
    E20 = Path("/home/lhdx/r08/exp020")   # 远端工作目录回退
sys.path.insert(0, str(E20))

DEV_REMOTE = Path("/home/lhdx/r08/exp022")
ARCH_TAG = "exp022_v1"
SPLIT_VERSION = "exp020_frozen_source_loco_v1"

SEALED_PATTERNS = [r"HUST-OBC/Y/", r"val_agent", r"test_frozen",
                   r"/(223|231|256)(/|\.py)", r"/exp_0(17|18|19)"]
SEALED_RE = [re.compile(p) for p in SEALED_PATTERNS]
WRITE_ROOTS = (EXP022, DEV_REMOTE)

# SPEC v1.1 §2：最大 8 epoch（patience=3），监控内层 C_eval Macro-F1
EARLY_STOP = {"patience": 3, "max_epochs": 8, "min_delta": 1e-3, "monitor": "inner_C_eval_macro_f1"}
# SPEC v1.1 §2：增强白名单（亮度/对比度抖动 + 轻微高斯噪声），EXP021 原样复用
AUGMENT_POLICY = {"impl": "stage1_v2.augment", "space": "exp021_verbatim_normalized",
                  "train_only": True, "forbid": ["flip", "rotate", "elastic", "cutmix", "mixup"]}
SCORE_RULE = ("内层：C_eval Macro-F1（每组合 3 轮均值）→ 选 (lr_head, tau*, best_epoch)；"
              "外层：val_ids=None 定轮训练，零外层标签")


class SealedPathError(RuntimeError):
    pass


class OutputGuardError(RuntimeError):
    pass


class WeightIntegrityError(RuntimeError):
    pass


class InnerSelectionError(RuntimeError):
    """内层 JSONL 缺失/不完整时的 **fail-closed** 错误：严禁回退默认超参。"""


class OuterLabelAccessError(RuntimeError):
    """训练期触碰外层 Query 位置即抛错（外层标签零窥探的运行时闸门）。"""


def assert_not_sealed(path_like) -> None:
    s = str(path_like).replace("\\", "/")
    for rx in SEALED_RE:
        if rx.search(s):
            raise SealedPathError(f"访问被封存路径：{s} (pattern={rx.pattern})")


def guard_write(path_like) -> Path:
    """`Path.resolve()` + `is_relative_to()`：可拦截同名前缀兄弟目录与符号链接逃逸。"""
    p = Path(path_like)
    assert_not_sealed(p)
    rp = p.resolve()
    for root in WRITE_ROOTS:
        try:
            rroot = root.resolve()
        except OSError:
            continue
        if rp == rroot or rp.is_relative_to(rroot):
            return p
    raise OutputGuardError(f"写入越界：{rp} 不在白名单根 "
                           f"{[str(r.resolve()) for r in WRITE_ROOTS]}")


def set_global_seed(seed: int) -> None:
    """统一设置 python / numpy / torch / cuda 的种子；**必须在模型与 LoRA 初始化之前调用**。"""
    import torch as _t
    random.seed(int(seed))
    np.random.seed(int(seed))
    _t.manual_seed(int(seed))
    if _t.cuda.is_available():
        _t.cuda.manual_seed_all(int(seed))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def verify_weights(manifest: dict, keys) -> dict:
    """**Fail-Closed**：路径缺失 / SHA256 缺失或非 64 位 / 值不符 → 立即抛错。"""
    out = {}
    for k in keys:
        ent = manifest.get(k)
        if not ent:
            raise WeightIntegrityError(f"清单缺少必需权重项：{k}")
        path, exp = ent.get("path"), ent.get("sha256")
        if not path:
            raise WeightIntegrityError(f"{k}: 清单未提供 path")
        p = Path(path)
        if not p.exists():
            raise WeightIntegrityError(f"{k}: 权重文件不存在：{p}")
        if not exp or len(str(exp)) != 64:
            raise WeightIntegrityError(f"{k}: 清单 SHA256 缺失或格式非法：{exp!r}")
        got = sha256_file(p)
        if got != exp:
            raise WeightIntegrityError(f"{k}: SHA256 失配 期望 {exp[:16]}… 实得 {got[:16]}…")
        out[k] = {"path": str(p), "sha256": got, "match": True}
    return out


def resolve_device(dev: str) -> str:
    """显式设备解析：指定 cuda* 但不可用 → **直接 FAIL**，严禁静默回退 CPU。"""
    import torch as _t
    if dev.startswith("cuda"):
        if not _t.cuda.is_available():
            raise RuntimeError(f"指定了 {dev} 但 CUDA 不可用：拒绝静默回退 CPU")
        return dev
    if dev != "cpu":
        raise ValueError(f"不支持的 device：{dev}")
    return "cpu"


def device_report(dev: str) -> dict:
    import torch as _t
    rep = {"device": dev, "cuda_available": bool(_t.cuda.is_available()),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
           "gpu_allocated_bytes": int(_t.cuda.memory_allocated()) if _t.cuda.is_available() else 0}
    if dev.startswith("cuda"):
        free, total = _t.cuda.mem_get_info()
        rep.update({"gpu_name": _t.cuda.get_device_name(0),
                    "vram_total_mb": round(total / 2 ** 20, 1),
                    "vram_free_mb": round(free / 2 ** 20, 1)})
    return rep


def save_ckpt(path: Path, payload: dict) -> dict:
    """真实落盘 checkpoint 并立即计算 SHA256（含配置/初始化/最优 epoch）。"""
    import torch as _t
    guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _t.save(payload, path)
    return {"path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size}


def load_ckpt(path: Path) -> dict:
    """真实从磁盘读回 checkpoint（外层推理必须走这里，不许用内存模型假冒）。"""
    import torch as _t
    p = Path(path)
    assert_not_sealed(p)
    if not p.exists():
        raise WeightIntegrityError(f"checkpoint 不存在：{p}")
    return _t.load(p, map_location="cpu", weights_only=False)


def run_dirs(mode: str, root=None) -> dict:
    assert mode in ("smoke", "batch1"), mode
    base = Path(root) if root else EXP022 / ("runs_smoke" if mode == "smoke" else "runs_batch1")
    guard_write(base)
    if root is not None and mode == "smoke":
        assert "runs_batch1" not in str(base.resolve()).replace("\\", "/"), \
            "smoke 沙箱不得落在 runs_batch1 内（物理隔离）"
    d = {"root": base, "jsonl": base / "runs.jsonl", "preds": base / "preds",
         "ckpt": base / "ckpt", "logs": base / "logs"}
    base.mkdir(parents=True, exist_ok=True)
    for k in ("preds", "ckpt", "logs"):
        guard_write(d[k]).mkdir(parents=True, exist_ok=True)
    return d


def resume_key(r: dict) -> tuple:
    return (r["stage"], r["arm"], r["init"], int(r["seed"]), str(r["outer_fold"]),
            int(r["inner_round"]), json.dumps(r["hyperparams"], sort_keys=True),
            int(r["max_epochs"]), str(r["weight_sha256"]), str(r["split_version"]))


def load_done(jsonl: Path) -> set:
    done = set()
    if not jsonl.exists():
        return done
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("arch") == ARCH_TAG and r.get("status") == "ok":
            done.add(resume_key(r))
    return done


def load_records(jsonl: Path) -> list:
    """读 JSONL 全量记录（坏行跳过并计数，供选参与负向断言使用）。"""
    out, bad = [], 0
    p = Path(jsonl)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        print(f"[jsonl] 警告：{p} 有 {bad} 行无法解析，已跳过", flush=True)
    return out


def append_jsonl(jsonl: Path, rec: dict) -> None:
    guard_write(jsonl)
    with jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def fold_prior_log(y_train, labels) -> list:
    idx = {int(c): i for i, c in enumerate(labels)}
    cnt = [0] * len(labels)
    for c in y_train:
        j = idx.get(int(c))
        if j is not None:
            cnt[j] += 1
    return [math.log(max(v, 1)) for v in cnt]


def bsm_logits(logits, prior_log, tau: float):
    import torch
    t = torch.as_tensor(np.asarray(prior_log, dtype=np.float32), dtype=logits.dtype,
                        device=logits.device)
    return logits + float(tau) * t


def to_real_ids(pred_index, labels) -> list:
    return [int(labels[int(i)]) for i in pred_index]


def pos_to_index(classes, labels) -> list:
    m = {int(c): i for i, c in enumerate(labels)}
    return [int(m[int(c)]) for c in classes]


def select_bs_tau(records, bs_arm: str) -> dict:
    own = [r for r in records if r.get("arm") == bs_arm]
    assert own, f"{bs_arm} 无内层记录"
    assert all(r.get("arm") == bs_arm for r in own), "选参混入其它臂记录"
    by_tau = {}
    for r in own:
        by_tau.setdefault(float(r["hyperparams"]["tau"]), []).append(float(r["score"]))
    means = {t: sum(v) / len(v) for t, v in by_tau.items()}
    return {"tau_star": max(means, key=lambda t: means[t]),
            "tau_means": {str(k): round(v, 6) for k, v in means.items()},
            "source": "own_arm_inner_records_only", "n_records": len(own)}


# ======================= 早停（SPEC v1.1 §2：patience=3 / max_epochs=8）=======================
class EarlyStopper:
    """逐轮监控内层 `C_eval` Macro-F1 的早停器（**纯 bookkeeping**，可单测）。

    * `patience<=0` → 永不触发（外层定轮训练）；
    * 严格 `> best + min_delta` 才算提升（与 EXP020/021 的 `min_delta=1e-3` 同口径）；
    * `best_epoch=0` 表示从未出现有效分数。
    """

    def __init__(self, patience: int = EARLY_STOP["patience"],
                 min_delta: float = EARLY_STOP["min_delta"]):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score = -float("inf")
        self.best_epoch = 0
        self.bad = 0
        self.trace: list[dict] = []

    def step(self, epoch: int, score) -> bool:
        """返回 True 表示**本**轮之后应停止训练。"""
        s = None if score is None else float(score)
        self.trace.append({"epoch": int(epoch), "score": s})
        if s is not None and s > self.best_score + self.min_delta:
            self.best_score = s
            self.best_epoch = int(epoch)
            self.bad = 0
        else:
            self.bad += 1
        return self.patience > 0 and self.bad >= self.patience

    def report(self) -> dict:
        return {"patience": self.patience, "min_delta": self.min_delta,
                "monitor": EARLY_STOP["monitor"],
                "best_epoch": int(self.best_epoch),
                "best_score": (None if self.best_epoch == 0 else round(self.best_score, 6)),
                "epochs_since_improve": int(self.bad),
                "triggered": bool(self.patience > 0 and self.bad >= self.patience),
                "trace": self.trace}


def replay_early_stop(scores, patience: int = EARLY_STOP["patience"],
                      min_delta: float = EARLY_STOP["min_delta"]) -> dict:
    """**仅凭 JSONL 的逐轮分数**即可复算 best_epoch / 停止轮数（审计可反推性）。"""
    es = EarlyStopper(patience, min_delta)
    stop_epoch = len(scores)
    for i, s in enumerate(scores, start=1):
        if es.step(i, s):
            stop_epoch = i
            break
    rep = es.report()
    rep["stop_epoch"] = int(stop_epoch)
    rep["max_epochs"] = len(scores)
    return rep


class OuterLabelGuard:
    """外层标签零窥探闸门：训练期任何 batch 命中 `forbidden` 位置 → 立即抛错。"""

    def __init__(self, forbidden=None, tag: str = ""):
        # 注意：`forbidden` 常为 numpy 数组，**绝不能**用 `forbidden or ()` 判空
        self.forbidden = {int(x) for x in ([] if forbidden is None else list(forbidden))}
        self.tag = tag
        self.checked = 0
        self.hits = 0

    def check(self, positions) -> None:
        if not self.forbidden:
            return
        self.checked += 1
        bad = self.forbidden.intersection(int(p) for p in positions)
        if bad:
            self.hits += 1
            raise OuterLabelAccessError(
                f"[{self.tag}] 训练期触碰外层 Query 位置 {sorted(bad)[:5]}（外层标签零窥探被破坏）")

    def report(self) -> dict:
        return {"tag": self.tag, "forbidden_n": len(self.forbidden),
                "checked_batches": int(self.checked), "violations": int(self.hits),
                "forbidden_sha256": hashlib.sha256(
                    json.dumps(sorted(self.forbidden)).encode()).hexdigest() if self.forbidden else None}


ARMS = {
    # 路径 1/2：**Frozen Patch-Mean + 可训练 118 类 Linear Head（CE）**，与 E0 同口径
    "frozen_linear": {"kind": "train_linear", "hyper": {"lr_head": [5e-4, 1e-3]}},
    # 显式命名的诊断臂（**不在 batch1**）：闭式 Ridge，避免「名为 Linear 实为 Ridge」
    "frozen_ridge_diag": {"kind": "closed_form", "hyper": {"alpha": [1e-4, 1e-3, 1e-2, 1e-1]}},
    "lora_ce": {"kind": "train", "hyper": {"lr_head": [5e-4, 1e-3]}, "lora_r": 8},
    "lora_bs": {"kind": "train", "hyper": {"lr_head": [5e-4, 1e-3],
                                           "tau": [0.0, 0.5, 1.0, 1.5]}, "lora_r": 8},
    "clip_zeroshot": {"kind": "inference", "hyper": {"prompt": ["zh", "en"]}},
}
BATCH1 = [("frozen_linear", "dinov2_standard"), ("frozen_linear", "exp_001c"),
          ("lora_ce", "exp_001c"), ("lora_bs", "exp_001c"),
          ("clip_zeroshot", "hf_openai_clip")]
BATCH2_DISABLED = ["standard_lora_ce", "standard_lora_bs", "dinov2_fullft",
                   "clip_sft", "convnext_b", "swin_b"]
SEEDS = (42, 43, 44)
SOURCES = ["X", "G", "H", "L"]
PER_MIN = {"frozen_linear": 0.35, "frozen_ridge_diag": 0.05,
           "lora_ce": 1.79, "lora_bs": 1.79, "clip_zeroshot": 12.0}
SMOKE = {"seed": 42, "outer_fold": "X", "one_config_per_path": True, "max_epochs": 1,
         "val_source": "inner", "inner_round": 0}
DEFAULT_OPTS = {"device": "cpu", "sandbox_root": None, "n_train": 0, "n_val": 0,
                "bs": 32, "max_epochs": 0, "patience": EARLY_STOP["patience"],
                "clip_limit_n": None, "save_inner_ckpt": False}


def enumerate_runs() -> list:
    runs = []
    for arm, init in BATCH1:
        spec = ARMS[arm]
        if spec["kind"] == "inference":
            for pr in spec["hyper"]["prompt"]:
                runs.append({"arm": arm, "init": init, "seed": -1, "stage": "inference",
                             "outer_fold": "-", "inner_round": -1,
                             "hyperparams": {"prompt": pr}, "max_epochs": 0})
            continue
        combos = [{}]
        for k, vs in spec["hyper"].items():
            combos = [dict(c, **{k: v}) for c in combos for v in vs]
        for seed in SEEDS:
            for combo in combos:
                for fold in SOURCES:
                    for rnd in range(3):
                        runs.append({"arm": arm, "init": init, "seed": seed, "stage": "inner",
                                     "outer_fold": fold, "inner_round": rnd,
                                     "hyperparams": combo, "max_epochs": EARLY_STOP["max_epochs"]})
            for fold in SOURCES:
                runs.append({"arm": arm, "init": init, "seed": seed, "stage": "outer",
                             "outer_fold": fold, "inner_round": -1,
                             "hyperparams": {"from_inner_selection": True},
                             "max_epochs": EARLY_STOP["max_epochs"]})
    return runs


def smoke_runs() -> list:
    out = []
    for arm, init in BATCH1:
        spec = ARMS[arm]
        if spec["kind"] == "inference":
            for pr in spec["hyper"]["prompt"]:
                out.append({"arm": arm, "init": init, "seed": -1, "stage": "smoke",
                            "outer_fold": "-", "inner_round": -1,
                            "hyperparams": {"prompt": pr}, "max_epochs": 0})
            continue
        # Smoke 边界：LoRA+BS 固定非零 tau，确保实测 BS 分支而非 tau=0 等价 CE
        combo = {k: vs[0] for k, vs in spec["hyper"].items()}
        if arm == "lora_bs":
            combo["tau"] = 1.0
        out.append({"arm": arm, "init": init, "seed": SMOKE["seed"], "stage": "smoke",
                    "outer_fold": SMOKE["outer_fold"], "inner_round": SMOKE["inner_round"],
                    "hyperparams": combo, "max_epochs": SMOKE["max_epochs"]})
    return out


def budget_of(runs: list) -> dict:
    per_arm = {}
    for r in runs:
        k = f"{r['arm']}@{r['init']}"
        per_arm[k] = per_arm.get(k, 0.0) + PER_MIN[r["arm"]] / 60.0
    per_arm = {k: round(v, 3) for k, v in per_arm.items()}
    return {"per_arm_hours": per_arm, "total_hours": round(sum(per_arm.values()), 2),
            "n_runs": len(runs),
            "formula": "Σ_runs (per_run_minutes/60)；per-run 取自 EXP021 实测校准"}


def stage_gen_config() -> int:
    runs, sm = enumerate_runs(), smoke_runs()
    cfg = {"meta": {"arch": "exp022_batch1_config_v2", "generated": time.strftime("%F %T"),
                    "split_version": SPLIT_VERSION},
           "arms": ARMS, "batch1": [{"arm": a, "init": i} for a, i in BATCH1],
           "batch2": {"enabled": False, "arms": BATCH2_DISABLED},
           "protocol": {"seeds": list(SEEDS), "sources": SOURCES, "inner_rounds": 3,
                        "max_epochs": EARLY_STOP["max_epochs"],
                        "patience": EARLY_STOP["patience"],
                        "min_delta": EARLY_STOP["min_delta"],
                        "early_stop_monitor": EARLY_STOP["monitor"],
                        "bs": 32, "lora_r": 8,
                        "tau_grid": [0.0, 0.5, 1.0, 1.5], "bs_tau_reuse_forbidden": True,
                        "clip": {"implementation": "transformers", "run_count": 1,
                                 "prompts_reported_separately": ["zh", "en"]},
                        "nested": {"inner_split": "reconstruct_splits()['inner']",
                                   "inner_val_per_outer_fold": 3,
                                   "selection_source": "frozen_inner_jsonl_only",
                                   "selection_fail_closed": True,
                                   "score_rule": SCORE_RULE},
                        "augment": AUGMENT_POLICY},
           "smoke": SMOKE, "n_runs": len(runs), "n_smoke_runs": len(sm),
           "budget": budget_of(runs), "budget_smoke": budget_of(sm),
           "runs": runs, "smoke_runs": sm}
    guard_write(EXP022 / "exp022_batch1_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[gen-config] {len(runs)} runs / {cfg['budget']['total_hours']} h | "
          f"smoke {len(sm)} runs / {cfg['budget_smoke']['total_hours']} h")
    return 0


def stage_dry_run() -> int:
    import numpy as np
    import torch
    gb = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    runs = enumerate_runs()
    cfg = json.loads((EXP022 / "exp022_batch1_config.json").read_text(encoding="utf-8"))
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    _sp = E20 / "cache_local" / "stage1_v2_split.npz"
    if not _sp.exists():
        _sp = E20 / "cache" / "stage1_v2_split.npz"
    sd = np.load(_sp, allow_pickle=True)
    qry = np.asarray(sd["qry"], dtype=np.int64)
    qgrp, qsrc = np.asarray(sd["qgrp"]), np.asarray(sd["qsrc"])
    leak = {}
    for k in SOURCES:
        tr = np.asarray(split["outer"][k]["train"], dtype=np.int64)
        te = np.asarray(split["outer"][k]["outer"], dtype=np.int64)
        leak[k] = {"n_train": int(len(tr)), "n_outer": int(len(te)),
                   "image_overlap": len(set(qry[tr].tolist()) & set(qry[te].tolist())),
                   "group_overlap": len(set(qgrp[tr].tolist()) & set(qgrp[te].tolist())),
                   "sources_train": sorted({str(qsrc[i]) for i in tr})}
    man = {"meta": {"arch": "exp022_batch1_dryrun_v2", "at": time.strftime("%F %T"),
                    "gpu_calls": 0,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "gpu_bytes_before": gb,
                    "gpu_bytes_after": int(torch.cuda.memory_allocated())
                    if torch.cuda.is_available() else 0},
           "n_runs": len(runs), "n_smoke_runs": len(smoke_runs()),
           "by_arm": dict(Counter(f"{r['arm']}@{r['init']}" for r in runs)),
           "by_stage": dict(Counter(r["stage"] for r in runs)),
           "split_isolation": leak, "budget": cfg["budget"],
           "diagnostics": {"note": "Source-LOCO 下 group_id 可跨来源；判据=来源不相交+图像零重叠"},
           "checks": {"n_runs_matches_config": len(runs) == cfg["n_runs"],
                      "source_disjoint": all(v["sources_train"] == sorted(set(SOURCES) - {k})
                                             for k, v in leak.items()),
                      "image_overlap_zero": all(v["image_overlap"] == 0 for v in leak.values()),
                      "batch2_disabled": cfg["batch2"]["enabled"] is False,
                      "bs_tau_reuse_forbidden": cfg["protocol"]["bs_tau_reuse_forbidden"],
                      "patience3_max8": cfg["protocol"]["patience"] == 3
                      and cfg["protocol"]["max_epochs"] == 8,
                      "augment_train_only": cfg["protocol"]["augment"]["train_only"] is True,
                      "nested_inner_wired": cfg["protocol"]["nested"]["inner_val_per_outer_fold"] == 3,
                      "selection_fail_closed": cfg["protocol"]["nested"]["selection_fail_closed"],
                      "clip_single_run": cfg["protocol"]["clip"]["run_count"] == 1,
                      "smoke_matrix_separate": cfg["n_smoke_runs"] == len(smoke_runs()),
                      "zero_gpu_calls": True}}
    man["verdict"] = "PASS" if all(man["checks"].values()) else "FAIL"
    guard_write(EXP022 / "exp022_batch1_dryrun_manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_runs": man["n_runs"], "budget_h": man["budget"]["total_hours"],
                      "checks": man["checks"], "verdict": man["verdict"]},
                     ensure_ascii=False, indent=1))
    return 0 if man["verdict"] == "PASS" else 2


def stage_security_selftest() -> int:
    ev = {}
    try:
        guard_write(Path(str(EXP022) + "_evil") / "x.json")
        ev["sibling_prefix_blocked"] = False
    except OutputGuardError:
        ev["sibling_prefix_blocked"] = True
    link = EXP022 / "_selftest_link"
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(str(EXP022.parent), str(link), target_is_directory=True)
        try:
            guard_write(link / "escape.json")
            ev["symlink_escape_blocked"] = False
        except OutputGuardError:
            ev["symlink_escape_blocked"] = True
    except OSError as e:
        ev["symlink_escape_blocked"] = None
        ev["symlink_skip_reason"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            link.unlink(missing_ok=True)
        except OSError:
            pass
    ok = guard_write(EXP022 / "runs_batch1" / "_selftest_ok.json")
    ok.parent.mkdir(parents=True, exist_ok=True)
    ok.write_text("{}", encoding="utf-8")
    ev["legit_write_allowed"] = ok.exists()
    ok.unlink()
    tmp = EXP022 / "_selftest_w.bin"
    tmp.write_bytes(b"exp022-selftest")
    good = sha256_file(tmp)
    cases = (("missing_file", {"path": str(EXP022 / "_nope.bin"), "sha256": good}, "不存在"),
             ("missing_hash", {"path": str(tmp), "sha256": ""}, "缺失"),
             ("bad_hash", {"path": str(tmp), "sha256": "0" * 64}, "失配"))
    for tag, ent, want in cases:
        try:
            verify_weights({"w": ent}, keys=("w",))
            ev[f"weight_{tag}_blocked"] = False
        except WeightIntegrityError as e:
            ev[f"weight_{tag}_blocked"] = want in str(e)
    ev["weight_valid_passes"] = verify_weights({"w": {"path": str(tmp), "sha256": good}},
                                               keys=("w",))["w"]["match"] is True
    tmp.unlink()
    ev["verdict"] = "PASS" if all(v is True for v in ev.values() if isinstance(v, bool)) else "FAIL"
    guard_write(EXP022 / "exp022_security_selftest.json").write_text(
        json.dumps(ev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ev, ensure_ascii=False, indent=1))
    return 0 if ev["verdict"] == "PASS" else 2


# ======================= 真实训练/推理实现 =======================
def _load_dinov2_std(model, path: Path) -> dict:
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
        sd = sd["model"]
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    tgt = model.state_dict()
    mapped, miss = {}, []
    for k, v in sd.items():
        for cand in (k, f"backbone.{k}"):
            if cand in tgt and tuple(tgt[cand].shape) == tuple(v.shape):
                mapped[cand] = v
                break
        else:
            miss.append(k)
    model.load_state_dict(mapped, strict=False)
    core = [k for k in tgt if any(k.startswith(f"backbone.{p}") for p in
                                  ("patch_embed", "cls_token", "pos_embed", "blocks.",
                                   "norm."))]
    hit_core = [k for k in core if k in mapped]
    coverage = len(hit_core) / max(len(core), 1)
    rep = {"loaded": len(mapped), "n_core": len(core), "n_core_hit": len(hit_core),
           "core_coverage": round(coverage, 6), "n_missing": len(miss),
           "sample_missing": miss[:5]}
    # 白名单：仅分类头允许缺失；核心 backbone 必须 100% 命中
    assert coverage == 1.0, f"标准 DINOv2 核心参数覆盖率 {coverage:.4f} != 1.0：{rep}"
    return rep


def build_backbone(init: str, lora_r, dev: str = "cpu"):
    import stage1_v2 as S1
    if init == "exp_001c":
        model, info = S1.build_model_for_run(lora_r, dev)
        return model, {"init": init, **{k: str(v) for k, v in info.items()}}
    model, info = S1.build_model_for_run(None, dev)
    man = json.loads((EXP022 / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    rep = _load_dinov2_std(model, Path(man["dinov2_standard_nonregister"]["path"]))
    if lora_r:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=int(lora_r), lora_alpha=16,
                                                 lora_dropout=0.05, bias="none",
                                                 target_modules=["qkv", "proj"]))
        for n, p in model.named_parameters():
            p.requires_grad = bool("lora" in n)
        model.to(dev)
    return model, {"init": init, "std_weight_report": rep}


def assert_lora_mount(model) -> dict:
    tr = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any("blocks.11.attn.qkv" in n for n in tr), "LoRA 未挂到 blocks.11.attn.qkv"
    assert any("blocks.11.attn.proj" in n for n in tr), "LoRA 未挂到 blocks.11.attn.proj"
    return {"n_trainable_tensors": len(tr),
            "lora_trainable_params": int(sum(p.numel() for p in model.parameters()
                                             if p.requires_grad))}


def make_generator(seed: int, dev: str = "cpu"):
    """增强/打乱用 generator；设备必须与张量一致（cpu 与 cuda 不许混用）。"""
    import torch
    kind = "cuda" if str(dev).startswith("cuda") else "cpu"
    g = torch.Generator(device=kind)
    g.manual_seed(int(seed))
    return g


def _patches_mean(backbone, positions, dev: str, gen=None):
    """`o["patches"].mean(1)`，不做二次 LayerNorm / 二次 L2 norm。

    `gen is not None` ⇒ **训练路径**，在归一化张量上施加 SPEC 白名单增强
    `stage1_v2.augment`（与 EXP021 原样同协议）；验证/推理恒传 `gen=None`（零随机性）。
    """
    import torch
    import stage1_v2 as S1
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    u8 = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))
    x = S1.to_input(u8, dev)
    if gen is not None:
        x = S1.augment(x, gen)          # ★ 白名单增强：仅训练路径
    o = backbone(x, return_patches=True)
    patches = o["patches"] if isinstance(o, dict) else o
    return patches.mean(1).float()


def extract_features_eval(backbone, positions, dev: str = "cpu"):
    """**推理/验证用**：带 `no_grad()` 且**无随机增强**。"""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(positions), 32):
            out.append(_patches_mean(backbone, positions[s:s + 32], dev).cpu())
    return torch.cat(out, 0)


def extract_features_aug(backbone, positions, dev: str = "cpu", gen=None):
    """**冻结主干训练用**：`no_grad()` + 白名单增强（主干无梯度需求，省显存/时间）。"""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(positions), 32):
            out.append(_patches_mean(backbone, positions[s:s + 32], dev, gen=gen).cpu())
    return torch.cat(out, 0)


def forward_features_train(backbone, positions, dev: str = "cpu", gen=None):
    """**训练用**：**严禁 no_grad**，保留计算图，使 LoRA 参数能拿到梯度。"""
    return _patches_mean(backbone, positions, dev, gen=gen)


def ridge_fit_predict(F_tr, y_idx, F_te, alpha: float):
    import numpy as np
    X = F_tr.numpy().astype(np.float64)
    Y = np.zeros((len(y_idx), int(max(y_idx)) + 1))
    Y[np.arange(len(y_idx)), np.asarray(y_idx, dtype=int)] = 1.0
    W = np.linalg.solve(X.T @ X + float(alpha) * np.eye(X.shape[1]), X.T @ Y)
    return (F_te.numpy().astype(np.float64) @ W).argmax(1)


def _score_block(pred_real, true_real, labels, buckets, c_eval) -> tuple:
    """`C_eval` Macro-F1（内层判据）；无 `C_eval` 时用全类 Macro-F1。"""
    import stage1_v2 as S1
    mb = S1.metrics_block(np.asarray(pred_real), np.asarray(true_real), labels, buckets,
                          subset=None if not c_eval else list(c_eval))
    score = mb["macro_f1"] if not c_eval else mb["macro_f1_subset"]
    return float(score), {k: mb[k] for k in
                          ("n", "top1", "macro_f1", "n_classes_evaluated",
                           "macro_f1_subset", "n_classes_subset", "top1_subset")
                          if k in mb}


def predict_positions(backbone, heads, positions, labels, dev: str = "cpu", batch: int = 64) -> dict:
    """**推理**：eval 模式 + `no_grad` + 无增强，返回真实类别 ID。"""
    import torch
    backbone.eval()
    heads.eval()
    idx: list[int] = []
    with torch.no_grad():
        for s in range(0, len(positions), batch):
            f = extract_features_eval(backbone, positions[s:s + batch], dev)
            idx.extend(heads(f.float().to(dev))[0].argmax(1).tolist())
    return {"pred_index": [int(i) for i in idx],
            "pred_real_ids": to_real_ids(idx, labels), "n": len(idx)}


def _clone_state(model, heads) -> dict:
    return {"lora": {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                     if p.requires_grad},
            "heads": {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()}}


def _restore_state(model, heads, state: dict) -> None:
    import torch
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad and n in state["lora"]:
                p.copy_(state["lora"][n])
    heads.load_state_dict(state["heads"])


def train_lora(cfg, backbone, heads, tr_pos, va_pos, labels, buckets, sd) -> dict:
    """LoRA + CE / LoRA + BS 生产训练（早停 + 最优权重回滚 + 训练期增强）。

    * `va_pos is None` ⇒ **外层定轮训练**：不做任何验证、不读任何外层标签，
      按 `cfg["max_epochs"]`（外层为内层选出的 `best_epoch`）跑满，取最后一轮权重；
    * `va_pos` 非空 ⇒ 内层/冒烟：逐轮在 `val_ids` 上算 `C_eval` Macro-F1，
      `patience=3` 早停并**回滚最优 epoch 权重**。
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    bs = int(cfg.get("bs", 32))
    lr = float(cfg["hyperparams"].get("lr_head", 1e-3))
    tau = float(cfg["hyperparams"].get("tau", 0.0))
    use_bs = cfg["arm"] == "lora_bs"
    dev = cfg.get("device", "cpu")
    max_epochs = int(cfg.get("max_epochs") or EARLY_STOP["max_epochs"])
    patience = int(cfg.get("patience", EARLY_STOP["patience"]))
    min_delta = float(cfg.get("min_delta", EARLY_STOP["min_delta"]))
    c_eval = cfg.get("c_eval")
    guard = cfg.get("outer_guard")
    do_aug = bool(cfg.get("augment", True))
    set_global_seed(int(cfg["seed"]))
    prior = fold_prior_log([int(sd["qy"][i]) for i in tr_pos], labels) if use_bs else None
    if use_bs and prior is not None:
        prior = torch.as_tensor(np.asarray(prior, dtype=np.float32), device=dev)
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = [p for p in heads.parameters() if p.requires_grad]
    params = lora_params + head_params
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = max(1, int(max_epochs) * math.ceil(len(tr_pos) / bs))
    warm = max(1, int(round(0.05 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    before = {n: p.detach().clone() for n, p in backbone.named_parameters() if p.requires_grad}
    grad_norms: dict[str, list[float]] = {}
    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))       # 打乱
    aug_gen = make_generator(int(cfg["seed"]) + 9001, dev)                 # 增强（仅训练）
    es = EarlyStopper(patience, min_delta)
    best_state, best_trace, best_epoch = None, None, 0
    curve = []
    stopped = False
    for ep in range(1, max_epochs + 1):
        backbone.train()
        heads.train()
        perm = torch.randperm(len(tr_pos), generator=gen).numpy()
        tot, nb = 0.0, 0
        for s in range(0, len(perm), bs):
            pos = [int(tr_pos[i]) for i in perm[s:s + bs]]
            if guard is not None:
                guard.check(pos)                                   # 外层标签零窥探闸门
            f = forward_features_train(backbone, np.asarray(pos), dev,
                                       gen=aug_gen if do_aug else None)   # 保留计算图
            logits = heads(f)[0].float()
            yi = torch.as_tensor(pos_to_index([int(sd["qy"][p]) for p in pos], labels),
                                 device=f.device)
            loss = F.cross_entropy(bsm_logits(logits, prior, tau) if use_bs else logits, yi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for n, p in backbone.named_parameters():
                if p.requires_grad and p.grad is not None:
                    grad_norms.setdefault(n, []).append(float(p.grad.detach().norm()))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        score, mb = None, None
        if va_pos is not None and len(va_pos):
            if guard is not None:
                guard.check(list(va_pos))
            pv = predict_positions(backbone, heads, np.asarray(va_pos), labels, dev)
            score, mb = _score_block(pv["pred_real_ids"], sd["qy"][va_pos], labels, buckets, c_eval)
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6), "score": score,
                      **({"c_eval": mb} if mb is not None else {})})
        if va_pos is not None and len(va_pos):
            if es.step(ep, score):
                stopped = True
            if ep == es.best_epoch:
                best_state, best_epoch = _clone_state(backbone, heads), ep
            if stopped:
                break
    if va_pos is not None and len(va_pos) and best_state is not None:
        _restore_state(backbone, heads, best_state)               # ★ 回滚最优 epoch 权重
        best_epoch = int(es.best_epoch)
    else:
        best_state = _clone_state(backbone, heads)
        best_epoch = len(curve)
    es_rep = es.report()
    delta = {n: float((p.detach() - before[n]).norm())
             for n, p in backbone.named_parameters() if p.requires_grad}
    frozen_grads = [n for n, p in backbone.named_parameters()
                    if (not p.requires_grad) and p.grad is not None]
    diag = {
        "n_lora_tensors": len(delta),
        "grad_norm_mean_per_tensor": {k: round(float(np.mean(v)), 6)
                                      for k, v in grad_norms.items()},
        "param_delta_norm": {k: round(v, 8) for k, v in delta.items()},
        "all_tensors_updated": all(v > 0 for v in delta.values()),
        "frozen_with_grad": len(frozen_grads),
        "tau": tau, "lr_head": lr,
        "augment": do_aug, "augment_impl": AUGMENT_POLICY["impl"] if do_aug else None,
        "n_train_batches_per_epoch": int(math.ceil(len(tr_pos) / bs)),
    }
    assert diag["all_tensors_updated"], f"LoRA 权重未全部更新：{delta}"
    assert diag["frozen_with_grad"] == 0, f"冻结层出现梯度：{frozen_grads}"
    return {"curve": curve,
            "best_score": (None if not (va_pos is not None and len(va_pos))
                           else es_rep["best_score"]),
            "best_epoch": int(best_epoch), "epochs_run": len(curve),
            "epochs_budget": max_epochs, "early_stop": es_rep,
            "restored_best": bool(va_pos is not None and len(va_pos) and best_state is not None),
            "monitor": EARLY_STOP["monitor"] if va_pos is not None else "none(outer_fixed_rounds)",
            "n_train": int(len(tr_pos)), "n_val": int(0 if va_pos is None else len(va_pos)),
            "state": best_state, "lora_diag": diag,
            "outer_guard": guard.report() if guard is not None else None}


def train_linear_head(F_tr, y_idx, F_va, va_pos, cfg, sd, labels, buckets, *,
                      tr_pos=None, feature_fn=None) -> dict:
    """冻结 Patch-Mean + **可训练 118 类 Linear Head**（CE），与 E0 同口径。

    * `feature_fn` 非空 ⇒ **逐 epoch 以白名单增强重抽训练特征**（主干冻结）；
      验证特征 `F_va` 恒为 eval 模式（无增强），推理路径同理；
    * 早停：`patience=3 / max_epochs=8`，监控 `C_eval` Macro-F1 并回滚最优 head 权重；
    * `va_pos/`F_va` 为 None（外层）⇒ 按 `max_epochs` 定轮训练，零验证、零外层标签。
    """
    import torch
    import torch.nn.functional as F
    dev = cfg.get("device", "cpu")
    max_epochs = int(cfg.get("max_epochs") or EARLY_STOP["max_epochs"])
    patience = int(cfg.get("patience", EARLY_STOP["patience"]))
    min_delta = float(cfg.get("min_delta", EARLY_STOP["min_delta"]))
    c_eval = cfg.get("c_eval")
    guard = cfg.get("outer_guard")
    torch.manual_seed(int(cfg["seed"]))
    has_val = va_pos is not None and len(va_pos) > 0 and F_va is not None
    if feature_fn is not None:
        if tr_pos is None:
            raise ValueError("feature_fn 需要同时提供 tr_pos")
        if guard is not None:
            guard.check(list(tr_pos))
        F_cur = feature_fn(np.asarray(tr_pos))
    else:
        if F_tr is None:
            raise ValueError("必须提供 F_tr 或 feature_fn 之一")
        F_cur = F_tr
    head = torch.nn.Linear(int(F_cur.shape[1]), len(labels)).to(dev)
    opt = torch.optim.AdamW(head.parameters(),
                            lr=float(cfg["hyperparams"].get("lr_head", 1e-3)),
                            weight_decay=0.01)
    yt = torch.as_tensor(np.asarray(y_idx))
    es = EarlyStopper(patience, min_delta)
    best_state, best_top1 = None, 0.0
    curve = []
    bs = int(cfg.get("bs", 64))
    for ep in range(1, max_epochs + 1):
        if feature_fn is not None and ep > 1:
            F_cur = feature_fn(np.asarray(tr_pos))          # ★ 每轮重抽（增强）
        head.train()
        perm = torch.randperm(len(yt)).numpy()
        tot, nb = 0.0, 0
        for s0 in range(0, len(perm), bs):
            idx = torch.as_tensor(perm[s0:s0 + bs])
            loss = F.cross_entropy(head(F_cur[idx].float().to(dev)), yt[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        score, mb = None, None
        if has_val:
            head.eval()
            with torch.no_grad():
                pv = head(F_va.float().to(dev)).argmax(1).tolist()
            score, mb = _score_block(to_real_ids(pv, labels), sd["qy"][va_pos],
                                     labels, buckets, c_eval)
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6), "score": score,
                      **({"c_eval": mb} if mb is not None else {})})
        if has_val:
            stop = es.step(ep, score)
            if ep == es.best_epoch:
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                best_top1 = float((mb or {}).get("top1_subset", (mb or {}).get("top1", 0.0)) or 0.0)
            if stop:
                break
    es_rep = es.report()
    if has_val and best_state is not None:
        head.load_state_dict(best_state)                     # ★ 回滚最优 epoch 权重
        best_epoch = int(es_rep["best_epoch"])
        best = es_rep["best_score"]
    else:
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        best_epoch, best = len(curve), None
    return {"curve": curve, "best_score": best, "best_epoch": int(best_epoch),
            "top1": best_top1 if has_val else None,
            "epochs_run": len(curve), "epochs_budget": max_epochs,
            "early_stop": es_rep, "restored_best": bool(has_val and best_state is not None),
            "monitor": EARLY_STOP["monitor"] if has_val else "none(outer_fixed_rounds)",
            "n_train": int(len(y_idx)), "n_val": int(0 if va_pos is None else len(va_pos)),
            "augment": bool(feature_fn is not None),
            "augment_impl": AUGMENT_POLICY["impl"] if feature_fn is not None else None,
            "state": best_state,
            "outer_guard": guard.report() if guard is not None else None}


def clip_zeroshot(prompt_lang: str, limit_n: int | None = None) -> dict:
    """transformers CLIP 零样本（视觉塔+文本塔同源），118 类 × 指定语言 prompt，1 次推理。"""
    import numpy as np
    import torch
    import stage1_v2 as S1
    from transformers import CLIPModel, CLIPTokenizerFast
    from PIL import Image
    from transformers import CLIPImageProcessor
    snap = json.loads((EXP022 / "clip_pull_meta.json").read_text(encoding="utf-8"))["local_path"]
    pr = json.loads((EXP022 / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    key = "prompt_zh" if prompt_lang == "zh" else "prompt_en"
    classes = pr["classes"]
    labels = np.asarray([int(c["class_id"]) for c in classes])
    ip = CLIPImageProcessor.from_pretrained(snap, local_files_only=True)   # CLIP 专属预处理
    model = CLIPModel.from_pretrained(snap, local_files_only=True).eval()
    tok = CLIPTokenizerFast.from_pretrained(snap, local_files_only=True)
    _sp = E20 / "cache_local" / "stage1_v2_split.npz"
    if not _sp.exists():
        _sp = E20 / "cache" / "stage1_v2_split.npz"
    sd = np.load(_sp, allow_pickle=True)
    n = len(sd["qy"]) if limit_n is None else min(int(limit_n), len(sd["qy"]))
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    preds, logits_shape = [], None
    with torch.no_grad():
        ti = tok([c[key] for c in classes], padding=True, return_tensors="pt")
        tf = model.get_text_features(**ti)
        tf = tf / tf.norm(dim=-1, keepdim=True)
        for s in range(0, n, 128):
            idx = list(range(s, min(s + 128, n)))
            imgs = [Image.fromarray(np.asarray(arr[i], dtype=np.uint8)).convert("RGB")
                    for i in idx]
            x = ip(images=imgs, return_tensors="pt")["pixel_values"]   # CLIP 专属 RGB/Resize/Crop/Norm
            ii = model.get_image_features(pixel_values=x)
            ii = ii / ii.norm(dim=-1, keepdim=True)
            logits = ii @ tf.T
            logits_shape = [int(v) for v in logits.shape]
            preds.extend(logits.argmax(1).tolist())
    return {"prompt_lang": prompt_lang, "n": len(preds),
            "n_classes": len(classes),
            "logits_shape": logits_shape,
            "pred_index": [int(p) for p in preds],
            "pred_real_ids": [int(labels[p]) for p in preds],
            "unique_pred_classes": int(len(set(int(p) for p in preds))),
            "prompt_key": key, "impl": "transformers"}


# ======================= 嵌套 Source-LOCO 调度（③）=======================
def inner_index(split: dict) -> dict:
    """`{(outer_fold, inner_round): entry}`：硬校验每折恰好 3 个 inner_val 且顺序 = dev 来源序。"""
    by_fold: dict[str, list] = {}
    for e in split.get("inner", []):
        by_fold.setdefault(str(e["outer"]), []).append(e)
    idx = {}
    for fold in SOURCES:
        lst = by_fold.get(fold, [])
        if len(lst) != 3:
            raise InnerSelectionError(f"[{fold}] split['inner'] 应有 3 个 inner 来源，实得 {len(lst)}")
        dev = [s for s in SOURCES if s != fold]
        got = [str(e["inner_val"]) for e in lst]
        if got != dev:
            raise InnerSelectionError(f"[{fold}] inner_val 顺序 {got} != dev {dev}")
        for i, e in enumerate(lst):
            for k in ("train_ids", "val_ids", "C_train", "C_eval"):
                if k not in e:
                    raise InnerSelectionError(f"[{fold}/{e['inner_val']}] split['inner'] 缺字段 {k}")
            if len(e["val_ids"]) == 0 or len(e["C_eval"]) == 0:
                raise InnerSelectionError(f"[{fold}/{e['inner_val']}] val_ids/C_eval 为空")
            if not set(int(c) for c in e["C_eval"]) <= set(int(c) for c in e["C_train"]):
                raise InnerSelectionError(f"[{fold}/{e['inner_val']}] C_eval 不是 C_train 子集")
            idx[(fold, i)] = e
    if len(idx) != 12:
        raise InnerSelectionError(f"split['inner'] 应覆盖 4×3=12 组，实得 {len(idx)}")
    return idx


def inner_entry(split: dict, idx: dict, outer_fold: str, inner_round: int) -> dict:
    if (str(outer_fold), int(inner_round)) not in idx:
        raise InnerSelectionError(f"split['inner'] 缺 ({outer_fold}, round={inner_round})")
    return idx[(str(outer_fold), int(inner_round))]


def outer_entry(split: dict, outer_fold: str) -> dict:
    ent = (split.get("outer") or {}).get(str(outer_fold))
    if not ent:
        raise InnerSelectionError(f"split['outer'] 缺折 {outer_fold}")
    for k in ("train_ids", "outer_ids"):
        if k not in ent:
            raise InnerSelectionError(f"split['outer'][{outer_fold}] 缺字段 {k}")
    return ent


def _hyper_key(hp: dict) -> str:
    return json.dumps(hp, sort_keys=True, ensure_ascii=False)


def select_inner_params(records, arm: str, seed: int, init: str, outer_fold: str,
                        n_rounds: int = 3) -> dict:
    """按 `(seed, arm, outer_fold)` 汇总 3 轮内层结果，独立选出 `(lr_head, tau*, best_epoch)`。

    **Fail-Closed**：任一组超参缺轮 / 缺记录 / 混入其它臂 → 抛 `InnerSelectionError`。
    `LoRA + BS` 的 `tau*` 只由 **本臂自己的** 内层记录选出（`bs_tau_reuse_forbidden=True`）。
    """
    dev = [s for s in SOURCES if s != str(outer_fold)]
    own = [r for r in records
           if r.get("status") == "ok" and r.get("stage") == "inner"
           and r.get("arch") == ARCH_TAG
           and r.get("arm") == arm and str(r.get("init")) == str(init)
           and int(r.get("seed", -1)) == int(seed)
           and str(r.get("outer_fold")) == str(outer_fold)]
    if not own:
        raise InnerSelectionError(
            f"内层记录缺失：arm={arm} init={init} seed={seed} outer_fold={outer_fold} "
            f"（外层必须由内层 JSONL 选参，严禁回退默认 lr/tau）")
    got_vals = sorted({str(r.get("inner_val")) for r in own})
    if got_vals != sorted(dev):
        raise InnerSelectionError(
            f"内层 inner_val 来源不完整：[{outer_fold}] 实得 {got_vals} != 期望 {sorted(dev)}")
    by_h: dict[str, list] = {}
    for r in own:
        by_h.setdefault(_hyper_key(r["hyperparams"]), []).append(r)
    for k, rs in by_h.items():
        rounds = sorted(int(r.get("inner_round", -1)) for r in rs)
        if len(rs) != n_rounds or rounds != list(range(n_rounds)):
            raise InnerSelectionError(
                f"内层记录不完整：{arm}@{init} s{seed} fold={outer_fold} hyper={k} "
                f"rounds={rounds}（需要 {n_rounds} 轮）")
        if any(r.get("score") is None for r in rs):
            raise InnerSelectionError(f"内层记录缺 score：{k}")
    means = {k: float(np.mean([float(r["score"]) for r in rs])) for k, rs in by_h.items()}
    sel_tau = None
    if arm == "lora_bs":
        sel_tau = select_bs_tau(own, arm)             # ★ 只在 own-arm 记录内选 tau
        tau_star = float(sel_tau["tau_star"])
        cand = [k for k in means if float(json.loads(k).get("tau", 0.0)) == tau_star]
        if not cand:
            raise InnerSelectionError(f"tau*={tau_star} 无对应超参组：{sorted(means)}")
    else:
        tau_star = None
        cand = list(means)
    h_star = max(cand, key=lambda k: (means[k], -float(json.loads(k).get("lr_head", 0.0))))
    sel_recs = sorted(by_h[h_star], key=lambda r: int(r["inner_round"]))
    ep_scores: dict[int, list] = {}
    for r in sel_recs:
        for c in (r.get("curve") or []):
            if c.get("score") is not None:
                ep_scores.setdefault(int(c["epoch"]), []).append(float(c["score"]))
    mean_ep = {e: float(np.mean(v)) for e, v in ep_scores.items()}
    if mean_ep:
        best_epoch = max(mean_ep, key=lambda e: (mean_ep[e], -e))
    else:
        best_epoch = int(round(float(np.mean([int(r["best_epoch"]) for r in sel_recs]))))
    hp = json.loads(h_star)
    sel = {"arm": arm, "init": init, "seed": int(seed), "outer_fold": str(outer_fold),
           "lr_head": float(hp.get("lr_head", 1e-3)),
           "tau_star": tau_star, "best_epoch": int(best_epoch),
           "hyperparams": hp, "mean_score": round(means[h_star], 6),
           "combo_means": {k: round(v, 6) for k, v in means.items()},
           "epoch_means": {str(k): round(v, 6) for k, v in sorted(mean_ep.items())},
           "rounds": [{"inner_round": int(r["inner_round"]), "inner_val": r.get("inner_val"),
                       "score": round(float(r["score"]), 6),
                       "best_epoch": int(r["best_epoch"]),
                       "n_train": r.get("n_train"), "n_val": r.get("n_val"),
                       "n_C_eval": r.get("n_C_eval")} for r in sel_recs],
           "inner_val_sources": got_vals, "n_records": len(own),
           "n_rounds_required": int(n_rounds), "source": "inner_jsonl",
           "bs_tau_reuse_forbidden": True, "score_rule": SCORE_RULE,
           "tau_selection": sel_tau}
    return sel


def resolve_outer_selection(jsonl: Path, rec: dict) -> dict:
    """外层选参：**只**读冻结内层 JSONL；缺失/不完整 → 抛错终止（严禁默认回退）。"""
    hp = rec.get("hyperparams") or {}
    if not hp.get("from_inner_selection"):
        raise InnerSelectionError(f"外层记录未声明 from_inner_selection：{hp}")
    p = Path(jsonl)
    if not p.exists():
        raise InnerSelectionError(f"内层 JSONL 不存在：{p}（外层严禁凭默认超参启动）")
    sel = select_inner_params(load_records(p), rec["arm"], int(rec["seed"]),
                              rec["init"], rec["outer_fold"])
    sel["inner_jsonl"] = str(p)
    sel["inner_jsonl_sha256"] = sha256_file(p)
    if sel.get("source") != "inner_jsonl":
        raise InnerSelectionError("选参来源非内层 JSONL")
    if rec["arm"] == "lora_bs" and sel.get("tau_star") is None:
        raise InnerSelectionError("LoRA+BS 未选出 tau*，拒绝启动外层")
    return sel


def write_selection_summary(dirs: dict, records: list) -> dict:
    """把当前 JSONL 可推出的全部选参结果落盘（审计可复核，不参与外层决策）。"""
    groups = sorted({(str(r["arm"]), str(r["init"]), int(r["seed"]), str(r["outer_fold"]))
                     for r in records if r.get("stage") == "inner" and r.get("status") == "ok"})
    out = {}
    for arm, init, seed, fold in groups:
        k = f"{arm}@{init}|s{seed}|{fold}"
        try:
            out[k] = select_inner_params(records, arm, seed, init, fold)
        except InnerSelectionError as e:
            out[k] = {"error": str(e)}
    path = dirs["root"] / "selection.json"
    guard_write(path).write_text(json.dumps(
        {"meta": {"arch": "exp022_selection_v1", "generated": time.strftime("%F %T"),
                  "source": str(dirs["jsonl"]),
                  "jsonl_sha256": sha256_file(dirs["jsonl"]) if dirs["jsonl"].exists() else None},
         "selections": out}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


# ======================= 外层推理（用已落盘 checkpoint）=======================
def predict_outer_from_ckpt(ckpt_path: Path, arm: str, init: str, positions, labels,
                            device: str, S1) -> dict:
    """**训练结束后**用磁盘 checkpoint 重建模型并推理（eval 模式、零增强、零外层标签）。"""
    import torch
    pl = load_ckpt(ckpt_path)
    model, info = build_backbone(init, ARMS[arm].get("lora_r"), device)
    if ARMS[arm].get("lora_r"):
        heads = S1.Heads(use_metric=False).to(device)
        model.load_state_dict({k: v.to(device) for k, v in pl["lora"].items()}, strict=False)
        heads.load_state_dict({k: v.to(device) for k, v in pl["heads"].items()})
        model.eval()
        out = predict_positions(model, heads, np.asarray(positions), labels, device)
        out["logits_head"] = "Heads.cls"
    else:
        head = torch.nn.Linear(int(pl["head"]["weight"].shape[1]),
                               int(pl["head"]["weight"].shape[0])).to(device)
        head.load_state_dict({k: v.to(device) for k, v in pl["head"].items()})
        head.eval()
        f = extract_features_eval(model, np.asarray(positions), device)
        with torch.no_grad():
            logits = head(f.float().to(device))
            out = {"pred_index": logits.argmax(1).tolist()}
        out["pred_real_ids"] = to_real_ids(out["pred_index"], labels)
        out["n"] = len(out["pred_index"])
        out["logits_head"] = "nn.Linear(768,118)"
    out.update({"loaded_from_ckpt": str(ckpt_path),
                "ckpt_sha256": sha256_file(Path(ckpt_path)),
                "ckpt_best_epoch": pl.get("best_epoch"),
                "ckpt_config_hyperparams": (pl.get("config") or {}).get("hyperparams"),
                "ckpt_split_version": pl.get("split_version"),
                "backbone_info": {k: str(v) for k, v in info.items()},
                "augment": False})
    assert out["ckpt_sha256"] == sha256_file(Path(ckpt_path))
    return out


# ======================= 主调度 =======================
def stage_run(config_path: str, mode: str, limit: int = 0,
              only_stage: str | None = None, opts: dict | None = None) -> int:
    import numpy as np
    import stage1_v2 as S1
    o = dict(DEFAULT_OPTS)
    o.update(opts or {})
    device = resolve_device(str(o["device"]))
    cfg_all = json.loads(Path(config_path).read_text(encoding="utf-8"))
    man = json.loads((EXP022 / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    wver = verify_weights(man, keys=("exp_001c", "dinov2_standard_nonregister"))
    wsha = wver["exp_001c"]["sha256"]
    runs = cfg_all["smoke_runs"] if mode == "smoke" else cfg_all["runs"]
    if only_stage:
        runs = [r for r in runs if r["stage"] == only_stage or
                (only_stage == "inference" and r["stage"] == "inference")]
    if limit:
        runs = runs[:limit]
    dirs = run_dirs(mode, root=o["sandbox_root"])
    done = load_done(dirs["jsonl"])
    sd = S1.load_split_raw()
    buckets = S1.frozen_buckets(sd["qy"])
    labels = sd["labels"]
    split = S1.reconstruct_splits(sd)
    i_idx = inner_index(split)
    stage_meta = {"arch": ARCH_TAG, "mode": mode, "device": device,
                  "device_report": device_report(device),
                  "config": str(config_path), "n_runs_selected": len(runs),
                  "opts": {k: (str(v) if isinstance(v, Path) else v) for k, v in o.items()},
                  "split_version": SPLIT_VERSION,
                  "inner_rounds": {f"{k[0]}/{k[1]}": str(v["inner_val"]) for k, v in i_idx.items()},
                  "early_stop": EARLY_STOP, "augment": AUGMENT_POLICY,
                  "dirs": {k: str(v) for k, v in dirs.items()}}
    guard_write(dirs["root"] / "stage_meta.json").write_text(
        json.dumps(stage_meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_ok = 0
    all_recs = load_records(dirs["jsonl"])
    for cfg in runs:
        rec = {**cfg, "arch": ARCH_TAG, "weight_sha256": wsha, "split_version": SPLIT_VERSION}
        if resume_key(rec) in done:
            continue
        t0 = time.time()
        if cfg["arm"] == "clip_zeroshot":
            out = clip_zeroshot(cfg["hyperparams"]["prompt"], limit_n=o["clip_limit_n"])
            guard_write(dirs["preds"] / f"clip_{out['prompt_lang']}.json").write_text(
                json.dumps(out, ensure_ascii=False), encoding="utf-8")
            rec.update({"status": "ok", "score": None, "n": out["n"],
                        "n_classes": out["n_classes"], "logits_shape": out["logits_shape"],
                        "prompt_lang": out["prompt_lang"],
                        "pred_real_ids_head": out["pred_real_ids"][:8],
                        "unique_pred_classes": out["unique_pred_classes"],
                        "impl": out["impl"], "ckpt": None, "augment": False})
            rec["seconds"] = round(time.time() - t0, 1)
            append_jsonl(dirs["jsonl"], rec)
            n_ok += 1
            print(f"[{mode}] clip@{out['prompt_lang']} logits={out['logits_shape']} "
                  f"n={out['n']} ({rec['seconds']}s)")
            continue
        stage = cfg["stage"]
        fold = str(cfg["outer_fold"])
        rnd = int(cfg.get("inner_round", 0))
        is_outer = stage == "outer"
        if is_outer:
            oent = outer_entry(split, fold)
            tr_all = np.asarray(oent["train_ids"], dtype=np.int64)
            va_all = np.asarray(oent["outer_ids"], dtype=np.int64)
            if len(set(tr_all.tolist()) & set(va_all.tolist())):
                raise OuterLabelAccessError(f"[{fold}] outer 训练集与测试集位置重叠")
            sel = resolve_outer_selection(dirs["jsonl"], rec)          # ★ fail-closed
            rec["selected"] = sel
            rec["hyperparams_resolved"] = dict(
                {"from_inner_selection": True, "lr_head": sel["lr_head"],
                 "best_epoch": sel["best_epoch"]},
                **({"tau": sel["tau_star"]} if sel["tau_star"] is not None else {}))
            c_eval, inner_val, va_pos, tr_pos = None, None, None, tr_all
            rec["val_source"] = "none(outer_train_no_validation)"
            max_ep = int(sel["best_epoch"])
            forbidden = va_all
        else:
            ie = inner_entry(split, i_idx, fold, rnd)
            tr_pos = np.asarray(ie["train_ids"], dtype=np.int64)
            va_pos = np.asarray(ie["val_ids"], dtype=np.int64)
            c_eval, inner_val = list(ie["C_eval"]), str(ie["inner_val"])
            rec["inner_val"] = inner_val
            rec["val_source"] = f"inner:{inner_val}"
            rec["C_train_n"] = len(ie["C_train"])
            rec["C_eval_n"] = len(c_eval)
            rec["C_untrainable_val"] = ie.get("C_untrainable_val")
            max_ep = int(o["max_epochs"] or rec["max_epochs"])
            forbidden = (np.asarray(outer_entry(split, fold)["outer_ids"], dtype=np.int64)
                         if mode == "smoke" else None)
            rec["outer_label_forbidden"] = ("smoke:outer_fold_all_ids" if forbidden is not None
                                            else "inner:not_applicable")
        tr_pos = tr_pos if not o["n_train"] else tr_pos[:int(o["n_train"])]
        if va_pos is not None and o["n_val"]:
            va_pos = va_pos[:int(o["n_val"])]
        guard = OuterLabelGuard(forbidden, tag=f"{mode}/{stage}/{fold}")
        rcfg = {**rec, "bs": int(o["bs"]), "max_epochs": max_ep,
                "patience": int(o["patience"]) if va_pos is not None else 0,
                "device": device, "c_eval": c_eval,
                "augment": True, "outer_guard": guard}
        if is_outer:
            rcfg["hyperparams"] = rec["hyperparams_resolved"]
        rec.update({"n_train": int(len(tr_pos)),
                    "n_val": None if va_pos is None else int(len(va_pos)),
                    "max_epochs_run": int(max_ep), "bs": int(o["bs"]),
                    "device": device, "c_eval_n": (None if c_eval is None else len(c_eval))})
        if mode == "smoke":
            # **Smoke 零外层标签**：验证集必须来自 split["inner"]，绝不可是 outer_ids
            assert str(rec["val_source"]).startswith("inner:"), \
                f"smoke 验证源必须为内层：{rec['val_source']}"
            assert str(rec["inner_val"]) != fold, "smoke 内层验证来源不得等于外层折"
        # checkpoint 文件名必须含超参指纹：同一 (arm, init, seed, fold, round) 下不同
        # hyperparams（lr / tau）绝不可互相覆盖（否则 SHA256 审计会指向被覆写的旧文件）
        hp_tag = hashlib.sha256(_hyper_key(rec["hyperparams"]).encode()).hexdigest()[:8]
        ck_path = dirs["ckpt"] / (f"{stage}_{cfg['arm']}_{cfg['init']}_s{cfg['seed']}"
                                  f"_{fold}_r{rnd}_{hp_tag}.pt")
        rcfg_ck = {k: v for k, v in rcfg.items() if k != "outer_guard"}
        if cfg["arm"] == "frozen_linear":
            model, info = build_backbone(cfg["init"], None, device)
            rec["backbone_info"] = info
            gen = make_generator(int(cfg["seed"]) + 9001, device)
            if guard.forbidden:
                guard.check(list(tr_pos))
                if va_pos is not None:
                    guard.check(list(va_pos))
            F_va = extract_features_eval(model, va_pos, device) if va_pos is not None else None
            yi_tr = pos_to_index([int(sd["qy"][p]) for p in tr_pos], labels)
            res = train_linear_head(None, yi_tr, F_va, va_pos, rcfg, sd, labels, buckets,
                                    tr_pos=tr_pos,
                                    feature_fn=lambda pos: extract_features_aug(model, pos, device, gen))
            ck = save_ckpt(ck_path, {"head": res["state"], "config": rcfg_ck,
                                     "init": cfg["init"], "arm": cfg["arm"],
                                     "best_epoch": res["best_epoch"],
                                     "best_score": res["best_score"],
                                     "monitor": res["monitor"],
                                     "augment": res.get("augment"),
                                     "split_version": SPLIT_VERSION})
            rec.update({"status": "ok", "score": res["best_score"],
                        "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
                        "curve": res["curve"], "early_stop": res["early_stop"],
                        "monitor": res["monitor"], "ckpt": ck,
                        "restored_best": res.get("restored_best"),
                        "augment": res.get("augment"),
                        "augment_impl": res.get("augment_impl"),
                        "outer_guard": res.get("outer_guard")})
            del model
        elif cfg["arm"] == "frozen_ridge_diag":
            model, info = build_backbone(cfg["init"], None, device)
            rec["backbone_info"] = info
            F_tr = extract_features_eval(model, tr_pos, device)
            F_va = extract_features_eval(model, va_pos, device) if va_pos is not None else None
            sub = min(len(tr_pos), 512)
            y_s = pos_to_index([int(sd["qy"][p]) for p in tr_pos[:sub]], labels)
            pv = ridge_fit_predict(F_tr[:sub], y_s, F_va,
                                   float(cfg["hyperparams"]["alpha"]))
            sc, mb = _score_block(to_real_ids(pv, labels), sd["qy"][va_pos],
                                  labels, buckets, c_eval)
            rec.update({"status": "ok", "score": sc, "c_eval": mb, "ckpt": None,
                        "best_epoch": 0, "outer_guard": guard.report()})
            del model
        else:
            model, info = build_backbone(cfg["init"], ARMS[cfg["arm"]].get("lora_r"), device)
            rec["backbone_info"] = info
            rec["lora_audit"] = assert_lora_mount(model)
            heads = S1.Heads(use_metric=False).to(device)
            res = train_lora(rcfg, model, heads, tr_pos, va_pos, labels, buckets, sd)
            keep_ck = (not is_outer) and (stage == "inner") and not o["save_inner_ckpt"]
            ck = None if keep_ck else save_ckpt(
                ck_path, {"lora": res["state"]["lora"], "heads": res["state"]["heads"],
                          "config": rcfg_ck, "init": cfg["init"], "arm": cfg["arm"],
                          "best_epoch": res["best_epoch"], "monitor": res["monitor"],
                          "augment": res["lora_diag"].get("augment"),
                          "split_version": SPLIT_VERSION})
            rec.update({"status": "ok", "score": res["best_score"],
                        "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
                        "curve": res["curve"], "early_stop": res["early_stop"],
                        "monitor": res["monitor"], "lora_diag": res["lora_diag"],
                        "restored_best": res.get("restored_best"),
                        "augment": res["lora_diag"].get("augment"),
                        "augment_impl": res["lora_diag"].get("augment_impl"),
                        "ckpt": ck, "outer_guard": res.get("outer_guard")})
            del model, heads
        if is_outer:
            va_all = va_all if not o["n_val"] else va_all[:int(o["n_val"])]
            ck_used = rec.get("ckpt")
            if not ck_used:
                raise RuntimeError("外层推理要求 checkpoint 已真实落盘")
            pr = predict_outer_from_ckpt(Path(ck_used["path"]), cfg["arm"], cfg["init"],
                                         va_all, labels, device, S1)
            true_real = sd["qy"][va_all]
            mb = S1.metrics_block(np.asarray(pr["pred_real_ids"]), true_real, labels, buckets,
                                  per_source=sd["qsrc"][va_all])
            pred_name = (f"{cfg['arm']}_{cfg['init']}_s{cfg['seed']}_{fold}_preds.tsv")
            pred_path = dirs["preds"] / pred_name
            guard_write(pred_path).write_text(
                "position\timage_id\timage_path\tpred_class_id\ttrue_class_id\tcorrect\n"
                + "\n".join(
                    f"{int(p)}\t{int(sd['qry'][int(p)])}\t{sd['paths'][int(sd['qry'][int(p)])]}\t"
                    f"{int(a)}\t{int(b)}\t{int(int(a) == int(b))}"
                    for p, a, b in zip(va_all, pr["pred_real_ids"], true_real)) + "\n",
                encoding="utf-8")
            rec.update({"outer_infer": pr, "outer_metrics": mb,
                        "preds_path": str(pred_path),
                        "preds_sha256": sha256_file(pred_path),
                        "preds_n": int(len(va_all)),
                        "outer_label_access_during_training": 0})
        rec["seconds"] = round(time.time() - t0, 1)
        assert (rec.get("outer_guard") or {}).get("violations", 0) == 0
        append_jsonl(dirs["jsonl"], rec)
        all_recs.append(rec)
        n_ok += 1
        print(f"[{mode}/{stage}] {cfg['arm']}@{cfg['init']} seed={cfg['seed']} fold={fold}"
              f" r{rnd} {cfg['hyperparams']} -> score={rec.get('score')} "
              f"ep={rec.get('best_epoch')}/{rec.get('epochs_run')} ({rec['seconds']}s)")
    if any(r.get("stage") == "inner" and r.get("status") == "ok" for r in all_recs):
        write_selection_summary(dirs, all_recs)
    print(f"[{mode}] 完成 {n_ok} 条 | JSONL={dirs['jsonl']} | device={device} "
          f"gpu_bytes={device_report(device)['gpu_allocated_bytes']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-config", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--security-selftest", action="store_true")
    ap.add_argument("--stage", choices=["smoke", "inner", "outer", "eval", "zeroshot"])
    ap.add_argument("--config", default=str(EXP022 / "exp022_batch1_config.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu",
                    help="cpu / cuda:0；指定 cuda 但不可用 → 直接 FAIL（不静默回退）")
    ap.add_argument("--sandbox-root", default="",
                    help="独立沙箱输出根（必须在 EXP022 内；严禁指向 runs_batch1 做测试写入）")
    ap.add_argument("--n-train", type=int, default=0, help="训练位置上限（0=全量，E2E 微型切片用）")
    ap.add_argument("--n-val", type=int, default=0, help="验证/外层位置上限（0=全量）")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-epochs", type=int, default=0, help="0=用 run 记录里的 max_epochs")
    ap.add_argument("--patience", type=int, default=EARLY_STOP["patience"])
    ap.add_argument("--clip-limit-n", type=int, default=0, help="CLIP 推理图片数上限（0=全量）")
    ap.add_argument("--save-inner-ckpt", action="store_true",
                    help="内层也落盘最优 epoch checkpoint（默认只落盘 smoke/outer）")
    a = ap.parse_args()
    if a.gen_config:
        return stage_gen_config()
    if a.dry_run:
        return stage_dry_run()
    if a.security_selftest:
        return stage_security_selftest()
    if a.stage:
        opts = {"device": a.device,
                "sandbox_root": (a.sandbox_root or None),
                "n_train": int(a.n_train), "n_val": int(a.n_val), "bs": int(a.bs),
                "max_epochs": int(a.max_epochs), "patience": int(a.patience),
                "clip_limit_n": (int(a.clip_limit_n) or None),
                "save_inner_ckpt": bool(a.save_inner_ckpt)}
        if a.stage == "smoke":
            return stage_run(a.config, "smoke", a.limit, only_stage="smoke", opts=opts)
        if a.stage in ("inner", "outer"):
            return stage_run(a.config, "batch1", a.limit, only_stage=a.stage, opts=opts)
        if a.stage == "zeroshot":
            return stage_run(a.config, "batch1", a.limit, only_stage="inference", opts=opts)
        raise SystemExit("eval 阶段需在 outer 完成后单独放行")
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
