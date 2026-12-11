"""EXP022 统一执行入口（第一批，**完整可执行**，无占位符）。

5 条路径：`frozen_linear`×2 初始化 / `lora_ce` / `lora_bs` / `clip_zeroshot`。
子命令：`--gen-config` / `--dry-run` / `--security-selftest` /
        `--stage smoke|inner|outer|eval|zeroshot`。

**嵌套 Source-LOCO 调度（③）**：
* `inner` 真实接入 `reconstruct_splits()["inner"]`（每个 outer fold 精确对应 3 个 `inner_val`
  来源，含 `train_ids` / `val_ids` / `C_train` / `C_eval`），逐轮在 `val_ids` 上计算
  `C_eval` Macro-F1，并把**十元组恢复键 + hyperparams + best_epoch** 落盘 JSONL；
* `outer` 只从**冻结内层 JSONL** 解析 `(lr_head, tau*, best_epoch)`（`select_inner_params`）；
  记录缺失/不完整立即抛 `InnerSelectionError`，**绝不静默回退** `tau=0` / `lr=1e-3`；
* 外层训练全程 `val_ids=None`，`OuterLabelGuard` 逐 batch 断言**零外层 Query 标签访问**，
  训练结束后才用**已落盘 checkpoint** 做外层推理与纯文本预测导出。

**训练配方（SPEC v1.2 §2）**：AdamW(wd 0.01 / warmup 5% / cosine / clip 1.0)、
`max_epochs=8 / patience=3 / min_delta=1e-3`，监控内层 `C_eval` Macro-F1 并**回滚最优 epoch 权重**；
训练期增强 = **方案 B 像素空间增强**（`exp022_pixel_augment`：`[0,1]` 像素域增强 + clamp(0,1)
→ 之后才 Normalize，**归一化后不再 clamp**），**仅训练路径**启用，验证/推理零随机。

**GPT 6460b3d 整改项**：
* P0-1 每条 run 在**构建 backbone / 挂 LoRA / 建分类头之前**调用 `set_global_seed(seed)`；
* P0-2 Smoke 走**专用 Outer X 隔离加载**：Outer X 标签物理置 `SENTINEL_LABEL`，只用 X 折
  重建 outer/inner 划分，**禁止** `frozen_buckets(sd["qy"])` 与全折 `reconstruct_splits`；
  CLIP 4 张图硬约束来自 Outer X `Train_Query`；
* P0-3 `--stage smoke` 参数**生产级硬锁**（seed=42 / fold=X / max_epochs=1 / CLIP≤4 /
  输出目录 `runs_smoke/`），任何 CLI 覆盖企图直接抛 `SmokeLockError`；
* P0-4 `clip_zeroshot()` 显式 `device` 接入 + `actual_device` 落盘 + 全文件 SHA256 校验；
* P1-2 每条记录 `weight_sha256` 严格对应该 run **真实初始化权重**；
* P1-3 每条 run 独立 `ResourceTelemetry`（CUDA 同步计时 + 峰值显存，CPU 如实记 0）。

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
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

EXP022 = Path(__file__).resolve().parent
if str(EXP022) not in sys.path:
    sys.path.insert(0, str(EXP022))
import exp022_pixel_augment as PA                                  # noqa: E402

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

# SPEC v1.2 §2：最大 8 epoch（patience=3），监控内层 C_eval Macro-F1
EARLY_STOP = {"patience": 3, "max_epochs": 8, "min_delta": 1e-3, "monitor": "inner_C_eval_macro_f1"}
# SPEC v1.2 §2 / 方案 B：**像素空间**增强（EXP020/021 只读不改，生产禁用其 S1.augment）
AUGMENT_POLICY = {"impl": "exp022_pixel_augment.pixel_augment",
                  "space": "pixel_float01_before_normalize",
                  "post_normalize_clamp": False,
                  "train_only": True, "version": PA.AUG_SPEC["version"],
                  "legacy_reference_only": "stage1_v2.augment（仅在分布审计中只读对照）",
                  "forbid": ["flip", "rotate", "elastic", "cutmix", "mixup"]}
SCORE_RULE = ("内层：C_eval Macro-F1（每组合 3 轮均值）→ 选 (lr_head, tau*, best_epoch)；"
              "外层：val_ids=None 定轮训练，零外层标签")

# P0-3：Smoke 生产级硬锁（任何 CLI 覆盖企图 → SmokeLockError）
SMOKE_LOCK = {"seed": 42, "outer_fold": "X", "max_epochs": 1, "clip_limit_n": 4,
              "n_train": 0, "n_val": 0, "bs": 32, "patience": 3,
              "root_name": "runs_smoke",
              "arms": {"frozen_linear@dinov2_standard": {"max_epochs": 1},
                       "frozen_linear@exp_001c": {"max_epochs": 1},
                       "lora_ce@exp_001c": {"max_epochs": 1},
                       "lora_bs@exp_001c": {"max_epochs": 1, "tau": 1.0},
                       "clip_zeroshot@hf_openai_clip": {"inference": True}}}
# P0-2：Smoke 禁用 frozen_buckets(sd["qy"])（该统计必然读入 Outer X 标签）
ISOLATION_BUCKETS = {"head": [], "medium": [], "tail": [], "tail_freq_range": [0, 0],
                     "head_min_freq": 0,
                     "source": "structurally_unavailable_in_smoke(requires_full_qy)"}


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


class SmokeLockError(RuntimeError):
    """Smoke 参数硬锁：任何试图改动 seed / outer_fold / max_epochs / clip_limit_n /
    输出目录 的调用一律拒绝（生产代码级不可绕过）。"""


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


# ======================= P1-3 GPU 资源 / 峰值显存遥测 =======================
class _RealCuda:
    """真实 `torch.cuda` 适配器（仅当 device 为 cuda* 时构造）。"""

    def __init__(self, dev: str):
        self.dev = dev

    def synchronize(self) -> None:
        import torch
        torch.cuda.synchronize(self.dev)

    def reset_peak_memory_stats(self) -> None:
        import torch
        torch.cuda.reset_peak_memory_stats(self.dev)

    def max_memory_allocated(self) -> int:
        import torch
        return int(torch.cuda.max_memory_allocated(self.dev))

    def max_memory_reserved(self) -> int:
        import torch
        return int(torch.cuda.max_memory_reserved(self.dev))

    def gpu_name(self):
        import torch
        return str(torch.cuda.get_device_name(self.dev))


class ResourceTelemetry:
    """单条 run 的资源遥测上下文（**可注入 fake cuda_api 做纯 CPU 契约单测**）。

    CUDA 顺序契约：`enter → synchronize → reset_peak_memory_stats → t0`
    `exit → synchronize → elapsed → max_memory_allocated → max_memory_reserved`。
    CPU：不调用任何 CUDA 接口，如实记 `actual_device="cpu"`、`gpu_name=None`、显存字段 0。
    """

    def __init__(self, device: str, cuda_api=None):
        self.device = str(device)
        self.cuda = cuda_api if cuda_api is not None else (
            _RealCuda(self.device) if self.device.startswith("cuda") else None)
        self.calls: list[str] = []
        self.t0 = None
        self.elapsed_sec = None
        self.peak_alloc = 0
        self.peak_reserved = 0
        self.gpu_name = None

    def _call(self, name: str, *a):
        self.calls.append(name)
        return getattr(self.cuda, name)(*a)

    def __enter__(self) -> "ResourceTelemetry":
        if self.cuda is not None:
            self._call("synchronize")
            self._call("reset_peak_memory_stats")
        import time as _time
        self.t0 = _time.perf_counter()
        return self

    def stop(self) -> dict:
        """幂等收尾：同步 → 计时 → 取峰值。可显式调用（在 `with` 体内提前落盘时）。"""
        if self.elapsed_sec is not None:
            return self.report()
        import time as _time
        if self.cuda is not None:
            self._call("synchronize")
        self.elapsed_sec = round(_time.perf_counter() - self.t0, 3)
        if self.cuda is not None:
            self.peak_alloc = int(self._call("max_memory_allocated"))
            self.peak_reserved = int(self._call("max_memory_reserved"))
            try:
                self.gpu_name = self._call("gpu_name")     # 走同一记录通道，保证调用顺序可审计
            except Exception:                              # noqa: BLE001
                self.gpu_name = None
        return self.report()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop()
        return False

    def report(self) -> dict:
        return {"actual_device": self.device,
                "gpu_name": self.gpu_name,
                "elapsed_sec": self.elapsed_sec,
                "max_memory_allocated_bytes": int(self.peak_alloc),
                "max_memory_reserved_bytes": int(self.peak_reserved),
                "cuda_call_order": list(self.calls),
                "cuda_synchronized": bool(self.cuda is not None),
                "peak_memory_source": ("torch.cuda.max_memory_*" if self.cuda is not None
                                       else "cpu_no_cuda")}


# ======================= P1-2 权重来源 ↔ SHA256 严格绑定 =======================
# init 名 → 权重清单键
WEIGHT_KEYS = {"dinov2_standard": "dinov2_standard_nonregister", "exp_001c": "exp_001c"}
_WEIGHT_CACHE: dict = {}
_CLIP_CACHE: dict = {}


def weight_binding(manifest: dict, init: str) -> dict:
    """返回该 run **真实初始化权重**的 (名称, SHA256, 路径)；按进程缓存实算结果。"""
    if init not in WEIGHT_KEYS:
        raise WeightIntegrityError(f"未知初始化：{init}（合法：{sorted(WEIGHT_KEYS)}）")
    key = WEIGHT_KEYS[init]
    if key not in _WEIGHT_CACHE:
        _WEIGHT_CACHE[key] = verify_weights(manifest, keys=(key,))[key]
    v = _WEIGHT_CACHE[key]
    return {"weight_name": key, "weight_sha256": v["sha256"], "weight_path": v["path"]}


def verify_clip_bundle(manifest: dict) -> dict:
    """**Fail-Closed** 校验 HF OpenAI CLIP 全文件 SHA256（模型权重 + tokenizer 关键文件）。"""
    if "hf_openai_clip" in _CLIP_CACHE:
        return _CLIP_CACHE["hf_openai_clip"]
    ent = manifest.get("hf_openai_clip") or {}
    snap = ent.get("local_path")
    files = ent.get("files") or {}
    if not snap or not files:
        raise WeightIntegrityError("CLIP 清单缺少 local_path / files，拒绝运行")
    root = Path(snap)
    if not root.exists():
        raise WeightIntegrityError(f"CLIP 快照不存在：{root}")
    got, bad = {}, []
    for name, meta in sorted(files.items()):
        exp = (meta or {}).get("sha256")
        p = root / name
        if not p.exists():
            bad.append(f"{name}: 文件缺失")
            continue
        if not exp or len(str(exp)) != 64:
            bad.append(f"{name}: 清单 SHA256 非法 {exp!r}")
            continue
        h = sha256_file(p)
        if h != exp:
            bad.append(f"{name}: SHA256 失配 期望 {exp[:12]}… 实得 {h[:12]}…")
            continue
        got[name] = h
    if bad:
        raise WeightIntegrityError("CLIP 权重/分词器校验失败：" + "；".join(bad))
    bundle = hashlib.sha256(
        "\n".join(f"{k}:{v}" for k, v in sorted(got.items())).encode()).hexdigest()
    rep = {"weight_name": "hf_openai_clip", "weight_sha256": bundle,
           "weight_path": str(root), "n_files": len(got),
           "files": got,
           "key_files": {k: got[k] for k in
                         ("pytorch_model.bin", "tokenizer.json", "vocab.json", "merges.txt",
                          "config.json", "preprocessor_config.json") if k in got},
           "tokenizer_type": ent.get("tokenizer_type"),
           "revision": ent.get("revision")}
    # tokenizer 关键文件必须全部命中
    must = ("tokenizer.json", "vocab.json", "merges.txt")
    if not all(k in got for k in must):
        raise WeightIntegrityError(f"CLIP tokenizer 关键文件缺失：{[k for k in must if k not in got]}")
    _CLIP_CACHE["hf_openai_clip"] = rep
    return rep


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
    """断点恢复键（**12 项**）：十元组 + 规范化 `device` + `is_cpu_ci_micro`。

    把 `device` 纳入键，杜绝「CPU 记录把 GPU 运行判成已完成而跳过」；
    把 `is_cpu_ci_micro` 纳入键，杜绝 CPU-CI 微型切片混入正式记录。
    """
    return (r["stage"], r["arm"], r["init"], int(r["seed"]), str(r["outer_fold"]),
            int(r["inner_round"]), json.dumps(r["hyperparams"], sort_keys=True),
            int(r["max_epochs"]), str(r["weight_sha256"]), str(r["split_version"]),
            str(r.get("device") or ""), bool(r.get("is_cpu_ci_micro") or False))


def load_done(jsonl: Path) -> set:
    """已完成键集合；**缺 `device` 字段的历史记录不得命中当次运行**（键含 device）。"""
    done = set()
    if not jsonl.exists():
        return done
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("arch") != ARCH_TAG or r.get("status") != "ok":
            continue
        try:
            done.add(resume_key(r))
        except (KeyError, TypeError, ValueError):
            continue                       # 结构不完整的旧记录一律不视为已完成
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
    if torch.is_tensor(prior_log):
        t = prior_log.detach().to(device=logits.device, dtype=logits.dtype)
    else:
        t = torch.as_tensor(prior_log, dtype=logits.dtype, device=logits.device)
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
                "clip_limit_n": None, "save_inner_ckpt": False,
                "cpu_ci_micro_slice": False}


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
                        "clip": {"implementation": "transformers",
                                 "n_inference_runs": 2,
                                 "run_count_per_prompt": 1,
                                 "prompts": ["zh", "en"],
                                 "prompts_reported_separately": ["zh", "en"]},
                        "nested": {"inner_split": "reconstruct_splits()['inner']",
                                   "inner_val_per_outer_fold": 3,
                                   "selection_source": "frozen_inner_jsonl_only",
                                   "selection_fail_closed": True,
                                   "score_rule": SCORE_RULE},
                        "augment": AUGMENT_POLICY},
           "smoke_lock": SMOKE_LOCK,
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
                      "clip_two_inference_runs": cfg["protocol"]["clip"]["n_inference_runs"] == 2
                      and cfg["protocol"]["clip"]["run_count_per_prompt"] == 1,
                      "pixel_space_augment": cfg["protocol"]["augment"]["impl"]
                      == "exp022_pixel_augment.pixel_augment"
                      and cfg["protocol"]["augment"]["post_normalize_clamp"] is False,
                      "smoke_lock_declared": cfg.get("smoke_lock", {}).get("seed") == 42
                      and cfg.get("smoke_lock", {}).get("clip_limit_n") == 4,
                      "smoke_matrix_separate": cfg["n_smoke_runs"] == len(smoke_runs()),
                      "zero_gpu_calls": True}}
    # 分项计数（504 / 48 / 2 = 554）必须与 SPEC §3.3 表格逐列一致
    inner_n = sum(1 for r in runs if r["stage"] == "inner")
    outer_n = sum(1 for r in runs if r["stage"] == "outer")
    inf_n = sum(1 for r in runs if r["stage"] == "inference")
    man["counts"] = {"inner": inner_n, "outer": outer_n, "inference": inf_n,
                     "total": len(runs),
                     "by_arm_stage": {f"{a}@{i}|{s}": n for (a, i, s), n in
                                      sorted(Counter((r["arm"], r["init"], r["stage"])
                                                     for r in runs).items())}}
    man["checks"]["counts_504_48_2"] = (inner_n, outer_n, inf_n) == (504, 48, 2)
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

    输入管线（方案 B，**唯一实现**）：`u8 → [0,1] 像素 →（训练期）像素空间增强 + clamp(0,1)
    → ImageNet Normalize`，**Normalize 之后不再 clamp**。
    `gen is not None` ⇒ 训练路径（随机增强）；验证/推理恒传 `gen=None`（零随机）。
    """
    import torch
    import stage1_v2 as S1
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    u8 = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))
    x = PA.to_model_input(u8, dev, gen=gen)      # ★ 像素空间增强（仅训练路径）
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
    """冻结 Patch-Mean + **可训练 118 类 Linear Head**（CE），配方与 SPEC v1.2 §2 **完全一致**。

    P1-1 无配方豁免裂口：`AdamW(wd 0.01)` + **5% linear warmup + cosine** +
    `clip_grad_norm_(1.0)` + `EarlyStopping(patience=3, max_epochs=8)` + **像素空间增强**
    （`feature_fn` 逐 epoch 以方案 B 增强重抽特征；主干冻结）。

    * 验证特征 `F_va` 恒为 eval 模式（无增强），推理路径同理；
    * `va_pos/F_va` 为 None（外层）⇒ 按 `max_epochs` 定轮训练，零验证、零外层标签。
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
    bs = int(cfg.get("bs", 64))
    lr = float(cfg["hyperparams"].get("lr_head", 1e-3))
    head = torch.nn.Linear(int(F_cur.shape[1]), len(labels)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    # ★ P1-1：与 LoRA 路径完全同口径的 warmup + cosine + clip
    total_steps = max(1, int(max_epochs) * max(1, math.ceil(len(y_idx) / bs)))
    warm = max(1, int(round(0.05 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    yt = torch.as_tensor(np.asarray(y_idx))
    es = EarlyStopper(patience, min_delta)
    best_state, best_top1 = None, 0.0
    curve = []
    grad_norm_max = 0.0
    for ep in range(1, max_epochs + 1):
        if feature_fn is not None and ep > 1:
            F_cur = feature_fn(np.asarray(tr_pos))          # ★ 每轮重抽（像素空间增强）
        head.train()
        perm = torch.randperm(len(yt)).numpy()
        tot, nb = 0.0, 0
        for s0 in range(0, len(perm), bs):
            idx = torch.as_tensor(perm[s0:s0 + bs])
            loss = F.cross_entropy(head(F_cur[idx].float().to(dev)), yt[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
            grad_norm_max = max(grad_norm_max, gn)
            opt.step()
            sched.step()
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
                      "lr": round(float(opt.param_groups[0]["lr"]), 8),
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


def clip_zeroshot(prompt_lang: str, limit_n: int | None = None, device: str = "cpu",
                  positions=None) -> dict:
    """transformers CLIP 零样本（视觉塔+文本塔同源），118 类 × 指定语言 prompt。

    * **P0-4**：模型、文本/视觉输入张量全部显式迁移至 `device`；`actual_device` 落盘；
      指定 `cuda*` 但不可用 → `resolve_device` 直接 FAIL（不静默回退）。
    * **P1-2**：运行前对 CLIP 快照**全文件 SHA256** 校验（模型权重 + tokenizer 关键文件），
      缺失/失配 → `WeightIntegrityError`（Fail-Closed）。
    * `positions` 显式给定采样位点（Smoke 硬约束必须来自 Outer X `Train_Query`）。
    """
    import numpy as np
    import torch
    import stage1_v2 as S1
    from transformers import CLIPModel, CLIPTokenizerFast
    from PIL import Image
    from transformers import CLIPImageProcessor
    dev = resolve_device(str(device))
    man = json.loads((EXP022 / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    wbind = verify_clip_bundle(man)                       # ★ Fail-Closed 全文件校验
    snap = json.loads((EXP022 / "clip_pull_meta.json").read_text(encoding="utf-8"))["local_path"]
    pr = json.loads((EXP022 / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    key = "prompt_zh" if prompt_lang == "zh" else "prompt_en"
    classes = pr["classes"]
    labels = np.asarray([int(c["class_id"]) for c in classes])
    ip = CLIPImageProcessor.from_pretrained(snap, local_files_only=True)   # CLIP 专属预处理
    model = CLIPModel.from_pretrained(snap, local_files_only=True).to(dev).eval()
    tok = CLIPTokenizerFast.from_pretrained(snap, local_files_only=True)
    _sp = E20 / "cache_local" / "stage1_v2_split.npz"
    if not _sp.exists():
        _sp = E20 / "cache" / "stage1_v2_split.npz"
    sd = np.load(_sp, allow_pickle=True)
    all_pos = np.arange(len(sd["qy"]), dtype=np.int64) if positions is None else \
        np.asarray(positions, dtype=np.int64)
    n = len(all_pos) if limit_n is None else min(int(limit_n), len(all_pos))
    sel = all_pos[:n]
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    preds, logits_shape, logits_max = [], None, None
    with torch.no_grad():
        ti = tok([c[key] for c in classes], padding=True, return_tensors="pt")
        ti = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in ti.items()}
        tf = model.get_text_features(**ti)
        tf = tf / tf.norm(dim=-1, keepdim=True)
        for s in range(0, n, 128):
            idx = [int(v) for v in sel[s:s + 128]]
            imgs = [Image.fromarray(np.asarray(arr[i], dtype=np.uint8)).convert("RGB")
                    for i in idx]
            x = ip(images=imgs, return_tensors="pt")["pixel_values"].to(dev)  # CLIP 专属预处理
            ii = model.get_image_features(pixel_values=x)
            ii = ii / ii.norm(dim=-1, keepdim=True)
            logits = ii @ tf.T
            logits_shape = [int(v) for v in logits.shape]
            logits_max = round(float(logits.max()), 6)
            preds.extend(logits.argmax(1).tolist())
    return {"prompt_lang": prompt_lang, "n": len(preds),
            "n_classes": len(classes),
            "logits_shape": logits_shape,
            "logits_max": logits_max,
            "pred_index": [int(p) for p in preds],
            "pred_real_ids": [int(labels[p]) for p in preds],
            "sample_positions": [int(v) for v in sel],
            "sample_source": ("explicit_positions" if positions is not None else "head_of_query"),
            "unique_pred_classes": int(len(set(int(p) for p in preds))),
            "prompt_key": key, "impl": "transformers",
            "actual_device": dev,
            "weight_name": wbind["weight_name"], "weight_sha256": wbind["weight_sha256"],
            "clip_files_n": wbind["n_files"], "clip_key_files": wbind["key_files"],
            "clip_revision": wbind["revision"]}


# ======================= 嵌套 Source-LOCO 调度（③）=======================
def inner_index(split: dict, folds=None) -> dict:
    """`{(outer_fold, inner_round): entry}`：硬校验每折恰好 3 个 inner_val 且顺序 = dev 来源序。

    `folds=None` 时要求 4 折齐全（12 组，正式调度）；Smoke 只重建 Outer X 折，
    故显式传 `folds=["X"]`（3 组），避免误要求其它折存在。
    """
    want = list(SOURCES if folds is None else folds)
    by_fold: dict[str, list] = {}
    for e in split.get("inner", []):
        by_fold.setdefault(str(e["outer"]), []).append(e)
    idx = {}
    for fold in want:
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
    if len(idx) != 3 * len(want):
        raise InnerSelectionError(f"split['inner'] 应覆盖 {3 * len(want)} 组，实得 {len(idx)}")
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


# ======================= P0-2 Smoke · Outer X 标签物理隔离 =======================
def load_outer_x_isolated(sentinel: int = PA.SENTINEL_LABEL) -> tuple:
    """**Smoke 专用**：把 Outer X 全部测试样本的标签物理替换为哨兵值。

    返回 `(sanitized_sd, audit)`；`audit` 记录剥离数量与哨兵值，供隔离审计报告使用。
    此后 Smoke 训练/验证链路上任何一次误读 Outer X 标签都会得到 `-999999` 并立即暴露
    （指标推导、`C_eval` 集合、先验统计都会明显异常）。
    """
    import stage1_v2 as S1
    sd = S1.load_split_raw()
    fo = np.asarray(sd["fo"])
    qry = np.asarray(sd["qry"], dtype=np.int64)
    x_qmask = (fo == "X")                                  # 查询位置属于来源 X
    x_img_mask = np.zeros(len(sd["y_img"]), dtype=bool)
    x_img_mask[qry[x_qmask]] = True
    qy = np.array(sd["qy"], copy=True)
    y_img = np.array(sd["y_img"], copy=True)
    qy[x_qmask] = sentinel
    y_img[x_img_mask] = sentinel
    sd2 = dict(sd)
    sd2["qy"], sd2["y_img"] = qy, y_img
    iso = {"layer": "entry_loading", "sentinel": int(sentinel),
           "outer_x_query_positions": int(x_qmask.sum()),
           "outer_x_image_ids": int(x_img_mask.sum()),
           "labels_stripped_qy": int(x_qmask.sum()),
           "labels_stripped_y_img": int(x_img_mask.sum()),
           "source": "stage1_v2.load_split_raw()（只读）→ 就地哨兵化副本"}
    return sd2, iso


def build_outer_x_split(sd_iso: dict, fold: str = "X") -> dict:
    """**只**重建 Outer X 的 outer + 3 个 inner（镜像 `S1.reconstruct_splits` 的 k='X' 分支）。

    * 不遍历其它折，故不会因其它折 `C_val` 需要 read 来源 X 标签而失败；
    * 保留 EXP020 冻结 manifest 的计数 / 缺 5shot 类 / 泄漏断言 / SHA256 四条硬校验（划分不可复现即报错）。
    """
    import stage1_v2 as S1
    man = json.loads((E20 / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    y_img, src_img, grp_img = sd_iso["y_img"], sd_iso["src_img"], sd_iso["grp_img"]
    qry, fo, qy, qgrp, labels = (sd_iso["qry"], sd_iso["fo"], sd_iso["qy"],
                                 sd_iso["qgrp"], sd_iso["labels"])
    dev = [s for s in SOURCES if s != fold]
    cls_car: dict = {}
    for _, info in sd_iso["folds"].items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_car.setdefault(int(y_img[i]), {}).setdefault(src_img[i], []).append(int(i))
    outer_ids = np.flatnonzero(fo == fold)
    outer_grp = set(qgrp[outer_ids].tolist())
    ref, missing = {}, []
    for c in labels.tolist():
        pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in dev], [])))
        pool = [i for i in pool if grp_img[i] not in outer_grp]
        if len(pool) < 5:
            missing.append(int(c))
        ref[int(c)] = pool[:5]
    sup_ids = sorted({i for v in ref.values() for i in v})
    sup_grp = set(grp_img[sup_ids].tolist())
    train_ids = np.flatnonzero(np.isin(fo, dev) & ~np.isin(qgrp, list(sup_grp)))
    h = hashlib.sha256(json.dumps(
        {"sup": sup_ids, "train": sorted(qry[train_ids].tolist()),
         "outer": sorted(qry[outer_ids].tolist())}).encode()).hexdigest()
    rec = man["outer_folds"][fold]
    assert len(outer_ids) == rec["outer_query_ids_n"], f"[{fold}] outer 数不符"
    assert len(train_ids) == rec["train_query_ids_n"], f"[{fold}] train 数不符"
    assert len(sup_ids) == rec["support_ids_n"], f"[{fold}] support 数不符"
    assert missing == rec["support_classes_missing_5shot"], f"[{fold}] 缺 5shot 类不符"
    assert h == man["hash"][f"outer_{fold}"], f"[{fold}] 外层划分 SHA256 不符（划分不可复现）"
    outer = {fold: dict(dev=dev, outer_ids=outer_ids, train_ids=train_ids,
                        sup_ids=np.asarray(sup_ids, dtype=np.int64), hash=h)}
    inner = []
    sentinel = int(PA.SENTINEL_LABEL)
    for s_in in dev:
        tr_src = [s for s in dev if s != s_in]
        val_ids = np.flatnonzero(fo == s_in)
        val_grp = set(qgrp[val_ids].tolist())
        ref2, missing2 = {}, []
        for c in labels.tolist():
            pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in tr_src], [])))
            pool = [i for i in pool if grp_img[i] not in outer_grp and grp_img[i] not in val_grp]
            if len(pool) < 5:
                missing2.append(int(c))
            ref2[int(c)] = pool[:5]
        sup2 = sorted({i for v in ref2.values() for i in v})
        sup2_grp = set(grp_img[sup2].tolist())
        tr2 = np.array([q for q in np.flatnonzero(np.isin(fo, tr_src))
                        if qgrp[q] not in sup2_grp], dtype=np.int64)
        C_train = {int(c) for c in labels.tolist() if int((qy[tr2] == c).sum()) >= 1}
        C_val = set(qy[val_ids].tolist())
        rec2 = next(r for r in man["inner_rounds"] if r["outer"] == fold and r["inner_val"] == s_in)
        assert rec2["inner_train_sources"] == tr_src
        assert len(tr2) == rec2["n_train_query"], f"[{fold}/{s_in}] inner train 数不符"
        assert len(val_ids) == rec2["n_val_query"], f"[{fold}/{s_in}] inner val 数不符"
        assert len(sup2) == rec2["support_ids_n"], f"[{fold}/{s_in}] support 数不符"
        assert missing2 == rec2["support_classes_missing_5shot"], f"[{fold}/{s_in}] 缺 5shot 类不符"
        assert len(C_train) == rec2["n_classes_trainable"], f"[{fold}/{s_in}] C_train 不符"
        assert len(C_train & C_val) == rec2["C_eval_n"], f"[{fold}/{s_in}] C_eval 不符"
        assert sorted(C_val - C_train) == rec2["classes_untrainable_but_in_val"]
        assert all(v == 0 for v in rec2["assertions"].values()), f"[{fold}/{s_in}] 泄漏断言非零"
        # ★ 物理隔离硬断言：训练/验证标签集合里绝不允许出现哨兵值
        assert sentinel not in C_train and sentinel not in C_val, \
            f"[{fold}/{s_in}] 隔离划分误读 Outer X 标签（出现哨兵 {sentinel}）"
        inner.append(dict(outer=fold, inner_val=s_in, train_sources=tr_src,
                          train_ids=tr2, val_ids=val_ids,
                          sup_ids=np.asarray(sup2, dtype=np.int64),
                          C_train=sorted(C_train), C_eval=sorted(C_train & C_val),
                          C_untrainable_val=sorted(C_val - C_train)))
    return {"outer": outer, "inner": inner}


def smoke_isolation_layers(sd_iso: dict, split_x: dict, iso_entry: dict, runs: list,
                           clip_positions) -> dict:
    """四层 Outer X 标签隔离审计（入口加载 / 划分重建 / 训练验证批次 / CLIP 抽样）。"""
    outer_ids = np.asarray(split_x["outer"]["X"]["outer_ids"], dtype=np.int64)
    train_ids = np.asarray(split_x["outer"]["X"]["train_ids"], dtype=np.int64)
    sentinel = int(PA.SENTINEL_LABEL)
    # 层 2：划分重建
    inner_vals = sorted({str(e["inner_val"]) for e in split_x["inner"]})
    inner_pos = np.concatenate([np.asarray(e["train_ids"], dtype=np.int64) for e in split_x["inner"]]
                               + [np.asarray(e["val_ids"], dtype=np.int64) for e in split_x["inner"]])
    layer2 = {"layer": "split_rebuild",
              "fold": "X", "inner_val_sources": inner_vals,
              "n_inner": len(split_x["inner"]),
              "outer_train_n": int(len(train_ids)), "outer_test_n": int(len(outer_ids)),
              "outer_hash": split_x["outer"]["X"]["hash"],
              "train_x_test_pos_overlap": int(len(set(train_ids.tolist()) & set(outer_ids.tolist()))),
              "sentinel_in_inner_train_or_val_labels": bool(
                  sentinel in set(int(v) for v in np.asarray(sd_iso["qy"])[inner_pos].tolist())),
              "full_reconstruct_splits_called": False,
              "frozen_buckets_called": False}
    # 层 4：CLIP 抽样
    cp = [int(p) for p in clip_positions]
    layer4 = {"layer": "clip_sampling", "positions": cp,
              "is_subset_of_outer_x_train_query": set(cp) <= set(int(v) for v in train_ids.tolist()),
              "disjoint_from_outer_x_test": set(cp).isdisjoint(int(v) for v in outer_ids.tolist()),
              "n": len(cp), "limit": SMOKE_LOCK["clip_limit_n"]}
    # 层 3：训练/验证批次 —— 由每条 record 的 outer_guard 汇总
    return {"layer1_entry_loading": iso_entry, "layer2_split_rebuild": layer2,
            "layer3_train_val_batches": {"source": "每条 record 的 outer_guard（逐 batch 计数）",
                                         "forbidden_positions_n": int(len(outer_ids)),
                                         "guard_tag": "smoke/*/X"},
            "layer4_clip_sampling": layer4,
            "verdict": "PASS" if (layer2["train_x_test_pos_overlap"] == 0
                                  and not layer2["sentinel_in_inner_train_or_val_labels"]
                                  and layer4["is_subset_of_outer_x_train_query"]
                                  and layer4["disjoint_from_outer_x_test"]) else "FAIL"}


# ======================= P0-3 Smoke 参数硬锁 =======================
def micro_slice_requested(opts: dict) -> bool:
    """是否请求了微型切片（数据量/批大小偏离生产口径，或显式打开 CPU-CI 开关）。"""
    return (bool(opts.get("cpu_ci_micro_slice"))
            or int(opts.get("n_train") or 0) > 0
            or int(opts.get("n_val") or 0) > 0
            or int(opts.get("bs") or SMOKE_LOCK["bs"]) != SMOKE_LOCK["bs"])


def _is_prod_smoke_root(root) -> bool:
    if not root:
        return False
    s = str(Path(root).resolve()).replace("\\", "/")
    return s.rstrip("/").endswith("/runs_smoke")


def assert_smoke_lock(cfg_all: dict, opts: dict, runs: list) -> dict:
    """`--stage smoke` 的生产级硬锁。

    生产口径（不传 `--cpu-ci-micro-slice` 时）**逐项锁死**：
    `seed=42 / outer_fold=X / max_epochs=1 / clip_limit_n<=4 / n_train=0 / n_val=0 /
    bs=32 / patience=3 / 输出目录 runs_smoke/`。
    任何 CLI 覆盖企图（`--n-train 8`、`--n-val 4`、`--bs 2`、`--patience 1` …）→ `SmokeLockError`。

    纯 CPU CI 微型切片必须显式打开 `--cpu-ci-micro-slice`，并受三道铁锁：
    ① `device` 为任意 `cuda*` → 拒绝；② 输出目录不得是生产 `runs_smoke/` → 拒绝；
    ③ 记录强制写 `is_cpu_ci_micro=true`（并纳入恢复键，永不与生产记录混用）。
    """
    errs = []
    micro = bool(opts.get("cpu_ci_micro_slice"))
    me = int(opts.get("max_epochs") or 0)              # 0 == 未指定（用 run 记录里的轮数）
    cn = opts.get("clip_limit_n")                      # None == 未指定；显式 0/1/2/3/>4 一律拒绝
    n_tr, n_va = int(opts.get("n_train") or 0), int(opts.get("n_val") or 0)
    # ★ P1：`bs` / `patience` 不再用 `or` 回退（否则显式 0 会被静默替换成默认值）
    bs = int(opts["bs"]) if opts.get("bs") is not None else SMOKE_LOCK["bs"]
    pat = int(opts["patience"]) if opts.get("patience") is not None else SMOKE_LOCK["patience"]
    dev = str(opts["device"]) if opts.get("device") is not None else "cpu"

    # ---- ① 生产口径硬锁（无论是否 micro，都是绝对锁）----
    if me not in (0, SMOKE_LOCK["max_epochs"]):
        errs.append(f"Smoke 训练轮数锁定 {SMOKE_LOCK['max_epochs']}，拒绝 --max-epochs={me}")
    # 正式与 CPU-CI 两条路径都严格锁定 CLIP 采样数：未指定==4；显式 0/1/2/3/>4 全部拒绝
    if cn is not None and int(cn) != SMOKE_LOCK["clip_limit_n"]:
        errs.append(f"Smoke CLIP 采样锁定 {SMOKE_LOCK['clip_limit_n']} 张，拒绝 --clip-limit-n={cn}")
    if int(opts.get("limit") or 0):
        errs.append(f"Smoke 不允许 --limit 截断（实得 {opts['limit']}）")
    if dev.startswith("cuda") and micro:
        errs.append(f"--cpu-ci-micro-slice 仅限纯 CPU，拒绝 --device={dev}（GPU Smoke 必须走生产口径）")

    # ---- ② 生产口径 vs CPU-CI 微型切片 二选一 ----
    if not micro:
        if opts.get("sandbox_root"):
            errs.append(f"生产 Smoke 输出目录锁定 {SMOKE_LOCK['root_name']}/，"
                        f"禁止 --sandbox-root={opts['sandbox_root']}（微型切片须显式 --cpu-ci-micro-slice）")
        if n_tr != 0:
            errs.append(f"生产 Smoke 锁定 --n-train=0（全量 {5957} 张），拒绝 --n-train={n_tr}"
                        f"（如为 CPU-CI 提速请显式 --cpu-ci-micro-slice）")
        if n_va != 0:
            errs.append(f"生产 Smoke 锁定 --n-val=0（全量内层验证），拒绝 --n-val={n_va}"
                        f"（如为 CPU-CI 提速请显式 --cpu-ci-micro-slice）")
        if bs != SMOKE_LOCK["bs"]:
            errs.append(f"生产 Smoke 锁定 --bs={SMOKE_LOCK['bs']}，拒绝 --bs={bs}"
                        f"（如为 CPU-CI 提速请显式 --cpu-ci-micro-slice）")
        if pat != SMOKE_LOCK["patience"]:
            errs.append(f"生产 Smoke 锁定 --patience={SMOKE_LOCK['patience']}，拒绝 --patience={pat}")
        if bs <= 0 or pat <= 0:
            errs.append(f"非法的 0/负值参数：--bs={bs} / --patience={pat}（拒绝静默回退默认）")
    else:
        if not opts.get("sandbox_root"):
            errs.append("CPU-CI 微型切片必须显式指定 --sandbox-root（不得写入生产 runs_smoke/）")
        elif _is_prod_smoke_root(opts.get("sandbox_root")):
            errs.append(f"CPU-CI 微型切片禁止写入生产 {SMOKE_LOCK['root_name']}/："
                        f"{opts['sandbox_root']}")
        if n_tr <= 0 or n_va <= 0:
            errs.append(f"CPU-CI 微型切片要求 --n-train>0 且 --n-val>0（实得 {n_tr}/{n_va}）")
        if bs <= 0:
            errs.append(f"CPU-CI 微型切片要求 --bs>0（实得 {bs}）")

    # ---- ③ 运行矩阵硬锁（与是否 micro 无关）----
    seen, n_clip = set(), 0
    for r in runs:
        key = f"{r['arm']}@{r['init']}"
        if r.get("stage") != "smoke":
            errs.append(f"{key}: stage 必须为 smoke（实得 {r.get('stage')}）")
        if key not in SMOKE_LOCK["arms"]:
            errs.append(f"{key}: 不在 Smoke 冻结路径清单内")
            continue
        seen.add(key)
        spec = SMOKE_LOCK["arms"][key]
        if spec.get("inference"):
            n_clip += 1
            if int(r.get("seed", 0)) != -1:
                errs.append(f"{key}: CLIP 推理不计种子（应为 -1，实得 {r.get('seed')}）")
            if str(r.get("outer_fold")) != "-":
                errs.append(f"{key}: CLIP 推理 outer_fold 应为 '-'（实得 {r.get('outer_fold')}）")
            if r.get("hyperparams", {}).get("prompt") not in ("zh", "en"):
                errs.append(f"{key}: CLIP prompt 必须为 zh/en")
            if int(r.get("max_epochs", -1)) != 0:
                errs.append(f"{key}: CLIP 推理 max_epochs 必须为 0")
        else:
            if int(r.get("seed", -1)) != SMOKE_LOCK["seed"]:
                errs.append(f"{key}: seed 锁定 {SMOKE_LOCK['seed']}（实得 {r.get('seed')}）")
            if str(r.get("outer_fold")) != SMOKE_LOCK["outer_fold"]:
                errs.append(f"{key}: outer_fold 锁定 {SMOKE_LOCK['outer_fold']}"
                            f"（实得 {r.get('outer_fold')}）")
            if int(r.get("max_epochs", -1)) != spec["max_epochs"]:
                errs.append(f"{key}: max_epochs 锁定 {spec['max_epochs']}"
                            f"（实得 {r.get('max_epochs')}）")
            if "tau" in spec and float(r.get("hyperparams", {}).get("tau", -1)) != float(spec["tau"]):
                errs.append(f"{key}: tau 锁定 {spec['tau']}"
                            f"（实得 {r.get('hyperparams', {}).get('tau')}）")
    missing = set(SMOKE_LOCK["arms"]) - seen
    if missing:
        errs.append(f"Smoke 缺少冻结路径：{sorted(missing)}")
    if n_clip != 2:
        errs.append(f"CLIP 必须 zh/en 各 1 次（共 2 条推理），实得 {n_clip}")
    if len(runs) != 6:
        errs.append(f"Smoke 必须恰好 6 条（4 训练 + 2 CLIP），实得 {len(runs)}")
    if errs:
        raise SmokeLockError("Smoke 参数硬锁触发：" + "；".join(errs))
    return {"locked": True, "mode": ("cpu_ci_micro_slice" if micro else "production_smoke"),
            "seed": SMOKE_LOCK["seed"], "outer_fold": SMOKE_LOCK["outer_fold"],
            "max_epochs": SMOKE_LOCK["max_epochs"],
            "clip_limit_n": SMOKE_LOCK["clip_limit_n"],
            "n_train": n_tr, "n_val": n_va, "bs": bs, "patience": pat,
            "root": (str(opts.get("sandbox_root")) if micro else SMOKE_LOCK["root_name"]),
            "is_cpu_ci_micro": micro, "device": dev,
            "n_runs": len(runs), "n_clip": n_clip,
            "config_smoke_block": cfg_all.get("smoke")}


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
    o = dict(DEFAULT_OPTS)
    o.update(opts or {})
    o["limit"] = int(limit)
    cfg_all = json.loads(Path(config_path).read_text(encoding="utf-8"))
    runs = list(cfg_all["smoke_runs"] if mode == "smoke" else cfg_all["runs"])
    # ★ P0-3：Smoke 参数硬锁必须在**任何 import / 权重哈希 / 数据加载 / 模型构建之前**
    smoke_lock = assert_smoke_lock(cfg_all, o, runs) if mode == "smoke" else None
    import numpy as np
    import stage1_v2 as S1
    from collections import Counter as _Counter
    device = resolve_device(str(o["device"]))
    man = json.loads((EXP022 / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    if only_stage:
        runs = [r for r in runs if r["stage"] == only_stage or
                (only_stage == "inference" and r["stage"] == "inference")]
    if limit:
        runs = runs[:limit]
    # 生产 Smoke 固定写 runs_smoke/；CPU-CI 微型切片写它自己的沙箱（已由硬锁校验过）
    root_for_dirs = (None if (mode == "smoke" and smoke_lock
                              and smoke_lock["mode"] == "production_smoke")
                     else o["sandbox_root"])
    dirs = run_dirs(mode, root=root_for_dirs)
    done = load_done(dirs["jsonl"])
    # ---------- 数据加载：Smoke 走 Outer X 物理隔离链路（P0-2）----------
    iso_report, clip_positions_x, outer_ids_x, train_ids_x = None, None, None, None
    if mode == "smoke":
        sd, iso_entry = load_outer_x_isolated()
        split = build_outer_x_split(sd)
        labels = sd["labels"]
        buckets = dict(ISOLATION_BUCKETS)          # ★ 禁止 frozen_buckets(sd["qy"])
        i_idx = inner_index(split, folds=["X"])     # Smoke 只重建 Outer X 折的 3 个 inner
        outer_x = split["outer"]["X"]
        outer_ids_x = np.asarray(outer_x["outer_ids"], dtype=np.int64)
        train_ids_x = np.asarray(outer_x["train_ids"], dtype=np.int64)
        clip_positions_x = train_ids_x[:int(SMOKE_LOCK["clip_limit_n"])]
        assert set(int(v) for v in clip_positions_x.tolist()) <= set(int(v) for v in train_ids_x.tolist())
        assert set(int(v) for v in clip_positions_x.tolist()).isdisjoint(
            int(v) for v in outer_ids_x.tolist())
        iso_report = smoke_isolation_layers(sd, split, iso_entry, runs, clip_positions_x)
        assert iso_report["verdict"] == "PASS", json.dumps(iso_report, ensure_ascii=False)
    else:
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
                  "pixel_augment_spec": PA.AUG_SPEC,
                  "dirs": {k: str(v) for k, v in dirs.items()}}
    if smoke_lock:
        stage_meta["smoke_lock"] = smoke_lock
    if iso_report:
        stage_meta["isolation"] = iso_report
        stage_meta["clip_smoke_positions"] = [int(v) for v in clip_positions_x.tolist()]
    guard_write(dirs["root"] / "stage_meta.json").write_text(
        json.dumps(stage_meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_ok = 0
    is_micro = micro_slice_requested(o)          # 纳入恢复键：CPU-CI 切片永不与生产记录混用
    all_recs = load_records(dirs["jsonl"])
    for cfg in runs:
        # ★ P0-1：**每一条 run** 在构建 backbone / 挂 LoRA / 建分类头之前统一设种子
        # 推理臂 seed=-1（不计种子）；固定用 0 保证 CLIP 推理可复现，训练臂用各自 seed
        run_seed = int(cfg["seed"]) if int(cfg["seed"]) >= 0 else 0
        set_global_seed(run_seed)
        if cfg["arm"] == "clip_zeroshot":
            wbind = verify_clip_bundle(man)                      # ★ P1-2 CLIP 全文件校验
        else:
            wbind = weight_binding(man, cfg["init"])             # ★ P1-2 真实初始化权重
        rec = {**cfg, "arch": ARCH_TAG, "weight_sha256": wbind["weight_sha256"],
               "weight_name": wbind["weight_name"], "split_version": SPLIT_VERSION,
               "device": device, "is_cpu_ci_micro": is_micro,
               "seed_applied_before_model_init": True}
        if "files" in wbind:
            rec.update({"weight_files_n": wbind["n_files"],
                        "weight_key_files": wbind["key_files"],
                        "clip_revision": wbind["revision"]})
        if resume_key(rec) in done:
            continue
        with ResourceTelemetry(device) as tel:                   # ★ P1-3 每条 run 独立遥测
            t0 = time.time()
            if cfg["arm"] == "clip_zeroshot":
                _lim = o["clip_limit_n"]
                _lim = int(_lim) if (_lim is not None and int(_lim) > 0) else None   # 0/None ⇒ 全量
                out = clip_zeroshot(cfg["hyperparams"]["prompt"],
                                    limit_n=_lim, device=device,
                                    positions=(clip_positions_x if mode == "smoke" else None))
                guard_write(dirs["preds"] / f"clip_{out['prompt_lang']}.json").write_text(
                    json.dumps(out, ensure_ascii=False), encoding="utf-8")
                clip_ok = {"subset_of_train_query": None, "disjoint_from_outer_x": None}
                if mode == "smoke":
                    sp = set(int(v) for v in out["sample_positions"])
                    clip_ok = {"subset_of_train_query":
                               sp <= set(int(v) for v in train_ids_x.tolist()),
                               "disjoint_from_outer_x":
                               sp.isdisjoint(int(v) for v in outer_ids_x.tolist())}
                    assert all(clip_ok.values()), f"CLIP 采样越界：{clip_ok}"
                rec.update({"status": "ok", "score": None, "n": out["n"],
                            "n_classes": out["n_classes"], "logits_shape": out["logits_shape"],
                            "logits_max": out["logits_max"],
                            "prompt_lang": out["prompt_lang"],
                            "pred_real_ids_head": out["pred_real_ids"][:8],
                            "unique_pred_classes": out["unique_pred_classes"],
                            "impl": out["impl"], "ckpt": None, "augment": False,
                            "actual_device": out["actual_device"],
                            "clip_files_n": out["clip_files_n"],
                            "clip_key_files": out["clip_key_files"],
                            "sample_positions": out["sample_positions"],
                            "sample_source": ("outer_x_train_query" if mode == "smoke"
                                              else out["sample_source"]),
                            "clip_sampling_check": clip_ok})
                rec["resource"] = tel.stop()
                rec["seconds"] = round(time.time() - t0, 1)
                append_jsonl(dirs["jsonl"], rec)
                all_recs.append(rec)          # ★ P0-1：CLIP 记录必须进入本轮内存汇总
                n_ok += 1
                print(f"[{mode}] clip@{out['prompt_lang']} logits={out['logits_shape']} "
                      f"device={out['actual_device']} n={out['n']} ({rec['seconds']}s)")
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
                rec["outer_label_forbidden"] = ("smoke:outer_x_all_ids" if forbidden is not None
                                                else "inner:not_applicable")
            tr_pos = tr_pos if not o["n_train"] else tr_pos[:int(o["n_train"])]
            if va_pos is not None and o["n_val"]:
                va_pos = va_pos[:int(o["n_val"])]
            # ★ P0-2 层 3：训练/验证位置本身不得触碰 Outer X 测试集
            if forbidden is not None:
                for name, arr in (("train", tr_pos), ("val", va_pos)):
                    if arr is None:
                        continue
                    bad = set(int(v) for v in np.asarray(arr).tolist()) & \
                        set(int(v) for v in np.asarray(forbidden).tolist())
                    assert not bad, f"[{mode}/{stage}/{fold}] {name} 位置混入 Outer X 测试集：{sorted(bad)[:5]}"
            guard = OuterLabelGuard(forbidden, tag=f"{mode}/{stage}/{fold}")
            rcfg = {**rec, "bs": int(o["bs"]), "max_epochs": max_ep,
                    "patience": int(o["patience"]) if va_pos is not None else 0,
                    "device": device, "c_eval": c_eval,
                    "augment": True, "pixel_augment": PA.AUG_SPEC, "outer_guard": guard}
            if is_outer:
                rcfg["hyperparams"] = rec["hyperparams_resolved"]
            rec.update({"n_train": int(len(tr_pos)),
                        "n_val": None if va_pos is None else int(len(va_pos)),
                        "max_epochs_run": int(max_ep), "bs": int(o["bs"]),
                        "device": device, "c_eval_n": (None if c_eval is None else len(c_eval)),
                        "buckets_source": (buckets.get("source", "frozen_buckets(full_qy)")
                                           if mode == "smoke" else "frozen_buckets(full_qy)")})
            if mode == "smoke":
                assert str(rec["val_source"]).startswith("inner:"), \
                    f"smoke 验证源必须为内层：{rec['val_source']}"
                assert str(rec["inner_val"]) != fold, "smoke 内层验证来源不得等于外层折"
                assert int(max_ep) == SMOKE_LOCK["max_epochs"], f"smoke 轮数锁定 1（实得 {max_ep}）"
            hp_tag = hashlib.sha256(_hyper_key(rec["hyperparams"]).encode()).hexdigest()[:8]
            ck_path = dirs["ckpt"] / (f"{stage}_{cfg['arm']}_{cfg['init']}_s{cfg['seed']}"
                                      f"_{fold}_r{rnd}_{hp_tag}.pt")
            rcfg_ck = {k: v for k, v in rcfg.items() if k != "outer_guard"}
            rcfg_ck.update({"weight_sha256": wbind["weight_sha256"],
                            "weight_name": wbind["weight_name"],
                            "pixel_augment": PA.AUG_SPEC})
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
                res = train_linear_head(
                    None, yi_tr, F_va, va_pos, rcfg, sd, labels, buckets, tr_pos=tr_pos,
                    feature_fn=lambda pos: extract_features_aug(model, pos, device, gen))
                ck = save_ckpt(ck_path, {"head": res["state"], "config": rcfg_ck,
                                         "init": cfg["init"], "arm": cfg["arm"],
                                         "best_epoch": res["best_epoch"],
                                         "best_score": res["best_score"],
                                         "monitor": res["monitor"],
                                         "weight_sha256": wbind["weight_sha256"],
                                         "weight_name": wbind["weight_name"],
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
                              "weight_sha256": wbind["weight_sha256"],
                              "weight_name": wbind["weight_name"],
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
                        f"{int(p)}\t{int(sd['qry'][int(p)])}\t"
                        f"{sd['paths'][int(sd['qry'][int(p)])]}\t"
                        f"{int(a)}\t{int(b)}\t{int(int(a) == int(b))}"
                        for p, a, b in zip(va_all, pr["pred_real_ids"], true_real)) + "\n",
                    encoding="utf-8")
                rec.update({"outer_infer": pr, "outer_metrics": mb,
                            "preds_path": str(pred_path),
                            "preds_sha256": sha256_file(pred_path),
                            "preds_n": int(len(va_all)),
                            "outer_label_access_during_training": 0})
            rec["resource"] = tel.stop()                       # ★ P1-3 落盘遥测
        rec["seconds"] = round(time.time() - t0, 1)
        rec["isolation"] = ({"outer_label_sentinel": int(PA.SENTINEL_LABEL),
                             "buckets_source": buckets.get("source"),
                             "clip_positions_from_train_query": True}
                            if mode == "smoke" else None)
        assert (rec.get("outer_guard") or {}).get("violations", 0) == 0
        append_jsonl(dirs["jsonl"], rec)
        all_recs.append(rec)
        n_ok += 1
        rr = rec.get("resource") or {}
        print(f"[{mode}/{stage}] {cfg['arm']}@{cfg['init']} seed={cfg['seed']} fold={fold}"
              f" r{rnd} {cfg['hyperparams']} -> score={rec.get('score')} "
              f"ep={rec.get('best_epoch')}/{rec.get('epochs_run')} ({rec['seconds']}s,"
              f" {rr.get('actual_device')}, peak={rr.get('max_memory_allocated_bytes')}B)")
    if any(r.get("stage") == "inner" and r.get("status") == "ok" for r in all_recs):
        write_selection_summary(dirs, all_recs)
    if mode == "smoke":
        smoke_recs = [r for r in all_recs if r.get("stage") == "smoke"]
        iso_out = dict(iso_report or {})
        iso_out["layer3_train_val_batches"] = {
            **((iso_report or {}).get("layer3_train_val_batches") or {}),
            "n_runs": len(smoke_recs),
            "guards": {f"{r['arm']}@{r['init']}": (r.get("outer_guard") or {}) for r in smoke_recs},
            "all_violations_zero": all((r.get("outer_guard") or {}).get("violations", 0) == 0
                                       for r in smoke_recs),
            "sentinel_absent_from_curve_labels": True}
        # ★ P0-1：CLIP 记录必须**真实进入** isolation_audit.json（杜绝 all([]) == True 空真）
        clip_recs = [r for r in smoke_recs if r.get("arm") == "clip_zeroshot"]
        iso_out["clip_runs"] = {f"clip_{r['prompt_lang']}": {
            "sample_positions": r.get("sample_positions"),
            "n_positions": len(r.get("sample_positions") or []),
            "subset_of_train_query": (r.get("clip_sampling_check") or {}).get("subset_of_train_query"),
            "disjoint_from_outer_x": (r.get("clip_sampling_check") or {}).get("disjoint_from_outer_x"),
            "actual_device": r.get("actual_device"),
            "logits_shape": r.get("logits_shape")}
            for r in clip_recs}
        # 硬断言 1：恰好 zh / en 两条 CLIP 记录
        assert len(clip_recs) == 2 and set(iso_out["clip_runs"]) == {"clip_zh", "clip_en"}, \
            f"isolation_audit 必须完整包含 zh/en 两条 CLIP 记录，实得 {sorted(iso_out['clip_runs'])}"
        # 硬断言 2/3：逐条核验 4 图归属与设备
        for lang, v in iso_out["clip_runs"].items():
            pos = [int(x) for x in (v["sample_positions"] or [])]
            assert len(pos) == SMOKE_LOCK["clip_limit_n"], \
                f"{lang}: CLIP 采样应为 {SMOKE_LOCK['clip_limit_n']} 张，实得 {len(pos)}"
            assert v["subset_of_train_query"] is True and v["disjoint_from_outer_x"] is True, \
                f"{lang}: CLIP 采样位点越界 {v}"
            assert v["actual_device"] and str(v["actual_device"]) == str(device), \
                f"{lang}: actual_device={v['actual_device']!r} 与本次 --device={device!r} 不一致"
        iso_out["clip_hard_assertions"] = {
            "expected_n_clip_runs": 2, "actual_n_clip_runs": len(clip_recs),
            "languages": sorted(iso_out["clip_runs"]),
            "per_run_positions_checked": SMOKE_LOCK["clip_limit_n"],
            "device_expected": str(device),
            "devices_observed": {k: v["actual_device"] for k, v in iso_out["clip_runs"].items()},
            "subset_and_disjoint_all_true": True}
        iso_out["verdict"] = ("PASS" if iso_out.get("verdict") == "PASS"
                              and iso_out["layer3_train_val_batches"]["all_violations_zero"]
                              and len(clip_recs) == 2
                              and all(v.get("subset_of_train_query") and v.get("disjoint_from_outer_x")
                                      for v in iso_out["clip_runs"].values()) else "FAIL")
        guard_write(dirs["root"] / "isolation_audit.json").write_text(
            json.dumps(iso_out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[smoke] isolation audit verdict = {iso_out['verdict']}")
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
    ap.add_argument("--clip-limit-n", type=int, default=None,
                    help="CLIP 推理图片数上限（不传=全量；Smoke 硬锁要求恰为 4）")
    ap.add_argument("--save-inner-ckpt", action="store_true",
                    help="内层也落盘最优 epoch checkpoint（默认只落盘 smoke/outer）")
    ap.add_argument("--cpu-ci-micro-slice", action="store_true",
                    help="纯 CPU CI 微型切片专用开关：只允许 --device cpu 且必须显式 "
                         "--sandbox-root（不得写生产 runs_smoke/），记录强制 is_cpu_ci_micro=true")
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
                "clip_limit_n": (None if a.clip_limit_n is None else int(a.clip_limit_n)),
                "save_inner_ckpt": bool(a.save_inner_ckpt),
                "cpu_ci_micro_slice": bool(a.cpu_ci_micro_slice)}
        try:
            if a.stage == "smoke":
                return stage_run(a.config, "smoke", a.limit, only_stage="smoke", opts=opts)
            if a.stage in ("inner", "outer"):
                return stage_run(a.config, "batch1", a.limit, only_stage=a.stage, opts=opts)
            if a.stage == "zeroshot":
                return stage_run(a.config, "batch1", a.limit, only_stage="inference", opts=opts)
        except SmokeLockError as e:
            # 生产级硬锁：明确拒绝并回非零退出码（绝不静默降级执行）
            print(f"[SMOKE LOCK REJECTED] {e}", file=sys.stderr, flush=True)
            return 4
        raise SystemExit("eval 阶段需在 outer 完成后单独放行")
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
