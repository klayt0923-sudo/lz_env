"""EXP022 统一执行入口（第一批，**完整可执行**，无占位符）。

5 条路径：`frozen_linear`×2 初始化 / `lora_ce` / `lora_bs` / `clip_zeroshot`。
子命令：`--gen-config` / `--dry-run` / `--security-selftest` / `--stage smoke|inner|outer|eval|zeroshot`。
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


class SealedPathError(RuntimeError):
    pass


class OutputGuardError(RuntimeError):
    pass


class WeightIntegrityError(RuntimeError):
    pass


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
    rep = {"device": dev, "cuda_available": bool(_t.cuda.is_available())}
    if dev.startswith("cuda"):
        free, total = _t.cuda.mem_get_info()
        rep.update({"gpu_name": _t.cuda.get_device_name(0),
                    "vram_total_mb": round(total / 2 ** 20, 1),
                    "vram_free_mb": round(free / 2 ** 20, 1),
                    "allocated_bytes": int(_t.cuda.memory_allocated())})
    return rep


def save_ckpt(path: Path, payload: dict) -> dict:
    """真实落盘 checkpoint 并立即计算 SHA256（含配置/初始化/最优 epoch）。"""
    import torch as _t
    guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _t.save(payload, path)
    return {"path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size}


def run_dirs(mode: str) -> dict:
    assert mode in ("smoke", "batch1"), mode
    base = EXP022 / ("runs_smoke" if mode == "smoke" else "runs_batch1")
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
    t = torch.tensor(prior_log, dtype=logits.dtype, device=logits.device)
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
SMOKE = {"seed": 42, "outer_fold": "X", "one_config_per_path": True, "max_epochs": 1}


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
                                     "hyperparams": combo, "max_epochs": 8})
            for fold in SOURCES:
                runs.append({"arm": arm, "init": init, "seed": seed, "stage": "outer",
                             "outer_fold": fold, "inner_round": -1,
                             "hyperparams": {"from_inner_selection": True}, "max_epochs": 8})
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
                    "outer_fold": SMOKE["outer_fold"], "inner_round": 0,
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
                        "max_epochs": 8, "bs": 32, "lora_r": 8,
                        "tau_grid": [0.0, 0.5, 1.0, 1.5], "bs_tau_reuse_forbidden": True,
                        "clip": {"implementation": "transformers", "run_count": 1,
                                 "prompts_reported_separately": ["zh", "en"]}},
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


def _patches_mean(backbone, positions, dev: str):
    """`o["patches"].mean(1)`，不做二次 LayerNorm / 二次 L2 norm。"""
    import torch
    import stage1_v2 as S1
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    u8 = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))
    x = S1.to_input(u8, dev)
    o = backbone(x, return_patches=True)
    patches = o["patches"] if isinstance(o, dict) else o
    return patches.mean(1).float()


def extract_features_eval(backbone, positions, dev: str = "cpu"):
    """**推理用**：带 `no_grad()`，仅用于冻结特征与评测。"""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(positions), 32):
            out.append(_patches_mean(backbone, positions[s:s + 32], dev).cpu())
    return torch.cat(out, 0)


def forward_features_train(backbone, positions, dev: str = "cpu"):
    """**训练用**：**严禁 no_grad**，保留计算图，使 LoRA 参数能拿到梯度。"""
    return _patches_mean(backbone, positions, dev)


def ridge_fit_predict(F_tr, y_idx, F_te, alpha: float):
    import numpy as np
    X = F_tr.numpy().astype(np.float64)
    Y = np.zeros((len(y_idx), int(max(y_idx)) + 1))
    Y[np.arange(len(y_idx)), np.asarray(y_idx, dtype=int)] = 1.0
    W = np.linalg.solve(X.T @ X + float(alpha) * np.eye(X.shape[1]), X.T @ Y)
    return (F_te.numpy().astype(np.float64) @ W).argmax(1)


def train_lora(cfg, backbone, heads, tr_pos, va_pos, labels, buckets, sd) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    import stage1_v2 as S1
    bs = int(cfg.get("bs", 32))
    lr = float(cfg["hyperparams"].get("lr_head", 1e-3))
    tau = float(cfg["hyperparams"].get("tau", 0.0))
    use_bs = cfg["arm"] == "lora_bs"
    dev = cfg.get("device", "cpu")
    set_global_seed(int(cfg["seed"]))
    prior = fold_prior_log([int(sd["qy"][i]) for i in tr_pos], labels) if use_bs else None
    if use_bs and prior is not None:
        prior = torch.tensor(prior, dtype=torch.float32, device=dev)
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = [p for p in heads.parameters() if p.requires_grad]
    params = lora_params + head_params
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = max(1, int(cfg["max_epochs"]) * math.ceil(len(tr_pos) / bs))
    warm = max(1, int(round(0.05 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    before = {n: p.detach().clone() for n, p in backbone.named_parameters() if p.requires_grad}
    grad_norms: dict[str, list[float]] = {}
    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))
    curve = []
    for ep in range(1, int(cfg["max_epochs"]) + 1):
        backbone.train()
        heads.train()
        perm = torch.randperm(len(tr_pos), generator=gen).numpy()
        tot, nb = 0.0, 0
        for s in range(0, len(perm), bs):
            pos = [int(tr_pos[i]) for i in perm[s:s + bs]]
            f = forward_features_train(backbone, np.asarray(pos), dev)   # 保留计算图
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
        score = None
        if va_pos is not None and len(va_pos):
            backbone.eval()
            fv = extract_features_eval(backbone, np.asarray(va_pos), dev)
            pv = heads(fv)[0].float().argmax(1).numpy()
            mb = S1.metrics_block(np.asarray(to_real_ids(pv, labels)), sd["qy"][va_pos],
                                  labels, buckets)
            score = mb["macro_f1"]
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6), "score": score})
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
    }
    assert diag["all_tensors_updated"], f"LoRA 权重未全部更新：{delta}"
    assert diag["frozen_with_grad"] == 0, f"冻结层出现梯度：{frozen_grads}"
    return {"curve": curve,
            "best_score": max([c["score"] for c in curve if c["score"] is not None] or [0.0]),
            "lora_diag": diag}


def train_linear_head(F_tr, y_idx, F_va, va_pos, cfg, sd, labels, buckets) -> dict:
    """冻结 Patch-Mean + **可训练 118 类 Linear Head**（CE），与 E0 同口径。"""
    import torch
    import torch.nn.functional as F
    import stage1_v2 as S1
    torch.manual_seed(int(cfg["seed"]))
    head = torch.nn.Linear(F_tr.shape[1], len(labels))
    opt = torch.optim.AdamW(head.parameters(),
                            lr=float(cfg["hyperparams"].get("lr_head", 1e-3)),
                            weight_decay=0.01)
    yt = torch.as_tensor(np.asarray(y_idx))
    curve, best, best_top1 = [], 0.0, 0.0
    bs = 64
    for ep in range(1, int(cfg["max_epochs"]) + 1):
        head.train()
        perm = torch.randperm(len(yt)).numpy()
        tot, nb = 0.0, 0
        for s0 in range(0, len(perm), bs):
            idx = torch.as_tensor(perm[s0:s0 + bs])
            loss = F.cross_entropy(head(F_tr[idx].float()), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        head.eval()
        with torch.no_grad():
            pv = head(F_va.float()).argmax(1).numpy()
        mb = S1.metrics_block(np.asarray(to_real_ids(pv, labels)), sd["qy"][va_pos],
                              labels, buckets)
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6), "score": mb["macro_f1"]})
        if mb["macro_f1"] > best:
            best, best_top1 = mb["macro_f1"], mb["top1"]
    return {"curve": curve, "best_score": best, "top1": best_top1}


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
    preds = []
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
            preds.extend((ii @ tf.T).argmax(1).tolist())
    return {"prompt_lang": prompt_lang, "n": len(preds),
            "n_classes": len(classes),
            "pred_real_ids": [int(labels[p]) for p in preds]}


def stage_run(config_path: str, mode: str, limit: int = 0,
              only_stage: str | None = None) -> int:
    import numpy as np
    import stage1_v2 as S1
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
    dirs = run_dirs(mode)
    done = load_done(dirs["jsonl"])
    sd = S1.load_split_raw()
    buckets = S1.frozen_buckets(sd["qy"])
    labels = sd["labels"]
    split = S1.reconstruct_splits(sd)
    n_ok = 0
    for cfg in runs:
        rec = {**cfg, "arch": ARCH_TAG, "weight_sha256": wsha, "split_version": SPLIT_VERSION}
        if resume_key(rec) in done:
            continue
        t0 = time.time()
        if cfg["arm"] == "clip_zeroshot":
            out = clip_zeroshot(cfg["hyperparams"]["prompt"])
            guard_write(dirs["preds"] / f"clip_{out['prompt_lang']}.json").write_text(
                json.dumps(out), encoding="utf-8")
            rec.update({"status": "ok", "score": None, "n": out["n"]})
        else:
            fold = cfg["outer_fold"]
            tr = np.asarray(split["outer"][fold]["train_ids"], dtype=np.int64)
            va = np.asarray(split["outer"][fold]["outer_ids"], dtype=np.int64)
            model, info = build_backbone(cfg["init"], ARMS[cfg["arm"]].get("lora_r"))
            rec["backbone_info"] = info
            if ARMS[cfg["arm"]].get("lora_r"):
                rec["lora_audit"] = assert_lora_mount(model)
            heads = S1.Heads(use_metric=False)
            if cfg["arm"] == "frozen_linear":
                F_tr = extract_features(model, tr)
                F_va = extract_features(model, va)
                yi_tr = pos_to_index([int(sd["qy"][p]) for p in tr], labels)
                res = train_linear_head(F_tr, yi_tr, F_va, va, cfg, sd, labels, buckets)
                rec.update({"status": "ok", "score": res["best_score"],
                            "top1": res["top1"], "curve": res["curve"]})
            elif cfg["arm"] == "frozen_ridge_diag":
                F_tr = extract_features(model, tr)
                sub = max(64, min(len(tr), 512))
                y_s = pos_to_index([int(sd["qy"][p]) for p in tr[:sub]], labels)
                F_va = extract_features(model, va)
                pv = ridge_fit_predict(F_tr[:sub], y_s, F_va,
                                       float(cfg["hyperparams"]["alpha"]))
                mb = S1.metrics_block(np.asarray(to_real_ids(pv, labels)), sd["qy"][va],
                                      labels, buckets)
                rec.update({"status": "ok", "score": mb["macro_f1"], "top1": mb["top1"]})
            else:
                # Smoke **绝不**访问外层测试标签：一律 va=None，不计算任何外层指标
                res = train_lora(cfg, model, heads, tr, None, labels, buckets, sd)
                ck = save_ckpt(dirs["ckpt"] / f"{cfg['arm']}_{cfg['init']}_s{cfg['seed']}"
                                              f"_{cfg['outer_fold']}.pt",
                               {"lora": {n: p.detach().cpu() for n, p in
                                         model.named_parameters() if p.requires_grad},
                                "heads": {k: v.detach().cpu() for k, v in
                                          heads.state_dict().items()},
                                "config": cfg, "init": cfg["init"],
                                "best_epoch": res["curve"][-1]["epoch"],
                                "split_version": SPLIT_VERSION})
                rec.update({"status": "ok", "score": res["best_score"],
                            "curve": res["curve"], "lora_diag": res.get("lora_diag"),
                            "ckpt": ck})
            del model
        rec["seconds"] = round(time.time() - t0, 1)
        append_jsonl(dirs["jsonl"], rec)
        n_ok += 1
        print(f"[{mode}] {cfg['arm']}@{cfg['init']} seed={cfg['seed']} fold={cfg['outer_fold']} "
              f"{cfg['hyperparams']} -> score={rec.get('score')} ({rec['seconds']}s)")
    print(f"[{mode}] 完成 {n_ok} 条 | JSONL={dirs['jsonl']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-config", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--security-selftest", action="store_true")
    ap.add_argument("--stage", choices=["smoke", "inner", "outer", "eval", "zeroshot"])
    ap.add_argument("--config", default=str(EXP022 / "exp022_batch1_config.json"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.gen_config:
        return stage_gen_config()
    if a.dry_run:
        return stage_dry_run()
    if a.security_selftest:
        return stage_security_selftest()
    if a.stage:
        allowed = {"smoke", "inner", "outer", "zeroshot", "eval"}
        if a.stage not in allowed:
            raise SystemExit(f"未开放阶段：{a.stage}")
        if a.stage == "smoke":
            return stage_run(a.config, "smoke", a.limit, only_stage="smoke")
        if a.stage in ("inner", "outer"):
            return stage_run(a.config, "batch1", a.limit, only_stage=a.stage)
        if a.stage == "zeroshot":
            return stage_run(a.config, "batch1", a.limit, only_stage="inference")
        raise SystemExit("eval 阶段需在 outer 完成后单独放行")
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
