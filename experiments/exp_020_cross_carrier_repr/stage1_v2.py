"""EXP020 Stage 1 v2 —— 一阶段跨载体表征适配（全自包含：训练 + 评测 + 探针 B + 效率）。

起点与特征口径
==============
* 起点 `checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt`，走项目内
  `build_model("dinov2_b14_full", num_classes=254)`（**严禁 timm 原版预训练**），与
  B0 / B2 / C1 完全同一特征空间。
* 前向 `o = model(x, return_patches=True)`；`f = o["patches"].mean(1)`。patch tokens 已含
  最终 LayerNorm，**不再套 norm**；冒烟断言与 `exp_010a/cache/dinov2_patches.npy` 的
  `.mean(0)` 满足 cos > 0.9999。
* 旧 254 类头**物理移除**：`proj -> Identity`，`classifier_weight -> 冻结 (1,768) 全零占位`，
  `log_scale -> 冻结标量`。新挂 118 类分类头（90,742）与度量头（98,432），独立随机初始化。
* LoRA 只挂 `blocks.11.attn.qkv`(2304x768) 与 `blocks.11.attn.proj`(768x768)；
  r=4 -> 18,432 / r=8 -> 36,864。patch_embed / blocks.0-10 / blocks.11 原权重 / final
  LayerNorm 全部 `requires_grad=False`。

协议
====
* 嵌套 C+：4 外层折（Source-LOCO）× 3 内层轮（内层只用 2 个内层训练来源）。
* 内层：118 维头不动，对**零训练样本类**做一致 logits 屏蔽；不可训练类的验证样本在完整
  验证准确率里记为错判（不删减）；按 3 轮 `C_eval` Macro-F1 等权均值选超参。
* 外层：3 个开发来源全量 Train_Query 训练，**训练期不做任何外层评测**（零窥探）；
  评测时**不屏蔽类别、不截断 Top-5**；rank / λ_cc / 停止轮数 100% 取自内层产物。
* 一切落盘预测先 `argmax` 位置索引 -> 真实类别 ID，再进评测与写文件。

CLI
===
    python stage1_v2.py --stage prep
    python stage1_v2.py --stage smoke
    python stage1_v2.py --stage inner
    python stage1_v2.py --stage outer --seed 42 --save-ckpt
    python stage1_v2.py --stage probeB
    python stage1_v2.py --stage efficiency
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------- #
R = Path("/home/lhdx/data/LZ/repo")
W = Path("/home/lhdx/r08/exp020")
CACHE = W / "cache"
LOGS = W / "logs"
CKPTS = W / "ckpt_v2"
CKPT_EXP001C = R / "checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt"
HUST = Path("/home/lhdx/data/LZ/data/HUST-OBC")
TORCH_HOME = str(Path.home() / "data/LZ/torch_home")
MANIFEST = W / "exp020_split_manifest.json"
SPLIT_NPZ = CACHE / "stage1_v2_split.npz"
IMG_CACHE = CACHE / "hust224_gray_u8.npy"
RUNS_JSONL = W / "stage1_v2_runs.jsonl"
SELECTION = W / "stage1_v2_selection.json"

SOURCES = ["X", "G", "H", "L"]
ARCH_TAG = "stage1_v2_two_heads_v3"      # 代码/架构版本戳：断点续跑只认同版本记录
N_CLS = 118
DIM = 768
METRIC_DIM = 128
TAU = 0.07
K5 = 5
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)

CFG = dict(
    epochs=8, batch_size=32, lr_head=1e-3, lr_lora=5e-4, weight_decay=0.01,
    warmup_ratio=0.05, grad_clip=1.0, lora_alpha=16, lora_dropout=0.05, tau=TAU,
    seeds=(42, 43, 44), ranks=(4, 8), lam_grid=(0.1, 0.3, 0.5, 1.0),
    n_cls_per_batch=8, per_src_per_class=2, patience=3, min_delta=1e-3,
    lora_targets=("blocks.11.attn.qkv", "blocks.11.attn.proj"),
    ridg_alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1.0),
)

_DEV_TENSORS: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def log(*a) -> None:
    print(*a, flush=True)


# --------------------------------------------------------------------------- #
# 数据与划分
# --------------------------------------------------------------------------- #
def load_split_raw() -> dict:
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz",
                allow_pickle=True)
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/"
                        "folds_5shot_cache.json").read_text())
    y_img = D["y"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    labels = np.unique(c3["labels"].astype(np.int64))
    assert np.array_equal(labels, np.unique(y_img[qry])), "c3.labels 与 dev 查询真实标签集合不一致"
    return dict(paths=np.asarray([str(p) for p in D["path"]]), y_img=y_img,
                src_img=np.asarray([str(s) for s in D["source"]]),
                grp_img=np.asarray([str(g) for g in D["group_id"]]),
                labels=labels, qry=qry, fo=np.asarray([str(x) for x in c3["fold"]]),
                qy=y_img[qry], qsrc=np.asarray([str(s) for s in c3["source"]]),
                qgrp=np.asarray([str(g) for g in c3["group_id"]]), folds=folds, c3=c3)


def reconstruct_splits(sd: dict) -> dict:
    """与 stage1_manifest.py 逐行等价；用 manifest 的计数 / 缺5shot类 / 泄漏断言 / SHA256 硬校验。"""
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    y_img, src_img, grp_img = sd["y_img"], sd["src_img"], sd["grp_img"]
    qry, fo, qy, qgrp, labels = sd["qry"], sd["fo"], sd["qy"], sd["qgrp"], sd["labels"]

    cls_car: dict[int, dict[str, list[int]]] = {}
    for _, info in sd["folds"].items():
        for i in np.asarray(info["sup"], dtype=np.int64):
            cls_car.setdefault(int(y_img[i]), {}).setdefault(src_img[i], []).append(int(i))

    out = {"outer": {}, "inner": []}
    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        outer_ids = np.flatnonzero(fo == k)
        outer_grp = set(qgrp[outer_ids].tolist())
        ref, missing = {}, []
        for c in labels.tolist():
            pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in dev], [])))
            pool = [i for i in pool if grp_img[i] not in outer_grp]
            if len(pool) < K5:
                missing.append(int(c))
            ref[int(c)] = pool[:K5]
        sup_ids = sorted({i for v in ref.values() for i in v})
        sup_grp = set(grp_img[sup_ids].tolist())
        train_ids = np.flatnonzero(np.isin(fo, dev) & ~np.isin(qgrp, list(sup_grp)))
        h = hashlib.sha256(json.dumps(
            {"sup": sup_ids, "train": sorted(qry[train_ids].tolist()),
             "outer": sorted(qry[outer_ids].tolist())}).encode()).hexdigest()
        rec = man["outer_folds"][k]
        assert len(outer_ids) == rec["outer_query_ids_n"], f"[{k}] outer 数不符"
        assert len(train_ids) == rec["train_query_ids_n"], f"[{k}] train 数不符"
        assert len(sup_ids) == rec["support_ids_n"], f"[{k}] support 数不符"
        assert missing == rec["support_classes_missing_5shot"], f"[{k}] 缺 5shot 类不符"
        assert h == man["hash"][f"outer_{k}"], f"[{k}] 外层划分 SHA256 不符（划分不可复现）"
        out["outer"][k] = dict(dev=dev, outer_ids=outer_ids, train_ids=train_ids,
                               sup_ids=np.asarray(sup_ids, dtype=np.int64), hash=h)

    for k in SOURCES:
        dev = [s for s in SOURCES if s != k]
        outer_grp = set(qgrp[fo == k].tolist())
        for s_in in dev:
            tr_src = [s for s in dev if s != s_in]
            val_ids = np.flatnonzero(fo == s_in)
            val_grp = set(qgrp[val_ids].tolist())
            ref, missing = {}, []
            for c in labels.tolist():
                pool = sorted(set(sum([cls_car.get(int(c), {}).get(s, []) for s in tr_src], [])))
                pool = [i for i in pool if grp_img[i] not in outer_grp and grp_img[i] not in val_grp]
                if len(pool) < K5:
                    missing.append(int(c))
                ref[int(c)] = pool[:K5]
            sup_ids = sorted({i for v in ref.values() for i in v})
            sup_grp = set(grp_img[sup_ids].tolist())
            train_ids = np.array([q for q in np.flatnonzero(np.isin(fo, tr_src))
                                  if qgrp[q] not in sup_grp], dtype=np.int64)
            C_train = {int(c) for c in labels.tolist() if int((qy[train_ids] == c).sum()) >= 1}
            C_val = set(qy[val_ids].tolist())
            rec = next(r for r in man["inner_rounds"] if r["outer"] == k and r["inner_val"] == s_in)
            assert rec["inner_train_sources"] == tr_src
            assert len(train_ids) == rec["n_train_query"], f"[{k}/{s_in}] inner train 数不符"
            assert len(val_ids) == rec["n_val_query"], f"[{k}/{s_in}] inner val 数不符"
            assert len(sup_ids) == rec["support_ids_n"], f"[{k}/{s_in}] support 数不符"
            assert missing == rec["support_classes_missing_5shot"], f"[{k}/{s_in}] 缺 5shot 类不符"
            assert len(C_train) == rec["n_classes_trainable"], f"[{k}/{s_in}] C_train 不符"
            assert len(C_train & C_val) == rec["C_eval_n"], f"[{k}/{s_in}] C_eval 不符"
            assert sorted(C_val - C_train) == rec["classes_untrainable_but_in_val"]
            assert all(v == 0 for v in rec["assertions"].values()), f"[{k}/{s_in}] 泄漏断言非零"
            out["inner"].append(dict(outer=k, inner_val=s_in, train_sources=tr_src,
                                     train_ids=train_ids, val_ids=val_ids,
                                     sup_ids=np.asarray(sup_ids, dtype=np.int64),
                                     C_train=sorted(C_train), C_eval=sorted(C_train & C_val),
                                     C_untrainable_val=sorted(C_val - C_train)))
    return out


def frozen_buckets(qy: np.ndarray) -> dict:
    cnt = Counter(qy.tolist())
    order = sorted(cnt, key=lambda c: -cnt[c])
    head, med, tail = set(order[:30]), set(order[30:88]), set(order[-30:])
    assert len(head) == 30 and len(med) == 58 and len(tail) == 30
    assert max(cnt[c] for c in tail) == 49 and min(cnt[c] for c in tail) == 15
    assert tail == {c for c, k in cnt.items() if k <= 49}
    return {"head": sorted(head), "medium": sorted(med), "tail": sorted(tail),
            "tail_freq_range": [min(cnt[c] for c in tail), max(cnt[c] for c in tail)],
            "head_min_freq": min(cnt[c] for c in head)}


# --------------------------------------------------------------------------- #
# 图像缓存 / 输入 / 增强
# --------------------------------------------------------------------------- #
def build_image_cache(sd: dict, force: bool = False) -> Path:
    from PIL import Image
    CACHE.mkdir(parents=True, exist_ok=True)
    if IMG_CACHE.exists() and not force:
        arr = np.load(IMG_CACHE, mmap_mode="r")
        if tuple(arr.shape) == (len(sd["qry"]), 224, 224):
            log(f"[cache] 复用 {IMG_CACHE} {tuple(arr.shape)}")
            return IMG_CACHE
    n = len(sd["qry"])
    out = np.lib.format.open_memmap(IMG_CACHE, mode="w+", dtype=np.uint8, shape=(n, 224, 224))
    t0 = time.perf_counter()
    for j, qi in enumerate(sd["qry"]):
        with Image.open(HUST / sd["paths"][int(qi)]) as im:
            out[j] = np.asarray(im.convert("L").resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        if (j + 1) % 2000 == 0:
            log(f"[cache] {j + 1}/{n} ({time.perf_counter() - t0:.0f}s)")
    out.flush()
    del out
    log(f"[cache] 写入 {IMG_CACHE} ({n},224,224) 用时 {time.perf_counter() - t0:.0f}s")
    return IMG_CACHE


def to_input(u8: torch.Tensor, dev: str) -> torch.Tensor:
    """uint8 灰度 -> exp_001c 口径：/255 -> 复制 3 通道 -> ImageNet mean/std。"""
    if dev not in _DEV_TENSORS:
        _DEV_TENSORS[dev] = (torch.tensor(IMG_MEAN, device=dev).view(1, 3, 1, 1),
                             torch.tensor(IMG_STD, device=dev).view(1, 3, 1, 1))
    mean, std = _DEV_TENSORS[dev]
    x = u8.to(dev, non_blocking=True).float().div_(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
    return (x - mean) / std


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """白名单增强：亮度/对比度抖动 + 轻微高斯噪声。禁翻转/旋转/弹性形变/CutMix。"""
    b = x.shape[0]
    gain = 1.0 + 0.2 * (torch.rand(b, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 2.0
    bias = (torch.rand(b, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 0.1
    x = (x * gain + bias).clamp(0.0, 1.0)
    mask = torch.rand(b, 1, 1, 1, device=x.device, generator=gen) < 0.5
    noise = 0.01 * torch.randn(x.shape, device=x.device, generator=gen)
    return torch.where(mask, (x + noise).clamp(0.0, 1.0), x)


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
_BASE: nn.Module | None = None


def base_model() -> nn.Module:
    global _BASE
    if _BASE is None:
        import sys
        sys.path.insert(0, str(R))
        from models.backbone_factory import build_model
        m, _ = build_model("dinov2_b14_full", num_classes=254, torch_home=TORCH_HOME)
        st = torch.load(CKPT_EXP001C, map_location="cpu", weights_only=False)
        m.load_state_dict(st["model"])
        m.eval()
        _BASE = m
        log(f"[model] exp_001c 权重载入完成 epoch={st.get('epoch')} "
            f"sha256={hashlib.sha256(CKPT_EXP001C.read_bytes()).hexdigest()[:16]}")
    return _BASE


def strip_legacy_head(model: nn.Module) -> dict:
    old = {"proj_shape": list(model.proj.weight.shape),
           "classifier_weight_shape": list(model.classifier_weight.shape),
           "n_params_removed": int(sum(p.numel() for p in model.proj.parameters())
                                    + model.classifier_weight.numel() + model.log_scale.numel())}
    model.proj = nn.Identity()
    model.classifier_weight = nn.Parameter(torch.zeros(1, DIM), requires_grad=False)
    model.log_scale = nn.Parameter(torch.zeros(1), requires_grad=False)
    return old


def build_model_for_run(lora_r: int | None, dev: str) -> tuple[nn.Module, dict]:
    model = copy.deepcopy(base_model())
    removed = strip_legacy_head(model)
    for p in model.parameters():
        p.requires_grad = False
    if lora_r:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=int(lora_r), lora_alpha=CFG["lora_alpha"],
                         lora_dropout=CFG["lora_dropout"], bias="none",
                         target_modules=list(CFG["lora_targets"]))
        model = get_peft_model(model, cfg)
        for n, p in model.named_parameters():
            p.requires_grad = bool("lora" in n)
    model.to(dev)
    return model, {"legacy_head_removed": removed, "exp001c_ckpt": str(CKPT_EXP001C)}


def audit_frozen(model: nn.Module, lora_r: int | None) -> dict:
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    wrong = [n for n, p in model.named_parameters() if p.requires_grad and "lora" not in n]
    n_lora = int(sum(p.numel() for n, p in model.named_parameters()
                     if p.requires_grad and "lora" in n))
    expected = 0 if not lora_r else int(lora_r) * (768 + 2304) + int(lora_r) * (768 + 768)
    shapes = {}
    for n, p in model.named_parameters():
        if "lora" in n:
            tag = ("qkv" if "qkv" in n else "proj") + "/" + ("A" if "lora_A" in n else "B")
            shapes[tag] = list(p.shape)
    for must in ("patch_embed", "blocks.0.", "blocks.10.", "norm.weight", "norm.bias"):
        assert any(must in n for n in frozen), f"冻结集缺少 {must}"
    assert not wrong, f"出现可训练的非 LoRA 参数：{wrong[:5]}"
    assert n_lora == expected, f"LoRA 参数量 {n_lora} != 期望 {expected}"
    if lora_r:
        assert shapes.get("qkv/A") == [int(lora_r), 768] and shapes.get("qkv/B") == [2304, int(lora_r)]
        assert shapes.get("proj/A") == [int(lora_r), 768] and shapes.get("proj/B") == [768, int(lora_r)]
    return {"n_lora_params": n_lora, "expected_lora_params": expected,
            "n_frozen_tensors": len(frozen), "lora_shapes": shapes}


class Heads(nn.Module):
    def __init__(self, n_cls: int = N_CLS, use_metric: bool = True) -> None:
        super().__init__()
        self.cls = nn.Linear(DIM, n_cls)
        self.metric = nn.Linear(DIM, METRIC_DIM) if use_metric else None

    def forward(self, f: torch.Tensor):
        lg = self.cls(f)
        return lg, (None if self.metric is None else F.normalize(self.metric(f), dim=-1))


def patch_mean(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    o = model(x, return_patches=True)
    return o["patches"].mean(1)


# --------------------------------------------------------------------------- #
# 损失与诊断
# --------------------------------------------------------------------------- #
def l_cc(z: torch.Tensor, y: torch.Tensor, s: torch.Tensor, g: torch.Tensor, tau: float = TAU):
    z = z.float()
    n = z.shape[0]
    sim = z @ z.t() / tau
    same_y = y[:, None] == y[None, :]
    same_s = s[:, None] == s[None, :]
    same_g = g[:, None] == g[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = same_y & (~same_s) & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    valid = pos | neg
    n_pos = pos.sum(1)
    has_pos = n_pos > 0
    diag = {"valid_anchor_ratio": float(has_pos.float().mean()),
            "mean_pos_per_anchor": float(n_pos[has_pos].float().mean()) if bool(has_pos.any()) else 0.0,
            "n_pos_pairs": int(pos.sum()), "n_neg_pairs": int(neg.sum()),
            "no_pos_batch": float(0.0 if bool(has_pos.any()) else 1.0)}
    if not bool(has_pos.any()):
        return z.sum() * 0.0, diag
    logp = F.log_softmax(sim.masked_fill(~valid, -1e4), dim=-1)
    per = (logp * pos).sum(1) / n_pos.clamp_min(1)
    return -per[has_pos].mean(), diag


def grad_sq(params) -> float:
    return sum(float(p.grad.detach().float().pow(2).sum()) for p in params if p.grad is not None)


# --------------------------------------------------------------------------- #
# 采样器
# --------------------------------------------------------------------------- #
class SourceClassSampler:
    def __init__(self, train_pos: np.ndarray, qy: np.ndarray, qsrc: np.ndarray, seed: int,
                 bs: int = CFG["batch_size"], n_cls: int = CFG["n_cls_per_batch"],
                 per_src: int = CFG["per_src_per_class"]) -> None:
        self.bs, self.n_cls, self.per_src = bs, n_cls, per_src
        self.n_batch = max(1, int(math.ceil(len(train_pos) / bs)))
        by_cls: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i in train_pos:
            by_cls[int(qy[i])][str(qsrc[i])].append(int(i))
        self.pool = {c: dict(d) for c, d in by_cls.items()}
        self.multi = [c for c, d in self.pool.items() if len(d) >= 2]
        assert len(self.multi) >= n_cls, f"跨来源类不足：{len(self.multi)}"
        self.rng = np.random.default_rng(seed)

    def epoch(self) -> list[list[int]]:
        batches = []
        for _ in range(self.n_batch):
            batch: list[int] = []
            for c in self.rng.choice(self.multi, size=self.n_cls, replace=False):
                srcs = list(self.pool[int(c)].keys())
                take = self.rng.choice(len(srcs), size=min(2, len(srcs)), replace=False)
                per = max(1, self.per_src * 2 // max(len(take), 1))
                for si in take:
                    cand = self.pool[int(c)][srcs[int(si)]]
                    batch.extend(int(v) for v in self.rng.choice(cand, size=per,
                                                                 replace=len(cand) < per))
            self.rng.shuffle(batch)
            batches.append(batch)
        return batches


# --------------------------------------------------------------------------- #
# 统一评测
# --------------------------------------------------------------------------- #
def confusion(pred: np.ndarray, true: np.ndarray, labels: np.ndarray) -> np.ndarray:
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    pi = np.array([idx.get(int(p), -1) for p in pred])
    yi = np.array([idx.get(int(t), -1) for t in true])
    ok = (pi >= 0) & (yi >= 0)
    cm = np.zeros((len(labels), len(labels)), np.int64)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    return cm


def f1_parts(cm: np.ndarray):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0), den, cm.sum(1).astype(float)


def metrics_block(pred: np.ndarray, true: np.ndarray, labels: np.ndarray, buckets: dict,
                  subset: list[int] | None = None, per_source: np.ndarray | None = None) -> dict:
    assert set(np.unique(pred).tolist()) <= set(labels.tolist()), "预测含非真实类别 ID"
    cm = confusion(pred, true, labels)
    f1, den, sup = f1_parts(cm)
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    v = den > 0
    out = {"n": int(len(true)),
           "top1": round(float((pred == true).mean()), 6),
           "macro_f1": round(float(f1[v].mean()), 6),
           "weighted_f1": round(float((f1 * sup).sum() / max(sup.sum(), 1)), 6),
           "n_classes_evaluated": int(v.sum())}

    def bucket(ids_all: list[int]) -> dict:
        ids = [idx[c] for c in ids_all if c in idx]
        m = np.zeros(len(labels), bool)
        m[ids] = True
        vv = m & v
        hit = sum(cm[i, i] for i in ids if sup[i] > 0)
        n_s = sum(sup[i] for i in ids)
        return {"n_samples": int(n_s), "n_classes": int(vv.sum()),
                "top1": round(float(hit / max(n_s, 1)), 6),
                "mean_f1": round(float(f1[vv].mean()) if vv.any() else 0.0, 6)}

    for name in ("head", "medium", "tail"):
        out[name] = bucket(buckets[name])
    out["tail_f1"] = out["tail"]["mean_f1"]
    if subset is not None:
        ids = [idx[c] for c in subset if c in idx]
        m = np.zeros(len(labels), bool)
        m[ids] = True
        vv = m & v
        sm = np.isin(true, np.asarray(subset, dtype=np.int64))
        out["macro_f1_subset"] = round(float(f1[vv].mean()) if vv.any() else 0.0, 6)
        out["n_classes_subset"] = int(vv.sum())
        out["top1_subset"] = round(float((pred[sm] == true[sm]).mean()) if sm.any() else 0.0, 6)
    if per_source is not None:
        out["per_source"] = {}
        for s in SOURCES:
            m = per_source == s
            if not m.any():          # 该折不含此来源时不写 NaN，直接省键
                continue
            out["per_source"][s] = {"n": int(m.sum()),
                                    "top1": round(float((pred[m] == true[m]).mean()), 6)}
    return out


def pos_to_index(class_ids, labels: np.ndarray) -> list[int]:
    idx = {int(c): i for i, c in enumerate(labels.tolist())}
    return [idx[int(c)] for c in class_ids if int(c) in idx]


class U8Dataset(Dataset):
    def __init__(self, arr_path: Path, positions: np.ndarray) -> None:
        self.arr_path = arr_path
        self.pos = np.asarray(positions, dtype=np.int64)
        self.arr = None

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, i: int):
        if self.arr is None:
            self.arr = np.load(self.arr_path, mmap_mode="r")
        j = int(self.pos[i])
        return j, torch.from_numpy(np.array(self.arr[j], dtype=np.uint8, copy=True))


@torch.no_grad()
def predict(model: nn.Module, heads: Heads, positions: np.ndarray, labels: np.ndarray,
            dev: str, mask_classes: list[int] | None = None, bs: int = 128,
            want_feat: bool = False):
    model.eval()
    heads.eval()
    dl = DataLoader(U8Dataset(IMG_CACHE, positions), batch_size=bs, shuffle=False,
                    num_workers=4, pin_memory=True)
    keep = None
    if mask_classes is not None:
        keep = torch.zeros(N_CLS, dtype=torch.bool, device=dev)
        keep[torch.as_tensor(pos_to_index(mask_classes, labels), device=dev)] = True
    lg_all, ft_all = [], []
    for _, u8 in dl:
        x = to_input(u8, dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            f = patch_mean(model, x)
        logits = heads.cls(f.float())
        if keep is not None:
            logits = logits.masked_fill(~keep, float("-inf"))
        lg_all.append(logits.float().cpu())
        if want_feat:
            ft_all.append(f.float().cpu().numpy())
    logits = torch.cat(lg_all)
    pos = logits.argmax(1).numpy()
    assert pos.min() >= 0 and pos.max() < N_CLS
    pred = labels[pos]                     # ★ 位置索引 -> 真实类别 ID
    assert set(np.unique(pred).tolist()) <= set(labels.tolist())
    return pred, (np.concatenate(ft_all) if want_feat else None)


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def train_run(sd: dict, buckets: dict, *, arm: str, lora_r: int | None, lam_cc: float,
              train_pos: np.ndarray, epochs: int, seed: int, dev: str = "cuda:0",
              val_pos: np.ndarray | None = None, val_subset: list[int] | None = None,
              mask_classes: list[int] | None = None, diag_every: int = 10,
              verbose: bool = True, need_state: bool = True) -> dict:
    """单次训练。

    * `val_pos` 为 None 时 **完全不做验证**（外层训练必须这样，杜绝窥探），
      训练完直接取最后一个 epoch 的权重。
    * `val_pos` 非 None 时为内层（或冒烟）：逐轮记录曲线，按 `val_subset` 的 Macro-F1 选最佳轮。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    labels, qy, qsrc, qgrp = sd["labels"], sd["qy"], sd["qsrc"], sd["qgrp"]
    src_idx = {s: i for i, s in enumerate(SOURCES)}

    model, meta = build_model_for_run(lora_r, dev)
    frozen_audit = audit_frozen(model, lora_r)
    # 两个头**恒挂载**（118 类分类头 90,742 + 度量头 98,432），保证各臂架构完全一致；
    # λ_cc=0 时度量头不参与任何 loss，故冻结它（不产生无用梯度/无用权重衰减）。
    heads = Heads(use_metric=True).to(dev)
    for p in heads.parameters():
        p.requires_grad = True
    if lam_cc <= 0:
        for p in heads.metric.parameters():
            p.requires_grad = False
    head_audit = {"cls_params": int(sum(p.numel() for p in heads.cls.parameters())),
                  "metric_params": int(sum(p.numel() for p in heads.metric.parameters())),
                  "metric_trainable": bool(lam_cc > 0)}

    lora_params = [p for p in model.parameters() if p.requires_grad]
    groups = []
    if lora_params:
        groups.append({"params": lora_params, "lr": CFG["lr_lora"]})
    groups.append({"params": [p for p in heads.parameters() if p.requires_grad],
                   "lr": CFG["lr_head"]})
    sampler = SourceClassSampler(train_pos, qy, qsrc, seed=seed)
    n_steps = sampler.n_batch * epochs
    opt = torch.optim.AdamW(groups, lr=CFG["lr_head"], weight_decay=CFG["weight_decay"])
    warm = max(1, int(round(CFG["warmup_ratio"] * n_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n_steps - warm))))
    gen = torch.Generator(device=dev).manual_seed(seed)
    arr = np.load(IMG_CACHE, mmap_mode="r")

    curve, best, patience_hit = [], {"score": -1.0, "epoch": 0, "state": None}, 0
    diag = defaultdict(list)
    for ep in range(1, epochs + 1):
        model.train()
        heads.train()
        t0 = time.perf_counter()
        sums = defaultdict(float)
        nb = 0
        for bi, batch in enumerate(sampler.epoch()):
            pos = np.asarray(batch, dtype=np.int64)
            u8 = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in pos]))
            x = augment(to_input(u8, dev), gen)
            yi = torch.as_tensor(pos_to_index([int(qy[p]) for p in pos], labels), device=dev)
            s = torch.as_tensor([src_idx[str(qsrc[p])] for p in pos], device=dev)
            g = torch.as_tensor([group_code(str(qgrp[p])) for p in pos], device=dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = patch_mean(model, x)
            lg, z = heads(f.float())
            l_cls = F.cross_entropy(lg, yi)
            if lam_cc > 0:
                l_cc_v, d = l_cc(z, yi, s, g)
            else:
                l_cc_v, d = torch.zeros((), device=dev), {"valid_anchor_ratio": 0.0,
                                                          "mean_pos_per_anchor": 0.0,
                                                          "n_pos_pairs": 0.0, "n_neg_pairs": 0.0,
                                                          "no_pos_batch": 1.0}
            loss = l_cls + lam_cc * l_cc_v
            opt.zero_grad(set_to_none=True)
            if lam_cc > 0 and diag_every > 0 and bi % diag_every == 0:
                allp = lora_params + list(heads.parameters())
                l_cls.backward(retain_graph=True)
                g_cls = math.sqrt(grad_sq(allp))
                opt.zero_grad(set_to_none=True)
                (lam_cc * l_cc_v).backward(retain_graph=True)
                g_cc = math.sqrt(grad_sq(allp))
                opt.zero_grad(set_to_none=True)
                diag["grad_norm_ratio_cc_over_cls"].append(g_cc / max(g_cls, 1e-12))
                loss.backward()
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad] +
                                           list(heads.parameters()), CFG["grad_clip"])
            opt.step()
            sched.step()
            sums["loss"] += float(loss.detach())
            sums["l_cls"] += float(l_cls.detach())
            sums["l_cc"] += float(l_cc_v.detach())
            for k, v in d.items():
                diag[k].append(float(v))
            nb += 1

        rec = {"epoch": ep, "loss": round(sums["loss"] / max(nb, 1), 6),
               "l_cls": round(sums["l_cls"] / max(nb, 1), 6),
               "l_cc": round(sums["l_cc"] / max(nb, 1), 6),
               "sec": round(time.perf_counter() - t0, 1)}
        if val_pos is not None:
            pred, _ = predict(model, heads, val_pos, labels, dev, mask_classes=mask_classes)
            mb = metrics_block(pred, sd["qy"][val_pos], labels, buckets, subset=val_subset,
                               per_source=sd["qsrc"][val_pos])
            rec.update({"inner_top1_full": mb["top1"], "inner_macro_f1_full": mb["macro_f1"],
                        "inner_C_eval_macro_f1": mb.get("macro_f1_subset"),
                        "inner_C_eval_top1": mb.get("top1_subset"),
                        "per_source_top1": {s: v["top1"] for s, v in mb["per_source"].items()}})
            score = float(mb.get("macro_f1_subset") if val_subset is not None else mb["macro_f1"])
            if score > best["score"] + CFG["min_delta"]:
                best = {"score": score, "epoch": ep, "state": snapshot(model, heads, lora_r)}
                patience_hit = 0
            else:
                patience_hit += 1
        curve.append(rec)
        if verbose:
            extra = "" if val_pos is None else (f" top1={rec['inner_top1_full']:.4f} "
                                                f"macro={rec['inner_macro_f1_full']:.4f} "
                                                f"Ceval={rec['inner_C_eval_macro_f1']}")
            log(f"    [{arm} r={lora_r} lam={lam_cc} s={seed}] ep{ep}/{epochs} "
                f"loss={rec['loss']:.4f} lcc={rec['l_cc']:.4f}{extra} ({rec['sec']}s)")
        if val_pos is not None and CFG["patience"] and patience_hit >= CFG["patience"]:
            if verbose:
                log(f"    [{arm}] 停止：连续 {CFG['patience']} 轮无提升（停止轮数由内层决定）")
            break

    grad_audit = verify_grad_freeze(model, lora_r)
    if val_pos is None:
        best = {"score": -1.0, "epoch": len(curve), "state": snapshot(model, heads, lora_r)}
    out = {"arm": arm, "lora_r": lora_r, "lam_cc": lam_cc, "seed": seed,
           "n_train": int(len(train_pos)), "n_val": int(0 if val_pos is None else len(val_pos)),
           "epochs_budget": epochs, "epochs_run": len(curve), "curve": curve,
           "best_epoch": best["epoch"], "best_score": round(float(best["score"]), 6),
           "diag": {k: (round(float(np.mean(v)), 6) if v else None) for k, v in diag.items()},
           "frozen_audit": frozen_audit, "grad_audit": grad_audit, "head_audit": head_audit,
           "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)
                              + sum(p.numel() for p in heads.parameters() if p.requires_grad)),
           "meta": meta}
    if need_state:
        out["state"] = best["state"]
    del model, heads
    torch.cuda.empty_cache()
    return out


def snapshot(model: nn.Module, heads: Heads, lora_r: int | None) -> dict:
    return {"heads": {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()},
            "lora": {} if not lora_r else {k: v.detach().cpu().clone()
                                           for k, v in model.state_dict().items() if "lora" in k}}


_GCODE: dict[str, int] = {}


def group_code(g: str) -> int:
    if g not in _GCODE:
        _GCODE[g] = len(_GCODE)
    return _GCODE[g]


def verify_grad_freeze(model: nn.Module, lora_r: int | None) -> dict:
    frozen_grad, bad = 0, []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            frozen_grad += 0 if p.grad is None else 1
        else:
            if p.grad is None:
                bad.append(n)
            elif not bool(torch.isfinite(p.grad).all()):
                bad.append(f"{n}(non-finite)")
    return {"frozen_with_grad": frozen_grad, "trainable_missing_grad": bad[:5],
            "n_trainable_missing_grad": len(bad),
            "pass": frozen_grad == 0 and not bad}


def rebuild_model(state: dict, lora_r: int | None, use_metric: bool = True,
                  dev: str = "cuda:0"):
    """重建模型：两个头**恒挂载**（use_metric 仅为兼容旧调用点，架构恒定）。"""
    model, _ = build_model_for_run(lora_r, dev)
    if lora_r and state["lora"]:
        model.load_state_dict({k: v.to(dev) for k, v in state["lora"].items()}, strict=False)
    heads = Heads(use_metric=True).to(dev)
    heads.load_state_dict({k: v.to(dev) for k, v in state["heads"].items()})
    return model, heads


# --------------------------------------------------------------------------- #
# prep
# --------------------------------------------------------------------------- #
def jsonable(o):
    """递归把 numpy 标量/数组转成原生 Python 类型，避免 json.dumps 踩到 numpy 类型。"""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.generic):
        return o.item()
    return o


def find_odd_type(o, path="root"):
    """定位第一个非原生类型（排障用）。"""
    native = (str, int, float, bool, type(None))
    if isinstance(o, dict):
        for k, v in o.items():
            r = find_odd_type(v, f"{path}.{k}")
            if r:
                return r
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            r = find_odd_type(v, f"{path}[{i}]")
            if r:
                return r
    elif not isinstance(o, native):
        return f"{path}: {type(o).__name__} = {o!r}"[:200]
    return None


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stage_prep() -> int:
    for d in (CACHE, LOGS, CKPTS):
        d.mkdir(parents=True, exist_ok=True)
    sd = load_split_raw()
    split = reconstruct_splits(sd)
    buckets = frozen_buckets(sd["qy"])
    arr = build_image_cache(sd)
    payload = dict(labels=sd["labels"], qy=sd["qy"], qsrc=sd["qsrc"], qgrp=sd["qgrp"],
                   qry=sd["qry"], fo=sd["fo"], head=np.asarray(buckets["head"]),
                   medium=np.asarray(buckets["medium"]), tail=np.asarray(buckets["tail"]))
    for k in SOURCES:
        payload[f"outer_{k}_train"] = split["outer"][k]["train_ids"]
        payload[f"outer_{k}_outer"] = split["outer"][k]["outer_ids"]
    for i, r in enumerate(split["inner"]):
        payload[f"inner_{i}_train"] = r["train_ids"]
        payload[f"inner_{i}_val"] = r["val_ids"]
        payload[f"inner_{i}_C_train"] = np.asarray(r["C_train"], dtype=np.int64)
        payload[f"inner_{i}_C_eval"] = np.asarray(r["C_eval"], dtype=np.int64)
    np.savez_compressed(SPLIT_NPZ, **payload)
    info = {"n_queries": int(len(sd["qry"])), "n_classes": int(len(sd["labels"])),
            "image_cache": str(arr),
            "image_cache_shape": list(np.load(arr, mmap_mode="r").shape),
            "buckets": {"tail_freq_range": buckets["tail_freq_range"],
                        "head_min_freq": buckets["head_min_freq"],
                        "n_head": 30, "n_medium": 58, "n_tail": 30},
            "tail_ids": buckets["tail"], "head_ids": buckets["head"],
            "medium_ids": buckets["medium"],
            "outer": {k: {"n_train": int(len(v["train_ids"])), "n_outer": int(len(v["outer_ids"])),
                          "n_support": int(len(v["sup_ids"])), "dev": v["dev"],
                          "sha256": v["hash"]} for k, v in split["outer"].items()},
            "inner": [{"outer": r["outer"], "inner_val": r["inner_val"],
                       "train_sources": r["train_sources"], "n_train": int(len(r["train_ids"])),
                       "n_val": int(len(r["val_ids"])), "n_C_train": len(r["C_train"]),
                       "n_C_eval": len(r["C_eval"]),
                       "C_eval_coverage": round(len(r["C_eval"]) / N_CLS, 4),
                       "n_untrainable_but_in_val": len(r["C_untrainable_val"])}
                      for r in split["inner"]],
            "checks": "划分与 exp020_split_manifest.json 全部一致（计数/缺5shot类/泄漏断言/SHA256）"}
    (W / "stage1_v2_prep.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    for r in info["inner"]:
        log(f"  inner {r['outer']}/{r['inner_val']} train={r['n_train']} val={r['n_val']} "
            f"C_train={r['n_C_train']} C_eval={r['n_C_eval']} ({r['C_eval_coverage']}) "
            f"untrainable_in_val={r['n_untrainable_but_in_val']}")
    for k, v in info["outer"].items():
        log(f"  outer {k}: train={v['n_train']} outer={v['n_outer']} sup={v['n_support']}")
    log("[prep] 完成")
    return 0


def load_prep():
    assert SPLIT_NPZ.exists() and IMG_CACHE.exists(), "先跑 --stage prep"
    z = np.load(SPLIT_NPZ, allow_pickle=True)
    sd = dict(labels=z["labels"], qy=z["qy"], qsrc=z["qsrc"], qgrp=z["qgrp"],
              qry=z["qry"], fo=z["fo"])
    buckets = dict(head=z["head"].tolist(), medium=z["medium"].tolist(), tail=z["tail"].tolist())
    return sd, z, buckets


def inner_rounds(sd, z) -> list[dict]:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rounds = []
    for i, r in enumerate(man["inner_rounds"]):
        rounds.append(dict(index=i, outer=r["outer"], inner_val=r["inner_val"],
                           train_sources=r["inner_train_sources"],
                           train=z[f"inner_{i}_train"], val=z[f"inner_{i}_val"],
                           C_train=z[f"inner_{i}_C_train"].tolist(),
                           C_eval=z[f"inner_{i}_C_eval"].tolist()))
    return rounds


# --------------------------------------------------------------------------- #
# 冒烟门控
# --------------------------------------------------------------------------- #
def alignment_gate(dev: str = "cuda:0") -> dict:
    from PIL import Image
    sd = load_split_raw()
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(len(sd["qry"]), size=32, replace=False))
    model, _ = build_model_for_run(None, dev)
    model.eval()
    arrs = []
    for i in sel:
        with Image.open(HUST / sd["paths"][int(sd["qry"][i])]) as im:
            arrs.append(np.asarray(im.convert("L").resize((224, 224), Image.BICUBIC),
                                   dtype=np.float32) / 255.0)
    x = torch.from_numpy(np.stack(arrs)).float().unsqueeze(1).repeat(1, 3, 1, 1).to(dev)
    mean, std = _DEV_TENSORS.setdefault(dev, (torch.tensor(IMG_MEAN, device=dev).view(1, 3, 1, 1),
                                              torch.tensor(IMG_STD, device=dev).view(1, 3, 1, 1)))
    x = (x - mean) / std
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ours = patch_mean(model, x).float().cpu().numpy()
    cached = np.stack([np.asarray(patches[int(sd["qry"][i])], dtype=np.float32).mean(0) for i in sel])
    an = ours / np.maximum(np.linalg.norm(ours, axis=1, keepdims=True), 1e-12)
    bn = cached / np.maximum(np.linalg.norm(cached, axis=1, keepdims=True), 1e-12)
    cos, mad = float((an * bn).sum(1).mean()), float(np.abs(ours - cached).max())
    del model
    torch.cuda.empty_cache()
    return {"cos_mean": round(cos, 8), "max_abs_diff": round(mad, 6), "n_probe": int(len(sel)),
            "pass": bool(cos > 0.9999 and mad < 1e-3)}


def zero_init_gate(dev: str = "cuda:0") -> dict:
    sd = load_split_raw()
    arr = np.load(IMG_CACHE, mmap_mode="r")
    sel = np.sort(np.random.default_rng(1).choice(len(sd["qry"]), size=8, replace=False))
    x = to_input(torch.from_numpy(np.stack([np.asarray(arr[int(i)], dtype=np.uint8)
                                            for i in sel])), dev)
    out = {}
    for r in CFG["ranks"]:
        base, _ = build_model_for_run(None, dev)
        lora, _ = build_model_for_run(int(r), dev)
        base.eval()
        lora.eval()
        with torch.no_grad():
            p0 = patch_mean(base, x).float().clone()
            p1 = patch_mean(lora, x).float()
        d = float((p1 - p0).abs().max())
        out[f"r{r}"] = {"max_abs_diff": d, "pass": bool(d == 0.0)}
        del base, lora
        torch.cuda.empty_cache()
    return out


def stage_smoke(seed: int = 42, epochs: int | None = None) -> int:
    epochs = CFG["epochs"] if epochs is None else epochs
    res: dict = {}
    sd = load_split_raw()
    split = reconstruct_splits(sd)
    buckets = frozen_buckets(sd["qy"])
    arr = build_image_cache(sd)
    res["split"] = {"outer": {k: int(len(v["outer_ids"])) for k, v in split["outer"].items()},
                    "inner_rounds": len(split["inner"]), "manifest_all_match": True,
                    "image_cache": str(arr), "pass": True}
    res["alignment"] = alignment_gate()
    log(f"[smoke] 特征对齐 cos={res['alignment']['cos_mean']} "
        f"max|diff|={res['alignment']['max_abs_diff']} pass={res['alignment']['pass']}")
    res["zero_init"] = zero_init_gate()
    log(f"[smoke] 零初始化等变：{json.dumps(res['zero_init'])}")

    m8, meta = build_model_for_run(8, "cuda:0")
    a8 = audit_frozen(m8, 8)
    del m8
    torch.cuda.empty_cache()
    m4, _ = build_model_for_run(4, "cuda:0")
    a4 = audit_frozen(m4, 4)
    del m4
    torch.cuda.empty_cache()
    res["structure"] = {"frozen_r8": a8, "frozen_r4": a4, "legacy_head": meta["legacy_head_removed"],
                        "heads_cls_params": int(DIM * N_CLS + N_CLS),
                        "heads_metric_params": int(DIM * METRIC_DIM + METRIC_DIM),
                        "pass": a8["n_lora_params"] == 36864 and a4["n_lora_params"] == 18432}
    log(f"[smoke] 结构审计 r8={a8['n_lora_params']} r4={a4['n_lora_params']} "
        f"旧头移除={meta['legacy_head_removed']}")

    rounds = inner_rounds(sd, np.load(SPLIT_NPZ, allow_pickle=True))
    r = rounds[0]
    log(f"[smoke] 外层 {r['outer']} / 内层验证 {r['inner_val']} / train={r['train_sources']} "
        f"n_train={len(r['train'])} n_val={len(r['val'])} C_train={len(r['C_train'])} "
        f"C_eval={len(r['C_eval'])}")
    runs = {}
    for arm, lora_r, lam in (("E0", None, 0.0), ("E1-r8", 8, 0.0)):
        t0 = time.perf_counter()
        out = train_run(sd, buckets, arm=arm, lora_r=lora_r, lam_cc=lam, train_pos=r["train"],
                        epochs=epochs, seed=seed, val_pos=r["val"], val_subset=r["C_eval"],
                        mask_classes=r["C_train"])
        out["minutes"] = round((time.perf_counter() - t0) / 60, 2)
        runs[arm] = out
        log(f"[smoke] {arm}: best_ep={out['best_epoch']} Ceval={out['best_score']:.4f} "
            f"frozen_grad={out['grad_audit']['frozen_with_grad']} "
            f"missing_grad={out['grad_audit']['n_trainable_missing_grad']}")
    res["runs"] = {a: {k: runs[a][k] for k in ("best_epoch", "best_score", "curve", "diag",
                                               "grad_audit", "n_trainable", "minutes")}
                   for a in runs}
    last = {a: runs[a]["curve"][-1] for a in runs}
    checks = {
        "split_matches_manifest": res["split"]["pass"],
        "alignment_cos_gt_0.9999": res["alignment"]["pass"],
        "zero_init_exact": all(v["pass"] for v in res["zero_init"].values()),
        "structure_r8_36864": a8["n_lora_params"] == 36864,
        "structure_r4_18432": a4["n_lora_params"] == 18432,
        "grad_freeze_ok": all(runs[a]["grad_audit"]["pass"] for a in runs),
        "e0_inner_top1_in_band": 0.78 <= last["E0"]["inner_top1_full"] <= 0.90,
        "e1_inner_top1_in_band": 0.78 <= last["E1-r8"]["inner_top1_full"] <= 0.90,
        "e0_no_metric_inversion": last["E0"]["inner_macro_f1_full"] <= last["E0"]["inner_top1_full"] + 0.02,
        "e1_no_metric_inversion": last["E1-r8"]["inner_macro_f1_full"] <= last["E1-r8"]["inner_top1_full"] + 0.02,
        "e1_not_worse_than_e0_by_5pp": last["E1-r8"]["inner_top1_full"] >= last["E0"]["inner_top1_full"] - 0.05,
        "no_nan": all(np.isfinite(last[a]["loss"]) for a in last),
    }
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    res["final_metrics"] = {a: {"epoch": last[a]["epoch"],
                                "inner_top1_full": last[a]["inner_top1_full"],
                                "inner_macro_f1_full": last[a]["inner_macro_f1_full"],
                                "inner_C_eval_macro_f1": last[a]["inner_C_eval_macro_f1"],
                                "inner_C_eval_top1": last[a]["inner_C_eval_top1"],
                                "per_source_top1": last[a].get("per_source_top1")} for a in last}
    (W / "stage1_v2_smoke.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    log("\n[smoke] " + json.dumps(checks, ensure_ascii=False, indent=2))
    log(f"[smoke] 最终指标 {json.dumps(res['final_metrics'], ensure_ascii=False)}")
    log(f"[smoke] VERDICT = {res['verdict']}")
    return 0 if res["verdict"] == "PASS" else 2


# --------------------------------------------------------------------------- #
# 内层：72 runs（+ E0 轨道 12 runs）
# --------------------------------------------------------------------------- #
def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_done(seed: int, epochs: int) -> dict:
    """断点续跑：从 RUNS_JSONL 收已完成的 (tag, outer, inner_val) 内层记录。"""
    done = {}
    if not RUNS_JSONL.exists():
        return done
    for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("seed") != seed or r.get("epochs_budget") != epochs:
            continue
        if r.get("arch") != ARCH_TAG:
            continue
        tag = str(r.get("tag", ""))
        if not tag.startswith(("A-", "B-")):
            continue
        done[(tag, r.get("outer"), r.get("inner_val"))] = r
    if done:
        log(f"[resume] 复用 {len(done)} 条已完成内层记录")
    return done


def stage_inner(seed: int = 42, epochs: int | None = None) -> int:
    epochs = CFG["epochs"] if epochs is None else epochs
    sd, z, buckets = load_prep()
    rounds = inner_rounds(sd, z)
    res = {"seed": seed, "epochs_budget": epochs, "phase_A": {"E0": [], "r4": [], "r8": []},
           "phase_B": {}, "n_gpu_runs": 0, "n_skipped_resume": 0}
    done = load_done(seed, epochs)
    t_all = time.perf_counter()

    def one(arm, lora_r, lam, r, tag) -> dict:
        key = (tag, r["outer"], r["inner_val"])
        if key in done:
            res["n_skipped_resume"] += 1
            log(f"  [{tag}] outer={r['outer']} val={r['inner_val']} 已完成，跳过（resume）")
            return done[key]
        t0 = time.perf_counter()
        out = train_run(sd, buckets, arm=arm, lora_r=lora_r, lam_cc=lam, train_pos=r["train"],
                        epochs=epochs, seed=seed, val_pos=r["val"], val_subset=r["C_eval"],
                        mask_classes=r["C_train"])
        rec = {"seed": seed, "epochs_budget": epochs, "arch": ARCH_TAG, "outer": r["outer"],
               "inner_val": r["inner_val"], "train_sources": r["train_sources"], "arm": arm,
               "lora_r": lora_r, "lam_cc": lam, "best_epoch": out["best_epoch"],
               "best_score": out["best_score"], "epochs_run": out["epochs_run"],
               "diag": out["diag"], "grad_audit_pass": out["grad_audit"]["pass"],
               "head_audit": out["head_audit"], "n_trainable": out["n_trainable"],
               "curve": out["curve"], "minutes": round((time.perf_counter() - t0) / 60, 2),
               "tag": tag}
        append_jsonl(RUNS_JSONL, rec)
        res["n_gpu_runs"] += 1
        log(f"  [{tag}] outer={r['outer']} val={r['inner_val']} r={lora_r} lam={lam} "
            f"best_ep={out['best_epoch']} C_eval={out['best_score']:.4f} ({rec['minutes']}min)")
        return rec

    for r in rounds:
        res["phase_A"]["E0"].append(one("E0", None, 0.0, r, "A-E0"))
        res["phase_A"]["r4"].append(one("E1", 4, 0.0, r, "A-r4"))
        res["phase_A"]["r8"].append(one("E1", 8, 0.0, r, "A-r8"))
    score = {k: float(np.mean([x["best_score"] for x in res["phase_A"][k]]))
             for k in ("E0", "r4", "r8")}
    rank_best = 4 if score["r4"] >= score["r8"] else 8
    res["phase_A"]["mean_score"] = {k: round(v, 6) for k, v in score.items()}
    res["phase_A"]["rank_best"] = rank_best
    log(f"[inner] Phase A：{res['phase_A']['mean_score']} -> rank_best={rank_best}")

    res["phase_B"]["lam"] = {}
    for lam in CFG["lam_grid"]:
        res["phase_B"]["lam"][str(lam)] = [one("E2", rank_best, lam, r, f"B-lam{lam}")
                                           for r in rounds]
    lam_mean = {lam: float(np.mean([x["best_score"] for x in res["phase_B"]["lam"][str(lam)]]))
                for lam in CFG["lam_grid"]}
    res["phase_B"]["mean_score"] = {str(k): round(v, 6) for k, v in lam_mean.items()}
    lam_best_nonzero = max(lam_mean, key=lam_mean.get)
    lam_best_overall = max(list(lam_mean.items()) + [(0.0, score[f"r{rank_best}"])],
                           key=lambda kv: kv[1])[0]
    res["lam_best_nonzero"] = lam_best_nonzero
    res["lam_best_overall"] = lam_best_overall

    def epochs_for(arm, lam, k):
        if arm == "E0":
            recs = [x for x in res["phase_A"]["E0"] if x["outer"] == k]
        elif arm == "E1":
            recs = [x for x in res["phase_A"][f"r{rank_best}"] if x["outer"] == k]
        else:
            recs = [x for x in res["phase_B"]["lam"][str(lam)] if x["outer"] == k]
        eps = [x["best_epoch"] for x in recs]
        return int(max(1, round(float(np.mean(eps))))), eps

    sel = {"seed": seed, "epochs_budget": epochs, "rank_best": rank_best,
           "lam_best_nonzero": lam_best_nonzero, "lam_best_overall": lam_best_overall,
           "inner_mean_score_phaseA": {k: round(v, 6) for k, v in score.items()},
           "inner_mean_score_phaseB": res["phase_B"]["mean_score"], "epochs": {}}
    for k in SOURCES:
        e0, e0r = epochs_for("E0", 0.0, k)
        e1, e1r = epochs_for("E1", 0.0, k)
        e2, e2r = epochs_for("E2", lam_best_nonzero, k)
        sel["epochs"][k] = {"E0": e0, "E1": e1, "E2": e2,
                            "inner_best_epochs": {"E0": e0r, "E1": e1r, "E2": e2r}}
    res["selection"] = sel
    res["wall_minutes"] = round((time.perf_counter() - t_all) / 60, 1)
    (W / "stage1_v2_inner.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    SELECTION.write_text(json.dumps(sel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"[inner] 完成 {res['n_gpu_runs']} runs / {res['wall_minutes']} min；"
        f"epochs={json.dumps(sel['epochs'], ensure_ascii=False)}")
    return 0


# --------------------------------------------------------------------------- #
# 外层：4 折 x 3 臂（训练期零评测）
# --------------------------------------------------------------------------- #
def stage_outer(seed: int, save_ckpt: bool = False, epochs_override: int | None = None) -> int:
    sd, z, buckets = load_prep()
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    rank, lam = sel["rank_best"], sel["lam_best_nonzero"]
    labels = sd["labels"]
    arms = [("E0", None, 0.0), ("E1", rank, 0.0), ("E2", rank, lam)]
    res = {"seed": seed, "seed_role": "primary" if seed == 42 else "replicate",
           "selection": sel, "arms": {}, "per_fold": [], "ckpts": []}
    allpred = {a: np.full(len(sd["qry"]), -1, dtype=np.int64) for a, _, _ in arms}

    for arm, lora_r, lam_cc in arms:
        for k in SOURCES:
            ep = int(epochs_override or sel["epochs"][k][arm])
            tr, te = z[f"outer_{k}_train"], z[f"outer_{k}_outer"]
            t0 = time.perf_counter()
            out = train_run(sd, buckets, arm=arm, lora_r=lora_r, lam_cc=lam_cc, train_pos=tr,
                            epochs=ep, seed=seed, val_pos=None, need_state=True)
            model, heads = rebuild_model(out["state"], lora_r, use_metric=True)
            pred, _ = predict(model, heads, te, labels, "cuda:0", mask_classes=None)
            del model, heads
            torch.cuda.empty_cache()
            assert (pred >= 0).all() and (allpred[arm][te] == -1).all()
            allpred[arm][te] = pred
            mb = metrics_block(pred, sd["qy"][te], labels, buckets, per_source=sd["qsrc"][te])
            m = {"arm": arm, "seed": seed, "fold": k, "epochs": ep, "n_train": int(len(tr)),
                 "n": mb["n"], "top1": mb["top1"], "macro_f1": mb["macro_f1"],
                 "weighted_f1": mb["weighted_f1"], "tail_f1": mb["tail_f1"],
                 "head": mb["head"], "medium": mb["medium"], "tail": mb["tail"],
                 "n_classes_evaluated": mb["n_classes_evaluated"],
                 "per_source": mb["per_source"],
                 "epochs_inner_per_round": sel["epochs"][k]["inner_best_epochs"][arm],
                 "minutes": round((time.perf_counter() - t0) / 60, 2)}
            res["arms"].setdefault(arm, {})[k] = m
            res["per_fold"].append({kk: m[kk] for kk in ("arm", "seed", "fold", "epochs", "n",
                                                         "top1", "macro_f1", "weighted_f1",
                                                         "tail_f1", "minutes")})
            append_jsonl(RUNS_JSONL, {"tag": "outer", **{kk: m[kk] for kk in
                                                         ("arm", "seed", "fold", "epochs",
                                                          "top1", "macro_f1", "tail_f1")}})
            log(f"[outer s{seed}] {arm} fold={k} ep={ep} top1={mb['top1']:.4f} "
                f"macro={mb['macro_f1']:.4f} tail={mb['tail_f1']:.4f} ({m['minutes']}min)")
            if save_ckpt and seed == 42:
                p = CKPTS / f"outer_seed{seed}_fold{k}_{arm}.pt"
                torch.save({"arm": arm, "lora_r": lora_r, "lam_cc": lam_cc, "seed": seed,
                            "fold": k, "epochs": ep, "state": out["state"],
                            "n_trainable": out["n_trainable"], "selection": sel}, p)
                res["ckpts"].append(str(p))

    pooled = {}
    for a, _, _ in arms:
        p = allpred[a]
        assert (p >= 0).all(), f"{a} 预测未覆盖全 9,331"
        mb = metrics_block(p, sd["qy"], labels, buckets, per_source=sd["qsrc"])
        pooled[a] = mb
        log(f"[outer s{seed}] {a} POOLED top1={mb['top1']:.4f} macro={mb['macro_f1']:.4f} "
            f"weighted={mb['weighted_f1']:.4f} tail={mb['tail_f1']:.4f}")
    res["pooled"] = pooled
    np.savez_compressed(W / f"stage1_v2_outer_seed{seed}_preds.npz",
                        **{a: allpred[a] for a, _, _ in arms},
                        y=sd["qy"], fold=sd["fo"], qry=sd["qry"], qgrp=sd["qgrp"],
                        qsrc=sd["qsrc"], labels=labels)
    (W / f"stage1_v2_outer_seed{seed}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"[outer s{seed}] 完成")
    return 0


# --------------------------------------------------------------------------- #
# 探针 B：微调后 Patch-Mean + 内层选参 Ridge
# --------------------------------------------------------------------------- #
def ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    n, d = X.shape
    A = X.T @ X + alpha * np.eye(d, dtype=np.float64)
    return np.linalg.solve(A, X.T @ Y.astype(np.float64))


def stage_probe(seed: int = 42) -> int:
    sd, z, buckets = load_prep()
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    rank = sel["rank_best"]
    labels = sd["labels"]
    n = len(sd["qry"])
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    yi = np.array([lab2i[int(c)] for c in sd["qy"]])
    rounds = inner_rounds(sd, z)
    out = {"seed": seed, "arm": "E1-best", "lora_r": rank, "per_fold": {}, "alpha_per_fold": {}}
    allpred = np.full(n, -1, dtype=np.int64)
    for k in SOURCES:
        p = CKPTS / f"outer_seed{seed}_fold{k}_E1.pt"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model, heads = rebuild_model(ck["state"], ck["lora_r"], use_metric=True)
        _, feat = predict(model, heads, np.arange(n), labels, "cuda:0", want_feat=True)
        del model, heads
        torch.cuda.empty_cache()
        Z = feat.astype(np.float64)
        Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        rounds_k = [r for r in rounds if r["outer"] == k]
        best_a, best_s = None, -1.0
        for a in CFG["ridg_alphas"]:
            num = den = 0
            for r in rounds_k:
                trm, vam = r["train"], r["val"]
                Y = np.zeros((len(trm), N_CLS))
                Y[np.arange(len(trm)), yi[trm]] = 1.0
                Wr = ridge_fit(Z[trm], Y, a)
                pred_i = (Z[vam] @ Wr).argmax(1)
                num += int((pred_i == yi[vam]).sum())
                den += len(vam)
            acc = num / max(den, 1)
            if acc > best_s:
                best_a, best_s = a, acc
        out["alpha_per_fold"][k] = {"alpha": best_a, "inner_val_top1": round(best_s, 6)}
        trm, tem = z[f"outer_{k}_train"], z[f"outer_{k}_outer"]
        Y = np.zeros((len(trm), N_CLS))
        Y[np.arange(len(trm)), yi[trm]] = 1.0
        Wr = ridge_fit(Z[trm], Y, best_a)
        pred = labels[(Z[tem] @ Wr).argmax(1)]      # ★ 位置索引 -> 真实类别 ID
        allpred[tem] = pred
        mb = metrics_block(pred, sd["qy"][tem], labels, buckets, per_source=sd["qsrc"][tem])
        out["per_fold"][k] = mb
        log(f"[probeB s{seed}] fold={k} alpha={best_a} top1={mb['top1']:.4f} "
            f"macro={mb['macro_f1']:.4f} tail={mb['tail_f1']:.4f}")
    assert (allpred >= 0).all()
    out["pooled"] = metrics_block(allpred, sd["qy"], labels, buckets, per_source=sd["qsrc"])
    log(f"[probeB s{seed}] POOLED top1={out['pooled']['top1']:.4f} "
        f"macro={out['pooled']['macro_f1']:.4f} tail={out['pooled']['tail_f1']:.4f}")
    # 先落盘 JSON（数字优先），再存预测数组；数组显式指定 dtype，失败也不影响 JSON
    odd = find_odd_type(out)
    if odd:
        log(f"[probeB] 非原生类型：{odd}")
    dump_json(W / f"stage1_v2_probeB_seed{seed}.json", out)
    try:
        np.savez_compressed(W / f"stage1_v2_probeB_seed{seed}_preds.npz",
                            probeB=np.asarray(allpred, dtype=np.int64),
                            y=np.asarray(sd["qy"], dtype=np.int64),
                            fold=np.asarray(sd["fo"], dtype="<U1"),
                            qry=np.asarray(sd["qry"], dtype=np.int64),
                            qgrp=np.asarray(sd["qgrp"], dtype="<U16"),
                            qsrc=np.asarray(sd["qsrc"], dtype="<U1"),
                            labels=np.asarray(labels, dtype=np.int64))
    except Exception as exc:  # noqa: BLE001
        log(f"[probeB] 预测数组落盘失败（{type(exc).__name__}: {exc}），仅保留 JSON")
        np.savez_compressed(W / f"stage1_v2_probeB_seed{seed}_preds.npz",
                            probeB=np.asarray(allpred, dtype=np.int64),
                            y=np.asarray(sd["qy"], dtype=np.int64))
    return 0


# --------------------------------------------------------------------------- #
# 效率实测
# --------------------------------------------------------------------------- #
def stage_efficiency(seed: int = 42) -> int:
    from PIL import Image
    sd, z, buckets = load_prep()
    paths = load_split_raw()["paths"]          # prep 产物不含原图相对路径，这里补
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    rank, lam = sel["rank_best"], sel["lam_best_nonzero"]
    dev = "cuda:0"
    res = {"seed": seed, "rank_best": rank, "lam_best_nonzero": lam,
           "params": {"E0": int(DIM * N_CLS + N_CLS),
                      "head_cls": int(DIM * N_CLS + N_CLS),
                      "head_metric": int(DIM * METRIC_DIM + METRIC_DIM),
                      "lora": {f"r{r}": int(r * (768 + 2304) + r * (768 + 768)) for r in CFG["ranks"]},
                      "E1_best_total": int(DIM * N_CLS + N_CLS + rank * (768 + 2304) + rank * (768 + 768)),
                      "E2_best_total": int(DIM * N_CLS + N_CLS + DIM * METRIC_DIM + METRIC_DIM
                                           + rank * (768 + 2304) + rank * (768 + 768)),
                      "B0": 0, "B2_note": "Ridge 闭式解，无梯度训练参数"}}

    ck = torch.load(CKPTS / f"outer_seed{seed}_foldX_E1.pt", map_location="cpu", weights_only=False)
    model, heads = rebuild_model(ck["state"], ck["lora_r"], use_metric=False, dev=dev)
    model.eval()
    heads.eval()

    # ① 无缓存端到端单图延迟（含解码 + resize + 归一化 + 前向 + argmax）
    idxs = np.arange(len(sd["qry"]))[:40]
    for _ in range(5):
        with torch.no_grad():
            i = int(idxs[0])
            p = HUST / paths[int(sd["qry"][i])]
            with Image.open(p) as im:
                a = np.asarray(im.convert("L").resize((224, 224), Image.BICUBIC), dtype=np.uint8)
            x = to_input(torch.from_numpy(a).unsqueeze(0), dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = patch_mean(model, x)
            _ = heads.cls(f.float()).argmax(1)
    times = []
    for i in idxs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = HUST / paths[int(sd["qry"][int(i)])]
        with Image.open(p) as im:
            a = np.asarray(im.convert("L").resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        x = to_input(torch.from_numpy(a).unsqueeze(0), dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            f = patch_mean(model, x)
            _ = heads.cls(f.float()).argmax(1)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    res["latency_ms_no_cache"] = {"mean": round(float(np.mean(times)), 3),
                                  "median": round(float(np.median(times)), 3),
                                  "p90": round(float(np.percentile(times, 90)), 3), "n": len(times)}

    # ② 缓存特征延迟（仅 768->118 线性 + argmax）
    arr = np.load(IMG_CACHE, mmap_mode="r")
    xb = to_input(torch.from_numpy(np.asarray(arr[0], dtype=np.uint8)).unsqueeze(0), dev)
    with torch.no_grad():
        f_cached = patch_mean(model, xb).float()
    t1 = []
    for _ in range(200):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = heads.cls(f_cached).argmax(1)
        torch.cuda.synchronize()
        t1.append((time.perf_counter() - t0) * 1000)
    res["latency_ms_cached_feature"] = {"mean": round(float(np.mean(t1)), 3),
                                        "median": round(float(np.median(t1)), 3), "n": len(t1)}

    # ③ 峰值显存：推理 vs 训练一步（bs=32，含反向）
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        x32 = to_input(torch.from_numpy(np.stack([np.asarray(arr[i], dtype=np.uint8)
                                                  for i in range(32)])), dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            f = patch_mean(model, x32)
        _ = heads.cls(f.float())
    res["peak_vram_inference_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    del model, heads
    torch.cuda.empty_cache()

    model2, _ = build_model_for_run(rank, dev)
    heads2 = Heads(use_metric=True).to(dev)
    for p in heads2.parameters():
        p.requires_grad = True
    torch.cuda.reset_peak_memory_stats()
    x32 = to_input(torch.from_numpy(np.stack([np.asarray(arr[i], dtype=np.uint8)
                                              for i in range(32)])), dev)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        f = patch_mean(model2, x32)
    lg, zz = heads2(f.float())
    loss = F.cross_entropy(lg, torch.zeros(32, dtype=torch.long, device=dev)) + \
        0.3 * l_cc(zz, torch.zeros(32, dtype=torch.long, device=dev),
                   torch.zeros(32, dtype=torch.long, device=dev),
                   torch.arange(32, device=dev))[0]
    loss.backward()
    res["peak_vram_train_step_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    res["n_trainable_train_step_probe"] = int(
        sum(p.numel() for p in model2.parameters() if p.requires_grad)
        + sum(p.numel() for p in heads2.parameters()))     # = E2 配置（含度量头），仅用于显存实测
    res["n_trainable_E1_best"] = int(res["params"]["E1_best_total"])
    res["n_trainable_E2_best"] = int(res["params"]["E2_best_total"])
    del model2, heads2
    torch.cuda.empty_cache()
    (W / "stage1_v2_efficiency.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    log(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["prep", "smoke", "inner", "outer", "probeB", "efficiency"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--save-ckpt", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    return {"prep": lambda: stage_prep(),
            "smoke": lambda: stage_smoke(args.seed, args.epochs),
            "inner": lambda: stage_inner(args.seed, args.epochs),
            "outer": lambda: stage_outer(args.seed, args.save_ckpt, args.epochs),
            "probeB": lambda: stage_probe(args.seed),
            "efficiency": lambda: stage_efficiency(args.seed)}[args.stage]()


if __name__ == "__main__":
    raise SystemExit(main())
