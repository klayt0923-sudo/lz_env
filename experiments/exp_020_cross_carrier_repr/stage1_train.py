"""EXP020 Stage 1 训练（B 方案：1 种子 × 4 折 × 4 臂）。C+ 协议，无外部模块。

E0 冻结特征 + 线性头；E1-r4/r8 Last-Block LoRA + CE；E2 = LoRA + CE + λ·L_CC。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

R = Path("/home/lhdx/data/LZ/repo")
W = Path("/home/lhdx/r08/exp020")
SOURCES = ["X", "G", "H", "L"]
MODEL = "vit_base_patch14_reg4_dinov2.lvd142m"


def load_data():
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    paths = np.asarray([str(p) for p in D["path"]])
    y_img = D["y"].astype(np.int64)
    src = np.asarray([str(s) for s in D["source"]])
    grp = np.asarray([str(g) for g in D["group_id"]])
    labels = c3["labels"].astype(np.int64)
    qry = c3["qry_idx"].astype(np.int64)
    fo = np.asarray([str(x) for x in c3["fold"]])
    man = json.loads((W / "exp020_split_manifest.json").read_text(encoding="utf-8"))
    return paths, y_img, src, grp, labels, qry, fo, man


class ImgStore:
    def __init__(self, paths):
        from PIL import Image
        self.paths = paths
        self.cache: dict[int, np.ndarray] = {}
        self.Image = Image

    def get(self, i):
        if i not in self.cache:
            im = self.Image.open(self.paths[i]).convert("L").resize((224, 224), self.Image.BICUBIC)
            self.cache[i] = np.asarray(im, dtype=np.uint8)
        return self.cache[i]

    def batch(self, idx, torch_dev):
        a = np.stack([self.get(int(i)) for i in idx])[:, None]
        t = torch.from_numpy(a).float().div_(255.0).to(torch_dev)
        return t.repeat(1, 3, 1, 1)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """白名单增强：亮度/对比度/阈值/轻微噪声。禁翻转/旋转。"""
    b = x.shape[0]
    gain = (1 + 0.2 * (torch.rand(b, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 2)
    bias = (torch.rand(b, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 0.1
    x = (x * gain + bias).clamp(0, 1)
    if torch.rand(1, generator=gen, device=x.device).item() < 0.5:
        x = (x + 0.01 * torch.randn_like(x)).clamp(0, 1)
    return x


class Heads(nn.Module):
    def __init__(self, d=768, n=118):
        super().__init__()
        self.cls = nn.Linear(d, n)
        self.metric = nn.Linear(d, 128)

    def forward(self, f):
        return self.cls(f), F.normalize(self.metric(f), dim=-1)


def l_cc(z, y, src, grp, tau=0.07):
    """严格按规格：正样本三条件，负样本仅排同 group，分母只用 P∪N。"""
    sim = z @ z.T / tau
    n = z.shape[0]
    same_y = y[:, None] == y[None, :]
    same_s = src[:, None] == src[None, :]
    same_g = grp[:, None] == grp[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = same_y & (~same_s) & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    valid = pos | neg
    has_pos = pos.any(1)
    if not has_pos.any():
        return z.sum() * 0.0, 0.0, 0
    logp = F.log_softmax(sim.masked_fill(~valid, -1e4), dim=-1)
    per = (logp * pos).sum(1) / pos.sum(1).clamp_min(1)
    lp = -per[has_pos].mean()
    return lp, float(has_pos.float().mean()), int(has_pos.sum())


def macro_f1(pred, true, classes, allowed=None):
    idx = {int(c): i for i, c in enumerate(classes.tolist())}
    pi = np.array([idx.get(int(p), -1) for p in pred])
    yi = np.array([idx.get(int(t), -1) for t in true])
    L = len(classes)
    cm = np.zeros((L, L), np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    v = den > 0
    if allowed is not None:
        a = np.zeros(L, bool)
        for c in allowed:
            if int(c) in idx:
                a[idx[int(c)]] = True
        v &= a
    return float(np.where(v, 2 * tp / np.maximum(den, 1e-12), 0.0)[v].mean()) if v.any() else 0.0


def build_backbone(dev, lora_r=None):
    m = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=224,
                          dynamic_img_size=True).to(dev)
    for p in m.parameters():
        p.requires_grad = False
    if lora_r:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=lora_r, lora_alpha=16, lora_dropout=0.05, bias="none",
                         target_modules=["blocks.11.attn.qkv", "blocks.11.attn.proj"])
        m = get_peft_model(m, cfg)
        for n, p in m.named_parameters():
            if n.endswith("norm.weight") or n.endswith("norm.bias"):
                p.requires_grad = False
    return m


def run_arm(arm, tr_idx, va_idx, store, y_img, src_img, grp_img, qy, qsrc, qgrp,
            labels, dev, epochs, lam_cc=0.0, lora_r=None, seed=42, mask_classes=None, log=print,
            qry_arr=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nc = len(labels)
    lab2i = {int(c): i for i, c in enumerate(labels.tolist())}
    tr_y = np.array([lab2i[int(qy[i])] for i in tr_idx])
    va_y = np.array([lab2i[int(qy[i])] for i in va_idx])

    if arm == "E0":
        m = None
        head = Heads(768, nc).to(dev)
        with torch.no_grad():
            feats = []
            for s in range(0, len(tr_idx), 64):
                xb = store.batch([qry_img(i) for i in tr_idx[s:s + 64]], dev)
                feats.append(m.forward_head(m.forward_features(xb), pre_logits=True) if False else None)
        return None  # E0 由外部特征路径处理

    m = build_backbone(dev, lora_r)
    head = Heads(768, nc).to(dev)
    params = [p for p in m.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=5e-4 if lora_r else 1e-3, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bs = 16
    best = {"f1": -1, "state": None}
    for ep in range(epochs):
        m.train(); head.train()
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(order), bs):
            sel = order[s:s + bs]
            if len(sel) < 4:
                continue
            gidx = tr_idx[sel]
            xb = augment(store.batch([int(qry_arr[i]) for i in gidx], dev), gen)
            with torch.cuda.amp.autocast():
                f = m.forward_head(m.forward_features(xb), pre_logits=True)
                lg, z = head(f)
                loss = F.cross_entropy(lg, torch.as_tensor(tr_y[sel], device=dev))
                if lam_cc > 0:
                    yy = torch.as_tensor([lab2i[int(qy[i])] for i in gidx], device=dev)
                    ss = torch.as_tensor([SOURCES.index(qsrc[i]) for i in gidx], device=dev)
                    gg = torch.as_tensor([hash(qgrp[i]) % 100000 for i in gidx], device=dev)
                    lcc, _, _ = l_cc(z.float(), yy, ss, gg)
                    loss = loss + lam_cc * lcc
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        # 内层验证
        m.eval(); head.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(va_idx), 64):
                gidx = va_idx[s:s + 64]
                xb = store.batch([int(qry_arr[i]) for i in gidx], dev)
                with torch.cuda.amp.autocast():
                    f = m.forward_head(m.forward_features(xb), pre_logits=True)
                    lg, _ = head(f)
                preds.append(lg.float().argmax(1).cpu().numpy())
        pr = np.concatenate(preds)
        f1 = macro_f1(pr, va_y, labels, allowed=mask_classes)
        if f1 > best["f1"]:
            best = {"f1": f1, "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
        log(f"    ep{ep+1}/{epochs} val_F1={f1:.4f} best={best['f1']:.4f}")
    return {"best_f1": best["f1"], "model": m, "head_state": best["state"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_folds", type=int, default=4)
    args = ap.parse_args()
    dev = "cuda:0"
    paths, y_img, src, grp, labels, qry, fo, man = load_data()
    store = ImgStore(paths)
    W.mkdir(parents=True, exist_ok=True)

    def qry_img(i):
        return int(qry[i])

    results = []
    for k in SOURCES[: args.max_folds]:
        dev_src = [s for s in SOURCES if s != k]
        rounds = [r for r in man["inner_rounds"] if r["outer"] == k]
        for r in rounds:
            if args.smoke and r is not rounds[0]:
                continue
            tr_src = r["inner_train_sources"]
            tr_idx = np.flatnonzero(np.isin(fo, tr_src))
            if args.smoke:
                tr_idx = tr_idx[:200]
            va_idx = np.flatnonzero(fo == r["inner_val"])
            if args.smoke:
                va_idx = va_idx[:100]
            print(f"[outer {k}] inner val={r['inner_val']} train={tr_src} "
                  f"n_tr={len(tr_idx)} n_va={len(va_idx)}", flush=True)
            for arm, lora_r, lam in (("E1-r4", 4, 0.0), ("E1-r8", 8, 0.0), ("E2", 4, 0.3)):
                t0 = time.perf_counter()
                out = run_arm(arm, tr_idx, va_idx, store, y_img, src, grp, y_img[qry], src[qry],
                              grp[qry], labels, dev, epochs=args.epochs, lam_cc=lam,
                              lora_r=lora_r, seed=args.seed, log=print, qry_arr=qry)
                results.append({"outer": k, "inner_val": r["inner_val"], "arm": arm,
                                "inner_f1": round(out["best_f1"], 5),
                                "minutes": round((time.perf_counter() - t0) / 60, 2)})
                (W / "stage1_runs.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
                del out
                torch.cuda.empty_cache()
    print(json.dumps(results[-4:], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
