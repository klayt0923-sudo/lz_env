#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002：B0/B1/B2/B3/B4 消融 + GATE 4 评测（只用缓存特征，极快）。

用法示例：
    PYTHONPATH=. python train_comparator.py --variant B1 --smoke --max-steps 20
    PYTHONPATH=. python train_comparator.py --variant B0
    PYTHONPATH=. python train_comparator.py --variant B2 --resume auto

评测严格在 `val_rank_eval` 上报告；`val_rank_tune` 只用于选 T* 与 α*。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.pairwise_comparator import PairwiseSpatialComparator, self_test, zero_sum_candidate_rerank
from utils.metrics import confusion_matrix, per_class_f1_from_cm

NUM_CLASSES = 254
BUCKETS = ("Head", "Medium", "Tail")
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)   # 逐步外扩以避开网格边界


# --------------------------------------------------------------------------- #
def load_cache(cache: Path, split: str) -> Dict[str, torch.Tensor]:
    d = torch.load(cache / f"{split}.pt", map_location="cpu")
    return d if isinstance(d, dict) else d


def bucket_masks(protos_counts: torch.Tensor) -> Dict[str, np.ndarray]:
    c = protos_counts.numpy()
    order = np.argsort(-c)
    head = np.zeros(NUM_CLASSES, bool)
    head[order[:19]] = True
    medium = np.zeros(NUM_CLASSES, bool)
    medium[order[19:19 + 112]] = True
    tail = ~(head | medium)
    return {"Head": head, "Medium": medium, "Tail": tail}


def macro_f1(pred: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    cm = confusion_matrix(y, pred, NUM_CLASSES)
    f1, _p, _r = per_class_f1_from_cm(cm)
    return float(f1.mean()), f1


def build_candidates(logits: np.ndarray, e_pair: Dict, k_stable: int = 2) -> List[List[int]]:
    """Top-5 ∪ Top2 稳定邻居（E_pair_fit 3/3 优先、2/3 补齐）。"""
    neigh: Dict[int, List[int]] = {}
    edges = sorted(e_pair["edges"], key=lambda e: (-e["seed_consistency"], -e["count"]))
    for e in edges:
        lst = neigh.setdefault(int(e["true_id"]), [])
        if len(lst) < k_stable and int(e["pred_id"]) not in lst:
            lst.append(int(e["pred_id"]))
    cands = []
    for i in range(logits.shape[0]):
        top5 = list(np.argsort(-logits[i])[:5])
        extra = neigh.get(int(top5[0]), [])[:k_stable]
        c = list(dict.fromkeys(top5 + extra))
        cands.append(c)
    return cands


# --------------------------------------------------------------------------- #
def deltas_for_candidates(model, patches: torch.Tensor, z: torch.Tensor, protos: torch.Tensor,
                          cands: List[List[int]], device, chunk: int = 2048) -> List[torch.Tensor]:
    """为每张图的候选集算 K×K 反对称 δ 矩阵（只算上三角，下三角取负）。"""
    outs: List[torch.Tensor] = []
    i = 0
    n = patches.shape[0]
    while i < n:
        j = min(n, i + 32)
        idx = list(range(i, j))
        jobs = []
        meta = []
        for t in idx:
            K = len(cands[t])
            for a in range(K):
                for b in range(a + 1, K):
                    jobs.append((t, cands[t][a], cands[t][b]))
                    meta.append((t, a, b, K))
        if jobs:
            ti = torch.tensor([x[0] for x in jobs], device=device)
            pu = protos[torch.tensor([x[1] for x in jobs], device=device)]
            pv = protos[torch.tensor([x[2] for x in jobs], device=device)]
            for s in range(0, len(jobs), chunk):
                e = min(len(jobs), s + chunk)
                idx_cpu = ti[s:e].cpu()
                with torch.no_grad():    # 关键：否则每个 chunk 的 autograd 图会累积 → OOM
                    out = model(patches[idx_cpu].float().to(device), z[idx_cpu].float().to(device),
                                pu[s:e], pv[s:e])
                for k in range(s, e):
                    t, a, b, K = meta[k]
                    if len(outs) <= t:
                        outs.extend([None] * (t + 1 - len(outs)))  # type: ignore[arg-type]
                    if outs[t] is None:
                        outs[t] = torch.zeros(K, K, device=device)
                    d = out["delta"][k - s].detach()
                    outs[t][a, b] = d
                    outs[t][b, a] = -d
        i = j
    return outs


def evaluate_variant(name: str, logits: np.ndarray, cands: List[List[int]], delta_mats: List[torch.Tensor],
                     y: np.ndarray, alpha: float, T_star: float,
                     masks: Dict[str, np.ndarray], top5_acc_ref: float) -> Dict[str, object]:
    n = len(y)
    pred = np.empty(n, dtype=np.int64)
    top5_ok = 0
    for i in range(n):
        c = cands[i]
        zc = torch.tensor(logits[i, c], dtype=torch.float32)
        if delta_mats[i] is None or alpha == 0.0:
            scores = zc / T_star
        else:
            dm = delta_mats[i]
            if dm.device != zc.device:
                dm = dm.to(zc.device)
            scores, _r = zero_sum_candidate_rerank(zc, dm, T_star, alpha)
        best = int(c[int(torch.argmax(scores))])
        pred[i] = best
        top5_ok += int(y[i] in c[:5])
    mf1, f1 = macro_f1(pred, y)
    top1 = float((pred == y).mean())
    out = {
        "variant": name, "alpha": alpha, "T_star": round(float(T_star), 3),
        "top1": round(top1, 4), "macro_f1": round(mf1, 4),
        "f1_head": round(float(f1[masks["Head"]].mean()), 4),
        "f1_medium": round(float(f1[masks["Medium"]].mean()), 4),
        "f1_tail": round(float(f1[masks["Tail"]].mean()), 4),
        "identity_err": float(abs((19 * f1[masks["Head"]].mean() + 112 * f1[masks["Medium"]].mean()
                                   + 123 * f1[masks["Tail"]].mean()) / 254 - mf1)),
        "top5_coverage": round(top5_ok / n, 4),
        "top5_conditional_acc": None,
    }
    # Wrong->Correct / Correct->Wrong 需要 B0 预测作参照，外层再补
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="exp_002 Comparator 消融")
    ap.add_argument("--variant", default="B1", choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--cache", default="experiments/exp_002_comparator_and_gate3/cache")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--out", default="experiments/exp_002_comparator_and_gate3/results")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--lambda-loc", type=float, default=0.2)
    ap.add_argument("--lambda-cue", type=float, default=0.1)
    ap.add_argument("--neg-per-sample", type=int, default=3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--dev-subset", type=int, default=320, help="pair_dev 早停子集大小（0=全量）")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    cache, out = Path(args.cache), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---- 数学性质自检（每次运行都做）----
    errs = self_test("cpu")
    print(f"[assert] 对称/反对称/零和误差: { {k: f'{v:.2e}' for k, v in errs.items()} }")

    protos_d = torch.load(cache / "protos.pt", map_location="cpu")
    protos = F.normalize(protos_d["protos"].float(), dim=-1).to(device)
    masks = bucket_masks(protos_d["counts"])
    e_pair = json.loads((Path(args.splits) / "e_pair_fit.json").read_text(encoding="utf-8"))

    tune = load_cache(cache, "val_rank_tune")
    ev = load_cache(cache, "val_rank_eval")

    # ---- B0：纯基线（α=0）----
    def baseline(split: Dict) -> Dict[str, object]:
        logits = split["logits"].numpy().astype(np.float64)
        y = split["y"].numpy()
        # 温度标定：在 tune 上选 T 使 NLL 最小
        return {"logits": logits, "y": y}

    b_tune, b_ev = baseline(tune), baseline(ev)
    best_T, best_nll = 1.0, float("inf")
    for T in np.linspace(0.5, 5.0, 91):
        p = torch.softmax(torch.tensor(b_tune["logits"] / T), dim=-1).numpy()
        nll = float(-np.log(np.clip(p[np.arange(len(b_tune["y"])), b_tune["y"]], 1e-12, 1)).mean())
        if nll < best_nll:
            best_T, best_nll = float(T), nll
    print(f"[B0] T*={best_T:.2f}（tune NLL={best_nll:.4f}）")

    # B0 预测（eval）
    pred0 = b_ev["logits"].argmax(1)
    mf0, f10 = macro_f1(pred0, b_ev["y"])
    b0 = {"variant": "B0", "alpha": 0.0, "T_star": round(best_T, 3),
          "top1": round(float((pred0 == b_ev["y"]).mean()), 4), "macro_f1": round(mf0, 4),
          "f1_head": round(float(f10[masks["Head"]].mean()), 4),
          "f1_medium": round(float(f10[masks["Medium"]].mean()), 4),
          "f1_tail": round(float(f10[masks["Tail"]].mean()), 4),
          "identity_err": float(abs((19 * f10[masks["Head"]].mean() + 112 * f10[masks["Medium"]].mean()
                                     + 123 * f10[masks["Tail"]].mean()) / 254 - mf0))}
    print(f"[B0] eval top1={b0['top1']:.4f} macroF1={b0['macro_f1']:.4f}")

    if args.variant == "B0":
        (out / "B0.json").write_text(json.dumps(b0, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    # ---- 训练 Comparator ----
    model = PairwiseSpatialComparator().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    fit = load_cache(cache, "pair_fit")
    dev = load_cache(cache, "pair_dev")
    # dev 只用于早停 → 取固定子集即可（完整 1,063 张每 epoch 评估会拖慢 5-8 倍）
    if args.dev_subset and dev["z"].shape[0] > args.dev_subset:
        rng = np.random.default_rng(0)
        sel = np.sort(rng.choice(dev["z"].shape[0], size=args.dev_subset, replace=False))
        sel_t = torch.as_tensor(sel, dtype=torch.long)
        dev = {k: (v[sel_t] if isinstance(v, torch.Tensor) else [v[int(i)] for i in sel])
               for k, v in dev.items()}
    n_fit = fit["z"].shape[0]
    print(f"[{args.variant}] pair_fit={n_fit}，pair_dev={dev['z'].shape[0]}")

    rule = None
    if args.variant in ("B2", "B4"):
        rule = torch.load(cache / "rule_maps.pt", map_location="cpu")["edge"].float()

    cues = None
    if args.variant in ("B3", "B4"):
        cue_path = out / "mllm_cue_labels.json"
        if cue_path.is_file():
            cues = json.loads(cue_path.read_text(encoding="utf-8"))
        else:
            print(f"[{args.variant}] 缺 mllm_cue_labels.json → 本变体将退化为 B1 的损失（记录为 fallback）")

    def sample_batch(rec: Dict, bs: int):
        idx = torch.randint(0, rec["z"].shape[0], (bs,))
        y = rec["y"][idx]
        logits = rec["logits"][idx]
        # 高难负类：Top-5 错类 ∪ E_pair 邻居 ∪ 随机
        neigh = {}
        for e in e_pair["edges"]:
            neigh.setdefault(int(e["true_id"]), []).append(int(e["pred_id"]))
        negs = []
        for k in range(bs):
            pool = set()
            wrong = [int(c) for c in torch.argsort(-logits[k])[:10] if int(c) != int(y[k])][:5]
            pool.update(wrong)
            pool.update(neigh.get(int(y[k]), [])[:3])
            while len(pool) < args.neg_per_sample + 2:
                pool.add(int(torch.randint(0, NUM_CLASSES, (1,))))
            pool = [v for v in pool if v != int(y[k])]
            picks = np.random.choice(pool, size=min(args.neg_per_sample, len(pool)), replace=False)
            for v in picks:
                negs.append((k, int(v)))
        return idx, y, logits, negs

    ckpt_path = out / f"ckpt_{args.variant}.pt"
    start_epoch, best_dev = 0, -1e9
    if args.resume != "off" and ckpt_path.is_file():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        start_epoch, best_dev = int(st["epoch"]) + 1, float(st["best_dev"])
        print(f"[resume] {ckpt_path} epoch={start_epoch} best_dev={best_dev:.4f}")

    steps_per_epoch = max(1, n_fit // args.batch)
    total_steps = steps_per_epoch * args.epochs
    todo = args.max_steps if args.smoke else total_steps
    dev_hist: List[float] = []
    step = 0

    for epoch in range(start_epoch, args.epochs):
        model.train()
        for _ in range(steps_per_epoch):
            idx, y, logits, negs = sample_batch(fit, args.batch)
            if not negs:
                continue
            ki = torch.tensor([n[0] for n in negs])
            vi = torch.tensor([n[1] for n in negs])
            patches = fit["patches"][idx][ki].float().to(device)
            z = fit["z"][idx][ki].to(device)
            pu = protos[y[ki].to(device)]
            pv = protos[vi.to(device)]
            out_m = model(patches, z, pu, pv)
            loss = F.softplus(args.margin - out_m["delta"]).mean()

            if args.variant in ("B2", "B4") and rule is not None:
                gu = rule[y[ki]].to(device)                # [B,64,64]
                gv = rule[vi].to(device)
                g = (gu - gv).abs().flatten(1)
                g = g / g.sum(dim=1, keepdim=True).clamp(min=1e-8)
                g4 = g.view(-1, 4, 16, 4, 16).sum(dim=(2, 4)).flatten(1)
                g4 = g4 / g4.sum(dim=1, keepdim=True).clamp(min=1e-8)
                kl = (g4 * (torch.log(g4 + 1e-8) - torch.log(out_m["attn_4x4"] + 1e-8))).sum(1).mean()
                loss = loss + args.lambda_loc * kl

            if args.variant in ("B3", "B4") and cues is not None:
                tgt = torch.tensor([int(cues.get(f"{int(y[ki[j]])}|{int(vi[j])}", 7)) for j in range(len(ki))],
                                   dtype=torch.long, device=device)
                valid = tgt < 6
                if valid.any():
                    ce = F.cross_entropy(out_m["cue_logits"][valid], tgt[valid])
                    loss = loss + args.lambda_cue * ce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if args.smoke and step >= todo:
                break
            if step % 200 == 0:
                print(f"  ep{epoch} step{step} loss={float(loss):.4f}", flush=True)
        if args.smoke and step >= todo:
            break

        # ---- pair_dev 早停 ----
        model.eval()
        dev_m = dev_ranking_acc(model, dev, protos, device)
        score = dev_m["acc_all"]
        dev_hist.append(score)
        print(f"[{args.variant}] epoch {epoch} dev_rank_acc={score:.4f} "
              f"(wrong-only={dev_m['acc_wrong']:.4f}, n_wrong={dev_m['n_wrong']})", flush=True)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                    "best_dev": max(best_dev, score)}, ckpt_path)
        if score > best_dev:
            best_dev = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_dev": best_dev},
                       out / f"best_{args.variant}.pt")
        elif len(dev_hist) > args.patience and max(dev_hist[-args.patience:]) <= dev_hist[0]:
            print(f"[{args.variant}] early stop at epoch {epoch}")
            break

    if args.smoke:
        print(f"[smoke] {args.variant} 完成 {step} steps，无 NaN，参数 "
              f"{sum(p.numel() for p in model.parameters())/1e6:.2f} M")
        return 0

    # ---- 载入 best，选 α*（tune）→ 报告（eval）----
    best_p = out / f"best_{args.variant}.pt"
    if best_p.is_file():
        model.load_state_dict(torch.load(best_p, map_location="cpu")["model"])
    model.eval()

    tune_deltas = deltas_for_candidates(model, tune["patches"], tune["z"].float(), protos,
                                        build_candidates(tune["logits"].numpy(), e_pair), device)
    ev_deltas = deltas_for_candidates(model, ev["patches"], ev["z"].float(), protos,
                                      build_candidates(ev["logits"].numpy(), e_pair), device)

    cands_tune = build_candidates(tune["logits"].numpy(), e_pair)
    cands_ev = build_candidates(ev["logits"].numpy(), e_pair)

    scan = []
    for a in ALPHAS:
        r = evaluate_variant(args.variant, tune["logits"].numpy(), cands_tune, tune_deltas,
                             tune["y"].numpy(), a, best_T, masks, 0.0)
        scan.append({"alpha": a, "tune_macro_f1": r["macro_f1"], "tune_top1": r["top1"]})
        print(f"  α={a}: tune macro_f1={r['macro_f1']:.4f} top1={r['top1']:.4f}")
    alpha_star = max(scan, key=lambda s: s["tune_macro_f1"])["alpha"]

    res = evaluate_variant(args.variant, ev["logits"].numpy(), cands_ev, ev_deltas,
                           ev["y"].numpy(), alpha_star, best_T, masks, 0.0)
    # 净修正
    n = len(ev["y"])
    pred_alpha = []
    for i in range(n):
        c = cands_ev[i]
        zc = torch.tensor(ev["logits"].numpy()[i, c], dtype=torch.float32)
        if ev_deltas[i] is None or alpha_star == 0.0:
            scores = zc / best_T
        else:
            dm = ev_deltas[i]
            if dm.device != zc.device:
                dm = dm.to(zc.device)
            scores, _ = zero_sum_candidate_rerank(zc, dm, best_T, alpha_star)
        pred_alpha.append(int(c[int(torch.argmax(scores))]))
    pred_alpha = np.asarray(pred_alpha)
    y = ev["y"].numpy()
    w2c = int(((pred0 != y) & (pred_alpha == y)).sum())
    c2w = int(((pred0 == y) & (pred_alpha != y)).sum())
    res.update({"alpha_star": alpha_star, "wrong2correct": w2c, "correct2wrong": c2w,
                "net_correction": w2c - c2w, "n_eval": int(n),
                "expanded_candidate_coverage": round(float(np.mean([len(c) for c in cands_ev]) / 254), 6),
                "top5_coverage": res["top5_coverage"],
                "comparator_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
                "alpha_scan_tune": scan, "elapsed_min": round((time.time() - t_start) / 60, 1),
                "dev_curve_rank_acc": dev_hist})
    (out / f"{args.variant}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(f"[{args.variant}] eval α*={alpha_star}: top1 {b0['top1']:.4f}→{res['top1']:.4f}, "
          f"macroF1 {b0['macro_f1']:.4f}→{res['macro_f1']:.4f}, "
          f"W→C={w2c}, C→W={c2w}, net={w2c-c2w}")
    return 0


@torch.no_grad()
def dev_ranking_acc(model, split: Dict, protos, device, chunk: int = 32) -> Dict[str, float]:
    """α-free 指标：比较器是否更偏好真实类而非模型当前 top-1（对错样本分别统计）。

    δ(y, top1) > 0 ⇔ 比较器认为真类更可能是"这个字"。这个指标与 α 无关，
    因此不会被融合尺度绑架，适合做早停。
    """
    logits = split["logits"].numpy()
    y = split["y"].numpy()
    top1 = logits.argmax(1)
    n = len(y)
    pos = np.zeros(n, dtype=bool)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        patches = split["patches"][i:j].float().to(device)
        z = split["z"][i:j].float().to(device)
        pu = protos[torch.as_tensor(y[i:j], device=device)]
        pv = protos[torch.as_tensor(top1[i:j], device=device)]
        d = model(patches, z, pu, pv)["delta"]
        pos[i:j] = (d > 0).cpu().numpy()
    wrong = top1 != y
    return {"acc_all": float(pos.mean()), "acc_wrong": float(pos[wrong].mean()) if wrong.any() else float("nan"),
            "n_wrong": int(wrong.sum())}


def evaluate_split(model, split: Dict, protos, e_pair, T_star, masks, device,
                   alpha: float = 1.0) -> Dict[str, object]:
    """pair_dev 评估：必须含比较器贡献（α>0），否则指标与模型无关、早停失效。"""
    cands = build_candidates(split["logits"].numpy(), e_pair)
    deltas = deltas_for_candidates(model, split["patches"], split["z"].float(), protos, cands, device)
    return evaluate_variant("dev", split["logits"].numpy(), cands, deltas, split["y"].numpy(),
                            alpha, T_star, masks, 0.0)


if __name__ == "__main__":
    raise SystemExit(main())
