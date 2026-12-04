#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_006A：跨架构异构专家导出 + GATE H 审计。

--export : 用 ConvNeXt_80_s42 / Swin_80_s42 导出 pair_fit / pair_dev / val_rank_tune /
           val_rank_eval / agent_train 的 logits 与温度标定概率（严禁 val_agent / test_frozen）
--audit  : 在 agent_train（2,621 / 344 简）上算 GATE H-A / H-B / H-C、桶与分辨率拆解、
           以及 P6-Hetero vs P6-RGB 的 5 折预算对照（2,000 次 Source-Cluster Bootstrap）
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

NUM_CLASSES = 254
ARCH_CKPT = {"convnext": (["checkpoints/exp_006a/best_val_macro_f1.pt",
                          "checkpoints/exp_006a/convnext/best_val_macro_f1.pt",
                          "checkpoints/exp_006a/ConvNeXt_80_s42/best_val_macro_f1.pt"], "convnext_base"),
             "swin": (["checkpoints/exp_006a/swin/best_val_macro_f1.pt",
                      "checkpoints/exp_006a/Swin_80_s42/best_val_macro_f1.pt",
                      "checkpoints/exp_006a/best_val_macro_f1.pt"], "swin_base")}
SPLITS = ("pair_fit", "pair_dev", "val_rank_tune", "val_rank_eval", "agent_train")


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray, grid=np.linspace(0.5, 5.0, 91)) -> float:
    best_t, best = 1.0, 1e18
    for t in grid:
        p = softmax(logits / t)
        nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
        if nll < best:
            best_t, best = float(t), nll
    return best_t


def macro_f1(pred: np.ndarray, y: np.ndarray, n_cls: int = NUM_CLASSES):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(f1.mean()), f1


# --------------------------------------------------------------------------- #
def export_split_rows(split: str, splits_dir: Path) -> List[dict]:
    with (splits_dir / f"rows_{split}.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def do_export(args) -> int:
    from data.jiandu_dataset import JianduDataset, build_transform
    from models.backbone_factory import build_model

    dev = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits_dir = Path(args.splits)

    for tag, (ckpts, arch) in ARCH_CKPT.items():
        cand = [Path(c) for c in (ckpts if isinstance(ckpts, list) else [ckpts])]
        cp = next((c for c in cand if c.is_file()), None)
        if cp is None:
            print(f"[export] 缺 checkpoint（候选 {[str(c) for c in cand]}），跳过 {tag}")
            continue
        print(f"[export] {tag} 使用 {cp}")
        model, meta = build_model(arch, num_classes=NUM_CLASSES, torch_home=args.torch_home)
        st = torch.load(cp, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        model = model.to(dev).eval()
        # 温度：在 val_model 上拟合
        vm = JianduDataset(args.data_root, "val_model", args.manifest,
                           transform=build_transform(False, 224, False, mean=meta["mean"], std=meta["std"]),
                           verify_manifest=False)
        from torch.utils.data import DataLoader
        loader = DataLoader(vm, batch_size=64, shuffle=False, num_workers=8, pin_memory=True)
        zs, ys = [], []
        with torch.no_grad():
            for b in loader:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    o = model(b["image"].to(dev, non_blocking=True), return_patches=False)
                zs.append(o["logits"].float().cpu())
                ys.append(b["target"].cpu())
        zvm, yvm = torch.cat(zs).numpy(), torch.cat(ys).numpy()
        T = fit_temperature(zvm, yvm)
        acc = float((zvm.argmax(1) == yvm).mean())
        mf1, _ = macro_f1(zvm.argmax(1), yvm)
        print(f"[export] {tag}: val_model top1={acc:.4f} macro={mf1:.4f} T*={T:.2f}", flush=True)

        for split in SPLITS:
            rows_list = export_split_rows(split, splits_dir)
            ids = [r["sample_id"] for r in rows_list]
            rel = {r["sample_id"]: r["rel_path"] for r in rows_list}
            cls = {r["sample_id"]: int(r["class_id"]) for r in rows_list}
            base = "train_policy" if split in ("pair_fit", "pair_dev", "agent_train") else "val_model"
            ds = JianduDataset(args.data_root, base, args.manifest,
                               transform=build_transform(False, 224, False, mean=meta["mean"], std=meta["std"]),
                               verify_manifest=False)
            need = set(ids)
            got_z, got_i = [], []
            with torch.no_grad():
                for i in range(len(ds)):
                    sid = ds.rows[i]["sample_id"]
                    if sid in need:
                        b = ds[i]
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            o = model(b["image"].unsqueeze(0).to(dev), return_patches=False)
                        got_z.append(o["logits"].float().cpu().numpy()[0])
                        got_i.append(sid)
                        need.discard(sid)
                        if not need:
                            break
            pos = {s: k for k, s in enumerate(got_i)}
            lg = np.zeros((len(ids), NUM_CLASSES), dtype=np.float32)
            ok = np.zeros(len(ids), dtype=bool)
            for j, s in enumerate(ids):
                if s in pos:
                    lg[j] = got_z[pos[s]]
                    ok[j] = True
            y = np.asarray([cls[s] for s in ids])
            np.savez_compressed(out / f"{tag}_{split}.npz", logits=lg[ok].astype(np.float16),
                                probs=softmax(lg[ok] / T).astype(np.float16), targets=y[ok],
                                sample_id=np.array([s for s, k in zip(ids, ok) if k]))
            print(f"[export]   {tag}/{split}: {ok.sum()}/{len(ids)}", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


# --------------------------------------------------------------------------- #
def boot_ci(values_fn, sources: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Source-cluster bootstrap：对 source 重采样后重算统计量。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(sources)
    idx_by_src = {s: np.flatnonzero(sources == s) for s in uniq}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_src[s] for s in pick])
        stats.append(values_fn(idx))
    stats = np.asarray(stats, dtype=np.float64)
    stats = stats[np.isfinite(stats)]
    return {"mean": round(float(np.mean(stats)), 6), "ci_low": round(float(np.percentile(stats, 2.5)), 6),
            "ci_high": round(float(np.percentile(stats, 97.5)), 6)}


def load_probs(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    d = np.load(path)
    p = d["probs"].astype(np.float64) if "probs" in d else softmax(d["logits"].astype(np.float64))
    return p, d["targets"].astype(np.int64), [str(s) for s in d["sample_id"]]


def do_audit(args) -> int:
    out = Path(args.out)
    res_dir = out
    # --- 载入 agent_train 各专家 ---
    base = np.load(Path(args.exp5_probs) / "B0.npz")
    y = base["targets"].astype(np.int64)
    sids = np.array([str(s) for s in base["sample_id"]])
    pos = {s: i for i, s in enumerate(sids)}
    P: Dict[str, np.ndarray] = {"B0": softmax(base["logits"].astype(np.float32))}
    for nm in ("s3407", "s2026", "S1", "S3", "HR2-336"):
        f = Path(args.exp5_probs) / f"{nm}.npz"
        if f.is_file():
            d = np.load(f)
            pr = softmax(d["logits"].astype(np.float32))
            ids = [str(s) for s in d["sample_id"]]
            if ids != list(sids):
                pr = pr[[{s: i for i, s in enumerate(ids)}[s] for s in sids]]
            P[nm] = pr
    for tag in ("convnext", "swin"):
        f = res_dir / f"{tag}_agent_train.npz"
        if not f.is_file():
            print(f"[audit] 缺 {f}")
            continue
        pr, ty, ids = load_probs(f)
        if ids != list(sids):
            pr = pr[[{s: i for i, s in enumerate(ids)}[s] for s in sids]]
        P[tag] = pr

    # --- 桶与分辨率 ---
    buckets = np.zeros(NUM_CLASSES, dtype=np.int64)
    with Path(args.bucket_manifest).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            buckets[int(r["class_id"])] = ["Head", "Medium", "Tail"].index(r["bucket_name"])
    with (Path(args.splits) / "rows_agent_train.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = {r["sample_id"]: r for r in csv.DictReader(fh)}
    # manifest 回填 width/height（只读 train_backbone / train_policy / val_model 三个源分区）
    from data.jiandu_manifest import build_index, read_rows
    _idx = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    _manifest_row = {}
    for _sp in ("train_backbone", "train_policy", "val_model"):
        for _r in _idx.rows(_sp):
            _manifest_row[_r["sample_id"]] = _r
    from data.jiandu_dataset import resolution_bucket
    res_bucket = {}
    for s in sids:
        r = rows[s]
        if r.get("resolution_bucket"):
            res_bucket[s] = r["resolution_bucket"]
        elif r.get("width") and r.get("height"):
            res_bucket[s] = resolution_bucket(int(r["width"]), int(r["height"]))
        else:
            # 派生分区 CSV 不含 width/height：从 manifest 回填
            mrow = _manifest_row.get(s, {})
            if mrow.get("width") and mrow.get("height"):
                res_bucket[s] = resolution_bucket(int(mrow["width"]), int(mrow["height"]))
            else:
                res_bucket[s] = "unknown"
    srcs = np.asarray([rows[s]["source_id"] for s in sids])

    pred = {k: v.argmax(1) for k, v in P.items()}
    correct = {k: (v == y) for k, v in pred.items()}
    hetero = [k for k in ("convnext", "swin") if k in P]
    homo = [k for k in ("s3407", "s2026") if k in P]

    def cond_rescue(h: str) -> float:
        m = ~correct["B0"]
        return float(correct[h][m].mean()) if m.sum() else float("nan")

    def rescue_damage(h: str) -> float:
        r = int((~correct["B0"] & correct[h]).sum())
        d = int((correct["B0"] & ~correct[h]).sum())
        return float(r / d) if d else float("inf")

    gate: Dict[str, object] = {"n": int(len(y)), "n_sources": int(len(np.unique(srcs))),
                               "experts": sorted(P), "H_A": {}, "H_B": {}, "buckets": {}, "res": {}}

    for h in hetero + homo:
        P_h = cond_rescue(h)
        p_b0_err = ~correct["B0"]
        ci = boot_ci(lambda idx, h=h: float(correct[h][idx][p_b0_err[idx]].mean()) if p_b0_err[idx].sum() else np.nan,
                     srcs)
        rd = rescue_damage(h)
        ci_rd = boot_ci(lambda idx, h=h: (
            float(((~correct["B0"][idx]) & correct[h][idx]).sum() /
                  max(1, (correct["B0"][idx] & (~correct[h][idx])).sum()))), srcs)
        # 反向条件
        p_rev = float(((pred["B0"] == y) & (~correct[h])).sum() / max(1, (~correct[h]).sum()))
        # 桶
        bk = {}
        f1_all = {}
        for i, bname in enumerate(("Head", "Medium", "Tail")):
            mask = buckets[y] == i
            bk[bname] = {"n": int(mask.sum()),
                         "cond_rescue": round(float(correct[h][mask & p_b0_err].mean()), 6) if (mask & p_b0_err).any() else None,
                         "rescue": int(((~correct["B0"]) & correct[h] & mask).sum()),
                         "damage": int((correct["B0"] & (~correct[h]) & mask).sum())}
        # 分辨率
        rs = {}
        for rb in ("lt64", "64_96", "96_160", "160_256", "gt256"):
            mask = np.asarray([res_bucket[s] == rb for s in sids])
            rs[rb] = {"n": int(mask.sum()),
                      "cond_rescue": round(float(correct[h][mask & p_b0_err].mean()), 6) if (mask & p_b0_err).any() else None}
        gate["H_A"][h] = {"P(H_correct|B0_wrong)": round(P_h, 6),
                          "bootstrap": ci,
                          "P(B0_wrong|H_correct)": round(p_rev, 6),
                          "pass": bool(P_h >= 0.55 and (ci["ci_low"] or 0) > 0.50)}
        gate["H_B"][h] = {"rescue": int((~correct["B0"] & correct[h]).sum()),
                          "damage": int((correct["B0"] & ~correct[h]).sum()),
                          "ratio": round(rd, 6), "bootstrap": ci_rd,
                          "pass": bool(rd >= 1.20 and (ci_rd["ci_low"] or 0) > 1.0)}
        gate["buckets"][h] = bk
        gate["res"][h] = rs
        print(f"[audit] {h}: P(H|B0错)={P_h:.4f} [{ci['ci_low']:.4f},{ci['ci_high']:.4f}] "
              f"R/D={rd:.3f} [{ci_rd['ci_low']:.3f},{ci_rd['ci_high']:.3f}]", flush=True)

    # --- H-C：2× 预算 Oracle ---
    def oracle_union(names: List[str]) -> float:
        ok = np.zeros(len(y), dtype=bool)
        for n in names:
            ok |= correct[n]
        return float(ok.mean())

    def o_budget2(team: List[str]) -> float:
        """2× 预算：B0 + 至多 1 个额外专家，按配额取增益样本（上界）。"""
        base_acc = float(correct["B0"].mean())
        best = base_acc
        for n in team:
            if n == "B0":
                continue
            gain = correct[n].astype(np.float64) - correct["B0"].astype(np.float64)
            k = int(np.floor(1.0 * len(gain)))  # 1.0 额外预算 ≈ 全样本 1 个动作
            best = max(best, float(correct["B0"].mean() + np.sort(gain)[::-1][: min(k, len(gain))].sum() / len(gain)))
        # 双专家各半
        if len(team) > 2:
            for i in range(1, len(team)):
                for j in range(i + 1, len(team)):
                    gi = correct[team[i]].astype(float) - correct["B0"].astype(float)
                    gj = correct[team[j]].astype(float) - correct["B0"].astype(float)
                    k = len(gi) // 2
                    comb = np.maximum(np.sort(gi)[::-1][:k].sum(), 0) + np.maximum(np.sort(gj)[::-1][:k].sum(), 0)
                    best = max(best, float(correct["B0"].mean() + comb / len(gi)))
        return best

    if hetero:
        orc_hetero = o_budget2(["B0"] + hetero)
        orc_homo = o_budget2(["B0"] + homo) if homo else None
        d = orc_hetero - orc_homo if orc_homo is not None else None
        ci_d = boot_ci(lambda idx: (
            (lambda g: float(correct["B0"].mean() + np.sort(g)[::-1][: len(g)].sum() / len(g)))(correct[hetero[0]][idx].astype(float) - correct["B0"][idx].astype(float))
            - (lambda g: float(correct["B0"].mean() + np.sort(g)[::-1][: len(g)].sum() / len(g)))(correct[homo[0]][idx].astype(float) - correct["B0"][idx].astype(float))
        ), srcs) if homo else None
        gate["H_C"] = {"oracle_budget2_hetero": round(orc_hetero, 6),
                       "oracle_budget2_homo": round(orc_homo, 6) if orc_homo else None,
                       "delta_pp": round((d or 0) * 100, 4),
                       "bootstrap": ci_d,
                       "pass": bool(d is not None and d * 100 >= 1.0 and ci_d and ci_d["ci_low"] > 0)}
        print(f"[audit] H-C: hetero={orc_hetero:.4f} homo={orc_homo} Δ={100*(d or 0):.2f}pp", flush=True)

    # --- P6-Hetero vs P6-RGB（5 折）---
    fold_of = {}
    with Path(args.folds).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            fold_of[r["sample_id"]] = int(r["fold"])
    folds = np.asarray([fold_of.get(s, -1) for s in sids])
    p6 = {}
    if (folds >= 0).all():
        b0p = P["B0"]
        srt = np.sort(b0p, axis=1)[:, ::-1]
        margin = srt[:, 0] - srt[:, 1]
        for budget in (1.25, 1.5, 2.0):
            extra = budget - 1.0
            row = {}
            for label, tools in (("P6-RGB", homo), ("P6-Hetero", hetero)):
                if not tools:
                    continue
                accs, macro = [], []
                for k in range(5):
                    te = folds == k
                    rate = min(1.0, extra / len(tools))
                    thr = np.quantile(margin[~te], 1.0 - rate) if (~te).any() else -np.inf
                    sel = te & (margin <= thr)
                    pred_k = pred["B0"].copy()
                    # 融合（在所选样本上做概率平均）
                    idx_sel = np.flatnonzero(sel)
                    if len(idx_sel):
                        mix = np.mean([b0p[idx_sel]] + [P[t][idx_sel] for t in tools], axis=0)
                        pred_k[idx_sel] = mix.argmax(1)
                    accs.append(pred_k[te])
                allp = np.concatenate(accs)
                ys = np.concatenate([y[folds == k] for k in range(5)])
                mf, _ = macro_f1(allp, ys)
                row[label] = {"top1": round(float((allp == ys).mean()), 6), "macro_f1": round(mf, 6)}
            p6[f"{budget}x"] = row
            print(f"[audit] P6 @{budget}x: {row}", flush=True)
        gate["P6_5fold"] = p6
    gate["GATE_H_PASS"] = bool(all(gate["H_A"][h]["pass"] for h in hetero) and
                               all(gate["H_B"][h]["pass"] for h in hetero) and
                               gate.get("H_C", {}).get("pass", False))
    (res_dir / "gate_h_summary.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GATE_H", "PASS" if gate["GATE_H_PASS"] else "FAIL")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--splits", default="experiments/exp_002_comparator_and_gate3/splits")
    ap.add_argument("--bucket-manifest", default="experiments/exp_004_mllm_lora_and_ensemble_audit/results/bucket_manifest.csv")
    ap.add_argument("--folds", default="experiments/exp_005_utility_agent_and_conditional_mllm/results/agent_group_folds.csv")
    ap.add_argument("--exp5-probs", default="experiments/exp_005_utility_agent_and_conditional_mllm/results/agent_probs")
    ap.add_argument("--torch-home", default=str(Path.home() / "data/LZ/torch_home"))
    ap.add_argument("--out", default="experiments/exp_006a_hetero_experts_gate_h/results")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.export:
        return do_export(args)
    if args.audit:
        return do_audit(args)
    print("需要 --export 或 --audit")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
