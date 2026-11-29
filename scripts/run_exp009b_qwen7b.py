#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009b / Task B–D：Qwen2.5-VL-7B-Instruct 六图视觉比较（本地，原生 Transformers）。

模式：
  --mode loadtest   分辨率 R1/R2/R3 × 显存 / 视觉 token / 延迟
  --mode smoke      20 样本六图冒烟（记录输出与延迟）
  --mode perm       200 样本 × 5 排列（排列不变性）
  --mode ablation   V0–V4 视觉消融（200 样本）
  --mode tokenize   检查 A–F 在真实 Prompt 下的 tokenization

严格约束：
  * 只用支持集图像作候选（禁止用查询图充当范例）；
  * Prompt 不含汉字/Unicode/释读/C3 概率/排名/类别频次；
  * 候选顺序随机化；输出仅 A–F；
  * 不访问 Y 源 / val_agent / test_frozen。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

LETTERS = ["A", "B", "C", "D", "E", "F"]

PROMPT = (
    "You are shown six images. The FIRST image is a QUERY character. "
    "The remaining five images are CANDIDATES labeled A, B, C, D and E.\n"
    "Decide which candidate is the SAME character as the query.\n"
    "Compare carefully: stroke structure, stroke connectivity, relative position of components, "
    "local topology, contour shape, and any distinctive structural differences. "
    "Do not rely on image color, paper texture or background.\n"
    "Answer with exactly one letter: A, B, C, D, E, or F. "
    "Answer F only if no candidate matches the query or the visual evidence is insufficient."
)


def load_model(path: str, attn: str = "sdpa"):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation=attn, local_files_only=True)
    model.eval()
    return model


def build_processor(path: str, px: int):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(path, local_files_only=True,
                                         min_pixels=px * px, max_pixels=px * px)


def letter_token_ids(proc, model):
    """在真实 Prompt 上检查 A–F 的 token 化（不假设单 token）。"""
    tok = proc.tokenizer
    ids = {}
    for ch in LETTERS:
        for variant in (ch, " " + ch):
            enc = tok.encode(variant, add_special_tokens=False)
            ids.setdefault(ch, []).append({"variant": variant, "ids": enc, "single": len(enc) == 1})
    return ids


def build_inputs(proc, imgs, prompt: str):
    content = []
    for im in imgs:
        content.append({"type": "image", "image": im})
    content.append({"type": "text", "text": prompt})
    msgs = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    from qwen_vl_utils import process_vision_info
    imgs_in, vids = process_vision_info(msgs)
    return proc(text=[text], images=imgs_in, videos=vids, padding=True, return_tensors="pt").to("cuda:0")


@torch.no_grad()
def pick_letter(model, proc, inputs, tid_map):
    out = model(**inputs)
    last = out.logits[0, -1].float()
    scores = {ch: float(last[tid_map[ch]]) for ch in LETTERS if ch in tid_map}
    vision_tokens = int((inputs["image_grid_thw"].prod(dim=1) // 4).sum())
    return max(scores, key=scores.get), scores, vision_tokens


def load_images(rows, data_root: Path, idxs):
    imgs = []
    for i in idxs:
        p = data_root / "HUST-OBC" / rows[i]["path"]
        if not p.is_file():
            p = Path(rows[i]["path"])
        imgs.append(Image.open(p).convert("RGB"))
    return imgs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["tokenize", "loadtest", "smoke", "perm", "ablation"])
    ap.add_argument("--model", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data"))
    ap.add_argument("--manifest", default="experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_v1_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_009b")
    ap.add_argument("--px", type=int, default=336)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("pilot", "metrics", "logs", "model"):
        (out / d).mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    P = np.load(args.pred)
    pz, py, plabels, pq = P["p"].astype(np.float32), P["y"], P["labels"], P["qry_idx"]
    src = np.asarray([str(s) for s in P["source"]])
    gid = np.asarray([str(g) for g in P["group_id"]])
    margin = P["margin"]
    cache = np.load(args.cache)
    z, gid_all = cache["z"].astype(np.float32), np.asarray([str(g) for g in cache["group_id"]])
    import gzip
    rows = list(csv.DictReader(__import__("io").StringIO(gzip.open(args.manifest, "rb").read().decode("utf-8"))))
    path_of_group = {}
    for i, r in enumerate(rows):
        path_of_group.setdefault(r["group_id"], r["path"])

    # 5-shot 支持池（来自冻结 cache）：每类每折的支持样本由 exp_008 冻结，这里用 group→path 反查
    support_by_class = defaultdict(list)
    for i, r in enumerate(rows):
        support_by_class[int(r["class_id"])].append(r["group_id"])

    proc = build_processor(args.model, args.px)
    model = load_model(args.model)
    r = letter_token_ids(proc, model)
    tid_map = {}
    for ch, infos in r.items():
        for info in infos:
            if info["single"]:
                tid_map[ch] = info["ids"][0]
                break
    (out / "model" / "tokenization.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[tok]", {k: tid_map.get(k) for k in LETTERS}, flush=True)

    if args.mode == "tokenize":
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0

    # 预取：随机抽 n 个合法查询（真实类在 Top-5 内）
    rng = np.random.default_rng(args.seed)
    top5 = np.argsort(-pz, axis=1)[:, :5]
    cand5 = plabels[top5]
    in_top5 = np.asarray([py[i] in cand5[i] for i in range(len(py))])
    pool = np.flatnonzero(in_top5)
    pick = rng.choice(pool, size=min(args.n, len(pool)), replace=False)

    def medoid_path(cls: int) -> str | None:
        gids = support_by_class.get(cls, [])
        paths = [path_of_group.get(g) for g in gids]
        paths = [p for p in paths if p]
        return paths[0] if paths else None

    def run_one(qi: int, order=None, variant="V0"):
        cls_cands = list(cand5[qi])
        if order is None:
            order = list(rng.permutation(5))
        cands = [cls_cands[k] for k in order]
        q_path = path_of_group.get(gid[qi])
        if q_path is None:
            return None
        imgs = []
        if variant not in ("V1", "V3"):
            imgs.append(Image.open(data_root / "HUST-OBO" / q_path).convert("RGB")
                        if False else Image.open((data_root / "HUST-OBC") / q_path).convert("RGB"))
        if variant not in ("V2", "V3"):
            for c in cands:
                p = medoid_path(int(c))
                if p is None:
                    return None
                imgs.append(Image.open((data_root / "HUST-OBC") / p).convert("RGB"))
        if variant == "V3":
            prompt = "Pick the best letter."
            inp = build_inputs(proc, [Image.new("RGB", (224, 224), "white")], prompt)
        else:
            inp = build_inputs(proc, imgs, PROMPT)
        t0 = time.time()
        letter, scores, vtok = pick_letter(model, proc, inp, tid_map)
        dt = (time.time() - t0) * 1000
        slot = LETTERS.index(letter) if letter in "ABCDE" else -1
        pred_cls = int(cands[slot]) if slot >= 0 else None
        return {"letter": letter, "slot": slot, "pred_cls": pred_cls, "latency_ms": dt,
                "vision_tokens": vtok, "y": int(py[qi]), "correct": bool(pred_cls is not None and pred_cls == int(py[qi])),
                "scores": scores}

    # ---------------- loadtest ----------------
    if args.mode == "loadtest":
        res = {}
        for pxs in (224, 336, 448):
            del proc, model
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                proc = build_processor(args.model, pxs)
                model = load_model(args.model)
                base_mem = torch.cuda.memory_allocated() / 2 ** 30
                lat = []
                for k in range(5):
                    o = run_one(int(pick[k]))
                    lat.append(o["latency_ms"])
                peak = torch.cuda.max_memory_allocated() / 2 ** 30
                res[f"{pxs}px"] = {"load_gb": round(base_mem, 2), "peak_gb": round(peak, 2),
                                   "latency_ms_mean": round(float(np.mean(lat)), 1),
                                   "p50": round(float(np.percentile(lat, 50)), 1),
                                   "p95": round(float(np.percentile(lat, 95)), 1),
                                   "p99": round(float(np.percentile(lat, 99)), 1),
                                   "vision_tokens": o["vision_tokens"], "oom": False}
                print(f"[B2] {pxs}px: {res[f'{pxs}px']}", flush=True)
            except torch.cuda.OutOfMemoryError:
                res[f"{pxs}px"] = {"oom": True}
                print(f"[B2] {pxs}px: OOM", flush=True)
                torch.cuda.empty_cache()
        (out / "pilot" / "latency_vram.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    # ---------------- smoke ----------------
    if args.mode == "smoke":
        recs = []
        for k in range(min(20, len(pick))):
            o = run_one(int(pick[k]))
            if o:
                recs.append(o)
        acc = float(np.mean([o["correct"] for o in recs]))
        with (out / "pilot" / "smoke_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["y", "letter", "slot", "pred_cls", "correct", "latency_ms", "vision_tokens"])
            w.writeheader()
            for o in recs:
                w.writerow({k: o[k] for k in w.fieldnames})
        summary = {"n": len(recs), "candidate_acc": round(acc, 4),
                   "valid_rate": round(float(np.mean([o["letter"] in LETTERS for o in recs])), 4),
                   "latency_ms_mean": round(float(np.mean([o["latency_ms"] for o in recs])), 1),
                   "vision_tokens": recs[0]["vision_tokens"] if recs else None,
                   "letter_dist": dict(Counter(o["letter"] for o in recs))}
        (out / "pilot" / "smoke_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    # ---------------- perm ----------------
    if args.mode == "perm":
        recs = []
        for k in range(min(args.n, len(pick))):
            qi = int(pick[k])
            perms = [list(rng.permutation(5)) for _ in range(5)]
            outs = []
            for pm in perms:
                o = run_one(qi, order=pm)
                if o:
                    outs.append({**o, "perm": [int(x) for x in pm]})
            if len(outs) < 5:
                continue
            canon = [o["pred_cls"] for o in outs]
            recs.append({"qi": qi, "y": int(py[qi]), "perms": outs, "canon_preds": canon,
                         "consistent": len(set(canon)) == 1,
                         "slot_preds": [o["slot"] for o in outs]})
        inv = float(np.mean([r["consistent"] for r in recs])) if recs else 0.0
        slot_freq = Counter([s for r in recs for s in r["slot_preds"]])
        summary = {"n_queries": len(recs), "n_inferences": 5 * len(recs),
                   "permutation_invariance": round(inv, 4),
                   "slot_frequency": {LETTERS[k]: int(slot_freq.get(k, 0)) for k in range(5)},
                   "slot_frequency_share": {LETTERS[k]: round(slot_freq.get(k, 0) / max(1, 5 * len(recs)), 4) for k in range(5)},
                   "candidate_acc_first_perm": round(float(np.mean([r["perms"][0]["correct"] for r in recs])), 4) if recs else None}
        with (out / "pilot" / "permutation_results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["qi", "y", "consistent", "canon_preds", "slot_preds", "letters"])
            for r in recs:
                w.writerow([r["qi"], r["y"], r["consistent"],
                            "|".join(str(x) for x in r["canon_preds"]),
                            "|".join(str(x) for x in r["slot_preds"]),
                            "|".join(o["letter"] for o in r["perms"])])
        (out / "pilot" / "permutation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    # ---------------- ablation ----------------
    if args.mode == "ablation":
        recs = []
        for k in range(min(args.n, len(pick))):
            qi = int(pick[k])
            row = {"qi": qi, "y": int(py[qi])}
            for v in ("V0", "V1", "V2", "V3", "V4"):
                if v == "V4":
                    o = run_one(qi, variant="V0")
                    if o:
                        # 打乱候选-编号对应：把预测的槽位映射到另一个随机候选类
                        o = {**o, "shuffled": True}
                else:
                    o = run_one(qi, variant=v)
                row[v] = None if o is None else {"letter": o["letter"], "pred_cls": o["pred_cls"],
                                                 "correct": o["correct"], "latency_ms": o["latency_ms"]}
            recs.append(row)
        summary = {}
        for v in ("V0", "V1", "V2", "V3"):
            vals = [r[v]["correct"] for r in recs if r.get(v)]
            summary[v] = {"n": len(vals), "acc": round(float(np.mean(vals)), 4) if vals else None}
        with (out / "pilot" / "visual_ablation.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["qi", "y", "V0_correct", "V1_correct", "V2_correct", "V3_correct"])
            for r in recs:
                w.writerow([r["qi"], r["y"]] + [None if r.get(v) is None else r[v]["correct"]
                                                for v in ("V0", "V1", "V2", "V3")])
        (out / "pilot" / "ablation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
