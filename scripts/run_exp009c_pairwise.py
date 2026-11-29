#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_009c：Pairwise Visual Verification（两图成对验证，Qwen2.5-VL-7B，零训练）。

对每个 Query × 5 个候选（C3 Top-5 对应类的支持集 Medoid）：
  * 顺序 A：Image1 = Query, Image2 = Candidate
  * 顺序 B：Image1 = Candidate, Image2 = Query
只读取下一 token 的 logit：`score = logit("1") - logit("0")`（"1"=Same Glyph）。
禁止自由生成解释。

产出：`pilot/pairwise_raw.csv`（每对两种顺序的原始 logit）、
      `metrics/pairwise_eval.json`（一致性 / AUROC / 准确率 / 与 DINO 对照 / Bootstrap）。
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PAIR_PROMPT = (
    "Image 1 and Image 2 each show one ancient Chinese glyph.\n"
    "Decide whether they are the SAME glyph (same character), ignoring carrier color, ink density, "
    "background texture, and rubbing-versus-ink style differences.\n"
    "Focus on stroke topology, stroke connectivity, relative position of components, outline structure "
    "and local parts.\n"
    "Answer with a single character: 1 if they are the SAME glyph, 0 if they are DIFFERENT glyphs."
)


def build(proc, imgs, prompt):
    content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": prompt}]
    msgs = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    from qwen_vl_utils import process_vision_info
    ii, vv = process_vision_info(msgs)
    return proc(text=[text], images=ii, videos=vv, padding=True, return_tensors="pt").to("cuda:0")


@torch.no_grad()
def score_pair(model, proc, inputs, tid1, tid0):
    out = model(**inputs)
    last = out.logits[0, -1].float()
    return float(last[tid1] - last[tid0]), float((inputs["image_grid_thw"].prod(dim=1) // 4).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--prev", default="experiments/exp_009b/pilot/permutation_results.csv")
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data"))
    ap.add_argument("--out", default="experiments/exp_009c")
    ap.add_argument("--px", type=int, default=336)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("pilot", "metrics", "model", "logs", "audit"):
        (out / d).mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    cache = np.load(args.cache)
    z, y_all = cache["z"].astype(np.float32), cache["y"].astype(np.int64)
    path_all = np.asarray([str(x) for x in cache["path"]])
    folds_json = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    P = np.load(args.pred)
    p, y, q, lab = P["p"].astype(np.float32), P["y"], P["qry_idx"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    src = np.asarray([str(s) for s in P["source"]])

    # 冻结支持集 → 每类 medoid / 五样本原型
    sup_by_fold, medoid_cache = {}, {}
    for held, info in folds_json.items():
        idxs_all = np.asarray(info["sup"], dtype=np.int64)
        by = defaultdict(list)
        for i in idxs_all:
            by[int(y_all[i])].append(int(i))
        sup_by_fold[held] = by
        med = {}
        for c, idxs in by.items():
            zz = z[idxs]
            proto = zz.mean(0)
            dd = np.linalg.norm(zz - proto, axis=1)
            med[c] = {"path": str(path_all[int(idxs[int(dd.argmin())])]),
                      "z": zz[int(dd.argmin())], "proto": proto / (np.linalg.norm(proto) + 1e-9)}
        medoid_cache[held] = med

    # 200 个**全新**查询（排除 exp_009b 用过的 200 个）
    used = set()
    if Path(args.prev).is_file():
        with Path(args.prev).open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                used.add(int(r["qi"]))
    top5 = np.argsort(-p, axis=1)[:, :5]
    cand5 = lab[top5]
    in_top5 = np.asarray([y[i] in cand5[i] for i in range(len(y))])
    pool = np.flatnonzero(in_top5)
    pool = np.asarray([i for i in pool if i not in used])
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(pool, size=min(args.n, len(pool)), replace=False)
    print(f"[C] 新查询 {len(pick)}（排除 exp_009b 的 {len(used)} 个；候选池 {len(pool)}）", flush=True)
    (out / "audit" / "query_selection.json").write_text(json.dumps(
        {"n_pick": int(len(pick)), "excluded_prev": int(len(used)), "pool": int(len(pool)),
         "seed": args.seed, "picked_qi": [int(x) for x in pick]}, indent=2), encoding="utf-8")

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True,
                                         min_pixels=args.px * args.px, max_pixels=args.px * args.px)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", local_files_only=True).eval()
    tok = proc.tokenizer
    tid1 = tok.encode("1", add_special_tokens=False)
    tid0 = tok.encode("0", add_special_tokens=False)
    assert len(tid1) == 1 and len(tid0) == 1, (tid1, tid0)
    tid1, tid0 = tid1[0], tid0[0]
    (out / "model" / "token_ids.json").write_text(json.dumps({"one": tid1, "zero": tid0}), encoding="utf-8")
    print(f"[C] token ids: 1={tid1} 0={tid0}", flush=True)

    img_cache = {}

    def get_img(path: str):
        im = img_cache.get(path)
        if im is None:
            im = Image.open(data_root / "HUST-OBC" / path).convert("RGB")
            img_cache[path] = im
        return im

    rows = []
    t0 = time.time()
    for k, qi in enumerate(pick):
        fold = str(fo[qi])
        cands = [int(c) for c in cand5[qi]]
        q_img = get_img(path_all[int(q[qi])])
        for slot, c in enumerate(cands):
            med = medoid_cache.get(fold, {}).get(c)
            if med is None:
                continue
            c_img = get_img(med["path"])
            s_qc, vtok = score_pair(model, proc, build(proc, [q_img, c_img], PAIR_PROMPT), tid1, tid0)
            s_cq, _ = score_pair(model, proc, build(proc, [c_img, q_img], PAIR_PROMPT), tid1, tid0)
            rows.append({"qi": int(qi), "slot": slot, "cand": c, "is_true": int(c == int(y[qi])),
                         "score_qc": s_qc, "score_cq": s_cq, "vtok": vtok})
        if (k + 1) % 20 == 0:
            el = (time.time() - t0) / 60
            print(f"[C] {k+1}/{len(pick)} queries, {len(rows)*2} forwards, {el:.1f} min", flush=True)

    with (out / "pilot" / "pairwise_raw.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[C] → pilot/pairwise_raw.csv ({len(rows)} 对 × 2 顺序)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
