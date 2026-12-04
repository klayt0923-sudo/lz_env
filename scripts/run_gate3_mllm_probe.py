#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_002 GATE 3：Qwen2.5-VL-3B-Instruct 100 组 × 3 次配对探针。

协议：
  Trial 1：S1 抽样，(u 左, v 右)
  Trial 2：S2（与 S1 样本互斥），(u 左, v 右)
  Trial 3：复用 S2 完全相同的四张图，左右互换 (v 左, u 右)

产出：
  gate3_trials.jsonl      每组的 3 次原始 JSON 与解析结果（每 10 组刷新）
  gate3_summary.json      GATE 3A/3B 判定与统计
  gate3_viz/              30 组可视化拼图
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GRID = 4
CUE_TYPES = ("closure_vs_open", "branch_present_vs_absent", "connected_vs_disconnected",
             "stroke_count_diff", "spatial_shift_or_length", "component_configuration",
             "other", "uncertain", "insufficient_evidence")

PROMPT = """You are shown one composite image with four panels labelled A (top-left), B (top-right), C (bottom-left), D (bottom-right).
A and B contain the SAME left character; C and D contain the SAME right character.
Each panel has a thin light 4x4 grid whose cells are numbered 1..16 in reading order.

Compare the left character (A/B) with the right character (C/D) as ANCIENT CHINESE GLYPHS, using only geometry.

Return ONLY a JSON object, no prose, with this exact schema:
{"cue_type": one of ["closure_vs_open","branch_present_vs_absent","connected_vs_disconnected","stroke_count_diff","spatial_shift_or_length","component_configuration","other","uncertain","insufficient_evidence"],
 "grid_ids": [up to 3 integer cell ids 1-16 where the two characters differ the most],
 "left_property": "<= 12 words", "right_property": "<= 12 words",
 "confidence": 0.0-1.0, "abstain": true|false}
If you cannot compare, set cue_type="insufficient_evidence", abstain=true, and still return the JSON."""


# --------------------------------------------------------------------------- #
def fit_to_square(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("L")
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("L", (s, s), 255)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


def with_grid(img: Image.Image, light: int = 205) -> Image.Image:
    """叠加 4×4 浅色细线网格 + 边缘编号（不挡笔画）。"""
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    step = w // GRID
    for i in range(1, GRID):
        d.line([(i * step, 0), (i * step, h)], fill=(light, light, light), width=1)
        d.line([(0, i * step), (w, i * step)], fill=(light, light, light), width=1)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(10, w // 22))
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    for r in range(GRID):
        for c in range(GRID):
            n = str(r * GRID + c + 1)
            x, y = c * step + 2, r * step + 1
            d.text((x, y), n, fill=(170, 170, 170), font=font)
    return im


def make_puzzle(left_a: Image.Image, left_b: Image.Image, right_c: Image.Image, right_d: Image.Image,
                panel: int = 320) -> Image.Image:
    imgs = [fit_to_square(x, panel) for x in (left_a, left_b, right_c, right_d)]
    W = H = panel * 2 + 8
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(imgs[0], (0, 0))
    canvas.paste(imgs[1], (panel + 8, 0))
    canvas.paste(imgs[2], (0, panel + 8))
    canvas.paste(imgs[3], (panel + 8, panel + 8))
    return with_grid(canvas)


def parse_json(text: str) -> Optional[dict]:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    cue = str(d.get("cue_type", "")).strip()
    if cue not in CUE_TYPES:
        d["cue_type_raw"] = cue
        d["cue_type"] = "other"
    gids = d.get("grid_ids") or []
    gids = [int(g) for g in gids if isinstance(g, (int, float)) or (isinstance(g, str) and g.isdigit())]
    d["grid_ids"] = [g for g in gids if 1 <= g <= 16][:3]
    return d


def jaccard(a: List[int], b: List[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="GATE 3 MLLM 探针")
    ap.add_argument("--model-path", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--pairs", default="experiments/exp_002_comparator_and_gate3/splits/gate3_pairs_100.json")
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--out", default="experiments/exp_002_comparator_and_gate3/results")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-pixels", type=int, default=768 * 768)
    ap.add_argument("--n-viz", type=int, default=30)
    args = ap.parse_args()

    out = Path(args.out)
    viz = out / "gate3_viz"
    out.mkdir(parents=True, exist_ok=True)
    viz.mkdir(parents=True, exist_ok=True)
    jsonl = out / "gate3_trials.jsonl"

    from data.jiandu_manifest import build_index, read_rows
    from data.jiandu_dataset import JianduDataset, build_transform

    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    rows = index.rows("train_backbone")
    by_class: Dict[int, List[dict]] = {}
    for r in rows:
        by_class.setdefault(int(r["class_id"]), []).append(r)

    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))["pairs"][: args.n]
    rng = np.random.default_rng(7)

    def load_img(rel_path: str) -> Image.Image:
        return Image.open(Path(args.data_root) / rel_path)

    def pick_two(cls: int, exclude: Optional[set] = None) -> List[dict]:
        pool = [r for r in by_class.get(cls, []) if exclude is None or r["sample_id"] not in exclude]
        if len(pool) < 2:
            pool = by_class.get(cls, [])
        idx = rng.choice(len(pool), size=min(2, len(pool)), replace=False)
        return [pool[int(i)] for i in idx]

    # ---------- 载入模型 ----------
    status = "ok"
    try:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path, torch_dtype="auto", device_map={"": "cuda:0"}, local_files_only=True)
        processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True,
                                                  max_pixels=args.max_pixels)
    except Exception as exc:  # noqa: BLE001
        status = f"model_load_failed: {type(exc).__name__}: {str(exc)[:200]}"
        (out / "gate3_summary.json").write_text(json.dumps(
            {"status": status, "gate3a_pass": False, "gate3b_pass": False,
             "valid_json_rate": 0.0, "cue_consistency_t1_t2": 0.0, "swap_direction_rate_t2_t3": 0.0,
             "grid_jaccard_median_independent": 0.0, "grid_jaccard_median_swap": 0.0,
             "effective_pairs_r_ge_0.5": 0}, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[gate3]", status)
        return 0

    from qwen_vl_utils import process_vision_info

    def ask(img: Image.Image) -> Tuple[Optional[dict], str, float]:
        t0 = time.time()
        messages = [{"role": "user", "content": [{"type": "image", "image": img},
                                                 {"type": "text", "text": PROMPT}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return parse_json(raw), raw, time.time() - t0

    import torch  # noqa: E402  (放在 transformers 之后避免显存分配顺序问题)

    recs: List[dict] = []
    done = 0
    if jsonl.is_file():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                recs.append(json.loads(line))
        done = len(recs)
        print(f"[gate3] 断点续跑：已完成 {done} 组")

    t_start = time.time()
    for gi in range(done, len(pairs)):
        p = pairs[gi]
        u, v = int(p["true_id"]), int(p["pred_id"])

        # S1
        s1u, s1v = pick_two(u), pick_two(v)
        # S2（与 S1 样本互斥）
        excl = {r["sample_id"] for r in s1u + s1v}
        s2u, s2v = pick_two(u, excl), pick_two(v, excl)

        try:
            img1 = make_puzzle(load_img(s1u[0]["rel_path"]), load_img(s1u[1]["rel_path"]),
                               load_img(s1v[0]["rel_path"]), load_img(s1v[1]["rel_path"]))
            img2 = make_puzzle(load_img(s2u[0]["rel_path"]), load_img(s2u[1]["rel_path"]),
                               load_img(s2v[0]["rel_path"]), load_img(s2v[1]["rel_path"]))
            img3 = make_puzzle(load_img(s2v[0]["rel_path"]), load_img(s2v[1]["rel_path"]),
                               load_img(s2u[0]["rel_path"]), load_img(s2u[1]["rel_path"]))
        except Exception as exc:  # noqa: BLE001
            print(f"[gate3] {gi} 拼图失败 {type(exc).__name__}: {exc}")
            continue

        j1, r1, t1 = ask(img1)
        j2, r2, t2 = ask(img2)
        j3, r3, t3 = ask(img3)

        rec = {"idx": gi, "u": u, "v": v, "pair_type": p.get("pair_type"),
               "t1": j1, "t2": j2, "t3": j3,
               "raw_len": [len(r1), len(r2), len(r3)], "sec": [round(t1, 2), round(t2, 2), round(t3, 2)]}
        recs.append(rec)
        with jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if gi < args.n_viz:
            img2.save(viz / f"pair_{gi:03d}_u{u}_v{v}.png")
        if (gi + 1) % 10 == 0:
            el = time.time() - t_start
            print(f"[gate3] {gi+1}/{len(pairs)} 组，{(gi+1-done)/max(el,1e-6)*60:.1f} 组/分钟", flush=True)

    # ---------- 统计 ----------
    def valid(r: dict) -> bool:
        return all(isinstance(r.get(k), dict) for k in ("t1", "t2", "t3"))

    n = len(recs)
    n_valid = sum(1 for r in recs if valid(r))
    r_json = n_valid / max(1, n)

    cue_same12 = [r for r in recs if valid(r) and r["t1"].get("cue_type") == r["t2"].get("cue_type")
                  and r["t1"].get("cue_type") not in ("uncertain", "insufficient_evidence")]
    cue_consistency = len(cue_same12) / max(1, n_valid)

    swap_ok = 0
    for r in recs:
        if not valid(r):
            continue
        a, b = r["t2"].get("cue_type"), r["t3"].get("cue_type")
        if a in ("uncertain", "insufficient_evidence") or b in ("uncertain", "insufficient_evidence"):
            continue
        if a == b:
            swap_ok += 1
    swap_rate = swap_ok / max(1, n_valid)

    jac_ind = [jaccard(r["t1"].get("grid_ids", []), r["t2"].get("grid_ids", [])) for r in recs if valid(r)]
    jac_swap = [jaccard(r["t2"].get("grid_ids", []), r["t3"].get("grid_ids", [])) for r in recs if valid(r)]
    med_ind = float(np.median(jac_ind)) if jac_ind else 0.0
    med_swap = float(np.median(jac_swap)) if jac_swap else 0.0

    r_cue = cue_consistency
    r_grid = 1.0 if med_ind >= 0.35 else med_ind / 0.35
    r_swap = 1.0 if swap_rate >= 0.8 else swap_rate / 0.8
    valid_pairs = sum(1 for i, r in enumerate(recs)
                      if valid(r) and r_json * r_cue * r_swap * r_grid >= 0.5)

    gate3a = bool(r_json >= 0.95 and cue_consistency >= 0.70 and swap_rate >= 0.80)
    gate3b = bool(med_ind >= 0.35 and med_swap >= 0.70 and valid_pairs >= 50)

    summary = {"status": status, "n_pairs": n, "valid_json_rate": round(r_json, 4),
               "cue_consistency_t1_t2": round(cue_consistency, 4),
               "swap_direction_rate_t2_t3": round(swap_rate, 4),
               "grid_jaccard_median_independent": round(med_ind, 4),
               "grid_jaccard_median_swap": round(med_swap, 4),
               "effective_pairs_r_ge_0.5": int(valid_pairs),
               "gate3a_pass": gate3a, "gate3b_pass": gate3b,
               "avg_sec_per_query": round(float(np.mean([s for r in recs for s in r.get("sec", [])])) if recs else 0, 2),
               "n_viz": len(list(viz.glob("*.png"))),
               "elapsed_min": round((time.time() - t_start) / 60, 1)}
    (out / "gate3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gate3] " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
