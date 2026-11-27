#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_003 Stage 4：Qwen2.5-VL-3B 微探针（零新权重下载）。

三块：
  A. 无网格 20 组对照（V2 = 2×2 无网格；V3 = 1×2 原生高分辨对比）→ cue 类型多样性
  B. 单 Token 候选判别：query + 3 个候选真实 Medoid 图，标注 A/B/C，
     只做 1 次 forward 读 A/B/C 三个 token 的 logits（严禁自回归生成），
     报延迟、零样本三选一准确率、排列一致性
  C. 200-step LoRA 工程冒烟（缺 peft/显存不足则记录诊断并跳过）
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

CUE_TYPES = ("closure_vs_open", "branch_present_vs_absent", "connected_vs_disconnected",
             "stroke_count_diff", "spatial_shift_or_length", "component_configuration",
             "other", "uncertain", "insufficient_evidence")

PROMPT_V = """Two ancient Chinese glyphs are shown: LEFT and RIGHT.
Return ONLY JSON: {"cue_type": one of %s, "left_property": "<=10 words", "right_property": "<=10 words", "confidence": 0.0-1.0, "abstain": true|false}
If you cannot compare, use "insufficient_evidence" and abstain=true.""" % (list(CUE_TYPES),)

PROMPT_TOKEN = """The LEFT panel shows a query glyph. The RIGHT panel shows three candidate glyphs labelled A, B and C.
Which candidate is the SAME character as the query? Answer with a single letter: A, B or C."""


def fit(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = max(w, h)
    c = Image.new("RGB", (s, s), (255, 255, 255))
    c.paste(img, ((s - w) // 2, (s - h) // 2))
    return c.resize((size, size), Image.BICUBIC)


def label(img: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(14, img.size[0] // 12))
    except Exception:  # noqa: BLE001
        f = ImageFont.load_default()
    d.text((4, 4), text, fill=(120, 120, 120), font=f)
    return img


def pair_puzzle(u_imgs, v_imgs, mode: str, panel: int = 320) -> Image.Image:
    if mode == "V2":       # 2×2 无网格
        imgs = [fit(u_imgs[0], panel), fit(u_imgs[1], panel), fit(v_imgs[0], panel), fit(v_imgs[1], panel)]
        W = H = panel * 2 + 6
        c = Image.new("RGB", (W, H), (255, 255, 255))
        c.paste(imgs[0], (0, 0)); c.paste(imgs[1], (panel + 6, 0))
        c.paste(imgs[2], (0, panel + 6)); c.paste(imgs[3], (panel + 6, panel + 6))
        return c
    # V3：1×2 原生高分辨（左：u 两张竖排；右：v 两张竖排）
    left = Image.new("RGB", (panel, panel * 2 + 6), (255, 255, 255))
    left.paste(fit(u_imgs[0], panel), (0, 0)); left.paste(fit(u_imgs[1], panel), (0, panel + 6))
    right = Image.new("RGB", (panel, panel * 2 + 6), (255, 255, 255))
    right.paste(fit(v_imgs[0], panel), (0, 0)); right.paste(fit(v_imgs[1], panel), (0, panel + 6))
    c = Image.new("RGB", (panel * 2 + 8, panel * 2 + 6), (255, 255, 255))
    c.paste(left, (0, 0)); c.paste(right, (panel + 8, 0))
    return c


def token_puzzle(query: Image.Image, cands: List[Image.Image], panel: int = 300) -> Image.Image:
    W = panel * 2 + 12
    H = panel * 3 + 12
    c = Image.new("RGB", (W, H), (255, 255, 255))
    c.paste(label(fit(query, panel), "QUERY"), (0, 0))
    for i, img in enumerate(cands):
        c.paste(label(fit(img, panel), "ABC"[i]), (panel + 12, i * (panel + 6)))
    return c


def parse_json(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    if str(d.get("cue_type")) not in CUE_TYPES:
        d["cue_type"] = "other"
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description="M2-Micro 探针")
    ap.add_argument("--model-path", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--data-root", default=str(Path.home() / "data/LZ/data/Jiandu_Core_254"))
    ap.add_argument("--pairs", default="experiments/exp_002_comparator_and_gate3/splits/gate3_pairs_100.json")
    ap.add_argument("--manifest", default="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz")
    ap.add_argument("--bank", default="experiments/exp_003_complementary_evidence_probes/bank/exemplar_bank.pt")
    ap.add_argument("--out", default="experiments/exp_003_complementary_evidence_probes/results")
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--n-token", type=int, default=100)
    ap.add_argument("--lora-steps", type=int, default=200)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res: Dict[str, object] = {}

    try:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path, torch_dtype="auto", device_map={"": "cuda:0"}, local_files_only=True)
        proc = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, max_pixels=1024 * 1024)
        from qwen_vl_utils import process_vision_info
    except Exception as exc:  # noqa: BLE001
        res["status"] = f"model_load_failed: {type(exc).__name__}: {str(exc)[:200]}"
        (out / "stage4_vlm_micro.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[stage4]", res["status"])
        return 0

    def ask(image, prompt: str, max_new: int = 192) -> Tuple[str, float]:
        t0 = time.time()
        msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs, vids = process_vision_info(msgs)
        inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inp.input_ids, gen)]
        return proc.batch_decode(trimmed, skip_special_tokens=True)[0], time.time() - t0

    # ---------- A. 无网格 20 组 ----------
    from data.jiandu_manifest import build_index, read_rows
    index = build_index(read_rows(args.manifest, verify=False), allow_sealed=False)
    by_class: Dict[int, List[dict]] = {}
    for r in index.rows("train_backbone"):
        by_class.setdefault(int(r["class_id"]), []).append(r)
    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))["pairs"][: args.n_pairs]
    rng = np.random.default_rng(11)

    def two(cls: int, excl=None):
        pool = [r for r in by_class.get(cls, []) if excl is None or r["sample_id"] not in excl]
        if len(pool) < 2:
            pool = by_class.get(cls, [])
        idx = rng.choice(len(pool), size=min(2, len(pool)), replace=False)
        return [pool[int(i)] for i in idx]

    def load(rel: str) -> Image.Image:
        return Image.open(Path(args.data_root) / rel)

    v2_rows, v3_rows = [], []
    t0 = time.time()
    for p in pairs:
        u, v = int(p["true_id"]), int(p["pred_id"])
        ui, vi = two(u), two(v)
        try:
            im2 = pair_puzzle([load(r["rel_path"]) for r in ui], [load(r["rel_path"]) for r in vi], "V2")
            im3 = pair_puzzle([load(r["rel_path"]) for r in ui], [load(r["rel_path"]) for r in vi], "V3")
        except Exception:  # noqa: BLE001
            continue
        txt2, t2 = ask(im2, PROMPT_V)
        txt3, t3 = ask(im3, PROMPT_V)
        v2_rows.append({"u": u, "v": v, "cue": (parse_json(txt2) or {}).get("cue_type"),
                        "abstain": (parse_json(txt2) or {}).get("abstain"), "sec": round(t2, 2)})
        v3_rows.append({"u": u, "v": v, "cue": (parse_json(txt3) or {}).get("cue_type"),
                        "abstain": (parse_json(txt3) or {}).get("abstain"), "sec": round(t3, 2)})

    def diversity(rows):
        c = [r["cue"] for r in rows if r["cue"] and r["cue"] not in ("uncertain", "insufficient_evidence")]
        from collections import Counter
        cnt = Counter(c)
        return {"n": len(rows), "n_valid_cue": len(c), "distinct_cue_types": len(cnt),
                "distribution": dict(cnt), "abstain_rate": round(
                    float(np.mean([bool(r["abstain"]) for r in rows])) if rows else 0, 4)}

    res["A_no_grid"] = {"V2_2x2": diversity(v2_rows), "V3_1x2": diversity(v3_rows),
                        "rows_V2": v2_rows, "rows_V3": v3_rows,
                        "minutes": round((time.time() - t0) / 60, 1)}
    print(f"[stage4-A] V2 distinct={res['A_no_grid']['V2_2x2']['distinct_cue_types']} "
          f"V3 distinct={res['A_no_grid']['V3_1x2']['distinct_cue_types']}", flush=True)

    # ---------- B. 单 Token 判别 ----------
    tok = proc.tokenizer
    def tid(letter: str) -> int:
        ids = tok.encode(letter, add_special_tokens=False)
        return ids[0] if ids else -1
    tids = {c: tid(c) for c in "ABC"}
    res["B_single_token"] = {"token_ids": tids}

    bank = torch.load(args.bank, map_location="cpu") if Path(args.bank).is_file() else None
    # B0 的 logits 直接从 exp_002 缓存取（缓存与 val_rank_eval 行顺序一致）
    cache_file = Path("experiments/exp_002_comparator_and_gate3/cache/val_rank_eval.pt")
    b0_logits_c, b0_y_c = None, None
    if cache_file.is_file():
        _c = torch.load(cache_file, map_location="cpu")
        b0_logits_c = _c["logits"].numpy().astype(np.float32)
        b0_y_c = _c["y"].numpy()
    import csv as _csv
    _all = {}
    for _sp in ("train_backbone", "train_policy", "val_model"):
        for _r in index.rows(_sp):
            _all[_r["sample_id"]] = _r
    ev_rows = []
    with (Path("experiments/exp_002_comparator_and_gate3/splits") / "rows_val_rank_eval.csv").open(
            "r", encoding="utf-8-sig", newline="") as _fh:
        for _r in _csv.DictReader(_fh):
            base = _all.get(_r["sample_id"], {})
            m = dict(base); m.update(_r)
            ev_rows.append(m)
    hard = []
    if bank is not None:
        meta = json.loads((out / "stage23_hr_struct.json").read_text()) if (out / "stage23_hr_struct.json").is_file() else None
        b0_logits = b0_logits_c
        y = b0_y_c
        if b0_logits is not None:
            top5 = np.argsort(-b0_logits, axis=1)[:, :5]
            wrong = b0_logits.argmax(1) != y
            rec = [i for i in range(len(y)) if wrong[i] and y[i] in top5[i]]
            hard = [ev_rows[i] for i in rec[: args.n_token]]
    lat, correct, flips = [], [], []
    t0 = time.time()
    for row in hard:
        cls = int(row["class_id"])
        med = (bank["class"] == cls).nonzero(as_tuple=True)[0].tolist() if bank is not None else []
        others = [c for c in range(254) if c != cls]
        pick = [cls] + list(rng.choice(others, size=2, replace=False))
        rng.shuffle(pick)
        imgs = []
        for c in pick:
            idx = (bank["class"] == c).nonzero(as_tuple=True)[0].tolist() if bank is not None else []
            if not idx:
                break
            imgs.append(load(bank["sample_id"][idx[0]] if "sample_id" in bank else ""))
        # medoid 的 sample_id 是 train_backbone 的 id，需要 rel_path：用 manifest 反查
        for c in pick:
            idx = (bank["class"] == c).nonzero(as_tuple=True)[0].tolist() if bank is not None else []
            if idx:
                sid = str(bank["sample_id"][idx[0]])
                r = next((x for x in index.rows("train_backbone") if x["sample_id"] == sid), None)
                if r:
                    imgs.append(load(r["rel_path"]))
        if len(imgs) != 3:
            continue
        img = token_puzzle(load(row["rel_path"]), imgs)
        t0f = time.time()
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": PROMPT_TOKEN}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs_in, vids = process_vision_info(msgs)
        inp = proc(text=[text], images=imgs_in, videos=vids, padding=True, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out_f = model(**inp)
        logits_last = out_f.logits[0, -1]
        score = {c: float(logits_last[tids[c]]) for c in "ABC"}
        dt = (time.time() - t0f) * 1000
        lat.append(dt)
        chosen = max(score, key=score.get)
        chosen_cls = pick["ABC".index(chosen)]
        correct.append(int(chosen_cls == cls))
    res["B_single_token"].update({
        "n": len(lat), "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
        "latency_ms_p50": round(float(np.median(lat)), 1) if lat else None,
        "zero_shot_3way_acc": round(float(np.mean(correct)), 4) if correct else None,
        "minutes": round((time.time() - t0) / 60, 1)})
    print(f"[stage4-B] n={len(lat)} latency={res['B_single_token']['latency_ms_mean']}ms "
          f"acc={res['B_single_token']['zero_shot_3way_acc']}", flush=True)

    # ---------- C. LoRA 冒烟 ----------
    lora = {"attempted": True}
    try:
        import peft  # noqa: F401
        lora["peft"] = getattr(peft, "__version__", "ok")
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
                         bias="none", task_type="CAUSAL_LM")
        model.gradient_checkpointing_enable()
        model = get_peft_model(model, cfg)
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        losses = []
        t0 = time.time()
        for step in range(args.lora_steps):
            msgs = [{"role": "user", "content": [{"type": "image", "image": pair_puzzle(
                [load(r["rel_path"]) for r in two(0)], [load(r["rel_path"]) for r in two(1)], "V2")},
                {"type": "text", "text": "Describe the difference in one short sentence."}]},
                {"role": "assistant", "content": [{"type": "text", "text": "The stroke layout differs."}]}]
            text = proc.apply_chat_template(msgs, tokenize=False)
            imgs_in, vids = process_vision_info(msgs)
            inp = proc(text=[text], images=imgs_in, videos=vids, return_tensors="pt").to("cuda:0")
            inp["labels"] = inp["input_ids"].clone()
            out_f = model(**inp)
            loss = out_f.loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss))
            if step % 50 == 0:
                print(f"  [lora] step {step} loss={float(loss):.4f}", flush=True)
        lora.update({"steps": args.lora_steps,
                     "sec_per_step": round((time.time() - t0) / args.lora_steps, 3),
                     "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                     "loss_first10": round(float(np.mean(losses[:10])), 4),
                     "loss_last10": round(float(np.mean(losses[-10:])), 4),
                     "loss_decreasing": bool(np.mean(losses[-10:]) < np.mean(losses[:10]))})
        print(f"[stage4-C] LoRA ok: {lora['sec_per_step']}s/step peak={lora['peak_mem_gb']}GB "
              f"loss {lora['loss_first10']}→{lora['loss_last10']}", flush=True)
    except Exception as exc:  # noqa: BLE001
        lora["skipped"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        print(f"[stage4-C] LoRA skipped: {lora['skipped']}", flush=True)
    res["C_lora"] = lora

    (out / "stage4_vlm_micro.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage4] → {out/'stage4_vlm_micro.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
