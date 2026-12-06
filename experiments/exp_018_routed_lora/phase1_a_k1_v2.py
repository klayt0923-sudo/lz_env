"""Phase 1 · 脚本 A —— 新版 8×8 墨水卡上的冻结 Qwen K1 基线（300 题，约 6 min GPU）。

与 `exp_017/preflight/run_e11_1_visual.py` 的差异：
    · 用 `cards_v2.build_card_v2`（墨水掩码 + 8×8 区域）生成证据卡
    · **强制落盘 `raw_model_response` 与 `prompt_hash`**（修 F-9）

用法：
    python phase1_a_k1_v2.py --bundle <dir> --n 300 --outdir <dir>
    python phase1_a_k1_v2.py --selftest          # 无 GPU：只验证 prompt/卡/哈希
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from cards_v2 import build_card_v2  # noqa: E402

MODEL = os.environ.get("EXP017_MODEL_PATH", "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct")
MAX_NEW = 64
CU_BASE_MS = 1.6471
CHOICE_RE = re.compile(r'"choice"\s*:\s*(\d+)')


def png_to_img(b: bytes) -> Image.Image:
    import io
    return Image.open(io.BytesIO(b)).convert("RGB")


def load_bundle(root: Path):
    rows = [json.loads(l) for l in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    patches = np.load(root / "patches_subset.npy", mmap_mode="r")
    chars = json.loads((root / "class_char.json").read_text(encoding="utf-8"))
    return rows, patches, chars


def gray(root: Path, row: int) -> np.ndarray:
    im = Image.open(root / "images" / f"{row}.png").convert("L").resize((224, 224), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def build_prompt(rec: dict, chars: dict) -> str:
    lines = ["你是甲骨文跨载体少样本识别助手。下列 5 个候选类别，每个附 3 张证据图：",
             "  第1张=查询局部，第2张=该类别支持样本局部，第3张=查询局部+匹配十字。",
             "请判断哪个候选最可能与该查询同类。", ""]
    for i, c in enumerate(rec["cands"], 1):
        lines.append(f"候选{i}: class_id={c['class']} 字={chars.get(str(c['class']), '?')} 基线概率={c['prob']}")
    lines += ["", "只输出 JSON：", '{"choice": <1-5>, "confidence": <0-1>}']
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--sub-only", action="store_true", default=True)
    ap.add_argument("--outdir", default=str(HERE / "phase1_runs"))
    ap.add_argument("--tag", default="A_k1_cards_v2")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if not args.bundle:
        raise SystemExit("--bundle required (unless --selftest with --bundle)")

    root = Path(args.bundle)
    rows, patches, chars = load_bundle(root)
    rows = [r for r in rows if r["in_sub"]][: args.n]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- 先做 CPU 自检：卡 + prompt + hash ----
    rec0 = rows[0]
    q = gray(root, rec0["row"])
    qp = np.asarray(patches[rec0["row_mapped"]], dtype=np.float32)
    sup = [gray(root, r) for r in rec0["cands"][0]["support_rows"][:1]]
    sp = [np.asarray(patches[r], dtype=np.float32) for r in rec0["cands"][0]["support_mapped"][:1]]
    card = build_card_v2(query_img=q, support_imgs=sup, query_patches=qp, support_patches=sp)
    prompt0 = build_prompt(rec0, chars)
    info = {
        "n_queries": len(rows),
        "card_ok": card is not None,
        "card_q_ink": None if card is None else card["q_ink"],
        "card_s_ink": None if card is None else card["s_ink"],
        "prompt_sha256": hashlib.sha256(prompt0.encode()).hexdigest(),
        "prompt_head": prompt0.splitlines()[:6],
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.selftest:
        (outdir / f"selftest_{args.tag}.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("[selftest] OK (no model loaded)")
        return 0

    # ---- GPU 推理 ----
    import torch
    from transformers import AutoTokenizer
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as M, Qwen2_5_VLProcessor as P
    except Exception:
        from transformers import AutoModelForVision2Seq as M, AutoProcessor as P

    processor = P.from_pretrained(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = M.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda:0",
                              local_files_only=True).eval()

    ep_path = outdir / f"episodes_{args.tag}.jsonl"
    fh = ep_path.open("w", encoding="utf-8")
    eps = []
    t0 = time.perf_counter()
    for i, rec in enumerate(rows, 1):
        q = gray(root, rec["row"])
        qp = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        imgs = []
        for cand in rec["cands"]:
            sup = [gray(root, r) for r in cand["support_rows"][:1]]
            sp = [np.asarray(patches[r], dtype=np.float32) for r in cand["support_mapped"][:1]]
            c = build_card_v2(query_img=q, support_imgs=sup, query_patches=qp, support_patches=sp)
            if c:
                imgs += [png_to_img(c["query_png"]), png_to_img(c["support_png"]), png_to_img(c["overlay_png"])]
        prompt = build_prompt(rec, chars)
        phash = hashlib.sha256(prompt.encode()).hexdigest()
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
        text = processor.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=imgs, return_tensors="pt").to("cuda:0")
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
        raw = tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        wall = (time.perf_counter() - t1) * 1000
        m = CHOICE_RE.search(raw)
        choice = min(max(int(m.group(1)), 1), 5) if m else None
        pred = int(rec["cands"][choice - 1]["class"]) if choice else int(rec["c3_top1"])
        e = {"qid": rec["qid"], "fold": rec["fold"], "label": rec["label"],
             "pred_class": pred, "choice": choice, "status": "OK" if m else "NO_JSON",
             "correct": pred == rec["label"], "c3_correct": rec["c3_top1"] == rec["label"],
             "cv_a1_correct": rec["cv_a1_pred"] == rec["label"],
             "n_model_calls": 1, "wall_ms": round(wall, 1),
             "raw_model_response": raw,           # F-9 修复
             "prompt_hash": phash,                # F-9 修复
             "visual_tokens": int(inputs["image_grid_thw"].prod(dim=1).sum()) // 4
                              if "image_grid_thw" in inputs else None}
        eps.append(e)
        fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        if i % 25 == 0:
            el = time.perf_counter() - t0
            print(f"  {i}/{len(rows)} {el:.0f}s eta {el/i*(len(rows)-i):.0f}s", flush=True)
    fh.close()

    n = len(eps)
    acc = sum(e["correct"] for e in eps) / n
    cv = sum(e["cv_a1_correct"] for e in eps) / n
    c3 = sum(e["c3_correct"] for e in eps) / n
    cu = sum(e["wall_ms"] for e in eps) / CU_BASE_MS / n
    m = {"tag": args.tag, "n": n, "is_synthetic": False, "accuracy": round(acc, 4),
         "c3_baseline": round(c3, 4), "cv_a1_baseline": round(cv, 4),
         "delta_vs_cv_a1_pp": round((acc - cv) * 100, 2),
         "fallback_rate": round(sum(e["status"] != "OK" for e in eps) / n, 4),
         "cu_per_query": round(cu, 1), "cards": "v2 (ink-masked, 8x8 region, 84px, 9 tok/img)"}
    (outdir / f"metrics_{args.tag}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
