"""E11-1 真实 Visual Evidence Card 臂（AutoDL RTX 3090，冻结 Qwen，零训练）。

协议
    K=1（一层）：1 次调用 —— 5 个候选各 1 张卡（3 图/卡，共 15 图）→ 直接选 1..5
    K=2（两层）：第 1 次同上 → 取模型给出的前 2 名；第 2 次仅看这 2 个候选的
                 **全部 5 张支撑裁剪**（各 5 图，共 10 图）→ 终选
    K=3（三层）：第 2 次后再追加一次"确认或改判"（同 10 图 + 明确二选一）

产物（e11_1_pilot/ 下的 REAL 子目录，与 synthetic 严格分开）
    episodes_k{K}.jsonl / metrics_k{K}.json / summary_k{K}.txt
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG.parents[0]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from exp_017_agent.code import card_builder as cb  # noqa: E402

CFG = json.loads((PKG / "plans" / "budget_config.json").read_text(encoding="utf-8"))
MAX_NEW = int(CFG["decode"]["main_max_new_tokens"])
CU_BASE = float(CFG["cu_base"]["value_ms"])
MODEL = os.environ.get("EXP017_MODEL_PATH", "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct")

CHOICE_RE = re.compile(r'"choice"\s*:\s*(\d+)')
TOP2_RE = re.compile(r'"top2"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]')


def pil(blob: bytes) -> Image.Image:
    return Image.open(io.BytesIO(blob)).convert("RGB")


def load_bundle(root: Path):
    rows = [json.loads(l) for l in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    patches = np.load(root / "patches_subset.npy", mmap_mode="r")
    chars = json.loads((root / "class_char.json").read_text(encoding="utf-8"))
    return rows, patches, chars, root


def img(root: Path, row: int) -> np.ndarray:
    im = Image.open(root / "images" / f"{row}.png").convert("L").resize((224, 224), Image.BICUBIC)
    a = np.asarray(im, dtype=np.uint8)
    return np.repeat(a[:, :, None], 3, axis=2)


def candidate_card(root, patches, q_img, q_patch, rec, cand, ci, fit="primary"):
    """返回 [query_png, support_png, overlay_png] 的 PIL 列表。"""
    n_use = 5 if fit == "all5" else 1
    sup_img_rows = cand["support_rows"][:n_use]          # 图像按原始行号命名
    sup_patch_idx = cand["support_mapped"][:n_use]       # patch 按子集下标
    sup_imgs = [img(root, r) for r in sup_img_rows]
    sup_patch = [np.asarray(patches[r], dtype=np.float32) for r in sup_patch_idx]
    eid = "E" + f"{rec['qid']:08d}{ci:02d}".ljust(32, "0")
    r = cb.build_card(query_id=rec["qid"], candidate=cand["class"], evidence_id=eid,
                      query_img=q_img, support_imgs=sup_imgs, query_patches=q_patch,
                      support_patches=sup_patch,
                      scores={"a1_score": cand["prob"], "a1_margin": 0.0},
                      feature_version="dinov2_b14_full|cached", tool_version="e11_1")
    return None if r is None else [pil(r.query_png), pil(r.support_png), pil(r.overlay_png)]


def prompt_stage1(rec, chars):
    lines = ["你是甲骨文跨载体少样本识别助手。下列 5 个候选类别，每个附 3 张证据图：",
             "  第1张=查询局部裁剪，第2张=该类别支持样本局部裁剪，第3张=查询局部+匹配框（红框/十字）。",
             "请判断哪个候选最可能与该查询同类。", ""]
    for i, c in enumerate(rec["cands"], 1):
        lines.append(f"候选{i}: class_id={c['class']} 字={chars.get(str(c['class']), '?')} 基线概率={c['prob']}")
    lines += ["", "只输出 JSON：", '{"top2": [<第一名序号>, <第二名序号>], "choice": <1-5>, "confidence": <0-1>}']
    return "\n".join(lines)


def prompt_stage2(rec, chars, shortlist):
    lines = ["你是甲骨文跨载体少样本识别助手。下面是进入决选的 2 个候选，每个附 5 张支撑裁剪图。",
             "请判断查询样本更可能是哪一个。", ""]
    for k, ci in enumerate(shortlist, 1):
        c = rec["cands"][ci]
        lines.append(f"候选{k}: class_id={c['class']} 字={chars.get(str(c['class']), '?')} 基线概率={c['prob']}")
    lines += ["", "只输出 JSON：", '{"choice": <1-2>, "confidence": <0-1>}']
    return "\n".join(lines)


def call(model, processor, tok, torch, text, images, max_new):
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    t = processor.apply_chat_template([{"role": "user", "content": content}],
                                      tokenize=False, add_generation_prompt=True)
    t0 = time.perf_counter()
    if images:
        inputs = processor(text=[t], images=images, return_tensors="pt").to("cuda:0")
    else:
        inputs = tok(t, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    resp = tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return resp, (time.perf_counter() - t0) * 1000


def one_query(rec, root, patches, chars, model, processor, tok, torch, K,
              mode="visual", max_new=None):
    max_new = MAX_NEW if max_new is None else int(max_new)
    q_img = img(root, rec["row"])
    q_patch = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
    imgs1, t_build = [], 0.0
    if mode != "text":
        for ci, c in enumerate(rec["cands"]):
            t0 = time.perf_counter()
            trio = candidate_card(root, patches, q_img, q_patch, rec, c, ci, "primary")
            t_build += (time.perf_counter() - t0) * 1000
            if trio:
                imgs1.extend(trio[:1] if mode == "one-img" else trio)
    resp1, ms1 = call(model, processor, tok, torch, prompt_stage1(rec, chars), imgs1, max_new)
    m = CHOICE_RE.search(resp1)
    choice = int(m.group(1)) if m else 1
    choice = min(max(choice, 1), 5)
    t2 = TOP2_RE.search(resp1)
    shortlist = [int(t2.group(1)) - 1, int(t2.group(2)) - 1] if t2 else [choice - 1, 1 - (choice - 1)]
    shortlist = [min(max(s, 0), 4) for s in shortlist]
    calls, wall = 1, ms1 + t_build
    final_ci = choice - 1
    status = "OK" if m else "NO_JSON"

    if K >= 2:
        imgs2 = []
        for k, ci in enumerate(shortlist):
            trio = candidate_card(root, patches, q_img, q_patch, rec, rec["cands"][ci], ci, "all5")
            if trio:
                imgs2.extend(trio)
        resp2, ms2 = call(model, processor, tok, torch,
                          prompt_stage2(rec, chars, shortlist), imgs2, max_new)
        m2 = CHOICE_RE.search(resp2)
        pick = int(m2.group(1)) if m2 else 1
        pick = min(max(pick, 1), 2)
        final_ci = shortlist[pick - 1]
        calls += 1
        wall += ms2
        if not m2:
            status = "NO_JSON_STAGE2"
        if K >= 3:
            resp3, ms3 = call(model, processor, tok, torch,
                              prompt_stage2(rec, chars, shortlist) + "\n请确认或改判（仍为二选一）。",
                              imgs2, max_new)
            m3 = CHOICE_RE.search(resp3)
            if m3:
                pick3 = min(max(int(m3.group(1)), 1), 2)
                if pick3 != pick:
                    status = "SWITCHED_STAGE3"
                final_ci = shortlist[pick3 - 1]
            calls += 1
            wall += ms3

    pred = int(rec["cands"][final_ci]["class"])
    return {
        "qid": rec["qid"], "fold": rec["fold"], "label": rec["label"],
        "in_sub": rec["in_sub"], "source": rec["source"],
        "pred_class": pred, "c3_top1": rec["c3_top1"], "cv_a1_pred": rec["cv_a1_pred"],
        "correct": pred == rec["label"],
        "c3_correct": rec["c3_top1"] == rec["label"],
        "cv_a1_correct": rec["cv_a1_pred"] == rec["label"],
        "n_model_calls": calls, "wall_ms": round(wall, 1),
        "card_build_ms": round(t_build, 1), "status": status,
        "choice": choice, "final_ci": final_ci,
    }


def metrics(eps, K):
    n = len(eps)
    acc = sum(e["correct"] for e in eps) / n
    c3 = sum(e["c3_correct"] for e in eps) / n
    cv = sum(e["cv_a1_correct"] for e in eps) / n
    total_ms = sum(e["wall_ms"] for e in eps)
    cu = total_ms / CU_BASE
    cu_q = cu / n
    resc = sum(1 for e in eps if e["correct"] and not e["cv_a1_correct"])
    dmg = sum(1 for e in eps if not e["correct"] and e["cv_a1_correct"])
    calls = sum(e["n_model_calls"] for e in eps) / n
    return {
        "K": K, "n": n, "is_synthetic": False,
        "n_model_calls_per_query": round(calls, 3),
        "accuracy": round(acc, 4),
        "c3_baseline": round(c3, 4), "cv_a1_baseline": round(cv, 4),
        "delta_vs_c3_pp": round((acc - c3) * 100, 2),
        "delta_vs_cv_a1_pp": round((acc - cv) * 100, 2),
        "rescued_vs_cv_a1": resc, "damaged_vs_cv_a1": dmg, "net_vs_cv_a1": resc - dmg,
        "fallback_rate": round(sum(e["status"] != "OK" for e in eps) / n, 4),
        "total_wall_ms": round(total_ms, 1),
        "cu_total": round(cu, 1), "cu_per_query": round(cu_q, 1),
        "pp_per_1000CU_vs_cv_a1": round((acc - cv) * 100 / (cu_q / 1000), 4) if cu_q else None,
        "cost_per_rescue_ms": round(total_ms / resc, 1) if resc else None,
        "per_fold": {f: {"n": sum(1 for e in eps if e["fold"] == f),
                         "acc": round(sum(e["correct"] for e in eps if e["fold"] == f) /
                                      max(1, sum(1 for e in eps if e["fold"] == f)), 4)}
                     for f in sorted({e["fold"] for e in eps})},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--K", type=int, default=1)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--sub-only", action="store_true")
    ap.add_argument("--outdir", default=str(PKG / "e11_1_pilot" / "real"))
    ap.add_argument("--mode", choices=["visual", "text", "one-img"], default="visual")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ckpt-every", type=int, default=50)
    args = ap.parse_args(argv)

    root = Path(args.bundle)
    rows, patches, chars, root = load_bundle(root)
    if args.sub_only:
        rows = [r for r in rows if r["in_sub"]]
    rows = rows[: args.n]
    print(f"[data] queries={len(rows)} K={args.K} sub_only={args.sub_only}")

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
    print("[model] loaded")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"K{args.K}_{args.mode}" + (f"_{args.max_new_tokens}tok" if args.max_new_tokens else "")
    ep_path = outdir / f"episodes_{tag}.jsonl"
    done = set()
    eps = []
    if ep_path.exists():
        for line in ep_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                eps.append(e)
                done.add(e["qid"])
        print(f"[resume] {len(done)} done from {ep_path.name}")
    fh = ep_path.open("a", encoding="utf-8")
    t0 = time.perf_counter()
    for i, rec in enumerate(rows, 1):
        if rec["qid"] in done:
            continue
        try:
            eps.append(one_query(rec, root, patches, chars, model, processor, tok, torch, args.K,
                                 mode=args.mode, max_new=args.max_new_tokens))
        except Exception as exc:
            eps.append({"qid": rec["qid"], "fold": rec["fold"], "label": rec["label"],
                        "in_sub": rec["in_sub"], "source": rec["source"],
                        "pred_class": rec["c3_top1"], "c3_top1": rec["c3_top1"],
                        "cv_a1_pred": rec["cv_a1_pred"], "correct": rec["c3_top1"] == rec["label"],
                        "c3_correct": rec["c3_top1"] == rec["label"],
                        "cv_a1_correct": rec["cv_a1_pred"] == rec["label"],
                        "n_model_calls": 0, "wall_ms": 0.0, "card_build_ms": 0.0,
                        "status": f"ERROR:{type(exc).__name__}", "choice": None, "final_ci": None})
        fh.write(json.dumps(eps[-1], ensure_ascii=False) + "\n")
        if len(eps) % args.ckpt_every == 0:
            fh.flush()
        if i % 50 == 0:
            el = time.perf_counter() - t0
            print(f"  {i}/{len(rows)} | {el:.0f}s | eta {el/i*(len(rows)-i):.0f}s", flush=True)
    fh.close()

    m = metrics(eps, args.K)
    m["tag"] = tag
    m["mode"] = args.mode
    m["max_new_tokens"] = int(args.max_new_tokens or MAX_NEW)
    (outdir / f"metrics_{tag}.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
