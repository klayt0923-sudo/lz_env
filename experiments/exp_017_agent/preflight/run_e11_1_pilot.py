"""E11-1 Pilot 直跑骨架（真实数据接口已就位；当前**无真实 bundle**）。

运行模式
    --dry-run-synthetic   用合成 episode 跑通全链路（**不产生任何科学结论**，产物标 SYNTHETIC）
    --mode text --bundle  需要 bundle：每条查询的候选集 + C3 概率 + 标签（+ 可选卡片 PNG）
    --mode visual --bundle  同上，且需要每候选 3 张 PNG

设计约束（来自放行令）
    · 冻结 Qwen，eval + no_grad，`max_new_tokens` 由 `budget_config.json` 决定（64）
    · 不做全量 9,331；只跑 `--n` 指定的 dev OOF 子集
    · 零访问封存区：bundle 由 lab-3090 依据**非封存**清单生成，脚本不解析任何封存路径

产物（e11_1_pilot/）
    episodes.jsonl / metrics.json / summary.txt
    （synthetic 模式额外写 `SYNTHETIC_ONLY` 标记文件，且 `metrics.json` 的 `is_synthetic=true`）
"""

from __future__ import annotations

import argparse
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
OUTDIR = PKG / "e11_1_pilot"
sys.path.insert(0, str(PKG.parents[0]))

BUDGET_CONFIG = PKG / "plans" / "budget_config.json"
DEFAULT_MODEL = os.environ.get("EXP017_MODEL_PATH", "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct")

JSON_RE = re.compile(r'\{[^{}]*"choice"\s*:\s*(\d+)[^{}]*\}', re.S)


# --------------------------------------------------------------------------
# 数据装载
# --------------------------------------------------------------------------
def load_budget() -> dict:
    cfg = json.loads(BUDGET_CONFIG.read_text(encoding="utf-8"))
    return {
        "max_new_tokens": int(cfg["decode"]["main_max_new_tokens"]),
        "k_tiers": list(cfg["k_tiers"]["all"]),
        "cu_base_ms": float(cfg["cu_base"]["value_ms"]),
    }


def load_bundle(path: Path) -> list[dict]:
    """bundle = jsonl，每行：
    {"qid": int, "fold": str, "label": int, "cands": [[cid, prob], ...],
     "cards": [[png_path_x3], ...]  (visual 模式必需)}
    """
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_synthetic(n: int, seed: int = 42) -> list[dict]:
    import random

    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = rng.randrange(118)
        cands = [label] + [rng.randrange(118) for _ in range(4)]
        rng.shuffle(cands)
        probs = sorted((rng.random() for _ in range(5)), reverse=True)
        rows.append({
            "qid": i, "fold": "X", "label": label,
            "cands": [[c, round(p, 4)] for c, p in zip(cands, probs)],
            "cards": None, "synthetic": True,
        })
    return rows


# --------------------------------------------------------------------------
# 提示与解析
# --------------------------------------------------------------------------
def build_prompt(row: dict, mode: str) -> str:
    lines = ["你是甲骨文/简牍跨载体少样本识别助手。",
             "下面给出一个查询样本的 Top-5 候选类别（按基线模型概率降序），请判断哪个候选最可能正确。"]
    for i, (cid, p) in enumerate(row["cands"], 1):
        lines.append(f"{i}. class_id={cid}  prob={p}")
    if mode == "visual" and row.get("cards"):
        lines.append("每个候选附 3 张证据图（查询局部 / 支持局部 / 叠加框）。")
    lines += [
        "只输出 JSON，不要解释：",
        '{"choice": <1-5 的整数>, "confidence": <0-1 的小数>}',
    ]
    return "\n".join(lines)


def parse_choice(text: str, n_cands: int) -> tuple[int | None, float | None, str]:
    m = JSON_RE.search(text or "")
    if not m:
        return None, None, "NO_JSON"
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, None, "BAD_JSON"
    try:
        c = int(obj.get("choice"))
    except Exception:
        return None, None, "BAD_CHOICE_TYPE"
    if not (1 <= c <= n_cands):
        return None, None, "CHOICE_OUT_OF_RANGE"
    conf = obj.get("confidence")
    try:
        conf = float(conf)
        conf = min(max(conf, 0.0), 1.0)
    except Exception:
        conf = None
    return c, conf, "OK"


# --------------------------------------------------------------------------
# 单查询
# --------------------------------------------------------------------------
def run_query(row: dict, mode: str, model, processor, tokenizer, max_new_tokens: int,
              torch) -> dict:
    import numpy as np
    from PIL import Image

    prompt = build_prompt(row, mode)
    t0 = time.perf_counter()
    images = []
    if mode == "visual" and row.get("cards"):
        for trio in row["cards"]:
            for p in trio:
                images.append(Image.open(p).convert("RGB"))
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    if images:
        inputs = processor(text=[text], images=images, return_tensors="pt").to("cuda:0")
    else:
        inputs = tokenizer(text, return_tensors="pt").to("cuda:0")

    n_vis = 0
    grid = inputs.get("image_grid_thw")
    if grid is not None:
        merge = int(getattr(processor.image_processor, "merge_size", 2))
        n_vis = int(sum(int(t) * int(h) * int(w) for t, h, w in grid.tolist()) // (merge ** 2))

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    resp = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
    wall_ms = (time.perf_counter() - t0) * 1000

    choice, conf, status = parse_choice(resp, len(row["cands"]))
    pred_class = row["cands"][choice - 1][0] if choice else row["cands"][0][0]
    fallback = choice is None
    return {
        "qid": row["qid"], "fold": row["fold"], "label": row["label"],
        "choice": choice, "pred_class": int(pred_class),
        "baseline_class": int(row["cands"][0][0]),
        "correct": int(pred_class) == int(row["label"]),
        "baseline_correct": int(row["cands"][0][0]) == int(row["label"]),
        "confidence": conf, "status": status, "fallback_cv": fallback,
        "n_model_calls": 1, "visual_tokens": n_vis, "wall_ms": round(wall_ms, 2),
        "raw": resp[:400],
    }


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def compute_metrics(eps: list[dict], cu_base_ms: float, cfg: dict) -> dict:
    import numpy as np

    n = len(eps)
    acc = sum(e["correct"] for e in eps) / n
    base_acc = sum(e["baseline_correct"] for e in eps) / n
    rescued = sum(1 for e in eps if e["correct"] and not e["baseline_correct"])
    damaged = sum(1 for e in eps if not e["correct"] and e["baseline_correct"])
    total_ms = sum(e["wall_ms"] for e in eps)
    cu_total = total_ms / cu_base_ms
    cu_per_q = cu_total / n
    d_pp = (acc - base_acc) * 100

    per_fold = {}
    for f in sorted({e["fold"] for e in eps}):
        sub = [e for e in eps if e["fold"] == f]
        per_fold[f] = {
            "n": len(sub),
            "acc": round(sum(e["correct"] for e in sub) / len(sub), 4),
            "baseline_acc": round(sum(e["baseline_correct"] for e in sub) / len(sub), 4),
        }

    # Risk–Coverage：按 confidence 降序（缺失 confidence 的排最后）
    order = sorted(range(n), key=lambda i: -(eps[i]["confidence"] if eps[i]["confidence"] is not None else -1))
    rc = []
    for k in range(1, n + 1):
        idx = order[:k]
        cov = k / n
        risk = 1.0 - sum(eps[i]["correct"] for i in idx) / k
        rc.append({"coverage": round(cov, 4), "risk": round(risk, 4)})

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "baseline_accuracy": round(base_acc, 4),
        "delta_pp": round(d_pp, 2),
        "rescued": rescued,
        "damaged": damaged,
        "net": rescued - damaged,
        "fallback_rate": round(sum(e["fallback_cv"] for e in eps) / n, 4),
        "n_model_calls_total": sum(e["n_model_calls"] for e in eps),
        "calls_per_query": round(sum(e["n_model_calls"] for e in eps) / n, 3),
        "total_wall_ms": round(total_ms, 1),
        "cu_total": round(cu_total, 1),
        "cu_per_query": round(cu_per_q, 1),
        "pp_per_1000CU": round(d_pp / (cu_per_q / 1000), 6) if cu_per_q else None,
        "cost_per_rescue_ms": round(total_ms / rescued, 1) if rescued else None,
        "per_fold": per_fold,
        "risk_coverage": rc[:: max(1, n // 50)],
        "pareto_point": {"cu_per_query": round(cu_per_q, 1), "accuracy": round(acc, 4)},
        "k_tiers": cfg["k_tiers"],
        "max_new_tokens": cfg["max_new_tokens"],
        "cu_base_ms": cu_base_ms,
    }


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["text", "visual"], default="text")
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--dry-run-synthetic", action="store_true")
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args(argv)

    cfg = load_budget()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    synthetic = args.dry_run_synthetic or args.bundle is None

    if synthetic:
        rows = make_synthetic(args.n)
        print(f"[SYNTHETIC] n={len(rows)} —— 仅验证链路，不产生科学结论")
    else:
        rows = load_bundle(Path(args.bundle))[: args.n]
        print(f"[REAL] bundle={args.bundle} n={len(rows)}")

    import torch
    from transformers import AutoTokenizer

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as M, Qwen2_5_VLProcessor as P
    except Exception:
        from transformers import AutoModelForVision2Seq as M, AutoProcessor as P

    t0 = time.perf_counter()
    processor = P.from_pretrained(args.model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = M.from_pretrained(args.model_path, torch_dtype=torch.float16,
                              device_map="cuda:0", local_files_only=True).eval()
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    eps = []
    for i, row in enumerate(rows, 1):
        try:
            eps.append(run_query(row, args.mode, model, processor, tokenizer,
                                 cfg["max_new_tokens"], torch))
        except Exception as exc:
            eps.append({"qid": row.get("qid", i), "fold": row.get("fold", "?"),
                        "label": row["label"], "choice": None, "pred_class": None,
                        "baseline_class": row["cands"][0][0], "correct": False,
                        "baseline_correct": row["cands"][0][0] == row["label"],
                        "confidence": None, "status": f"ERROR:{type(exc).__name__}",
                        "fallback_cv": True, "n_model_calls": 1, "visual_tokens": 0,
                        "wall_ms": 0.0, "raw": str(exc)[:200]})
        if i % 25 == 0:
            print(f"  {i}/{len(rows)} done")

    metrics = compute_metrics(eps, cfg["cu_base_ms"], cfg)
    metrics["is_synthetic"] = synthetic
    metrics["mode"] = args.mode

    (outdir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in eps) + "\n", encoding="utf-8")
    (outdir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    lines = [
        f"# E11-1 pilot ({'SYNTHETIC — NOT A RESULT' if synthetic else 'REAL'})",
        f"mode={args.mode} n={metrics['n']} max_new_tokens={cfg['max_new_tokens']}",
        f"accuracy={metrics['accuracy']} baseline={metrics['baseline_accuracy']} "
        f"delta={metrics['delta_pp']}pp",
        f"rescued={metrics['rescued']} damaged={metrics['damaged']} net={metrics['net']}",
        f"CU/query={metrics['cu_per_query']} pp_per_1000CU={metrics['pp_per_1000CU']}",
    ]
    (outdir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if synthetic:
        (outdir / "SYNTHETIC_ONLY").write_text("synthetic dry run; do not cite\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
