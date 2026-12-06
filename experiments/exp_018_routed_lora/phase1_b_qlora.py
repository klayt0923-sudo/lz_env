"""Phase 1 · 脚本 B —— 单折 LOCO 4-bit QLoRA（难例训练 → 未见载体评测）。

监督目标（按中控要求）
    · 真类在 Top-5 内  → 目标 JSON：{"terminal":"COMMIT","choice":<真类所在序号>,"confidence":0.9}
    · 真类不在 Top-5 内 → 目标 JSON：{"terminal":"ABSTAIN","choice":null,"confidence":0.2}

评测（组合系统）
    简单集（margin > 阈值）直出 CV-A1；难例集走 QLoRA-Qwen；
    解析失败 / ABSTAIN → 回退 CV-A1。
    输出：净涨点、Rescued/Damaged、难例集 Risk–Coverage、Text-Only QLoRA 消融。

用法
    # 无卡 Dry-run：只做数据打包 / 标签掩码 / tokenization，不加载模型
    python phase1_b_qlora.py --bundle <dir> --dry-run --holdout X

    # 有卡训练 + 评测
    python phase1_b_qlora.py --bundle <dir> --holdout X --epochs 3 --outdir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
CU_BASE_MS = 1.6471
TARGET_COMMIT = '{"terminal":"COMMIT","choice":%d,"confidence":0.9}'
TARGET_ABSTAIN = '{"terminal":"ABSTAIN","choice":null,"confidence":0.2}'


# ------------------------------------------------------------------ 数据
def load_bundle(root: Path):
    rows = [json.loads(l) for l in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    patches = np.load(root / "patches_subset.npy", mmap_mode="r")
    chars = json.loads((root / "class_char.json").read_text(encoding="utf-8"))
    return rows, patches, chars


def load_margins(path: Path, c3_npz: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    d = np.load(path, allow_pickle=True)
    c3 = np.load(c3_npz, allow_pickle=True)
    qry_idx = c3["qry_idx"].astype(np.int64)
    pos_of_qry = {int(q): j for j, q in enumerate(qry_idx)}
    assert len(pos_of_qry) == len(d["margin"]), "qry_idx / margin 长度不一致"
    return d["margin"], d["pred"], pos_of_qry


def gray(root: Path, row: int) -> np.ndarray:
    im = Image.open(root / "images" / f"{row}.png").convert("L").resize((224, 224), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def build_prompt(rec: dict, chars: dict, text_only: bool) -> str:
    head = ["你是甲骨文跨载体少样本识别助手。下列 5 个候选类别"] + (
        [] if text_only else ["，每个附 3 张证据图（查询局部 / 支持局部 / 查询+匹配十字）"])
    lines = head + ["。请判断哪个候选最可能与该查询同类。", ""]
    for i, c in enumerate(rec["cands"], 1):
        lines.append(f"候选{i}: class_id={c['class']} 字={chars.get(str(c['class']), '?')} 基线概率={c['prob']}")
    lines += ["", "只输出 JSON：",
              '{"terminal":"COMMIT|ABSTAIN","choice":<1-5 或 null>,"confidence":<0-1>}']
    return "\n".join(lines)


def target_for(rec: dict) -> str:
    for i, c in enumerate(rec["cands"], 1):
        if c["class"] == rec["label"]:
            return TARGET_COMMIT % i
    return TARGET_ABSTAIN


def make_samples(root: Path, rows: list[dict], chars: dict, margin: np.ndarray, pos_of_qry: dict,
                 *, hard_thr: float, text_only: bool) -> list[dict]:
    """返回 [{'prompt','target','qid','fold','label','hard'}]，只保留落在 bundle 里的查询。"""
    out = []
    for rec in rows:
        j = pos_of_qry.get(int(rec["qid"]))
        if j is None:
            continue
        out.append({
            "qid": rec["qid"], "fold": rec["fold"], "label": rec["label"],
            "margin": float(margin[j]), "hard": bool(margin[j] <= hard_thr),
            "prompt": build_prompt(rec, chars, text_only),
            "target": target_for(rec),
            "rec": rec,
        })
    return out


def build_inputs(processor, tok, root: Path, patches, sample: dict, *, text_only: bool,
                 max_len: int = 1024) -> dict:
    """组 prompt+target，做**只对 target 段计算 loss** 的标签掩码。"""
    rec = sample["rec"]
    imgs = []
    if not text_only:
        q = gray(root, rec["row"])
        qp = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        for cand in rec["cands"]:
            sup = [gray(root, r) for r in cand["support_rows"][:1]]
            sp = [np.asarray(patches[r], dtype=np.float32) for r in cand["support_mapped"][:1]]
            c = build_card_v2(query_img=q, support_imgs=sup, query_patches=qp, support_patches=sp)
            if c:
                imgs += [Image.open(__import__("io").BytesIO(c[k])).convert("RGB")
                         for k in ("query_png", "support_png", "overlay_png")]

    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": sample["prompt"]}]
    prompt_text = processor.apply_chat_template([{"role": "user", "content": content}],
                                                tokenize=False, add_generation_prompt=True)
    full_text = prompt_text + sample["target"] + (tok.eos_token or "")
    if imgs:
        enc = processor(text=[full_text], images=imgs, return_tensors="pt",
                        truncation=True, max_length=max_len)
    else:
        enc = tok(full_text, return_tensors="pt", truncation=True, max_length=max_len)

    ids = enc["input_ids"][0]
    labels = ids.clone()
    # 掩码：prompt 段（含视觉占位）不算 loss
    if imgs:
        p_only = processor(text=[prompt_text], images=imgs, return_tensors="pt",
                           truncation=True, max_length=max_len)
    else:
        p_only = tok(prompt_text, return_tensors="pt", truncation=True, max_length=max_len)
    n_prompt = int(p_only["input_ids"].shape[1])
    labels[:n_prompt] = -100
    enc["labels"] = labels.unsqueeze(0)
    enc["n_prompt_tokens"] = n_prompt
    enc["n_supervised_tokens"] = int((labels != -100).sum())
    return enc



def build_prompt_inputs(processor, tok, root, patches, sample, *, text_only, max_len=1024):
    """评测用：**只构造 prompt**（不含 target），避免教师强制泄漏。"""
    rec = sample["rec"]
    imgs = []
    if not text_only:
        q = gray(root, rec["row"])
        qp = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        for cand in rec["cands"]:
            sup = [gray(root, r) for r in cand["support_rows"][:1]]
            sp = [np.asarray(patches[r], dtype=np.float32) for r in cand["support_mapped"][:1]]
            c = build_card_v2(query_img=q, support_imgs=sup, query_patches=qp, support_patches=sp)
            if c:
                import io
                imgs += [Image.open(io.BytesIO(c[k])).convert("RGB")
                         for k in ("query_png", "support_png", "overlay_png")]
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": sample["prompt"]}]
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    if imgs:
        return processor(text=[text], images=imgs, return_tensors="pt",
                         truncation=True, max_length=max_len)
    return tok(text, return_tensors="pt", truncation=True, max_length=max_len)


# ------------------------------------------------------------------ 训练
def train_qlora(model, processor, tok, root, patches, samples, args, torch):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                     bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    order = list(range(len(samples)))
    step = 0
    for ep in range(args.epochs):
        np.random.default_rng(ep).shuffle(order)
        for k, si in enumerate(order):
            enc = build_inputs(processor, tok, root, patches, samples[si], text_only=args.text_only)
            for k_extra in ("n_prompt_tokens", "n_supervised_tokens"):
                enc.pop(k_extra, None)
            enc = {kk: (vv.to("cuda:0") if hasattr(vv, "to") else vv) for kk, vv in enc.items()}
            out = model(**enc)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"  ep{ep} {k}/{len(order)} loss={float(out.loss):.4f}", flush=True)
    return model


# ------------------------------------------------------------------ 评测
def evaluate(model, processor, tok, root, patches, samples, chars, args, torch):
    import re
    model.eval()
    J = re.compile(r"\{[^{}]*\}", re.S)
    rows = []
    for s in samples:
        enc = build_prompt_inputs(processor, tok, root, patches, s, text_only=args.text_only)
        enc = {k: (v.to("cuda:0") if hasattr(v, "to") else v) for k, v in enc.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False)
        raw = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        wall = (time.perf_counter() - t0) * 1000
        m = J.search(raw)
        term, choice = None, None
        if m:
            try:
                o = json.loads(m.group(0))
                term = str(o.get("terminal", "")).upper() or None
                choice = o.get("choice")
                choice = int(choice) if choice is not None else None
            except Exception:
                term = None
        rec = s["rec"]
        if term == "COMMIT" and choice and 1 <= choice <= 5:
            pred = int(rec["cands"][choice - 1]["class"])
        else:
            pred = None                      # ABSTAIN / 解析失败 → 回退 CV-A1
        rows.append({"qid": s["qid"], "fold": s["fold"], "label": s["label"], "hard": s["hard"],
                     "pred": pred, "terminal": term, "choice": choice,
                     "wall_ms": round(wall, 1), "raw_model_response": raw,
                     "prompt_hash": hashlib.sha256(s["prompt"].encode()).hexdigest()})
    return rows


def combine(eval_rows, cv_pred_by_qid: dict, hard_thr: float) -> dict:
    """组合系统：简单集直接 CV-A1；难例集用 QLoRA，ABSTAIN/失败回退 CV-A1。"""
    n = len(eval_rows)
    base_c = agent_c = 0
    resc = dmg = 0
    used = 0
    for r in eval_rows:
        cv = cv_pred_by_qid[r["qid"]]
        base_c += int(cv == r["label"])
        if r["hard"] and r["pred"] is not None:
            used += 1
            final = r["pred"]
        else:
            final = cv
        agent_c += int(final == r["label"])
        if final == r["label"] and cv != r["label"]:
            resc += 1
        if final != r["label"] and cv == r["label"]:
            dmg += 1
    # 难例集 risk-coverage（按是否 ABSTAIN 分组近似）
    hard_rows = [r for r in eval_rows if r["hard"]]
    committed = [r for r in hard_rows if r["pred"] is not None]
    risk_cov = []
    for k in range(1, len(committed) + 1):
        sub = committed[:k]
        risk_cov.append({"coverage": round(k / max(len(hard_rows), 1), 4),
                         "risk": round(1 - sum(r["pred"] == r["label"] for r in sub) / k, 4)})
    return {
        "n": n,
        "cv_a1_accuracy": round(base_c / n, 4),
        "combined_accuracy": round(agent_c / n, 4),
        "net_pp": round((agent_c - base_c) / n * 100, 2),
        "rescued": resc, "damaged": dmg, "net": resc - dmg,
        "hard_queries": len(hard_rows),
        "hard_committed": len(committed),
        "hard_abstain_rate": round(1 - len(committed) / max(len(hard_rows), 1), 4),
        "risk_coverage_hard": risk_cov[::max(1, len(risk_cov) // 20)],
    }


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--margin-npz", default=str(HERE / "cva1_margin.npz"))
    ap.add_argument("--c3-npz", default="/root/autodl-tmp/data/nonsealed/c3_oof_predictions.npz")
    ap.add_argument("--holdout", default="X", choices=["X", "G", "H", "L"])
    ap.add_argument("--hard-frac", type=float, default=0.30)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-train", type=int, default=600)
    ap.add_argument("--max-eval", type=int, default=200)
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--outdir", default=str(HERE / "phase1_runs"))
    args = ap.parse_args(argv)

    root = Path(args.bundle)
    rows, patches, chars = load_bundle(root)
    margin, cv_pred, pos_of_qry = load_margins(Path(args.margin_npz), Path(args.c3_npz))

    hard_thr = float(np.quantile(margin, args.hard_frac))
    samples = make_samples(root, rows, chars, margin, pos_of_qry,
                           hard_thr=hard_thr, text_only=args.text_only)
    tr = [s for s in samples if s["fold"] != args.holdout and s["hard"]][: args.max_train]
    te = [s for s in samples if s["fold"] == args.holdout and s["hard"]][: args.max_eval]
    cv_by_qid = {int(k): int(cv_pred[v]) for k, v in pos_of_qry.items()
                 if int(k) in {r["qid"] for r in rows}}

    print(f"[data] hard_thr={hard_thr:.4f} train={len(tr)} test={len(te)} "
          f"text_only={args.text_only} holdout={args.holdout}")

    if args.dry_run:
        from transformers import AutoTokenizer
        try:
            from transformers import Qwen2_5_VLProcessor as P
        except Exception:
            from transformers import AutoProcessor as P
        processor = P.from_pretrained(MODEL, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        checks = []
        for s in (tr[:2] + te[:1]):
            enc = build_inputs(processor, tok, root, patches, s, text_only=args.text_only)
            ids = enc["input_ids"][0]
            lab = enc["labels"][0]
            sup = int((lab != -100).sum())
            ok_sup = sup == len(tok(s["target"], add_special_tokens=False)["input_ids"]) + 1
            checks.append({
                "qid": s["qid"], "seq_len": int(ids.shape[0]),
                "n_prompt_tokens": int(enc["n_prompt_tokens"]),
                "n_supervised": sup, "target": s["target"],
                "supervised_matches_target_len": bool(ok_sup),
                "supervised_text": tok.decode(lab[lab != -100]),
                "has_images": "image_grid_thw" in enc,
            })
        payload = {"dry_run": True, "hard_thr": round(hard_thr, 4),
                   "n_train": len(tr), "n_test": len(te), "checks": checks,
                   "all_label_masks_ok": all(c["supervised_matches_target_len"] for c in checks)}
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        tag = f"dryrun_{'text' if args.text_only else 'vis'}_{args.holdout}"
        (outdir / f"{tag}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as M, Qwen2_5_VLProcessor as P
    except Exception:
        from transformers import AutoModelForVision2Seq as M, AutoProcessor as P
    processor = P.from_pretrained(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_torch_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = M.from_pretrained(MODEL, quantization_config=bnb, device_map="cuda:0",
                              local_files_only=True)
    t0 = time.perf_counter()
    model = train_qlora(model, processor, tok, root, patches, tr, args, torch)
    train_min = (time.perf_counter() - t0) / 60

    outdir0 = Path(args.outdir); outdir0.mkdir(parents=True, exist_ok=True)
    lora_dir = outdir0 / f"lora_{'text' if args.text_only else 'vis'}_{args.holdout}"
    model.save_pretrained(str(lora_dir))
    print(f"[save] LoRA adapter -> {lora_dir}")
    rows_eval = evaluate(model, processor, tok, root, patches, te, chars, args, torch)
    combo = combine(rows_eval, cv_by_qid, hard_thr)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"B_{'text' if args.text_only else 'vis'}_{args.holdout}"
    (outdir / f"eval_{tag}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_eval) + "\n", encoding="utf-8")
    payload = {"tag": tag, "holdout": args.holdout, "hard_thr": round(hard_thr, 4),
               "n_train": len(tr), "train_minutes": round(train_min, 1),
               "epochs": args.epochs, "lora_r": args.lora_r,
               "text_only": args.text_only, "combined": combo}
    (outdir / f"metrics_{tag}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
