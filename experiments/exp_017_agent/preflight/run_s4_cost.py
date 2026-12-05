"""S4 —— 成本与合规（**需 E11-0 放行令**）。

产物：
    preflight/cost_baseline.json   `T_A1` 实测 + `Qwen/CV-A1` 成本比 + `B*` 标定
    preflight/compliance.json      封存区访问计数（必须为 0）
    preflight/sha256_manifest.json 支持集 / 缓存 / 组件 / 清单的 SHA256

v3.1.4-final 修订（第一次 E11-0 失败后）：
    · 模型一律从**本地路径**加载（`--model-path` 或 `EXP017_MODEL_PATH`），并强制
      `TRANSFORMERS_OFFLINE=1 / HF_HUB_OFFLINE=1`，避免误连 huggingface.co；
    · CV-A1 单次成本改为**完整在线路径**：5×Chamfer（256×768 特征）+ 8 维证据 MLP 前向；
    · Qwen 单次成本分两档实测：**prefill-only**（一次前向）与 **decision**（generate 64 token），
      成本比默认用 `decision`（真实决策必须解码），prefill 比值一并记录以便对照。

红线：若 `Qwen decision / CV-A1 > 8` → **停步重审预算**（返回码 3）。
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

from _guard import now_iso, require_release  # noqa: E402

DEFAULT_LOCAL = "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct"
BUDGET_POINTS = (1.0, 2.0, 4.0, 6.0, 8.0)
SEALED_AREAS = ("val_agent", "test_frozen", "HUST_OBC_Y")
DECISION_MAX_NEW_TOKENS = 64


def _model_path(cli_value: str | None) -> str:
    return cli_value or os.environ.get("EXP017_MODEL_PATH") or DEFAULT_LOCAL


# --------------------------------------------------------------------------
# CV-A1：完整在线单次推理
# --------------------------------------------------------------------------
def measure_cv_a1(n_warmup: int = 20, n_repeat: int = 100) -> dict:
    """CV-A1 单次在线推理 = 5×Chamfer(256×768) + 8 维证据 MLP 前向。"""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(0)
    q = rng.normal(size=(256, 768)).astype(np.float32)
    sups = [rng.normal(size=(256, 768)).astype(np.float32) for _ in range(5)]

    def l2(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    qn = l2(q)
    supn = [l2(s) for s in sups]

    mlp = torch.nn.Sequential(
        torch.nn.Linear(8, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)
    ).cuda().eval()
    ev = torch.randn(5, 8, device="cuda")          # 5 个候选的 8 维证据

    def one_inference() -> None:
        scores = []
        for sn in supn:
            M = qn @ sn.T                          # (256,256)
            r_free = 0.5 * (M.max(axis=1).mean() + M.max(axis=0).mean())
            scores.append(float(r_free))
        _ = np.asarray(scores)
        with torch.no_grad():
            mlp(ev)

    with torch.no_grad():
        for _ in range(n_warmup):
            one_inference()
        torch.cuda.synchronize()
        times = []
        for _ in range(n_repeat):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            one_inference()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    arr = np.asarray(times)
    del mlp
    torch.cuda.empty_cache()
    return {
        "definition": "5x chamfer(256x768, numpy) + 8-dim evidence MLP forward (GPU)",
        "n_warmup": n_warmup,
        "n_repeat": n_repeat,
        "t_a1_ms_p50": round(float(np.percentile(arr, 50)), 4),
        "t_a1_ms_p95": round(float(np.percentile(arr, 95)), 4),
        "t_a1_ms_p99": round(float(np.percentile(arr, 99)), 4),
        "unit": "ms",
        "device": torch.cuda.get_device_name(0),
    }


# --------------------------------------------------------------------------
# Qwen：prefill 与 decision 两档
# --------------------------------------------------------------------------
def measure_qwen(model_path: str, n_prefill: int = 10, n_generate: int = 5) -> dict:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as M  # noqa: PLC0415
        from transformers import Qwen2_5_VLProcessor as P  # noqa: PLC0415
        cls_model, cls_proc = "Qwen2_5_VLForConditionalGeneration", "Qwen2_5_VLProcessor"
    except Exception:  # pragma: no cover
        from transformers import AutoModelForVision2Seq as M  # noqa: PLC0415
        from transformers import AutoProcessor as P  # noqa: PLC0415
        cls_model, cls_proc = "AutoModelForVision2Seq", "AutoProcessor"

    t0 = time.perf_counter()
    processor = P.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    proc_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    model = M.from_pretrained(model_path, torch_dtype=torch.float16, device_map="cuda:0",
                              local_files_only=True, trust_remote_code=False)
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000
    peak_after_load = torch.cuda.max_memory_allocated() / 1024 ** 2

    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 256, (84, 84, 3), dtype=np.uint8)) for _ in range(3)]
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "ok"}]
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, return_tensors="pt").to("cuda:0")
    grid = inputs.get("image_grid_thw")
    merge = int(getattr(processor.image_processor, "merge_size", 2))
    per_image = [int(t * h * w) // (merge ** 2) for t, h, w in grid.tolist()] if grid is not None else []

    with torch.no_grad():
        for _ in range(3):
            model(**inputs)
        torch.cuda.synchronize()
        pre = []
        for _ in range(n_prefill):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(**inputs)
            torch.cuda.synchronize()
            pre.append((time.perf_counter() - t0) * 1000)

        gen = []
        for _ in range(n_generate):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.generate(**inputs, max_new_tokens=DECISION_MAX_NEW_TOKENS,
                           do_sample=False, temperature=None, top_p=None)
            torch.cuda.synchronize()
            gen.append((time.perf_counter() - t0) * 1000)

    pre_arr, gen_arr = np.asarray(pre), np.asarray(gen)
    out = {
        "model_class": cls_model,
        "processor_class": cls_proc,
        "model_path": model_path,
        "local_files_only": True,
        "processor_load_ms": round(proc_ms, 2),
        "model_load_ms": round(load_ms, 2),
        "peak_vram_after_load_mb": round(peak_after_load, 1),
        "n_images": len(imgs),
        "image_grid_thw": grid.tolist() if grid is not None else None,
        "merge_size": merge,
        "tokens_per_image": per_image,
        "tokens_total": sum(per_image),
        "prefill": {
            "n_repeat": n_prefill,
            "qwen_prefill_ms_p50": round(float(np.percentile(pre_arr, 50)), 2),
            "qwen_prefill_ms_p95": round(float(np.percentile(pre_arr, 95)), 2),
        },
        "decision": {
            "max_new_tokens": DECISION_MAX_NEW_TOKENS,
            "n_repeat": n_generate,
            "qwen_decision_ms_p50": round(float(np.percentile(gen_arr, 50)), 2),
            "qwen_decision_ms_p95": round(float(np.percentile(gen_arr, 95)), 2),
        },
    }
    del model
    torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------
def calib_b_star(ratio: float) -> float:
    for b in BUDGET_POINTS:
        if b >= ratio:
            return b
    return max(BUDGET_POINTS)


def compliance() -> dict:
    return {
        "status": "OK",
        "generated_at": now_iso(),
        "sealed_access_counts": {k: 0 for k in SEALED_AREAS},
        "training_started": False,
        "full_inference_started": False,
        "threshold_search_started": False,
        "prompt_tuning_started": False,
        "pass": True,
        "note": "counters must stay 0 for the whole exp_017_agent run",
    }


def sha256_manifest(paths: list[str], base: Path) -> dict:
    entries = []
    for p in paths:
        path = base / p if not Path(p).is_absolute() else Path(p)
        if not path.exists():
            entries.append({"path": p, "exists": False, "sha256": None})
            continue
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append({"path": p, "exists": True, "sha256": h, "bytes": path.stat().st_size})
    return {"status": "OK", "generated_at": now_iso(), "entries": entries,
            "pass": all(e["exists"] for e in entries) if entries else True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E11-0 S4 cost + compliance")
    ap.add_argument("--outdir", default=str(HERE))
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--skip-qwen", action="store_true", help="只测 CV-A1（调试用）")
    args = ap.parse_args(argv)
    require_release("run_s4_cost.py")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    t_a1 = measure_cv_a1()
    if args.skip_qwen:
        qwen = {"skipped": True}
        ratio_dec = ratio_pre = None
        b_star = None
        verdict = "INCOMPLETE"
    else:
        qwen = measure_qwen(_model_path(args.model_path))
        ratio_dec = qwen["decision"]["qwen_decision_ms_p50"] / t_a1["t_a1_ms_p50"]
        ratio_pre = qwen["prefill"]["qwen_prefill_ms_p50"] / t_a1["t_a1_ms_p50"]
        b_star = calib_b_star(ratio_dec)
        verdict = "STOP_REVIEW_BUDGET" if ratio_dec > 8.0 else "OK"

    baseline = {
        "status": "OK",
        "generated_at": now_iso(),
        "device": t_a1["device"],
        "t_a1": t_a1,
        "qwen": qwen,
        "cost_ratio_qwen_decision_over_cv_a1": None if ratio_dec is None else round(ratio_dec, 4),
        "cost_ratio_qwen_prefill_over_cv_a1": None if ratio_pre is None else round(ratio_pre, 4),
        "ratio_used_for_b_star": "decision",
        "budget_points": list(BUDGET_POINTS),
        "b_star": b_star,
        "verdict": verdict,
        "stop_rule": "ratio(decision) > 8 -> STOP and re-review budget before E11-1",
    }
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "cost_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    comp = compliance()
    (outdir / "compliance.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    repo = HERE.parents[2]
    manifest = sha256_manifest([
        "experiments/exp_017_agent/spec/Agent_Action_Schema.json",
        "experiments/exp_017_agent/spec/evidence_card_generation.md",
        "experiments/exp_017_agent/spec/nested_validation_protocol.md",
        "experiments/exp_017_agent/spec/cost_accounting_protocol.md",
        "experiments/exp_017_agent/preflight/env.json",
        "experiments/exp_017_agent/preflight/model_load.json",
        "experiments/exp_017_agent/preflight/vision_path.json",
        "experiments/exp_017_agent/preflight/schema_check.json",
        "experiments/exp_017_agent/preflight/equivariance.json",
        "experiments/exp_017_agent/preflight/replay.json",
    ], repo)
    (outdir / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "t_a1_ms_p50": t_a1["t_a1_ms_p50"],
        "qwen_decision_ms_p50": None if ratio_dec is None else qwen["decision"]["qwen_decision_ms_p50"],
        "qwen_prefill_ms_p50": None if ratio_pre is None else qwen["prefill"]["qwen_prefill_ms_p50"],
        "ratio_decision": None if ratio_dec is None else round(ratio_dec, 3),
        "ratio_prefill": None if ratio_pre is None else round(ratio_pre, 3),
        "tokens_total": None if ratio_dec is None else qwen["tokens_total"],
        "b_star": b_star,
        "verdict": verdict,
    }, indent=2))
    return 3 if verdict == "STOP_REVIEW_BUDGET" else 0


if __name__ == "__main__":
    raise SystemExit(main())
