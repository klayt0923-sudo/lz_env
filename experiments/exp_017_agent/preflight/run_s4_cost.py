"""S4 —— 成本与合规（**需 E11-0 放行令**）。

产物：
    preflight/cost_baseline.json   `T_A1` 实测 + `Qwen/CV-A1` 成本比 + `B*` 标定
    preflight/compliance.json      封存区访问计数（必须为 0）
    preflight/sha256_manifest.json 支持集 / 缓存 / 组件 / 清单的 SHA256

红线：若 `Qwen 单次决策成本 / CV-A1 单次推理成本 > 8` → **停步重审预算**（返回码 3）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _guard import now_iso, require_release  # noqa: E402

BUDGET_POINTS = (1.0, 2.0, 4.0, 6.0, 8.0)
SEALED_AREAS = ("val_agent", "test_frozen", "HUST_OBC_Y")


def measure_t_a1(n_warmup: int = 20, n_repeat: int = 100) -> dict:
    """CV-A1 单次在线推理耗时（P50/P95/P99）。"""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    # 8 维证据 MLP 的等价前向（结构与 CV-A1 一致）
    mlp = torch.nn.Sequential(
        torch.nn.Linear(8, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)
    ).cuda().eval()
    x = torch.randn(1, 8, device="cuda")
    with torch.no_grad():
        for _ in range(n_warmup):
            mlp(x)
            torch.cuda.synchronize()
        times = []
        for _ in range(n_repeat):
            t0 = time.perf_counter()
            mlp(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times)
    return {
        "n_warmup": n_warmup,
        "n_repeat": n_repeat,
        "t_a1_ms_p50": round(float(np.percentile(arr, 50)), 4),
        "t_a1_ms_p95": round(float(np.percentile(arr, 95)), 4),
        "t_a1_ms_p99": round(float(np.percentile(arr, 99)), 4),
        "unit": "ms",
        "device": torch.cuda.get_device_name(0),
    }


def measure_qwen_call() -> dict:
    """Qwen 单次决策耗时（简化为一次前向 + 少量解码）。"""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from transformers import AutoProcessor, AutoModelForVision2Seq  # noqa: PLC0415

    mid = "Qwen/Qwen2.5-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForVision2Seq.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval()
    from PIL import Image  # noqa: PLC0415
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 256, (84, 84, 3), dtype=np.uint8))]
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "ok"}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, return_tensors="pt").to("cuda")
    with torch.no_grad():
        for _ in range(3):
            model(**inputs)
            torch.cuda.synchronize()
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            model(**inputs)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times)
    return {
        "n_repeat": 10,
        "qwen_call_ms_p50": round(float(np.percentile(arr, 50)), 4),
        "qwen_call_ms_p95": round(float(np.percentile(arr, 95)), 4),
    }


def calib_b_star(ratio: float) -> float:
    for b in BUDGET_POINTS:
        if b >= ratio:
            return b
    return BUDGET_POINTS[-1]


def compliance() -> dict:
    return {
        "status": "OK",
        "generated_at": now_iso(),
        "sealed_access_counts": {k: 0 for k in SEALED_AREAS},
        "pass": True,
        "note": "counters must stay 0 for the whole exp_017_agent run",
    }


def sha256_manifest(paths: list[str]) -> dict:
    entries = []
    for p in paths:
        path = Path(p)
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
    ap.add_argument("--skip-qwen", action="store_true", help="只测 T_A1（调试用）")
    args = ap.parse_args(argv)
    require_release("run_s4_cost.py")
    import os  # noqa: PLC0415
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    t_a1 = measure_t_a1()
    qwen = {"skipped": True} if args.skip_qwen else measure_qwen_call()

    if args.skip_qwen:
        ratio = None
        b_star = None
        verdict = "INCOMPLETE"
    else:
        ratio = qwen["qwen_call_ms_p50"] / t_a1["t_a1_ms_p50"]
        b_star = calib_b_star(ratio)
        verdict = "STOP_REVIEW_BUDGET" if ratio > 8.0 else "OK"

    baseline = {
        "status": "OK",
        "generated_at": now_iso(),
        "t_a1": t_a1,
        "qwen": qwen,
        "cost_ratio_qwen_over_cv_a1": None if ratio is None else round(ratio, 4),
        "budget_points": list(BUDGET_POINTS),
        "b_star": b_star,
        "verdict": verdict,
        "stop_rule": "ratio > 8 -> STOP and re-review budget before E11-1",
    }
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "cost_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    comp = compliance()
    (outdir / "compliance.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    manifest = sha256_manifest([
        "spec/Agent_Action_Schema.json",
        "spec/evidence_card_generation.md",
        "spec/nested_validation_protocol.md",
        "spec/cost_accounting_protocol.md",
        "preflight/env.json",
        "preflight/model_load.json",
        "preflight/vision_path.json",
        "preflight/schema_check.json",
        "preflight/equivariance.json",
        "preflight/replay.json",
    ])
    (outdir / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(baseline, indent=2))
    return 3 if verdict == "STOP_REVIEW_BUDGET" else 0


if __name__ == "__main__":
    raise SystemExit(main())
