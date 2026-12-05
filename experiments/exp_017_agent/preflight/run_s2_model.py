"""S2 —— 模型加载与视觉通路实测（**需 E11-0 放行令**）。

产物：`preflight/model_load.json`、`preflight/vision_path.json`

v3.1.4-final 适配（在 AutoDL 上离线核对过接口，**未加载权重、未跑前向**）：
    · transformers 4.50.3 中 Qwen2.5-VL 的正确入口是
      `Qwen2_5_VLForConditionalGeneration` + `Qwen2_5_VLProcessor`；
      `AutoModelForVision2Seq` 虽可 import，但**不作为首选**（保留为回退）。
    · 视觉 token 数由 `image_grid_thw` 决定：
          tokens_per_image = (grid_t * grid_h * grid_w) / (merge_size ** 2)
      其中 `Qwen2.5-VL` 的 `spatial_merge_size = merge_size = 2`。
    · 处理器会把图像按 `patch_size*merge_size = 28` 的倍数做 smart_resize，
      并受 `min_pixels / max_pixels` 约束；84×84 已是 28 的倍数，预计 **9 token/图**
      （6×6 patch ÷ 4）——该数字**必须由本脚本的真实前向确认**，不得直接引用估计值。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _guard import now_iso, require_release  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"


def _load_model_class():
    """优先 Qwen2.5-VL 专用类；失败时回退 AutoModelForVision2Seq。"""
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: PLC0415
        return Qwen2_5_VLForConditionalGeneration, "Qwen2_5_VLForConditionalGeneration"
    except Exception:  # pragma: no cover - 环境相关
        from transformers import AutoModelForVision2Seq  # noqa: PLC0415
        return AutoModelForVision2Seq, "AutoModelForVision2Seq"


def _load_processor():
    try:
        from transformers import Qwen2_5_VLProcessor  # noqa: PLC0415
        return Qwen2_5_VLProcessor, "Qwen2_5_VLProcessor"
    except Exception:  # pragma: no cover
        from transformers import AutoProcessor  # noqa: PLC0415
        return AutoProcessor, "AutoProcessor"


def collect(model_path: str = MODEL_ID) -> tuple[dict, dict]:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    proc_cls, proc_name = _load_processor()
    mdl_cls, mdl_name = _load_model_class()

    t0 = time.perf_counter()
    processor = proc_cls.from_pretrained(model_path, trust_remote_code=False)
    proc_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    model = mdl_cls.from_pretrained(model_path, torch_dtype=torch.float16,
                                    device_map="cuda:0", trust_remote_code=False)
    model.eval()
    load_ms = (time.perf_counter() - t1) * 1000

    merge = int(getattr(processor.image_processor, "merge_size", 2))
    patch = int(getattr(processor.image_processor, "patch_size", 14))
    min_px = int(getattr(processor.image_processor, "min_pixels", 0) or 0)
    max_px = int(getattr(processor.image_processor, "max_pixels", 0) or 0)

    model_info = {
        "status": "OK",
        "generated_at": now_iso(),
        "model_id": model_path,
        "model_class": mdl_name,
        "processor_class": proc_name,
        "dtype": "float16",
        "device": "cuda:0",
        "device_name": torch.cuda.get_device_name(0),
        "processor_load_ms": round(proc_ms, 2),
        "model_load_ms": round(load_ms, 2),
        "eval_mode": True,
        "requires_grad": False,
        "trust_remote_code": False,
        "image_processor": {"patch_size": patch, "merge_size": merge,
                            "min_pixels": min_px, "max_pixels": max_px},
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
    }

    # ---- 真实前向：1 张 / 3 张 84×84 合成图，实测视觉 token ----
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 256, (84, 84, 3), dtype=np.uint8)) for _ in range(3)]

    def one_forward(n_images: int) -> dict:
        subset = imgs[:n_images]
        content = [{"type": "image"} for _ in subset] + [{"type": "text", "text": "ok"}]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=subset, return_tensors="pt").to("cuda:0")
        grid = inputs.get("image_grid_thw")
        per_image = []
        if grid is not None:
            for t, h, w in grid.tolist():
                per_image.append(int(t * h * w) // (merge ** 2))
        with torch.no_grad():
            _ = model(**inputs)
        torch.cuda.synchronize()
        return {
            "n_images": n_images,
            "image_grid_thw": grid.tolist() if grid is not None else None,
            "tokens_per_image": per_image,
            "tokens_total": sum(per_image),
        }

    one = one_forward(1)
    three = one_forward(3)

    vision_info = {
        "status": "OK",
        "generated_at": now_iso(),
        "image_size": [84, 84],
        "token_formula": "tokens_per_image = grid_t*grid_h*grid_w / merge_size^2",
        "merge_size": merge,
        "single_image": one,
        "three_images": three,
        "token_cap_per_call": 512,
        "token_cap_episode": 1536,
        "pass_per_call": three["tokens_total"] <= 512,
        "episode_headroom_calls": 1536 // max(three["tokens_total"], 1),
        "pass_episode": (1536 // max(three["tokens_total"], 1)) >= 6,
        "estimate_only_note": "config 预估 84x84 -> 9 token/图；以上为真实前向实测值",
    }

    del model
    torch.cuda.empty_cache()
    return model_info, vision_info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E11-0 S2 model load + vision path")
    ap.add_argument("--outdir", default=str(HERE))
    ap.add_argument("--model-path", default=MODEL_ID)
    args = ap.parse_args(argv)
    require_release("run_s2_model.py")
    import os  # noqa: PLC0415
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    model_info, vision_info = collect(args.model_path)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "model_load.json").write_text(json.dumps(model_info, indent=2) + "\n", encoding="utf-8")
    (outdir / "vision_path.json").write_text(json.dumps(vision_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(vision_info, indent=2))
    return 0 if (vision_info["pass_per_call"] and vision_info["pass_episode"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
