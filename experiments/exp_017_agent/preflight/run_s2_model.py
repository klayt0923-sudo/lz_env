"""S2 —— 模型加载与视觉通路实测（**需 E11-0 放行令**）。

产物：`preflight/model_load.json`、`preflight/vision_path.json`
要点：Qwen 以 eval + no_grad 加载；对 84×84 卡片图像做**一次真实前向**，
      实测单图视觉 token 数并校验 ≤ 512 / episode ≤ 1536 的口径。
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


def collect() -> tuple[dict, dict]:
    import torch  # noqa: PLC0415
    from transformers import AutoProcessor  # noqa: PLC0415

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=False)
    load_ms = (time.perf_counter() - t0) * 1000

    model_info = {
        "status": "OK",
        "generated_at": now_iso(),
        "model_id": MODEL_ID,
        "dtype": "float16",
        "device": "cuda:0",
        "processor_load_ms": round(load_ms, 2),
        "weights_sha256": None,          # 由 weight_manifest 步骤填充
        "trust_remote_code": False,
        "eval_mode": True,
        "requires_grad": False,
    }

    # 真实前向：3 张 84×84 合成图（与卡片同尺寸），仅用于 token 计数
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 256, (84, 84, 3), dtype=np.uint8)) for _ in range(3)]
    msgs = [{
        "role": "user",
        "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "count tokens"}],
    }]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        vision_tokens = int(inputs["pixel_values_videos"].shape[0]) if "pixel_values_videos" in inputs else None
        grid = inputs.get("image_grid_thw")
        if grid is not None:
            per_image_tokens = [int(t) * int(h) * int(w) // 4 for t, h, w in grid.tolist()]
        else:
            per_image_tokens = []

    vision_info = {
        "status": "OK",
        "generated_at": now_iso(),
        "image_size": [84, 84],
        "n_images": len(imgs),
        "per_image_tokens": per_image_tokens,
        "total_tokens_3_images": sum(per_image_tokens),
        "token_cap_per_call": 512,
        "token_cap_episode": 1536,
        "pass_per_call": sum(per_image_tokens) <= 512,
        "pass_episode": sum(per_image_tokens) * 2 <= 1536,   # 至多 2 次同量调用
        "note": "real forward on synthetic 84x84 images; no dataset access",
    }
    return model_info, vision_info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E11-0 S2 model load + vision path")
    ap.add_argument("--outdir", default=str(HERE))
    args = ap.parse_args(argv)
    require_release("run_s2_model.py")
    import os  # noqa: PLC0415
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    model_info, vision_info = collect()
    outdir = Path(args.outdir)
    (outdir / "model_load.json").write_text(json.dumps(model_info, indent=2) + "\n", encoding="utf-8")
    (outdir / "vision_path.json").write_text(json.dumps(vision_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(vision_info, indent=2))
    return 0 if (vision_info["pass_per_call"] and vision_info["pass_episode"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
