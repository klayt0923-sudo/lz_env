"""S1 —— 环境与硬件快照（**需 E11-0 放行令**）。

产物：`preflight/env.json`
仅此脚本负责导入 torch；未放行时**不会导入**。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _guard import now_iso, require_release  # noqa: E402


def collect() -> dict:
    import torch  # noqa: PLC0415  （放行后才导入）

    info = {
        "status": "OK",
        "generated_at": now_iso(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn": getattr(torch.backends.cudnn, "version", lambda: None)(),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "devices": [],
        "env": {},
    }
    for name in ("CUDA_VISIBLE_DEVICES", "HF_HOME", "TORCH_HOME"):
        import os  # noqa: PLC0415
        info["env"][name] = os.environ.get(name)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            info["devices"].append({
                "index": i, "name": prop.name,
                "total_memory_mb": round(prop.total_memory / 1024 ** 2, 1),
                "major": prop.major, "minor": prop.minor,
            })
    try:
        import transformers  # noqa: PLC0415
        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E11-0 S1 environment snapshot")
    ap.add_argument("--out", default=str(HERE / "env.json"))
    args = ap.parse_args(argv)
    require_release("run_s1_env.py")
    payload = collect()
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["cuda_available"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
