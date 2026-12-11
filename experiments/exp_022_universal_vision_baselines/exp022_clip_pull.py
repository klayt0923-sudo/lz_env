"""EXP022 Task 3-1：经 hf-mirror 一次性拉取 OpenAI CLIP 完整双塔（**不安装 sentencepiece**）。

OpenAI CLIP 使用 byte-level BPE（`tokenizer.json` + `vocab.json` + `merges.txt`），
不需要 sentencepiece。输出 `clip_pull_meta.json`：revision、镜像来源、各文件 SHA256。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

from huggingface_hub import snapshot_download  # noqa: E402

OUT = Path("/home/lhdx/r08/exp022/clip_pull_meta.json")
REPO = "openai/clip-vit-base-patch16"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"repo": REPO, "endpoint": os.environ["HF_ENDPOINT"], "t0": time.strftime("%F %T")}
    try:
        p = snapshot_download(REPO, repo_type="model")
        res["status"] = "DOWNLOADED"
        res["local_path"] = p
    except Exception as e:                                   # noqa: BLE001
        res["status"] = "FAILED"
        res["error"] = f"{type(e).__name__}: {e}"
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False)[:500])
        return 2
    root = Path(res["local_path"])
    files = {}
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root).as_posix()
        # 只排除 snapshot 内部的 .cache 元数据目录；
        # 不能按绝对路径过滤——HF 缓存根目录本身就叫 ~/.cache/huggingface
        if rel.startswith(".cache/"):
            continue
        if f.is_file() or f.is_symlink():
            st = f.resolve().stat()
            files[rel] = {"bytes": st.st_size, "sha256": sha256(f)}
    res["files"] = files
    # revision 从 snapshot 路径名取（即 commit sha）
    res["revision"] = root.name
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["sentencepiece_installed"] = False
    try:
        import sentencepiece  # noqa: F401
        res["sentencepiece_installed"] = True
    except Exception:                                        # noqa: BLE001
        pass
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": res["status"], "revision": res["revision"],
                      "n_files": len(files), "elapsed": res["elapsed_sec"],
                      "sentencepiece_installed": res["sentencepiece_installed"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
