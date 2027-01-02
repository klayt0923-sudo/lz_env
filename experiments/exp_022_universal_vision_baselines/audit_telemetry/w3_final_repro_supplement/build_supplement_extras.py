#!/usr/bin/env python3
"""EXP022 Option B 统计补档 · 环境/种子、受控预测原件 SHA256 清单、匿名化 qgrp 簇映射表。

只读；仅写 --outdir 下的三个 JSON。
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OPT = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
B1 = Path("/home/lhdx/r08/exp022/runs_batch1")
FOLDS = ["X", "G", "H", "L"]
SEEDS = [42, 43, 44]
RNG_BASE = 20261231
sys.path.insert(0, str(OPT))
sys.path.insert(0, str(OPT.parent / "exp_020_cross_carrier_repr"))
import stage1_v2 as S1  # noqa: E402


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/tmp/suppl_out")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- env & seeds
    env = {"python": sys.version, "python_executable": sys.executable,
           "numpy": np.__version__, "platform": platform.platform(),
           "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import scipy  # noqa: F401
        env["scipy"] = scipy.__version__
    except Exception:                                                # noqa: BLE001
        env["scipy"] = None
    for mod in ("torch",):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", None)
        except Exception:                                            # noqa: BLE001
            env[mod] = None
    env["bootstrap"] = {"B": 10000,
                        "per_seed_independent": True,
                        "cluster": "qgrp (8,637 clusters over 9,331 samples)",
                        "rng": "numpy.random.default_rng(20261231 + seed)",
                        "seeds": SEEDS, "folds": FOLDS,
                        "paired": "same resampled cluster weights applied to both arms",
                        "ci": "percentile [2.5, 97.5]",
                        "p": "add-one two-sided min(1, 2*(k+1)/(B+1))",
                        "holm": "per contrast, family = {tail30_f1, tail27_f1} x 3 seeds = 6"}
    (outdir / "env_and_seeds.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    # ---- preds manifest
    recs = [json.loads(l) for l in (OPT / "runs_optionb" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    ob = [r for r in recs if r.get("status") == "ok" and r.get("stage") == "outer"
          and r.get("arm") in ("e3_supcon", "e3_nocontrast")]
    crecs = [json.loads(l) for l in (B1 / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b1 = [r for r in crecs if r.get("arm") == "lora_bs" and str(r.get("init")) == "exp_001c"
          and r.get("stage") == "outer"]
    man = {"meta": {"arch": "exp022_optionb_preds_manifest_v1",
                    "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "note": "24 份 Option B outer preds（2 臂×3 种子×4 折）+ 12 份 Batch1 lora_bs@exp_001c outer preds（对照）",
                    "format_optionb": "pos, pred_index, pred_real_id, true_real_id",
                    "format_batch1": "position, image_id, image_path, pred_class_id, true_class_id, correct"},
           "optionb": [], "batch1_lora_bs": []}
    for r in sorted(ob, key=lambda x: (x["arm"], int(x["seed"]), x["outer_fold"])):
        p = Path(r["preds"]["path"])
        man["optionb"].append({"arm": r["arm"], "seed": int(r["seed"]), "fold": r["outer_fold"],
                               "path": str(p), "bytes": int(p.stat().st_size),
                               "sha256": sha_file(p), "rows": int(r["preds"]["n"])})
    for r in sorted(b1, key=lambda x: (int(x["seed"]), x["outer_fold"])):
        p = Path(r["preds_path"])
        man["batch1_lora_bs"].append({"arm": "lora_bs@exp_001c", "seed": int(r["seed"]),
                                      "fold": r["outer_fold"], "path": str(p),
                                      "bytes": int(p.stat().st_size), "sha256": sha_file(p),
                                      "rows": int(r.get("preds_n") or 0)})
    (outdir / "preds_manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    # ---- anonymized qgrp cluster map
    sd = dict(S1.load_split_raw())
    qgrp = [str(x) for x in np.asarray(sd["qgrp"]).tolist()]
    n = len(qgrp)
    raw_ids = sorted(set(qgrp), key=lambda g: hashlib.sha256(g.encode("utf-8")).hexdigest())
    anon = {g: "g%05d" % (i + 1) for i, g in enumerate(raw_ids)}
    sizes = {}
    for g in qgrp:
        sizes[anon[g]] = sizes.get(anon[g], 0) + 1
    cmap = {"meta": {"arch": "exp022_optionb_qgrp_anon_map_v1",
                     "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "anonymization": "sort unique raw qgrp by sha256(raw) hex; assign g00001.. in that order",
                     "n_samples": n, "n_groups": len(raw_ids),
                     "sample_order": "dataset position index 0..9330 (same order as qy/qgrp arrays)",
                     "no_images": True,
                     "note": "位置=冻结 qy 数组下标；不含图像/路径"},
            "group_sizes": sizes,
            "sample_group": [anon[g] for g in qgrp]}
    (outdir / "qgrp_anon_mapping.json").write_text(
        json.dumps(cmap, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8")
    print("wrote extras to", outdir)


if __name__ == "__main__":
    main()
