#!/usr/bin/env bash
# =============================================================================
# run_exp003_lab3090.sh —— exp_003 编排（lab-3090，GPU1 单卡）
#   SMOKE → Stage0 → Stage1(A1) → Stage2+3(336px & Structure) → 工具 Oracle 汇总 → Stage4(M2-Micro)
# 红线：只用 GPU1；不含任何关机/重启指令；不触碰 agent_train / val_agent / test_frozen。
# =============================================================================
set -uo pipefail
REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_003_complementary_evidence_probes"
CACHE="experiments/exp_002_comparator_and_gate3/cache"
SPLITS="experiments/exp_002_comparator_and_gate3/splits"
MANIFEST="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
MANIFEST_SHA="0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178"

export PATH="/home/lhdx/miniconda3/envs/lz_env/bin:/usr/local/bin:/usr/bin:/bin"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export CUDA_VISIBLE_DEVICES=1
export TORCH_HOME="/home/lhdx/data/LZ/torch_home"
export HF_ENDPOINT="https://hf-mirror.com" HF_HOME="/home/lhdx/data/LZ/hf_home"
export DATA_ROOT="/home/lhdx/data/LZ/data"
export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=8
cd "$REPO" || exit 2
mkdir -p "$OUT_REL"/{logs,results,bank}
LOG="$OUT_REL/logs/orchestrator.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "===== exp_003 start ====="
ACTUAL_SHA=$(python - <<PY
import gzip, hashlib
h = hashlib.sha256()
with gzip.open(r"$MANIFEST", "rb") as f:
    for c in iter(lambda: f.read(1 << 20), b""):
        h.update(c)
print(h.hexdigest())
PY
)
[[ "$ACTUAL_SHA" == "$MANIFEST_SHA" ]] || { say "FATAL manifest SHA mismatch"; exit 3; }
say "manifest SHA ok"
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d ' ')
(( USED < 2048 )) || { say "FATAL GPU1 busy ${USED}MiB"; exit 3; }
say "GPU1 free (${USED}MiB)"

# ---------------- SMOKE ----------------
say "---- SMOKE：数学性质 + 336px 吞吐/显存 + S2 20-step + resume ----"
python models/exemplar_local_matcher.py 2>&1 | tee "$OUT_REL/logs/smoke_math1.log"
python models/structure_adapter.py 2>&1 | tee "$OUT_REL/logs/smoke_math2.log"
python - <<'PY' 2>&1 | tee "$OUT_REL/logs/smoke_336.log"
import os, time, torch
from models.backbone_factory import build_model
import torch.nn as nn
m = build_model("dinov2_b14_full", num_classes=254, torch_home=os.environ.get("TORCH_HOME"))[0].cuda().eval()
x = torch.randn(8, 3, 336, 336, device="cuda")
with torch.no_grad():
    for _ in range(5): m(x, return_patches=True)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20): out = m(x, return_patches=True)
    torch.cuda.synchronize()
print("336 tokens:", tuple(out["patches"].shape), "per-iter ms:", round((time.time()-t0)/20*1000,1),
      "peak GB:", round(torch.cuda.max_memory_allocated()/2**30,2))
assert out["patches"].shape[1] == 576, out["patches"].shape
PY
python scripts/run_probe_a2_and_struct.py --variants S2 --smoke --epochs 1 --max-steps 20 2>&1 | tail -5 | tee "$OUT_REL/logs/smoke_s2.log"
say "SMOKE done"

# ---------------- Stage 0 ----------------
say "---- Stage 0 短路归因 ----"
python scripts/diag_exp002_shortcut.py 2>&1 | tee "$OUT_REL/logs/stage0.log" | tail -12
say "stage0 rc=${PIPESTATUS[0]}"

# ---------------- Stage 1 ----------------
say "---- Stage 1 A1 范例匹配 ----"
python scripts/run_probe_a1_matching.py --phase bank 2>&1 | tee "$OUT_REL/logs/stage1_bank.log" | tail -6
python scripts/run_probe_a1_matching.py --phase weights 2>&1 | tee "$OUT_REL/logs/stage1_weights.log" | tail -4
python scripts/run_probe_a1_matching.py --phase probe 2>&1 | tee "$OUT_REL/logs/stage1_probe.log" | tail -20
say "stage1 rc=${PIPESTATUS[0]}"

# ---------------- Stage 2 + 3 ----------------
say "---- Stage 2/3 336px 与 Structure View ----"
python scripts/run_probe_a2_and_struct.py --variants HR1,HR2-Control-224,HR2-336,S1,S2,S3 \
  --resume auto 2>&1 | tee "$OUT_REL/logs/stage23.log" | tail -24
say "stage23 rc=${PIPESTATUS[0]}"

# ---------------- 工具 Oracle 互补矩阵 ----------------
say "---- Tool Oracle 互补矩阵 ----"
python - "$OUT_REL" <<'PY' 2>&1 | tee "$OUT_REL/logs/oracle.log"
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[1]); res = out / "results"
files = {p.stem.replace("logits_", ""): p for p in res.glob("logits_*.npz")}
preds, ytrue = {}, None
for name, p in files.items():
    d = np.load(p)
    preds[name] = d["logits"].astype(np.float32).argmax(1)
    ytrue = d["targets"]
if not preds:
    raise SystemExit("no logits")
names = sorted(preds)
summary = {"tools": names, "n": int(len(ytrue)),
           "acc": {n: round(float((preds[n] == ytrue).mean()), 4) for n in names},
           "pairwise_error_coverage": {}, "oracle_union": {}}
wrong = {n: preds[n] != ytrue for n in names}
for i, a in enumerate(names):
    for b in names[i + 1:]:
        inter = int((wrong[a] & wrong[b]).sum()); uni = int((wrong[a] | wrong[b]).sum())
        both_fixed = int(((preds[a] == ytrue) & (preds[b] == ytrue)).sum())
        summary["pairwise_error_coverage"][f"{a}|{b}"] = {
            "wrong_intersection": inter, "wrong_union": uni,
            "jaccard": round(inter / max(1, uni), 4), "both_correct": both_fixed}
for k in range(2, len(names) + 1):
    from itertools import combinations
    best = None
    for combo in combinations(names, k):
        ok = np.zeros(len(ytrue), dtype=bool)
        for n in combo:
            ok |= (preds[n] == ytrue)
        acc = float(ok.mean())
        if best is None or acc > best[1]:
            best = (combo, acc)
    summary["oracle_union"]["+".join(best[0])] = round(best[1], 4)
(res / "tool_oracle.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("acc", "oracle_union")}, ensure_ascii=False, indent=2))
PY
say "oracle rc=${PIPESTATUS[0]}"

# ---------------- Stage 4 ----------------
say "---- Stage 4 M2-Micro ----"
python scripts/run_probe_m2_vlm_micro.py --n-pairs 20 --n-token 100 2>&1 | tee "$OUT_REL/logs/stage4.log" | tail -14
say "stage4 rc=${PIPESTATUS[0]}"

say "===== exp_003 done ====="
