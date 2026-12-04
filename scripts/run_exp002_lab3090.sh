#!/usr/bin/env bash
# =============================================================================
# run_exp002_lab3090.sh —— Phase 2 防阻塞编排（lab-3090，GPU1 单卡）
#   S0 切分/Reg4 核查/特征缓存 → S1 SMOKE → B0/B1/B2 → GATE3 → 条件 B3/B4 → 汇总
# 红线：只用 GPU1；不含任何关机/重启指令；不触碰 test_frozen / val_agent / agent_train。
# =============================================================================
set -uo pipefail

REPO="$HOME/data/LZ/repo"
OUT_REL="experiments/exp_002_comparator_and_gate3"
MANIFEST="experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
MANIFEST_SHA="0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178"
DEADLINE_ZONE="0830"     # 归档硬线（HHMM）
B34_ZONE="0800"          # B3/B4 启动硬线

export PATH="/home/lhdx/miniconda3/envs/lz_env/bin:/usr/local/bin:/usr/bin:/bin"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export CUDA_VISIBLE_DEVICES=1
export TORCH_HOME="/home/lhdx/data/LZ/torch_home"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/lhdx/data/LZ/hf_home"
export DATA_ROOT="/home/lhdx/data/LZ/data"
export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=8

cd "$REPO" || exit 2
mkdir -p "$OUT_REL/logs" "$OUT_REL/results" "$OUT_REL/cache" "$OUT_REL/splits"
LOG="$OUT_REL/logs/orchestrator.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
nowhhmm() { date +%H%M; }
before() { [[ "$(nowhhmm)" < "$1" ]]; }

say "===== exp_002 start ====="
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

# ---------------- S0 ----------------
say "---- S0-1 防泄漏切分 ----"
python data/split_phase2_policy_and_val.py --out "$OUT_REL/splits" 2>&1 | tee "$OUT_REL/logs/s0_split.log"
say "split rc=$?"

say "---- S0-2 Reg4 只读核查 ----"
python scripts/audit_reg4_quick.py --out "$OUT_REL/results/audit_reg4.json" 2>&1 | tee "$OUT_REL/logs/s0_reg4.log" | tail -25
say "reg4 rc=$?"

say "---- S0-3 冻结特征缓存 ----"
python scripts/extract_frozen_cache.py --out "$OUT_REL/cache" --splits-dir "$OUT_REL/splits" \
  2>&1 | tee "$OUT_REL/logs/s0_cache.log" | tail -15
say "cache rc=$?"

say "---- S0-4 规则差异图（B2 用）----"
python data/build_rule_diff_maps.py --out "$OUT_REL/cache/rule_maps.pt" \
  2>&1 | tee "$OUT_REL/logs/s0_rule.log" | tail -8
say "rule rc=$?"

# ---------------- S1 SMOKE ----------------
say "---- S1 SMOKE（数学性质 + 20 steps + 断点恢复）----"
python models/pairwise_comparator.py 2>&1 | tee "$OUT_REL/logs/s1_math.log"
python train_comparator.py --variant B1 --smoke --max-steps 20 --cache "$OUT_REL/cache" \
  --splits "$OUT_REL/splits" --out "$OUT_REL/results" 2>&1 | tee "$OUT_REL/logs/s1_smoke_b1.log" | tail -12
python train_comparator.py --variant B2 --smoke --max-steps 20 --cache "$OUT_REL/cache" \
  --splits "$OUT_REL/splits" --out "$OUT_REL/results" 2>&1 | tee "$OUT_REL/logs/s1_smoke_b2.log" | tail -8
python train_comparator.py --variant B1 --smoke --max-steps 5 --resume auto --cache "$OUT_REL/cache" \
  --splits "$OUT_REL/splits" --out "$OUT_REL/results" 2>&1 | tee "$OUT_REL/logs/s1_resume.log" | grep -a '\[resume\]'
say "SMOKE done"

# ---------------- B0/B1/B2 ----------------
for v in B0 B1 B2; do
  say "---- $v ----"
  python train_comparator.py --variant "$v" --cache "$OUT_REL/cache" --splits "$OUT_REL/splits" \
    --out "$OUT_REL/results" --epochs 30 --resume auto 2>&1 | tee "$OUT_REL/logs/${v}.log" | tail -8
  say "$v rc=$?"
done

# ---------------- GATE 3 ----------------
say "---- GATE3 Qwen2.5-VL-3B 探针 ----"
if [[ -d "$HOME/data/LZ/models/Qwen2.5-VL-3B-Instruct" ]]; then
  python scripts/run_gate3_mllm_probe.py --out "$OUT_REL/results" 2>&1 | tee "$OUT_REL/logs/s2_gate3.log" | tail -12
  say "gate3 rc=$?"
else
  say "WARN Qwen 权重未就绪，跳过 GATE3"
fi

# ---------------- 条件 B3/B4 ----------------
G3A=$(python - <<PY
import json, pathlib
p = pathlib.Path("$OUT_REL/results/gate3_summary.json")
print(json.loads(p.read_text())["gate3a_pass"] if p.is_file() else "False")
PY
)
G3B=$(python - <<PY
import json, pathlib
p = pathlib.Path("$OUT_REL/results/gate3_summary.json")
print(json.loads(p.read_text())["gate3b_pass"] if p.is_file() else "False")
PY
)
say "GATE3A=$G3A GATE3B=$G3B"
if [[ "$G3A" == "True" ]] && before "$B34_ZONE"; then
  say "---- B3（Cue 监督）----"
  python train_comparator.py --variant B3 --cache "$OUT_REL/cache" --splits "$OUT_REL/splits" \
    --out "$OUT_REL/results" --resume auto 2>&1 | tee "$OUT_REL/logs/B3.log" | tail -6
  if [[ "$G3B" == "True" ]] && before "$B34_ZONE"; then
    say "---- B4（Cue + 空间蒸馏）----"
    python train_comparator.py --variant B4 --cache "$OUT_REL/cache" --splits "$OUT_REL/splits" \
      --out "$OUT_REL/results" --resume auto 2>&1 | tee "$OUT_REL/logs/B4.log" | tail -6
  else
    say "跳过 B4（GATE3B 未过或已过 08:00）"
  fi
else
  say "跳过 B3/B4（GATE3A 未过或已过 08:00）"
fi

say "---- 汇总 ----"
python scripts/benchmark_9_backbones.py >/dev/null 2>&1 || true
python - "$OUT_REL" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path
out = Path(sys.argv[1]) / "results"
rows = {}
for v in ("B0", "B1", "B2", "B3", "B4"):
    p = out / f"{v}.json"
    if p.is_file():
        rows[v] = json.loads(p.read_text(encoding="utf-8"))
g3 = out / "gate3_summary.json"
summary = {"gate4": rows,
           "gate3": json.loads(g3.read_text(encoding="utf-8")) if g3.is_file() else None}
(Path(sys.argv[1]) / "exp002_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
for v, r in rows.items():
    print(f"  {v}: top1={r.get('top1')} macroF1={r.get('macro_f1')} alpha*={r.get('alpha_star')} "
          f"W→C={r.get('wrong2correct')} C→W={r.get('correct2wrong')}")
PY
say "===== exp_002 done ====="
