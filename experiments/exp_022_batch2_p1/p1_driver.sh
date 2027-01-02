#!/bin/bash
# EXP022 Batch 2 P1 驱动：6 配置按序 inner -> select -> outer；时间门禁；断点续跑
set -u
EXT=/home/lhdx/r08/exp022_batch2_p1
PY=/home/lhdx/miniconda3/envs/lz_env/bin/python
LOG="$EXT/p1_driver.log"
DEADLINE_TS="${DEADLINE_TS:-0}"
BUFFER_SEC="${BUFFER_SEC:-1800}"
cd "$EXT" || exit 9
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export PYTHONPATH="$EXT:/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines:/home/lhdx/r08/exp022_optionb/experiments/exp_020_cross_carrier_repr"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
_log() { echo "$(date -u +%FT%TZ) [p1-driver] $*" >> "$LOG"; }
_log "DRIVER_START deadline_ts=$DEADLINE_TS buffer=$BUFFER_SEC"
METHODS=(dinov2_std_lora_ce dinov2_std_lora_bs convnext_base swin_base clip_vit_b16 dinov2_exp001c_full_ft)
for M in "${METHODS[@]}"; do
    NOW=$(date +%s)
    if [ "$DEADLINE_TS" -gt 0 ] && [ $((NOW + BUFFER_SEC)) -ge "$DEADLINE_TS" ]; then
        _log "TIME_STOP_AT_METHOD_BOUNDARY before=$M"; break
    fi
    _log "PREPARE $M UTC=$(date -u +%FT%TZ)"
    timeout 300 "$PY" exp022_b2_p1_runner.py --stage prepare --method "$M" >> "$LOG" 2>&1
    PRC=$?
    if [ "$PRC" -ne 0 ]; then _log "SKIP $M prepare_rc=$PRC"; continue; fi
    _log "METHOD_START $M UTC=$(date -u +%FT%TZ)"
    "$PY" exp022_b2_p1_runner.py --stage method --method "$M" --device cuda:0 \
        --deadline-ts "$DEADLINE_TS" --buffer-sec "$BUFFER_SEC" >> "$LOG" 2>&1
    RC=$?
    _log "METHOD_END $M rc=$RC UTC=$(date -u +%FT%TZ)"
    if [ "$RC" -eq 0 ]; then
        "$PY" exp022_b2_p1_runner.py --stage summary --method "$M" >> "$LOG" 2>&1
        _log "SUMMARY_APPENDED $M"
    elif [ "$RC" -eq 4 ]; then
        _log "TIME_STOP_INSIDE $M -> break"; break
    elif [ "$RC" -eq 5 ]; then
        _log "FAIL_CLOSED_SELECTION $M -> break"; break
    else
        _log "METHOD_ERROR $M rc=$RC -> continue next"
    fi
done
_log "DRIVER_DONE UTC=$(date -u +%FT%TZ)"
exit 0
