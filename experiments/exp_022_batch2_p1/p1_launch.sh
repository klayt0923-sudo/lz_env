#!/bin/bash
# EXP022 Batch 2 P1 启动：写 P1_LAUNCH.txt + tmux exp022_b2_p1
set -u
EXT=/home/lhdx/r08/exp022_batch2_p1
NOW=$(date +%s)
DEADLINE_TS="${DEADLINE_TS:-$((NOW + 46 * 3600))}"
BUFFER_SEC="${BUFFER_SEC:-1800}"
cat > "$EXT/P1_LAUNCH.txt" <<EOF
EXP022_B2_P1_LAUNCH
NOW_UTC=$(date -u -d @$NOW +%FT%TZ)
NOW_CST=$(TZ=Asia/Shanghai date -d @$NOW +%FT%T%z)
DEADLINE_RULE=now+46h 占位（平台租期 CLI 不可读；旧租期待平台页面确认）
DEADLINE_TS=$DEADLINE_TS
DEADLINE_UTC=$(date -u -d @$DEADLINE_TS +%FT%TZ)
DEADLINE_CST=$(TZ=Asia/Shanghai date -d @$DEADLINE_TS +%FT%T%z)
BUFFER_SEC=$BUFFER_SEC
CUDA_VISIBLE_DEVICES=0
WORKDIR=$EXT
CONFIGS=dinov2_std_lora_ce -> dinov2_std_lora_bs -> convnext_base -> swin_base -> clip_vit_b16 -> dinov2_exp001c_full_ft
EOF
cat "$EXT/P1_LAUNCH.txt"
cd "$EXT" || exit 9
chmod +x "$EXT/p1_driver.sh" 2>/dev/null || true
if tmux has-session -t exp022_b2_p1 2>/dev/null; then echo "tmux exp022_b2_p1 已存在"; exit 3; fi
tmux new-session -d -s exp022_b2_p1 "cd $EXT && DEADLINE_TS=$DEADLINE_TS BUFFER_SEC=$BUFFER_SEC bash $EXT/p1_driver.sh >> $EXT/p1_driver.log 2>&1"
sleep 4
tmux ls
ps -eo pid,etime,args | grep -E 'exp022_b2_p1_runner|p1_driver' | grep -v grep | head -4 | cut -c1-170
