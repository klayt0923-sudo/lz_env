# W1 HOLD 决策记录（2026-12-14）

> 决策人：用户 · 选项 **②**
> 记录时间：2026-12-14T02:5x Z（UTC）
> 执行人：agent（仅记录，不改协议/预算/代码）

## 决策

**让 Window 1 到点自然暂停，不启动 Window 2。**
已完成的 `e3_nocontrast` Inner 记录（目标 288 条）**仅作校准与后续复用数据**保留，
不再继续占用 GPU0 推进 576 矩阵。

## 到点暂停后的预期状态（由 runner 自动完成，无需人工干预）

| 项 | 预期值 |
|---|---|
| `runs_optionb/stage_state.json` | `state = PAUSED_WINDOW`，`stop_reason = window_budget` |
| `runs_optionb/window_history.jsonl` | **+1 条**（`stop_reason=window_budget`、`exit_code=0`、`stage_state=PAUSED_WINDOW`） |
| `attempt_ledger.jsonl` | `SESSION_END`（`exit_kind=paused`、`session_wall_sec≈50 h`） |
| driver log | `[optionb] STOP_REASON=window_budget（干净暂停，正常退出 0）` |
| 退出码 | **0**（干净暂停，不是失败） |
| `quarantine/` | 应为 0 文件 |
| 累计预算 | ≈ 180 000 s（50 h）/ 306 000 s，剩 ≈ 35 h 未使用 |

暂停后**不会自动重启**（无调度器）；GPU0 释放。

## 数据可用性

- 已完成记录是**正式、可复用**的：13 元恢复键 + 协议指纹 + 产物校验全部通过；
- 暂停时若已有少量 `e3_supcon` 记录（部分臂），它们是**有效且可续跑**的正式记录，
  按审计纪律**不删除、不改写**；该臂不完整，因此**不参与任何聚合/统计**；
- 复用方式：任何新窗口用同一命令（换 `--window-id` / 新 `--window-deadline-ts` /
  按剩余预算给 `--cumulative-budget-sec`）即按恢复键自动跳过已完成 run：

```bash
cd /home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines
unset EXP022_OB_CONFIG EXP022_OB_SANDBOX_ROOT EXP022_OB_IMG_CACHE
export PATH=/home/lhdx/miniconda3/envs/lz_env/bin:$PATH
DEADLINE_TS=$(($(date +%s) + <窗口秒数>))
tmux new-session -d -s exp022_ob_w2 "bash run_w1_driver.sh ${DEADLINE_TS}"   # 参数同上，仅窗口不同
```

## 若后续决定继续（需先批准的预算修订）

实测（`e3_nocontrast`，97 条）：**596.6 s/run**（median 595.1、P90 786.8）。
按 GPU Smoke 臂比 1.341 推 `e3_supcon` ≈ 800 s/run：

| 阶段 | 估计 |
|---|---|
| Inner 288 nocontrast | ≈ 47.7 h（**已完成部分**：97 条 ≈ 16.1 h） |
| Inner 288 supcon | ≈ 64 h |
| Outer 24 | ≈ 4 h |
| **600 runs 合计** | **≈ 100–116 h**（当前已批上限 85 h → 缺口 15–31 h） |

结论：继续推进前需要**重写预算附录并批准新上限（≈ 120 h）**，否则会在 ~455/576 处
被 85 h 累计上限干净暂停。
