# W1 到点暂停 · 只读验收（2026-12-15）

> 决策：用户选项 ②（到点自然暂停、只保留已完成数据作校准/复用、不启 W2）
> 本文件为**只读验收记录**；验收过程未写入 `runs_optionb/` 任何文件。

## 1. 结论：干净暂停，arm1 恰好 288 条完整（零部分臂）

| 项 | 实测 |
|---|---|
| 暂停时刻 | 2026-12-15 **19:53:34 CST**（= 11:53:34Z，比 deadline 早 44 min，30 min 缓冲 + 保守估计触发，符合设计） |
| `stage_state.json` | `state = PAUSED_WINDOW`，`stop_reason = window_budget`，`window_id = W1`，`n_new = 288` |
| `window_history.jsonl` | **1 条**（`stop_reason=window_budget`、`exit_code=0`、`n_ok_cumulative=288`、`window_elapsed_sec=177358.8`、`cumulative_used_h=49.266`） |
| ledger | `SESSION_START 1 / RUN_START 288 / RUN_COMMIT 288 / SESSION_END 1`，**open START = 0**，attempt_id 288 个 |
| `quarantine/` | **0 文件** |
| driver log | `STOP_REASON=window_budget（干净暂停，正常退出 0）`；无 Traceback/Error/FAIL |
| GPU0 | **62 MiB / 0%**（已释放）；tmux 会话随 driver 退出结束（`no server running`） |
| 累计预算 | **177 358.8 s = 49.27 h / 85 h**，剩余 **35.73 h**（未动用） |
| 冻结校验 | window_history 记录的 `runner=8e6600a8…`（ed09cbb）、`config=15e9c2fe…` 与生产树一致 |

## 2. 数据完整性（288 条 `e3_nocontrast` Inner）

| 维度 | 实测 |
|---|---|
| 总数 | **288 / 288**（arm1 完整；`e3_supcon` 0 条 —— 暂停正好落在臂边界） |
| 键唯一性 | 288 条，13+1 元恢复键唯一，**重复 0** |
| 分配 | folds X/G/H/L = **72/72/72/72**；seeds 42/43/44 = **96/96/96**；rounds 0/1/2 = **96/96/96** |
| 全局一致性 | **12/12 组**通过 production 模式 `_check_global_consistency`（device cuda:0 / weight `bdd0f1e7…` / split `exp020_frozen_source_loco_v1` / fp32 / protocol `e230d6eb…` 全部单一取值） |
| A+ 选参重算 | **12/12 组** `select_inner_params_ob(mode="production")` 无报错（只读试算，未落盘；`selection.json` 仍未生成） |
| 分数 | mean **0.8130**，range 0.7502–0.8900；`best_epoch` ∈ 2..8；`epochs_run` mean 7.62；早停 152/288；curve 无 NaN/Inf |
| 墙钟 | mean **615.8 s** / median 600.9 / P90 816.0 / max 968.2（288 条） |
| 产物 | inner 按设计不存 ckpt（`ckpt/`、`preds/` 均 0 文件）；`runs.jsonl` 2.2 MB，`runs_optionb/` 2.4 MB |

## 3. 校准数据（A+ 选参试算，读 `e3_nocontrast` 288 条）

| fold | seed 42 (lr / tau / best_epoch / mean) | seed 43 | seed 44 |
|---|---|---|---|
| X | 1e-3 / 1.0 / 8 / 0.79873 | 1e-3 / 1.5 / 7 / 0.80031 | 1e-3 / 1.5 / 4 / 0.79914 |
| G | 1e-3 / 1.0 / 8 / 0.80110 | 1e-3 / 1.5 / 8 / 0.80122 | 1e-3 / 1.5 / 8 / 0.81029 |
| H | 1e-3 / 1.5 / 7 / 0.80449 | 1e-3 / 1.5 / 8 / 0.80733 | 5e-4 / 1.5 / 8 / 0.81393 |
| L | 1e-3 / 1.5 / 7 / 0.86099 | 5e-4 / 1.5 / 6 / 0.86401 | 1e-3 / 1.5 / 6 / 0.86645 |

- `tau*` 绝大多数落在 **1.5**（12 组中 11 组），`lr*` 以 1e-3 为主（9/12）；
- `best_epoch` 在 **4–8** 波动（3 组取 6、3 组取 7、5 组取 8）；
- 折间分数差异明显（X/G/H ≈ 0.80，L ≈ 0.865），供后续预算/统计口径校准参考。

## 4. 复用时点（如将来获准继续）

- 当前窗口状态允许直接续跑：`stage_inner` 新窗口会经 `resume_preflight` 校验 288 条、
  按 13 元键跳过已完成 run，从 `e3_supcon` 第一条开始（`e3_nocontrast` 不再重跑）；
- **需先批准**：预算上限从 85 h 上调（实测：nocontrast 596.6→615.8 s/run，
  supcon 推 ≈800 s/run，600 runs 合计 ≈ 100–116 h），否则会在 ~455/576 被累计上限暂停；
- 重启命令模板见 `W1_HOLD_DECISION.md`（换 `--window-id` / deadline / 剩余预算）。
