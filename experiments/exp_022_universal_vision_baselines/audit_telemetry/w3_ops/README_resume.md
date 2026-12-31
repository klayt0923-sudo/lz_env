# Option B · W2→W3 断点续跑 Runbook（ops/）

> 代码严格锁定 `ed09cbb`（runner SHA256 `8e6600a8…75d94`）。本目录只放**运维脚本**，
> 不参与 runner 的协议/冻结校验，也不改动 `runs_optionb/` 之外的任何证据。

## 当前（2026-12-15 23:4x CST）

- W2 在跑（tmux `exp022_ob_w2`，`--window-id W2`，`--window-deadline-ts 1797482971` = 2026-12-17T04:49:31Z）
- 已完成 292 条（nocontrast 288 + supcon 4），累计预算已用 ≈ 50.0 h / 85 h，剩 ≈ 35.0 h
- 预计 **2026-12-17T02:21Z** 触发 `PAUSED_CUMULATIVE_BUDGET`（85 h 硬锁，非故障）
- 若因外部原因（预约到点/被杀）提前结束，**两种情形都可续跑**（见下）

## 1) 优雅停止（推荐：保 session/ledger 干净）

```bash
ssh lab-3090 "bash /home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines/ops/stop_graceful.sh"
```
效果：SIGINT → 当前 run 记 `RUN_INTERRUPTED`、`SESSION_END`（exit_kind=interrupted）、
`stage_state=PAUSED_WINDOW`；窗口历史**不追加**（暂停条目只由 runner 在 budget 门禁时写）。

## 2) 硬杀/预约被回收（无需任何操作）

- 账本/记录均为 `flush+fsync` 落盘；被杀时可能有 1 条 **未闭 `RUN_START`**；
- 下次 `stage_inner` 启动时 `resume_preflight → recover_transactions` 会自动：
  补 `RUN_INTERRUPTED`（按流逝时间计费）、清理 `.tmp/.partial`（本阶段无产物）、
  `load_done_ob` 跳过已完成 run，**只重跑那一条被打断的 run**（同 seed，结果确定）。
- 已在本机用 `/tmp/ob_resume_sim` 的**字节拷贝演练**通过：292 条保留、open→0、
  下一条 = 被打断的 `e3_supcon s42 X r0 {lr_head 0.001, tau 0.0}`、预算 50.05 h 正确核定。

## 3) 续跑 W3

```bash
# 预检全 PASS 才启动；默认：窗口 38h、预算 306000、window-id W3、tmux exp022_ob_w3
ssh lab-3090 "bash /home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines/ops/launch_w3.sh"
# 自定义： bash ops/launch_w3.sh <窗口秒数> <累计预算秒> <window_id> <tmux名>
```
预检：runner SHA == `8e6600a8…`、无存活 inner 进程、state ∈ {PAUSED_*, INNER_RUNNING}、
7.1 资产只读预检 PASS、GPU0 空闲（≤2048 MiB 且 0 计算进程）。

## 4) 只读检查

```bash
ssh lab-3090 "bash .../ops/check_state.sh"
```

## 5) 预算上限（重要）

- 正式硬锁 `0 < cumulative_budget_sec <= 306000`（`assert_budget_lock` / `BUDGET_HARD_MAX_SEC`），
  且 `stage_meta` 已冻结 `budget`；**改上限需改代码 → `assert_stage_meta_frozen` 会拒绝恢复**；
- 现状：85 h 只能覆盖到 ≈ 505–510 / 576 inner（按 supcon ≈ 576–600 s/run 测速）；
  跑满 576 需 ≈ 95–97 h（+ outer 24 ≈ 3–4 h ⇒ 600 runs ≈ 98–101 h）；
- 因此**在不动代码的前提下**，W3 只能用剩余 ≈ 35 h 的额度（≈ 210 条 supcon），
  之后会再次 `PAUSED_CUMULATIVE_BUDGET`；要跑完 576 需要**另行批准预算修订**
  （会破坏已冻结 stage_meta，需要新的冻结/迁移方案）。
- 每次启动 `stage_meta` 冻结校验要求**同 env**（cuda_available=True、CUDA_VISIBLE_DEVICES=0、
  cuda_device_count=1）——CPU 上的预检会（正确地）失败，这是设计行为。
