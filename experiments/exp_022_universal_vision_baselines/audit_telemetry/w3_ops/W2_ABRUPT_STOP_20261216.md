# W2 中止记录（2026-12-16 10:17 CST）

> 用户指令：停掉进程。核查时进程**已不在**（tmux server 已无、无 python、GPU0 已释放）。

## 停止方式：abrupt（非优雅）

- driver log 无 `STOP_REASON` / `Traceback` / `Error`（`grep` 计数 0）；最后一条打印 `inner 360/576`；
- ledger：`SESSION_START 2 / RUN_START 363 / RUN_COMMIT 362 / SESSION_END 1` → **W2 会话无 `SESSION_END`**
  （session `sess-11c15721…`），**1 条未闭尝试**：`RUN_START` @ **2026-12-16T02:12:32Z**，
  `arm=e3_supcon, seed=42, fold=L, inner_round=0`（尚未完成）；
- `stage_state` 仍为 `INNER_RUNNING`（W2，since 12-15 22:49:39 CST）；
- 时间：最后一次 `RUN_START` 02:12:32Z，核验时点 02:17:50Z（约 5 分钟前进程消失；疑似外部 SIGKILL/杀 tmux）。

## 停止时数据（均 durable 落盘）

| 项 | 值 |
|---|---|
| n_ok | **362 / 576（62.8%）** = `e3_nocontrast` 288 + `e3_supcon` 74 |
| quarantine | 0 文件 |
| window_history | 1 条（仅 W1；中止不追加窗口条目，符合 runner 设计） |
| 账本 | attempt_id 363 个，open 1（即上述被打断的 `e3_supcon s42 L r0`） |
| 预算 | used **218 652.2 s = 60.74 h / 85 h**（含 W2 会话核定；W2 会话核定值将稳定在约 60.9 h），剩余 24.26 h |
| GPU0 | 61 MiB / 0% —— **已释放**（GPU1 他人任务 773485 未触碰） |

## 续跑：无需人工清理，下次启动自愈

下次 `stage_inner` 经 `resume_preflight → recover_transactions` 会自动：
补 `RUN_INTERRUPTED`（该 attempt 按流逝计费）、`load_done_ob` 跳过已完成 362 条、
**只重跑被打断的 `e3_supcon s42 L r0`**。该路径已在 12-15 用 `/tmp` 字节拷贝演练验证。
若要在不启动训练的前提下**现在就把状态收敛为 `PAUSED_WINDOW`**（写一条 `RUN_INTERRUPTED`），
可另行指示，我按指令执行。
