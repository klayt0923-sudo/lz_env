# AUDIT LOG —— 封存分区访问审计（正式记录）

本文件为**只增不改**的合规审计日志。所有涉及封存分区（`val_agent` / `test_frozen` / HUST `Y` 源）的访问、事故与处置均在此登记。

---

## A-001 ｜ exp_006a：`test_frozen` 被误访问（EXPOSED）

| 字段 | 内容 |
|---|---|
| 登记时间 | 2026-11-28 |
| 实验 | `exp_006a_hetero_experts_gate_h`（分支 `exp/006a-hetero-experts-gate-h`，HEAD `3a6c31c`） |
| 触发脚本 | `train_baseline.py`（该版本**收尾阶段无条件**执行 `JianduDataset(..., "test_frozen")` 一次性评估，无任何开关可关闭） |
| 触发次数 | **2 次**：`ConvNeXt_80_s42`（2026-11-27 ≈23:31）、`Swin_80_s42`（2026-11-28 ≈00:29） |
| 读取规模 | `test_frozen` 共 **5,919 张**（每次全量评估一遍） |
| 原始日志（保持原样，未篡改） | 见各实验 `metrics_*.json` 中的 `test_frozen` 与 `test_frozen_calibrated` 字段；Swin 输出为 `balanced_top1=0.7861 / balanced_macro_f1=0.7409` |
| 是否参与选参 | **否**。`best_val_macro_f1.pt` 与温度 `T*` 均由 `val_model`（3,056 张）决定；`test_frozen` 指标仅被打印并写入 JSON，**未参与任何模型选择、超参调整或路由决策** |
| 是否参与本轮回执 | **否**。exp_006a 的 GATE H 判定完全基于 `agent_train`（2,621 张）的折外预测，`test_frozen` 的任何数值都未进入结论 |
| `val_agent` | **未访问**（Dataset 层直接抛 `SealedSplitError`；日志与堆栈均无该分区） |
| HUST `Y` 源 | **未访问** |
| 影响范围 | 仅限 `ConvNeXt_80_s42` 与 `Swin_80_s42` 两个模型；**DINOv2 系（`B0` / `S1` / `S3` / `HR2-336` / `s3407` / `s2026`）对 `test_frozen` 仍然干净** |

### 正式声明

> 自本条目起，`Jiandu-254` 的 `test_frozen`（5,919 张）**不再被视为未碰的最终确认集**。
> 其正式状态为：**`EXPOSED_BENCHMARK_SPLIT` — NOT PRISTINE CONFIRMATION SET**。
> 任何后续实验与论文终稿**不得**再以 `test_frozen` 作为"首次接触"的确认集来宣称泛化性能；
> 一次性终检须改用 **HUST-OBC `Y`（殷契文渊）源**或另行定义的确认集，并在论文 limitations 中如实披露本事件。

### 工程处置（A-001 的修复）

1. `train_baseline.py` 已改为**默认不评估 `test_frozen`**，仅当显式传入 `--allow-test-frozen` 时才执行；
2. `--export-logits` 的默认导出分区由 `("train_policy","val_model","test_frozen")` 改为 `["train_policy","val_model"]`，仅在 `--allow-test-frozen` 时才追加 `test_frozen`；
3. 新增单测 `tests/test_no_test_frozen_default.py`：断言默认参数下 `allow_test_frozen is False`、源码中 `JianduDataset(..., "test_frozen"` 的每一处调用都被 `if args.allow_test_frozen` 保护、且默认分支写入 `{"skipped": True}`。

---

## A-002 ｜ 封存状态总表（截至 exp_007）

| 分区 / 数据源 | 规模 | 状态 | 备注 |
|---|---:|---|---|
| `agent_train` | 2,621 | 已开闸（专供 Agent 实验） | exp_005 / exp_006a 使用 |
| `val_agent` | 3,056 | **封存** | 迄今零访问 |
| `test_frozen` | 5,919 | **EXPOSED_BENCHMARK_SPLIT** | 见 A-001，不再作为 pristine 确认集 |
| HUST-OBC `Y`（殷契文渊） | 1,697 | **封存** | 仅统计覆盖，不进入任何开发折/支持集 |
