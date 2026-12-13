# EXP022 Option B · 正式 600 runs 资源预算附录（v1.0 / Wave 5b）

> 状态：**已获 GPT 批准**。本附录为 `runs_optionb/` 正式批跑的唯一预算口径，
> 与 `exp022_optionb_config.json` 的 `protocol` 一同冻结；**不含任何模型/算法协议改动**。
> 数据来源：`fd7b718` 授权的**一次性真实 GPU Smoke**（`lab-3090` GPU0，FP32 双流，非 CPU-CI）。

## 1. Smoke 实测基线（唯一真实硬件数据）

| 指标 | e3_nocontrast | e3_supcon | 备注 |
|---|---|---|---|
| 单轮（1 epoch，训练+内层评估）耗时 | **50.194 s** | **67.328 s** | `timing_breakdown.elapsed_sec`（含 val） |
| 峰值 allocated | 1327.2 MiB | 1328.9 MiB | < 22528 MiB 红线 |
| 峰值 reserved | **1718.0 MiB** | **1718.0 MiB** | 双臂一致 |
| 实际设备 | cuda:0 | cuda:0 | `cuda_available=True`，FP32 |
| 采样规模 | n_train=3548 / n_val=2426 / bs=32 | 同 | 111 批；stream A 3548 + B 3552 → 每批 concat ≈64 样本 |

Smoke 总墙钟 124 s（含主干加载/权重复核/落盘），两臂各 1 epoch，`verdict=PASS`。

## 2. 原 79.34 h 外推的三处误差来源

首版外推（Smoke 后立即给出）为 `inner 75.21h + outer 1.63h + 构建 2.50h = 79.34h`，其中：

1. **Outer 规模系数 1.792× 的误用**：Outer 阶段 `val_ids=None`（零验证），但首版按
   "inner 单轮（含 2426 例评估）" 直接乘到 Outer 的 7 个 epoch 上，等价于给 Outer 多算了一个
   评估成本（1 + 2426/3548 = **1.684×**，叠加批次/调度差异后实测系数约 **1.792×**）。
2. **验证成本比例未显式建模**：inner 每 epoch 的 val 占其单轮时间的 `2426/(2426+3548) = 40.6%`，
   首版把该比例隐含在"单轮均值"里，导致 inner/outer 混用同一系数。
3. **构建时间重复计费**：首版把"每 run 15 s 主干构建"既计入 `wall_sec` 的均值，又额外加了一次
   2.50 h 开销项，属重复计费（净影响约 −0.9 h）。

**修正口径（本附录采用）**

```
t_train_only      = 58.761 / 1.684           ≈ 34.9 s    # 去掉 val 的训练单轮
inner  = 576 × 8  × 58.761                   ≈ 75.2 h
outer  =  24 × 7  × 34.9                     ≈  1.6 h
build  ≈ 600 × 12 s                          ≈  2.0 h    # 仅构建/校验/落盘，与上两项不重叠
-------------------------------------------------------------
合计   ≈ 78.8 h  ~  80.6 h（含 5 折回滚/早停波动与 I/O 抖动上界）
```

**结论：修正粗估 ≈ 80.6 h**（区间 78.8–81.5 h）。

## 3. 批准的预算与门禁

| 项 | 值 | 实现 |
|---|---|---|
| **累计预算上限** | **306000 s = 85.0 h** | `--cumulative-budget-sec`（默认 306000） |
| **预警线** | **270000 s = 75.0 h** | `BUDGET_WARN_SEC`，超线打 `⚠` 日志但继续 |
| **窗口缓冲** | **1800 s = 30 min** | `--window-buffer-sec`（默认 1800） |
| 单窗口上限 | `--window-max-sec` 或 `--window-deadline-ts` | 二者取一，`None` 表示不限 |
| 暂停语义 | **干净暂停 + 正常退出 0** | `stop_reason = "window_budget" \| "cumulative_budget"` |
| 预算核算口径 | 累计 `timing_breakdown.wall_sec` 之和（**含失败/中断**，不含自然日等待） | `cumulative_used_sec()` |

门禁判定（每条 run 启动前）：`now + buffer + est_next > window_deadline` → 暂停；
`cumulative_used + est_next > 85h` → 暂停。`est_next` 取同阶段已成功记录 `wall_sec` 的中位数（缺省 900 s）。

## 4. 跨预约窗口 Run-Level 断点续跑

1. **以 run 为最小恢复单元**（13 元 `resume_key`：stage/arm/init/seed/fold/round/hyperparams/
   max_epochs/weight_sha256/split_version/device/is_cpu_ci_micro/protocol_hash）；
2. **`stage_meta.json` 首启冻结、跨窗口只校验不覆盖**（runner/base_runner/生产 `stage1_v2.py` 原始字节/
   配置 + 任务矩阵指纹/split manifest/`exp_001c`/方案 B 源码 SHA256 + 依赖版本 + 设备映射 + fp32）；
   任一漂移 → `assert_stage_meta_frozen()` **Fail-Closed 拒恢复**；
3. **`window_history.jsonl` 只追加**：window_id、起止/退出时刻、新增与累计成功数、本窗口与累计耗时、
   `stop_reason`、退出码、源码/配置/账本 SHA256；
4. **恢复预检 Fail-Closed**：矩阵归属、13 元键、产物完整（存在/非空/字节数/SHA256/根目录内/ckpt 身份）、
   无重复 `ok`、无 CPU-CI 与 Smoke 混入、设备一致；
5. **单写入者锁 + 原子提交**：`fcntl.flock` 拒绝并发写入；产物 tmp → `os.replace`；
   孤立 `.tmp/.partial` 归档 `quarantine/`，**绝不追加第二条同键 `ok`**；
6. **30 分钟缓冲规则**：窗口结束前保留 1800 s，杜绝"跑到一半被回收"导致的半写状态。

## 5. 协议零改动声明

本附录**仅**记录预算与恢复机制，未改动任何模型/算法/协议要素：

- 损失：`E3-noContrast` = `CE(cls)`，`E3-SupCon` = `SupCon(T=0.07, metric_dim=128)`；`λ = 1.0` **不变**；
- 采样：双流 concat 单次前向、`bs=32`、两臂共享同一 `schedule_hash` **不变**；
- LoRA：`r=8`、`alpha=16`、`dropout=0.05`、target=`qkv/proj` **不变**；
- 网格：`lr_head ∈ {5e-4, 1e-3}`、`tau ∈ {0, 0.5, 1.0, 1.5}`、3 轮、4 折、3 种子 → **600 runs 不变**；
- 早停：`max_epochs=8`、`patience=3`、monitor=`inner_C_eval_macro_f1` **不变**；
- 增强：方案 B 像素空间增强（`exp022_pixel_v1`，归一化后不 clamp）**不变**；
- FP32 ONLY **不变**；Batch 1（554/554）与已验收 Smoke 证据**零改动**。
