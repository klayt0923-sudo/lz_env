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
t_train_only      = 58.761 / 1.684           ≈ 34.9 s    # 去掉 val 的训练单轮（**派生值，非独立实测**）
inner  = 576 × 8  × 58.761                   ≈ 75.2 h
outer  =  24 × 7  × 62.5                     ≈  2.92 h   # 外折定轮 7 epoch（选参 best_epoch 上限口径）
build  ≈ 600 × 12 s                          ≈  2.0 h    # 仅构建/校验/落盘，与上两项不重叠
-------------------------------------------------------------
合计   ≈ 80.1 h   （单点估计）
```

**口径声明（必须与上表一并阅读）**

1. `34.9 s` 是由 `58.761 / 1.684` **推算**出来的，**不是独立实测**的单轮耗时；
2. `40.6%（2426/(2426+3548)）` 与 `1.792×` 都是**样本量比**（验证集与训练集样本数之比），
   **不是时间比**，不能直接当成 GPU 上的耗时比例使用；
3. `outer` 使用保守单轮口径 `62.5 s/epoch`：`24 × 7 × 62.5 s ≈ 2.92 h`；
4. 早停/最优权重回滚按 **4 个外折** 计（原文"5 折回滚"为笔误，已更正）；
5. 本附录只给**单点粗估 ≈ 80.1 h**，**不再给出任何上界**（原"78.8–81.5 h 上界"已删除：
   以样本量比外推不足以支撑真上界，任何"上界"都会把未实测的假设包装成实测结论）。

## 3. 批准的预算与门禁

| 项 | 值 | 实现 |
|---|---|---|
| **累计预算上限** | **306000 s = 85.0 h** | `--cumulative-budget-sec`（默认 306000） |
| **预警线** | **270000 s = 75.0 h** | `BUDGET_WARN_SEC`，超线打 `⚠` 日志但继续 |
| **窗口缓冲** | **1800 s = 30 min** | `--window-buffer-sec`（默认 1800） |
| 单窗口上限 | `--window-max-sec` 或 `--window-deadline-ts` | 二者取一；**正式必须给出有限截止**（禁止无限窗口） |
| 暂停语义 | **干净暂停 + 正常退出 0** | `stop_reason = "window_budget" \| "cumulative_budget"` |
| 预算核算口径 | **会话级墙钟**：已闭环会话的 `session_wall_sec` 之和 + 当前会话流逝时间（Run 级 `wall_sec` 仅性能遥测，**不再叠加**；含阶段初始化/失败/中断/重启，不含自然日等待） | `session_usage_sec()` / `cumulative_used_sec()` |
| 会话标识 | 每次窗口 `SESSION_START` 生成唯一 `session_id` 并持久化；旧未闭环会话按「最后可信心跳 - 开始 + 一次保守估计」核定（**不再有 1350 s 固定截断**）；无可信心跳 ⇒ `BudgetUncertainError` Fail-Closed（干净暂停 + 人工确认保守计费） | `new_session_id()` / `session_usage_sec()` |
| 正式硬锁 | `0 < 累计预算 <= 306000 s`、`窗口缓冲 >= 1800 s`、窗口截止必须可解析为有限时刻 | `assert_budget_lock()` |

门禁判定（每条 run 启动前）：`now + buffer + est_next > window_deadline` → 暂停；
`cumulative_used + est_next > 85h` → 暂停。`est_next` 取同阶段（优先同臂）已成功记录的
**`max(最大值, P90) × 1.15`**（**弃中位数**：中位数会系统性低估重尾分布的长 run）。
暂停时持久化阶段状态 `PAUSED_WINDOW / PAUSED_CUMULATIVE_BUDGET`，正常退出 0；
`window_history.jsonl` 的"完成"条目只在 `assert_stage_complete()` 通过之后追加
（暂停条目即时追加，保留暂停原因）。

## 4. 跨预约窗口 Run-Level 断点续跑

1. **以 run 为最小恢复单元**（13 元 `resume_key`：stage/arm/init/seed/fold/round/hyperparams/
   max_epochs/weight_sha256/split_version/device/is_cpu_ci_micro/protocol_hash）；
2. **`stage_meta.json` 首启冻结、跨窗口只校验不覆盖**（runner/base_runner/生产 `stage1_v2.py` 原始字节/
   配置 + 任务矩阵指纹/split manifest/`exp_001c` 与权重清单 SHA256/方案 B 源码 SHA256 +
   **图像缓存路径/字节数/指纹** + 依赖版本 + 设备映射 + **物理 GPU UUID/PCI Bus** + fp32 +
   累计/预警/缓冲预算）；
   任一字段漂移 → `assert_stage_meta_frozen()` **Fail-Closed 拒恢复**；正式入口另需
   `CUDA_VISIBLE_DEVICES=0` 且为授权 GPU0（`assert_formal_gpu_lock()`）；
3. **`window_history.jsonl` 只追加**：window_id、起止/退出时刻、新增与累计成功数、本窗口与累计耗时、
   `stop_reason`、退出码、源码/配置/账本 SHA256；
4. **跨阶段恢复预检 Fail-Closed**：严格读 JSONL（损坏/截断立即报错）、原始账本先判
   （非 `inner/outer` 或异 arch 直接拒，禁先过滤）、逐记录按**其自身 stage** 核验矩阵归属、
   产物完整（存在/非空/字节数/SHA256/根目录内/**ckpt 完整内嵌身份**）、无重复 `ok`、无 CPU-CI
   与 Smoke 混入、设备一致；阶段门槛：`Inner` 只允许合法 Inner，`Select/Outer` 要求完整
   576 条 Inner，`Outer` 允许 0..24 条合法 Outer；
5. **单写入者锁 + 原子提交 + 事务恢复（W5.2-T1/T2）**：`fcntl.flock` 拒绝并发写入
   （`inner/select/outer` 全部持锁，`select` 另需 `INNER_COMPLETE` 状态）；成功记录用
   Option B 内部 `append_jsonl_durable()`（flush + fsync，**不动冻结的 `exp022_runner.py`**）落盘；
   账本按**唯一 `attempt_id`** 配对终态（`run_identity` 固定，同一任务的重试互不遮蔽）；
   恢复**先协调成功记录**：① 成功记录有效、仅缺 `RUN_COMMIT` ⇒ 补记 `recovered_commit`
   （**保留产物、不重训**）；② 成功记录存在但产物缺失/损坏 ⇒ **保留现场 Fail-Closed**；
   ③ 无成功记录 ⇒ 归档已重命名孤立 `.pt/.tsv` 与 `.tmp/.partial` 到 `quarantine/`
   并关闭该尝试（同 seed 重跑由恢复键触发），**绝不覆盖已提交成功产物、绝不追加第二条同键 `ok`**；
6. **30 分钟缓冲规则**：窗口结束前保留 1800 s，杜绝"跑到一半被回收"导致的半写状态；
7. **启动前资产硬锁（W5.2-7.1）**：正式模式禁止 `EXP022_OB_IMG_CACHE` 覆盖真实图像缓存路径，
   并要求 `stage1_v2.IMG_CACHE` 与 `exp020_split_manifest.json` 存在；独立只读预检
   `exp022_optionb_asset_preflight.py` 提供**流式全文件 SHA256**（零图像解码/零模型/零 GPU），
   证据见 `optionb_asset_preflight.json`；
8. **恢复记录逐条一致性（W5.2-7.2）**：`resume_preflight()` 与 `load_done_ob()` 对每条恢复记录
   统一校验当前协议指纹、权重 SHA256、设备、数据规模（含 Outer 冻结锚定）与 curve 有限分数，
   不匹配**直接报错**（禁止静默跳过旧协议记录）。

## 5. 协议零改动声明

本附录**仅**记录预算与恢复机制，未改动任何模型/算法/协议要素：

- 损失：`E3-noContrast` = `CE(cls)`，`E3-SupCon` = `SupCon(T=0.07, metric_dim=128)`；`λ = 1.0` **不变**；
- 采样：双流 concat 单次前向、`bs=32`、两臂共享同一 `schedule_hash` **不变**；
- LoRA：`r=8`、`alpha=16`、`dropout=0.05`、target=`qkv/proj` **不变**；
- 网格：`lr_head ∈ {5e-4, 1e-3}`、`tau ∈ {0, 0.5, 1.0, 1.5}`、3 轮、4 折、3 种子 → **600 runs 不变**；
- 早停：`max_epochs=8`、`patience=3`、monitor=`inner_C_eval_macro_f1` **不变**；
- 增强：方案 B 像素空间增强（`exp022_pixel_v1`，归一化后不 clamp）**不变**；
- FP32 ONLY **不变**；Batch 1（554/554）与已验收 Smoke 证据**零改动**。
