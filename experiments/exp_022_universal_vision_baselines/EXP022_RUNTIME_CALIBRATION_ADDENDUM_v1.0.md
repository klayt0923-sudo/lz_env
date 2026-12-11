# EXP022 运行耗时校准附录 v1.0（Runtime Calibration Addendum）

> **文档性质**：**仅运维时间预估的补充说明**。本文件是 `EXP022_UNIVERSAL_BASELINES_SPEC_v1.2.md`
> 的正式执行期补充（Addendum），**不修改、不替代、不改写** 原 SPEC 与任何既有产物。
> **代码锁定**：`1a446b40f15429bb46c30e9801eb7bd9f36e43cd`（本附录不改变任何源码）。
> **授权边界**：仅 **Batch 1（554 runs = 504 inner + 48 outer + 2 CLIP zeroshot，FP32 ONLY）** 获 CONDITIONAL GO；
> **Batch 2、Option B `E3-SupCon`、EXP020/021 全部冻结**。
> 生成依据：真实 GPU Smoke（物理 RTX 3090 · `cuda:0` · FP32，commit `1a446b4`，证据 commit `9bfc671`）。

---

## 1. 原始预算背景

- `EXP022_UNIVERSAL_BASELINES_SPEC_v1.2.md` 的 **Batch 1 原预算 = 12.84 h**（554 runs：504 inner + 48 outer + 2 inference）。
- 该预算的单次耗时**源自 EXP021 的 BF16 时代时间校准**：
  - 实证：`experiments/exp_021_matched_factorial/exp021_factorial.py` **第 193 行**
    `with torch.autocast(device_type="cuda", dtype=torch.bfloat16):` —— 即 EXP021 的训练前向为 **BF16 autocast**；
  - 因此 `12.84 h` 反映的是 **BF16 + 无逐轮外层验证** 的执行形态，**不能直接代表当前 FP32 ONLY 的执行耗时**。
- 精度口径裁定（本条不变）：EXP022 正式执行 **FP32 ONLY**，**禁止 BF16 / autocast / GradScaler**。
  故 `12.84 h` 保留为**历史记账值**，本次正式执行的时间规划改用本附录第 3 节。

---

## 2. 原始校准数据差异的如实披露

对 `experiments/exp_021_matched_factorial/exp021_runs.jsonl` 的复核（只读，未修改任何历史文件）：

| 口径 | 记录数 | 平均单次运行时间 | 平均实际运行 epoch 数 |
|---|---:|---:|---:|
| `tag == "inner"` 记录 | **432** | **2.235 min** | **7.576** |
| 全量记录（含 outer，用于对照） | 504 | 2.185 min | 7.576（有 curve 的 432 条） |

**必须如实说明的两点**：

1. 这 **432 条内层原始记录的实测均值 = 2.235 min**，与 SPEC v1.2 中记录的 **`1.79 min` 均值并不一致**；
2. **严禁将 `1.79 min` 表述为「已由这 432 条原始记录直接验证的均值」**。`1.79 min` 是 EXP021 报告中的
   计划/记账口径（BF16、按 432 runs / 12.9 h 反推），**不是**对原始 JSONL 逐条实测的统计结果；
   任何引用都必须注明其来源与上述差异。

> 说明：本附录不追溯修改 SPEC v1.2 的任何数字（其 `554 runs / 12.84 h` 仍作为历史记账口径保留），
> 仅在此**显式披露**「记账口径 vs 原始记录实测」的差异，供正式执行期资源排期使用。

---

## 3. 新的 FP32 运维规划（基于真实 GPU Smoke `9bfc671`）

### 3.1 实测（物理 GPU 0 · RTX 3090 24576 MiB · FP32 · `cuda:0`）

Smoke 配置：`seed=42`、`outer_fold=X`、`n_train=3548`、`n_val=2426`、`bs=32`、`epochs=1`，
**6/6 条全部成功**（rc=0，墙钟 **133 s**，峰值显存最大 **838.4 MiB** ≤ 22528 MiB 上限）。

| run | 1-epoch 实测耗时 |
|---|---:|
| `frozen_linear@dinov2_standard` | **27.6 s** |
| `frozen_linear@exp_001c` | **24.5 s** |
| `lora_ce@exp_001c` | **33.6 s** |
| `lora_bs@exp_001c`（τ=1.0，仅 Smoke 固定取值，**不进正式实验**） | **35.7 s** |
| `clip_zeroshot`（4 图前向，zh） | **0.93 s** |
| `clip_zeroshot`（4 图前向，en） | **0.76 s** |

### 3.2 运维外推区间（**规划值，非实测**）

- **`26–34 h`**：基于 Smoke 单轮实测 + 早停（`patience=3`）预期所做的**外推规划区间**；
  **并非已测得的完整 Batch 1 耗时**，启动前**无法保证**必然落入该区间。
- **线性上界推算**（最保守，不考虑早停收益）：
  - 552 条训练任务（84 frozen@std + 84 frozen@exp_001c + 84 lora_ce + 300 lora_bs）按实测单轮线性外推
    ≈ **4.97 h / epoch**；
  - 满 8 epochs ≈ **39.76 h**；
  - 加全量 CLIP 推理（按 SPEC 记账口径 12.0 min/次 × 2 次）≈ **0.4 h**；
  - ⇒ **正式运维资源预留建议：`40–45 h`**。
- **声明**：上述区间均为规划性质的外推（且线性上界基于内层折样本量，outer 折训练集更大），
  **最终耗时以正式 Batch 1 的逐条遥测（`resource.elapsed_sec`）与实际墙钟时间为准**；
  若实际耗时越过预留上界，将立即暂停并回执，不擅自扩大预算或改变协议。

---

## 4. 协议不变声明

本附录**只修订运维时间预估**，明确**不改变**以下任何一项：

| 项 | 状态 |
|---|---|
| 实验代码 | **锁定 `1a446b40f15429bb46c30e9801eb7bd9f36e43cd`**，一行不改 |
| 模型结构 / 初始化权重 | 不变（`exp_001c` = `bdd0f1e7…`、标准 DINOv2-B/14 = `0b8b82f8…`，逐 run 绑定 `weight_sha256`） |
| 学习率网格 | 不变（`lr_head ∈ {5e-4, 1e-3}`） |
| BSM `tau` 搜索网格 | 不变（`τ ∈ {0, 0.5, 1.0, 1.5}`，逐臂独立选择；**严禁**把 Smoke 的 `tau=1.0` 固定进正式实验） |
| 数据划分 | 不变（4 折 Source-LOCO、内层 3 轮 C+，EXP020 冻结划分） |
| 数据增强 | 不变（方案 B 像素空间增强：`[0,1]` 增强 + clamp → 之后 Normalize，归一化后不 clamp；仅训练路径） |
| 数值精度 | 不变（**FP32 ONLY**，禁 BF16 / autocast / GradScaler） |
| 早停 | 不变（`max_epochs=8`、`patience=3`、`min_delta=1e-3`，监控内层 `C_eval` Macro-F1，回滚最优 epoch 权重） |
| 内外层选参逻辑 | 不变（内层 JSONL 独立选参、外层 `val_ids=None` 定轮、fail-closed 零回退） |

**版本关系**：`EXP022_UNIVERSAL_BASELINES_SPEC_v1.2.md` **完整保留为历史版本**（其 `554 runs / 12.84 h` 等记账数字未被改动）；
本附录作为**正式执行期的资源预算补充**与之并行生效；两者冲突时，**资源/耗时口径以本附录为准，协议/算法口径以 SPEC v1.2 为准**。

**授权边界（当前）**：
- ✅ **Batch 1（554 runs = 504 inner + 48 outer + 2 CLIP zeroshot，FP32 ONLY，物理 GPU 0 `cuda:0`，输出 `runs_batch1/`）**：CONDITIONAL GO；
- ⛔ **Batch 2（720 runs / 32.01 h）、Option B `E3-SupCon`（300 runs / 11.17 h）**：维持冻结，须另行批准；
- ⛔ **EXP017–021 全部历史权重与结果、`223/231/256`、`HUST-OBC Y`、`val_agent`、`test_frozen`**：只读冻结；
- ⛔ 拼图 `.png` 与任何 `.pt/.pth/.bin` 权重：**永不入 Git**。

---

**附录版本**：v1.0（2026-12-11）
**父提交**：`9bfc671705fed72937a63f086b15d9c4d0a14d93`
**证据索引**（均在 `audit_telemetry/`）：`gpu_smoke_stdout.txt`、`gpu_smoke_runs.jsonl`、
`gpu_smoke_stage_meta.json`、`gpu_smoke_isolation_audit_prod.json`、`gpu_smoke_isolation_verify.txt`、
`gpu_smoke_nvidia_smi.txt`、`gpu_smoke_ckpt_manifest.json`、`gpu_smoke_evidence.json`。
