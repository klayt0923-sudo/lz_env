# EXP022 E4 · PSRG 汇聚头实验规格（v1.1 / prep；含 RC-SupCon 扩展）

> 状态：**prototype / prep**（纯 CPU，零 GPU，零 Option B 干扰）。本规格锁定 E4 的**两类变量**——
> ① token 汇聚头（Mean / SimpleAttn / PSRG / Edge-only）；② Stream B 辅助损失的**权重口径**
> （`supcon` / `rc_supcon` 双层可靠性归一化，见
> `EXP022_E4_RC_SUPCON_ADDENDUM_v1.0.md`）。主损失、双流采样、增强、LoRA、早停、选参与
> 外层推理**全部沿用 Option B**（`feat/exp022-optionb-sota-prep @ ed09cbb`），保证严格可比；
> 冻结的 `OB.l_supcon()` **零改动**（RC 为新增模块）。
> 基线：`exp_001c`（冻结权重 `bdd0f1e7…c5d`）· 数据：`exp020_frozen_source_loco_v1`
> （4 折 X/G/H/L × 3 种子 42/43/44 × 3 轮 Inner）。

## 1. 实验目的与唯一变量

固定「特征 = 256 个 patch token」与全部训练协议，仅替换 **token → 图像向量** 的汇聚方式：

| 臂 | 汇聚 | Stream B 辅助损失 | 说明 |
|---|---|---|---|
| `e4_attn_ce` | SimpleAttn | CE | 仅语义注意力的对照（无像素先验） |
| `e4_attn_supcon` | SimpleAttn | SupCon | 同上，SupCon 配对 |
| `e4_psrg_ce` | **PSRG** | CE | 语义 + 像素边缘先验 − 孤立惩罚 |
| `e4_psrg_supcon` | **PSRG** | SupCon | 主实验臂（等权 SupCon） |
| `e4_psrg_rc_supcon` | **PSRG** | **RC-SupCon** | 主实验臂（双层可靠性归一化权重） |
| `e4_edge_supcon` | Edge-only | SupCon | 消融：**去语义**，只剩像素边缘先验 |

**Mean 基线（禁 CLS）**：`h_out = mean_i(h_i)`，只对 **patch token** 取均值；
实现上强制 `n_tokens == grid² == 256`，**绝不读取、也绝不切掉 CLS token**（`assert_no_cls`）。

## 2. 冻结数学

输入恒为「**同次增强后、Normalize 前**的 `[0,1]` 像素」`x01 ∈ R^{B×3×224×224}`；
像素先验是纯确定性算子，**不消耗任何 generator**（增强 RNG 日程与 Option B 逐位一致）。

### 2.1 像素边缘先验（16×16 patch，每 patch 14×14=196 像素）

```
gray      = (1/3) Σ_c x01[:, c]                                   # [B,1,224,224]
Gx, Gy    = conv2d(reflect_pad(gray,1), Sobel_x/8), (…, Sobel_y/8) # Sobel 核和 ÷8
E_i       = sqrt( (1/196) Σ_{p ∈ patch_i} (Gx² + Gy²) + ε² ) − ε    # ε = 1e-6
φ_i       = E_i / (E_i + Ē + ε),   Ē = mean_i E_i                  # 256 维
```

### 2.2 局部孤立惩罚（16×16 网格，有效 8 邻域，非周期）

```
m_i = ( Σ_{j ∈ N8(i), j 有效} φ_j ) / |N8(i)|
η_i = max(0, φ_i − m_i)           # 边界 5 邻居 / 角 3 邻居，绝不跨边界回绕
```

### 2.3 语义显著性与打分

```
ψ_i = uᵀ LN₀(h_i),  u ∈ R^768 ~ N(0, 0.01²),  LN₀ = LayerNorm(无仿射)
PSRG       : r_i = ψ_i + a·φ_i − c·η_i,   a = softplus(θ_a), c = softplus(θ_c)   # a₀=1, c₀=0.5
SimpleAttn : r_i = ψ_i
Edge-only  : r_i = a·φ_i
```

### 2.4 融合（三种非 Mean 模式统一）

```
h_out = (1 − α)·mean_i(h_i) + α·Σ_i Softmax(r_i / τ_p)·h_i,   α = sigmoid(θ_α)   # α₀=0.1, τ_p=1.0
```

`α₀ = 0.1` 使初始状态**几乎等价于 Mean**（训练从基线附近出发），`τ_p` 固定为 1.0（非参数）。
SimpleAttn **没有** `a/c` 参数、Edge-only **没有** `c` 参数：遥测字段一律写 `null`（**禁止 NaN**），
所有 JSON 落盘强制 `json.dumps(..., allow_nan=False)`。

### 2.5 新增参数量（严格锁定，测试逐项精确核对）

| 模式 | 组成 | 参数量 |
|---|---|---|
| Mean | — | **0** |
| SimpleAttn | `u(768) + θ_α(1)` | **769** |
| PSRG | `u(768) + θ_a(1) + θ_c(1) + θ_α(1)` | **771** |
| Edge-only | `θ_a(1) + θ_α(1)` | **2** |

`u` 用**固定种子**的 `N(0, 0.01²)` 初始化（可复现，且前向不含随机）；`θ_a = softplus⁻¹(1.0)`、
`θ_c = softplus⁻¹(0.5)`、`θ_α = logit(0.1)` 使初值恰为 `(a,c,α) = (1.0, 0.5, 0.1)`。

## 3. 运行矩阵（288 runs）

**6 臂 × 48 = 288**：核心 5 臂（attn / psrg / psrg_rc × ce/supcon）= **240**，Edge-only 1 臂 = **48**。

| 维度 | 取值 | 每臂条数 |
|---|---|---|
| Inner | 4 折 × 3 种子 × 3 轮 × **1 个继承超参组合** | 36 |
| Outer | 4 折 × 3 种子 | 12 |
| 合计 | | **48** |

总计 `Inner 216 + Outer 72 = 288`；输出命名空间 `runs_e4/`（正式）与 `runs_e4_smoke/`（冒烟），
与 Option B 的 `runs_optionb*` **物理隔离**（写入即被 `e4_guard()` 拒绝）。

## 4. A+ 选参（两层）

1. **超参层（继承）**：`lr_head`、`tau` 直接继承 Option B 的 `selection.json`（同
   `(arm_family, seed, fold)`；`ce` 臂 ← `e3_nocontrast`，`supcon` 臂 ← `e3_supcon`，
   Edge-only ← `e3_supcon`）。E4 **不重跑** 8 组合网格 → Inner 只有 1 个超参组合。
2. **epoch 层（独立）**：E4 用自己的 3 轮 Inner 记录做 epoch 选择——
   `max_epochs=8 / patience=3 / min_delta=0.001`，监控 `inner_C_eval_macro_f1`，
   按 3 轮 `inner_val` 曲线的 epoch 均值取最大者作为 Outer 的定轮数；
   **不继承** Option B 的 `best_epoch`。

**A+ 边界**：继承只到 `(lr_head, tau)` 与配对基准选择；**epoch 与可靠性权重一律独立**，
且不得反向影响 Option B 的选参。任一层缺失或数值不一致 → `Fail-Closed`（不做静默回退）。

## 5. 统计口径（v1.1 重写）

1. **Head / Medium / Tail 三桶（冻结）**：沿用 `stage1_v2.frozen_buckets`（EXP020 冻结、只读）；
   桶归属在数据冻结时一次性写入 `selection.json`，评测期间**不得重算**（禁止按测试集重分桶）；
   桶由 Inner train 的类别支持决定，**绝不读取 Outer 测试标签**。
2. **来源覆盖度（按当前 Outer Train 统计）**：类 `c` 在**当前 Outer Train Query** 中出现的
   不同来源数 → `0 = Unseen`、`1 = Single-source`、`>= 2 = Multi-source`；逐类报告支持数与覆盖度，
   并给出覆盖度分布（0/1/>=2）表级统计。
3. **单来源尾类 = `Single-source ∩ Tail`**：`Single-source` 依据当前 Outer Train 覆盖度，
   `Tail` 依据冻结桶；该交集**单独一列**报 macro-F1 与支持数，**不并入** head/tail 主表。
4. **Unseen 单独报告**：当前 Outer Train 支持数为 0 的类单独报支持数与命中率，
   **不并入 macro-F1、不静默丢弃**。
5. **Group-Cluster 配对 Bootstrap（B = 10000）**：cluster = `qgrp`（同组样本整体重采样，
   保持组内相关结构）；同一重采样索引同时作用于 E4 臂与其**配对**的 Option B 臂
   （同 fold、同 seed）；统计量 `Δmacro-F1`，95% percentile CI，seed = 20261213。
6. **Holm 多重比较校正**：family = 全部 `(arm × bucket)` 对比（head/medium/tail/
   single-source-tail/unseen 各桶与总体），`α = 0.05`，报校正后 p 与是否拒绝。
7. **分种子计算、不拼接**：`Δ` 与 CI **逐种子独立**算完再报告；**禁止跨种子拼接/池化**；
   如需汇总，只能对已算好的逐种子点估计做 `均值 ± 范围`并显式标注 `n = 3 种子`。

## 6. 不变项（红线）

- 主损失 `L_BS(τ)`、`λ·L_aux`（λ=1.0）、`T=0.07`、`metric_dim=128` **不变**；
- 双流 concat **单次前向**、两路独立增强 generator、共享 `schedule_hash` **不变**；
- 增强为方案 B（归一化后不 clamp）、训练期专用 **不变**；
- LoRA `r=8/alpha=16/dropout=0.05/target=qkv+proj`、`FP32 ONLY` **不变**；
- `max_epochs=8 / patience=3 / min_delta=0.001 / 早停回滚` **不变**；
- **零触碰**：`exp022_runner.py`、`exp022_pixel_augment.py`、`exp022_optionb_runner.py`、
  `exp022_optionb_config.json`、`runs_optionb*`、`runs_batch1`、`runs_smoke`、EXP020/021。

## 7. 交付物与验收（prep 轮）

| 文件 | 作用 |
|---|---|
| `EXP022_E4_PSRG_SPEC_v1.0.md` | 本规格 |
| `exp022_e4_config.json` | 5 臂 / 240 runs / 协议与统计口径 |
| `exp022_e4_psrg.py` | 冻结数学（先验 / 孤立惩罚 / 打分 / 融合 / 参数计数） |
| `exp022_e4_runner.py` | 复用 Option B 调度/事务/隔离组件；Pooling Head 接入优化器、梯度遥测、早停回滚、Ckpt 完整身份、Outer 推理；`--stage dry-run` |
| `exp022_e4_rc_supcon.py` | RC-SupCon（双层可靠性归一化；不改 `OB.l_supcon`） |
| `EXP022_E4_RC_SUPCON_ADDENDUM_v1.0.md` | RC-SupCon 数学/命名/退化性/288 矩阵/A+ 边界 |
| `test_exp022_e4_cpu.py` | **26** 项强制纯 CPU 合成测试（原 14 + RC-01..RC-12） |

验收：`--stage dry-run` 报 **288 runs** 且不变量全 PASS；`test_exp022_e4_cpu.py` **26/26 PASS**；
参数量实测 **0 / 769 / 771 / 2**（RC 臂仍 771）；JSON 全为 `allow_nan=False` 严格格式；
既有文件修改数 **0**。
