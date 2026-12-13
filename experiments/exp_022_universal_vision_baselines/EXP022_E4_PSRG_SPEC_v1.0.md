# EXP022 E4 · PSRG 汇聚头实验规格（v1.0 / prep）

> 状态：**prototype / prep**（纯 CPU，零 GPU，零 Option B 干扰）。本规格锁定 E4 的**唯一变量**——
> token 汇聚头；主损失、双流采样、增强、LoRA、早停、选参与外层推理**全部沿用 Option B**
> （`feat/exp022-optionb-sota-prep @ ed09cbb`），保证与 Option B 严格可比。
> 基线：`exp_001c`（冻结权重 `bdd0f1e7…c5d`）· 数据：`exp020_frozen_source_loco_v1`
> （4 折 X/G/H/L × 3 种子 42/43/44 × 3 轮 Inner）。

## 1. 实验目的与唯一变量

固定「特征 = 256 个 patch token」与全部训练协议，仅替换 **token → 图像向量** 的汇聚方式：

| 臂 | 汇聚 | Stream B 辅助损失 | 说明 |
|---|---|---|---|
| `e4_attn_ce` | SimpleAttn | CE | 仅语义注意力的对照（无像素先验） |
| `e4_attn_supcon` | SimpleAttn | SupCon | 同上，SupCon 配对 |
| `e4_psrg_ce` | **PSRG** | CE | 语义 + 像素边缘先验 − 孤立惩罚 |
| `e4_psrg_supcon` | **PSRG** | SupCon | 主实验臂 |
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

### 2.5 新增参数量（严格锁定，测试逐项精确核对）

| 模式 | 组成 | 参数量 |
|---|---|---|
| Mean | — | **0** |
| SimpleAttn | `u(768) + θ_α(1)` | **769** |
| PSRG | `u(768) + θ_a(1) + θ_c(1) + θ_α(1)` | **771** |
| Edge-only | `θ_a(1) + θ_α(1)` | **2** |

`u` 用**固定种子**的 `N(0, 0.01²)` 初始化（可复现，且前向不含随机）；`θ_a = softplus⁻¹(1.0)`、
`θ_c = softplus⁻¹(0.5)`、`θ_α = logit(0.1)` 使初值恰为 `(a,c,α) = (1.0, 0.5, 0.1)`。

## 3. 运行矩阵（240 runs）

**3×2 + Edge-only = 240**：核心 4 臂 × 48 = **192**，Edge-only 1 臂 × 48 = **48**。

| 维度 | 取值 | 每臂条数 |
|---|---|---|
| Inner | 4 折 × 3 种子 × 3 轮 × **1 个继承超参组合** | 36 |
| Outer | 4 折 × 3 种子 | 12 |
| 合计 | | **48** |

总计 `Inner 180 + Outer 60 = 240`；输出命名空间 `runs_e4/`（正式）与 `runs_e4_smoke/`（冒烟），
与 Option B 的 `runs_optionb*` **物理隔离**（写入即被 `e4_guard()` 拒绝）。

## 4. A+ 选参（两层）

1. **超参层（继承）**：`lr_head`、`tau` 直接继承 Option B 的 `selection.json`（同
   `(arm_family, seed, fold)`；`ce` 臂 ← `e3_nocontrast`，`supcon` 臂 ← `e3_supcon`，
   Edge-only ← `e3_supcon`）。E4 **不重跑** 8 组合网格 → Inner 只有 1 个超参组合。
2. **epoch 层（独立）**：E4 用自己的 3 轮 Inner 记录做 epoch 选择——
   `max_epochs=8 / patience=3 / min_delta=0.001`，监控 `inner_C_eval_macro_f1`，
   按 3 轮 `inner_val` 曲线的 epoch 均值取最大者作为 Outer 的定轮数；
   **不继承** Option B 的 `best_epoch`。

任一层缺失或数值不一致 → `Fail-Closed`（不做静默回退）。

## 5. 统计口径

- **单来源尾类**：对给定 `(outer_fold, inner_round)`，类 `c` 的**来源支撑集大小 == 1** 即尾类；
  只由 Inner `C_train` 判定，**绝不读取 Outer 测试标签**；尾类集合冻结进 `selection.json`，
  `head / tail` 两组分别报 macro-F1 与支持数。
- **Bootstrap**：按类分层的配对 bootstrap（B=2000，95% percentile，seed=20261213），
  统计量 `Δmacro-F1 = E4 臂 − 配对 Option B 臂`（同 fold、同 seed 成对，禁止跨种子混合）；
  同时报 per-source macro-F1 与 tail/head 分组 Δ。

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
| `test_exp022_e4_cpu.py` | 14 项强制纯 CPU 合成测试 |

验收：`--stage dry-run` 报 **240 runs** 且不变量全 PASS；`test_exp022_e4_cpu.py` **14/14 PASS**；
参数量实测 **0 / 769 / 771 / 2**；既有文件修改数 **0**。
