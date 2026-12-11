# EXP022 通用视觉基线 SPEC v1.2（同协议对照，Pre-Flight Gate）

> 状态：**Pre-Flight Gate 交付（v1.2 = GPT 6460b3d 审查整改版）**。**GPU 训练尚未启动**（本文件全部内容在纯 CPU 下产出）。
> 目录：`experiments/exp_022_universal_vision_baselines/`（与 EXP021 完全隔离）
> 红线：`223 / 231 / 256`、`HUST-OBC Y`、`val_agent`、`test_frozen` 继续冻结；
> `exp_017 / exp_018 / exp_019 / exp_020 / exp_021` 全部原始权重与预测只读；拼图 PNG 永不入 Git。

## v1.2 变更记录（逐条可核）

| # | 变更 | 原因 |
|---|---|---|
| 1 | §1 / §3.1 的 `Frozen + Linear` 术语自相矛盾（「不是可训练 Linear Head（CE）」）已彻底清除 | GPT 6460b3d 审查 P1-4.1 |
| 2 | §3.3 预算表重算：CLIP Zero-Shot 记为 **2 次推理（zh / en 各 1 次）**，逐行 `内层 + 外层 + 推理 = 合计`，列加总 **504 / 48 / 2 = 554 runs**、**12.84 h** | 旧表把 CLIP 记为 1 次推理，导致 runs 少 1、小时多 0.08 的错账（v1.2 已彻底修正） |
| 3 | §3.4 / §3.5 第二批表格按同一公式 `runs × per_min / 60` 重算 → 32.01 h（旧 32.7 h 为算术笔误） | 与 §3.3 同源修正，避免二次错账 |
| 4 | 新增 §2.2「数据增强方案 B（像素空间）」与 §3.6「Option B `E3-SupCon` 匹配对照臂独立预算（11.17 h）」 | GPT 正式选定方案 B；新增强结果**不得**与 EXP021 旧增强结果混算 |
| 5 | 新增 §2.1 实现对齐表（seed / 隔离 / 硬锁 / CLIP device / 权重绑定 / 显存遥测 全部落到生产函数） | GPT 6460b3d 审查 P0-1~5、P1-1~3 |

---

## 0. 定位声明

1. **不挪用 `Jiandu-254` 九骨干结果**。历史骨干对比是在简牍 254 类上做的；本 SPEC 的全部基准在
   **118 类跨载体甲骨、4 折 Source-LOCO** 上按 EXP021 同协议重建，两套数字不可混引。
2. 唯一与历史相关的部分是**初始化来源**：`exp_001c`（简牍域监督预适配）与「标准通用视觉预训练」是两个不同初始化，
   **必须分行报告**，不得合并为「预训练骨干」一个口径。
3. 本 SPEC 回答的问题：**118 类甲骨成绩中，多少来自任务本身、多少来自「DINOv2 + 简牍域预适配」这一特定组合？**
4. **增强口径分家（v1.2 新增）**：EXP021 的全部历史结果使用旧增强（`stage1_v2.augment`，作用在**已归一化**张量上）。
   本 SPEC 第一批起统一改用**方案 B 像素空间增强**（§2.2）。**新旧增强结果严禁混合统计**，
   EXP021 结果**保持冻结不改**，仅作「旧口径」参照；与旧口径可比的正式结论必须来自 §3.6 的 `E3-SupCon` 匹配对照臂。

---

## 1. 双初始化矩阵（强制对照）

| # | 臂 | 初始化 A：标准非-register DINOv2-B/14 | 初始化 B：`exp_001c`（简牍域监督预适配） |
|---|---|---|---|
| 1 | **Frozen + Linear** | `dinov2_vitb14_pretrain.pth` + **冻结 Patch-Mean + 可训练 118 类 Linear Head（CE）** | `exp_001c` 权重 + 同款可训练 Linear Head（CE） |
| 2 | **LoRA + CE**（r=8） | 标准权重 + Last-Block LoRA | `exp_001c` + Last-Block LoRA |
| 3 | **LoRA + BS**（r=8，τ 独立搜索） | 标准权重 + LoRA + `L_BS^(τ)` | `exp_001c` + LoRA + `L_BS^(τ)` |
| 4 | **DINOv2 Full FT** | *（第二批单列）* | **域内初始化全量微调上界** |

> **实现口径（v1.2 定稿，无歧义）**：路径 1/2 的 `Frozen + Linear` = **冻结 Patch-Mean 特征 + 可训练 118 类
> Linear Head（CE）**；训练配方与 LoRA 路径**完全同口径**（AdamW wd 0.01 / 5% warmup / cosine / clip 1.0 /
> max 8 epoch / patience 3 / 方案 B 像素空间增强），唯一差别是**主干冻结、无 LoRA**。
> 闭式 Ridge 已降级为显式命名的诊断臂 `frozen_ridge_diag`，**不在第一批矩阵内**，
> 杜绝「名为 Linear 实为 Ridge」的口径混淆。
>
> **术语红线**：若只跑 `exp_001c` 初始化的 Full FT，**必须命名为「域内初始化全量微调上界」**，
> **不得冒充「标准通用预训练 Full FT」**。第二批如需标准初始化 Full FT，须单列并追加预算（见 §3.4）。

**资产哈希**（全部由本机实算，落盘 `exp022_weights_manifest.json`）：

| 资产 | 关键值 |
|---|---|
| `exp_001c` | `checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt`，SHA256 `bdd0f1e7…f79c5d`（**校验通过**；Production 每条 run 的 `weight_sha256` 均取此值） |
| `exp_001c` 性质 | **Jiandu_Core_254（37,182 张 `train_backbone`）监督式域内预适配**；与目标 118 类 **118/118 字符重叠**，**图像 SHA256 交集 = 0** |
| 标准 DINOv2-B/14 | `dinov2_vitb14_pretrain.pth`，SHA256 `0b8b82f8…`（非 registers 变体；标准初始化 run 的 `weight_sha256` 取此值） |
| 架构一致性 | 两者均 **12 blocks**、`patch_embed=[768,3,14,14]`、**无 register/storage token**、patch tokens = **256** ✅ |
| ConvNeXt-B | `models--timm--convnext_base.fb_in22k_ft_in1k` → `model.safetensors`（SHA256 见 manifest） |
| Swin-B | `models--timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k` → `model.safetensors` |
| timm CLIP Vision | `models--timm--vit_base_patch16_clip_224.openai`（**仅视觉塔**） |
| HF OpenAI CLIP | `openai/clip-vit-base-patch16` @ **revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`**，11 文件全量 SHA256 存证；`pytorch_model.bin` 598.6 MB；**byte-level BPE（未装 sentencepiece）** |

---

## 2. 统一协议（与 EXP021 完全一致，除增强口径见 §2.2）

划分 4 折 Source-LOCO；训练集 = `Train_Query`（已排除 support group）；内层 3 轮 C+；
增强方案 B 白名单（见 §2.2）、AdamW（wd 0.01、warmup 5%、cosine、clip 1.0）、最大 8 epoch（patience=3）、每流 bs=32；
种子 42/43/44 各自独立完成内层选参与外层评测；外层 `val_pos=None` 零窥探；评测完整 9,331 题 × 118 类。

## 2.1 实现对齐（生产函数级，逐条可审计）

> 本节只记录**实现如何落地协议**，不改动任何协议数值。每条对应 `exp022_runner.py` 的生产函数与
> `exp022_alignment_audit.py` 的静态断言。

| 协议要素 | 生产实现 | 审计断言 |
|---|---|---|
| 内层 3 轮 C+（`split["inner"]`） | `inner_index()` 硬校验每 outer fold 恰好 3 个 `inner_val` 来源（12 组），`inner_entry()` 供调度取值 | `nested_inner_split_wired` / `inner_runs_three_rounds_each`（168 组 × 3 轮 = 504） |
| 内层判据 = `C_eval` Macro-F1 | 每轮在 `val_ids` 上用 `metrics_block(..., subset=C_eval)`，逐轮曲线 + `best_epoch` 落 JSONL | `early_stop_monitor_is_c_eval` |
| 断点恢复 | 十元组键 `(stage, arm, init, seed, outer_fold, inner_round, hyperparams, max_epochs, weight_sha256, split_version)` | `ten_tuple_key_complete_and_stable` |
| 内层选参 | `select_inner_params()` 仅读 JSONL；`LoRA+BS` 的 `tau*` 只由本臂记录 `select_bs_tau()` 选出；`best_epoch` 取所选组合逐轮均值 argmax | `selection_reads_jsonl_only` |
| 外层 Fail-Closed | `resolve_outer_selection()` 只读内层 JSONL；缺文件/缺记录/缺轮/来源不全 → `InnerSelectionError` **立即终止**，绝不回退 `tau=0` / `lr=1e-3` | `outer_from_inner_selection_fail_closed` |
| 外层零窥探 | 外层 `val_ids=None` + `epochs=best_epoch`；`OuterLabelGuard` 逐 batch 断言位置不与 `outer_ids` 相交；训练后才用**磁盘 checkpoint** 重建推理并导出纯文本预测 | `outer_has_no_validation_branch` |
| 早停 + 最优权重回滚 | `EarlyStopper(patience=3, min_delta=1e-3)` 监控内层 `C_eval` Macro-F1；最优 epoch 权重快照并回滚/落盘（`best_epoch` 写入 ckpt） | `early_stop_applied_in_both_trainers` |
| **P0-1 种子前置** | `stage_run()` 对**每条 run** 在 `build_backbone` / LoRA 挂载 / 分类头初始化**之前**调用 `set_global_seed(seed)`；记录 `seed_applied_before_model_init=true` | `seed_before_model_init_in_stage_run` + CLI 双跑可复现测试 |
| **P0-2 外层 X 隔离** | Smoke 走 `load_outer_x_isolated()`（Outer X 标签物理置 `-999999`）+ `build_outer_x_split()`（只重建 X 折）；**禁止** `frozen_buckets(sd["qy"])` 与全折 `reconstruct_splits`；CLIP 4 图强制来自 Outer X `Train_Query` | 四层隔离审计报告（入口/划分/批次/CLIP 抽样） |
| **P0-3 Smoke 硬锁** | `assert_smoke_lock()` 生产级锁死 seed=42 / fold=X / max_epochs=1 / CLIP≤4 / 输出 `runs_smoke/`；越权 → `SmokeLockError`（CLI rc=4） | `smoke_lock_*` 负向单测 |
| **P0-4 CLIP 设备** | `clip_zeroshot(..., device=)`：模型与输入张量迁移至目标设备，`actual_device` 落盘；`cuda*` 不可用即 FAIL | `clip_device_wired` + E2E `actual_device` |
| **P0-5 方案 B 增强** | `exp022_pixel_augment`：`[0,1]` 像素增强 + clamp → Normalize（**归一化后不 clamp**）；训练路径唯一入口 `_patches_mean(gen=...)` | `augment_only_in_pixel_training_forward` + 分布审计 |
| **P1-1 Frozen 配方** | `train_linear_head()` 与 LoRA 同口径（AdamW + 5% warmup + cosine + clip 1.0 + 早停 + 像素增强） | `linear_head_full_recipe` |
| **P1-2 权重绑定** | 每条 run 的 `weight_sha256` = 其**真实初始化**权重（`dinov2_standard`→`0b8b82f8…`，`exp_001c`→`bdd0f1e7…`）；CLIP 走全文件 SHA256 清单 | `weight_binding_per_init` + E2E 双初始化哈希 |
| **P0-3 数据规模硬锁** | 生产 Smoke 锁死 `n_train=0 / n_val=0 / bs=32 / patience=3`；CPU-CI 微型切片必须显式 `--cpu-ci-micro-slice`，且强制 `device=cpu`、独立沙箱（不得写 `runs_smoke/`）、记录 `is_cpu_ci_micro=true` | `smoke_lock_*` 负向单测（16 类越权全拒） |
| **P0-3 恢复键** | `resume_key()` = 十元组 + `device` + `is_cpu_ci_micro`（**12 项**）；缺 `device` 的历史记录 / CPU→GPU 切换一律不命中 | `load_done_device_and_micro_isolated` |
| **P0-1 生产隔离报告** | CLIP 记录必须进入本轮内存汇总；`isolation_audit.json` 硬断言 zh/en 两条、4 图 ⊂ Train_Query ∩ Test=∅、`actual_device` 与本次 `--device` 一致 | E2E `production_isolation_report_has_two_clip_runs` |
| **P0-2 隔离审计只读** | 审计脚本默认不改不删任何 `runs_smoke/` 产物；审计前后 `runs.jsonl` / `isolation_audit.json` 的 SHA256 必须逐位一致；`--cleanup` 默认关闭 | `read_only_audit_did_not_mutate_artifacts` |
| **P1-3 显存遥测** | `ResourceTelemetry`：CUDA 下 `synchronize → reset_peak_memory_stats → … → max_memory_allocated / reserved`；CPU 如实记 0 | 契约单测（fake cuda 调用顺序） |

## 2.2 数据增强：方案 B（像素空间，v1.2 起统一口径）

**为什么要换**：旧 `stage1_v2.augment` 作用在**已归一化**张量上并 `clamp(0, 1)`，会把全部负值
（亮于通道均值的像素）削平，train/eval 分布被系统性扭曲；且旧口径无法与任何「正常」增强实现对齐。

**方案 B 管线（唯一实现 `exp022_pixel_augment.to_model_input`）**：

```
uint8 原始像素 → /255 → [0,1] 像素
   → 像素空间增强（亮度增益 ±20% / 偏置 ±5% / 50% 概率加 σ=0.01 高斯噪声；禁翻转/旋转/弹性/CutMix/MixUp）
   → clamp(0, 1)
   → 模型专属 Normalize（DINOv2 = ImageNet mean/std）
   → ★ 归一化之后严禁再 clamp
```

**保证与证据**（`exp022_augment_distribution_audit.json` + `audit_telemetry/augment_distribution.txt`）：

| 统计对象 | 约束 | 实测（真实样本，8 张 Outer X Train_Query） |
|---|---|---|
| 原始 `[0,1]` 像素 | `min ≥ 0 ∧ max ≤ 1` | 见审计 JSON |
| 增强 + clamp 后像素 | **严格** `min ≥ 0 ∧ max ≤ 1` | 见审计 JSON |
| Normalize 后张量 | **`min < -0.5` 且 `max > 1.2`**（确证 Normalize 在增强之后且未截断） | 见审计 JSON |
| 旧 `S1.augment`（只读对照） | `min ≥ 0 ∧ max ≤ 1`（被截断） | 见审计 JSON |

> 旧增强函数**只读调用**用于数值对照，生产训练路径**绝不使用**（静态断言 `augment_only_in_pixel_training_forward`）。

---

## 3. 精确 GPU 预算

### 3.1 关键修正

1. **严禁 `LoRA + BS` 复用 CE 的 `τ=0` 训练记录** —— 每个 BS 组合**独立完整训练**。
2. 单次训练时间按 **EXP021 实测校准**：8-epoch 双流 run 平均 **1.79 min**（432 runs / 12.9 h）；
   全量微调类按体量与反传成本放大：`Full FT ×2.0`、`ConvNeXt-B ×2.0`、`Swin-B ×2.2`、`CLIP SFT ×2.0`。
3. `Frozen + Linear` 为**可训练 118 类 Linear Head + CE**（主干冻结），单次 **0.35 min**；
   闭式 Ridge 仅作显式诊断臂 `frozen_ridge_diag`（0.05 min），**不在 Batch 1 矩阵内**。
4. **CLIP Zero-Shot 是 2 次独立推理**（`zh` / `en` 各 1 次，各自 12.0 min，分别报告），
   **不是 1 次**——旧表按 1 次记账正是「runs 少 1、小时多 0.08」错账的根源。

### 3.2 内层候选枚举（候选组合数）

| 模型 | 内层候选网格 | 组合数 | 每种子内层训练次数（12 轮 × 组合） | 3 种子合计 |
|---|---|---|---:|---:|
| Frozen + Linear（每初始化，可训练 Linear Head+CE） | `lr_head ∈ {5e-4,1e-3}` | 2 | 24 | **72** |
| LoRA + CE（每初始化） | `lr_head ∈ {5e-4,1e-3}`（r 固定 8） | 2 | 24 | 72 |
| **LoRA + BS（每初始化）** | `lr_head ∈ {5e-4,1e-3}` × `τ ∈ {0,0.5,1.0,1.5}` | **8** | **96** | **288** |
| DINOv2 Full FT | `lr ∈ {1e-4,5e-4}` | 2 | 24 | 72 |
| ConvNeXt-B / Swin-B | `lr ∈ {1e-4,5e-4}` | 2 | 24 | 72 |
| CLIP SFT | `lr ∈ {1e-4,5e-4}` | 2 | 24 | 72 |

> **τ 独立选择规则**：每个 `(seed, 模型)` 的 `τ*` 只由**该模型自己的内层 `C_eval` Macro-F1 均值**选出，
> 严禁跨模型/跨初始化沿用；`τ=0` 也必须是**该 BS 臂自己训出来的**结果，不复用 CE 臂。

### 3.3 第一批基础矩阵（获批后先跑，**跑完强制暂停报审**）

<!-- TABLE:batch1_budget -->
| # | 臂 | 内层 runs | 外层 runs | 推理 runs | 合计 runs | 单次(min) | 小时 |
|---|---|---|---|---|---:|---:|---:|
| 1 | `frozen_linear@dinov2_standard`（Frozen+Linear，标准初始化） | 72 | 12 | 0 | 84 | 0.35 | 0.49 |
| 2 | `frozen_linear@exp_001c`（Frozen+Linear，域内初始化） | 72 | 12 | 0 | 84 | 0.35 | 0.49 |
| 3 | `lora_ce@exp_001c`（LoRA + CE） | 72 | 12 | 0 | 84 | 1.79 | 2.506 |
| 4 | `lora_bs@exp_001c`（LoRA + BS，τ 独立搜索） | 288 | 12 | 0 | 300 | 1.79 | 8.95 |
| 5 | `clip_zeroshot@hf_openai_clip`（CLIP Zero-Shot，zh / en **各 1 次**） | 0 | 0 | 2 | 2 | 12.0 | 0.4 |
| — | **第一批合计** | **504** | **48** | **2** | **554** | — | **12.84** |

> 逐行恒等式：`内层 + 外层 + 推理 = 合计`；`小时 = 合计 runs × 单次(min) / 60`。
> 列加总：**504 + 48 + 2 = 554 runs**，**0.49 + 0.49 + 2.506 + 8.95 + 0.4 = 12.836 ≈ 12.84 h**。
> 与 `exp022_batch1_config.json` / `exp022_batch1_dryrun_manifest.json` 逐臂逐列一致（`exp022_alignment_audit.py` 程序化解析本表断言）。

**第一批交付清单（强制）**：逐种子报告、模型 checkpoint SHA256、训练日志、资源记录（含峰值显存）、对照统计
（与 EXP021 `E3-SupCon` 同协议并排）。

### 3.4 第二批（**严禁自动续跑**，须 GPT 审完第一批后单独批准）

<!-- TABLE:batch2_budget -->
| # | 臂 | 内层 runs | 外层 runs | 推理 runs | 合计 runs | 单次(min) | 小时 |
|---|---|---|---|---|---:|---:|---:|
| 1 | `dinov2_standard_lora_ce`（标准初始化 LoRA + CE） | 72 | 12 | 0 | 84 | 1.79 | 2.506 |
| 2 | `dinov2_standard_lora_bs`（标准初始化 LoRA + BS） | 288 | 12 | 0 | 300 | 1.79 | 8.95 |
| 3 | `dinov2_fullft_exp001c`（域内初始化全量微调上界） | 72 | 12 | 0 | 84 | 3.58 | 5.01 |
| 4 | `clip_sft`（transformers 实现） | 72 | 12 | 0 | 84 | 3.58 | 5.01 |
| 5 | `convnext_b` | 72 | 12 | 0 | 84 | 3.58 | 5.01 |
| 6 | `swin_b` | 72 | 12 | 0 | 84 | 3.94 | 5.52 |
| — | **第二批合计（不含追加）** | **648** | **72** | **0** | **720** | — | **32.01** |

> 第二批量级明显超过单次 22 h 窗口 → **必须再拆 2 个子批**（每子批 ≤ 17 h）。
> 若追加「标准初始化 Full FT」（84 runs × 3.58 min），再加 **5.01 h**（第二批合计 → **37.02 h**）。

### 3.5 总计（含舍入口径声明）

> **舍入口径（v1.2 明确）**：本表主展示口径 = **分批先舍入到两位小数、再逐行加总**
> （`12.84 + 32.01 = 44.85`；`44.85 + 11.17 = 56.02`；`56.02 + 5.01 = 61.03`）。
> 若改用「未舍入直加后再舍入」，对应值为 **`44.84 / 56.01 / 61.02 h`**（差 ≤ 0.01 h）。
> 两种口径都列出，**以分批先舍入者为主展示**；`exp022_alignment_audit.py` 对本表逐行做算术硬断言。

<!-- TABLE:totals -->
| 批次 | runs | 小时 |
|---|---:|---:|
| 第一批（基础通用基线） | **554** | **12.84** |
| 第二批（不含追加） | 720 | 32.01 |
| **第一 + 第二批合计** | 1,274 | **44.85** |
| Option B `E3-SupCon` 匹配对照臂（§3.6，**独立核算**） | 300 | **11.17** |
| **含 Option B 的总预估** | 1,574 | **56.02** |
| 含 Option B + 可选「标准初始化 Full FT」 | 1,658 | **61.03** |

> 未舍入直加对照：`12.836 + 32.008 = 44.844 → 44.84`；`44.844 + 11.165 = 56.009 → 56.01`；
> `56.009 + 5.012 = 61.021 → 61.02 h`（与主表最大差 0.01 h，不改变任何执行决策）。
>
> 与旧 `17.7 h` 的差异来源：① 双初始化把 Frozen/LoRA 臂翻倍；② BS 臂 ~τ=0 复用被取消（288 而非 72 runs）；
> ③ 增加 Full FT / CLIP SFT / ConvNeXt / Swin 的独立内层搜索。旧数字低估约 **2.5×**，已作废。
> v1.2 另修：§3.3 旧表把 CLIP 记为 1 次推理（少 1 run、多 0.08 h）与 §3.4 旧表小时数笔误（32.7 h）均已按
> `runs × per_min / 60` 重算，**总预算不再假定为 12.84 h**。

### 3.6 Option B：`E3-SupCon` 匹配对照臂（**独立预算，默认先不混入 Batch 1 矩阵**）

**背景**：第一批起统一改用 §2.2 像素空间增强后，EXP021 的 `E3-SupCon`（旧增强）**不再与第一批可比**。
为给出「同协议、同增强」的正式对照，需单列一条**匹配新增强**的 `E3-SupCon` 双流臂：
Stream A = `L_BS^(τ)`（τ 独立搜索），Stream B = `L_SupCon`（`λ=1.0`，与 EXP021 冻结取值一致）。

**EXP021 历史结果保持冻结不改**；本臂结果**严禁**与 EXP021 旧增强结果混合统计或互相替代。

<!-- TABLE:optionb_e3supcon -->
| # | 臂 | 内层 runs | 外层 runs | 推理 runs | 合计 runs | 单次(min) | 小时 |
|---|---|---|---|---|---:|---:|---:|
| 1 | `e3_supcon_matched`（BS(τ)+SupCon，λ=1.0，匹配方案 B 像素空间增强） | 288 | 12 | 0 | 300 | 2.233 | 11.17 |
| — | **Option B 对照合计** | **288** | **12** | **0** | **300** | — | **11.17** |

- 网格：`lr_head ∈ {5e-4,1e-3}` × `τ ∈ {0,0.5,1.0,1.5}` = **8 组合**（与 `lora_bs` 同构，τ 逐臂独立选择）；
  `8 × 3 轮 × 4 折 × 3 种子 = 288` 内层 run；外层 `4 折 × 3 种子 = 12` run。
- 单次耗时 **2.233 min**：取自 EXP021 `exp021_runs.jsonl` 中 `E3-SupCon` **120 条 inner 实测均值**
  （median 2.14 / max 3.22；双流 + BS + SupCon 比单流 LoRA 的 1.79 min 慢约 25%）。
- 小时数：`288 × 2.233 / 60 = 10.72`、`12 × 2.233 / 60 = 0.45`，合计 `300 × 2.233 / 60 = 11.17 h`。
- 执行顺序建议：**默认排在第一批之后、由 GPT 审定再放行**；若第一批结论需要「同增强的 SupCon 对照」才可下判断，
  则本臂可与第一批合并成一个 ≤ 24 h 的窗口一次性跑完。

---

## 4. CLIP Zero-Shot 预检结论（`exp022_clip_precheck.json`）

### 4.1 文本塔已补齐（不经 sentencepiece）

经 `HF_ENDPOINT=https://hf-mirror.com` 拉取 `openai/clip-vit-base-patch16` @
`57c216476eefef5ab752ec549e440a49ae4ae5f3`，11 个文件全部落盘并逐一 SHA256 存证（生产入口 `verify_clip_bundle()` 每次运行前复核，缺失/失配即 Fail-Closed）。
分词器为 **byte-level BPE**（`tokenizer.json` + `vocab.json` + `merges.txt`），**未安装也未需要 `sentencepiece`**。

### 4.2 Prompt 与真实 Tokenization

118 类 × 中/英两套 prompt，**中英各 118 条互不相同**（已验证）：

- 中文：`甲骨文汉字「{char}」` → 平均 **18.48** tokens（17–19）
- 英文：`an oracle bone script character '{char}' (pinyin: {pinyin})` → 平均 **11.48** tokens（10–12）

**未知 token 实测 = 0**（两侧都是）。原因：CLIP 的 BPE 用**字节级回退**表示汉字，
实际形态是把每个汉字切成多段字节片段（如「子」→ `çĶ` / `²`…），而非 `<unk>`。
→ **必须如实声明**：词表未覆盖汉字，模型只看到「字节拼出的形状」，文本侧语义极弱，
CLIP Zero-Shot 在本任务应定位为**下限参照**，不构成强基线。

### 4.3 timm ↔ transformers 视觉一致性（关键运维结论）

| 对比 | 余弦均值 | 余弦最小 | `max_abs_diff` |
|---|---:|---:|---:|
| 各自默认预处理 · 投影前 768-d | 0.8734 | 0.7697 | 0.1341 |
| 各自默认预处理 · 投影后 512-d | 0.9312 | 0.8475 | 0.1794 |
| **同一输入张量** · 投影前 768-d | 0.9494 | 0.9443 | 0.0661 |
| **同一输入张量** · 投影后 512-d | 0.9750 | 0.9715 | 0.0410 |

**抽样参数张量在指定数值容差内一致**（`patch_embed` / `class_token` / `pre_ln` / `post_ln` / `block0.ln1` / `block0.mlp.fc1`，容差 max|Δ| < 1e-6；**不宣称整模型全部权重逐位相同**），
但**同一输入下仍只有 cos ≈ 0.975** → 两套实现**不等价**（差异在编码器内部，非权重、非线性层或投影层）。

> **运维铁律**：EXP022 的 CLIP 全链路**统一使用 `transformers` 实现**（视觉塔与文本塔同源）；
> **双 Prompt 分报纪律**：CLIP Zero-Shot 必须**分别报告「中文 Prompt」与「英文包装 Prompt」两组结果**，
> **严禁依据测试集择优**，亦不包装为强语义基线；zh / en **各 1 次确定性推理（共 2 次）**，不虚构 3 种子；
> **严禁**把 `timm` 视觉特征与 `transformers` 文本嵌入混用。`timm` CLIP 仅作旁证，不进入正式对比表。

---

## 5. 评测与统计（与 EXP021 同一实现）

Top-1 / Macro-F1 / Weighted-F1 / Tail-F1；逐来源（X/G/H/L + Holm）；四层样本量分桶；
逐种子独立 10,000 次 Group-Cluster Bootstrap（add-one p，`p<1e-4` 记 `<0.0001`，**严禁拼接 3 种子**）；
参数量 / 单图延迟（bs=1、bs=32）/ 峰值显存（`ResourceTelemetry` 逐 run 落盘）/ 训练卡时；
覆盖对齐 Tail-27 与原始 Tail-30 双报。

> **峰值显存口径**：CUDA 下由 `torch.cuda.reset_peak_memory_stats` + `max_memory_allocated/reserved` 采集，
> 并在计时起止调用 `torch.cuda.synchronize`；CPU 运行如实记 `actual_device="cpu"`、`gpu_name=null`、显存 0。

---

## 6. 待 GPT 批准的事项

1. 第一批 **≈12.84 h**（554 runs）是否放行（放行后跑完即暂停报审，不自动续第二批）。
2. Option B `E3-SupCon` 匹配对照臂 **≈11.17 h**（300 runs）的执行顺序：与第一批合并（≤24 h 窗口）
   还是排在第一批之后单独放行（§3.6 建议后者，除非第一批结论依赖它才能解读）。
3. 第二批 **≈32.01 h** 是否再拆 2 个子批（建议拆），以及是否追加标准初始化 Full FT（+5.01 h）。
4. CLIP Zero-Shot 是否接受「文本侧字节回退、定位为下限参照」的定性，并接受 zh/en 各 1 次（共 2 次）推理记账。
