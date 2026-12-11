# EXP022 通用视觉基线 SPEC v1.1（同协议对照，Pre-Flight Gate）

> 状态：**Pre-Flight Gate 5 项交付之一**。**GPU 训练尚未启动**（本文件全部内容在纯 CPU 下产出）。
> 目录：`experiments/exp_022_universal_vision_baselines/`（与 EXP021 完全隔离）
> 红线：`223 / 231 / 256`、`HUST-OBC Y`、`val_agent`、`test_frozen` 继续冻结；
> `exp_017 / exp_018 / exp_019 / exp_020 / exp_021` 全部原始权重与预测只读；拼图 PNG 永不入 Git。

---

## 0. 定位声明

1. **不挪用 `Jiandu-254` 九骨干结果**。历史骨干对比是在简牍 254 类上做的；本 SPEC 的全部基准在
   **118 类跨载体甲骨、4 折 Source-LOCO** 上按 EXP021 同协议重建，两套数字不可混引。
2. 唯一与历史相关的部分是**初始化来源**：`exp_001c`（简牍域监督预适配）与「标准通用视觉预训练」是两个不同初始化，
   **必须分行报告**，不得合并为「预训练骨干」一个口径。
3. 本 SPEC 回答的问题：**118 类甲骨成绩中，多少来自任务本身、多少来自「DINOv2 + 简牍域预适配」这一特定组合？**

---

## 1. 双初始化矩阵（强制对照）

| # | 臂 | 初始化 A：标准非-register DINOv2-B/14 | 初始化 B：`exp_001c`（简牍域监督预适配） |
|---|---|---|---|
| 1 | **Frozen + Linear** | `dinov2_vitb14_pretrain.pth` + 可训练 Linear Head（CE） | `exp_001c` 权重 + 可训练 Linear Head（CE） |
| 2 | **LoRA + CE**（r=8） | 标准权重 + Last-Block LoRA | `exp_001c` + Last-Block LoRA |
| 3 | **LoRA + BS**（r=8，τ 独立搜索） | 标准权重 + LoRA + `L_BS^(τ)` | `exp_001c` + LoRA + `L_BS^(τ)` |
| 4 | **DINOv2 Full FT** | *（第二批单列）* | **域内初始化全量微调上界** |

> **实现口径（本轮对齐）**：路径 1/2 的 `Frozen + Linear` = **冻结 Patch-Mean + 可训练 118 类 Linear Head（CE）**，
> 与 `E0` 同口径，**不是可训练 Linear Head（CE）**。可训练 Linear Head（CE） 已降级为显式命名的诊断臂 `frozen_ridge_diag`，
> **不在第一批矩阵内**，杜绝「名为 Linear 实为 Ridge」的口径混淆。
>
> **术语红线**：若只跑 `exp_001c` 初始化的 Full FT，**必须命名为「域内初始化全量微调上界」**，
> **不得冒充「标准通用预训练 Full FT」**。第二批如需标准初始化 Full FT，须单列并追加预算（见 §3.3）。

**资产哈希**（全部由本机实算，落盘 `exp022_weights_manifest.json`）：

| 资产 | 关键值 |
|---|---|
| `exp_001c` | `checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt`，SHA256 `bdd0f1e723a5f477…f79c5d`（**校验通过**） |
| `exp_001c` 性质 | **Jiandu_Core_254（37,182 张 `train_backbone`）监督式域内预适配**；与目标 118 类 **118/118 字符重叠**，**图像 SHA256 交集 = 0** |
| 标准 DINOv2-B/14 | `dinov2_vitb14_pretrain.pth`，SHA256 `0b8b82f85de91b42…`（非 registers 变体） |
| 架构一致性 | 两者均 **12 blocks**、`patch_embed=[768,3,14,14]`、**无 register/storage token**、patch tokens = **256** ✅ |
| ConvNeXt-B | `models--timm--convnext_base.fb_in22k_ft_in1k` → `model.safetensors`（SHA256 见 manifest） |
| Swin-B | `models--timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k` → `model.safetensors` |
| timm CLIP Vision | `models--timm--vit_base_patch16_clip_224.openai`（**仅视觉塔**） |
| HF OpenAI CLIP | `openai/clip-vit-base-patch16` @ **revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`**，11 文件，`pytorch_model.bin` 598.6 MB，**byte-level BPE（未装 sentencepiece）** |

---

## 2. 统一协议（与 EXP021 完全一致）

划分 4 折 Source-LOCO；训练集 = `Train_Query`（已排除 support group）；内层 3 轮 C+；
增强白名单、AdamW（wd 0.01、warmup 5%、cosine、clip 1.0）、最大 8 epoch（patience=3）、每流 bs=32；
种子 42/43/44 各自独立完成内层选参与外层评测；外层 `val_pos=None` 零窥探；评测完整 9,331 题 × 118 类。

---

## 3. 精确 GPU 预算（**废除旧 `17.7 h`**）

### 3.1 关键修正

1. **严禁 `LoRA + BS` 复用 CE 的 `τ=0` 训练记录** —— 每个 BS 组合**独立完整训练**。
2. 单次训练时间按 **EXP021 实测校准**：8-epoch 双流 run 平均 **1.79 min**（432 runs / 12.9 h）；
   全量微调类按体量与反传成本放大：`Full FT ×2.0`、`ConvNeXt-B ×2.0`、`Swin-B ×2.2`、`CLIP SFT ×2.0`。
3. `Frozen + Linear` 为**可训练 Linear Head + CE**（非可训练 Linear Head（CE）），单次 0.35 min；可训练 Linear Head（CE） 仅作显式诊断臂 `frozen_ridge_diag`，**不在 Batch 1 矩阵内**。

### 3.2 内层候选枚举（候选组合数）

| 模型 | 内层候选网格 | 组合数 | 每种子内层训练次数（12 轮 × 组合） | 3 种子合计 |
|---|---|---:|---:|---:|
| Frozen + Linear（每初始化，可训练 Linear Head+CE） | `lr_head ∈ {5e-4,1e-3}` | 2 | 24 | **72** |
| LoRA + CE（每初始化） | `lr_head ∈ {5e-4,1e-3}`（r 固定 8） | 2 | 24 | 72 |
| **LoRA + BS（每初始化）** | `lr_head ∈ {5e-4,1e-3}` × `τ ∈ {0,0.5,1.0,1.5}` | **8** | **96** | **288** |
| DINOv2 Full FT | `lr ∈ {1e-4,5e-4}` | 2 | 24 | 72 |
| ConvNeXt-B / Swin-B | `lr ∈ {1e-4,5e-4}` | 2 | 24 | 72 |
| CLIP SFT | `lr ∈ {1e-4,5e-4}` | 2 | 24 | 72 |

> **τ 独立选择规则**：每个 `(seed, 模型)` 的 `τ*` 只由**该模型自己的内层 `C_eval` Macro-F1 均值**选出，
> 严禁跨模型/跨初始化沿用；`τ=0` 也必须是**该 BS 臂自己训出来的**结果，不复用 CE 臂。

### 3.3 第一批（获批后先跑，**跑完强制暂停报审**）

| 臂 | 内层 runs | 内层小时 | 外层 runs | 外层小时 | 小计 |
|---|---:|---:|---:|---:|---:|
| Frozen + Linear（标准） | **72** | 0.42 | 12 | 0.07 | **0.49** |
| Frozen + Linear（`exp_001c`） | **72** | 0.42 | 12 | 0.07 | **0.49** |
| `exp_001c` LoRA + CE | 72 | 2.15 | 12 | 0.50 | 2.65 |
| **`exp_001c` LoRA + BS** | **288** | **8.59** | 12 | 0.50 | **9.09** |
| CLIP Zero-Shot（1 次确定性推理，**不虚构 3 种子**） | — | — | 1 | 0.20 | 0.20 |
| **第一批合计** | 554 runs | — | — | — | **≈ 12.84 h** |

**第一批交付清单（强制）**：逐种子报告、模型 checkpoint SHA256、训练日志、资源记录、对照统计
（与 EXP021 `E3-SupCon` 同协议并排）。

### 3.4 第二批（**严禁自动续跑**，须 GPT 审完第一批后单独批准）

| 臂 | 内层 runs | 单次分钟 | 内层小时 | 外层小时 | 小计 |
|---|---:|---:|---:|---:|---:|
| 标准 DINOv2 LoRA + CE | 72 | 1.79 | 2.15 | 0.50 | 2.65 |
| 标准 DINOv2 LoRA + BS | 288 | 1.79 | 8.59 | 0.50 | 9.09 |
| DINOv2 Full FT（`exp_001c` 初始化，**域内上界**） | 72 | 3.58 | 4.30 | 0.80 | 5.10 |
| CLIP SFT（transformers 实现） | 72 | 3.58 | 4.30 | 0.80 | 5.10 |
| ConvNeXt-B | 72 | 3.58 | 4.30 | 0.80 | 5.10 |
| Swin-B | 72 | 3.94 | 4.73 | 0.88 | 5.61 |
| **第二批合计** | | | | | **≈ 32.7 h** |

> 第二批量级明显超过单次 22 h 窗口 → **必须再拆 2 个子批**（每子批 ≤ 17 h）。
> 若追加「标准初始化 Full FT」，再加 **5.10 h**（第二批合计 → 37.8 h）。

### 3.5 总计

| 批次 | 小时 |
|---|---:|
| 第一批 | **≈ 12.84 h**（554 runs，与 `exp022_batch1_config.json` 逐位一致） |
| 第二批（不含追加） | **≈ 32.7 h** |
| **合计** | **≈ 44.9 h** |

> 与旧 `17.7 h` 的差异来源：① 双初始化把 Frozen/LoRA 臂翻倍；② BS 臂 ~τ=0 复用被取消（288 而非 72 runs）；
> ③ 增加 Full FT / CLIP SFT / ConvNeXt / Swin 的独立内层搜索。旧数字低估约 **2.5×**，已作废。

---

## 4. CLIP Zero-Shot 预检结论（`exp022_clip_precheck.json`）

### 4.1 文本塔已补齐（不经 sentencepiece）

经 `HF_ENDPOINT=https://hf-mirror.com` 拉取 `openai/clip-vit-base-patch16` @
`57c216476eefef5ab752ec549e440a49ae4ae5f3`，11 个文件全部落盘并逐一 SHA256 存证。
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
> **双 Prompt 分报纪律**：CLIP Zero-Shot 必须**分别报告「中文 Prompt」与「英文包装 Prompt」两组结果**，**严禁依据测试集择优**，亦不包装为强语义基线；仅运行 **1 次确定性推理**，不虚构 3 种子；
> **严禁**把 `timm` 视觉特征与 `transformers` 文本嵌入混用。`timm` CLIP 仅作旁证，不进入正式对比表。

---

## 5. 评测与统计（与 EXP021 同一实现）

Top-1 / Macro-F1 / Weighted-F1 / Tail-F1；逐来源（X/G/H/L + Holm）；四层样本量分桶；
逐种子独立 10,000 次 Group-Cluster Bootstrap（add-one p，`p<1e-4` 记 `<0.0001`，**严禁拼接 3 种子**）；
参数量 / 单图延迟（bs=1、bs=32）/ 峰值显存 / 训练卡时；覆盖对齐 Tail-27 与原始 Tail-30 双报。

---

## 6. 待 GPT 批准的事项

1. 第一批 **≈12.2 h** 是否放行（放行后我跑完即暂停报审，不自动续第二批）。
2. 第二批 **≈32.7 h** 是否再拆 2 个子批（建议拆），以及是否追加标准初始化 Full FT（+5.10 h）。
3. CLIP Zero-Shot 是否接受「文本侧字节回退、定位为下限参照」的定性（文本塔已就位，无需联网）。
