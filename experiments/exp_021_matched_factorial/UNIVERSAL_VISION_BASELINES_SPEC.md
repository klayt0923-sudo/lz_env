# 通用视觉基线 SPEC（同协议对照，v1.0 草案）

> 状态：**草案，待 GPT 审批后立项**。本文件**不占用 `exp_022` 编号**，最终目录名以裁决为准。
> **当前 GPU 全暂停（0% 占用）**，本 SPEC 仅为文本文档；全部权重可用性核查在纯 CPU 下完成。
> 红线不变：`223 / 231 / 256`、`HUST-OBC Y`、`val_agent`、`test_frozen` 继续冻结；
> `v3.1.4 / exp_017 / exp_018 / exp_019 / exp_020 / exp_021` 全部历史产物只读。

---

## 0. 定位声明（必须先写清）

1. **不挪用 `Jiandu-254` 九骨干结果**。历次论文中的骨干对比是在**简牍 254 类**上做的；
   本 SPEC 的全部基准**在 118 类跨载体甲骨上按 EXP021 同协议重建**，两套数字不可混引。
2. 唯一例外是**初始化来源**的界定：`exp_001c`（简牍域预训练）与「标准通用视觉预训练」是两个不同的初始化，
   必须分行报告，**不得合并成一个「预训练骨干」口径**。
3. 本 SPEC 的目标是回答一个具体问题：**当前 118 类甲骨成绩到底有多少来自「甲骨任务本身」、
   多少来自「DINOv2 + 简牍预训练」这一特定组合？** 因此七组基线是**同一协议下的对照**，不是刷分。

---

## 1. 基线矩阵（7 组 / 8 行）

| # | 基线 | 初始化来源 | 可训练部分 | 训练损失 | 需内层选参 |
|---|---|---|---|---|---|
| 1 | **DINOv2 Frozen** | `exp_001c`（简牍域）+ 标准 `dinov2_vitb14` 双口径 | 仅 Linear Head | CE | 否（仅 ridge/线性头正则） |
| 2 | **DINOv2 LoRA + CE** | `exp_001c` | Last-Block LoRA r=8 + Head | CE | 是（rank/轮数） |
| 3 | **DINOv2 LoRA + BS** | `exp_001c` | Last-Block LoRA r=8 + Head | `L_BS^(τ)` | 是（τ/轮数） |
| 4 | **DINOv2 Full FT** | `exp_001c` | 全部参数 | CE | 是（lr/轮数） |
| 5 | **ConvNeXt-B** | `timm/convnext_base.fb_in22k_ft_in1k`（ImageNet-22k→1k 通用） | 全部参数 | CE | 是（lr/轮数） |
| 6 | **Swin-B** | `timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k`（ImageNet-22k） | 全部参数 | CE | 是（lr/轮数） |
| 7a | **CLIP ViT-B/16 · Zero-Shot** | `timm/vit_base_patch16_clip_224.openai` | **0 参数（不训练）** | 文本-图像相似度 | 否 |
| 7b | **CLIP ViT-B/16 · Supervised FT** | 同上 | 全部参数 + Linear Head | CE | 是（lr/轮数） |

> **7a 与 7b 必须分两行报告**：前者是零训练参数的零样本迁移，后者是全量微调，二者的监督预算完全不同。
> **7a 的文本侧**：对 118 个甲骨字，同时评估两种 prompt——
> ① 汉字本身（`"甲骨文「{char}」"`）；② 英文/拼音描述（`"an ancient Chinese oracle bone character"`）。
> 若中文 prompt 因 CLIP 词表分词问题退化，须如实记录并给出「CLIP 零样本不适用于古文字」的结论，而不是隐去。

---

## 2. 统一协议（与 EXP021 完全一致，不得改动）

| 项 | 规定 |
|---|---|
| 划分 | **4 折 Source-LOCO**（X / G / H / L），外层训练＝该折 3 个开发来源，外层测试＝被留出来源全部查询 |
| 训练集 | `Train_Query`（**已排除 support group**，即 `stage1_v2_split_ids.json` 的 `train`） |
| 内层 | 3 轮 C+（每轮用 2 个训练来源训练、在第 3 个上评测选参），零训练样本类按 C+ 规则屏蔽 |
| 增强白名单 | 与 EXP021 完全相同（随机水平翻转、±10° 旋转、亮度/对比度 ±0.2、随机擦除 p=0.25） |
| 最大 epoch | **8**（早停 patience=3，监控内层 `C_eval` Macro-F1） |
| batch size | 32（每流）；Full FT / ConvNeXt / Swin 可降到 24 以适配 24 GB，须在报告中注明 |
| 优化器 | AdamW，wd 0.01，warmup 5%，cosine，grad-clip 1.0 |
| 种子 | **42 / 43 / 44 各自独立**完成内层选参与外层评测 |
| 禁止 | 不得用 outer query 参与任何选参；不得跨基线共享选出的超参；不得扩 τ 网格（`{0,0.5,1.0,1.5}`） |

---

## 3. 评测指标（与 EXP021 同一实现 `stage1_v2.metrics_block`）

1. **Top-1 / Macro-F1 / Weighted-F1 / Tail-F1**（Tail = 冻结 30 类，频次 15–49）；
2. **逐来源**（X / G / H / L）拆解 + 4 来源 Holm 校正；
3. **四层训练样本量分桶**（`n=0` / `1–2` / `3–9` / `≥10`）；
4. **逐种子独立 10,000 次 Group-Cluster Bootstrap**（cluster = `group_id`，8,637 个），
   p 用 add-one correction，`p<1e-4` 记 `<0.0001`；**严禁把 3 种子拼成 27,993 条**；
5. **效率**：参数量、单图端到端推理延迟（ms，bs=1 与 bs=32）、峰值显存、训练卡时；
6. **覆盖对齐 Tail-27**（剔除 廣/斤/解）与原始 Tail-30 双报。

---

## 4. 纯 CPU 预查结果（本机 `lab-3090`，2026-12-11 实测）

### 4.1 软件栈

| 包 | 版本 |
|---|---|
| torch | **2.5.1+cu121** |
| timm | **1.0.11** |
| transformers | 4.50.3 |
| torchvision | 0.20.1+cu121 |
| **open_clip** | **未安装**（`ModuleNotFoundError`）→ CLIP 改用 `timm` 的 OpenAI 权重，**不新增依赖** |

### 4.2 权重可用性（离线缓存）

| 基线 | 需要的权重 | 状态 |
|---|---|---|
| DINOv2（`exp_001c`） | `torch_home/hub/facebookresearch_dinov2_main` + `dinov2_vitb14_pretrain.pth` | ✅ 本地仓库变体已就位 |
| DINOv2（标准通用） | 同上 `dinov2_vitb14_pretrain.pth` | ✅ |
| **ConvNeXt-B** | `models--timm--convnext_base.fb_in22k_ft_in1k` | ✅ **已缓存** |
| **Swin-B** | `models--timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k` | ✅ **已缓存** |
| **CLIP ViT-B/16** | `models--timm--vit_base_patch16_clip_224.openai` | ✅ **已缓存**（无需 open_clip） |
| （备选）SigLIP2-base | `models--google--siglip2-base-patch16-224` | ✅ 已缓存（非本 SPEC 要求，可作补充） |

**网络状态**：`huggingface.co` **不可达**（TimeoutError），`download.pytorch.org` / `openaipublic.azureedge.net` 可达。
→ **结论：7 组基线全部可离线运行，不需要联网下载**。这是本 SPEC 能立刻立项的前提。

### 4.3 卡时预估（GPU0 单卡 RTX 3090 24 GB）

| 基线 | 单 run 估计 | run 数（内层 36 + 外层 12） | 小计 |
|---|---:|---:|---:|
| DINOv2 Frozen + Linear | 0.3 min | 12（无内层选参） | 0.1 h |
| DINOv2 LoRA + CE | 2.0 min | 48 | 1.6 h |
| DINOv2 LoRA + BS | 2.0 min | 48（τ 复用 CE 臂 τ=0） | 1.6 h |
| DINOv2 Full FT | 4.0 min | 48 | 3.2 h |
| ConvNeXt-B | 4.5 min | 48 | 3.6 h |
| Swin-B | 5.0 min | 48 | 4.0 h |
| CLIP Zero-Shot | 2.0 min（纯推理） | 12 | 0.4 h |
| CLIP SFT | 4.0 min | 48 | 3.2 h |
| **合计** | — | **312** | **≈ 17.7 h** |

> 建议按 **7a → 1 → 2/3 → 4 → 7b → 5 → 6** 顺序串行，每段结束落 JSONL 断点；
> 若时间不足，优先保证 **1 / 2 / 3 / 7a** 四组（覆盖「冻结 vs LoRA」「通用 vs 域内」「零样本 vs 有监督」三个关键对照），
> 其余作为第二批。

---

## 5. 预登记终点与判定规则

| 终点 | 定义 |
|---|---|
| 主终点 | `Macro-F1`（pooled 9,331） |
| 次要 | `Top-1`、`Tail-F1` |
| 关键对照 | ① `exp_001c` 初始化 vs 标准 DINOv2 初始化（同臂）；② `DINOv2 LoRA+BS` vs `ConvNeXt-B` / `Swin-B`；③ `CLIP Zero-Shot` vs `CLIP SFT` |
| 判定 | 若某通用骨干在**同协议**下显著优于 `DINOv2 LoRA+BS`（Holm 校正后），则必须重写「简牍预训练是主要增益来源」这一主张 |

---

## 6. 待 GPT 裁定的事项

1. 目录命名：`experiments/exp_022_universal_vision_baselines/` 还是并入 `exp_021_matched_factorial/`？
2. 是否接受「CLIP 用 `timm` 实现、不引入 `open_clip`」这一依赖决策？
3. 17.7 h 是否需要分批（第一批 4 组 ≈ 3.7 h，第二批 4 组 ≈ 14 h）？
4. 是否需要 `exp_001c` **vs** 标准 DINOv2 的双初始化对照（会使基线数从 8 行增加到 10 行，卡时 +约 3.2 h）？
