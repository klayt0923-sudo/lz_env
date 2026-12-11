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
| 7a | **CLIP ViT-B/16 · Zero-Shot** | 需**文本塔 + 分词器**（离线缺失，见 §4.4 备选①/②） | **0 参数（不训练）** | 文本-图像相似度 | 否 |
| 7b | **CLIP ViT-B/16 · Supervised FT** | `timm/vit_base_patch16_clip_224.openai`（**视觉塔已离线可用**） | 全部参数 + Linear Head | CE | 是（lr/轮数） |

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
| **CLIP ViT-B/16（视觉塔）** | `models--timm--vit_base_patch16_clip_224.openai` | ✅ **已缓存**，但**仅视觉塔**（598.6 MB，`timm` 加载为 `VisionTransformer`，无 `text_*` 属性） |
| **CLIP ViT-B/16（文本塔 + 分词器）** | `openai/clip-vit-base-patch16` | ❌ **未缓存**，且 `huggingface.co` 不可达 → 文本 Prompt 零样本**离线不可用** |
| （备选双塔）SigLIP2-base | `models--google--siglip2-base-patch16-224` | ⚠️ **双塔权重已缓存**（1.5 GB，`SiglipModel` 可离线加载、含 `text_model`），但**分词器文件缺失**（快照内仅 `config.json` + `model.safetensors`），且 `sentencepiece` 未安装 → 仍无法做文本零样本 |
| （备选）SigLIP2-base | `models--google--siglip2-base-patch16-224` | ✅ 已缓存（非本 SPEC 要求，可作补充） |

**网络状态**（逐一实测）：`huggingface.co` **不可达**；`download.pytorch.org` / `openaipublic.azureedge.net` 可达；
**`pypi.org` / `files.pythonhosted.org` / `mirrors.aliyun.com` / `hf-mirror.com` 均可达**（仅官方 HF 域名被阻断）。
`sentencepiece` **未安装**。

→ **结论**：**6 组基线（视觉侧）全部可纯离线运行**；
**唯一缺口是 CLIP Zero-Shot 的文本塔与分词器**，而该缺口**可在 2–5 分钟内经镜像一次性补齐**（见 §4.4），
不影响其余基线的立项与开卡。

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

### 4.4 CLIP 文本塔的依赖缺口与两条合规备选（必读）

**问题**：`timm` 的 `vit_base_patch16_clip_224.openai` **只含视觉编码器**（已实测 `type = VisionTransformer`、
无任何 `text_*` 属性、`num_features = 768`）。它可以支撑「CLIP SFT」与「视觉原型零训练评测」，
但**无法运行基于中/英文文本 Prompt 的标准 CLIP Zero-Shot**。

**实测结论**：

| 项 | 状态 |
|---|---|
| `timm` CLIP 视觉塔 | ✅ 可用（离线） |
| `openai/clip-vit-base-patch16` 文本塔 + 分词器 | ❌ 未缓存，HF 官方域名不可达 |
| SigLIP2-base 双塔权重 | ⚠️ 已缓存且可离线加载，但**分词器文件缺失** |
| `sentencepiece` | ❌ 未安装（`AutoTokenizer` 直接抛 `ValueError`） |
| `pypi.org` / `hf-mirror.com` | ✅ **可达** |

**两条合规备选（请 GPT 裁定其一）**：

| 备选 | 做法 | 代价 | 影响面 |
|---|---|---|---|
| **① 一次性补塔**（推荐） | `pip install sentencepiece`（pypi 可达）+ 设 `HF_ENDPOINT=https://hf-mirror.com` 拉取 `openai/clip-vit-base-patch16` 的 **text tower + tokenizer** | 约 2–5 分钟，一次性、可复现、不影响任何既有结果 | 保留标准 CLIP Zero-Shot 语义；需在 SPEC 记录镜像来源与权重 SHA256 |
| **② 改定义为视觉零微调参照** | 把该行改为 **`CLIP Vision Frozen 5-shot Prototype / Linear Probe`**，并在报告中声明「文本 Zero-Shot 因离线无文本塔、且古文字汉字 prompt 的分词与语料适配受限而暂缺」 | 0 依赖 | 失去「文本-图像对齐」这一维度，但仍是合法的零微调视觉参照 |

> **无论选哪条，都必须声明古文字 Prompt 的固有局限**：CLIP/SigLIP 的文本塔主要在自然图像+英文语料上训练，
> 甲骨文单字（如「子」「巳」）在文本侧几乎没有对应语义，中文 prompt 极可能被切为大量 `<unk>`。
> 因此**文本零样本在古文字上本身就预期偏低**，该行应定位为「下限参照」而非「强基线」。
> 若选 ①，建议同时跑「汉字 prompt」与「英文/拼音描述 prompt」两版，如实报告分词退化情况。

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
2. **CLIP 文本塔走哪条备选**（§4.4）：① 经 `hf-mirror.com` 一次性补塔（2–5 min）保留标准 Zero-Shot，还是 ② 改定义为 `CLIP Vision Frozen 5-shot Prototype` 并声明文本 Zero-Shot 暂缺？
   （视觉侧不引入 `open_clip` 这一点已无争议——`timm` 已足够。）
3. 17.7 h 是否需要分批（第一批 4 组 ≈ 3.7 h，第二批 4 组 ≈ 14 h）？
4. 是否需要 `exp_001c` **vs** 标准 DINOv2 的双初始化对照（会使基线数从 8 行增加到 10 行，卡时 +约 3.2 h）？
