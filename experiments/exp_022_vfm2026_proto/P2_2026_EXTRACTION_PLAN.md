# P2 · 2025-2026 官方仓库纯 PyTorch 无依赖抽取清单（不装 mmcv/mmseg/einops）

> 只读核查 `/home/lhdx/r08/ref_repos_2025_2026/`。lz_env 已装：torch 2.5.1 / torchvision / timm 1.0.11 / transformers / peft / scipy / accelerate；**未装** mmcv/mmseg/mmdet/einops/hydra/omegaconf/fvcore/iopath。
> 抽取目标：仅取核心数学/适配层，用 `torch.reshape/permute` 替换任何零星 `einops`，直接接入我们的 DINOv2-B/14 (exp_001c) 4 折 Inner/Outer 协议。

## 1. LIFT-plus (TPAMI 2026)
- **可直接剥离**：
  - `utils/losses.py`（纯 PyTorch）：`BalancedSoftmaxLoss`、`LogitAdjustedLoss`、`LDAMLoss`、`ClassBalancedLoss`、`FocalLoss`、`LADELoss`；
  - `models/classifiers.py`：`CosineClassifier`、`L2NormClassifier`、`LayerNormClassifier`（均为 `nn.Linear` 子类）；
  - `models/modules.py`：`LoRA(nn.Module)`（可与我们 blocks.11 LoRA 对齐）。
- **依赖**：仓库 19 个 .py 仅 `trainer.py` / `models/models.py` 引用 `timm`（已装），**无 einops/mmcv**；需丢弃 datasets/main/trainer（ImageNet-LT 等外部数据）。
- **核心超参**：loss 类型（BS τ / LA τ / LDAM m·s）、cosine classifier scale s（16/30）、LoRA r∈{4,8,16}/α=2r/dropout 0.05；loss 权重 λ。
- **显存/耗时**（exp_001c LoRA r8, bs32, 224², FP32）：≈2.0–2.4 GiB；1 个 Inner run（~3500 样本×8 epoch）≈2.5–3.5 min（3090 实测口径同 P1 LoRA）。
- **难度**：**低**（纯 torch/timm，可直接作为 Table I 长尾基线替换）。

## 2. SoMA (CVPR 2025 Highlight)
- **可直接剥离**：`rein/peft/sora.py`（165 行级）——`SoraConfig`、`SoraModel`、`LoraLayer`、`Linear(nn.Linear, LoraLayer)`（SVD/次奇异子空间分解 + 适配）；`tools/convert_models/convert_dinov2_sora.py` 的 SVD 拆分/权重重排思路（可选）。
- **依赖**：`sora.py` + `LoraLayer` 仅 `torch/nn/math`；MMSeg/mmdet 仅存在于 `DGOD/` 与 configs，可整体丢弃；`einops` 仅在 `DGOD/rein/models/backbones/dino_layers/efficient_attention.py`（1 文件，不抽取即可）；`timm` 仅 dino backbone 辅助（已装）。
- **抽取方案**：直接拿 `sora.py` 的 `SoraModel` / `Linear` 替换我们的 `OrthogonalSubspaceAdapter`（或合并两实现，保留 k/rank/ortho_reg 超参）；接入 exp_001c blocks.11 attn 的 qkv/proj（768→2304/768）。
- **核心超参**：SVD 次奇异子空间 `rank`（SoMA 原文 r=8/16）、主空间保留 `k`（冻结能量主导）、适配缩放 α、是否 `merge_weights()` 合并。
- **显存/耗时**：适配器参数量 ≪ LoRA（如 k=8,rank=8 两层仅 128 参数 vs LoRA 36,864）；训练显存与耗时与全 LoRA 同级（≈2.0 GiB，2.5–3.5 min/Inner run）；合并后推理零额外延迟。
- **难度**：**低–中**（需去 MMSeg 工程外壳，数学核心极简）。

## 3. test-time-registers (NeurIPS 2025 Spotlight)
- **可直接剥离**：
  - `shared/hook_manager.py`、`shared/hook_fn.py`、`shared/algorithms.py`（通用 hook 机制：注册/干预）；
  - `dinov2/dinov2_hook_manager.py`（`Dinov2HookManager(HookManager)`）、`dinov2/dinov2/hub/hook_fn.py`（`sign_max`、`activate_on_registers(module, input, output, model, neuron_indices, scale, normal_values)`）；
  - `custom_model/custom_hook_manager.py`（示例：任意自定义模型）。
- **依赖**：上述核心仅 `torch/numpy`；`einops` 出现在 `clip/clip/preprocess.py`、`clip/clip/transformer.py`、`dinov2/dinov2/eval/segmentation_m2f/.../vit.py`（均非必抽，可忽略）；`mmcv/mmseg/omegaconf/fvcore` 仅出现在 `dinov2/eval/*`（分割/深度评估，整目录丢弃）；`clip/` 副本可弃（我们有 timm CLIP）。
- **抽取方案**：把 `hook_manager`/`hook_fn` 直接以模块挂到 exp001c 的 blocks（逐层 `register_forward_hook`），对高范数/register 伪影 token 执行 `scale` 缩放/插值干预（Test-time Registers 思路，可与我们的 `FreqArtifactTokenPurifier` 的 `gate_norm` 对照消融）。
- **核心超参**：`num_registers`、`neuron_indices`（Top-K 高范数 token）、`scale`（抑制强度）、`normal_values`（替换/参照模式）、层位置集合。
- **显存/耗时**：仅前向推理/训练前向 hook，**零新增参数**；逐 batch 额外开销 <1–2%（hook 逐 token 缩放），显存增量 ≈0。
- **难度**：**低**（hook 级直接接 exp_001c，无依赖）。

## 4. GeCo (CVPR 2026) 与 H2T (TPAMI 2026)
### GeCo
- **可直接剥离**：`rein/peft/geco_adapter.py`（`GeCoAdapterConfig`、`GeCoAdapterModel`、`LoraLayer`、`Linear`——DINOv2 流形曲率/几何适配）；`rein/models/utils/geco_regularizer.py`（`GeCoRegularizer(nn.Module)`，流形曲率正则）。
- **依赖**：这两个文件仅 `torch`/`timm`（已装）；**无 einops**；`mmseg/mmdet/mmcv` 仅 configs/segmentor/optimizer 构造器（可弃）；`rein/models/backbones/dino_v2.py` 等为 DINOv2 副本（可改用已有 exp_001c）。
- **抽取方案**：抽 `GeCoRegularizer` 作为附加 loss 项（挂到我们任意臂，如 P1/长尾臂），`geco_adapter.py` 的曲率适配可与 SoMA/Ortho adapter 做消融；需把 `GeCoAdapterModel` 的 forward signature 改为我们 `blocks.11` 包装。
- **核心超参**：正则权重 λ、曲率/层级（levels 选择）、adapter rank/r、温度 τ。
- **显存/耗时**：曲率正则需额外 Gram/特征二阶统计（batch 内 ≤32×256×768 特征），预测 +0.2–0.5 GiB；训练耗时 +5–15%（视 levels 数）；单 Inner run 约 3–4 min。
- **难度**：**中**（需从 rein 框架剥离两个文件 + 少量接口改写；无 mmseg 依赖即可运行）。

### H2T (TPAMI 2026)
- **可直接剥离**：`methods.py`（`H2T(x1, x2, rho=0.3)`、`H2Tv2(nn.Module)`、`LearnableWeightScaling`——长尾特征融合/权重缩放）；`loss.py`（`LDAMLoss`、`RIDELoss`、`ResLoss`、`LabelAwareSmoothing`）。
- **依赖**：33 个 .py **无 einops/mmcv/mmseg 命中**（纯 torch/numpy；`models/` 为 ResNet/RE-SAM 两阶段特征融合网络，可仅复用 `methods.py`+`loss.py` 数学模块，丢弃 datasets/train_stage1/2 与 ResNet 主干）。
- **抽取方案**：`H2Tv2`/`LearnableWeightScaling` 作为 head 侧的"双分支特征融合"模块接入 exp_001c 的 pooled feature（如 Mean 与 PSRG/Purifier 两路 pooled 特征融合），`loss.py` 的 LDAM/RIDE 可替换/对照 BS。
- **核心超参**：融合系数 ρ（0.1–0.5）、`LearnableWeightScaling` 温度/缩放、LDAM m_max/DRW 周期、RIDE 的 KL 权重/专家数。
- **显存/耗时**：纯 head 侧，新增参数 <1M；显存增量 <0.5 GiB；每 epoch 耗时增量 <5%；单 Inner run ≈2.5–3.5 min。
- **难度**：**低**（纯 torch，抽两个文件即可用；若要完整两阶段训练则高，不推荐）。

## 5. 建议 P2 接入顺序（可直接开写）
1. **H2T**（低）：`loss.py`(LDAM/RIDE) + `methods.py`(H2Tv2 head 融合) → 作为 Table I 长尾基线补强；
2. **LIFT-plus**（低）：`losses.py` + `classifiers.py`(Cosine/LA/BS) → 对齐长尾 SOTA 选参；
3. **test-time-registers**（低）：hook_manager/hook_fn 挂 exp_001c blocks → 伪影 token 干预消融；
4. **SoMA**（低–中）：`sora.py` 换入 `OrthogonalSubspaceAdapter` 实现；
5. **GeCo**（中）：`geco_regularizer.py` + `geco_adapter.py` 作为曲率正则/适配消融。

## 6. 精确抽取清单（本次文件级依赖扫描；可直接动工）

> 扫描结论：下列所选核心文件**均不含 einops 调用**（einops 只出现在未抽取的辅助文件：SoMA `DGOD/rein/models/backbones/dino_layers/efficient_attention.py`；test-time-registers `clip/clip/preprocess.py`、`clip/clip/transformer.py`、`dinov2/dinov2/eval/segmentation_m2f/models/backbones/vit.py`）。**mmcv/mmseg/mmdet 行仅 1 处**需替换：GeCo `rein/models/utils/geco_regularizer.py` 第 8 行 `from mmseg.registry import MODELS` 及类上的 `@MODELS.register_module()` 装饰器 → 删除装饰器/直接普通 `nn.Module`；其余所选文件无 mmcv/mmseg 依赖。无需安装 einops/mmcv。

| 仓库 | 抽取 1–3 文件（行数） | 需替换的 einops/mmcv 行 | 公平预算超参空间（≤2 档主超参 × 36 Inner + 12 Outer = 84 runs/臂，与 P1 单配置对齐） | 单折显存/耗时（exp_001c, LoRA r8/适配器, bs32, FP32, 3090） |
|---|---|---|---|---|
| LIFT-plus | `utils/losses.py`(147) + `models/classifiers.py`(39) + `models/modules.py`(110) | **无**（0 行 einops/mmcv/timm 依赖） | loss 类型固定 2 档主超参：BS τ∈{0.5,1.0} / LA τ∈{0.5,1.0} / LDAM m_max∈{0.3,0.5}；cosine scale s=16（固定） | ≈2.0–2.4 GiB；Inner run ≈2.5–3.5 min（单折 4 折共约 10–14 min） |
| SoMA | `rein/peft/sora.py`(259) + `tools/convert_models/convert_dinov2_sora.py`(125) | **无**（2 文件 0 行 einops/mmcv；仅 timm 在未抽取的 dino_v2 辅助文件里） | 次奇异子空间 rank∈{8,16}（k=4 固定、alpha=16 固定） | ≈2.0–2.2 GiB（适配器极小）；Inner run ≈2.5–3.0 min；merge 后推理零延迟 |
| test-time-registers | `shared/hook_manager.py`(190) + `shared/hook_fn.py`(46) + `shared/algorithms.py`(83) + `dinov2/dinov2_hook_manager.py`(24) + `dinov2/dinov2/hub/hook_fn.py`(39) | **无**（5 文件 0 行 einops/mmcv；einops 只在未抽取的 clip/eval 文件） | num_registers∈{1,2}（scale=1.0、top-k=16 固定，挂 blocks 8–11） | 零新增参数、显存增量≈0；训练前向额外 <1–2% 耗时（≈+2 s/Inner run） |
| GeCo | `rein/peft/geco_adapter.py`(259) + `rein/models/utils/geco_regularizer.py`(268) | **L8** `from mmseg.registry import MODELS` + `@MODELS.register_module()`（删除装饰器/改普通 nn.Module）；无 einops | 曲率正则权重 λ∈{0.05,0.1}（levels=[-1] 固定、rank=8 固定） | 显存 +0.2–0.5 GiB（≈2.4–2.8 GiB）；耗时 +5–15%（Inner run ≈3–4 min） |
| H2T | `methods.py`(76) + `loss.py`(312) | **无**（0 行 einops/mmcv/timm） | 融合系数 ρ∈{0.1,0.3}（LDAM m_max∈{0.3,0.5} 为第二档，二选一固定另一项；RIDE 不启用默认） | 纯 head 侧，显存 <+0.5 GiB（≈2.2–2.6 GiB）；每 epoch <+5%（Inner run ≈2.5–3.5 min） |

**统一公平预算口径**：每臂 Inner = 4 折 × 3 种子 × 3 轮 × ≤2 主超参档 = ≤72 runs；Select = 12 组（按 Batch 1 分层规则或联合均值）；Outer = 3 种子 × 4 折 = 12 runs；单配置合计 ≤84 runs（与 P1 单配置一致）。P2 抽取完成后可按 Table I 直接替换老基线（LDAM/CORAL/MixStyle/BCL/LIFT-）并保持同底座/同增强/同选参预算。
