# SPEC: exp_001b_backbone_benchmark (Metric Fix, Offline Audit & Fair Multi-Backbone Selection on Jiandu-254 v1.0)

## 1. 算力路由与运行控制
- **运行模式**：先离线复评 + 5 模型 `SMOKE`（各 20 steps + 断点恢复自检），通过后转 `FULL`（5 组横向对比串行）；独立纯 CPU 后台拉取 `preset p0`（`HUST-OBC`, `CHUBS`）
- **目标机器**：`ssh lab-3090`（conda 环境 `lz_env`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=1`（单卡 RTX 3090 24 GB，严禁触碰 GPU0；CPU 拉库任务强制 `CUDA_VISIBLE_DEVICES=""`）
- **数据路径**：统一读取 `$DATA_ROOT/Jiandu_Core_254`，加载前强制校验 `Jiandu-254 v1.0` 权威解压态 SHA256（`0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178`）；**`val_agent` 继续物理封存严禁访问**；`timm` 拉权重默认注入 `HF_ENDPOINT=https://hf-mirror.com`（若本地已有缓存则离线优先）
- **断点续训**：`--resume auto`（强制开启，每 Epoch 保存 `last.pt` 与 `best_val_macro_f1.pt`）
- **自动关机**：`OFF`（`lab-3090` 严禁执行任何 `shutdown` / `reboot` 命令）
- **最长耗时与早停止损红线**：
  - 5 组横向对比预计总耗时 2.5~3.2 小时，硬上限 6.0 小时；
  - 统一固定 `epochs = 15`、取消早停（`patience = 15`），严格按 `val_model` Balanced Macro-F1 选择 `best_val_macro_f1.pt` 评估 `test_frozen`（并记录 Epoch 12–15 `val_model` 走势）；
  - 单组异常立即中止：Loss 出现 NaN/Inf、单卡峰值显存 >= 22 GB（如全量微调显存偏高自动将 `batch_size=32, grad_accum=2` 调整为 `16 × 4` 保持有效 Batch=128 不变，注意原 `train_baseline.py` 单卡实际有效 batch=64 时请核对并统一所有对比模型有效 Batch=128，回执如实标注）、或 Epoch 2 结束 `val_model` Top-1 < 5%。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/001-jiandu-baseline`（commit `466c28c`，既有半冻结 `A0_100_nostop`：Top-1 75.27% / Macro-F1 69.78%）
- **核心科学假设与选型目标**：
  1. **评测修复与历史复盘（P0）**：修正桶内 F1 丢弃跨桶 FP 的 Bug 并用恒等式断言锁死，厘清 `LA (γ=1)` 真实跨桶混淆行为，同时验证零成本 Post-hoc Logit Adjustment（$\tau \in [0, 1.0]$）能否在 CE 模型上无损提升 Macro-F1；
  2. **核查 DINOv2 冻结深度瓶颈**：验证 `dinov2_vitb14` 全量解冻（配合 Layer-wise LR Decay）相比只解冻后 4 层（75.27% / 69.78%）是否存在显著欠拟合空间（预计精度差距将直接决定后续底座微调策略）；
  3. **跨架构公平摸底与底座选型**：在完全一致的 `Jiandu-254 v1.0` `train_full`（46,478 张 / `seed=42` / 224×224 / 15 epoch）协议下，横向对比 **经典 CNN (`ResNet-50`)、现代强 CNN (`ConvNeXt-Base`)、层次化窗口 ViT (`Swin-Base`)、多模态微调 (`CLIP ViT-B/16`)** 与 **自监督 ViT (`DINOv2-B/14`)**，凭实测 Top-1、Macro-F1、Head/Medium/Tail F1、低分辨率鲁棒性、Recall@5、显存与吞吐锁定最终底座与强基线靶子。

## 3. 核心架构、统一协议与代码接口

### 3.1 涉及新增/修改的文件路径
- `utils/metrics.py`（修复与增强）：
  - 完整 254×254 混淆矩阵计算全局 `per_class_f1` 后按桶切片，内置硬断言 `abs((19*Head + 112*Med + 123*Tail)/254 - Overall) < 1e-10`；
  - 补齐 3×3 跨桶混淆矩阵、Tail 子桶（`Tail-A: 20–49`, `Tail-B: 50–99`, `Non-Tail: >=100`）、`原始分辨率(5档) × 频率桶(3档)` 二维准确率表、以及 **Source-level Paired Cluster Bootstrap**（按 720 条独立 `source_id` 重采样 2,000 次）。
- `models/backbone_factory.py`（新增）：统一封装 5 种预训练骨干，全部接相同的特征投影与余弦温度头 `Proj(D -> 512) + Cosine Scale Classifier (s ∈ [10, 30], init 16)`，保证决策头与 `A0_100_nostop` 严格一致；同时提供各模型专属的标准化参数分组（`param_groups`）与预处理均值/方差（注意：`CLIP ViT-B/16` 必须使用 CLIP 官方均值 `(0.48145466, 0.4578275, 0.40821073)` 与方差 `(0.26862954, 0.26130258, 0.27577711)`，其余 4 个模型使用 ImageNet 标准均值方差，避免预处理错配不公）。
- `train_baseline.py`（审计与扩展）：支持 `--arch {dinov2_b14_last4, dinov2_b14_full, resnet50, convnext_base, swin_base, clip_vitb16}`、审计并修复 `best.pt` 加载逻辑、固定 `--epochs 15 --patience 15`、统一单卡有效 Batch Size = `128`（如 `batch=32 × grad_accum=4`，或显存充裕时 `batch=64 × grad_accum=2`；若需对照 `exp_001` 单卡 `32×2=64` 则请核查原实际有效 batch 并在回执中明确对齐，确保 5 组间 100% 一致）。
- `scripts/reeval_exp001b_offline.py`（新增）：离线重算既有 4 组 `.npz` + 统一双口径（Natural: $z + \gamma \log \pi$，Balanced: $z - (1-\gamma) \log \pi$）+ Post-hoc LA 扫描 $z_{\text{adj}}(c;\tau) = z(c) - \tau \log \pi_c, \; \tau \in \{0.0, 0.1, \dots, 1.0\}$（$T_\tau$ 与最优 $\tau^*$ 严格仅在 `val_model` 拟合选取）。
- `scripts/run_exp001b_benchmark_lab3090.sh`（新增）：`nvidia-smi` 检查 → 离线复评 → 5 模型 `SMOKE` → 5 组 `FULL` 串行 → 统一汇总对比表与 Cluster Bootstrap（严禁包含任何关机/重启指令）。

### 3.2 各对比骨干公平微调超参（防人为压低基线）
所有 5 组均采用：`AdamW`、`weight_decay = 0.05`、`CosineAnnealingLR` + 前 5% steps 线性 Warmup、梯度裁剪 `max_norm = 1.0`、Standard CE（$\gamma=0.0$）、`bf16`、统一 224×224 Bicubic 输入 + 轻度旋转 `±5°`、`epochs = 15`、`seed = 42`、训练集 `train_full`（46,478 张）。各骨干规范微调学习率如下：
- **`resnet50`** (`timm`: `resnet50.a1_in1k`)：全量微调，`backbone_lr = 3e-4`，`proj/cls_lr = 1e-3`；
- **`convnext_base`** (`timm`: `convnext_base.fb_in22k_ft_in1k`)：全量微调 + `drop_path_rate = 0.2`，`backbone_lr = 1e-4`（4 stages 轻量 LLRD=0.8），`proj/cls_lr = 5e-4`；
- **`swin_base`** (`timm`: `swin_base_patch4_window7_224.ms_in22k_ft_in1k`)：全量微调 + `drop_path_rate = 0.2`，`backbone_lr = 1e-4`（4 stages LLRD=0.8），`proj/cls_lr = 5e-4`；
- **`clip_vitb16`** (`timm`: `vit_base_patch16_clip_224.openai`)：全量微调，`top_block_lr = 5e-5`（12 blocks LLRD=0.75），`proj/cls_lr = 5e-4`，使用 CLIP 专属归一化；
- **`dinov2_vitb14_full`**（离线 `dinov2_vitb14` 无 Registers）：全量解冻 12 blocks，`top_block_lr = 5e-5`（12 blocks LLRD=0.75，即 Block 11 约 `5e-5`、Block 0 约 `2.1e-6`，保护底层通用视觉先验不崩塌），`proj/cls_lr = 5e-4`。

### 3.3 核心模块参考原型代码（统一多骨干工厂 + LLRD 分组）
```python
import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

class UnifiedCosineClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int = 254, proj_dim: int = 512, init_scale: float = 16.0, is_dinov2: bool = False):
        super().__init__()
        self.backbone = backbone
        self.is_dinov2 = is_dinov2
        self.proj = nn.Linear(embed_dim, proj_dim)
        self.classifier_weight = nn.Parameter(torch.empty(num_classes, proj_dim))
        nn.init.xavier_uniform_(self.classifier_weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    def forward(self, x: torch.Tensor):
        if self.is_dinov2:
            feats = self.backbone.forward_features(x)
            feat = feats["x_norm_clstoken"]  # [B, 768]
        else:
            feat = self.backbone(x)          # timm num_classes=0 -> pooled [B, D]
        z = F.normalize(self.proj(feat), dim=-1)
        w = F.normalize(self.classifier_weight, dim=-1)
        scale = self.log_scale.exp().clamp(10.0, 30.0)
        logits = scale * F.linear(z, w)
        return {"logits": logits, "z": z, "scale": scale}

def build_vit_llrd_param_groups(model: UnifiedCosineClassifier, top_lr: float = 5e-5, layer_decay: float = 0.75, head_lr: float = 5e-4, wd: float = 0.05):
    num_layers = len(model.backbone.blocks)
    groups = {}
    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("blocks."):
            layer_id = int(name.split(".")[1]) + 1
        elif any(k in name for k in ("patch_embed", "pos_embed", "cls_token")):
            layer_id = 0
        else:
            layer_id = num_layers
        scale = layer_decay ** (num_layers - layer_id)
        no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("pos_embed" in name) or ("cls_token" in name)
        key = (layer_id, no_decay)
        groups.setdefault(key, {"params": [], "lr": top_lr * scale, "weight_decay": 0.0 if no_decay else wd})["params"].append(p)
    param_groups = list(groups.values())
    param_groups.append({"params": list(model.proj.parameters()), "lr": head_lr, "weight_decay": wd})
    param_groups.append({"params": [model.classifier_weight, model.log_scale], "lr": head_lr, "weight_decay": 0.0})
    return param_groups
```

## 4. 实验矩阵与验收标准

### 4.1 `exp_001b` 执行矩阵（统一 `train_full` 46,478 / CE / `seed=42` / 15 Epoch）
| 编号 | 骨干模型 | 架构家族 | 微调策略 | 预计耗时 | 核心对比目的 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R0** | 离线复评既有 4 组 `.npz` | — | 零重训 | ~2 min | 修复桶内 F1 Bug + 3×3 跨桶混淆 + Post-hoc LA 扫描 + 分辨率×频率表 |
| **R1** | 5 模型 `SMOKE`（各 20 steps） | 全部 | 验证加载/显存/续训 | ~8 min | 确认无 NaN、无 OOM、显存 < 22 GB、`--resume auto` 正常 |
| **R2** | `resnet50` | 经典 CNN | 全量微调 | ~18 min | 经典 CNN 强基线锚点 |
| **R3** | `convnext_base` | 现代强 CNN | 全量 + LLRD | ~35 min | 检验纯卷积在简牍局部笔画/纹理上的真实上限 |
| **R4** | `swin_base` | 层次化窗口 ViT | 全量 + LLRD | ~35 min | 检验多尺度局部窗口注意力在低清简牍上的上限 |
| **R5** | `clip_vitb16` | 多模态 ViT | 全量 + LLRD (CLIP norm) | ~30 min | 检验图文预训练视觉编码器微调上限 |
| **R6** | `dinov2_vitb14_full` | 自监督 ViT | 全量 12 层 + LLRD | ~45 min | 正面对比既有半冻结 `A0_100_nostop` (75.27%/69.78%)，排查冻结瓶颈 |
| **R7** | 后台拉取 `HUST-OBC` + `CHUBS` | 纯 CPU 独立 tmux | `--preset p0` | 后台并行 | 为后续跨载体评测备齐免审批数据源（严禁抢 GPU） |

### 4.2 验收标准（全部写入 `RECEIPT.md`）
1. **P0 评测修复硬通过**：所有新旧实验严格通过 `(19*Head + 112*Med + 123*Tail)/254 == Overall Macro-F1` 断言（误差 `< 1e-10`），输出既有 4 组的真实 Head/Medium/Tail F1、3×3 跨桶混淆矩阵、Tail-A/B 子桶 F1、双口径对照、Post-hoc LA（`val_model` 选 $\tau^*$ 与 `test_frozen` 表现）以及 `best.pt` 逻辑审计结论；
2. **横向对比主表齐全**：并列汇报 **既有半冻结 `DINOv2-last4` + 新增 5 组强骨干** 在 `val_model` 与 `test_frozen` 上的 **Top-1、Macro-F1、Head/Medium/Tail F1、5 档分辨率分桶 Top-1、Recall@5、Recall@10、标定前/后 ECE & NLL、参数量、峰值显存、单图推理延迟（ms）与总训练耗时**；
3. **显著性与收敛核查**：汇报胜出模型对比 `DINOv2-last4` 的 **Source-level Paired Cluster Bootstrap** 95% CI 与双侧 p 值，以及各模型 Epoch 12–15 `val_model` 曲线走势；
4. **后台数据拉取回执**：汇报 `HUST-OBC` 与 `CHUBS` 在 `lab-3090` 上的网络探测与拉取落地状态；
5. **暂不合并 `main`**，待主控与 GPT 审阅横向 PK 结果并正式敲定最强底座后，再推进下一步。

## 5. 回传格式要求（严禁省略校验表与断言结果，必须单代码块包裹，第一行严格使用以下路由头）

[FROM: DSH -> TO: Gemini | 阶段: 阶段3-横向对比选型回执 | 实验: exp_001b]
