# SPEC: exp_001_jiandu_baseline (GlyphProbe Phase 1 Baseline & GATE 1 on Jiandu-254 v1.0)

## 1. 算力路由与运行控制
- **运行模式**：当前为 `CODE_PRESTAGE_LOCAL`（本地编码与静态/数据流单测）；待用户预约 `lab-3090` 并放行后，远程先跑 `SMOKE`（20 steps + checkpoint 保存与 `--resume auto` 恢复自检），通过后转 `FULL`
- **目标机器**：远程执行机 `ssh lab-3090`（4×RTX 3090 预约制免费主力机）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=0,1`（启动前必须 `nvidia-smi` 确认两卡空闲，严禁抢占未指定显卡）
- **数据路径**：统一通过环境变量 `$DATA_ROOT` 拼接 `$DATA_ROOT/Jiandu_Core_254`（严禁硬编码个人绝对路径）；加载清单前强制校验 `jiandu_254_v1_clean_manifest.csv.gz` 的权威解压态 SHA256（`0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178`）；预训练权重支持 `$TORCH_HOME` 或 `--backbone-ckpt` 本地离线加载
- **断点续训**：`--resume auto`（强制开启，每 Epoch 保存 `last.pt` 与 `best_val_macro_f1.pt`，完整保存 `model / optimizer / scheduler / scaler / epoch / best_metric / rng_states`）
- **自动关机**：`OFF`（`lab-3090` 严禁执行任何 `shutdown` / `reboot` 命令）
- **最长耗时与早停止损红线**：
  - 单次全量训练硬上限：7.5 小时（`Jiandu-254` 训练集约 3.7万~4.6万张，预计 2×3090 跑 15 Epochs 约 25~45 分钟，远低于红线）；
  - 前 500 Iteration 自动测算真实吞吐（`samples/sec`）并推算总耗时；若任何意外导致推算总耗时 > 7.5 小时，自动按比例下调总 Epoch 数并告警；
  - 早停策略：基于 `val_model` Balanced Macro-F1，`patience = 4` Epochs（满 15 Epochs 自然结束）；
  - 异常立即中止：Loss 出现 NaN/Inf、单卡峰值显存 >= 22 GB、或 Epoch 2 结束 `val_model` Top-1 < 5%。

## 2. 科学假设与改动目标
- **对应基线分支**：`main`（tag `jiandu-254-v1.0`）
- **核心科学假设（GATE 1）**：
  1. 在零泄漏冻结基准 `Jiandu-254 v1.0` 上，采用 `dinov2_vitb14`（无 Registers，冻结 Block 0–7、解冻 Block 8–11 + 最终 `norm`）与可学习温度余弦分类器可稳定收敛，并建立可靠的强视觉基线；
  2. 相比标准交叉熵（`A0`，$\gamma=0$），引入基于真实训练子集先验的 `Logit-Adjusted Balanced Classification Loss`（`A1`，$\gamma=1.0$，自然采样无过采样）能显著提升 `Macro-F1` 与 `Tail-F1`（123 个尾部类）；
  3. 同时记录 `100%` 全训练集（`A0_100` / `A1_100`）与 `80% train_backbone`（`A1_80` 双随机种子 `42, 3407`）两种口径，为后续 GlyphProbe 模块增量提供严格公平对照，并为 Phase 2 离线导出 `A1_80` 在 `train_policy`（9,296 张）上的零泄漏折外预测 logits 以构建真实混淆图。

## 3. 核心架构与代码接口

### 3.1 涉及新增的文件路径
- `data/jiandu_dataset.py`：
  - 校验 `.csv.gz` 解压态 SHA256 后按 `split_5way` 装载：`train_full`（`train_backbone + train_policy` = 46,478）、`train_backbone`（37,182）、`train_policy`（9,296，仅用于推理导出混淆预测）、`val_model`（3,056）、`val_agent`（3,056，**本实验严格封存不可访问**）、`test_frozen`（5,919，仅最终加载最佳权重一次性评估）。
  - 图像预处理：所有样本均已是 `aspect=1.0` 正方形 RGB，统一 `Resize((224, 224), interpolation=InterpolationMode.BICUBIC, antialias=True)`；训练期仅施加轻度旋转 `RandomRotation(degrees=5)`（不加 RandomResizedCrop/Fourier/Structure View，确保基线纯净），ImageNet 均值方差归一化；支持 `--grayscale` 开关供后续 RGB vs 灰度对照。
  - 返回字典含 `image, target, sample_id, source_id, orig_size, freq_bucket`。
- `models/glyphprobe_backbone.py`：
  - 严格加载 **不带 Registers 的 `dinov2_vitb14`**（支持 `torch.hub` 缓存或 `timm` / 本地权重文件），断言 `patch_toks.shape == (B, 256, 768)`；
  - 冻结 `blocks.0..7`、`patch_embed`、`pos_embed`、`cls_token`；仅解冻 `blocks.8..11` 与 `norm`；
  - 输出 `logits [B, 254]`、`z [B, 512]`（L2 归一化）、`patches [B, 256, 768]`、`scale`。
- `models/losses.py`：
  - `LogitAdjustedLoss(class_counts, gamma)`：先验 $\pi_c = N_c^{\text{active\_train}} / N_{\text{active\_train}}$ 严格由当前实际训练子集统计（自然采样，不混用重采样器）。
- `utils/metrics.py`：
  - 双口径预测：
    - **Balanced 口径（主评价 Macro-F1）**：$\hat{y}_{\text{bal}} = \arg\max_c l_c$；
    - **Natural-Prior 口径（自然先验 Top-1）**：$\hat{y}_{\text{nat}} = \arg\max_c (l_c + \gamma \log \pi_c)$；
  - 全量指标：Top-1、Macro-F1、Head/Medium/Tail Macro-F1、5 档原始分辨率分桶准确率（`<64, 64–96, 96–160, 160–256, >256` px）、以及校准指标 `ECE / NLL / Brier Score`（同时对 `A1_80` 报告 `Recall@5` 与 `Recall@10` 作为后续 Agent 候选集上界锚点）。
- `train_baseline.py`：
  - DDP（`torchrun --nproc_per_node=2`）+ AMP（默认 `bf16`，支持 `--amp fp16` + `GradScaler`）+ `--resume auto` + 500-iter 吞吐统计 + 峰值显存统计 + 结束时自动为 `A1_80` 在 `train_policy` / `val_model` / `test_frozen` 导出预测 logits `.npz`（供 Phase 2 混淆图与配对 Bootstrap 显著性检验）。
- `scripts/run_exp001_lab3090.sh`：一键执行脚本（`nvidia-smi` 检查 → `SMOKE` → 顺序跑完 4 组 `FULL` 实验并汇总 JSON）。
- `tests/test_exp001_manifest_and_pipeline.py`：纯 Python（无 `torch` 依赖）本地单测脚本。

### 3.2 核心公式与超参
- **余弦温度分类头**：
  $$z = \frac{W_p h_{\text{cls}}}{\Vert{}W_p h_{\text{cls}}\Vert{}_2} \in \mathbb{R}^{512}, \quad l_c = s \cdot \frac{z^\top w_c}{\Vert{}w_c\Vert{}_2}, \quad s = \operatorname{clip}(\exp(\tau), 10, 30), \; \tau_0 = \ln 16$$
- **Logit-Adjusted Balanced Classification Loss**：
  $$L_{\text{bal}}(x, y) = -\log \frac{\exp(l_y + \gamma \log \pi_y)}{\sum_{c=1}^{254} \exp(l_c + \gamma \log \pi_c)}, \quad \gamma \in \{0.0, 1.0\}$$
- **优化器与训练超参**：
  - `AdamW`，`weight_decay = 0.05`；
  - 分组学习率：`blocks.8..11 + norm` = `1e-5`，`proj` = `3e-4`，`classifier.weight & log_scale` = `5e-4`；
  - 调度：`CosineAnnealingLR` + 前 5% steps 线性 Warmup；梯度裁剪 `max_norm = 1.0`；
  - Batch Size：每卡 `32`，双卡 `grad_accum = 2`（有效 Batch Size = `128`），`num_workers = 8`，`epochs = 15`（早停 `patience = 4`）。

### 3.3 核心模块参考原型代码（PyTorch）
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GlyphProbeBaseline(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int = 254, embed_dim: int = 768, proj_dim: int = 512, init_scale: float = 16.0):
        super().__init__()
        self.backbone = backbone  # dinov2_vitb14 (strictly without registers)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for idx, blk in enumerate(self.backbone.blocks):
            if idx >= 8:
                for p in blk.parameters():
                    p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True
        self.proj = nn.Linear(embed_dim, proj_dim)
        self.classifier_weight = nn.Parameter(torch.empty(num_classes, proj_dim))
        nn.init.xavier_uniform_(self.classifier_weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    def param_groups(self, lr_backbone=1e-5, lr_proj=3e-4, lr_cls=5e-4, wd=0.05):
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        return [
            {"params": bb_params, "lr": lr_backbone, "weight_decay": wd},
            {"params": list(self.proj.parameters()), "lr": lr_proj, "weight_decay": wd},
            {"params": [self.classifier_weight, self.log_scale], "lr": lr_cls, "weight_decay": 0.0},
        ]

    def forward(self, x: torch.Tensor):
        feats = self.backbone.forward_features(x)
        cls_tok = feats["x_norm_clstoken"]        # [B, 768]
        patch_toks = feats["x_norm_patchtokens"]  # [B, 256, 768]
        assert patch_toks.shape[1:] == (256, 768), f"Unexpected patch shape: {patch_toks.shape}"
        z = F.normalize(self.proj(cls_tok), dim=-1)
        w = F.normalize(self.classifier_weight, dim=-1)
        scale = self.log_scale.exp().clamp(10.0, 30.0)
        logits = scale * F.linear(z, w)
        return {"logits": logits, "z": z, "patches": patch_toks, "scale": scale}

class LogitAdjustedLoss(nn.Module):
    def __init__(self, class_counts: torch.Tensor, gamma: float = 1.0):
        super().__init__()
        priors = class_counts.float().clamp(min=1.0)
        priors = priors / priors.sum()
        self.register_buffer("log_prior", priors.log())
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.gamma * self.log_prior.unsqueeze(0), targets)
```

## 4. 实验矩阵与验收标准

### 4.1 远程上机后的实验矩阵（本次仅完成代码与脚本，不执行训练）
| 实验编号 | 名称 | 训练子集 | 样本数 | 损失函数 ($\gamma$) | 随机种子 | 核心目的 |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `A0_100` | DINOv2-100 标准 CE | `train_full` | 46,478 | Standard CE ($\gamma=0.0$) | 42 | 100% 全数据强视觉基线 |
| `A1_100` | DINOv2-100 长尾均衡 | `train_full` | 46,478 | Logit-Adjusted ($\gamma=1.0$) | 42 | 验证长尾均衡收益 + 100% 最强单模型参考 |
| `A1_80_s42` | GlyphProbe Phase 1 底座 (s42) | `train_backbone` | 37,182 | Logit-Adjusted ($\gamma=1.0$) | 42 | 同数据口径基线 + 导出 `train_policy` 折外预测建混淆图 |
| `A1_80_s3407` | GlyphProbe Phase 1 底座 (s3407) | `train_backbone` | 37,182 | Logit-Adjusted ($\gamma=1.0$) | 3407 | 验证双随机种子稳定性（GATE 1） |

### 4.2 本轮本地预备验收标准 vs 后续上机 GATE 1 验收标准
- **本轮本地预备必过标准**：
  1. `main` 已干净合并 `exp/000d` 且远端已存在 annotated tag `jiandu-254-v1.0`；
  2. 新分支 `exp/001-jiandu-baseline` 已推送，所有 `.py` 通过 `py_compile`，`scripts/run_exp001_lab3090.sh` 通过 `bash -n` 且不含 `shutdown`/`reboot`；
  3. `tests/test_exp001_manifest_and_pipeline.py` 真实跑通并输出：SHA256 校验通过、五分区计数精确无误、`val_agent` 封存断言通过、254 类先验非零、`Jiandu_Core_254` 抽样图像读取与分辨率分桶统计。
- **后续远程 `SMOKE` / `FULL` 必过标准（已编入脚本）**：
  - `SMOKE`：20 steps 零报错、无 NaN/Inf、`patches` 维度断言通过、单卡显存 < 22 GB、`--resume auto` 断点续训成功恢复；
  - `FULL`：完整输出 4 组实验在 `val_model` / `test_frozen` 的 Balanced & Natural Top-1、Macro-F1、Head/Medium/Tail F1、5 档分辨率分桶准确率、ECE/NLL/Brier、Recall@5/10 及 2×3090 实测吞吐与峰值显存。

## 5. 回传格式要求（严禁省略校验与单测结果，必须单代码块包裹）

完成 Step 1（合并与打 Tag）和 Step 2（`exp_001` 本地代码预备与纯 Python 单测）并推送后，请将完整结果包裹在单个独立代码块中回传，第一行严格使用以下路由头：
[FROM: DSH -> TO: Gemini | 阶段: 阶段3-基线代码预备回执 | 实验: exp_001]
