# EXP022 Batch 2 升级（2A/2B/2C）本地环境就绪清单

> **性质**：**只读环境盘点**（本轮未安装、未下载、未训练任何东西）。
> **核查环境**：远端 `lab-3090` / `/home/lhdx/miniconda3/envs/lz_env`（`CUDA_VISIBLE_DEVICES=""`，纯 CPU 侧仅做 `ls` / `import` / 版本查询）。
> **零触碰声明**：本次盘点的所有命令均不读取、不写入、不扫描 `/home/lhdx/r08/exp022`（Batch 1 生产目录）、`runs_batch1/`、`runs_smoke*/`；
> 亦未触碰 `EXP020/021` 的任何文件（仅 `import` 其已安装的 Python 包）。
> **日期**：2026-12-13

---

## 1. 解释器与关键包版本（实测）

| 包 | 版本 | 备注 |
|---|---|---|
| Python | 3.10.22 | conda env `lz_env` |
| torch | **2.5.1+cu121** | 生产已锁定 FP32 |
| torchvision | 0.20.1+cu121 | |
| numpy | 1.26.4 | |
| **timm** | **1.0.11** | 足以覆盖 2A 的 ConvNeXt / Swin |
| **transformers** | **4.50.3** | CLIP SFT 与 VisionEncoder 均可用 |
| peft | 0.15.2 | LoRA |
| safetensors | 0.8.0 | 权重加载 |
| huggingface_hub | 0.26.2 | 离线缓存可直读 |
| scipy | 1.14.1 | 统计工具（可选） |
| `open_clip` | **未安装** | **本轮规划不需要**：CLIP 走 `transformers` 的 `CLIPModel`（EXP022 已在用） |
| `sklearn` | **未安装** | **不需要**：Macro-F1 / 混淆矩阵均为自实现 |

> 结论：2A/2B/2C 的**全部组件均可基于现有包实现，零新增第三方依赖**。

---

## 2. 权重离线可用性（实测 HF hub 缓存，全部为本地直读、可离线）

缓存根：`~/.cache/huggingface/hub/`

| 用途 | 仓库 ID | 缓存目录 | 权重文件 | 大小 | 离线可用 |
|---|---|---|---|---:|---|
| **2A** ConvNeXt-B（ImageNet-22k→1k 微调） | `timm/convnext_base.fb_in22k_ft_in1k` | `models--timm--convnext_base.fb_in22k_ft_in1k` | `model.safetensors` | **339 MB** | ✅ 已就绪 |
| **2A** Swin-B（ImageNet-22k→1k 微调） | `timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k` | `models--timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k` | `model.safetensors` | **337 MB** | ✅ 已就绪 |
| **2A** CLIP ViT-B/16（timm 版，用于特征/线性探针） | `timm/vit_base_patch16_clip_224.openai` | `models--timm--vit_base_patch16_clip_224.openai` | `model.safetensors` | **571 MB** | ✅ 已就绪 |
| **2A** CLIP ViT-B/16（HF 版，用于 CLIP SFT 精简配方） | `openai/clip-vit-base-patch16` | `models--openai--clip-vit-base-patch16` | `pytorch_model.bin` | **1146 MB** | ✅ 已就绪（EXP022 的 CLIP Zero-Shot 即用此 bundle / 11 文件） |
| 现有基线 | `facebookresearch/dinov2`（ViT-B/14，非 registers） | `torch_home/hub/facebookresearch_dinov2_main` + `checkpoints/` | `dinov2_vitb14_pretrain.pth` | — | ✅ 已就绪（Batch 1 在用） |
| 现有基线 | `exp_001c`（自训练 DINOv2-B，epoch=14） | `/home/lhdx/data/LZ/weights/exp_001c…` | `.pth` | — | ✅ 已就绪 |
| 额外可选（未在 2A 计划内） | `google/siglip2-base-patch16-224`、`timm/eva02_base_patch14_448…`、`timm/mambaout_base.in1k`、`timm/resnet50.a1_in1k`、`timm/vit_base_patch14_reg4_dinov2.lvd142m` | 同名 `models--*` 目录 | safetensors | 0.3–1.7 GB | ✅ 已缓存（可作备选对照组） |

### 2.1 若改用「未缓存」的替代 ID（**不推荐**，除非需要严格 1k-only 预训练）
| 仓库 ID | 需下载文件 | 约大小 |
|---|---|---:|
| `timm/convnext_base.fb_in1k` | `model.safetensors` | ≈ 339 MB |
| `timm/swin_base_patch4_window7_224`（ms_in1k） | `model.safetensors` | ≈ 337 MB |

> 磁盘余量：`/home/lhdx` 剩余 **84 GB**（91% 已用）—— 上述任何组合都可容纳，且**当前规划无需下载**。

---

## 3. 2B/2C 算法实现的依赖需求（逐项核对：**全部纯 PyTorch**）

| 方法 | 类别 | 实现要点 | 新增依赖 |
|---|---|---|---|
| **Deep CORAL** | 2B 域对齐 | 源/目标特征协方差 + Frobenius 范数差（`torch.cov`/`einsum` + `torch.linalg.norm`） | ❌ 无 |
| **MixStyle** | 2B 风格混合 | 按 instance 统计量（mean/std）线性混合两域特征，`torch.randperm` 配对 | ❌ 无 |
| **SWAD** | 2B 优化/平均 | 密集采样窗口内权重 EMA/平均 + 平坦度（L2 距离）监控 | ❌ 无 |
| **LDAM-DRW** | 2C 长尾分类 | 类别相关 margin（`logits - m_c`）+ 延后重加权（DRW：后期启用 class-balanced weights） | ❌ 无 |
| **BCL** | 2C 长尾对比 | 类级 memory bank（`torch.zeros(n_cls, d)` 就地更新）+ 类平衡对比损失 | ❌ 无 |
| **LIFT** | 2C Logit 调整 | 用训练集类频率做 `logit + τ·log π_c` 的后处理校准（与 BSM 同族但作用于评估侧） | ❌ 无 |

> 结论：**2B / 2C 六项方法零新增第三方包**；`scipy` 已在环境中但按当前设计也用不到。
> 唯一需要注意的实现约束：`BCL` 的 memory bank 需固定维度并随 `resume_key` 之外的 checkpoint 一起落盘（建议作为 `.pt` 额外张量，**不入 Git**）。

---

## 4. 与 Batch 1 / Option B 的关系（治理状态）

| 单元 | 状态 | 备注 |
|---|---|---|
| Batch 1（554 runs / FP32 / `runs_batch1/`） | **RUNNING**（tmux `exp022_b1`） | 本清单未触碰 |
| Option B `E3-SupCon`（300 runs / `runs_optionb/`） | 代码就绪（本分支）+ 单测 12/12 PASS | 等 Batch 1 收尾后接棒 |
| **Batch 2A/2B/2C** | **FROZEN（未授权）** | 本清单仅做环境盘点，不含任何执行计划或代码实现 |

## 5. 复核命令（可随时只读重放）

```bash
export CUDA_VISIBLE_DEVICES=""
PY=~/miniconda3/envs/lz_env/bin/python
$PY -c "import timm,transformers,torch;print(timm.__version__,transformers.__version__,torch.__version__)"
ls -d ~/.cache/huggingface/hub/models--timm--convnext_base.fb_in22k_ft_in1k \
      ~/.cache/huggingface/hub/models--timm--swin_base_patch4_window7_224.ms_in22k_ft_in1k \
      ~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16
du -sm ~/.cache/huggingface/hub/models--timm--convnext_base.fb_in22k_ft_in1k
```
