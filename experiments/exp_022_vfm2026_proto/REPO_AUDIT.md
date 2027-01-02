# REPO_AUDIT · 2025–2026 官方参考仓库拆解（只读参考区）

> 目录：`/home/lhdx/r08/ref_repos_2025_2026/`；`--depth 1` 浅克隆（GitHub 直连在服务器端 git 协议超时，改用本机代理克隆后打包上传，commit SHA 为浅克隆 HEAD）。
> 环境：`lz_env`（Python 3.10.22 / torch 2.5.1+cu121 / torchvision 0.20.1 / timm 1.0.11 / transformers 4.50.3 / peft 0.15.2 / scipy 1.14.1 / accelerate ✓）。
> **未安装**：`einops`、`mmcv`、`mmdet`、`mmseg`、`hydra-core`、`omegaconf`、`fvcore`、`iopath`、`open_clip`、`scikit-learn`。
> 克隆结果：**7/8 成功**；`CAR`（CVPR 2026）GitHub 404（repository not found），无代码可拆解。

| # | 仓库 | Commit SHA | 体积 | 核心模块路径 | 关键类 / 函数 | 依赖可用性（lz_env） | 接入 DINOv2-B/14 (exp_001c) 难度 |
|---|---|---|---|---|---|---|---|
| 1 | SoMA (CVPR 2025 Highlight) | `7ea8c0e7c2ac64afe84a7db52d41e69bed5d5764` | 19M | `rein/peft/sora.py`、`DGOD/rein/peft/sora.py`、`configs/sora/dinov2-L_mask2former*.py`、`tools/convert_models/convert_dinov2_sora.py` | `SoraConfig`、`SoraModel(nn.Module)`、`LoraLayer`、`Linear(nn.Linear, LoraLayer)`；`load_weight`、`split_qkv_weights`、`interpolate_patch_embed_` | torch/timm/scipy ✓；mmcv/mmseg/mmdet（MMSeg 训练框架）✗、einops ✗ | **中**：SVD 次奇异子空间适配数学可直接抽出（已复刻为 `OrthogonalSubspaceAdapter`），但仓库本体是 MMSeg/Mask2Former 训练工程，需剥离 |
| 2 | LAST-ViT (CVPR 2026) | `cdeb884af65e7774f2da80f666d95cf09a76b717` | 3.7M | `cls_pretrain/conf.py`、`cls_pretrain/lazy_train.py`、`visualization/patch_score.py`、`visualization/visualize_token_selection.py` | `dense_vit`、`ClassificationNet`、`build_data_loader`、`do_train`；`DenseViT(VisionTransformer)`、`get_patch_scores`、`LASTAggregator(nn.Module)` | torch 要求 2.10/transformers 4.56/timm 1.0.25（本机 2.5.1/4.50.3/1.0.11 版本偏低，但核心频域选择逻辑不依赖新 API）；fvcore/iopath/hydra/omegaconf ✗ | **中**：频率感知前景选择性聚合思路可直接移植进 token 汇聚（已在 `FreqArtifactTokenPurifier` 用 2D FFT 低/高通能量比实现，且不依赖像素 Sobel） |
| 3 | test-time-registers (NeurIPS 2025 Spotlight) | `860df43515c8d8e9e90952af25a46c26e4469570` | 12M | `dinov2/dinov2_hook_manager.py`、`dynamic/hub/hook_fn.py`（`dinov2/dinov2/hub/hook_fn.py`）、`shared/hook_manager.py`、`shared/hook_fn.py`、`clip/clip_hook_manager.py`、`custom_model/custom_hook_manager.py` | `Dinov2HookManager(HookManager)`、`ClipHookManager`、`CustomHookManager`；`sign_max`、`activate_on_registers(module, input, output, model, neuron_indices, scale, normal_values)`、`run_model(model, image, num_registers=None)` | torch 2.5.1 ✓（environment.yml 为 python 3.10.17 + pytorch 2.5.1 + cu124，与本机同代）；其余为仓库自带 CLIP/DINOv2 副本 | **低**：hook 级干预（高范数/register 伪影 token 抑制）可直接挂到 exp_001c 的 blocks（`dinov2_hook_manager` 适配层薄）；已作为 `FreqArtifactTokenPurifier` 的范数离群软抑制参考 |
| 4 | CAR (CVPR 2026) | —（无法克隆） | — | — | — | — | **N/A**：`https://github.com/misswayguy/CAR` 返回 `fatal: repository not found`（404）；需作者/替代链接确认后补拉 |
| 5 | LIFT-plus (IEEE TPAMI 2026) | `ea555ea65d890ace16a6295e5696a7b3ff2146fd` | 58M | `models/models.py`、`models/classifiers.py`、`models/modules.py`、`utils/losses.py`、`trainer.py`、`main.py`、`configs/`、`scripts/` | `CosineClassifier`、`L2NormClassifier`、`LayerNormClassifier`、`LinearClassifier`、`LoRA(nn.Module)`；`BalancedSoftmaxLoss`、`LogitAdjustedLoss`、`LDAMLoss`、`ClassBalancedLoss`、`FocalLoss` | torch/timm/transformers ✓（仓库基于 timm VFM + LoRA）；数据/训练脚本面向 ImageNet-LT/iNat/Places；einops 未装（若用到需补） | **中**：VFM PEFT（LoRA + cosine classifier + 长尾损失）实现清晰可复用；需把数据集/两阶段训练换成我们的 4 折 Inner/Outer 协议 |
| 6 | H2T (IEEE TPAMI 2026) | `e0c849235d9655fca31cd9fa8a5f38f92a77c7e8` | 35M | `methods.py`、`loss.py`、`train_stage1.py`、`train_stage2.py`、`models/`（resnet/ride_model）、`datasets/`、`eval-modifed.py` | `H2T(x1, x2, rho=0.3)`、`H2Tv2(nn.Module)`、`LearnableWeightScaling`；`LDAMLoss`、`RIDELoss`、`ResLoss`、`LabelAwareSmoothing`；`mixup_data` | torch/numpy ✓；其余为 ResNet/RE-SAM 训练栈，无 mmcv 依赖 | **高**：ResNet 两阶段特征融合（stage1/stage2）与训练脚本耦合深，迁移到 DINOv2/我们的 LoRA+Inner/Outer 需要重写数据与训练循环；方法思想（特征融合）可参考 |
| 7 | GeCo (CVPR 2026) | `5c5f12acff55f0fc8a63a972bc459c13099503ba` | 1.8M | `rein/peft/geco_adapter.py`、`rein/models/utils/geco_regularizer.py`、`rein/models/segmentors/geco_encoder_decoder.py`、`rein/models/backbones/dino_v2.py`、`configs/geco/*.py` | `GeCoAdapterConfig`、`GeCoAdapterModel(nn.Module)`、`LoraLayer`；`GeCoRegularizer(nn.Module)`；`GeCoPEFTBackboneEncoderDecoder` | torch/timm/scipy ✓；mmcv/mmseg/mmdet ✗（`rein` 框架 + DINOv2-L Mask2Former 语义分割）；einops ✗ | **高**：依赖其 rein/mmseg 分割训练栈；可提取 `GeCoRegularizer` 的"流形曲率"正则思路，但直接接入我们的图像分类折协议成本高 |
| 8 | Geometric-Prototype-Alignment (ICCV 2025) | `bf726d0a1de89bfc5929f95863331d0368ad5a87` | 188K | **仅 `README.md`**（仓库无源代码/无 requirements） | 无（论文链接） | 无代码可检查 | **N/A（无代码）**：超球面几何原型对齐思想已参考进 `ConfusionSpectralProtoLoss` 的原型对齐项（`L_align`/`L_sphere`）；如作者后续补代码再拉取 |

## 克隆命令记录（复现）
```bash
# 服务器端直连 GitHub git 协议超时（curl 200 但 git clone 443 timeout）；改用本机代理浅克隆后打包上传：
git -c http.proxy=http://127.0.0.1:7890 -c https.proxy=http://127.0.0.1:7890 clone --depth 1 <url> <name>
# 已上传目录 /home/lhdx/r08/ref_repos_2025_2026/（含 .git，浅克隆）；
# 失败：CAR -> fatal: repository 'https://github.com/misswayguy/CAR/' not found
```

## 二次核验（2027-01-02 17:38 CST，本次任务复跑）
- 参考区 7 个仓库仍在 `/home/lhdx/r08/ref_repos_2025_2026/`，`git rev-parse HEAD` 与上表完全一致（GeCo `5c5f12ac…`、GPA `bf726d0a…`、H2T `e0c84923…`、LAST-ViT `cdeb884a…`、LIFT-plus `ea555ea6…`、SoMA `7ea8c0e7…`、test-time-registers `860df435…`）。
- `CAR` 再次核验：经本地代理 `git ls-remote https://github.com/misswayguy/CAR` → `remote: Repository not found.` / `fatal: repository ... not found`（**仍为 404，无代码可拉取**）。
- `Geometric-Prototype-Alignment` 仍仅 `README.md`（188K，无 `.py`）。
- 结论与适配难度与原表一致：SoMA 中 / LAST-ViT 中 / test-time-registers 低 / CAR N/A / LIFT-plus 中 / H2T 高 / GeCo 高 / GPA N/A（无代码）。
