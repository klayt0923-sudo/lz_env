# SPEC: exp_001c_audit_modern_baselines_a080 (P0 Audits, 2024–2025 Frontier Baselines, A0_80_full 3-Seed & HUST-OBC Audit)

## 1. 算力路由与运行控制
- **运行模式**：Step 1 离线/日志 P0 审计（硬止损闸门） → Step 2 4 模型 `SMOKE` + `FULL`（`val_model` 选型闸门） → Step 3 `A0_80_full` 3 种子 `FULL` + 混淆图 + Level 3 审计；独立纯 CPU 后台审计 `HUST-OBC`
- **目标机器**：`ssh lab-3090`（conda 环境 `lz_env`，已锁定 `huggingface_hub==0.26.2`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=1`（单卡 RTX 3090 24 GB，严禁触碰 GPU0；`HUST-OBC` 审计强制 `CUDA_VISIBLE_DEVICES=""`）
- **数据路径**：统一读取 `$DATA_ROOT`（`$DATA_ROOT/Jiandu_Core_254` 与 `$DATA_ROOT/HUST-OBC`）；强制校验 `Jiandu-254 v1.0` 清单权威解压态 SHA256 `0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178`；**`val_agent` 严格封存不可访问**；拉取新预训练权重注入 `HF_ENDPOINT=https://hf-mirror.com`
- **断点续训**：`--resume auto`（强制开启，每 Epoch 保存 `last.pt` 与 `best_val_macro_f1.pt`）
- **自动关机**：`OFF`（`lab-3090` 严禁执行任何 `shutdown` / `reboot` 命令）
- **最长耗时与早停止损红线**：
  - 全流程预计 5.5~6.0 小时，硬上限 7.5 小时；
  - 统一 `epochs = 15, patience = 15`（取消早停），严格按 `val_model` Balanced Macro-F1 选 `best_val_macro_f1.pt`（严禁以 `test_frozen` 调参或选模型）；
  - 异常立即中止：P0-2 发现真实 LR 调度严重损坏、Loss NaN/Inf、峰值显存 >= 22 GB、桶 F1 恒等式误差 >= `1e-10`、或 Epoch 2 `val_model` Top-1 < 5%。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/001b-backbone-benchmark`（commit `a1c9d1c`，当前暂定领先底座 `B_dinov2_full`：`val_model` Macro-F1 `0.7640` / `test_frozen` Top-1 `81.53%` / Macro-F1 `78.08%`）
- **核心目标（闭环 GATE 1 + 扩充 2024–2025 前沿对比阵容）**：
  1. **清除两颗 P0 隐患**：用单元测试与逐档输出彻底闭环 `Balanced/Natural` 双口径与 Post-hoc LA 扫描；用真实步数与 LR 轨迹彻底查清 `91 steps/ep` 疑点；
  2. **扩充 2024–2025 前沿跨范式对比**：补齐 **视觉 Mamba/门控 CNN (`MambaOut-Base`, CVPR 2025)**、**新一代多模态 (`SigLIP2-B/16`, 2025)**、**强 MIM+CLIP ViT (`EVA-02-Base`)** 与 **带寄存器自监督 ViT (`DINOv2-Reg4-B/14`, ICLR 2024)**，将骨干对比库扩充至 9 个（覆盖 2015–2025 全代际架构），严格按 `val_model` Macro-F1 验证最终主力底座；
  3. **产出 Phase 2 纯净入口**：在锁定的主力底座上完成 `80% train_backbone` 3 种子训练（`A0_80_full`），产出跨种子一致（$\ge 2/3$）的 `train_policy` Group-held-out 混淆图与 100 组 GATE 3 MLLM 抽检字对；
  4. **开启双核心跨载体底座审计**：零 GPU 占用完成已落盘 `HUST-OBC` 的独立完整性、来源前缀（排查 Group Split 可行性及排除 `GuoXueDaShi_1390`）、长尾统计与初步跨库映射摸底。

## 3. 核心架构、审计规范与代码接口

### 3.1 P0 审计硬规格（`scripts/audit_exp001b_p0.py`）
1. **双口径与 Post-hoc 审计**：
   - 严格按模型自身实际训练子集频率 $\pi_c = N_c^{\text{active\_train}} / N_{\text{active\_train}}$：
     - $\gamma=0$ (CE)：$\text{Natural} = \arg\max_c z_c$，$\text{Balanced} = \arg\max_c (z_c - \log \pi_c)$；
     - $\gamma=1$ (LA)：$\text{Balanced} = \arg\max_c z_c$，$\text{Natural} = \arg\max_c (z_c + \log \pi_c)$；
   - 必须打印：`log_prior` 的 min/max/std、前 5 样本 Balanced vs Natural logits、Top-1 翻转总数与比例、以及 Head/Medium/Tail 翻转分布；并执行两项合成单元测试（Test A 构造显著先验差异必须发生翻转；Test B 构造超大 logit 间隔必须零翻转）。
   - Post-hoc LA 统一按 $P(c\vert{}x) = \operatorname{softmax}((z_c - \tau \log \pi_c)/T_\tau)$ 扫描 $\tau \in \{0.0, 0.2, 0.5, 1.0\}$（每个 $\tau$ 单独在 `val_model` 拟合 $T_\tau$），打印完整 `val_model` 与 `test_frozen` 逐 $\tau$ 指标表（Top-1 / Macro-F1 / Head / Med / Tail / NLL / ECE）。
2. **`91 steps/epoch` 与 LR 调度审计**：
   - 核查 `train_baseline.py` 与 `exp_001b` 日志，分别输出：`len(train_loader)`、`micro_batch_size`、`gradient_accumulation_steps`、`effective_batch_size`、每 Epoch 实际 `optimizer.step()` 次数、实际 `scheduler.step()` 次数，以及 Epoch `1 / 5 / 10 / 15` 的 `lr_first / lr_mid / lr_last` 真实轨迹。
3. **配对显著性与标准化效率口径**：
   - 补算 `B_dinov2_full vs B_convnext_b` 与 `B_dinov2_full vs B_swin_b` 的 Source-level Paired Cluster Bootstrap（720 簇 × 2,000 次，报 $\Delta$Top-1 / $\Delta$Macro-F1 / $\Delta$Head / $\Delta$Med / $\Delta$Tail + 95% CI + 双侧 p）。
   - 全部对比模型统一按固定协议分列报告：**Total Params (M)**、**Trainable Params (M)**、**GFLOPs (224×224)**、**Peak GPU Memory (GB)**、**Single-Image Latency (ms)**（统一标注：`RTX 3090, bf16, batch_size=1, 50 warmup + 300 timed runs, CUDA sync, excluding preprocessing, including cosine head`）。

### 3.2 新增 4 个 2024–2025 前沿对比骨干配置（`models/backbone_factory.py`）
统一协议：`train_full` (46,478) / Standard CE ($\gamma=0$) / 有效 Batch=128 / 224×224 Bicubic + `±5°` 旋转 / `bf16` / `AdamW (wd=0.05)` / Cosine + 5% Warmup / `epochs=15` / `seed=42`，统一接相同 `Proj(D->512) + Cosine Scale Classifier (s ∈ [10, 30], init=16)`：
1. **`mambaout_base`**（**CVPR 2025**, `timm`: `mambaout_base.in1k`）：全量微调 + `drop_path_rate=0.2`，4 stages LLRD=0.8，`top_lr=1e-4`，`head_lr=5e-4`，ImageNet norm。
2. **`siglip2_vitb16`**（**2025**, 优先 `transformers` `AutoModel.from_pretrained("google/siglip2-base-patch16-224").vision_model` 走 `hf-mirror.com`；若库版本不支持则自动回退 `timm` `vit_base_patch16_siglip_224` 并在回执显式注明版本）：全量 12 blocks LLRD=0.75，`top_lr=5e-5`，`head_lr=5e-4`，**必须使用 SigLIP 官方均值/方差 `(0.5, 0.5, 0.5) / (0.5, 0.5, 0.5)`**。
3. **`eva02_base`**（**2024 MIM+CLIP ViT**, `timm`: `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` 配 `img_size=224` 动态位置编码插值，或 `eva02_base_patch14_224` 若存在）：全量 12 blocks LLRD=0.75，`top_lr=5e-5`，`head_lr=5e-4`，**使用 EVA-02/CLIP 专属均值方差 `(0.48145466, 0.4578275, 0.40821073) / (0.26862954, 0.26130258, 0.27577711)`**。
4. **`dinov2_reg4_full`**（**ICLR 2024**, `timm`: `vit_base_patch14_reg4_dinov2.lvd142m` 或本地 `dinov2_vitb14_reg4`）：全量 12 blocks LLRD=0.75，`top_lr=5e-5`，`head_lr=5e-4`，ImageNet norm（注意显式验证全局池化 / `[CLS]` 提取不受 4 个 register tokens 干扰）。

### 3.3 核心参考原型代码（双口径单元测试 + 新一代多骨干接入）
```python
import numpy as np
import timm
import torch
import torch.nn as nn

def run_dual_regime_unit_tests():
    # Test A: 极端先验差异必须引发 Top-1 翻转
    logits_a = np.array([[5.0, 4.5, 0.0], [4.2, 4.0, 0.0]], dtype=np.float64)
    counts_a = np.array([2000.0, 20.0, 100.0], dtype=np.float64)
    log_pi = np.log(counts_a / counts_a.sum())
    pred_nat = logits_a.argmax(axis=1)               # [0, 0]
    pred_bal = (logits_a - log_pi[None, :]).argmax(axis=1)  # [1, 1]
    assert not np.array_equal(pred_nat, pred_bal), "Test A failed: prior shift produced zero flips!"
    # Test B: 超大间隔下保持一致
    logits_b = np.array([[20.0, 1.0, 0.0], [1.0, 20.0, 0.0]], dtype=np.float64)
    assert np.array_equal(logits_b.argmax(axis=1), (logits_b - log_pi[None, :]).argmax(axis=1)), "Test B failed!"

def load_modern_backbone(arch: str):
    if arch == "mambaout_base":
        m = timm.create_model("mambaout_base.in1k", pretrained=True, num_classes=0, drop_path_rate=0.2)
        return m, m.num_features, "imagenet"
    if arch == "eva02_base":
        m = timm.create_model("eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", pretrained=True, num_classes=0, img_size=224)
        return m, m.num_features, "clip"
    if arch == "dinov2_reg4_full":
        m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
        return m, m.num_features, "imagenet"
    if arch == "siglip2_vitb16":
        try:
            from transformers import AutoModel
            vm = AutoModel.from_pretrained("google/siglip2-base-patch16-224").vision_model
            class _SigLIP2Wrap(nn.Module):
                def __init__(self, v): super().__init__(); self.v = v; self.blocks = v.encoder.layers
                def forward(self, x): return self.v(pixel_values=x).pooler_output
            return _SigLIP2Wrap(vm), vm.config.hidden_size, "siglip"
        except Exception:
            m = timm.create_model("vit_base_patch16_siglip_224", pretrained=True, num_classes=0)
            return m, m.num_features, "siglip"
    raise ValueError(f"Unknown arch: {arch}")
```

## 4. 实验矩阵与验收标准

### 4.1 `exp_001c` 执行矩阵（按顺序带闸门推进）
| 步骤 | 任务编号 | 内容 | 硬件 | 预计耗时 | 关键闸门 / 产出 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1** | `P0_audit` | 双口径单元/实测审计 + Post-hoc 逐 $\tau$ 表 + `91 steps` 与 LR 轨迹审计 + `dinov2 vs convnext/swin` Bootstrap + 统一 Params/GFLOPs/Latency | GPU1 (测速) / CPU | ~10 min | **闸门 1**：若真实 LR/batch 调度损坏则**立刻中止并上报** |
| **Step 2** | `M_smoke` | 4 个 2024–2025 新模型各 20-step `SMOKE` + 续训检查 | GPU1 | ~8 min | 无 NaN、显存 < 22 GB、归一化与维度全过 |
| **Step 2** | `B_mambaout_b` | MambaOut-Base (CVPR 2025, `train_full`, CE, s42, 15ep) | GPU1 | ~45 min | 视觉 Mamba / 门控 CNN 前沿基线 |
| **Step 2** | `B_siglip2_b16` | SigLIP2-B/16 (2025, 备选 SigLIP-B/16, `train_full`, CE, s42, 15ep) | GPU1 | ~45 min | 2025 新一代多模态视觉编码器基线 |
| **Step 2** | `B_eva02_b` | EVA-02-Base (2024 MIM+CLIP ViT, `train_full`, CE, s42, 15ep) | GPU1 | ~50 min | 强自监督+多模态 ViT 基线 |
| **Step 2** | `B_dinov2_reg4` | DINOv2-Reg4-B/14 Full (ICLR 2024, `train_full`, CE, s42, 15ep) | GPU1 | ~55 min | **闸门 2**：若任一新模型 `val_model` Macro-F1 > `0.7690`（领先 `B_dinov2_full` >0.5pp），**暂停 Step 3 立即上报** |
| **Step 3** | `A0_80_full` | `DINOv2-B/14 Full` (`train_backbone` 37,182, CE, LLRD 0.75, 15ep, seeds `42, 3407, 2026`) | GPU1 | ~2.3 h | 3 种子 Mean±Std + `train_policy` 跨种子一致混淆图（≥2/3）+ 100 组 GATE 3 字对 |
| **Step 3** | `L3_neardup` | `data/audit_dinov2_neardup.py`（全量 `Jiandu-254` Level 3 近重复审计） | GPU1（训完后） | ~8 min | 跨 split Top-1000 近邻 + SSIM 候选表（绝不删图） |
| **Step 4** | `HUST_audit` | `data/audit_hust_obc.py`（`$DATA_ROOT/HUST-OBC` 独立数据审计） | 纯 CPU 独立 tmux | 后台并行 | 完整性、来源前缀/Group Split 可行性、长尾分布、`GuoXueDaShi_1390` 隔离、Unicode 粗交集 |

### 4.2 验收标准（必须全部写入 `RECEIPT.md`）
1. **P0 审计闭环**：完整给出 `Balanced/Natural` 双单元测试结果、真实翻转样本数与分类表、Post-hoc $\tau \in \{0.0, 0.2, 0.5, 1.0\}$ 逐档表、`91 steps` 根因定性与 Epoch 1/5/10/15 LR 轨迹、以及 `DINOv2-Full vs ConvNeXt-B / Swin-B` Cluster Bootstrap 95% CI 与 p 值；
2. **9 大骨干全景对比表**：并列呈现此前 5 组 + 新增 4 组（明确标注 `SigLIP2` 或回退 `SigLIP`），同时汇报 `val_model` 与 `test_frozen` 指标（Top-1、Macro-F1、Head/Med/Tail 恒等式误差 `<1e-10`、5 档分辨率、R@5/R@10、ECE@T*、Total/Trainable Params、GFLOPs、标准化 Latency、峰值显存、耗时）；
3. **底座与混淆图闭环（若通过闸门 2）**：汇报 `A0_80_full` 3 种子 Mean±Std、`train_policy` 跨种子一致混淆边总数与 Top-15 折外易混字对、100 组 GATE 3 抽检清单覆盖度、以及 Level 3 近重复候选规模；
4. **`HUST-OBC` 审计摘要**：汇报已释读/未释读真实样本数与类数、来源前缀分布（能否按来源做 Group Split）、`<10` 样本类占比、以及与 `Jiandu-254` 的原始 Unicode 交集数量；
5. **暂不合并 `main`**，静待主控与 GPT 审阅 `exp_001c` 回执后统一下达合并与下一阶段指令。

## 5. 回传格式要求（严禁省略关键审计表与闸门状态，必须单代码块包裹，第一行严格使用以下路由头）

[FROM: DSH -> TO: Gemini | 阶段: 阶段3-审计与新基线及底座回执 | 实验: exp_001c]
