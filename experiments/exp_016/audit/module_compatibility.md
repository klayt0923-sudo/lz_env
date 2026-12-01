# exp_016 模块清单（Step 0 代码审计）

| 编号 | 模块 | 原始输入 → 输出 | 参数量（适配后，C=128） | 主要机制 | 外部依赖 | 适配难度 | 本轮状态 |
|---|---|---|---|---|---|---|---|
| 210 | GAM（Geometric Affine Modulation, AAAI 2026） | (target C×H×W, reference C×H×W) → C×H×W | 246,657 | reference 全局池化 → 1×1 预测 (γ, β) → `y = x·(1+γ) + β` | 无 | 低（双输入；需候选条件化） | ✅ Pilot + 全量 |
| 216 | SMMM（Structural-Aware Multi-Scale Masking, AAAI 2026） | (encoder, decoder) → C×H×W | 459,393 | 共享多尺度深度卷积（k3/k5/k7）+ MaskLayer（k1/k3/k5 通道 softmax 掩码）+ 空洞融合 + GN | GroupNorm | 中（双输入） | ✅ Pilot |
| 220 | DIFF（Dynamic Interaction Feed-Forward, AAAI 2026） | C×H×W → C×H×W | 301,698 | PixelShuffle(r=2) + 5×5 DW + 空洞 3×3 DW + `mish(ctx)·local` 门控 + 特征分解 + PixelUnshuffle | Mish | 中（通道算术需重算） | ✅ Pilot |
| 235 | BIM（Brain-Inspired Module, TPAMI 2026） | C×H×W → C×H×W | 340,200 | local 3×3 / context 9×9 双分支 + 通道余弦相似度矩阵 + MLP 通道注意力 + 一/二/三阶乘性交互 | 无（相似度矩阵 256×256/sample，显存可控） | 低 | ✅ Pilot |
| — | **none（参数量匹配对照）** | C×H×W → C×H×W | **197,121** | **无任何机制模块**：只有 768→128→768 的适配 + GN 残差 | 无 | — | ✅ Pilot + 全量（**关键对照**） |
| 207 | PartialAttentionCH（AAAI 2026） | — | — | 部分通道卷积 + 通道统计注意力 | 待查 | — | ⏸ 未启动（第一批已证伪机制增益） |
| 208 | PartialAttentionSA（AAAI 2026） | — | — | 部分通道空间注意力 | 待查 | — | ⏸ 同上 |
| 255 | Salient Feature Calibrator（ICME 2026） | — | — | 双感受野 + 空间/通道注意力 | 待查 | — | ⏸ 同上 |
| 256 | Component-wise Attention（CVPR 2026） | — | — | 7×7 DW + 1×1 映射 + 分量级注意力 | 待查 | — | ⏸ 同上 |
| 239 | Sparse Prompt Module（TPAMI 2026） | — | — | 稀疏专家路由 + 可学习视觉 Prompt | 待查 | — | ⏸ 未启动（按协议，仅在有正信号时） |
| 226 | Cluster-Centric Scanning（CVPR 2026） | — | — | 聚类中心扫描 + 全局空间建模 | **需 mamba_ssm**；仓库内 `selective_scan_fallback` 非真 Mamba | 高 | ⏸ 未启动（**无 mamba_ssm，不得用 fallback 宣称验证**） |

## 适配说明（全部记录）

1. **统一工作空间**：所有模块都在 `B×128×16×16` 上工作；外部包一层 `proj_in(768→128) + GN + GELU` 与 `proj_out(128→768)`，残差为 `patches + α·out`，**α 初始化为 0**（实测 `max|Δ| = 0.0`）。
2. **原代码保留**：原始文件未修改；适配代码独立在 `models/exp016_modules.py`。
3. **BatchNorm → GroupNorm**：原 SMMM 使用 BatchNorm，在 batch=32 且小样本下统计不稳；适配时改为 GroupNorm（已在代码注释标注）。其余模块原代码本就用 GroupNorm/无归一化。
4. **GAM/SMMM 的双输入语义**：本任务里 "reference/decoder" = 该候选类 5 张支持图的 patch 均值（支持原型），"target/encoder" = 查询图的 patch；因此两个模块是**候选条件化**的（同一查询对不同候选得到不同增强特征）。
5. **DIFF 通道算术**：PixelShuffle(2) 后通道从 `c·4` 回到 `c`，两分支各 `c/2`；PixelUnshuffle 后为 `c/2·4 = 2c`，故 `outp` 必须为 `2c → c`（原代码按 `c·4 → c` 会 shape 报错，已修正并记录）。
6. **随机性/梯度**：所有模块无随机 op；smoke 测试输出全部 finite，梯度可回传（α warmup 80 步后解冻）。
