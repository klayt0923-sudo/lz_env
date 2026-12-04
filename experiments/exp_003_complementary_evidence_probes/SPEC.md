# SPEC: exp_003_complementary_evidence_probes (Option 2: Complementary CV Evidence Probes + MLLM Micro-Probe + HUST Deep Audit)

## 1. 算力路由与运行控制
- **运行模式**：先 `SMOKE`（336px 100-iter 吞吐/显存实测 + `S2` 20-step + `--resume auto` 校验），通过后执行 `PROXY_PROBES`（Stage 0–4 串行于 GPU1；Stage 5 并行于纯 CPU）
- **目标机器**：`ssh lab-3090`（conda 环境 `lz_env`，预约截止 `11/28 09:47`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=1`（单卡 RTX 3090 24 GB，严禁触碰 GPU0；`HUST-OBC` 深度审计强制 `CUDA_VISIBLE_DEVICES=""`）
- **数据路径**：统一读取 `$DATA_ROOT/Jiandu_Core_254` 与 `$DATA_ROOT/HUST-OBC`；强制校验 `Jiandu-254 v1.0` 清单权威解压态 SHA256 `0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178`；复用 `exp_002` 已验证零交叠的 `splits/` 与 `A0_80_full (seed=42)` 冻结权重及特征缓存
- **绝对封存与开发集声明（P0 防泄漏规则）**：
  - `agent_train` (2,621)、`val_agent` (3,056)、`test_frozen` (5,919) **全程物理封存，严禁任何代码读取**；
  - `val_rank_eval` (1,581) 明确标注为 **Development Evaluation Set**（用于本轮多路径机制筛选与工具互补性测算，不再宣称为未观测确认集）。
- **断点续训**：`--resume auto`（Stage 2 & Stage 3 所有 5-epoch 微调强制保存 `last.pt` 与 `best_val_rank_tune.pt`）
- **自动关机**：`OFF`（`lab-3090` 严禁执行任何 `shutdown` / `reboot` 命令）
- **最长耗时与早停止损红线**：
  - 预计总耗时 7.5~8.5 小时，硬上限 **12 小时**；
  - 单卡显存硬红线 `< 22 GB`（若 `336px` `batch=32` 显存超 18 GB，自动切换 `micro_batch=16, grad_accum=8` 保持 `eff_batch=128` 不变，且 `HR2-Control-224` 同步保持完全相同的 `eff_batch=128` 与优化步数）；
  - 异常立即中止：Loss NaN/Inf、峰值显存 >= 22 GB、桶 F1 恒等式误差 >= `1e-10`、或任何代码尝试读取封存分区。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/002-comparator-and-gate3`（冻结基准 `B0 = A0_80_full (seed=42)` 在 `val_rank_eval` 上：`Top-1 = 80.83%`, `Macro-F1 = 72.45%`, `Top-5 Coverage = 91.40%`，含约 167 张可恢复错例）
- **核心科学假设（验证 4 条互补证据路径，遵循"先证互补、有效才留"）**：
  1. **旧架构归因（Stage 0）**：通过 `Global-only / Local-only / Patch Shuffle / Patch Mask` 因果证实 `exp_002` 失败是否源于全局 `z` 短路，并建立 `PairOracleAcc / RecoverablePairAcc / DeployableRescueRate` 统一诊断基准；
  2. **GATE A（Stage 1：A1 无训练真范例局部差异匹配）**：在冻结 `224×224` Patch Tokens 中，不引入任何全局 `z`、仅凭真实 Medoid 范例的**位置约束双向软匹配 + 候选间局部差异竞争**，能够产生 `RecoverablePairAcc > 0.50`、优于全局原型对照、且对 Patch Shuffle 敏感的真实局部证据与正向净纠错；
  3. **GATE B（Stage 2：A2 336px 高密 Patch 表征）**：在相同 5-epoch 微调步数对照下，`336×336`（`24×24 = 576` Patch，每 Patch 覆盖更少原图像素、缓解空间混叠）相比 `224×224` 对照能提升 `Macro-F1 >= +0.5 pp` 或在可恢复错例上提供显著互补纠错；
  4. **GATE C（Stage 3：残差 1×1 Structure View）**：零初始化的残差结构适配器 `repeat(gray,3) + α_a·Conv1×1([gray, sauvola, dist])` 相比 RGB 与纯灰度对照，能纠正 RGB 模型特定类型的局部笔画/褪色错例，在保守融合下实现 `Wrong->Correct > Correct->Wrong`；
  5. **选项 2 专属微探针（Stage 4：GATE F 摸底）**：检测现有 `Qwen2.5-VL-3B` 去掉 2×2 网格后是否仍坍缩，并实测**单次前向读取 `A/B/C/D/E` 单 Token Logit**（无自回归长文本生成）的真实毫秒延迟、零样本五选一准确率与 200 步 LoRA 单卡 3090 显存可行性。

## 3. 核心架构、数学公式与代码接口

### 3.1 Stage 0：旧比较器短路归因（`scripts/diag_exp002_shortcut.py`，~30 min）
在 `exp_002` 的 `pair_fit / pair_dev / val_rank_eval` 特征缓存上快速重跑 4 个轻量对照（固定 $\alpha = 0.5$ 或 5-fold CV 1-SE）：
- `D1` **Global-only**：仅输入 `[z; p_u - p_v]`（删掉 `f_uv`）；
- `D2` **Local-only**：仅输入 `[f_uv; p_u - p_v]`（彻底删掉全局 `z`）；
- `D3` **Patch Shuffle**：加载已训好 `B1`，推理时随机打乱查询图 256 个 Patch 空间顺序；
- `D4` **Patch Mask**：加载 `B1`，分别遮蔽 `A_uv` Top-20% 高注意 Patch vs 随机 20% Patch 对比掉点。
并统一拆分汇报：`PairOracleAcc`（理想二选一 `y_true` vs `pred_top1`）、`RecoverablePairAcc`（仅限 `y_true ∈ C(x)` 的 `B0` 错例）、`DeployableRescueRate`（完整部署重排序下 `W→C / N_wrong`）。

### 3.2 Stage 1：A1 无训练真实范例局部匹配（`models/exemplar_local_matcher.py`，~1.5h）
1. **真实 Medoid 范例库（严格仅用 `train_backbone`）**：
   - 对每个类别 $c \in \{0,\dots,253\}$，在其 `train_backbone` 全局特征 $z_i$ 上做 K-means（$M=3$ 簇），每簇选距离簇中心最近的**真实训练图像（Medoid）**，保存其原始冻结 Patch Tokens $F_c^{(m)} \in \mathbb{R}^{256 \times 768}$（约 300 MB fp16）及由输入图直接计算的前景掩码权重 $w_c^{(m)} \in \Delta^{255}$（基于灰度反转 Otsu/Sobel 能量池化至 `16×16` 并加底噪平滑 `0.1`，抑制纯背景 Patch 主导匹配）。
2. **位置约束双向软匹配**：
   对查询图 $Q = \operatorname{Norm}(F_q) \in \mathbb{R}^{256 \times 768}$ 与候选范例 $K = \operatorname{Norm}(F_c^{(m)}) \in \mathbb{R}^{256 \times 768}$（归一化 2D 网格坐标 $r_i \in [0,1]^2$）：
   $$S_{ij} = q_i^\top k_j - \lambda_{\text{pos}} \|r_i - r_j\|_2^2, \quad A_{q\to c}(i, j) = \operatorname{softmax}_j(S_{ij} / T_m)$$
   $$e_{q\to c}^{(m)}(i) = \sum_j A_{q\to c}(i, j)(1 - q_i^\top k_j), \quad e_{c\to q}^{(m)}(j) = \sum_i A_{c\to q}(j, i)(1 - q_i^\top k_j)$$
   取每类 $M=3$ 个范例中匹配残差最小（或 softmin 加权）聚合得查询局部残差 $e_c(i)$ 与反向总残差 $E^{\text{rev}}_c = \sum_j w_c(j) e_{c\to q}(j)$。
3. **候选间差异区域竞争（Candidate-Contrastive Local Evidence）**：
   对于候选集 $C(x) = \text{Top-5}(p^0) \cup \text{Top2StableNeighbors}(c_1)$ 中任意一对 $(u, v)$：
   $$d_{uv}(i) = e_v(i) - e_u(i), \quad R_{uv}(i) = w_q(i) \cdot \operatorname{Agreement}_{u,v}(i)$$
   $$a_{uv}(i) = \operatorname{Normalize}\!\left(R_{uv}(i) \cdot (\vert{}d_{uv}(i)\vert{} + \varepsilon)\right) \quad (a_{uv} \equiv a_{vu})$$
   $$\delta_{uv}(x) = \sum_{i=1}^{256} a_{uv}(i)\, d_{uv}(i) + \lambda_{\text{rev}}\!\left(E^{\text{rev}}_v - E^{\text{rev}}_u\right) \quad (\text{严格满足 } \delta_{uv} \equiv -\delta_{vu})$$
4. **四个无训练对照 + 5 折 Group CV 1-SE 融合**：
   - `A1-P0`：仅用 `M=3` Medoid 全局特征做 Cosine Prototype 重排序；
   - `A1-P1`：严格同坐标对应 Patch Cosine（$\lambda_{\text{pos}} \to \infty$）；
   - `A1-P2`：局部 $3\times 3$ 邻域硬双向 Chamfer Matching；
   - `A1-P3`：位置约束双向软匹配 + 候选间局部差异竞争（初设 $\lambda_{\text{pos}} = 0.5,\; T_m = 0.1,\; \lambda_{\text{rev}} = 0.5$，另附 `A1-P3-Shuffle` 打乱查询 Patch 顺序对照）。
   - **选参防过拟合（1-SE 规则）**：采用既有零和残差融合 $s_u = z_u/T^* + \alpha (Dq)_u$（$D_{uv} = \tanh(\delta_{uv}/\tau_d)$），在 `pair_fit` 上做 **5 折 `source_id` Group CV** 扫描小网格 $\alpha \in \{0.0, 0.125, 0.25, 0.5, 0.75, 1.0\}$，取距最优平均 Macro-F1 一个标准误（1-SE）内的**最小 $\alpha$**，锁定后在 `val_rank_eval` 评估（同时报告校准概率乘积融合 `log(q_c) + α log(r_c)` 对照）。

### 3.3 Stage 2：A2 336px 高密 Patch 探针（`scripts/run_probe_a2_and_struct.py`，~2.5h）
- 确认 `dinov2_vitb14` 动态位置编码插值在 `336×336` 输出严格 `[B, 576, 768]`（`24×24` 空间 Patch），并先跑 100-iter 实测吞吐与显存；
- 4 组严格对照（均仅用 `train_backbone` 37,182 张，微调全部从 `A0_80_full (seed=42)` `best_val_macro_f1.pt` 初始化，`AdamW, wd=0.05, top_lr=2e-5, LLRD=0.75, head_lr=1e-4, Cosine + 10% Warmup, eff_batch=128, epochs=5, bf16, --resume auto`）：
  - `HR0`：`A0_80_full @ 224` 原始基线；
  - `HR1`：不训练，直接用 `A0_80_full` 权重在 `336×336` 推理；
  - `HR2-Control-224`：`224×224` 继续微调 5 Epoch（剥离"多训 5 轮"的混淆变量，同时兼任 Stage 3 的 `S0` 对照）；
  - `HR2-336`：`336×336` 继续微调 5 Epoch。
- 必须报告：`val_rank_eval` 全局 Top-1 / Macro-F1 / Head-Med-Tail（恒等式 `<1e-10`）、5 档原始分辨率分桶 Top-1、对 `HR0` 的 `W→C` / `C→W` / 净纠错、以及统一口径的 `GFLOPs`、`Peak VRAM`、`Single-Image Latency (ms)`（从而精算真实预算倍率 $C_H$）。

### 3.4 Stage 3：Structure View 残差 1×1 适配器探针（同脚本，~2.5h）
- 结构视图构造 $x_{\text{struct}} = [\text{gray\_norm},\; \text{sauvola\_binary},\; \text{dist\_transform}] \in \mathbb{R}^{3\times 224\times 224}$（全部归一化至 `[0, 1]`）；
- **零初始化残差 1×1 适配器**（保护 DINOv2 预训练 RGB Patch Embedding 分布不骤变）：
  $$x'_{\text{struct}} = \operatorname{repeat}(\text{gray\_norm}, 3) + \alpha_a \cdot \operatorname{Conv}_{1\times 1}(x_{\text{struct}}), \quad \alpha_a\big|_{t=0} = 0$$
  再送入标准 ImageNet 归一化与共享 `dinov2_vitb14`。
- 4 组严格对照（均从 `A0_80_full (seed=42)` 初始化，同 5-epoch 微调协议于 `train_backbone`）：
  - `S0`：复用 `HR2-Control-224`（RGB 5-ep 对照）；
  - `S1`：纯灰度三通道复制 `repeat(gray, 3)`（检验收益是否仅来自去色）；
  - `S2`：纯 Structure View + 残差 1×1 Adapter（专职结构专家）；
  - `S3`：RGB + 稀疏双视图 Structure View（$p_{\text{struct}}=0.15$，损失 $L = L_{\text{RGB}} + 0.2 L_{\text{struct}} + 0.1 L_{\text{sym\_KL}}$）。
- 重点评测：不仅看 `S1/S2/S3` 独立精度，更要测其与 `HR0` 的**错例互补率**以及在 `val_rank_tune` 选出保守概率混合权重 $g \in [0, 0.5]$ 后在 `val_rank_eval` 的 `W→C / C→W / 净纠错`。
- **汇总 Tool Oracle 互补矩阵**：对 `{B0, A1-best, HR2-336, S2, S3}` 缓存 `val_rank_eval` 预测，输出两两错误恢复交集/并集、以及各工具组合的事后 Oracle 准确率上界（为后续是否启用 Phase 3 Agent 提供硬决策依据）。

### 3.5 Stage 4：选项 2 专属 `Qwen2.5-VL-3B` 微探针（`scripts/run_probe_m2_vlm_micro.py`，~30–45 min）
**严禁新下载 7B 权重**，仅使用服务器已有 `Qwen2.5-VL-3B-Instruct` 缓存完成三项轻量诊断：
1. **无网格 20 组对照（`V2 / V3`）**：去掉 2×2 网格线，用原生高分辨 1v1 对比 + 可弃答开放差异，验证此前 93% 常量 `stroke_count_diff` 是网格协议锅还是 3B 能力上限；
2. **单 Token 候选判别测速与零样本摸底（关键！）**：在 `val_rank_eval` 抽 100 条 `B0` 可恢复难例（真实类在 Top-5 内），输入 `[Query 图 + Top-3 候选真实 Medoid 范例图]`（**严禁出现任何汉字/Unicode**），核查 Tokenizer 中 `A / B / C` 单 Token ID，**只做 1 次 Forward 读取对应 Token 的 Logits（严禁自回归生成文本）**，实测：单图真实推理延迟（ms）、零样本三选一准确率、以及排列一致性（打乱 A/B/C 顺序后的翻转率）；
3. **200-step LoRA 工程可行性探针**：检查 `peft` 与梯度检查点兼容性，冻结视觉塔仅对语言塔加 LoRA（`r=8, alpha=16, bf16`）在 `pair_fit` 难例上跑 200 steps，汇报峰值显存（< 22 GB）、每 step 耗时与训练 Loss 是否稳定下降（**仅探工程可行性，不跑全量微调**）。

### 3.6 核心模块参考原型代码（PyTorch）
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualStructureAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.alpha = nn.Parameter(torch.zeros(1))  # 零初始化，初始等价于 repeat(gray, 3)

    def forward(self, x_struct: torch.Tensor) -> torch.Tensor:
        base_gray = x_struct[:, 0:1].expand(-1, 3, -1, -1)
        return (base_gray + self.alpha * self.conv(x_struct)).clamp(0.0, 1.0)

@torch.no_grad()
def bidirectional_soft_match_residuals(q_patch, c_patch, w_c, pos_dist2,
                                      lambda_pos: float = 0.5, temp: float = 0.1):
    sim = q_patch @ c_patch.T
    score = sim - lambda_pos * pos_dist2
    a_q2c = F.softmax(score / temp, dim=-1)
    e_q2c = (a_q2c * (1.0 - sim)).sum(dim=-1)
    a_c2q = F.softmax(score.T / temp, dim=-1)
    e_c2q = (a_c2q * (1.0 - sim.T)).sum(dim=-1)
    rev_scalar = torch.dot(w_c, e_c2q)
    return e_q2c, rev_scalar
```

## 4. 实验矩阵与验收标准

### 4.1 `exp_003` 执行矩阵（单卡 GPU1 串行 + CPU 后台并行）
| 阶段 | 实验项 | 核心目的 | 预计耗时 | 门控标准 |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 0** | `D1` / `D2` / `D3` / `D4` | 因果证实 `exp_002` 短路根因 + 拆分三口径 | ~0.5 h | 归因清晰即过，不调旧架构 |
| **Stage 1** | `A1-P0/P1/P2/P3 (+Shuffle)` | **GATE A**：零训练检验 224 Patch 局部差异证据存在性（5 折 CV 1-SE） | ~1.5 h | `RecoverablePairAcc > 0.50`、胜 `A1-P0`、Shuffle 掉点、净纠错 > 0 |
| **Stage 2** | `HR0` / `HR1` / `HR2-Control` / `HR2-336` | **GATE B**：验证高密 Patch 增益 + 实测 $C_H$ | ~2.5 h | vs `HR2-Control` Macro-F1 `≥ +0.5 pp` 或错例互补显著 |
| **Stage 3** | `S0` / `S1` / `S2` / `S3` + **Tool Oracle 互补表** | **GATE C**：结构视图错例互补性 + 全工具 Oracle 交并表 | ~2.5 h | 保守融合 `W→C > C→W` 且可重复新增纠错 |
| **Stage 4** | `M2-Micro` | **选项 2 摸底**：单前向延迟与 LoRA 可行性 | ~0.5–1 h | 零下载、不阻塞主线 |
| **Stage 5** | `HUST-OBC` 深度审计 | 跨载体零泄漏数据契约 | 纯 CPU 并行 | 产出 `hust_jiandu_142_audit.csv` |

### 4.2 验收标准（全部写入 `RECEIPT.md`）
1. **零泄漏与恒等式硬通过**：`agent_train / val_agent / test_frozen` 全程零访问；Macro-F1 桶恒等式误差 `< 1e-10`；
2. **Stage 0–3 完整量化对比表**：`Top-1 / Macro-F1 / Head-Med-Tail / 5档分辨率 / PairOracleAcc / RecoverablePairAcc / DeployableRescueRate / W→C / C→W / 净修正 / GFLOPs / Latency / 峰值显存` + **Tool Oracle 互补交并矩阵**；
3. **Stage 4 实测数据**：无网格 20 组多样性、单 Token 前向延迟（对比 3.62 s）、零样本三选一准确率/翻转率、200-step LoRA 显存与 Loss 曲线；
4. **Stage 5 审计**：是否发现官方来源 ID/元数据、142 类共同字两域分布（双域 ≥10 的类别数）、跨库重复排查结果。

## 5. 回传格式要求（严禁省略关键门控数据，必须单代码块包裹）

[FROM: DSH -> TO: Gemini | 阶段: 阶段3-互补证据探针回执 | 实验: exp_003]
