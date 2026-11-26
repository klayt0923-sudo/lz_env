# SPEC: exp_002_comparator_and_gate3 (Phase 2: Pairwise Spatial Comparator & GATE 3 MLLM Probe)

## 1. 算力路由与运行控制
- **运行模式**：先 `SMOKE`（20 steps + 数学性质断言 + `--resume auto` 恢复自检），通过后按 `B0/B1/B2` → `GATE 3 (Qwen2.5-VL-3B)` → 条件 `B3/B4` 顺序运行 `PROXY_FULL`（代理消融，严格不触碰 `test_frozen`）
- **目标机器**：`ssh lab-3090`（conda 环境 `lz_env`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=1`（单卡 RTX 3090 24 GB，严禁触碰 GPU0；VLM 权重下载强制 `CUDA_VISIBLE_DEVICES=""`）
- **数据路径**：统一读取 `$DATA_ROOT/Jiandu_Core_254` 与冻结清单 `jiandu_254_v1_clean_manifest.csv.gz`（权威解压态 SHA256 `0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178`）；冻结骨干加载 `A0_80_full (seed=42)` 的 `best_val_macro_f1.pt`
- **绝对封存区（严禁读取或触碰）**：`agent_train`（预留 Phase 3）、`val_agent`（预留 Phase 3）、`test_frozen`（留待最终 3 种子定稿评估，**今夜禁止任何参数选择或代理评估读取 `test_frozen`**）
- **断点续训**：`--resume auto`（Comparator 训练与 MLLM 100 组逐对推理均支持断点续跑，MLLM 每完成 10 组即刷新 JSONL 缓存）
- **自动关机**：`OFF`（`lab-3090` 严禁执行任何 `shutdown` / `reboot` 命令）
- **预约与时钟补丁（2026-11-27 01:00）**：预约窗口已延至 **11/28 09:47**，已解除原 `07:00`（7B 复核）、`08:00`（B3/B4）、`08:30`（强制归档）三条截断；`exp_002` 改为常规最长 10 小时；科学门控（GATE 3A/3B 达标才跑 B3/B4）与封存/算力红线保持不变。
- **最长耗时与早停止损红线**：
  - 总时间硬上限：**11/27 08:30** 必须进入归档阶段（为 09:47 预约截止预留 ≥1 小时安全缓冲）；若 `B0/B1/B2` 完成后时间紧张，优先保证归档，宁可中止 `B3/B4`；
  - 异常立即中止：Loss NaN/Inf、单卡峰值显存 >= 22 GB、对称/反对称/零和/桶 F1 恒等式任一断言失败、或任何代码尝试读取封存分区。

## 2. 科学假设与改动目标
- **对应基线分支**：`main`（tag `phase1-baseline-v1.0`）
- **核心科学假设（GATE 3 & GATE 4）**：
  1. **核心 CV 创新（GATE 4）**：在冻结强底座 `A0_80_full`（`Recall@5 ≈ 90.3%`）上，通过「类别对条件化的对称空间差异定位 + 共享 MLP 反对称成对打分 + 候选概率加权零和残差重排序」，能够在独立未见验证集 `val_rank_eval` 上显著提升 `Macro-F1`（目标 `B1` vs `B0` 至少 +0.5 pp，且 `Wrong->Correct > Correct->Wrong`、三桶无 >1.0 pp 退化）；
  2. **MLLM 教师分级验证（GATE 3A / 3B）**：离线 `Qwen2.5-VL-3B-Instruct` 在带 4×4 编号网格的 2×2 拼图上，能否输出跨样本稳定且满足左右互换方向反转的几何差异类型（GATE 3A）与 4×4 空间差异坐标（GATE 3B），从而决定是否保留 `B3`（Cue 监督）与 `B4`（Cue + 空间蒸馏），并与强非 MLLM 对照 `B2`（前景对齐规则边缘差）正面 PK。
  3. **今夜明确禁止事项**：不训 Agent Q-Net、不跑 Fourier、不跑 Structure View、不追跑 DINOv2 新种子、不下载 CHUBS、不跑全测试集 Qwen、不碰 `test_frozen` 与 `val_agent`。

## 3. 核心架构、数学公式与代码接口

### 3.1 防泄漏数据子划分协议（`data/split_phase2_policy_and_val.py`）
- **严禁在 `train_backbone` 训练 Comparator**：`train_backbone`（37,182 张）仅用于冻结 `A0_80_full` 产出的固定类别原型 $p_c = \operatorname{Normalize}(\frac{1}{N_c}\sum_{i \in \text{train\_backbone}, y_i=c} z_i)$（无 EMA）、MLLM 教师抽样图、与 `B2` 规则差异图构建。
- **`train_policy`（9,296 张 / 1,146 简）按纯 `source_id` 不可拆分层切分（固定 `seed=17`）**：
  - `pair_fit`（**60%**，~5,578 张）：训练 Comparator，且**必须仅用 `pair_fit` 样本从既有 3 种子折外预测缓存中重新过滤生成 `E_pair_fit` 混淆图、Top-3 混淆邻居与 100 组 GATE 3 字对**（严禁使用含 `agent_train` 标签的全量 660/137 边）；
  - `pair_dev`（**10%**，~930 张）：Comparator 训练期早停与选最佳 checkpoint；
  - `agent_train`（**30%**，~2,788 张）：**今夜物理封存**，预留给 Phase 3 Agent 策略训练。
- **`val_model`（3,056 张 / 363 简）按纯 `source_id` 不可拆 50/50 切分（`seed=17`）**：
  - `val_rank_tune`（50%）：拟合温度 $T^*$ 与网格搜索重排序融合权重 $\alpha \in \{0.0, 0.25, 0.5, 1.0, 2.0\}$；
  - `val_rank_eval`（50%）：**本轮代理消融的唯一独立评估集**（不参与任何训练或 $\alpha$ 选取）。
- **硬断言**：所有 6 个工作分区（`train_backbone / pair_fit / pair_dev / agent_train / val_rank_tune / val_rank_eval`）及封存分区两两纯 `source_id` 交集严格为 `0`。

### 3.2 Pairwise Spatial Comparator 正式数学公式（`models/pairwise_comparator.py`）
冻结输入：Patch Tokens $F \in \mathbb{R}^{256 \times 768}$（仅非 CLS 空间 Patch）、全局归一化特征 $z \in \mathbb{R}^{512}$、固定类别原型 $p_u, p_v \in \mathbb{R}^{512}$。
1. **Patch 线性投影**：$\tilde{F} = \operatorname{LN}(F W_f) \in \mathbb{R}^{256 \times 256}$。
2. **严格对称空间差异定位**（与 $u, v$ 顺序无关，强制 $Q_{uv}^{\text{loc}} = Q_{vu}^{\text{loc}}$）：
   $$Q_{uv}^{\text{loc}} = \operatorname{MLP}_{\text{loc}}\!\left(\left[\,|p_u - p_v|;\; p_u \odot p_v\,\right]\right) \in \mathbb{R}^{256}$$
   $$A_{uv} = \operatorname{softmax}\!\left(\frac{\tilde{F} Q_{uv}^{\text{loc}}}{\sqrt{256}}\right) \in \Delta^{255}, \quad f_{uv} = A_{uv}^\top \tilde{F} \in \mathbb{R}^{256}$$
   结构保证 $A_{uv} \equiv A_{vu}$ 且 $f_{uv} \equiv f_{vu}$。
3. **严格反对称成对评分**（共享参数 $\operatorname{MLP}_{\text{score}}$）：
   $$g(u, v) = \operatorname{MLP}_{\text{score}}\!\left([\,f_{uv};\; z;\; p_u - p_v\,]\right), \quad \delta_{uv} = \frac{1}{2}\left(g(u, v) - g(v, u)\right)$$
   结构保证 $\delta_{uv} \equiv -\delta_{vu}$ 且 $\delta_{uu} \equiv 0$。
4. **轻量辅助 Cue 分类头（仅用于 `B3/B4` 训练期监督，推理期零 MLLM/CLIP 依赖）**：
   $$h_{\text{cue}}(f_{uv}) \in \mathbb{R}^{K_{\text{cue}}}, \quad K_{\text{cue}} = 6 \text{ 离散几何关系}$$
5. **统一训练损失（在 `pair_fit` 上训练，每样本采 3 个高难负类：Top-5 错类 + `E_pair_fit` 混淆负类 + 少量随机负类）**：
   - 成对排序损失：$L_{\text{pair}} = \mathbb{E}_{(i,v)}[\operatorname{softplus}(m - \delta_{y_i, v})]$，$m = 0.5$；
   - 空间定位 KL 蒸馏（`B2` 使用前景对齐规则边缘差图 $G_{uv}^{\text{rule}}$，`B4` 使用 $r_{uv} \ge 0.5$ 的 MLLM 图 $G_{uv}^{\text{MLLM}}$）：将 $A_{uv}$ 变形为 $16 \times 16$ 按 $4 \times 4$ 分块**求和再归一化**得 $\bar{A}_{uv} \in \Delta^{15}$：
     $$L_{\text{loc}} = \frac{\sum r_{uv} \operatorname{KL}(G_{uv} \,\|\, \bar{A}_{uv} + \varepsilon)}{\sum r_{uv} + \varepsilon}, \quad \varepsilon = 10^{-8}$$
   - MLLM Cue 辅助监督（`B3/B4`）：$L_{\text{cue}} = \frac{\sum r_{uv} \operatorname{CE}(h_{\text{cue}}(f_{uv}), t_{uv})}{\sum r_{uv} + \varepsilon}$；
   - 总损失：$L_{\text{comp}} = L_{\text{pair}} + \lambda_{\text{loc}} L_{\text{loc}} + \lambda_{\text{cue}} L_{\text{cue}}$（初设 $\lambda_{\text{loc}} = 0.2,\; \lambda_{\text{cue}} = 0.1$；优化器 `AdamW`, `lr=3e-4`, `wd=1e-2`, `batch=256`, `epochs=30` + `pair_dev` 早停 `patience=6`）。
   - **`B2` 规则差异图构建规范**：对 `train_backbone` 图像先做 Otsu/Sauvola 前景框定位 → 保持纵横比统一尺度居中对齐 → Sobel 归一化边缘图求类均值 $M_c$ → $G_{uv}^{\text{rule}} = \operatorname{Normalize}(|M_u - M_v|)$ 池化至 4×4。

### 3.3 候选概率加权零和残差重排序公式
1. 候选集：$C(x) = \text{Top-5}(p^0) \cup \text{Top2StableNeighbors}(c_1)$（仅用 `E_pair_fit` 的 3/3 稳定边优先、2/3 补齐，去重后 $5 \le |C(x)| \le 7$）。
2. 候选内重归一化概率：$p_c^0 = \operatorname{softmax}(z_c / T^*)$，$q_c = p_c^0 / \sum_{j \in C(x)} p_j^0$（$\sum_{c \in C} q_c = 1$）。
3. 有界反对称矩阵：$D_{uv} = \tanh(\delta_{uv} / \tau_d)$（$\tau_d = 1.0,\; D_{uv} = -D_{vu},\; D_{uu} = 0$）。
4. **加权零和残差融合**：
   $$r_u = \sum_{v \in C(x) \setminus \{u\}} q_v D_{uv} \quad (\text{严格满足 } q^\top D q = \sum_{u \in C} q_u r_u = 0)$$
   $$s_u = \frac{z_u}{T^*} + \alpha \cdot r_u, \quad \alpha \in \{0.0, 0.25, 0.5, 1.0, 2.0\} \text{（仅在 } \text{val\_rank\_tune} \text{ 选最优）}$$

### 3.4 GATE 3：`Qwen2.5-VL-3B-Instruct` 100 组 × 3 次探针规范（`scripts/run_gate3_mllm_probe.py`）
- **输入**：从 `train_backbone` 抽图制作 2×2 拼图（Panel A/B 为左类 $u$，Panel C/D 为右类 $v$，前景统一尺度保纵横比），每张图叠加浅色细线 4×4 编号网格（1~16，编号置边缘不挡笔画）。严禁出现任何汉字名称、Unicode 或考古释读提示。
- **3 次试验硬协议**：
  - `Trial 1`：抽样集 $S_1$，顺序 $(u \text{ 左}, v \text{ 右})$；
  - `Trial 2`：独立抽样集 $S_2$（与 $S_1$ 样本互斥），顺序 $(u \text{ 左}, v \text{ 右})$；
  - `Trial 3`：**严格复用 `Trial 2` 完全相同的 4 张图 $S_2$**，仅左右互换为 $(v \text{ 左}, u \text{ 右})$。
- **强制 JSON 输出**：每 Panel 含 `panel_id`, `bbox_2d`（0~1000 归一化坐标）, `grid_ids`, `cue_type` ∈ `{closure_vs_open, branch_present_vs_absent, connected_vs_disconnected, stroke_count_diff, spatial_shift_or_length, component_configuration, other, uncertain, insufficient_evidence}`。
- **分级通过门槛**：
  - **GATE 3A（Cue 语义可靠）**：有效 JSON ≥ 95%，T1/T2 非弃答 Cue 一致率 ≥ 70%，T2/T3 左右反转正确率 ≥ 80%；
  - **GATE 3B（空间定位可靠）**：T1/T2 独立实例 Top-3 Grid Jaccard 中位数 ≥ 0.35，T2/T3 同图换序映射回同类别后 Top-3 Grid Jaccard ≥ 0.70，且 100 组中综合权重 $r_{uv} = r_{\text{json}} \cdot r_{\text{cue}} \cdot r_{\text{swap}} \cdot r_{\text{grid}} \ge 0.5$ 的有效字对 ≥ 50 组（并导出 30 组可视化拼图供明早人工核验）。

### 3.5 核心模块参考原型代码（PyTorch）
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PairwiseSpatialComparator(nn.Module):
    def __init__(self, patch_dim: int = 768, z_dim: int = 512, hidden_dim: int = 256, num_cues: int = 6):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.patch_proj = nn.Sequential(nn.Linear(patch_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.loc_mlp = nn.Sequential(
            nn.Linear(z_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, hidden_dim)
        )
        self.score_mlp = nn.Sequential(
            nn.Linear(hidden_dim + z_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1)
        )
        self.cue_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, num_cues))

    def forward(self, patches: torch.Tensor, z: torch.Tensor, p_u: torch.Tensor, p_v: torch.Tensor):
        f_tilde = self.patch_proj(patches)
        q_loc = self.loc_mlp(torch.cat([(p_u - p_v).abs(), p_u * p_v], dim=-1))
        attn_logits = torch.bmm(f_tilde, q_loc.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.hidden_dim)
        attn_256 = F.softmax(attn_logits, dim=-1)
        f_uv = torch.bmm(attn_256.unsqueeze(1), f_tilde).squeeze(1)
        attn_4x4 = attn_256.view(-1, 16, 16).view(-1, 4, 4, 4, 4).sum(dim=(2, 4)).flatten(1)
        attn_4x4 = attn_4x4 / attn_4x4.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        g_uv = self.score_mlp(torch.cat([f_uv, z, p_u - p_v], dim=-1)).squeeze(-1)
        g_vu = self.score_mlp(torch.cat([f_uv, z, p_v - p_u], dim=-1)).squeeze(-1)
        delta_uv = 0.5 * (g_uv - g_vu)
        cue_logits = self.cue_head(f_uv)
        return {"delta": delta_uv, "attn_256": attn_256, "attn_4x4": attn_4x4, "cue_logits": cue_logits}

def zero_sum_candidate_rerank(z_cand, delta_mat, T_star, alpha, tau_d=1.0):
    logits_cal = z_cand / T_star
    q = F.softmax(logits_cal, dim=-1)
    D = torch.tanh(delta_mat / tau_d)
    D = D - torch.diag(torch.diag(D))
    r = D @ q
    assert abs(float(torch.dot(q, r))) < 1e-5, "Zero-sum residual violated!"
    return logits_cal + alpha * r
```

## 4. 实验矩阵与验收标准

### 4.1 今夜 `exp_002` 执行矩阵（单种子 `seed=42`，冻结 `A0_80_full`，独立评估于 `val_rank_eval`）
| 阶段 | 编号 | 内容 | 硬件与预计耗时 | 触发条件 / 止损规则 |
| :--- | :--- | :--- | :--- | :--- |
| **准备** | `S0_prep` | 合并 `main` + 打标 `phase1-baseline-v1.0` + 切分 `pair_fit/pair_dev/agent_train` & `val_rank_tune/val_rank_eval` + 重算 `E_pair_fit` + Reg4 只读核查 + 冻结特征缓存 | GPU1 (~20 min) + CPU 后台拉 Qwen3B | 必须通过全部纯 `source_id` 零交叠断言；封存分区禁止访问 |
| **冒烟** | `S1_smoke` | `B1/B2` 20-step `SMOKE` + 对称/反对称/零和断言 + `--resume auto` | GPU1 (~3 min) | 零报错、无 NaN、显存 < 22 GB |
| **核心必跑** | `B0` | 冻结 `A0_80_full` 单次前向 + 温度标定 $T^*$ | GPU1 (~1 min) | 代理基准线（`val_rank_eval`） |
| **核心必跑** | `B1` | `B0` + `PairwiseSpatialComparator`（纯 `L_pair`） | GPU1 (~25 min) | 验证纯比较器重排序核心增益（GATE 4） |
| **核心必跑** | `B2` | `B1` + 前景对齐规则边缘差空间蒸馏（$\lambda_{\text{loc}}=0.2$） | GPU1 (~30 min) | 强非 MLLM 空间先验对照 |
| **VLM 探针** | `G3_probe` | `Qwen2.5-VL-3B-Instruct` 100 组 × 3 次（含 30 组可视化拼图） | GPU1 (~60–90 min) | 自动判定 GATE 3A / 3B；任一未过且早于 `07:00` 仅用 7B 复核 20 组 |
| **条件执行** | `B3` | `B1` + MLLM Cue 辅助分类头监督（$\lambda_{\text{cue}}=0.1$） | GPU1 (~25 min) | **仅当 GATE 3A 达标且早于 `08:00` 时运行** |
| **条件执行** | `B4` | `B3` + MLLM 4×4 空间定位蒸馏（$\lambda_{\text{loc}}=0.2$） | GPU1 (~25 min) | **仅当 GATE 3A & 3B 均达标且早于 `08:00` 时运行** |

### 4.2 验收标准（必须全部写入 `RECEIPT.md`，于 `08:30` 前归档推送）
1. **封板与零泄漏硬通过**：汇报 `main` 合并 commit 与 `phase1-baseline-v1.0` tag；汇报 6 个工作分区 + 封存分区的图像/简数、两两纯 `source_id` 交叠=0 断言、`E_pair_fit` 有效边与 3/3 稳定边数量；确认 **`test_frozen` / `val_agent` / `agent_train` 全程零访问**；给出 `DINOv2-Reg4` 5 项只读审计结论。
2. **GATE 4 重排序全景表（严格在 `val_rank_eval` 报告，且桶 F1 恒等式误差 `< 1e-10`）**：对 `B0/B1/B2`（及若跑的 `B3/B4`）报告最优 $\alpha^*$、`Top-1`、`Macro-F1`、`Head/Medium/Tail F1`、`Top-5 Coverage`、`Expanded Candidate Coverage`、`Top-5 Conditional Accuracy`、`Wrong->Correct`、`Correct->Wrong`、`Net Correction`、Comparator 参数量、额外 GFLOPs、额外单图延迟、峰值显存。
3. **GATE 3A / 3B 量化探针报告**：有效 JSON 率、Cue 一致率（T1/T2）、左右反转正确率（T2/T3）、独立实例 Top-3 Grid Jaccard 中位数、同图换序 Top-3 Grid Jaccard、$r_{uv}\ge0.5$ 有效字对数、单对耗时与显存、GATE 3A/3B 判定与 30 组可视化路径。

## 5. 回传格式要求

[FROM: DSH -> TO: Gemini | 阶段: 阶段3-Phase2实验回执 | 实验: exp_002]
