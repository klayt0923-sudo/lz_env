# SPEC: exp_004_mllm_lora_and_ensemble_audit (Fair Ensemble Controls, Discriminative LoRA-MLLM GATE F & HUST Source Resolution)

## 1. 算力路由与运行控制
- **运行模式**：Stage A 审计与等成本集成对照 → Stage B 像素摸底 + `20 / 200 optimizer updates` `SMOKE` → Stage C 完整判别式 LoRA (`1–3 Epoch`) + GATE F0–F3 → Stage D 条件化 HUST 零样本探针 → Stage E 工具库冻结；纯 CPU 并行审计 HUST 18,922 差额
- **目标机器**：`ssh lab-3090`（conda 环境 `lz_env` 或安全克隆环境，预约截止 `11/28 09:47`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=1`（单卡 RTX 3090 24 GB，严禁触碰 GPU0；HUST 审计强制 `CUDA_VISIBLE_DEVICES=""`）
- **数据路径**：统一读取 `$DATA_ROOT/Jiandu_Core_254` 与 `$DATA_ROOT/HUST-OBC`；复用已冻结 `Jiandu-254 v1.0` 清单（权威解压态 SHA256 `0a03b4828f6201bbe2e6fed84c37e16233fa53478acceab4fd58370cf7348178`）与 `exp_002/003` 零交叠 `splits/`、Medoid 范例库及本地 `Qwen2.5-VL-3B-Instruct` 权重（严禁新下载 7B 权重）
- **绝对封存与开发集边界**：
  - `agent_train` (2,621)、`val_agent` (3,056)、`test_frozen` (5,919) **全程物理封存，严禁读取**；
  - `val_rank_eval` (1,581) 明确作为开发验证集（Development Evaluation Set）。
- **断点续训**：`--resume auto`（LoRA 训练按固定 optimizer steps / 每 Epoch 保存 `last_adapter/` 与 `best_pair_dev_adapter/`，完整保存优化器/调度器/步数状态）
- **自动关机**：`OFF`（`lab-3090` 严禁执行任何 `shutdown` / `reboot` 命令）
- **最长耗时与止损红线**：
  - `exp_004` 预计耗时 6–8.5 小时，硬上限 **10 小时**（为紧随其后的 `exp_005` Agent 实验预留 ≥11 小时）；
  - 单卡峰值显存硬上限 `< 22 GB`（优先 BF16 冻结基座 + Gradient Checkpointing + `use_cache=False`；仅当 BF16 显存超限时才考虑 NF4 QLoRA 且先验证兼容性）；
  - **GATE F0 止损**：若 PEFT 兼容性或显存问题经 **1 次明确修复** 仍无法通过 20-step 冒烟，立即标记 `F0=FAIL` 并归档跳过 Stage C，严禁耗光整夜调环境。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/003-complementary-evidence-probes`（commit `1275938`）
- **本轮核心科学假设（闭合 MLLM + Agent 主线前两条证据链）**：
  1. **证据链一（H1：超越普通集成的跨表征条件互补性）**：在严格等成本/等模型数/等延迟对照（`E0–E8`）下，检验专精视图专家（`S1` 灰度、`S3` 结构辅助训练、`HR2-336` 高密 Patch）是否能比同视图快照集成（`E1`）与独立随机种子 RGB 集成（`E2/E3`）提供更强的独立错误恢复与分辨率条件互补，同时彻底锁定统一的 `bucket_manifest.csv` 口径；
  2. **证据链二（H2 / GATE F：任务专精化 MLLM 的独立难例判别能力）**：零样本 `Qwen2.5-VL-3B` 在三选一古文字判别上仅达 32%（近随机），通过 `pair_fit` 上的**多图判别式单 Token LoRA 微调 + 显式排列一致性约束 (`L_perm`)**，验证其能否跃升至 ≥60%（强目标 ≥65%）、显著消弭位置偏见、并在纯 CV 专家冲突的难例上贡献独立正向净纠错；
  3. **跨载体数据闭环（HUST-OBC）**：彻底查清 58,142 vs 77,064 之间 **18,922 张**的来源归属差额，冻结核验版共同字映射表并隔离确认源，按条件验证 `S1/S3` 在 `Jiandu → HUST` 上的零样本跨载体红利。

## 3. 核心架构、数学协议与代码接口

### 3.1 Stage A：P0 审计与 `E0–E8` 公平集成矩阵（`scripts/audit_exp004_a_ensemble_and_buckets.py`）
1. **三项必查 P0 细节**：
   - 查明 `exp_002` B0（`0.8491/0.7641/0.6692`）与 `exp_003` B0（`0.8448/0.7796/0.6791`）桶 F1 差异根因，固化全局唯一的 **`bucket_manifest.csv`**（字段：`class_id, train_full_count, train_backbone_count, bucket_id, eval_support_val_rank_eval, macro_f1_inclusion_flag`），明确固定 254 类 vs 有支持类口径，所有后续评估强制读取该文件；
   - 拆分报告三种 Oracle 定义：`O_raw`（独立专家原始预测并集）、`O_fused`（合法融合动作并集）、`O_budget(B)`（预算 `B` 下事后最优动作上界）；
   - 快速核查 `exp_003` `D4`（Mask）原始浮点 `delta` 是否变化（确认未误读缓存）；补跑 **`B0` 直接灰度零样本推理**（区分 `S1` 的去色收益 vs 灰度微调收益）；核查 `val_rank_eval` 5 档分辨率的**真实样本支持数**（尤其 `>256px` 实际有几张图）。
2. **`E0–E8` 严格等成本对比矩阵**（先用 `A0_80_full` `s3407/s2026` checkpoint 补跑 `val_rank_tune` & `val_rank_eval` 推理缓存）：
   - `E0`：`B0` (s42) [1×]；`E1`：`B0 + HR2-Control-224` [2×]；`E2`：`B0 + A0_80_full(s3407)` [2×]；
     `E3`：`s42 + s3407 + s2026` [3×]；`E4`：`B0 + S1` [2×]；`E5`：`B0 + S3` [2×]；
     `E6`：`B0 + HR2-336` [3.1×]；`E7`：`B0 + S1 + S3` [3×]；`E8`：`B0 + S1 + HR2-336 + S3` [5.1×]。
   - **融合与互补协议**：双模型融合扫描 `g ∈ {0.0, 0.1, ..., 1.0}`，在 `val_rank_tune` 做 **5 折 Source-Group CV**（**每折独立拟合各专家温度 $T^*$ 与融合权重 $g$**，用 1-SE 规则选最小 `g`）；三/四模型先用校准后均匀平均；同时输出两两**预测分歧率、双错率（Double Fault）、B0 错时专家正确率、B0 对时专家错误率、各专家独有正确样本数**。

### 3.2 Stage B & C：`Qwen2.5-VL-3B` 多图判别式 LoRA（`scripts/train_qwen3b_discriminative_lora.py`）
1. **数据构造与防泄漏**：
   - Query 仅来自 `pair_fit`（5,612），范例仅来自 `train_backbone`（37,182，训练期从每类 3 个真实 Medoid 中随机抽 1 个；验证期用固定 Medoid #0）。
   - 同时构建 **Task A（`Top3(B0)`）** 与 **Task B（`Top3(FusedCV)`）**；跳过真实类不在 Top-3 的样本（记录 `Candidate Coverage`）。按 `H1: 40%`（提高 `H1-B` 权重）、`H2: 40%`、`H3: 20%` 构造训练集。
   - **输入格式**：4 张独立图像 `[Query, Candidate A, Candidate B, Candidate C]`，无拼图、无网格、**严禁任何汉字/Unicode/类别频率/历史释义/基础模型预测**。固定英文 Prompt：
     `"Select the candidate glyph that represents the same character as the query image. Compare the visible stroke structures and spatial configurations. Choose exactly one option: A, B, or C."`
2. **分辨率摸底（`pair_dev` 子集）**：显式设定 `min_pixels`/`max_pixels` 为 `168*168` vs `196*196`；打印 `image_grid_thw`、视觉 token 数、序列长度、单次前向延迟、显存与零样本准确率；耗时接近则优先 `196×196`。
3. **模型与 LoRA 配置**：BF16 冻结基座；**视觉编码器完全冻结**；LoRA 仅注入语言模型注意力 `q_proj,k_proj,v_proj,o_proj`（`r=16, alpha=32, dropout=0.05`，代码内断言视觉塔可训练参数 == 0）；`AdamW(lr=1e-4, wd=0.01)` + Cosine + `warmup_ratio=0.05`，`gradient_checkpointing=True`，`use_cache=False`，`micro_batch=1`，`grad_accum=16`，`1–3 Epoch`，按 `pair_dev` 三选一准确率选 `best_lora_adapter`。
4. **单 Token 判别损失 + 排列一致性损失 (`L_perm`)**：
   - 校验 `A/B/C` 单 Token ID；取该位置 logits `a=[a_A,a_B,a_C]`，`p=softmax(a)`；
   - 75% 样本：随机排列 + `L_cls`；25% 样本：双前向得 `p'`，反排列回原序 `π⁻¹(p')`，计算
     `L_perm = JS(p‖π⁻¹(p'))`，总损失 `L = ½(L_cls(a,y)+L_cls(a',π(y))) + λ_perm L_perm`，`λ_perm=0.1`。
5. **保概率质量的 Tier-3 融合**：`m_C = Σ_{c∈C} p_t(c)`、`q_t = p_t/m_C`，`q' = (1-g_M)q_t + g_M p_M`，
   `p'_t(c) = m_C·q'(c)`（c∈C），否则 `p_t(c)`；断言 `Σp' == 1`。

### 3.3 核心参考原型代码（单 Token LoRA + 排列一致性 + 保质量融合）
```python
def verify_only_lm_lora_trainable(model) -> dict:
    trainable_names, vision_trainable = [], []
    total_params, trainable_params = 0, 0
    for name, p in model.named_parameters():
        total_params += p.numel()
        if p.requires_grad:
            trainable_params += p.numel(); trainable_names.append(name)
            if "visual" in name or "vision" in name:
                vision_trainable.append(name)
    assert len(vision_trainable) == 0, f"Vision tower unexpectedly trainable: {vision_trainable[:5]}"
    assert trainable_params > 0, "No trainable LoRA parameters found!"
    return {"total": total_params, "trainable": trainable_params,
            "ratio": trainable_params / total_params, "sample_names": trainable_names[:6]}

def discriminative_choice_loss_with_perm(logits_orig, y_orig, logits_perm=None, perm_idx=None,
                                         lambda_perm: float = 0.1):
    loss_orig = F.cross_entropy(logits_orig, y_orig)
    if logits_perm is None or perm_idx is None:
        return loss_orig, torch.tensor(0.0, device=logits_orig.device)
    inv_perm = torch.argsort(perm_idx, dim=-1)
    y_perm = inv_perm.gather(1, y_orig.unsqueeze(1)).squeeze(1)
    loss_perm_ce = F.cross_entropy(logits_perm, y_perm)
    p = F.softmax(logits_orig, dim=-1).clamp(min=1e-8)
    p_perm = F.softmax(logits_perm, dim=-1).clamp(min=1e-8)
    p_aligned = p_perm.gather(1, inv_perm)
    m = 0.5 * (p + p_aligned)
    js = 0.5 * (F.kl_div(m.log(), p, reduction="batchmean") + F.kl_div(m.log(), p_aligned, reduction="batchmean"))
    return 0.5 * (loss_orig + loss_perm_ce) + lambda_perm * js, js

def mass_preserving_tier3_fuse(p_base, cand_ids, p_mllm, g_m):
    p_out = p_base.clone()
    m_c = p_base[cand_ids].sum().clamp(min=1e-8)
    q_fused = (1.0 - g_m) * (p_base[cand_ids] / m_c) + g_m * p_mllm
    p_out[cand_ids] = m_c * q_fused
    assert abs(float(p_out.sum()) - 1.0) < 1e-4
    return p_out
```

### 3.4 Stage D：`HUST-OBC` 18,922 差额审计与条件零样本探针
- **纯 CPU 先审计**：逐条核查 `77,064` 张已释读图像的文件名/目录/官方元数据，解释 `77,064 − 58,142 = 18,922` 张的来源归属去向；生成 `crosscarrier_mapping.csv`（`canonical_class_id, jiandu_class_id, hust_class_id, unicode, mapping_source, mapping_status, jiandu_train_count, hust_total_count, hust_source_count, exclusion_reason`），剔除一对多歧义或无有效支持的类，并保留 **1 个完整官方来源作为未碰确认集**（其余为开发源）。
- **条件 GPU 探针（~15 min）**：仅在差额查明且映射通过最低审计标准时，用既有 Jiandu checkpoint（`B0/S1/S3/HR2-336`，零参数更新、零目标域温度重拟合）在开发源共同类上跑两种口径：**协议 A（Restricted Closed-Set）** 与 **协议 B（Unrestricted 254-class）**。

## 4. 实验矩阵与 GATE F 验收标准

### 4.1 `exp_004` 执行矩阵
| 阶段 | 任务项 | 硬件与预计耗时 | 硬门控 / 产出 |
| :--- | :--- | :---: | :--- |
| **Stage A** | `bucket_manifest.csv` 冻结 + `O_raw/O_fused/O_budget` + `D4` 浮点核查 + `B0` 灰度直推 + `s3407/s2026` 补推 + **`E0–E8`** | GPU1+CPU (~1–1.5 h) | 拆清跨视图专精 vs 普通集成；恒等式 `<1e-10` |
| **Stage B** | peft 装配 + `168 vs 196` 摸底 + `20/200` updates `SMOKE` | GPU1 (~0.5–1 h) | **GATE F0**：无 NaN、显存 <22 GB、视觉塔 0 可训练、保存恢复一致（最多修 1 次） |
| **Stage C** | 判别式 LoRA（`1–3 ep`）+ **GATE F1/F2/F3** | GPU1 (~3–4.5 h) | 三选一 ≥60%（强目标 ≥65%）、位置偏见、排列一致率、独立 `NetGain`、延迟 P50/P95/P99 |
| **Stage D** | HUST 差额与映射审计（CPU）+ 条件零样本探针 | CPU + GPU1 (~0.5 h) | 未查清则跳过 GPU 推理；保留 1 个未碰确认源 |
| **Stage E** | 冻结 `tool_library_frozen_v1.json` + 归档 | CPU (~15 min) | 锁定 exp_005 合法工具集，封存区零访问 |

### 4.2 验收标准（全部写入 `RECEIPT.md`）
1. **封存与口径零漏洞**：`agent_train/val_agent/test_frozen` 零访问；给 B0 桶 F1 差异解释与冻结 `bucket_manifest.csv`；报 `val_rank_eval` 5 档真实样本量；
2. **`E0–E8` 公平集成表**：Top-1 / Macro-F1 / 桶 F1 / 成本倍率 / `W→C` / `C→W` / 净修正，重点对比 `E1 vs E4 vs E5`（2×）与 `E3 vs E7`（3×），并报 `B0` 灰度直推 vs `S1` 灰度微调；
3. **GATE F0–F3 完整实测表**：区分 `micro_steps`/`optimizer_steps`；`168 vs 196` 视觉 token 数与延迟；`M0` vs `M3` 在 Task A/B（尤其 `H1-B`）上对比 `{B0,S1,HR2-336,S3,FusedCV}` 的三选一准确率、A/B/C 位置准确率、排列一致率、保质量融合 `N_rescue/N_damage/NetGain`、延迟 Mean/P50/P95/P99；明确 GATE F 决策树落点；
4. **HUST 审计与跨载体探针**：查清 18,922 差额去向、最终核验共同字数与确认源名称；若跑探针则报协议 A/B 下四工具指标。

## 5. 回传格式要求（严禁省略关键对照表与 GATE F 判定，必须单代码块包裹）

[FROM: DSH -> TO: Gemini | 阶段: 阶段3-集成对照与LoRA-MLLM回执 | 实验: exp_004]
