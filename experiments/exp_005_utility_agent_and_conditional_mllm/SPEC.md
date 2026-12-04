# SPEC: exp_005_utility_agent_and_conditional_mllm (P0 Audits, CV-only Counterfactual Utility Agent CV & Conditional Vision-LoRA Pilot)

## 1. 算力路由与运行控制
- **运行模式**：Stage 0 P0 审计与 5 折分组 → Stage 1 `exp_005-A` CV-only Utility Agent 5 折 Group CV（`1.25× / 1.5× / 2.0×` 预算） → Stage 2 战略门控判定 → Stage 3 条件化 `exp_004b` 受控 Vision-LoRA Pilot（最多 3.5 小时硬上限） → Stage 4 完整归档
- **目标机器**：`ssh lab-3090`（conda `lz_env` + `peft 0.15.2`，预约截止 `11/28 09:47`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=1`（单卡 RTX 3090 24 GB，严禁触碰 GPU0）
- **数据路径**：`$DATA_ROOT/Jiandu_Core_254`、冻结清单（SHA256 `0a03b482…48178`）、`bucket_manifest.csv`、`tool_library_frozen_v1.json`；本轮仅用 `agent_train`（2,621 张）与 exp_002/003/004 冻结专家
- **绝对封存区（严禁读取）**：`val_agent` (3,056) 与 `test_frozen` (5,919)；`HUST-OBC` GPU 实验暂停，确认源 `Y` 继续封存
- **断点续训**：`--resume auto`（强制）
- **自动关机**：`OFF`（严禁 `shutdown` / `reboot`）
- **红线**：全流程 ≤14.5 h；**最迟 `08:15` 停止开启新训练并进入归档**；显存 <22 GB；恒等式失败或访问封存分区立即中止

## 2. 科学假设
- **基线**：`exp/004-mllm-lora-and-ensemble-audit`（`187a509`）
- **H1（异构专家条件互补性的样本级可预测性）**：全局静态融合（`E3 == E7` 3× 均 81.59%、1-SE 下权重归零）虽失败，但不同专家纠错/翻错异质（`S1` 40:32 优于第二种子 60:95）。用**调用前可观测状态 + 调用后回测状态**学反事实净收益 $U(a|s)$，可在 1.5×（主）/1.25×/2.0× 真实预算下稳定超越 `P6` Selective RGB Multi-seed 与 `P4` Margin Threshold；
- **条件化 MLLM 补救**：仅在 `P8` 达标 + M3 单测过关 + 预算充足时，测试局部开放视觉塔后 2–4 Block + Vision Merger + 语言层 LoRA 的可行性。

## 3. 核心架构

### 3.1 Stage 0：P0 算术修正与 M3 审计（`scripts/audit_p0_e_and_m3.py`）
1. 从 `y_true / pred_B0 / pred_Ei` 数组重算 Top-1、W→C、C→W、Net、Macro-F1，硬断言
   `net == wc - cw` 与 `abs(delta_acc - net/N) < 1e-12`，输出 `stage_a_ensemble_fixed.json`。
2. **M3 全排列审计**：固定 1 Query + 3 候选，枚举 6 种槽位排列，记录槽位概率、逆映射后的候选身份预测、
   槽位分布与排列一致率，判定 `Implementation Failure` vs `Representation/Capacity Failure`。

### 3.2 Stage 1：CV-only Counterfactual Utility Agent
- **5 折纯 `source_id` Group CV**：`agent_train`（2,621 张）→ `agent_group_folds.csv`，折间 `source_id` 零交叠。
- **因果严格隔离的状态**：
  - `s_pre`：B0 Top-1/Top-2 概率、Margin、熵、Top-5 集中度、图像宽/高/长宽比、前景占比、墨迹覆盖率、
    梯度清晰度、预测类在 `train_backbone` 的样本量与分桶；
  - `s_post(x, a1)`：执行首个动作后的新 Top-1、Margin、熵、与 B0 是否分歧、剩余预算；
  - **调用第 1 个工具前绝不读取未调用专家的预测**（代码以"逐动作回放"实现，非一次性读全表）。
- **动作空间**（最多 2 个额外动作）：`A0 STOP`(0) / `A1 S1`(1.0×) / `A2 S3`(1.1×) / `A3 HR2-336`(2.1×) / `A4 A0-s3407`(1.0×) / `A5 A0-s2026`(1.0×)
- **目标**：$R_{cls}(a,x)=\mathbb{1}[\arg\max p^a = y]-\mathbb{1}[\arg\max p^{curr}=y]\in\{-1,0,+1\}$，
  $U(a|s)=\hat{\mathbb{E}}[R_{cls}(a,x)|s(x)]-\lambda c(a)$，Logistic Regression（对比浅层 MLP）。
- **基线**：`P3` Entropy Threshold、`P4` Margin Threshold、`P6` Selective RGB Multi-seed、`P8` Utility Routing；
  指标含 `OracleEfficiency = (Acc_P8 - Acc_B0)/(Acc_budget_oracle - Acc_B0)` 与 source-cluster Bootstrap 95% CI。

### 3.3 Stage 3：条件化 `exp_004b` 受控 Vision-LoRA Pilot（`scripts/run_exp004b_vision_lora_pilot.py`）
- **触发条件**：`P8` 在 1.5× 下相对最强对手 Macro-F1 ≥ +0.5 pp、Top-1 降幅 ≤ 0.2 pp、至少两档稳定胜出；
  M3 单测通过；时间早于归档线。
- **结构**：冻结底部视觉 Block，仅对最后 2–4 个视觉 Block + Vision Merger + 语言注意力注入 LoRA（r=8/16）；
  4 张独立图（196 px 起）；Query 来自 `train_backbone`（Source Group 隔离），`pair_dev` 验证。
- **两步控时**：先 50 optimizer updates 测吞吐/显存/梯度，推算完整周期超预算则只在 3k–5k 代理集跑，3.5 h 硬上限。

### 3.4 参考原型（反事实目标与 6 排列检验）
```python
def compute_counterfactual_targets(probs_before, probs_after, y_true):
    r_cls = (probs_after.argmax(1) == y_true).astype(np.float32) - \
            (probs_before.argmax(1) == y_true).astype(np.float32)
    return r_cls

def verify_six_permutation_mapping(predict_slot_probs_fn, query_img, cand_triple):
    canonical_preds = []
    for perm in itertools.permutations([0, 1, 2]):
        reordered = [cand_triple[i] for i in perm]
        p_slot = np.asarray(predict_slot_probs_fn(query_img, reordered), dtype=np.float64)
        p_canonical = np.zeros(3)
        for slot_idx, orig_cand_idx in enumerate(perm):
            p_canonical[orig_cand_idx] = p_slot[slot_idx]
        canonical_preds.append(int(p_canonical.argmax()))
    return {"per_perm_canonical_pred": canonical_preds,
            "all_6_perms_consistent": len(set(canonical_preds)) == 1}
```

## 4. 实验矩阵与验收标准

| 阶段 | 任务 | 硬件/耗时 | 门控/止损 |
|---|---|---|---|
| Stage 0 | E1/E4/E5/E6 算术修复 + M3 6 排列 + 5 折切分 | GPU1/CPU (~0.5 h) | `net == WC-CW`；`source_id` 零交叠 |
| Stage 1 | 5 折 Group CV（P3/P4/P6/P8 @ 1.25×/1.5×/2.0×） | GPU1 (~1 h) | OracleEfficiency 与 Bootstrap CI |
| Stage 2 | 门控判定 | 10 min | P8 未过则跳过 Stage 3 |
| Stage 3 | 条件化 Vision-LoRA（≤3.5 h） | GPU1 | 显存 <22 GB、梯度正常、超时即停 |
| Stage 4 | 归档推送（最迟 08:15 启动） | CPU (~1.5 h) | 封存区零访问 |

**验收**：① 修正后 E1/E4/E5/E6 数值 + 断言通过 + M3 结论 + 零访问确认；② P3/P4/P6/P8 三档预算主表
（Top-1 / Macro-F1 / 桶 F1 / 实际平均延迟 / 动作触发率 / OracleEfficiency / Bootstrap CI）；
③ 条件 Pilot 结果或跳过原因；产物全部推送。

## 5. 回传格式
单代码块包裹完整 `RECEIPT.md`，首行路由头：
`[FROM: DSH -> TO: Gemini | 阶段: 阶段3-Agent与条件MLLM回执 | 实验: exp_005]`
