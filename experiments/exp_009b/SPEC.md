# SPEC — exp_009b：C3 协议修复 + Qwen2.5-VL-7B 跨载体视觉验证

> 来源：GPT 主控 2026-11-29 裁决（exp_009a Task A 完成，GATE X3-0 仅对 CC_core-118 协议通过）。
> 本轮只批准 exp_009b；**不批准 LoRA / 不批准全量外层测试 / 不批准扩展模型规模**。

## 1. 正式实验协议（冻结）

- 类别 **CC_core = 118**；查询 **9,331**；**4 折 LOSO**；Few-shot **5-shot**；
  支持/查询**严格 `group_id` 零交叠**；**Y 源永久排除**。
- **正式配对基线（须从原始预测重算核验后冻结）**：C3 Top-1 **0.7161**、Macro-F1 **0.7133**、Top-5 Recall **0.8874**。
- exp_008 的 129 类结果（Top-1 0.6686 / Macro-F1 0.6014）**只作历史记录**，不再作 exp_009 的直接比较基线。

## 2. Task A-R：修复支持集协议缺陷（先做）

- **A-R1 `validate_5shot_support.py`**：每类 ≥5 独立 `group_id`；支持集恰好 5 独立组；支持/查询组零交叠；
  任一不满足**必须报错**；禁止静默跳过；输出每折覆盖/组数/缺失类。
  **本轮不重采样、不修改已冻结支持集**，脚本只做审计。
- **A-R2 冻结 CC_core**：`CC_core_118_manifest.csv`（118 类 × 四折支持数 / 查询数 / 排除的 11 类与原因 / SHA256）。
- **A-R3 重算基线**：从原始预测数组重算 Top-1 / Macro-F1 / ECE / Head-Med-Tail / 每折 / 每 Seed；
  统一口径为「四折 OOF 合并后算一次」，同时保留分折。
- **A-R4 显著性**：配对 Source-ID / Group-ID Cluster Bootstrap ≥2,000 次。

## 3. Task B：部署 Qwen2.5-VL-7B-Instruct

- 原生 Transformers（非 vLLM）；BF16；batch=1；SDPA；不改动已有 torch 环境。
- 分辨率阶梯 **R1 224 / R2 336 / R3 448**，每次六张独立图；超 22GB 依次降 token → 8-bit → 4-bit；
  **禁止隐性 CPU offload 冒充纯 GPU 推理**。
- 记录：加载显存、峰值显存、每图视觉 token、单次延迟、P50/P95/P99、OOM 次数、量化配置。

## 4. Task C：六图视觉比较

- 六图 = Query + Candidate A–E；候选来自 C3 Top-5 对应类的 **5-shot 支持集 Medoid**（Medoid 仅由支持集计算）。
- **禁止 Contact Sheet**；Prompt 禁止出现汉字/Unicode/释读/C3 Top-1/概率/排名/类别频次；候选顺序随机化。
- 输出仅 `A/B/C/D/E/F`；F 回退 C3。**必须先检查 A–F 的 tokenization，不允许假设单 token。**

## 5. Task D：200 样本排列一致性 + 视觉消融

- 200 查询 × 5 排列 ≥1,000 次推理；记录每排列输出、逆映射后的候选类别、位置偏好、槽位频率；
  **Permutation Invariance ≥ 0.90**；若总是偏好某槽位，即使准确率高也判失败。
- 消融：V0 完整 / V1 去 Query / V2 去候选图 / V3 纯文字 / V4 打乱候选-编号对应；V0 必须显著优于缺视觉组，用配对检验。

## 6. Task E/F：MLLM vs DINOv2 公平比较（前置门控通过后才做）

- 对照：B0 C3；M1 Top-5 全量 MLLM；M2 低置信度路由；M3 DINOv2 Medoid 相似度；
  M4 DINOv2 五样本原型；M5 随机候选；O1 Top-5 Oracle。
- **M3/M4 必须使用与 MLLM 完全相同的五个候选类别**。
- 核心指标：**Conditional Candidate Accuracy**（真实类在 Top-5 的样本上）＋全量实际准确率，两者都要报。

## 7. Task F：20% 低置信度路由

`margin = p1 − p2`，取最低 20% 为主方案（10/30/40% 作敏感性）；阈值只用内层开发集确定；
Prompt 不得暴露 Margin 或 C3 概率；报告触发率、纠错数、破坏数、净纠错、Macro-F1、Top-1、Tail、ECE、平均与 P95 延迟。

## 8. 内外层隔离

X 折 Pilot 只能用于工程冒烟，**不得**反复用于 Prompt/阈值/模型配置选择；
若某外层 Fold 结果参与了方案调整，该 Fold 不能再作独立确认。`val_agent` / `test_frozen` / `Y` 仍禁止访问。

## 9. GATE X3 终局标准

- **X3-1 工程**：峰值 <22GB；六图稳定；有效输出率 ≥99%；排列一致性 ≥0.90；无系统性槽位偏好；视觉消融有效。
- **X3-2 视觉能力**：Conditional Candidate Accuracy 相对 DINOv2 相似度基线 **≥ +3 pp**；配对 Cluster Bootstrap 支持正向；
  消融有效；排列一致性达标。若不如简单相似度，**不得宣称独特视觉推理能力**。
- **X3-3 最终方法**：Macro-F1 ≥ **0.7333**；配对 Bootstrap 95% CI 下界 >0；Top-1 ≥ **0.7111**；
  Tail 下降 ≤1 pp；高置信度子集不退化；MLLM 路由 ≤30%。**条件必须同时满足。**

## 10. 禁止事项

LoRA 微调、开放视觉塔、重采样冻结支持集、使用 Y 源、访问 `val_agent`/`test_frozen`、
按外层测试结果调 Prompt、把 Oracle 当实际成绩、118 与 129 类混比、隐瞒失败结果。

## 11. 归档结构

```
exp_009b/
├── SPEC.md  ├── configs/
├── audit/{CC_core_118_manifest.csv, support_validation.json, baseline_recomputed.json, sha256_manifest.txt}
├── model/{model_config.json, environment.txt}
├── pilot/{smoke_predictions.csv, permutation_results.csv, visual_ablation.csv, latency_vram.json}
├── metrics/  ├── logs/  └── REPORT.md
```
所有预测保留原始数组，指标可独立重算。

**核心研究问题**：在强视觉先验已把正确字压到 Top-5 的前提下，本地 MLLM 能否通过跨载体视觉范例比较，
获得传统视觉特征相似度**无法提供**的独立纠错能力。能证明 → 才是 MLLM + Agent 的真正起点；不能证明 → 必须止损。
