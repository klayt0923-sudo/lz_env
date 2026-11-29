# SPEC — exp_009a — C3-guided Local MLLM Cross-Carrier Visual Comparison Pilot

> 来源：GPT 主控 2026-11-29 正式任务书。本文件为原样落盘（Task A 阶段执行）。

## 一、任务目标

基于 DINOv2-C3 视觉先验与本地 MLLM 的跨载体古文字少样本识别实验。

**核心假设**：DINOv2 负责生成高质量候选类别，MLLM 负责比较查询图像与候选类别的真实视觉范例，
通过多图视觉证据比较纠正部分跨载体识别错误。

**最终验证目标**：
1. MLLM 是否真正具备跨载体古文字视觉比较能力；
2. MLLM 是否能够超过传统 DINOv2 特征相似度重排序；
3. 低置信度触发机制是否能够减少 MLLM 调用，同时提升 Macro-F1；
4. 该方案是否具有进一步发展为预算感知 Agent 的研究价值。

本轮不追求快速得到漂亮指标，只追求获得能够经受严格审稿的实验结果。

## 二、实验环境与硬约束

- GPU：RTX 3090 24GB；允许续约，不设赶工式时间限制
- MLLM：仅允许本地开源模型；**禁止调用外部商业模型 API**
- 数据：复用 `results/folds_5shot_cache.json` 与 exp_008 的 DINOv2 特征缓存；
  固定 CrossCarrier-130 协议、4 折 LOSO × 5 seeds、129 类、9,613 张查询（以缓存实际统计为准）
- 严格约束：
  - 所有数据读取必须满足 `source != "Y"`
  - 禁止访问 `val_agent`、`test_frozen`
  - 不允许重新生成或修改已冻结的 5-shot 支持集
  - 不允许根据外层测试标签修改 Prompt、阈值或模型配置
  - 所有实验脚本、日志、权重、配置和结果必须归档
  - 禁止修改 `main` 分支
  - 发现任何数据隔离异常，立即停止

## 三、Task A：数据审计与理论纠错上限（最高优先级，先不启动 MLLM）

- **A1 数据审计**：folds_5shot_cache 完整性、4 折 LOSO 正确性、5 种子完整性、每类 5-shot 支持、
  source_id 泄漏、129 类映射一致性、重复图像/来源、Y 源混入、外层测试是否参与超参选择；记录所有文件 SHA256；
  特别检查历史脚本是否存在无条件读取测试集的代码；所有评估脚本必须默认关闭测试集访问。
- **A2 Top-K 召回**：Top-1/3/5/10 召回，分 Fold / Seed / Source / Head-Med-Tail / 总体 Macro 平均。
- **A3 Oracle 理论上限**：Top-5 / Top-10 Oracle Top-1 与 Macro-F1；重点计算**低置信度子集**的 Top-5 Oracle Macro-F1；
  区分内层开发集与外层测试集。
- **A4 置信度覆盖分析**：`margin = p1 − p2`；不同 δ 下的样本数、错误覆盖率、Top-5 Recall、Oracle Macro-F1；
  路由比例 10% / 20% / 30% / 40%。

**GATE X3-0**：若低置信度子集 Top-5 Oracle 相对 C3 的理论增益 < +2 pp，暂不进入完整 MLLM 实验，
先检查 Top-10；若 Top-10 仍无空间，暂停该重排序路线。

## 四、Task B：部署 Qwen2.5-VL-7B（备用 InternVL3-8B，本轮只部署 Qwen）

- 原生 Transformers；先 BF16；若六图输入超 22GB 或 OOM，依次降视觉 token → 8-bit → 4-bit
- 记录：加载显存、峰值显存、单次延迟、P50/P95/P99、实际视觉 token 数、连续推理稳定性、OOM
- 多图输入：6 张独立图（Query + Candidate A–E），候选图必须来自支持集，禁止用查询图充当范例；
  主实验不使用 Contact Sheet（留作后续消融）
- Prompt：只回答哪个候选与 Query 最匹配；**禁止**提供汉字名/Unicode/释读/类别频次/C3 Top-1/概率/排名；
  候选编号随机化；输出仅允许 `A/B/C/D/E/F`（F = 均不匹配或证据不足，回退 C3）；
  先检查 A–F 是否为单 Token

## 五、Task C：MLLM 多图视觉比较 Pilot（本轮最重要）

- 实验组：B0 = C3 原始；M1 = Top-5 + 全量 MLLM；M2 = Top-5 + 低置信度 MLLM；
  M3 = DINOv2 特征相似度重排序；M4 = 随机候选；M5 = 图像消融/打乱；O1 = Top-5 Oracle
- 排列一致性：≥200 查询 × 5 种排列，目标 `P_inv ≥ 0.90`；若总是偏好某位置则直接判失败
- 视觉证据消融：正常六图 / 去 Query / 去候选图 / 打乱候选-编号对应 / 仅文字 Prompt
- 范例数量消融：V1 = 每类 1 张 Medoid（主实验）；V2 = 2 张；V3 = 5 张（小规模诊断）

## 六、Task D：M2 置信度路由

`m(x) = p1 − p2`；`m ≥ δ` 用 C3；`m < δ` 调 MLLM。内层验证集完成 Temperature Scaling；
预注册 10%/20%/30%/40% 四档，主推 20%–30%；报告触发率、Macro-F1、Top-1、Tail、平均延迟、P95/P99、单样本成本。

## 七、硬门控

- **GATE X3-1 工程**：六图稳定、峰值 <22GB、有效输出率 ≥99%、排列一致性 ≥0.90、连续推理无系统性崩溃
- **GATE X3-2 视觉比较能力**：MLLM 候选条件准确率必须超过 DINOv2 相似度基线（建议 ≥ +3 pp）；
  配对 Source-ID Cluster Bootstrap CI 支持正向；图像消融证明视觉贡献
- **GATE X3-3 最终方法**：基线 C3 Macro-F1 0.6014 / Top-1 0.6686 / ECE 0.152；
  Macro-F1 ≥ +2.0 pp、CI 下界 >0、Top-1 降幅 ≤0.5 pp、Tail 降幅 ≤1.0 pp、高置信度保持 C3、M2 调用率 ≤30%

## 八、本轮明确禁止

1. Qwen LoRA 全量微调；2. 外部 API；3. 访问 Y 源；4. 访问 val_agent；5. 访问 test_frozen；
6. 用外层测试标签调 Prompt；7. 用外层测试标签选 Medoid；8. 据测试结果选最佳 Fold/Seed；
9. 只报 Top-1 忽略 Macro-F1；10. 删除负结果或失败实验。

## 九、归档结构

```
exp_009a/
├── SPEC.md  ├── configs/
├── audit/{data_contract.json, fold_manifest.csv, sha256_manifest.txt}
├── metrics/{topk_recall.json, oracle_upper_bound.json, confidence_coverage.json}
├── pilot/{predictions.csv, permutation.json, ablation.json, latency_vram.json}
├── logs/  ├── checkpoints/  └── REPORT.md
```
必须保留原始预测数组，所有统计指标可从原始预测复算。

## 十、执行顺序

Task A → 报告 → GATE X3-0 判断 → Task B（部署+工程冒烟）→ Task C（排列测试/消融/DINO 对照）
→ Task D（仅在前置门控通过后）→ 本轮不自动开箱外层完整测试。

**最终原则**：不允许为了让 MLLM 成为论文创新点而人为制造正结果；任何门控失败都必须保留并如实报告。
