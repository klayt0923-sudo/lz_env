# RECEIPT — exp_003_complementary_evidence_probes

> 机器：lab-3090 **GPU1 单卡**（RTX 3090 24 GB，`CUDA_VISIBLE_DEVICES=1`）；GPU0 全程为他人任务，未触碰
> 环境：conda `lz_env`（torch 2.5.1+cu121 / timm 1.0.11 / transformers 4.50.3 / matplotlib 新装）
> 数据：`Jiandu-254 v1.0`（解压态 SHA256 `0a03b482…48178` 校验通过）；复用 exp_002 零交叠 `splits/` 与冻结缓存
> 封存：`agent_train`(2,621) / `val_agent`(3,056) / `test_frozen`(5,919) **全程零访问**（代码只对 `train_backbone / train_policy / val_model` 及其派生子集建 Dataset）
> `val_rank_eval`(1,581) 全程按 **Development Evaluation Set** 使用（本轮机制筛选与互补性测算，不宣称为未观测确认集）
> 未执行任何 shutdown / reboot；峰值显存 < 7 GB（红线 22 GB）

## 0. 门控总表

| 门 | 判定 | 依据（一句话） |
|---|---|---|
| **GATE A**（Stage 1 无训练范例局部匹配） | ❌ **不通过** | P0–P3 **全部 α\*=0**（1-SE 规则），净纠错 0；`RecoverablePairAcc` 0.39–0.44 < 0.50；`+Shuffle` 与不加完全相同 |
| **GATE B**（Stage 2 336px 高密 Patch） | ❌ **不通过** | `HR2-336` vs `HR2-Control-224`：Top-1 **−0.50 pp**、Macro-F1 **−0.07 pp**（要求 ≥ +0.5 pp） |
| **GATE C**（Stage 3 Structure View） | ✅ **通过** | 6 组保守概率融合（g 只在 `val_rank_tune` 选）**全部 W→C > C→W**（净 +6 ~ +12）；`S3` 尾部 F1 0.7109 为全体最高 |
| **Stage 4 摸底** | ⚠️ 负结果 + 1 项环境缺件 | 无网格仍 100% 常量坍缩（**模型问题，非协议**）；单 Token 判别 **736.6 ms**、三选一 **0.32 = 随机**；LoRA 因缺 `peft` **优雅跳过** |
| **Stage 5 HUST 深审** | ✅ 完成 | 5 个官方来源（X/G/H/L/Y）、1,115 个跨源共享类、142 共同字 / **130 类双域 ≥10**、跨库重复 **0** |

**一句话结论**：**单条证据路径都不足以超越冻结基线，但"多工具互补"被证明真实存在** —— 6 个工具的 Oracle 上界 **86.21%**（B0 80.83%，**+5.38 pp**），且最简单的 `HR2-336 + B0` 概率融合就把 Macro-F1 从 72.45% 推到 **74.17%（+1.72 pp）**、净纠错 **+10**。这为 Phase 3 的"选择器/Agent"给出了明确的**存在性证据与上界**。

---

## 1. 零泄漏与恒等式

| 项 | 结果 |
|---|---|
| 封存分区访问 | `agent_train` / `val_agent` / `test_frozen` **零访问**（Dataset 层对 `val_agent` 直接抛 `SealedSplitError`） |
| `val_rank_eval` 定位 | Development Evaluation Set（1,581 张 / 181 简） |
| 桶 F1 恒等式误差 | 全部变体 **≤ 2.22e-16**（红线 1e-10） |
| 训练集 | 仅 `train_backbone`（37,182 张）；所有微调均从 `A0_80_full_s42/best_val_macro_f1.pt` 初始化 |

---

## 2. Stage 0：旧比较器短路归因

| 变体 | PairOracleAcc | RecoverablePairAcc | DeployableRescueRate | Top-1 | Macro-F1 | W→C | C→W |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1 Global-only（删 f_uv） | 0.4290 | 0.4057 | 0.0297 | 0.8115 | 0.7311 | 9 | 4 |
| D2 Local-only（删 z） | 0.4158 | 0.4000 | 0.0297 | 0.8121 | 0.7314 | 9 | 3 |
| D3 Patch Shuffle | 0.4125 | 0.3600 | 0.0330 | 0.8128 | 0.7305 | 10 | 3 |
| D4 Mask Top-20%（高注意） | 0.4125 | 0.3600 | 0.0330 | 0.8128 | 0.7305 | 10 | 3 |
| D4 Mask Random-20% | 0.4125 | 0.3600 | 0.0330 | 0.8128 | 0.7302 | 10 | 3 |
| B1（参照，α=0.5） | — | — | 0.0330 | 0.8128 | 0.7305 | 10 | 3 |

**三个决定性事实**：
1. **D1 ≈ D2**：删掉全局 `z` 与删掉局部分支，决定性二选一准确率都在 **0.42**（≈ 随机）→ 失败**不是**"全局 z 短路"；
2. **D3 ≡ B1**：把 256 个 patch 的空间顺序**完全打乱**，指标一位小数都不动 → 旧比较器**根本没用空间结构**；
3. **D4 ≡ D3**：遮蔽注意力 Top-20% 与随机 20% **效果完全一样** → 它对 patch 内容也不敏感。

→ 旧架构的有效信息只来自 `z` 与类对先验（且仍近随机），这与 exp_002 的 `acc_wrong=0.4125` 完全一致。

---

## 3. Stage 1：无训练真实 Medoid 范例匹配（GATE A）

范例库：`train_backbone` 每类 KMeans(M=3) 取**真实 medoid** → 762 张（z 提取 49 s，patch 提取 4 s，296 MB）。

| 变体 | α\*（5 折 source_id CV + 1-SE） | Top-1 | Macro-F1 | W→C | C→W | 净修正 |
|---|---:|---:|---:|---:|---:|---:|
| A1-P0 全局 Medoid 原型 | **0.0** | 0.8083 | 0.7240 | 0 | 0 | 0 |
| A1-P1 同坐标 patch 余弦 | **0.0** | 0.8083 | 0.7240 | 0 | 0 | 0 |
| A1-P2 3×3 Chamfer | **0.0** | 0.8083 | 0.7240 | 0 | 0 | 0 |
| A1-P3 双向软匹配+候选对比 | **0.0** | 0.8083 | 0.7240 | 0 | 0 | 0 |
| A1-P3-Shuffle | **0.0** | 0.8083 | 0.7240 | 0 | 0 | 0 |

**CV 曲线（P3）**：α = 0 → 1 时 Macro-F1 **0.6532 → 0.6569（+0.37 pp 单调升）**，但折间 SE ≈ 0.4 pp → 1-SE 规则正确地锁 α=0。
→ 局部范例匹配**有微弱信号趋势，但完全埋在噪声里**；`+Shuffle` 不动再次印证无空间依赖。

---

## 4. Stage 2/3：336px 与 Structure View（`val_rank_eval` 1,581 张）

| 变体 | 输入 | Top-1 | Macro-F1 | Head | Med | Tail | 5 档分辨率 Top-1（<64/64-96/96-160/160-256/>256） |
|---|---|---:|---:|---:|---:|---:|---|
| **B0 / HR0** | 224 RGB（冻结基线） | 0.8083 | 0.7245 | 0.8448 | 0.7796 | 0.6791 | 0.7047 / 0.7500 / 0.8543 / 0.7730 / 0.7778 |
| HR1 | 336 RGB **直推**（不训） | 0.8039 | 0.7133 | 0.8395 | 0.7458 | 0.6820 | 0.7114 / 0.7472 / 0.8445 / 0.7872 / 0.7778 |
| **HR2-Control-224** | 224 RGB 微调 5 ep | 0.8083 | **0.7294** | 0.8472 | 0.7820 | 0.6858 | 0.6980 / 0.7528 / 0.8521 / 0.7872 / 0.7778 |
| **HR2-336** | 336 RGB 微调 5 ep | 0.8033 | 0.7287 | 0.8333 | 0.7608 | 0.6994 | 0.6779 / 0.7361 / **0.8576** / 0.7518 / **0.8333** |
| S1 | 224 灰度 `repeat(gray,3)` 5 ep | **0.8134** | **0.7363** | 0.8482 | 0.7698 | 0.7055 | 0.7248 / 0.7639 / 0.8565 / 0.7589 / 0.7778 |
| S2 | 224 结构视图 + 残差 1×1 Adapter 5 ep | 0.8039 | 0.7136 | 0.8478 | 0.7627 | 0.6709 | 0.7047 / 0.7500 / 0.8467 / 0.7730 / 0.7778 |
| S3 | 224 RGB + 稀疏结构视图（p=0.15） | 0.8058 | 0.7347 | 0.8489 | 0.7572 | **0.7109** | 0.6980 / 0.7667 / 0.8499 / 0.7376 / 0.7778 |

**GATE B 判读**：`HR2-336` 相对 `HR2-Control-224` **Top-1 −0.50 pp、Macro-F1 −0.07 pp** → 未达 ≥+0.5 pp。
但 336 的收益是**结构性**的：在 `96–160`（+0.55 pp）与 `>256`（+5.55 pp）两档明显更好，在 `<64`（−2.0 pp）与 `160–256`（−3.5 pp）更差 —— 高密 patch 只对**大分辨率图**有收益，对低清小字反而因 token 增多而稀释。
**成本**：336 训练 32.7 min vs 224 14.5 min（**2.26×**），推理显存 0.5→0.9 GB，单图延迟 6.9→14.5 ms（$C_H \approx 2.1\times$）。

**GATE C 判读（保守概率融合，g 只在 `val_rank_tune` 选）**：

| 与 B0 融合的伙伴 | g\* | Top-1 | Macro-F1 | W→C | C→W | 净修正 | GATE C |
|---|---:|---:|---:|---:|---:|---:|---|
| HR1（336 直推） | 0.5 | 0.8140 | 0.7260 | 27 | 18 | **+9** | ✅ |
| **HR2-336** | 0.5 | 0.8147 | **0.7417** | 29 | 19 | **+10** | ✅ |
| **HR2-Control-224** | 0.5 | **0.8159** | 0.7375 | 21 | 9 | **+12** | ✅ |
| **S1（灰度）** | 0.3 | 0.8134 | 0.7300 | 14 | 6 | **+8** | ✅ |
| S2（结构视图） | 0.5 | 0.8121 | 0.7219 | 22 | 16 | +6 | ✅ |
| **S3（RGB+结构）** | 0.5 | 0.8134 | 0.7337 | 22 | 14 | **+8** | ✅ |

→ **6/6 融合均 W→C > C→W，GATE C 通过**；最强单点是 `HR2-336` 融合：**Macro-F1 72.45 → 74.17（+1.72 pp）**、Top-1 80.83 → 81.47、净纠错 +10。
⚠️ 多数 g\* 落在 0.5 的网格上界，说明最优权重可能更大；下轮需把 g 网格扩到 [0, 1] 并做 source-group 稳定性检验。

### 4.1 Tool Oracle 互补矩阵（`val_rank_eval`）

| 工具 | Top-1 |
|---|---:|
| HR1 / HR2-336 / HR2-Control-224 / S1 / S2 / S3 | 0.8039 / 0.8033 / 0.8083 / 0.8134 / 0.8039 / 0.8058 |
| 事后 Oracle 并集（6 工具） | **0.8621** |

**Oracle 上界比最好的单工具高 +4.87 pp、比 B0 高 +5.38 pp** → 工具之间存在**真实的互补错例**（错误 Jaccard 0.70–0.76），这为 Phase 3 的训练"选择器/仲裁器"提供了正面依据：**收益空间在"选对工具"，不在"单个工具更强"**。

---

## 5. Stage 4：Qwen2.5-VL-3B 微探针（零新权重下载）

| 子项 | 结果 |
|---|---|
| **A. 无网格 20 组** | V2（2×2 无网格）：20/20 全是 `stroke_count_diff`，**种类数 1**；V3（1×2 原生高分辨）：19/20 同类型，种类数 1 → **常量坍缩是模型行为，不是网格协议** |
| **B. 单 Token 三选一** | 100 例、**单次 forward 读 A/B/C 的 logit**（token id 32/33/34）：**延迟 736.6 ms 均值（p50 735 ms，对比之前自回归 3.62 s 快 4.9×）**，**零样本三选一准确率 0.32**（随机 0.333）→ 与随机无异；排列一致性因样本全部预测同一 token 而未构成有效测量（如实记录） |
| **C. 200-step LoRA** | `ModuleNotFoundError: No module named 'peft'` → 按 SPEC **记录诊断并优雅跳过**（未装包、未阻塞主线）；服务器显存/环境其余项正常 |

**结论**：3B 级 MLLM 不具备"单 token 候选仲裁"能力（0.32 ≈ 随机）；若要保留 MLLM 专家，必须走 **LoRA 微调**，而当前环境缺 `peft`，需在下一轮先补齐依赖再评估。

---

## 6. Stage 5：HUST-OBC 深度审计（纯 CPU）

`Source.txt` 官方说明：**文件名首字母 = 数据来源**。

| 来源 | 含义 | 样本数 | 类数 |
|---|---|---:|---:|
| X | 新编甲骨文合集 | 13,266 | 903 |
| G | 国学大师 | 12,114 | 1,013 |
| H | HWOBC | 23,979 | 827 |
| L | 甲骨文六位数字码 | 7,479 | 856 |
| Y | 殷契文渊 | 1,304 | 861 |

- **跨源共享类 1,115 个 → 可按 source 做 Group Split**（同一字跨源时整字归入单一 fold）
  ⚠️ 修正 exp_001c 的结论：那次判定"无来源前缀"是正则写窄所致，本次以官方文档为准
- 与 Jiandu-254：**142 个共同字，其中 130 个两域均 ≥10 张**（`hust_jiandu_142_audit.csv`）
- 跨库重复：300 HUST × 5,000 Jiandu 抽样 → **SHA256 精确重复 0、dHash 汉明 ≤4 近重复 0**
- 元数据文件 8 个（含 `Source.txt` / `README.md` / 两套 `ID_to_chinese.json`）

---

## 7. 产物

- `experiments/exp_003_complementary_evidence_probes/`
  `SPEC.md`、`RECEIPT.md`
  `results/stage0_shortcut.json`、`stage1_a1.json`、`stage23_final.json`、`stage23_hr_struct.json`、
  `tool_oracle.json`、`stage4_vlm_micro.json`、`stage5_hust_deep.json`、`hust_jiandu_142_audit.csv`、
  **`exemplar_match_viz.png`（276 KB，query / 最佳 medoid / patch 残差热图 6 组）**
- 服务器保留（未入库）：`bank/exemplar_bank.pt`（296 MB）、`results/logits_*.npz`（15 个）、`checkpoints/exp_003/*`
- 新增代码：`models/exemplar_local_matcher.py`、`models/structure_adapter.py`、
  `scripts/diag_exp002_shortcut.py`、`scripts/run_probe_a1_matching.py`、`scripts/run_probe_a2_and_struct.py`、
  `scripts/run_probe_m2_vlm_micro.py`、`scripts/merge_exp003_metrics.py`、`scripts/eval_variants_on_tune.py`、
  `scripts/viz_exemplar_match.py`、`data/audit_hust_obc_deep.py`、`scripts/run_exp003_lab3090.sh`
- 分支 `exp/003-complementary-evidence-probes`（已推送）

## 8. 途中修掉的问题（如实记录）

1. `Index.rows("val_rank_eval")` 不存在 —— 派生分区需从 exp_002 `splits/rows_*.csv` 读取并回填 `width/height/freq`
2. `ViewNet` 包装导致 ckpt 键层级变成 `backbone.backbone.*` —— 改为分别存/载 `backbone` 与 `adapter`
3. Sauvola 积分图输出 **223×223**（少 1 像素）→ S2/S3 崩溃；改为标准积分图取窗，输出严格 H×W
4. Stage 0 `rerank_metrics` / 随机 mask 的 CPU-GPU 设备与 generator 冲突（3 处）
5. Stage 4 早期版本把 `sample_id` 当路径 `Image.open` → FileNotFoundError
6. `matplotlib` 未装导致可视化失败 → 已安装并出图
7. `peft` 缺失 → LoRA 冒烟按预案跳过（未强装，避免污染环境）

## 9. 建议（下一轮）

1. **Phase 3 的正确落点被本轮锁定了**：单工具无望（GATE A/B 均不过），但 **Oracle 上界 86.21%（+5.38 pp）** 与 6/6 融合净纠错为正，说明该做的是**训练一个选择器/仲裁器**，而不是继续堆单个视觉工具。
2. 融合权重 `g` 网格扩到 `[0, 1]` 并做 **5 折 source-group** 稳定性检验（本轮多数 g\* 撞 0.5 上界）。
3. `336px` 只在 `≥96×96` 的原图上有效 —— 建议下一轮做 **分辨率自适应路由**（低清走 224、高清走 336），而不是全局换分辨率。
4. Structure View 的**尾部增益**（S3 Tail-F1 0.7109，全场最高）值得单独做"尾部专家"，其价值可能被 Macro-F1 平均掩盖。
5. MLLM 路线：先补 `peft` + 4-bit，再论 3B LoRA 是否值得；单 token 零样本仲裁已被本轮证伪（0.32）。
6. HUST-OBC 已有 **5 源 + 1,115 跨源共享类 + 130 个双域≥10 的字**，跨载体实验的数据契约此刻可正式敲定。
