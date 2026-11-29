# REPORT — exp_009b

> 分支：`exp/009a-c3-guided-mllm-pilot` 之后新建 `exp/009b-...`（见 Git 记录）｜执行：lab-3090 GPU1 / 纯 CPU 分析
> 数据隔离：`Y` 源 / `val_agent` / `test_frozen` **全程零访问**

---

## 阶段 1：Task A-R（协议修复与基线冻结）— 已完成

### A-R1：严格支持集审计（`scripts/validate_5shot_support.py`）

**结论：冻结的 5-shot 支持集不满足严格协议**（脚本按规则显式失败，返回码 2，**未做任何重采样**）。

| 折 | 查询数 | 支持数 | 满 5-shot 类数 | 缺失类 | group 交叠 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| X | 2,810 | 630 | **126 / 129** | **3** | 0 | ❌ |
| G | 2,451 | 645 | 129 / 129 | 0 | 0 | ✅ |
| H | 3,456 | 605 | **121 / 129** | **8** | 0 | ❌ |
| L | 896 | 645 | 129 / 129 | 0 | 0 | ✅ |

- 缺失根因：`exp_008` 采样器在某类"独立 `group_id` < 5"时**静默跳过**；exp_007 已证明 443 张跨源近重复，
  剔除后 X/H 折各有类别凑不满 5 个独立组。
- 审计明细：`audit/support_validation.json`（含每折每类的 `n_support` / `n_groups` / `pool_groups`）。
- **遵守"不重采样、不修改冻结支持集"**：仅审计，不做修改。

### A-R2：冻结 `CC_core = 118 类`

- 产出 `audit/CC_core_118_manifest.csv`：118 类 + 每类四折支持数/独立组数 + `in_CC_core` 标记；
  被排除的 **11 个类**逐条写明 `exclusion_reason = insufficient_support_in:<fold>`。
- 每折查询数：X 2,810 / G 2,451 / H 3,456 / L 896（`audit/fold_query_counts.json`）。
- 129 类结果保留为历史协议；**118 类为正式主实验协议**。

### A-R3：基线重新核验（从原始预测数组重算）

| 口径 | Top-1 | Macro-F1 | ECE | Top-5 Recall |
|---|---:|---:|---:|---:|
| **四折 OOF 合并（正式）** | **0.7161** | **0.7133** | 0.5253 | **0.8874** |
| 与 GPT 冻结值 | 0.7161 ✅ | 0.7133 ✅ | —（新增） | 0.8874 ✅ |

**逐折**

| 折 | 查询 | Top-1 | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| X | 2,728 | 0.6884 | 0.6413 | 0.4948 |
| G | 2,426 | 0.7424 | 0.6691 | 0.5289 |
| H | 3,289 | 0.7555 | **0.7559** | 0.5719 |
| L | 888 | 0.5833 | 0.5448 | 0.4367 |

**Head/Med/Tail**（按 HUST 频次三分位，40/39/39 类）

| 桶 | 查询 | Top-1 | Macro-F1 |
|---|---:|---:|---:|
| Head | 4,891 | 0.6776 | 0.7146 |
| Medium | 2,814 | **0.7697** | **0.7300** |
| Tail | 1,626 | 0.7392 | 0.6953 |

**Seed 口径说明（重要）**：`folds_5shot_cache.json` 是 exp_008 的产物，**每折只保留了 1 套支持集**
（每次 `K==5` 时写回，最终只留下最后一个种子的索引）。因此"5 seeds × 4 folds"的聚合**在既有冻结产物上无法重建**；
正式基线定义为「单套冻结支持集 × 4 折 OOF 合并」。若后续需要 5-seed 版本，必须重新采样并在协议中显式标注为"新版"。

### A-R4：显著性统计框架

- 已实现 `boot_delta()`：配对 **Group-Cluster Bootstrap**（默认 2,000 次），以 `group_id` 为重采样簇；
- 自检（C3 vs C3）通过，Δ≈0（`metrics/bootstrap_selftest.json`）；
- 后续所有 MLLM vs C3 的比较一律用同一函数、同一簇结构、同一批样本。

### 产物

```
exp_009b/
├── SPEC.md
├── audit/support_validation.json          A-R1 审计（含每折每类支持/组数）
├── audit/CC_core_118_manifest.csv         A-R2 118 类冻结清单
├── audit/baseline_recomputed.json         A-R3 基线（OOF + 分折 + 桶 + 来源）
├── audit/fold_query_counts.json
├── audit/sha256_manifest.txt
├── pilot/c3_oof_predictions.npz           ★ 原始概率/预测数组（可复算任意指标）
└── metrics/bootstrap_selftest.json        A-R4 框架自检
```

---

## 阶段 2：Task B — Qwen2.5-VL-7B 部署（进行中）

| 项 | 状态 |
|---|---|
| 模型权重 | 正在从 hf-mirror 下载 `Qwen/Qwen2.5-VL-7B-Instruct`（目标 `~/data/LZ/models/Qwen2.5-VL-7B-Instruct`，约 15.5 GB；下载中） |
| 推理框架 | 原生 Transformers + SDPA + BF16 + batch=1（未使用 vLLM） |
| 环境隔离 | 复用 `lz_env`（不升级 torch）；`HF_HUB_OFFLINE=1` 使用本地权重 |
| 脚本 | `scripts/run_exp009b_qwen7b.py`（`--mode tokenize|loadtest|smoke|perm|ablation`） |
| 待办 | 下载完成后按 R1 224 → R2 336 → R3 448 测显存/延迟；再跑 20 样本冒烟 → 200×5 排列 → 消融 |

**说明**：本轮不承诺一定跑完 Task C/D——若 7B 在六图设定下显存或延迟不可接受，会**如实报告并停在 Task B**，
不会为了"跑满流程"而降级为不公平的设置。

---

## 当前结论

1. **协议缺陷已查清并冻结处置**：CC_core = 118 类，11 类因支持不足被排除（证据在 `support_validation.json`）。
2. **基线可复现**：Top-1 0.7161 / Macro-F1 0.7133 / Top-5 0.8874，与主控冻结值完全一致。
3. **ECE 0.5253 偏高**：线性探针在 118 类受限 softmax 下明显过自信——这会直接影响 Task F 的 margin 路由阈值，
   必须在路由实验前做温度标定（仅在**内层**数据上拟合）。
4. **5-seed 聚合不可重建**：这是 exp_008 产物本身的限制，已如实上报，不通过重采样掩盖。
