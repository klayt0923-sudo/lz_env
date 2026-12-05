# E11-1 Pilot —— 就绪状态与阻塞项（如实记录）

> 状态：**A1 完成（真实实测）；E11-1 真实数据 pilot 未启动**，原因见 §2。
> 本文件不包含任何编造的实验结果。已存在的 `episodes.jsonl` / `metrics.json` 若带
> `SYNTHETIC_ONLY` 标记，**仅为链路验证，不得引用**。
> 冻结规格：`v3.1.4` 六份文件零改动；零训练；零封存区访问。

---

## 1. A1 工具成本剖面（**已完成，真实实测**）

设备：AutoDL RTX 3090，纯 CPU 计时，输入尺寸与真实一致（224×224 uint8 图 / 256×768 patch 特征）。

| 动作 | `T_tools` P50 | 说明 |
|---|---:|---|
| `ACT-RETRIEVE` | **0.0057 ms** | 列表索引 + 哈希 |
| `ACT-LOCAL` | **10.4718 ms** | 互近邻匹配 1.26 ms + 完整卡片（3 图）9.21 ms + 去重 0.008 ms |
| `ACT-VERIFY` | **0.0065 ms** | 三路冲突（余弦 + 秩差 + z 差） |
| `ACT-STOP` | **0.0003 ms** | 终态路由 |
| **合计 / 次调用** | **10.484 ms** | = 一次 Qwen 调用的 **0.63%** |

**A1 的核心发现（已修复）**

首次实测 `ACT-LOCAL` = **500.1 ms**，几乎全部来自 `chamfer_r_pos`：
它对 256×256 = 65,536 个位置做 Python 双层循环 × 5 张支撑图 → 32.8 万次 `np.exp`。
改为**预计算 (256,256) 位置权重矩阵并缓存**后降到 **9.21 ms**（**提速 ~54×**），
向量化前后数值完全一致（`abs diff = 0.0`，已单测）。

> 若未做 A1，每张卡 500 ms × 每查询最多 6 张 = **3 s/查询**，与一次 Qwen 解码同量级，
> 会直接污染成本结论 —— 这正是把 A1 定为前置的原因。

**含工具成本后的预算档（@64 token）**

| 档 | 纯模型 CU | **含工具 CU** | 含工具墙钟 |
|---|---:|---:|---:|
| K1 | 1,005 | **1,012** | 1,666.1 ms |
| K2 | 2,010 | 2,023 | 3,332.2 ms |
| K3 | 3,015 | 3,035 | 4,998.3 ms |
| K4 | 4,021 | 4,046 | 6,664.4 ms |
| K6 | 6,031 | 6,069 | 9,996.6 ms |

> **结论**：Agent 的成本 **99.37% 是 Qwen 解码**，工具链可以忽略。
> 因此任何"降低工具开销"的优化都不会改变成本结论；要降本只能减调用数或减解码长度。

---

## 2. E11-1 为何尚未启动（4 项硬阻塞）

| # | 阻塞 | 影响 | 需要的动作 | 预计成本 |
|---|---|---|---|---|
| **B1** | **候选集无逐候选分数**：`exp012_predictions.npz` 只有 A0–A4 的**单一预测标签**，没有 CV-A1 的 118 维分数 → 无法构造规格要求的 `CV-A1 Top-5` | 只能用 C3 的 `p` 矩阵当候选集（**已披露偏置**） | 或在 lab-3090 上从 CV-A1 checkpoint 重算分数 | 1 人时可 + 10 min GPU |
| **B2** | **类别字符缺失**：`cc_core_118_contract.json` 只存了 `columns`，没有 `class_id → char` 的实数据 | text-only 臂无法有意义（模型只看到 ID 与概率，只能复读 argmax） | 从 HUST-OBC 标签文件导出 118 字符表 | 5 min |
| **B3** | **图像与 patch 特征不在 GPU 机**：AutoDL 上没有 HUST-OBC dev 图与 `dinov2_patches.npy`（3.6 GB） | visual 臂（真正的实验）无法构造证据卡 | 在 lab-3090 上按采样查询切片导出**子集**（约 1.0 GB patch + 约 0.2 GB 图）再传 AutoDL | 导出 5 min + 传输 3 min |
| **B4** | **支持集映射未文档化**：`folds_5shot_cache.json` 的 `sup` 是 **630 个扁平 id**（126×5），类→5 张支撑的排序约定只在 `exp_008` 的生成脚本里 | 卡片可能配错支撑图 → 证据无效 | 读 `exp_008_crosscarrier_fewshot_baselines` 生成脚本，把约定写进 `spec/` 之外的说明文件 | 15 min |

**结论**：这 4 项都不是"再想想"能解决的，必须从 lab-3090 取出具体产物。
在 B1–B4 解决前跑出来的任何"准确率"都不可信，故**不跑**。

---

## 3. 已经跑通的（可复用）

`preflight/run_e11_1_pilot.py` 已实现并在真机验证（**synthetic 20 条**，仅验链路）：

- 加载冻结 Qwen（`Qwen2_5_VLForConditionalGeneration`，fp16，`eval`，`local_files_only`）
- 构造 prompt（text / visual 两种，visual 可挂 3×k 张卡片 PNG）
- `generate(max_new_tokens=64, do_sample=False)` → 严格 JSON 解析（4 种错误码：`NO_JSON` / `BAD_JSON` / `BAD_CHOICE_TYPE` / `CHOICE_OUT_OF_RANGE`）
- 解析失败 **不丢样本**：回落候选 #1 并记 `fallback_cv=true`
- 指标：`accuracy` / `baseline_accuracy` / `delta_pp` / `rescued` / `damaged` / `fallback_rate` /
  `n_model_calls` / `total_wall_ms` / `cu_total` / `cu_per_query` / **`pp_per_1000CU`** /
  **`cost_per_rescue_ms`** / `risk_coverage`（50 点）/ **`pareto_point`** / `per_fold`
- 产物：`episodes.jsonl`、`metrics.json`、`summary.txt`；synthetic 额外写 `SYNTHETIC_ONLY` 且
  `metrics.is_synthetic=true`，**不可能被误当结果**

**synthetic 20 条自检结果**（不是科学结论）：`accuracy=0.25`、`baseline=0.25`、`delta=0.0 pp`、
`CU/query=396.7`（text 模式无图像，prefill 更省）—— 全部符合随机候选的预期，说明链路无偏置。

---

## 4. 解除阻塞后的执行顺序（一条命令一步）

```bash
# B3/B4：在 lab-3090 上导出子集（1.0 GB patch + 0.2 GB 图 + index.jsonl）
python data/export_e11_1_bundle.py --n 2000 --seed 42 --out /tmp/e11_1_bundle.tar.gz
# 传 AutoDL
scp /tmp/e11_1_bundle.tar.gz root@<autodl>:/root/autodl-tmp/data/
# 解包
tar xzf /root/autodl-tmp/data/e11_1_bundle.tar.gz -C /root/autodl-tmp/data/e11_1

# 先小批验证（20 条，约 40 s）
python exp_017_agent/preflight/run_e11_1_pilot.py --mode visual \
  --bundle /root/autodl-tmp/data/e11_1/index.jsonl --n 20

# 全量 pilot（2,000 条，K1 约 57 min）
python exp_017_agent/preflight/run_e11_1_pilot.py --mode visual \
  --bundle /root/autodl-tmp/data/e11_1/index.jsonl --n 2000
```

> 预估 GPU 时间（2,000 查询 @64 token，含工具）：
> K1 ≈ 57 min｜K2 ≈ 111 min｜K3 ≈ 167 min｜K4 ≈ 222 min。
> 受预算限制，建议 **K1 全 2,000 + K2/K3 各 300 子样本** 的混合设计（合计约 2.1 h ≈ ¥3.3）。

---

## 5. 合规

| 项 | 状态 |
|---|---|
| 训练 / LoRA / QLoRA / 微调 | **0** |
| 全量 9,331 推理 | **0**（仅 synthetic 20 条） |
| 阈值搜索 / Prompt 调优 | **0** |
| 封存区（`val_agent` / `Y` / `test_frozen`） | **零访问** |
| 冻结 `v3.1.4` 规格改动 | **0**（`git diff` 为空） |
| 冻结 Qwen 权重 | SHA256 与上游一致（见 `AUTODL_SETUP.md` §2.1） |
