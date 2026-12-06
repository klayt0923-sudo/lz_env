# exp_018 Phase 1 —— 开卡前准备与一键启动（READY_FOR_GPU_PHASE1）

> 状态：**READY_FOR_GPU_PHASE1**（当前 AutoDL 为无卡模式；所有 CPU 准备与 dry-run 已完成，零 bug）
> 约束：未改动 `exp_017` 与冻结 `v3.1.4`；零访问 `val_agent` / `HUST-OBC Y` / `test_frozen`。

---

## 1. 真实 CV-A1 margin（已重算，替换 C3 代理）

来源：`lab-3090` 纯 CPU 复刻 `eval_exp012.py` 的 A1 分支（`components.npz` + `local_ms_single_s42.npy`，
4 折各训一次 MLP，seed42）。校验：**top1 = 0.79938、macro_F1 = 0.794501**，与历史完全一致 ✅

产物：`cva1_margin.npz`（`scores 9331×5` / `pred` / `margin` / `fold` / `top5`）。

### 路由表（真实 CV-A1 margin）

| 难例比例 | margin 阈值 | 难例 n | 简单集 acc | 难例集 acc | 难例 R@5 | **路由精度** | 可救回 n | 理论上限 | 增益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | 0.646 | 934 | 0.8491 | 0.3522 | 0.6927 | **0.648** | 318 | 0.8335 | +3.41 pp |
| 15% | 0.968 | 1400 | 0.8742 | 0.3757 | 0.6836 | **0.624** | 431 | 0.8456 | +4.62 pp |
| **20%** | **1.301** | 1867 | 0.8956 | 0.4146 | 0.6990 | 0.585 | 531 | **0.8563** | **+5.69 pp** |
| **30%** | **2.049** | 2800 | 0.9316 | 0.4911 | 0.7271 | 0.509 | 661 | **0.8702** | **+7.08 pp** |

- CV-A1 = 0.7994，错误 1,872；其中 **821（43.9%）** 真类仍在 Top-5 内 → 绝对上限 **0.8874**；
- 真实 margin 比 C3 代理的**路由精度高约 20 个百分点**（0.51–0.65 vs 0.43–0.49）；
- **建议单折训练用 30%**（0.8702 上限）；若算力紧则用 20%（0.8563）。

分折（CV-A1 acc / 可救回数 / margin p20）：G 0.8236 / 184 / 1.565｜H 0.8410 / 261 / 1.379｜
L 0.6903 / 102 / 0.942｜X 0.7632 / 274 / 1.164。

---

## 2. 卡片 v2（墨水掩码 + 8×8 区域）—— 空白率 71.05% → **0.00%**

| 版本 | 区域 | 匹配 | 输出 | token/图 | 双白率 | 平均查询墨水 |
|---|---|---|---:|---:|---:|---:|
| v1（exp_017） | 2×2 patch (28px) | 全 patch 互近邻 | 84 | 9 | **71.05%** | 0.0636 |
| **v2（exp_018）** | **8×8 patch (112px)** | **墨水掩码后互近邻** | 84 | **9** | **0.00%** | **0.3082** |

- 墨水掩码：patch 内 `ink < 2%` 视为背景，**互近邻只在双方都含墨的 patch 上匹配**；
- 200 题 × 5 候选 = **1,000 张卡**验证：`query_blank_rate = support_blank_rate = both_blank_rate = 0.0`，
  `degenerate_cards = 0`；
- 样卡：`cards_8x8_ink/`（5 张，含 query/support/overlay），已目检——**是真实字形+红十字，不再是白板**；
- **token 数不变（9/图）**，单卡只 +0.28 ms。

产物：`cards_v2.py`、`validate_cards_v2.py`、`cards_v2_validation.json`。

---

## 3. 遗留修复

| 项 | 状态 |
|---|---|
| **F-9**（未落盘模型原文） | ✅ 修复：`phase1_a_k1_v2.py` / `phase1_b_qlora.py` 均强制写 `raw_model_response` + `prompt_hash` |
| `h11` 依赖冲突 | ✅ `h11==0.14.0`（配 `httpcore 1.0.7`） |
| **`transformers` 被 peft 顶到 5.26.0** | ✅ 已回锁 **4.50.3**（与 `exp_017` 冻结环境一致） |
| `peft` / `datasets` 版本 | ✅ 回锁 `peft==0.14.0`、`datasets==3.2.0`（与 tf 4.50.3 / hub 0.36.2 兼容） |

最终依赖：`torch 2.5.1+cu124` / `transformers 4.50.3` / `accelerate 1.2.1` / `peft 0.14.0` /
`bitsandbytes 0.50.2` / `datasets 3.2.0` / `h11 0.14.0`；`bnb.nn.Linear4bit` 可用。

---

## 4. 两个可执行脚本（已上传 AutoDL 并完成 dry-run）

### 脚本 A —— K1 冻结基线（新版卡，约 6 min GPU）

```bash
export PYTHONPATH=/root/autodl-tmp/lz_env/experiments
export EXP017_MODEL_PATH=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
cd /root/autodl-tmp/lz_env/experiments/exp_018_routed_lora
python phase1_a_k1_v2.py --bundle /root/autodl-tmp/data/e11_1/e11_1_bundle --n 300
```
无卡自检（已跑通）：`--selftest` → `card_ok=true, card_q_ink=0.3329, prompt_sha256=4f70396d…`

### 脚本 B —— 单折 LOCO QLoRA（约 60–75 min GPU）

```bash
python phase1_b_qlora.py --bundle /root/autodl-tmp/data/e11_1/e11_1_bundle \
  --holdout X --epochs 3 --hard-frac 0.30 --outdir phase1_runs
# 文本消融：
python phase1_b_qlora.py --bundle ... --holdout X --text-only --outdir phase1_runs_text
```

**dry-run 结果（无卡，已通过）**

| 项 | visual | text-only |
|---|---|---|
| hard 阈值（30% 分位） | 2.0494 | 同 |
| 训练样本（G/H/L 难例） | **425** | 425 |
| 测试样本（X 难例） | **191** | 191 |
| 序列长度 | 419（含 15 图） | 231（纯文本） |
| **标签掩码正确性** | ✅ 监督 token 恰为 target JSON + eos（18 tok） | ✅ 同 |

`all_label_masks_ok = true`（两条臂）。

---

## 5. 开卡后建议的一键顺序（预计总 GPU ≈ 70–85 min ≈ ¥1.8–2.2）

1. `phase1_a_k1_v2.py --n 300` → **6 min**：新版卡 vs 旧白板卡的 K1 对比（这是"接口缺陷 vs 模型缺陷"的判据）
2. `phase1_b_qlora.py --holdout X`（visual）→ **60–75 min**：单折 QLoRA + 组合评测
3. 若余量允许：`--text-only` 消融同一折 → **+25 min**

**评测输出**：组合系统净涨点、Rescued/Damaged、难例集 Risk–Coverage、ABSTAIN 率。

---

## 6. 已知限制（须随报告披露）

1. **训练样本仅 425 条**（bundle 只有 2,000 题；30% 难例 × 3 折 ≈ 450）。若开卡后要更充分训练，
   需在 lab-3090 导一个 **9,331 全量** 的 bundle（约 4–5 GB patch 子集）；
2. 单折 LOCO 只覆盖 `holdout=X`；完整 4 折需再跑 3 次（约 4 h）；
3. v2 卡仍是 2D 端口扫描图，**未做去噪/二值化**；若 QLoRA 仍学不动，下一步再试笔画增强。
