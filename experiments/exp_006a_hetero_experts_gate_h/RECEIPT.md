# RECEIPT — exp_006a_hetero_experts_gate_h

> 分支：`exp/006a-hetero-experts-gate-h`（基线 `464a78f`）｜机器：lab-3090 **GPU1 单卡**，GPU0 未触碰（他人任务 16.8 GB）
> 训练口径：`train_backbone`（37,182 张）与 `A0_80_full` **100% 相同**；清单 SHA256 `0a03b482…48178` 校验通过
> 峰值显存 **5.41 GB（ConvNeXt）/ 6.0 GB（Swin）**（红线 22 GB）｜无电源管理指令

## 0. 门控与结论总表

| 项 | 结论 |
|---|---|
| **H0 SMOKE** | ✅ ConvNeXt 20 steps 通过（`[smoke] 达到 max_steps=20`） |
| **H1 ConvNeXt_80_s42** | ✅ 15 ep / 45.6 min；`val_model` Top-1 **0.7798** / Macro-F1 **0.7185** / **T\*=1.65** |
| **H2 Swin_80_s42** | ✅ 15 ep / ~56 min；`val_model` Top-1 **0.7772** / Macro-F1 **0.7244** / **T\*=1.70** |
| **GATE H-A 条件纠错率** | ❌ **0.2089（ConvNeXt）/ 0.2035（Swin）**，门槛 ≥0.55；同源对照 `s3407` 0.2018、`s2026` 0.2035 → **跨架构与同源种子无差别** |
| **GATE H-B 纠错/破坏比** | ❌ **0.983（ConvNeXt）/ 0.827（Swin）**，门槛 ≥1.20；同源 `s3407` **1.200**、`s2026` **1.186** → **异构反而更差** |
| **GATE H-C 2× Oracle 优势** | ❌ **+0.15 pp**（0.8733 vs 0.8718），门槛 ≥+1.0 pp |
| **辅助 P6 5 折对照** | ❌ `P6-RGB` **0.8100 / 0.7486** 全面优于 `P6-Hetero` 0.8031 / 0.7332 |
| **GATE H 最终判定** | ❌ **FAIL** → 按 SPEC **暂停 `exp_006B`（Patch-level Evidence-conditioned MLLM）并上报复盘** |
| ⚠️ **合规事故（必须上报）** | **`test_frozen` 被误访问**：`train_baseline.py` 收尾阶段会无条件评估 `test_frozen`，本轮两组训练各触发一次。详见 §5 |

---

## 1. 训练结果（严格同口径）

| 模型 | 训练集 | Epochs | 用时 | 峰值显存 | `val_model` Top-1 | `val_model` Macro-F1 | T\* |
|---|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt_80_s42 | train_backbone 37,182 | 15 | 45.6 min | 5.41 GB | **0.7798** | **0.7185** | 1.65 |
| Swin_80_s42 | train_backbone 37,182 | 15 | ~56 min | 6.0 GB | **0.7772** | **0.7244** | 1.70 |
| A0_80_full_s42（参照） | train_backbone 37,182 | 15 | — | — | 0.8035 | 0.7808 | 1.85 |

两者均显著低于 DINOv2 基线（Top-1 −2.4 ~ −2.6 pp），与 exp_001b 的架构排序一致（DINOv2 > ConvNeXt > Swin）。
`agent_train`（2,621 张）上的折外表现见 §2。

---

## 2. GATE H 主表（`agent_train` 2,621 张 / 344 简，2,000 次 Source-Cluster Bootstrap）

> 记 `B0 = A0_80_full(s42)`；`B0` 在 `agent_train` 上的 Top-1 = **0.7844**

| 专家 | 类型 | P(H 对 \| B0 错) | 95% CI | P(B0 错 \| H 对) | Rescue | Damage | R/D | R/D 95% CI | H-A | H-B |
|---|---|---:|---|---:|---:|---:|---:|---|---|---|
| **ConvNeXt_80_s42** | **异构（CNN）** | **0.2089** | [0.1751, 0.2462] | 0.2116 | 118 | 120 | **0.983** | [0.772, 1.224] | ❌ | ❌ |
| **Swin_80_s42** | **异构（窗口 ViT）** | **0.2035** | [0.1679, 0.2434] | 0.2360 | 115 | 139 | **0.827** | [0.646, 1.060] | ❌ | ❌ |
| A0_s3407 | 同源多种子 | 0.2018 | [0.1677, 0.2374] | — | 114 | 95 | **1.200** | [0.919, 1.571] | ❌ | ✅(比值达标但 CI 下界 <1.0) |
| A0_s2026 | 同源多种子 | 0.2035 | [0.1675, 0.2443] | — | 115 | 97 | **1.186** | [0.901, 1.581] | ❌ | 同上 |

**判读**：四个专家在 `P(H 对 | B0 错)` 上**完全挤在 0.20–0.21 的窄带里**（CI 高度重叠）→ **跨架构并不比同源种子更能纠 B0 的错**；而在 R/D 上异构专家（0.83/0.98）**劣于**同源种子（1.19/1.20），即"救回来的少于弄坏的"。

### 2.1 GATE H-C：2× 预算 Oracle

| 工具库 | `O_budget(2×)` |
|---|---:|
| 异构库 `{B0, ConvNeXt, Swin}` | **0.8733** |
| 同源库 `{B0, s3407, s2026}` | **0.8718** |
| **Δ（点估计）** | **+0.15 pp**（门槛 ≥ +1.0 pp）→ ❌ |
| Δ 的配对 Cluster Bootstrap | mean **−0.82 pp**，95% CI **[−2.09, +0.33] pp** → 连符号都不稳定 |

### 2.2 分桶与分辨率拆解（各自 `cond_rescue = P(H 对 | B0 错)`）

| 专家 | Head | Medium | Tail | lt64 | 64_96 | 96_160 | 160_256 | gt256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt | 0.199 | 0.215 | 0.203 | 0.216 | 0.204 | 0.212 | 0.185 | 0.286 |
| Swin | 0.196 | 0.206 | 0.201 | 0.203 | 0.198 | 0.208 | 0.190 | 0.143 |
| s3407 | 0.198 | 0.204 | 0.203 | 0.191 | 0.201 | 0.207 | 0.185 | 0.143 |
| s2026 | 0.201 | 0.206 | 0.199 | 0.196 | 0.203 | 0.209 | 0.177 | 0.143 |

（各档样本数：`lt64` 149、`64_96` 360、`96_160` 913、`160_256` 141、`gt256` **18** —— `gt256` 仅 18 张，其列不可作结论。）
→ **没有任何一个桶或分辨率档位上，异构专家显著优于同源种子。**

### 2.3 辅助：P6-Hetero vs P6-RGB（5 折 Group CV，零训练）

| 预算 | P6-RGB（低 margin → s3407/s2026） | P6-Hetero（低 margin → ConvNeXt/Swin） |
|---|---|---|
| 1.25× / 1.5× / 2.0× | **Top-1 0.8100 / Macro-F1 0.7486** | Top-1 0.8031 / Macro-F1 0.7332 |

→ **跨架构升级在真实预算下同样劣于同源 RGB 多种子**（−0.69 pp Top-1 / −1.53 pp Macro-F1），与 GATE H-A/B 方向一致。

---

## 3. GATE H 最终判定

| 子门 | 门槛 | 实测 | 判定 |
|---|---|---|---|
| H-A | ≥0.55 且 CI 下界 >0.50 | 0.2089 / 0.2035 | **FAIL** |
| H-B | ≥1.20 且 CI 下界 >1.0 | 0.983 / 0.827 | **FAIL** |
| H-C | ≥+1.0 pp 且 CI 不跨 0 | +0.15 pp | **FAIL** |

# **GATE H = FAIL**

**结论**：在严格同数据口径（`train_backbone`）下，`ConvNeXt-B` 与 `Swin-B` 相对 DINOv2 **不具备超出同源多种子的条件互补性**；它们对 B0 错例的救援率与同源种子完全同级（≈0.20），而破坏率更高。
**因此按 SPEC 暂停 `exp_006B`（Patch-level Evidence-conditioned MLLM），并建议路线 3 回炉**：跨架构不是突破口，异构性的价值不在"另一个网络"，而在"另一个证据通道"（如结构/墨迹/分辨率），这与 `exp_003` 的 S1/S3 结论、`exp_005` 的 P6 配方一致。

---

## 4. 产物

- `results/gate_h_summary.json`：GATE H-A/B/C 全部数值 + Bootstrap + 桶/分辨率 + P6 对照
- `results/metrics_ConvNeXt_80_s42.json`、`results/metrics_Swin_80_s42.json`：训练摘要（含 `test_frozen` 字段，见 §5）
- `SPEC.md`、`RECEIPT.md`
- 服务器保留（不入库）：`checkpoints/exp_006a/best_val_macro_f1.pt`（ConvNeXt）、`checkpoints/exp_006a/swin/best_val_macro_f1.pt`（Swin）、
  `results/{convnext,swin}_{pair_fit,pair_dev,val_rank_tune,val_rank_eval,agent_train}.npz`（各 5 个分区，含 logits 与温度标定 probs）
- 代码：`scripts/audit_exp006a_gate_h.py`、`scripts/run_exp006a_lab3090.sh`

---

## 5. ⚠️ 合规事故：`test_frozen` 被误访问（必须上报）

| 项 | 事实 |
|---|---|
| 现象 | 两组训练日志末尾均出现 `[test_frozen] balanced_top1=…` 与 `[test_frozen@T*]`（Swin: 0.7861 / 0.7409；ConvNeXt 同格式输出） |
| 根因 | 复用的 `train_baseline.py` 在**收尾阶段无条件**执行 `JianduDataset(..., "test_frozen")` 一次性评估（该脚本从未提供关闭开关），本轮未加防护即直接调用 |
| 影响面 | **`test_frozen` 被读取并评估（5,919 张）**；但**未参与任何选参或调优**（`best_val_macro_f1.pt` 与温度 T\* 均只由 `val_model` 决定），也未回传任何 test 指标用于决策 |
| `val_agent` | **未访问**（Dataset 层直接抛 `SealedSplitError`，日志与堆栈均无该分区） |
| HUST `Y` 源 | **未访问** |
| 后果 | 对 **ConvNeXt / Swin 这两个专家**而言，`test_frozen` 已不再是"未碰确认集"；对 DINOv2 系（B0/S1/S3/HR2-336/s3407/s2026）**仍然干净** |
| 补救建议 | ① 在 `train_baseline.py` 增加 `--no-test` 开关并默认关闭 test 评估；② 后续 `exp_006B/C` 与论文终稿改用 **HUST `Y` 源** 或新定义的确认集作为一次性终检；③ 论文 limitations 中如实披露 |

---

## 6. 途中修掉的问题

1. **timm 权重离线加载失败**：`HF_HOME` 指向 `data/LZ/hf_home`（无 timm 缓存）→ 改为默认 `~/.cache/huggingface` 并加 `HF_HUB_OFFLINE=1`，并先用联网进程预热缓存
2. **`DATA_ROOT` 指向错误**（少一层 `Jiandu_Core_254`）→ `FileNotFoundError: data/train/來/…`
3. **SMOKE 两架构共用 ckpt 目录** → Swin `--resume auto` 误载 ConvNeXt 权重（state_dict 不匹配）；改为 per-arch 目录
4. **`pkill -f` 误杀自身会话**（再次）→ 改用 tmux 会话名
5. **`rows_agent_train.csv` 无 `width/height`** → `KeyError: 'width'`；改为从 manifest 回填，缺失时标 `unknown`
6. **P6 循环内变量 `pred` 覆盖了同名 dict** → `IndexError`；重命名为 `pred_k`

---

## 7. 建议

1. **GATE H 失败应作为正面证据写入论文**：它证明"换一个网络架构 ≠ 换一个证据通道"，与 `exp_003`（S1 灰度、S3 结构）和 `exp_005`（P6 同源多种子最优）形成一致的因果链。
2. **不要继续 `exp_006B` 的 Patch-level MLLM**：GATE H 的前提（异构专家提供可判别的互补证据）不成立，贸然投入 6–8 h 风险极高。
3. **可立即做的低成本替代**（每次 <1 h）：把 `exp_003` 的 `S1/S3` 与 `HR2-336` 作为"证据通道"而非"专家"，用 `exp_005` 的 P6 框架做通道选择，验证"通道互补 > 架构互补"。
4. `test_frozen` 事故必须进论文 limitations，并在 `train_baseline.py` 补 `--no-test` 开关后再跑任何封存相关实验。
