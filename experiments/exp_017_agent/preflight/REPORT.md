# E11-0 PRE-FLIGHT REPORT

- protocol: `exp_017_agent_v3.1.4`
- generated_at: `2026-12-06T02:28:31+08:00`
- device: `NVIDIA GeForce RTX 3090`
- release: `E11-0-GRANTED-2026-12-06`

## 1. 阶段结果

| 阶段 | 状态 | 产物 |
|---|---|---|
| S1 环境 | OK | `env.json` |
| S2 模型 + 视觉通路 | OK | `model_load.json`、`vision_path.json` |
| S3 协议与重放 | OK | `schema_check.json`、`equivariance.json`、`replay.json` |
| S4 成本与合规 | **STOP_REVIEW_BUDGET** | `cost_baseline.json`、`compliance.json`、`sha256_manifest.json` |

## 2. 环境（S1）

- Python `3.12.3`｜torch `2.5.1+cu124`｜CUDA `12.4`｜cuDNN `92600`
- transformers `4.50.3`
- GPU: `NVIDIA GeForce RTX 3090`，显存 24126 MB

> 与 lab-3090 的已知差异：Python 3.12 vs 3.10、CUDA 12.4 vs 12.1。属环境事实，不影响同型号 GPU 内的相对成本比。

## 3. 模型与视觉通路（S2）

- 类：`Qwen2_5_VLForConditionalGeneration` + `Qwen2_5_VLProcessor`
- 加载：processor `661.64` ms｜model `7818.98` ms｜峰值显存 `16859.1` MB
- `image_grid_thw`（3 图）：`[[1, 6, 6], [1, 6, 6], [1, 6, 6]]`
- **每图视觉 token = [9, 9, 9]**，3 图合计 **27**
- 单次上限 512 → PASS；episode 上限 1536 可容纳 **56** 次同量调用（需 ≥6）→ PASS

**关键量级结论**：84×84 卡片 → 9 token/图。视觉 token 上限（512/1500 级）在本任务尺度下**不构成约束**；
规格中“3 图 ≈ 512 token/次”的假设被实测推翻，真实量级小 **约 57 倍**。

## 4. 成本实测（S4）——**触发停步线**

| 项 | 实测 |
|---|---:|
| CV-A1 单次（5×Chamfer + 8 维 MLP） | **1.6471 ms** (P95 1.9109) |
| Qwen prefill（3 图 27 token，一次前向） | **63.13 ms** |
| Qwen decision（generate 64 token） | **1655.6 ms** (P95 1712.58) |
| **成本比（decision / CV-A1）** | **1005.1606×** |
| 成本比（prefill / CV-A1） | 38.328× |
| `B*` 标定 | 8.0（网格上限饱和） |
| **裁决** | **STOP_REVIEW_BUDGET** |

### 为什么这是硬停步

规格预登记：`Qwen 单次决策成本 / CV-A1 单次推理成本 > 8 → 立即停步重审预算`。
实测 **约 1005×**（即使用最省的一次 prefill 也有 **38×**），**远超 8**。
因此：

1. `B = {1,2,4,6,8}`（以 CV-A1 = 1.0）**物理上不可达**——任何一次 Qwen 调用都不在此区间；
2. **C4（P4 vs P1 同成本对照）无法成立**，P1/P4 的一切“同预算”比较都不合法；
3. 依规不得调参、不得换预算重跑、不得进入 E11-1。

## 5. 协议与重放（S3）

- Schema：defs=21，正例 5/5、反例 6/6 → PASS
- 等变：120 排列 mismatch=0；Q/S 互换 |Δ|=0.0 → PASS
- 重放：R-1~R-20 违规 0；去重 hits=2 → PASS

## 6. 合规

- 封存访问计数：`{'val_agent': 0, 'test_frozen': 0, 'HUST_OBC_Y': 0}`
- 训练/全量推理/阈值搜索/Prompt 调优：`False/False/False/False`
- SHA256 清单：10 项，全部存在=True

## 7. 结论与建议

- **E11-0 未通过**，原因是预登记的成本比停步线被触发（1005× ≫ 8）。
- 依冻结规则，**不进入 E11-1**，预算口径需主控重审后由新版本规格重新界定。
- 供重审的两条客观事实（非建议、非结论）：
  1. 视觉 token 上限（512/1536）在本任务尺度不 binding（实测 9 token/图）；
  2. 以“CV-A1 = 1.0”为单位的预算网格与 Qwen 调用成本相差 2–3 个数量级。
