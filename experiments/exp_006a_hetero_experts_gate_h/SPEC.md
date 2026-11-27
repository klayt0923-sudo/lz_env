# SPEC: exp_006a_hetero_experts_gate_h (Route 3 Phase 1: Cross-Architecture Heterogeneous Experts & GATE H Audit)

## 1. 算力路由与运行控制
- **运行模式**：`SMOKE`（20 steps）→ `FULL`（`ConvNeXt_80_s42` + `Swin_80_s42`，各 15 ep）→ 导出折外预测 → `GATE H` 统计审计
- **目标机器**：`ssh lab-3090`（conda `lz_env`），单卡 RTX 3090 24 GB，优先 `CUDA_VISIBLE_DEVICES=1`
- **数据**：`$DATA_ROOT/Jiandu_Core_254`、冻结清单（SHA256 `0a03b482…48178`）、`bucket_manifest.csv`、`agent_group_folds.csv`
- **绝对封存（零访问）**：`val_agent`(3,056)、`test_frozen`(5,919)、HUST 确认源 `Y`
- **断点续训**：`--resume auto` 强制；每 epoch 存 `last.pt` 与 `best_val_macro_f1.pt`
- **自动关机**：`OFF`；**严禁任何 `shutdown` / `reboot` 命令**
- **红线**：总耗时 2.0–2.5 h（硬上限 4.5 h）；显存 <22 GB；Loss NaN/Inf、桶恒等式 ≥1e-10、访问封存区 → 立即中止

## 2. 科学假设（GATE H）
`exp_005` 中同源 DINOv2 派生的 `S1 / S3 / HR2-336` 与 `B0` 高度相关，路由器退化为"叫第二/第三种子"。本实验引入**真正跨架构**的 `ConvNeXt-B`（纯 CNN）与 `Swin-B`（层次窗口 ViT），严格在 `train_backbone`（37,182）重训后，检验它们在 `agent_train`（2,621）上是否对 DINOv2-Full 具有**超出同源多种子集成的条件纠错互补性**，为 `exp_006B` 提供异构证据地基。

## 3. 训练协议与 GATE H 指标

### 3.1 严格同口径（对齐 `A0_80_full`）
- 训练 `train_backbone`(37,182)；选参与温度校准 `val_model`(3,056)
- 统一：Standard CE(γ=0)、224 Bicubic + ±5°、ImageNet 归一化、bf16、AdamW(wd=0.05)、Cosine + 5% warmup、
  eff_batch=128(32×4)、epochs=15、patience=15、seed=42
- `ConvNeXt_80_s42`（`convnext_base.fb_in22k_ft_in1k`）/ `Swin_80_s42`（`swin_base_patch4_window7_224.ms_in22k_ft_in1k`）：
  `drop_path_rate=0.2`、4 stages LLRD=0.8、`top_lr=1e-4`、`head_lr=5e-4`
- 导出 `.npz`（服务器保留、不入库）：`pair_fit / pair_dev / val_rank_tune / val_rank_eval / agent_train`
  的 `logits` 与温度标定后 `probs`；**严禁**导出 `val_agent` / `test_frozen`

### 3.2 GATE H（`agent_train` 2,621 张 / 344 简，2,000 次 Source-Cluster Bootstrap）
`B0 = A0_80_full(s42)`；异构 `H ∈ {ConvNeXt_80_s42, Swin_80_s42}`；同源对照 `R ∈ {s3407, s2026}`

1. **H-A 条件纠错率**：`P(H 对 | B0 错) ≥ 0.55` 且 95% CI 下界 `> 0.50`（同表并列 `s3407/s2026`）
2. **H-B 纠错/破坏比**：`Rescue/Damage ≥ 1.20` 且 95% CI 下界 `> 1.0`
3. **H-C 2× Oracle 优势**：`O_budget(2x)` 异构库 `{B0,ConvNeXt,Swin}` − 同源库 `{B0,s3407,s2026}`
   `≥ +1.0 pp` 且配对 Cluster Bootstrap 95% CI 不跨 0
4. **辅助**：`agent_group_folds.csv` 5 折上 `P6-Hetero` vs `P6-RGB` @ `1.25×/1.5×/2.0×`
5. **拆解**：`bucket_manifest.csv` 的 Head/Med/Tail（恒等式 <1e-10）与 5 档原始分辨率条件准确率（标注样本数）

## 4. 实验矩阵与验收

| 编号 | 任务 | 预计 | 产出/门控 |
|---|---|---|---|
| H0 | 两组 20-step SMOKE | ~4 min | 无 NaN、显存<22GB、resume 通过 |
| H1 | ConvNeXt_80_s42（37,182，15 ep） | ~50 min | best ckpt + T* + 5 分区 npz |
| H2 | Swin_80_s42（37,182，15 ep） | ~55 min | best ckpt + T* + 5 分区 npz |
| H3 | `audit_exp006a_gate_h.py` | ~5 min | `gate_h_summary.json` + PASS/FAIL |

**验收**：① 封存零访问 + 桶恒等式 <1e-10；② 两专家在 `val_model`/`agent_train` 的 Top-1/Top-5/Macro-F1/桶 F1/T*/延迟/显存；
③ GATE H-A/H-B/H-C 全部实测值与 CI（并列 `s3407/s2026`）+ P6 对照；④ 明确 GATE H PASS/FAIL。

## 5. 回传格式
单代码块包裹完整 `RECEIPT.md`，首行路由头：
`[FROM: DSH -> TO: Gemini | 阶段: 阶段3-异构专家GATE_H回执 | 实验: exp_006a]`
