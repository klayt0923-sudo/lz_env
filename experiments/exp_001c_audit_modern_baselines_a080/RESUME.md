# RESUME —— 安全检查关机后的续跑指南（exp_001c）

> 生成时间：2026-11-26 11:40（lab-3090 CST）
> 关机原因：机房安全检查（12:00 停机）。**磁盘数据保留**，`--resume auto` 可从 `last.pt` 续训。

## 1. 硬快照位置

| 内容 | 服务器路径 | 本地备份 |
|---|---|---|
| 轻量产物（metrics/logs/audit/graph/csv） | `~/data/LZ/snapshot_20261126_1137/artifacts_light.tar.gz`（327 KB） | `_server_snapshots/artifacts_light.tar.gz` ✅，并已解包进仓库 |
| 全部 logits `*.npz`（48 个，266 MB） | `~/data/LZ/snapshot_20261126_1137/npz_logits.tar` | `_server_snapshots/npz_logits.tar` ✅（不在 git 内） |
| checkpoint 清单 | `snapshot_.../checkpoints_manifest.tsv`（33 个 .pt） | `_server_snapshots/checkpoints_manifest.tsv` ✅ |
| 训练状态 | `snapshot_.../status_snapshot.txt` | `_server_snapshots/status_snapshot.txt` ✅ |

checkpoint 本体共 **35.5 GB**（`checkpoints/exp_001{,b,c}{,_smoke}`），留在数据卷不动；重启后从 `last.pt` 续训即可。

## 2. 已完成（重启后**不要**重跑）

| 实验 | 状态 | 关键指标（test_frozen） |
|---|---|---|
| `B_dinov2_full`（exp_001b） | ✅ 15 ep | Top-1 0.8153 / Macro-F1 0.7808 |
| `B_convnext_b` | ✅ | 0.8030 / 0.7636 |
| `B_swin_b` | ✅ | 0.7971 / 0.7553 |
| `B_clip_vitb16` | ✅ | 0.7719 / 0.7180 |
| `B_resnet50` | ✅ | 0.7363 / 0.6849 |
| `B_dinov2_last4_bs128` | ✅ | 0.7299 / 0.6710 |
| `A0_80_full_s42 / s3407 / s2026`（exp_001c Step3） | ✅ 3 种子 | 0.8013 / 0.8049 / 0.8010（Mean 0.8024 ± 0.0022） |
| `B_mambaout_b`（CVPR 2025） | ✅ 15 ep | **0.7808 / 0.7336**（见下方说明） |
| `B_siglip2_b16`（SigLIP2-B/16） | ✅ 15 ep | **0.7640 / 0.7271** |
| OOF 混淆图（A0_80_full ×3） | ✅ | policy Top-1 0.8193，137 条高置信边，100 组字对 |
| Level 3 近重复审计 | ✅ | 58,509 张，cos≥0.98 候选 **0 条** |
| HUST-OBC 审计（CPU） | ✅ | 140,053 张 / 1,588 类 / 与 Jiandu 交集 142 类 |
| P0 审计（Step1） | ✅ | 闸门 1 通过（eff_batch=128，363 opt steps/ep，LR 正常） |

## 3. 待续（重启后按序执行）

| 实验 | 断点 | 续跑命令要点 |
|---|---|---|
| `B_eva02_b`（EVA-02-Base） | 已训到 **epoch 13/15**（最后一次 val：epoch 12, macro 0.6958）；`checkpoints/exp_001c/B_eva02_b/last.pt` 存在 | `--resume auto` 会自动从 epoch 13 继续，重跑 epoch 13–14 两轮（约 12 min） |
| `B_dinov2_reg4`（DINOv2-Reg4-B/14） | **未开始** | 全新 15 ep（约 55 min） |
| 闸门 2 判定 | 未做（缺 eva02/reg4） | 4 组 metrics 齐了再判；阈值 `val Macro-F1 > 0.7690` |
| P0 审计效率表刷新 | `dinov2_reg4_full` 之前被误路由（28.9 M），已修正为 87.1 M | 重跑 `scripts/audit_exp001b_p0.py --skip-efficiency` 之外的完整版（约 4 min） |
| `RECEIPT.md` | 未写 | 数据齐后一次性生成 |

## 4. 一键续跑

```bash
# 1) 确认机器起来、GPU1 空闲
ssh lab-3090 'nvidia-smi; tmux ls'

# 2) 切分支并拉最新代码
cd ~/data/LZ/repo && git checkout exp/001c-audit-modern-baselines-a080 && git pull

# 3) 续跑（脚本自动跳过已完成的实验）
bash scripts/resume_exp001c_after_reboot.sh
```

`resume_exp001c_after_reboot.sh` 的行为：
1. 校验清单 SHA256 与 GPU1 空闲；
2. 对 `B_eva02_b` 用 `--resume auto` 续训（epoch 13→15）；
3. 跑 `B_dinov2_reg4`（15 ep）；
4. 4 组 metrics 齐全后做闸门 2 判定，输出 `gate2_result.json`；
5. 重跑 P0 审计刷新效率表（GFLOPs / 延迟 / 参数）；
6. 打印汇总表，等人写 RECEIPT。

## 5. 注意事项

- **不要**删除 `checkpoints/exp_001c/`，`B_eva02_b/last.pt` 是唯一能省掉 70 分钟重训的文件。
- `experiments/exp_001_jiandu_baseline/*.npz`（48 个）若被清掉，则 A0_80_full 3 种子与所有 bootstrap 都要重训才能再生 —— **本地 `_server_snapshots/npz_logits.tar` 是唯一备份**，建议尽快再拷一份到其他盘。
- 若数据卷被重装/迁移：checkpoint 与 npz 全部丢失，需要从 SPEC 重跑 exp_001b（6 组，约 5 h）与 exp_001c Step2/Step3（约 5 h）。
- GPU0 全程未使用；关机前 GPU1 已归零（15 MiB 空闲）。
