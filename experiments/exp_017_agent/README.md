# exp_017_agent — 证据条件化多模态智能体（待复审后启动）

状态：**PLACEHOLDER**。规格见仓库根目录 `EXP017_AGENT_FINAL_SPEC.md`（v2 修订版，待 GPT 复审）。
本目录当前**不含任何实验结果**。

| 子目录 | 用途 |
|---|---|
| `preflight/` | E11-0 工程自检产物（环境快照、卡片前向、JSON Schema、重放、成本、SHA256） |
| `spec/` | 冻结后的规格副本与版本记录 |
| `logs/` | 运行日志 |
| `metrics/` | 指标 JSON |
| `episodes/` | 每 episode 的 `ActionEvent` 序列（可重放） |

## 禁止事项（在 E11-0 复审通过前）

- 新模型训练、QLoRA
- 9,331 全量推理
- 内层阈值搜索
- 访问 `val_agent` / `Y` 源 / `test_frozen`
- 修改冻结 5-shot 支持集

## 历史编号说明

`exp_011`–`exp_016` 为已完成的纯 CV 机制筛查实验（方向/多尺度/频域/归因/候选关系/模块筛选），
**未改动**。本 Agent 研究使用 `exp_017_agent` 编号以避让历史目录。