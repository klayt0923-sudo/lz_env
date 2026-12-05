# E11-0 PRE-FLIGHT REPORT (template)

- protocol: `exp_017_agent_v3.1.4`
- release token: `<EXP017_E11_0_RELEASE>`
- generated_at: `<ISO8601>`

## 阶段结果

| 阶段 | 退出码 | 产物 |
|---|---:|---|
| S1 环境 | — | `env.json` |
| S2 模型与视觉通路 | — | `model_load.json`、`vision_path.json` |
| S3 协议与重放 | — | `schema_check.json`、`equivariance.json`、`replay.json` |
| S4 成本与合规 | — | `cost_baseline.json`、`compliance.json`、`sha256_manifest.json` |

## 判据

- [ ] Schema 正例全通过、反例全拒绝（两引擎一致）
- [ ] `R-1`~`R-20` 运行时断言零违规
- [ ] 120 排列等变 ≥ 0.99；Q/S 互换 `|r_free|` 差 ≤ 1e-6
- [ ] 单次 ≤ 512 token、episode ≤ 1536 token、`n_model_calls ≤ 7`
- [ ] `cost_ratio_qwen_over_cv_a1 ≤ 8`（否则 STOP 重审预算）
- [ ] 封存访问计数 = 0

## 结论

- 放行 E11-1？ [ ] 是 / [ ] 否，原因：`<...>`
