# E11-0 PRE-FLIGHT（9 份 JSON + REPORT.md）

## 产物

| # | 文件 | 阶段 | 依赖 GPU |
|---|---|---|---|
| 1 | `env.json` | S1 环境与硬件 | ✅（导入 torch / 查 CUDA） |
| 2 | `model_load.json` | S2 Qwen 加载 | ✅ |
| 3 | `vision_path.json` | S2 视觉通路实测 token 数 | ✅ |
| 4 | `schema_check.json` | S3 Schema 正反例 + 双引擎 | ❌ 纯 CPU |
| 5 | `equivariance.json` | S3 120 排列 + Q/S 互换 | ❌ 纯 CPU |
| 6 | `replay.json` | S3 重放 + 去重 + R-1~R-20 | ❌ 纯 CPU |
| 7 | `cost_baseline.json` | S4 `T_A1` / Qwen 成本 / `B*` | ✅ |
| 8 | `compliance.json` | S4 封存访问计数 | ❌ 纯 CPU |
| 9 | `sha256_manifest.json` | S4 全量哈希 | ❌ 纯 CPU |
| +1 | `REPORT.md` | 汇总 + 放行判断 | — |

## 执行

```powershell
# 无卡期（只跑 S3 的 CPU 部分，写 cpu_dryrun/）
python preflight/run_s3_protocol.py --cpu-only

# 放行后（四阶段全跑，写 preflight/）
$env:EXP017_E11_0_RELEASE = "E11-0-GRANTED-2026-12-07"
python preflight/run_all.py
```

## 判据（全绿才放行 E11-1）

1. Schema 正例全通过、6 条反例全拒绝，且 `jsonschema` 与内置引擎结论一致；
2. `R-1`~`R-20` 运行时断言零违规（`replay.json.runtime_checks.n_violations == 0`）；
3. 120 排列等变率 ≥ **0.99**；Q/S 互换 `|r_free(A→B) − r_free(B→A)| ≤ 1e-6`；
4. 单图/单次 token ≤ **512**，episode ≤ **1536**，`n_model_calls ≤ 7`；
5. `cost_ratio_qwen_over_cv_a1 ≤ 8`；否则 `verdict = STOP_REVIEW_BUDGET`，**立即停步重审预算**；
6. `compliance.json` 中 `val_agent / test_frozen / HUST_OBC_Y` 访问计数 **全为 0**；
7. `sha256_manifest.json` 全部 `exists=true` 且哈希记录完整。

## 红线

- 未设放行令时：`run_s1_env.py` / `run_s2_model.py` / `run_s4_cost.py` / `run_s3_protocol.py`（无 `--cpu-only`）
  一律 **exit 2**，且**不导入 torch**；
- `templates/` 下的 9 份 JSON 全部 `status="NOT_RUN"`，**不得**把它们当作已完成的实测产物；
- 任何阶段失败都**不得**手工填写 JSON 蒙混过关。
