"""生成 preflight 的 9 份 JSON 模板与 REPORT.md 骨架（纯 CPU）。

用法：
    python preflight/make_templates.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TPL = HERE / "templates"

TEMPLATES: dict[str, dict] = {
    "env.json": {
        "status": "NOT_RUN", "generated_at": None, "python": None, "platform": None,
        "torch": None, "cuda_available": None, "cuda_version": None, "device_count": 0,
        "devices": [], "env": {"CUDA_VISIBLE_DEVICES": None, "HF_HOME": None, "TORCH_HOME": None},
    },
    "model_load.json": {
        "status": "NOT_RUN", "generated_at": None, "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "dtype": "float16", "device": "cuda:0", "processor_load_ms": None,
        "weights_sha256": None, "trust_remote_code": False, "eval_mode": True,
        "requires_grad": False,
    },
    "vision_path.json": {
        "status": "NOT_RUN", "generated_at": None, "image_size": [84, 84], "n_images": 3,
        "per_image_tokens": [], "total_tokens_3_images": None,
        "token_cap_per_call": 512, "token_cap_episode": 1536,
        "pass_per_call": None, "pass_episode": None,
    },
    "schema_check.json": {
        "status": "NOT_RUN", "generated_at": None, "schema_path": "spec/Agent_Action_Schema.json",
        "defs_count": None, "meta_valid": None, "meta_problems": [],
        "known_issue_F7": {"field": "$comment", "spec_requires": "string"},
        "engines": [], "positives": [], "negatives": [],
        "positives_passed": None, "negatives_rejected": None, "pass": None,
    },
    "equivariance.json": {
        "status": "NOT_RUN", "generated_at": None,
        "permutation": {"n_permutations": 120, "n_mismatch": None, "pass": None},
        "swap": {"abs_diff": None, "tol": 1e-06, "pass": None},
        "pass": None,
    },
    "replay.json": {
        "status": "NOT_RUN", "generated_at": None,
        "runtime_checks": {"n_violations": None, "violations": [], "pass": None},
        "dedup": {"ids": [], "unique": None, "hits": None, "pass": None},
        "replay": {"steps": None, "rejected": None, "summary": {}},
        "pass": None,
    },
    "cost_baseline.json": {
        "status": "NOT_RUN", "generated_at": None,
        "t_a1": {"n_warmup": 20, "n_repeat": 100, "t_a1_ms_p50": None,
                 "t_a1_ms_p95": None, "t_a1_ms_p99": None, "unit": "ms"},
        "qwen": {"n_repeat": 10, "qwen_call_ms_p50": None, "qwen_call_ms_p95": None},
        "cost_ratio_qwen_over_cv_a1": None,
        "budget_points": [1.0, 2.0, 4.0, 6.0, 8.0],
        "b_star": None, "verdict": "NOT_RUN",
        "stop_rule": "ratio > 8 -> STOP and re-review budget before E11-1",
    },
    "compliance.json": {
        "status": "NOT_RUN", "generated_at": None,
        "sealed_access_counts": {"val_agent": 0, "test_frozen": 0, "HUST_OBC_Y": 0},
        "pass": None,
    },
    "sha256_manifest.json": {
        "status": "NOT_RUN", "generated_at": None, "entries": [], "pass": None,
    },
}

REPORT = """# E11-0 PRE-FLIGHT REPORT (template)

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
"""


def main() -> int:
    TPL.mkdir(parents=True, exist_ok=True)
    for name, payload in TEMPLATES.items():
        (TPL / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    (TPL / "REPORT.md").write_text(REPORT, encoding="utf-8")
    print(f"wrote {len(TEMPLATES)} JSON templates + REPORT.md to {TPL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
