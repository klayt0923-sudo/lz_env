"""从 E11-0 实测生成成本模型（纯 CPU，可重复运行）。

输入：`preflight/cost_baseline.json`
输出：`metrics/e11_0_cost_model.json`

模型（线性、实测拟合）：
    T_qwen_call(r) = t_prefill + r * t_per_token
    T_agent(k, r)  = k * T_qwen_call(r) + T_tools(k)
    CU(x)          = x / t_a1                      # 1 CU = 一次 CV-A1 推理

其中：
    t_per_token = (t_decision(64) - t_prefill) / 64
    T_tools(k)  ≈ k * t_tool，t_tool 尚未测（E11-1 前的 A1 消融补测），本模型取 0 并标注
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]          # experiments/exp_017_agent
PRE = PKG / "preflight"
OUT = PKG / "metrics" / "e11_0_cost_model.json"
CONFIG = PKG / "plans" / "budget_config.json"
A1 = PKG / "preflight" / "a1_tool_profile.json"

DEFAULTS = {
    "decode": {"main_max_new_tokens": 64, "sweep_grid": [32, 64, 128, 256]},
    "k_tiers": {"all": [1, 2, 3, 4, 6]},
}


def load_config() -> dict:
    """读取已确认的预算配置（缺文件时用默认值）。"""
    if CONFIG.exists():
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    return DEFAULTS


def main() -> int:
    cb = json.loads((PRE / "cost_baseline.json").read_text(encoding="utf-8"))
    t_a1 = cb["t_a1"]["t_a1_ms_p50"]
    t_pre = cb["qwen"]["prefill"]["qwen_prefill_ms_p50"]
    t_dec = cb["qwen"]["decision"]["qwen_decision_ms_p50"]
    r0 = cb["qwen"]["decision"]["max_new_tokens"]

    t_per_token = (t_dec - t_pre) / r0

    def call_ms(r: int) -> float:
        return t_pre + r * t_per_token

    def cu(ms: float) -> float:
        return ms / t_a1

    cfg = load_config()
    token_grid = tuple(cfg.get("decode", {}).get("sweep_grid", [32, 64, 128, 256]))
    call_grid = tuple(cfg.get("k_tiers", {}).get("all", [1, 2, 3, 4, 6]))
    main_tokens = cfg.get("decode", {}).get("main_max_new_tokens", 64)

    scenarios = []
    for r in token_grid:
        row = {"max_new_tokens": r, "per_call_ms": round(call_ms(r), 2),
               "per_call_cu": round(cu(call_ms(r)), 1)}
        for k in call_grid:
            row[f"{k}calls_ms"] = round(k * call_ms(r), 1)
            row[f"{k}calls_cu"] = round(cu(k * call_ms(r)), 0)
        scenarios.append(row)

    tools = {}
    a1_path = A1
    if a1_path.exists():
        a1 = json.loads(a1_path.read_text(encoding="utf-8"))
        tools = a1.get("T_tools_ms", {})
    t_tools_ms = float(sum(tools.values())) if tools else None

    def agent_ms(k: int, r: int) -> float:
        base = k * call_ms(r)
        return base + (k * t_tools_ms if t_tools_ms is not None else 0.0)

    payload = {
        "status": "OK",
        "source": "preflight/cost_baseline.json",
        "device": cb["device"],
        "measured": {
            "t_a1_ms_p50": t_a1,
            "t_a1_ms_p95": cb["t_a1"]["t_a1_ms_p95"],
            "t_a1_ms_p99": cb["t_a1"]["t_a1_ms_p99"],
            "qwen_prefill_ms_p50": t_pre,
            "qwen_decision_ms_p50": t_dec,
            "decision_max_new_tokens": r0,
            "tokens_per_image": cb["qwen"]["tokens_per_image"],
            "tokens_total": cb["qwen"]["tokens_total"],
            "peak_vram_after_load_mb": cb["qwen"]["peak_vram_after_load_mb"],
        },
        "derived": {
            "t_per_output_token_ms": round(t_per_token, 4),
            "cu_per_second": round(1000.0 / t_a1, 1),
            "one_call_cu": round(cu(t_dec), 1),
            "one_prefill_cu": round(cu(t_pre), 1),
            "cv_a1_share_of_one_call": round(t_a1 / t_dec, 6),
            "min_agent_cost_calls": 1,
            "note": ("A1 已实测 T_tools（preflight/a1_tool_profile.json）；"
                     "含工具成本见 main_tier_cost_with_tools_cu"),
        },
        "formulas": {
            "T_qwen_call_ms": "t_prefill + max_new_tokens * t_per_output_token",
            "T_agent_ms": "n_model_calls * T_qwen_call + T_tools",
            "CU": "ms / t_a1_ms_p50",
            "pp_per_1000CU": "accuracy_gain_pp / (CU_total / 1000)",
        },
        "scenarios": scenarios,
        "cost_ratio_decision_over_cv_a1": cb["cost_ratio_qwen_decision_over_cv_a1"],
        "cost_ratio_prefill_over_cv_a1": cb["cost_ratio_qwen_prefill_over_cv_a1"],
        "confirmed_config": {
            "main_max_new_tokens": main_tokens,
            "k_tiers": list(call_grid),
            "main_k_tiers": cfg.get("k_tiers", {}).get("main", [1, 2, 3, 4]),
            "upper_bound_k": cfg.get("k_tiers", {}).get("upper_bound", 6),
            "cu_base": cfg.get("cu_base", {}).get("metric", "t_a1_ms_p50"),
            "a5_status": cfg.get("model_scale", {}).get("a5_3b_comparison", "DEFERRED"),
            "config_path": "plans/budget_config.json",
            "config_status": cfg.get("status", "UNKNOWN"),
        },
        "main_tier_cost_cu": {f"K{k}": round(cu(k * call_ms(main_tokens)), 0) for k in call_grid},
        "T_tools_ms": tools,
        "T_tools_total_ms": None if t_tools_ms is None else round(t_tools_ms, 4),
        "T_tools_share_of_one_call": (None if t_tools_ms is None
                                      else round(t_tools_ms / call_ms(main_tokens), 6)),
        "main_tier_cost_with_tools_cu": {f"K{k}": round(cu(agent_ms(k, main_tokens)), 0)
                                         for k in call_grid},
        "main_tier_total_ms_with_tools": {f"K{k}": round(agent_ms(k, main_tokens), 1)
                                          for k in call_grid},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"t_a1={t_a1} ms | prefill={t_pre} ms | decision({r0} tok)={t_dec} ms")
    print(f"t_per_token={t_per_token:.3f} ms | 1 call = {cu(t_dec):.0f} CU | 1000 CU = {1000.0/t_a1/1000:.2f} s")
    print()
    print(f"{'max_new':>8} {'per-call ms':>12} {'per-call CU':>12} {'3calls ms':>10} {'3calls CU':>10} {'4calls CU':>10}")
    for s in scenarios:
        print(f"{s['max_new_tokens']:>8} {s['per_call_ms']:>12} {s['per_call_cu']:>12} "
              f"{s['3calls_ms']:>10} {s['3calls_cu']:>10} {s['4calls_cu']:>10}")
    if t_tools_ms is not None:
        print()
        print(f"T_tools total = {t_tools_ms:.3f} ms/call "
              f"({t_tools_ms / call_ms(main_tokens) * 100:.2f}% of one Qwen call)")
        print("with tools:", payload["main_tier_cost_with_tools_cu"])
    print()
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
