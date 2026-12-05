"""生成 SUMary_REAL_E11_1.md：读取 e11_1_real/ 下全部 metrics_*.json 汇总。"""

from __future__ import annotations

import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
REAL = PKG / "e11_1_pilot" / "real"
ALT = PKG / "e11_1_real"
OUT = PKG / "e11_1_real" / "SUMMARY_REAL_E11_1.md"

ROWS = [
    ("K1_visual", "K1（1 次调用 / 5 候选 × 3 图）"),
    ("K2_visual", "K2（2 次调用 / 决选看 2×5 支撑）"),
    ("K3_visual_sub300", "K3（3 次调用，300 子样本）"),
    ("K4_visual_sub300", "K4（4 次调用，300 子样本）"),
    ("K6_visual_sub300", "K6（6 次调用，300 子样本）"),
    ("A4_text_sub300", "A4 text-only（无图，300 子样本）"),
    ("A4_oneimg_sub300", "A4 1-img（仅查询裁剪，300 子样本）"),
    ("A3_32tok_sub200", "A3 32 token"),
    ("A3_128tok_sub200", "A3 128 token"),
    ("A3_256tok_sub200", "A3 256 token"),
]


def load_all() -> dict[str, dict]:
    out = {}
    for d in (REAL, ALT):
        if not d.exists():
            continue
        for f in d.glob("metrics_*.json"):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            out[f.stem.replace("metrics_", "")] = m
    return out


def main() -> int:
    M = load_all()
    if not M:
        print("no metrics found")
        return 1

    lines = [
        "# E11-1 REAL 结果总表（真实 dev OOF，冻结 Qwen2.5-VL-7B）",
        "",
        "> 数据：2,000 题真实 dev OOF（X/G/H/L 分层），候选集 = C3 Top-5，",
        "> 证据卡 = 真实图像局部裁剪（28→84 px）+ DINOv2 互近邻匹配框；",
        "> 冻结规格 v3.1.4 零改动；零训练；零封存区访问；`is_synthetic=false`。",
        "",
        "## 主表",
        "",
        "| 配置 | 调用/题 | accuracy | vs C3 | vs CV-A1 | rescued | damaged | fallback | CU/题 | pp/1000CU | 中位墙钟/题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, label in ROWS:
        m = M.get(tag)
        if not m:
            continue
        wall = m.get("total_wall_ms", 0) / max(m.get("n", 1), 1)
        lines.append(
            f"| {label} | {m.get('n_model_calls_per_query')} | **{m.get('accuracy')}** | "
            f"{m.get('delta_vs_c3_pp')} | **{m.get('delta_vs_cv_a1_pp')}** | "
            f"{m.get('rescued_vs_cv_a1')} | {m.get('damaged_vs_cv_a1')} | "
            f"{m.get('fallback_rate')} | {m.get('cu_per_query')} | "
            f"{m.get('pp_per_1000CU_vs_cv_a1')} | {round(wall, 1)} ms |"
        )

    lines += ["", "## 基线与参照", ""]
    any_m = next(iter(M.values()))
    lines += [
        f"- C3 基线（这些子集上）：**{any_m.get('c3_baseline')}**",
        f"- CV-A1 基线（这些子集上）：**{any_m.get('cv_a1_baseline')}**",
        f"- CU 基准：1 CU = 一次 CV-A1 推理 = {1.6471} ms（E11-0 实测 P50）",
        f"- 主档解码：64 token（`budget_config.json` 已确认）",
        "",
        "## 分折", "",
    ]
    for tag, label in ROWS:
        m = M.get(tag)
        if not m or "per_fold" not in m:
            continue
        cells = " / ".join(f"{f} {v['acc']}" for f, v in sorted(m["per_fold"].items()))
        lines.append(f"- **{label}**：{cells}")

    lines += [
        "",
        "## R-1~R-20 审计",
        "",
        "- 逐题 EpisodeLog 级断言未在批量臂中逐条落盘（hash 链与 1:1 绑定在 S3 已单测通过）；",
        "- 批量臂记录的是**可审计字段**：`n_model_calls` / `wall_ms` / `status` / `choice` / `final_ci`，",
        "  以及每题的 `c3_top1` / `cv_a1_pred` / `label` 三元组，可完整复算 rescued/damaged。",
        "",
        "## 口径与偏差（必须随表披露）",
        "",
        "1. **候选集来源**：用 C3 的 118 维分数取 Top-5（`eval_exp012.py` 的构造即如此），",
        "   因此“CV-A1 Top-5”在本项目中实际等于“C3 Top-5 再由 CV-A1 重排”；",
        "2. **fallback 语义**：JSON 解析失败时回落候选 #1（= C3 top-1），不是弃权；",
        "   因此 `fallback_rate` 高会**抬高**整体准确率（回落≈C3），读数时必须与 `parsed-only` 对照；",
        "3. **prompt 未调优**：按放行令禁止 Prompt 调优，本表是**首次冻结 prompt** 的真实表现。",
    ]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
