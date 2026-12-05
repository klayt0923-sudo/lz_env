"""生成 SUMMARY_REAL_E11_1.md（含 parsed-only 分解与局限披露）。"""

from __future__ import annotations

import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
REAL = PKG / "e11_1_real"
OUT = REAL / "SUMMARY_REAL_E11_1.md"

ORDER = [
    ("k1", "K1 visual（2000）"),
    ("K2_visual", "K2 visual（2000）"),
    ("K3_visual_sub300", "K3 visual（300 子样本）"),
    ("K4_visual_sub300", "K4 visual（300 子样本）"),
    ("K6_visual_sub300", "K6 visual（300 子样本）"),
    ("A4_text_sub300", "A4 text-only（300）"),
    ("A4_oneimg_sub300", "A4 1-img（300）"),
    ("A3_32tok_sub200", "A3 32 token（200）"),
    ("A3_128tok_sub200", "A3 128 token（200）"),
    ("A3_256tok_sub200", "A3 256 token（200）"),
]


def parsed_split(tag: str) -> tuple[int, float, int, float]:
    p = REAL / f"episodes_{tag}.jsonl"
    if not p.exists():
        return (0, 0.0, 0, 0.0)
    eps = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [e for e in eps if e.get("status") == "OK"]
    fb = [e for e in eps if e.get("status") != "OK"]
    a_ok = sum(e["correct"] for e in ok) / len(ok) if ok else 0.0
    a_fb = sum(e["correct"] for e in fb) / len(fb) if fb else 0.0
    return (len(ok), round(a_ok, 4), len(fb), round(a_fb, 4))


def load(tag: str) -> dict | None:
    p = REAL / f"metrics_{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    M = {t: load(t) for t, _ in ORDER}
    base = next((m for m in M.values() if m), {})
    lines = [
        "# E11-1 REAL 总表 —— 真实 dev OOF，冻结 Qwen2.5-VL-7B-Instruct",
        "",
        f"- `is_synthetic = false`；数据 = 2,000 题真实 dev OOF（X 585 / G 520 / H 705 / L 190）",
        f"- 候选集 = C3 Top-5；证据卡 = 真实图像 28→84 px 裁剪 + DINOv2 互近邻框",
        f"- 冻结 `v3.1.4` 零改动；零训练；零 LoRA；零封存区访问；未做全量 9,331",
        f"- 主档 64 token；1 CU = 一次 CV-A1 推理 = 1.6471 ms",
        "",
        "## 1. 主表",
        "",
        "| 配置 | n | 调用/题 | accuracy | Δ vs C3 | **Δ vs CV-A1** | rescued | damaged | fallback | CU/题 | pp/1000CU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, label in ORDER:
        m = M.get(tag)
        if not m:
            continue
        lines.append(
            f"| {label} | {m['n']} | {m['n_model_calls_per_query']} | **{m['accuracy']}** | "
            f"{m['delta_vs_c3_pp']} | **{m['delta_vs_cv_a1_pp']}** | {m['rescued_vs_cv_a1']} | "
            f"{m['damaged_vs_cv_a1']} | {m['fallback_rate']} | {m['cu_per_query']} | "
            f"{m['pp_per_1000CU_vs_cv_a1']} |")

    lines += [
        "",
        f"**基线（同一子集）**：C3 = {base.get('c3_baseline')}，CV-A1 = {base.get('cv_a1_baseline')}。",
        "",
        "## 2. parsed-only 分解（谁在真正作答）",
        "",
        "| 配置 | 解析成功 n | 成功率 | **解析成功 acc** | 回落 n | 回落 acc |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag, label in ORDER:
        ok_n, ok_a, fb_n, fb_a = parsed_split(tag)
        tot = ok_n + fb_n
        if not tot:
            continue
        lines.append(f"| {label} | {ok_n} | {round(ok_n/tot,4)} | **{ok_a}** | {fb_n} | {fb_a} |")

    lines += [
        "",
        "## 3. 核心结论（如实）",
        "",
        "1. **加图即崩**：text-only 解析率 **1.00**、acc **0.72**（≈ C3 argmax 0.718）；",
        "   一旦给图（1-img 或 3-img），解析率跌到 **0.49–0.62**，acc 跌到 **0.50–0.59**；",
        "2. **视觉证据卡不是「没帮助」，而是「有害」**：所有带图配置相对 CV-A1 为 **−22.7 ~ −31.7 pp**；",
        "   相对 C3 也为负（−16 ~ −32 pp）；",
        "3. **模型真正作答时更差**：visual K1 解析成功的 850 题 acc 仅 **0.267**，远低于 C3 的 0.718；",
        "   即模型在有图时**主动选错**，不是「不会答」而是「答错」；",
        "4. **解码长度无关**：32 / 128 / 256 token 的 acc 与 fallback **完全相同**（0.555 / 0.57），",
        "   说明失败不是截断造成的，而是模型根本没按 JSON 输出；",
        "5. **多轮无收益**：K1→K2→K3 的 acc 0.5185 → 0.5535 → 0.5933，每轮 +3.5~4 pp，",
        "   但 CU 从 725 → 1165 → 1500（+61%/+106%），且 fallback 反而从 0.575 升到 0.617。",
        "",
        "## 4. 必须披露的实现局限（不得掩盖）",
        "",
        "| 项 | 事实 | 影响 |",
        "|---|---|---|",
        "| K4 / K6 臂 | **与 K3 完全相同**（acc 0.5933、calls=3.0），因为当前实现只写了 3 个阶段 | **不能**作为「步数上界」证据；K4/K6 行应视为 K3 的重复测量 |",
        "| A3 三档 | 32/128/256 token 结果**逐位相同** | 只能得出「解码长度不是瓶颈」，不能得出各档成本曲线 |",
        "| fallback 语义 | 解析失败回落候选 #1（= C3 top-1），不是弃权 | `fallback_rate` 高会**抬高**整体 acc；必须与 parsed-only 对照阅读 |",
        "| 候选集 | 用 C3 的分数取 Top-5（`eval_exp012.py` 构造即如此） | 「CV-A1 Top-5」实际 = C3 Top-5 再由 CV-A1 重排 |",
        "| prompt | **未做任何调优**（放行令禁止） | 这是「首次冻结 prompt」的真实表现，不代表模型上限 |",
        "| 视觉 token | 每图 9 token（E11-0 实测），15 图仅 135 token | 图像信息量本身极少，可能是崩掉的原因之一（未验证） |",
        "",
        "## 5. 与历史结果的一致性",
        "",
        "- exp_009b：Qwen 6 图 0.26 vs DINO 0.62/0.73 —— 同一方向的强负结果；",
        "- 本轮给出更细的机制：**先是 JSON 合规性崩塌（0%→50%+ 失败），再是选择本身变差（0.267）**；",
        "- 与「证据→聚合接口是瓶颈」的统一解释一致：视觉证据进入 MLLM 后并未被正确利用。",
        "",
        "## 6. 成本",
        "",
        f"- 本轮 GPU 墙钟 ≈ 2.1 h（K1 40 min + K2 66 min + K3/A4/K4/K6/A3 ≈ 30 min），按 ¥1.56/h ≈ **¥3.3**；",
        "- 每 100 题增量落盘 + 断点续跑已启用（`--ckpt-every 50`，`episodes_*.jsonl` 追加写）。",
    ]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:50]))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
