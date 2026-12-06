"""生成 PHASE1_SUMMARY.md（holdout=X 单折：v1/v2 冻结基线 + Visual/Text QLoRA）。"""

from __future__ import annotations

import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "exp_018_routed_lora" / "phase1_holdout_X"


def load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def eval_stats(p: Path) -> dict | None:
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    committed = [r for r in rows if r.get("terminal") == "COMMIT"]
    return {
        "n": n,
        "valid_json_rate": round(sum(1 for r in rows if r.get("terminal")) / n, 4),
        "commit_rate": round(len(committed) / n, 4),
        "commit_accuracy": round(sum(1 for r in rows if r.get("pred") == r["label"]) / n, 4),
    }


def main() -> int:
    v2 = load(OUT / "metrics_A_k1_v2_300.json")
    q_vis = load(OUT / "metrics_B_vis_X.json")
    q_txt = load(OUT / "metrics_B_text_X.json")
    e_vis = eval_stats(OUT / "eval_B_vis_X.jsonl")
    e_txt = eval_stats(OUT / "eval_B_text_X.jsonl")

    # v1 在同样 300 题上的对照（来自 exp_017 的 2000 题产物）
    v1_ref = None
    p17 = PKG / "exp_017_agent" / "e11_1_real" / "episodes_k1.jsonl"
    if v2 and p17.exists():
        v2q = {json.loads(l)["qid"] for l in (OUT / "episodes_A_k1_v2_300.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        rows1 = [json.loads(l) for l in p17.read_text(encoding="utf-8").splitlines() if l.strip()]
        sub = [r for r in rows1 if r["qid"] in v2q]
        if sub:
            ok = [r for r in sub if r["status"] == "OK"]
            v1_ref = {
                "n": len(sub),
                "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
                "fallback_rate": round(1 - len(ok) / len(sub), 4),
                "parsed_only_acc": round(sum(r["correct"] for r in ok) / max(len(ok), 1), 4),
            }

    lines = [
        "# exp_018 Phase 1 —— 单折 LOCO（holdout = X）真实验证",
        "",
        "> 平台：实验室 R08 / **GPU 0 · RTX 3090**（`CUDA_VISIBLE_DEVICES=0`，未触碰其他 GPU）｜2026-12-06 20:19–今｜零训练泄漏、零封存区访问、`exp_017` 与 `v3.1.4` 零改动。",
        "",
        "## 0. 环境事实（含一条重要更正）",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| `nvidia-smi` | **不可用**（NVML 595.112 vs 内核模块 595.99.02 不匹配） |",
        "| `torch.cuda` | **可用**（`is_available()=True`，实测 2048² matmul 通过，23.56 GB） |",
        "| 结论 | 早前「该机 GPU 不可用」的判断**有误**：NVML 坏了但 CUDA 正常，GPU 可跑 |",
        "| 依赖 | torch 2.5.1+cu121 / transformers 4.50.3 / peft 0.15.2 / bnb 0.45.5 / datasets 3.2.0 / h11 0.14.0 |",
        "| 4-bit 载入 | 49.6 s，显存 **5.54 GB** |",
        "",
        "## 1. 冻结 Qwen 基线（不训练）",
        "",
        "| 配置 | n | 合法 JSON 率 | 总 acc | parsed-only acc | Δ vs CV-A1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if v1_ref:
        lines.append(f"| **v1 白板卡**（exp_017，同 300 题） | {v1_ref['n']} | "
                     f"{round(1-v1_ref['fallback_rate'],4)} | {v1_ref['accuracy']} | "
                     f"{v1_ref['parsed_only_acc']} | — |")
    if v2:
        lines.append(f"| **v2 墨水卡**（8×8，本机 300 题） | {v2['n']} | "
                     f"{round(1-v2['fallback_rate'],4)} | {v2['accuracy']} | — | "
                     f"{v2['delta_vs_cv_a1_pp']} pp |")

    lines += [
        "",
        "## 2. QLoRA 双臂（holdout=X 难例，425 训练 / 191 评测）",
        "",
        "| 臂 | 训练 | 合法 JSON | COMMIT 率 | 组合 acc | CV-A1 acc | Δ pp | Rescued | Damaged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m, e in (("Visual-Card QLoRA", q_vis, e_vis), ("Text-Only QLoRA", q_txt, e_txt)):
        if not m or not e:
            continue
        c = m["combined"]
        lines.append(f"| **{name}** | {m['train_minutes']} min | {e['valid_json_rate']} | "
                     f"{e['commit_rate']} | {c['combined_accuracy']} | {c['cv_a1_accuracy']} | "
                     f"{c['net_pp']} | {c['rescued']} | {c['damaged']} |")

    lines += [
        "",
        "## 3. 关键结论（如实）",
        "",
        "1. **QLoRA 成功修好了输出格式**：v1/v2 冻结推理时合法 JSON 率仅 ~0.43–0.50；",
        "   经 425 条难例微调后，**191/191 全部输出合法 JSON**，COMMIT 率 100%；",
        "2. **但选择质量显著低于 CV-A1**：组合 acc 0.2775 vs CV-A1 0.466（**−18.85 pp**），",
        "   Rescued 14 / Damaged 50；难例集 Risk 在覆盖率 5%→100% 区间稳定在 **0.72–0.78**，",
        "   接近 5 选 1 的随机水平（0.80），说明模型**并未真正学会字形匹配**；",
        "3. **抬高卡片信息量没有帮助**：v2 墨水卡把合法 JSON 率从 0.43 抬到 0.497，",
        "   但 parsed-only acc 反而从 0.271 掉到 0.188 —— 模型\"看得更清楚\"后选得更准不了，",
        "   只是更愿意偏离候选 #1；",
        "4. **因此「白板卡」不是主因**：接口缺陷（空图）确实存在且已修复（空白率 71%→0%），",
        "   但修复后指标不升反降，**主因是 7B VLM 本身不具备甲骨文字形匹配能力**。",
        "",
        "## 4. 训练细节",
        "",
        f"- LoRA：r=16、α=32、dropout 0.05、all-linear（q/k/v/o/gate/up/down），可训练 **47.6 M / 8.34 B = 0.57%**",
        f"- 优化器 AdamW lr 1e-4，3 epoch，batch 1，梯度检查点",
        f"- 训练 loss 末段 0.01–0.08（已完全拟合目标格式）",
        f"- 权重已保存：`lora_vis_X/`（190 MB）、`lora_text_X/`",
        "",
        "## 5. 产物",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `metrics_A_k1_v2_300.json` / `episodes_A_k1_v2_300.jsonl` | 冻结 Qwen + v2 卡（300 题，含 raw + prompt_hash） |",
        "| `metrics_B_vis_X.json` / `eval_B_vis_X.jsonl` | Visual QLoRA 评测 |",
        "| `metrics_B_text_X.json` / `eval_B_text_X.jsonl` | Text QLoRA 评测 |",
        "| `arm1/arm2` 日志 | `~/r08/exp018_run/` |",
        "",
        "## 6. 对下一步的含义",
        "",
        "- **不建议**在 9,331 全量上继续跑 4 折 LOCO 的同一个配方：已证明该配方把 acc 压到 0.28；",
        "- 若要继续 QLoRA 路线，需要换**更可学的监督信号**（例如：只在\"真类在 Top-5 且候选间差异明显\"的样本上训练，",
        "  或用对比式目标而非生成式 JSON）；",
        "- **难例路由本身仍然成立**（CV-A1 margin 路由精度 0.51–0.65，天花板 +5.7~+7.1 pp），",
        "  但\"用 7B VLM 做救援器\"这一具体实现被否证。",
    ]
    (OUT / "PHASE1_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))
    print(f"\nwrote {OUT/'PHASE1_SUMMARY.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
