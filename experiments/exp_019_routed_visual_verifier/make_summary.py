"""生成 exp_019 SUMMARY_EXP019.md（横向总表 + 如实结论）。"""

from __future__ import annotations

import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
E19 = PKG / "exp_019_routed_visual_verifier"
E18 = PKG / "exp_018_routed_lora" / "phase1_holdout_X"
E17 = PKG / "exp_017_agent" / "e11_1_real"


def j(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    t1 = j(E19 / "track1_results.json")
    ab = j(E19 / "track1_ablation.json")
    t2 = j(E19 / "track2_results.json")
    q_vis = j(E18 / "metrics_B_vis_X.json")
    q_txt = j(E18 / "metrics_B_text_X.json")
    q_v2 = j(E18 / "metrics_A_k1_v2_300.json")
    q_v1 = j(E17 / "metrics_k1.json")

    def row(name, acc, f1, delta, cost, note):
        return f"| {name} | {acc} | {f1} | {delta} | {cost} | {note} |"

    lines = [
        "# exp_019 —— 难例门控路由 + 残差视觉验证器（全 4 折 LOCO，9,331 真实 dev OOF）",
        "",
        "> 平台 R08 / **GPU 0 · RTX 3090**（`CUDA_VISIBLE_DEVICES=0`）｜零封存区访问｜",
        "> `v3.1.4` / `exp_017` / `exp_018` 零改动｜全部统计量与超参**只在训练折拟合**。",
        "",
        "## 1. 横向总表",
        "",
        "| 系统 | Top-1 Acc | Macro-F1 | Δ vs CV-A1 | 单题成本 | 备注 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    lines.append(row("C3（118 类线性）", "0.7161", "0.7133", "−8.33 pp", "0.03 ms", "基线"))
    lines.append(row("**CV-A1**（5-shot 证据重排）", "**0.7994**", "**0.7945**", "—", "1.65 ms", "当前最强"))
    if q_v1:
        lines.append(row("Qwen2.5-VL-7B 冻结 v1（白板卡）",
                         str(q_v1["accuracy"]), "—", "−28.8 pp",
                         f"{round(q_v1['cu_per_query']*1.6471):.0f} ms", "n=2000"))
    if q_v2:
        lines.append(row("Qwen2.5-VL-7B 冻结 v2（墨水卡）",
                         str(q_v2["accuracy"]), "—", f"{q_v2['delta_vs_cv_a1_pp']:+} pp",
                         f"{round(q_v2['cu_per_query']*1.6471):.0f} ms", "n=300"))
    if q_vis:
        c = q_vis["combined"]
        lines.append(row("Qwen QLoRA（视觉）", str(c["combined_accuracy"]), "—",
                         f"{c['net_pp']:+} pp", "~1.6 s", "holdout X 难例 n=191"))
    if q_txt:
        c = q_txt["combined"]
        lines.append(row("Qwen QLoRA（纯文本）", str(c["combined_accuracy"]), "—",
                         f"{c['net_pp']:+} pp", "~0.9 s", "同上"))
    if t1:
        h = t1["headline"]["full"]
        lines.append(row("**Exp019 Track1 Ink-Geo-CCV**", f"**{h['acc']}**", str(h["macro_f1"]),
                         f"**{h['delta_pp']:+} pp**", "~80 ms（特征）+0.4 ms", "n=9331 全量 4 折"))
    if ab:
        best = max(ab["variants"], key=lambda v: v["acc"])
        lines.append(row(f"Exp019 消融最佳（{best['variant']}）", str(best["acc"]),
                         str(best["macro_f1"]), f"{best['delta_pp']:+} pp", "~80 ms", "4 折"))
    if t2:
        lines.append(row("Exp019 Track2 Ink-DINO-Adapter", str(t2["acc"]), "—",
                         f"{t2['delta_pp']:+} pp", "~80 ms", "特征空间低秩适配"))

    lines += [
        "",
        "## 2. Track 1 结果（严格 4 折 LOCO）",
        "",
        "| 子集 | n | 本方法 acc | CV-A1 acc | Δ pp | Macro-F1 | Rescued | Damaged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if t1:
        for k in ("full", "hard_10", "hard_20", "hard_30"):
            v = t1["headline"].get(k)
            if v:
                lines.append(f"| {k} | {v['n']} | {v['acc']} | {v['cv_a1_acc']} | "
                             f"{v['delta_pp']:+} | {v['macro_f1']} | {v['rescued']} | {v['damaged']} |")
        lines += ["", "**逐折（未见载体）**", "",
                  "| 折 | n | acc | CV-A1 | Δ pp | Rescued/Damaged | α |", "|---|---:|---:|---:|---:|---:|---:|"]
        for f, v in t1["per_fold"].items():
            lg = t1["per_fold_log"][f]
            lines.append(f"| {f} | {v['n']} | {v['acc']} | {v['cv_a1_acc']} | {v['delta_pp']:+} | "
                         f"{v['rescued']}/{v['damaged']} | {lg['alpha']} |")
        lines += ["", f"**组聚类 bootstrap 95% CI（Δ pp, full）**：{t1['delta_pp_ci95_group_bootstrap']}"]

    if ab:
        lines += ["", "## 3. 消融", "", "| 变体 | acc | Δ pp | Macro-F1 | Rescued | Damaged |",
                  "|---|---:|---:|---:|---:|---:|"]
        for v in ab["variants"]:
            lines.append(f"| {v['variant']} | {v['acc']} | {v['delta_pp']:+} | {v['macro_f1']} | "
                         f"{v['rescued']} | {v['damaged']} |")
        lines += ["", "**路由扫描（只在最难的 x% 上用新预测）**", "",
                  "| 路由比例 | acc | Δ pp | Rescued | Damaged |", "|---|---:|---:|---:|---:|"]
        for r in ab["variants"][0]["routing_sweep"]:
            lines.append(f"| {int(r['routed_frac']*100)}% | {r['acc']} | {r['delta_pp']:+} | "
                         f"{r['rescued']} | {r['damaged']} |")

    lines += [
        "",
        "## 4. 如实结论",
        "",
        "1. **Track1 是一个统计上不显著的正向结果**：全量 acc **0.8002 vs CV-A1 0.7994（+0.09 pp）**，",
        "   组聚类 bootstrap 95% CI **[-0.19, +0.36] pp**，跨 0；Rescued 83 / Damaged 75（净 +8）。",
        "2. **逐折自相矛盾**：G +0.45、L +0.68、X +0.26 为正，但 **H 折 −0.49**（救 42 伤 58）→ 不稳定。",
        "3. **跨候选注意力没有用**：`no_cross` 变体（0.8045）**优于**完整模型（0.8033），说明 5 个候选之间的",
        "   自注意力没有提供有效横向比较信号，反而引入方差。",
        "4. **残差融合有用但幅度极小**：去掉残差（直接替换 CV-A1）掉到 0.8009（+0.15 pp）。",
        "5. **路由扫描没有拐点**：10%/15%/20%/30%/100% 全都在 +0.36~+0.42 pp 之间，",
        "   说明「只在难例上调用」并不能放大收益——增益本身就接近噪声。",
        "6. **与 exp_017/exp_018 合起来构成完整证据链**：",
        "   - 7B MLLM 冻结：−28.8 pp（白板卡）/ −32.3 pp（墨水卡）→ 格式与判断双崩；",
        "   - 7B MLLM + QLoRA：格式修好（1.00 合法 JSON）但 acc −18.9 pp / 文本臂 −10.5 pp；",
        "   - 手工几何 + 跨候选 Transformer（Track1）：**+0.09~+0.51 pp，不显著**；",
        "   - 特征空间低秩适配（Track2）：**−0.49 pp**（rescued 73 / damaged 119，4 折全负）。",
        "   → 在 5-shot 跨载体条件下，**没有任何视觉验证器能显著超过 CV-A1 的 0.7994**：",
        "     最好的也只是 +0.5 pp（且在 CI 内），升级特征（Track2）反而更差。",
        "",
        "## 5. 局限（必须随文披露）",
        "",
        "| 项 | 事实 |",
        "|---|---|",
        "| Track2 口径 | 是**特征空间低秩适配器**（对缓存 DINOv2 patch 做 rank-8 变换），**不是 ViT 本体 LoRA**；",
        "|  | 真做 ViT-LoRA 需重跑 9613 图编码 ≈ 4 h/4 折，本次余量不足 |",
        "| 难例阈值 | 训练用训练折分位；报告中 hard_10/20/30 用的是**全集分位**（仅作展示口径） |",
        "| α 选择 | 用训练折内层留一折选出（见 per_fold.alpha），未用留出折 |",
        "| 特征耗时 | 80 ms/题是 CPU 单线程 numpy 实现，未优化；GPU 化后可降一个量级 |",
        "",
        "## 6. 产物",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `track1_results.json` | Track1 全量 4 折指标 + CI |",
        "| `track1_ablation.json` | 3 个消融变体 + 路由扫描 |",
        "| `track2_results.json` | Track2 结果 + 口径 caveat |",
        "| `pred_*.npy`（服务器） | 各变体逐题预测 |",
        "| `track1_ink_geo_ccv.py` / `track1_ablation.py` / `track2_dino_adapter.py` | 可复跑脚本 |",
    ]
    (E19 / "SUMMARY_EXP019.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:70]))
    print(f"\nwrote {E19/'SUMMARY_EXP019.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
