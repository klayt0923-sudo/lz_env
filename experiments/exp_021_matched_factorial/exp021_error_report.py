"""由 `error_analysis.json` 渲染人读终报 `EXP021_ERROR_ANALYSIS.md`（纯 CPU）。"""

from __future__ import annotations

import io
import json
from pathlib import Path

E21 = Path(__file__).resolve().parent
D = json.loads((E21 / "error_analysis.json").read_text(encoding="utf-8"))
S = ("42", "43", "44")
ARM, ARM_NO = "E3-SupCon", "E3-noContrast"
STRATA_CN = {"L0_n0": "n = 0（零训练查询）", "L1_n1_2": "n = 1–2",
             "L2_n3_9": "n = 3–9", "L3_n10_plus": "n ≥ 10"}


def f4(v):
    return "—" if v is None else f"{v:.4f}"


def main() -> int:
    out = []
    A = out.append
    pe = D["per_seed_errors"]
    es = D["error_rate_mean_std"]
    st = D["strata_per_seed"]
    ss = D["strata_summary"]
    cp = D["confusion_pairs"]
    pr = D["precision_recall"]
    nd = D["net_rescue_damage"]
    nds = D["net_rescue_damage_summary"]
    ev = D["evidence_judgement"]

    A_ = A
    A("# EXP021 深度残余错题解剖报告（`E3-SupCon`）")
    A("")
    A("> 纯 CPU、只读分析｜数据源：`exp021_predictions.json`（6 臂 × 3 种子纯文本预测）、"
      "`exp019_reference.json`、`stage1_v2_split_ids.json`、`qry_batch_tokens.json`、`class_names_118.json`")
    A("")
    A("> **统计红线**：seed 42 / 43 / 44 **各自独立统计**；跨种子只做「均值 ± std」的描述性汇总，"
      "**严禁**把 3 种子拼成 27,993 条当作独立样本做显著性检验。")
    A("")
    A("## 1. 逐种子残余错题（严禁拼接）")
    A("")
    A("| seed | 错题数 | 错误率 | 零查询类错题 | 可训练类错题 | Top-1 |")
    A("|---|---:|---:|---:|---:|---:|")
    for s in S:
        v = pe[s]
        A(f"| {s} | {v['n_errors']} | {v['error_rate'] * 100:.2f}% | {v['n_errors_zero_query']} | "
          f"{v['n_errors_trainable']} | {v['top1']:.4f} |")
    A(f"| **均值 ± std** | {es['mean_errors']:.1f} ± — | "
      f"**{es['mean'] * 100:.3f}% ± {es['std'] * 100:.3f}%** | — | — | — |")
    A("")
    A("## 2. 四层训练样本量分桶（逐种子）")
    A("")
    A("| 层 | 样本 | s42 错误率 | s43 错误率 | s44 错误率 | 均值 | 均值 Top-1 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for nm in ("L0_n0", "L1_n1_2", "L2_n3_9", "L3_n10_plus"):
        A(f"| {STRATA_CN[nm]} | {ss[nm]['n_samples']} | " +
          " | ".join(f"{st[s][nm]['error_rate'] * 100:.2f}%" for s in S) +
          f" | **{ss[nm]['error_rate_mean'] * 100:.2f}%** | {ss[nm]['top1_mean']:.4f} |")
    A("")
    A("> `n = 0` 层六个臂全部 100% 错误（64 题全错），**与形近字混淆无关**，"
      "属协议级覆盖缺口（这些类在该折训练集里根本不存在）。")
    A("")
    A("## 3. 四来源（逐种子错误率）")
    A("")
    A("| 来源 | n | " + " | ".join(f"s{s} {ARM}" for s in S) + f" | {ARM} 均值 | {ARM_NO} 均值 | B0 均值 |")
    A("|---|---:|" + "---:|" * len(S) + "---:|---:|---:|")
    for k in ("X", "G", "H", "L"):
        row = [f"{D['source_per_seed'][s][k][ARM]['error_rate'] * 100:.2f}%" for s in S]
        A(f"| {k} | {D['source_per_seed'][S[0]][k][ARM]['n']} | " + " | ".join(row) +
          f" | **{D['source_summary'][k][ARM + '_err_mean'] * 100:.2f}%** | "
          f"{D['source_summary'][k][ARM_NO + '_err_mean'] * 100:.2f}% | "
          f"{D['source_summary'][k]['B0_err_mean'] * 100:.2f}% |")
    A("")
    A("## 4. Top-30 方向性混淆对（`class_confusion_pairs.csv`）")
    A("")
    A("| # | 真类 → 误判 | s42 | s43 | s44 | 3 种子均值 | 双向合计 | 占可训练残余 | 真类最少训练查询 | 零/稀缺 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|:--:|")
    for i, r in enumerate(cp["top30"][:30], 1):
        A(f"| {i} | **{r['true_char']} → {r['pred_char']}** | {r['s42']} | {r['s43']} | {r['s44']} | "
          f"{r['mean']:.1f} | {r['bidirectional_total']:.1f} | "
          f"{r['share_of_trainable_residual'] * 100:.1f}% | {r['true_class_min_train_queries']} | "
          f"{'是' if r['is_zero_shot_or_scarce'] else '否'} |")
    A("")
    A(f"> **口径说明**：上表为**方向性条目**（Top-30 方向性合计 = 可训练残余的 "
      f"{cp['top30_share_of_trainable_residual'] * 100:.1f}%）。")
    A(f"> 若按**无序字对**（合并双向，表述「形近字对」的自然口径）：Top-10 = "
      f"{cp['undirected_top10_share'] * 100:.1f}%、**Top-20 = {cp['undirected_top20_share'] * 100:.1f}%**、"
      f"Top-30 = {cp['undirected_top30_share'] * 100:.1f}%（分母均为可训练残余 "
      f"{cp['trainable_residual_mean']:.0f} 题）。")
    A("")
    A("### 4.1 无序字对 Top-20（推荐引用口径）")
    A("")
    A("| # | 字对 | 3 种子均值 | 占可训练残余 |")
    A("|---|---|---:|---:|")
    for i, r in enumerate(cp["undirected_top20"], 1):
        A(f"| {i} | **{r['chars'][0]} ↔ {r['chars'][1]}** | {r['mean']:.1f} | {r['share'] * 100:.1f}% |")
    A("")
    A("## 5. Precision / Recall 拆解：为何 Top-1 大涨而 Tail-F1 持平")
    A("")
    t = pr[ARM]["tail30"]
    n = pr[ARM_NO]["tail30"]
    A("| 指标（Tail-30） | `E3-SupCon` | `E3-noContrast` | Δ |")
    A("|---|---:|---:|---:|")
    A(f"| Macro-Precision | {f4(t['P'])} | {f4(n['P'])} | "
      f"**{(t['P'] - n['P']) * 100:+.2f} pp** |")
    A(f"| Macro-Recall | {f4(t['R'])} | {f4(n['R'])} | **{(t['R'] - n['R']) * 100:+.2f} pp** |")
    A(f"| Macro-F1 | {f4(t['F1'])} | {f4(n['F1'])} | {(t['F1'] - n['F1']) * 100:+.3f} pp |")
    A("")
    A("| 层（Tail-30 子集） | SupCon P / R | noContrast P / R | Top-1（SupCon / noContrast） |")
    A("|---|---|---|---|")
    for nm in ("L1_n1_2", "L2_n3_9", "L3_n10_plus"):
        x, yv = pr[ARM]["by_stratum"][nm], pr[ARM_NO]["by_stratum"][nm]
        A(f"| {STRATA_CN[nm]} | {f4(x['tail_P'])} / {f4(x['tail_R'])} | "
          f"{f4(yv['tail_P'])} / {f4(yv['tail_R'])} | {f4(x['top1'])} / {f4(yv['top1'])} |")
    A("")
    A("**结论**：`SupCon` 在 `n=1–2` / `n=3–9` 层同时抬高精确率与召回率（真增益），"
      "但在 `n ≥ 10` 层（8,970 题，占 96%）**精确率下跌**，把前两层的召回增益在池级 F1 上抵消掉。"
      "机制上：SupCon 让模型更愿意输出稀有类，于是在样本充足的类上产生更多「误报进稀有类」。")
    A("")
    A("## 6. 净救回 / 净损伤（逐种子）")
    A("")
    A("| seed | 净救回 | 净损伤 | 净变化 | 零查询类上的救回/损伤 |")
    A("|---|---:|---:|---:|---|")
    for s in S:
        v = nd[s]
        A(f"| {s} | {v['n_rescued']} | {v['n_damaged']} | **{v['net']:+d}** | "
          f"{v['rescued_on_zero_query']} / {v['damaged_on_zero_query']} |")
    A(f"| **均值 ± std** | {nds['n_rescued']['mean']:.1f} ± {nds['n_rescued']['std']:.1f} | "
      f"{nds['n_damaged']['mean']:.1f} ± {nds['n_damaged']['std']:.1f} | "
      f"**{nds['net']['mean']:+.1f} ± {nds['net']['std']:.1f}** | — |")
    A("")
    A("损伤集中方向（各 seed top-3）：")
    A("")
    for s in S:
        tops = "、".join(f"{x['chars'][0]}→{x['chars'][1]}({x['n']})"
                        for x in nd[s]["top_damaged_pairs"][:3])
        A(f"- seed {s}：{tops}")
    A("")
    A("## 6.5 代表性案例的图像质量统计（区分「拓扑形近」与「拓片糊损」）")
    A("")
    q = D.get("representative_image_quality")
    if q:
        A("以 Top-15 无序对的**全部**错误样本（" + str(q["n_rows"]) + " 行）为样本，"
          "按「该样本在几个种子上被同一方向误判」分组，比较客观图像质量指标：")
        A("")
        A("| 分组 | 样本数 | 拉普拉斯清晰度 | 对比度(std) | 墨迹占比 | 原图像素 |")
        A("|---|---:|---:|---:|---:|---:|")
        for k in ("hits_1", "hits_2", "hits_3"):
            v = q["by_seed_hit"].get(k)
            if not v:
                continue
            A(f"| {k.replace('hits_', '命中 ')} 个种子 | {v['n_cases']} | "
              f"{v['sharpness']['mean']:.1f} | {v['contrast_std']['mean']:.2f} | "
              f"{v['ink_ratio']['mean']:.4f} | {v['orig_pixels']['mean']:.0f} |")
        A("")
        A(f"> **判断**：{q['verdict']}")
        A("")
        A(f"> {q.get('pair_level_note', '')}")
        A("")
        A("| 字对 | 样本数 | 3 种子稳定率 | 清晰度均值 | 墨迹占比 | 真类最少训练查询 |")
        A("|---|---:|---:|---:|---:|---:|")
        for k, v in sorted(q["by_pair"].items(), key=lambda kv: -kv[1]["n_cases"]):
            A(f"| {k} | {v['n_cases']} | {v['share_3seed_stable'] * 100:.0f}% | "
              f"{v['sharpness_mean']:.1f} | {v['ink_ratio_mean']:.4f} | "
              f"{v['true_class_min_train_queries']} |")
        A("")
    A("## 7. 证据判断（为是否立项 EXP022 提供定量依据）")
    A("")
    A("| 成分 | 占残余比例 | 性质 |")
    A("|---|---:|---|")
    A(f"| `n = 0` 零训练查询类 | **{ev['share_zero_query_classes'] * 100:.1f}%**（占全部残余） | 协议级覆盖缺口，参数化头无解 |")
    A(f"| 稳定笔画拓扑形近混淆（Top-20 **无序**字对） | **{ev['share_glyph_confusion_top20_undirected'] * 100:.1f}%**（占可训练残余） | 形近字/局部笔画，**可被结构模块针对性改进** |")
    A(f"| 方向性口径（Top-20 方向条目） | {ev['share_glyph_confusion_top20_directional'] * 100:.1f}% | 同上，仅统计口径不同 |")
    A(f"| 弥散错误（无稳定混淆对） | **{ev['share_diffuse_other'] * 100:.1f}%** | 分散在 Head/Medium 长尾单例 |")
    A("")
    A(f"> **判断**：{ev['verdict']}")
    A("")
    A(f"> **路线 B（笔画结构模块）的量化上限**：即便把 Top-20 形近对全部修对，"
      f"错误率也只能从 {es['mean'] * 100:.2f}% 降到约 "
      f"{es['mean'] * 100 - ev['share_glyph_confusion_top20_undirected'] * (1 - ev['share_zero_query_classes']) * es['mean'] * 100:.2f}%，"
      f"即 **Top-1 至多 +{ev['route_B_ceiling_pp']:.2f} pp**；剩余 "
      f"{(1 - ev['share_glyph_confusion_top20_undirected']) * 100:.1f}% 的弥散错误它碰不到。")
    A("")
    A("## 8. 交付文件与本地核验")
    A("")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A("| `class_confusion_pairs.csv` | Top-30 方向性混淆对（逐种子次数、均值、双向合计、占可训练残余、零/稀缺标注） |")
    A("| `precision_recall_tradeoff.csv` | 118 类逐类 P/R/F1（逐种子 + 均值）+ Rescue/Damage/Net + `n=1–2`/`n=3–9` 层 P/R |")
    A("| `representative_cases.csv` | Top-15 无序对全部错误样本（984 行）：image_id、相对路径、来源、批次、group_id、命中种子、原图分辨率、对比度、墨迹占比、清晰度、真类最少训练查询 |")
    A("| `error_analysis.json` | 本报告全部结构化数据 |")
    A("| `EXP021_ERROR_ANALYSIS.md` | 本文件 |")
    A("")
    A("**本地拼图（严禁入 Git）**：")
    A("")
    A("```")
    A(r"C:\Users\liuzh\AppData\Local\Temp\exp021_confusion_contact_sheet.png")
    A("```")
    A("")
    A("12 行 × 7 列：每行 = 3 张错判拓片 + 2 张真类参考 + 2 张误判类参考。行序：")
    A("")
    A("1. 子/巳　2. 七/甲　3. 見/視　4. 寅/廣　5. 同/用　6. 寅/矢　"
      "7. 新/死　8. 矢/至　9. 受/解　10. 同/自　11. 斤/河　12. 叩/如")
    A("")
    A("> 目视重点：区分「**笔画拓扑形近**」（骨架相似、结构完整）／「**拓片退化**」"
      "（模糊、断裂、墨色过淡或过重）／「**标注噪音**」（两张图其实不像）. ")

    (E21 / "EXP021_ERROR_ANALYSIS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"written EXP021_ERROR_ANALYSIS.md ({len(out)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
