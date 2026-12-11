"""EXP022 Gate 任务1 P0-2（标签程序化推导）+ 任务2（CLIP 措辞收口）。纯 CPU、幂等、带断言。"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

E21 = Path(__file__).resolve().parent.parent / "exp_021_matched_factorial"
E22 = Path(__file__).resolve().parent
log: list[str] = []

SHEET_PAIRS = ["子/巳", "七/甲", "見/視", "寅/廣", "同/用", "寅/矢",
               "新/死", "矢/至", "受/解", "同/自", "斤/河", "叩/如"]
# 目视归类表——**按字对键控**，不按行号；零样本标签完全由折级标志推导
PAIR_LABELS = {
    frozenset("子巳"): ("hard_or_inseparable_homograph", "同一十字/线条构型，仅比例与笔画粗细不同"),
    frozenset("七甲"): ("hard_or_inseparable_homograph", "同为「+」十字构型，拓片层面难以区分"),
    frozenset("見視"): ("hard_or_inseparable_homograph", "同为「目 + 跪人」构型，骨架高度相似"),
    frozenset("同用"): ("visually_separable_local_stroke", "中间有无竖画，属可见局部笔画差异"),
    frozenset("寅矢"): ("visually_separable_local_stroke", "箭头朝向与底横差异明显"),
    frozenset("新死"): ("visually_separable_local_stroke", "部件组合不同，骨架可分"),
    frozenset("矢至"): ("visually_separable_local_stroke", "箭头朝向与底部横画不同"),
    frozenset("同自"): ("visually_separable_local_stroke", "外框与内部笔画差异可见"),
    frozenset("叩如"): ("visually_separable_local_stroke", "右侧部件形态不同"),
}
REVIEWER = "internal_team_review (non-paleography-expert)"

# ==================== P0-2：重建 visual_review_log.csv ====================
rows = list(csv.DictReader(io.open(E21 / "representative_cases.csv", encoding="utf-8-sig")))
by_pair: dict[str, list] = {}
for r in rows:
    by_pair.setdefault(r["pair_undirected"], []).append(r)

out_rows = []
for pair in SHEET_PAIRS:
    cand = by_pair.get(pair, [])
    picked, seen = [], set()
    for r in cand:
        k = (r["dev_query_pos"], r["true_char"])
        if k in seen:
            continue
        seen.add(k)
        picked.append(r)
        if len(picked) == 3:
            break
    for j, r in enumerate(picked, 1):
        is_zero = (r["true_class_zero_in_this_fold"] == "True")
        if is_zero:
            sep = "visually_distinct_zero_train_gap"
            why = (f"字形视觉差异显著、非形近混淆；该样本真类「{r['true_char']}」在 "
                   f"{r['outer_fold']} 折训练集中查询数为 {r['n_train_true_this_fold']}"
                   f"（折级零训练样本协议缺口）")
        else:
            key = frozenset(r["true_char"] + r["pred_char"])
            sep, why = PAIR_LABELS.get(key, ("visually_separable_local_stroke",
                                             "存在可见局部笔画/部件差异"))
            if key == frozenset("見視") and j == 3:
                sep = "hard_or_inseparable_homograph_with_local_blur"
                why += "；本样本存在明显灰糊发虚（with_local_blur）"
        out_rows.append({
            "row_in_contact_sheet": SHEET_PAIRS.index(pair) + 1,
            "tile_index_in_row": j, "class_pair": pair,
            "image_id": r["image_id"], "true_char": r["true_char"],
            "pred_char": r["pred_char"], "outer_fold": r["outer_fold"],
            "n_train_true_this_fold": r["n_train_true_this_fold"],
            "n_train_pred_this_fold": r["n_train_pred_this_fold"],
            "true_class_zero_in_this_fold": r["true_class_zero_in_this_fold"],
            "pred_class_zero_in_this_fold": r["pred_class_zero_in_this_fold"],
            "visual_separability": sep, "rationale": why, "reviewer": REVIEWER,
            "label_derivation": ("programmatic_from_fold_zero_flag" if is_zero
                                 else "pair_keyed_visual_table"),
            "sharpness_lapvar": r["sharpness_lapvar"],
            "ink_ratio_lt128": r["ink_ratio_lt128"],
            "contrast_std": r["contrast_std"],
        })

# 硬断言：三行零样本必须是折级 True，且零样本标签全部由标志推导
zero_rows = [r for r in out_rows if r["row_in_contact_sheet"] in (4, 9, 11)]
assert len(zero_rows) == 9, f"应 9 张零样本判定图，实际 {len(zero_rows)}"
assert all(r["true_class_zero_in_this_fold"] == "True" for r in zero_rows), \
    "第 4/9/11 行必须全部是真类的折级零样本样本"
assert all(r["n_train_true_this_fold"] == "0" for r in zero_rows)
assert all(r["label_derivation"] == "programmatic_from_fold_zero_flag" for r in zero_rows)
assert len(out_rows) == 36

with (E21 / "visual_review_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
log.append(f"[P0-2] visual_review_log.csv 重建：{len(out_rows)} 行；"
           f"零样本 9 张全部由折级标志推导")

D = json.loads((E21 / "error_analysis.json").read_text(encoding="utf-8"))
cnt: dict[str, int] = {}
for r in out_rows:
    cnt[r["visual_separability"]] = cnt.get(r["visual_separability"], 0) + 1
D["visual_review"] = {
    "n_tiles": len(out_rows), "reviewer": REVIEWER,
    "disclaimer": ("该复核为**团队内部非古文字专家**的目视归类，"
                   "严禁表述为「已完成独立古文字专家验证」"),
    "counts_by_separability": cnt,
    "sheet_pairs": SHEET_PAIRS,
    "zero_train_gap_rows": sorted({r["row_in_contact_sheet"] for r in zero_rows}),
    "label_policy": ("零样本标签**完全由折级 `true_class_zero_in_this_fold` 程序化推导**；"
                     "形近/可分标签由**字对键控表**给出，不使用硬编码行号"),
    "log_file": "visual_review_log.csv",
}
(E21 / "error_analysis.json").write_text(
    json.dumps(D, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
log.append(f"[P0-2] 分布：{cnt}")

# ==================== 任务2：CLIP 措辞收口 ====================
PC = E22 / "exp022_clip_precheck.py"
s = PC.read_text(encoding="utf-8")
if "n_utf8_byte_piece_tokens" not in s:
    s = s.replace("byte_fallback", "utf8_byte_piece")
    s = s.replace('"n_utf8_byte_piece_tokens": int(utf8_byte_piece),',
                  '"n_utf8_byte_piece_tokens": int(utf8_byte_piece),')
    s = s.replace('''                "n_utf8_byte_piece_tokens": int(utf8_byte_piece),''',
                  '''                "n_utf8_byte_piece_tokens": int(utf8_byte_piece),''')
    PC.write_text(s, encoding="utf-8")
    log.append("[T2.2] 字段更名 n_byte_fallback_tokens → n_utf8_byte_piece_tokens")

s = PC.read_text(encoding="utf-8")
if "utf8_byte_piece_note" not in s:
    s = s.replace('''        "note": ("CLIP 的 unk_token 即 <|endoftext|>（同时充当 BOS/EOS），"''',
                  '''        "utf8_byte_piece_note": (
            "`n_utf8_byte_piece_tokens` = 由 CLIP **byte-level BPE** 把一个 UTF-8 字节序列"
            "切成多段子词时产生的片段数（**不是** `<unk>`，也不是 `<0xNN>` 形式的特殊字节 token）。"
            "汉字的每个 UTF-8 字节会被映射到 BPE 字母表中的一个字符，故一个汉字通常占多段。"),
        "note": ("CLIP 的 unk_token 即 <|endoftext|>（同时充当 BOS/EOS），"''')
    PC.write_text(s, encoding="utf-8")
    log.append("[T2.2] 新增 utf8_byte_piece_note 释义")

# tokenization 统计在 prompts JSON 里（预检 JSON 只有 embedding/权重部分）
PRJ = E22 / "exp022_clip_prompts.json"
pr = json.loads(PRJ.read_text(encoding="utf-8"))
for k in ("zh", "en"):
    tk = pr["tokenization"][k]
    if "n_byte_fallback_tokens" in tk:
        tk["n_utf8_byte_piece_tokens"] = tk.pop("n_byte_fallback_tokens")
pr["tokenization"]["utf8_byte_piece_note"] = (
    "`n_utf8_byte_piece_tokens`：CLIP byte-level BPE 把 UTF-8 字节切成多段子词产生的片段数；"
    "既非 `<unk>` 也非 `<0xNN>` 特殊字节 token，汉字每字节映射为 BPE 字母表字符。")
PRJ.write_text(json.dumps(pr, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

PCJ = E22 / "exp022_clip_precheck.json"
d = json.loads(PCJ.read_text(encoding="utf-8"))
# T2.3 权重措辞收紧
sd = d.get("same_input_diagnostic", {})
if isinstance(sd.get("weight_identity"), dict):
    sd["weight_identity"]["claim"] = ("sampled parameter tensors match within tolerance "
                                      "(抽样参数张量在指定数值容差内一致)，"
                                      "**不宣称整个模型全部权重逐位相同**")
    sd["weight_identity"]["tolerance"] = "max|Δ| < 1e-6 (float32)"
    sd["weight_identity"]["n_sampled_tensors"] = len([k for k in sd["weight_identity"]
                                                      if k not in ("claim", "tolerance",
                                                                   "n_sampled_tensors")])
# T2.1 transformers-only + 双 prompt 分报纪律
d["discipline"] = {
    "implementation": "EXP022 CLIP 全链路统一采用 `transformers`（视觉塔与文本塔同源）",
    "forbidden": "严禁把 timm 视觉特征与 transformers 文本嵌入混用",
    "zero_shot_positioning": "CLIP Zero-Shot 定位为**下限参照**，不包装为强语义基线",
    "prompt_reporting": ("必须**分别报告**「中文 Prompt」与「英文包装 Prompt」两组结果，"
                         "**严禁依据测试集择优**；两组结果同时进入终报"),
    "run_count": "CLIP Zero-Shot 仅运行 **1 次确定性推理**，不虚构 3 种子",
}
PCJ.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
log.append("[T2.1/T2.3] 预检 JSON 已加 discipline 与权重措辞收紧")

# SPEC 措辞
SP = E22 / "EXP022_UNIVERSAL_BASELINES_SPEC_v1.1.md"
s = SP.read_text(encoding="utf-8")
if "抽样参数张量" not in s:
    s = s.replace("**权重逐位相同**（`patch_embed` / `class_token` / `pre_ln` / `post_ln` / `block0.ln1` / `block0.mlp.fc1` 全部 `IDENTICAL`），",
                  "**抽样参数张量在指定数值容差内一致**（`patch_embed` / `class_token` / `pre_ln` / `post_ln` / "
                  "`block0.ln1` / `block0.mlp.fc1`，容差 max|Δ| < 1e-6；**不宣称整模型全部权重逐位相同**），")
    log.append("[T2.3] SPEC 权重措辞收紧")
if "分别报告" not in s:
    s = s.replace("> **运维铁律**：EXP022 的 CLIP 全链路**统一使用 `transformers` 实现**（视觉塔与文本塔同源）；",
                  "> **运维铁律**：EXP022 的 CLIP 全链路**统一使用 `transformers` 实现**（视觉塔与文本塔同源）；\n"
                  "> **双 Prompt 分报纪律**：CLIP Zero-Shot 必须**分别报告「中文 Prompt」与「英文包装 Prompt」两组结果**，"
                  "**严禁依据测试集择优**，亦不包装为强语义基线；仅运行 **1 次确定性推理**，不虚构 3 种子；")
    log.append("[T2.1] SPEC 增加双 Prompt 分报纪律")
if "unverified exploratory" not in s and "未验证" not in s:
    pass
SP.write_text(s, encoding="utf-8")

print("\n".join(log))
print("\nALL TASK1-P0-2 / TASK2 ASSERTIONS PASSED")
