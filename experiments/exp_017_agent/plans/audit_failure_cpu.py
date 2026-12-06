"""E11-1 失败归因抽检（纯 CPU；不连 GPU、不碰封存区、不用网络）。

能做：重建 prompt、重建 5×3 证据卡、黑图/清晰度检查、**卡↔支撑图一一对应校验**、
      选择分布、choice↔pred 一致性、A4 三臂对照。
不能做：打印模型原始输出文本 —— **视觉臂当时没有落盘 `raw`**（已登记为 F-9 缺陷）。
"""

from __future__ import annotations

import json
import random
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PKG = Path(__file__).resolve().parents[1]
REAL = PKG / "e11_1_real"
TAR = Path(tempfile.gettempdir()) / "e11_1_bundle.tar.gz"
EXTRACT = Path(tempfile.gettempdir()) / "e11_1_audit"

import sys
sys.path.insert(0, str(PKG.parents[0]))
sys.path.insert(0, str(PKG / "preflight"))

import importlib.util
spec = importlib.util.spec_from_file_location("vis", PKG / "preflight" / "run_e11_1_visual.py")
vis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vis)


def ensure_bundle() -> Path:
    root = EXTRACT / "e11_1_bundle"
    if root.exists():
        return root
    EXTRACT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR, "r:gz") as tf:
        tf.extractall(EXTRACT)
    return root


def img_stats(im: Image.Image) -> dict:
    a = np.asarray(im.convert("L"), dtype=np.float32)
    return {"mean": round(float(a.mean()), 2), "std": round(float(a.std()), 2),
            "min": int(a.min()), "max": int(a.max()),
            "is_black": bool(a.max() < 8), "is_flat": bool(a.std() < 1.0)}


def main() -> int:
    root = ensure_bundle()
    rows, patches, chars, root = vis.load_bundle(root)
    by_qid = {r["qid"]: r for r in rows}

    eps = {t: [json.loads(l) for l in (REAL / f"episodes_{t}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
           for t in ("k1", "A4_text_sub300", "A4_oneimg_sub300")}

    rng = random.Random(7)
    k1 = eps["k1"]
    fails = [e for e in k1 if e["status"] != "OK"]
    wrong = [e for e in k1 if e["status"] == "OK" and not e["correct"]]
    picks = rng.sample(fails, 5) + rng.sample(wrong, 5)

    out = {"source_arm": "k1", "n_fail_total": len(fails), "n_parsed_wrong_total": len(wrong),
           "cases": [], "raw_output_available": False,
           "F9": "visual arm did not persist model raw text; only status/choice were stored"}

    for e in picks:
        rec = by_qid[e["qid"]]
        q_img = vis.img(root, rec["row"])
        q_patch = np.asarray(patches[rec["row_mapped"]], dtype=np.float32)
        prompt = vis.prompt_stage1(rec, chars)
        c = {"qid": rec["qid"], "fold": rec["fold"], "label": rec["label"],
             "label_char": chars.get(str(rec["label"]), "?"),
             "status": e["status"], "choice": e["choice"], "final_ci": e["final_ci"],
             "pred_class": e["pred_class"], "pred_char": chars.get(str(e["pred_class"]), "?"),
             "correct": e["correct"], "c3_top1": rec["c3_top1"], "cands": [], "cards": [],
             "prompt_head": prompt.splitlines()[:9]}

        for ci, cand in enumerate(rec["cands"]):
            expected_support_row = cand["support_rows"][0]
            sup_src = np.asarray(Image.open(root / "images" / f"{expected_support_row}.png").convert("L")
                                 .resize((224, 224), Image.BICUBIC))
            trio = vis.candidate_card(root, patches, q_img, q_patch, rec, cand, ci, "primary")
            if trio is None:
                c["cards"].append({"ci": ci, "error": "card_builder returned None"})
                continue
            qp, sp, op = trio
            # 对齐校验：卡里的 support 必须等于“该候选注册支撑图”的直接裁剪
            expect_sp = vis.cb.upsample(vis.cb.crop_patch(
                np.repeat(sup_src[:, :, None], 3, axis=2), 0))
            aligned = list(np.asarray(sp).tobytes()) == list(np.asarray(expect_sp).tobytes())
            c["cands"].append({"ci": ci + 1, "class": cand["class"],
                               "char": chars.get(str(cand["class"]), "?"),
                               "prob": cand["prob"],
                               "support_row": expected_support_row,
                               "is_c3_top1": ci == 0,
                               "is_label": cand["class"] == rec["label"]})
            c["cards"].append({"ci": ci + 1, "query": img_stats(qp), "support": img_stats(sp),
                               "overlay": img_stats(op), "support_aligned": aligned,
                               "size": qp.size})
        c["chosen_is_cand1"] = (e["choice"] == 1)
        c["chosen_label_matches_label"] = (e["pred_class"] == rec["label"])
        out["cases"].append(c)

    # 选择分布
    def dist(arm: str) -> dict:
        d = {}
        for e in eps[arm]:
            d[e["choice"]] = d.get(e["choice"], 0) + 1
        return {str(k): v for k, v in sorted(d.items(), key=lambda kv: (kv[0] is None, kv[0]))}
    out["choice_distribution"] = {a: dist(a) for a in eps}

    # 卡片对齐总检
    all_aligned = all(cd.get("support_aligned") for c in out["cases"] for cd in c["cards"]
                      if "support_aligned" in cd)
    any_black = any(cd[k]["is_black"] for c in out["cases"] for cd in c["cards"]
                    if "support_aligned" in cd for k in ("query", "support", "overlay"))
    out["alignment_all_ok"] = all_aligned
    out["any_black_image"] = any_black

    (REAL / "FAILURE_AUDIT_CPU.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")

    lines = ["# E11-1 失败归因抽检（纯 CPU）", "",
             f"- 抽检源：`episodes_k1.jsonl`（n=2000）",
             f"- JSON 失败总数 **{len(fails)}**；解析成功但选错 **{len(wrong)}**", "",
             "## 能力边界（先说清楚）", "",
             "- ✅ 重建 prompt、重建 5×3 卡、黑图/清晰度、卡↔支撑图对齐、选择分布",
             "- ❌ **无法打印模型原始输出**：视觉臂当时只存了 `status`/`choice`，没存 `raw`",
             "  → 登记为缺陷 **F-9**（下轮必须落盘 `raw` + `prompt_hash`）", "",
             "## 抽检结论", "",
             f"- 卡片与候选支撑图**一一对应**：**{'全部通过' if all_aligned else '存在错位'}**",
             f"- 黑图/全平图：**{'有' if any_black else '无'}**", ""]
    for c in out["cases"]:
        lines.append(f"### qid {c['qid']}（{c['status']}）label={c['label']}({c['label_char']}) "
                     f"pred={c['pred_class']}({c['pred_char']}) choice={c['choice']} "
                     f"{'✅' if c['correct'] else '❌'}")
        lines.append("")
        lines.append("候选（含概率 / 是否 C3#1 / 是否真类）：")
        lines.append("")
        lines.append("| # | class | 字 | prob | C3#1 | 真类 | 支撑 row | 对齐 | 卡均值/σ |")
        lines.append("|---|---:|---|---:|:--:|:--:|---:|:--:|---|")
        for cand, card in zip(c["cands"], c["cards"]):
            st = card.get("support", {})
            lines.append(f"| {cand['ci']} | {cand['class']} | {cand['char']} | {cand['prob']} | "
                         f"{'✓' if cand['is_c3_top1'] else ''} | {'✓' if cand['is_label'] else ''} | "
                         f"{cand['support_row']} | {'✓' if card.get('support_aligned') else '✗'} | "
                         f"{st.get('mean')}/{st.get('std')} |")
        lines.append("")
    lines += ["## 选择分布（cheating 检测：模型是否总选某一位）", "", "```json",
              json.dumps(out["choice_distribution"], ensure_ascii=False, indent=2), "```", ""]
    (REAL / "FAILURE_AUDIT_CPU.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[:30]))
    print(f"\nwrote {REAL/'FAILURE_AUDIT_CPU.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
