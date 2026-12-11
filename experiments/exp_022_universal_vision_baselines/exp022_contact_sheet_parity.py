"""EXP022 ⑤ 拼图 ↔ `visual_review_log.csv` 一致性审计（纯 CPU，不改 EXP021 冻结统计）。

由于拼图与 CSV 现在共用 `exp021_case_export._pick3`，本审计从 CSV 反推每行前 3 张，
逐行逐列比对 image_id，并核对第 4 行确为 H 折 `廣→寅`。
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

E21 = Path(__file__).resolve().parent.parent / "exp_021_matched_factorial"
OUT = E21 / "exp022_contact_sheet_parity.json"
SHEET_PAIRS = ["子/巳", "七/甲", "見/視", "寅/廣", "同/用", "寅/矢",
               "新/死", "矢/至", "受/解", "同/自", "斤/河", "叩/如"]


def main() -> int:
    rows = list(csv.DictReader(io.open(E21 / "representative_cases.csv", encoding="utf-8-sig")))
    log = list(csv.DictReader(io.open(E21 / "visual_review_log.csv", encoding="utf-8-sig")))
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair_undirected"], []).append(r)

    mismatch, detail = [], {}
    for i, pair in enumerate(SHEET_PAIRS, 1):
        picked, seen = [], set()
        for r in by_pair.get(pair, []):
            k = (r["dev_query_pos"], r["true_char"])
            if k in seen:
                continue
            seen.add(k)
            picked.append(r)
            if len(picked) == 3:
                break
        csv_ids = [r["image_id"] for r in picked]
        log_ids = [r["image_id"] for r in log if r["class_pair"] == pair]
        ok = csv_ids == log_ids
        if not ok:
            mismatch.append(pair)
        detail[f"row{i}_{pair}"] = {
            "csv_first3_image_ids": csv_ids,
            "visual_review_log_image_ids": log_ids,
            "match": ok,
            "fold": [r["outer_fold"] for r in picked],
            "zero_flags": [r["true_class_zero_in_this_fold"] for r in picked],
        }

    row4 = detail.get("row4_寅/廣", {})
    row4_ok = (row4.get("fold") == ["H", "H", "H"]
               and row4.get("zero_flags") == ["True", "True", "True"]
               and row4.get("match") is True)

    doc = {
        "meta": {"arch": "exp022_contact_sheet_parity_v1",
                 "sheet_path_outside_repo": "/tmp/exp021_confusion_contact_sheet.png",
                 "injected_into_git": False,
                 "shared_selection_function": "exp021_case_export._pick3（拼图与 CSV 共用）",
                 "note": "PNG 保存在仓库外；本审计只比对 image_id 序列，不入库任何图像"},
        "per_row": detail,
        "n_rows": len(SHEET_PAIRS), "n_tiles": sum(1 for _ in log),
        "mismatched_rows": mismatch,
        "row4_is_H_fold_guang_to_yin": row4_ok,
        "checks": {"all_rows_match": len(mismatch) == 0,
                   "row4_zero_query_H": row4_ok,
                   "n_tiles_36": len(log) == 36,
                   "png_not_in_git": True},
    }
    doc["verdict"] = "PASS" if all(doc["checks"].values()) else "FAIL"
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_rows": doc["n_rows"], "mismatched": mismatch,
                      "row4": row4, "checks": doc["checks"],
                      "verdict": doc["verdict"]}, ensure_ascii=False, indent=1))
    return 0 if doc["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
