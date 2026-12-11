"""EXP021 代表性错误案例导出 + 拓片对照拼图（纯 CPU，远端运行；拼图严禁入 Git）。

产出：
  /home/lhdx/r08/exp021/representative_cases.csv     （入库）
  /tmp/exp021_confusion_contact_sheet.png            （**不入库**，供肉眼核验）
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

R = Path("/home/lhdx/data/LZ/repo")
W20 = Path("/home/lhdx/r08/exp020")
W21 = Path("/home/lhdx/r08/exp021")
CACHE = W20 / "cache/hust224_gray_u8.npy"
HUST = Path("/home/lhdx/data/LZ/data/HUST-OBC")
SOURCES = ["X", "G", "H", "L"]
SEEDS = ("42", "43", "44")
ARM = "E3-SupCon"
TOP_PAIRS = 15
SHEET_PAIRS = 12


def laplacian_var(g: np.ndarray) -> float:
    f = g.astype(np.float32)
    lap = (-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:])
    return float(lap.var())


def main() -> int:
    blob = json.loads((W21 / "exp021_predictions.json").read_text(encoding="utf-8"))
    sh = blob["shared"]
    y = np.asarray(sh["y"], dtype=np.int64)
    qsrc = np.asarray(sh["qsrc"])
    qgrp = np.asarray(sh["qgrp"])
    names = {int(k): v for k, v in json.loads(
        (W20 / "class_names_118.json").read_text(encoding="utf-8"))["names"].items()}
    toks = [str(x) for x in json.loads(
        (W20 / "qry_batch_tokens.json").read_text(encoding="utf-8"))["tokens"]]
    split = json.loads((W20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz",
                allow_pickle=True)
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    paths = np.asarray([str(p) for p in D["path"]])
    qry = c3["qry_idx"].astype(np.int64)
    rel = [paths[int(q)] for q in qry]              # 每条 dev 查询的相对路径

    # P0-3：逐折的类训练查询数（不再用四折最小值替代当前折）
    n_c_fold = {}
    for k in SOURCES:
        tr = np.asarray(split["outer"][k]["train"], dtype=np.int64)
        cnt = Counter(y[tr].tolist())
        n_c_fold[k] = {int(c): int(cnt.get(int(c), 0)) for c in np.unique(y).tolist()}
    n_c_min = {c: min(v[c] for v in n_c_fold.values()) for c in n_c_fold[SOURCES[0]]}

    preds = {s: np.asarray(blob["arms"][s][ARM], dtype=np.int64) for s in blob["arms"]}
    wr = defaultdict(lambda: defaultdict(list))       # (true,pred) -> {seed: [idx, ...]}
    for s in SEEDS:
        for i in np.flatnonzero(preds[s] != y):
            wr[(int(y[i]), int(preds[s][i]))][s].append(int(i))

    # Top-N 方向性对（按 3 种子均值频次）
    cnt = Counter()
    for (t, p), d in wr.items():
        cnt[(t, p)] = sum(len(v) for v in d.values())
    ranked = sorted(cnt.items(), key=lambda kv: -kv[1])
    merged = defaultdict(list)
    for (t, p), _ in ranked:
        merged[tuple(sorted((t, p)))].append((t, p))
    pair_list = []
    for up, dirs in sorted(merged.items(), key=lambda kv: -sum(cnt[x] for x in kv[1])):
        if len(pair_list) >= TOP_PAIRS:
            break
        pair_list.append(up)

    def _zero_flag(i: int, t: int) -> bool:
        """该样本的真实类在**它所属外层折**训练集里是否为 0 条（折级精确，非全局类清单）。"""
        return int(n_c_fold[str(qsrc[int(i)])].get(int(t), 0)) == 0

    def _dirs_zero_first(t0: int, p0: int) -> list[tuple[int, int]]:
        """先给「该方向存在折级零样本样本」的方向（P0-2：第 4 行必须是 廣→寅 而非 寅→廣）。"""
        cand = [(t0, p0), (p0, t0)]

        def key(d):
            seq = [i for s_ in SEEDS for i in wr.get(d, {}).get(s_, [])]
            return (not any(_zero_flag(i, d[0]) for i in seq), d)
        return sorted(cand, key=key)

    def _ordered(t: int, p_: int) -> list[int]:
        """方向 (t -> p_) 下的索引序列：**折级零样本优先**，其余按种子/位置顺序。"""
        seq: list[int] = []
        for s in SEEDS:
            for i in wr.get((t, p_), {}).get(s, []):
                if int(i) not in seq:
                    seq.append(int(i))
        return sorted(seq, key=lambda i: (not _zero_flag(i, t), i))

    def _pick3(up):
        """**唯一共用选择函数**：返回该无序对在拼图中展示的 3 个错判索引。
        拼图与 `visual_review_log.csv` 必须都通过它取得样本，杜绝两处顺序不一致。"""
        idx = []
        for (t, p_) in _dirs_zero_first(up[0], up[1]):
            for i in _ordered(t, p_):
                if i not in idx:
                    idx.append(int(i))
        return idx[:3]

    cache = np.load(CACHE, mmap_mode="r")
    rows = []
    for up in pair_list:
        for (t, p) in _dirs_zero_first(up[0], up[1]):
            dd = wr.get((t, p), {})
            # 每条样本自己的命中种子数（同一 image 在该方向上被几个种子判错）
            idx_hits = defaultdict(int)
            for s in SEEDS:
                for i in dd.get(s, []):
                    idx_hits[int(i)] += 1
            _seed_of = defaultdict(list)
            for s in SEEDS:
                for i in dd.get(s, []):
                    _seed_of[int(i)].append(s)
            for i in _ordered(t, p):
                for s in _seed_of[int(i)]:
                    g = np.asarray(cache[int(i)], dtype=np.uint8)   # 缓存按「位置」索引，不是 image_id
                    f = g.astype(np.float32)
                    ink = float((f < 128).mean())
                    try:
                        with Image.open(HUST / rel[i]) as im:
                            w0, h0 = im.size
                    except Exception:                    # noqa: BLE001
                        w0 = h0 = -1
                    rows.append({
                        "pair_undirected": f"{names.get(int(up[0]), '?')}/{names.get(int(up[1]), '?')}",
                        "true_id": int(t), "true_char": names.get(int(t), "?"),
                        "pred_id": int(p), "pred_char": names.get(int(p), "?"),
                        "image_id": int(qry[i]), "rel_path": rel[i],
                        "dev_query_pos": int(i),
                        "source": str(qsrc[i]), "batch": toks[i], "group_id": str(qgrp[i]),
                        "wrong_in_seeds": s, "n_seeds_wrong_same_pair": int(idx_hits[int(i)]),
                        "n_train_queries_of_true_class_min_over_folds": int(n_c_min.get(int(t), -1)),
                    "outer_fold": str(qsrc[i]),
                    "n_train_true_this_fold": int(n_c_fold[str(qsrc[i])].get(int(t), -1)),
                    "n_train_pred_this_fold": int(n_c_fold[str(qsrc[i])].get(int(p), -1)),
                    "true_class_zero_in_this_fold": bool(n_c_fold[str(qsrc[i])].get(int(t), 0) == 0),
                    "pred_class_zero_in_this_fold": bool(n_c_fold[str(qsrc[i])].get(int(p), 0) == 0),
                        "orig_width": w0, "orig_height": h0,
                        "contrast_std": round(float(f.std()), 2),
                        "ink_ratio_lt128": round(ink, 4),
                        "sharpness_lapvar": round(laplacian_var(g), 2),
                        "is_zero_query_class": bool(int(n_c_min.get(int(t), 0)) == 0),
                })
    fields = list(rows[0].keys())
    with (W21 / "representative_cases.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"representative_cases.csv: {len(rows)} 行 / {len(pair_list)} 个无序对")

    # ---------------- 拼图（不入库） ----------------
    TILE, PAD, LBL = 224, 6, 22
    cols = 3 + 2 + 2                            # 3 错判 + 2 真类参考 + 2 误判类参考
    W_ = cols * (TILE + PAD) + 190
    H_ = SHEET_PAIRS * (TILE + PAD) + 40
    sheet = Image.new("L", (W_, H_), 255)
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 10), "EXP021 E3-SupCon residual errors | cols: 3 wrong tiles | 2 true-class refs | "
                         "2 pred-class refs", fill=0)

    def put(idx, im224):
        return Image.fromarray(np.asarray(im224, dtype=np.uint8)).resize((TILE, TILE))

    # 每类的参考图（该类的 dev 查询前三张，最好来自非 outer 折；这里简单取全部）
    cls_pool = defaultdict(list)
    for i in range(len(y)):
        cls_pool[int(y[i])].append(i)
    for r, up in enumerate(pair_list[:SHEET_PAIRS]):
        y0 = 40 + r * (TILE + PAD)
        # 错判样本（该无序对下取最多 3 个错误索引；**折级零样本优先**）
        err_idx = _pick3(up)
        t_id, p_id = up[0], up[1]
        refs_t = [i for i in cls_pool[t_id] if i not in err_idx][:2]
        refs_p = [i for i in cls_pool[p_id] if i not in err_idx][:2]
        dr.text((4, y0 + TILE // 2), f"{names.get(int(t_id), '?')}\n<->\n{names.get(int(p_id), '?')}",
                fill=0)
        for c, i in enumerate(err_idx + refs_t + refs_p):
            x0 = 190 + c * (TILE + PAD)
            sheet.paste(put(c, cache[int(i)]), (x0, y0))
            tag = "ERR" if c < len(err_idx) else ("TRUE" if c < len(err_idx) + 2 else "PRED")
            dr.text((x0 + 2, y0 + TILE - 12), tag, fill=0)
    out_png = Path("/tmp/exp021_confusion_contact_sheet.png")
    try:
        sheet.save(out_png)
    except OSError:
        out_png = Path(str(out_png).replace("/tmp", "/home/lhdx/r08/exp021"))
        sheet.save(out_png)
    print("contact sheet:", out_png, f"({W_}x{H_})")

    # 汇总
    summ = {"n_cases": len(rows), "n_pairs": len(pair_list),
            "pairs": [f"{names.get(int(a), '?')}/{names.get(int(b), '?')}" for a, b in pair_list],
            "sheet_local_remote_path": str(out_png)}
    (W21 / "representative_cases_summary.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())