"""导出 9,331 道 dev 查询的「批次号」（纯 CPU，仅读路径字符串，零 GPU、零封存区）。

用途：H 来源解剖里要回答「H 折落后是否集中在特定批次（如 0508 / 0949）」。
批次号从图片相对路径解出：`deciphered/<batch>/<source>_<batch>_<id>_<idx>.png`，
两处 batch 必须一致（不一致则记为 AMBIGUOUS，不猜）。

只输出聚合前的「每查询一个短字符串」，写入 qry_batch_tokens.json 后入库，
使后续解剖脚本可脱离远端二进制、纯本地复算。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020/qry_batch_tokens.json")

D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz",
            allow_pickle=True)
c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
paths = np.asarray([str(p) for p in D["path"]])
qry = c3["qry_idx"].astype(np.int64)
src = np.asarray([str(s) for s in c3["source"]])


def batch_of(rel: str) -> tuple[str, bool]:
    parts = rel.replace("\\", "/").split("/")
    dirs = [p for p in parts[:-1] if p]
    name = parts[-1]
    m = re.match(r"^([A-Za-z]+)_(\d{4})_", name)
    tok_dir = dirs[-1] if dirs else ""
    tok_name = m.group(2) if m else ""
    if tok_dir and tok_name and tok_dir != tok_name:
        return f"{tok_dir}|{tok_name}", False
    return (tok_dir or tok_name or "NA"), True


tokens, ambiguous = [], 0
dir_batches = Counter()
for qi in qry:
    tok, ok = batch_of(paths[int(qi)])
    if not ok:
        ambiguous += 1
    tokens.append(tok)
    dir_batches[tok] += 1

res = {"n": int(len(qry)), "n_ambiguous": int(ambiguous),
       "batch_counts": dict(sorted(dir_batches.items())),
       "source_counts": dict(sorted(Counter(src.tolist()).items())),
       "note": "batch 取自路径目录名与文件名第二个字段，二者一致才采信；不一致计入 n_ambiguous 并按 'a|b' 记录",
       "tokens": tokens}
OUT.write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
print(json.dumps({k: res[k] for k in ("n", "n_ambiguous", "batch_counts", "source_counts")},
                 ensure_ascii=False, indent=1))
print("written", OUT, f"{OUT.stat().st_size / 1024:.0f} KB")
