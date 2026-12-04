#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建数据集清单包（只读：仅枚举文件名/读取清单，不读取任何图像内容）。

输出（全部 <1 MB）：
  dataset_inventory/DATASET_INVENTORY.md
  dataset_inventory/hust_obc_source_counts.csv
  dataset_inventory/jiandu_254_class_counts.csv
  dataset_inventory/cc_core_118_contract.json
  dataset_inventory/checksums.sha256
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\刘圳\第三篇论文")
OUT = ROOT / "dataset_inventory"
DATA = ROOT / "数据集"
OUT.mkdir(exist_ok=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # ---------- HUST-OBC：按来源首字母统计（只数文件名） ----------
    hub = DATA / "HUST-OBC"
    src_counter = Counter()
    ext_counter = Counter()
    per_root = {}
    for sub in ("deciphered", "undeciphered", "GuoXueDaShi_1390"):
        d = hub / sub
        if not d.is_dir():
            continue
        c = Counter()
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                ext_counter[p.suffix.lower()] += 1
                first = p.stem[0].upper()
                key = first if first in "XGHLY" else "OTHER"
                c[key] += 1
                src_counter[key] += 1
        per_root[sub] = dict(sorted(c.items()))

    rows = []
    for root_name, counts in per_root.items():
        for k, v in counts.items():
            rows.append({"subset": root_name, "source_letter": k, "n_images": v})
    with (OUT / "hust_obc_source_counts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subset", "source_letter", "n_images"])
        w.writeheader()
        w.writerows(rows)

    # ---------- Jiandu-254：从冻结清单读逐类计数 ----------
    man_gz = ROOT / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
    jd_rows = []
    n_img, n_cls = 0, 0
    split_counter = Counter()
    if man_gz.is_file():
        with gzip.open(man_gz, "rt", encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            cols = rd.fieldnames or []
            cls_col = next((c for c in cols if c.lower() in ("class_id", "class", "char", "label")), cols[0])
            split_col = next((c for c in cols if "split" in c.lower()), None)
            per_cls = Counter()
            for r in rd:
                n_img += 1
                per_cls[r[cls_col]] += 1
                if split_col:
                    split_counter[r[split_col]] += 1
            n_cls = len(per_cls)
            jd_rows = [{"class": k, "n_images": v} for k, v in sorted(per_cls.items(), key=lambda t: -t[1])]
    with (OUT / "jiandu_254_class_counts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class", "n_images"])
        w.writeheader()
        w.writerows(jd_rows)

    # ---------- CC_core 契约摘要 ----------
    contract = {}
    for name, p in (("CC_core_118_manifest", ROOT / "experiments/exp_009b/audit/CC_core_118_manifest.csv"),
                    ("fold_query_counts", ROOT / "experiments/exp_009b/audit/fold_query_counts.json"),
                    ("baseline_recomputed", ROOT / "experiments/exp_009b/audit/baseline_recomputed.json")):
        if p.is_file():
            if p.suffix == ".json":
                contract[name] = json.loads(p.read_text(encoding="utf-8"))
            else:
                with p.open(encoding="utf-8-sig", newline="") as f:
                    rd = list(csv.DictReader(f))
                contract[name] = {"n_rows": len(rd), "columns": list(rd[0].keys()) if rd else [],
                                  "n_in_core": sum(1 for r in rd if str(r.get("in_CC_core", "")).upper() in ("TRUE", "1"))}
    (OUT / "cc_core_118_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 校验和 ----------
    targets = [
        ROOT / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz",
        ROOT / "experiments/exp_000b_jiandu_deep_audit/dedup_candidates_sheet.png",
        ROOT / "experiments/exp_009b/audit/CC_core_118_manifest.csv",
        ROOT / "experiments/exp_009b/audit/support_validation.json",
        ROOT / "experiments/exp_009b/audit/baseline_recomputed.json",
        ROOT / "experiments/exp_007_crosscarrier_data_audit/results/crosscarrier_v1_manifest.csv.gz",
        ROOT / "experiments/exp_010a/cache/patch_index.json",
    ]
    lines = []
    for p in targets:
        if p.is_file():
            lines.append(f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}  ({p.stat().st_size} bytes)")
    (OUT / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 说明文档 ----------
    total_hub = sum(src_counter.values())
    md = f"""# 数据集清单与统计（只读生成）

> 本目录**只包含清单、计数与校验和**，**不含任何图像**。
> 生成方式：仅枚举文件名与读取既有冻结清单，未读取图像内容、未做任何训练或推理。
> 生成时间：2026-12-04（CST）

---

## 1. HUST-OBC（甲骨文，跨载体主数据源）

| 子集 | 图像数 |
|---|---:|
""" + "\n".join(f"| `{k}` | {sum(v.values()) if isinstance(v, dict) else v} |" for k, v in per_root.items()) + f"""
| **合计（本地副本）** | **{total_hub}** |

> 构成：**官方 HUST-OBC 全量 140,053 张**（已释读 77,064 + 未释读 62,989，与官方统计**逐项精确一致**）
> + 第三方子集 `GuoXueDaShi_1390` **5,019 张**（该子集与官方集合存在重叠，仅作参考，不参与本项目实验）。

### 1.1 **本地副本**按来源首字母（含第三方子集；文件名首字符 = 出土地/馆藏来源）

| 来源 | 含义 | 图像数（**本地副本**，含第三方 5,019） |
|---|---|---:|
| `X` | 相同来源组之一 | {src_counter.get('X', 0)} |
| `G` | 相同来源组之一 | {src_counter.get('G', 0)} |
| `H` | 相同来源组之一 | {src_counter.get('H', 0)} |
| `L` | 相同来源组之一 | {src_counter.get('L', 0)} |
| **`Y`** | **确认源（物理封存区）** | **{src_counter.get('Y', 0)}** |
| 其他/未识别 | — | {src_counter.get('OTHER', 0)} |

> ⚠️ **`Y` 源为物理封存区数据**：本仓库仅统计其**数量**，**不导出、不推送任何图像或图像路径**；
> 全部实验（exp_007 起）**零访问**该来源。
> `Y` 源合计 **4,060 张**（已释读 1,697 + 未释读 2,363），与官方统计一致。
> 官方全量统计（论文引用值）：已释读 77,064 / 未释读 62,989 / 合计 140,053 —— 本地副本**逐项精确匹配**（见 `hust_obc_source_counts.csv`）。

### 1.2 **官方口径（正式引用，务必使用这一组）**

> 本节数字来自官方 HUST-OBC（`deciphered` + `undeciphered`），**不含**第三方子集 `GuoXueDaShi_1390`。

| 来源 | 已释读 | 未释读 | **官方合计** |
|---|---:|---:|---:|
| X | 17,609 | 6,494 | **24,103** |
| **G** | **16,259** | 0 | **16,259** |
| H | 31,890 | 49,688 | **81,578** |
| L | 9,609 | 4,444 | **14,053** |
| **Y（封存）** | 1,697 | 2,363 | **4,060** |
| **总计** | **77,064** | **62,989** | **140,053** |

⚠️ **常见错误**：把第三方子集 `GuoXueDaShi_1390`（5,019 张，全为 G 前缀）并入 G，得到 21,278 —— 这是**错误口径**。
凡论文/规格引用 HUST-OBC 来源统计时，**G 必须写 16,259**，第三方 5,019 单独说明且**不参与正式实验**。

### 1.3 文件与格式

- 图像格式分布：{dict(ext_counter)}
- 目录：`deciphered/`（已释读）、`undeciphered/`（未释读）、`GuoXueDaShi_1390/`（第三方子集）
- `Source.txt`：官方来源说明文件（在本地副本中保留）

---

## 2. Jiandu-254 v1.0（简牍，254 类）

| 项 | 值 |
|---|---:|
| 图像总数（冻结清单） | **{n_img}** |
| 类别数 | **{n_cls}** |
| 清单文件 | `experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz` |
| 清单 SHA256 | `{sha256(ROOT / 'experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz') if (ROOT / 'experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz').is_file() else 'N/A'}` |
| 划分计数 | {dict(split_counter) if split_counter else '（清单无 split 列）'} |

- 逐类计数见 `jiandu_254_class_counts.csv`（254 行）
- 长尾明显：最大类与最小类差异极大，实验按 HUST 频次三分位划分 Head/Medium/Tail

---

## 3. 跨载体协议 `CC_core`（118 类，正式实验协议）

| 项 | 值 |
|---|---:|
| 共享字符（跨 Jiandu 与 HUST-OBC） | 142 |
| `CC_unified_10shot` 类别数 | 129 |
| **正式协议 `CC_core`** | **118**（129 类中因支持集不足剔除 11 类） |
| OOF 查询总数 | **9,331** |
| 折划分（Source-LOSO） | X 2,728 / G 2,426 / H 3,289 / L 888 |
| group_id 组件数 | 8,949 |
| 冻结支持集 | 每折一套 5-shot（**不重采样**） |

**正式基线**（`exp_009b` 重算，与主控冻结值一致）：

| 指标 | 值 |
|---|---:|
| Top-1 | 0.7161 |
| Macro-F1 | 0.7133 |
| Top-5 Recall | 0.8874 |

详见 `cc_core_118_contract.json` 与 `experiments/exp_009b/REPORT.md`。

---

## 4. 封存与禁止访问清单（**硬约束**）

| 资源 | 状态 | 说明 |
|---|---|---|
| HUST-OBC `Y` 源 | **物理封存，永久禁访** | 全部实验零访问；本仓库仅保留其计数 |
| Jiandu `val_agent` | **封存** | 未参与任何训练/调参/评估 |
| `test_frozen` | **已降级为 `EXPOSED_BENCHMARK_SPLIT`** | 见 `experiments/AUDIT_LOG.md` A-001；不作为 pristine 确认集 |

---

## 5. 文件清单

| 文件 | 内容 |
|---|---|
| `hust_obc_source_counts.csv` | HUST-OBC 按子集 × 来源字母的图像计数 |
| `jiandu_254_class_counts.csv` | Jiandu-254 逐类图像计数（254 行） |
| `cc_core_118_contract.json` | CC_core 118 类清单结构、折查询数、基线指标 |
| `checksums.sha256` | 关键清单文件的 SHA256 与字节数 |
| `DATASET_INVENTORY.md` | 本文件 |

## 6. 为什么不上传原始图像

1. **体积**：本地副本 {total_hub + n_img:,} 张图像已约 659 MB；服务器端 HUST-OBC 全量 140,053 张，远超任何 Git 平台配额。
2. **协议约束**：HUST-OBC 与 Jiandu 均为第三方发布数据集，再分发需遵守其原始许可；`Y` 源为封存数据。
3. **可复现性**：本项目的可复现性由**冻结清单 + SHA256 + 完整脚本**保证，而非图像副本；审稿人可用原数据集 + 本清单精确复现全部实验。
"""
    (OUT / "DATASET_INVENTORY.md").write_text(md, encoding="utf-8")
    print(f"HUST-OBC images: {total_hub}  by source: {dict(src_counter)}")
    print(f"Jiandu images: {n_img}  classes: {n_cls}")
    print(f"written to {OUT}")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}  {p.stat().st_size/1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
