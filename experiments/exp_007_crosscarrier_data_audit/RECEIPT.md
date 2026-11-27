# RECEIPT — exp_007_crosscarrier_data_audit（GATE X1）

> 分支：`exp/007-crosscarrier-data-audit`（基线 `3a6c31c`）｜执行方式：**纯 CPU**（`CUDA_VISIBLE_DEVICES=""`），零 GPU 占用
> 数据：`Jiandu-254 v1.0`（清单 SHA256 `0a03b482…48178` 校验通过）+ `HUST-OBC/deciphered`（77,064 张）
> 封存：`val_agent` 继续物理封存；`test_frozen` 已降级为 **EXPOSED_BENCHMARK_SPLIT**；HUST **`Y`（殷契文渊）继续封存**（仅统计，不进任何开发折）
> 未执行任何 `shutdown` / `reboot`

## 0. 门控与结论总表

| 编号 | 核查项 | 结果 | 判定 |
|---|---|---|---|
| **X0** | P0 合规修复 | `train_baseline.py` 默认**不再评估** `test_frozen`，新增 `--allow-test-frozen`；单测 `tests/test_no_test_frozen_default.py` **6/6 PASS**；`experiments/AUDIT_LOG.md` 已落盘且**未改动** exp_006a 原始日志 | ✅ **PASS** |
| **X1** | 共同字与来源覆盖 | 142 共同字；`X 2,836 / G 2,459 / H 3,456 / L 917 / Y 171`；`non_Y ≥ 15` 的类 **129**；**`CC_unified_10shot` = 129 类（≥100 ✓）** | ✅ **PASS** |
| **X2** | 防泄漏与近重复分组 | SHA256 重复组 **6**；`dHash ≤ 4` 边 **1,034** → 连通分量 **8,949**（9,668 张开发图）；跨库 `Jiandu ↔ HUST` SHA256 重复 **0**；所有协议 `support_groups ∩ query_groups == ∅`、`Y` 源开发折计数 **0** | ✅ **PASS** |
| **X3** | 冻结产物与复核包 | `crosscarrier_v1_manifest.csv.gz` **567.8 KB**，解压态权威 SHA256 **`5c985ca80c0a6057fb4b7517ce00cca84f52b0e25bf264b22ccca795573ddc66`**（9,614 行）；`crosscarrier_142_review.csv`、`crosscarrier_142_contact_sheet.png`（2.72 MB）均已生成 | ✅ **PASS** |

**GATE X1 = PASS** → 跨载体数据契约冻结完成，可进入 `exp_008`（1/5/10-shot CV 基线，GATE X2）。

---

## 1. X0：P0 合规修复

### 1.1 代码修复

| 项 | 修复前 | 修复后 |
|---|---|---|
| `test_frozen` 评估 | 收尾**无条件**执行（exp_006a 事故根因） | 默认**跳过**，仅 `--allow-test-frozen` 显式开启 |
| `--export-logits` 默认分区 | `train_policy / val_model / test_frozen` | `train_policy / val_model`（仅显式开关才追加 `test_frozen`） |
| summary 记录 | 必写 test 指标 | 默认写 `{"skipped": true, "reason": "…EXPOSED_BENCHMARK_SPLIT…"}`，并打印 `[skip]` 日志 |

### 1.2 单测（`tests/test_no_test_frozen_default.py`）

```
[PASS] 存在 --allow-test-frozen 且为 store_true
[PASS] 默认值不是 True（未出现 default=True）
[PASS] 存在至少一处 test_frozen 构造 — 1 处
[PASS] 所有 test_frozen 构造都被 --allow-test-frozen 保护 — [True]
[PASS] 默认分支写出 test_frozen={'skipped': True}
[PASS] AST 找到 test_frozen 构造（用于对照） — 1 处
ALL X0 COMPLIANCE CHECKS PASSED
```

### 1.3 `experiments/AUDIT_LOG.md`（新增，只增不改）

- **A-001**：完整记录 exp_006a 中 `ConvNeXt_80_s42` / `Swin_80_s42` 各触发一次 `test_frozen` 评估（5,919 张）、
  未参与任何选参/调参/路由决策的证据、`val_agent` 零访问、以及正式状态声明：
  > `test_frozen` = **`EXPOSED_BENCHMARK_SPLIT` — NOT PRISTINE CONFIRMATION SET**
- **A-002**：封存状态总表（`agent_train` 已开闸 / `val_agent` 封存 / `test_frozen` EXPOSED / HUST `Y` 封存）

---

## 2. X1：142 共同字的来源分布矩阵

（完整 142 行见 `results/source_class_matrix.csv`）

| 来源 | 含义 | 142 共同字上的图像数 | 角色 |
|---|---|---:|---|
| **X** | 新编甲骨文合集 | **2,836** | 开发源 |
| **G** | 国学大师 | **2,459** | 开发源 |
| **H** | HWOBC | **3,456** | 开发源 |
| **L** | 甲骨文六位数字码 | **917** | 开发源 |
| **Y** | 殷契文渊 | **171** | **封存确认源（不进任何开发折）** |
| — | **合计** | **9,839**（开发 9,668 + Y 171） | — |

### 2.1 覆盖阈值统计

| 条件 | 类数 |
|---|---:|
| `non_Y_total ≥ 15`（可支撑 10-shot 支持 + ≥5 查询） | **129** |
| `non_Y_total ≥ 10` | 130 |
| 至少 **2** 个开发源有图（可做 LOSO） | **135** |
| 至少 **3** 个开发源有图 | 125 |
| `Y` 源有图的类 | **125**（共 171 张，平均 1.37 张/类） |

### 2.2 统一 K-shot 类集合

**`CC_unified_10shot` = 129 类**（判据：开发源中 ≥10 个独立 `group_id` 且开发图像 ≥15 张）。
`1-shot / 5-shot / 10-shot` 三档在该集合上**完全可构造**（1-shot 129、5-shot 129、10-shot 129）
→ `exp_008` 的三档 shot 结果可在**完全相同类集合**上公平对比。
**未为凑数放宽防泄漏标准**：129 < 142 的 13 个类因独立 `group_id` 不足或开发图像 <15 被排除（明细见 `crosscarrier_142_review.csv` 的 `mapping_status`）。

---

## 3. X2：近重复分组与防泄漏断言

### 3.1 分组统计（`HUST-OBC` 142 类，仅开发源 X/G/H/L）

| 指标 | 数值 |
|---|---:|
| 参与分组的开发源图像 | **9,668** |
| SHA256 完全相同组数 | **6** |
| `dHash ≤ 4` 近似重复边数 | **1,034** |
| 连通分量（`group_id`）数 | **8,949** |
| 被抽样上限截断的类（>600 张） | **0** |
| **跨库 `Jiandu ↔ HUST` SHA256 精确重复** | **0** |

### 3.2 协议 A：Leave-One-Source-Family-Out（4 折，`Y` 物理隔离）

| 留出源 | 支持集（其余 3 源） | 查询集（留出源） | **被剔除的跨源近重复图** |
|---|---:|---:|---:|
| X | 6,654 | 2,810 | **149** |
| G | 7,000 | 2,451 | **162** |
| H | 6,054 | 3,456 | **103** |
| L | 8,688 | 896 | **29** |
| 合计 | — | — | **443** |

> **关键发现**：有 **443 张**开发源图像与"留出源"中的图像属于同一近重复连通分量（跨来源同拓片/同底片），
> 若不分组就会造成**跨折泄漏**。这些图在对应折中被整组剔除，而不是删库。

### 3.3 协议 B：同源 `group_id` 隔离

| 来源 | 支持集 | 查询集 |
|---|---:|---:|
| X | 910 | 790 |
| G | 660 | 611 |
| H | 1,190 | 1,126 |
| L | 80 | 48 |

### 3.4 硬断言（脚本内 `assert`，全部通过）

- `support_groups ∩ query_groups == ∅`（协议 A 与 B 逐折检查）
- 跨折来源零泄漏（`support` 中不含留出源）
- `Y` 源在开发折中计数严格为 **0**

---

## 4. X3：冻结产物

| 文件 | 体积 | 说明 |
|---|---:|---|
| `crosscarrier_v1_manifest.csv.gz` | **567.8 KB** | 确定性冻结清单（gzip `mtime=0`、LF），9,614 行（9,668 图 − 跨源重复合并后的池） |
| `crosscarrier_v1_manifest.sha256` | 0.1 KB | **解压态权威 SHA256 = `5c985ca8…ddc66`** |
| `source_class_matrix.csv` | 4.6 KB | 142 行 × 12 列来源矩阵 |
| `crosscarrier_142_review.csv` | 6.6 KB | 人工复核表（含 `distinct_groups_dev`、`in_unified_10shot`、`mapping_status`） |
| `crosscarrier_142_contact_sheet.png` | **2.72 MB** | 142 类 × (2 Jiandu + 2 HUST) 拼图，供 2 分钟目视排查错映 |
| `gate_x1_summary.json` | 1.8 KB | 本节全部数值与断言结果 |

---

## 5. 途中修掉的问题

1. **协议 A 断言失败**（`支持/查询 group_id 交叠`）：根因是**跨来源近重复确实存在**（X 与 G 可能含同一拓片）。修复方式不是放松断言，而是**把与查询共享 `group_id` 的支持图整组剔除**，并把这个剔除量（443 张）作为**重要发现**上报——这正是 `group_id` 防泄漏机制的价值证明。
2. **HUST 目录名→汉字映射**：部分目录为 `X_1234` 形式，需回退到数字 id 查 `ID_to_chinese.json`。
3. **dHash 分组复杂度**：对 >600 张的类设有抽样上限（本轮 **0 个类**触发上限，故分组为全量精确）。

---

## 6. 对 `exp_008` 的交接

1. **类集合**：`CC_unified_10shot` = **129 类**（1/5/10-shot 共用同一集合，保证公平）。
2. **两套协议**：LOSO 4 折（跨来源泛化）+ 同源 group-disjoint（同来源低资源），`Y` 源仅用于最终一次性确认。
3. **防泄漏**：所有切分必须使用 `group_id`；与查询同组的支持图必须剔除（本轮已量化：443 张 / 4 折）。
4. **风险提示**：`L` 源查询池仅 896 张、协议 B 的 `L` 折仅 48 张查询，**统计功效很低**，报告中须标注样本量；`Y` 源 125 类仅 171 张（平均 1.37 张/类），**只能作定性确认**，不能作为定量指标来源。
5. **`test_frozen` 不可再用**作 pristine 确认集（见 AUDIT_LOG A-001）。

---

## 7. 产物清单（已提交）

`SPEC.md`、`RECEIPT.md`、`experiments/AUDIT_LOG.md`、
`results/{source_class_matrix.csv, crosscarrier_142_review.csv, crosscarrier_v1_manifest.csv.gz, crosscarrier_v1_manifest.sha256, gate_x1_summary.json}`、
`results/crosscarrier_142_contact_sheet.png`（2.72 MB ≤3 MB）；
代码：`data/build_crosscarrier_contract.py`、`tests/test_no_test_frozen_default.py`、`train_baseline.py`（合规修复）。
**未提交**：任何原始图像、checkpoint、npz。
