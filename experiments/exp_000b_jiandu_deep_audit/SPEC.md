# SPEC: exp_000b_jiandu_deep_audit (P0 Data Gap Forensics & P0-Matrix Fetch Upgrade)

## 1. 算力路由与运行控制
- **运行模式**：`DATA_AUDIT_LOCAL`（纯本地 CPU 只读分析 + 脚本开发自检）
- **目标机器**：本地 Windows 电脑（暂不连接 `ssh lab-3090`，等待用户预约放行后再触发 Phase B）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=""`（零 GPU 占用）
- **数据路径**：
  - 本地只读源目录：`D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254`
  - 远程目标变量约定：脚本内一律读取 `$DATA_ROOT`（未设则报错退出码 4，严禁硬编码个人路径）
- **断点续传 / 断点续训**：`fetch_and_verify_data.sh` 内全部拉取指令强制启用断点续传（`curl -C -` / `wget -c` / `huggingface-cli` / `git lfs`）
- **自动关机**：`OFF`（全项目 `lab-3090` 永不执行 `shutdown` / `reboot`）
- **耗时与止损红线**：本地全量审计脚本须在 5 分钟内跑完；若缺失 209 张 test 文件的源目录中存在明显系统性类别清零或严重偏差，立即在回执顶部标红预警。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/000-data-prep`（commit `c6c6635`）
- **本次审计与改动目标（直击 GPT 审查 3 项 P0 阻塞点）**：
  1. **破解 P0-1（test 缺失 209 张异常）**：量化 300 张缺失文件（尤其 `test` 3.532% 缺失率）的类别与 `source_id` 聚集度，判定究竟是偶发拷贝遗漏、特定整简整批丢失，还是某类难字被系统性筛除；
  2. **破解 P0-2（99,852 → 58,509 筛选差额）**：从源目录自带的 `reports\` 元数据中提取原始筛选漏斗，形成可写入论文 Data Section 的透明处理链；
  3. **破解 P0-3（source_id 粒度与 AgentEligible 覆盖率）**：验证在严格 `source_id` 零交叠的五分区二次切分下，253 类中有多少类满足 `AgentEligible(c) = (G_c^backbone >= 2 AND G_c^policy >= 2)`，避免强行覆盖破坏 Group Split；
  4. **升级 Phase B 全免审批拉取脚本**：同步纳入 GPT 审定的最新优先级矩阵（P0：`Jiandu-253` + `UDA-HS-1K` + `CHUBS`；P0 备选/P1：`HUST-OBC`、`OBIMD`；P2：`EVOBC`）。

## 3. 核心架构与代码接口

### 3.1 涉及新增/修改的文件路径
- `data/audit_jiandu_deep.py`（新增）：完成 P0-1/P0-2/P0-3/Level 1-2 去重候选的全量本地审计，输出产物均写入 `experiments/exp_000b_jiandu_deep_audit/`：
  - `funnel_summary.json`（由 `reports\` 解析出的建库筛选漏斗）
  - `missing_300_audit.csv` 与 `missing_class_summary.csv`（逐条与按类汇总，含 `manifest_test_count, actual_test_count, missing_test_count, missing_rate, missing_source_count`）
  - `five_way_split_preview.json`（含 `G_c` 分布、五分区实际图像/简数占比、`AgentEligible` 类别数与 Head/Medium/Tail 覆盖率）
  - `dedup_level1_2_candidates.csv`（仅含 `SHA256==`、`pHash==0` 全量、以及跨 split `pHash<=2` 候选，**严禁执行 `pHash<=6` 全库自动删图**）
- `data/audit_dinov2_neardup.py`（新增，Phase B 上机运行）：使用冻结 `dinov2_vitb14`（无 Registers，224×224 Bicubic `antialias=True`）提取 L2 归一化特征，计算跨 split Top-1000 高余弦近邻（候选门槛 `cosine > 0.98`）并附加 `SSIM`、`orig_size`、`source_id` 联合复核，**只输出候选池不自动删除**。
- `scripts/fetch_and_verify_data.sh`（升级）：支持 `--datasets` 选择与 `DRY_RUN=1`，最新全免审批数据源表如下：
  - `uda_hs_1k` (P0 主战甲骨跨域候选)：探测 `https://github.com/Hedgehog-cc/PDAN` 的 README / Release / 公开直链与许可证（若需登录或人工审核则明确标记 `NEEDS_APPROVAL` 并自动提示回退 `hust_obc`）
  - `chubs` (P0 主战第二简牍)：HuggingFace `chen-yingfa/CHUBS`（自动探测 `huggingface.co` 失败切 `HF_ENDPOINT=https://hf-mirror.com`）+ `https://github.com/thunlp/Chujian`
  - `hust_obc` (P0 递补 / P1 长尾甲骨)：ModelScope `wpj2003/HUST-OBC` → Figshare `25040543`（校验并标记 `GuoXueDaShi_1390` 不可靠子目录供训练排除）
  - `obimd` (P1 双成像域补充，2026 *Sci. Data*)：HuggingFace `KLOBIP/OBIMD`（备选 `hf-mirror.com`，校验 `rubbing` / 摹本及 `SeatFont`/`Mark` 标注字段）
  - `evobc` (P2 跨时代迁移补充)：Figshare `24979983`（支持 `7z` 或 Python `py7zr` 解压）
- `data/check_cross_carrier_overlap.py`（升级）：输出规范化映射审计表（含 `canonical_class_id, dataset_name, original_label, unicode_mapping, mapping_confidence, mapping_status`）及跨库 SHA256/pHash 冲突检查。

### 3.2 核心算法与切分公式
- **约束式 Group Stratification（`train` -> `train_backbone` 80% / `train_policy` 20%）**：
  以不可拆分的 `source_id` 为最小分配单元，采用贪心+局部交换优化：
  $$\min \; \lambda_1 \left\vert{}\frac{N_{\text{policy}}}{N_{\text{train}}} - 0.20\right\vert{} + \lambda_2 \sum_{c} \left\vert{}\frac{N_c^{\text{policy}}}{N_c^{\text{train}}} - 0.20\right\vert{} + \lambda_3 \sum_{c: G_c^{\text{train}} \ge 4} \mathbb{I}(G_c^{\text{policy}} < 2 \lor G_c^{\text{backbone}} < 2)$$
  - 当 $G_c^{\text{train}} = 1$ 时：全部分配至 `train_backbone`，不强行塞入 `train_policy`；
  - `AgentEligible(c)` 严格定义为 $\mathbb{I}(G_c^{\text{backbone}} \ge 2 \land G_c^{\text{policy}} \ge 2)$。
- **`val` -> `val_model` (50%) / `val_agent` (50%)**：同样严格按 `source_id` 零交叠分层优化。

### 3.3 核心参考原型代码（缺失追踪 + Group 粒度与五分区演练）
```python
import csv, json
from collections import Counter, defaultdict
from pathlib import Path

def audit_missing_and_sources(root_dir: str):
    root = Path(root_dir)
    manifest_path = root / "reports" / "split_manifest.csv"
    missing_rows, present_by_split = [], defaultdict(list)
    manifest_test_cnt, actual_test_cnt = Counter(), Counter()
    missing_test_sources = defaultdict(set)

    with open(manifest_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            split, cls, sid = row["split"], row["class_name"], row["source_id"]
            fname = row["filename"]
            disk_path = root / split / cls / fname
            if split == "test":
                manifest_test_cnt[cls] += 1
            if disk_path.exists():
                present_by_split[split].append((cls, sid, fname))
                if split == "test":
                    actual_test_cnt[cls] += 1
            else:
                missing_rows.append({
                    "split": split, "class_name": cls, "source_id": sid,
                    "filename": fname, "output_path": row.get("output_path", ""),
                    "source_path": row.get("source_path", "")
                })
                if split == "test":
                    missing_test_sources[cls].add(sid)

    # 统计每个类别在 train 中的独立 source_id 数量 G_c
    cls_train_sources = defaultdict(set)
    for cls, sid, _ in present_by_split["train"]:
        cls_train_sources[cls].add(sid)

    high_risk_test = []
    for cls, m_cnt in manifest_test_cnt.items():
        a_cnt = actual_test_cnt[cls]
        miss = m_cnt - a_cnt
        rate = miss / max(m_cnt, 1)
        if rate > 0.10 or a_cnt == 0:
            high_risk_test.append({
                "class_name": cls, "manifest_test": m_cnt, "actual_test": a_cnt,
                "missing_test": miss, "missing_rate": round(rate, 4),
                "missing_unique_sources": len(missing_test_sources[cls])
            })
    return {
        "total_missing": len(missing_rows),
        "missing_by_split": dict(Counter(r["split"] for r in missing_rows)),
        "high_risk_test_classes_gt10pct": sorted(high_risk_test, key=lambda x: -x["missing_rate"]),
        "train_Gc_lt2_classes": [c for c, s in cls_train_sources.items() if len(s) < 2],
        "train_Gc_lt4_classes": [c for c, s in cls_train_sources.items() if len(s) < 4],
        "train_Gc_min": min(len(s) for s in cls_train_sources.values()),
    }
```

## 4. 执行矩阵与验收标准

| 任务编号 | 审计/工程项 | 验收标准（必须全量写入回执） |
| :--- | :--- | :--- |
| **T1 (P0-1)** | 300 条缺失（重点 209 条 test）逐条溯源 | 给出完整缺失分 split 统计、Top-15 缺失最多类别表、所有 `test_missing_rate > 10%` 或 `actual_test == 0` 类别清单、缺失集中于多少个 `source_id`、以及缺失根因诊断（如路径编码/整简遗失/局部丢文件） |
| **T2 (P0-2)** | 读取 `reports\` 还原 99,852 → 58,509 漏斗 | 给出 `build_summary.json` / `dataset_summary.json` / `all_class_audit.csv` 等提取出的每一步过滤数字与筛选规则；若原始元数据未记载则如实标明缺失项 |
| **T3 (P0-3)** | $G_c$ 统计 + 五分区 Group Split 演练 | 报告全部 253 类的 $G_c^{\text{train}}$ 分布（min/p10/median、$<2$ 和 $<4$ 的类别数）；报告演练切分后五分区图像数/简数占比、零 `source_id` 交叠校验结果、以及 `AgentEligible` 总数与 Head/Medium/Tail 覆盖率 |
| **T4 (去重)** | Level 1 (SHA256) + Level 2 (`pHash==0`, 跨 split `pHash<=2`) 候选导出 + Level 3 脚本 | 汇报 `SHA256` 重复数、`pHash==0` 16 组的具体类别/source_id 详情、跨 split `pHash<=2` 同类与跨类组数；确认 `data/audit_dinov2_neardup.py` 语法自检通过 |
| **T5 (脚本)** | 升级 `fetch_and_verify_data.sh` 与跨库映射脚本 | 支持 `uda_hs_1k, chubs, hust_obc, obimd, evobc` 参数化拉取与 `DRY_RUN=1`；`bash -n` 与 Python `--help` 自检全部通过；**严禁触碰远程服务器或调用 `shutdown`** |

## 5. 回传格式要求（严禁省略关键数字，必须单代码块包裹）

完成上述本地审计与脚本升级并推送分支后，请将完整结果（覆盖 T1~T5 所有必报指标与发现）包裹在单个独立代码块中回传，第一行严格使用以下路由头：
[FROM: DSH -> TO: Gemini | 阶段: 阶段3-数据深度审计回执(PhaseA-2) | 实验: exp_000b]
