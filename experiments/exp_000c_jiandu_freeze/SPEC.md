# SPEC: exp_000c_jiandu_freeze (In-Place Backfill 300 & Freeze Jiandu-254 v1.0)

## 1. 算力路由与运行控制
- **运行模式**：`DATA_FREEZE_LOCAL`（纯本地 CPU 文件校验与清单冻结）
- **目标机器**：本地 Windows 电脑（暂不连接 `ssh lab-3090`，等待用户预约放行后再触发 Phase B）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=""`（零 GPU 占用）
- **数据路径**：
  - 原地回填目标目录：`D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254`（**仅允许写入缺失的 300 张图像，严禁覆盖/删改任何已有文件及原始 `reports/` 目录**）
  - 缺失源文件来源：按 `experiments/exp_000b_jiandu_deep_audit/missing_300_audit.csv` 中的 `source_path` 只读拷贝
  - 远程脚本变量规范：继续保持 `$DATA_ROOT` 环境变量读取，严禁硬编码绝对路径
- **断点续传 / 幂等性**：回填脚本必须幂等——若单条目标已存在且 SHA256 与源一致则跳过并记录 `ALREADY_SYNCED`；若目标已存在但 SHA256 不一致则立即报错中止（防止意外覆写）
- **自动关机**：`OFF`（全项目严禁对 `lab-3090` 下发任何关机命令）
- **耗时与止损红线**：本地回填 + 全量校验 + 冻结应在 3 分钟内完成；300 条中只要有任意 1 条源文件缺失、SHA256 校验失败或 PIL 解码失败，立即中止冻结并报错上报。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/000b-jiandu-deep-audit`（commit `83f5eee`）
- **本次改动目标（彻底解除 GPT 审查全部 P0 数据阻塞）**：
  1. **修复 P0-1（测试集缺失率 3.531% → 0.000%）**：无损回填全部 300 张漏拷切片（含「丿」类 95 张与 `test` 缺失 209 张），恢复与原始 `split_manifest.csv` 100% 一致的 254 类 / 58,509 张；
  2. **正式冻结 `Jiandu-254 v1.0` 五分区协议**：固化零 `source_id` 交叠的 `train_backbone` (80%) / `train_policy` (20%) / `val_model` (50%) / `val_agent` (50%) / `test_frozen`，统一长尾分桶（`Head ≥ 500`、`Medium 100–499`、`Tail < 100` 按 `train` 全量图像计）与 `AgentEligible` 标签，作为后续所有 `GlyphProbe` 消融与基线的唯一不可变数据真相源；
  3. **锁定 Phase B 免审批默认拉取线**：切换 `fetch_and_verify_data.sh` 默认 P0 拉取为 `hust_obc,chubs`，保证预约上机后一键拉通甲骨 + 双简牍主战数据。

## 3. 核心架构与代码接口

### 3.1 涉及新增/修改的文件路径
- `data/backfill_and_freeze_jiandu.py`（新增）：集「`--dry-run` 预检 → 原地只增回填 + 双端 SHA256/PIL 校验 → 58,509 全量核对 → 增量去重审计 → `seed=17` 约束式五分区切分 → 冻结产物输出」于一体。
- `experiments/exp_000c_jiandu_freeze/`（产物目录）：
  - `backfill_300_log.csv`（300 行：`split, class_name, source_id, filename, source_path, dst_path, src_sha256, dst_sha256, width, height, status`）
  - `jiandu_254_v1_clean_manifest.csv`（或 `.csv.gz`，58,509 行，严禁覆盖原始 `reports/split_manifest.csv`）
  - `jiandu_254_v1_meta.json`（冻结版本信息、清单 SHA256、三 split 与五分区精确计数、254 类 $G_c$ 分布、Head/Medium/Tail 桶统计、`AgentEligible` 覆盖率、增量去重结果）
  - `exclusion_log.csv`（透明记录剔除样本；因本轮不自动删图，预计为 0 条剔除 + 规范表头）
  - `manual_review_cross_class.csv`（列出全部跨类 `pHash==0` 候选对，留作论文数据审计与人工抽检留档）
- `scripts/fetch_and_verify_data.sh`（微调）：增加 `--preset p0|p1|p2`（`p0` 默认 `hust_obc,chubs`；`p1` 为 `obimd`；`p2` 为 `evobc`），`uda_hs_1k` 仅在显式 `--datasets uda_hs_1k` 时触发。

### 3.2 冻结清单字段与切分规则
- `jiandu_254_v1_clean_manifest.csv` 必备列：
  `sample_id, split_orig, split_5way, class_id, class_name, unicode_codepoint, source_id, rel_path, width, height, sha256, phash, freq_bucket, agent_eligible`
  - `class_id`：`0..253`，按 Unicode 码点升序确定性编号，跨脚本永恒一致；
  - `split_5way` ∈ `{train_backbone, train_policy, val_model, val_agent, test_frozen}`；
  - `freq_bucket`：按 `train` 总图数固定分桶——`Head`（`>= 500`）、`Medium`（`100..499`）、`Tail`（`< 100`）；
  - `agent_eligible`：`1` 当且仅当该类满足 $G_c^{\text{backbone}} \ge 2 \land G_c^{\text{policy}} \ge 2$，否则 `0`；
  - 复用 `exp_000b` 经验证的约束式 Group Stratification（固定 `seed=17`，严格按 `source_id` 不可拆分，目标 `train_policy` 占比 20.0%、`val_agent` 占比 50.0%）。

### 3.3 核心原型代码（安全只增回填 + 双端校验）
```python
import csv, hashlib, shutil
from pathlib import Path
from PIL import Image

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def safe_backfill_300(missing_csv: Path, target_root: Path, dry_run: bool = True):
    rows = list(csv.DictReader(open(missing_csv, "r", encoding="utf-8-sig")))
    assert len(rows) == 300, f"Expected 300 missing records, got {len(rows)}"
    logs = []
    for r in rows:
        src = Path(r["source_path"])
        dst = target_root / r["split"] / r["class_name"] / r["filename"]
        assert src.is_file(), f"Source missing: {src}"
        src_hash = sha256_file(src)
        if dst.exists():
            dst_hash = sha256_file(dst)
            assert dst_hash == src_hash, f"Hash conflict on existing file: {dst}"
            status = "ALREADY_SYNCED"
        else:
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                dst_hash = sha256_file(dst)
                assert dst_hash == src_hash, f"Copy verification failed: {dst}"
            else:
                dst_hash = "DRY_RUN"
            status = "COPIED" if not dry_run else "READY_TO_COPY"
        with Image.open(src if dry_run else dst) as im:
            im.verify()
        with Image.open(src if dry_run else dst) as im:
            w, h = im.size
        logs.append({
            "split": r["split"], "class_name": r["class_name"], "source_id": r["source_id"],
            "filename": r["filename"], "source_path": str(src), "dst_path": str(dst),
            "src_sha256": src_hash, "dst_sha256": dst_hash, "width": w, "height": h, "status": status
        })
    return logs
```

## 4. 执行矩阵与验收标准

| 任务编号 | 任务项 | 硬验收标准（必须全量写入回执） |
| :--- | :--- | :--- |
| **F1** | 原地回填 300 张与逐条校验 | `300/300` 成功同步且双端 SHA256 100% 一致；PIL 解码失败数 = 0；已有 58,209 文件与原始 `reports/split_manifest.csv` 零覆写（对比原始 manifest SHA256 前后不变） |
| **F2** | 完整 254 类全量完整性复核 | 磁盘总数 = `58,509`（train `46,478` / val `6,112` / test `5,919`），类别 = `254`（「丿」类恢复为 `72/18/5`），缺失数 = `0`，跨三 split `source_id` 交叠 = `0` |
| **F3** | 增量 Level 1/2 去重复核 | 汇报 58,509 全量 SHA256 重复组数、`pHash==0` 组数与跨 split `pHash<=2` 对数；确认未自动删图并导出 `manual_review_cross_class.csv` |
| **F4** | 冻结 `Jiandu-254 v1.0` 五分区清单 | 输出五分区精确图像数与简数占比、零 `source_id` 交叠校验、254 类 $G_c$ 最小值与 `AgentEligible` 覆盖率（含 Head/Med/Tail 桶统计）、以及冻结清单文件 SHA256 校验和 |
| **F5** | 更新 `fetch_and_verify_data.sh` 预设 | `--preset p0` 默认指向 `hust_obc,chubs`；`bash -n` 与 `--help` 自检全过；严禁远程连接与关机指令 |

## 5. 回传格式要求（严禁省略校验数值，必须单代码块包裹）

完成原地回填、冻结校验并推送分支后，请将完整结果（覆盖 F1~F5 所有必报指标与冻结清单 SHA256）包裹在单个独立代码块中回传，第一行严格使用以下路由头：
[FROM: DSH -> TO: Gemini | 阶段: 阶段3-数据冻结回执 | 实验: exp_000c]
