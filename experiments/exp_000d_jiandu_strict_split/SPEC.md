# SPEC: exp_000d_jiandu_strict_split (v2: Pure source_id & Slip-Length Balanced Five-Way Split)

## 1. 算力路由与运行控制
- **运行模式**：`DATA_FREEZE_HOTFIX_LOCAL`（纯本地 CPU 内存重划分与校验）
- **目标机器**：本地 Windows 电脑（严禁连接 `ssh lab-3090`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=""`（零 GPU 占用）
- **数据路径**：仅只读复用既有 58,509 行清单元数据，**严禁对 `Jiandu_Core_254` 目录写入任何字节**；远程脚本变量规范保持 `$DATA_ROOT` 不变
- **确定性复现**：固定 `seed=17`，确定性 gzip（`mtime=0`、无文件名、`compresslevel=9`、LF）；以**解压态 `.csv` SHA256** 为跨平台权威校验和，压缩态 SHA256 为同 zlib 校验和
- **自动关机**：`OFF`（全项目严禁对 `lab-3090` 下发任何关机命令）
- **耗时与止损红线**：本地运行应在 30 秒内完成；以下任意硬断言失败直接抛 `AssertionError` 中止：
  1. 五分区纯 `source_id` 两两交集不全为 0；
  2. `train_policy` 图像占比超出 `0.200 ± 0.005` 或简数占比超出 `0.200 ± 0.015`；
  3. `val_agent` 图像占比超出 `0.500 ± 0.010` 或简数占比超出 `0.500 ± 0.025`；
  4. `AgentEligible < 254` 或 `val_model` / `val_agent` 类别覆盖不足 `254`。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/000d-jiandu-strict-split`（commit `6b7cbe8`）
- **核心改动目标**：
  1. 彻底消除 v1 贪心大简初始化造成的“策略集/校准集集中长简、主干集/验证集集中短残简”协变量偏移，使各子集简均字数几乎完全一致（均约 8.1~8.4 张/简）；
  2. 将 `train_policy` 独立整简数从 678 支提升至 ~1,146 支、`val_agent` 从 217 支提升至 ~363 支，同步显著压低类内 policy 图像占比偏差（目标 mean < 0.04、p90 < 0.08）；
  3. 将 `exp_000c` 旧版 meta 改名为 `_LEGACY.json`，扫清合并 `main` 并打 `jiandu-254-v1.0` Tag 前的最后一处隐患。

## 3. 核心架构与代码接口

### 3.1 涉及修改的文件路径
- `data/fix_strict_source_split.py`：升级初始化与局部交换优化逻辑，新增简数占比与简长均衡硬断言。
- `experiments/exp_000d_jiandu_strict_split/`：更新 `SPEC.md`、`jiandu_254_v1_clean_manifest.csv.gz`、`.sha256`、`jiandu_254_v1_meta.json`、`jiandu_254_v1_class_stats.csv`。
- `experiments/exp_000c_jiandu_freeze/`：将 `jiandu_254_v1_meta.json` 重命名为 `jiandu_254_v1_meta_LEGACY.json`，更新 `SUPERSEDED_BY_EXP_000D.txt` 中的最新 SHA256。

### 3.2 核心均衡优化原型代码（Python）
```python
import random
from collections import Counter, defaultdict

def balanced_pure_source_split(rows, target_ratio=0.20, min_target_groups=2, require_full_cov=False, seed=17, n_iters=60000):
    """按简长分桶分层初始化 + 同桶跨区交换/翻转退火：同时对齐图像占比、简数占比与类内比例。"""
    rng = random.Random(seed)
    sid_to_cls = defaultdict(Counter)
    cls_imgs, cls_sids = Counter(), Counter()
    for r in rows:
        sid_to_cls[r["source_id"]][r["class_id"]] += 1
    for sid, cdict in sid_to_cls.items():
        for c, k in cdict.items():
            cls_imgs[c] += k
            cls_sids[c] += 1

    sids = sorted(sid_to_cls.keys())
    sid_sizes = {s: sum(sid_to_cls[s].values()) for s in sids}
    total_imgs, total_sids = sum(cls_imgs.values()), len(sids)

    # 1) 按简内字符数分 5 桶分层随机初始化，天然锁死简数占比与简长分布
    sids_by_len = sorted(sids, key=lambda s: (sid_sizes[s], s))
    n_bins = 5
    bins = [sids_by_len[i * total_sids // n_bins : (i + 1) * total_sids // n_bins] for i in range(n_bins)]
    assign = {}
    for b in bins:
        b_shuf = list(b)
        rng.shuffle(b_shuf)
        k_minor = round(len(b_shuf) * target_ratio)
        for idx, s in enumerate(b_shuf):
            assign[s] = 1 if idx < k_minor else 0

    pol_imgs = sum(sid_sizes[s] for s in sids if assign[s] == 1)
    pol_sids = sum(assign.values())
    pol_c_imgs, pol_c_sids = Counter(), Counter()
    for s in sids:
        if assign[s] == 1:
            for c, k in sid_to_cls[s].items():
                pol_c_imgs[c] += k
                pol_c_sids[c] += 1

    def cost_fn():
        c_img = abs(pol_imgs / total_imgs - target_ratio) * 40.0
        c_slip = abs(pol_sids / total_sids - target_ratio) * 40.0
        devs = [abs(pol_c_imgs[c] / cls_imgs[c] - target_ratio) for c in cls_imgs]
        c_cls = (sum(devs) / len(devs)) * 20.0 + max(devs) * 4.0
        c_elig = sum(
            1.0 for c, g in cls_sids.items()
            if g >= 2 * min_target_groups and (pol_c_sids[c] < min_target_groups or (g - pol_c_sids[c]) < min_target_groups)
        ) * 30.0
        c_cov = 0.0
        if require_full_cov:
            c_cov = sum(1.0 for c, g in cls_sids.items() if pol_c_sids[c] < 1 or (g - pol_c_sids[c]) < 1) * 50.0
        return c_img + c_slip + c_cls + c_elig + c_cov

    best_cost = cost_fn()
    # 2) 70% 同长度桶 1-to-1 交换（保简数与简长恒定）+ 30% 单点翻转微调
    for _ in range(n_iters):
        if rng.random() < 0.70:
            b = rng.choice(bins)
            zeros = [s for s in b if assign[s] == 0]
            ones = [s for s in b if assign[s] == 1]
            if not zeros or not ones:
                continue
            s0, s1 = rng.choice(zeros), rng.choice(ones)
            d_imgs = sid_sizes[s0] - sid_sizes[s1]
            pol_imgs += d_imgs
            for c, k in sid_to_cls[s0].items():
                pol_c_imgs[c] += k; pol_c_sids[c] += 1
            for c, k in sid_to_cls[s1].items():
                pol_c_imgs[c] -= k; pol_c_sids[c] -= 1
            new_cost = cost_fn()
            if new_cost <= best_cost:
                assign[s0], assign[s1] = 1, 0; best_cost = new_cost
            else:
                pol_imgs -= d_imgs
                for c, k in sid_to_cls[s0].items():
                    pol_c_imgs[c] -= k; pol_c_sids[c] -= 1
                for c, k in sid_to_cls[s1].items():
                    pol_c_imgs[c] += k; pol_c_sids[c] += 1
        else:
            s = rng.choice(sids)
            delta = 1 if assign[s] == 0 else -1
            pol_imgs += sid_sizes[s] * delta
            pol_sids += delta
            for c, k in sid_to_cls[s].items():
                pol_c_imgs[c] += k * delta; pol_c_sids[c] += delta
            new_cost = cost_fn()
            if new_cost <= best_cost:
                assign[s] = 1 - assign[s]; best_cost = new_cost
            else:
                pol_imgs -= sid_sizes[s] * delta
                pol_sids -= delta
                for c, k in sid_to_cls[s].items():
                    pol_c_imgs[c] -= k * delta; pol_c_sids[c] -= delta
    return assign
```

## 4. 验收标准矩阵（必须全量写入回执）

| 验收项 | 硬通过标准 |
| :--- | :--- |
| **B1 纯 `source_id` 零交叠** | 五分区两两纯 `source_id` 交集全部严格为 `0`（`train` 合计 5,731、`val` 合计 727、`test` 720） |
| **B2 图像与简数双均衡** | `train_policy` 图像占比 `0.200 ± 0.005` **且** 简数占比 `0.200 ± 0.015`；`val_agent` 图像占比 `0.500 ± 0.010` **且** 简数占比 `0.500 ± 0.025`；报告四个子集的简均字数（img/slip）与中位数 |
| **B3 类内偏差显著改善** | 对比 v1（mean 0.0936 / p90 0.2328），报告 v2 类内 policy 图像占比偏差 mean / p90 / max（目标 mean < 0.04, p90 < 0.08） |
| **B4 全覆盖与完整性** | `AgentEligible = 254 / 254`（100%）；`val_model` 与 `val_agent` 均覆盖 `254 / 254` 类；报告新版 `.csv.gz` 体积、**权威解压态 SHA256** 与压缩态 SHA256；确认 `exp_000c/jiandu_254_v1_meta_LEGACY.json` 已重命名且图片目录零写入 |

## 5. 回传格式要求（严禁省略校验数值，必须单代码块包裹）

完成本次均衡热修、确定性复验并推送至 `exp/000d-jiandu-strict-split` 后，请将覆盖 B1~B4 全部实测数字的回执包裹在单个独立代码块中回传，第一行严格使用以下路由头：
[FROM: DSH -> TO: Gemini | 阶段: 阶段3-数据冻结均衡回执 | 实验: exp_000d]
