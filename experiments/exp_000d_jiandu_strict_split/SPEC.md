# SPEC: exp_000d_jiandu_strict_split (Pure source_id Five-Way Group Split Hotfix)

## 1. 算力路由与运行控制
- **运行模式**：`DATA_FREEZE_HOTFIX_LOCAL`（纯本地 CPU 内存重划分与校验）
- **目标机器**：本地 Windows 电脑（严禁连接 `ssh lab-3090`）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=""`（零 GPU 占用）
- **数据路径**：仅只读复用既有 `Jiandu_Core_254`（58,509 张已验证完整）与 `exp_000c` 哈希产物，**严禁向图片目录写入任何字节**；远程脚本变量规范保持 `$DATA_ROOT` 不变
- **确定性复现**：固定 `seed=17`，写出 `.csv.gz` 时强制使用 `gzip.GzipFile(..., mtime=0)` + LF 换行，确保任意平台复算 SHA256 完全一致
- **自动关机**：`OFF`（全项目严禁对 `lab-3090` 下发任何关机命令）
- **耗时与止损红线**：本地运行应在 30 秒内完成；若五分区任意两分区存在 >= 1 个共享 `source_id`，脚本必须直接抛 `AssertionError` 中止并报错。

## 2. 科学假设与改动目标
- **对应基线分支**：`exp/000c-jiandu-freeze`（commit `583b073`）
- **核心修复目标**：
  1. 彻底消除 `exp_000c` 中按 `(class, source_id)` 切分导致的同简跨分区载体泄漏，将五分区不可拆分原子严格收紧为**纯整简 `source_id`**；
  2. 在纯 `source_id` 不可拆约束下，尽可能逼近 `train_backbone / train_policy = 80% / 20%` 与 `val_model / val_agent = 50% / 50%` 图像占比，并重新精确统计 254 类 `AgentEligible`（$G_c^{\text{backbone}} \ge 2 \land G_c^{\text{policy}} \ge 2$）与 Head/Medium/Tail 覆盖率；
  3. 采用 `.csv.gz` 瘦身并清除旧版有泄漏清单，为下一步合并 `main` 并打 `jiandu-254-v1.0` Tag 扫清全部障碍。

## 3. 核心架构与代码接口

### 3.1 涉及新增/修改的文件路径
- `data/fix_strict_source_split.py`（新增）：读取已核验的 58,509 条样本元数据，按纯 `source_id` 聚合所有字符，执行贪心初始化 + 局部交换优化（`seed=17`），严格校验 5 个分区 `source_id` 两两零交叠，写出确定性 `.csv.gz` 与更新版 `jiandu_254_v1_meta.json`。
- `experiments/exp_000d_jiandu_strict_split/`（新增产物）：
  - `jiandu_254_v1_clean_manifest.csv.gz`（保留全部 14 个标准列，确定性 gzip）
  - `jiandu_254_v1_meta.json`（含纯 `source_id` 唯一数、两两交叠校验表、254 类 $G_c$ 与 `AgentEligible` 明细、`.csv.gz` 及解压后 `.csv` 双 SHA256）
- `experiments/exp_000c_jiandu_freeze/`（防误读清理）：删除旧版未压缩 `jiandu_254_v1_clean_manifest.csv`，新增 `SUPERSEDED_BY_EXP_000D.txt` 指向新版 `.csv.gz`。

### 3.2 核心切分目标与严格断言原型代码（Python）
```python
import gzip, hashlib, random
from collections import Counter, defaultdict

def strict_pure_source_split(rows, target_ratio=0.20, min_target_groups=2, seed=17, n_iters=20000):
    """严格以纯 source_id 为原子切分：同一 source_id 下所有不同类别的字符绑定进同一分区。"""
    rng = random.Random(seed)
    sid_to_cls_cnt = defaultdict(Counter)
    cls_total_imgs, cls_total_sids = Counter(), Counter()
    for r in rows:
        sid_to_cls_cnt[r["source_id"]][r["class_id"]] += 1
    for sid, cdict in sid_to_cls_cnt.items():
        for cid, cnt in cdict.items():
            cls_total_imgs[cid] += cnt
            cls_total_sids[cid] += 1

    sids = sorted(sid_to_cls_cnt.keys())
    total_imgs = sum(cls_total_imgs.values())
    # 按含稀有类最多的整简优先贪心初始化
    sids_sorted = sorted(sids, key=lambda s: (min(cls_total_sids[c] for c in sid_to_cls_cnt[s]), -sum(sid_to_cls_cnt[s].values())))
    assign = {}  # sid -> 1 (minor: policy/val_agent) or 0 (major: backbone/val_model)
    pol_imgs, pol_cls_imgs, pol_cls_sids = 0, Counter(), Counter()

    def cost_fn(p_imgs, p_c_imgs, p_c_sids):
        c1 = abs(p_imgs / total_imgs - target_ratio) * 20.0
        c2 = sum(abs(p_c_imgs[c] / cls_total_imgs[c] - target_ratio) for c in cls_total_imgs) / len(cls_total_imgs) * 10.0
        c3 = sum(
            1.0 for c, g in cls_total_sids.items()
            if g >= 2 * min_target_groups and (p_c_sids[c] < min_target_groups or (g - p_c_sids[c]) < min_target_groups)
        ) * 5.0
        return c1 + c2 + c3

    for sid in sids_sorted:
        cdict = sid_to_cls_cnt[sid]
        n_s = sum(cdict.values())
        cur_c = cost_fn(pol_imgs, pol_cls_imgs, pol_cls_sids)
        for c, k in cdict.items():
            pol_cls_imgs[c] += k; pol_cls_sids[c] += 1
        add_c = cost_fn(pol_imgs + n_s, pol_cls_imgs, pol_cls_sids)
        if add_c < cur_c:
            assign[sid] = 1; pol_imgs += n_s
        else:
            assign[sid] = 0
            for c, k in cdict.items():
                pol_cls_imgs[c] -= k; pol_cls_sids[c] -= 1

    # 局部单点翻转退火微调
    best_cost = cost_fn(pol_imgs, pol_cls_imgs, pol_cls_sids)
    for _ in range(n_iters):
        sid = rng.choice(sids)
        cdict = sid_to_cls_cnt[sid]
        delta = 1 if assign[sid] == 0 else -1
        n_s = sum(cdict.values()) * delta
        for c, k in cdict.items():
            pol_cls_imgs[c] += k * delta; pol_cls_sids[c] += delta
        new_cost = cost_fn(pol_imgs + n_s, pol_cls_imgs, pol_cls_sids)
        if new_cost <= best_cost:
            assign[sid] = 1 - assign[sid]; pol_imgs += n_s; best_cost = new_cost
        else:
            for c, k in cdict.items():
                pol_cls_imgs[c] -= k * delta; pol_cls_sids[c] -= delta
    return assign

def assert_strict_five_way_disjoint(manifest_rows):
    by_split = defaultdict(set)
    for r in manifest_rows:
        by_split[r["split_5way"]].add(r["source_id"])
    names = sorted(by_split.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = by_split[names[i]] & by_split[names[j]]
            assert len(inter) == 0, f"LEAKAGE between {names[i]} & {names[j]}: {len(inter)} shared source_ids!"
```

## 4. 执行矩阵与验收标准

| 验收编号 | 核查项 | 硬验收标准（必须全量写入回执） |
| :--- | :--- | :--- |
| **H1** | 纯 `source_id` 唯一计数核对 | `train_backbone` + `train_policy` 唯一 `source_id` 之和严格等于 `train` 唯一整简总数（约 5,731）；`val_model` + `val_agent` 严格等于 `val` 唯一整简总数（约 727）；五分区全量两两纯 `source_id` 交集**全部严格为 0** |
| **H2** | 比例与长尾均衡 | `train_policy` 图像占比落在 `20.0% ± 0.5%`，`val_agent` 落在 `50.0% ± 1.0%`；报告类内 policy 图像占比偏差 mean/p90 |
| **H3** | 254 类 `AgentEligible` 复算 | 报告在纯 `source_id` 不可拆约束下的真实 `AgentEligible` 总数、未达标类别清单（若有）及 Head/Medium/Tail 覆盖率（同时报告 `val_model` 与 `val_agent` 的类别覆盖数） |
| **H4** | 确定性 `.csv.gz` 与防误读清理 | 给出 `jiandu_254_v1_clean_manifest.csv.gz` 体积、压缩态 SHA256 与解压态 SHA256；确认旧版 `exp_000c` 未压缩清单已移出 Git 跟踪并留下 `SUPERSEDED_BY_EXP_000D.txt`；`Jiandu_Core_254` 图片目录零改动 |

## 5. 回传格式要求（严禁省略校验数值，必须单代码块包裹）

完成本地热修、断言验证并推送分支后，请将覆盖 H1~H4 全部实测数字的回执包裹在单个独立代码块中回传，第一行严格使用以下路由头：
[FROM: DSH -> TO: Gemini | 阶段: 阶段3-数据冻结修复回执 | 实验: exp_000d]
