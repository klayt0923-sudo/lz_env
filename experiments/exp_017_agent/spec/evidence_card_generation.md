# Visual Evidence Card 生成协议（v3.1.4，冻结、确定性）

> 适用：`exp_017_agent` v3.1.4。**纯规格文档**，本轮不执行任何生成（无 GPU、无权重加载）。
> 目的：让第三方仅凭本文件 + 冻结缓存即可**逐像素复现**每张卡。
> **v3.1.4 变更**：仅保留**唯一** `VisualEvidenceCard` dataclass（12 字段，与 Schema 对齐）；新增 §2.2 卡片适用范围；
> 无有效 Patch Pair 的确定性降级链、`evidence_id` 1:1 绑定与 R-18 一致性校验：
> 卡与 Patch Pair **唯一绑定**（1 条 LOCAL_MATCH = 1 卡 = 3 图，`primary_pair` 唯一决定图像来源）；
> 区分 `n_image_unique` 与 `n_image_processed`（后者 ≤ 3·n_card，仅无缓存时取等）；版本标识统一为 v3.1.4。

---

## 0. 确定性要求

同一 `(query_id, candidate, support_ids)` 输入 ⇒ 同一字节级输出 ⇒ 同一 SHA-256。
任何随机、隐式排序或版本漂移都会破坏 P3/P4 的"同信息"对照与 `ActionEvent` 重放。

---

## 1. 冻结的上游组件

| 组件 | 冻结值 | 记录 |
|---|---|---|
| 视觉骨干 | DINOv2-B/14 Full（`dinov2_b14_full`），eval、无 dropout、`no_grad` | `feature_version` |
| 输入 | 224×224，灰度→3 通道，ImageNet mean/std | 同上 |
| patch 缓存 | `experiments/exp_010a/cache/dinov2_patches.npy`（9,613×256×768 fp16） | 缓存 SHA256 |
| patch 网格 | 16×16 = 256，索引 `p = row*16 + col` | 本文 §3 |
| 3×3 增强器 | `experiments/exp_016/models/enh3x3_<fold>_s42.pt` | checkpoint SHA256 |
| 支持集 | `folds_5shot_cache.json`，**不重采样** | 文件 SHA256 |

---

## 2. 匹配算法（双向互近邻，确定）

给定查询 patch `Q ∈ R^{256×768}` 与候选第 `s` 张支持 patch `S_s ∈ R^{256×768}`，`s ∈ [0,5)`：

```
1) 逐行 L2 归一化： Q̃, S̃_s
2) 相似度：        M_s = Q̃ · S̃_sᵀ  ∈ R^{256×256}
3) 互近邻：        i→j  iff  j = argmax_k M_s[i,k]  且  i = argmax_k M_s[k,j]
                   （并列取**最小索引**，保证确定性）
4) 排序键（v3.1 冻结）：
       (-M_s[i,j], support_id=s, query_patch_index=i, support_patch_index=j)  升序
5) 截断：          取前 Top-k，k = 5（全局固定）
6) 五张支持图全部参与：先按上述键在 (s, i, j) 三维上做全局排序，再取 Top-5
```

**Patch 对表示（v3.1，P0-3）**：每条为三元组
**`(support_id, query_patch_index, support_patch_index)`**，其中 `support_id ∈ [0,5)`、
两个 patch 索引 `∈ [0,256)`。

**特征索引与向量加法（v3.1.4 统一，P1-2）**

设 `F_q ∈ R^{256×768}` 为查询图 patch 特征，`F_s^{(m)} ∈ R^{256×768}` 为第 `m` 张支持图（`m ∈ [0,5)`），
均由**冻结缓存**直接索引得到（`cache[query_index]` / `cache[support_global_index]`），**不重算特征**。

对一条证据的 patch 对集合 `P = {(m_k, i_k, j_k)}`：

```
a_k = L2norm(F_q[i_k])            # 逐 patch 归一化，∈ R^768
b_k = L2norm(F_s^{(m_k)}[j_k])    # 同上
pair_vec_k = (a_k + b_k) / 2      # ★ 统一为"归一化后逐 patch 相加再取平均"（不是先加再归一化）
mean_patch_vec = (1/|P|) · Σ_k pair_vec_k        # ∈ R^768
```

> **一致性要求**：`d_ch` 使用的 `mean_patch_vec` 必须与 `ACT-LOCAL` 生成卡片时使用的同一实现，
> 且实现版本写入 `tool_version`；任何"先加后归一化"的变体都会改变 `d_ch`，视为不同工具。

**Chamfer 分数**（仅用于 `scalar`）：

```
r_free = ½ [ mean_i max_j cos(Q_i,S_j) + mean_j max_i cos(Q_i,S_j) ]   # 对 5 张支持图平均
r_pos  = 同式 × 位置权重 w(i,j) = exp(−||p_i − p_j||² / 18)
```

float32 计算，保留 **12 位有效数字**再入哈希。

---

### 2.1 无有效 Patch Pair 的确定性处理（v3.1.4）

互近邻集合可能为空（退化图、全白/全黑、极端模糊）。此时按**固定顺序**降级，全程确定：

| 步骤 | 条件 | 结果 |
|---|---|---|
| 1 | 互近邻集合非空 | `patch_pair_source = "mutual_nn"`，取 Top-k |
| 2 | 互近邻为空，但 `max M_s` 为有限值 | 取**非互近邻**的全局最优对（同 §2 排序键）作为唯一 patch 对，`patch_pair_source = "non_mutual_fallback"`，`k=1` |
| 3 | 相似度全为 NaN/Inf 或候选无支持样本 | **不产卡**：`Evidence.valid = false`、`card_id = null`、`patch_pairs = []`、`patch_pair_source = "none"`；动作返回 `REJECTED_PRECONDITION` 并记录原因；`n_card` **不增加** |

> 该降级链必须写入实现，并纳入 E11-0 的退化用例测试（§7）。

## 2.2 卡片的适用范围（v3.1.4，P0-2）

| 证据类型 | 是否产卡 | `card_id` | `patch_pairs` | `patch_pair_source` |
|---|---|---|---|---|
| `LOCAL_MATCH`（valid） | **是**（恰好 1 张） | 非空 | 1..5 条 | `mutual_nn` / `non_mutual_fallback` |
| `LOCAL_MATCH`（void） | 否 | `null` | 空 | `none` |
| `GLOBAL` / `SUPPORT_RETRIEVAL` / `CONFLICT` | **否** | `null` | 空 | `not_applicable` |

> 非卡类证据**不产生任何图像**，因此不参与 `n_card` / `n_image_*` / `v_used_total` 的计数。

## 3. 裁剪 / 上采样 / 边界

| 参数 | 值 |
|---|---|
| patch 边 | 224/16 = **14 px** |
| 裁剪窗口 | **2×2 patch = 28×28 px**，以 patch 中心扩展 |
| 边界 | 越界**向图内平移**（不 padding、不镜像），窗口完整落在 [0,224)² |
| 上采样 | **bicubic ×3 → 84×84** |
| 多 patch | **一条 valid `LOCAL_MATCH` 只产 1 张卡**：`primary_pair`（Top-1）决定三张图像，其余 Top-k 对为 `attached_pairs` 仅作元数据，**不另成像** |

---

## 4. Overlay 模板

| 项 | 规格 |
|---|---|
| 画布 | `query_crop`（84×84） |
| 框线 | 1 px，`#FF0000`，无抗锯齿 |
| 框位置 | 支持 patch 相对查询 patch 的偏移；越界则仅画中心十字 |
| 十字 | 5 px，同色 |
| 文字 | **不绘制**（避免字体渲染差异影响哈希） |
| 输出 | 84×84 PNG，`optimize=False`，无 EXIF |

> **禁止**绘制 attention 热力图。图名统一 **DINO-grounded Patch Evidence Map**。

---

## 5. 卡片产物、图像数与 Token 计法（v3.1 新增）

### 5.1 每张卡 = 3 张图像

| 图像 | 尺寸 | 说明 |
|---|---|---|
| `query_crop` | 84×84 | 查询局部 |
| `support_crop` | 84×84 | 支持局部 |
| `overlay` | 84×84 | 查询 + 匹配框 |

### 5.2 **四级计数**：Evidence → Card → 图像 → Token（v3.1.4，仅 valid LOCAL_MATCH 计数）

| 计量 | 符号 | 定义 | 上限 |
|---|---|---|---|
| **证据数** | `N_evidence` | `Evidence` 记录数（`LOCAL_MATCH` 每条对应一次局部比对） | 不设硬上限（受动作数 ≤6 约束） |
| **Card 数** | `N_card` | **1 条 valid `LOCAL_MATCH`** → 恰好 1 张 `VisualEvidenceCard`（= `n_local_match_valid`） | ≤ 6 / episode |
| **图像数** | `N_img` | **每卡 3 图**（`query_crop` + `support_crop` + `overlay`） | ≤ 18 / episode，单次 ≤ 3 图 |
| **视觉 token** | `V_used` | Qwen 视觉编码器对每张 84×84 图实际产生的 token × `N_img` | **≤ 1536 / episode**，单次 ≤ 512 |

> **禁止混淆**：`Card ≠ Evidence`。`SUPPORT_RETRIEVAL` / `GLOBAL` / `CONFLICT` 类证据**不产生卡片**，
> 因此 `N_card ≤ N_evidence` 恒成立；`N_img = 3 × N_card` 是硬等式。
> `EpisodeLog.visual_budget` 必须同时记录 `n_evidence / n_card / n_image / v_used`。

- 单张 84×84 图像的 token 数由视觉编码器的 patch 划分决定，**必须在 E11-0 实测**并写入 `preflight/vision_path.json`；
- 单次调用上限 **512 token**（≈ 3 图），episode 上限 **1536 token**（≈ 3 次调用）；
- 若 `V_used` 将超限 → **拒绝该动作**（`REJECTED_BUDGET`），进入合法终态；**不得截断图像内容**。

### 5.2b **卡与 Patch Pair 的唯一绑定**（v3.1.4 方案 A）

> **唯一关系**：**1 条 `LOCAL_MATCH` 证据 ↔ 恰好 1 张 `VisualEvidenceCard` ↔ 恰好 3 张图像。**

**主选 Patch Pair（`primary_pair`）**：按 §2 冻结排序键 `(-similarity, support_id, q_idx, s_idx)` 升序后的**第 1 条**。
三张图像的来源**完全由 `primary_pair` 决定**，不存在歧义：

| 图像 | 唯一来源 |
|---|---|
| `query_crop` | `F_q` 中 `primary_pair.query_patch_index` 对应 patch 的 28×28 裁剪 → 84×84 |
| `support_crop` | `F_s^{(primary_pair.support_id)}` 中 `primary_pair.support_patch_index` 对应 patch 的 28×28 裁剪 → 84×84 |
| `overlay` | 在 `query_crop` 上按 `primary_pair` 绘制 §4 的框与十字 |

**其余 Patch Pair（`attached_pairs`，第 2..k 条）**：**仅作结构化元数据**进入卡片，
**不产生额外图像、不产生额外卡**。因此：

```
n_images_per_card = 3          （恒定）
n_card            = n_local_match_valid    （仅 valid 的 LOCAL_MATCH 产卡；void 不产卡、不增 n_card）
n_image_processed ≤ 3 × n_card        # 仅当 image_embedding_cache = false 时取等号
#   若实现跨步缓存图像 embedding，则 processed 只计真实前向次数，可以小于 3×n_card
```

> **为什么选方案 A**：若"每 Patch Pair 独立成卡"，一个 episode 的卡数会膨胀到 5×（Top-5 对 × 5 卡），
> 直接撞破 `n_card ≤ 6` 与 1536 token 上限，且三张图像会有 5 种可能的组合，无法唯一确定。
> 方案 A 让"图像来源"成为 `primary_pair` 的函数，**仅凭协议 + 冻结缓存即可唯一复现**。

**唯一的 Python dataclass（v3.1.4：与 Schema 逐字段对齐，不再保留旧版本）**

```python
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

@dataclass(frozen=True)
class VisualEvidenceCard:
    card_id: str
    evidence_id: str
    query_id: int
    candidate: int
    support_ids: tuple[int, ...]
    primary_pair: tuple[int, int, int]                 # (support_id, q_idx, s_idx)
    attached_pairs: tuple[tuple[int, int, int], ...]   # 第 2..k 条，仅元数据
    scores: Mapping[str, float]                        # r_free, r_pos, a1_score, a1_margin
    sha256: str
    params: Mapping[str, object]
    n_images: int = 3
    image_sources: Mapping[str, str] = MappingProxyType({
        "query_crop_from": "primary_pair.query_patch_index",
        "support_crop_from": "primary_pair.support_patch_index_of_support_id",
        "overlay_from": "query_crop + primary_pair",
    })
```

> **场数 = 12，与 Schema `VisualEvidenceCard.required` 完全一致**。
> 早期 dataclass 变体（含 `patch_pairs` 复数、缺 `evidence_id`）**已删除**，不得再出现在实现中。

### 5.2c 1:1 绑定与一致性校验（v3.1.4）

**绑定键**：`VisualEvidenceCard.evidence_id` ↔ `Evidence.evidence_id`，双向必须互指：

```
Evidence.valid == true   =>  Evidence.card_id != null  且  card(Evidence.card_id).evidence_id == Evidence.evidence_id
Evidence.valid == false  =>  Evidence.card_id == null  且  不存在引用它的卡片
Card.evidence_id         =>  必须解析到一条 valid == true 的 LOCAL_MATCH
```

**字段一致性（R-18）**：

```
Card.primary_pair   == Evidence.patch_pairs[0]
Card.attached_pairs == Evidence.patch_pairs[1:]
Card.support_ids    == tuple(sorted(set(p[0] for p in Evidence.patch_pairs)))
```

> 任一不成立 → 该 episode 判为**数据错误**，不得进入统计。

### 5.3 卡片结构与哈希（v3.1.4：不再重复定义 dataclass）

> **dataclass 只在 §5.2b 定义一次**（12 字段）。本节只定义哈希输入与三张 PNG 的存放方式。

三张 PNG 作为**独立文件**落盘（`{card_id}_query.png` / `_support.png` / `_overlay.png`），
不进入 dataclass 字段；哈希时按字节读取。

sha256_card = sha256(canonical({
    "evidence_id":    evidence_id,          # ★ 1:1 绑定键
    "query_crop":     sha256(query_png_bytes),     # 文件 {card_id}_query.png 的字节
    "support_crop":   sha256(support_png_bytes),   # 文件 {card_id}_support.png 的字节
    "overlay":        sha256(overlay_png_bytes),   # 文件 {card_id}_overlay.png 的字节
    "primary_pair":   primary_pair,         # 决定三张图的唯一依据
    "attached_pairs": attached_pairs,       # 仅元数据，参与哈希但不产图
    "scores":         round12(scores),
    "params":         params,
    "versions":       {"feature": feature_version, "tool": tool_version}
}))
```

落盘：`experiments/exp_017_agent/cards/{query_id}/{card_id}.json` + 3 个 `.png`；
`ActionEvent.visual_card_hashes = [sha256_card, ...]`。

---

## 6. 两项独立的等变性检验

### 6.1 Candidate Permutation Equivariance（候选置换等变）

- 操作：5 个候选的**全部 120 种排列**，重新生成卡片并重新决策；
- 判据 A（卡片级）：映射回原候选顺序后，`patch_pairs` 与 `scores` **逐字节相同**（卡片只依赖该候选自身支持集，与排列无关）；
- 判据 B（决策级）：argmax 一致率 **≥ 0.99**；
- 失败含义：接口或 Prompt 引入**槽位偏置**。

### 6.2 Query/Support Swap Consistency（查询/支持互换一致性）

- 操作：互换 `query_crop` 与 `support_crop` 角色，匹配方向反转；
- 判据：`|r_free(A→B) − r_free(B→A)| ≤ 1e-6`；
- 说明：`r_pos` **不要求**对称（位置权重与方向相关），故**只对 `r_free`** 做该检验；
- 失败含义：实现里混入**非对称**匹配（如单向 argmax 未取平均）。

> 两项**分别报告**，不得互相替代。

---

## 7. 可实现性检查（E11-0 执行，本轮不执行）

| 检查 | 方法 | 标准 |
|---|---|---|
| 像素级可复现 | 同输入连跑 3 次比 `sha256_card` | 3 次一致 |
| 跨进程可复现 | 两个独立进程各一次 | 一致 |
| 边界用例 | `row,col ∈ {0,15}` | 窗口完整在图内 |
| 退化用例 | 全黑/全白 | 不崩、无 NaN、卡片合法 |
| 等变 | §6.1 / §6.2 | 分别达标 |

---

## 8. 参数快照（写入每卡 `params`，参与哈希）

```json
{
  "backbone": "dinov2_b14_full",
  "input_size": 224,
  "grid": 16,
  "patch_px": 14,
  "match": "bidirectional_mutual_nn",
  "tie_break": "min_index",
  "topk": 5,
  "sort_key": ["-similarity", "support_id", "query_patch_index", "support_patch_index"],
  "patch_pair_tuple": ["support_id", "query_patch_index", "support_patch_index"],
  "crop_patches": 2,
  "crop_px": 28,
  "border": "shift_inside",
  "upsample": {"method": "bicubic", "factor": 3, "size": 84},
  "overlay": {"line_px": 1, "color": "#FF0000", "cross_px": 5, "text": false},
  "png": {"optimize": false, "exif": false},
  "pos_weight_sigma": 3.0,
  "float_digits": 12,
  "images_per_card": 3,
  "token_cap": {"per_call": 512, "per_episode": 1536}
}
```

> 任何字段变更必须升 `feature_version` 并重算全部卡片。
