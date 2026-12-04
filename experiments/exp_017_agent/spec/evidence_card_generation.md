# Visual Evidence Card 生成协议（冻结、确定性）

> 适用：`exp_017_agent` v3。**纯规格文档**，本轮不执行任何生成（无 GPU、无权重加载）。
> 目的：让任何第三方仅凭本文件 + 冻结缓存即可**逐像素复现**每张证据卡。

---

## 0. 为什么需要"确定性"

证据卡是 P4（MLLM Agent）的**唯一视觉输入**，也是 P3（MLP Agent）的**特征来源**。
若卡片生成含任何随机、隐式排序或版本漂移，则：

- P3 与 P4 不再是"同信息"对照（P0-1）；
- F4 的 DINO-grounded Patch Evidence Map 不可复核；
- ActionEvent 的 `visual_card_hashes` 无法重放（P0-7）。

因此本协议要求：**同一 (query_id, candidate) 输入 ⇒ 同一字节级输出 ⇒ 同一 SHA-256**。

---

## 1. 冻结的上游组件（版本锁）

| 组件 | 冻结值 | 记录位置 |
|---|---|---|
| 视觉骨干 | DINOv2-B/14 Full（`dinov2_b14_full`），**eval 模式、无 dropout、torch.no_grad** | `feature_version` |
| 输入尺寸 | 224×224，灰度→3 通道复制，ImageNet mean/std | 同上 |
| patch 特征缓存 | `experiments/exp_010a/cache/dinov2_patches.npy`，9,613×256×768 fp16 | 缓存 SHA256（`preflight/`） |
| patch 网格 | 16×16 = 256 patch，索引 `p = row*16 + col`，`row,col ∈ [0,16)` | 本文件 §3 |
| 3×3 增强器 | 每折一个 checkpoint（`experiments/exp_016/models/enh3x3_<fold>_s42.pt`） | checkpoint SHA256 |
| 支持集 | `folds_5shot_cache.json`，**不重采样** | 该文件 SHA256 |

> 任何版本变更（权重、缓存、码表）必须升 `feature_version` 并使历史卡片哈希失效——**不得静默替换**。

---

## 2. 匹配算法（双向互近邻，确定性）

给定查询 patch 矩阵 `Q ∈ R^{256×768}` 与候选类第 `s` 张支持 patch 矩阵 `S_s ∈ R^{256×768}`：

```
1) 归一化：   Q̃ = Q / ||Q||₂   （逐行）， S̃_s = S_s / ||S_s||₂
2) 相似度：   M_s = Q̃ · S̃_sᵀ ∈ R^{256×256}
3) 互近邻：   i→j 当且仅当  j = argmax_k M_s[i,k]  且  i = argmax_k M_s[k,j]
              （argmax 的并列处理：取**最小索引**，保证确定性）
4) 排序：     对互近邻对按 (−M_s[i,j], i, j) 三元组**字典序升序**
              —— 先按分数降序，同分时按 (i, j) 升序
5) 截断：     取前 Top-k，k = 5（全局固定，不随查询变化）
6) 支持的 5 张图全部参与，最终按 (支持索引 s, 上述排序) 做全局排序后取 Top-k
```

**Chamfer 分数**（与历史实验一致，仅用于 `scalar`）：

```
r_free = ½ [ mean_i max_j cos(Q_i, S_j) + mean_j max_i cos(Q_i, S_j) ]   # 对 5 张支持图取平均
r_pos  = 同式，但相似度乘以位置权重 w(i,j) = exp(−||p_i − p_j||² / 18)
```

> 数值口径：float32 计算，结果保留 **12 位有效数字**再进入哈希（与 `Agent_Action_Schema.json` §2 一致）。

---

## 3. 裁剪 / 上采样 / 边界规则（固定）

| 参数 | 值 | 说明 |
|---|---|---|
| patch 边 → 像素 | 224/16 = **14 px** | 每个 patch 覆盖 14×14 像素 |
| 裁剪中心 | 取 Top-k 互近邻对的 patch 中心像素 | 单 patch 裁剪 |
| 裁剪窗口 | **2×2 patch = 28×28 px**，以 patch 为中心向四周扩展 | 保证看到笔画上下文 |
| 边界处理 | 越界时**向图内平移**（不 padding、不镜像），窗口完整落在 [0,224)² | 面积恒为 28×28 |
| 上采样 | **bicubic → 84×84**（3×） | 固定插值，禁用 antialias 随机项 |
| 重采样 | PIL 默认（`Image.BICUBIC`），RGB 保持 | — |
| 多 patch 合并 | 若 Top-k 覆盖多个 patch，**逐 patch 单独成卡**，不合图 | 避免遮挡歧义 |

---

## 4. Overlay 模板（固定）

| 项 | 规格 |
|---|---|
| 画布 | 在 `query_crop`（84×84）上绘制 |
| 框线 | 1 px，颜色 `#FF0000`，无抗锯齿 |
| 框位置 | 匹配到的支持 patch 相对查询 patch 的**偏移**位置（若偏移在图外则不画框，仅画中心十字） |
| 十字 | 中心 5 px 十字，同色 |
| 文字 | **不绘制任何文字**（避免字体渲染差异影响哈希） |
| 输出尺寸 | 84×84，PNG，无元数据（`optimize=False`, 无 EXIF） |

> **禁止**：不得在 Overlay 上绘制 attention 热力图。图名统一为
> **DINO-grounded Patch Evidence Map**（P0-3 / G-F4），不得称 Qwen Attention。

---

## 5. 卡片产物与哈希

每张卡输出两部分：

```python
@dataclass(frozen=True)
class VisualEvidenceCard:
    card_id: str                  # "C" + sha256(canonical_bytes)[:32]
    query_id: int
    candidate: int
    support_ids: tuple[int, ...]
    patch_pairs: tuple[tuple[int, int], ...]   # Top-k, 已排序
    scores: Mapping[str, float]   # r_free, r_pos, a1_score, a1_margin
    query_crop_png: bytes         # 28×28 上采样前的原图？—— 否：84×84 上采样后
    support_crop_png: bytes
    overlay_png: bytes
    sha256: str                   # 三张 PNG 的拼接哈希（见下）
    params: Mapping[str, Any]     # 本协议 §1–§4 的全部参数快照
```

**哈希定义（规范）**

```
sha256_card = sha256(
    canonical({
      "query_crop":  sha256(query_crop_png),
      "support_crop":sha256(support_crop_png),
      "overlay":     sha256(overlay_png),
      "patch_pairs": patch_pairs,
      "scores":      round12(scores),
      "params":      params,
      "versions":    {"feature": feature_version, "tool": tool_version}
    })
)
```

`card_id = "C" + sha256_card[:32]`。

**落盘**：`experiments/exp_017_agent/cards/{query_id}/{card_id}.json`（含 base64 PNG）+ `.png` 三件。
`ActionEvent.visual_card_hashes` 记录 `[sha256_card, ...]`（P0-7）。

---

## 6. 两项独立的等变性测试（**不可合并**）

> P0-3 要求把二者拆开：它们检验的是**不同**的对称性。

### 6.1 Candidate Permutation Equivariance（候选置换等变）

- 操作：对 5 个候选做**全部 120 种排列**，重新生成卡片并重新决策。
- 判据：把输出映射回原候选顺序后，**argmax 一致率 ≥ 0.99**；卡片 `patch_pairs` 与 `scores` 应**逐字节相同**（因为每个候选的卡片只依赖该候选自身的支持集，与排列无关）。
- 失败含义：接口/提示词引入了槽位偏置（**位置先验**）。

### 6.2 Query/Support Swap Consistency（查询/支持互换一致性）

- 操作：把 `query_crop` 与 `support_crop` 互换角色重新生成卡片（匹配方向反转），比较 `r_free`。
- 判据：`|r_free(A→B) − r_free(B→A)| ≤ ε`，取 **ε = 1e-6**（双向 Chamfer 本身对称，仅数值误差允许）。
- 说明：`r_pos` **不要求**对称（位置权重与方向相关），因此**只对 `r_free` 做该检验**。
- 失败含义：实现中混入了**非对称**的匹配逻辑（例如单向 argmax 未取平均）。

> 两项测试**分别报告**，不得用一项通过替代另一项。

---

## 7. 裁剪与上采样的可实现性检查（在 E11-0 中执行，本轮不执行）

| 检查 | 方法 | 通过标准 |
|---|---|---|
| 像素级可复现 | 同输入连跑 3 次，比较 `sha256_card` | 3 次完全一致 |
| 跨进程可复现 | 两个独立进程各生成一次 | 一致 |
| 边界用例 | 选 `row=0/15, col=0/15` 的 patch | 窗口完整落在图内 |
| 退化用例 | 全黑/全白查询 | 不崩、不产生 NaN、仍生成合法卡片 |
| 等变测试 | §6.1 / §6.2 | 分别达标 |

---

## 8. 参数快照模板（写入每张卡的 `params`）

```json
{
  "backbone": "dinov2_b14_full",
  "input_size": 224,
  "grid": 16,
  "patch_px": 14,
  "match": "bidirectional_mutual_nn",
  "tie_break": "min_index",
  "topk": 5,
  "sort_key": ["-score", "i", "j"],
  "crop_patches": 2,
  "crop_px": 28,
  "border": "shift_inside",
  "upsample": {"method": "bicubic", "factor": 3, "size": 84},
  "overlay": {"line_px": 1, "color": "#FF0000", "cross_px": 5, "text": false},
  "png": {"optimize": false, "exif": false},
  "pos_weight_sigma": 3.0,
  "float_digits": 12
}
```

> 该 JSON 的 canonical 形式参与 `sha256_card`。**任何字段变更都必须升版本并重算全部卡片。**
