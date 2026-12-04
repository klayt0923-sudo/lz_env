# EXP017_AGENT_FINAL_SPEC（v2，**已被 v3 取代**）

> ⚠️ **本文件为 v2，已被 EXP017_AGENT_FINAL_SPEC_v3.md 取代，不得作为执行依据。**
> v3 修订要点：P3/P4 共享视觉接口（P0-1）、V_max 视觉 token 预算（P0-2）、确定性证据卡协议（P0-3）、
> EXPAND 默认关闭（P0-4）、三账成本（P0-5）、动作统一命名 ACT-* 与 SHA256 ID（P0-6）、
> ActionEvent 重放字段（P0-7）、内层重训全部可学习组件（P0-8）、ACT-VERIFY 首版范围（P0-9）、
> Coverage/选择性指标统一 + Holm 校正（P0-10）、删除 QLoRA 触发条件（P0-11）。
> 保留原因：审计留痕，不删除。

# EXP017_AGENT_FINAL_SPEC — 证据条件化多模态智能体（修订版 v2）

| 项 | 值 |
|---|---|
| 文档状态 | **v2 修订版（待 GPT 复审）** — 取代 `EXP011_FINAL_SPEC.md`（该文件降级为历史草稿，不再冻结） |
| 修订依据 | GPT 复审 `ROUND: EXP011_SPEC_FINAL_REVIEW`（7 项 P0 + 5 项工程/指标问题） |
| 实验编号 | **`exp_017_agent`**（原 `exp_011` 编号与历史 DEGConv 实验冲突，已让位） |
| 目录 | `experiments/exp_017_agent/` |
| 日期 | 2026-12-04（CST） |
| 数据协议 | `CC_core` 118 类 / 9,331 OOF / 4 折 Source-LOSO / 原冻结 5-shot 支持集 |
| 硬约束 | `Y` 源、`val_agent`、**`test_frozen`** 三者本轮**全程零访问** |
| 当前状态 | **未执行任何训练/推理/阈值搜索**；本文件为设计规格，不含实验结果 |

---

## 0. 修订摘要（对应 GPT 的 12 项意见）

| 编号 | 原问题 | 本版处理 | 落点 |
|---|---|---|---|
| **P0-1** | Qwen 未走视觉通路，只是文本 LLM | 引入 **Visual Evidence Cards**（真实局部图像 + DINO 匹配区域 + 结构化字段）输入 Qwen 视觉编码器；强制 Text-only vs Visual-Cards 对照与换序测试 | §2.3、§2.4、§7 |
| **P0-2** | H1 定义在"A1 已正确"子集上不可检验 | 拆为**子集 A（A1 错、真类在 Top-5）→ Rescue Rate** 与**子集 B（A1 对）→ Preservation/Damage Rate** | §1.2 |
| **P0-3** | ABSTAIN 实为回退，且"学习式弃权"名不副实 | 三终态 **COMMIT / ABSTAIN / FALLBACK_CV**；改名 **Evidence-conditioned Abstention**；补齐 Coverage / Selective Accuracy / Selective Risk / Abstention Rate 与 90% coverage 校准对照 | §5、§8、§10 |
| **P0-4** | 缺 MLP-based Agent 对照 | 新增 **P0–P5 六基线**，其中 **P3 = MLP-based Agent（Same-information Policy Baseline）**，与 P4 同状态/同工具/同预算/同停止规则 | §7 |
| **P0-5** | 初始状态用较弱的 C3 | 初始状态改为 **CV-A1 排序 + A1 分数/Margin + C3–A1 分歧**；若保留 `EXPAND_TOPK`，强制补充**静态 Top-8 对照**与 Recall/Oracle 上界 | §4.1、§7 |
| **P0-6** | 内层验证不够严格 | 写死**嵌套协议**：外层 4 折 → 内层 3 轮 Source-LOSO → 内层 OOF 产阈值；**必须重新生成合法的内层 A1 OOF**；Pilot ≥ **2,000** 独立查询；query_id 不得重复计数 | §6.4、§10 |
| **P0-7** | 编号冲突 | 全面改为 `exp_017_agent` / `EXP017_AGENT_FINAL_SPEC.md`；历史 `exp_011`–`exp_016` 不动 | 全文 |
| **E-1** | HUST 来源 G 统计混入第三方子集 | 官方 **G = 16,259**；第三方 `GuoXueDaShi_1390` **5,019 单独列出，不参与正式实验** | §3.1 |
| **E-2** | `Evidence` 冻结却修改 `used_count`；去重键不一致；history 不足以重放 | `Evidence` 真不可变 + 独立 `EvidenceAccessLog` + `ActionEvent` 完整字段 + 统一去重键 | §4.2、§4.3 |
| **E-3** | 工具成本凭空给定 | E11-0 实测延迟/FLOPs/显存/缓存读取；**以 CV-A1 在线推理为参考单位**；预算集 `B={1,2,4,6,8}`；`A4` 给出可实现算法 | §5.3、§10 |
| **E-4** | 奖励符号歧义；confidence 非概率 | `I[invalid_call]`；明确奖励为**离线效用评价**；confidence 必须**内层 OOF 校准** | §6.1、§6.2 |
| **E-5** | `test_frozen` 允许使用；聚类数混用 | **`test_frozen` 本轮零访问**；明确 8,949（全量开发池）与 8,637（OOF 有效簇）口径 | §3.5、§11 |
| **G-F4** | 遮挡门槛过于绝对；称 Qwen Attention | 改为**与同面积随机遮挡的配对比较**；图名统一 **DINO-grounded Patch Evidence Map** | §9 |

---

## 1. 研究问题与可检验假设

### 1.1 研究问题

在**冻结视觉表征**（DINOv2-B/14）与**冻结 5-shot 支持集**下，一个以**显式视觉证据卡**为条件、受预算约束的多模态智能体，
能否在跨载体古文字识别上超过最强纯 CV 基线 **CV-A1**，且该超越**可归因于证据推理**而非容量？

**已冻结基线（seed42 原始预测，配对检验唯一允许口径）**

| 方法 | Macro-F1 | Top-1 | 来源 |
|---|---:|---:|---|
| C3 | 0.713334 | 0.716108 | `experiments/exp_009b/audit/baseline_recomputed.json` |
| B7b（6 维证据 MLP） | 0.767798 | 0.772157 | `experiments/exp_010b/audit/baseline_audit.json` |
| **CV-A1（8 维证据 MLP + 3×3 增强）** | **0.794501** | **0.799378** | `experiments/exp_012/metrics/exp012_summary.json` |
| Oracle Top-5（上界，非方法） | 0.8909 | — | `experiments/exp_009a/`（118 类复算） |

> **配对口径（硬规则）**：所有显著性检验必须以 **seed42 的逐样本预测**做配对 bootstrap；
> **三种子均值（0.7948 ± 0.0004）仅作稳定性补充**，不得与单种子方法做配对检验。

### 1.2 三个可检验假设（修订后）

| 编号 | 假设 | **可检验的子集与指标** |
|---|---|---|
| **H1a（纠错）** | Agent 能纠正 CV-A1 的**高不确定性错误** | **子集 A**：CV-A1 top-1 **错**、真类仍在 Top-5、且 A1 margin 处于最低 25%。指标：**Rescue Rate**（该子集被改对的比例）、Conditional Accuracy |
| **H1b（保真）** | Agent 不会破坏 CV-A1 的**正确判断** | **子集 B**：CV-A1 top-1 **对**、margin 处于最低 25%。指标：**Preservation Rate**、**Damage Rate**（被改错的比例） |
| **H2（预算化决策）** | 固定预算下主动取证的收益 > 固定流水线 / 阈值策略 / MLP 策略 | 同预算同工具下，P4 vs P2（规则）/P3（MLP）的 ΔMacro-F1 ≥ +0.5 pp 且配对 CI 下界 > 0 |
| **H3（弃权收益）** | 证据驱动弃权在同等覆盖率下降低选择性风险 | 90% coverage 时，Selective Risk 显著低于**校准后**的 A1 阈值策略 |

> H1a/H1b **必须同时报告**：只报纠错率而不报破坏率属于选择性报告，禁止。

---

## 2. 架构（修订版）

### 2.1 总览

```
L4  执行层：状态机 / 预算 / 动作分发 / 三终态
        ▲ 受约束 JSON
L3  Qwen2.5-VL-7B-Instruct（冻结）
        ▲  ①Visual Evidence Cards（真实图像）+ ②结构化字段    ← P0-1 修复点
L2  证据记忆：Evidence（不可变）+ EvidenceAccessLog + ActionEvent
        ▲
L1  DINOv2-B/14 Full（冻结）：z(512) / patch(256×768) / 双向 Chamfer 匹配
```

### 2.2 L1 — 视觉证据层（不变）

- 骨干 `dinov2_b14_full`，224 px，**全程冻结**；patch 缓存 `experiments/exp_010a/cache/dinov2_patches.npy`（9,613×256×768 fp16），**不重复提取**。
- 输出：全局 `z`、patch `F`、双向 Chamfer 匹配、medoid/proto 余弦、3×3 增强后的匹配（即 CV-A1 的 8 维证据）。

### 2.3 L3 — **Visual Evidence Card**（P0-1 核心修复）

**旧版缺陷**：只把 8 维证据"文本化"喂给 Qwen，视觉编码器**从未参与**——这不是多模态视觉推理。

**新版输入**：每次 L3 调用必须有**真实图像**进入 Qwen 的视觉通路。

| 卡片字段 | 类型 | 说明 |
|---|---|---|
| `card_id` | str | `C001`…（与证据 ID 一一对应） |
| `query_crop` | PIL.Image | 查询图在 DINO 高响应 patch 处的**局部裁剪**（≥ 2×2 patch，附 2× 上采样） |
| `support_crop` | PIL.Image | 该候选支持图中**最佳对应 patch** 的局部裁剪 |
| `matched_region_overlay` | PIL.Image | 查询裁剪上叠加 DINO 匹配区域框（**不是** attention 热图） |
| `patch_pairs` | list[(i,j)] | Top-k 互近邻 patch 对（k ≤ 5） |
| `evidence_id` | str | 对应 L2 证据 ID |
| `scores` | dict | Chamfer 分、余弦、该候选的 A1 分数与 margin |
| `structured_text` | str | 上述数值的紧凑文本表示（与 `scores` 同源，防止图文不一致） |

**调用形态**：一次 L3 调用输入 **1 张查询卡 + 至多 2 张候选卡**（图像总数 ≤ 3），避免超长视觉序列。

**强制对照（同一 SPEC 必须同时实现）**
- **Text-only Evidence**：只给 `structured_text`（等同旧版），视觉通路关闭；
- **Visual Evidence Cards**：给图像 + 结构化字段；
- **换序测试**：Query/Support 顺序互换、候选槽位随机置换（每查询 5 种排列），要求决策的**候选等变率 ≥ 0.99**；不达标即判定接口不可用。

**定位纪律**：若 Visual Cards 相对 Text-only **无显著增益**，论文必须把方法定位为
**LLM-guided Visual Evidence Agent**，不得称为 "MLLM visual reasoning"。

### 2.4 L4 — 执行层

状态机 `INIT → PROBE(A1 & C3) → EVIDENCE_LOOP → DECISION`；预算与动作分发见 §5–§6。

---

## 3. 数据与协议（含 E-1、E-5 修正）

### 3.1 HUST-OBC 来源统计（**修正**）

| 来源 | 官方数量 | 说明 |
|---|---:|---|
| X | **24,103** | 17,609 已释读 + 6,494 未释读 |
| **G** | **16,259** | **仅官方**；旧版误写 21,278 |
| H | **81,578** | 31,890 + 49,688 |
| L | **14,053** | 9,609 + 4,444 |
| **Y** | **4,060** | 1,697 + 2,363；**物理封存，零访问** |
| **官方合计** | **140,053** | — |
| 第三方 `GuoXueDaShi_1390` | 5,019（全为 G 前缀） | **不参与正式实验**，单独列出 |

> **修正原因**：旧版把第三方子集的 5,019 并入 G（16,259 + 5,019 = 21,278），造成口径污染。
> 本版起，凡引用 HUST-OBC 正式统计，**G 一律写 16,259**。

### 3.2 Jiandu-254 v1.0

58,509 图 / 254 类；`val_agent` **封存**；清单 `experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz`（SHA256 见 `dataset_inventory/checksums.sha256`）。

### 3.3 跨载体协议 `CC_core`

| 项 | 值 |
|---|---:|
| 共同字 → `CC_unified_10shot` → **`CC_core`** | 142 → 129 → **118** |
| OOF 查询 | **9,331** |
| 折划分 | X **2,728** / G **2,426** / H **3,289** / L **888** |
| 冻结支持集 | 每折一套 5-shot，**不重采样** |
| 跨源近重复剔除 | **443** 张（`gate_x1_summary.json`） |
| SHA256 重复组 / 跨库重复 | 6 / **0** |

### 3.4 L 源报告规则

L 折仅 **888** 查询（Top-1 0.5833，四折最低）→ **单列并标注低统计功效**；任何"某方法在 L 上更好"的结论必须附 bootstrap CI 与 n。

### 3.5 聚类口径（**E-5 修正**）

| 数字 | 含义 | 来源 |
|---:|---|---|
| **8,949** | **全量开发池**（9,668 张）的 `group_id` 连通分量数 | `gate_x1_summary.json` |
| **8,637** | **9,331 条 OOF 查询**中实际出现的唯一 `group_id` 数 | 由 `c3_oof_predictions.npz` 复算 |

> 两者**不可混用**：所有 bootstrap 一律按 **8,637** 聚类（与 OOF 评测口径一致）；8,949 仅用于描述数据构建阶段。

### 3.6 封存规则（**E-5 加严**）

| 资源 | 本轮状态 |
|---|---|
| HUST-OBC `Y` 源 | **零访问** |
| Jiandu `val_agent` | **零访问** |
| **`test_frozen`** | **本轮零访问**（不再以 `EXPOSED_BENCHMARK_SPLIT` 名义使用） |

---

## 4. State / Action / Memory（**P0-5 与 E-2 修订**）

### 4.1 `AgentState`（初始状态改用 CV-A1）

```python
@dataclass
class AgentState:
    query_id: int
    fold: str                          # X | G | H | L
    # ---- 初始判断来自 CV-A1（不是 C3）----
    a1_top5: tuple[int, ...]           # A1 分数的 top-5 候选（排序依据）
    a1_scores: tuple[float, ...]       # 候选的 A1 打分（5 路 softmax 前的标量）
    a1_margin: float                   # top1 - top2 的分数差
    a1_pred: int                       # A1 的 top-1（Agent 的初始判断）
    # ---- C3 作为辅助信息 ----
    c3_top5: tuple[int, ...]
    c3_probs: tuple[float, ...]
    rank_disagreement: bool            # A1 与 C3 的 top-1 是否不同
    c3_top8: tuple[int, ...]           # 仅当启用 EXPAND_TOPK 时使用
    # ---- 运行时 ----
    evidence_ids: list[str]            # 仅存 ID，实体在 L2
    step: int
    budget_left: float
    seen_actions: Counter              # 去重键 → 次数
    history: list[str]                 # ActionEvent 的 event_id 序列
    decided: bool
    terminal: Literal["COMMIT", "ABSTAIN", "FALLBACK_CV"] | None
    decision: int | None
```

**硬规则**
1. Agent 的**初始判断 = `a1_pred`**；不得从 C3 重新开始（C3 仅作特征与分歧信号）。
2. 若启用 `EXPAND_TOPK`（扩展到 `c3_top8`），**必须**同时报告：
   - **静态 Top-8 对照**（直接用 A1 分数在 Top-8 中取 argmax，无 Agent）；
   - Top-8 的 **Recall** 与 **Oracle 上界**。
   否则 Agent 的增益可能仅来自"候选范围变大"。

### 4.2 `Evidence`（真不可变）+ `EvidenceAccessLog`（E-2 修复）

```python
@dataclass(frozen=True)
class Evidence:                        # 一经创建不可修改
    evidence_id: str                   # 可复现组合哈希（见下）
    kind: Literal["GLOBAL", "LOCAL_MATCH", "PROTOTYPE", "CONFLICT", "SUPPORT_RETRIEVAL"]
    candidate: int
    query_id: int
    payload: Mapping[str, Any]         # 不可变映射（MappingProxyType）
    scalar: float
    support_ids: tuple[int, ...]
    patch_pairs: tuple[tuple[int, int], ...]
    cost: float
    created_step: int

@dataclass
class EvidenceAccessLog:               # 可变，单独存放
    evidence_id: str
    step: int
    reader: Literal["L3", "L4", "EVAL"]
    purpose: str
```

**ID 规则**：`evidence_id = "E" + sha1(f"{kind}|{candidate}|{query_id}|{sorted(support_ids)}|{params_hash}")[:8]`
→ 相同请求必然得到相同 ID，天然去重、可复现。

**统一去重键**（§2.2 与 §4.2 原先不一致，此处统一）：

```
dedup_key = (action, candidate, tuple(sorted(input_evidence_ids)))
```

命中 → 返回既有 `evidence_id`、写一条 `EvidenceAccessLog`、**不扣预算**。

### 4.3 `ActionEvent`（可完整重放）

```python
@dataclass
class ActionEvent:
    event_id: str
    step_id: int
    action: str
    input_evidence_ids: tuple[str, ...]
    output_evidence_ids: tuple[str, ...]   # COMMIT/ABSTAIN 时为空（终态不产生证据）
    candidate_ids: tuple[int, ...]
    action_params: dict
    cost: float
    latency_ms: float
    status: Literal["OK", "REJECTED_PRECONDITION", "REJECTED_BUDGET", "INVALID_OUTPUT"]
    model_version: str
    prompt_version: str
    card_ids: tuple[str, ...]              # 本次调用使用的 Visual Evidence Cards
```

- 每 episode 落盘 `episode_{query_id}.json`，内容 = `ActionEvent` 序列 + 终态；
- **重放要求**：给定落盘文件可完全重建决策路径（E11-0 强制验证，重放率必须 100%）。

---

## 5. 五类动作（P0-3 与 E-3 修订）

### 5.1 动作接口

| 动作 | 输入 | 输出 | 前置条件 | 防重复 |
|---|---|---|---|---|
| **A1** `EXPAND_TOPK` | `query_id`, `k` | 新增候选（≤ `c3_top8`） | 当前候选数 < 8 | 每查询 1 次 |
| **A2** `RETRIEVE_SUPPORT` | `candidate` | `SUPPORT_RETRIEVAL` 证据（5 支持样本 + 卡片） | 未检索过 | 每候选 1 次 |
| **A3** `LOCAL_COMPARE` | `candidate`, `support_ids⊆5` | `LOCAL_MATCH` 证据 + Visual Card | 已执行 A2 | 每 (候选, 支持样本) 1 次 |
| **A4** `VERIFY_CONFLICT` | `candidate`, `e1, e2` | `CONFLICT` 证据 | 该候选 ≥2 条证据 | 每 (候选, 证据对) 1 次 |
| **A5** `COMMIT` / `ABSTAIN` / `FALLBACK_CV` | `candidate`/null | 终态（**不产生证据**） | 预算耗尽或置信达标 | 仅 1 次 |

### 5.2 三终态语义（**P0-3 修复**）

| 终态 | 含义 | 输出 | 在全量指标中的处理 |
|---|---|---|---|
| **COMMIT** | 提交 Agent 判断 | 类别 id | 正常计分 |
| **ABSTAIN** | 不输出类别，**转人工复核** | `null` | **计为未正确分类（错误）**；另报覆盖子集的选择性指标 |
| **FALLBACK_CV** | 放弃 Agent 判断，返回 **CV-A1** 结果 | `a1_pred` | 正常计分（并单独标记该分支的触发率） |

> **旧版错误**：把"ABSTAIN 时返回 C3 top-1"称作弃权——那是 **FALLBACK**，不是弃权。
> 本版起：**ABSTAIN 绝不输出类别**。

**指标口径（必须同时报告）**：Full Macro-F1（ABSTAIN 计错）、Coverage、Selective Accuracy、Selective Risk、Abstention Rate、Fallback Rate。

**命名纪律**：Qwen 冻结、奖励不参与训练 → 只能称 **Evidence-conditioned Abstention**，**禁止**称 "learned abstention"。

### 5.3 工具成本（E-3 修复）

- **单位**：以 **CV-A1 单次在线推理**（8 维证据 MLP 前向 + 分数读出）为 **1.0 参考单位**。
- 成本必须由 **E11-0 实测**填写：`latency_p50/p95`、`FLOPs`、`peak_vram_mb`、`cache_read_mb`、`online/offline` 标记。
- **预算集固定为 `B = {1, 2, 4, 6, 8}`**（单位：A1 等价成本），Table 4 按此五档报告。
- **不得**把"平均动作次数"直接当作计算预算；必须同时给平均成本、平均动作数与 P50/P95 延迟。

### 5.4 A4 `VERIFY_CONFLICT` 的可实现算法（不得只给名字）

```
输入：候选 c 的两条证据 e1, e2（通常是 LOCAL_MATCH 与 PROTOTYPE）
1) 通道级冲突：  d_ch = 1 - cos( pool(e1.patch_pairs), pool(e2.patch_pairs) )   # 用 patch 对的均值特征
2) 排名级冲突：  d_rk = |rank_{e1}(c) - rank_{e2}(c)| / (K-1)
3) 分数级冲突：  d_sc = |z(e1.scalar) - z(e2.scalar)|                          # 候选集内 z-score
输出：conflict = w1·d_ch + w2·d_rk + w3·d_sc ，w 由**内层 OOF** 拟合（线性，3 参数）
```

若 `conflict > τ_c`（内层确定），L3 必须再次取证或转 `ABSTAIN`。

---

## 6. 奖励、预算与嵌套验证（E-4、P0-6 修订）

### 6.1 奖励（**离线效用评价，不是训练奖励**）

$$
R=\mathbb{1}[\hat y=y]-\lambda_c\frac{C_{used}}{C_{\max}}-\lambda_r\mathbb{1}[\text{abstain}\wedge y\in\text{Top-}5]-\lambda_x\mathbb{1}[\text{invalid\_call}]
$$

| 参数 | 值 | 说明 |
|---|---|---|
| `C_max` | 8.0 参考单位 | 单 episode 预算上限 |
| `λ_c` | 0.10 | 成本权重 |
| `λ_r` | 0.05 | 不必要弃权 |
| `λ_x` | 0.50 | **`invalid_call`**（旧版写作 `inv-valid`，符号歧义已修正） |

> **明确声明**：Qwen 冻结、不参与训练，故 `R` **仅用于离线策略评估与敏感性分析**，不产生梯度。

### 6.2 置信度（E-4 修复）

- Qwen 输出的 `confidence` **不是概率**，不得直接用于 ECE。
- 必须构建**校准置信度**：

```
p_cal = σ( a0 + a1·z(a1_margin) + a2·n_valid_evidence + a3·z(conflict) + a4·logit(p_c3) )
```
其中系数 `a` 由**内层 OOF** 拟合（5 参数线性，禁止非线性以免过拟合），外层留出源不得参与。

### 6.3 预算与停止

| 条件 | 值 |
|---|---|
| 最大步数 | 6（不含终态） |
| 最大预算 | 8.0 参考单位 |
| 置信停止 | `p_cal ≥ τ_hi` 且 `a1_margin ≥ δ` → `COMMIT` |
| 低置信 | `p_cal < τ_lo` 且 证据数 ≥ 3 → `ABSTAIN` |
| 强制停止 | 预算/步数耗尽 → `FALLBACK_CV` |
| 阈值来源 | **内层 OOF**（见 §6.4），外层零参与 |

### 6.4 **嵌套验证协议**（P0-6 修复）

```
【外层】4 折 Source-LOSO：held ∈ {X, G, H, L}
   └─ 内层开发池 = 其余 3 个来源
        └─ 【内层】3 轮 Source-LOSO（每轮 2 源训练 / 1 源验证）
             └─ 内层 OOF（3 轮拼接）用于：
                  · Prompt 版本选择
                  · 动作阈值 τ_hi/τ_lo/δ/τ_c
                  · 预算与停止规则
                  · conflict 权重 w、校准系数 a
   └─ 外层 held 只在**全部超参冻结之后**评估一次
```

**关键约束（新增）**
1. **不得直接复用现有外层 CV-A1 的 OOF 预测做内层调参**——外层 A1 模型可能已见过内层来源数据。
   **必须重新生成合法的内层 A1 OOF 预测**（或提供经审计的严格交叉拟合缓存），并在 `preflight/` 中保存其生成脚本与 SHA256。
2. 每一轮内层训练**只能**看到该轮的 2 个来源；标准化统计量同样只由这 2 源拟合。
3. **Pilot 规模**：至少 **2,000 条独立查询**（内层 OOF 拼接后去重）；同一 `query_id` 在不同嵌套轮次中**不得重复计数**为独立样本。
4. 外层评估**只允许一次**；任何二次调参即作废该折。

---

## 7. 对照矩阵（P0-4、P0-5 修订）

| 编号 | 方法 | 作用 | 对齐要求 |
|---|---|---|---|
| **P0** | **CV-A1** | 主基线（0.7945） | 冻结 |
| **P1** | **Static-Evidence MLLM**：一次输入全部证据卡，不做多轮 | 检验"多轮"是否必要 | 同工具、同卡片、同预算（单轮成本须 ≤ 多轮平均成本） |
| **P2** | **Rule-based Agent**：阈值驱动动作（无 LLM 决策） | 检验"LLM 决策"是否必要 | 同状态、同工具、同预算、同停止规则 |
| **P3** | **MLP-based Agent**：以 AgentState 为输入的小型策略网络（Same-information Policy Baseline） | **最关键对照** | 与 P4 **同初始状态、同候选集、同工具权限、同预算、同停止规则**；输入信息**完全一致** |
| **P4** | **Proposed MLLM Agent**（Visual Evidence Cards） | 主方法 | — |
| **P5** | **Random-Agent**：随机合法动作 | 辅助下界 | 同预算 |
| **P6** | **Oracle（上界）** | 定位可纠错空间 | 用真标签；**不得进入主表排名**，标注 `ORACLE — not a method` |

**命名纪律（P0-4 修订）**：P3 vs P4 **不得**称"参数量匹配"（7B vs 小型 MLP 无法真匹配），
统一称 **Same-information Policy Baseline**。

**静态 Top-8 对照（P0-5 强制）**：若 P4 启用 `EXPAND_TOPK`，必须并列一行
**Static Top-8**（A1 分数在 Top-8 上取 argmax，无 Agent），并报告其 Recall 与 Oracle 上界。

**对齐硬要求（P1–P5）**
1. 同工具：同一 L1 证据函数、同一 L2 记忆、同一 Visual Card 生成器；
2. 同划分：同一 4 折 LOSO、同一 group_id 隔离、同一 OOF 查询集；
3. **同预算**：报告平均成本与平均动作数；不同者必须对齐到相同平均成本后才可比较；
4. 同停止规则与同阈值来源（内层 OOF）。

---

## 8. 表与图（沿用六图五表，仅修订 F4）

| 编号 | 内容 | 修订点 |
|---|---|---|
| **F1** | 总体架构（L1–L4 + Visual Evidence Cards 通路） | 体现图像进入 Qwen 视觉通路 |
| **F2** | 数据集与跨载体协议 | G 改为 **16,259**；第三方 5,019 单列 |
| **F3** | 纯 CV → MLLM+Agent 性能阶梯 | 含 P0–P6 与 CI |
| **F4** | **DINO-grounded Patch Evidence Map** | **不称 Qwen attention**；遮挡验证见 §9 |
| **F5** | 多轮取证与纠错轨迹 | 由 `ActionEvent` 重放生成，禁止手绘 |
| **F6** | 预算—性能—风险曲线 | 预算集 `{1,2,4,6,8}` |

| 表 | 内容 |
|---|---|
| Table 1 | 主结果（Macro-F1 / Top-1 / Top-5 条件准确率 / R-D-Net / ECE / Coverage） |
| Table 2 | 四来源（L 单列低功效） |
| Table 3 | Head/Medium/Tail |
| Table 4 | 预算与效率（真实成本、动作数、P50/P95） |
| Table 5 | 消融 + ≥20 条失败案例（含动作序列与失败码） |

---

## 9. F4 遮挡验证（G-F4 修订）

**旧版**："遮挡后匹配分下降 ≥ 30%"——过于绝对、依赖尺度。
**新版**：

1. 选该候选的 **Top-k 关键 patch**（k 由内层固定，如 8）；
2. 生成两组遮挡掩码：
   - **关键遮挡**：遮盖这 k 个 patch；
   - **随机遮挡**：随机遮盖**相同面积**的 k 个 patch（重复 20 次取均值）；
3. 指标：`Δ_match = match(原图) − match(遮挡)`；
4. **判据**：`Δ_key − Δ_rand` 的**配对 bootstrap 95% CI 下界 > 0**（按 query 聚类）。

不满足 → 图中必须标注 **"可视化不可作为证据"**，且不得据此声称模型"关注笔画结构"。

---

## 10. GATE（修订版）

### E11-0 PRE-FLIGHT（工程自检，**允许现在开展**）

| 项 | 判据 |
|---|---|
| 环境 | Python/PyTorch/Transformers 版本快照；Qwen 权重可加载；GPU1 显存记录 |
| **视觉通路** | Visual Evidence Card → Qwen 视觉编码器**真实前向**成功；图像 token 数记录 |
| **Text vs Cards** | 两套输入均可运行，且 structured_text 与图像同源校验通过 |
| **换序测试** | Query/Support 互换 + 候选 5 排列，候选等变率 ≥ **0.99** |
| JSON Schema | 受约束输出解析成功率 ≥ **99.5%**；非法引用被拦截 100% |
| **ActionEvent 重放** | 落盘 → 重放 → 决策路径一致率 **100%** |
| Evidence ID | 组合哈希去重生效 100%；重复请求不扣预算 |
| 初始状态 | `a1_pred` 与 CV-A1 预测**逐条一致**（9,331 条） |
| 工具成本 | 五工具实测 latency/FLOPs/VRAM/缓存读取；以 A1 为 1.0 单位 |
| 终态合法性 | COMMIT/ABSTAIN/FALLBACK_CV 均可在**不产生新证据**的情况下完成 |
| 封存核验 | `Y`/`val_agent`/`test_frozen` 访问计数 == 0 |
| SHA256 | 支持集、patch 缓存、组件缓存、清单全部核验一致 |

### E11-1 内层 Pilot（≥ 2,000 独立查询）

| 判据 | 阈值 |
|---|---|
| P4 vs P0（CV-A1） | ≥ **+1.0 pp**，CI 下界 > 0 |
| **P4 vs P3（MLP Agent）** | ≥ **+0.5 pp**，CI 下界 > 0 |
| P4 vs P2（Rule Agent） | ≥ **+0.5 pp** |
| P4 vs P1（Static MLLM） | ≥ **+0.5 pp**（证明多轮必要） |
| 预算对齐 | 与 P1/P2/P3 的平均成本差 ≤ 10% |
| Tail | ≥ −0.5 pp |
| H1b Preservation | Damage Rate ≤ **5%** |

### E11-2 四折全量

| 判据 | 阈值 |
|---|---|
| Macro-F1 vs P0 | ≥ **+1.0 pp**，CI 下界 > 0 |
| Top-1 | ≥ −0.5 pp |
| Tail | ≥ −1.0 pp |
| 源正数 | ≥ 3/4 |
| Abstention Rate | ≤ **30%**（且必须报告 Fallback Rate） |
| 90% Coverage 选择性风险 | 显著低于校准 A1 阈值策略 |
| 高置信子集 | 不低于 CV-A1 |

### E11-3 机制归因（**核心**）

| 判据 | 阈值 |
|---|---|
| **P4 vs P3（同信息策略基线）** | ΔMacro-F1 ≥ **+0.5 pp** 且 CI 下界 > 0 |
| P4 vs P5（随机动作） | ≥ **+1.0 pp** |
| F4 遮挡 | `Δ_key − Δ_rand` 的 CI 下界 > 0（§9） |
| F5 重放率 | 100% |

> **E11-3 未过时的写作纪律**：只能报告"Agent 机制有效"或"容量效应"，
> **不得**宣称 MLLM 不可替代；反之若 P4 ≈ P3，则必须降低 MLLM 创新主张。

---

## 11. 泄漏与封存检查清单（10 项，含 E-5 加严）

| # | 检查 | 通过标准 |
|---|---|---|
| L-1 | 冻结支持集 SHA256 未变 | 与 `folds_5shot_cache.json` 记录一致 |
| L-2 | `support_groups ∩ query_groups == ∅` | 每折每类为 0 |
| L-3 | 训练折不含留出来源 | 断言为空 |
| L-4 | 标准化仅由训练分区拟合 | 单测 |
| L-5 | 阈值/超参仅由内层 OOF 选择 | 搜索日志只含内层 |
| L-6 | `Y` 源零访问 | 计数 == 0 |
| L-7 | `val_agent` 零访问 | 计数 == 0 |
| L-8 | **`test_frozen` 零访问** | 计数 == 0（本轮不再例外） |
| L-9 | 候选仅来自 `c3_top8` | 越界报错 |
| L-10 | 证据 payload 不含真标签 | 字段白名单校验 |

失败 → 停止该实验，写 `experiments/AUDIT_LOG.md` 后重跑。

---

## 12. 止损与归因（预登记）

### 12.1 阶段推进（禁止跳阶、禁止同进程）

```
E11-0 PRE-FLIGHT（工程）→ 复审 → E11-1 内层 Pilot（≥2,000 查询，独立进程）
→ 复审 → E11-2 四折全量（只评一次）+ E11-3 归因
```

### 12.2 止损条件

| 条件 | 动作 |
|---|---|
| E11-0 任一项失败 | 停；只报工程结论 |
| Pilot P4 vs P0 ≤ 0 | 停 |
| Pilot P4 vs P3 ≤ 0 | 停（并记录"MLLM 决策未胜同信息策略"） |
| Pilot 增益 ∈ (0, +0.3 pp) | 允许 1 次协议修正（不得改数据），仍不达则停 |
| 全量 CI 跨 0 | 停，不进入组合 |
| Abstention > 30% 或 Tail 退化 > 1 pp | 停，回退 CV-A1 |

### 12.3 归因纪律

1. 必须同时报告 P4 vs P0/P1/P2/P3/P5；
2. P4 > P0 但 P4 ≈ P3 → 结论只能是**"策略增益来自信息与预算，而非 LLM"**；
3. 仅 Tail 提升 → 必须附 39 类的功效分析；
4. 所有负结果保留在仓库，不得删改。

### 12.4 QLoRA 准入（维持从严）

同时满足才可考虑：E11-0/1/2 全过；**P4 显著优于 P3**；内层显示"证据充分但输出不稳定"（同证据换序决策不一致率 > 5%）。

---

## 附录 A：数字来源对照

| 数字 | 来源 |
|---|---|
| CV-A1 0.794501 / 0.799378；三种子 0.7948 ± 0.0004 | `experiments/exp_012/metrics/exp012_summary.json` |
| C3 0.713334 / 0.716108；分折 | `experiments/exp_009b/audit/baseline_recomputed.json` |
| B7b 0.767798 / 0.772157 | `experiments/exp_010b/audit/baseline_audit.json` |
| 归因 +8.12 pp / 交互 +1.31 pp | `experiments/exp_014/metrics/exp014_attribution.json` |
| 142 / 129 / 118；443；8,949；6 组 SHA | `experiments/exp_007_crosscarrier_data_audit/gate_x1_summary.json` |
| 8,637 OOF 簇 | 复算 `experiments/exp_009b/pilot/c3_oof_predictions.npz` |
| HUST 官方来源计数（G=16,259 / 合计 140,053） | `dataset_inventory/hust_obc_source_counts.csv`（`deciphered`+`undeciphered`） |
| 第三方 5,019 不参与实验 | 同上（`GuoXueDaShi_1390` 行） |
| Pilot 偏差 6–8 pp | `experiments/mechanism_evidence/mechanism_screening_cn.md` §4 |

## 附录 B：本版**不**包含

- ❌ 任何已完成的 Agent / MLLM 结果（`exp_017_agent` 尚未运行）
- ❌ 任何阈值搜索结果（禁止在 E11-0 阶段做内层搜索）
- ❌ 对 `Y` / `val_agent` / `test_frozen` 的任何访问
- ❌ 对历史 `exp_011`–`exp_016` 结果的修改

---

*本文件为 v2 修订版，等待 GPT 复审后方可冻结为 `SPEC_FREEZE`。*
