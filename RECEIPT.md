# RECEIPT — GitHub 镜像同步与 exp_010b 审计快照

> 执行时间：2026-12-04（CST）｜执行范围：**仅 git 远程配置与只读文件导出**
> **未启动任何训练/推理脚本，未占用 GPU**（GPU0/GPU1 显存均 <200 MiB，无可疑进程）
> 未修改 exp_011–016 的任何历史结果文件

---

## 1. GitHub 推送确认

| 项 | 值 |
|---|---|
| 目标仓库 | `https://github.com/klayt0923-sudo/lz_env.git` |
| remote 名 | `github`（新增；**原 Gitee `origin` 保留未动**） |
| 推送内容 | **28 个分支** + **2 个标签**（`jiandu-254-v1.0`、`phase1-baseline-v1.0`） |
| 结果 | ✅ 全部成功（远端 `git ls-remote --heads` 返回 28 个 ref，`--tags` 返回 4 个 ref = 2 个标签×2） |
| Token 处理 | 推送后已执行 `git remote set-url github https://github.com/klayt0923-sudo/lz_env.git`，**`.git/config` 已确认无 `ghp_` 前缀明文** |

> ⚠️ **安全提醒**：本次任务的书面对话中包含了明文 GitHub PAT（`ghp_1hv…`）。该 token 已在对话上下文中暴露，
> 建议**立即在 GitHub Settings → Developer settings 中撤销并重新签发**；本仓库配置已不含该 token，
> 后续推送请改用 SSH key 或 credential helper。

---

## 2. 仓库体积统计（适配 Gemini/GPT 代码库导入限制）

| 指标 | 值 | 限额 | 状态 |
|---|---:|---:|---|
| `.git` 目录体积 | **20.9 MB** | <100 MB | ✅ |
| HEAD 受控文件总量 | **12.0 MB / 382 个文件** | — | ✅ |
| 历史中 >10 MB 的 blob | **0 个** | 0 | ✅ |
| 最大单文件 | 3.64 MB（`jiandu_254_v1_clean_manifest.csv.gz`，清单非图像） | 10 MB | ✅ |

**大文件检查命令与结果**（空输出 = 无超标 blob）：

```bash
git rev-list --objects --all \
  | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' \
  | awk '$1=="blob" && $3 > 10485760'
```

**防泄漏确认**：`数据集/`（659 MB）、`_server_snapshots/`（266 MB）、全部 `*.npy/*.npz/*.pt/*.safetensors/*.bin`
均在 `.gitignore` 中，`git ls-files` 命中数 = **0**；封存区（Jiandu `val_agent`、HUST-OBC `Y` 源）**从未进入本仓库**。

---

## 3. 版本演进确认（`8d974f6` → `f7b12af`）

```
8d974f6 exp(009a) 数据审计 + Top-K 召回 + Oracle 上限 + 置信度覆盖 → GATE X3-0 PASS
3a63382 exp(009b) A-R: 严格支持集审计 + CC_core 冻结 + 基线重核
a6a5cfe exp(009b) Qwen2.5-VL-7B 六图视觉比较 → GATE X3-1/X3-2 双 FAIL（止损）
0d8a7a7 exp(009c) Pairwise Visual Verification → GATE X3-4A/B 双 FAIL（止损）
b380b55 exp(010a) 纯 CV 证据重排序 → GATE X4-A/X4-B PASS
f7b12af exp(010b) 第一阶段：B7b 泄漏审计（已修正）+ X5-0 接口工程门 FAIL（含根因诊断）
```

`8d974f6..f7b12af` 共 **42 个文件、+9,181 行、0 删除**（全部为新增实验产物与脚本）。

---

## 4. AUDIT_BUNDLE_exp010b.md

| 项 | 值 |
|---|---|
| 路径 | 仓库根目录 `AUDIT_BUNDLE_exp010b.md` |
| 体积 | **78.9 KB**（远低于任何导入限制） |
| SHA256 | 见 §5（提交后由 git 内容确定） |
| 提交分支 | `docs/mechanism-evidence`（原 `exp/017-mechanism-evidence` 已改名，旧名已在两个远端删除） |

### 8 项材料对照

| # | 要求 | 位置 | 状态 |
|---|---|---|---|
| 1 | exp_010b 最终版完整实验报告全文 | §1（全文内联） | ✅ |
| 2 | 分支/HEAD/最近 15 条 commit + `8d974f6..f7b12af` 的 `--stat` 与关键代码 diff | §2.1–2.6 | ✅ |
| 3 | `scripts/run_exp010b_x5_0.py` 完整源码 | §3（331 行全文） | ✅ |
| 4 | Evidence Token 构造代码 + 张量维度说明 | §4（含 169 token 维度表 + 构造/投影代码） | ✅ |
| 5 | Qwen 输入/输出与候选打分头完整源码 | §5（接入方式 + `CandidateHead` + `forward_loss`） | ✅ |
| 6 | 4 次训练尝试的 Loss / 梯度范数 / 学习率 / 排列一致性日志 | §6（4 份服务器原始日志全文，含发散轨迹 8192/16384） | ✅ |
| 7 | 100 个查询的逐样本预测 + 候选换序前后原始分数 | §7（`permutation_results.csv` 表头 + 前 100 行 + 聚合统计） | ✅ |
| 8 | B7b 逐折训练/标准化代码 + OOF 汇总指标 | §8（训练代码 + 六问审计 JSON + OOF 表） | ✅ |

> 关于第 7 项的口径说明（已在 §7 开头注明）：exp_010b 的 X5-0 是 **DINO-evidence→Qwen 软 token 接口**，
> 其排列测试只输出聚合指标；**逐样本的换序前后原始分数**由 exp_009b 的六图接口测试保存
> （`experiments/exp_009b/pilot/permutation_results.csv`，200 查询 × 5 排列 = 1,000 次推理，与候选置换协议同源）。
> 未伪造、未拼接不存在的数据。

---

## 5. 校验信息

| 文件 | SHA256 |
|---|---|
| `AUDIT_BUNDLE_exp010b.md` | `447bd136c69ef5fa7379b98d0cd9f4f6e9b4d70ae6753b48803840eaeee0c587` |
| `RECEIPT.md` | 自校验不适用（文件内含自身哈希会破坏哈希）→ 以 git 提交 `68262c1` 与远端 ref 为准 |

---

## 6. 未执行事项（明确声明）

- ❌ 未启动任何训练/推理（无 GPU 占用）
- ❌ 未改动 exp_011–016 的历史结果文件
- ❌ 未上传数据集图像、权重、特征缓存
- ❌ 未在仓库中留下任何明文 Token
- ✅ 仅做了：git remote 配置、只读导出、Markdown 组装、commit、push

---

## 7. 追加：数据集清单包（2026-12-04 后续）

按主控确认，**不推送原始图像**，改为推送**轻量清单包** `dataset_inventory/`（5 个文件，合计 **9.6 KB**）：

| 文件 | 内容 | 大小 |
|---|---|---:|
| `DATASET_INVENTORY.md` | 两个数据集的完整统计、CC_core 契约、封存清单 | 4.5 KB |
| `hust_obc_source_counts.csv` | HUST-OBC 按子集 × 来源字母的计数 | 231 B |
| `jiandu_254_class_counts.csv` | Jiandu-254 逐类计数（254 行） | 1.9 KB |
| `cc_core_118_contract.json` | 118 类清单结构 / 折查询数 / 基线指标 | 2.0 KB |
| `checksums.sha256` | 关键清单文件 SHA256 + 字节数 | 991 B |

**关键统计（仅计数，无图像）**

- HUST-OBC 本地副本：**已释读 77,064 / 未释读 62,989 / 合计 140,053**，与官方统计**逐项精确一致**；
  另含第三方子集 `GuoXueDaShi_1390`（5,019，不参与实验）
- 来源字母：X 24,103 / G 21,278 / H 81,578 / L 14,053 / **Y 4,060（已释读 1,697 + 未释读 2,363，封存，仅保留计数）**
- Jiandu-254 v1.0：**58,509 图 / 254 类**

**平台状态**：`docs/mechanism-evidence` 已同时推送至 `github` 与 `origin`（同一 commit `fa44ef9`），
旧分支 `exp/017-mechanism-evidence` 已在两个远端删除；两端各 **28 个分支**。
仓库 HEAD 受控文件总量 **12.1 MB / 390 文件**，仍远低于 100 MB 限制。