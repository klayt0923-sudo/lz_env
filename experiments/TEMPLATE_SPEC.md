# SPEC · 实验设计书 `exp_XXX_name`

> 使用方式：
> 1. 先开分支：`git checkout main && git pull origin main && git checkout -b exp/XXX-name`
> 2. 复制本模板：`cp experiments/TEMPLATE_SPEC.md experiments/exp_XXX_name/SPEC.md`
> 3. 逐字段填写，**不允许留空**；不适用写 `不适用（原因）`。
> 4. 代码写完后先做冒烟测试，通过才提交全量训练（见 `AGENT_RULES.md` 铁律 2）。
> 5. 实验结束按 [`TEMPLATE_RECEIPT.md`](TEMPLATE_RECEIPT.md) 出具回执。

| 字段 | 值 |
|---|---|
| 实验编号 | `exp_XXX_name` |
| 实验名称 | `<简短英文/中文名>` |
| 分支 | `exp/XXX-name` |
| 负责人 / 智能体 | `<name>` |
| 提出日期 | `YYYY-MM-DD` |
| 预计耗时 | `<小时/GPU·天>` |
| 上一实验（父节点） | `<exp_XXX_name 或 无>` |
| 执行目标（派活单） | `ssh <lab-3090 / autodl-gpu>` |
| 指定显卡 | `CUDA_VISIBLE_DEVICES=<2 / 全部>` |
| 断点续训 | `开启（--resume auto）` / 关闭 |
| 自动关机 | `开启`（AutoDL）/ `关闭`（实验室 3090） |

> **派活单三要素**（填在下面这一行，本地 DSH 照此派活，两台机器操作完全同构）：
>
> ```text
> 执行目标：ssh <lab-3090> | 指定显卡：CUDA_VISIBLE_DEVICES=<2> | 断点续训：开启 | 自动关机：<关闭>
> ```

---

## 1. 假设与目标

### 1.1 一句话假设

> 如果我们 `<改动/方法>`，那么在 `<任务与指标>` 上会 `<预期变化>`，因为 `<机制解释>`。

### 1.2 可证伪的判定

- **支撑假设的结果**：`<指标组合与阈值>`
- **推翻假设的结果**：`<指标组合与阈值>`
- **中性结果**（无显著差异）时的结论：`<...>`

### 1.3 目标（按优先级）

1. 主目标：`<必须达成的科学结论>`
2. 次目标：`<...>`
3. 非目标（本次明确不做）：`<...>`

### 1.4 相关工作与本文差异

| 工作 | 做法 | 与本次实验的关系 |
|---|---|---|
| `<论文/代码链接>` | `<一句话>` | `<借鉴/对比/不作为基线>` |

---

## 2. 改动文件与核心公式 / 接口

### 2.1 改动文件清单

| 文件 | 类型 | 说明 |
|---|---|---|
| `<路径>` | 新增 / 修改 / 删除 | `<改动要点>` |
| `<路径>` | 修改 | `<改动要点>` |

### 2.2 核心公式

用 LaTeX 写明本实验引入或修改的数学表达，并注明符号含义。

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{task}}
+ \lambda_1 \mathcal{L}_{\text{reg}}
+ \lambda_2 \mathcal{L}_{\text{route}}
$$

- `\mathcal{L}_{\text{task}}`：`<任务损失，具体到数据/标签>`
- `\lambda_1, \lambda_2`：`<取值与调参理由>`

### 2.3 接口约定（函数/类签名）

```python
# 必须写清输入输出的 shape 与 dtype，防止维度错误
def forward(self, images: Tensor[B, 3, H, W], task_ids: Tensor[B]) -> dict[str, Tensor]:
    ...
```

| 接口 | 输入 | 输出 | 约束 |
|---|---|---|---|
| `<函数/类>` | `<shape/dtype>` | `<shape/dtype>` | `<显存/分辨率/词表>` |

### 2.4 配置项（新增/修改的超参）

| 配置键 | 默认值 | 本实验值 | 说明 |
|---|---|---|---|
| `<config.key>` | `<v>` | `<v>` | `<...>` |

---

## 3. 运行环境与指定 GPU

### 3.1 软件环境

| 项 | 版本 |
|---|---|
| OS | `<Linux/Windows 版本>` |
| Python | `<3.10.x>` |
| PyTorch / CUDA | `<2.x / 12.x>` |
| Transformers / PEFT | `<...>` |
| 其他关键包 | `<...>` |
| 随机种子 | `<seed>` |

### 3.2 硬件与 GPU 指定

| 项 | 值 |
|---|---|
| 执行目标（SSH 别名） | `ssh <lab-3090 \| autodl-gpu>` ← **必填** |
| 机器 | `<主机名 / 云实例>` |
| GPU 型号与数量 | `<RTX 3090 24G × 1>` / `<A100 80G × 1>` |
| 指定 GPU | `CUDA_VISIBLE_DEVICES=<0>` ← **必填** |
| 显存预算 | `<22GB>` |
| 预期峰值显存 | `<...GB>` |
| 机器角色（--role） | `<(lab \| autodl)>` ← **必填**，决定是否允许关机 |
| Conda 环境 | `conda activate <环境名>`（远程必须显式指定） |
| 数据集根目录 | `{DATA_ROOT}/<子目录>`（严禁写死绝对路径） |
| 计费模式 | 实验室 3090 = 预约免费（`--no-shutdown`） / AutoDL = 按小时（跑完关机） |
| 无卡模式准备阶段 | `<改代码/拉数据/看日志 用无卡模式，约 0.1 元/小时>` |
| 自动关机 | `<开启（AutoDL） / 关闭（实验室接力，红线)>` |
| 抢卡闸门 | 指定卡已用 > 2048 MiB 即中止（`--max-used-mb`，lab 硬红线） |
| 提交闸门 | 单文件 > 10MB 禁止入库（`scripts/guard_commit.py` / pre-commit hook） |

### 3.3 环境启动与运行命令

```bash
# 环境（远程机器）
conda activate <环境名>          # 必须显式指定，派活时用 --conda-env 传入
export CUDA_VISIBLE_DEVICES=0
export PYTHONHASHSEED=<seed>
echo $DATA_ROOT                 # 数据集根目录，配置里写 ${DATA_ROOT}/...

# 冒烟测试（必须先跑，且只在非占用卡时段/轻量卡/无卡模式）
bash scripts/smoke_test.sh --exp exp_XXX_name --config configs/exp_00X.yaml --gpu <2>
# → 必须看到 SMOKE: PASS 才能进有卡时段；失败最多修 3 轮

# 派活（本地执行：push → ssh → pull → tmux 拉起）
bash scripts/launch_remote.sh --target <lab-3090|autodl-gpu> --role <lab|autodl> \
  --exp exp_XXX_name --config configs/exp_00X.yaml --conda-env <环境名> --gpu <2>
```

### 3.3.1 远端启动（tmux 内，默认 --resume auto）

```bash
# AutoDL：跑完自动回执 + 推送 + 关机
bash scripts/run_and_shutdown.sh --exp exp_XXX_name --config configs/exp_00X.yaml \
  --role autodl --conda-env <环境名> --gpu <0>

# 实验室 3090：免费卡时，跑完只回执不关机（role=lab 会强制忽略 --shutdown）
bash scripts/run_and_shutdown.sh --exp exp_XXX_name --config configs/exp_00X.yaml \
  --role lab --conda-env <环境名> --gpu <2>

# 演练：只打印命令，不训练不推送不关机
bash scripts/run_and_shutdown.sh --exp exp_XXX_name --config configs/exp_00X.yaml --dry-run
```

### 3.3.2 断点续训接力（预约制关键）

| 项 | 值 |
|---|---|
| 续训模式 | `--resume auto`（由 `scripts/ensure_resume.py` 解析最新 checkpoint） |
| 存档频率 | 每 `<50>` 步 + 每轮覆盖写 `last.ckpt` |
| best.ckpt | 指标刷新时另存 `best.ckpt`，**只用于评测，不参与续训** |
| 单段预算 | `<h>`（必须在预约时段内留 10 分钟余量） |
| 预计段数 | `<2~3>` 段接力跑完 |
| 接力记录 | 每段结束写进 `RECEIPT.md` 的「断点续训接力记录」表 |

> 冒烟测试固定 `--resume off`，不会污染真实 checkpoint。

### 3.4 数据与产物路径

| 项 | 路径 | 是否入库 |
|---|---|---|
| 数据根目录 | `${DATA_ROOT}/<子目录>`（严禁写死绝对路径） | 否（已 gitignore） |
| checkpoint 输出 | `checkpoints/exp_XXX_name/`（`last.ckpt` + `best.ckpt`） | 否 |
| 日志 | `experiments/exp_XXX_name/logs/` | 否 |
| 图表 | `figures/exp_XXX_name_*.png` | 是（单图 ≤ 5MB） |

---

## 4. 消融矩阵

### 4.1 消融设计

| 编号 | 变体 | 改动点 | 目的（验证什么） |
|---|---|---|---|
| A0 | Baseline | 不改动，原始配置 | 参照锚点 |
| A1 | + 主改动 | 仅开 `<方法>` | 主效应 |
| A2 | + 主改动 − 组件 X | 去掉 `<组件>` | 组件 X 的贡献 |
| A3 | 超参扫描 | `<lr / rank / λ>` | 稳健性与敏感性 |
| A4 | 反向对照 | `<与假设相反的操作>` | 排除平凡解释 |

### 4.2 运行矩阵（每个 cell 一行，必须实跑）

| 变体 | 关键超参 | 种子 | 预计耗时 | 状态 |
|---|---|---|---|---|
| A0 | `<...>` | 0 | `<h>` | ☐ 未开始 |
| A1 | `<...>` | 0 | `<h>` | ☐ 未开始 |
| A2 | `<...>` | 0 | `<h>` | ☐ 未开始 |
| A3 | `<...>` | 0 | `<h>` | ☐ 未开始 |

### 4.3 评测协议（固定，不得随实验漂移）

- 评测集：`<split 名称，禁止触碰 sealed_test>`
- 指标：`<每个任务的指标名 + 计算脚本>`
- 汇总口径：`Macro 平均 / Micro 平均 / 每任务`
- 显著性：`<多次种子均值±标准差 / bootstrap 置信区间>`

### 4.4 计算成本预算

| 项 | 预算 | 上限红线 |
|---|---|---|
| 单次训练时长 | `<h>` | `<h>` |
| GPU 卡时 | `<h>` | `<h>` |
| 磁盘（ckpt + 日志） | `<GB>` | `<GB>` |

---

## 5. 冒烟测试与达标红线

### 5.1 冒烟测试清单（全部通过才能开全量）

| # | 检查项 | 方法 | 期望 | 结果 |
|---|---|---|---|---|
| S1 | 语法/导入 | `python -c "import <module>"` | 无异常 | ☐ |
| S2 | 数据加载 | `--limit-train 64` | 正常出 batch，shape 正确 | ☐ |
| S3 | 维度对齐 | 20 步前向+反向 | 无 shape mismatch | ☐ |
| S4 | 显存 | `torch.cuda.max_memory_allocated()` | ≤ `<XX>GB`，无 OOM | ☐ |
| S5 | 优化器与保存 | 20 步后保存/重载 ckpt | 可保存、可加载 | ☐ |
| S6 | 评测链路 | `--limit-dev 32` 跑完评测 | 指标可计算、非 NaN | ☐ |
| S7 | 日志与断点续训 | 中断后 `--resume` | 能恢复 step | ☐ |

冒烟测试证据：`experiments/exp_XXX_name/logs/smoke_<时间戳>.log`（摘要写入 RECEIPT）。

### 5.2 达标红线（Hard Gate）

**通过（PASS）当且仅当全部满足：**

- 主指标：`<指标>` ≥ `<阈值>`（相对 A0 提升 ≥ `<+X pp>`）
- 无任务塌陷：任一任务相对 A0 下降 ≤ `<Y pp>`
- 无 NaN / 无 OOM / 无静默跳过样本
- 完整跑完预算内步数，训练曲线无异常震荡
- 结论可由记录的 commit + 配置复现
- **峰值显存 < 22GB/卡**（冒烟阶段实测）
- 提交内容全部通过 `scripts/guard_commit.py`（无 >10MB 文件）

**一票否决（FAIL）：**

- 触碰 `sealed_test` 或训练/评测数据泄露
- 冒烟测试未通过就开全量
- 指标提升来自数据泄漏、评测口径变化或 cherry-pick 种子
- 权重/数据集/日志被提交进仓库
- `lab-3090` 指定卡已用 > 2GB 仍强行启动
- 在 `lab-3090` 上执行关机/重启

### 5.3 失败即止条件（Stop Rule）

出现以下任一情况立即中止并写 RECEIPT：

- 连续 `<N>` 次 OOM 且降 batch 仍失败
- 验证指标连续 `<K>` 个 epoch 恶化或无变化
- 出现不可解释的指标跳变（> `<Z pp` 且无代码改动解释）
- 超出计算成本上限

---

## 6. 交付物清单

- [ ] `experiments/exp_XXX_name/SPEC.md`（本文件）
- [ ] `experiments/exp_XXX_name/config.yaml` 与实验脚本
- [ ] 冒烟测试日志摘要
- [ ] 全量训练日志摘要 + 趋势图 `figures/exp_XXX_name_curve.png`
- [ ] `experiments/exp_XXX_name/RECEIPT.md`
- [ ] 分支已推送：`git push -u origin exp/XXX-name`
