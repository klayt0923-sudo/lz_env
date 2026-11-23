# AGENT_RULES.md —— 智能体实验工作铁律

> 本仓库采用 **“Git 驱动的多智能体科研实验工作流”**。
> 任何智能体（人或 AI）接到实验任务后，都必须按照本文件的规则执行，违反其中任意一条即视为实验无效，需要回滚重来。
>
> 适用对象：本仓库所有 `experiments/<编号>/` 下的实验。
> 配套模板：[`experiments/TEMPLATE_SPEC.md`](experiments/TEMPLATE_SPEC.md) 与 [`experiments/TEMPLATE_RECEIPT.md`](experiments/TEMPLATE_RECEIPT.md)。

---

## 铁律 0 · 一实验一目录，一实验一分支

- 每个实验在 `experiments/<编号>/` 下独立成目录，目录内至少包含 `SPEC.md`、`RECEIPT.md`（结束后）以及该实验专属的配置/脚本。
- 编号规则：`E001`、`E002`…… 顺序递增，永不复用、永不改写历史编号。
- 分支规则：`exp/<编号>-<名称>`，例如 `exp/E003-lora-rank-ablation`。

---

## 铁律 1 · 先同步、再开分支，严禁在 main 上改实验代码

每次接到实验任务，**第一步永远是同步主干，第二步永远是从主干切出新分支**。

```bash
# 1) 同步主干（必须，且必须在改任何文件之前）
git checkout main
git pull origin main

# 2) 切出实验分支（编号 + 短横线 + 英文短名）
git checkout -b exp/E001-evidence-routing

# 3) 先写 SPEC，再写代码
cp experiments/TEMPLATE_SPEC.md experiments/E001/SPEC.md
```

- **严禁**直接在 `main` 上修改实验代码、配置或脚本。
- `main` 只接受通过 Pull Request / 评审合并的实验分支内容（合并内容为代码、配置、SPEC/RECEIPT，不含权重与数据集）。
- 一个实验分支只做一件事；发现需要顺手重构，另开分支。

---

## 铁律 2 · 先冒烟，后全量

写完代码后，**必须先跑 1-epoch 或极小步数的冒烟测试（Smoke Test）**，确认：

1. 无语法错误、无导入错误；
2. 张量维度/shape 对齐，无维度不匹配报错；
3. 显存不溢出（无 CUDA OOM），显存峰值记录在 RECEIPT；
4. 前向 + 反向 + 优化器 step + 验证 + 保存 checkpoint 全链路各至少执行 1 次；
5. 数据加载、评测脚本、指标计算都能跑通。

冒烟测试通过（在 `SPEC.md` 的“冒烟测试”一节留下证据、在 `RECEIPT.md` 记录结论）**才能**提交正式全量训练。

```bash
# 冒烟测试示例：只跑 1 个 epoch / 20 步
python -m train --config experiments/E001/config.yaml \
  --max-steps 20 --limit-train 64 --limit-dev 32 \
  2>&1 | tee experiments/E001/logs/smoke_$(date +%Y%m%d_%H%M%S).log
```

---

## 铁律 3 · 长耗时训练必须后台运行并重定向日志

正式全量训练**必须**放在 `tmux`（首选）或 `nohup`/`setsid` 后台运行，并重定向 stdout/stderr 到 `experiments/<编号>/logs/` 下的日志文件，避免 SSH 断连导致训练中断。

```bash
# 方式 A：tmux（首选，可随时 attach 查看）
tmux new -s E001
python -m train --config experiments/E001/config.yaml \
  2>&1 | tee experiments/E001/logs/train_$(date +%Y%m%d_%H%M%S).log
# 分离：Ctrl-b 然后 d    重新接入：tmux attach -t E001

# 方式 B：nohup
nohup python -m train --config experiments/E001/config.yaml \
  > experiments/E001/logs/train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo $! > experiments/E001/logs/train.pid
```

日志要求：

- 文件名带时间戳，禁止覆盖旧日志；
- 日志**不提交**仓库（已被 `.gitignore` 的 `logs/`、`*.log` 覆盖）；
- 训练结束后从日志提取关键曲线与异常摘要，写入 `RECEIPT.md`。

---

## 铁律 4 · 实验结束必须填写 RECEIPT 并推送分支

实验（含失败实验）结束后，**必须**按 [`experiments/TEMPLATE_RECEIPT.md`](experiments/TEMPLATE_RECEIPT.md) 模板自动填好 `experiments/<编号>/RECEIPT.md`，然后提交并推送该实验分支。

```bash
# 1) 生成 RECEIPT（可手工填写，但字段必须齐全）
cp experiments/TEMPLATE_RECEIPT.md experiments/E001/RECEIPT.md
# ... 按模板填写状态、commit、diff stat、指标对比、日志摘要、bad case、下一步 ...

# 2) 提交前自检：确认没有权重/数据集/日志被暂存
git status --short
git diff --cached --stat        # 严禁出现 *.pt *.pth *.ckpt *.bin *.safetensors data/ datasets/ 数据集/ logs/ *.log

# 3) 暂存与提交
git add experiments/E001 experiments/TEMPLATE_SPEC.md experiments/TEMPLATE_RECEIPT.md AGENT_RULES.md .gitignore
git commit -m "exp(E001): <一句话结论>"

# 4) 推送到远程实验分支
git push -u origin exp/E001-evidence-routing
```

- **严禁提交**模型权重、数据集、checkpoint、训练日志、wandb/runs 目录、`.env` 等隐私文件。
- 加 `-A` / `git add .` 前必须先 `git status` 人工确认。
- 失败实验同样要提交 RECEIPT（状态写 `FAILED` 或 `ABORTED`），负结果也是科研资产。

---

## 铁律 5 · 可复现性硬约束

- `SPEC.md` 必须写清运行环境（Python / CUDA / 关键包版本）、随机种子、**指定 GPU**（如 `CUDA_VISIBLE_DEVICES=0`）。
- `RECEIPT.md` 必须写清对应的 **Git Commit SHA** 与 `git diff --stat`，保证“结论 ↔ 代码版本”可追溯。
- 任何指标数字都必须能由仓库内代码 + 记录的配置复现；不可复现的数字标注 `不可复现`。

---

## 铁律 6 · 双机派活：先冒烟，后占卡；一行派活单说清三件事

同一份代码要在两种算力上跑，**操作必须完全同构**：

| 机器 | SSH 别名 | 计费模式 | 跑完动作 |
|---|---|---|---|
| 实验室 3090 | `lab-3090` | 分时段预约（免费） | 回执 + 推送，**不关机**（留着接力） |
| AutoDL | `autodl-gpu` | 按小时计费 | 回执 + 推送 + **强制关机** |

### 6.1 禁止在预约时段内 Debug

- 改完代码先在**非占用卡时段 / 轻量卡 / 无卡模式**做语法与 2-step 冒烟：`bash scripts/smoke_test.sh --exp <E###> ...`
- 冒烟输出 `SMOKE: PASS` 之前，**不许**预约有卡时段，也不许切到有卡模式。
- 预约时段一到，丢进去的必须是 100% 验证过的启动脚本：`bash scripts/run_and_shutdown.sh ...`。
- AutoDL 上「改代码、拉数据、看日志」用**无卡模式**（约 0.1 元/小时），只有正式训练才切有卡模式。

### 6.2 强制断点续训（预约制最怕「卡到点了才训到 70%」）

- 训练脚本必须支持 `--resume auto`：每轮覆盖保存 `last.ckpt`，启动时自动捞最新存档接力。
- 解析一律走 `scripts/ensure_resume.py`，不要手写 glob：

```python
from scripts.ensure_resume import resolve_resume
ckpt, step = resolve_resume("checkpoints/E001", args.resume)   # "auto" / "off" / 路径
```

- 一次长实验允许拆成 2~3 段接力跑完；每段的起止都记录在 `RECEIPT.md` 的「断点续训接力记录」表里。
- `run_and_shutdown.sh` 默认就是 `--resume auto`，只有显式 `--no-resume` 才从头训练。

### 6.3 派活单三要素（写死在 SPEC.md 顶部一行）

```text
执行目标：ssh lab-3090 | 指定显卡：CUDA_VISIBLE_DEVICES=2 | 断点续训：开启 | 自动关机：关闭
执行目标：ssh autodl-gpu | 指定显卡：全部 | 断点续训：开启 | 自动关机：开启
```

本地 DSH 拿到派活单后的固定动作：

```bash
# 1) 本地改代码 → 冒烟 → 提交 → 推送
bash scripts/smoke_test.sh --exp E001 --config configs/exp_001.yaml
git add -A && git commit -m "exp(E001): <改动>" && git push

# 2) 一行派活（push → ssh → pull → tmux）
bash scripts/launch_remote.sh --target autodl-gpu --exp E001 --config configs/exp_001.yaml
bash scripts/launch_remote.sh --target lab-3090   --exp E001 --config configs/exp_001.yaml --gpu 2 --no-shutdown
```

---

## 铁律 7 · AutoDL 跑完必须自动收尾 + 关机（绝不空烧一分钱）

因为 DSH 在本地电脑，**合盖睡觉 SSH 必断**，所以收尾动作必须留在远端 tmux 里自己完成：

```bash
# 远端 tmux 内执行；训练成功、报错、被 kill 都会走 finish()
bash scripts/run_and_shutdown.sh --exp E001 --config configs/exp_001.yaml --gpu 0
```

收尾顺序（脚本内置，不许省步骤）：

1. `make_receipt.py` 生成 `experiments/<E###>/RECEIPT.md`（含 exit code、日志趋势、异常摘要）；
2. `git add RECEIPT.md` → `git commit` → `git push`（失败重试 3 次，仍失败也不阻塞关机）；
3. `sync` → 15 秒缓冲 → `shutdown -h now`。

安全阀：

- 实验室 3090 用 `--no-shutdown`（免费卡时，关机反而打断接力）；
- 演练用 `--dry-run`，只打印命令不训练不推送不关机；
- 审计文件 `experiments/<E###>/logs/run_meta_<ts>.json` 记录退出码、信号、推送与关机结果，事后可查“到底关没关”。

---

## 附：智能体单次实验的标准动作清单


| # | 动作 | 命令 / 产物 | 完成标志 |
|---|---|---|---|
| 1 | 同步主干、开分支 | `git checkout main && git pull origin main && git checkout -b exp/E###-name` | 分支已创建 |
| 2 | 写 SPEC（含派活单三要素） | `experiments/E###/SPEC.md` | 模板字段全部填写 |
| 3 | 写代码/配置 | `experiments/E###/` + `configs/exp_###.yaml` | 可运行 |
| 4 | 冒烟测试（非占用卡时段） | `bash scripts/smoke_test.sh --exp E### ...` | `SMOKE: PASS` |
| 5 | 本地提交并推送 | `git add`（不含权重/数据） → `commit` → `push` | 远程分支可见 |
| 6 | 派活到远程 | `bash scripts/launch_remote.sh --target <别名> --exp E### ...` | 远端 tmux 已拉起 |
| 7 | 全量训练（后台 + 日志） | `run_and_shutdown.sh` / `tmux` / `nohup` + `tee` | 训练完成、日志落盘 |
| 8 | 断点续训接力（若分段） | `--resume auto` + `last.ckpt` | 接力 step 连续、无重复计费 |
| 9 | 评测与指标对比 | 指标表（`--metrics` / `--baseline`） | 指标写入 RECEIPT |
| 10 | 生成 RECEIPT | `python scripts/make_receipt.py --exp E###` + 人工补 TBD | 模板字段全部填写 |
| 11 | 提交并推送回执 | `git add experiments/E###` → `commit` → `push` | 远程分支可见 |
| 12 | AutoDL 收尾关机 | `run_and_shutdown.sh` 自动执行 | `run_meta_*.json` 记录 shutdown 状态 |

> 违反任意铁律 → 实验不计入结论，必须回滚分支并重做。
