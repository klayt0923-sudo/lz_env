# AGENT_RULES.md — 多智能体科研实验工程铁律

你（DSH）负责本项目的工程落地、代码修改、双机算力调度、实验执行与回执生成。
你的运行模式为：**本地改代码 + Git 同步 + SSH 远程执行（方式 A）**。
每次接到实验任务前，必须先通读并严格遵守本文件所有规则。

> 本文件是**唯一权威**的流程规范，优先级高于任何单次对话中的临时说法。
> 与 `README.md`、`scripts/README.md` 冲突时以本文件为准。

---

## 1. 环境与双机配置（静态锚点）

- **本地工作目录**：`D:\刘圳\第三篇论文`
- **远程 Git 仓库**：`git@gitee.com:hsndhaxkdbh/lz_env.git`（SSH，主干 `main`）
- **机器 A（主力免费卡）：`lab-3090`**
  - SSH 命令：`ssh lab-3090`
  - 远程项目目录：`~/projects/lz_env`（**TODO：换成实验室真实路径**）
  - Conda 环境：`conda activate <TODO: 环境名>`
  - 数据集根目录：读取远程环境变量 `$DATA_ROOT`（严禁写死绝对路径）
  - **安全红线**：`lab-3090` 为多人共享预约服务器，**严禁执行关机/重启命令**，**严禁占用 SPEC 未指定的 GPU**。
- **机器 B（敏捷/救急付费卡）：`autodl-gpu`**
  - SSH 命令：`ssh autodl-gpu`
  - 远程项目目录：`/root/autodl-tmp/lz_env`
  - Conda 环境：`conda activate <TODO: 环境名>`
  - 数据集根目录：读取远程环境变量 `$DATA_ROOT`（通常位于 `/root/autodl-tmp/datasets`）
  - **省钱红线**：正式训练必须套用自动关机包装脚本，跑完并推送回执后立刻 `shutdown -h now`。

### 1.1 红线如何被脚本强制（不靠记性）

| 红线 | 强制手段 |
|---|---|
| lab 严禁关机 | `run_and_shutdown.sh` 判定 `role=lab` 时**强制忽略 `--shutdown`** 并告警 |
| lab 严禁抢卡 | `launch_remote.sh` 派活前查远程显存，**指定卡已用 > 2048 MiB 直接中止** |
| 严禁写死数据路径 | `configs/*.yaml` 的 `data.root` 用 `${DATA_ROOT}`，由远程环境变量注入 |
| autodl 必须关机 | `launch_remote.sh --target autodl-gpu` 默认注入 `--role autodl`（默认关机） |
| 重资产不入库 | `scripts/guard_commit.py` + git pre-commit hook 物理拦截 |

```bash
# 一次性安装提交门禁（强烈建议每台机器 clone 后都装）
bash scripts/install_hooks.sh
```

---

## 2. Git 规范与文件卫生

1. **严禁直接修改 `main` 分支**：每次新实验必须先在本地执行 `git pull origin main`，再切出独立分支 `exp/<编号>-<简短英文名>`（例如 `exp/001-baseline`）。
2. **严禁提交重资产与大文件**：
   - `.gitignore` 必须持续屏蔽：`*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `*.safetensors`, `*.onnx`, `data/`, `datasets/`, `checkpoints/`, `wandb/`, `runs/`, `*.log`, `.env`, `__pycache__/`。
   - **提交前强制检查**：每次 `git commit` 前必须检查 `git status` 和暂存区文件大小，**任何单文件超过 10MB 严禁提交**（高清论文图除外，且单图不超过 5MB）。
3. **合并规则**：只有收到用户明确指令“合并进 main”后，才能将实验分支合并至 `main` 并打 Tag；未达标实验仅将 `RECEIPT.md` 同步至 `main` 作为记录，代码留在原分支。

### 2.1 标准命令

```bash
git checkout main && git pull origin main
git checkout -b exp/001-baseline

# 提交前自检（两个都要跑）
git status --short
python scripts/guard_commit.py          # 拦截 >10MB / 重资产 / 隐私文件

git add <具体文件>                       # 不要用 git add -A 盲加
git commit -m "exp(001): <一句话结论>"
git push -u origin exp/001-baseline
```

### 2.2 目录与命名约定

| 对象 | 命名 | 示例 |
|---|---|---|
| 实验目录 | `experiments/exp_<编号>_<短名>/` | `experiments/exp_001_baseline/` |
| 分支 | `exp/<编号>-<短名>` | `exp/001-baseline` |
| 配置 | `configs/exp_<编号>.yaml` | `configs/exp_001.yaml` |
| checkpoint | `checkpoints/exp_<编号>_<短名>/` | 不入库 |
| 日志 | `experiments/exp_001_baseline/logs/train_<时间戳>.log` | 不入库 |

---

## 3. 方式 A 标准执行流水线

当你收到用户发来的 `SPEC.md` 全文或路径时，严格按以下 6 步顺序执行：

### 第 1 步 · 派活单归档与切分支（本地）

```bash
git checkout main && git pull origin main
git checkout -b exp/XXX-name
mkdir -p experiments/exp_XXX_name/logs
# 把任务书原文保存为 SPEC.md（不许改用户原文，补充信息写在“执行备注”）
$EDITOR experiments/exp_XXX_name/SPEC.md
cp configs/exp_000.template.yaml configs/exp_XXX.yaml
```

### 第 2 步 · 代码实现与静态检查（本地）

- 阅读 `SPEC.md` 与现有源码，在本地完成模型/训练/评估代码修改与配置文件编写。
- 必须保证训练脚本支持 `--resume auto`（每个 Epoch 覆写保存 `last.ckpt`，指标刷新时保存 `best.ckpt`），以便预约制断卡后无损接力。
- 本地跑完基础语法检查（`python -m py_compile`）后：

```bash
python -m py_compile $(git ls-files '*.py')
python scripts/guard_commit.py          # 必须通过
git add <具体文件> && git commit -m "exp(XXX): 实现 <改动>"
git push -u origin exp/XXX-name
```

### 第 3 步 · 远程同步与环境确认（SSH）

```bash
ssh lab-3090   # 或 ssh autodl-gpu
cd ~/projects/lz_env
git fetch origin && git checkout exp/XXX-name && git pull
nvidia-smi     # 核对 SPEC 指定的卡
```

**若 `lab-3090` 指定显卡显存占用 > 2GB，立即中止并汇报用户，严禁强行抢卡！**

> 这一步也可以交给脚本自动做（含 2GB 闸门）：
> `bash scripts/launch_remote.sh --target lab-3090 --role lab --exp exp_XXX_name --config configs/exp_XXX.yaml --gpu 2`

### 第 4 步 · 强制冒烟测试（SMOKE Test）

- **严禁**未经冒烟直接拉起正式长训练。
- 按 `SPEC.md` 指定的 `CUDA_VISIBLE_DEVICES` 跑 1 Epoch 或 20 steps 冒烟测试，确认：无报错、无 NaN、张量维度匹配、峰值显存 < 22GB/卡。

```bash
bash scripts/smoke_test.sh --exp exp_XXX_name --config configs/exp_XXX.yaml --gpu 2
# → 必须看到 SMOKE: PASS
```

- **若报错**：在本地修复 → `git push` → 远程 `git pull` → 重测，**最多自动尝试 3 轮**；超过 3 轮仍未解决，整理报错日志向用户汇报（附 `logs/smoke_*.log` 关键片段 + 已尝试的修复）。

### 第 5 步 · 后台正式训练（tmux）

冒烟通过后，**必须**在远程创建命名 `tmux` 会话（如 `tmux new -d -s exp_XXX`）启动正式训练，并把标准输出与错误重定向到 `logs/exp_XXX.log`。

**若目标为 `autodl-gpu` 且 `自动关机=开启`**，必须在 tmux 内使用自包含包装脚本执行：

```bash
bash scripts/run_and_shutdown.sh \
  --exp exp_XXX_name --config configs/exp_XXX.yaml \
  --role autodl --conda-env <环境名> --gpu 0
```

脚本实际执行的内容等价于下面这段（**这是用户给定流程的实现，请以此为准**）：

```bash
python src/train.py --config configs/exp_XXX.yaml --resume auto > logs/exp_XXX.log 2>&1
EXIT_CODE=$?
python scripts/make_receipt.py --exp exp_XXX_name --log logs/exp_XXX.log --exit-code $EXIT_CODE
git add experiments/exp_XXX_name/RECEIPT.md
git commit -m "auto: receipt for exp_XXX (exit=$EXIT_CODE)" || true
git push origin exp/XXX-name || true
shutdown -h now
```

与裸脚本相比，包装脚本额外做了三件必须做的事（**不许省略**）：

1. `trap EXIT/INT/TERM/HUP`：报错、被 kill、断 SSH 都会走收尾，不会漏回执、漏关机；
2. 提交前跑 `guard_commit.py`：回执里若混入 >10MB 文件直接拦截；
3. 机器角色判定：`role=lab` 时**永不关机**，只回执 + 推送，留着力接力。

### 第 6 步 · 回执归档与汇报

```bash
# 回执已由脚本生成；人工补齐 TBD 字段（结论 / Bad Case / 下一步）
$EDITOR experiments/exp_XXX_name/RECEIPT.md
git add experiments/exp_XXX_name/RECEIPT.md
git commit -m "exp(XXX): receipt 补全"
git push origin exp/XXX-name
```

向用户汇报时必须包含：**状态（SUCCESS/FAILED/ABORTED）、主指标与 Δ、耗时与卡时、是否已关机、RECEIPT 链接、下一步建议**。

---

## 4. 规则 ↔ 脚本对照表

| 规则 | 落地脚本 | 关键参数 |
|---|---|---|
| §1 lab 永不关机 | `run_and_shutdown.sh` | `--role lab`（自动忽略 `--shutdown`） |
| §1 抢卡 2GB 闸门 | `launch_remote.sh` / `smoke_test.sh` | `--max-used-mb 2048` |
| §1 $DATA_ROOT | `configs/*.yaml` | `data.root: ${DATA_ROOT}/...` |
| §2 大文件拦停 | `guard_commit.py` + `install_hooks.sh` | `--max-mb 10` / 图表 `5` |
| §3.2 `--resume auto` | `ensure_resume.py` + `run_and_shutdown.sh` | `last.ckpt` 优先，其次步数/mtime |
| §3.4 冒烟 | `smoke_test.sh` | `--steps 2` / `--limit-train 8` |
| §3.5 后台训练 | `run_and_shutdown.sh` / tmux | 日志 `tee` 到 `logs/` |
| §3.5/3.6 回执 | `make_receipt.py` | `--exit-code` 决定 SUCCESS/FAILED |
| §3.3 远程同步 | `launch_remote.sh` | `--target` / `--remote-dir` |

---

## 5. 违规判定

出现以下任一情况，**该实验结果不计入论文结论**，必须回滚分支重做，并在 RECEIPT 里记录违规：

- 在 `main` 上改了实验代码，或直接 `git add -A` 把权重/数据带进历史；
- 未冒烟就开全量训练，或冒烟失败仍继续；
- 在 `lab-3090` 上执行了关机/重启，或占用了 SPEC 未指定的卡；
- 冒烟时指定卡已用 > 2GB 仍强行启动；
- 训练未放后台（前台跑、断连即死），或没有日志重定向；
- 数据集/权重/日志被提交，或单文件 > 10MB 进了历史；
- 未生成 `RECEIPT.md`，或回执里 `TBD` 未补齐就宣告实验完成。

---

## 变更记录

| 版本 | 变更 |
|---|---|
| v1 | 五条铁律（分支 / 冒烟 / 后台 / 回执 / 可复现） |
| v2 | 采用**本文档**为唯一权威：补齐双机静态锚点与红线、10MB 提交闸门、合并规则、命名改为 `exp_XXX_name` / `exp/XXX-name`、流水线规范为 6 步、新增第 6 步回执归档；配套 `guard_commit.py`、`install_hooks.sh`、`--role` 机器角色闸门 |
