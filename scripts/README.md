# scripts/ —— 双机实验执行工具链

八个脚本覆盖「预约制 3090 + 按小时计费 AutoDL」的全部机械动作，
并且把 `AGENT_RULES.md` 里的红线做成**脚本内的物理拦截**，而不是靠人记。

| 脚本 | 跑在哪 | 一句话职责 |
|---|---|---|
| [`guard_commit.py`](guard_commit.py) | 任意 | 提交前门禁：>10MB / 重资产 / 隐私文件一律拦截 |
| [`install_hooks.sh`](install_hooks.sh) | 任意 | 把门禁装成 git `pre-commit` hook |
| [`ensure_resume.py`](ensure_resume.py) | 任意 | 解析 `--resume auto`，挑出最新 checkpoint |
| [`smoke_test.sh`](smoke_test.sh) | 训练机/本地 | 2-step 冒烟，卡被占用会拒绝跑，产出结构化判定 |
| [`make_receipt.py`](make_receipt.py) | 训练机 | 自动生成 `RECEIPT.md`（commit/diff/日志/指标 Δ） |
| [`make_envelope.py`](make_envelope.py) | 任意 | 生成 `DSH → Gemini` 信封块（AGENT_RULES §6） |
| [`run_and_shutdown.sh`](run_and_shutdown.sh) | 训练机（tmux） | 训练 → 回执 → 推送 → **仅 AutoDL 关机** |
| [`launch_remote.sh`](launch_remote.sh) | 本地 | 一行派活：push → ssh → pull → 抢卡闸门 → tmux |

---

## 数据流（AGENT_RULES §3 方式 A）

```text
本地 DSH
  │  ① spec 归档 → 切分支 exp/001-baseline
  │  ② 写代码 → py_compile → guard_commit.py → git push
  ▼
launch_remote.sh --target autodl-gpu --role autodl --exp exp_001_baseline \
                 --config configs/exp_001.yaml --conda-env lz
  │  ③ ssh 连通性 + 远程 git pull + GPU 占用闸门（>2GB 中止）
  ▼
远程 tmux: run_and_shutdown.sh
  │  ④ ensure_resume.py --resume auto（分次接力）
  │  ⑤ 训练 + tee 日志
  │  ⑥ guard_commit → make_receipt → commit → push（重试 3 次）
  │  ⑦ role=autodl → shutdown -h now；role=lab → 强制不关机
  ▼
本地 git pull → 看 RECEIPT.md → 决定下一步
```

---

## 1. guard_commit.py + install_hooks.sh —— 提交门禁

```bash
bash scripts/install_hooks.sh          # 一次性安装 pre-commit hook
python scripts/guard_commit.py         # 手动自检（提交前必跑）
python scripts/guard_commit.py --all-tracked   # 历史体检
```

拦截规则：

| 情况 | 结果 |
|---|---|
| `数据集/ data/ datasets/ checkpoints/ wandb/ runs/ logs/ .env*` | 拒绝 |
| 权重/音视频/归档扩展名（`*.pt *.ckpt *.bin *.safetensors *.zip *.pdf *.pptx` …） | 拒绝 |
| 任意单文件 > **10MB** | 拒绝 |
| `figures/`、`paper/figures/` 下的图 | 允许，但单图 ≤ **5MB** |

体积按 **index blob** 计算，不受工作区改动影响；违规时输出可执行的修复提示。

## 2. ensure_resume.py —— 断点续训

```bash
python scripts/ensure_resume.py --ckpt-dir checkpoints/exp_001_baseline --mode auto
# -> checkpoints/exp_001_baseline/last.ckpt

python scripts/ensure_resume.py --ckpt-dir checkpoints/exp_001_baseline --format json
```

```python
# 训练脚本里（必须支持 --resume auto）
from scripts.ensure_resume import resolve_resume
ckpt, step = resolve_resume("checkpoints/exp_001_baseline", args.resume)
```

排序：**`last.ckpt`/`latest` 优先名 > 文件名步数 > mtime > 文件名**（确定性、可复现）。
`best.ckpt` **不参与续训**，只用于评测。
退出码：`0` 找到 / `2` 没有（正常从头）/ `3` 显式路径不存在。

## 3. smoke_test.sh —— 预约前必跑

```bash
bash scripts/smoke_test.sh --exp exp_001_baseline --config configs/exp_001.yaml --gpu 2
```

- 默认 `--max-steps 2 --limit-train 8 --limit-dev 8`，几秒钟出结果；
- 指定卡已用 > **2048 MiB** 直接拒绝（`--max-used-mb` 可调，`--allow-busy` 显式放行）；
- 检查 S1 语法/导入、S2 数据加载、S3 维度、S4 OOM、S5 checkpoint、S6 评测链路；
- 输出 `SMOKE: PASS/FAIL`，退出码 0/1；固定 `--resume off`，不污染真实 checkpoint；
- 对应 AGENT_RULES §3.4「最多修 3 轮」：每轮都是 本地修 → push → 远程 pull → 重跑本脚本。

## 4. make_receipt.py —— 自动回执

```bash
python scripts/make_receipt.py --exp exp_001_baseline \
  --host-label "lab-3090 | CUDA_VISIBLE_DEVICES=2" \
  --metrics runs/exp_001/metrics.json --baseline runs/exp_000/metrics.json

# 写完自检 → commit → push（内部先跑 guard_commit）
python scripts/make_receipt.py --exp exp_001_baseline --exit-code $? --commit-and-push
```

自动填：编号 / 状态（由 exit code + 日志关键字判定）/ 分支 / Commit SHA / 远程分支 /
起止时间 / 主机与 GPU / `git diff --stat` / 指标 Δ / 日志趋势与异常 / 续训记录 / 冒烟结论 / 环境。
保留 `TBD`：结论、关键 diff 说明、Bad Case、下一步 —— 这些必须人或智能体判断。

## 5. run_and_shutdown.sh —— 远程自包含收尾

```bash
# AutoDL：跑完自动回执 + 推送 + 关机
bash scripts/run_and_shutdown.sh --exp exp_001_baseline --config configs/exp_001.yaml \
  --role autodl --conda-env lz --gpu 0

# 实验室 3090：role=lab 会强制忽略 --shutdown（红线）
bash scripts/run_and_shutdown.sh --exp exp_001_baseline --config configs/exp_001.yaml \
  --role lab --conda-env lz --gpu 2

# 演练
bash scripts/run_and_shutdown.sh --exp exp_001_baseline --config configs/exp_001.yaml --dry-run
```

| 参数 | 作用 |
|---|---|
| `--role lab\|autodl\|auto` | 机器角色；`lab` 永不关机，`autodl` 默认关机，`auto` 按主机名猜（猜不到默认不关机） |
| `--conda-env NAME` | 远程显式 `conda activate` |
| `--resume auto`（默认） / `--no-resume` | 断点续训开关 |
| `--no-push` / `--no-shutdown` / `--dry-run` | 安全阀 |

收尾顺序固定：`guard → 回执落盘 → commit → push（重试 3 次）→ 15s 缓冲 → shutdown`。
审计文件：`experiments/<E>/logs/run_meta_<ts>.json`（exit_code / role / guard / push / shutdown）。

## 6. launch_remote.sh —— 本地派活

```bash
bash scripts/launch_remote.sh --target lab-3090 --role lab --exp exp_001_baseline \
  --config configs/exp_001.yaml --conda-env lz --gpu 2 --dry-run
```

做五件事：SSH 连通性 → 远程 GPU 占用闸门（lab 上 >2GB 直接中止）→ `git push` → 远程 `git pull` → `tmux new-session -d`。
工作区不干净直接拒绝派活，不会让你以为派活了其实没派。

## 机器别名与目录约定

| 别名 | 角色 | 远程目录默认值 | 关机 |
|---|---|---|---|
| `lab-3090` | `lab` | `~/projects/lz_env` | **永不**（红线） |
| `autodl-gpu` | `autodl` | `/root/autodl-tmp/lz_env` | 跑完立即 |

可用 `--remote-dir` 覆盖。数据集根目录统一走远程环境变量 `$DATA_ROOT`。

## 7. make_envelope.py —— 跨智能体信封（AGENT_RULES §6）

`ash
python scripts/make_envelope.py --exp exp_001_baseline --stage smoke     # 冒烟汇报
python scripts/make_envelope.py --exp exp_001_baseline --stage receipt   # 整份 RECEIPT.md
python scripts/make_envelope.py --exp exp_001_baseline --stage help      # traceback + 改动 + 已试修复
python scripts/make_envelope.py --exp exp_001_baseline                   # 自动判定阶段
`

输出即一段可直接复制给 Gemini 的  `markdown  块：

`	ext
[FROM: DSH -> TO: Gemini | 阶段: 实验回执 | 实验: exp_001_baseline]
...
下一步请 Gemini：分析上述结果，决定进入下一轮 SPEC 迭代或合并成文。
`

阶段判定顺序：日志含 Traceback → help；存在 RECEIPT.md → eceipt；否则 smoke。
help 里的「已尝试的修复」段落是空模板，必须手写 —— 那是 Gemini 最需要的决策信息。