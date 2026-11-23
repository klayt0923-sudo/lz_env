# scripts/ —— 双机实验执行工具链

四个脚本覆盖「预约制 3090 + 按小时计费 AutoDL」的全部机械动作。
**它们只负责流程，不假设你的训练框架长什么样**：训练入口用 `--train-cmd` 指定，默认 `python src/train.py`。

| 脚本 | 跑在哪 | 一句话职责 |
|---|---|---|
| [`ensure_resume.py`](ensure_resume.py) | 任意 | 解析 `--resume auto`，挑出最新 checkpoint（零依赖，可 import 可 CLI） |
| [`smoke_test.sh`](smoke_test.sh) | 训练机/本地 | 2-step 冒烟测试，卡被占用会拒绝跑，产出结构化判定 |
| [`make_receipt.py`](make_receipt.py) | 训练机 | 自动生成 `RECEIPT.md`：commit、diff --stat、日志趋势、异常、冒烟结论 |
| [`run_and_shutdown.sh`](run_and_shutdown.sh) | 训练机（tmux 内） | 训练 → 回执 → 提交推送 → **强制关机**，成功失败都执行 |
| [`launch_remote.sh`](launch_remote.sh) | 本地 | 一行命令派活：push → ssh → pull → tmux 拉起上一条 |

---

## 数据流

```text
本地 DSH
  │  ① 改代码、跑 smoke_test.sh（本地/轻量卡/无卡模式）
  │  ② git push
  ▼
launch_remote.sh --target autodl-gpu --exp E001 --config configs/exp_001.yaml
  │  ③ ssh → git pull → tmux 后台
  ▼
远程 run_and_shutdown.sh
  │  ④ ensure_resume.py 解析 --resume auto（分次接力）
  │  ⑤ 训练 + tee 日志
  │  ⑥ make_receipt.py 生成回执 → git commit → git push（重试 3 次）
  │  ⑦ shutdown -h now（默认开启，--no-shutdown 关闭）
  ▼
本地 git pull → 看 RECEIPT.md → 决定下一步
```

---

## 1. ensure_resume.py —— 断点续训

```bash
# 训练脚本里：把 args.resume 直接交给它
python scripts/ensure_resume.py --ckpt-dir checkpoints/E001 --mode auto
# -> checkpoints/E001/last.ckpt

# bash 里拼参数
CKPT=$(python scripts/ensure_resume.py --ckpt-dir checkpoints/E001 --mode auto) || CKPT=""
python src/train.py --config configs/exp_001.yaml ${CKPT:+--resume "$CKPT"}

# 机器可读
python scripts/ensure_resume.py --ckpt-dir checkpoints/E001 --format json
```

Python 侧接入（推荐写进 `src/train.py`）：

```python
from scripts.ensure_resume import resolve_resume

ckpt, step = resolve_resume("checkpoints/E001", args.resume)  # "auto" / "off" / 路径
if ckpt:
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start_step = state.get("global_step", step)
```

排序规则：**优先名命中（`last.ckpt` / `latest`）> 文件名里的步数 > mtime > 文件名**，保证结果确定、可复现。
退出码：`0` 找到 / `2` 没有（正常从头）/ `3` 显式路径不存在。

---

## 2. smoke_test.sh —— 预约前必跑

```bash
bash scripts/smoke_test.sh --exp E001 --config configs/exp_001.yaml --gpu 2
```

- 默认 `--max-steps 2 --limit-train 8 --limit-dev 8`，几秒钟出结果；
- GPU 已用显存 > 2000 MiB 时**直接拒绝**（防止在别人占用的卡上抢资源），确认是自己进程可加 `--allow-busy`；
- 检查 S1 语法/导入、S2 数据加载、S3 维度、S4 OOM、S5 checkpoint 写出、S6 评测链路；
- 输出 `SMOKE: PASS` / `SMOKE: FAIL`，退出码 0/1；
- 产物：`experiments/<E>/logs/smoke_<ts>.log` + `experiments/<E>/smoke_result.json`（后者入库，供回执引用）。

> 冒烟测试固定 `--resume off`，绝不污染真实 checkpoint。

---

## 3. make_receipt.py —— 自动回执

```bash
# 全自动：自动找最新日志 / 冒烟结果，自动判定 SUCCESS / FAILED
python scripts/make_receipt.py --exp E001 --host-label "lab-3090 | CUDA_VISIBLE_DEVICES=2"

# 带指标对比，Δ 由脚本算
python scripts/make_receipt.py --exp E001 \
  --metrics runs/E001/metrics.json --baseline runs/E000/metrics.json

# 写完直接提交并推送
python scripts/make_receipt.py --exp E001 --exit-code $? --commit-and-push
```

自动填：编号 / 状态 / 分支 / Commit SHA / 远程分支 / 起止时间 / 主机与 GPU / `git diff --stat` /
指标 Δ 表 / 日志趋势与异常摘要 / 断点续训记录 / 冒烟结论 / 环境版本 / 提交自查。
保留 `TBD`：结论速览、关键 diff 说明、Bad Case、下一步建议 —— **这些必须是人和智能体的判断，不许机器瞎编**。

---

## 4. run_and_shutdown.sh —— 远程自包含收尾

```bash
# AutoDL：跑完自动回执 + 推送 + 关机
bash scripts/run_and_shutdown.sh --exp E001 --config configs/exp_001.yaml

# 实验室 3090：免费卡时，跑完只回执不关机，等下一段接力
bash scripts/run_and_shutdown.sh --exp E001 --config configs/exp_001.yaml --gpu 2 --no-shutdown

# 演练：只打印将执行的命令，不训练不推送不关机
bash scripts/run_and_shutdown.sh --exp E001 --config configs/exp_001.yaml --dry-run
```

- `trap EXIT/INT/TERM/HUP` → 训练报错、被 kill、断 SSH 都会进 `finish()`；
- 收尾顺序：**回执落盘 → commit → push（重试 3 次）→ 15s 缓冲 → `shutdown -h now`**；
- push 失败也不会阻塞关机（回执已在本地仓库，下次联网补推）；
- 审计：`experiments/<E>/logs/run_meta_<ts>.json` 记录退出码、信号、推送与关机状态。

---

## 5. launch_remote.sh —— 本地派活

```bash
# 派活前先自检
bash scripts/launch_remote.sh --target lab-3090 --exp E001 --config configs/exp_001.yaml --gpu 2 --dry-run

# 正式派活
bash scripts/launch_remote.sh --target autodl-gpu --exp E001 --config configs/exp_001.yaml
```

做四件事：SSH 连通性预检 → `git push` 本地分支（工作区脏会直接拒绝）→ 远程 `git pull` → `tmux new-session -d` 拉起 `run_and_shutdown.sh`。
失败一次就报错，不会让你以为派活了其实没派。

---

## 机器别名约定

本地 `~/.ssh/config`（见仓库根 README）：

```sshconfig
Host lab-3090          # 实验室 3090（免费卡时，分时段预约）
Host autodl-gpu        # AutoDL（按小时计费，跑完必须关机）
```

SPEC 顶部用一行写死执行目标，两条命令完全同构：

```text
执行目标：ssh lab-3090 | 指定显卡：CUDA_VISIBLE_DEVICES=2 | 断点续训：开启 | 自动关机：关闭
执行目标：ssh autodl-gpu | 指定显卡：全部 | 断点续训：开启 | 自动关机：开启
```
