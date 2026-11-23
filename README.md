# 第三篇论文 · Git 驱动的多智能体科研实验工作流

本仓库承载「面向稀有古文字识别与跨时代泛化的证据驱动多模态模型研究」的实验工程与协作规范。
运行模式固定为 **本地改代码 + Git 同步 + SSH 远程执行（方式 A）**，算力有两种：

| 机器 | SSH 别名 | 角色 | 计费 | 跑完 |
|---|---|---|---|---|
| 实验室 3090 | `lab-3090` | `lab` | 分时段预约（免费） | 回执 + 推送，**永不关机** |
| AutoDL | `autodl-gpu` | `autodl` | 按小时 | 回执 + 推送 + **shutdown -h now** |

> **流程唯一权威是 [`AGENT_RULES.md`](AGENT_RULES.md)**，本 README 只是导览；两者冲突时以 AGENT_RULES 为准。

## 1. 目录结构

```text
.
├── AGENT_RULES.md              # 工程铁律（双机锚点/红线/Git 规范/6 步流水线）
├── METHOD_DESIGN.md            # 方法设计与源码核验笔记
├── experiments/                # 一实验一目录：exp_<编号>_<短名>
│   ├── TEMPLATE_SPEC.md        # 设计书模板（派活单/消融/冒烟红线）
│   ├── TEMPLATE_RECEIPT.md     # 回执模板（指标/日志/接力/关机审计）
│   └── exp_001_baseline/       # SPEC.md / RECEIPT.md / smoke_result.json / logs(不入库)
├── configs/                    # exp_001.yaml + 模板；数据路径用 ${DATA_ROOT}
├── scripts/                    # 双机工具链（详见 scripts/README.md）
│   ├── guard_commit.py         #   提交门禁：>10MB / 重资产 / 隐私文件拦截
│   ├── install_hooks.sh        #   装成 git pre-commit hook
│   ├── ensure_resume.py        #   --resume auto 解析最新 checkpoint
│   ├── smoke_test.sh           #   2-step 冒烟（卡被占用拒绝跑）
│   ├── make_receipt.py         #   自动生成 RECEIPT.md
│   ├── run_and_shutdown.sh     #   训练→门禁→回执→推送→（仅 autodl）关机
│   └── launch_remote.sh        #   本地一行派活（push→ssh→pull→抢卡闸门→tmux）
├── figures/                    # 图表（单图 ≤ 5MB 才入库）
├── paper/                      # 论文源文件（PDF 产物不入库）
├── 数据集/                      # 原始数据（不入库）
└── .gitignore                  # 重资产与隐私文件忽略规则
```

## 2. 工作流（AGENT_RULES §3 六步）

```text
① 派活单归档 + 切分支 exp/001-baseline
② 本地写代码 + py_compile + guard_commit.py → commit → push
③ 远程 git fetch/checkout/pull + nvidia-smi（lab 指定卡 >2GB 立即中止）
④ 冒烟：smoke_test.sh → SMOKE: PASS（失败最多修 3 轮）
⑤ tmux 后台 run_and_shutdown.sh（--resume auto；autodl 跑完关机）
⑥ 补全 RECEIPT.md 的 TBD → commit → push → 向用户汇报
```

## 3. 快速开始

```bash
# 0) 首次 clone 后：装提交门禁 + 确认别名
bash scripts/install_hooks.sh
ssh lab-3090 'hostname; echo $DATA_ROOT; nvidia-smi -L'
ssh autodl-gpu 'hostname; echo $DATA_ROOT; nvidia-smi -L'

# 1) 切分支
git checkout main && git pull origin main
git checkout -b exp/001-baseline

# 2) 归档任务书 + 配置
mkdir -p experiments/exp_001_baseline/logs
cp experiments/TEMPLATE_SPEC.md experiments/exp_001_baseline/SPEC.md
cp configs/exp_000.template.yaml configs/exp_001.yaml

# 3) 写代码 → 静态检查 → 提交
python -m py_compile $(git ls-files '*.py')
python scripts/guard_commit.py
git add <具体文件> && git commit -m "exp(001): <改动>" && git push -u origin exp/001-baseline

# 4) 冒烟（必须在非占用卡时段/无卡模式）
bash scripts/smoke_test.sh --exp exp_001_baseline --config configs/exp_001.yaml --gpu 2

# 5) 派活
bash scripts/launch_remote.sh --target autodl-gpu --role autodl \
  --exp exp_001_baseline --config configs/exp_001.yaml --conda-env <环境名>
bash scripts/launch_remote.sh --target lab-3090 --role lab \
  --exp exp_001_baseline --config configs/exp_001.yaml --conda-env <环境名> --gpu 2
```

## 4. 双机别名与派活单

### 4.1 本地 `~/.ssh/config`

```sshconfig
Host lab-3090
    HostName <实验室服务器 IP>
    User <你的用户名>
    Port 22
    ServerAliveInterval 30
    ServerAliveCountMax 6

Host autodl-gpu
    HostName <AutoDL 地址>
    User root
    Port <AutoDL 端口>
    ServerAliveInterval 30
    ServerAliveCountMax 6
```

> 当前本机已写入占位值（`lab-3090` → `192.168.0.10`、`autodl-gpu` → `region-1.autodl.com:12345`），
> 使用前必须替换成真实 IP/端口。

### 4.2 派活单（写死在 SPEC.md 顶部一行）

```text
执行目标：ssh lab-3090   | 指定显卡：CUDA_VISIBLE_DEVICES=2 | 断点续训：开启 | 自动关机：关闭
执行目标：ssh autodl-gpu | 指定显卡：全部                  | 断点续训：开启 | 自动关机：开启
```

DSH 拿到派活单后只做三件事：**本地改代码（含冒烟）→ `git push` → `launch_remote.sh`**；
远程的 pull、tmux、回执、推送、关机全部由 `run_and_shutdown.sh` 自己完成。

## 5. 红线速查

| 红线 | 强制手段（不靠记性） |
|---|---|
| lab 严禁关机/重启 | `--role lab` 时脚本强制忽略 `--shutdown` |
| lab 严禁抢卡 | 派活前查远程显存，指定卡 > 2048 MiB 直接中止 |
| 单文件 > 10MB 禁止入库 | `guard_commit.py` + pre-commit hook |
| 严禁写死数据路径 | `configs/*.yaml` 用 `${DATA_ROOT}` |
| autodl 必须关机 | `--role autodl` 默认关机（15s 缓冲） |
| 分时段无损接力 | 每轮覆写 `last.ckpt` + `--resume auto` |
| 严禁 main 上改实验代码 | 分支 `exp/<编号>-<短名>`，合并需用户明确指令 |

## 6. 远程仓库

- origin：`git@gitee.com:hsndhaxkdbh/lz_env.git`
- 主干：`main`
- 实验分支：`exp/<编号>-<短名>`（评审通过、用户明确指令后才合并回 `main` 并打 Tag）
