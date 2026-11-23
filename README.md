# 第三篇论文 · Git 驱动的多智能体科研实验工作流

本仓库承载「面向稀有古文字识别与跨时代泛化的证据驱动多模态模型研究」的**实验管理与协作规范**。
仓库只保存**可复现实验的文本资产**（代码、配置、SPEC/RECEIPT、笔记、小体积图表）；权重、数据集、日志、隐私配置一律不入库。

运行算力有两种：实验室 3090（分时段预约、免费）与 AutoDL（按小时计费）。
**两种算力的操作完全相同**——同一条派活命令，只是别名和「跑完是否关机」不同。

## 1. 目录结构

```text
.
├── AGENT_RULES.md              # 智能体实验工作铁律（必读，优先级最高）
├── METHOD_DESIGN.md            # 方法设计与源码核验笔记
├── experiments/                # 一实验一目录
│   ├── TEMPLATE_SPEC.md        # 实验设计书模板（含派活单三要素）
│   ├── TEMPLATE_RECEIPT.md     # 实验回执模板（含断点续训接力记录）
│   └── <E###>/                 # 单个实验：SPEC.md / RECEIPT.md / smoke_result.json / logs
├── configs/                    # 一实验一配置：exp_001.yaml（路径全用仓库相对路径）
├── scripts/                    # 双机执行工具链（见 scripts/README.md）
│   ├── ensure_resume.py        #   --resume auto 解析最新 checkpoint
│   ├── smoke_test.sh           #   2-step 冒烟测试（卡被占用会拒绝跑）
│   ├── make_receipt.py         #   自动生成 RECEIPT.md
│   ├── run_and_shutdown.sh     #   训练→回执→推送→关机（远程自包含）
│   └── launch_remote.sh        #   本地一行派活（push→ssh→pull→tmux）
├── figures/                    # 趋势图、示意图、bad case 可视化（小体积 PNG 入库）
├── paper/                      # 论文 LaTeX / Markdown 源文件（PDF 编译产物不入库）
├── 数据集/                      # 原始数据（已 gitignore，不入库）
└── .gitignore                  # 科研大文件与隐私文件忽略规则
```

## 2. 工作流总览

```text
git pull main  →  exp/<编号>-<名称> 分支  →  写 SPEC  →  写代码/配置
      →  smoke_test.sh（非占用卡时段，2-step）  →  SMOKE: PASS
      →  提交推送  →  launch_remote.sh 派活（lab-3090 或 autodl-gpu）
      →  远端 tmux: run_and_shutdown.sh（--resume auto，分次接力）
      →  训练结束自动：make_receipt.py → commit → push → （AutoDL）shutdown
      →  本地 git pull 看 RECEIPT.md  →  决定下一步
```

## 3. 快速开始

```bash
# 1) 同步主干并开分支
git checkout main && git pull origin main
git checkout -b exp/E001-evidence-routing

# 2) 建实验目录、写设计书、写配置
mkdir -p experiments/E001/logs
cp experiments/TEMPLATE_SPEC.md experiments/E001/SPEC.md
cp configs/exp_000.template.yaml configs/exp_001.yaml   # 按 configs/README.md 填写

# 3) 冒烟测试（只在非占用卡时段/轻量卡/无卡模式跑）
bash scripts/smoke_test.sh --exp E001 --config configs/exp_001.yaml --gpu 2
#    必须看到 SMOKE: PASS

# 4) 提交推送
git add experiments/E001 configs/exp_001.yaml
git commit -m "exp(E001): <一句话结论>"
git push -u origin exp/E001-evidence-routing

# 5) 派活（AutoDL 跑完自动关机；实验室加 --no-shutdown 留接力）
bash scripts/launch_remote.sh --target autodl-gpu --exp E001 --config configs/exp_001.yaml
bash scripts/launch_remote.sh --target lab-3090   --exp E001 --config configs/exp_001.yaml --gpu 2 --no-shutdown
```

## 4. 双机别名与派活单

### 4.1 本地 `~/.ssh/config`

```sshconfig
Host lab-3090
    HostName <实验室服务器 IP>
    User <你的用户名>
    Port 22

Host autodl-gpu
    HostName <AutoDL 给的地址>
    User root
    Port <AutoDL 给的端口>
```

自测：`ssh lab-3090 'hostname && nvidia-smi -L'`、`ssh autodl-gpu 'hostname && nvidia-smi -L'`。

### 4.2 派活单（写死在 SPEC.md 顶部一行）

```text
用免费卡时：执行目标：ssh lab-3090   | 指定显卡：CUDA_VISIBLE_DEVICES=2 | 断点续训：开启 | 自动关机：关闭
用 AutoDL：执行目标：ssh autodl-gpu | 指定显卡：全部                  | 断点续训：开启 | 自动关机：开启
```

DSH 拿到派活单后固定只做三件事：**本地改代码（含冒烟）→ `git push` → `launch_remote.sh`**。
远程的 `git pull`、tmux 拉起、回执生成、推送、关机全部由 `run_and_shutdown.sh` 自己完成。

### 4.3 省钱与止损要点

| 场景 | 做法 |
|---|---|
| 改代码 / 拉数据 / 看日志（AutoDL） | 切**无卡模式**开机，约 0.1 元/小时 |
| 正式训练（AutoDL） | 切有卡模式 + `run_and_shutdown.sh`（默认跑完 `shutdown -h now`） |
| 预约时段（3090） | 时段前把冒烟跑绿；时段内只跑已验证脚本，`--no-shutdown` 便于下一段接力 |
| 分次接力 | `--resume auto` + 每轮 `last.ckpt`，2~3 段无缝续跑 |
| 半夜本地合盖 | 收尾留在远端 tmux，SSH 断开不影响回执与关机 |

## 5. 七条铁律（详见 [`AGENT_RULES.md`](AGENT_RULES.md)）

1. 接到任务先 `git pull origin main`，再切 `exp/<编号>-<名称>` 分支；**严禁**在 `main` 上改实验代码。
2. 写完代码**先跑冒烟测试**（无语法、维度、OOM 报错）才能开正式全量训练。
3. 长耗时训练**必须** `tmux`/`nohup` 后台运行，日志重定向到文件。
4. 实验结束**必须**填 `experiments/<编号>/RECEIPT.md`，`git add` 严禁包含权重与数据集，并推送实验分支。
5. 可复现性硬约束：SPEC 写清环境、种子、指定 GPU；RECEIPT 写清 Commit SHA 与 `git diff --stat`。
6. **双机派活**：严禁在预约时段内 Debug；先冒烟再占卡；`--resume auto` 强制断点续训；派活单三要素写清。
7. **AutoDL 跑完必须自动收尾 + 关机**：回执 → 提交 → 推送 → `shutdown -h now`，绝不空烧。

## 6. 忽略规则要点

`.gitignore` 已覆盖：模型权重（`*.pt *.pth *.ckpt *.bin *.safetensors` 等）、音视频（`*.wav *.flac *.mp4` 等）、
数据集与中间产物（`data/ datasets/ 数据集/ checkpoints/ wandb/ runs/`）、日志（`*.log`、`logs/`）、
隐私配置（`.env*`、密钥）、Python 缓存（`__pycache__/`）、归档类大文件（`*.pdf *.pptx *.zip` 等）。

> 首次提交前请确认：`git status --short` 中没有 `数据集/` 与任何二进制大文件。

## 7. 远程仓库

- origin：`git@gitee.com:hsndhaxkdbh/lz_env.git`（HTTPS 亦可，需个人令牌）
- 主干：`main`
- 实验分支：`exp/<编号>-<名称>`（推送后在远程评审，再合并回 `main`）
