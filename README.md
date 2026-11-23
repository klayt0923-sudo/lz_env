# 第三篇论文 · Git 驱动的多智能体科研实验工作流

本仓库承载「面向稀有古文字识别与跨时代泛化的证据驱动多模态模型研究」的**实验管理与协作规范**。
仓库只保存**可复现实验的文本资产**（代码、配置、SPEC/RECEIPT、笔记、小体积图表）；权重、数据集、日志、隐私配置一律不入库。

## 1. 目录结构

```text
.
├── AGENT_RULES.md              # 智能体实验工作铁律（必读，优先级最高）
├── METHOD_DESIGN.md            # 方法设计与源码核验笔记
├── experiments/                # 一实验一目录
│   ├── TEMPLATE_SPEC.md        # 实验设计书模板（开工前填写）
│   ├── TEMPLATE_RECEIPT.md     # 实验回执模板（收工前填写）
│   └── <E###>/                 # 单个实验：SPEC.md / RECEIPT.md / config / logs
│       ├── SPEC.md
│       ├── RECEIPT.md
│       ├── config.yaml
│       └── logs/               # 不入库
├── figures/                    # 趋势图、示意图、bad case 可视化（小体积 PNG 入库）
├── paper/                      # 论文 LaTeX / Markdown 源文件（PDF 编译产物不入库）
├── 数据集/                      # 原始数据（已 gitignore，不入库）
└── .gitignore                  # 科研大文件与隐私文件忽略规则
```

## 2. 工作流总览

```text
git pull main  →  exp/<编号>-<名称> 分支  →  写 SPEC  →  写代码
      →  冒烟测试（1 epoch / 20 步）  →  可复现后
      →  tmux/nohup 全量训练 + 日志重定向  →  评测
      →  填 RECEIPT  →  git add（不含权重/数据）  →  commit  →  push 实验分支
```

## 3. 快速开始

```bash
# 1) 同步主干并开分支
git checkout main && git pull origin main
git checkout -b exp/E001-evidence-routing

# 2) 建实验目录并写设计书
mkdir -p experiments/E001/logs
cp experiments/TEMPLATE_SPEC.md experiments/E001/SPEC.md

# 3) 冒烟测试（必须先通过）
python -m train --config experiments/E001/config.yaml \
  --max-steps 20 --limit-train 64 --limit-dev 32 \
  2>&1 | tee experiments/E001/logs/smoke_$(date +%Y%m%d_%H%M%S).log

# 4) 全量训练（后台 + 日志）
tmux new -s E001
python -m train --config experiments/E001/config.yaml \
  2>&1 | tee experiments/E001/logs/train_$(date +%Y%m%d_%H%M%S).log

# 5) 填回执并推送
cp experiments/TEMPLATE_RECEIPT.md experiments/E001/RECEIPT.md
git add experiments/E001
git commit -m "exp(E001): <一句话结论>"
git push -u origin exp/E001-evidence-routing
```

## 4. 五条铁律（详见 [`AGENT_RULES.md`](AGENT_RULES.md)）

1. 接到任务先 `git pull origin main`，再切 `exp/<编号>-<名称>` 分支；**严禁**在 `main` 上改实验代码。
2. 写完代码**先跑 1-epoch / 极小步数冒烟测试**（无语法、维度、OOM 报错）才能开正式全量训练。
3. 长耗时训练**必须** `tmux` 或 `nohup` 后台运行，日志重定向到文件。
4. 实验结束**必须**按 `TEMPLATE_RECEIPT.md` 填好 `experiments/<编号>/RECEIPT.md`；`git add` 严禁包含权重与数据集；`commit` 并推送实验分支。
5. 可复现性硬约束：SPEC 写清环境、种子、指定 GPU；RECEIPT 写清 Commit SHA 与 `git diff --stat`。

## 5. 忽略规则要点

`.gitignore` 已覆盖：模型权重（`*.pt *.pth *.ckpt *.bin *.safetensors` 等）、音视频（`*.wav *.flac *.mp4` 等）、
数据集与中间产物（`data/ datasets/ 数据集/ checkpoints/ wandb/ runs/`）、日志（`*.log`、`logs/`）、
隐私配置（`.env*`、密钥）、Python 缓存（`__pycache__/`）、归档类大文件（`*.pdf *.pptx *.zip` 等）。

> 首次提交前请确认：`git status --short` 中没有 `数据集/` 与任何二进制大文件。

## 6. 远程仓库

- origin：`https://gitee.com/hsndhaxkdbh/lz_env.git`
- 主干：`main`
- 实验分支：`exp/<编号>-<名称>`（推送后在远程评审，再合并回 `main`）
