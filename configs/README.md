# configs/ —— 实验配置文件

一实验一配置，文件名与实验编号对齐：`configs/exp_001.yaml`、`configs/exp_002.yaml`。
**配置进仓库，权重和日志不进**（见根目录 `.gitignore`）。

## 必须写进配置的字段（缺一项就无法复现）

```yaml
# configs/exp_002.yaml
exp_id: E002                 # 与 experiments/ 目录、分支名一致
seed: 42

data:
  root: 数据集/GEVO          # 永远指向 gitignore 的本地路径，不要写绝对路径
  tasks: [task1_1, task1_2, task2_1, task3_1, task3_2]
  limit_train: null          # 冒烟测试时用 CLI 覆盖为 8

train:
  max_steps: 800             # 预约制算力的预算上限，写死
  batch_size: 1
  grad_accum: 8
  lr: 2.0e-4
  save_every_steps: 50       # 决定断点续训的最大损失粒度
  keep_last_k: 2             # 只留最近 k 个，避免磁盘被 ckpt 撑爆

runtime:
  ckpt_dir: checkpoints/E002
  log_dir: experiments/E002/logs
  resume: auto               # auto | off | 显式路径；脚本会把它传成具体文件
  dtype: bf16
```

## 约定

1. `save_every_steps` 至少每 50 步存一次，并**每轮覆盖写 `last.ckpt`** —— 这是 `--resume auto` 能接力 2~3 次的前提。
2. 所有路径用**仓库相对路径**，两台机器（实验室 3090 / AutoDL）目录结构才能共用同一份配置。
3. `max_steps` 必须是预约时段的**下限**，宁可按预算跑完再接力，也不要超时被杀。
4. 不要写 `CUDA_VISIBLE_DEVICES` 进配置——显卡是机器属性，由派活单的 `--gpu` / `CUDA_VISIBLE_DEVICES` 决定。
