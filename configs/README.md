# configs/ —— 实验配置文件

一实验一配置，文件名与实验编号对齐：`configs/exp_001.yaml`、`configs/exp_002.yaml`。
**配置进仓库，权重和日志不进**（见根目录 `.gitignore`）。模板：`configs/exp_000.template.yaml`。

## 必须写进配置的字段（缺一项就无法复现）

```yaml
exp_id: exp_001_baseline     # 与 experiments/ 目录名一致（AGENT_RULES §2.2）
seed: 42

data:
  root: ${DATA_ROOT}/GEVO    # 远程环境变量，严禁写死绝对路径
  tasks: [task1_1, task1_2, task2_1, task3_1, task3_2]

train:
  max_steps: 800             # 单段预算，预约制留 10 分钟余量
  save_every_steps: 50       # 决定断点续训的最大进度损失
  keep_last_k: 2
  save_best: true            # 指标刷新保存 best.ckpt

runtime:
  ckpt_dir: checkpoints/exp_001_baseline
  resume: auto               # auto | off | 显式路径
  max_memory_gb: 22          # 冒烟红线
```

## 约定

1. **数据路径用 `${DATA_ROOT}`**：两台机器的数据位置不同，环境变量由各自 shell / `~/.bashrc` 提供。
   验证：`ssh lab-3090 'echo $DATA_ROOT'`、`ssh autodl-gpu 'echo $DATA_ROOT'`。
2. **`last.ckpt` + `best.ckpt` 分工**：`last.ckpt` 每个 Epoch 覆写，供 `--resume auto` 接力；
   `best.ckpt` 只在验证指标刷新时保存，只用于评测，**不参与续训**（否则会回退到非最新进度）。
3. `save_every_steps` 不要超过 100：预约到点时最多损失 100 步。
4. `max_steps` 必须是预约时段的**下限**，宁可按预算跑完再接力，也不要超时被杀。
5. 不要写 `CUDA_VISIBLE_DEVICES` 进配置——显卡是机器属性，由派活单 `--gpu` 决定。
6. 同一个实验的多段接力**共用同一份配置**，靠 `--resume auto` 续上，不要改 `max_steps`。
