# AutoDL 无卡模式部署记录（E11-0 准备）

> 用途：在**无卡模式**（约 ¥0.1/h，不占 GPU）完成代码 / 依赖 / 权重 / 非封存数据准备；
> 真正跑 S1/S2/S4 必须切 GPU 模式并拿到 `E11-0` 放行令。
> **本文件不含任何登录凭据**（密码/密钥不入库）。

实例：单卡 RTX 3090（无卡模式），数据盘 `/root/autodl-tmp`（50 GB 免费）。

---

## 1. 实际环境（S1 会再采一次快照）

| 项 | AutoDL 实测 | 实验室 lab-3090 | 差异 |
|---|---|---|---|
| OS | Linux 5.15.0-94 (container) | Linux | 容器化 |
| CPU | 112 核（共享宿主） | — | — |
| 内存 | 755 GB（宿主） | — | — |
| Python | **3.12.3** | 3.10 | ⚠️ 3.12 |
| torch | **2.5.1+cu124** | 2.5.1+cu121 | ⚠️ cu124 |
| torchvision | 0.20.1+cu124 | — | — |
| transformers | **4.50.3** | 4.50.3 | ✅ 一致 |
| accelerate | 1.2.1（降至兼容 torch 2.5） | — | 见 §3 |
| qwen-vl-utils | 0.0.14（`--no-deps` 安装） | — | 见 §3 |
| numpy / pillow / jsonschema | 2.1.3 / 11.0.0 / 4.23.0 | — | — |

> ⚠️ 两处版本差异（Python 3.12、CUDA 12.4）**必须在 S1 的 `env.json` 中如实记录**，
> 并在报告中说明：`Qwen/CV-A1` 成本比属于**同型号 GPU 内的相对量**，不受 cu12x 小版本影响。

---

## 2. 部署内容

| 路径 | 内容 | 来源 |
|---|---|---|
| `/root/autodl-tmp/lz_env` | 仓库 @ `docs/mechanism-evidence` / commit **`81eefe7`** | 本地 `git bundle` → scp → `git clone` |
| `/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct` | 冻结权重（~19.3 GB） | ModelScope |
| `/root/autodl-tmp/data/nonsealed/` | 5 个**非封存**工件（见 §4） | lab-3090 `/home/lhdx/data/LZ/repo` |
| `/root/autodl-tmp/logs/` | 下载与运行日志 | — |
| `/root/autodl-tmp/constraints.txt` | `torch==2.5.1` / `torchvision==0.20.1` 钉住 | — |

**未搬（有意为之）**：`experiments/exp_010a/cache/dinov2_patches.npy`（**3.6 GB**）。
理由：E11-0 的 S1–S4 **不需要任何数据集或特征缓存**（S2 用合成 84×84 图，S4 只测 MLP 前向 + Qwen 调用）。
该缓存是 E11-1 的输入，继续留在 lab-3090。

---

## 3. 踩坑与修法（可复用）

1. **镜像未预装 PyTorch 环境变量**：`python` 不在 PATH，需 `export PATH=/root/miniconda3/bin:$PATH`。
2. **`qwen-vl-utils` 会把 torch 升到 2.15.0**（破坏 torchvision 0.20.1+cu124 的 `torch==2.5.1` 约束）：
   ```
   pip install --no-deps qwen-vl-utils==0.0.14 && pip install av requests
   pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1+cu124 torchvision==0.20.1+cu124
   ```
3. **`accelerate 1.16.0` 要求 `torch>=2.6`**：降到 `accelerate==1.2.1`。
4. **单线程下载慢**（~2 MB/s）：`modelscope download ... --max-workers 8` → 5 片并行 ≈ 10 MB/s。
5. `nvidia-smi` 在无卡模式返回 **Permission denied**，属正常（不是驱动坏了）。

---

## 4. 非封存工件（含 SHA256）

从 lab-3090 `experiments/` 下的 `results/` 与 `pilot/` 目录取，**不含任何封存区数据**：

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `c3_oof_predictions.npz` | 4,034,354 | `78ec92aa61ed374c17be959850a55c5a543c5eb7b1977861b60d4611d6f6bc41` |
| `folds_5shot_cache.json` | 71,719 | `46d5e4528681f84348856483894cc20405cf3de8ce8b819dc353e6532051909a` |
| `gate_x1_summary.json` | 1,806 | `dac2a5a733d3a8e90f38c0c10090c0d1f928cc7ad14f842a2de9fdc2d86362e2` |
| `patch_index.json` | 70 | `bd41188eb5bd5e73d6c2cb49aa8d364ee2fee14f5c9bbe7d9aa635314f43500b` |
| `support_validation.json` | 56,829 | `8bbd3f0704ad5de5546a61bde1c5636c35bd682227f9744b5d866766669b5331` |

传输包 `exp017_nonsealed.tar.gz` SHA256：`2ea6e2013a5e93112d0bb18576227834c6a137ac0685a5e8dcca9bef9d463833`（3.88 MB）

**隔离校验**：包内 `grep -ril 'val_agent\|test_frozen'` → 0 命中；文件名不含封存标识；
`c3_oof_predictions.npz` 仅含 9,331 条 **dev OOF** 预测（X/G/H/L 四源，无 `Y`）。

---

## 5. 无卡模式验收结果

| 项 | 结果 |
|---|---|
| 109 项纯 CPU 单测 | **PASS**（263 s，0 fail / 0 error；比本地 17 s 慢，CPU 为共享核） |
| `run_s3_protocol.py --cpu-only` | **PASS**（schema_check / equivariance / replay 全 true） |
| 放行守卫 | `run_s1_env.py` / `run_s2_model.py` / `run_s4_cost.py` 无令均 **exit 2**，且不导入 torch |
| `code/` `tests/` 是否 import torch | **0 处** |
| q25 真实数据试算 | **PASS**（见 §6） |

---

## 6. q25 审计在真实 OOF 上的试算

脚本：`preflight/run_q25_cpu_audit.py`
数据：`c3_oof_predictions.npz`（**C3 的 OOF 预测，不是 CV-A1**）

| fold | n_A | n_B | `q25_A` | `q25_B` | 交集 | pass |
|---|---:|---:|---:|---:|---:|:--:|
| G | 21 | 1,801 | 0.006958 | 0.067987 | 0 | ✅ |
| H | 82 | 2,485 | 0.007178 | 0.052017 | 0 | ✅ |
| L | 16 | 518 | 0.018257 | 0.036971 | 0 | ✅ |
| X | 42 | 1,878 | 0.012512 | 0.057268 | 0 | ✅ |

> **口径警示**：输出中固定带 `dry_run_predictor="c3"` 与 `warning` 字段。
> H1a/H1b 的 `q25_A/q25_B` 必须用 **CV-A1** 的内层 OOF 重算，**不得**引用上表数值。
> 本试算只证明：子集掩码、双 SHA256、`n_intersection == 0` 在真实 9,331 行数据上工作正常。

---

## 7. 切 GPU 模式前必须确认

1. 中控下发 **`E11-0` 放行令**；
2. `nvidia-smi` 正常（AutoDL 侧干净，无 lab-3090 的 NVML 问题）；
3. 设置环境变量：
   ```bash
   export PATH=/root/miniconda3/bin:$PATH
   export PYTHONPATH=/root/autodl-tmp/lz_env/experiments
   export EXP017_E11_0_RELEASE="E11-0-GRANTED-<YYYY-MM-DD>"
   export CUDA_VISIBLE_DEVICES=0
   ```
4. 依次跑 `run_s1_env.py` → `run_s2_model.py` → `run_s4_cost.py`，
   产物落 `preflight/`，下回本地提交。
5. **`run_s2_model.py` 首次运行大概率需要 1–2 处适配**（Qwen2.5-VL 在 transformers 4.50 的
   类名与 `image_grid_thw` 取法），属正常调试，预算 20 分钟。

## 8. 费用

| 阶段 | 模式 | 费率 | 预计 |
|---|---|---|---|
| 环境 + 下载 + CPU 验收 | 无卡 | ~¥0.1/h | ~2 h ≈ ¥0.2 |
| S1/S2/S4 实测 | GPU | ¥1.56/h | ~40 min ≈ ¥1.1 |
| **合计** | | | **≈ ¥1.3**（余额 ¥16.08 充裕） |
