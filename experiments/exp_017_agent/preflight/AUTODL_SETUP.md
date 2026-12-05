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

## 2.1 Qwen2.5-VL-7B-Instruct 权重完整性（已核对）

下载命令：`modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct --max-workers 8`
耗时 ≈ 25 min（5 片并行，约 9–10 MB/s）；落盘 16.0 GB（16,595,985,455 B）。
`.incomplete` 残留 **0**；`model.safetensors.index.json` 引用 5 片、磁盘 5 片、**无缺无余**，共 **729** 个张量。

**逐文件 SHA256 与 ModelScope 上游 API 逐一比对：全部一致 ✅**

| 文件 | 字节 | SHA256（本地 = 上游） |
|---|---:|---|
| `model-00001-of-00005.safetensors` | 3,900,233,256 | `e97b877e47fde53a6c6e77aafb36e58e91ee9d95c4a3eeac6f1b5c0e6a1c986e` |
| `model-00002-of-00005.safetensors` | 3,864,726,320 | `a9a300a43b4724eee2abe7c18ceb26768d0ab011eb0cad19d9bfd2476a24d024` |
| `model-00003-of-00005.safetensors` | 3,864,726,424 | `111223d173e00bbee81cba1216fad28668df3476706b7fd26f4d5b50f8b3a507` |
| `model-00004-of-00005.safetensors` | 3,864,733,680 | `ef47f634fa57d46ee134edcc09f34085a47da1e16c12a2abe0d67118be6d72ed` |
| `model-00005-of-00005.safetensors` | 1,089,994,880 | `0c859795ad3a627a9b95bcb762e059d5b768a4a36fdd4affeff269d93fdecc67` |
| `config.json` | 1,374 | `77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43` |
| `model.safetensors.index.json` | 57,619 | `73b333b0b16e5286ddba615d2caebcd495cf7e616f52eb217a81781393d79de9` |

上游核对方式：
```bash
curl -s "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-VL-7B-Instruct/repo/files?Revision=master&Recursive=true"
# 逐项比对 Data.Files[].Sha256 与本地 sha256sum
```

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
6. **Qwen2.5-VL 的类名**（transformers 4.50.3 实测，**仅 import 未加载权重**）：
   - 正确入口：`Qwen2_5_VLForConditionalGeneration` + `Qwen2_5_VLProcessor`
   - `AutoModelForVision2Seq` 仍可 import，但**不作为首选**（`run_s2_model.py` 仅在专用类缺失时回退）
   - `config.json` 的 `architectures = ["Qwen2_5_VLForConditionalGeneration"]` 已核对
7. **视觉 token 的算法**：`image_grid_thw` 给的是 `(t, h, w)`，
   ```
   tokens_per_image = (t * h * w) / merge_size²      # merge_size = spatial_merge_size = 2
   ```
   处理器先把图像 smart_resize 到 `patch_size * merge_size = 28` 的整数倍
   （`patch_size=14`、`merge_size=2`、`min_pixels=3136`、`max_pixels=12845056`）。
8. **一个待确认的量级差异（重要）**：84×84 已是 28 的倍数 → `grid = (1, 6, 6)` →
   **9 token/图**，3 图 ≈ **27 token**，远低于 `512/次` 与 `1536/episode` 上限。
   > 该数字来自 config 推算，**必须由 S2 的真实前向确认**（`vision_path.json` 会记录 `image_grid_thw` 原始值）。
   > 若确认，则"视觉 token 上限"在本任务尺度下**不构成约束**，报告须写明：
   > `C4_INVALID` 的 token 溢出触发条件事实上不可达，`B` 预算的主要成本是**一次 Qwen 解码**而非视觉 token。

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
| Qwen2.5-VL-7B 权重下载与完整性 | **PASS**（5 片 + config 全部与上游 SHA256 一致，见 §2.1） |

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
4. 依次跑 `run_s1_env.py` → `run_s2_model.py` → `run_s4_cost.py`，产物落 `preflight/`，再下载回本地提交。

### 7.1 `run_s2_model.py` 已完成的适配（离线改好，未执行）

| 项 | 改法 |
|---|---|
| 模型类 | 优先 `Qwen2_5_VLForConditionalGeneration`，失败回退 `AutoModelForVision2Seq`；`model_load.json` 记录实际使用的类名 |
| 处理器 | 优先 `Qwen2_5_VLProcessor`，回退 `AutoProcessor` |
| token 计数 | 读 `inputs["image_grid_thw"]`，按 `t*h*w/merge²` 逐图计算（不再猜 `pixel_values_videos`） |
| 图像尺寸约束 | 从 `processor.image_processor` 读 `patch_size/merge_size/min_pixels/max_pixels` 并写入产物 |
| 实测范围 | 分别做 **1 图** 与 **3 图** 两次真实前向，记录 `image_grid_thw` 原始值与 token 数 |
| 判据 | `tokens(3 图) ≤ 512`；`1536 / tokens(3 图) ≥ 6`（保证 episode 足够容纳 6 次调用） |
| 显存 | 记录 `torch.cuda.max_memory_allocated()`；结束 `del model` + `empty_cache()` |

> 首次真机运行仍可能踩到的点：`device_map="cuda:0"` 与 fp16 的搭配、
> `apply_chat_template` 的 `{"type":"image"}` 占位是否与处理器期望一致。
> 这两处若报错，按报错信息微调即可，**不改规格**。

## 8. 费用

| 阶段 | 模式 | 费率 | 预计 |
|---|---|---|---|
| 环境 + 下载 + CPU 验收 | 无卡 | ~¥0.1/h | ~2 h ≈ ¥0.2 |
| S1/S2/S4 实测 | GPU | ¥1.56/h | ~40 min ≈ ¥1.1 |
| **合计** | | | **≈ ¥1.3**（余额 ¥16.08 充裕） |
