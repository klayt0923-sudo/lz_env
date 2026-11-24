# SPEC: exp_000_data_prep (Local Jiandu Audit & Remote Dataset Acquisition)

## 1. 算力路由与运行控制
- **运行模式**：`DATA_PREP`（Phase A 本地 CPU 只读扫描；Phase B 远程 CPU 网络拉取与校验，不调用 GPU）
- **目标机器**：Phase A 为本地 Windows 电脑；Phase B 为 `ssh lab-3090`（仅在用户预约服务器并下达放行指令后执行）
- **显卡配置**：`CUDA_VISIBLE_DEVICES=""`（纯 CPU/IO 任务，严禁占用他人 GPU）
- **数据路径**：
  - 本地待审目录（严格只读）：`D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254`
  - 远程目标根目录：统一读取环境变量 `$DATA_ROOT`（若未设置则先在回执中上报，由脚本默认回退到待确认目录但严禁写死个人绝对路径）
- **断点续训 / 断点续传**：下载工具强制开启断点续传（`git lfs` / `curl -C -` / `wget -c` / `rsync -P`）
- **自动关机**：`OFF`（`lab-3090` 严禁执行 `shutdown` / `reboot`）
- **耗时与止损红线**：
  - Phase A 本地扫描应在 5~15 分钟内完成；
  - Phase B 单源下载超时 15 分钟或速度 < 200 KB/s 时自动切换备用源；全部直链均被防火墙阻断时立即中止并输出网络探测日志上报主控，切勿死循环重试。

## 2. 科学假设与改动目标
- **对应基线分支**：`main`（冷启动数据底座构建）
- **核心核查目标**：
  1. **评估 `Jiandu_Core_254` 的 SCI 一区可用性**：验证其体量、清晰度、类别命名、是否已剔除 `"□"` 未知字、是否包含原始简牍 ID（决定能否满足严格 Group Split 防同简切片泄漏要求）；
  2. **零等待配齐甲骨文权威基准（HUST-OBC）**：借助已核实的免审批直链（ModelScope / Figshare），提前写好全自动拉取、MD5/完整性校验与目录规范化脚本；
  3. **摸底跨载体闭集交集规模**：验证 HUST-OBC（1,588 已释读汉字类）与 `Jiandu_Core_254`（约 254 类）的精确 Unicode 共同字数量，为后续 GlyphProbe 跨载体闭集迁移协议提供真实依据。

## 3. 核心架构、已核实数据源清单与代码接口

### 3.1 联网核实的权威数据集直链清单
| 数据集 | 获取方式 | 已核实官方/镜像地址 | 目标目录 (`$DATA_ROOT/...`) |
| :--- | :--- | :--- | :--- |
| **HUST-OBC**（甲骨文，P0 自动拉取） | **免审批直链**（首选国内 ModelScope，备选 Figshare 579.77 MB） | 1. ModelScope Git: `https://www.modelscope.cn/datasets/wpj2003/HUST-OBC.git`<br>2. ModelScope SDK: `MsDataset.load('wpj2003/HUST-OBC')`<br>3. Figshare (v3, DOI `10.6084/m9.figshare.25040543`): `https://figshare.com/articles/dataset/HUST-OBS/25040543`<br>4. 官方 GitHub 说明: `https://github.com/Pengjie-W/HUST-OBC` | `$DATA_ROOT/HUST-OBC/`（校验含 `deciphered/`、`undeciphered/`、`ID_to_chinese.json`、`chinese_to_ID.json`） |
| **Jiandu_Core_254**（简牍，P0 本地同步） | 本地只读审计后 `rsync`/`scp` 上传 | 本地路径：`D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254`（源自 DeepJiandu，原库溯源：`https://www.scidb.cn/en/detail?dataSetId=7f627b99d06e4430a5e5d21b20614b46`） | `$DATA_ROOT/Jiandu_Core_254/` |
| **Oracle-241**（甲骨文双域，P1 人工并行申请） | 需邮件申请，暂不自动爬取 | 官方仓库（含邮件模板）：`https://github.com/wm-bupt/STSN` | `$DATA_ROOT/Oracle-241/`（到位后校验） |
| **OBC306**（甲骨文大库，P1 人工并行申请） | 需官网注册申请，暂不自动爬取 | 官方入口（殷契文渊）：`https://jgw.aynu.edu.cn/home/down/detail/index.html?sysid=3` | `$DATA_ROOT/OBC306/`（到位后校验） |

### 3.2 涉及新增的文件路径与接口规范
- `data/audit_local_jiandu.py`：只读扫描 `D:\刘圳\第二篇论文【废】\数据集\Jiandu_Core_254`，输出 JSON 与控制台摘要。
- `scripts/fetch_and_verify_data.sh`：远程网络探测 + 自动拉取/解压 HUST-OBC + 校验目录树（支持 `DRY_RUN=1` 仅探测不下载）。
- `data/check_cross_carrier_overlap.py`：读取 `HUST-OBC/deciphered/ID_to_chinese.json` 与 `Jiandu_Core_254` 类别名，做 Unicode NFC 标准化后输出共同字列表、交集类别数及双方样本量。

### 3.3 本地简牍数据集只读体检参考原型代码（PyTorch/PIL 无损版）
```python
import json, os, re
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def dhash64(img: Image.Image) -> str:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"

def audit_jiandu(root_dir: str, out_json: str):
    root = Path(root_dir)
    assert root.exists(), f"Path not found: {root_dir}"
    top_entries = sorted([p.name for p in root.iterdir()])
    # 自动适配：扁平类别目录 或 train/val/test 子目录
    imgs, meta_files, corrupt = [], [], []
    for p in root.rglob("*"):
        if p.is_file():
            ext = p.suffix.lower()
            if ext in IMG_EXTS:
                imgs.append(p)
            elif ext in {".json", ".csv", ".txt", ".tsv", ".yaml"}:
                meta_files.append(str(p.relative_to(root)))

    class_counts, widths, heights, modes = Counter(), [], [], Counter()
    hash_to_files = {}
    sample_rel_paths = [str(p.relative_to(root)) for p in imgs[:15]]
    for p in imgs:
        cls_name = p.parent.name
        class_counts[cls_name] += 1
        try:
            with Image.open(p) as im:
                w, h = im.size
                widths.append(w); heights.append(h); modes[im.mode] += 1
                hval = dhash64(im)
                hash_to_files.setdefault(hval, []).append(str(p.relative_to(root)))
        except Exception as e:
            corrupt.append({"path": str(p.relative_to(root)), "err": str(e)})

    counts = sorted(class_counts.values())
    dup_groups = [v for v in hash_to_files.values() if len(v) > 1]
    report = {
        "root": str(root),
        "top_level_entries_sample": top_entries[:20],
        "num_top_level_entries": len(top_entries),
        "meta_files": meta_files[:30],
        "total_images": len(imgs),
        "corrupt_images": len(corrupt),
        "num_parent_folders": len(class_counts),
        "sample_folder_names": list(class_counts.keys())[:20],
        "sample_rel_paths": sample_rel_paths,
        "has_unknown_box_char": any("□" in k for k in class_counts),
        "image_modes": dict(modes),
        "width_quantiles": np.quantile(widths, [0, 0.1, 0.5, 0.9, 1.0]).tolist() if widths else [],
        "height_quantiles": np.quantile(heights, [0, 0.1, 0.5, 0.9, 1.0]).tolist() if heights else [],
        "class_count_stats": {
            "min": counts[0] if counts else 0,
            "median": float(np.median(counts)) if counts else 0,
            "max": counts[-1] if counts else 0,
            "lt_5_classes": sum(c < 5 for c in counts),
            "lt_10_classes": sum(c < 10 for c in counts),
            "ge_50_classes": sum(c >= 50 for c in counts),
        },
        "exact_dhash_dup_groups": len(dup_groups),
        "exact_dhash_dup_files": sum(len(g) - 1 for g in dup_groups),
        "cross_class_dup_groups": sum(
            len({Path(f).parent.name for f in g}) > 1 for g in dup_groups
        ),
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
```

## 4. 执行与验收矩阵

| 阶段 | 任务项 | 执行时机 | 核心验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase A-1** | 本地只读审计 `Jiandu_Core_254` | **立即执行（本地）** | 零写入源目录；输出完整统计（总图数、类别数、命名样本、分辨率分位数、长尾分布、dHash 重复组数与跨类冲突数、是否含原始整简 ID 线索、是否有预划分 `train/val/test` 或 CSV/JSON 元数据） |
| **Phase A-2** | 编写 `fetch_and_verify_data.sh` 与 `check_cross_carrier_overlap.py` | **立即执行（本地）** | `bash -n` 语法检查通过；Python 脚本 `--help` 自检通过；支持 ModelScope -> Figshare 自动回退与完整性校验 |
| **Phase B-1** | 远程探网与拉取 `HUST-OBC` | 预约 `lab-3090` 后执行 | `$DATA_ROOT/HUST-OBC/deciphered` 与 `ID_to_chinese.json` 完整解压校验通过；无损坏压缩包 |
| **Phase B-2** | 同步 `Jiandu_Core_254` 并计算跨载体交集 | 预约 `lab-3090` 后执行 | MD5 校验一致；产出 `HUST-OBC ∩ Jiandu_Core_254` 共同汉字清单与样本量分布 |
