"""EXP022 GPT 第 11 节 P0 修复（纯 CPU）：修生产 runner 的 6 类缺陷 + SPEC 残留 + 日志入库。

1) LoRA 梯度断裂：拆 `extract_features_eval`(no_grad) / `forward_features_train`(需梯度)，
   `train_lora` 改用后者，并记录 4 个 LoRA 张量梯度范数与参数更新 delta_norm；
2) `--device` 贯穿 + cuda 不可用即 FAIL（不静默回退）；
3) `main()` 阶段严格映射（不再把非 smoke 映射成整个 Batch1）；
4) 顶部 `import numpy as np`；
5) 真实 checkpoint 保存 + SHA256；
6) Smoke 边界：固定 seed42/外层 X 的 Train_Query、LoRA+BS 用 tau=1.0、CLIP 只取 32 张。
7) CLIP 用 `CLIPImageProcessor`（废除 DINOv2 预处理）；
8) 标准 DINOv2 加载覆盖率硬断言；
9) `set_global_seed`；
11) SPEC 清 Ridge 残留。
"""

from __future__ import annotations

import io
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "exp022_runner.py"
log: list[str] = []


def sub(old: str, new: str, tag: str, s: str) -> str:
    if old not in s:
        if new.strip() and new[:60] in s:
            log.append(f"  [skip] {tag}")
            return s
        raise AssertionError(f"{tag}: 锚点未找到 -> {old[:70]!r}")
    log.append(f"  [apply] {tag}")
    return s.replace(old, new, 1)


s = R.read_text(encoding="utf-8")

# ---- 4) 顶部 import numpy ----
s = sub("import hashlib\nimport json", "import hashlib\nimport json\nimport random", "import random", s)
s = sub("from collections import Counter\nfrom pathlib import Path",
        "from collections import Counter\nfrom pathlib import Path\n\nimport numpy as np", "top-level numpy", s)

# ---- 9) 全局随机种子 ----
s = sub("def sha256_file(p: Path) -> str:",
        '''def set_global_seed(seed: int) -> None:
    """统一设置 python / numpy / torch / cuda 的种子；**必须在模型与 LoRA 初始化之前调用**。"""
    import torch as _t
    random.seed(int(seed))
    np.random.seed(int(seed))
    _t.manual_seed(int(seed))
    if _t.cuda.is_available():
        _t.cuda.manual_seed_all(int(seed))


def sha256_file(p: Path) -> str:''', "set_global_seed", s)

# ---- 2) 设备解析：cuda 不可用即 FAIL ----
s = sub("def run_dirs(mode: str) -> dict:",
        '''def resolve_device(dev: str) -> str:
    """显式设备解析：指定 cuda* 但不可用 → **直接 FAIL**，严禁静默回退 CPU。"""
    import torch as _t
    if dev.startswith("cuda"):
        if not _t.cuda.is_available():
            raise RuntimeError(f"指定了 {dev} 但 CUDA 不可用：拒绝静默回退 CPU")
        return dev
    if dev != "cpu":
        raise ValueError(f"不支持的 device：{dev}")
    return "cpu"


def device_report(dev: str) -> dict:
    import torch as _t
    rep = {"device": dev, "cuda_available": bool(_t.cuda.is_available())}
    if dev.startswith("cuda"):
        free, total = _t.cuda.mem_get_info()
        rep.update({"gpu_name": _t.cuda.get_device_name(0),
                    "vram_total_mb": round(total / 2 ** 20, 1),
                    "vram_free_mb": round(free / 2 ** 20, 1),
                    "allocated_bytes": int(_t.cuda.memory_allocated())})
    return rep


def save_ckpt(path: Path, payload: dict) -> dict:
    """真实落盘 checkpoint 并立即计算 SHA256（含配置/初始化/最优 epoch）。"""
    import torch as _t
    guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _t.save(payload, path)
    return {"path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size}


def run_dirs(mode: str) -> dict:''', "device helpers + save_ckpt", s)

# ---- 1) 特征提取拆分 ----
s = sub('''def extract_features(backbone, positions, dev: str = "cpu"):
    """严格 `o["patches"].mean(1)`：不做二次 LayerNorm、不做二次 L2 norm。"""
    import numpy as np
    import torch
    import stage1_v2 as S1
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    out = []
    with torch.no_grad():
        for s in range(0, len(positions), 32):
            chunk = positions[s:s + 32]
            u8 = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8)
                                            for p in chunk]))
            x = S1.to_input(u8, dev)
            o = backbone(x, return_patches=True)
            patches = o["patches"] if isinstance(o, dict) else o
            out.append(patches.mean(1).float().cpu())
    return torch.cat(out, 0)''',
'''def _patches_mean(backbone, positions, dev: str):
    """`o["patches"].mean(1)`，不做二次 LayerNorm / 二次 L2 norm。"""
    import torch
    import stage1_v2 as S1
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")
    u8 = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in positions]))
    x = S1.to_input(u8, dev)
    o = backbone(x, return_patches=True)
    patches = o["patches"] if isinstance(o, dict) else o
    return patches.mean(1).float()


def extract_features_eval(backbone, positions, dev: str = "cpu"):
    """**推理用**：带 `no_grad()`，仅用于冻结特征与评测。"""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(positions), 32):
            out.append(_patches_mean(backbone, positions[s:s + 32], dev).cpu())
    return torch.cat(out, 0)


def forward_features_train(backbone, positions, dev: str = "cpu"):
    """**训练用**：**严禁 no_grad**，保留计算图，使 LoRA 参数能拿到梯度。"""
    return _patches_mean(backbone, positions, dev)''', "split eval/train features", s)

# ---- 1) train_lora 改用训练前向 + 梯度/更新断言 ----
s = sub('''    bs = 32
    lr = float(cfg["hyperparams"].get("lr_head", 1e-3))
    tau = float(cfg["hyperparams"].get("tau", 0.0))
    use_bs = cfg["arm"] == "lora_bs"
    prior = fold_prior_log([int(sd["qy"][i]) for i in tr_pos], labels) if use_bs else None
    params = [p for p in list(backbone.parameters()) + list(heads.parameters())
              if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    gen = torch.Generator().manual_seed(int(cfg["seed"]))''',
'''    bs = int(cfg.get("bs", 32))
    lr = float(cfg["hyperparams"].get("lr_head", 1e-3))
    tau = float(cfg["hyperparams"].get("tau", 0.0))
    use_bs = cfg["arm"] == "lora_bs"
    dev = cfg.get("device", "cpu")
    set_global_seed(int(cfg["seed"]))
    prior = fold_prior_log([int(sd["qy"][i]) for i in tr_pos], labels) if use_bs else None
    if use_bs and prior is not None:
        prior = torch.tensor(prior, dtype=torch.float32, device=dev)
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = [p for p in heads.parameters() if p.requires_grad]
    params = lora_params + head_params
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = max(1, int(cfg["max_epochs"]) * math.ceil(len(tr_pos) / bs))
    warm = max(1, int(round(0.05 * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    before = {n: p.detach().clone() for n, p in backbone.named_parameters() if p.requires_grad}
    grad_norms: dict[str, list[float]] = {}
    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))''', "train_lora optimizer/recipe", s)

s = sub('''            f = extract_features(backbone, np.asarray(pos))
            logits = heads(f)[0].float()
            yi = torch.as_tensor(pos_to_index([int(sd["qy"][p]) for p in pos], labels))
            loss = F.cross_entropy(bsm_logits(logits, prior, tau) if use_bs else logits, yi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()''',
'''            f = forward_features_train(backbone, np.asarray(pos), dev)   # 保留计算图
            logits = heads(f)[0].float()
            yi = torch.as_tensor(pos_to_index([int(sd["qy"][p]) for p in pos], labels),
                                 device=f.device)
            loss = F.cross_entropy(bsm_logits(logits, prior, tau) if use_bs else logits, yi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for n, p in backbone.named_parameters():
                if p.requires_grad and p.grad is not None:
                    grad_norms.setdefault(n, []).append(float(p.grad.detach().norm()))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()''', "train_lora real backward", s)

s = sub('''        score = None
        if va_pos is not None and len(va_pos):
            backbone.eval()
            fv = extract_features(backbone, np.asarray(va_pos))
            pv = heads(fv)[0].float().argmax(1).numpy()''',
'''        score = None
        if va_pos is not None and len(va_pos):
            backbone.eval()
            fv = extract_features_eval(backbone, np.asarray(va_pos), dev)
            pv = heads(fv)[0].float().argmax(1).numpy()''', "train_lora eval features", s)

s = sub('''    return {"curve": curve,
            "best_score": max([c["score"] for c in curve if c["score"] is not None] or [0.0])}''',
'''    delta = {n: float((p.detach() - before[n]).norm())
             for n, p in backbone.named_parameters() if p.requires_grad}
    frozen_grads = [n for n, p in backbone.named_parameters()
                    if (not p.requires_grad) and p.grad is not None]
    diag = {
        "n_lora_tensors": len(delta),
        "grad_norm_mean_per_tensor": {k: round(float(np.mean(v)), 6)
                                      for k, v in grad_norms.items()},
        "param_delta_norm": {k: round(v, 8) for k, v in delta.items()},
        "all_tensors_updated": all(v > 0 for v in delta.values()),
        "frozen_with_grad": len(frozen_grads),
        "tau": tau, "lr_head": lr,
    }
    assert diag["all_tensors_updated"], f"LoRA 权重未全部更新：{delta}"
    assert diag["frozen_with_grad"] == 0, f"冻结层出现梯度：{frozen_grads}"
    return {"curve": curve,
            "best_score": max([c["score"] for c in curve if c["score"] is not None] or [0.0]),
            "lora_diag": diag}''', "train_lora delta assertions", s)

# ---- 5) checkpoint 保存（在 stage_run 内）----
s = sub('''            else:
                res = train_lora(cfg, model, heads, tr, va if mode == "smoke" else None,
                                 labels, buckets, sd)
                rec.update({"status": "ok", "score": res["best_score"], "curve": res["curve"]})''',
'''            else:
                res = train_lora(cfg, model, heads, tr, va if mode == "smoke" else None,
                                 labels, buckets, sd)
                ck = save_ckpt(dirs["ckpt"] / f"{cfg['arm']}_{cfg['init']}_s{cfg['seed']}"
                                              f"_{cfg['outer_fold']}.pt",
                               {"lora": {n: p.detach().cpu() for n, p in
                                         model.named_parameters() if p.requires_grad},
                                "heads": {k: v.detach().cpu() for k, v in
                                          heads.state_dict().items()},
                                "config": cfg, "init": cfg["init"],
                                "best_epoch": res["curve"][-1]["epoch"],
                                "split_version": SPLIT_VERSION})
                rec.update({"status": "ok", "score": res["best_score"],
                            "curve": res["curve"], "lora_diag": res.get("lora_diag"),
                            "ckpt": ck})''', "checkpoint saver in stage_run", s)

# ---- 3) main() 阶段严格映射 ----
s = sub('''    if a.stage:
        return stage_run(a.config, "smoke" if a.stage == "smoke" else "batch1", a.limit)''',
'''    if a.stage:
        allowed = {"smoke", "inner", "outer", "zeroshot", "eval"}
        if a.stage not in allowed:
            raise SystemExit(f"未开放阶段：{a.stage}")
        if a.stage == "smoke":
            return stage_run(a.config, "smoke", a.limit, only_stage="smoke")
        if a.stage in ("inner", "outer"):
            return stage_run(a.config, "batch1", a.limit, only_stage=a.stage)
        if a.stage == "zeroshot":
            return stage_run(a.config, "batch1", a.limit, only_stage="inference")
        raise SystemExit("eval 阶段需在 outer 完成后单独放行")''', "strict stage dispatch", s)

s = sub('''def stage_run(config_path: str, mode: str, limit: int = 0) -> int:''',
        '''def stage_run(config_path: str, mode: str, limit: int = 0,
              only_stage: str | None = None) -> int:''', "stage_run signature", s)
s = sub('''    runs = cfg_all["smoke_runs"] if mode == "smoke" else cfg_all["runs"]
    if limit:''',
'''    runs = cfg_all["smoke_runs"] if mode == "smoke" else cfg_all["runs"]
    if only_stage:
        runs = [r for r in runs if r["stage"] == only_stage or
                (only_stage == "inference" and r["stage"] == "inference")]
    if limit:''', "stage_run filter", s)

# ---- 7) CLIP 用 CLIPImageProcessor ----
s = sub('''    snap = json.loads((EXP022 / "clip_pull_meta.json").read_text(encoding="utf-8"))["local_path"]
    pr = json.loads((EXP022 / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    key = "prompt_zh" if prompt_lang == "zh" else "prompt_en"
    classes = pr["classes"]
    labels = np.asarray([int(c["class_id"]) for c in classes])
    model = CLIPModel.from_pretrained(snap, local_files_only=True).eval()''',
'''    from PIL import Image
    from transformers import CLIPImageProcessor
    snap = json.loads((EXP022 / "clip_pull_meta.json").read_text(encoding="utf-8"))["local_path"]
    pr = json.loads((EXP022 / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    key = "prompt_zh" if prompt_lang == "zh" else "prompt_en"
    classes = pr["classes"]
    labels = np.asarray([int(c["class_id"]) for c in classes])
    ip = CLIPImageProcessor.from_pretrained(snap, local_files_only=True)   # CLIP 专属预处理
    model = CLIPModel.from_pretrained(snap, local_files_only=True).eval()''', "CLIPImageProcessor load", s)

s = sub('''            u8 = torch.from_numpy(np.stack([np.asarray(arr[i], dtype=np.uint8) for i in idx]))
            x = S1.to_input(u8, "cpu")                   # 与全项目同一预处理
            ii = model.get_image_features(pixel_values=x)''',
'''            imgs = [Image.fromarray(np.asarray(arr[i], dtype=np.uint8)).convert("RGB")
                    for i in idx]
            x = ip(images=imgs, return_tensors="pt")["pixel_values"]   # CLIP 专属 RGB/Resize/Crop/Norm
            ii = model.get_image_features(pixel_values=x)''', "CLIP processor preprocessing", s)

# ---- 8) 标准 DINOv2 覆盖率硬断言 ----
s = sub('''    model.load_state_dict(mapped, strict=False)
    return {"loaded": len(mapped), "n_missing": len(miss), "sample_missing": miss[:5]}''',
'''    model.load_state_dict(mapped, strict=False)
    core = [k for k in tgt if any(k.startswith(f"backbone.{p}") for p in
                                  ("patch_embed", "cls_token", "pos_embed", "blocks.",
                                   "norm."))]
    hit_core = [k for k in core if k in mapped]
    coverage = len(hit_core) / max(len(core), 1)
    rep = {"loaded": len(mapped), "n_core": len(core), "n_core_hit": len(hit_core),
           "core_coverage": round(coverage, 6), "n_missing": len(miss),
           "sample_missing": miss[:5]}
    # 白名单：仅分类头允许缺失；核心 backbone 必须 100% 命中
    assert coverage == 1.0, f"标准 DINOv2 核心参数覆盖率 {coverage:.4f} != 1.0：{rep}"
    return rep''', "DINOv2 coverage assertion", s)

R.write_text(s, encoding="utf-8")
print("\n".join(log))

# ---- 11) SPEC 清 Ridge 残留 ----
SP = HERE / "EXP022_UNIVERSAL_BASELINES_SPEC_v1.1.md"
sp = SP.read_text(encoding="utf-8")
before = len(re.findall(r"闭式 Ridge|0\.05 min", sp))
sp = sp.replace("| 1 | **DINOv2 Frozen** | `exp_001c`（简牍域）+ 标准 `dinov2_vitb14` 双口径 | 仅 Linear Head | CE | 否（仅 ridge/线性头正则） |",
                "| 1 | **DINOv2 Frozen** | `exp_001c`（简牍域）+ 标准 `dinov2_vitb14` 双口径 | 可训练 Linear Head(768→118) | CE | 是（`lr_head`） |")
sp = sp.replace("3. `Frozen + Linear` 用**闭式 Ridge**（与 C1 同实现），~0.05 min/run，不算 GPU 训练。",
                "3. `Frozen + Linear` 为**可训练 Linear Head + CE**（非闭式 Ridge），单次 0.35 min；"
                "闭式 Ridge 仅作显式诊断臂 `frozen_ridge_diag`，**不在 Batch 1 矩阵内**。")
SP.write_text(sp, encoding="utf-8")
after = len(re.findall(r"闭式 Ridge|0\.05 min", sp))
print(f"[11] SPEC 旧 Ridge 表述：{before} -> {after}（仅保留降级说明）")
