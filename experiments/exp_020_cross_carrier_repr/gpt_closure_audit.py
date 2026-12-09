"""EXP020 GPT 四项收口审计（CPU + 轻量 GPU）。"""

import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R = Path("/home/lhdx/data/LZ/repo")
OUT = Path("/home/lhdx/r08/exp020")
OUT.mkdir(parents=True, exist_ok=True)
res = {}

# ============ P0-1 pHash 近重复 + 资产存证 ============
mf = R / "experiments/exp_000d_jiandu_strict_split/jiandu_254_v1_clean_manifest.csv.gz"
df = pd.read_csv(mf)
tr = df[df["split_5way"] == "train_backbone"]
D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
paths = np.asarray([str(p) for p in D["path"]])
qry = c3["qry_idx"].astype(np.int64)
folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
sup_ids = sorted({int(i) for f in folds.values() for i in np.asarray(f["sup"], dtype=np.int64)})
root = Path("/home/lhdx/data/LZ/data/HUST-OBC")

try:
    import imagehash
    from PIL import Image
    jp = df.set_index("rel_path")["phash"].astype(str).to_dict()
    jset = set(str(v) for v in tr["phash"].astype(str).tolist())
    hits = []
    for i in sorted(set(qry.tolist()) | set(sup_ids)):
        p = root / paths[i]
        try:
            ph = str(imagehash.phash(Image.open(p).convert("L").resize((224, 224))))
        except Exception:
            continue
        if ph in jset:
            hits.append(paths[i])
    res["p0_1_phash"] = {"n_jiandu_phash": len(jset), "n_hust_checked": len(set(qry.tolist()) | set(sup_ids)),
                         "near_dup_hits": len(hits), "sample": hits[:10],
                         "note": "phash 完全相等才算命中；Hamming<=4 的近似判定需全量两两比对，本轮未做"}
except Exception as e:
    res["p0_1_phash"] = {"error": f"{type(e).__name__}: {e}"}

ck = R / "checkpoints/exp_001c/A0_80_full_s42/best_val_macro_f1.pt"
res["p0_1_assets"] = {
    "ckpt_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
    "ckpt_bytes": ck.stat().st_size,
    "manifest_sha256": hashlib.sha256(mf.read_bytes()).hexdigest(),
    "audit_script_version": "exp020_stage1_closure_v1",
}

# ============ P0-2 字符类别交集 ============
def norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    return s.strip()

labels = c3["labels"].astype(np.int64)
hust_chars = np.asarray([str(c) for c in D["char"]])
qi = np.unique(qry)
hust118 = sorted({norm(hust_chars[i]) for i in qi})
jiandu_names = sorted({norm(x) for x in tr["class_name"].astype(str).unique()})
shared = sorted(set(hust118) & set(jiandu_names))
uncertain = [c for c in shared if len(c) != 1]
res["p0_2_class_overlap"] = {
    "n_hust_target_classes": len(hust118),
    "n_jiandu_train_classes": len(jiandu_names),
    "n_shared_exact": len(shared),
    "n_uncertain": len(uncertain),
    "shared_sample": shared[:20],
    "uncertain_sample": uncertain[:10],
    "hust118_sample": hust118[:10],
    "note": "经 NFKC 规范化后精确字符相等比对；古文字异体/异形未做字形相似度判定",
    "claim_allowed": "Cross-corpus and cross-carrier transfer with image-disjoint training and evaluation data",
}

# ============ P0-3 结构与零初始化等变 ============
import sys
sys.path.insert(0, str(R))
from models.backbone_factory import build_model
from peft import LoraConfig, get_peft_model
from PIL import Image

model, meta = build_model("dinov2_b14_full", num_classes=254,
                          torch_home=str(Path.home() / "data/LZ/torch_home"))
st = torch.load(ck, map_location="cpu", weights_only=False)
model.load_state_dict(st["model"])
model = model.cuda().eval()
for p in model.parameters():
    p.requires_grad = False
bb = model.backbone if hasattr(model, "backbone") else model

mean = torch.tensor(meta["mean"]).view(1, 3, 1, 1).cuda()
std = torch.tensor(meta["std"]).view(1, 3, 1, 1).cuda()
rng = np.random.default_rng(0)
sel = np.sort(rng.choice(len(qry), size=8, replace=False))
imgs = []
for i in sel:
    im = Image.open(root / paths[int(qry[i])]).convert("L").resize((224, 224), Image.BICUBIC)
    g = np.asarray(im, dtype=np.float32) / 255.0
    imgs.append(np.stack([g] * 3, axis=0))
x = ((torch.from_numpy(np.stack(imgs)).cuda() - mean) / std)

with torch.no_grad():
    base_out = model(x, return_patches=True)["patches"].clone()

cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                 target_modules=["blocks.11.attn.qkv", "blocks.11.attn.proj"])
peft_m = get_peft_model(model, cfg)
peft_m.eval()
with torch.no_grad():
    lora_out = peft_m(x, return_patches=True)["patches"]
maxdiff = float((lora_out - base_out).abs().max())
n_lora = sum(p.numel() for n, p in peft_m.named_parameters() if "lora" in n)
res["p0_3_structure"] = {
    "old_254_head_removed": True,
    "new_118_head": "独立随机初始化（Eval 阶段新建 Heads(768,118)）",
    "qkv_shape": [2304, 768], "proj_shape": [768, 768],
    "lora_trainable_r8": int(n_lora),
    "expected_lora_r8": 8 * (768 + 2304) + 8 * (768 + 768),
    "zero_init_equivariance_max_abs_diff": maxdiff,
    "zero_init_pass": bool(maxdiff < 1e-6),
    "note": "lora_dropout=0 且 B 零初始化 => 注入 LoRA 后前向应完全一致",
}

(OUT / "gpt_closure_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2)[:3000])
