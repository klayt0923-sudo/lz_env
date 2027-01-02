#!/usr/bin/env python3
"""10 秒微型 CUDA 预检：token-diag .cpu().numpy()、M1 CUDA 干预、arm4 反事实+谱损 1-step。"""
import sys, json, time
from pathlib import Path
sys.dont_write_bytecode = True
V = Path("/home/lhdx/r08/exp022_vfm2026_proto"); OLD = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
sys.path.insert(0, str(V)); sys.path.insert(0, str(OLD)); sys.path.insert(0, str(OLD.parent / "exp_020_cross_carrier_repr"))
import torch, torch.nn as nn, torch.nn.functional as F
import vfm2026_modules as VM, stage1_v2 as S1, exp022_runner as R
import math
dev = "cuda:0"; out = {"checks": {}}
def ok(k, v, d): out["checks"][k] = {"ok": bool(v), "detail": d}
# 1) purifier CUDA + numpy + intervention
torch.manual_seed(0)
pur = VM.FreqArtifactTokenPurifier(dim=768, grid=16, seed=0).to(dev)
tok = torch.randn(2, 256, 768, device=dev)
with torch.no_grad():
    pooled, aux = pur(tok)
    g = aux["gate_mean"].detach().float().cpu().numpy()
    r, _, _ = pur.freq_ratio(tok)
    rm = float(r.mean())
    logit = lambda p: math.log(p / (1 - p))
    pur.alpha.data = torch.tensor(1.0, device=dev)
    pur.tau_f.data = torch.tensor(rm - logit(0.0006), device=dev)
    o1 = pur(tok)[0]
    pur.tau_f.data = torch.tensor(rm - logit(0.99), device=dev)
    o2 = pur(tok)[0]
    mad = float((o1 - o2).abs().max())
ok("purifier_cuda_numpy_and_intervention", bool(g.shape == (2,)) and mad > 1e-2, {"max_abs_diff": mad})
# 2) arm4 反事实（映射标签）+ 谱损 1-step fwd/bwd
sd = dict(S1.load_split_raw())
labels = [int(c) for c in sd["labels"].tolist()]
real_ids = [labels[0], labels[10], labels[40], labels[110]]
mapped = R.pos_to_index(real_ids, labels)
assert all(0 <= int(m) < 118 and labels[int(m)] == int(r_) for m, r_ in zip(mapped, real_ids))
head = nn.Linear(768, 118).to(dev)
cf = torch.randn(8, 768, device=dev, requires_grad=True)
y = torch.tensor([int(mapped[i % 4]) for i in range(8)], dtype=torch.long, device=dev)
qy = torch.tensor(labels, dtype=torch.float32, device=dev)
cf_vec = torch.ones(118, device=dev)
loss_fn = VM.ConfusionSpectralProtoLoss(n_cls=118, dim=128, seed=0).to(dev)
z = torch.randn(8, 128, device=dev, requires_grad=True)
logits = head(cf)
loss = F.cross_entropy(logits, y)
loss.backward()
g1 = bool(torch.isfinite(loss)) and head.weight.grad is not None and bool(torch.isfinite(head.weight.grad).all()) and float(head.weight.grad.abs().sum()) > 0
reg = loss_fn(logits.detach().requires_grad_(True), z, y, class_freq=cf_vec)
tot = loss + 0.1 * reg["loss"]
tot.backward()
g2 = bool(torch.isfinite(tot)) and z.grad is not None and bool(torch.isfinite(z.grad).all()) and bool(torch.isfinite(loss_fn.prototypes.grad).all())
ok("arm4_counterfactual_spectral_1step", g1 and g2, {"loss_finite": bool(torch.isfinite(tot)), "spec_loss": float(reg["spec_loss"])})
out["verdict"] = "PASS" if all(v["ok"] for v in out["checks"].values()) else "FAIL"
print(json.dumps(out, ensure_ascii=False))
Path(str(V / "artifacts" / "schemeA_preflight.log")).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
raise SystemExit(0 if out["verdict"] == "PASS" else 2)
