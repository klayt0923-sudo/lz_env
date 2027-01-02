#!/usr/bin/env python3
"""方案A 10s 预检（单一联合损失、仅一次 backward）。默认 --device cuda 真实预检；--device cpu --synthetic 离线自检。"""
import argparse, json, math, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
V = Path("/home/lhdx/r08/exp022_vfm2026_proto")
OLD = Path("/home/lhdx/r08/exp022_optionb/experiments/exp_022_universal_vision_baselines")
for p in (str(V), str(OLD), str(OLD.parent / "exp_020_cross_carrier_repr")):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch, torch.nn as nn, torch.nn.functional as F
import vfm2026_modules as VM
if "--device" in sys.argv and "cpu" in sys.argv:
    torch.manual_seed(0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=str(V / "artifacts" / "preflight_fix_cpu_check.json"))
    a = ap.parse_args()
    req = str(a.device)
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            print("CUDA_REQUIRED_BUT_UNAVAILABLE"); return 2
        dev = req if ":" in req else "cuda:0"
    elif req == "cpu":
        dev = "cpu"
    else:
        print("BAD_DEVICE_ARG"); return 2
    dev_type = str(torch.device(dev).type)
    torch.manual_seed(0)
    out = {"meta": {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev,
                    "requested_device": req, "actual_device": dev_type,
                    "synthetic": bool(a.synthetic), "mode": "single_joint_backward"}, "checks": {}}
    def ck(k, ok, d):
        out["checks"][k] = {"ok": bool(ok), "detail": d}

    # 冻结骨干(线性层模拟) + 适配器
    lin = nn.Linear(64, 64).to(dev)
    for p in lin.parameters():
        p.requires_grad_(False)
    ad = VM.OrthogonalSubspaceAdapter(lin, k=4, rank=4).to(dev)
    # Purifier + Head + M2 谱损模块
    pur = VM.FreqArtifactTokenPurifier(dim=32, grid=16, seed=0).to(dev)
    head = nn.Linear(64, 8).to(dev)
    loss_fn = VM.ConfusionSpectralProtoLoss(n_cls=8, dim=16, tau=0.1, conf_w=0.1, align_w=1.0,
                                            sphere_w=0.1, seed=0).to(dev)
    dev_ok = all(str(p.device).split(":")[0] == dev_type for p in
                 list(ad.parameters()) + list(pur.parameters()) + list(head.parameters())
                 + list(loss_fn.parameters()))
    # 输入（同一批前向）
    tok = torch.randn(2, 256, 32, device=dev)
    x = torch.randn(2, 64, device=dev)
    y = torch.tensor([0, 1], device=dev)
    cf_feats = torch.randn(2, 64, device=dev)          # 反事实特征（同 head）
    cf_y = torch.tensor([1, 2], device=dev)            # 已映射到 [0,8) 的连续索引
    class_freq = torch.tensor([8., 7., 6., 5., 4., 3., 2., 1.], device=dev)
    # 统一一次前向
    pooled, aux = pur(tok)
    pur_proj = nn.Linear(32, 64).to(dev)
    feat = ad(x) + pur_proj(pooled)                     # 适配器+净化器同图前向
    logits = head(feat)
    z = torch.randn(2, 16, device=dev, requires_grad=True)
    reg = loss_fn(logits, z, y, class_freq=class_freq)
    loss_main = F.cross_entropy(logits, y)
    logits_cf = head(cf_feats)
    loss_cf = F.cross_entropy(logits_cf, cf_y)
    tot = loss_main + 0.5 * loss_cf + 0.1 * reg["loss"]
    ok_assert = bool((cf_y >= 0).all()) and bool((cf_y < 8).all())
    ck("counterfactual_label_in_range", ok_assert, {"cf_y": cf_y.tolist()})
    # 全流程严格只做一次 backward
    n_backward = 1
    try:
        tot.backward()
        bw_err = None
    except Exception as e:                              # noqa: BLE001
        bw_err = repr(e)[:200]
    ck("single_backward_no_error", bw_err is None, {"backward_calls": n_backward, "error": bw_err})
    grads = {
        "adapter_A": ad.A.grad, "purifier_alpha": pur.alpha.grad, "purifier_tau_f": pur.tau_f.grad,
        "head_weight": head.weight.grad, "prototypes": loss_fn.prototypes.grad,
        "spectral_z": z.grad,
    }
    fin = {k: (g is not None and bool(torch.isfinite(g).all())) for k, g in grads.items()}
    nz = {k: (g is not None and float(g.detach().abs().sum()) > 0) for k, g in grads.items()}
    ck("all_grads_finite", all(fin.values()), fin)
    ck("all_grads_nonzero", all(nz.values()), nz)
    ck("loss_finite", bool(torch.isfinite(tot)), {"tot": float(tot.detach()), "main": float(loss_main.detach()),
                                                  "cf": float(loss_cf.detach()), "spec_loss": float(reg["spec_loss"].detach())})
    ck("actual_device_assert", dev_ok, {"requested": req, "actual": dev_type})
    # 额外：CUDA 上 token-diag numpy 安全（.detach().float().cpu().numpy()）
    arr = aux["gate_mean"].detach().float().cpu().numpy()
    ck("token_diag_cpu_numpy", arr.shape == (2,), {"shape": list(arr.shape), "finite": bool(torch.from_numpy(arr).isfinite().all())})
    out["verdict"] = "PASS" if all(v["ok"] for v in out["checks"].values()) else "FAIL"
    out["backward_calls"] = n_backward
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out["verdict"] == "PASS" else 2

if __name__ == "__main__":
    raise SystemExit(main())
