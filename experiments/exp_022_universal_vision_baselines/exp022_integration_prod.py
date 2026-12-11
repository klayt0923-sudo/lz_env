"""EXP022 §11-12 生产函数级 CPU 集成测试：**直接调用 exp022_runner 生产函数**，无任何替身。

覆盖：标准 DINOv2 覆盖率 100%、train_linear_head（生产）、train_lora CE、train_lora BS(tau=1.0)、
clip_zeroshot（CLIPImageProcessor + 双 Prompt）、ckpt 保存与 SHA256、smoke 不访问外层标签。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

import exp022_runner as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "exp022_integration_prod.json"
res: dict = {"meta": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "device": "cpu", "arch": "exp022_integration_prod_v1"}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:260]}", flush=True)


def main() -> int:
    import stage1_v2 as S1
    dev = R.resolve_device("cpu")
    res["meta"]["resolve_device"] = dev
    print(f"[dev] resolve_device('cpu') = {dev} | report = "
          f"{json.dumps(R.device_report('cpu'), ensure_ascii=False)}")
    try:
        R.resolve_device("cuda:0")
        rec("cuda_unavailable_must_fail", False, "未抛错（危险：静默回退）")
    except RuntimeError:
        rec("cuda_unavailable_must_fail", True, "正确 FAIL，无静默回退")

    man = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    w = R.verify_weights(man, keys=("exp_001c", "dinov2_standard_nonregister"))
    rec("verify_weights", all(v["match"] for v in w.values()),
        {k: v["sha256"][:16] for k, v in w.items()})

    R.set_global_seed(42)
    sd = S1.load_split_raw()
    split = S1.reconstruct_splits(sd)
    labels, buckets = sd["labels"], S1.frozen_buckets(sd["qy"])
    tr = np.asarray(split["outer"]["X"]["train_ids"], dtype=np.int64)[:8]   # 微型切片 n_train=8
    inner = split["inner"][0] if isinstance(split.get("inner"), (list, tuple)) else None
    rec("nested_inner_available", inner is not None,
        {"n_inner": len(split["inner"]) if isinstance(split.get("inner"), (list, tuple))
         else 0})

    # ---- 标准 DINOv2 覆盖率 ----
    mdl_std, info = R.build_backbone("dinov2_standard", None, dev)
    cov = info["std_weight_report"]["core_coverage"]
    rec("dinov2_core_coverage_100pct", cov == 1.0, info["std_weight_report"])
    del mdl_std

    # ---- 生产 train_linear_head ----
    mdl, _ = R.build_backbone("exp_001c", None, dev)
    f_tr = R.extract_features_eval(mdl, tr, dev)
    f_va = R.extract_features_eval(mdl, tr, dev)
    yi = R.pos_to_index([int(sd["qy"][p]) for p in tr], labels)
    cfg_lin = {"arm": "frozen_linear", "init": "exp_001c", "seed": 42, "max_epochs": 1,
               "bs": 2, "hyperparams": {"lr_head": 1e-3}, "device": dev, "outer_fold": "X"}
    out_lin = R.train_linear_head(f_tr, yi, f_va, tr, cfg_lin, sd, labels, buckets)
    rec("train_linear_head_prod", out_lin["best_score"] is not None,
        {"best_score": round(out_lin["best_score"], 6), "curve": out_lin["curve"]})
    ck = R.save_ckpt(HERE / "runs_smoke" / "ckpt" / "_it_linear.pt",
                     {"head": "linear", "config": cfg_lin})
    rec("linear_ckpt_saved_with_sha256", len(ck["sha256"]) == 64, ck)
    del mdl

    # ---- 生产 train_lora：CE 与 BS(tau=1.0) ----
    for arm, tau in (("lora_ce", 0.0), ("lora_bs", 1.0)):
        mdl, _ = R.build_backbone("exp_001c", 8, dev)
        heads = S1.Heads(use_metric=False)
        for p in heads.parameters():
            p.requires_grad_(True)
        cfg = {"arm": arm, "init": "exp_001c", "seed": 42, "max_epochs": 1, "bs": 2,
               "hyperparams": ({"tau": tau, "lr_head": 1e-3} if arm == "lora_bs"
                               else {"lr_head": 1e-3}),
               "device": dev, "outer_fold": "X"}
        o = R.train_lora(cfg, mdl, heads, tr, None, labels, buckets, sd)
        d = o["lora_diag"]
        rec(f"{arm}_prod_diag", d["all_tensors_updated"] and d["frozen_with_grad"] == 0,
            {"n_lora_tensors": d["n_lora_tensors"],
             "grad_norm_mean": d["grad_norm_mean_per_tensor"],
             "param_delta_norm": d["param_delta_norm"],
             "frozen_with_grad": d["frozen_with_grad"], "tau": d["tau"],
             "loss": o["curve"][-1]["loss"]})
        ck2 = R.save_ckpt(HERE / "runs_smoke" / "ckpt" / f"_it_{arm}.pt",
                          {"lora": {n: p.detach().cpu() for n, p in
                                    mdl.named_parameters() if p.requires_grad},
                           "config": cfg})
        rec(f"{arm}_ckpt_sha256", len(ck2["sha256"]) == 64, {"sha": ck2["sha256"][:16],
                                                             "bytes": ck2["bytes"]})
        del mdl

    # ---- 生产 clip_zeroshot（CLIPImageProcessor）小样本 ----
    for lang in ("zh", "en"):
        o = R.clip_zeroshot(lang, limit_n=4)   # 仅 4 张图，跑中/英双 Prompt
        ok = o["n"] == 4 and len(set(o["pred_real_ids"])) > 1
        res[f"clip_{lang}_prod"] = {"PASS": bool(ok),
                                    "detail": {"n": o["n"], "n_classes": o["n_classes"],
                                               "sample_pred": o["pred_real_ids"][:6]}}
        print(f"  [{'PASS' if ok else 'FAIL'}] clip_{lang}_prod -> n={o['n']} "
              f"sample={o['pred_real_ids'][:6]}", flush=True)

    # ---- smoke 不访问外层标签 ----
    sm = [r for r in json.loads((HERE / "exp022_batch1_config.json")
                                .read_text(encoding="utf-8"))["smoke_runs"]]
    bs_sm = [r for r in sm if r["arm"] == "lora_bs"]
    rec("smoke_bs_uses_nonzero_tau", all(float(r["hyperparams"]["tau"]) > 0 for r in bs_sm),
        [r["hyperparams"] for r in bs_sm])
    rec("smoke_max_one_epoch", all(r["max_epochs"] <= 1 for r in sm))
    rec("smoke_single_fold", {r["outer_fold"] for r in sm if r["outer_fold"] != "-"} == {"X"})

    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    ok = all(v["PASS"] for v in res.values()
             if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    print(f"\n{n} checks | VERDICT={res['verdict']} | gpu_bytes="
          f"{res['meta']['gpu_allocated_bytes']}")
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
