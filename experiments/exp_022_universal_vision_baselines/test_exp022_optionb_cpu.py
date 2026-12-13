"""EXP022 Option B（`E3-SupCon`）纯 CPU 合成数据单测 —— **不加载任何真实数据/权重**。

红线：`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=4`、`torch.cuda.is_available() is False`；
仅用合成张量与随机索引；输出 JSON 供审计归档。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import torch.nn.functional as F                                   # noqa: E402

import exp022_runner as R                                         # noqa: E402
import exp022_optionb_runner as OB                                # noqa: E402

OUT = HERE / "exp022_optionb_cpu_unit_tests.json"
res: dict = {"meta": {"arch": "exp022_optionb_cpu_unit_tests_v1",
                      "CUDA_VISIBLE_DEVICES": __import__("os").environ.get(
                          "CUDA_VISIBLE_DEVICES", "<unset>"),
                      "cuda_available": None, "gpu_allocated_bytes": None}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:260]}", flush=True)


# --------------------------------------------------------------------------- #
# 1) 两路视图增强独立性（方案 B 像素空间，两个独立 generator）
# --------------------------------------------------------------------------- #
def test_two_view_augmentation_independent():
    u8 = np.random.default_rng(0).integers(0, 256, size=(4, 3, 64, 64), dtype=np.uint8)
    g1 = R.make_generator(1234, "cpu")
    g2 = R.make_generator(5678, "cpu")
    v1 = OB._view_inputs(np.arange(4), "cpu", g1)
    # 重放同种子 ⇒ 逐位一致
    v1b = OB._view_inputs(np.arange(4), "cpu", R.make_generator(1234, "cpu"))
    v2 = OB._view_inputs(np.arange(4), "cpu", g2)
    same_seed_equal = bool(torch.equal(v1, v1b))
    diff = float((v1 - v2).abs().max())
    rec("two_view_augmentation_independent",
        same_seed_equal and diff > 1e-6,
        {"same_seed_bitwise_equal": same_seed_equal, "diff_seed_max_abs_diff": diff,
         "shape": list(v1.shape), "impl": "exp022_pixel_augment.pixel_augment"})
    del u8


# --------------------------------------------------------------------------- #
# 2) SupCon 无正样本 batch：数值稳定（零值、无 NaN/Inf）且可反传
# --------------------------------------------------------------------------- #
def test_supcon_no_positive_batch():
    torch.manual_seed(0)
    n, d = 8, 128
    z = F.normalize(torch.randn(n, d), dim=-1).requires_grad_(True)
    y = torch.arange(n)                       # 全不同类 ⇒ 无正样本
    g = torch.arange(n) + 100                 # group 也全不同
    loss, diag = OB.l_supcon(z, y, g, 0.07)
    loss.backward()
    finite = bool(torch.isfinite(loss)) and bool(torch.isfinite(z.grad).all())
    rec("supcon_no_positive_batch_is_finite",
        finite and float(loss.detach()) == 0.0 and diag["no_pos_batch"] == 1.0,
        {"loss": float(loss.detach()), "finite": finite,
         "grad_finite": bool(torch.isfinite(z.grad).all()), "diag": diag})


# --------------------------------------------------------------------------- #
# 3) SupCon 与参考实现（逐元素闭式）一致
# --------------------------------------------------------------------------- #
def test_supcon_matches_reference():
    torch.manual_seed(1)
    z = F.normalize(torch.randn(4, 8), dim=-1)
    y = torch.tensor([0, 0, 1, 1])
    g = torch.tensor([10, 20, 10, 20])        # 同类不同 group ⇒ 两对正样本
    tau = 0.07
    loss, diag = OB.l_supcon(z, y, g, tau)
    sim = (z @ z.t()) / tau
    same_y = y[:, None] == y[None, :]
    same_g = g[:, None] == g[None, :]
    eye = torch.eye(4, dtype=torch.bool)
    pos = same_y & (~same_g) & (~eye)
    neg = (~same_y) & (~same_g) & (~eye)
    valid = pos | neg
    logp = F.log_softmax(sim.masked_fill(~valid, -1e4), dim=-1)
    npos = pos.sum(1)
    has = npos > 0
    ref = -((logp * pos).sum(1) / npos.clamp_min(1))[has].mean()
    rec("supcon_matches_reference_formula",
        abs(float(loss) - float(ref)) < 1e-6 and int(diag["n_pos_pairs"]) == 4,
        {"loss": round(float(loss), 8), "reference": round(float(ref), 8),
         "abs_diff": abs(float(loss) - float(ref)), "n_pos_pairs": int(diag["n_pos_pairs"])})


# --------------------------------------------------------------------------- #
# 4) tau = 0 ⇒ 主损失严格退化为 CE
# --------------------------------------------------------------------------- #
def test_tau0_main_is_pure_ce():
    torch.manual_seed(2)
    logits = torch.randn(6, 5)
    y = torch.tensor([0, 1, 2, 3, 4, 0])
    prior = torch.log(torch.arange(1.0, 6.0))
    l0 = OB.l_bs_ob(logits, y, prior, 0.0)
    ce = F.cross_entropy(logits, y)
    l1 = OB.l_bs_ob(logits, y, prior, 1.0)
    rec("tau0_main_equals_pure_ce",
        bool(torch.equal(l0, ce)) and abs(float(l1) - float(ce)) > 1e-6,
        {"tau0": round(float(l0), 8), "ce": round(float(ce), 8),
         "tau1_differs": round(float(l1), 8), "bitwise_equal": bool(torch.equal(l0, ce))})


# --------------------------------------------------------------------------- #
# 5) 合成训练支架：λ=0 严格退化为纯 BS；λ=1 时 l_aux 参与且梯度流向投影头
# --------------------------------------------------------------------------- #
class _TinyBackbone(torch.nn.Module):
    """12 个 block 的最小替身（末 block 具 `attn.qkv` / `attn.proj`，供 peft 挂 LoRA）。"""

    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.stem = torch.nn.Linear(dim, dim)
        blocks = []
        for i in range(12):
            blk = torch.nn.Module()
            if i == 11:
                attn = torch.nn.Module()
                attn.qkv = torch.nn.Linear(dim, dim)
                attn.proj = torch.nn.Linear(dim, dim)
                blk.attn = attn
            blocks.append(blk)
        self.blocks = torch.nn.ModuleList(blocks)

    def forward(self, x, return_patches: bool = True):
        h = self.stem(x)
        for i, blk in enumerate(self.blocks):
            if i == 11:
                h = blk.attn.proj(torch.tanh(blk.attn.qkv(h))) + h
        return {"patches": h.unsqueeze(1)}                          # patch-mean ⇒ h


def _harness(lam: float, use_lora: bool, n_pos: int = 64, dim: int = 768, seed: int = 7):
    torch.manual_seed(seed)
    bb = _TinyBackbone(dim)
    mount = None
    if use_lora:
        try:
            from peft import LoraConfig, inject_adapter_in_model
            cfgp = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                              target_modules=["qkv", "proj"], bias="none")
            bb = inject_adapter_in_model(cfgp, bb)
            mount = {"n_trainable": sum(1 for p in bb.parameters() if p.requires_grad)}
        except Exception as e:                                       # noqa: BLE001
            return None, None, {"peft_error": f"{type(e).__name__}: {e}"}
    emb = torch.nn.Embedding(n_pos, dim)
    rng = np.random.default_rng(seed)
    qy = np.repeat(np.arange(4), n_pos // 4)                        # 4 类
    qsrc = np.array(["s0", "s1"] * (n_pos // 2))
    qgrp = rng.integers(0, 1000, size=n_pos)                        # group 独立
    sd = {"qy": qy, "qgrp": qgrp, "qsrc": qsrc}
    labels = list(range(118))

    def feature_fn(pa, pb, ga, gb):
        xa = emb(torch.as_tensor(np.asarray(pa), dtype=torch.long))
        fa = bb(xa)["patches"].mean(1)
        if pb is None or len(pb) == 0:
            return fa, None
        xb = emb(torch.as_tensor(np.asarray(pb), dtype=torch.long))
        fb = bb(xb)["patches"].mean(1)
        return fa, fb

    import stage1_v2 as S1
    heads = S1.Heads(use_metric=True)
    cfg = {"arm": "e3_supcon", "init": "exp_001c", "seed": 7, "device": "cpu", "bs": 16,
           "max_epochs": 1, "patience": 3, "min_delta": 1e-3, "augment": False,
           "lam": float(lam), "tau_sim": 0.07,
           "hyperparams": {"lr_head": 1e-3, "tau": 1.0},
           "outer_guard": None}
    return (bb, emb, heads, sd, cfg, feature_fn, mount)


def test_lambda0_degenerates_to_pure_bs():
    bb, emb, heads, sd, cfg, ff, mount = _harness(lam=0.0, use_lora=False)
    out = OB.train_supcon(cfg, bb, heads, np.arange(len(sd["qy"])), None, list(range(118)),
                          {}, sd, feature_fn=ff)
    c = out["curve"][0]
    rec("lambda0_degenerates_to_pure_bs",
        abs(c["loss"] - c["l_main"]) < 1e-12 and c["l_aux"] > 0,
        {"loss": c["loss"], "l_main": c["l_main"], "l_aux": c["l_aux"],
         "lambda": 0.0, "note": "λ=0 时总损失与主损失逐位相同（l_aux 仍计算但不加权）"})


def test_lambda1_aux_contributes():
    bb, emb, heads, sd, cfg, ff, mount = _harness(lam=1.0, use_lora=False)
    out = OB.train_supcon(cfg, bb, heads, np.arange(len(sd["qy"])), None, list(range(118)),
                          {}, sd, feature_fn=ff)
    c = out["curve"][0]
    rec("lambda1_aux_contributes_to_total",
        abs(c["loss"] - (c["l_main"] + c["l_aux"])) < 1e-6 and c["l_aux"] > 0
        and out["lora_diag"]["n_aux_batches"] > 0,
        {"loss": c["loss"], "l_main": c["l_main"], "l_aux": c["l_aux"],
         "sum_ok": abs(c["loss"] - (c["l_main"] + c["l_aux"])) < 1e-6,
         "n_aux_batches": out["lora_diag"]["n_aux_batches"]})


def test_lora_and_metric_head_grads():
    bb, emb, heads, sd, cfg, ff, mount = _harness(lam=1.0, use_lora=True)
    if bb is None:
        rec("lora_and_metric_head_grads_positive", False, mount)
        return
    out = OB.train_supcon(cfg, bb, heads, np.arange(len(sd["qy"])), None, list(range(118)),
                          {}, sd, feature_fn=ff)
    d = out["lora_diag"]
    lora_grads = d["grad_norm_mean_per_tensor"]
    head_grads = d["head_grad_norm_mean"]
    metric = {k: v for k, v in head_grads.items() if k.startswith("metric")}
    cls = {k: v for k, v in head_grads.items() if k.startswith("cls")}
    rec("lora_and_metric_head_grads_positive",
        len(lora_grads) >= 4 and all(v > 0 for v in lora_grads.values())
        and metric and all(v > 0 for v in metric.values())
        and cls and all(v > 0 for v in cls.values())
        and d["frozen_with_grad"] == 0 and d["all_tensors_updated"] is True
        and len(d["param_delta_norm"]) == len(lora_grads),
        {"n_lora_tensors": len(lora_grads),
         "lora_grads": {k.split(".")[-3]: round(v, 6) for k, v in lora_grads.items()},
         "metric_head_grads": {k: round(v, 6) for k, v in metric.items()},
         "cls_head_grads": {k: round(v, 6) for k, v in cls.items()},
         "frozen_with_grad": d["frozen_with_grad"],
         "param_delta_all_positive": all(v > 0 for v in d["param_delta_norm"].values())})


# --------------------------------------------------------------------------- #
# 6) bsm_logits 的模拟 CUDA 张量绕过（沿用 Batch 1 的回归护栏）
# --------------------------------------------------------------------------- #
def test_bsm_logits_cuda_like_tensor():
    class _NumpyHostile(torch.Tensor):
        def __array__(self, *a, **k):
            raise TypeError("can't convert cuda:0 device type tensor to numpy.")

    prior = [0.0, 1.0, 2.0]
    hostile = torch.Tensor._make_subclass(_NumpyHostile, torch.tensor(prior, dtype=torch.float32))
    logits = torch.zeros(2, 3)
    raises = False
    try:
        np.asarray(hostile)
    except TypeError:
        raises = True
    out = OB.l_bs_ob(logits, torch.tensor([0, 1]), hostile, 1.0)
    ref = OB.l_bs_ob(logits, torch.tensor([0, 1]), prior, 1.0)
    rec("bsm_logits_bypasses_numpy_on_mock_cuda_tensor",
        raises and abs(float(out) - float(ref)) < 1e-7,
        {"numpy_path_raises": raises, "loss_mock": round(float(out), 8),
         "loss_list": round(float(ref), 8)})


# --------------------------------------------------------------------------- #
# 7) 300-run dry-run 枚举与预算
# --------------------------------------------------------------------------- #
def test_dryrun_300_runs():
    runs = OB.enumerate_runs_ob()
    bud = OB.budget_of_ob(runs)
    inner = [r for r in runs if r["stage"] == "inner"]
    outer = [r for r in runs if r["stage"] == "outer"]
    combos = {json.dumps(r["hyperparams"], sort_keys=True) for r in inner}
    rec("dryrun_300_runs_288_inner_12_outer",
        len(runs) == 300 and len(inner) == 288 and len(outer) == 12 and len(combos) == 8
        and abs(bud["total_hours"] - 11.17) <= 6e-3,
        {"n_runs": len(runs), "inner": len(inner), "outer": len(outer),
         "hyper_combos": len(combos), "total_hours": bud["total_hours"],
         "budget": {k: bud[k] for k in ("total_minutes", "per_min_minutes")}})


# --------------------------------------------------------------------------- #
# 8) 输出目录隔离 / 12 元恢复键 / Fail-Closed 选参
# --------------------------------------------------------------------------- #
def test_output_dir_and_resume_key_and_selection():
    dirs = OB.ob_dirs()
    isolated = str(dirs["root"]).endswith("runs_optionb") and "runs_batch1" not in str(dirs["root"])
    blocked = False
    try:
        OB.ob_dirs(HERE / "runs_batch1")
    except OB.OptionBError:
        blocked = True
    rec("output_dir_isolated_to_runs_optionb", isolated and blocked,
        {"root": str(dirs["root"]), "batch1_rejected": blocked})

    r = {"stage": "inner", "arm": "e3_supcon", "init": "exp_001c", "seed": 42,
         "outer_fold": "X", "inner_round": 0, "hyperparams": {"lr_head": 1e-3, "tau": 1.0},
         "max_epochs": 8, "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION,
         "device": "cuda:0", "is_cpu_ci_micro": False}
    k = R.resume_key(r)
    rec("resume_key_12_items_with_device",
        len(k) == 12 and k[-2] == "cuda:0" and k[-1] is False,
        {"len": len(k), "device_in_key": k[-2], "micro_in_key": k[-1]})

    fail_closed = False
    try:
        R.select_inner_params([], "e3_supcon", 42, "exp_001c", "X")
    except R.InnerSelectionError:
        fail_closed = True
    rec("selection_fail_closed_without_inner_records", fail_closed,
        {"raised_InnerSelectionError": fail_closed})


def main() -> int:
    print("=== EXP022 Option B（E3-SupCon）纯 CPU 合成数据单测 ===", flush=True)
    torch.set_num_threads(4)
    res["meta"]["cuda_available"] = bool(torch.cuda.is_available())
    assert torch.cuda.is_available() is False, "本轮红线：必须纯 CPU（CUDA_VISIBLE_DEVICES=''）"
    test_two_view_augmentation_independent()
    test_supcon_no_positive_batch()
    test_supcon_matches_reference()
    test_tau0_main_is_pure_ce()
    test_lambda0_degenerates_to_pure_bs()
    test_lambda1_aux_contributes()
    test_lora_and_metric_head_grads()
    test_bsm_logits_cuda_like_tensor()
    test_dryrun_300_runs()
    test_output_dir_and_resume_key_and_selection()
    res["meta"]["gpu_allocated_bytes"] = (int(torch.cuda.memory_allocated())
                                          if torch.cuda.is_available() else 0)
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    res["verdict"] = "PASS" if nok == n and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | "
          f"gpu_bytes={res['meta']['gpu_allocated_bytes']}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:300])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
