"""EXP022 ④ 纯 CPU 真实集成测试（`CUDA_VISIBLE_DEVICES=""`，零 CUDA 调用）。

覆盖 5 条路径的真实模型构建 + 极小 batch 前反向 + CLIP 双塔双 Prompt。
断言：权重 fail-closed、LoRA 挂载/参数量/冻结无梯度、patch-mean 维度无二次 norm、
Linear/LoRA+CE/LoRA+BS 梯度非零有限、CLIP 中英 logits 分离、GPU 字节为 0。
输出 `exp022_integration_cpu.json`（日志走 stdout 重定向）。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import exp022_runner as R

HERE = Path(__file__).resolve().parent
E20 = R.E20
OUT = HERE / "exp022_integration_cpu.json"
res: dict = {"meta": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "cuda_available": torch.cuda.is_available(),
                      "device": "cpu", "arch": "exp022_integration_cpu_v1"}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k}"
          + (f" -> {json.dumps(detail, ensure_ascii=False)[:220]}" if detail is not None else ""),
          flush=True)


def main() -> int:
    import stage1_v2 as S1
    t0 = time.time()
    dev = "cpu"

    print("[1] verify_weights fail-closed")
    man = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    try:
        w = R.verify_weights(man, keys=("exp_001c", "dinov2_standard_nonregister"))
        rec("weights_verified", all(v["match"] for v in w.values()),
            {k: v["sha256"][:16] for k, v in w.items()})
    except Exception as e:                                    # noqa: BLE001
        rec("weights_verified", False, f"{type(e).__name__}: {e}")
        return 2

    split = S1.reconstruct_splits(S1.load_split_raw())
    tr = np.asarray(split["outer"]["X"]["train_ids"], dtype=np.int64)[:2]
    va = np.asarray(split["outer"]["X"]["outer_ids"], dtype=np.int64)[:8]
    sd = S1.load_split_raw()
    labels = sd["labels"]
    buckets = S1.frozen_buckets(sd["qy"])
    arr = np.load(S1.IMG_CACHE, mmap_mode="r")

    def batch(pos):
        u8 = torch.from_numpy(np.stack([np.asarray(arr[int(p)], dtype=np.uint8) for p in pos]))
        return S1.to_input(u8, dev)

    # ---------- 路径 3/4：LoRA 骨干（exp_001c）----------
    print("[2] exp_001c + LoRA r=8 构建与挂载断言")
    model, info = R.build_backbone("exp_001c", 8, dev)
    audit = R.assert_lora_mount(model)
    rec("lora_mount", audit["lora_trainable_params"] > 0, audit)
    frozen_no_grad = [n for n, p in model.named_parameters()
                      if not p.requires_grad]
    rec("frozen_layer_count", len(frozen_no_grad) > 100, {"n_frozen": len(frozen_no_grad)})

    print("[3] patch-mean 维度 + 无二次 norm")
    x = batch(tr)
    with torch.no_grad():
        out = model(x, return_patches=True)
        pm = out["patches"].mean(1)
    rec("patch_mean_shape", tuple(pm.shape) == (2, 768), {"shape": list(pm.shape)})
    n0 = float(pm.norm(dim=-1).mean())
    rec("patch_mean_not_unit_norm", abs(n0 - 1.0) > 0.05,
        {"mean_l2_norm": round(n0, 4), "note": "若被二次 L2 norm 则≈1.0"})

    heads = S1.Heads(use_metric=False)
    for prm in heads.parameters():
        prm.requires_grad_(True)
    yi = torch.as_tensor(R.pos_to_index([int(sd["qy"][p]) for p in tr], labels))

    def feats_with_grad(pos):
        """**不带 no_grad** 的前向，保证 LoRA 参数能拿到梯度。"""
        return model(batch(pos), return_patches=True)["patches"].mean(1)

    # ---------- 路径 3：LoRA + CE ----------
    print("[4] LoRA + CE  bs=2 前向 + 1 步反传")
    model.train()
    pm_tr = feats_with_grad(tr)
    logits = heads(pm_tr.float())[0].float()
    loss = torch.nn.functional.cross_entropy(logits, yi)
    model.zero_grad(set_to_none=True)
    heads.zero_grad(set_to_none=True)
    loss.backward()
    g_lora = [p.grad for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
    g_frozen = [p.grad for n, p in model.named_parameters()
                if (not p.requires_grad) and p.grad is not None]
    # LoRA 的 up 投影零初始化 ⇒ 第一步 down 投影梯度必为 0（数学必然）。
    # 判据：全部梯度有限 + 至少一项非零；再走 1 步后要求四项全非零。
    sums0 = [float(g.abs().sum()) for g in g_lora]
    rec("lora_ce_grad_finite_and_partial_nonzero",
        len(g_lora) > 0 and all(torch.isfinite(g).all() for g in g_lora)
        and any(v > 0 for v in sums0),
        {"n_grad_tensors": len(g_lora), "per_tensor_abs_sum": [round(v, 8) for v in sums0],
         "loss": round(float(loss), 6),
         "note": "第一步 down(A) 梯度为 0 属 B=0 初始化的数学必然"})
    opt1 = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    opt1.step()
    model.zero_grad(set_to_none=True)
    heads.zero_grad(set_to_none=True)
    l2 = torch.nn.functional.cross_entropy(heads(feats_with_grad(tr).float())[0].float(), yi)
    l2.backward()
    g2 = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    sums1 = [float(g.abs().sum()) for g in g2]
    rec("lora_ce_grad_after_one_step_all_nonzero",
        len(sums1) == 4 and all(v > 0 for v in sums1),
        {"per_tensor_abs_sum": [round(v, 10) for v in sums1]})
    rec("lora_ce_frozen_no_grad", len(g_frozen) == 0, {"n_frozen_grads": len(g_frozen)})

    # ---------- 路径 4：LoRA + Balanced Softmax ----------
    print("[5] LoRA + BS  bs=2 前向 + 1 步反传")
    prior = R.fold_prior_log([int(sd["qy"][p]) for p in np.asarray(
        split["outer"]["X"]["train_ids"])[:512]], labels)
    model.zero_grad(set_to_none=True)
    heads.zero_grad(set_to_none=True)
    logits2 = heads(feats_with_grad(tr).float())[0].float()
    loss_bs = torch.nn.functional.cross_entropy(R.bsm_logits(logits2, prior, 1.0), yi)
    model.zero_grad(set_to_none=True)
    heads.zero_grad(set_to_none=True)
    loss_bs.backward()
    g_lora2 = [p.grad for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
    sums_bs = [float(g.abs().sum()) for g in g_lora2]
    rec("lora_bs_grad_finite_and_partial_nonzero",
        len(g_lora2) > 0 and all(torch.isfinite(g).all() for g in g_lora2)
        and any(v > 0 for v in sums_bs),
        {"n_grad_tensors": len(g_lora2), "per_tensor_abs_sum": [round(v, 10) for v in sums_bs],
         "loss_bs": round(float(loss_bs), 6)})
    rec("bs_differs_from_ce", abs(float(loss_bs) - float(loss)) > 1e-6,
        {"ce": round(float(loss), 6), "bs_tau1": round(float(loss_bs), 6)})
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---------- 路径 1/2：Frozen + 可训练 Linear Head ----------
    print("[6] 标准 DINOv2 / exp_001c  Frozen + Linear(768,118)+CE")
    for init in ("dinov2_standard", "exp_001c"):
        mdl, _ = R.build_backbone(init, None, dev)
        with torch.no_grad():
            o = mdl(batch(tr), return_patches=True)
            f = o["patches"].mean(1)
        head = torch.nn.Linear(f.shape[1], len(labels))
        yv = torch.as_tensor(R.pos_to_index([int(sd["qy"][p]) for p in tr], labels))
        l = torch.nn.functional.cross_entropy(head(f.float()), yv)
        l.backward()
        gl = [p.grad for p in head.parameters()]
        rec(f"frozen_linear_{init}", all(g is not None and torch.isfinite(g).all()
                                         and float(g.abs().sum()) > 0 for g in gl),
            {"loss": round(float(l), 6), "head_params": sum(p.numel() for p in head.parameters())})
        del mdl

    # ---------- 路径 5：CLIP Zero-Shot（transformers，双 Prompt）----------
    print("[7] transformers CLIP 双塔：中/英 Prompt 独立前向")
    from transformers import CLIPModel, CLIPTokenizerFast
    snap = json.loads((HERE / "clip_pull_meta.json").read_text(encoding="utf-8"))["local_path"]
    pr = json.loads((HERE / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    cm = CLIPModel.from_pretrained(snap, local_files_only=True).eval()
    tok = CLIPTokenizerFast.from_pretrained(snap, local_files_only=True)
    px = batch(va)
    with torch.no_grad():
        ii = cm.get_image_features(pixel_values=px)
        ii = ii / ii.norm(dim=-1, keepdim=True)
        outs = {}
        for lang, key in (("zh", "prompt_zh"), ("en", "prompt_en")):
            t = tok([c[key] for c in pr["classes"]], padding=True, return_tensors="pt")
            tf = cm.get_text_features(**t)
            tf = tf / tf.norm(dim=-1, keepdim=True)
            lg = ii @ tf.T
            outs[lang] = {"shape": list(lg.shape),
                          "finite": bool(torch.isfinite(lg).all()),
                          "argmax": lg.argmax(1).tolist()[:4],
                          "top1_margin_mean": round(float(
                              (lg.topk(2, dim=1).values[:, 0]
                               - lg.topk(2, dim=1).values[:, 1]).mean()), 6)}
    rec("clip_zh_valid", outs["zh"]["finite"] and outs["zh"]["shape"] == [len(va), 118], outs["zh"])
    rec("clip_en_valid", outs["en"]["finite"] and outs["en"]["shape"] == [len(va), 118], outs["en"])
    rec("clip_zh_en_independent",
        outs["zh"]["argmax"] != outs["en"]["argmax"]
        or abs(outs["zh"]["top1_margin_mean"] - outs["en"]["top1_margin_mean"]) > 1e-9,
        {"zh_argmax": outs["zh"]["argmax"], "en_argmax": outs["en"]["argmax"]})
    rec("clip_real_class_ids",
        all(0 <= c < 118 for c in outs["zh"]["argmax"] + outs["en"]["argmax"]))

    res["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    ok = all(v["PASS"] for v in res.values() if isinstance(v, dict) and "PASS" in v
             and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    print(f"\n{n} checks | VERDICT={res['verdict']} | "
          f"gpu_bytes={res['meta']['gpu_allocated_bytes']} | {res['meta']['elapsed_sec']}s")
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
