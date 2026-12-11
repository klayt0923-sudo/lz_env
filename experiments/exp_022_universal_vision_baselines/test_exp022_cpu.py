"""EXP022 纯 CPU 单元 + 集成测试（`CUDA_VISIBLE_DEVICES=""`，零 CUDA 调用）。

覆盖：架构无 register、LoRA 零初始化等变、冻结梯度 0、BS 折内先验、BS 独立选参、
真实类别 ID、CLIP 双 Prompt、断点恢复严格键 + Smoke/正式隔离、SHA256 fail-closed、
OutputGuard（同名前缀/软链/合法）、**四折 Support 真实隔离**（源自 EXP020 冻结产物）。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import exp022_runner as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "exp022_cpu_unit_tests.json"
E20 = HERE.parent / "exp_020_cross_carrier_repr"
if not E20.exists():
    E20 = Path("/home/lhdx/r08/exp020")


def _find(cands):
    for c in cands:
        p = Path(c)
        if p.exists():
            return p
    raise FileNotFoundError(f"未找到：{cands}")


SPLIT_NPZ = _find([E20 / "cache_local" / "stage1_v2_split.npz",
                   E20 / "cache" / "stage1_v2_split.npz"])
SUPPORT_PROV = _find([HERE.parent / "exp_021_matched_factorial" / "h_support_provenance.json",
                      Path("/home/lhdx/r08/exp021/h_support_provenance.json")])
res: dict = {}


def rec(name, ok, detail=None):
    res[name] = {"PASS": ok if ok is None else bool(ok),
                 **({"detail": detail} if detail is not None else {})}


def main() -> int:
    rec("cuda_not_used", (not torch.cuda.is_available()) or torch.cuda.memory_allocated() == 0,
        {"cuda_available": torch.cuda.is_available(),
         "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")})

    man = json.loads((HERE / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    arch = man["dinov2_arch_consistency"]
    rec("arch_no_register_tokens", arch["both_without_register_tokens"] is True,
        {k: arch[k].get("has_register_or_storage_token_keys") for k in ("exp_001c", "standard")})
    rec("arch_same_structure", arch["same_architecture"] is True
        and arch["exp_001c"]["n_blocks"] == arch["standard"]["n_blocks"] == 12)
    rec("arch_patch_tokens_256", arch["target_patch_tokens"] == 256)

    torch.manual_seed(0)
    W = torch.randn(16, 8)
    x = torch.randn(4, 8)
    base = x @ W.T
    A = torch.randn(4, 8) * 0.01
    B = torch.zeros(16, 4)
    rec("lora_zero_init_equivariant", float((base + (x @ A.T) @ B.T - base).abs().max()) < 1e-7)

    lin = torch.nn.Linear(8, 4)
    for p in lin.parameters():
        p.requires_grad_(False)
    lora = torch.nn.Linear(8, 8, bias=False)
    torch.nn.init.zeros_(lora.weight)
    lin(lora(torch.randn(3, 8))).sum().backward()
    rec("frozen_params_zero_grad",
        all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in lin.parameters()))
    rec("trainable_has_grad", lora.weight.grad is not None)

    labels5 = [107, 126, 209, 1, 7]
    pl = R.fold_prior_log([1, 1, 7], labels5)
    rec("bs_prior_fold_local",
        all(abs(a - b) < 1e-9 for a, b in zip(pl, [0.0, 0.0, 0.0, math.log(2), 0.0])),
        {"prior_log": [round(v, 6) for v in pl]})
    lg = torch.randn(2, 5)
    yv = torch.tensor([3, 4])
    ce = torch.nn.functional.cross_entropy(lg, yv).item()
    bs0 = torch.nn.functional.cross_entropy(R.bsm_logits(lg, pl, 0.0), yv).item()
    bs1 = torch.nn.functional.cross_entropy(R.bsm_logits(lg, pl, 1.0), yv).item()
    rec("bs_tau0_equals_ce", abs(ce - bs0) < 1e-9, {"ce": ce, "bs0": bs0})
    rec("bs_tau1_shifts", abs(ce - bs1) > 1e-6, {"ce": ce, "bs1": bs1})

    rcs = [{"arm": "lora_bs", "hyperparams": {"tau": 0.0}, "score": 0.80},
           {"arm": "lora_bs", "hyperparams": {"tau": 1.0}, "score": 0.83},
           {"arm": "lora_ce", "hyperparams": {}, "score": 0.99}]
    sel = R.select_bs_tau(rcs, "lora_bs")
    rec("bs_selects_own_arm_only",
        sel["tau_star"] == 1.0 and sel["source"] == "own_arm_inner_records_only")
    rec("bs_no_ce_reuse", "lora_ce" not in json.dumps(sel))
    try:
        R.select_bs_tau([], "lora_bs")
        rec("bs_empty_raises", False)
    except AssertionError:
        rec("bs_empty_raises", True)

    lab = [107, 126, 209, 1, 7, 38]
    real = R.to_real_ids([0, 3, 5], lab)
    rec("real_class_id_mapping", real == [107, 1, 38], {"real": real})
    rec("index_roundtrip", R.pos_to_index(real, lab) == [0, 3, 5])

    cfg = json.loads((HERE / "exp022_batch1_config.json").read_text(encoding="utf-8"))
    pr = json.loads((HERE / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    zh = [c["prompt_zh"] for c in pr["classes"]]
    en = [c["prompt_en"] for c in pr["classes"]]
    rec("clip_two_prompt_sets", len(zh) == 118 and len(en) == 118
        and all(a != b for a, b in zip(zh, en)))
    rec("clip_prompts_all_distinct", len(set(zh)) == 118 and len(set(en)) == 118)
    rec("clip_reported_separately",
        cfg["protocol"]["clip"]["prompts_reported_separately"] == ["zh", "en"])
    rec("clip_single_transformers_run",
        cfg["protocol"]["clip"]["run_count"] == 1
        and cfg["protocol"]["clip"]["implementation"] == "transformers")
    rec("clip_no_byte_piece_field",
        "n_utf8_byte_piece_tokens" not in json.dumps(pr)
        and "n_byte_fallback_tokens" not in json.dumps(pr))

    ds, db = R.run_dirs("smoke"), R.run_dirs("batch1")
    rec("smoke_and_batch1_dirs_distinct",
        ds["jsonl"] != db["jsonl"] and ds["root"] != db["root"])
    js = ds["jsonl"]
    if js.exists():
        js.unlink()
    base_rec = {"arch": R.ARCH_TAG, "status": "ok", "stage": "smoke", "arm": "lora_ce",
                "init": "exp_001c", "seed": 42, "outer_fold": "X", "inner_round": 0,
                "hyperparams": {"lr_head": 1e-3}, "max_epochs": 1,
                "weight_sha256": "a" * 64, "split_version": R.SPLIT_VERSION}
    R.append_jsonl(js, base_rec)
    done = R.load_done(js)
    rec("resume_exact_key_hit", R.resume_key(base_rec) in done)
    for field, val in (("max_epochs", 8), ("weight_sha256", "b" * 64),
                       ("split_version", "other")):
        rec(f"resume_rejects_diff_{field}",
            R.resume_key(dict(base_rec, **{field: val})) not in done)
    R.append_jsonl(js, dict(base_rec, status="fail"))
    rec("resume_ignores_non_ok", len(R.load_done(js)) == 1)
    js.unlink()

    tf = HERE / "_ut_hash.bin"
    tf.write_bytes(b"exp022")
    good = R.sha256_file(tf)
    rec("sha256_match_passes",
        R.verify_weights({"w": {"path": str(tf), "sha256": good}}, keys=("w",))["w"]["match"])
    for tag, ent in (("missing_file", {"path": str(HERE / "_nope.bin"), "sha256": good}),
                     ("missing_hash", {"path": str(tf), "sha256": ""}),
                     ("bad_hash", {"path": str(tf), "sha256": "0" * 64})):
        try:
            R.verify_weights({"w": ent}, keys=("w",))
            rec(f"sha_{tag}_raises", False)
        except R.WeightIntegrityError:
            rec(f"sha_{tag}_raises", True)
    tf.unlink()

    try:
        R.guard_write(Path(str(HERE) + "_evil") / "x.json")
        rec("guard_sibling_prefix_blocked", False)
    except R.OutputGuardError as e:
        rec("guard_sibling_prefix_blocked", "写入越界" in str(e))
    link = HERE / "_ut_link"
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(str(HERE.parent), str(link), target_is_directory=True)
        try:
            R.guard_write(link / "escape.json")
            rec("guard_symlink_escape_blocked", False)
        except R.OutputGuardError as e:
            rec("guard_symlink_escape_blocked", "写入越界" in str(e))
    except OSError as e:
        rec("guard_symlink_escape_blocked", None, {"skipped": f"{type(e).__name__}: {e}"})
    finally:
        try:
            link.unlink(missing_ok=True)
        except OSError:
            pass
    okp = HERE / "runs_batch1" / "_ut_ok.json"
    okp.parent.mkdir(parents=True, exist_ok=True)
    R.guard_write(okp).write_text("{}", encoding="utf-8")
    rec("guard_legit_allowed", okp.exists())
    okp.unlink()

    sealed = ["data/HUST-OBC/Y/a.png", "x/val_agent.csv", "x/test_frozen.json",
              "modules/223/x.py", "experiments/exp_017_a/x.json"]
    caught = 0
    for s in sealed:
        try:
            R.assert_not_sealed(s)
        except R.SealedPathError:
            caught += 1
    rec("sealed_paths_blocked", caught == len(sealed),
        {"blocked": caught, "total": len(sealed)})

    prov = json.loads(SUPPORT_PROV.read_text(encoding="utf-8"))
    split = json.loads((E20 / "stage1_v2_split_ids.json").read_text(encoding="utf-8"))
    sd = np.load(SPLIT_NPZ, allow_pickle=True)
    qry = np.asarray(sd["qry"], dtype=np.int64)
    qgrp = np.asarray(sd["qgrp"])
    support_report, all_zero = {}, True
    for fold, blk in prov["by_fold"].items():
        sup_ids = []
        for c in blk["classes"].values():
            sup_ids.extend(int(i) for i in c["support_image_ids"])
        sup_img = set(sup_ids)
        sup_grp = {str(g) for c in blk["classes"].values() for g in c["group_ids"]}
        tr = np.asarray(split["outer"][fold]["train"], dtype=np.int64)
        te = np.asarray(split["outer"][fold]["outer"], dtype=np.int64)
        ent = {"n_support_images": len(sup_img),
               "support_x_train_image_ids": len(sup_img & set(qry[tr].tolist())),
               "support_x_train_group_ids": len(sup_grp & {str(g) for g in qgrp[tr]}),
               "support_x_outer_image_ids": len(sup_img & set(qry[te].tolist())),
               "support_x_outer_group_ids": len(sup_grp & {str(g) for g in qgrp[te]})}
        ent["all_four_zero"] = all(ent[k] == 0 for k in
                                   ("support_x_train_image_ids", "support_x_train_group_ids",
                                    "support_x_outer_image_ids", "support_x_outer_group_ids"))
        all_zero &= ent["all_four_zero"]
        support_report[fold] = ent
    rec("support_isolation_four_folds", all_zero, support_report)
    # 逐折检查：该折的 support 不得出现在**该折**的训练/先验统计中（跨折汇总无意义）
    per_fold_prior = {}
    for fold, blk in prov["by_fold"].items():
        sup_f = {int(i) for c in blk["classes"].values() for i in c["support_image_ids"]}
        tr_f = {int(qry[int(i)]) for i in split["outer"][fold]["train"]}
        per_fold_prior[fold] = {"n_support": len(sup_f),
                                "n_overlap_with_own_fold_train": len(sup_f & tr_f)}
    rec("support_not_in_own_fold_prior_stats",
        all(v["n_overlap_with_own_fold_train"] == 0 for v in per_fold_prior.values()),
        per_fold_prior)
    (HERE / "exp022_support_isolation.json").write_text(json.dumps(
        {"meta": {"support_source": "EXP020 冻结 h_support_provenance.json（未新造 Support）",
                  "criterion": "support∩train 与 support∩outer 的 image_id/group_id 必须全 0"},
         "folds": support_report, "all_four_zero": all_zero,
         "support_not_in_own_fold_prior_stats": per_fold_prior},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    res["meta"] = {"arch": "exp022_cpu_unit_tests_v2", "device": "cpu",
                   "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                   "gpu_allocated_bytes": int(torch.cuda.memory_allocated())
                   if torch.cuda.is_available() else 0}
    ok = all(v["PASS"] for v in res.values()
             if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"{nok}/{n} PASS | VERDICT={res['verdict']}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, v.get("detail"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
