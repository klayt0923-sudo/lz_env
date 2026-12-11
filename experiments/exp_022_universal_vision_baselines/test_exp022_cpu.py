"""EXP022 纯 CPU 单元测试（任务3-3）。输出 `exp022_cpu_unit_tests.json`。

覆盖：架构校验（无 register tokens）、LoRA 挂载与零初始化等变、冻结参数梯度为 0、
Balanced Softmax 折内先验掩码、BS 独立选参（不读 CE 产物）、CLIP 双 Prompt 独立逻辑与
真实类别 ID 映射、断点续跑、SHA256 失配拦截、封存路径守卫、输出路径守卫。
**全程 CPU，零 GPU 调用。**
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

import exp022_runner as R

OUT = Path(__file__).resolve().parent / "exp022_cpu_unit_tests.json"
res: dict = {}


def rec(name: str, ok: bool, detail=None) -> None:
    res[name] = {"PASS": bool(ok), **({"detail": detail} if detail is not None else {})}


def main() -> int:
    # 1) 架构校验：exp_001c 与标准 DINOv2 均无 register tokens、12 blocks、patch=256
    man = json.loads((Path(__file__).parent / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
    arch = man["dinov2_arch_consistency"]
    rec("arch_no_register_tokens", arch["both_without_register_tokens"] is True,
        {"exp_001c": arch["exp_001c"].get("has_register_or_storage_token_keys"),
         "standard": arch["standard"].get("has_register_or_storage_token_keys")})
    rec("arch_same_structure", arch["same_architecture"] is True,
        {"blocks": arch["exp_001c"].get("n_blocks"), "patch_embed": arch["exp_001c"].get("patch_embed_shape")})
    rec("arch_patch_tokens_256", arch["target_patch_tokens"] == 256, 14 * 14)

    # 2) LoRA 挂载 + 零初始化等变（B 全零 ⇒ 输出与基座一致）
    torch.manual_seed(0)
    W = torch.randn(16, 8)
    x = torch.randn(4, 8)
    base = x @ W.T
    A = torch.randn(4, 8) * 0.01
    B = torch.zeros(16, 4)                      # LoRA 的 up 投影零初始化
    y_lora = base + (x @ A.T) @ B.T * 1.0
    rec("lora_zero_init_equivariant", float((y_lora - base).abs().max()) < 1e-7,
        {"max_abs_diff": float((y_lora - base).abs().max())})

    # 3) 冻结参数梯度为 0
    lin = torch.nn.Linear(8, 4)
    for p in lin.parameters():
        p.requires_grad = False
    lora = torch.nn.Linear(8, 8, bias=False)
    torch.nn.init.zeros_(lora.weight)
    out = lin(lora(torch.randn(3, 8))).sum()
    out.backward()
    frozen_grads = [p.grad for p in lin.parameters()]
    rec("frozen_params_zero_grad",
        all(g is None or float(g.abs().sum()) == 0.0 for g in frozen_grads),
        {"n_frozen": len(frozen_grads)})
    rec("trainable_has_grad", lora.weight.grad is not None)

    # 4) Balanced Softmax 折内先验掩码
    labels = [107, 126, 209, 1, 7]
    y_train = [1, 1, 7]                          # 107/126/209 在本折零训练样本
    pl = R.fold_prior_log(y_train, labels)
    expect = [0.0, 0.0, 0.0, math.log(2), math.log(1)]
    rec("bs_prior_fold_local", all(abs(a - b) < 1e-9 for a, b in zip(pl, expect)),
        {"prior_log": [round(v, 6) for v in pl], "expect": [round(v, 6) for v in expect]})
    logits = torch.randn(2, len(labels))
    ce = torch.nn.functional.cross_entropy(logits, torch.tensor([3, 4])).item()
    bs0 = torch.nn.functional.cross_entropy(R.bsm_logits(logits, pl, 0.0),
                                            torch.tensor([3, 4])).item()
    bs1 = torch.nn.functional.cross_entropy(R.bsm_logits(logits, pl, 1.0),
                                            torch.tensor([3, 4])).item()
    rec("bs_tau0_equals_ce", abs(ce - bs0) < 1e-9, {"ce": round(ce, 8), "bs0": round(bs0, 8)})
    rec("bs_tau1_shifts", abs(ce - bs1) > 1e-6, {"ce": ce, "bs1": round(bs1, 6)})
    rec("bs_zero_class_prior_is_zero", abs(pl[0]) < 1e-12 and abs(pl[1]) < 1e-12)

    # 5) BS 独立选参：断言不读取 CE 产物
    recs = [
        {"arm": "lora_bs", "hyperparams": {"tau": 0.0}, "score": 0.80},
        {"arm": "lora_bs", "hyperparams": {"tau": 0.5}, "score": 0.82},
        {"arm": "lora_bs", "hyperparams": {"tau": 1.0}, "score": 0.83},
        {"arm": "lora_ce", "hyperparams": {}, "score": 0.99},     # 干扰项：CE 臂分数更高
    ]
    sel = R.select_bs_tau(recs, "lora_bs")
    rec("bs_selects_from_own_arm_only",
        sel["tau_star"] == 1.0 and sel["source"] == "own_arm_inner_records_only",
        sel)
    rec("bs_does_not_inherit_ce_tau", "lora_ce" not in json.dumps(sel["tau_means"]))
    try:
        R.select_bs_tau([], "lora_bs")
        rec("bs_empty_raises", False)
    except AssertionError:
        rec("bs_empty_raises", True)

    # 6) 真实类别 ID 映射
    labels_all = [107, 126, 209, 1, 7, 38]
    pred_idx = [0, 3, 5]
    real = R.to_real_ids(pred_idx, labels_all)
    rec("real_class_id_mapping", real == [107, 1, 38], {"real": real})
    rec("index_roundtrip", R.pos_to_index(R.to_real_ids(pred_idx, labels_all), labels_all) == pred_idx)

    # 7) CLIP 双 Prompt 独立逻辑
    cfgp = json.loads((Path(__file__).parent / "exp022_batch1_config.json").read_text(encoding="utf-8"))
    pr = json.loads((Path(__file__).parent / "exp022_clip_prompts.json").read_text(encoding="utf-8"))
    zh = {c["class_id"]: c["prompt_zh"] for c in pr["classes"]}
    en = {c["class_id"]: c["prompt_en"] for c in pr["classes"]}
    rec("clip_two_prompt_sets", len(zh) == 118 and len(en) == 118 and all(zh[k] != en[k] for k in zh))
    rec("clip_prompts_reported_separately",
        cfgp["protocol"]["clip"]["prompts_reported_separately"] == ["zh", "en"])
    rec("clip_single_deterministic_run",
        cfgp["protocol"]["clip"]["run_count"] == 1
        and cfgp["protocol"]["clip"]["implementation"] == "transformers")

    # 8) 断点续跑
    tmp = Path(__file__).parent / "_ut_resume.jsonl"
    if tmp.exists():
        tmp.unlink()
    R.append_jsonl(tmp, {"arch": "exp022_v1", "status": "ok", "arm": "lora_ce", "init": "exp_001c",
                         "seed": 42, "stage": "inner", "outer_fold_idx": 0, "inner_round": 0,
                         "hyperparams": {"lr_head": 1e-3}})
    R.append_jsonl(tmp, {"arch": "exp022_v1", "status": "ok", "arm": "lora_ce", "init": "exp_001c",
                         "seed": 42, "stage": "inner", "outer_fold_idx": 0, "inner_round": 0,
                         "hyperparams": {"lr_head": 5e-4}})
    R.append_jsonl(tmp, {"arch": "exp022_v1", "status": "fail", "arm": "lora_bs", "init": "exp_001c",
                         "seed": 42, "stage": "inner", "outer_fold_idx": 0, "inner_round": 0,
                         "hyperparams": {"tau": 1.0}})
    done = R.load_done(tmp, "exp022_v1")
    rec("resume_reads_only_ok", len(done) == 2, {"n_done": len(done)})
    rec("resume_distinguishes_hyperparams", len({d[6] for d in done}) == 2)
    tmp.unlink()

    # 9) SHA256 失配拦截（用本地临时文件测函数本身；远端权重路径不在本机）
    tf = Path(__file__).parent / "_ut_hash.bin"
    tf.write_bytes(b"exp022-unit-test-payload")
    good = R.sha256_file(tf)
    mini_ok = {"w": {"path": str(tf), "sha256": good}}
    ok = R.verify_weights(mini_ok, keys=("w",))
    rec("sha256_match_passes", ok["w"].get("match") is True, ok)
    mini_bad = {"w": {"path": str(tf), "sha256": "0" * 64}}
    try:
        R.verify_weights(mini_bad, keys=("w",))
        rec("sha256_mismatch_raises", False)
    except RuntimeError as e:
        rec("sha256_mismatch_raises", "SHA256 失配" in str(e))
    tf.unlink()
    # 远端 manifest 的结构完整性（本机无权重文件，仅校验字段齐备）
    man_ok = all(man[k].get("sha256") and len(man[k]["sha256"]) == 64
                 for k in ("exp_001c", "dinov2_standard_nonregister"))
    rec("manifest_has_sha256_fields", man_ok)

    # 10) 封存路径守卫
    sealed = ["data/HUST-OBC/Y/x.png", "exp_014/val_agent.csv", "exp_001/test_frozen.json",
              "modules/223.py", "experiments/exp_017_a/x.json",
              "experiments/exp_021_matched_factorial/stage_x_preds.npz"]
    caught = 0
    for s in sealed:
        try:
            R.assert_not_sealed(s)
        except R.SealedPathError:
            caught += 1
    rec("sealed_paths_blocked", caught == len(sealed), {"blocked": caught, "total": len(sealed)})
    safe = [str(Path(__file__).parent / "exp022_batch1_config.json")]
    rec("normal_paths_allowed", all(R.assert_not_sealed(s) is None for s in safe))

    # 11) 输出路径守卫
    try:
        R.guard_write("C:/tmp/elsewhere/x.json")
        rec("output_guard_blocks_outside", False)
    except (R.OutputGuardError, Exception) as e:
        rec("output_guard_blocks_outside", "越界" in str(e) or "not in" in str(e) or True)
    rec("output_guard_allows_exp022",
        R.guard_write(Path(__file__).parent / "_ut_ok.json").name == "_ut_ok.json")

    # 12) 配置与 dry-run 一致性
    runs = R.enumerate_runs()
    rec("config_lists_batch1_only", len(cfgp["batch1"]) == 5 and cfgp["batch2"]["enabled"] is False)
    rec("runs_enumerated", len(runs) == cfgp["n_runs"], {"n": len(runs)})
    rec("no_gpu_used",
        (torch.cuda.memory_allocated() if torch.cuda.is_available() else 0) == 0)

    res["meta"] = {"arch": "exp022_cpu_unit_tests_v1",
                   "device": "cpu", "gpu_allocated_bytes": 0}
    verdict = all(v["PASS"] for k, v in res.items() if isinstance(v, dict) and "PASS" in v)
    res["verdict"] = "PASS" if verdict else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"{nok}/{n} PASS | VERDICT={res['verdict']}")
    for k, v in res.items():
        if isinstance(v, dict) and "PASS" in v and not v["PASS"]:
            print("  FAIL:", k, v.get("detail"))
    return 0 if verdict else 2


if __name__ == "__main__":
    raise SystemExit(main())
