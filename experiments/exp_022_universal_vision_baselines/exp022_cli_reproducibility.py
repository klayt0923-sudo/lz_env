"""EXP022 生产 CLI Seed 初始化可复现测试（交付件 #5，纯 CPU）。

**严禁测试脚本手动设种子**：两次完全独立的 `python exp022_runner.py --stage smoke ...` 子进程调用，
由生产 `stage_run()` 内部的 `set_global_seed(seed)` 决定权重初始化，然后逐张量比较 checkpoint。

判定：
1. 两次独立 CLI 运行 → 全部 checkpoint 张量 `max_abs_diff == 0`（且 JSONL 的 lora_diag / curve 损失逐位一致）；
2. 负向对照：同一微型 `inner` 配方下 seed=42 vs seed=43 的 checkpoint 张量**必须不同**
   （证明种子真正参与初始化，而不是恒定值）；
3. 输出目录：Smoke 输出被 P0-3 硬锁在 `runs_smoke/`，故本测试在两次运行之间把产物
   **原样搬到两个独立目录** `_repro_tmp/run1/`、`_repro_tmp/run2/`，再逐张量比对。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp022_runner as R                                        # noqa: E402

OUT = HERE / "exp022_cli_reproducibility.json"
TMP = HERE / "_repro_tmp"
res: dict = {"meta": {"arch": "exp022_cli_reproducibility_v1",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "micro_slice": {"n_train": 8, "n_val": 4, "bs": 2}}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:340]}", flush=True)


def run_cli(args, timeout=280):
    cmd = [sys.executable, str(HERE / "exp022_runner.py"), *args]
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True,
                       text=True, timeout=timeout)
    print((p.stdout or "")[-900:], flush=True)
    if p.returncode != 0:
        print("--- STDERR ---\n" + (p.stderr or "")[-1200:], flush=True)
    return p, round(time.time() - t0, 1)


def snapshot_smoke(dest: Path) -> dict:
    """把本次 Smoke 产物搬到独立目录（Smoke 输出目录被硬锁，不能直接用 --sandbox-root）。"""
    dirs = R.run_dirs("smoke")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "ckpt").mkdir(exist_ok=True)
    if dirs["jsonl"].exists():
        shutil.copyfile(dirs["jsonl"], dest / "runs.jsonl")
        dirs["jsonl"].unlink()
    cks = []
    for p in sorted(dirs["ckpt"].glob("*.pt")):
        shutil.move(str(p), str(dest / "ckpt" / p.name))
        cks.append(p.name)
    return {"dest": str(dest), "ckpt": cks,
            "records": len(R.load_records(dest / "runs.jsonl")) if (dest / "runs.jsonl").exists() else 0}


def diff_payload(pa: dict, pb: dict) -> dict:
    """逐张量比较两个 checkpoint payload（lora / heads / head 三组）。"""
    diffs, worst = {}, 0.0
    for grp in ("lora", "heads", "head"):
        ta, tb = pa.get(grp) or {}, pb.get(grp) or {}
        if not ta and not tb:
            continue
        for k in sorted(set(ta) & set(tb)):
            d = float((ta[k].float() - tb[k].float()).abs().max())
            label = (k.replace("base_model.model.backbone.", "")
                     .replace(".default", "").replace("._orig_mod", ""))
            diffs[f"{grp}.{label}"] = d                  # 全名唯一，避免同名张量互相覆盖
            worst = max(worst, d)
    same_meta = (pa.get("best_epoch") == pb.get("best_epoch")
                 and pa.get("weight_sha256") == pb.get("weight_sha256")
                 and pa.get("split_version") == pb.get("split_version"))
    return {"n_tensors": len(diffs), "max_abs_diff": round(worst, 12),
            "per_tensor": diffs, "meta_equal": same_meta}


def compare_two_ckpts(pa: Path, pb: Path) -> dict:
    import torch
    A = torch.load(pa, map_location="cpu", weights_only=False)
    B = torch.load(pb, map_location="cpu", weights_only=False)
    return diff_payload(A, B)


def compare_ckpt_dirs(a: Path, b: Path) -> dict:
    """逐张量比对两个 ckpt 目录（返回 max_abs_diff 与逐张量明细）。"""
    import torch
    fa = {p.name: p for p in sorted(a.glob("*.pt"))}
    fb = {p.name: p for p in sorted(b.glob("*.pt"))}
    common = sorted(set(fa) & set(fb))
    per = {}
    worst = 0.0
    for name in common:
        d = compare_two_ckpts(fa[name], fb[name])
        per[name] = {k: d[k] for k in ("n_tensors", "max_abs_diff", "meta_equal")}
        worst = max(worst, d["max_abs_diff"])
    return {"n_common_ckpt": len(common), "max_abs_diff": round(worst, 12), "per_ckpt": per,
            "only_in_a": sorted(set(fa) - set(fb)), "only_in_b": sorted(set(fb) - set(fa)),
            "files_a": sorted(fa), "files_b": sorted(fb)}


def compare_jsonl(a: Path, b: Path) -> dict:
    def _key(r):
        return (f"{r['arm']}@{r['init']}#{r.get('prompt_lang') or ''}"
                f"|s{r.get('seed')}|r{r.get('inner_round')}")
    ra = {_key(r): r for r in R.load_records(a)}
    rb = {_key(r): r for r in R.load_records(b)}
    diffs, worst = {}, 0.0
    for k in sorted(set(ra) & set(rb)):
        x, y = ra[k], rb[k]
        d = {}
        lx, ly = (x.get("lora_diag") or {}), (y.get("lora_diag") or {})
        for f in ("grad_norm_mean_per_tensor", "param_delta_norm"):
            for n in sorted(set(lx.get(f) or {}) & set(ly.get(f) or {})):
                v = abs(float(lx[f][n]) - float(ly[f][n]))
                d[f"{f}.{n.split('blocks.11.')[-1]}"] = v
                worst = max(worst, v)
        cx = [c.get("loss") for c in (x.get("curve") or [])]
        cy = [c.get("loss") for c in (y.get("curve") or [])]
        if cx and cy:
            v = max(abs(float(p) - float(q)) for p, q in zip(cx, cy))
            d["curve_loss_max_abs_diff"] = v
            worst = max(worst, v)
        diffs[k] = {"fields": d, "score_equal": x.get("score") == y.get("score")}
    return {"n_common_runs": len(set(ra) & set(rb)), "max_abs_diff": round(worst, 12),
            "per_run": diffs}


def main() -> int:
    import torch
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    rec("tmp_dir_outside_batch1",
        TMP.resolve() != R.run_dirs("batch1")["root"].resolve()
        and not TMP.resolve().is_relative_to(R.run_dirs("batch1")["root"].resolve()),
        {"tmp": str(TMP)})

    smoke_args = ["--stage", "smoke", "--device", "cpu",
                  "--n-train", "8", "--n-val", "4", "--bs", "2"]
    recs = []
    for i in (1, 2):
        d = R.run_dirs("smoke")
        if d["jsonl"].exists():
            d["jsonl"].unlink()
        for p in d["ckpt"].glob("*.pt"):
            p.unlink()
        p, sec = run_cli(smoke_args)
        rec(f"smoke_run{i}_cli_exit_zero", p.returncode == 0,
            {"returncode": p.returncode, "seconds": sec})
        recs.append(snapshot_smoke(TMP / f"run{i}"))
        rec(f"smoke_run{i}_artifacts_captured", recs[-1]["records"] == 6
            and len(recs[-1]["ckpt"]) >= 4, recs[-1])

    cmp_ck = compare_ckpt_dirs(TMP / "run1" / "ckpt", TMP / "run2" / "ckpt")
    rec("two_independent_cli_runs_bitwise_identical_weights",
        cmp_ck["n_common_ckpt"] >= 4 and cmp_ck["max_abs_diff"] == 0.0
        and all(v["meta_equal"] for v in cmp_ck["per_ckpt"].values()),
        {"n_common_ckpt": cmp_ck["n_common_ckpt"], "max_abs_diff": cmp_ck["max_abs_diff"],
         "per_ckpt": cmp_ck["per_ckpt"], "only_in_a": cmp_ck["only_in_a"]})
    cmp_js = compare_jsonl(TMP / "run1" / "runs.jsonl", TMP / "run2" / "runs.jsonl")
    rec("two_independent_cli_runs_identical_grad_and_loss",
        cmp_js["n_common_runs"] == 6 and cmp_js["max_abs_diff"] == 0.0
        and all(v["score_equal"] for v in cmp_js["per_run"].values()),
        {"n_common_runs": cmp_js["n_common_runs"], "max_abs_diff": cmp_js["max_abs_diff"],
         "sample": dict(list(cmp_js["per_run"].items())[:2])})

    # ---------- 负向对照：不同 seed 必须产生不同初始化 ----------
    # 每次调用只跑**一条** run（否则同一进程会把两个种子都跑完，污染对照）
    for seed in (42, 43):
        case = {"arm": "lora_ce", "init": "exp_001c", "seed": seed, "stage": "inner",
                "outer_fold": "X", "inner_round": 0,
                "hyperparams": {"lr_head": 1e-3}, "max_epochs": 1}
        cfg_path = TMP / f"seed_cfg_{seed}.json"
        cfg_path.write_text(json.dumps({"meta": {"arch": "exp022_repro_seedcontrol"},
                                        "runs": [case], "smoke_runs": []},
                                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        sb = TMP / f"seed{seed}"
        p, sec = run_cli(["--stage", "inner", "--config", str(cfg_path),
                          "--n-train", "8", "--n-val", "4", "--bs", "2",
                          "--max-epochs", "1", "--sandbox-root", str(sb),
                          "--save-inner-ckpt"])
        rec(f"seedcontrol_seed{seed}_cli_exit_zero", p.returncode == 0,
            {"returncode": p.returncode, "seconds": sec})
    # 两个 seeds 的 ckpt 文件名含 seed，故按「各目录唯一 ckpt」配对比较
    fa = sorted((TMP / "seed42" / "ckpt").glob("*.pt"))
    fb = sorted((TMP / "seed43" / "ckpt").glob("*.pt"))
    pair = compare_two_ckpts(fa[0], fb[0]) if (fa and fb) else {}
    rec("different_seed_changes_initial_weights",
        bool(pair) and pair["n_tensors"] >= 4 and pair["max_abs_diff"] > 1e-8,
        {"a": fa[0].name if fa else None, "b": fb[0].name if fb else None,
         "n_tensors": pair.get("n_tensors"), "max_abs_diff": pair.get("max_abs_diff"),
         "per_tensor": pair.get("per_tensor"),
         "note": "seed 42 vs 43 的 LoRA 初始化必须不同（否则 set_global_seed 未生效）"})

    # ---------- seed 前置证据：记录字段与静态顺序 ----------
    runs = R.load_records(TMP / "run1" / "runs.jsonl")
    rec("records_declare_seed_before_model_init",
        bool(runs) and all(r.get("seed_applied_before_model_init") is True for r in runs),
        {"n": len(runs), "flag": {r["arm"]: r.get("seed_applied_before_model_init")
                                  for r in runs}})
    src = (HERE / "exp022_runner.py").read_text(encoding="utf-8")
    i_seed = src.find("set_global_seed(int(cfg[\"seed\"]))")
    i_build = src.find("build_backbone(", i_seed if i_seed >= 0 else 0)
    rec("static_seed_call_precedes_backbone_build", 0 <= i_seed < i_build,
        {"seed_call_char": i_seed, "build_backbone_char": i_build})

    # ---------- 收尾 ----------
    d = R.run_dirs("smoke")
    if d["jsonl"].exists():
        d["jsonl"].unlink()
    shutil.rmtree(TMP, ignore_errors=True)
    rec("tmp_dir_removed", not TMP.exists(), {"tmp": str(TMP)})
    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    ok = all(v["PASS"] for v in res.values()
             if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | "
          f"gpu_bytes={res['meta']['gpu_allocated_bytes']}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:300])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
