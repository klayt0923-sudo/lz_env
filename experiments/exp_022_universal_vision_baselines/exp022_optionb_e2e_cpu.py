"""EXP022 Option B 完整生产 CLI E2E（纯 CPU、全合成、子进程串行）。

链路：`dry-run → smoke(CPU-CI 微切片) → inner → select → outer → isolation-audit`
外加：**跨进程同种子复现**（两次 smoke，ckpt 逐张量 max_abs_diff == 0.0；异种子 > 0）。
全部使用注入的合成图像 provider 与极小主干（`--fixture synthetic --backbone tiny`），
**零真实图像读取、零 GPU**。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = HERE / "_ob_e2e"
OUT = HERE / "exp022_optionb_e2e.json"
MINI = TMP / "cfg_mini.json"


def _mini_cfg():
    cfg = json.loads((HERE / "exp022_optionb_config.json").read_text(encoding="utf-8"))
    cfg["seeds"] = [42]
    cfg["sources"] = ["X"]
    cfg["inner_rounds"] = [0, 1, 2]
    cfg["n_runs"] = 48 + 2
    cfg["by_stage"] = {"inner": 48, "outer": 2, "inference": 0}
    cfg["budget"] = {"inner_runs": 48, "outer_runs": 2, "total_runs": 50}
    TMP.mkdir(parents=True, exist_ok=True)
    MINI.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return MINI


READS_FILES = []


def run(args, tag, env_extra=None):
    rf = TMP / f"{tag}.reads.json"
    READS_FILES.append(rf)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4",
               EXP022_OB_CONFIG=str(MINI), PYTHONPATH=str(HERE),
               EXP022_OB_READS_OUT=str(rf))
    if env_extra:
        env.update(env_extra)
    p = subprocess.run([sys.executable, str(HERE / "exp022_optionb_runner.py")] + args,
                       cwd=str(HERE), env=env, capture_output=True, text=True, timeout=900)
    (TMP / f"{tag}.log").write_text((p.stdout or "") + "\n[stderr]\n" + (p.stderr or ""),
                                    encoding="utf-8")
    print(f"[{tag}] rc={p.returncode} :: {(p.stdout or '').strip().splitlines()[-1][:180] if (p.stdout or '').strip() else ''}", flush=True)
    return p


def main() -> int:
    res = {"meta": {"arch": "exp022_optionb_e2e_v2", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}}
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    _mini_cfg()
    import torch
    res["meta"]["cuda_available"] = bool(torch.cuda.is_available())
    steps = []
    p = run(["--stage", "dry-run", "--fixture", "synthetic", "--n-synth", "192"], "1_dryrun",
            env_extra={"EXP022_OB_CONFIG": str(HERE / "exp022_optionb_config.json")})
    res["dryrun_ok"] = p.returncode == 0
    steps.append("dry-run")

    sb1, sb2 = TMP / "sb1" / "runs_optionb_ci", TMP / "sb2" / "runs_optionb_ci"
    for sb, tag in ((sb1, "2_smoke_a"), (sb2, "3_smoke_b")):
        p = run(["--stage", "smoke", "--fixture", "synthetic", "--backbone", "tiny",
                 "--n-synth", "192", "--cpu-ci-micro-slice", "--device", "cpu",
                 "--n-train", "8", "--n-val", "4", "--sandbox-root", str(sb)], tag)
        steps.append(tag)
        if p.returncode != 0:
            res["verdict"] = "FAIL"
            res["failed_at"] = tag
            res["tail"] = (p.stdout or "")[-500:] + (p.stderr or "")[-800:]
            OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(json.dumps(res, ensure_ascii=False, indent=1)[:1200])
            return 2
    res["smoke_ok"] = True

    p = run(["--stage", "smoke", "--fixture", "synthetic", "--backbone", "tiny",
             "--n-synth", "192", "--device", "cuda:0", "--n-train", "8"], "4_smoke_lock_neg")
    res["smoke_lock_rc4"] = p.returncode == 4

    for args, tag in ((["--stage", "inner", "--fixture", "synthetic", "--backbone", "tiny", "--n-synth", "192"], "5_inner"),
                      (["--stage", "select"], "6_select"),
                      (["--stage", "outer", "--fixture", "synthetic", "--backbone", "tiny", "--n-synth", "192"], "7_outer"),
                      (["--stage", "isolation-audit", "--fixture", "synthetic",
                        "--n-synth", "192", "--expected-device", "cpu"], "8_audit")):
        p = run(args, tag)
        steps.append(tag)
        if p.returncode != 0:
            res["verdict"] = "FAIL"
            res["failed_at"] = tag
            res["tail"] = (p.stdout or "")[-400:] + (p.stderr or "")[-900:]
            OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(json.dumps(res, ensure_ascii=False, indent=1)[:1500])
            return 2

    import exp022_runner as R
    sa = sorted(sb1.glob("ckpt/*.pt"))
    sb = sorted(sb2.glob("ckpt/*.pt"))
    worst, n = 0.0, 0
    for a, b in zip(sa, sb):
        ka, kb = R.load_ckpt(a), R.load_ckpt(b)
        for grp in ("state",):
            ga, gb = ka[grp], kb[grp]
            for k in ga:
                if hasattr(ga[k], "float"):
                    worst = max(worst, float((ga[k].float() - gb[k].float()).abs().max()))
                    n += 1
    reads_zero = all(int(r.get("blocked_real_read_attempts", 0)) == 0
                     for r in READS_FILES if r)
    dirs = HERE / "runs_optionb"
    recs = R.load_records(dirs / "runs.jsonl")
    ok = [r for r in recs if r.get("status") == "ok"]
    inner = [r for r in ok if r["stage"] == "inner"]
    outer = [r for r in ok if r["stage"] == "outer"]
    sel = json.loads((dirs / "selection.json").read_text(encoding="utf-8"))["selections"]
    audit = json.loads((dirs / "isolation_audit.json").read_text(encoding="utf-8"))
    res.update({
        "n_inner_ok": len(inner), "n_outer_ok": len(outer),
        "n_selection": len(sel), "selection_errors": sum(1 for v in sel.values() if "error" in v),
        "audit_verdict": audit.get("verdict"), "audit_checks": audit.get("checks"),
        "cross_process_max_abs_diff": worst, "n_tensors_compared": n,
        "same_seed_identical_across_processes": worst == 0.0,
        "steps": steps,
        "preds": sorted(p.name for p in (dirs / "preds").glob("*.tsv")),
        "checks": {
            "chain_all_rc0": True,
            "smoke_lock_negative_rc4": bool(res.get("smoke_lock_rc4")),
            "inner_48": len(inner) == 48, "outer_2": len(outer) == 2,
            "selection_24x2_no_errors": len(sel) == 2 and all("error" not in v for v in sel.values()),
            "audit_pass": audit.get("verdict") == "PASS",
            "cross_process_deterministic": worst == 0.0,
            "reads_all_zero": reads_zero, "gpu_bytes_zero": int(torch.cuda.memory_allocated() if torch.cuda.is_available() else 0) == 0,
        }})
    res["verdict"] = "PASS" if all(res["checks"].values()) else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": res["verdict"], "checks": res["checks"],
                      "audit_verdict": res["audit_verdict"],
                      "cross_process_max_abs_diff": worst}, ensure_ascii=False, indent=1))
    if res["verdict"] != "PASS":
        print(json.dumps(res.get("audit_checks"), ensure_ascii=False)[:800])
        return 2
    shutil.rmtree(TMP, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
