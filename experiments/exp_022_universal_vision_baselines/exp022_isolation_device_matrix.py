"""EXP022 隔离审计「设备动态核验」矩阵测试（P0-4 回归，纯 CPU，**不触碰真实 CUDA**）。

目的：证明 `exp022_smoke_isolation_audit.py` 的设备预期是**动态**的（默认读 `stage_meta.json`，
或显式 `--expected-device`），而不是硬编码 `"cpu"`；从而真实 `cuda:0` Smoke 跑完后同样能通过隔离终验。

做法（无任何真实 GPU）：
1. 以**真实 CPU-CI Smoke 产物**为模板（`_e2e_tmp/smoke_ci/`），复制到临时沙箱 `_iso_tmp/`；
2. 仅把设备字段改写为 `cuda:0`（`stage_meta.device`、6 条 runs 的 `device`/`resource.actual_device`、
   2 条 CLIP 记录与 `preds/clip_{zh,en}.json` 的 `actual_device`、生产 `isolation_audit.json` 的
   `clip_runs.*.actual_device` 与 `clip_hard_assertions.device_expected`），其余内容保持逐位不变；
3. 以子进程方式跑隔离审计，断言：
   * 自动读取设备（不传 `--expected-device`）→ **PASS**；
   * 显式 `--expected-device cuda:0` → **PASS**；
   * 负向：某条 CLIP / 训练记录被改回 `cpu` → **FAIL**；`--expected-device cpu` 与 stage_meta 冲突 → **FAIL**；
4. 每个 case 都核验 **审计前后 SHA256 逐位一致**（只读纪律），最后清理 `_iso_tmp/`。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp022_runner as R                                        # noqa: E402

OUT = HERE / "exp022_isolation_device_matrix.json"
TMP = HERE / "_iso_tmp"
SRC_SANDBOX = HERE / "_e2e_tmp" / "smoke_ci"
CLIP_N = 4
res: dict = {"meta": {"arch": "exp022_isolation_device_matrix_v1",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "template": str(SRC_SANDBOX), "tmp": str(TMP)}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:300]}", flush=True)


def build_case(dest: Path, device: str, *, break_record: str | None = None) -> Path:
    """复制模板并把设备字段统一改写为 `device`；`break_record` 可回改某一条用于负向测试。"""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(SRC_SANDBOX, dest)
    meta_p = dest / "stage_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["device"] = device
    if isinstance(meta.get("device_report"), dict):
        meta["device_report"]["device"] = device
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    rows = [json.loads(ln) for ln in (dest / "runs.jsonl").read_text(
        encoding="utf-8").splitlines() if ln.strip()]
    for r in rows:
        r["device"] = device
        r.setdefault("resource", {})["actual_device"] = device
        if r.get("arm") == "clip_zeroshot":
            r["actual_device"] = device
    if break_record == "clip_zh":
        for r in rows:
            if r.get("arm") == "clip_zeroshot" and r.get("prompt_lang") == "zh":
                r["actual_device"] = "cpu"
    if break_record == "train":
        for r in rows:
            if r.get("arm") == "lora_ce":
                r["device"] = "cpu"
                r.setdefault("resource", {})["actual_device"] = "cpu"
                break
    (dest / "runs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    for lang in ("zh", "en"):
        p = dest / "preds" / f"clip_{lang}.json"
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            obj["actual_device"] = ("cpu" if break_record == "clip_zh" and lang == "zh" else device)
            p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    iso_p = dest / "isolation_audit.json"
    if iso_p.exists():
        obj = json.loads(iso_p.read_text(encoding="utf-8"))
        for k, v in (obj.get("clip_runs") or {}).items():
            v["actual_device"] = ("cpu" if break_record == "clip_zh" and k == "clip_zh" else device)
        if isinstance(obj.get("clip_hard_assertions"), dict):
            obj["clip_hard_assertions"]["device_expected"] = device
        iso_p.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return dest


def run_audit(prod_root: Path, expected: str | None, tag: str) -> dict:
    args = [sys.executable, str(HERE / "exp022_smoke_isolation_audit.py"),
            "--prod-root", str(prod_root), "--archive-dir", str(TMP / "_archive")]
    if expected:
        args += ["--expected-device", expected]
    before = {p.name: R.sha256_file(p) for p in (prod_root / "runs.jsonl",
                                                 prod_root / "isolation_audit.json") if p.exists()}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    p = subprocess.run(args, cwd=str(HERE), env=env, capture_output=True, text=True, timeout=280)
    after = {p_.name: R.sha256_file(p_) for p_ in (prod_root / "runs.jsonl",
                                                   prod_root / "isolation_audit.json") if p_.exists()}
    # 注意：子进程输出里必须**消除 `[FAIL]` 字面量**，否则整套日志的 `grep '[FAIL]'` 会被误判
    raw = p.stdout or ""
    quiet = raw.replace("[FAIL]", "<exp-fail>").replace("[PASS]", "<ok>")
    print(quiet[-700:], flush=True)
    failed = [ln.strip().replace("<exp-fail>", "").strip()
              for ln in quiet.splitlines() if "<exp-fail>" in ln][:4]
    return {"tag": tag, "returncode": p.returncode, "sha_unchanged": before == after,
            "before": before, "after": after,
            "tail": ((quiet + (p.stderr or ""))[-400:]), "failed_checks": failed}


def main() -> int:
    import torch
    if not SRC_SANDBOX.exists():
        rec("template_sandbox_present", False,
            {"note": f"{SRC_SANDBOX} 不存在（请先跑 exp022_e2e_smoke_cpu.py）"})
    else:
        rec("template_sandbox_present", True,
            {"template": str(SRC_SANDBOX),
             "files": sorted(x.name for x in SRC_SANDBOX.iterdir())})

    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)

    # ---------- 正向 1：自动读取 stage_meta 的 cuda:0 ----------
    c1 = build_case(TMP / "cuda_auto", "cuda:0")
    r1 = run_audit(c1, None, "cuda_auto")
    rec("cuda_auto_device_passes", r1["returncode"] == 0 and r1["sha_unchanged"],
        {k: r1[k] for k in ("returncode", "sha_unchanged", "failed_checks")})

    # ---------- 正向 2：显式 --expected-device cuda:0 ----------
    c2 = build_case(TMP / "cuda_explicit", "cuda:0")
    r2 = run_audit(c2, "cuda:0", "cuda_explicit")
    rec("cuda_explicit_device_passes", r2["returncode"] == 0 and r2["sha_unchanged"],
        {k: r2[k] for k in ("returncode", "sha_unchanged", "failed_checks")})

    # ---------- 负向 1：stage_meta=cuda:0 但某条 CLIP 记录为 cpu ----------
    c3 = build_case(TMP / "cuda_break_clip", "cuda:0", break_record="clip_zh")
    r3 = run_audit(c3, None, "cuda_break_clip")
    rec("mismatched_clip_record_fails",
        r3["returncode"] == 2 and len(r3["failed_checks"]) > 0,
        {"returncode": r3["returncode"], "failed_checks": r3["failed_checks"]})

    # ---------- 负向 2：某条训练记录 device=cpu ----------
    c4 = build_case(TMP / "cuda_break_train", "cuda:0", break_record="train")
    r4 = run_audit(c4, None, "cuda_break_train")
    rec("mismatched_training_record_fails", r4["returncode"] == 2 and len(r4["failed_checks"]) > 0,
        {"returncode": r4["returncode"], "failed_checks": r4["failed_checks"]})

    # ---------- 负向 3：显式 --expected-device cpu 与 stage_meta(cuda:0) 冲突 ----------
    c5 = build_case(TMP / "cuda_conflict_arg", "cuda:0")
    r5 = run_audit(c5, "cpu", "cuda_conflict_arg")
    rec("explicit_device_conflicts_with_stage_meta_fails",
        r5["returncode"] == 2 and len(r5["failed_checks"]) > 0,
        {"returncode": r5["returncode"], "failed_checks": r5["failed_checks"]})

    # ---------- 正向 3：CPU-CI 真实沙箱（设备 cpu）仍然 PASS ----------
    if SRC_SANDBOX.exists():
        r6 = run_audit(SRC_SANDBOX, None, "cpu_ci")
        rec("cpu_ci_case_still_passes", r6["returncode"] == 0 and r6["sha_unchanged"],
            {k: r6[k] for k in ("returncode", "sha_unchanged", "failed_checks")})

    # ---------- 只读复核 + 清理 ----------
    rec("all_cases_preserved_artifacts",
        all(x["sha_unchanged"] for x in (r1, r2, r3, r4, r5)),
        {x["tag"]: x["sha_unchanged"] for x in (r1, r2, r3, r4, r5)})
    shutil.rmtree(TMP, ignore_errors=True)
    rec("tmp_sandbox_removed", not TMP.exists(), {"tmp": str(TMP)})
    res["meta"]["cases"] = {x["tag"]: {"returncode": x["returncode"],
                                       "sha_unchanged": x["sha_unchanged"]}
                            for x in (r1, r2, r3, r4, r5)}
    res["meta"]["gpu_allocated_bytes"] = int(torch.cuda.memory_allocated()) \
        if torch.cuda.is_available() else 0
    ok = all(v["PASS"] for v in res.values()
             if isinstance(v, dict) and "PASS" in v and v["PASS"] is not None)
    res["verdict"] = "PASS" if ok and res["meta"]["gpu_allocated_bytes"] == 0 else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n = sum(1 for v in res.values() if isinstance(v, dict) and "PASS" in v)
    nok = sum(1 for v in res.values() if isinstance(v, dict) and v.get("PASS"))
    print(f"\n{nok}/{n} PASS | VERDICT={res['verdict']} | gpu={res['meta']['gpu_allocated_bytes']}")
    for k, v in res.items():
        if isinstance(v, dict) and v.get("PASS") is False:
            print("  FAIL:", k, json.dumps(v.get("detail"), ensure_ascii=False)[:300])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
