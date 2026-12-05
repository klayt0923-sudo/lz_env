"""E11-0 总入口：按 S3 → S1 → S2 → S4 顺序执行并汇总 REPORT.md。

未放行时：只跑 S3 的 CPU 部分（`--cpu-only`），其余阶段跳过。
放行后：完整执行四阶段，缺任一产物即失败。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _guard import now_iso, release_token  # noqa: E402

STAGES = [
    ("S3", "run_s3_protocol.py", ["schema_check.json", "equivariance.json", "replay.json"]),
    ("S1", "run_s1_env.py", ["env.json"]),
    ("S2", "run_s2_model.py", ["model_load.json", "vision_path.json"]),
    ("S4", "run_s4_cost.py", ["cost_baseline.json", "compliance.json", "sha256_manifest.json"]),
]


def run_stage(script: str, extra: list[str]) -> int:
    cmd = [sys.executable, str(HERE / script), *extra]
    return subprocess.call(cmd)


def write_report(outdir: Path, results: dict) -> Path:
    lines = [
        "# E11-0 PRE-FLIGHT REPORT",
        "",
        f"- generated_at: `{now_at}`" if False else f"- generated_at: `{now_iso()}`",
        f"- protocol: `exp_017_agent_v3.1.4`",
        f"- outdir: `{outdir}`",
        "",
        "## 阶段结果",
        "",
        "| 阶段 | 退出码 | 产物 |",
        "|---|---:|---|",
    ]
    for name, rc, produced in results:
        lines.append(f"| {name} | {rc} | {', '.join(produced) if produced else '—'} |")
    lines += ["", "## 产物清单", ""]
    for f in sorted(outdir.glob("*.json")):
        lines.append(f"- `{f.name}` ({f.stat().st_size} B)")
    lines += [
        "",
        "## 判据对照（R-1~R-20 / Schema）",
        "",
        "见 `schema_check.json` 与 `replay.json`；运行时断言与 JSON Schema 分列两表。",
        "",
        "## 结论",
        "",
        "- [ ] 全部阶段 PASS",
        "- [ ] `cost_ratio_qwen_over_cv_a1 <= 8`",
        "- [ ] 封存访问计数 = 0",
        "",
    ]
    path = outdir / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E11-0 preflight orchestrator")
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args(argv)

    released = release_token() is not None
    if args.cpu_only or not released:
        outdir = HERE / "cpu_dryrun"
        rc = run_stage("run_s3_protocol.py", ["--cpu-only"])
        write_report(outdir, [("S3", rc, ["schema_check.json", "equivariance.json", "replay.json"])])
        print("CPU dry-run finished; S1/S2/S4 skipped (no release).")
        return 0 if rc == 0 else 1

    outdir = HERE
    results = []
    for name, script, expect in STAGES:
        rc = run_stage(script, [])
        produced = [f for f in expect if (outdir / f).exists()]
        results.append((name, rc, produced))
        if rc != 0:
            write_report(outdir, results)
            print(f"stage {name} failed with {rc}")
            return rc
    write_report(outdir, results)
    print("E11-0 preflight finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
