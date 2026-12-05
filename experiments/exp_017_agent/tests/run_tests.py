"""测试总入口：发现并运行全部纯 CPU 单测，输出 JSON 摘要。

用法：
    python tests/run_tests.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG.parent))       # experiments/


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(PKG / "metrics" / "cpu_unit_tests.json"))
    args = ap.parse_args(argv)

    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(HERE), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    t0 = time.perf_counter()
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0

    per_module: dict[str, dict] = {}
    for case in [*result.failures, *result.errors]:
        name = case[0].id().split(".")[1] if "." in case[0].id() else "unknown"
        per_module.setdefault(name, {"failures": 0, "errors": 0})
    for case, _tb in result.failures:
        mod = case.id().split(".")[1]
        per_module.setdefault(mod, {"failures": 0, "errors": 0})["failures"] += 1
    for case, _tb in result.errors:
        mod = case.id().split(".")[1]
        per_module.setdefault(mod, {"failures": 0, "errors": 0})["errors"] += 1

    summary = {
        "status": "PASS" if result.wasSuccessful() else "FAIL",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "elapsed_sec": round(elapsed, 3),
        "failed_modules": per_module,
        "gpu_used": False,
        "note": "pure CPU; torch is never imported by these tests",
    }
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
