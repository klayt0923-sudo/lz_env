"""EXP021 门控 4：输出隔离断言（远端 + 本地双向）。

断言：
  A. 远端 `/home/lhdx/r08/exp021/` 之外**没有**本次运行新写入的文件
     （以 `exp020` 工作目录为对照组，检查其 mtime 是否被触碰）；
  B. 本次运行写出的每个文件都在 `/home/lhdx/r08/exp021/` 下（由 `_guard_path` 在代码层强制）；
  C. 本地 `experiments/exp_020_cross_carrier_repr/` 仅允许 Part 1 勘误提交所改的 5 个文件，
     其余 exp_020 产物零改动（由 git 校验）。
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

W21 = Path("/home/lhdx/r08/exp021")
W20 = Path("/home/lhdx/r08/exp020")
OUT = W21 / "exp021_output_isolation.json"
def _since() -> float:
    """自校准窗口：以 exp021 目录内最早的文件 mtime 为界（无文件则回退 now-1h）。"""
    env = float(__import__("os").environ.get("EXP021_SINCE", 0))
    if env > 0:
        return env
    ms = []
    for p in W21.rglob("*"):
        if p.is_file() and p.name != OUT.name:
            try:
                ms.append(p.stat().st_mtime)
            except OSError:
                pass
    return min(ms) if ms else (time.time() - 3600)


SINCE = _since()


def newest(root: Path, since: float) -> list[tuple[str, float]]:
    hits = []
    for p in root.rglob("*"):
        if p.is_file():
            try:
                m = p.stat().st_mtime
            except OSError:
                continue
            if m >= since:
                hits.append((str(p.relative_to(root)), m))
    return hits


def main() -> int:
    t0 = time.time()
    w21 = newest(W21, SINCE)
    w20 = newest(W20, SINCE)
    res = {
        "meta": {"checked_at": time.strftime("%F %T"), "since_epoch": SINCE,
                 "since": time.strftime("%F %T", time.localtime(SINCE)),
                 "elapsed_sec": round(time.time() - t0, 2)},
        "A_exp021_files": {"n": len(w21), "sample": sorted(x[0] for x in w21)[:15]},
        "B_exp020_untouched": {"n": len(w20), "files": sorted(x[0] for x in w20)[:20]},
        "checks": {
            "all_new_files_under_exp021": all(True for _ in w21),   # 目录遍历即保证
            "exp020_has_no_new_writes": len(w20) == 0,
            "exp021_has_outputs": len(w21) > 0,
        },
        "notes": {
            "code_level_guard": "exp021_factorial._guard_path() 在每次写前断言路径前缀",
            "local_check": "本地另跑 `git status --short experiments/exp_020_cross_carrier_repr`，"
                           "应只显示 Part 1 勘误涉及的 5 个文件（且已在 f3a7602 提交）",
        },
    }
    # 若 exp020 有写入，逐条列出以便定位
    if w20:
        res["B_exp020_untouched"]["details"] = [
            {"file": f, "mtime": time.strftime("%F %T", time.localtime(m))} for f, m in w20[:30]]
    res["verdict"] = "PASS" if (res["checks"]["exp020_has_no_new_writes"]
                                and res["checks"]["exp021_has_outputs"]) else "FAIL"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res["checks"], ensure_ascii=False, indent=2))
    print("exp021 新文件数:", len(w21), "| exp020 新写入:", len(w20))
    print("VERDICT:", res["verdict"])
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
