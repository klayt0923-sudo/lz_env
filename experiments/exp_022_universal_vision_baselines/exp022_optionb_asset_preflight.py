"""EXP022 Option B 正式资产只读预检（W5.2-7.1）—— **纯 CPU / 零 GPU / 零图像解码**。

用途：在任何正式 `inner/select/outer` 窗口之前，独立核验「资产身份」而不加载图像数组：

1. `stage1_v2.IMG_CACHE`（真实图像缓存）存在、字节数可读、**全文件 SHA256**（流式，不 np.load）；
2. `exp020_split_manifest.json` 存在、字节数、全文件 SHA256、`split_version` 与冻结值一致；
3. `exp022_weights_manifest.json` 存在 + SHA256，`exp_001c` 权重 SHA256 == `EXP001C_SHA`；
4. 正式模式（默认）禁止 `EXP022_OB_IMG_CACHE` 覆盖真实图像缓存路径；
5. 输出可直接归档的 JSON（含逐项 PASS/FAIL 与所有 SHA256），退出码 0/2。

用法：
    CUDA_VISIBLE_DEVICES="" python exp022_optionb_asset_preflight.py \
        --json audit_telemetry/optionb_asset_preflight.json [--cpu-ci] [--no-full-sha256]

红线：本脚本**只读文件字节**做哈希，绝不 `np.load`、不建模型、不触碰 GPU；
`--cpu-ci` 仅用于 CPU 单测（允许 `EXP022_OB_IMG_CACHE` 指向合成缓存）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import exp022_optionb_runner as OB                                     # noqa: E402
import exp022_runner as R                                             # noqa: E402


def file_sha256(p: Path, *, chunk: int = 8 * 1024 * 1024) -> str:
    """流式全文件 SHA256（8 MiB 块；不把图像读进内存数组）。"""
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def resolve_img_cache(cpu_ci: bool) -> tuple:
    """返回 (path|None, source, error)。正式模式禁止 env 覆盖。"""
    env = os.environ.get("EXP022_OB_IMG_CACHE")
    if env and not cpu_ci:
        return None, "env:EXP022_OB_IMG_CACHE", (
            "正式模式禁止 EXP022_OB_IMG_CACHE 覆盖真实图像缓存路径"
            f"（实得 {env!r}）")
    if env:
        return Path(env), "env:EXP022_OB_IMG_CACHE", ""
    try:
        import stage1_v2 as S1
        return Path(S1.IMG_CACHE), "stage1_v2.IMG_CACHE", ""
    except Exception as e:                                             # noqa: BLE001
        return None, "unresolved", f"stage1_v2.IMG_CACHE 不可解析：{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP022 Option B 正式资产只读预检（W5.2-7.1）")
    ap.add_argument("--json", default="", help="输出 JSON 路径")
    ap.add_argument("--cpu-ci", action="store_true", default=False,
                    help="CPU 单测模式（允许 EXP022_OB_IMG_CACHE 指向合成缓存）")
    ap.add_argument("--no-full-sha256", action="store_true", default=False)
    a = ap.parse_args()

    res = {"meta": {"arch": "exp022_optionb_asset_preflight_v1",
                    "at": time.strftime("%F %T"),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "cpu_ci": bool(a.cpu_ci), "full_sha256": (not a.no_full_sha256),
                    "python": sys.version.split()[0],
                    "torch": str(__import__("torch").__version__),
                    "gpu_used": False,
                    "note": "只读文件字节哈希；零图像解码 / 零模型 / 零 GPU"},
           "checks": {}, "paths": {}, "sha256": {}, "errors": []}
    errs, checks, paths, shas = res["errors"], res["checks"], res["paths"], res["sha256"]

    def _check(name: str, ok: bool, detail=None) -> None:
        checks[name] = bool(ok)
        if detail is not None:
            paths[name] = detail
        if not ok:
            errs.append(f"{name}: {detail}")

    # ---- 1) 图像缓存 ----
    img, src, why = resolve_img_cache(bool(a.cpu_ci))
    _check("img_cache_path_resolved", img is not None, why or str(img))
    if img is not None:
        paths["img_cache_source"] = src
        _check("img_cache_exists", img.is_file(), str(img))
        if img.is_file():
            paths["img_cache_bytes"] = int(img.stat().st_size)
            if not a.no_full_sha256:
                shas["img_cache"] = file_sha256(img)
    # ---- 2) 划分清单 ----
    smp = Path(getattr(R, "E20", HERE)) / "exp020_split_manifest.json"
    _check("split_manifest_exists", smp.is_file(), str(smp))
    if smp.is_file():
        paths["split_manifest"] = str(smp)
        paths["split_manifest_bytes"] = int(smp.stat().st_size)
        if not a.no_full_sha256:
            shas["split_manifest"] = file_sha256(smp)
        try:
            man = json.loads(smp.read_text(encoding="utf-8"))
            sv = str((man.get("meta") or {}).get("split_version")
                     or man.get("split_version") or "")
        except Exception as e:                                         # noqa: BLE001
            sv = ""
            errs.append(f"split_manifest 解析失败：{type(e).__name__}: {e}")
        paths["split_version_declared"] = sv
        # 清单未声明 split_version 时，以**冻结代码常量**为准（清单 SHA256 已入 stage_meta 冻结）
        if sv:
            _check("split_version_matches_lock", sv == str(R.SPLIT_VERSION),
                   f"declared {sv!r} != code {R.SPLIT_VERSION!r}")
        else:
            _check("split_version_matches_lock",
                   str(R.SPLIT_VERSION) == str(OB.SPLIT_VERSION_LOCK),
                   f"清单未声明 split_version；code {R.SPLIT_VERSION!r} "
                   f"!= lock {OB.SPLIT_VERSION_LOCK!r}")
    # ---- 3) 权重清单 ----
    wm = HERE / "exp022_weights_manifest.json"
    _check("weights_manifest_exists", wm.is_file(), str(wm))
    if wm.is_file():
        shas["weights_manifest"] = file_sha256(wm)
        try:
            wman = json.loads(wm.read_text(encoding="utf-8"))
            wsha = str((wman.get("exp_001c") or {}).get("sha256") or "")
        except Exception:                                              # noqa: BLE001
            wsha = ""
        paths["exp001c_weight_sha256"] = wsha
        _check("exp001c_weight_sha256_locked", wsha == OB.EXP001C_SHA,
               f"{wsha[:12]}… != {OB.EXP001C_SHA[:12]}…")
    # ---- 4) 正式资产硬锁（禁止 env 覆盖 + 存在性；只 stat，不读图） ----
    if not a.cpu_ci:
        try:
            info = OB.assert_formal_asset_lock()
            checks["formal_asset_lock"] = True
            paths["formal_asset_lock"] = info
        except Exception as e:                                         # noqa: BLE001
            checks["formal_asset_lock"] = False
            errs.append(f"formal_asset_lock: {type(e).__name__}: {e}")

    res["verdict"] = "PASS" if checks and all(checks.values()) else "FAIL"
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": res["verdict"], "checks": checks,
                      "sha256": {k: v[:16] + "…" for k, v in shas.items()},
                      "paths": paths, "errors": errs[:6]},
                     ensure_ascii=False, indent=1))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
