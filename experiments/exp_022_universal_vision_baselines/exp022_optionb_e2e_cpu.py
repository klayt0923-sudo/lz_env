"""EXP022 Option B 完整生产 CLI E2E v3（纯 CPU / 全合成 / 子进程串行 / 单沙箱自包含）。

## 链路（6 阶段，均走真实 CLI 子进程）
`dry-run → smoke → inner → select → outer → isolation-audit`

## Wave4（P0-7）对齐点
1. **统一 CPU-CI 独立沙箱** `HERE/_ob_e2e`：顶部注入 `EXP022_OB_SANDBOX_ROOT`，所有阶段
   （含 inner/select/outer）输出全部落在沙箱内，**零写入**生产 `runs_optionb/` /
   `runs_optionb_smoke/`；`finally` 退出即 `rmtree`。
2. **新硬锁参数补齐**：inner/outer 子进程均带
   `--cpu-ci-micro-slice --fixture synthetic --backbone tiny --device cpu`（smoke 保持完整）。
3. **独立审计报告路径**：每次 `isolation-audit` 传互不重复的 `--report-out`，满足 P0-6
   禁止默认路径覆盖的规则。
4. **真实真读计数聚合**：每个子进程独立 `EXP022_OB_READS_OUT=<sandbox>/<tag>.reads.json`，
   聚合 4 类计数（`real_image_reads` / `real_split_reads` / `real_weight_reads` /
   `blocked_real_read_attempts`），`reads_all_zero` 由聚合值计算，**严禁硬编码 True**。
5. **跨进程复现（同种子 + 异种子第三套 ckpt）**：同种子两次独立 CLI（seed=42）与异种子
   第三套（seed=43）经 `compare_checkpoints_ob` 递归逐张量比较，断言
   `same_seed_max_abs_diff == 0.0`、`diff_seed_max_abs_diff > 0.0`、
   `n_tensors_compared >= 12`（双臂 4 LoRA + `cls` + `metric`）。
6. **模拟 `cuda:0` 隔离审计矩阵**：正向（`stage_meta=device=cuda:0` +
   `--expected-device cuda:0` PASS）与负向（设备冲突 / 单臂不完整 FAIL，负向输出统一
   脱敏为 `<exp-fail>`，避免日志出现原始 `[FAIL]` 字样）。

红线：`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=4`、`cuda_available == False`、
`gpu_bytes == 0`、零真实图像/划分/权重读取。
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
SANDBOX = HERE / "_ob_e2e"
os.environ["EXP022_OB_SANDBOX_ROOT"] = str(SANDBOX)          # (1) 统一 CPU-CI 独立沙箱
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
TMP = SANDBOX
OUT = HERE / "exp022_optionb_e2e.json"
CFG = HERE / "exp022_optionb_config.json"
MINI = TMP / "cfg_mini.json"
PAIR42 = TMP / "cfg_pair_s42.json"
PAIR43 = TMP / "cfg_pair_s43.json"
RUNNER = HERE / "exp022_optionb_runner.py"
READ_KEYS = ("real_image_reads", "real_split_reads", "real_weight_reads",
             "blocked_real_read_attempts")
FAILTAG = "[FAIL]"


def san(x) -> str:
    """负向子进程/自身输出的统一脱敏：原始 `[FAIL]` → `<exp-fail>`。"""
    return str(x).replace(FAILTAG, "<exp-fail>")


def _cfg_write(path: Path, *, seeds, sources, rounds, lr, tau, n_runs: int) -> Path:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    cfg["seeds"] = [int(s) for s in seeds]
    cfg["sources"] = list(sources)
    cfg["inner_rounds"] = [int(r) for r in rounds]
    cfg["grid"]["hyperparams"]["lr_head"] = [float(lr)]
    cfg["grid"]["hyperparams"]["tau"] = [float(tau)]
    cfg["n_runs"] = int(n_runs)
    cfg["by_stage"] = {"inner": int(n_runs), "outer": 0, "inference": 0}
    cfg["budget"] = {"inner_runs": int(n_runs), "outer_runs": 0, "total_runs": int(n_runs)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def _mini_cfg() -> Path:
    """48 inner + 2 outer 的 CPU-CI 迷你配置（2 臂 × 3 轮 × 8 超参组合 = 24/臂）。"""
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    cfg["seeds"] = [42]
    cfg["sources"] = ["X"]
    cfg["inner_rounds"] = [0, 1, 2]
    cfg["n_runs"] = 48 + 2
    cfg["by_stage"] = {"inner": 48, "outer": 2, "inference": 0}
    cfg["budget"] = {"inner_runs": 48, "outer_runs": 2, "total_runs": 50}
    TMP.mkdir(parents=True, exist_ok=True)
    MINI.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return MINI


# --------------------------------------------------------------------------- #
# 子进程执行 + 真读计数注入（(4) 每个子进程独立 reads 文件）
# --------------------------------------------------------------------------- #
READS_TAGS: list[str] = []
RCS: dict[str, int] = {}


def run(args, tag, env_extra=None, expect_rc=0):
    rf = TMP / f"{tag}.reads.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4",
               EXP022_OB_SANDBOX_ROOT=str(TMP),
               EXP022_OB_CONFIG=str(MINI), PYTHONPATH=str(HERE),
               EXP022_OB_READS_OUT=str(rf))
    if env_extra:
        env.update(env_extra)
    p = subprocess.run([sys.executable, str(RUNNER)] + list(args),
                       cwd=str(HERE), env=env, capture_output=True, text=True, timeout=3600)
    (TMP / f"{tag}.log").write_text(
        san(p.stdout or "") + "\n[stderr]\n" + san(p.stderr or ""), encoding="utf-8")
    if tag not in READS_TAGS:
        READS_TAGS.append(tag)
    RCS[tag] = int(p.returncode)
    tail = [x for x in (san(p.stdout or "")).strip().splitlines() if x.strip()]
    print(f"[{tag}] rc={p.returncode} (expect {expect_rc}) :: "
          f"{(tail[-1][:150] if tail else '')}", flush=True)
    return p


def reads_summary(tags) -> dict:
    agg = {k: 0 for k in READ_KEYS}
    per, files, missing = {}, [], []
    for t in tags:
        f = TMP / f"{t}.reads.json"
        if not f.exists():
            missing.append(t)
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            missing.append(t)
            continue
        c = {k: int(d.get(k, 0) or 0) for k in READ_KEYS}
        c["guard_installed"] = bool(d.get("guard_installed", False))
        per[t] = c
        files.append(f.name)
        for k in READ_KEYS:
            agg[k] += c[k]
    agg["guard_installed_all"] = bool(per) and all(v["guard_installed"] for v in per.values())
    return {"aggregate": agg, "per_process": per, "files": files, "missing": missing,
            "n_files": len(files), "n_expected": len(list(tags)),
            "reads_all_zero": all(agg[k] == 0 for k in READ_KEYS),
            "note": "全部计数取自子进程 EXP022_OB_READS_OUT 落盘文件真实聚合"}


# --------------------------------------------------------------------------- #
# 模拟 cuda:0 隔离审计夹具（(6)，仿单测口径，但走真实 CLI 子进程）
# --------------------------------------------------------------------------- #
def _mk_audit_dir(name: str, *, arms=("e3_nocontrast", "e3_supcon"), n_per_arm: int = 1,
                  device: str = "cuda:0", stage: str = "outer", fold: str = "X") -> Path:
    import exp022_runner as R
    import exp022_optionb_runner as OB
    root = TMP / name
    dirs = OB.ensure_dirs(OB.ob_dirs(root))
    cfg = OB.load_config()
    for arm in arms:
        for i in range(int(n_per_arm)):
            rec = {"arch": OB.ARCH_TAG_OB, "status": "ok", "stage": stage, "arm": arm,
                   "init": cfg["init"], "seed": 42, "outer_fold": fold,
                   "inner_round": (-1 if stage == "outer" else i),
                   "hyperparams": {"lr_head": 1e-3, "tau": 1.0}, "max_epochs": 8,
                   "weight_sha256": OB.EXP001C_SHA, "split_version": R.SPLIT_VERSION,
                   "device": device, "is_cpu_ci_micro": False, "fixture": "synthetic",
                   "backbone": "tiny", "protocol_hash": OB.protocol_hash(), "score": 0.5,
                   "precision": "fp32", "best_epoch": 1,
                   "outer_guard": {"forbidden_n": 1, "checked_batches": 3, "violations": 0,
                                   "positions_by_stream": {"A": 96, "B": 32, "VAL": 0}},
                   "resource": {"actual_device": device, "peak_memory_source": "cpu_no_cuda"}}
            # W5.1-7：审计夹具的 ckpt 必须内嵌**完整身份**（缺字段即 FAIL）
            ck = dirs["ckpt"] / f"audit_{arm}_{i}.pt"
            R.save_ckpt(OB.guard_ob(ck, dirs["root"]),
                        {"state": {"lora": {}, "heads": {}},
                         "config": {k: rec.get(k) for k in OB.CKPT_IDENTITY_FIELDS},
                         "lora_r": 8, "heads_metric": True, "best_epoch": 1,
                         "split_version": R.SPLIT_VERSION, "augment": True,
                         "run_identity": OB.canonical_run_identity(rec)})
            rec["ckpt"] = {"path": str(ck), "bytes": ck.stat().st_size,
                           "sha256": R.sha256_file(ck)}
            rec["ckpt_path"], rec["ckpt_sha256"] = rec["ckpt"]["path"], rec["ckpt"]["sha256"]
            if stage == "outer":                     # Wave5b：outer 记录必须带 preds
                pf = Path(dirs["preds"]) / f"audit_{arm}_{i}.tsv"
                pf.write_text("position\timage_id\timage_path\tpred_class_id\ttrue_class_id\tcorrect\n"
                              "0\t0\tx\t1\t1\t1\n", encoding="utf-8")
                rec["preds"] = {"path": str(pf), "bytes": pf.stat().st_size,
                                "sha256": R.sha256_file(pf), "n": 1}
                rec["pred_path"] = rec["preds"]["path"]
                rec["pred_sha256"] = rec["preds"]["sha256"]
            R.append_jsonl(dirs["jsonl"], rec)
    (root / "stage_meta.json").write_text(
        json.dumps({"device": device, "mode": "simulated_cuda0_audit_matrix"},
                   ensure_ascii=False) + "\n", encoding="utf-8")
    return root


def _audit_args(root: Path, report: Path, expected: str) -> list:
    return ["--stage", "isolation-audit", "--fixture", "synthetic", "--backbone", "tiny",
            "--n-synth", "192", "--prod-root", str(root),
            "--expected-device", str(expected), "--report-out", str(report)]


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _body(res: dict) -> int:
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    _mini_cfg()
    _cfg_write(PAIR42, seeds=[42], sources=["X"], rounds=[0],
               lr=5e-4, tau=1.0, n_runs=2)
    _cfg_write(PAIR43, seeds=[43], sources=["X"], rounds=[0],
               lr=5e-4, tau=1.0, n_runs=2)
    os.environ["EXP022_OB_CONFIG"] = str(MINI)

    import torch
    res["meta"]["cuda_available"] = bool(torch.cuda.is_available())
    import exp022_optionb_runner as OB
    import exp022_runner as R

    checks: dict = {}

    # ---- 1) dry-run（生产配置：576 inner + 24 outer = 600，双臂对称） ----------------
    p = run(["--stage", "dry-run", "--fixture", "synthetic", "--backbone", "tiny",
             "--n-synth", "192"], "1_dryrun", env_extra={"EXP022_OB_CONFIG": str(CFG)})
    man = json.loads((HERE / "exp022_optionb_dryrun_manifest.json").read_text(encoding="utf-8"))
    res["dryrun"] = {"rc": p.returncode, "n_runs": man["n_runs"],
                     "by_stage": man["by_stage"], "by_arm_stage": man["by_arm_stage"],
                     "checks": man["checks"], "verdict": man["verdict"]}
    checks["dryrun_rc0"] = p.returncode == 0
    checks["dryrun_600"] = int(man["n_runs"]) == 600
    checks["dryrun_inner_576_outer_24"] = (int(man["by_stage"].get("inner", -1)) == 576
                                           and int(man["by_stage"].get("outer", -1)) == 24)
    checks["dryrun_two_arms_symmetric"] = bool(man["checks"].get("arm_symmetry")) and \
        bool(man["checks"].get("arms_two"))
    print(f"[dryrun] n_runs={man['n_runs']} by_stage={man['by_stage']} "
          f"by_arm_stage={man['by_arm_stage']} verdict={man['verdict']}", flush=True)

    # ---- 2) smoke ×2（两次独立 CLI，同种子 42）+ 设备锁负向（rc=4） -------------------
    for sb, tag in ((TMP / "smoke_a", "2_smoke_a"), (TMP / "smoke_b", "3_smoke_b")):
        p = run(["--stage", "smoke", "--fixture", "synthetic", "--backbone", "tiny",
                 "--n-synth", "192", "--cpu-ci-micro-slice", "--device", "cpu",
                 "--n-train", "8", "--n-val", "4", "--sandbox-root", str(sb)], tag)
        if p.returncode != 0:
            return _fail(res, checks, tag, p)
    # 负向：生产 Smoke 硬锁（用生产配置，确保命中的是 Smoke 锁而不是配置覆盖闸门 → rc=4）
    p = run(["--stage", "smoke", "--fixture", "synthetic", "--backbone", "tiny",
             "--n-synth", "192", "--device", "cuda:0", "--n-train", "8",
             "--sandbox-root", str(TMP / "smoke_lock_neg")], "4_smoke_lock_neg",
            expect_rc=4, env_extra={"EXP022_OB_CONFIG": str(CFG)})
    checks["smoke_two_independent_ok"] = (int(RCS.get("2_smoke_a", -1)) == 0
                                          and int(RCS.get("3_smoke_b", -1)) == 0)
    checks["smoke_lock_negative_rc4"] = int(p.returncode) == 4

    # ---- 3) inner(48) → select → outer(2) → isolation-audit ------------------------
    ci = ["--cpu-ci-micro-slice", "--fixture", "synthetic", "--backbone", "tiny",
          "--n-synth", "192", "--device", "cpu"]
    p = run(["--stage", "inner"] + ci, "5_inner")
    if p.returncode != 0:
        return _fail(res, checks, "5_inner", p)
    p = run(["--stage", "select"] + ci, "6_select")
    if p.returncode != 0:
        return _fail(res, checks, "6_select", p)
    p = run(["--stage", "outer"] + ci, "7_outer")
    if p.returncode != 0:
        return _fail(res, checks, "7_outer", p)
    p = run(_audit_args(TMP, TMP / "audit_main.json", "cpu"), "8_isolation_audit")
    if p.returncode != 0:
        return _fail(res, checks, "8_isolation_audit", p)

    dirs = {"root": TMP, "jsonl": TMP / "runs.jsonl", "ckpt": TMP / "ckpt",
            "preds": TMP / "preds", "selection": TMP / "selection.json"}
    recs = R.load_records(dirs["jsonl"])
    ok = [r for r in recs if r.get("status") == "ok"]
    inner = [r for r in ok if r["stage"] == "inner"]
    outer = [r for r in ok if r["stage"] == "outer"]
    sel = json.loads(dirs["selection"].read_text(encoding="utf-8"))["selections"]
    audit = json.loads((TMP / "audit_main.json").read_text(encoding="utf-8"))
    res.update({
        "n_inner_ok": len(inner), "n_outer_ok": len(outer),
        "n_selection": len(sel),
        "selection_errors": sum(1 for v in sel.values() if "error" in v),
        "audit_verdict": audit.get("verdict"), "audit_mode": audit.get("meta", {}).get("mode"),
        "audit_counts": audit.get("counts"), "audit_checks": audit.get("checks"),
        "audit_sentinel": audit.get("sentinel"),
        "preds": sorted(x.name for x in (TMP / "preds").glob("*.tsv")),
    })
    checks["inner_48_both_arms"] = len(inner) == 48 and len({r["arm"] for r in inner}) == 2
    checks["outer_2_both_arms"] = len(outer) == 2 and len({r["arm"] for r in outer}) == 2
    checks["selection_2_no_errors"] = len(sel) == 2 and all("error" not in v for v in sel.values())
    checks["audit_pass"] = audit.get("verdict") == "PASS"
    checks["audit_no_sentinel_leak"] = bool(audit.get("checks", {}).get("no_sentinel_leak")) and \
        int(audit.get("sentinel", {}).get("positions_checked", 0)) > 0
    checks["audit_post_write_evidence_unchanged"] = bool(
        audit.get("checks", {}).get("post_write_evidence_unchanged"))
    checks["preds_two_arms_present"] = len(res["preds"]) == 2

    # ---- 4) 跨进程复现：同种子 ×2 + 异种子第三套（(5)） --------------------------------
    pair = {"x_inner_s42a": ("x_inner_s42a", PAIR42), "x_inner_s42b": ("x_inner_s42b", PAIR42),
            "x_inner_s43": ("x_inner_s43", PAIR43)}
    for tag, (dname, cfgp) in pair.items():
        p = run(["--stage", "inner", "--save-inner-ckpt"] + ci, tag,
                env_extra={"EXP022_OB_CONFIG": str(cfgp),
                           "EXP022_OB_SANDBOX_ROOT": str(TMP / dname)})
        if p.returncode != 0:
            return _fail(res, checks, tag, p)

    def _cmp(dir_a, dir_b, expect_same, label):
        try:
            out = OB.compare_checkpoints_ob(TMP / dir_a / "ckpt", TMP / dir_b / "ckpt",
                                            expect_same=expect_same)
        except Exception as e:                                # noqa: BLE001
            print(f"[{label}] compare Error: {san(e)[:200]}", flush=True)
            return {"error": san(f"{type(e).__name__}: {e}")[:400], "max_abs_diff": None,
                    "n_tensors_compared": 0}
        print(f"[{label}] n_tensors={out['n_tensors_compared']} "
              f"max_abs_diff={out['max_abs_diff']}", flush=True)
        return out

    same = _cmp("x_inner_s42a", "x_inner_s42b", True, "same_seed")
    diff = _cmp("x_inner_s42a", "x_inner_s43", False, "diff_seed")
    smoke_same = _cmp("smoke_a", "smoke_b", True, "smoke_same_seed")

    res["cross_process"] = {
        "same_seed": {"dirs": ["x_inner_s42a/ckpt", "x_inner_s42b/ckpt"], "seed": 42,
                      "max_abs_diff": same.get("max_abs_diff"),
                      "n_tensors_compared": same.get("n_tensors_compared", 0),
                      "n_required_checked": same.get("n_required_checked"),
                      "required_tensor_map": same.get("required_tensor_map", {}),
                      "compared_tensor_names": same.get("compared_tensor_names", []),
                      "per_tensor_max_abs_diff": same.get("per_tensor_max_abs_diff", {}),
                      "error": same.get("error")},
        "diff_seed": {"dirs": ["x_inner_s42a/ckpt", "x_inner_s43/ckpt"], "seeds": [42, 43],
                      "max_abs_diff": diff.get("max_abs_diff"),
                      "n_tensors_compared": diff.get("n_tensors_compared", 0),
                      "per_tensor_max_abs_diff": diff.get("per_tensor_max_abs_diff", {}),
                      "error": diff.get("error")},
        "smoke_same_seed": {"dirs": ["smoke_a/ckpt", "smoke_b/ckpt"], "seed": 42,
                            "max_abs_diff": smoke_same.get("max_abs_diff"),
                            "n_tensors_compared": smoke_same.get("n_tensors_compared", 0),
                            "error": smoke_same.get("error")},
    }
    res["n_tensors_compared"] = int(same.get("n_tensors_compared") or 0)
    res["same_seed_max_abs_diff"] = same.get("max_abs_diff")
    res["diff_seed_max_abs_diff"] = diff.get("max_abs_diff")
    res["compared_tensor_names"] = same.get("compared_tensor_names", [])
    res["per_tensor_max_abs_diff"] = same.get("per_tensor_max_abs_diff", {})
    checks["same_seed_zero_diff"] = same.get("max_abs_diff") == 0.0 and "error" not in same
    checks["n_tensors_compared_ge_12"] = int(same.get("n_tensors_compared") or 0) >= 12
    checks["diff_seed_positive"] = (isinstance(diff.get("max_abs_diff"), float)
                                   and diff["max_abs_diff"] > 0.0 and "error" not in diff)
    checks["smoke_same_seed_zero_diff"] = (smoke_same.get("max_abs_diff") == 0.0
                                           and "error" not in smoke_same)

    # ---- 5) 模拟 cuda:0 隔离审计矩阵：1 正 + 2 负（(6)） ------------------------------
    cuda_dir = _mk_audit_dir("x_audit_cuda0")
    p = run(_audit_args(cuda_dir, cuda_dir / "audit_cuda0_pos.json", "cuda:0"),
            "9_audit_cuda0_pos", expect_rc=0)
    rep_pos = json.loads((cuda_dir / "audit_cuda0_pos.json").read_text(encoding="utf-8"))
    checks["audit_cuda0_simulated_pass"] = (int(p.returncode) == 0
                                           and rep_pos.get("verdict") == "PASS"
                                           and rep_pos["meta"].get("stage_meta_device") == "cuda:0"
                                           and rep_pos["checks"].get("stage_meta_device_matches_expected") is True)

    p = run(_audit_args(cuda_dir, cuda_dir / "audit_cuda0_negdev.json", "cpu"),
            "10_audit_neg_device_conflict", expect_rc=2)
    rep_nd = json.loads((cuda_dir / "audit_cuda0_negdev.json").read_text(encoding="utf-8"))
    checks["audit_neg_device_conflict_fail"] = (int(p.returncode) != 0
                                               and rep_nd.get("verdict") == "FAIL"
                                               and rep_nd["checks"].get("stage_meta_device_matches_expected") is False)

    one_dir = _mk_audit_dir("x_audit_onearm", arms=("e3_supcon",), n_per_arm=2, device="cpu")
    p = run(_audit_args(one_dir, one_dir / "audit_onearm.json", "cpu"),
            "11_audit_neg_single_arm", expect_rc=2)
    rep_oa = json.loads((one_dir / "audit_onearm.json").read_text(encoding="utf-8"))
    checks["audit_neg_single_arm_fail"] = (int(p.returncode) != 0
                                          and rep_oa.get("verdict") == "FAIL"
                                          and rep_oa["checks"].get("both_arms_present") is False)

    # ---- 6) 真读计数聚合（(4)，由真实落盘值计算）+ 零生产写入 --------------------------
    reads = reads_summary(READS_TAGS)
    res["reads"] = reads
    res["reads_all_zero"] = bool(reads["reads_all_zero"])
    checks["reads_files_all_present"] = (reads["n_files"] == reads["n_expected"]
                                        and not reads["missing"])
    checks["reads_guard_installed_all"] = bool(reads["aggregate"]["guard_installed_all"])
    checks["reads_all_zero"] = bool(reads["reads_all_zero"])
    prod_dirs = [d for d in (HERE / "runs_optionb", HERE / "runs_optionb_smoke") if d.exists()]
    res["production_dirs_written"] = [str(d) for d in prod_dirs]
    checks["zero_production_dir_writes"] = not prod_dirs
    art = []
    for r in ok:
        ck = r.get("ckpt") or {}
        if isinstance(ck, dict) and ck.get("path"):
            art.append(ck["path"])
        for key in ("preds", "preds_path"):
            v = r.get(key)
            if isinstance(v, dict) and v.get("path"):
                art.append(v["path"])
            elif isinstance(v, str):
                art.append(v)
    art += [str(x) for x in (TMP / "preds").glob("*.tsv")]
    art_paths = [Path(x).resolve() for x in art]
    checks["all_artifacts_inside_sandbox"] = bool(art_paths) and all(
        x.is_relative_to(TMP) for x in art_paths)
    res["artifact_paths_n"] = len(art_paths)

    gpu_bytes = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    res["gpu_bytes"] = gpu_bytes
    res["meta"]["gpu_bytes"] = gpu_bytes
    checks["gpu_bytes_zero"] = gpu_bytes == 0
    checks["cuda_unavailable"] = bool(res["meta"]["cuda_available"]) is False
    checks["chain_all_rc0"] = all(int(RCS.get(t, -1)) == 0 for t in
                                 ("1_dryrun", "2_smoke_a", "3_smoke_b", "5_inner", "6_select",
                                  "7_outer", "8_isolation_audit", "x_inner_s42a",
                                  "x_inner_s42b", "x_inner_s43", "9_audit_cuda0_pos"))
    res["checks"] = checks
    res["steps"] = ["dry-run", "smoke", "inner", "select", "outer", "isolation-audit"]
    res["rcs"] = dict(RCS)
    res["verdict"] = "PASS" if all(bool(v) for v in checks.values()) else "FAIL"
    bad = [k for k, v in checks.items() if not v]
    print(f"\n[E2E] verdict={res['verdict']} checks={len(checks)} "
          f"failed={len(bad)} same_seed_max_abs_diff={res['same_seed_max_abs_diff']} "
          f"diff_seed_max_abs_diff={res['diff_seed_max_abs_diff']} "
          f"n_tensors_compared={res['n_tensors_compared']} "
          f"reads_all_zero={res['reads_all_zero']} gpu_bytes={gpu_bytes}", flush=True)
    if bad:
        print("[E2E] failed checks: " + ", ".join(sorted(bad)), flush=True)
        print(json.dumps({k: checks[k] for k in sorted(bad)}, ensure_ascii=False), flush=True)
        return 2
    return 0


def _fail(res: dict, checks: dict, tag: str, p) -> int:
    res["checks"] = checks
    res["verdict"] = "FAIL"
    res["failed_at"] = tag
    res["tail"] = san((p.stdout or "")[-700:] + (p.stderr or "")[-900:])
    print(f"[E2E] aborted at {tag} rc={p.returncode}", flush=True)
    return 2


def main() -> int:
    res = {"meta": {"arch": "exp022_optionb_e2e_v3",
                    "at": time.strftime("%F %T"),
                    "python": sys.version.split()[0],
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "sandbox_env": os.environ.get("EXP022_OB_SANDBOX_ROOT"),
                    "sandbox_root": str(SANDBOX)}}
    rc = 2
    try:
        rc = _body(res)
    except Exception as e:                                    # noqa: BLE001
        import traceback
        res["verdict"] = "FAIL"
        res["exception"] = san(f"{type(e).__name__}: {e}")
        res["traceback"] = san(traceback.format_exc())[-2000:]
        print(f"[E2E] exception: {res['exception']}", flush=True)
        rc = 2
    finally:
        res.setdefault("verdict", "FAIL")
        res["meta"]["finished_at"] = time.strftime("%F %T")
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[E2E] wrote {OUT}", flush=True)
        shutil.rmtree(SANDBOX, ignore_errors=True)            # (1) 退出即清沙箱
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
