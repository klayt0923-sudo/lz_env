#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自动生成实验回执 `experiments/<编号>/RECEIPT.md`（零第三方依赖）。

它做的事情只有一件：把**机器能查证的部分**全部自动填好，把**只有人/智能体能判断的部分**
（结论、Bad Case、下一步建议）显式标成 `TBD`，避免出现“看起来填完了其实没填”的假回执。

自动填写：
    实验编号 / 名称 / 状态 / 分支 / Git Commit SHA / 远程分支 / 起止时间 / 机器与 GPU /
    指定显卡 / 冒烟测试结论（读 smoke_result.json）/ `git diff --stat` /
    指标对比表（`--metrics` + `--baseline`）/ 训练趋势与异常日志摘要 / 提交自查清单

保留 TBD：
    结论速览、关键 diff 说明、Bad Case、下一步建议、对论文写作的贡献

用法：
    # 最基本：自动找最新的 train_*.log 和 smoke_*.log
    python scripts/make_receipt.py --exp E001

    # 带指标对比（Δ 由脚本算）
    python scripts/make_receipt.py --exp E001 --metrics runs/E001/metrics.json \\
        --baseline runs/E000/metrics.json --status success

    # 跑完直接提交并推送（run_and_shutdown.sh 里就是这么调的）
    python scripts/make_receipt.py --exp E001 --log train.log --exit-code 0 --commit-and-push

退出码：0 成功（含“部分字段 TBD”）；1 参数/环境错误；2 无法定位实验目录。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
TBD = "`TBD`（待人工/智能体填写）"

# 日志里出现这些字样即判定失败（顺序有意义：先具体后泛化）
FAIL_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"out of memory", "CUDA OOM（显存溢出）"),
    (r"OutOfMemoryError", "CUDA OOM（显存溢出）"),
    (r"Traceback \(most recent call last\)", "Python 异常（traceback）"),
    (r"RuntimeError", "RuntimeError"),
    (r"shape mismatch|size mismatch|expected.*got", "维度/shape 不匹配"),
    (r"\bKilled\b|Segmentation fault", "进程被杀（OOM killer / segfault）"),
)
WARN_RE = re.compile(r"\b(WARNING|WARN)\b")
ERROR_RE = re.compile(r"\b(ERROR|CRITICAL|FATAL)\b")
NAN_RE = re.compile(r"\bnan\b", re.I)
NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
SERIES_RE = re.compile(rf"([A-Za-z][\w./@-]*(?:loss|ppl|acc|acc@\d|f1|auc|score|bleu|rouge)\w*)\s*[=:]\s*{NUM}", re.I)
STEP_RE = re.compile(r"\b(?:global_)?step[s]?\s*[=: ]\s*(\d+)", re.I)
EPOCH_RE = re.compile(r"\bepoch[s]?\s*[=: ]\s*(\d+)", re.I)
RESUME_RE = re.compile(r"(resum|load(?:ed|ing)?)[^\n]{0,120}", re.I)


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def sh(cmd: Sequence[str], cwd: Optional[Path] = None, timeout: int = 30) -> str:
    """执行命令并返回 stdout（失败返回空串，绝不抛异常）。"""
    try:
        out = subprocess.run(
            list(cmd),
            cwd=str(cwd or REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return (out.stdout or "").strip()
    except Exception:
        return ""


def git(*args: str, timeout: int = 30) -> str:
    return sh(["git", *args], timeout=timeout)


def newest(paths: Sequence[Path]) -> Optional[Path]:
    items = [p for p in paths if p.is_file()]
    if not items:
        return None
    return max(items, key=lambda p: p.stat().st_mtime)


def resolve_exp_dir(exp: str) -> Optional[Path]:
    """支持 `E001` / `exp_001` / `experiments/E001` / 绝对路径。"""
    p = Path(exp)
    cands: List[Path] = []
    if p.is_absolute():
        cands.append(p)
    else:
        cands += [REPO_ROOT / exp, REPO_ROOT / "experiments" / exp]
        name = p.name
        for pref in ("exp_", "exp-", "EXP_", "exp"):
            if name.lower().startswith(pref.lower()) and name != pref:
                stem = name[len(pref):].lstrip("_-")
                cands += [
                    REPO_ROOT / "experiments" / f"E{stem}",
                    REPO_ROOT / "experiments" / f"exp_{stem}",
                ]
                break
    for c in cands:
        if c.is_dir():
            return c
    return None


def fmt_pct(v: Any) -> str:
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return str(v)


# --------------------------------------------------------------------------- #
# 运行环境 / GPU
# --------------------------------------------------------------------------- #
def env_table() -> Dict[str, str]:
    info: Dict[str, str] = {}
    info["主机"] = socket.gethostname()
    info["用户"] = os.environ.get("USER") or os.environ.get("USERNAME") or "?"
    info["OS"] = f"{platform.system()} {platform.release()}"
    info["Python"] = platform.python_version()
    info["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "(未设置)")

    smi = sh(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used",
         "--format=csv,noheader"],
        timeout=10,
    )
    if smi:
        info["nvidia-smi"] = smi.replace("\n", "; ")
    else:
        info["nvidia-smi"] = "不可用"

    if os.environ.get("DSH_TORCH_VERSION"):
        info["torch"] = os.environ["DSH_TORCH_VERSION"]
    else:
        try:
            import torch  # type: ignore

            info["torch"] = torch.__version__
            if torch.cuda.is_available():
                info["CUDA"] = torch.version.cuda or "?"
                info["GPU 数量"] = str(torch.cuda.device_count())
                info["GPU 型号"] = ", ".join(
                    torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
                )
            else:
                info["CUDA"] = "不可用（CPU only）"
        except Exception as exc:  # pragma: no cover - 取决于运行环境
            info["torch"] = f"未能导入（{type(exc).__name__}）"
    return info


# --------------------------------------------------------------------------- #
# 日志解析
# --------------------------------------------------------------------------- #
def tail(path: Path, n: int = 400) -> List[str]:
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return []
    return [ln.rstrip("\n") for ln in lines[-n:]]


def analyze_log(path: Optional[Path]) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "path": str(path) if path else None,
        "lines": 0,
        "steps": 0,
        "epochs": 0,
        "warn": 0,
        "error": 0,
        "nan": 0,
        "failures": [],
        "series": {},
        "resume_events": [],
        "tail": [],
        "first": "",
        "last": "",
    }
    if path is None or not path.is_file():
        return res

    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return res

    lines = text.splitlines()
    res["lines"] = len(lines)

    for ln in lines:
        low = ln.lower()
        for pat, label in FAIL_PATTERNS:
            if re.search(pat, ln, re.I) and label not in res["failures"]:
                res["failures"].append(label)
        if WARN_RE.search(ln):
            res["warn"] += 1
        if ERROR_RE.search(ln):
            res["error"] += 1
        if NAN_RE.search(ln) and ("loss" in low or "acc" in low or "metric" in low):
            res["nan"] += 1
        m = STEP_RE.search(ln)
        if m:
            res["steps"] = max(res["steps"], int(m.group(1)))
        m = EPOCH_RE.search(ln)
        if m:
            res["epochs"] = max(res["epochs"], int(m.group(1)))
        if RESUME_RE.search(ln):
            snippet = ln.strip()
            if len(snippet) > 160:
                snippet = snippet[:157] + "..."
            if snippet not in res["resume_events"]:
                res["resume_events"].append(snippet)
        for km in SERIES_RE.finditer(ln):
            key, val = km.group(1), km.group(2)
            try:
                fv = float(val)
            except ValueError:
                continue
            rec = res["series"].setdefault(key, {"first": fv, "last": fv, "min": fv, "max": fv, "n": 0})
            rec["last"] = fv
            rec["min"] = min(rec["min"], fv)
            rec["max"] = max(rec["max"], fv)
            rec["n"] += 1

    res["first"] = lines[0].strip() if lines else ""
    nonempty = [ln.strip() for ln in lines if ln.strip()]
    res["last"] = nonempty[-1] if nonempty else ""
    res["tail"] = nonempty[-8:]
    res["resume_events"] = res["resume_events"][-5:]
    return res


def analyze_smoke(smoke_json: Optional[Path], smoke_log: Optional[Path]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"found": False, "pass": None, "checks": [], "log": None, "json": None}
    if smoke_json and smoke_json.is_file():
        try:
            data = json.loads(smoke_json.read_text(encoding="utf-8-sig"))
            out.update(
                found=True,
                pass_=None,
            )
            out["pass"] = bool(data.get("pass", data.get("passed", False)))
            out["checks"] = data.get("checks", [])
            out["json"] = str(smoke_json)
        except Exception:
            pass
    if smoke_log and smoke_log.is_file():
        out["found"] = True
        out["log"] = str(smoke_log)
        if out["pass"] is None:
            txt = smoke_log.read_text(encoding="utf-8-sig", errors="replace")
            out["pass"] = "SMOKE: PASS" in txt or "冒烟测试：通过" in txt
    return out


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def load_metrics(path: Optional[Path]) -> Dict[str, float]:
    """支持 .json / .csv，返回 {name: value}。"""
    if path is None or not path.is_file():
        return {}
    try:
        if path.suffix.lower() == ".csv":
            import csv

            with path.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.reader(fh))
            if not rows:
                return {}
            header = rows[0]
            out: Dict[str, float] = {}
            if len(rows) == 2:  # 单行数据：name -> value
                for name, val in zip(header, rows[1]):
                    try:
                        out[name] = float(val)
                    except ValueError:
                        pass
                return out
            # 多行：第一列当作名字，其余列取最后一列数值
            for row in rows[1:]:
                if not row:
                    continue
                try:
                    out[row[0]] = float(row[-1])
                except ValueError:
                    continue
            return out
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            if isinstance(data.get("metrics"), dict):
                data = data["metrics"]
            flat: Dict[str, float] = {}
            for k, v in data.items():
                if isinstance(v, (int, float)):
                    flat[str(k)] = float(v)
                elif isinstance(v, dict) and isinstance(v.get("value"), (int, float)):
                    flat[str(k)] = float(v["value"])
            return flat
        if isinstance(data, list):
            out2: Dict[str, float] = {}
            for item in data:
                if isinstance(item, dict):
                    name = item.get("task") or item.get("name") or item.get("metric")
                    val = item.get("value", item.get("score"))
                    if name is not None and isinstance(val, (int, float)):
                        out2[str(name)] = float(val)
            return out2
    except Exception:
        pass
    return {}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build_receipt(args: argparse.Namespace) -> Tuple[str, Path]:
    exp_dir = resolve_exp_dir(args.exp)
    if exp_dir is None:
        print(f"[make_receipt] 找不到实验目录：{args.exp}", file=sys.stderr)
        raise SystemExit(2)
    exp_id = exp_dir.name

    logs_dir = exp_dir / "logs"
    log_path = Path(args.log) if args.log else newest(sorted(logs_dir.glob("train_*.log")))
    smoke_json = Path(args.smoke_json) if args.smoke_json else newest(
        [exp_dir / "smoke_result.json", *sorted(logs_dir.glob("smoke_result*.json"))]
    )
    smoke_log = Path(args.smoke_log) if args.smoke_log else newest(sorted(logs_dir.glob("smoke_*.log")))
    if log_path and not log_path.is_absolute():
        log_path = (Path.cwd() / log_path).resolve()

    log_info = analyze_log(log_path)
    smoke_info = analyze_smoke(smoke_json, smoke_log)

    # ---- 状态判定 ----
    exit_code = args.exit_code
    if exit_code is None and log_path and log_path.is_file():
        exit_code = 0 if not log_info["failures"] else 1
    if args.status:
        status = args.status.upper()
    elif exit_code not in (None, 0) or log_info["failures"]:
        status = "FAILED"
    elif log_path is None:
        status = "UNKNOWN"
    else:
        status = "SUCCESS"

    # ---- Git ----
    branch = git("rev-parse", "--abbrev-ref", "HEAD") or "?"
    sha = git("rev-parse", "HEAD") or "?"
    sha_short = sha[:7]
    upstream = git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}") or "（未设置上游）"
    commit_msg = git("log", "-1", "--format=%s") or "?"
    commit_date = git("log", "-1", "--format=%ci") or "?"

    base = args.base
    if not base:
        base = git("merge-base", "origin/main", "HEAD") or git("merge-base", "main", "HEAD") or ""
        if not base:
            base = git("rev-list", "--max-parents=0", "HEAD") or ""
    diff_stat = git("diff", "--stat", f"{base}..HEAD") if base else ""
    diff_stat_uncommitted = git("diff", "--stat", "HEAD") or ""
    status_short = git("status", "--short") or ""

    # ---- 指标 ----
    metrics = load_metrics(Path(args.metrics) if args.metrics else None)
    baseline = load_metrics(Path(args.baseline) if args.baseline else None)

    # ---- 环境 ----
    env = env_table()

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    start = log_info["first"] if log_info["first"] else "?"
    start = "".join(ch for ch in start if ch.isprintable()).strip()[:19] or "?"
    if args.started_at:
        start = args.started_at

    # ---- 组织表格 ----
    def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], align: str = "l") -> str:
        sep = {"l": "---", "r": "---:"}
        line1 = "| " + " | ".join(headers) + " |"
        line2 = "| " + " | ".join(sep.get(align, "---") for _ in headers) + " |"
        body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        return "\n".join([line1, line2, *body])

    status_rows = [
        ["冒烟测试（S1–S7）", "☑ 通过" if smoke_info["pass"] else ("☐ 未找到" if not smoke_info["found"] else "☐ 未通过"),
         f"`{Path(smoke_info['log'] or smoke_info['json']).name}`" if (smoke_info.get("log") or smoke_info.get("json")) else "—"],
        ["全量训练是否跑完预算步数", f"steps={log_info['steps'] or '?'} / epochs={log_info['epochs'] or '?'}",
         f"`{log_path.name}`" if log_path else "—"],
        ["评测是否完整（全部任务/切片）", TBD, "—"],
        ["是否触碰 sealed_test", "☑ 否（需人工复核）", "—"],
        ["是否违反铁律", "☐ 否 / ☐ 是", "—"],
    ]

    metric_keys = list(metrics.keys()) or list(baseline.keys())
    if metric_keys:
        rows = []
        for k in metric_keys:
            cur = metrics.get(k)
            base_v = baseline.get(k)
            delta = ""
            if cur is not None and base_v is not None:
                try:
                    d = float(cur) - float(base_v)
                    delta = f"{d:+.2f}"
                except (TypeError, ValueError):
                    delta = "?"
            elif cur is not None:
                delta = "—"
            judge = "—"
            if delta not in ("", "—", "?"):
                judge = "↑" if delta.startswith("+") and float(delta) > 0 else ("↓" if delta.startswith("-") else "=")
            rows.append([k, fmt_pct(base_v) if base_v is not None else "—",
                         fmt_pct(cur) if cur is not None else "—", delta, judge])
        metrics_table = md_table(["任务 / 切片", "基线 A0", "本实验", "Δ (pp)", "判定"], rows)
    else:
        metrics_table = "\n".join([
            "| 任务 / 切片 | 基线 A0 | 本实验 | Δ (pp) | 判定 |",
            "|---|---:|---:|---:|---|",
            "| task1_1 书体识别 | " + TBD + " | | | |",
            "| task1_2 同书体判断 | | | | |",
            "| task2_1 字符身份识别 | | | | |",
            "| task3_1 演化对应字符识别 | | | | |",
            "| task3_2 多图书体判断 | | | | |",
            "| **Macro 平均** | | | | |",
            "| **Micro 平均** | | | | |",
        ])

    series_rows = []
    for k, rec in sorted(log_info["series"].items()):
        if rec["n"] < 2 and k.lower() not in ("loss", "train_loss", "val_loss"):
            continue
        trend = "→ 平台"
        if rec["last"] < rec["first"] * 0.98:
            trend = "↓ 下降（good for loss）"
        elif rec["last"] > rec["first"] * 1.02:
            trend = "↑ 上升"
        series_rows.append([
            k, f"{rec['first']:.4f}", f"{rec['min']:.4f} / {rec['max']:.4f}",
            f"{rec['last']:.4f}", f"{trend}（n={rec['n']}）",
        ])
    series_table = (
        md_table(["指标", "起始", "最小 / 最大", "结束", "趋势"], series_rows)
        if series_rows
        else "\n".join([
            "| 指标 | 起始 | 最大 | 结束 | 趋势判断 |",
            "|---|---:|---:|---:|---|",
            "| train loss | " + TBD + " | | | |",
            "| val loss | | | | |",
        ])
    )

    anomaly_rows = []
    if log_info["failures"]:
        for f in log_info["failures"]:
            anomaly_rows.append([f"第 {len(anomaly_rows) + 1} 条", "ERROR/WARN", f, "训练中断或不可信", "见下方 tail"])
    if log_info["nan"]:
        anomaly_rows.append(["—", "WARN", f"检测到 {log_info['nan']} 行含 nan", "数值不稳定", "人工复核"])
    if log_info["warn"] or log_info["error"]:
        anomaly_rows.append(["—", "统计", f"WARN={log_info['warn']} 行，ERROR={log_info['error']} 行", "—", "人工归类"])
    anomaly_table = (
        md_table(["时间/step", "级别", "内容（原文摘录）", "影响", "处理"], anomaly_rows)
        if anomaly_rows
        else "全程未匹配到 WARN 以上的异常关键字（Traceback / OOM / NaN / shape mismatch）。"
    )

    tail_block = "\n".join(f"    {ln}" for ln in log_info["tail"]) or "    （日志为空）"
    resume_block = (
        "\n".join(f"- `{e}`" for e in log_info["resume_events"])
        if log_info["resume_events"]
        else "- 未在日志中检测到续训/加载 checkpoint 的记录（若为多次接力，请手工确认）"
    )

    smoke_checks = smoke_info.get("checks") or []
    if smoke_checks:
        smoke_rows = [[c.get("id", "?"), c.get("name", "?"),
                       "☑ 通过" if c.get("pass") else "☐ 未通过",
                       str(c.get("detail", ""))[:80]] for c in smoke_checks]
    else:
        smoke_rows = [[f"S{i}", "（见 scripts/smoke_test.sh 输出）", "☐ 未知", "—"] for i in range(1, 8)]
    smoke_table = md_table(["检查", "项", "结果", "备注"], smoke_rows)

    gpu_line = f"`CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}` · {env.get('GPU 型号', env.get('nvidia-smi', '?'))}"

    meta_rows = [
        ["实验编号", f"`{exp_id}`"],
        ["实验名称", args.name or TBD],
        ["实验状态", f"`{status}`"],
        ["对应 SPEC", f"[`experiments/{exp_id}/SPEC.md`](SPEC.md)"],
        ["分支", f"`{branch}`"],
        ["Git Commit", f"`{sha}`（{commit_msg}）"],
        ["Commit 时间", f"`{commit_date}`"],
        ["远程分支", f"`{upstream}`"],
        ["开始 / 结束时间", f"`{start}` → `{now}`"],
        ["实际耗时 / 卡时", TBD],
        ["执行目标（机器）", args.host_label or f"`{env['主机']}`"],
        ["GPU", gpu_line],
        ["软件环境", f"Python {env['Python']} · torch {env.get('torch', '?')} · CUDA {env.get('CUDA', '?')}"],
        ["执行者 / 智能体", args.agent or TBD],
    ]
    meta_table = md_table(["字段", "值"], meta_rows)

    env_table_md = md_table(["项", "值"], [[k, f"`{v}`"] for k, v in env.items()])

    selfcheck = "\n".join([
        f"- [{'x' if not status_short else ' '}] `git status --short` 干净（当前 {len(status_short.splitlines())} 项未提交）",
        f"- [{'x' if log_path else ' '}] 训练日志已定位：`{log_path}`" if log_path else "- [ ] 训练日志已定位",
        f"- [{'x' if smoke_info['pass'] else ' '}] 冒烟测试通过",
        "- [ ] 未提交权重 / 数据集 / 日志（`git diff --cached --stat` 人工确认）",
        f"- [{'x' if upstream != '（未设置上游）' else ' '}] 分支已推送：`{upstream}`",
    ])

    doc = f"""# RECEIPT · 实验回执 `{exp_id}`

> 本文件由 `scripts/make_receipt.py` 于 {now} 自动生成（{socket.gethostname()}）。
> 机器可查证的字段已填好；标记 {TBD} 的部分必须由人或智能体补齐后再提交。
> 模板见 [`experiments/TEMPLATE_RECEIPT.md`](../TEMPLATE_RECEIPT.md)。

## 0. 元信息

{meta_table}

### 0.1 结论速览（三句话以内）

- **做了什么**：{TBD}
- **结果如何**：{TBD}
- **下一步**：{TBD}

---

## 1. 实验状态

{md_table(["检查项", "结果", "证据"], status_rows)}

> 状态判定：`--exit-code {exit_code}` + 日志失败关键字（{("、".join(log_info["failures"]) or "无")}）。
> 若为 PARTIAL/FAILED/ABORTED，请在此写清停在哪一步：{TBD}

---

## 2. Git Commit 与 `git diff --stat`

**Commit**：`{sha}` — {commit_msg}
**Base**：`{base or "?"}`

```text
{diff_stat or "（相对 base 无差异）"}
```

未提交改动：

```text
{diff_stat_uncommitted or "（工作区干净）"}
```

### 2.1 关键 diff 摘要（人读版）

{TBD}

### 2.2 复现命令

```bash
git checkout {sha_short}
export CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}
python scripts/ensure_resume.py --ckpt-dir checkpoints/{exp_id} --mode auto
# 按 SPEC 的启动命令执行；续训请用 --resume auto
```

---

## 3. 指标对比

### 3.1 主结果：vs 基线

{metrics_table}

> 指标来源：`--metrics {"、".join(args.metrics) if isinstance(args.metrics, list) else (args.metrics or "未提供")}` ·
> 基线：`{args.baseline or "未提供"}`。未提供指标文件时保留空表，需人工填写。

### 3.2 消融矩阵结果

{TBD}

### 3.3 稳健性

| 项 | 值 | 说明 |
|---|---|---|
| 种子数 | {TBD} | |
| 均值 ± 标准差 | | |
| 显著性 / 置信区间 | | |

---

## 4. 训练趋势与异常日志摘要

日志：`{log_path}` · 总行数 {log_info['lines']} · 最大 step {log_info['steps'] or '?'} · 最大 epoch {log_info['epochs'] or '?'}

### 4.1 趋势

{series_table}

### 4.2 异常日志摘要

{anomaly_table}

```text
{tail_block}
```

### 4.3 断点续训接力记录

{resume_block}

### 4.4 冒烟测试结论

{smoke_table}

### 4.5 运行环境（自动采集）

{env_table_md}

---

## 5. 典型 Bad Case

至少 3 条，说明错在哪、为什么错、是否属于本次假设范围。

| # | 样本 ID / 路径 | 真值 | 预测 | 错误类型 | 归因分析 | 是否支持假设 |
|---|---|---|---|---|---|---|
| 1 | {TBD} | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |

---

## 6. 下一步建议

### 6.1 结论与假设的关系

{("- 假设状态：" + TBD)}

### 6.2 具体后续实验

| 编号 | 建议实验 | 动机 | 预期收益 | 优先级 |
|---|---|---|---|---|
| {TBD} | | | | |

### 6.3 风险与阻塞

{TBD}

### 6.4 对论文写作的贡献

> {TBD}

---

## 7. 提交自查

{selfcheck}

> 自动检查只覆盖前 3 项；`git diff --cached --stat` 必须人工确认不含权重、数据集、日志。
"""

    out = Path(args.out) if args.out else exp_dir / "RECEIPT.md"
    return doc, out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="自动生成 experiments/<编号>/RECEIPT.md")
    ap.add_argument("--exp", required=True, help="实验编号或目录，如 E001 / exp_001 / experiments/E001")
    ap.add_argument("--name", default="", help="实验名称（写进元信息）")
    ap.add_argument("--log", default="", help="训练日志路径（默认取 logs/train_*.log 最新一份）")
    ap.add_argument("--smoke-log", default="", help="冒烟日志（默认 logs/smoke_*.log 最新一份）")
    ap.add_argument("--smoke-json", default="", help="冒烟结果 json（默认 logs/smoke_result*.json）")
    ap.add_argument("--metrics", default=None, help="本次实验指标文件（json/csv）")
    ap.add_argument("--baseline", default=None, help="基线指标文件（json/csv），用于自动算 Δ")
    ap.add_argument("--status", default="", choices=["", "success", "partial", "failed", "aborted", "unknown"])
    ap.add_argument("--exit-code", type=int, default=None, help="训练进程退出码（决定 SUCCESS/FAILED）")
    ap.add_argument("--base", default="", help="diff 的基准 ref（默认 merge-base origin/main HEAD）")
    ap.add_argument("--host-label", default="", help='执行目标标注，如 "lab-3090 | CUDA_VISIBLE_DEVICES=2"')
    ap.add_argument("--agent", default="", help="执行者/智能体名称")
    ap.add_argument("--started-at", default="", help="开始时间（默认取日志首行）")
    ap.add_argument("--out", default="", help="输出路径（默认 <exp>/RECEIPT.md）")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写文件")
    ap.add_argument("--commit-and-push", action="store_true",
                    help="写完后 git add RECEIPT.md + commit + push（run_and_shutdown.sh 使用）")
    args = ap.parse_args(argv)

    doc, out = build_receipt(args)

    if args.dry_run:
        print(doc)
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"[make_receipt] 已生成 {out}", file=sys.stderr)

    if args.commit_and_push:
        rel = str(out.relative_to(REPO_ROOT)) if str(out).startswith(str(REPO_ROOT)) else str(out)
        sh(["git", "add", rel])
        # 提交前门禁（AGENT_RULES §2.2：单文件 >10MB 或重资产一律拦截）
        guard = subprocess.run(
            [sys.executable, "scripts/guard_commit.py"],
            cwd=str(REPO_ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        if guard.returncode != 0:
            print("[make_receipt] guard 拦截，跳过提交：\n" + (guard.stderr or guard.stdout),
                  file=sys.stderr)
            return 0
        msg = f"exp({Path(args.exp).name}): auto receipt [{datetime.now():%Y-%m-%d %H:%M}]"
        r = subprocess.run(["git", "commit", "-m", msg], cwd=str(REPO_ROOT),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(f"[make_receipt] commit 失败（可能无改动）：{(r.stderr or r.stdout).strip()[:300]}",
                  file=sys.stderr)
        pushed = False
        for attempt in range(1, 4):
            p = subprocess.run(["git", "push"], cwd=str(REPO_ROOT),
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            if p.returncode == 0:
                pushed = True
                break
            print(f"[make_receipt] push 第 {attempt} 次失败：{(p.stderr or '').strip()[:300]}", file=sys.stderr)
        print(f"[make_receipt] push {'成功' if pushed else '失败（回执已落盘，联网后手动 push）'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
