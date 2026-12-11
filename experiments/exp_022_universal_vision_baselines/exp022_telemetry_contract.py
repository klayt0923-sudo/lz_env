"""EXP022 GPU 资源与峰值显存遥测契约测试（交付件 #7，纯 CPU，**不触碰真实 CUDA**）。

通过注入 fake `cuda_api`，逐条断言 `ResourceTelemetry` 的调用**顺序契约**：

    enter → synchronize → reset_peak_memory_stats → t0
    exit  → synchronize → elapsed → max_memory_allocated → max_memory_reserved → gpu_name

并断言：
* 返回字段完整（`actual_device / gpu_name / elapsed_sec / max_memory_allocated_bytes /
  max_memory_reserved_bytes / cuda_call_order / cuda_synchronized / peak_memory_source`）；
* 异常路径下依然走完 exit（不留半条记录）；
* CPU 设备下**不产生任何 CUDA 调用**，字段如实记 `cpu / None / 0 / 0`；
* 生产 `stage_run` 每条 run 都包在 `with ResourceTelemetry(device)` 内（静态断言）。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp022_runner as R                                        # noqa: E402

OUT = HERE / "exp022_telemetry_contract.json"
res: dict = {"meta": {"arch": "exp022_telemetry_contract_v1",
                      "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                      "note": "fake cuda_api 注入；本测试不导入/不调用真实 torch.cuda 运行路径"}}


def rec(k, ok, detail=None):
    res[k] = {"PASS": bool(ok) if ok is not None else None,
              **({"detail": detail} if detail is not None else {})}
    print(f"  [{'PASS' if ok else 'FAIL'}] {k} -> "
          f"{json.dumps(detail, ensure_ascii=False)[:320]}", flush=True)


class FakeCuda:
    """记录调用顺序的假 CUDA 后端（绝不触发真实 CUDA）。"""

    def __init__(self, alloc=1048576, reserved=2097152, name="FakeGPU-A100"):
        self.log: list[str] = []
        self.alloc, self.reserved, self.name = alloc, reserved, name

    def synchronize(self):
        self.log.append("synchronize")

    def reset_peak_memory_stats(self):
        self.log.append("reset_peak_memory_stats")

    def max_memory_allocated(self):
        self.log.append("max_memory_allocated")
        return self.alloc

    def max_memory_reserved(self):
        self.log.append("max_memory_reserved")
        return self.reserved

    def gpu_name(self):
        self.log.append("gpu_name")
        return self.name


def main() -> int:
    import torch
    FAKE_ORDER = ["synchronize", "reset_peak_memory_stats", "synchronize",
                  "max_memory_allocated", "max_memory_reserved", "gpu_name"]

    # ---------- 1. CUDA 契约（fake） ----------
    fc = FakeCuda()
    with R.ResourceTelemetry("cuda:0", cuda_api=fc) as tel:
        time.sleep(0.01)
    rep = tel.report()
    rec("cuda_call_order_contract", fc.log == FAKE_ORDER,
        {"expected": FAKE_ORDER, "actual": fc.log})
    need = ("actual_device", "gpu_name", "elapsed_sec", "max_memory_allocated_bytes",
            "max_memory_reserved_bytes", "cuda_call_order", "cuda_synchronized",
            "peak_memory_source")
    rec("cuda_report_fields_complete", all(k in rep for k in need)
        and rep["actual_device"] == "cuda:0" and rep["gpu_name"] == "FakeGPU-A100"
        and rep["max_memory_allocated_bytes"] == fc.alloc
        and rep["max_memory_reserved_bytes"] == fc.reserved
        and rep["cuda_synchronized"] is True
        and rep["peak_memory_source"] == "torch.cuda.max_memory_*"
        and isinstance(rep["elapsed_sec"], float) and rep["elapsed_sec"] > 0,
        {k: rep[k] for k in need})
    rec("cuda_reset_peak_between_synchronizes",
        rep["cuda_call_order"][:2] == ["synchronize", "reset_peak_memory_stats"]
        and rep["cuda_call_order"][2] == "synchronize",
        {"order": rep["cuda_call_order"]})

    # ---------- 2. 异常路径仍然收尾 ----------
    fc2 = FakeCuda()
    raised = False
    try:
        with R.ResourceTelemetry("cuda:1", cuda_api=fc2) as tel2:
            raise RuntimeError("boom")
    except RuntimeError:
        raised = True
    rep2 = tel2.report()
    rec("exception_path_still_records_and_synchronizes",
        raised and rep2["cuda_call_order"] == FAKE_ORDER
        and fc2.log == FAKE_ORDER
        and isinstance(rep2["elapsed_sec"], float) and rep2["max_memory_allocated_bytes"] > 0,
        {"calls": rep2["calls"] if "calls" in rep2 else rep2["cuda_call_order"],
         "fake_log": fc2.log, "elapsed": rep2["elapsed_sec"]})

    # ---------- 3. CPU 契约：零 CUDA 调用 ----------
    cpu = R.ResourceTelemetry("cpu")
    with cpu as tc:
        time.sleep(0.005)
    repc = tc.report()
    rec("cpu_no_cuda_calls_and_zero_fields",
        repc["actual_device"] == "cpu" and repc["gpu_name"] is None
        and repc["max_memory_allocated_bytes"] == 0 and repc["max_memory_reserved_bytes"] == 0
        and repc["cuda_call_order"] == [] and repc["cuda_synchronized"] is False
        and repc["peak_memory_source"] == "cpu_no_cuda"
        and isinstance(repc["elapsed_sec"], float),
        {k: repc[k] for k in need})

    # ---------- 4. 生产接线静态断言 ----------
    src = (HERE / "exp022_runner.py").read_text(encoding="utf-8")
    wraps = "with ResourceTelemetry(device) as tel:" in src
    records = ('rec["resource"] = tel.stop()' in src) or ('rec["resource"] = tel.report()' in src)
    rec("stage_run_wraps_every_run_with_telemetry", wraps and records,
        {"with_block": wraps, "record_field": records,
         "uses_idempotent_stop": 'rec["resource"] = tel.stop()' in src})
    rec("real_cuda_adapter_uses_required_apis",
        all(t in src for t in ("torch.cuda.synchronize", "torch.cuda.reset_peak_memory_stats",
                               "torch.cuda.max_memory_allocated", "torch.cuda.max_memory_reserved")),
        {"note": "真实适配器 _RealCuda 只在 device 为 cuda* 时构造（本轮纯 CPU 不触发）"})

    # ---------- 5. 真实 CPU 遥测可被 JSONL 消费 ----------
    r = R.ResourceTelemetry("cpu")
    with r:
        pass
    rep3 = r.report()
    rec("report_is_json_serializable", json.loads(json.dumps(rep3)) == rep3,
        {"sample": rep3})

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
            print("  FAIL:", k, v.get("detail"))
    return 0 if res["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
