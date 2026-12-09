"""头部挂载口径校验（GPU1 空闲卡，1 epoch）：两头部恒挂载 + λ=0 冻结度量头 + 参数量断言。"""

from __future__ import annotations

import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import numpy as np

import stage1_v2 as S

EXPECT = {"E0": 90742, "E1": 90742 + 18432, "E2": 90742 + 98432 + 18432}


def main() -> int:
    sd, z, buckets = S.load_prep()
    r = S.inner_rounds(sd, z)[0]
    out = {"round": f"outer={r['outer']} val={r['inner_val']}", "runs": {}, "checks": {}}
    for arm, lr_, lam in (("E0", None, 0.0), ("E1", 4, 0.0), ("E2", 4, 0.3)):
        res = S.train_run(sd, buckets, arm=arm, lora_r=lr_, lam_cc=lam, train_pos=r["train"],
                          epochs=1, seed=42, val_pos=r["val"], val_subset=r["C_eval"],
                          mask_classes=r["C_train"], verbose=False, need_state=True)
        ha = res["head_audit"]
        out["runs"][arm] = {"head_audit": ha, "n_trainable": res["n_trainable"],
                            "grad_pass": res["grad_audit"]["pass"],
                            "expected": EXPECT[arm]}
        # rebuild_model 往返一致性（两个头都能装回）
        model, heads = S.rebuild_model(res["state"], lr_, use_metric=True)
        pred, _ = S.predict(model, heads, r["val"][:64], sd["labels"], "cuda:0")
        out["runs"][arm]["rebuild_predict_ok"] = bool(len(pred) == 64)
        del model, heads
        import torch
        torch.cuda.empty_cache()
        print(f"  {arm}: heads={json.dumps(ha)} n_trainable={res['n_trainable']} "
              f"(expect {EXPECT[arm]}) grad_pass={res['grad_audit']['pass']}", flush=True)

    out["checks"]["two_heads_mounted_all_arms"] = all(
        v["head_audit"]["cls_params"] == 90742 and v["head_audit"]["metric_params"] == 98432
        for v in out["runs"].values())
    out["checks"]["metric_frozen_when_lambda0"] = (
        out["runs"]["E0"]["head_audit"]["metric_trainable"] is False
        and out["runs"]["E1"]["head_audit"]["metric_trainable"] is False
        and out["runs"]["E2"]["head_audit"]["metric_trainable"] is True)
    out["checks"]["params_exact"] = all(v["n_trainable"] == v["expected"]
                                        for v in out["runs"].values())
    out["checks"]["grad_freeze_ok"] = all(v["grad_pass"] for v in out["runs"].values())
    out["checks"]["rebuild_ok"] = all(v["rebuild_predict_ok"] for v in out["runs"].values())
    out["verdict"] = "PASS" if all(out["checks"].values()) else "FAIL"
    (S.W / "stage1_v2_head_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    print("MARKER_BEGIN")
    print(json.dumps(out["checks"], ensure_ascii=False, indent=2))
    print("verdict:", out["verdict"])
    print("MARKER_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
