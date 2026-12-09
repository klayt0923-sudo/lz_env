"""E2（L_CC 路径）预热校验：在空闲 GPU1 上跑 2 epoch，验损失/诊断/梯度比/无 NaN。

不产出任何交付数字，只为在 Phase B 正式开跑前确认 `l_cc` 的三重反向诊断路径不炸。
"""

from __future__ import annotations

import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import numpy as np

import stage1_v2 as S


def main() -> int:
    sd, z, buckets = S.load_prep()
    r = S.inner_rounds(sd, z)[0]
    out = {"round": f"outer={r['outer']} val={r['inner_val']}", "checks": {}}
    for lam in (0.3, 1.0):
        res = S.train_run(sd, buckets, arm="E2", lora_r=4, lam_cc=lam, train_pos=r["train"],
                          epochs=2, seed=42, val_pos=r["val"], val_subset=r["C_eval"],
                          mask_classes=r["C_train"], verbose=True, diag_every=20)
        last = res["curve"][-1]
        fin = all(np.isfinite([c["loss"] for c in res["curve"]]))
        out[f"lam{lam}"] = {"l_cc": last["l_cc"], "loss": last["loss"],
                            "C_eval": last["inner_C_eval_macro_f1"],
                            "diag": res["diag"], "all_finite": bool(fin),
                            "n_trainable": res["n_trainable"]}
        print(f"  lam={lam}: l_cc={last['l_cc']:.4f} loss={last['loss']:.4f} "
              f"C_eval={last['inner_C_eval_macro_f1']:.4f} diag={json.dumps(res['diag'], ensure_ascii=False)}",
              flush=True)
    out["checks"]["loss_positive"] = all(out[f"lam{l}"]["l_cc"] > 0 for l in (0.3, 1.0))
    out["checks"]["anchor_ratio_high"] = all(out[f"lam{l}"]["diag"]["valid_anchor_ratio"] > 0.8
                                             for l in (0.3, 1.0))
    out["checks"]["pos_per_anchor_ge1"] = all(out[f"lam{l}"]["diag"]["mean_pos_per_anchor"] >= 1.0
                                              for l in (0.3, 1.0))
    out["checks"]["no_pos_batch_low"] = all(out[f"lam{l}"]["diag"]["no_pos_batch"] < 0.05
                                            for l in (0.3, 1.0))
    out["checks"]["grad_ratio_present"] = all(out[f"lam{l}"]["diag"].get("grad_norm_ratio_cc_over_cls")
                                              is not None for l in (0.3, 1.0))
    out["checks"]["all_finite"] = all(out[f"lam{l}"]["all_finite"] for l in (0.3, 1.0))
    out["verdict"] = "PASS" if all(out["checks"].values()) else "FAIL"
    (S.W / "stage1_v2_e2_dryrun.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    print("MARKER_BEGIN")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("MARKER_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
