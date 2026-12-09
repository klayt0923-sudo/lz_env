"""E0/E1 配方敏感性（真实训练路径，不改主协议）——回答「冻结配方是否压住了 E0」。

背景：冒烟里 E0（冻结 Patch-Mean + 线性头，lr 1e-3 / wd 0.01 / 8 epoch）单折内层验证
Top-1 0.81、C_eval Macro-F1 0.697，而同一特征上闭式 Ridge 为 0.855 / 0.800。
本脚本在**同一内层轮**上，用与主协议完全相同的训练代码（`stage1_v2.train_run`）只改 wd：

    E0   : wd 0.01（冻结配方） / wd 0.05
    E1-r8: wd 0.01（冻结配方） / wd 0.05

判据：若 wd 0.05 把 E0 抬高很多（>2pp）而 E1 抬得更多/更少，则臂间差值对配方敏感，
需要在终报里显式声明；若两者都只动 <1pp，说明冻结配方不是瓶颈，E0 的弱来自「线性头 vs 闭式解」。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np

import stage1_v2 as S

W = Path("/home/lhdx/r08/exp020")


def main() -> int:
    sd, z, buckets = S.load_prep()
    r = S.inner_rounds(sd, z)[0]
    out = {"round": f"outer={r['outer']} val={r['inner_val']}", "n_train": int(len(r["train"])),
           "runs": {}}
    for arm, lr_, lam in (("E0", None, 0.0), ("E1-r8", 8, 0.0)):
        for wd in (0.01, 0.05):
            S.CFG["weight_decay"] = wd
            res = S.train_run(sd, buckets, arm=arm, lora_r=lr_, lam_cc=lam, train_pos=r["train"],
                              epochs=8, seed=42, val_pos=r["val"], val_subset=r["C_eval"],
                              mask_classes=r["C_train"], verbose=False)
            last = res["curve"][-1]
            best = max(res["curve"], key=lambda c: c["inner_C_eval_macro_f1"])
            out["runs"][f"{arm}_wd{wd}"] = {
                "best_epoch": res["best_epoch"], "best_C_eval_macro_f1": res["best_score"],
                "last_epoch": {"top1_full": last["inner_top1_full"],
                               "macro_full": last["inner_macro_f1_full"],
                               "C_eval_macro": last["inner_C_eval_macro_f1"],
                               "C_eval_top1": last["inner_C_eval_top1"],
                               "train_loss": last["loss"]},
                "best_epoch_metrics": {"top1_full": best["inner_top1_full"],
                                       "macro_full": best["inner_macro_f1_full"],
                                       "C_eval_macro": best["inner_C_eval_macro_f1"],
                                       "C_eval_top1": best["inner_C_eval_top1"]},
            }
            print(f"  {arm} wd={wd}: last top1={last['inner_top1_full']:.4f} "
                  f"C_eval={last['inner_C_eval_macro_f1']:.4f} | "
                  f"best_ep={res['best_epoch']} best_C_eval={res['best_score']:.4f} "
                  f"train_loss={last['loss']:.4f}", flush=True)
    S.CFG["weight_decay"] = 0.01
    (W / "e0_recipe_diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print("MARKER_BEGIN")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("MARKER_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
