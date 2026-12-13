"""EXP022 E4 · PSRG 汇聚实验 runner（prep 版）—— **复用 Option B 的调度/事务/隔离组件，零改动原文件**。

职责：
1. `--stage dry-run`：枚举 **240** runs（5 臂 × 48）并逐项校验结构不变量 + 参数量锁；
2. `--stage inner/select/outer`：真实训练/选参/外层推理流程（与 Option B 同构的
   账本 / 状态机 / 单写者锁 / 原子提交 / 会话级预算 / 恢复协调，全部复用
   `exp022_optionb_runner` 的实现，本文件不复制其数值逻辑，也不修改它）；
3. 汇聚头数学一律来自 `exp022_e4_psrg`（冻结 spec v1.0）。

命名空间：`runs_e4/`、`runs_e4_smoke/`（**与 Option B 的 `runs_optionb*` 完全隔离**，
写入这两个目录会被 `e4_guard()` 直接拒绝）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
import torch.nn.functional as F                                   # noqa: E402

import exp022_e4_psrg as P                                        # noqa: E402
import exp022_e4_rc_supcon as RC                                  # noqa: E402
import exp022_optionb_runner as OB                                # noqa: E402
import exp022_pixel_augment as PA                                 # noqa: E402
import exp022_runner as R                                         # noqa: E402

ARCH_E4 = "exp022_e4_psrg_v1"
CONFIG_E4 = HERE / "exp022_e4_config.json"
OUT_ROOT_E4 = HERE / "runs_e4"
SMOKE_ROOT_E4 = HERE / "runs_e4_smoke"
SEALED_E4 = [HERE.parent / "exp_020_cross_carrier_repr",
             HERE.parent / "exp_021_matched_factorial",
             HERE / "runs_batch1", HERE / "runs_smoke",
             HERE / "runs_smoke_failed_63df76f"]
# 绝不触碰 Option B 的运行目录
OPTIONB_ROOTS = [HERE / "runs_optionb", HERE / "runs_optionb_smoke"]
E4_ARMS = P.E4_ARMS


class E4Error(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# 配置 / 指纹 / 目录
# --------------------------------------------------------------------------- #
def load_config_e4(path=None) -> dict:
    return json.loads(Path(path or CONFIG_E4).read_text(encoding="utf-8"))


def e4_protocol_fingerprint() -> dict:
    return {"suite": "e4",
            "config_sha256": R.sha256_file(CONFIG_E4),
            "runner_sha256": R.sha256_file(Path(__file__).resolve()),
            "psrg_sha256": R.sha256_file(HERE / "exp022_e4_psrg.py"),
            "base_runner_sha256": R.sha256_file(HERE / "exp022_runner.py"),
            "augment_sha256": R.sha256_file(HERE / "exp022_pixel_augment.py"),
            "augment_version": PA.AUG_SPEC["version"],
            "spec_version": P.SPEC_VERSION,
            "pooling_spec": dict(P.POOL_LOCK)}


def e4_protocol_hash() -> str:
    return hashlib.sha256(json.dumps(e4_protocol_fingerprint(), sort_keys=True)
                          .encode()).hexdigest()[:32]


def e4_guard(p, root=None) -> Path:
    """路径门禁：E4 白名单 + 拒绝 sealed 区 + **拒绝 Option B 运行目录**。"""
    pr = Path(p).resolve()
    if ".." in Path(p).parts:
        raise E4Error(f"路径含 '..'：{p}")
    if root is not None and not OB.is_within(pr, root):
        raise E4Error(f"输出路径逃逸：{pr} 不在 {Path(root).resolve()} 之内")
    for s in SEALED_E4:
        sr = Path(s).resolve()
        if pr == sr or pr.is_relative_to(sr):
            raise E4Error(f"写入封存目录被拒绝：{pr} ⊂ {sr}")
    for s in OPTIONB_ROOTS:
        sr = Path(s).resolve()
        if pr == sr or pr.is_relative_to(sr):
            raise E4Error(f"写入 Option B 运行目录被拒绝（E4 必须隔离）：{pr}")
    if "runs_batch1" in pr.parts or "runs_smoke" in pr.parts:
        raise E4Error(f"写入 Batch1/Smoke 区被拒绝：{pr}")
    return pr


def e4_root_allowed(root) -> Path:
    rp = Path(root).resolve()
    allowed = {Path(OUT_ROOT_E4).resolve(), Path(SMOKE_ROOT_E4).resolve()}
    sb = os.environ.get("EXP022_E4_SANDBOX_ROOT")
    if sb:
        sbr = Path(sb).resolve()
        if OB.is_within(sbr, HERE) and sbr not in allowed:
            allowed.add(sbr)
    if rp not in allowed:
        raise E4Error(f"非法 E4 输出根：{rp}；允许 {sorted(str(a) for a in allowed)}")
    return e4_guard(rp)


def e4_dirs(root=None) -> dict:
    r = e4_root_allowed(root if root is not None else OUT_ROOT_E4)
    return {"root": r, "jsonl": r / "runs.jsonl", "ckpt": r / "ckpt", "preds": r / "preds",
            "logs": r / "logs", "selection": r / "selection.json",
            "isolation": r / "isolation_audit.json", "stage_meta": r / "stage_meta.json"}


def ensure_dirs_e4(dirs: dict) -> dict:
    for k in ("root", "ckpt", "preds", "logs"):
        e4_guard(dirs[k], dirs["root"]).mkdir(parents=True, exist_ok=True)
    return dirs


# --------------------------------------------------------------------------- #
# 预登记矩阵（240 runs）
# --------------------------------------------------------------------------- #
def inherit_source(cfg: dict, arm: str) -> str:
    return str(((cfg.get("protocol") or {}).get("selection") or {})
               .get("inherit_map", {}).get(arm, ""))


def enumerate_runs_e4(cfg: dict | None = None, hyper_resolver=None) -> list:
    """5 臂 × (4 折 × 3 种子 × 3 轮 Inner + 4 折 × 3 种子 Outer) = 240 runs。

    `hyper_resolver(arm, seed, fold) -> {"lr_head":…, "tau":…}`：A+ 选参继承 Option B 的
    `lr_head/tau`；未提供时以 `inherit_from` 占位（dry-run 只校验结构，不假装已知数值）。
    """
    cfg = cfg or load_config_e4()
    runs = []
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            for fold in cfg["sources"]:
                for rnd in cfg["inner_rounds"]:
                    hp = {"lr_head": None, "tau": None,
                          "inherit_from": inherit_source(cfg, arm)}
                    if hyper_resolver is not None:
                        got = dict(hyper_resolver(arm, int(seed), str(fold)))
                        hp.update({"lr_head": float(got["lr_head"]),
                                   "tau": float(got["tau"])})
                    runs.append({"stage": "inner", "arm": arm, "init": cfg["init"],
                                 "seed": int(seed), "outer_fold": str(fold),
                                 "inner_round": int(rnd), "hyperparams": hp,
                                 "max_epochs": int(cfg["protocol"]["max_epochs"])})
                runs.append({"stage": "outer", "arm": arm, "init": cfg["init"],
                             "seed": int(seed), "outer_fold": str(fold),
                             "inner_round": -1,
                             "hyperparams": {"from_epoch_selection": True},
                             "max_epochs": 0})
    return runs


def budget_of_e4(runs) -> dict:
    by = Counter(r["stage"] for r in runs)
    per_arm = Counter(r["arm"] for r in runs)
    return {"n_runs": len(runs), "by_stage": dict(by), "per_arm": dict(per_arm),
            "by_arm_stage": dict(Counter(f"{r['arm']}|{r['stage']}" for r in runs))}


def record_base_e4(cfg_like: dict, *, stage: str, arm: str, seed: int, fold: str, rnd: int,
                   hyper: dict, mode: dict, device: str) -> dict:
    mode_s = P.ARM_SPECS[arm]
    return {"arch": ARCH_E4, "suite": "e4", "stage": stage, "arm": arm,
            "init": cfg_like["init"], "seed": int(seed), "outer_fold": str(fold),
            "inner_round": int(rnd), "hyperparams": dict(hyper),
            "max_epochs": int(mode.get("max_epochs", 0)),
            "weight_sha256": mode["weight_sha256"], "split_version": R.SPLIT_VERSION,
            "device": device, "is_cpu_ci_micro": bool(mode.get("is_cpu_ci_micro", False)),
            "protocol_hash": e4_protocol_hash(), "fixture": mode.get("fixture", "real"),
            "backbone": mode.get("backbone", "real"), "precision": "fp32",
            "pool_mode": mode_s[0], "aux_kind": mode_s[1],
            "pool_spec_version": P.SPEC_VERSION}


IDENTITY_HEX_E4 = 16
E4_CKPT_IDENTITY_FIELDS = ("stage", "arm", "init", "seed", "outer_fold", "inner_round",
                           "hyperparams", "max_epochs", "weight_sha256", "protocol_hash",
                           "pool_mode", "aux_kind")


def canonical_run_identity_e4(rec: dict) -> str:
    payload = {k: rec.get(k) for k in
               ("stage", "arm", "init", "seed", "outer_fold", "inner_round", "max_epochs",
                "weight_sha256", "split_version", "device", "is_cpu_ci_micro",
                "protocol_hash", "pool_mode", "aux_kind")}
    payload["hyperparams"] = json.dumps(rec.get("hyperparams") or {}, sort_keys=True,
                                        ensure_ascii=False)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False)
                          .encode()).hexdigest()


def resume_key_e4(rec: dict) -> tuple:
    return R.resume_key(rec) + (str(rec.get("protocol_hash") or ""),
                                str(rec.get("pool_mode") or ""))


def task_identity_e4(rec: dict) -> str:
    st = str(rec.get("stage"))
    hp = {} if st == "outer" else dict(rec.get("hyperparams") or {})
    payload = {"stage": st, "arm": str(rec.get("arm")), "init": str(rec.get("init")),
               "seed": int(rec.get("seed", -1)), "outer_fold": str(rec.get("outer_fold")),
               "inner_round": int(rec.get("inner_round", -1)),
               "hyperparams": json.dumps(hp, sort_keys=True, ensure_ascii=False),
               "pool_mode": str(rec.get("pool_mode") or "")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False)
                          .encode()).hexdigest()


def artifact_ckpt_name_e4(rec: dict) -> str:
    return (f"e4_{rec['stage']}_{rec['arm']}_{rec['init']}_s{int(rec['seed'])}_"
            f"{rec['outer_fold']}_r{int(rec['inner_round'])}_"
            f"{canonical_run_identity_e4(rec)[:IDENTITY_HEX_E4]}.pt")


def artifact_preds_name_e4(rec: dict) -> str:
    return (f"e4_outer_{rec['arm']}_s{int(rec['seed'])}_{rec['outer_fold']}_"
            f"{canonical_run_identity_e4(rec)[:IDENTITY_HEX_E4]}.tsv")


def artifact_spec_e4(stage: str) -> dict:
    st = str(stage)
    return {"ckpt_required": st in ("outer", "smoke"), "preds_required": st == "outer"}


def ckpt_identity_errors_e4(payload: dict, rec: dict) -> list:
    """ckpt **完整内嵌身份**（含汇聚头模式/辅助损失 + pooling state + 参数量）。"""
    errs = []
    if not isinstance(payload, dict):
        return [f"ckpt 载荷非对象：{type(payload).__name__}"]
    cfg_in = payload.get("config")
    if not isinstance(cfg_in, dict):
        return ["ckpt 缺少 config"]
    for k in E4_CKPT_IDENTITY_FIELDS:
        if k not in cfg_in:
            errs.append(f"ckpt.config 缺字段 {k}")
            continue
        if k == "hyperparams":
            if json.dumps(cfg_in["hyperparams"], sort_keys=True) != \
                    json.dumps(rec.get("hyperparams") or {}, sort_keys=True):
                errs.append("ckpt 内嵌 hyperparams 与记录不一致")
            continue
        if k in ("seed", "inner_round", "max_epochs"):
            try:
                if int(cfg_in[k]) != int(rec.get(k)):
                    errs.append(f"ckpt 内嵌 {k} 不一致：{cfg_in[k]} != {rec.get(k)}")
            except (TypeError, ValueError):
                errs.append(f"ckpt 内嵌 {k} 非法：{cfg_in[k]!r}")
            continue
        if str(cfg_in[k]) != str(rec.get(k)):
            errs.append(f"ckpt 内嵌 {k} 不一致：{cfg_in[k]} != {rec.get(k)}")
    for k in ("best_epoch", "split_version", "run_identity", "pool_state", "pool_spec"):
        if k not in payload:
            errs.append(f"ckpt 缺顶层字段 {k}")
    if "run_identity" in payload and str(payload.get("run_identity")) != \
            canonical_run_identity_e4(rec):
        errs.append("ckpt 内嵌 run_identity 与 canonical 身份不一致")
    if "pool_state" in payload:
        want = P.POOL_PARAM_COUNTS.get(str(rec.get("pool_mode")))
        ps = payload.get("pool_state") or {}
        got = int(sum(np.asarray(v).size for v in ps.values()))
        if want is not None and got != int(want):
            errs.append(f"ckpt 内嵌汇聚头参数量 {got} != 锁定 {want}")
    return errs


# --------------------------------------------------------------------------- #
# 单 run 训练
# --------------------------------------------------------------------------- #
def train_arm_e4(cfg, backbone, heads, schedule, provider, sd, gcodes, labels, *,
                 guard=None, va_pos=None, buckets=None, c_eval=None,
                 counter: dict | None = None) -> dict:
    """与 Option B 同构的训练循环（仅把「mean-pooled 特征」换成 E4 token 汇聚）。"""
    ta = float(cfg["hyperparams"].get("tau", 0.0))
    lr = float(cfg["hyperparams"]["lr_head"])
    lam = float(OB.LOCK_OB["lam"])
    tau_sim = float(OB.LOCK_OB["tau_sim"])
    max_epochs = int(cfg.get("max_epochs") or OB.LOCK_OB["epochs"])
    patience = int(cfg.get("patience", R.EARLY_STOP["patience"]))
    min_delta = float(cfg.get("min_delta", R.EARLY_STOP["min_delta"]))
    arm, dev = cfg["arm"], str(cfg.get("device", "cpu"))
    aux_kind = P.ARM_SPECS[arm][1]
    do_aug = bool(cfg.get("augment", True))
    qy = np.asarray(sd["qy"])
    if not buckets or "head" not in buckets:
        buckets = {"head": np.asarray(labels, dtype=np.int64),
                   "medium": np.asarray([], dtype=np.int64),
                   "tail": np.asarray([], dtype=np.int64)}
    R.set_global_seed(int(cfg["seed"]))
    prior = torch.as_tensor(np.asarray(
        R.fold_prior_log([int(qy[i]) for i in schedule["train_pos"]], labels),
        dtype=np.float32), device=dev)
    params = ([p for p in backbone.parameters() if p.requires_grad]
              + [p for p in heads.parameters() if p.requires_grad])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(OB.LOCK_OB["weight_decay"]))
    n_batches = int(schedule["epochs"][0]["n_batches"]) if schedule["epochs"] else 1
    total_steps = max(1, max_epochs * max(1, n_batches))
    warm = max(1, int(round(OB.LOCK_OB["warmup_ratio"] * total_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    before = {n: p.detach().clone() for n, p in backbone.named_parameters() if p.requires_grad}
    pool_before = {n: q.detach().clone() for n, q in heads.pool.named_parameters()}
    head_before = {n: q.detach().clone() for n, q in heads.named_parameters()}
    gnorm, hgrad = {}, {}
    gen_a = R.make_generator(int(cfg["seed"]) + 9001, dev)      # **两路增强共用固定日程**
    gen_b = R.make_generator(int(cfg["seed"]) + 9002, dev)
    es = R.EarlyStopper(patience, min_delta)
    _val_sec = {"sec": 0.0}
    best_state, best_epoch, stopped = None, 0, False
    curve, ep_hashes = [], []
    agg = {"n_pos": 0, "n_neg": 0, "ratio": 0.0, "n_aux": 0, "no_pos": 0}
    for ep in range(1, max_epochs + 1):
        if ep > len(schedule["epochs"]):
            break
        backbone.train(); heads.train()
        hashes, tot = [], [0.0, 0.0, 0.0]
        nb = 0
        for pa_, pb_ in schedule["epochs"][ep - 1]["pairs"]:
            if guard is not None:
                guard.check("A", list(pa_)); guard.check("B", list(pb_))
            feats = P.tokenized_features(backbone, provider, pa_, pb_, dev,
                                         gen_a if do_aug else None,
                                         gen_b if do_aug else None, counter=counter)
            toks = feats["tokens_a"] if feats["tokens_b"] is None else \
                torch.cat([feats["tokens_a"], feats["tokens_b"]], 0)
            x01 = feats["x01_a"] if feats["x01_b"] is None else \
                torch.cat([feats["x01_a"], feats["x01_b"]], 0)
            if counter is not None:
                counter["head_forward_calls"] = int(counter.get("head_forward_calls", 0)) + 1
            lg_all, z_all, _aux = heads(toks, x01)
            na = int(feats["n_a"])
            logits_a = lg_all[:na]
            y_a = torch.as_tensor(R.pos_to_index([int(qy[p]) for p in pa_], labels),
                                  device=logits_a.device)
            l_main = OB.l_bs_ob(logits_a.float(), y_a, prior, ta)
            l_aux = torch.zeros((), device=logits_a.device)
            if feats["tokens_b"] is not None and len(pb_) > 1:
                lg_b, z_b = lg_all[na:], (None if z_all is None else z_all[na:])
                y_b = torch.as_tensor(R.pos_to_index([int(qy[p]) for p in pb_], labels),
                                      device=lg_b.device)
                g_b = torch.as_tensor([int(gcodes[p]) for p in pb_], device=lg_b.device)
                if aux_kind == "supcon":
                    l_aux, d = OB.l_supcon(z_b, y_b, g_b, tau_sim)
                    agg["n_pos"] += int(d["n_pos_pairs"])
                    agg["n_neg"] += int(d["n_neg_pairs"])
                    agg["ratio"] += float(d["valid_anchor_ratio"])
                    agg["no_pos"] += int(d["no_pos_batch"] > 0)
                elif aux_kind == "rc_supcon":
                    # RC-SupCon：可靠性**仅取 Stream B**（q_b = q[na:]）；Stream A 的 BS 主损失不变
                    q_all = RC.structure_support_reliability(_aux["attn"], _aux["phi"],
                                                             _aux["eta"])
                    q_b = q_all[na:]
                    l_aux, d = RC.rc_supcon(z_b, y_b, g_b, q_b, temperature=tau_sim,
                                            eps_q=RC.RC_LOCK["eps_q"])
                    agg["n_pos"] += int(d["n_pos_pairs"])
                    agg["n_neg"] += int(d["n_neg_pairs"])
                    agg["ratio"] += float(d["valid_anchor_ratio"])
                    agg["no_pos"] += int(d["no_pos_batch"] > 0)
                    agg["rc_loss"] = agg.get("rc_loss", 0.0) + float(d["loss"])
                    agg["rc_ess"] = agg.get("rc_ess", 0.0) + float(d["ess_anchor_ratio"])
                    agg["rc_q"] = agg.get("rc_q", 0.0) + float(d["q"]["mean"])
                    agg["rc_q_n"] = int(q_b.numel())
                    if "rc_aux_first" not in agg:
                        agg["rc_aux_first"] = float(l_aux.detach())
                        agg["rc_q_first"] = float(q_b.mean())
                else:
                    l_aux = F.cross_entropy(lg_b.float(), y_b)
                agg["n_aux"] += 1
            loss = l_main + lam * l_aux
            if "first_l_main" not in agg:            # 首个 batch 的遥测（不受后续更新污染）
                agg["first_l_main"] = float(l_main.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for n, p in backbone.named_parameters():
                if p.requires_grad and p.grad is not None:
                    gnorm.setdefault(n, []).append(float(p.grad.detach().norm()))
            for n, p in heads.named_parameters():
                if p.grad is not None:
                    hgrad.setdefault(n, []).append(float(p.grad.detach().norm()))
            torch.nn.utils.clip_grad_norm_(params, float(OB.LOCK_OB["grad_clip"]))
            opt.step(); sched.step()
            tot[0] += float(loss.detach()); tot[1] += float(l_main.detach())
            tot[2] += float(l_aux.detach()); nb += 1
            hashes.append(OB.batch_id_hash([pa_], [pb_]))
        score = mb = None
        _tv0 = time.perf_counter()
        if va_pos is not None and len(va_pos):
            if guard is not None:
                guard.check("VAL", list(va_pos))
            pv = P.predict_positions_e4(backbone, heads, provider, va_pos, labels, dev)
            score, mb = R._score_block(pv["pred_real_ids"], qy[va_pos],
                                       np.asarray(labels), buckets or {}, c_eval)
        _val_sec["sec"] += time.perf_counter() - _tv0
        curve.append({"epoch": ep, "loss": round(tot[0] / max(nb, 1), 6),
                      "l_main": round(tot[1] / max(nb, 1), 6),
                      "l_aux": round(tot[2] / max(nb, 1), 6), "score": score,
                      **({"c_eval": mb} if mb is not None else {})})
        ep_hashes.append(hashlib.sha256("".join(hashes).encode()).hexdigest())
        if va_pos is not None and len(va_pos):
            if es.step(ep, score):
                stopped = True
            if ep == es.best_epoch:
                best_state, best_epoch = R._clone_state(backbone, heads), ep
            if stopped:
                break
    if va_pos is not None and len(va_pos) and best_state is not None:
        R._restore_state(backbone, heads, best_state)
        best_epoch = int(es.best_epoch)
    else:
        best_state, best_epoch = R._clone_state(backbone, heads), len(curve)
    delta = {n: float((p.detach() - before[n]).norm())
             for n, p in backbone.named_parameters() if p.requires_grad}
    frozen = [n for n, p in backbone.named_parameters()
              if (not p.requires_grad) and p.grad is not None]
    if frozen:
        raise E4Error(f"冻结层出现梯度：{frozen}")
    present = {}
    for tag in OB.LORA_TENSORS:                       # ★ 显式 4 张量（与 Option B 同口径）
        hit = [n for n in gnorm if tag in n]
        if not hit:
            raise E4Error(f"LoRA 张量缺失：{tag}")
        g, dn = float(np.mean(gnorm[hit[0]])), float(delta[hit[0]])
        if not (g > 0 and dn > 0 and math.isfinite(g)):
            raise E4Error(f"LoRA 张量未有效更新：{tag} grad={g} delta={dn}")
        present[tag] = {"param": hit[0], "grad_mean": round(g, 6),
                        "delta_norm": round(dn, 8)}
    pool_diag, pool_names = {}, []
    for n, q in heads.pool.named_parameters():        # 汇聚头：梯度>0 且参数确实更新
        pool_names.append(n)
        g = hgrad.get(f"pool.{n}") or hgrad.get(n) or []
        if not g or not (float(np.mean(g)) > 0):
            raise E4Error(f"汇聚头张量梯度缺失/为零：{n}")
        dn = float((q.detach() - pool_before[n]).norm())
        if not (dn > 0):
            raise E4Error(f"汇聚头张量未被优化器更新：pool.{n} delta={dn}")
        pool_diag[f"pool.{n}"] = {"grad_mean": round(float(np.mean(g)), 6),
                                  "delta_norm": round(dn, 8)}
    head_delta = {n: float((q.detach() - head_before[n]).norm())
                  for n, q in heads.named_parameters()}
    diag = {"n_lora_tensors": len(present), "lora_tensors": present,
            "grad_norm_mean_per_tensor":
            {k: round(float(np.mean(v)), 6) for k, v in gnorm.items()},
            "head_grad_norm_mean": {k: round(float(np.mean(v)), 6) for k, v in hgrad.items()},
            "param_delta_norm": {k: round(v, 8) for k, v in delta.items()},
            "all_tensors_updated": all(v > 0 for v in delta.values()),
            "frozen_with_grad": 0, "tau": ta, "lambda": lam, "tau_sim": tau_sim,
            "pool_mode": P.ARM_SPECS[arm][0], "aux_kind": aux_kind,
            "pool_params": pool_diag, "pool_param_names": pool_names,
            "head_param_delta_norm": {k: round(v, 8) for k, v in head_delta.items()},
            "pool_all_updated": all(v["delta_norm"] > 0 for v in pool_diag.values()),
            "n_pooling_params": int(sum(p.numel() for p in heads.pool.parameters())),
            "pool_alpha": heads.pool.alpha_value(), "pool_a": heads.pool.a_value(),
            "pool_c": heads.pool.c_value(), "augment": do_aug,
            "rc": ({"n_batches": int(agg["n_aux"]),
                    "l_aux_mean": round(float(agg.get("rc_loss", 0.0)) / max(agg["n_aux"], 1), 8),
                    "ess_anchor_ratio_mean": round(float(agg.get("rc_ess", 0.0))
                                                   / max(agg["n_aux"], 1), 6),
                    "q_mean": round(float(agg.get("rc_q", 0.0)) / max(agg["n_aux"], 1), 8),
                    "q_first": round(float(agg.get("rc_q_first", 0.0)), 8),
                    "l_aux_first": round(float(agg.get("rc_aux_first", 0.0)), 12),
                    "q_source": "stream_b", "q_n": int(agg.get("rc_q_n", 0)),
                    "eps_q": float(RC.RC_LOCK["eps_q"]), "temperature": float(tau_sim),
                    "anchor_weight": True, "positive_weight": True,
                    "stop_grad_on_reliability": True, "version": RC.RC_VERSION}
                   if aux_kind == "rc_supcon" else None),
            "dual_view_independent_generators": True,
            "n_train_batches_per_epoch": n_batches, "n_aux_batches": int(agg["n_aux"]),
            "first_l_main": float(agg.get("first_l_main", 0.0))}
    aux = {"n_pos_pairs": int(agg["n_pos"]), "n_neg_pairs": int(agg["n_neg"]),
           "n_aux_batches": int(agg["n_aux"]), "no_pos_batches": int(agg["no_pos"]),
           "no_pos_batch_ratio": round(agg["no_pos"] / max(agg["n_aux"], 1), 6),
           "valid_anchor_ratio_mean": round(agg["ratio"] / max(agg["n_aux"], 1), 6)}
    return {"curve": curve, "best_score": es.report()["best_score"],
            "best_epoch": int(best_epoch), "epochs_run": len(curve),
            "epochs_budget": max_epochs, "early_stop": es.report(),
            "restored_best": bool(va_pos is not None and len(va_pos) and best_state is not None),
            "monitor": R.EARLY_STOP["monitor"] if va_pos is not None else "none(outer_fixed_rounds)",
            "n_train": int(len(schedule["train_pos"])),
            "n_val": int(0 if va_pos is None else len(va_pos)),
            "state": best_state, "lora_diag": diag, "aux_diag": aux,
            "val_sec": round(_val_sec["sec"], 3), "batch_id_hashes": ep_hashes,
            "schedule_hash": schedule["schedule_hash"], "stopped_early": bool(stopped),
            "outer_guard": guard.report() if guard is not None else None}


def run_one_e4(rec_base: dict, *, dirs: dict, mode_cfg: dict, fixture: str,
               backbone_kind: str, provider, sd, gcodes, labels, save_ckpt: bool,
               split: dict | None = None, idx: dict | None = None,
               counter: dict | None = None) -> dict:
    """单条 E4 run：训练 → 完整身份 ckpt（含汇聚头 state）→ 计时/梯度遥测。"""
    _T0 = time.perf_counter()
    is_outer = rec_base["stage"] == "outer"
    pack = OB.build_entries_ob(sd, rec_base["outer_fold"], rec_base["inner_round"],
                               fixture=fixture, idx=idx, split=split)
    ent = pack["outer"] if is_outer else pack["inner"]
    _fo = np.asarray(sd["fo"])
    if int(mode_cfg.get("n_train") or 0) > 0:
        ent = dict(ent, train_ids=OB.stratified_subset(ent["train_ids"], _fo,
                                                       mode_cfg["n_train"]))
    if (not is_outer) and int(mode_cfg.get("n_val") or 0) > 0:
        ent = dict(ent, val_ids=OB.stratified_subset(ent["val_ids"], _fo, mode_cfg["n_val"]))
    guard_ent = OB.build_entries_ob(sd, rec_base["outer_fold"], -1, fixture=fixture,
                                    idx=idx, split=split)["outer"]
    tr_pos = ent["train_ids"]
    ex_epochs = int(mode_cfg["max_epochs"]) if not is_outer else int(mode_cfg["max_epochs"])
    sch = OB.build_schedule(tr_pos, np.asarray(sd["qy"]), np.asarray(sd["qsrc"]),
                            int(rec_base["seed"]), max(1, ex_epochs),
                            bs=int(mode_cfg.get("bs") or OB.LOCK_OB["bs"]))
    guard = OB.OuterGuardOB(forbidden=list(guard_ent["outer_ids"]), tag=rec_base["arm"])
    _T_entries = time.perf_counter()
    with R.ResourceTelemetry(mode_cfg["device"]) as tel:
        backbone, heads, bmeta = P.build_model_e4(
            rec_base["init"], mode_cfg["device"], rec_base["arm"],
            backbone_kind=backbone_kind, seed=int(rec_base["seed"]), n_cls=len(labels))
        _T_build = time.perf_counter()
        out = train_arm_e4({**rec_base, **mode_cfg, "augment": True,
                            "device": mode_cfg["device"]},
                           backbone, heads, sch, provider, sd, gcodes, labels,
                           guard=guard, va_pos=(None if is_outer else ent["val_ids"]),
                           buckets={}, c_eval=(list(ent["C_eval"]) or None),
                           counter=counter)
        _T_train = time.perf_counter()
        res = tel.stop()
    rec = dict(rec_base)
    rec.update({"status": "ok", "n_train": out["n_train"], "n_val": out["n_val"],
                "inner_val": ent["inner_val"], "C_train_n": len(ent["C_train"]),
                "C_eval_n": len(ent["C_eval"]), "C_eval": ent["C_eval"],
                "curve": out["curve"], "best_epoch": out["best_epoch"],
                "epochs_run": out["epochs_run"], "epochs_budget": out["epochs_budget"],
                "score": out["best_score"], "early_stop": out["early_stop"],
                "restored_best": out["restored_best"], "monitor": out["monitor"],
                "stopped_early": out["stopped_early"], "lora_diag": out["lora_diag"],
                "aux_diag": out["aux_diag"], "batch_id_hashes": out["batch_id_hashes"],
                "schedule_hash": out["schedule_hash"], "outer_guard": out["outer_guard"],
                "resource": res, "backbone_meta": bmeta, "augment": True,
                "augment_impl": "exp022_pixel_augment.pixel_augment",
                "n_pooling_params": bmeta["n_pooling_params"],
                "pool_mode": bmeta["pool_mode"], "pool_spec": bmeta["pool_spec"],
                "device": res.get("actual_device") or mode_cfg["device"]})
    if save_ckpt:
        ck = e4_guard(Path(dirs["ckpt"]) / artifact_ckpt_name_e4(rec), dirs["root"])
        st = out["state"]
        payload = {"state": st, "lora_r": OB.LOCK_OB["lora_r"], "heads_metric": True,
                   "config": {k: rec.get(k) for k in E4_CKPT_IDENTITY_FIELDS},
                   "best_epoch": out["best_epoch"], "augment": True,
                   "split_version": R.SPLIT_VERSION,
                   "run_identity": canonical_run_identity_e4(rec),
                   "pool_state": {k: v.detach().cpu().clone()
                                  for k, v in heads.pool.state_dict().items()},
                   "pool_spec": dict(heads.pool.spec)}
        _ts = time.perf_counter()
        tmp_ck = ck.with_name(ck.name + ".tmp")
        info = R.save_ckpt(tmp_ck, payload)
        if not tmp_ck.is_file() or tmp_ck.stat().st_size <= 0:
            raise E4Error(f"checkpoint 临时产物为空：{tmp_ck}")
        os.replace(tmp_ck, ck)
        rec["ckpt"] = {"path": str(ck), "bytes": ck.stat().st_size,
                       "sha256": R.sha256_file(ck), "save_info": info,
                       "run_identity": canonical_run_identity_e4(rec)}
        rec["ckpt_path"], rec["ckpt_sha256"] = rec["ckpt"]["path"], rec["ckpt"]["sha256"]
        R.load_ckpt(ck)
        if R.sha256_file(ck) != rec["ckpt"]["sha256"]:
            raise E4Error("checkpoint 落盘后 SHA256 不一致")
        rec["timing_breakdown"] = {"save_sec": round(time.perf_counter() - _ts, 3)}
    rec["run_identity"] = canonical_run_identity_e4(rec)
    tb = dict(rec.get("timing_breakdown") or {})
    tb.update({"entries_schedule_sec": round(_T_entries - _T0, 3),
               "build_sec": round(_T_build - _T_entries, 3),
               "train_sec": round(max(0.0, (_T_train - _T_build) - float(out.get("val_sec") or 0.0)), 3),
               "val_sec": round(float(out.get("val_sec") or 0.0), 3),
               "save_sec": float(tb.get("save_sec", 0.0)),
               "infer_sec": float(tb.get("infer_sec", 0.0)),
               "wall_sec": round(time.perf_counter() - _T0, 3)})
    rec["timing_breakdown"] = tb
    return rec


# --------------------------------------------------------------------------- #
# 事务 / 账本 / 产物核验（复用 Option B 实现，零改动原文件）
# --------------------------------------------------------------------------- #
def strict_json(obj) -> str:
    """**严格 JSON**：`allow_nan=False`（NaN/Inf 一律拒写，缺失一律用 null）。"""
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def atomic_write_json_e4(path, doc) -> dict:
    return OB.atomic_write_bytes(Path(path), (strict_json(doc) + "\n").encode("utf-8"))


def append_record_e4(dirs: dict, rec: dict) -> dict:
    """正式成功记录：**durable 追加**（flush + fsync）+ **严格 JSON**。"""
    p = Path(dirs["jsonl"])
    p.parent.mkdir(parents=True, exist_ok=True)
    line = strict_json(rec) + "\n"
    with p.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return {"path": str(p), "bytes": len(line.encode("utf-8")), "ts": round(time.time(), 6)}


def ledger_event_e4(dirs: dict, event: str, **fields) -> dict:
    """E4 账本事件（durable + 严格 JSON；沿用 OB 的路径与字段约定）。"""
    ent = {"event": str(event), "ts": round(time.time(), 6),
           "at": time.strftime("%F %T"), "pid": os.getpid(), "suite": "e4"}
    ent.update({k: v for k, v in fields.items() if v is not None})
    p = Path(dirs["root"]) / OB.LEDGER_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(strict_json(ent) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return ent


def verify_record_artifacts_e4(rec: dict, root=None) -> dict:
    """E4 产物核验：存在/非空/字节数/SHA256/根内 + ckpt 完整内嵌身份（含汇聚头）。"""
    st = str(rec.get("stage"))
    spec = artifact_spec_e4(st)
    out = {"stage": st, "ok": True, "errors": [], "ckpt": {}, "preds": {},
           "ckpt_required": spec["ckpt_required"], "preds_required": spec["preds_required"]}
    root_p = Path(root).resolve() if root is not None else None
    for key, required in (("ckpt", spec["ckpt_required"]), ("preds", spec["preds_required"])):
        d = rec.get(key) if isinstance(rec.get(key), dict) else {}
        path = d.get("path") or rec.get(f"{key}_path")
        sha = d.get("sha256") or rec.get(f"{key}_sha256")
        info = {"declared": bool(path or sha), "required": bool(required),
                "path": str(path) if path else None, "sha256": str(sha) if sha else None}
        if not path and not sha:
            if required:
                out["errors"].append(f"{st}: 缺少必需的 {key} 产物")
            out[key] = info
            out["ok"] = out["ok"] and (not required)
            continue
        ok = True
        if not path or not sha:
            out["errors"].append(f"{st}: {key} 声明不完整（path/sha256 必须同时提供）")
            out[key] = dict(info, ok=False)
            out["ok"] = False
            continue
        p = Path(str(path))
        if not p.is_file():
            out["errors"].append(f"{st}: {key} 文件不存在 {path}")
            ok = False
        else:
            size = int(p.stat().st_size)
            info.update({"bytes_on_disk": size, "present": size > 0})
            if size <= 0:
                out["errors"].append(f"{st}: {key} 为空文件 {path}")
                ok = False
            got = R.sha256_file(p)
            info.update({"sha256_recomputed": got, "sha_ok": got == str(sha)})
            if got != str(sha):
                out["errors"].append(f"{st}: {key} SHA256 不匹配 {path}")
                ok = False
            if root_p is not None:
                rp = p.resolve()
                if not (rp == root_p or rp.is_relative_to(root_p)):
                    out["errors"].append(f"{st}: {key} 越出运行根目录 {rp}")
                    ok = False
        info["ok"] = bool(ok)
        out[key] = info
        out["ok"] = out["ok"] and ok
    if out.get("ckpt", {}).get("ok"):
        try:
            payload = R.load_ckpt(Path(str(out["ckpt"]["path"])))
            for e in ckpt_identity_errors_e4(payload, dict(rec)):
                out["errors"].append(f"{st}: {e}")
        except Exception as e:                                        # noqa: BLE001
            out["errors"].append(f"{st}: ckpt 反序列化失败：{type(e).__name__}: {e}")
    if out["errors"]:
        out["ok"] = False
    return out


def load_done_e4(dirs: dict) -> set:
    """已完成 13+1 元键集合（arch/protocol/产物全绿；重复键即 Fail-Closed）。"""
    p = Path(dirs["jsonl"])
    if not p.exists():
        return set()
    seen, done = {}, set()
    for r in OB.load_records_strict(p):
        if r.get("status") != "ok" or r.get("arch") != ARCH_E4:
            continue
        if str(r.get("protocol_hash") or "") != e4_protocol_hash():
            raise E4Error("E4 账本含旧协议记录（Fail-Closed，禁静默跳过）")
        k = resume_key_e4(dict(r))
        if k in seen:
            raise E4Error(f"重复 status=ok 记录（同一恢复键）：{str(k)[:100]}")
        seen[k] = r
        if verify_record_artifacts_e4(dict(r), dirs["root"])["ok"]:
            done.add(k)
    return done


def recover_transactions_e4(dirs: dict) -> dict:
    """W5.1-5/T2 同构的事务恢复（E4 arch）：先协调成功记录，再决定归档。"""
    qroot = Path(dirs["root"]) / "quarantine"
    qroot.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    moved, errors, recovered = [], [], []
    ok_by_id = {}
    p = Path(dirs["jsonl"])
    if p.exists():
        for r in OB.load_records_strict(p):
            if r.get("status") != "ok" or r.get("arch") != ARCH_E4:
                continue
            ident = canonical_run_identity_e4(dict(r))
            for k in (str(r.get("run_identity") or ""), ident, ident[:24]):
                if k:
                    ok_by_id.setdefault(k, r)
    for ev in OB.ledger_open_run_starts(dirs):
        match = None
        for k in (str(ev.get("run_identity") or ""), str(ev.get("run_uid") or "")):
            if k and k in ok_by_id:
                match = ok_by_id[k]
                break
        if match is not None:
            v = verify_record_artifacts_e4(dict(match), dirs["root"])
            if not v["ok"]:
                errors.append(f"成功记录产物缺失/损坏（保留现场）：{v['errors'][:2]}")
                continue
            ledger_event_e4(dirs, OB.EV_RUN_COMMIT, attempt_id=ev.get("attempt_id"),
                            run_uid=ev.get("run_uid"), run_identity=ev.get("run_identity"),
                            session_id=ev.get("session_id"), stage=ev.get("stage"),
                            wall_sec=float((match.get("timing_breakdown") or {})
                                           .get("wall_sec") or 0.0),
                            recovered_commit=True, ckpt_path=ev.get("ckpt_path"),
                            preds_path=ev.get("preds_path"))
            recovered.append({"attempt_id": ev.get("attempt_id"), "retrained": False})
            continue
        for key in ("ckpt_path", "preds_path"):
            raw = ev.get(key)
            if not raw:
                continue
            src = Path(str(raw))
            if not src.is_file():
                continue
            tgt = qroot / f"{stamp}__{src.name}"
            n = 1
            while tgt.exists():
                tgt = qroot / f"{stamp}__{n}__{src.name}"
                n += 1
            try:
                os.replace(src, tgt)
                moved.append({"from": str(src), "to": str(tgt)})
            except OSError as e:                                      # noqa: BLE001
                errors.append(f"{src}: {e}")
        ledger_event_e4(dirs, OB.EV_RUN_INTERRUPTED, attempt_id=ev.get("attempt_id"),
                        run_uid=ev.get("run_uid"), stage=ev.get("stage"),
                        reason="recovered_open_transaction")
    if errors:
        raise E4Error("E4 事务恢复失败（Fail-Closed，保留现场）：" + "; ".join(errors[:4]))
    for sub in ("ckpt", "preds"):
        d = Path(dirs[sub])
        if not d.is_dir():
            continue
        for f in sorted(list(d.glob("*.tmp")) + list(d.glob("*.partial"))):
            try:
                os.replace(f, qroot / f"{stamp}__{f.name}")
                moved.append({"from": str(f), "to": str(qroot / f"{stamp}__{f.name}")})
            except OSError as e:                                      # noqa: BLE001
                errors.append(f"{f}: {e}")
    return {"moved": moved, "n_moved": len(moved), "errors": errors,
            "recovered_commits": recovered, "n_recovered_commit": len(recovered)}


def outer_infer_e4(dirs: dict, rec: dict, provider, labels, split, idx, sd,
                   fixture: str = "real") -> dict:
    """Outer 推理：重载 ckpt（含汇聚头 state）→ 无增强预测 → 原子落盘 preds.tsv。"""
    payload = R.load_ckpt(Path(str(rec["ckpt"]["path"])))
    backbone, heads, _meta = P.build_model_e4(str(rec["init"]), str(rec["device"]),
                                              str(rec["arm"]), backbone_kind="tiny"
                                              if str(rec.get("backbone")) == "tiny" else "real",
                                              seed=int(rec["seed"]), n_cls=len(labels))
    R._restore_state(backbone, heads, payload["state"])
    if "pool_state" in payload:
        heads.pool.load_state_dict(payload["pool_state"])
    ent = OB.build_entries_ob(sd, rec["outer_fold"], -1, fixture=fixture,
                              idx=idx, split=split)["outer"]
    pv = P.predict_positions_e4(backbone, heads, provider, ent["outer_ids"], labels,
                                str(rec["device"]))
    qy = np.asarray(sd["qy"])
    lines = ["pos\tpred_index\tpred_real_id\ttrue_real_id"]
    for pos, pi, pr in zip(ent["outer_ids"].tolist(), pv["pred_index"], pv["pred_real_ids"]):
        lines.append(f"{pos}\t{int(pi)}\t{int(pr)}\t{int(qy[int(pos)])}")
    p = e4_guard(Path(dirs["preds"]) / artifact_preds_name_e4(rec), dirs["root"])
    info = OB.atomic_write_bytes(p, ("\n".join(lines) + "\n").encode("utf-8"))
    return {"preds": {"path": str(p), "bytes": info["bytes"], "sha256": info["sha256"],
                      "n": int(len(ent["outer_ids"]))}, "n": int(len(ent["outer_ids"]))}


# --------------------------------------------------------------------------- #
# dry-run（240 runs 不变量 + 参数量锁）
# --------------------------------------------------------------------------- #
def param_report_e4() -> dict:
    rep = P.param_report()
    return rep


def stage_dry_run() -> int:
    cfg = load_config_e4()
    runs = enumerate_runs_e4(cfg)
    bud = budget_of_e4(runs)
    inner = [r for r in runs if r["stage"] == "inner"]
    outer = [r for r in runs if r["stage"] == "outer"]
    core = [a for a in cfg["arms"] if a not in cfg.get("edge_only_arms", [])]
    edge = list(cfg.get("edge_only_arms", []))
    pr = param_report_e4()
    checks = {
        "n_runs_288": len(runs) == 288,
        "arms_6": set(cfg["arms"]) == set(E4_ARMS) and len(cfg["arms"]) == 6,
        "arm_order_locked": list(cfg["arms"]) == list(E4_ARMS),
        "per_arm_48": all(v == 48 for v in bud["per_arm"].values()) and len(bud["per_arm"]) == 6,
        "inner_36_per_arm": all(bud["by_arm_stage"].get(f"{a}|inner") == 36 for a in E4_ARMS),
        "outer_12_per_arm": all(bud["by_arm_stage"].get(f"{a}|outer") == 12 for a in E4_ARMS),
        "inner_216_outer_72": len(inner) == 216 and len(outer) == 72,
        "core_240_edge_48": len([r for r in runs if r["arm"] in core]) == 240
        and len([r for r in runs if r["arm"] in edge]) == 48,
        "rc_arm_locked": (cfg["arm_pooling"].get("e4_psrg_rc_supcon") == "psrg"
                          and cfg["arm_aux"].get("e4_psrg_rc_supcon") == "rc_supcon"
                          and P.POOL_PARAM_COUNTS["psrg"] == 771
                          and str(cfg["protocol"]["stats"]["bootstrap"]["n_resamples"]) == "10000"
                          and cfg["protocol"]["stats"]["bootstrap"]["multiple_comparison"]
                          ["method"] == "holm"),
        "inner_grid_4x3x3": (len({r["outer_fold"] for r in inner}),
                             len({r["seed"] for r in inner}),
                             len({r["inner_round"] for r in inner})) == (4, 3, 3),
        # 每臂 Inner 只有**1 个**继承来的超参组合（lr_head/tau 由 A+ 继承，不做 8 组合网格）
        "one_inherited_hyper_combo": all(
            len({json.dumps(r["hyperparams"], sort_keys=True)
                 for r in inner if r["arm"] == a}) == 1 for a in E4_ARMS),
        "inherit_map_complete": all(inherit_source(cfg, a) for a in E4_ARMS),
        "fp32_only": cfg["protocol"]["precision"] == "fp32",
        "lam_is_1": float(cfg["protocol"]["lambda"]) == 1.0,
        "tau_sim_007": float(cfg["protocol"]["supcon_temperature"]) == 0.07,
        "metric_dim_128": int(cfg["protocol"]["supcon_metric_dim"]) == 128,
        "bs32_maxepochs8_patience3": (int(cfg["protocol"]["bs"]) == 32
                                      and int(cfg["protocol"]["max_epochs"]) == 8
                                      and int(cfg["protocol"]["patience"]) == 3),
        "min_delta_0001": abs(float(cfg["protocol"]["min_delta"]) - 0.001) < 1e-12,
        "namespaces_e4_isolated": (cfg["output_dir"] == "runs_e4"
                                   and cfg["smoke_dir"] == "runs_e4_smoke"),
        "tokens_256_no_cls": P.N_TOKENS == 256 == P.GRID * P.GRID,
        "pool_param_counts_locked": pr["match"],
        "pooling_spec_locked": (float(cfg["protocol"]["pooling"]["eps"]) == P.EPS_PRIOR
                                and int(cfg["protocol"]["pooling"]["grid"]) == P.GRID
                                and int(cfg["protocol"]["pooling"]["patch"]) == P.PATCH
                                and float(cfg["protocol"]["pooling"]["tau_p"]) == 1.0
                                and float(cfg["protocol"]["pooling"]["a0"]) == 1.0
                                and float(cfg["protocol"]["pooling"]["c0"]) == 0.5
                                and float(cfg["protocol"]["pooling"]["alpha0"]) == 0.1),
        "protocol_isolated_from_optionb": e4_protocol_hash() != OB.protocol_hash(),
        "n_params_0_769_771_2": ({k: int(pr[k]) for k in P.POOL_MODES}
                                 == {"mean": 0, "simple": 769, "psrg": 771, "edge": 2}),
    }
    man = {"meta": {"arch": ARCH_E4 + "_dryrun", "at": time.strftime("%F %T"),
                    "protocol_hash": e4_protocol_hash(),
                    "fingerprint": e4_protocol_fingerprint(),
                    "spec_version": P.SPEC_VERSION,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
                    "gpu_calls": 0, "gpu_bytes": int(torch.cuda.memory_allocated())
                    if torch.cuda.is_available() else 0, "precision": "fp32"},
           "n_runs": len(runs), "by_stage": bud["by_stage"], "per_arm": bud["per_arm"],
           "by_arm_stage": bud["by_arm_stage"], "core_arms": core, "edge_only_arms": edge,
           "pooling_param_report": pr, "checks": checks,
           "hyper_placeholder_note":
           "Inner 的 lr_head/tau 由 A+ 继承 Option B 的 selection.json（placeholder，dry-run 不假装已知）"}
    man["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    atomic_write_json_e4(HERE / "exp022_e4_dryrun_manifest.json", man)
    print(strict_json({"n_runs": man["n_runs"], "by_stage": man["by_stage"],
                       "per_arm": man["per_arm"], "pooling_param_report": pr,
                       "checks": checks, "verdict": man["verdict"]}))
    return 0 if man["verdict"] == "PASS" else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP022 E4 (PSRG) runner · prep")
    ap.add_argument("--stage", required=True,
                    choices=["dry-run", "inner", "select", "outer", "params"])
    a = ap.parse_args()
    if a.stage == "params":
        print(strict_json(param_report_e4()))
        return 0
    if a.stage == "dry-run":
        return stage_dry_run()
    raise SystemExit("[e4] prep 版仅开放 --stage dry-run / params；"
                     "训练与选参在 Gate E4-C 接线后开放（本轮不跑 GPU）")


if __name__ == "__main__":
    raise SystemExit(main())
