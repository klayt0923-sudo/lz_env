#!/usr/bin/env python3
"""Patch exp022_b2_p1_runner.py to p1_v2_fixed (6 hotfix items) + expand CPU tests."""
import io, re, sys

P = "experiments/exp_022_batch2_p1/exp022_b2_p1_runner.py"
s = io.open(P, encoding="utf-8").read()


def rep(old, new, count=1):
    global s
    if s.count(old) != count:
        raise SystemExit(f"replace count mismatch ({s.count(old)} != {count}) for: {old[:80]!r}")
    s = s.replace(old, new)


# ---------------- constants & helpers ----------------
rep('_DATA_HOOK = None         # 测试钩子：若设则代替 Data()',
    '_DATA_HOOK = None         # 测试钩子：若设则代替 Data()\n'
    'EXEC_VERSION = "p1_v2_fixed"\n'
    '_CLIP_IDS = set()\n'
    '_RUNNER_SHA = None\n')

# add helpers after sha_file function
rep('''def jdump(o, path: Path):''',
'''def _runner_sha():
    global _RUNNER_SHA
    if _RUNNER_SHA is None:
        _RUNNER_SHA = sha_file(Path(__file__).resolve())
    return _RUNNER_SHA


def _combo_key(c):
    return json.dumps(c, sort_keys=True)


def run_key(method, stage, seed, fold, rnd, combo, epochs, device):
    return json.dumps({"method": method, "stage": stage, "seed": int(seed), "fold": fold,
                       "round": int(rnd), "combo": combo, "epochs": int(epochs),
                       "arch": ARCH, "device": device, "bs": BS,
                       "exec_version": EXEC_VERSION, "runner_sha256": _runner_sha()},
                      sort_keys=True)


def _init_hashes(model, head):
    lp = [(n, p) for n, p in model.named_parameters() if "lora" in n.lower()]
    h = hashlib.sha256()
    for n, p in sorted(lp):
        h.update(n.encode("utf-8"))
        h.update(p.detach().cpu().float().contiguous().numpy().tobytes())
    lora_sha = h.hexdigest() if lp else None
    hh = hashlib.sha256()
    for k, v in sorted(head.state_dict().items()):
        hh.update(k.encode("utf-8"))
        hh.update(v.detach().cpu().float().contiguous().numpy().tobytes())
    return lora_sha, hh.hexdigest()


class OuterGuard:
    """真实 outer_guard：逐 batch 断言训练/验证批次绝不含 Outer 测试位。"""

    def __init__(self, forbidden):
        self.f = set(int(x) for x in forbidden)
        self.violations = 0
        self.checked_batches = 0
        self.checked_tokens = 0

    def check(self, pos):
        self.checked_batches += 1
        self.checked_tokens += len(pos)
        bad = [int(p) for p in pos if int(p) in self.f]
        if bad:
            self.violations += len(bad)
            raise RuntimeError(f"OUTER GUARD VIOLATION: {bad[:3]}")


class SelectionError(RuntimeError):
    pass


def jdump(o, path: Path):''')

# ---------------- build_model ----------------
b_start = s.find("def build_model(")
b_end = s.find("def feats(")
assert b_start > 0 and b_end > b_start
new_build = '''def build_model(method, dev, seed=0):
    """返回 (model, head, info, norm(mean,std))。

    P0-2 种子顺序：先加载/获取冻结预训练骨干（含缓存命中的首次加载），在创建可训练模块
    （LoRA A/B 与 Linear 分类头）之前调用 set_global_seed(seed)，并落盘 init_lora_sha256 /
    init_head_sha256。
    """
    if _MODEL_HOOK is not None:
        m, h, info, norm = _MODEL_HOOK(method, dev)
        info = dict(info)
        lsha, hsha = _init_hashes(m, h)
        info.update({"init_lora_sha256": lsha, "init_head_sha256": hsha})
        return m, h, info, norm
    kind = BY[method][1]
    if kind in ("dino_lora_ce", "dino_lora_bs"):
        from peft import LoraConfig, get_peft_model
        m0, _info = S1.build_model_for_run(None, dev)              # (a) 冻结骨干加载（可能首次加载/缓存）
        import json as _json
        man = _json.loads((OLD_EXP / "exp022_weights_manifest.json").read_text(encoding="utf-8"))
        R._load_dinov2_std(m0, Path(man["dinov2_standard_nonregister"]["path"]))  # (a) 预训练权重就位
        R.set_global_seed(int(seed))                                # (b) 可训练模块创建前设种子
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                          target_modules=["blocks.11.attn.qkv", "blocks.11.attn.proj"])
        model = get_peft_model(m0, lcfg)
        for n, p in model.named_parameters():
            p.requires_grad = bool("lora" in n)
        model.to(dev)
        la = R.assert_lora_mount(model)
        head = Head(768, 118).to(dev)
        lsha, hsha = _init_hashes(model, head)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        inf = {"init": "dinov2_standard", "backbone": "dinov2_vitb14_pretrain", "lora_r": 8,
               "lora_trainable_params": int(la["lora_trainable_params"]),
               "params_backbone_total": int(sum(p.numel() for p in model.parameters())),
               "params_head": int(sum(p.numel() for p in head.parameters())),
               "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)
                                       + sum(p.numel() for p in head.parameters())),
               "norm_mean": list(mean), "norm_std": list(std), "pool": "patches.mean(1)",
               "feat_dim": 768, "clip_512_proj": False, "full_sft": False,
               "init_lora_sha256": lsha, "init_head_sha256": hsha}
        return model, head, inf, (mean, std)
    if kind == "ft_dino":
        model, info = R.build_backbone("exp_001c", 0, dev)     # exp_001c 权重（剥离旧头），无 LoRA
        for p in model.parameters():
            p.requires_grad_(True)
        R.set_global_seed(int(seed))                            # (b) 分类头创建前设种子
        head = Head(768, 118).to(dev)
        lsha, hsha = _init_hashes(model, head)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        inf = {"init": "exp_001c", "backbone": "dinov2_vitb14_exp_001c_full_ft",
               "params_backbone_total": int(sum(p.numel() for p in model.parameters())),
               "params_head": int(sum(p.numel() for p in head.parameters())),
               "params_trainable": int(sum(p.numel() for p in model.parameters())
                                       + sum(p.numel() for p in head.parameters())),
               "norm_mean": list(mean), "norm_std": list(std), "pool": "patches.mean(1)",
               "feat_dim": 768, "clip_512_proj": False, "full_sft": True,
               "init_lora_sha256": lsha, "init_head_sha256": hsha}
        return model, head, inf, (mean, std)
    # ---- timm full SFT（convnext_base / swin_base / clip_vit_b16）----
    import timm
    from timm.data import resolve_model_data_config
    name = TIMM_NAMES[method]
    model = timm.create_model(name, pretrained=True, num_classes=0)   # (a) 预训练骨干先加载
    dc = resolve_model_data_config(model)
    mean = tuple(float(x) for x in dc.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in dc.get("std", (0.229, 0.224, 0.225)))
    for p in model.parameters():
        p.requires_grad_(True)
    model = model.to(dev)
    feat_dim = int(getattr(model, "num_features", 0) or 0)
    clip_proj = (method == "clip_vit_b16")
    if clip_proj:
        _CLIP_IDS.add(id(model))
    R.set_global_seed(int(seed))                            # (b) 分类头创建前设种子
    head = Head(feat_dim, 118).to(dev)
    lsha, hsha = _init_hashes(model, head)
    inf = {"init": name, "backbone": name, "params_backbone_total": int(sum(p.numel() for p in model.parameters())),
           "params_head": int(sum(p.numel() for p in head.parameters())),
           "params_trainable": int(sum(p.numel() for p in model.parameters())
                                   + sum(p.numel() for p in head.parameters())),
           "norm_mean": list(mean), "norm_std": list(std),
           "pool": "forward_features + forward_head(pre_logits=True)", "feat_dim": feat_dim,
           "clip_512_proj": bool(clip_proj and feat_dim == 512), "full_sft": True,
           "clip_family": bool(clip_proj), "init_lora_sha256": lsha, "init_head_sha256": hsha}
    return model, head, inf, (mean, std)


'''
s = s[:b_start] + new_build + s[b_end:]

# ---------------- feats (CLIP runtime assert) ----------------
rep('''    ff = model.forward_features(x)
    return model.forward_head(ff, pre_logits=True).float()''',
'''    ff = model.forward_features(x)
    f = model.forward_head(ff, pre_logits=True).float()
    if id(model) in _CLIP_IDS:
        assert int(f.shape[-1]) == 768, f"CLIP runtime feat_dim={int(f.shape[-1])} != 768"
    return f''')

# ---------------- predict (guard) ----------------
p_start = s.find("def predict(")
p_end = s.find("def _dev_tel(")
assert 0 < p_start < p_end
new_predict = '''def predict(model, head, positions, D, dev, norm, kind, guard=None):
    model.eval(); head.eval()
    out = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(positions), 64):
            pos = np.asarray(positions[s:s + 64], dtype=np.int64)
            if guard is not None:
                guard.check(list(pos))
            f = feats(model, pos, D, dev, None, norm, kind)
            out.extend(head(f.to(dev)).argmax(1).cpu().tolist())
    infer = time.perf_counter() - t0
    return {"pred_index": [int(i) for i in out],
            "pred_real_ids": [int(_RM_LABELS[i]) for i in out], "infer_sec": infer}


'''
s = s[:p_start] + new_predict + s[p_end:]

# ---------------- train_run ----------------
t_start = s.find("def train_run(")
t_end = s.find("def run_single(")
assert 0 < t_start < t_end
new_train = '''def train_run(method, model, head, tr_pos, va_pos, D, dev, seed, epochs, combo, norm,
              micro_bs=32, accum=1, c_eval=None, guard=None):
    kind = BY[method][1]
    pat = BY[method][3]
    R.set_global_seed(int(seed))                       # (d) 进入 DataLoader/训练循环前再次设种子
    tr = np.asarray(tr_pos, dtype=np.int64)
    prior = torch.as_tensor(R.fold_prior_log([int(D.qy[p]) for p in tr], D.labels),
                            dtype=torch.float32, device=dev)
    lr_head = float(combo.get("lr_head", 1e-3))
    tau = float(combo.get("tau", TAU_BS))
    lr_bb = float(combo.get("lr_backbone", lr_head))
    bb_params = [p for p in model.parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    params = bb_params + head_params
    if kind in ("dino_lora_ce", "dino_lora_bs"):
        groups = [{"params": params, "lr": lr_head}]
    elif kind == "ft_dino":
        groups = [{"params": bb_params, "lr": lr_bb}, {"params": head_params, "lr": HEAD_LR_FT}]
    else:
        groups = [{"params": bb_params, "lr": lr_bb}, {"params": head_params, "lr": HEAD_LR_FT}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    n_steps_ep = math.ceil(len(tr) / (micro_bs * accum))
    total_steps = max(1, int(epochs) * n_steps_ep)
    warm = max(1, int(round(0.05 * total_steps)))       # P1-1: 与 Batch 1 一致，总步数 5% 预热
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else
        0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total_steps - warm))))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    aug_gen = R.make_generator(int(seed) + 9001, dev)
    es = R.EarlyStopper(pat, MIN_DELTA)
    curve = []
    best_state = None; best_epoch = 0; best_score = None; stopped = False
    t_train = 0.0; t_val = 0.0
    for ep in range(1, int(epochs) + 1):
        model.train(); head.train()
        perm = torch.randperm(len(tr), generator=gen).numpy()
        tot, nb = 0.0, 0
        tt0 = time.perf_counter()
        micro = [perm[s:s + micro_bs] for s in range(0, len(perm), micro_bs)]
        n_win = (len(micro) + accum - 1) // accum
        for wi in range(n_win):
            win = micro[wi * accum:(wi + 1) * accum]
            k_win = len(win)                            # P1-2: 实际累积窗口微批数（末窗可为 1）
            opt.zero_grad(set_to_none=True)
            for mb in win:
                pos = [int(tr[i]) for i in mb]
                if guard is not None:
                    guard.check(pos)
                f = feats(model, np.asarray(pos, dtype=np.int64), D, dev, aug_gen, norm, kind).to(dev)
                logits = head(f)
                y = torch.as_tensor(R.pos_to_index([int(D.qy[p]) for p in pos], D.labels), device=dev)
                if kind == "dino_lora_ce":
                    loss = F.cross_entropy(logits, y)
                else:
                    loss = F.cross_entropy(R.bsm_logits(logits, prior, tau), y)
                (loss / k_win).backward()
                tot += float(loss.detach()); nb += 1
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        t_train += time.perf_counter() - tt0
        score, mb = None, None
        if va_pos is not None and len(va_pos):
            tv0 = time.perf_counter()
            pv = predict(model, head, np.asarray(va_pos, dtype=np.int64), D, dev, norm, kind, guard=guard)
            t_val += time.perf_counter() - tv0
            score, mb = R._score_block(pv["pred_real_ids"], D.qy[va_pos], D.labels, D.buckets, c_eval)
        curve.append({"epoch": ep, "loss": round(tot / max(nb, 1), 6), "score": score})
        if va_pos is not None and len(va_pos):
            stop = es.step(ep, score)
            if stop:
                stopped = True
            if ep == es.best_epoch:
                best_state = {"bb": {n: p.detach().cpu().clone() for n, p in model.named_parameters()},
                              "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
                best_epoch, best_score = ep, score
            if stopped:
                break
    if va_pos is not None and len(va_pos) and best_state is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best_state["bb"]:
                    p.copy_(best_state["bb"][n].to(p.device))
        head.load_state_dict({k: v.to(dev) for k, v in best_state["head"].items()})
    else:
        best_epoch = int(epochs)
        best_score = curve[-1]["score"] if curve else None
    return {"curve": curve, "best_epoch": int(best_epoch), "best_score": best_score,
            "stopped_early": bool(stopped), "epochs_run": len(curve),
            "train_sec": round(t_train, 3), "val_sec": round(t_val, 3),
            "warmup_steps": int(warm), "total_steps": int(total_steps),
            "n_steps_ep": int(n_steps_ep)}


'''
s = s[:t_start] + new_train + s[t_end:]

# ---------------- run_single ----------------
r_start = s.find("def run_single(")
r_end = s.find("def _akey(")
assert 0 < r_start < r_end
new_run_single = '''def run_single(method, stage, seed, fold, rnd, combo, D, dev, epochs, c_eval=None):
    kind = BY[method][1]
    ent = D.inner_idx[(fold, rnd)] if stage == "inner" else D.outer[fold]
    tr = np.asarray(ent["train_ids"], dtype=np.int64)
    va = None if stage == "outer" else np.asarray(ent["val_ids"], dtype=np.int64)
    te = np.asarray(D.outer[fold]["outer_ids"], dtype=np.int64) if stage == "outer" else None
    forbidden = set(int(x) for x in D.outer[fold]["outer_ids"])
    rk = run_key(method, stage, seed, fold, rnd, combo, epochs, dev)
    micro, accum = BS, 1
    for attempt in range(2):
        _dev_tel(dev)
        t0 = time.perf_counter()
        try:
            model, head, info, norm = build_model(method, dev, seed=seed)   # P0-2 统一种子顺序
            t_tr0 = time.perf_counter()
            g = OuterGuard(forbidden)
            res = train_run(method, model, head, tr, va, D, dev, seed, epochs, combo, norm,
                            micro_bs=micro, accum=accum,
                            c_eval=(D.c_eval(fold, rnd) if stage == "inner" else None),
                            guard=g)
            train_wall = time.perf_counter() - t_tr0
            pinfo = None; infer = None; t_inf = 0.0
            if stage == "outer":
                pv = predict(model, head, te, D, dev, norm, kind, guard=None)  # Outer 测试推理（唯一允许处）
                t_inf = pv["infer_sec"]
                path = PREDS / f"p1_{method}_s{int(seed)}_{fold}.tsv"
                path.parent.mkdir(parents=True, exist_ok=True)
                true_real = [int(x) for x in D.qy[te]]
                lines = ["pos\\tpred_index\\tpred_real_id\\ttrue_real_id"]
                for p, pi, pr, tr_ in zip(te, pv["pred_index"], pv["pred_real_ids"], true_real):
                    lines.append(f"{int(p)}\\t{int(pi)}\\t{int(pr)}\\t{int(tr_)}")
                path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
                pinfo = {"path": str(path), "bytes": int(path.stat().st_size),
                         "sha256": sha_file(path), "n": int(len(te))}
                infer = round(t_inf / max(len(te), 1) * 1000.0, 4) if t_inf else None
            wall = time.perf_counter() - t0
            rec = {"arch": ARCH, "exec_version": EXEC_VERSION, "runner_sha256": _runner_sha(),
                   "method": method, "stage": stage, "seed": int(seed),
                   "outer_fold": str(fold), "inner_round": int(rnd), "combo": combo,
                   "hyperparams": combo, "status": "ok", "n_train": int(len(tr)),
                   "n_val": int(0 if va is None else len(va)), "max_epochs": int(epochs),
                   "epochs_run": int(res["epochs_run"]), "best_epoch": int(res["best_epoch"]),
                   "score": res["best_score"], "curve": res["curve"],
                   "stopped_early": res["stopped_early"],
                   "outer_guard": {"violations": int(g.violations),
                                   "checked_batches": int(g.checked_batches),
                                   "checked_tokens": int(g.checked_tokens),
                                   "forbidden_n": len(forbidden)},
                   "device": dev, "fixture": "real", "split_version": SPLIT_VERSION,
                   "precision": "fp32", "augment": True, "augment_impl": "exp022_pixel_augment",
                   "bs": BS, "micro_bs": int(micro), "grad_accum": int(accum),
                   "warmup_steps": int(res.get("warmup_steps", 0)),
                   "total_steps": int(res.get("total_steps", 0)),
                   "timing": {"train_sec": res["train_sec"], "val_sec": res["val_sec"],
                              "infer_sec": round(t_inf, 3), "wall_sec": round(wall, 3)},
                   "wall_sec": round(wall, 3), "infer_ms_per_img": infer,
                   "resource": _res(dev, t0), "preds": pinfo,
                   "init_lora_sha256": info.get("init_lora_sha256"),
                   "init_head_sha256": info.get("init_head_sha256"),
                   "model_info": {k: info.get(k) for k in
                                  ("init", "backbone", "params_backbone_total", "params_head",
                                   "params_trainable", "lora_trainable_params", "full_sft",
                                   "norm_mean", "norm_std", "pool", "feat_dim", "clip_512_proj",
                                   "clip_family", "init_lora_sha256", "init_head_sha256")},
                   "rkey": rk, "ts": time.time(), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            return rec
        except RuntimeError as e:                                    # noqa: BLE001
            if "out of memory" in str(e).lower() and micro == BS:
                print(f"[oom] {method} {stage}: micro 16 accum 2", flush=True)
                micro, accum = 16, 2
                try:
                    torch.cuda.empty_cache()
                except Exception:                                    # noqa: BLE001
                    pass
                continue
            raise
    raise RuntimeError("unreachable")


'''
s = s[:r_start] + new_run_single + s[r_end:]

# ---------------- selection machinery: replace select_group + pending_plan ----------------
sel_start = s.find("def select_group(")
pend_end = s.find("def dry_run_matrix(")
assert 0 < sel_start < pend_end
new_sel = '''def inner_group_records(method, recs, seed, fold):
    """P0-3：从当前版本 status==ok 记录取每候选精确 3 轮（0,1,2），任何缺失/重复/失败 → Fail-Closed。"""
    grid = BY[method][4]
    valid = [r for r in recs if r.get("method") == method and r.get("stage") == "inner"
             and int(r.get("seed", -1)) == int(seed) and r.get("outer_fold") == fold
             and r.get("status") == "ok" and r.get("exec_version") == EXEC_VERSION]
    bad_ver = [r for r in recs if r.get("method") == method and r.get("stage") == "inner"
               and int(r.get("seed", -1)) == int(seed) and r.get("outer_fold") == fold
               and r.get("status") == "ok" and r.get("exec_version") != EXEC_VERSION]
    if bad_ver:
        raise SelectionError(f"OLD_VERSION_RECORDS {method} s{seed} {fold}: {len(bad_ver)}")
    by = {}
    for c in grid:
        ck = _combo_key(c)
        rs = [r for r in valid if _combo_key(r.get("combo") or {}) == ck]
        if len(rs) == 0:
            raise SelectionError(f"MISSING_CANDIDATE {method} s{seed} {fold} combo={c}")
        if any(r.get("score") is None for r in rs):
            raise SelectionError(f"MISSING_SCORE {method} s{seed} {fold} combo={c}")
        rounds = sorted(int(r.get("inner_round", -1)) for r in rs)
        if len(rs) != 3 or rounds != [0, 1, 2]:
            raise SelectionError(f"BAD_ROUNDS {method} s{seed} {fold} combo={c} n={len(rs)} rounds={rounds}")
        by[ck] = sorted(rs, key=lambda r: int(r["inner_round"]))
    return by


def _epoch_curve(rs):
    ep = {}
    for r in rs:
        for c in (r.get("curve") or []):
            if c.get("score") is not None:
                ep.setdefault(int(c["epoch"]), []).append(float(c["score"]))
    return {e: float(np.mean(v)) for e, v in ep.items()}


def _lr_of(combo):
    return float(combo.get("lr_head", combo.get("lr_backbone", 0.0)))


def select_group(method, recs, seed, fold, D=None):
    """P0-3/P1-1：全量重推选参；dinov2_std_lora_bs 复刻 Batch 1 分层（先 tau、再 lr、再 best_epoch）。"""
    grid = BY[method][4]
    by = inner_group_records(method, recs, seed, fold)
    means = {ck: float(np.mean([float(r["score"]) for r in rs])) for ck, rs in by.items()}
    joint_ck = max(means, key=lambda k: (means[k], -_lr_of(json.loads(k))))
    diag = {"joint_best_combo": json.loads(joint_ck), "joint_best_mean": round(means[joint_ck], 6)}
    if method == "dinov2_std_lora_bs":
        by_tau = {}
        for ck, rs in by.items():
            tau = float(json.loads(ck).get("tau", 0.0))
            by_tau.setdefault(tau, []).extend(float(r["score"]) for r in rs)
        tau_means = {t: float(np.mean(v)) for t, v in by_tau.items()}
        tau_star = max(tau_means, key=lambda t: (tau_means[t], -t))
        cand = [ck for ck in means if float(json.loads(ck).get("tau", 0.0)) == tau_star]
        if not cand:
            raise SelectionError(f"NO_CANDIDATE_FOR_TAU tau*={tau_star}")
        h_ck = max(cand, key=lambda k: (means[k], -_lr_of(json.loads(k))))
        diag.update({"tau_star": tau_star,
                     "tau_means": {str(k): round(v, 7) for k, v in tau_means.items()},
                     "hierarchical_best_combo": json.loads(h_ck),
                     "hierarchical_best_mean": round(means[h_ck], 6),
                     "hierarchical_equals_joint": bool(h_ck == joint_ck)})
    else:
        h_ck = joint_ck
    mean_ep = _epoch_curve(by[h_ck])
    if not mean_ep:
        raise SelectionError(f"NO_EPOCH_CURVE {method} s{seed} {fold}")
    be = max(mean_ep, key=lambda e: (mean_ep[e], -e))
    return {"combo": json.loads(h_ck), "combo_key": h_ck,
            "combo_mean_score": round(means[h_ck], 6), "best_epoch": int(be),
            "mean_score_at_best": round(mean_ep[be], 6),
            "joint_argmax_diagnostic": diag}


def recompute_selection(method, recs):
    out = {}
    for seed in SEEDS:
        for fold in FOLDS:
            out[f"s{seed}|{fold}"] = select_group(method, recs, seed, fold)
    if len(out) != 12:
        raise SelectionError("SELECT_GROUPS != 12")
    return out


def verify_or_write_selection(method, recs, path=None):
    """从当前 runs.jsonl 全量重推选参；若磁盘已有 selection.json 必须逐字段一致，否则 Fail-Closed。"""
    path = SEL if path is None else Path(path)
    groups = recompute_selection(method, recs)
    doc = {}
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:                                        # noqa: BLE001
            raise SelectionError(f"SELECTION_CACHE_UNREADABLE: {e}")
    existing = (doc.get(method) or {}).get("groups")
    if existing is not None and existing != groups:
        raise SelectionError(f"SELECTION_CACHE_TAMPER {method}: on-disk selection != recomputed")
    doc[method] = {"groups": groups, "exec_version": EXEC_VERSION,
                   "runner_sha256": _runner_sha(), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    jdump(doc, path)
    return groups


def pending_plan(method, D, recs, device=None):
    """返回该配置待执行的 inner 计划（基于已完成 rkey 去重 + 固定矩阵）。"""
    grid = BY[method][4]
    max_ep = BY[method][2]
    device = "cuda:0" if device is None else device
    done = {r.get("rkey") for r in recs if r.get("status") == "ok" and r.get("exec_version") == EXEC_VERSION}
    out = []
    for seed in SEEDS:
        for fold in FOLDS:
            for rnd in range(3):
                for combo in grid:
                    rk = run_key(method, "inner", seed, fold, rnd, combo, max_ep, device)
                    if rk not in done:
                        out.append(("inner", seed, fold, rnd, combo))
    return out


'''
s = s[:sel_start] + new_sel + s[pend_end:]

# ---------------- run_method ----------------
rm_start = s.find("def run_method(")
rm_end = s.find("def summary(")
assert 0 < rm_start < rm_end
new_rm = '''def run_method(method, dev, deadline_ts, buffer_sec):
    global _RM_LABELS
    D = Data() if _DATA_HOOK is None else _DATA_HOOK()
    _RM_LABELS = [int(x) for x in D.labels.tolist()]
    recs = load_recs()
    done = {r.get("rkey") for r in recs if r.get("status") == "ok" and r.get("exec_version") == EXEC_VERSION}
    grid = BY[method][4]
    max_ep = BY[method][2]
    def est(stage):
        ws = [float(r.get("wall_sec") or 0) for r in recs if r.get("method") == method
              and r.get("stage") == stage and r.get("status") == "ok"
              and r.get("exec_version") == EXEC_VERSION]
        return float(np.median(ws)) if ws else (330.0 if stage == "inner" else 420.0)
    def gate(st):
        return deadline_ts <= 0 or (time.time() + buffer_sec + 1.15 * est(st)) <= deadline_ts
    # ---- inner ----
    for seed in SEEDS:
        for fold in FOLDS:
            for rnd in range(3):
                for combo in grid:
                    rk = run_key(method, "inner", seed, fold, rnd, combo, max_ep, dev)
                    if rk in done:
                        continue
                    if not gate("inner"):
                        print(f"[time] STOP inner {method} s{seed} {fold} r{rnd}", flush=True)
                        return 4
                    rec = run_single(method, "inner", seed, fold, rnd, combo, D, dev, max_ep)
                    rec["rkey"] = rk
                    append_rec(rec); recs.append(rec); done.add(rk)
                    print(f"[run] inner {method} s{seed} {fold} r{rnd} cfg={combo} score={rec['score']} "
                          f"exec={rec['exec_version']} wall={rec['wall_sec']:.1f}s", flush=True)
    # ---- select（P0-3：绝不盲信缓存，全量重推 + 硬校验 + 缓存逐字段比对） ----
    try:
        sel = verify_or_write_selection(method, recs)
    except SelectionError as e:
        print(f"[select][FAIL-CLOSED] {method}: {e}", flush=True)
        return 5
    print(f"[select] {method} FAIL-CLOSED-verified 12 groups; " +
          " | ".join(f"{k}:{v['combo']} be={v['best_epoch']}" for k, v in list(sel.items())[:3]), flush=True)
    # ---- outer ----
    for seed in SEEDS:
        for fold in FOLDS:
            s = sel[f"s{seed}|{fold}"]
            combo, be = s["combo"], int(s["best_epoch"])
            rk = run_key(method, "outer", seed, fold, -1, combo, be, dev)
            if rk in done:
                continue
            if not gate("outer"):
                print(f"[time] STOP outer {method} s{seed} {fold}", flush=True)
                return 4
            rec = run_single(method, "outer", seed, fold, -1, combo, D, dev, be)
            rec["rkey"] = rk
            append_rec(rec); recs.append(rec); done.add(rk)
            print(f"[run] outer {method} s{seed} {fold} ep={be} wall={rec['wall_sec']:.1f}s "
                  f"alloc={(rec['resource'].get('max_memory_allocated_bytes') or 0)/2**30:.2f}GiB "
                  f"infer={rec['infer_ms_per_img']}ms/img", flush=True)
    return 0


'''
s = s[:rm_start] + new_rm + s[rm_end:]

# ---------------- summary strict ----------------
sm_start = s.find("def summary(")
sm_end = s.find("def append_summary(")
assert 0 < sm_start < sm_end
new_summary = '''_FOLD_ROWS = {"X": 2728, "G": 2426, "H": 3289, "L": 888}


def summary(method, D):
    recs = [r for r in load_recs() if r.get("method") == method and r.get("status") == "ok"
            and r.get("exec_version") == EXEC_VERSION]
    outer = [r for r in recs if r["stage"] == "outer"]
    inner = [r for r in recs if r["stage"] == "inner"]
    n_combo = len(BY[method][4])
    exp_inner = 4 * 3 * 3 * n_combo
    checks = {"inner_count_exact": len(inner) == exp_inner}
    pairs = [(int(r["seed"]), r["outer_fold"]) for r in outer]
    exp_pairs = {(s, f) for s in SEEDS for f in FOLDS}
    checks["outer_12_unique_pairs"] = (len(outer) == 12 and len(set(pairs)) == 12 and set(pairs) == exp_pairs)
    pred_files_ok = True; sha_ok = True; rows_ok = True; map_ok = True
    for r in outer:
        f = r["outer_fold"]
        pp = Path(r["preds"]["path"])
        if not pp.is_file():
            pred_files_ok = False; continue
        sha_ok &= (r["preds"].get("sha256") == sha_file(pp))
        ls = pp.read_text(encoding="utf-8").splitlines()
        exp_n = _FOLD_ROWS[f]
        rows_ok &= (len(ls) > 0 and ls[0] == "pos\\tpred_index\\tpred_real_id\\ttrue_real_id"
                    and len(ls) - 1 == exp_n and int(r["preds"].get("n", -1)) == exp_n)
        oids = set(int(x) for x in D.outer[f]["outer_ids"])
        pos_ok = True; lab_ok = True
        if len(ls) - 1 == exp_n:
            ps, pidx, preal, treal = [], [], [], []
            for ln in ls[1:]:
                c = ln.split("\\t")
                ps.append(int(c[0])); pidx.append(int(c[1])); preal.append(int(c[2])); treal.append(int(c[3]))
            pos_ok = (set(ps) == oids and len(set(ps)) == len(ps))
            lab_ok = (all(int(D.qy[p]) == t for p, t in zip(ps, treal))
                      and all(int(D.labels[i]) == rr for i, rr in zip(pidx, preal)))
        map_ok &= (pos_ok and lab_ok)
    checks.update({"pred_files_exist_12": len(outer) == 12 and pred_files_ok,
                   "pred_sha256_match": sha_ok, "pred_rows_exact_frozen": rows_ok,
                   "sample_ids_labels_consistent": map_ok})
    complete = all(checks.values())
    if not complete:
        return {"method": method, "complete": False, "checks": checks,
                "n_outer": len(outer), "n_inner": len(inner), "expected_inner": exp_inner}
    rows = []
    tail30 = set(int(c) for c in D.buckets["tail"])
    tail27 = tail30 - {107, 126, 209}
    idx = {int(c): i for i, c in enumerate(D.labels.tolist())}
    for r in outer:
        ls = Path(r["preds"]["path"]).read_text(encoding="utf-8").splitlines()[1:]
        pr = np.array([int(x.split("\\t")[2]) for x in ls]); tr = np.array([int(x.split("\\t")[3]) for x in ls])
        mb = S1.metrics_block(pr, tr, D.labels, D.buckets)
        cm = S1.confusion(pr, tr, D.labels); f1, den, sup = S1.f1_parts(cm)
        def bf1(ids):
            ids = [c for c in ids if int(c) in idx]
            m = np.zeros(len(D.labels), bool)
            for c in ids:
                m[idx[int(c)]] = True
            v = m & (den > 0)
            return float(f1[v].mean()) if v.any() else None
        rows.append({"seed": int(r["seed"]), "fold": r["outer_fold"], "macro_f1": float(mb["macro_f1"]),
                     "top1": float(mb["top1"]), "head": float(mb["head"]["mean_f1"]),
                     "medium": float(mb["medium"]["mean_f1"]), "tail30": bf1(sorted(tail30)),
                     "tail27": bf1(sorted(tail27))})
    keys = ["macro_f1", "top1", "head", "medium", "tail30", "tail27"]
    mean = {k: round(float(np.mean([x[k] for x in rows if x[k] is not None])), 6) for k in keys}
    mi = outer[0].get("model_info") or {}
    peak = max((r.get("resource") or {}).get("max_memory_allocated_bytes", 0) for r in recs)
    inf = [float(r["infer_ms_per_img"]) for r in outer if r.get("infer_ms_per_img")]
    wall = sum(float(r.get("wall_sec") or 0) for r in recs)
    return {"method": method, "complete": True, "checks": checks, "n_outer": len(outer),
            "n_inner": len(inner), "mean_over_12": mean,
            "trainable_params": mi.get("params_trainable"),
            "params_total": (mi.get("params_backbone_total") or 0) + (mi.get("params_head") or 0),
            "peak_alloc_GiB": round(peak / 2**30, 4),
            "infer_ms_img_mean": round(float(np.mean(inf)), 3) if inf else None,
            "wall_h": round(wall / 3600.0, 3), "rows": rows, "model_info": mi}


'''
s = s[:sm_start] + new_summary + s[sm_end:]

# ---------------- smoke fix ----------------
sk_start = s.find("def smoke(")
sk_end = s.find('if __name__ == "__main__":')
assert 0 < sk_start < sk_end
new_smoke = '''def smoke(dev):
    """P0-1 修复：仅用当前折 Inner Val 样本（绝不触碰 D.outer），显式传 c_eval，真实 outer_guard 计数。"""
    global _RM_LABELS
    D = Data() if _DATA_HOOK is None else _DATA_HOOK()
    _RM_LABELS = [int(x) for x in D.labels.tolist()]
    out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev,
           "exec_version": EXEC_VERSION, "runner_sha256": _runner_sha(),
           "thresholds": {"finite": True, "outer_guard_violations": 0,
                          "peak_alloc_GiB_lt": 20.0, "val_macro_f1_gt": 0.15},
           "configs": {}, "verdict": "PASS"}
    fold, rnd = "X", 0
    ent = D.inner_idx[(fold, rnd)]
    tr = np.asarray(ent["train_ids"], dtype=np.int64)
    va = np.asarray(ent["val_ids"], dtype=np.int64)
    c_eval = D.c_eval(fold, rnd)
    forbidden = set(int(x) for x in D.outer[fold]["outer_ids"])      # 仅用于防越权断言
    for method in METHODS:
        grid = BY[method][4]
        combo = grid[-1]
        try:
            _dev_tel(dev)
            t0 = time.perf_counter()
            model, head, info, norm = build_model(method, dev, seed=42)
            g = OuterGuard(forbidden)
            res = train_run(method, model, head, tr, va, D, dev, 42, 1, combo, norm,
                            c_eval=c_eval, guard=g)
            pv = predict(model, head, va, D, dev, norm, BY[method][1], guard=g)   # 仅 Inner Val
            score, _mb = R._score_block(pv["pred_real_ids"], D.qy[va], D.labels, D.buckets, c_eval)
            wall = time.perf_counter() - t0
            r = _res(dev, t0)
            sc = [c["score"] for c in res["curve"]]
            fin = all(math.isfinite(c["loss"]) for c in res["curve"]) and math.isfinite(score)
            ok = (fin and score > 0.15 and (r.get("max_memory_allocated_bytes") or 1e18) / 2**30 < 20.0
                  and int(g.violations) == 0)
            out["configs"][method] = {
                "combo": combo, "loss": res["curve"][-1]["loss"],
                "val_macro_f1": round(float(score), 6), "finite": bool(fin),
                "c_eval_used": True, "outer_accessed": False,
                "guard_violations_probe": int(g.violations),
                "guard_checked_batches": int(g.checked_batches),
                "guard_checked_tokens": int(g.checked_tokens),
                "peak_alloc_GiB": round((r.get("max_memory_allocated_bytes") or 0) / 2**30, 3),
                "peak_res_GiB": round((r.get("max_memory_reserved_bytes") or 0) / 2**30, 3),
                "wall_sec": round(wall, 1), "feat_dim": info.get("feat_dim"),
                "clip_512_proj": info.get("clip_512_proj"),
                "params_trainable": info.get("params_trainable"),
                "init_lora_sha256": info.get("init_lora_sha256"),
                "init_head_sha256": info.get("init_head_sha256"),
                "PASS": bool(ok)}
            print("[smoke]", method, json.dumps(out["configs"][method], ensure_ascii=False), flush=True)
            if not ok:
                out["verdict"] = "FAIL"
        except Exception as e:                                        # noqa: BLE001
            import traceback; traceback.print_exc()
            out["configs"][method] = {"error": repr(e)[:300], "PASS": False}
            out["verdict"] = "FAIL"
    (LOGS).mkdir(parents=True, exist_ok=True)
    jdump(out, LOGS / "smoke_p1.json")
    print("[smoke] verdict =", out["verdict"], flush=True)
    return 0 if out["verdict"] == "PASS" else 2


'''
s = s[:sk_start] + new_smoke + s[sk_end:]

# prepare stage: build_model now takes seed; update call
rep('            m, h, inf, norm = build_model(a.method, "cpu")',
    '            m, h, inf, norm = build_model(a.method, "cpu", seed=0)')

# driver: handle FAIL-CLOSED rc=5 -> stop queue
D = "experiments/exp_022_batch2_p1/p1_driver.sh"
ds = io.open(D, encoding="utf-8").read()
ds = ds.replace('''    elif [ "$RC" -eq 4 ]; then
        _log "TIME_STOP_INSIDE $M -> break"; break''',
'''    elif [ "$RC" -eq 4 ]; then
        _log "TIME_STOP_INSIDE $M -> break"; break
    elif [ "$RC" -eq 5 ]; then
        _log "FAIL_CLOSED_SELECTION $M -> break"; break''')
io.open(D, "w", encoding="utf-8", newline="").write(ds)

io.open(P, "w", encoding="utf-8", newline="").write(s)
import ast
ast.parse(s)
print("runner patched OK; lines:", s.count("\n"), "chars:", len(s))
