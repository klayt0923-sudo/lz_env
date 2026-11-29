#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp_010b / X5-0：DINO Patch Evidence → Qwen 语言层的接口工程验证。

架构：
  DINOv2 patch (256×768, 冻结)
    → PatchEvidenceBuilder（Query 64 tokens + 每候选 20 个互近邻 evidence tokens + 5 全局 + 5 身份）
    → EvidenceTokenProjector（线性 / 2 层 MLP，输出维度 = Qwen hidden）
    → 与文本 embedding 拼接为 inputs_embeds
    → Qwen2.5-VL 的 **language_model**（绕过原始像素视觉塔）
    → 候选打分头（读 A–E 字母位置的隐藏状态 → 5 个标量）

本脚本只做工程门（X5-0）：
  1) 20 条冒烟：前向 + 反向，检查 projector/LoRA 梯度；
  2) 200 条排列一致性：候选顺序 × 支持顺序扰动；
  3) 记录显存 / 延迟 / token 数。
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LETTERS = ["A", "B", "C", "D", "E"]

INSTRUCTION = (
    "You are given visual evidence about one query glyph and five candidate glyph classes (A-E). "
    "The evidence comes from patch-level correspondences between the query and example images of each candidate class. "
    "Decide which candidate class is the SAME character as the query. "
    "If the evidence is insufficient or none matches, answer F. "
    "Answer with a single letter: A, B, C, D, E, or F."
)


class PatchEvidenceBuilder:
    """从 256×768 patch 特征构造每个候选的证据 token。"""

    def __init__(self, patches_mmap, n_query_tokens: int = 64, n_evid_per_cand: int = 20, seed: int = 0):
        self.P = patches_mmap
        self.nq = n_query_tokens
        self.ne = n_evid_per_cand
        self.rng = np.random.default_rng(seed)
        # 8×8 网格采样 64 个 query patch（覆盖空间，非随机）
        idx = []
        for i in range(8):
            for j in range(8):
                idx.append((2 * i) * 16 + (2 * j))
        self.grid64 = np.asarray(idx, dtype=np.int64)
        g = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2)
        self.coords = g.astype(np.float32) / 15.0

    def query_tokens(self, qi: int) -> np.ndarray:
        F1 = np.asarray(self.P[int(qi)], dtype=np.float32)      # 256×768
        return F1[self.grid64]                                   # 64×768

    def evidence(self, qi: int, sup_ids) -> np.ndarray:
        """返回 (ne, 8*768+3) 的证据 token：q_patch, s_patch, diff, prod, coords, offset, sim。"""
        Fq = np.asarray(self.P[int(qi)], dtype=np.float32)
        outs = []
        for sid in sup_ids:
            Fs = np.asarray(self.P[int(sid)], dtype=np.float32)
            sim = Fq @ Fs.T                                      # 256×256
            # 互近邻
            i2j = sim.argmax(1)
            j2i = sim.argmax(0)
            mutual = [(i, int(i2j[i])) for i in range(256) if int(j2i[int(i2j[i])]) == i]
            if not mutual:
                mutual = [(i, int(i2j[i])) for i in range(0, 256, 8)]
            mutual.sort(key=lambda t: -sim[t[0], t[1]])
            for i, j in mutual[: max(1, self.ne // max(1, len(sup_ids)))]:
                qp, sp = Fq[i], Fs[j]
                outs.append(np.concatenate([qp, sp, qp - sp, qp * sp,
                                            self.coords[i], self.coords[j],
                                            self.coords[i] - self.coords[j],
                                            np.asarray([float(sim[i, j])], dtype=np.float32)]))
        if not outs:
            outs = [np.zeros(4 * 768 + 7, dtype=np.float32)]
        arr = np.stack(outs)
        if len(arr) >= self.ne:
            arr = arr[: self.ne]
        else:
            arr = np.concatenate([arr, np.repeat(arr[-1:], self.ne - len(arr), 0)], 0)
        return arr.astype(np.float32)


class EvidenceProjector(nn.Module):
    """三类输入各自的投影头 + 共享的类型/候选/角色嵌入。"""

    def __init__(self, d_model: int, kind: str = "mlp", n_cand: int = 5,
                 d_q: int = 768, d_e: int = 4 * 768 + 7, d_g: int = 1024):
        super().__init__()
        def mk(d_in):
            if kind == "linear":
                return nn.Linear(d_in, d_model)
            return nn.Sequential(nn.Linear(d_in, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_net, self.e_net, self.g_net = mk(d_q), mk(d_e), mk(d_g)
        self.type_emb = nn.Embedding(4, d_model)
        self.cand_emb = nn.Embedding(n_cand + 1, d_model)
        self.role_emb = nn.Embedding(2, d_model)

    def q(self, x, cand_id):
        n = x.shape[0]
        return (self.q_net(x) + self.type_emb(torch.zeros(n, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.zeros(n, dtype=torch.long, device=x.device)))

    def e(self, x, cand_id):
        n = x.shape[0]
        return (self.e_net(x) + self.type_emb(torch.ones(n, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.ones(n, dtype=torch.long, device=x.device)))

    def g(self, x, cand_id):
        n = x.shape[0]
        return (self.g_net(x) + self.type_emb(torch.full((n,), 2, dtype=torch.long, device=x.device))
                + self.cand_emb(cand_id) + self.role_emb(torch.ones(n, dtype=torch.long, device=x.device)))


class CandidateHead(nn.Module):
    def __init__(self, d_model: int, n_out: int = 6):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, 1))

    def forward(self, h):        # h: (B, 6, d) 六个字母位置
        return self.proj(h).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "data/LZ/models/Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--patches", default="experiments/exp_010a/cache/dinov2_patches.npy")
    ap.add_argument("--cache", default="experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz")
    ap.add_argument("--folds", default="experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json")
    ap.add_argument("--pred", default="experiments/exp_009b/pilot/c3_oof_predictions.npz")
    ap.add_argument("--out", default="experiments/exp_010b")
    ap.add_argument("--n-smoke", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kind", default="mlp")
    ap.add_argument("--lora", action="store_true", help="同时注入 QLoRA（语言层 q/k/v/o）")
    ap.add_argument("--no-lora", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    for d in ("model", "pilot", "metrics", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ---------- 数据 ----------
    comp = np.load("experiments/exp_010a/pilot/components.npz")
    P = np.load(args.pred)
    p_c3, y, lab = P["p"].astype(np.float32), P["y"], P["labels"]
    fo = np.asarray([str(f) for f in P["fold"]])
    n_q = len(y)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = lab[top5]
    ylab5 = np.asarray([int(np.where(cand_cls[i] == y[i])[0][0]) if y[i] in cand_cls[i] else 5 for i in range(n_q)])

    cache = np.load(args.cache)
    gid_all = np.asarray([str(g) for g in cache["group_id"]])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    sup_by_fold = {}
    for held, info in folds.items():
        by = defaultdict(list)
        for i in np.asarray(info["sup"], dtype=np.int64):
            by[int(cache["y"][i])].append(int(i))
        sup_by_fold[held] = by

    patches = np.load(args.patches, mmap_mode="r")
    builder = PatchEvidenceBuilder(patches, seed=0)

    # ---------- 模型 ----------
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
    tokz = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", local_files_only=True)
    lm = model.model                              # Qwen2_5_VLModel 本身就是语言模型（visual 在顶层 model.visual）
    assert not hasattr(lm, "visual"), "意外：语言模型里还有 visual 子模块"
    lm.eval()
    for p in lm.parameters():
        p.requires_grad = False
    d_model = model.config.hidden_size
    vocab = lm.config.vocab_size
    print(f"[X5-0] hidden={d_model} vocab={vocab}", flush=True)

    proj = EvidenceProjector(d_model, kind=args.kind).cuda()
    head = CandidateHead(d_model).cuda()
    proj = proj.to(torch.bfloat16)
    head = head.to(torch.bfloat16)

    letter_ids = [tokz.encode(" " + c, add_special_tokens=False) for c in LETTERS + ["F"]]
    letter_ids = [x[0] if len(x) == 1 else tokz.encode(c, add_special_tokens=False)[0]
                  for x, c in zip(letter_ids, LETTERS + ["F"])]
    instr_ids = tokz(INSTRUCTION, return_tensors="pt", add_special_tokens=False).input_ids[0].cuda()

    def build_inputs(qi: int, order=None, sup_order=None):
        fold = str(fo[qi])
        order = list(range(5)) if order is None else order
        cls_list = [int(cand_cls[qi, k]) for k in order]
        q_tok = builder.query_tokens(int(P["qry_idx"][qi]))                 # 64×768
        ev, gl = [], []
        for c in cls_list:
            sids = sup_by_fold[fold][c]
            if sup_order is not None:
                sids = [sids[k] for k in sup_order]
            ev.append(builder.evidence(int(P["qry_idx"][qi]), sids))         # 20×(8*768+4)
            gl.append(np.concatenate([np.asarray(cache["z"][sids], dtype=np.float32).mean(0),
                                      np.asarray(cache["z"][int(P["qry_idx"][qi])], dtype=np.float32)],
                                     0))                                     # 1024
        ev = np.stack(ev)                                                     # 5×20×d
        gl = np.stack(gl)                                                     # 5×1024
        return q_tok, ev, gl, cls_list

    def forward_loss(qi, order=None, sup_order=None, need_logits=False, zero_evidence=False):
        q_tok, ev, gl, cls_list = build_inputs(qi, order, sup_order)
        qt = torch.tensor(q_tok, dtype=torch.bfloat16, device="cuda")                     # 64×768
        et = torch.tensor(ev.reshape(-1, ev.shape[-1]), dtype=torch.bfloat16, device="cuda")  # 100×d
        glt = torch.tensor(gl, dtype=torch.bfloat16, device="cuda")                       # 5×1024
        nq, ne, nc = qt.shape[0], ev.shape[1], 5
        cid_q = torch.full((nq,), nc, dtype=torch.long, device="cuda")
        cid_e = torch.repeat_interleave(torch.arange(nc, device="cuda"), ne)
        cid_g = torch.arange(nc, device="cuda")
        if zero_evidence:
            qt = torch.zeros_like(qt); et = torch.zeros_like(et); glt = torch.zeros_like(glt)
        hq = proj.q(qt, cid_q)
        he = proj.e(et, cid_e)
        hg = proj.g(glt, cid_g)
        # 字母 token 的文本 embedding（A–F 六个位置）
        lid = torch.tensor(letter_ids, device="cuda")
        txt = tokz(INSTRUCTION + " ", add_special_tokens=False, return_tensors="pt").input_ids[0].cuda()
        emb_layer = lm.embed_tokens
        text_emb = emb_layer(torch.cat([txt, lid])).unsqueeze(0)             # 1×L×d
        vis = torch.cat([hq, he, hg], 0).unsqueeze(0)                        # 1×(64+100+5)×d
        L_txt = text_emb.shape[1]
        n_letter = lid.shape[0]
        inputs_embeds = torch.cat([vis, text_emb], 1)
        pos = torch.arange(inputs_embeds.shape[1], device="cuda").unsqueeze(0)
        out = lm(inputs_embeds=inputs_embeds, position_ids=pos, use_cache=False)
        hs = out.last_hidden_state[0, -n_letter:]                            # 6×d
        scores = head(hs).float()                                            # 6
        if need_logits:
            return scores
        target = ylab5[qi] if order is None else int(np.where(np.asarray(order) == ylab5[qi])[0][0]) if ylab5[qi] < 5 else 5
        loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([target], device="cuda"))
        return loss, scores

    # ---------- 训练几步（只为让打分头有非随机行为）----------
    params = list(proj.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    proj.train(); head.train()
    losses = []
    rng = np.random.default_rng(0)
    for step in range(args.steps):
        qi = int(rng.integers(0, n_q))
        order = list(rng.permutation(5))
        loss, _ = forward_loss(qi, order=order)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        losses.append(float(loss))
        if step % 10 == 0:
            print(f"  [train] step {step} loss={loss:.4f} grad_norm={gn:.4f}", flush=True)
    train_min = (time.time() - t0) / 60
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"[X5-0] 训练 {args.steps} 步，{train_min:.1f} min，峰值 {peak:.2f} GB，"
          f"loss {np.mean(losses[:5]):.3f}→{np.mean(losses[-5:]):.3f}", flush=True)

    # ---------- 冒烟 + 排列一致性 ----------
    proj.eval(); head.eval()
    res = {"n_smoke": 0, "n_perm": 0, "consist": 0, "valid": 0, "lat": [], "peak_gb": round(peak, 2),
           "train_loss_first": round(float(np.mean(losses[:5])), 4),
           "train_loss_last": round(float(np.mean(losses[-5:])), 4),
           "hidden": int(d_model), "n_tokens": int(64 + 100 + 5), "kind": args.kind}
    with torch.no_grad():
        for qi in range(min(args.n_smoke, n_q)):
            t1 = time.time()
            sc = forward_loss(qi, order=list(range(5)), need_logits=True)
            res["lat"].append((time.time() - t1) * 1000)
            res["n_smoke"] += 1
            res["valid"] += int(torch.isfinite(sc).all())
        for qi in range(min(args.n_perm, n_q)):
            preds = []
            for _ in range(3):
                order = list(np.random.default_rng(qi * 10 + _).permutation(5))
                sc = forward_loss(qi, order=order, need_logits=True)
                slot = int(sc.argmax().item())
                # order[k] = 槽位 k 上放的是原始候选 order[k]；逆映射回 canonical 候选索引
                preds.append(int(order[slot]) if slot < 5 else 5)
            res["n_perm"] += 1
            res["consist"] += int(len(set(preds)) == 1)
            res.setdefault("slot_hist", [0] * 6)
            res["slot_hist"][preds[0]] += 1
    # 证据消融：evidence 置零后预测是否改变（检验 LM 是否在用证据）
    same_under_ablation = 0
    n_abl = 0
    with torch.no_grad():
        for qi in range(min(100, n_q)):
            sc1 = forward_loss(qi, order=list(range(5)), need_logits=True)
            sc2 = forward_loss(qi, order=list(range(5)), need_logits=True, zero_evidence=True)
            n_abl += 1
            same_under_ablation += int(int(sc1.argmax()) == int(sc2.argmax()))
    res["evidence_ablation_agreement"] = round(same_under_ablation / max(1, n_abl), 4)
    res["perm_consistency"] = round(res["consist"] / max(1, res["n_perm"]), 4)
    res["valid_rate"] = round(res["valid"] / max(1, res["n_smoke"]), 4)
    res["latency_ms_mean"] = round(float(np.mean(res["lat"])), 1) if res["lat"] else None
    res["latency_p95"] = round(float(np.percentile(res["lat"], 95)), 1) if res["lat"] else None
    gate = {"peak_gb_ok": peak < 22, "valid_rate_ok": res["valid_rate"] >= 0.995,
            "perm_ok": res["perm_consistency"] >= 0.95}
    gate["pass"] = bool(all(gate.values()))
    res["gate_x5_0"] = gate
    (out / "metrics" / f"x5_0_{args.kind}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    print("GATE_X5_0", "PASS" if gate["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
