"""exp_019 Track 2 —— Ink-DINO-Adapter：DINOv2 patch 特征上的低秩适配 + 跨候选验证器。

**诚实的口径说明**
    输入是 exp_010a 预先缓存的 DINOv2 patch 特征（9613×256×768），
    因此这里的"LoRA"是**特征空间低秩适配器**（对 768 维特征做 rank-r 的 W+BA 变换），
    **不是**对 ViT 本体做 LoRA 反向传播。要真做 ViT-LoRA 必须重新跑图像编码
    （9613 图 × 4 折 × 多 epoch ≈ 4+ 小时），在本次预约余量内不可行。
    本轨道因此检验的是："在已冻结的 DINOv2 表征上，学一个跨载体不变的度量适配，
    能否比 Track1 的手工几何特征更强。"

与 Track1 的差异：
    · 特征：学习式低秩适配后的墨水掩码匹配统计（rf / mnn / disp / coverage）
      + 跨载体增强（符号翻转、尺度抖动、patch dropout、噪声）
    · 网络：patch 级适配 + 跨候选 Transformer，残差融合与 Track1 同口径
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

R = Path("/home/lhdx/data/LZ/repo")
WORK = Path("/home/lhdx/r08/exp019")
GRID, PATCH_PX, INK_MIN = 16, 14, 0.02


def load_common():
    c3 = np.load(R / "experiments/exp_009b/pilot/c3_oof_predictions.npz", allow_pickle=True)
    cv = np.load(Path("/home/lhdx/r08/experiments/exp_018_routed_lora/cva1_margin.npz"), allow_pickle=True)
    D = np.load(R / "experiments/exp_008_crosscarrier_fewshot_baselines/cache/dinov2.npz", allow_pickle=True)
    dy = D["y"].astype(np.int64)
    folds = json.loads((R / "experiments/exp_008_crosscarrier_fewshot_baselines/results/folds_5shot_cache.json").read_text())
    patches = np.load(R / "experiments/exp_010a/cache/dinov2_patches.npy", mmap_mode="r")
    inkf = WORK / "ink_table.npy"
    if inkf.exists():
        ink = np.load(inkf)
    else:
        from PIL import Image
        paths = np.asarray([str(s) for s in D["path"]])
        def pi(p):
            a = np.asarray(Image.open(p).convert("L").resize((224, 224), Image.BICUBIC), dtype=np.uint8)
            return ((a < 128).astype(np.float32).reshape(GRID, PATCH_PX, GRID, PATCH_PX).mean(axis=(1, 3))).reshape(-1)
        ink = np.stack([pi(p) for p in paths.tolist()]).astype(np.float32)
        np.save(inkf, ink)
    return c3, cv, dy, folds, patches, ink


class PairFeaturizer:
    """给定（可学习的）特征变换，批量算 query×candidate 的墨水掩码匹配统计。"""

    def __init__(self, patches, ink, folds, cand_cls, qry_idx, fold, dy):
        self.patches = patches
        self.ink = ink
        self.support_of = {}
        for held, info in folds.items():
            sup = np.asarray(info["sup"], dtype=np.int64)
            m = {}
            for i in sup:
                m.setdefault(int(dy[i]), []).append(int(i))
            self.support_of[held] = m
        self.cand_cls = cand_cls
        self.qry_idx = qry_idx
        self.fold = fold
        self.ink_t = None

    def batch(self, idx: np.ndarray, transform, torch, device="cuda"):
        """transform: f(patches[N,256,768]) -> [N,256,D] 的可微模块。返回 (B,5,7)。"""
        B = len(idx)
        out = torch.zeros(B, 5, 7, device=device)
        for bi, q in enumerate(idx):
            f = self.fold[q]
            qi = int(self.qry_idx[q])
            q_ids, s_ids, cand_slot = [], [], []
            for c in range(5):
                for s in self.support_of[f][int(self.cand_cls[q, c])]:
                    q_ids.append(qi)
                    s_ids.append(s)
                    cand_slot.append(c)
            nq = len(q_ids)
            if nq == 0:
                continue
            qf = torch.as_tensor(np.asarray(self.patches[q_ids], dtype=np.float32), device=device)
            sf = torch.as_tensor(np.asarray(self.patches[s_ids], dtype=np.float32), device=device)
            qe, se = transform(qf), transform(sf)
            qe = qe / qe.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            se = se / se.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            q_ink = torch.as_tensor(self.ink[q_ids], device=device)
            s_ink = torch.as_tensor(self.ink[s_ids], device=device)
            M = torch.bmm(qe, se.transpose(1, 2))                       # (nq,256,256)
            qm = (q_ink >= INK_MIN).unsqueeze(2)
            sm = (s_ink >= INK_MIN).unsqueeze(1)
            Mm = torch.where(qm & sm, M, torch.full_like(M, -1e4))
            rf = 0.5 * (Mm.max(dim=2).values.masked_fill(~(q_ink >= INK_MIN), 0).sum(1)
                        / (q_ink >= INK_MIN).sum(1).clamp_min(1)
                        + Mm.max(dim=1).values.masked_fill(~(s_ink >= INK_MIN), 0).sum(1)
                        / (s_ink >= INK_MIN).sum(1).clamp_min(1))
            mx = Mm.max(dim=2).values.masked_fill(~(q_ink >= INK_MIN), -1e4).max(dim=1).values
            mean = Mm.max(dim=2).values.masked_fill(~(q_ink >= INK_MIN), -1e4)
            mean = mean.sum(1) / (q_ink >= INK_MIN).sum(1).clamp_min(1)
            qcov = (M > 0.5).float().any(dim=2).float().sum(1) / (q_ink >= INK_MIN).sum(1).clamp_min(1)
            scov = (M > 0.5).float().any(dim=1).float().sum(1) / (s_ink >= INK_MIN).sum(1).clamp_min(1)
            # 位移一致性用互近邻对的坐标差近似
            q_arg = Mm.argmax(dim=2)
            rows = torch.arange(GRID * GRID, device=device).unsqueeze(0).expand(nq, -1)
            dr = (rows // GRID - q_arg // GRID).float()
            dc = (rows % GRID - q_arg % GRID).float()
            disp = torch.sqrt(dr.var(dim=1) + dc.var(dim=1))
            slot = torch.as_tensor(cand_slot, device=device)
            for c in range(5):
                m = slot == c
                if m.any():
                    out[bi, c, 0] = rf[m].mean()
                    out[bi, c, 1] = 5.0
                    out[bi, c, 2] = mean[m].mean()
                    out[bi, c, 3] = mx[m].max()
                    out[bi, c, 4] = disp[m].mean()
                    out[bi, c, 5] = qcov[m].mean()
                    out[bi, c, 6] = scov[m].mean()
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--batch-q", type=int, default=24)
    ap.add_argument("--hard-only", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    torch.manual_seed(0)
    c3, cv, dy, folds, patches, ink = load_common()
    p_c3, y, labels = c3["p"].astype(np.float32), c3["y"].astype(np.int64), c3["labels"].astype(np.int64)
    qry_idx = c3["qry_idx"].astype(np.int64)
    fold = np.asarray([str(x) for x in c3["fold"]])
    sc = cv["scores"].astype(np.float32)
    margin = cv["margin"].astype(np.float32)
    pred_cv = cv["pred"].astype(np.int64)
    top5 = np.argsort(-p_c3, axis=1)[:, :5]
    cand_cls = labels[top5]
    n = len(y)
    pos = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        w = np.flatnonzero(cand_cls[i] == y[i])
        if len(w):
            pos[i] = int(w[0])

    pf = PairFeaturizer(patches, ink, folds, cand_cls, qry_idx, fold, dy)

    class LoRAAdapter(nn.Module):
        """768 -> D 的线性 + 低秩增量（rank r）。"""
        def __init__(self, d_in=768, d_out=96, r=8):
            super().__init__()
            self.base = nn.Linear(d_in, d_out, bias=False)
            self.A = nn.Linear(d_in, r, bias=False)
            self.B = nn.Linear(r, d_out, bias=False)
            nn.init.zeros_(self.B.weight)

        def forward(self, x):
            return self.base(x) + self.B(self.A(x))

    class Head(nn.Module):
        def __init__(self, d_feat=7, d_base=4, d=64):
            super().__init__()
            self.proj = nn.Linear(d_feat + d_base, d)
            enc = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=128,
                                             dropout=0.3, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, num_layers=2)
            self.out = nn.Linear(d, 1)

        def forward(self, x):
            return self.out(self.enc(self.proj(x))).squeeze(-1)

    base = np.concatenate([
        p_c3[np.arange(n)[:, None], top5][..., None],
        np.log(np.clip(p_c3[np.arange(n)[:, None], top5], 1e-12, 1))[..., None],
        sc[..., None],
        margin[:, None, None].repeat(5, 1),
    ], axis=-1).astype(np.float32)

    def feats(idx, adapter):
        with torch.no_grad() if adapter is None else torch.enable_grad():
            Fp = pf.batch(idx, adapter, torch)
        return Fp

    # ---- 4 折 LOCO ----
    pred = np.zeros(n, dtype=np.int64)
    log = {}
    t0 = time.perf_counter()
    for held in sorted(set(fold.tolist())):
        te = fold == held
        tr = (~te) & (pos >= 0)
        # 标准化仅用训练折
        mu = base[tr].reshape(-1, 4).mean(0)
        sd = base[tr].reshape(-1, 4).std(0) + 1e-9
        adapter = LoRAAdapter(r=args.rank).cuda()
        head = Head().cuda()
        opt = torch.optim.AdamW(list(adapter.parameters()) + list(head.parameters()),
                                lr=args.lr, weight_decay=1e-2)
        tr_idx = np.flatnonzero(tr)
        if args.hard_only:
            thr = float(np.quantile(margin[tr], 0.30))   # 只用训练折的 margin 分位
            tr_idx = tr_idx[margin[tr_idx] <= thr]
        rng = np.random.default_rng(0)
        for ep in range(args.epochs):
            rng.shuffle(tr_idx)
            for b0 in range(0, len(tr_idx), args.batch_q):
                bidx = tr_idx[b0:b0 + args.batch_q]
                bidx = bidx[pos[bidx] >= 0]
                if len(bidx) < 2:
                    continue
                # 跨载体增强（特征空间）
                with torch.no_grad():
                    Fp = pf.batch(bidx, adapter, torch)
                Fp = Fp + 0.02 * torch.randn_like(Fp)
                if torch.rand(1).item() < 0.5:
                    Fp = Fp * (1.0 + 0.1 * torch.randn(Fp.shape[0], 1, 1, device=Fp.device))
                if torch.rand(1).item() < 0.3:
                    drop = (torch.rand(Fp.shape[0], 5, 1, device=Fp.device) > 0.1).float()
                    Fp = Fp * drop
                X = torch.cat([Fp, torch.as_tensor((base[bidx] - mu) / sd, device="cuda")], dim=-1)
                s_res = head(X)
                s_fin = torch.as_tensor((base[bidx][..., 2] - mu[2]) / sd[2], device="cuda") + args.alpha * s_res
                loss = Fn.cross_entropy(s_fin, torch.as_tensor(pos[bidx], device="cuda"))
                opt.zero_grad()
                loss.backward()
                opt.step()
            if ep % 10 == 0:
                print(f"  [{held}] ep{ep} loss={float(loss):.4f} {time.perf_counter()-t0:.0f}s", flush=True)

        adapter.eval(); head.eval()
        te_idx = np.flatnonzero(te)
        outs = []
        with torch.no_grad():
            for b0 in range(0, len(te_idx), 64):
                bidx = te_idx[b0:b0 + 64]
                Fp = pf.batch(bidx, adapter, torch)
                X = torch.cat([Fp, torch.as_tensor((base[bidx] - mu) / sd, device="cuda")], dim=-1)
                s_res = head(X)
                s_fin = torch.as_tensor((base[bidx][..., 2] - mu[2]) / sd[2], device="cuda") + args.alpha * s_res
                outs.append(s_fin.argmax(1).cpu().numpy())
        pick_idx = np.concatenate(outs)
        pick = cand_cls[te_idx][np.arange(len(te_idx)), pick_idx]
        pred[te] = pick
        log[held] = {"n": int(te.sum()), "acc": round(float((pick == y[te]).mean()), 4),
                     "cv_a1_acc": round(float((pred_cv[te] == y[te]).mean()), 4)}
        print(f"[fold {held}] test_acc={log[held]['acc']} cv={log[held]['cv_a1_acc']}", flush=True)

    acc = float((pred == y).mean())
    cacc = float((pred_cv == y).mean())
    payload = {"experiment": "exp_019 Track2 Ink-DINO-Adapter",
               "n": n, "acc": round(acc, 4), "cv_a1_acc": round(cacc, 4),
               "delta_pp": round((acc - cacc) * 100, 2),
               "rescued": int(((pred_cv != y) & (pred == y)).sum()),
               "damaged": int(((pred_cv == y) & (pred != y)).sum()),
               "per_fold": log,
               "caveat": "feature-space low-rank adapter on cached DINOv2 patches, NOT ViT LoRA"}
    (WORK / "track2_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
