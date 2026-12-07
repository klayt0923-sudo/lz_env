"""exp_019 Track 1 消融：w/o Cross-Candidate、w/o Residual、路由扫描。

复用 `track1_ink_geo_ccv.py` 的 features_v1.npz（已缓存），每折重新训练，节省算力。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WORK = Path("/home/lhdx/r08/exp019")
FEAT = WORK / "features_v1.npz"


def macro_f1(pred, y, labels):
    idx = {int(c): i for i, c in enumerate(labels)}
    pi = np.asarray([idx.get(int(p), -1) for p in pred])
    yi = np.asarray([idx.get(int(t), -1) for t in y])
    L = len(labels)
    cm = np.zeros((L, L), dtype=np.int64)
    ok = (pi >= 0) & (yi >= 0)
    np.add.at(cm, (yi[ok], pi[ok]), 1)
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0).mean())


def run_variant(d, variant, *, epochs=60, seed=42):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    F_all, base, y, labels, fold = d["F"], d["base"], d["y"], d["labels"], d["fold"]
    cand_cls, cv_pred, cv_margin = d["cand_cls"], d["cv_pred"], d["cv_margin"]
    n = len(y)
    pos = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        w = np.flatnonzero(cand_cls[i] == y[i])
        if len(w):
            pos[i] = int(w[0])

    class CrossCand(nn.Module):
        def __init__(self, d_in, d=64, cross=True):
            super().__init__()
            self.cross = cross
            self.proj = nn.Linear(d_in, d)
            if cross:
                enc = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=2 * d,
                                                 dropout=0.3, batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(enc, num_layers=2)
            else:
                self.mlp = nn.Sequential(nn.GELU(), nn.Dropout(0.3), nn.Linear(d, d), nn.GELU())
            self.head = nn.Linear(d, 1)

        def forward(self, x):
            h = self.proj(x)
            h = self.enc(h) if self.cross else self.mlp(h)
            return self.head(h).squeeze(-1)

    torch.manual_seed(seed)
    pred = np.zeros(n, dtype=np.int64)
    folds = sorted(set(fold.tolist()))
    for held in folds:
        te = fold == held
        tr = (~te) & (pos >= 0)
        mu = base[tr].reshape(-1, base.shape[-1]).mean(0)
        sd = base[tr].reshape(-1, base.shape[-1]).std(0) + 1e-9
        fmu = F_all[tr].reshape(-1, F_all.shape[-1]).mean(0)
        fsd = F_all[tr].reshape(-1, F_all.shape[-1]).std(0) + 1e-9
        Xtr = np.concatenate([(F_all[tr] - fmu) / fsd, (base[tr] - mu) / sd], axis=-1)
        Xte = np.concatenate([(F_all[te] - fmu) / fsd, (base[te] - mu) / sd], axis=-1)
        m_tr = cv_margin[tr]
        w = np.ones(n, dtype=np.float32)
        w[tr] = (1.0 + 2.0 * (m_tr <= np.quantile(m_tr, 0.30))).astype(np.float32)

        model = CrossCand(Xtr.shape[-1], cross=(variant != "no_cross")).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        X = torch.tensor(Xtr, dtype=torch.float32, device="cuda")
        Y = torch.tensor(pos[tr], dtype=torch.long, device="cuda")
        W = torch.tensor(w[tr], dtype=torch.float32, device="cuda")
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = (Fn.cross_entropy(model(X), Y, reduction="none") * W).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            ds = model(torch.tensor(Xte, dtype=torch.float32, device="cuda")).cpu().numpy()
        if variant == "no_residual":
            s_fin = ds
        else:
            s_fin = (base[te][:, :, 2] - mu[2]) / sd[2] + 0.2 * ds
        pick = cand_cls[te][np.arange(int(te.sum())), s_fin.argmax(1)]
        pred[te] = pick
    return pred


def summarize(name, pred, y, cv_pred, labels, cv_margin):
    n = len(y)
    acc = float((pred == y).mean())
    cacc = float((cv_pred == y).mean())
    out = {"variant": name, "n": n, "acc": round(acc, 4), "cv_a1_acc": round(cacc, 4),
           "delta_pp": round((acc - cacc) * 100, 2),
           "macro_f1": round(macro_f1(pred, y, labels), 4),
           "rescued": int(((cv_pred != y) & (pred == y)).sum()),
           "damaged": int(((cv_pred == y) & (pred != y)).sum())}
    # 路由扫描：只在最难的 x% 上用新预测，其余用 CV-A1
    route = []
    for frac in (0.10, 0.15, 0.20, 0.30, 0.50, 1.00):
        thr = float(np.quantile(cv_margin, frac))
        hard = cv_margin <= thr
        final = np.where(hard, pred, cv_pred)
        a = float((final == y).mean())
        route.append({"routed_frac": frac, "acc": round(a, 4),
                      "delta_pp": round((a - cacc) * 100, 2),
                      "rescued": int(((cv_pred != y) & (final == y)).sum()),
                      "damaged": int(((cv_pred == y) & (final != y)).sum())})
    out["routing_sweep"] = route
    return out


def main() -> int:
    d = {k: v for k, v in np.load(FEAT, allow_pickle=True).items()}
    results = []
    for variant in ("full", "no_cross", "no_residual"):
        pred = run_variant(d, variant)
        np.save(WORK / f"pred_{variant}.npy", pred)
        r = summarize(variant, pred, d["y"], d["cv_pred"], d["labels"], d["cv_margin"])
        results.append(r)
        print(f"[{variant}] acc={r['acc']} d={r['delta_pp']:+} resc={r['rescued']} dmg={r['damaged']}",
              flush=True)
    payload = {"best_variant": "full", "variants": results}
    (WORK / "track1_ablation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps(payload["variants"][0]["routing_sweep"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
