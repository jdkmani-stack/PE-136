#!/usr/bin/env python3
"""
SDB detection from RR-interval + SpO2 (ICU-style 2-channel setting).
Re-implementation of the Strumpf et al. (Sleep Breath 2026) two-stage SVM pipeline,
plus deep models: 1D CNN-LSTM, 1D CNN-BiLSTM, 1D ViT, 1D Swin-style transformer.

BATCH VERSION - adds:
  * --subjects  : comma-separated list of subject IDs to process (e.g. SN1,SN2,...,SN10)
  * CUDA support for all deep-learning models (SVM stays on CPU)
  * Cumulative window_level_results.csv  (no duplicate rows)
  * model_summary.csv  (macro patient averages + pooled metrics)
  * final_model_comparison.csv
  * One graph per processed patient  ->  OSA_RESULTS_BATCH_01/graphs/

Usage:
    python sdb_pipeline_batch.py \
        --data  "iSLEEP_BATCH_01" \
        --subjects SN1,SN2,SN3,SN4,SN5,SN6,SN7,SN8,SN9,SN10 \
        --win   20  --epochs 40  --folds 5 \
        --out   "OSA_RESULTS_BATCH_01"
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import lombscargle
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from statsmodels.stats.proportion import proportion_confint

import torch
import torch.nn as nn
import torch.nn.functional as F

EPOCH_S = 30
EVENT_TYPES = {"Hypopnea", "Obstructive Apnea", "Mixed Apnea", "Central Apnea"}

KEY_COLS = ["subject", "model", "window_size", "folds", "epochs", "seed"]
RESULT_COLS = [
    "subject", "model", "window_size", "folds", "epochs", "seed",
    "sens", "sens_lo", "sens_hi",
    "spec", "spec_lo", "spec_hi",
    "ppv", "npv", "acc", "f1", "auc",
    "tp", "fp", "tn", "fn",
]


def _read(path, header_key):
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    hi = next(i for i, l in enumerate(lines) if l.startswith(header_key))
    df = pd.read_csv(path, skiprows=hi, encoding="utf-8", encoding_errors="ignore")
    return df.loc[:, ~df.columns.str.startswith("Unnamed")], lines


def _clean(x, lo, hi):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    x[(x < lo) | (x > hi)] = np.nan
    return x.interpolate(limit_direction="both").to_numpy(dtype=np.float32)


def load_subject(folder):
    rr, lines = _read(f"{folder}/RR-Interval.csv", "Time,Value")
    start = pd.Timestamp(lines[1].split(",")[1])
    hr, _ = _read(f"{folder}/Heart_Rate.csv", "Time,Value")
    sp, _ = _read(f"{folder}/SpO2.csv", "Time,Value")
    stage, _ = _read(f"{folder}/Sleep_profile.csv", "Time,Value")
    ev, _ = _read(f"{folder}/Flow_Events.csv", "Time start")
    n = min(len(rr), len(hr), len(sp))
    sig = np.stack([_clean(rr["Value"][:n], 300, 2000),
                    _clean(hr["Value"][:n], 30, 200),
                    _clean(sp["Value"][:n], 50, 100)], 1)
    mask = np.zeros(n * EPOCH_S, dtype=bool)
    n_ev = 0
    for _, r in ev.iterrows():
        if r["Event name"] in EVENT_TYPES:
            a = (pd.Timestamp(r["Time start"]) - start).total_seconds()
            b = (pd.Timestamp(r["Time end"]) - start).total_seconds()
            mask[max(int(a), 0):max(int(np.ceil(b)), 0)] = True
            n_ev += 1
    stg = stage["Value"].astype(str).str.strip().to_numpy()[:n]
    tst_h = np.sum(~np.isin(stg, ["Wake", "A", "Movement"])) * EPOCH_S / 3600
    return dict(name=os.path.basename(folder), sig=sig, mask=mask,
                n_events=n_ev, tst_h=tst_h, ahi=n_ev / max(tst_h, 1e-6))


def make_windows(sub, W, stride=1, min_frac=0.20):
    sig, mask = sub["sig"], sub["mask"]
    X, y, idx = [], [], []
    for i in range(0, len(sig) - W + 1, stride):
        X.append(sig[i:i + W])
        frac = mask[i * EPOCH_S:(i + W) * EPOCH_S].mean()
        y.append(int(frac >= min_frac))
        idx.append(i)
    return np.array(X), np.array(y), np.array(idx)


def spectral_bands(x, W, n_bands=4):
    t = np.arange(W) * EPOCH_S
    f = np.linspace(1.0 / (W * EPOCH_S), 1.0 / (2 * EPOCH_S), 64)
    p = lombscargle(t, (x - x.mean()).astype(np.float64), 2 * np.pi * f, normalize=False)
    mag = np.sqrt(np.maximum(p, 0))
    bands = np.array([b.mean() for b in np.array_split(mag, n_bands)])
    return bands / (bands.sum() + 1e-9)


def svm_features(X, W):
    feats = []
    for w in X:
        rr, sp = w[:, 0], w[:, 2]
        feats.append(np.r_[spectral_bands(rr, W),
                           sp.max() - sp.min(), sp.mean(), sp.std(), sp.min(),
                           rr.mean(), rr.std()])
    return np.array(feats, dtype=np.float32)


def dl_input(X):
    Z = X.copy()
    Z[..., 0] = (Z[..., 0] - 900) / 200.0
    Z[..., 1] = (Z[..., 1] - 65) / 15.0
    Z[..., 2] = (Z[..., 2] - 94) / 4.0
    return np.transpose(Z, (0, 2, 1)).astype(np.float32)


class CNNLSTM(nn.Module):
    def __init__(self, c=3, bi=False, h=48):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(c, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 48, 3, padding=1), nn.BatchNorm1d(48), nn.ReLU(), nn.Dropout(0.2))
        self.rnn = nn.LSTM(48, h, batch_first=True, bidirectional=bi)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(h * (2 if bi else 1), 1))

    def forward(self, x):
        z = self.cnn(x).transpose(1, 2)
        o, _ = self.rnn(z)
        return self.fc(o.mean(1)).squeeze(-1)


class Block(nn.Module):
    def __init__(self, d, heads, mlp=2, drop=0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp), nn.GELU(), nn.Dropout(drop), nn.Linear(d * mlp, d))

    def forward(self, x, attn_mask=None):
        h = self.n1(x)
        x = x + self.att(h, h, h, attn_mask=attn_mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class ViT1D(nn.Module):
    def __init__(self, c=3, W=20, patch=2, d=32, depth=3, heads=4):
        super().__init__()
        self.embed = nn.Conv1d(c, d, patch, stride=patch)
        n = W // patch
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        t = self.embed(x).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        for b in self.blocks:
            t = b(t)
        return self.head(self.norm(t)[:, 0]).squeeze(-1)


class SwinBlock1D(nn.Module):
    def __init__(self, d, heads, ws, shift):
        super().__init__()
        self.ws, self.shift = ws, shift
        self.blk = Block(d, heads)

    def _mask(self, L, dev):
        if not self.shift:
            return None
        ids = torch.zeros(L, device=dev)
        ids[L - self.ws: L - self.shift] = 1
        ids[L - self.shift:] = 2
        ids = ids.view(-1, self.ws)
        m = ids[:, None, :] != ids[:, :, None]
        return m

    def forward(self, x):
        B, L, D = x.shape
        ws = min(self.ws, L)
        if L % ws:
            x = F.pad(x, (0, 0, 0, ws - L % ws)); L = x.shape[1]
        self.ws = ws
        shift = self.shift if L > ws else 0
        if shift:
            x = torch.roll(x, -shift, 1)
        xw = x.reshape(B * (L // ws), ws, D)
        mask = None
        if shift:
            m = self._mask(L, x.device)
            mask = m.repeat(B, 1, 1).repeat_interleave(self.blk.att.num_heads, 0)
        xw = self.blk(xw, attn_mask=mask)
        x = xw.reshape(B, L, D)
        if shift:
            x = torch.roll(x, shift, 1)
        return x


class Swin1D(nn.Module):
    def __init__(self, c=3, W=20, patch=2, d=32, heads=4, ws=5):
        super().__init__()
        self.embed = nn.Conv1d(c, d, patch, stride=patch)
        self.s1 = nn.ModuleList([SwinBlock1D(d, heads, ws, 0), SwinBlock1D(d, heads, ws, ws // 2)])
        self.merge = nn.Linear(2 * d, 2 * d)
        self.s2 = nn.ModuleList([SwinBlock1D(2 * d, heads, ws, 0), SwinBlock1D(2 * d, heads, ws, 0)])
        self.norm = nn.LayerNorm(2 * d)
        self.head = nn.Linear(2 * d, 1)

    def forward(self, x):
        t = self.embed(x).transpose(1, 2)
        for b in self.s1:
            t = b(t)
        if t.shape[1] % 2:
            t = t[:, :-1]
        t = self.merge(torch.cat([t[:, 0::2], t[:, 1::2]], -1))
        for b in self.s2:
            t = b(t)
        return self.head(self.norm(t).mean(1)).squeeze(-1)


def make_model(name, W):
    return {"CNN-LSTM": lambda: CNNLSTM(bi=False), "CNN-BiLSTM": lambda: CNNLSTM(bi=True),
            "ViT": lambda: ViT1D(W=W), "Swin": lambda: Swin1D(W=W)}[name]()


def train_dl(name, Xtr, ytr, Xte, W, epochs, device, seed=0, lr=2e-3, bs=64):
    torch.manual_seed(seed); np.random.seed(seed)
    m = make_model(name, W).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xtr) / bs)))
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1),
                      dtype=torch.float32).to(device)
    Xt = torch.from_numpy(Xtr)
    yt = torch.from_numpy(ytr.astype(np.float32))
    try:
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), bs):
                b = perm[i:i + bs]
                xb = (Xt[b] + 0.02 * torch.randn_like(Xt[b])).to(device)
                yb = yt[b].to(device)
                loss = F.binary_cross_entropy_with_logits(m(xb), yb, pos_weight=pw)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\n[OOM ERROR] GPU ran out of memory training {name}.")
            print("  --> Try a smaller batch size:  --bs 32   or  --bs 16   or  --bs 8\n")
            raise
        raise
    m.eval()
    with torch.no_grad():
        probs = torch.sigmoid(m(torch.from_numpy(Xte).to(device))).cpu().numpy()
    return probs


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1); npv = tn / max(tn + fn, 1)
    ci = lambda k, n: proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
    return dict(sens=sens, sens_lo=ci(tp, tp + fn)[0], sens_hi=ci(tp, tp + fn)[1],
                spec=spec, spec_lo=ci(tn, tn + fp)[0], spec_hi=ci(tn, tn + fp)[1],
                ppv=ppv, npv=npv, acc=(tp + tn) / len(y),
                f1=f1_score(y, yh, zero_division=0),
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def blocked_folds(n, k, purge):
    edges = np.linspace(0, n, k + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.arange(a, b)
        tr = np.r_[np.arange(0, max(a - purge, 0)), np.arange(min(b + purge, n), n)]
        yield tr, te


def load_cumulative(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in KEY_COLS:
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=RESULT_COLS)


def upsert_rows(existing, new_rows):
    if existing.empty:
        return new_rows.copy()
    def key_str(df):
        return df[KEY_COLS].astype(str).agg("|".join, axis=1)
    new_keys = set(key_str(new_rows))
    mask_keep = ~key_str(existing).isin(new_keys)
    return pd.concat([existing[mask_keep], new_rows], ignore_index=True)


def build_model_summary(results):
    rows = []
    for model, grp in results.groupby("model"):
        n_pat = grp["subject"].nunique()
        TP = grp["tp"].sum(); FP = grp["fp"].sum()
        TN = grp["tn"].sum(); FN = grp["fn"].sum()
        total = TP + FP + TN + FN
        pooled_acc  = (TP + TN) / max(total, 1)
        pooled_sens = TP / max(TP + FN, 1)
        pooled_spec = TN / max(TN + FP, 1)
        pooled_ppv  = TP / max(TP + FP, 1)
        pooled_npv  = TN / max(TN + FN, 1)
        pooled_f1   = 2 * pooled_ppv * pooled_sens / max(pooled_ppv + pooled_sens, 1e-9)
        rows.append(dict(
            model=model, n_patients=n_pat,
            macro_mean_acc=grp["acc"].mean(), macro_std_acc=grp["acc"].std(ddof=0),
            macro_mean_sens=grp["sens"].mean(), macro_std_sens=grp["sens"].std(ddof=0),
            macro_mean_spec=grp["spec"].mean(), macro_std_spec=grp["spec"].std(ddof=0),
            macro_mean_ppv=grp["ppv"].mean(), macro_mean_npv=grp["npv"].mean(),
            macro_mean_f1=grp["f1"].mean(), macro_mean_auc=grp["auc"].mean(),
            pooled_total_tp=int(TP), pooled_total_fp=int(FP),
            pooled_total_tn=int(TN), pooled_total_fn=int(FN),
            pooled_acc=pooled_acc, pooled_sens=pooled_sens, pooled_spec=pooled_spec,
            pooled_ppv=pooled_ppv, pooled_npv=pooled_npv, pooled_f1=pooled_f1))
    return pd.DataFrame(rows)


def build_final_comparison(summary):
    rename = {
        "n_patients": "Number_of_patients",
        "macro_mean_acc": "Macro_Mean_Accuracy", "macro_std_acc": "Macro_STD_Accuracy",
        "macro_mean_sens": "Macro_Mean_Sensitivity", "macro_std_sens": "Macro_STD_Sensitivity",
        "macro_mean_spec": "Macro_Mean_Specificity", "macro_std_spec": "Macro_STD_Specificity",
        "macro_mean_ppv": "Macro_Mean_PPV", "macro_mean_npv": "Macro_Mean_NPV",
        "macro_mean_f1": "Macro_Mean_F1", "macro_mean_auc": "Macro_Mean_AUC",
        "pooled_acc": "Pooled_Accuracy", "pooled_sens": "Pooled_Sensitivity",
        "pooled_spec": "Pooled_Specificity", "pooled_ppv": "Pooled_PPV",
        "pooled_npv": "Pooled_NPV", "pooled_f1": "Pooled_F1",
    }
    cols = ["model", "Number_of_patients",
            "Macro_Mean_Accuracy", "Macro_STD_Accuracy",
            "Macro_Mean_Sensitivity", "Macro_STD_Sensitivity",
            "Macro_Mean_Specificity", "Macro_STD_Specificity",
            "Macro_Mean_PPV", "Macro_Mean_NPV", "Macro_Mean_F1", "Macro_Mean_AUC",
            "Pooled_Accuracy", "Pooled_Sensitivity", "Pooled_Specificity",
            "Pooled_PPV", "Pooled_NPV", "Pooled_F1"]
    fc = summary.rename(columns=rename)
    for c in cols:
        if c not in fc.columns:
            fc[c] = np.nan
    return fc[cols]


def plot_patient(s, oof, graphs_dir, models_order):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(models_order) + 1, 1, figsize=(12, 10), sharex=True)
    t = s["idx"] * EPOCH_S / 3600
    ax[0].fill_between(t, s["y"], step="mid", color="k", alpha=.6); ax[0].set_ylabel("true SDB")
    for k, m in enumerate(models_order):
        ax[k + 1].plot(t, oof[m], lw=.9)
        ax[k + 1].axhline(.5, c="r", ls=":", lw=.7)
        ax[k + 1].set_ylabel(m, fontsize=8)
    ax[-1].set_xlabel("hours from recording start")
    fig.suptitle(f"{s['name']}: out-of-fold P(SDB) per window")
    fig.tight_layout()
    out_path = os.path.join(graphs_dir, f"oof_probabilities_{s['name']}.png")
    fig.savefig(out_path, dpi=110); plt.close(fig)
    print(f"  [graph] saved -> {out_path}")


def verify_gpu(device, W):
    print("\n-- GPU Verification Forward Pass --")
    test_m = make_model("CNN-LSTM", W).to(device)
    dummy = torch.randn(2, 3, W).to(device)
    test_m.eval()
    with torch.no_grad():
        out = test_m(dummy)
    print(f"  Model device : {next(test_m.parameters()).device}")
    print(f"  Input  device: {dummy.device}")
    print(f"  Output device: {out.device}  shape={out.shape}")
    if device.type == "cuda":
        assert str(next(test_m.parameters()).device).startswith("cuda"), "NOT on CUDA!"
        print("  OK: Model confirmed on CUDA")
    else:
        print("  OK: Running on CPU (no CUDA available)")
    print("-----------------------------------\n")
    del test_m, dummy, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",     required=True)
    ap.add_argument("--subjects", default=None,
                    help="Comma-separated subject IDs, e.g. SN1,SN2,...  (default: all)")
    ap.add_argument("--win",    type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds",  type=int, default=5)
    ap.add_argument("--out",    default="OSA_RESULTS_BATCH_01")
    ap.add_argument("--bs",     type=int, default=64,
                    help="DL batch size (reduce to 32/16/8 if OOM)")
    ap.add_argument("--seed",   type=int, default=0)
    a = ap.parse_args()

    W = a.win
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    # ---- CUDA setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"  CUDA available : {torch.cuda.is_available()}")
    print(f"  Device         : {device}")
    if torch.cuda.is_available():
        print(f"  GPU name       : {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU memory     : {mem:.1f} GB")
    print("=" * 60)

    # ---- Output dirs
    os.makedirs(a.out, exist_ok=True)
    graphs_dir = os.path.join(a.out, "graphs"); os.makedirs(graphs_dir, exist_ok=True)
    results_csv = os.path.join(a.out, "window_level_results.csv")
    summary_csv = os.path.join(a.out, "model_summary.csv")
    compare_csv = os.path.join(a.out, "final_model_comparison.csv")

    # ---- Discover folders
    all_folders = sorted(d for d in glob.glob(os.path.join(a.data, "*"))
                         if os.path.isdir(d) and os.path.exists(os.path.join(d, "RR-Interval.csv")))
    if not all_folders and os.path.exists(os.path.join(a.data, "RR-Interval.csv")):
        all_folders = [a.data]
    folder_map = {os.path.basename(f): f for f in all_folders}

    # ---- Subject selection
    if a.subjects:
        requested = [s.strip() for s in a.subjects.split(",") if s.strip()]
        missing = [s for s in requested if s not in folder_map]
        if missing:
            print(f"\n[ERROR] Requested subjects not found in '{a.data}':")
            for m in missing:
                print(f"  x  {m}")
            print(f"Available: {sorted(folder_map.keys())}")
            sys.exit(1)
        selected_folders = [folder_map[s] for s in requested]
    else:
        selected_folders = all_folders

    print(f"\nSelected subjects ({len(selected_folders)}):")
    for f in selected_folders:
        print(f"  ok  {os.path.basename(f)}")

    # ---- Pre-flight CSV check
    required_files = ["RR-Interval.csv", "Heart_Rate.csv", "SpO2.csv",
                      "Flow_Events.csv", "Sleep_profile.csv"]
    all_ok = True
    for folder in selected_folders:
        for fname in required_files:
            fpath = os.path.join(folder, fname)
            if not os.path.exists(fpath):
                print(f"  [MISSING] {fpath}"); all_ok = False
    if not all_ok:
        print("\n[ERROR] Missing data files. Aborting."); sys.exit(1)

    print(f"\nSettings: window={W} epochs={a.epochs} folds={a.folds} bs={a.bs} seed={a.seed}")

    # ---- GPU verification
    verify_gpu(device, W)

    # ---- Load subjects
    subs = []
    for folder in selected_folders:
        print(f"  Loading {os.path.basename(folder)} ...", end=" ", flush=True)
        s = load_subject(folder); subs.append(s)
        print(f"epochs={len(s['sig'])}  events={s['n_events']}  TST={s['tst_h']:.2f}h  AHI~{s['ahi']:.1f}/h")

    for s in subs:
        X, y, idx = make_windows(s, W)
        s.update(X=X, y=y, idx=idx, F=svm_features(X, W), D=dl_input(X))
        print(f"  {s['name']}: windows={len(y)}  SDB-ratio={y.mean():.3f}")

    MODELS = ["SVM-1 (RBF)", "CNN-LSTM", "CNN-BiLSTM", "ViT", "Swin"]
    DL_MODELS = ["CNN-LSTM", "CNN-BiLSTM", "ViT", "Swin"]

    existing_results = load_cumulative(results_csv)
    print(f"\nExisting results: {len(existing_results)} rows")

    new_rows = []; oof_all = {}

    for s in subs:
        n = len(s["y"])
        oof = {m: np.zeros(n) for m in MODELS}
        print(f"\n  -- {s['name']} (n_windows={n}) --")
        for fold_idx, (tr, te) in enumerate(blocked_folds(n, a.folds, purge=W)):
            if len(set(s["y"][tr])) < 2:
                print(f"    fold {fold_idx}: skipped (single class in train)"); continue
            svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma="scale", class_weight="balanced"))
            svm.fit(s["F"][tr], s["y"][tr])
            d = svm.decision_function(s["F"][te])
            oof["SVM-1 (RBF)"][te] = 1 / (1 + np.exp(-d))
            for m in DL_MODELS:
                oof[m][te] = train_dl(m, s["D"][tr], s["y"][tr], s["D"][te],
                                      W, a.epochs, device, seed=a.seed, lr=2e-3, bs=a.bs)
            print(f"    fold {fold_idx}: tr={len(tr)}  te={len(te)}", flush=True)

        for m in MODELS:
            r = metrics(s["y"], oof[m])
            r.update(subject=s["name"], model=m, window_size=W,
                     folds=a.folds, epochs=a.epochs, seed=a.seed)
            new_rows.append(r)
        oof_all[s["name"]] = oof
        plot_patient(s, oof, graphs_dir, MODELS)

    new_df = pd.DataFrame(new_rows)
    for c in RESULT_COLS:
        if c not in new_df.columns:
            new_df[c] = np.nan
    new_df = new_df[RESULT_COLS]

    updated = upsert_rows(existing_results, new_df)
    updated.to_csv(results_csv, index=False)
    print(f"\nwindow_level_results.csv: {len(updated)} rows total")
    print(updated.round(3).to_string(index=False))

    summary_df = build_model_summary(updated)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nmodel_summary.csv saved ({len(summary_df)} models).")

    compare_df = build_final_comparison(summary_df)
    compare_df.to_csv(compare_csv, index=False)
    print("final_model_comparison.csv saved.")
    print("\nFINAL MODEL COMPARISON:\n", compare_df.round(4).to_string(index=False))

    # ---- SVM-2 subject-level LOSO
    ratios = np.array([s["y"].mean() for s in subs])
    ahi    = np.array([s["ahi"] for s in subs])
    lab    = (ahi >= 20).astype(int)
    print(f"\nSVM-2 inputs: {dict(zip([s['name'] for s in subs], ratios.round(3)))}")
    print(f"Subject labels (AHI>=20): {dict(zip([s['name'] for s in subs], lab))}")
    if len(subs) >= 6 and len(set(lab)) == 2 and min(np.bincount(lab)) >= 3:
        pred = np.zeros(len(subs), dtype=int)
        for i in range(len(subs)):
            tr_mask = np.arange(len(subs)) != i
            if len(set(lab[tr_mask])) < 2:
                pred[i] = lab[tr_mask][0]; continue
            m2 = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
            m2.fit(ratios[tr_mask, None], lab[tr_mask])
            pred[i] = m2.predict(ratios[i:i + 1, None])[0]
        print("SVM-2 LOSO:", metrics(lab, pred.astype(float)))
    else:
        print(f"SVM-2 NOT trained: needs >=6 subjects with both classes (>=3 each). Currently {len(subs)} subject(s).")

    print(f"\nDone. Results -> {os.path.abspath(a.out)}/")


if __name__ == "__main__":
    main()
