# %% [markdown]
# # 05 · Deep learning: LSTM, GRU, TCN and a patch Transformer
# > **About the outputs of this notebook.** The outputs below come from the Colab run on a Tesla T4 GPU. The
# > saved copy is from the last *Run all* after a session disconnect: every training run was already on Drive, so
# > the training cell skipped them and printed nothing. The forecasts are in `results/forecasts/*/` (`lstm_*`,
# > `gru_*`, `tcn_*`, `patchtst_*`) and the training logs in `results/tables/05_*`. The last section, *Results of
# > the GPU run*, reads those logs and shows each run's cost and validation curve.
#
# **Run this notebook on a GPU (Google Colab).** Locally it runs only in a short smoke-test mode.
#
# **Colab steps**
# 1. *Runtime → Change runtime type →* a GPU (T4 is enough).
# 2. In Google Drive, create `MyDrive/electricity_project/data/processed/` and upload `AEP.parquet` and
#    `PJME.parquet` from this project's `data/processed/`. Also upload `results/forecasts/` if you want the
#    leakage check against the naive baselines to run.
# 3. Run all cells. Every finished training run is saved straight to Drive, so if the session disconnects you can
#    simply run all cells again and the notebook skips the runs that are already done.
# 4. Download `MyDrive/electricity_project/results/` (or the `dl_outputs.zip` made by the last cell) and copy
#    `results/forecasts/` and `results/tables/05_*.csv` into the local project before running notebook 06.
#
# **What the models share.** All four networks see the same inputs and use the same output head, so they differ
# only in how they encode the past.
#
# * *Past window:* the last 336 hours (2 weeks) of load and, in the with-temperature version, temperature, plus
#   hour-of-day, weekday and day-of-year encodings and the day-off flag.
# * *Known future inputs for each of the 168 target hours:* the calendar encodings, holiday and bridge flags,
#   the same-hour-yesterday and same-hour-last-week loads (both known at the origin), and, with temperature, the
#   target-hour temperature, `temp_24h`, `hdd` and `cdd`.
# * *Scaling:* each window's load is centred on the mean of its last 168 hours, which removes the slow level drift
#   seen in notebook 02, and divided by the training-period standard deviation. Temperature uses the
#   training-period mean and standard deviation. No statistic comes from validation or test data.
# * *Head:* for each target hour, an MLP takes [encoding of the past, that hour's future inputs, a learned horizon
#   embedding] and outputs the load. All 168 hours are produced at once (direct multi-output), with no recursion.
#
# **Encoders**
#
# | Model | Encoder |
# |---|---|
# | LSTM | 2-layer LSTM, 128 units; last hidden state |
# | GRU | 2-layer GRU, 128 units; last hidden state |
# | TCN | 8 residual blocks of dilated causal convolutions (dilations 1 to 128, kernel 3, 64 channels); last step and mean pooled |
# | Patch Transformer | the window cut into 14 daily patches of 24 h, each embedded to 64 dimensions, 3 Transformer encoder layers with 4 heads (in the style of PatchTST, but mixing channels inside each patch) |
#
# **Training.** L1 loss, AdamW (learning rate 1e-3, weight decay 1e-4), batch size 256, gradient clipping at 1.0,
# and a cosine learning-rate schedule over at most 25 epochs. Training origins are taken every 4 hours. The
# tuning run trains on data to 2016 and scores the 2017 midnight origins after every epoch; the best epoch is kept.
# The final runs train on data to 2017 with the same schedule, stopped at that epoch, for 3 seeds (AEP) or 1 seed
# (PJME), and forecast the test origins.

# %%
import os, sys, zipfile
IN_COLAB = "google.colab" in sys.modules
SMOKE = os.environ.get("DL_SMOKE") == "1"            # local check: 1 epoch, a few batches, AEP only
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT = "/content/drive/MyDrive/electricity_project"
    os.makedirs(PROJECT, exist_ok=True)
    os.chdir(PROJECT)
    missing = [z for z in ("AEP", "PJME") if not os.path.exists(f"data/processed/{z}.parquet")]
    assert not missing, f"Upload data/processed/{missing[0]}.parquet to {PROJECT}/data/processed/ (see the steps above)"

# %% [include common]

# %%
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

if SMOKE:                                            # keep smoke-test outputs away from the real results
    FC_DIR = ROOT / "results" / "_smoke" / "forecasts"
    TAB = ROOT / "results" / "_smoke" / "tables"
    FIG = ROOT / "results" / "_smoke" / "figures"
    for d in (FC_DIR, TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else DEVICE.type
print("device:", GPU_NAME, "| smoke test:" , SMOKE)

L = 336
STRIDE = 4
MAX_EPOCHS = 1 if SMOKE else 25
MAX_STEPS = 5 if SMOKE else None
BATCH = 256
MODELS = ["lstm", "gru", "tcn", "patchtst"]
RUN_ZONES = ["AEP"] if SMOKE else ZONES
SEEDS = {"AEP": [0] if SMOKE else [0, 1, 2], "PJME": [0]}

# %% [markdown]
# ## Tensors
# Each zone is held on the device as a few long arrays. A batch is assembled by indexing them with the origin
# positions, so there is no per-sample Python work.

# %%
def zone_tensors(df):
    tr = df.loc[:TRAIN_END]
    y = df["load"].to_numpy(np.float32)
    sd = np.float32(tr["load"].std())
    t_mu, t_sd = np.float32(tr["temp"].mean()), np.float32(tr["temp"].std())
    idx = df.index
    day = (idx - pd.Timedelta("1h")).normalize()
    hod = idx.hour.to_numpy() / 24
    dow = df["dow"].to_numpy() / 7
    doy = (day.dayofyear.to_numpy() - 1) / 365.25
    cal = np.stack([np.sin(2 * np.pi * hod), np.cos(2 * np.pi * hod), np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow),
                    np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy), df["dayoff"].to_numpy(float)], 1)
    flags = np.stack([df["holiday"].to_numpy(float), df["bridge"].to_numpy(float)], 1)
    temp = np.stack([(df["temp"].to_numpy() - t_mu) / t_sd, (df["temp_24h"].to_numpy() - t_mu) / t_sd,
                     df["hdd"].to_numpy() / 10, df["cdd"].to_numpy() / 10], 1)
    level = pd.Series(y).rolling(168).mean().to_numpy(np.float32)
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEVICE)
    return {"y": T(y), "level": T(level), "sd": float(sd), "cal": T(cal), "flags": T(flags), "temp": T(temp), "index": idx}

def batch(Z, pos, with_temp):
    """Past inputs (B, L, Cp), future inputs (B, H, Cf), scaled targets (B, H), level (B,)."""
    pos = torch.as_tensor(pos, device=DEVICE, dtype=torch.long)
    past_i = pos[:, None] + torch.arange(-L + 1, 1, device=DEVICE)[None, :]
    fut_i = pos[:, None] + torch.arange(1, H + 1, device=DEVICE)[None, :]
    lvl = Z["level"][pos][:, None]
    y = Z["y"]
    load_past = ((y[past_i] - lvl) / Z["sd"])[..., None]
    h = torch.arange(1, H + 1, device=DEVICE)
    lag_day = (y[fut_i - (24 * torch.ceil(h / 24)).long()[None, :]] - lvl) / Z["sd"]
    lag_week = (y[fut_i - 168] - lvl) / Z["sd"]
    past = [load_past, Z["cal"][past_i]]
    fut = [Z["cal"][fut_i], Z["flags"][fut_i], lag_day[..., None], lag_week[..., None]]
    if with_temp:
        past.append(Z["temp"][past_i][..., :1])
        fut.append(Z["temp"][fut_i])
    target = (y[fut_i] - lvl) / Z["sd"]
    return torch.cat(past, -1), torch.cat(fut, -1), target, lvl.squeeze(1)

# %% [markdown]
# ## Models

# %%
D = 128

class RNNEncoder(nn.Module):
    def __init__(self, c_in, cell):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(c_in, D, num_layers=2, batch_first=True, dropout=0.1)
    def forward(self, x):
        _, h = self.rnn(x)
        h = h[0] if isinstance(h, tuple) else h
        return h[-1]

class TCNBlock(nn.Module):
    def __init__(self, c, dilation, k=3):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.Conv1d(c, c, k, dilation=dilation)
        self.c2 = nn.Conv1d(c, c, k, dilation=dilation)
        self.drop = nn.Dropout(0.1)
    def forward(self, x):
        h = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        h = self.drop(torch.relu(self.c2(nn.functional.pad(h, (self.pad, 0)))))
        return torch.relu(x + h)

class TCNEncoder(nn.Module):
    def __init__(self, c_in, c=64):
        super().__init__()
        self.inp = nn.Conv1d(c_in, c, 1)
        self.blocks = nn.Sequential(*[TCNBlock(c, 2 ** i) for i in range(8)])
        self.out = nn.Linear(2 * c, D)
    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.out(torch.cat([h[:, :, -1], h.mean(-1)], -1))

class PatchEncoder(nn.Module):
    def __init__(self, c_in, patch=24, d=64):
        super().__init__()
        self.patch, n = patch, L // patch
        self.embed = nn.Linear(patch * c_in, d)
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3)
        self.out = nn.Linear(n * d, D)
    def forward(self, x):
        B, Lx, C = x.shape
        p = x.reshape(B, Lx // self.patch, self.patch * C)
        h = self.enc(self.embed(p) + self.pos)
        return self.out(h.flatten(1))

class Forecaster(nn.Module):
    def __init__(self, kind, c_past, c_fut):
        super().__init__()
        self.enc = {"lstm": lambda: RNNEncoder(c_past, "lstm"), "gru": lambda: RNNEncoder(c_past, "gru"),
                    "tcn": lambda: TCNEncoder(c_past), "patchtst": lambda: PatchEncoder(c_past)}[kind]()
        self.h_emb = nn.Embedding(H, 16)
        self.head = nn.Sequential(nn.Linear(D + c_fut + 16, 256), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
    def forward(self, past, fut):
        z = self.enc(past)                                            # (B, D)
        B = z.shape[0]
        hz = self.h_emb.weight[None].expand(B, -1, -1)                # (B, H, 16)
        x = torch.cat([z[:, None, :].expand(-1, H, -1), fut, hz], -1)
        return self.head(x).squeeze(-1)                               # (B, H)

# %% [markdown]
# ## Training loop

# %%
def train_positions(Z, end):
    """Origins every STRIDE hours with full history (L and 336 h of lags) and all targets <= end."""
    idx = Z["index"]
    last = idx.get_indexer([pd.Timestamp(end)])[0] - H
    return np.arange(max(L, 336 + 1), last + 1, STRIDE)

def predict(model, Z, pos, with_temp):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pos), 512):
            past, fut, _, lvl = batch(Z, pos[i:i + 512], with_temp)
            out.append((model(past, fut) * Z["sd"] + lvl[:, None]).float().cpu().numpy())
    return np.concatenate(out)

def run(kind, Z, with_temp, train_end, epochs, seed, eval_pos=None, eval_Y=None):
    torch.manual_seed(seed); np.random.seed(seed)
    pos_tr = train_positions(Z, train_end)
    p0, f0, _, _ = batch(Z, pos_tr[:2], with_temp)
    model = Forecaster(kind, p0.shape[-1], f0.shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(pos_tr) / BATCH)) if MAX_STEPS is None else MAX_STEPS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS * steps_per_epoch)
    history, best = [], (np.inf, None, 0)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(pos_tr)
        t0, losses = time.time(), []
        for s in range(steps_per_epoch):
            past, fut, target, _ = batch(Z, perm[s * BATCH:(s + 1) * BATCH], with_temp)
            loss = nn.functional.l1_loss(model(past, fut), target)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            losses.append(loss.item())
        rec = {"epoch": ep, "train_l1": float(np.mean(losses)), "seconds": time.time() - t0}
        if eval_pos is not None:
            P = predict(model, Z, eval_pos, with_temp)
            rec["val_week_MAE"] = float(np.mean(np.abs(P - eval_Y)))
            rec["val_day_MAE"] = float(np.mean(np.abs(P[:, :24] - eval_Y[:, :24])))
            if rec["val_week_MAE"] < best[0]:
                best = (rec["val_week_MAE"], P, ep)
        history.append(rec)
    return model, history, best

# %%
def log_dl_timing(zone, model, fit_s, predict_s, extra):
    """Deep-learning timings go to their own file (05_timings.csv) so copying it back cannot overwrite the CPU timings."""
    path = TAB / "05_timings.csv"
    row = pd.DataFrame([{"zone": zone, "model": model, "fit_seconds": round(fit_s, 2),
                         "predict_seconds": round(predict_s, 2), **extra}])
    if path.exists():
        old = pd.read_csv(path)
        row = pd.concat([old[~((old.zone == zone) & (old.model == model))], row], ignore_index=True)
    row.to_csv(path, index=False)

# %% [markdown]
# ## Tuning runs (fit to 2016, early stopping on 2017) and final runs (fit to 2017, test 2018)
# Runs that already have a saved forecast file are skipped, so the cell can be re-run after a disconnect.

# %%
hist_path = TAB / "05_training_history.csv"
histories = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
best_epochs_path = TAB / "05_best_epochs.json"
best_epochs = json.loads(best_epochs_path.read_text()) if best_epochs_path.exists() else {}

for z in RUN_ZONES:
    df = load_zone(z)
    Z = zone_tensors(df)
    org = split_origins(df)
    pos_val, pos_test = df.index.get_indexer(org["val"]), df.index.get_indexer(org["test"])
    Yval = target_matrix(df, org["val"])
    for kind in MODELS:
        for with_temp in (True, False):
            name = f"{kind}_{'temp' if with_temp else 'notemp'}"
            key = f"{z}/{name}"
            # tuning run
            if key not in best_epochs or not (FC_DIR / z / f"{name}__val.npz").exists():
                t0 = time.time()
                _, hist, best = run(kind, Z, with_temp, TRAIN_END + pd.Timedelta("1h"), MAX_EPOCHS, 0, pos_val, Yval)
                best_epochs[key] = best[2]
                save_forecast(z, name, "val", org["val"], best[1], {"best_epoch": best[2], "seed": 0})
                h = pd.DataFrame(hist).assign(zone=z, model=name, phase="tune")
                histories = pd.concat([histories, h], ignore_index=True)
                histories.to_csv(hist_path, index=False)
                best_epochs_path.write_text(json.dumps(best_epochs, indent=1))
                print(f"{key}: best epoch {best[2]}, val week MAE {best[0]:,.0f} MW, day MAE "
                      f"{min(r['val_day_MAE'] for r in hist):,.0f} ({time.time()-t0:.0f}s)")
            # final runs, one per seed
            for seed in SEEDS[z]:
                mname = f"{name}_seed{seed}"
                if (FC_DIR / z / f"{mname}__test.npz").exists():
                    continue
                t0 = time.time()
                model, hist, _ = run(kind, Z, with_temp, VAL_END + pd.Timedelta("1h"), best_epochs[key], seed)
                t1 = time.time()
                P = predict(model, Z, pos_test, with_temp)
                t2 = time.time()
                save_forecast(z, mname, "test", org["test"], P, {"epochs": best_epochs[key], "seed": seed})
                log_dl_timing(z, mname, t1 - t0, t2 - t1, {"device": GPU_NAME, "epochs": best_epochs[key],
                                                           "n_params": sum(p.numel() for p in model.parameters())})
                histories = pd.concat([histories, pd.DataFrame(hist).assign(zone=z, model=mname, phase="final")],
                                      ignore_index=True)
                histories.to_csv(hist_path, index=False)
                print(f"  {mname}: trained {best_epochs[key]} epochs in {t1-t0:.0f}s")

# %% [markdown]
# ## Checks and training curves
# The targets the networks are scored on must match the evaluation harness, and the `lag_week` input must equal
# the same-hour-last-week baseline. This is the leakage check: every input comes from at or before the origin.

# %%
df = load_zone("AEP")
Z = zone_tensors(df)
org = split_origins(df)
pos = df.index.get_indexer(org["val"])[:20]
past, fut, target, lvl = batch(Z, pos, True)
y_back = (target * Z["sd"] + lvl[:, None]).cpu().numpy()
assert np.allclose(y_back, target_matrix(df, org["val"][:20]), atol=0.5)
lag_week = (fut[..., 10] * Z["sd"] + lvl[:, None]).cpu().numpy()          # channel 10 = lag_week
nw = ROOT / "results" / "forecasts" / "AEP" / "naive_week__val.npz"
if nw.exists():
    assert np.allclose(lag_week, np.load(nw)["pred"][:20], atol=0.5)
    print("leakage checks passed (targets and lag_week match the harness)")
else:
    print("targets match; naive_week forecasts not uploaded, lag check skipped")

hist = pd.read_csv(hist_path)
tune = hist[hist.phase == "tune"]
if len(tune):
    fig, axes = plt.subplots(1, len(RUN_ZONES), figsize=(6 * len(RUN_ZONES), 3.6), squeeze=False)
    for ax, z in zip(axes[0], RUN_ZONES):
        for name, g in tune[tune.zone == z].groupby("model"):
            ax.plot(g["epoch"], g["val_week_MAE"], label=name, lw=1.2, ls="-" if name.endswith("_temp") else "--")
        ax.set_title(f"{z}: validation week-ahead MAE by epoch"); ax.set_xlabel("epoch"); ax.set_ylabel("MW")
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "05_val_curves.png", bbox_inches="tight")
pd.Series(best_epochs, name="best epoch").to_frame()

# %% [markdown]
# ## Package the outputs
# On Colab this zips `results/forecasts/` and the `05_*` tables for download. Copy them into the local project
# (`results/forecasts/` and `results/tables/`) before running notebook 06.

# %%
out = ROOT / "dl_outputs.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in FC_DIR.rglob("*.npz"):
        if any(f.name.startswith(m) for m in MODELS):
            zf.write(f, f.relative_to(ROOT))
    for f in TAB.glob("05_*"):
        zf.write(f, f.relative_to(ROOT))
print("wrote", out, f"({out.stat().st_size/1e6:.1f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(str(out))

# %% [markdown]
# ## Results of the GPU run
# This section reads only the saved logs in `results/tables/` and does no training, so it runs anywhere. It shows
# the training cost of each run on the T4, the epoch that validation picked, and the validation curves.

# %%
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

TABLES = Path("..") / "results" / "tables"
timings = pd.read_csv(TABLES / "05_timings.csv")
timings["config"] = timings["model"].str.replace(r"_seed\d+$", "", regex=True)
cost = (timings.groupby(["zone", "config"])
        .agg(seeds=("model", "size"), epochs=("epochs", "first"), params=("n_params", "first"),
             mean_fit_s=("fit_seconds", "mean"), mean_predict_s=("predict_seconds", "mean"))
        .round(2))
best = pd.Series(json.load(open(TABLES / "05_best_epochs.json")), name="best epoch (validation)")
best.index = pd.MultiIndex.from_tuples([tuple(k.split("/")) for k in best.index], names=["zone", "config"])
print("device:", ", ".join(timings["device"].unique()))
cost.join(best)

# %%
hist = pd.read_csv(TABLES / "05_training_history.csv")
tune = hist[hist.phase == "tune"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, z in zip(axes, ["AEP", "PJME"]):
    for name, g in tune[tune.zone == z].groupby("model"):
        ax.plot(g["epoch"], g["val_week_MAE"], label=name, lw=1.2, ls="-" if name.endswith("_temp") else "--")
    ax.set_title(f"{z}: validation week-ahead MAE by epoch"); ax.set_xlabel("epoch"); ax.set_ylabel("MW")
    ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
plt.show()
