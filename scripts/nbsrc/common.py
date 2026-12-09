# %% [markdown]
# ### Shared setup
# Paths, the date split, forecast origins, error metrics and the forecast file format. The same block appears at
# the top of notebooks 03 to 06 so that each notebook runs on its own.

# %%
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROC = ROOT / "data" / "processed"
FC_DIR = ROOT / "results" / "forecasts"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
for d in (FC_DIR, TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

ZONES = ["AEP", "PJME"]           # AEP is the primary zone, PJM East the second-zone check
H = 168                           # week-ahead horizon in hours; day-ahead is h = 1..24
TRAIN_END = pd.Timestamp("2016-12-31 23:00")
VAL_START, VAL_END = pd.Timestamp("2017-01-01 00:00"), pd.Timestamp("2017-12-31 23:00")
TEST_START = pd.Timestamp("2018-01-01 00:00")


BALANCE_C = 15.0                  # heating/cooling balance point estimated in notebook 02


def load_zone(zone):
    """Cleaned hourly frame for one zone (output of notebook 01) with heating/cooling degree terms."""
    df = pd.read_parquet(PROC / f"{zone}.parquet")
    df["hdd"] = (BALANCE_C - df["temp"]).clip(lower=0)
    df["cdd"] = (df["temp"] - BALANCE_C).clip(lower=0)
    df["hdd24"] = (BALANCE_C - df["temp_24h"]).clip(lower=0)
    df["cdd24"] = (df["temp_24h"] - BALANCE_C).clip(lower=0)
    day = (df.index - pd.Timedelta("1h")).normalize()           # hour-ending: hour 00:00 belongs to the day before
    df["dow"] = day.dayofweek
    df["dayoff"] = (df["dow"] >= 5) | df["holiday"]
    return df


def origins(df, start, end_target):
    """Midnight forecast origins T with T >= start and all 168 targets T+1h..T+168h <= end_target.
    A forecast made at origin T may use every value with timestamp <= T."""
    last = min(pd.Timestamp(end_target), df.index[-1]) - pd.Timedelta(hours=H)
    return pd.date_range(pd.Timestamp(start).normalize(), last.normalize(), freq="D")


def split_origins(df):
    return {
        "val": origins(df, VAL_START, VAL_END + pd.Timedelta(hours=1)),   # targets stay inside 2017
        "test": origins(df, TEST_START, df.index[-1]),
    }


def target_matrix(df, origs):
    """Actual loads, shape (n_origins, 168): row i holds hours T_i+1 .. T_i+168."""
    pos = df.index.get_indexer(origs)
    idx = pos[:, None] + np.arange(1, H + 1)[None, :]
    return df["load"].to_numpy()[idx]


def mase_scale(df):
    """In-sample MAE of the same-hour-last-week forecast on the training period (MASE denominator)."""
    y = df.loc[:TRAIN_END, "load"].to_numpy()
    return float(np.nanmean(np.abs(y[168:] - y[:-168])))


def metrics(y, p, scale):
    e = p - y
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAPE": float(100 * np.mean(np.abs(e) / np.abs(y))),
        "sMAPE": float(100 * np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p)))),
        "MASE": float(np.mean(np.abs(e)) / scale),
    }


def horizon_metrics(Y, P, scale):
    """Day-ahead (h 1-24) and week-ahead (h 1-168) metrics."""
    return {
        "day": metrics(Y[:, :24], P[:, :24], scale),
        "week": metrics(Y, P, scale),
    }


def save_forecast(zone, model, split, origs, P, meta=None):
    """Store forecasts as (n_origins x 168) arrays with the origin dates."""
    out = FC_DIR / zone
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{model}__{split}.npz", pred=np.asarray(P, dtype=np.float32),
                        origins=np.asarray(pd.DatetimeIndex(origs).values.astype("datetime64[s]").astype("int64")),
                        meta=json.dumps(meta or {}))


def load_forecast(zone, model, split):
    z = np.load(FC_DIR / zone / f"{model}__{split}.npz", allow_pickle=False)
    o = z["origins"]
    unit = "ns" if o.max() > 1e17 else "us" if o.max() > 1e14 else "ms" if o.max() > 1e11 else "s"
    return pd.DatetimeIndex(pd.to_datetime(o, unit=unit)), z["pred"], json.loads(str(z["meta"]))


def log_timing(zone, model, fit_s, predict_s, extra=None):
    """Append a row to results/tables/timings.csv (latest entry per zone/model wins)."""
    path = TAB / "timings.csv"
    row = pd.DataFrame([{"zone": zone, "model": model, "fit_seconds": round(fit_s, 2),
                         "predict_seconds": round(predict_s, 2), **(extra or {})}])
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old.zone == zone) & (old.model == model))]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(path, index=False)
