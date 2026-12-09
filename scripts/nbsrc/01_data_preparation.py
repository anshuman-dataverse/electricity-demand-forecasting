# %% [markdown]
# # 01 · Data preparation
# **Group 2, Project 2: Day-ahead and week-ahead forecasting of hourly electricity demand**
#
# This notebook turns the raw PJM load files and NOAA weather files into one clean hourly table per zone:
#
# 1. load the AEP and PJM East (PJME) files and look at their quality problems,
# 2. repair the daylight-saving-time (DST) hours, sort, and reindex to a complete hourly range,
# 3. find and repair isolated one-hour spikes, flagging every value we change,
# 4. build an hourly zone temperature from NOAA Integrated Surface Database (ISD-Lite) stations,
# 5. add US holidays and the bridge days around them,
# 6. save `data/processed/{zone}.parquet` and describe the date split.
#
# **Inputs.** `data/raw/AEP_hourly.csv`, `data/raw/PJME_hourly.csv` (Kaggle, *robikscube/hourly-energy-consumption*)
# and `data/raw/isd/USAF-WBAN-YEAR.gz` (NOAA ISD-Lite, downloaded from the public `noaa-isd-pds` bucket; the
# download cell below fetches any file that is missing).

# %%
import gzip, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import holidays
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW, PROC, FIG, TAB = ROOT / "data/raw", ROOT / "data/processed", ROOT / "results/figures", ROOT / "results/tables"
for d in (PROC, FIG, TAB, RAW / "isd"):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 1. Raw load files
# Each file has two columns: a timestamp and the load in megawatts (MW). PJM timestamps are *hour ending* in local
# prevailing time (US Eastern), so `2018-01-01 01:00` is the hour from midnight to 1 a.m.

# %%
ZONE_FILES = {"AEP": "AEP_hourly.csv", "PJME": "PJME_hourly.csv"}
raw = {}
for zone, f in ZONE_FILES.items():
    df = pd.read_csv(RAW / f, parse_dates=["Datetime"])
    raw[zone] = df.rename(columns={"Datetime": "ts", f"{zone}_MW": "load"})

rows = []
for zone, df in raw.items():
    ts = df["ts"]
    full = pd.date_range(ts.min(), ts.max(), freq="h")
    rows.append({
        "zone": zone, "rows": len(df), "first": ts.min(), "last": ts.max(),
        "sorted": ts.is_monotonic_increasing,
        "duplicated timestamps": int(ts.duplicated().sum()),
        "missing hours": len(full.difference(ts)),
        "non-positive loads": int((df["load"] <= 0).sum()),
        "min MW": df["load"].min(), "max MW": df["load"].max(),
    })
quality = pd.DataFrame(rows).set_index("zone")
quality

# %% [markdown]
# Neither file is in time order. Let's see where the duplicated and missing hours fall.

# %%
for zone, df in raw.items():
    ts = df["ts"]
    dups = ts[ts.duplicated()]
    miss = pd.date_range(ts.min(), ts.max(), freq="h").difference(ts)
    print(f"{zone}: duplicated -> {[str(t) for t in dups]}")
    print(f"{zone}: missing    -> month/hour counts {pd.Series([f'{t:%b} {t.hour:02d}:00' for t in miss]).value_counts().to_dict()}")

# %% [markdown]
# Almost every missing or doubled hour sits on a DST change. The exceptions are three isolated missing hours
# (AEP 2010-12-10 00:00, 2012-12-06 04:00 and 2014-03-11 14:00; PJME 2010-12-10 00:00), which look like gaps in
# recording. The DST pattern:
#
# * **Spring (March or April), hour ending 03:00 missing every year.** Clocks jump from 2 a.m. to 3 a.m., so that
#   hour never happens in local time.
# * **Autumn (October or November), hour ending 02:00.** The 1-2 a.m. hour happens twice. Up to 2013 the files
#   simply leave one copy out (a *missing* hour); from 2014 they list both (a *duplicated* timestamp).
#
# We keep the series on the local wall clock, because that is the clock that drives demand (people wake up at
# 7 a.m. local time). To get a regular hourly grid we **average the two values of a repeated hour** and
# **interpolate the single missing hour**, flagging both.

# %%
def regularise(df):
    """Sort, average repeated hours, reindex to a complete hourly range, flag what was changed."""
    s = df.groupby("ts")["load"].mean().sort_index()                 # sort + average duplicates
    n_dup = df.groupby("ts").size()
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    out = pd.DataFrame(index=full)
    out.index.name = "ts"
    out["load"] = s.reindex(full)
    out["flag_dst_avg"] = n_dup.reindex(full).fillna(0).gt(1)
    out["flag_missing"] = out["load"].isna()
    return out

clean = {z: regularise(df) for z, df in raw.items()}

# lengths of runs of missing hours: decides interpolation vs. marking
for zone, out in clean.items():
    m = out["flag_missing"]
    runs = m.ne(m.shift()).cumsum()[m]
    print(zone, "missing-run lengths:", runs.value_counts().value_counts().to_dict())

# %% [markdown]
# All gaps are one hour long. Our rule is to **interpolate gaps of up to 3 hours** (linear in time) and leave longer
# gaps as missing so that no long stretch of demand is invented. With this data the rule fills everything, and
# `flag_filled` records each filled value.

# %%
MAX_GAP = 3
for zone, out in clean.items():
    m = out["flag_missing"]
    run_id = m.ne(m.shift()).cumsum()
    run_len = m.groupby(run_id).transform("sum")
    fillable = m & (run_len <= MAX_GAP)
    interp = out["load"].interpolate("time", limit_area="inside")
    out.loc[fillable, "load"] = interp[fillable]
    out["flag_filled"] = fillable
    out["flag_long_gap"] = m & ~fillable
    print(zone, "filled:", int(fillable.sum()), "| left as long gaps:", int(out['flag_long_gap'].sum()))

# %% [markdown]
# ## 2. Zeros, spikes and sudden jumps
# There are no zero or negative loads. To find isolated errors we compare each hour with the median of the 5 hours
# around it. An hour that is more than 30% away from that median, while its neighbours agree with each other, is a
# one-hour spike. Real demand never moves that much in one hour and back the next.

# %%
spike_rows = []
for zone, out in clean.items():
    y = out["load"]
    med = y.rolling(5, center=True, min_periods=3).median()
    dev = (y - med).abs() / med
    spikes = dev > 0.30
    for t in out.index[spikes]:
        spike_rows.append({"zone": zone, "ts": t, "load": y[t], "local median": med[t],
                           "previous hour": y.get(t - pd.Timedelta("1h")), "next hour": y.get(t + pd.Timedelta("1h"))})
    # largest one-hour changes, for context
    step = y.diff().abs()
    print(f"{zone}: 99.99th percentile of |hour-to-hour change| = {step.quantile(0.9999):,.0f} MW, max = {step.max():,.0f} MW")
spikes_df = pd.DataFrame(spike_rows)
spikes_df

# %%
z, t = spikes_df.iloc[0]["zone"], spikes_df.iloc[0]["ts"]
win = clean[z].loc[t - pd.Timedelta("2D"): t + pd.Timedelta("2D"), "load"]
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.plot(win.index, win.values, lw=1.2)
ax.scatter([t], [win[t]], color="crimson", zorder=3, label="flagged spike")
ax.set_title(f"{z}: the one-hour spike above the 30% rule ({t:%Y-%m-%d %H:%M})")
ax.set_ylabel("MW"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "01_spike.png", bbox_inches="tight")

# %% [markdown]
# The spike is the largest value in the whole AEP file (25,695 MW on a mild October afternoon), with about
# 16,000 MW on both sides. It is a recording error, so we replace it with the average of its two neighbours and flag
# it. Large but genuine dips, such as the June 2012 derecho storm that cut power across Ohio and West Virginia, last
# for many hours and are not flagged. We look at those in notebook 02 and leave them in.
#
# One smaller jump stays below the 30% rule: AEP 15,488 MW at 14:00 on 27 December 2015, about 25% above both
# neighbours (about 12,400 MW). The independent replication (`notebooks/replication/`) flags it with a looser rule. It
# is one hour among about 107,000 training hours, so we leave it in; it is noted in the report's limitations.

# %%
for zone, out in clean.items():
    out["flag_spike"] = False
for _, r in spikes_df.iterrows():
    out = clean[r["zone"]]
    out.loc[r["ts"], "load"] = (r["previous hour"] + r["next hour"]) / 2
    out.loc[r["ts"], "flag_spike"] = True

# %% [markdown]
# ## 3. Hourly temperature from NOAA ISD-Lite
# The load files have no weather in them. We take hourly air temperature from airport stations in each zone and
# average them into one zone temperature. ISD-Lite stores one row per hour, in **UTC**, with temperature in tenths
# of a °C and `-9999` for missing values.
#
# | Zone | Stations (USAF-WBAN) |
# |---|---|
# | AEP (OH, WV, IN, VA, KY, MI, TN) | Columbus OH 724280-14821, Charleston WV 724140-13866, Fort Wayne IN 725330-14827, Roanoke VA 724110-13741 |
# | PJME (PA, NJ, MD, DE, DC) | Philadelphia PA 724080-13739, Newark NJ 725020-14734, Baltimore MD 724060-93721 |
#
# We give each station the same weight. This is a rough stand-in for a service area that covers several states;
# load-weighted station temperatures would be better but need data we do not have.

# %%
STATIONS = {
    "AEP": {"724280-14821": "Columbus OH", "724140-13866": "Charleston WV",
            "725330-14827": "Fort Wayne IN", "724110-13741": "Roanoke VA"},
    "PJME": {"724080-13739": "Philadelphia PA", "725020-14734": "Newark NJ", "724060-93721": "Baltimore MD"},
}
YEARS = range(2002, 2019)
URL = "https://noaa-isd-pds.s3.amazonaws.com/isd-lite/data/{y}/{st}-{y}.gz"

for st in {s for d in STATIONS.values() for s in d}:
    for y in YEARS:
        f = RAW / "isd" / f"{st}-{y}.gz"
        if not f.exists():
            urllib.request.urlretrieve(URL.format(y=y, st=st), f)

def read_station(st):
    parts = []
    for y in YEARS:
        with gzip.open(RAW / "isd" / f"{st}-{y}.gz", "rt") as fh:
            d = pd.read_csv(fh, sep=r"\s+", header=None, usecols=[0, 1, 2, 3, 4],
                            names=["y", "m", "d", "h", "t"])
        parts.append(d)
    d = pd.concat(parts)
    utc = pd.to_datetime(dict(year=d.y, month=d.m, day=d.d, hour=d.h), utc=True)
    temp = pd.Series(np.where(d.t == -9999, np.nan, d.t / 10.0), index=utc).groupby(level=0).mean()
    # UTC -> local wall clock (the clock of the load data). The repeated autumn hour is averaged and
    # the skipped spring hour shows up as missing, then gets interpolated below.
    local = temp.tz_convert("America/New_York").tz_localize(None)
    return local.groupby(level=0).mean()

station_temp = {z: pd.DataFrame({name: read_station(st) for st, name in d.items()}) for z, d in STATIONS.items()}
for z, df in station_temp.items():
    full = pd.date_range("2002-01-01", "2018-12-31 23:00", freq="h")
    print(z, "share of hours with a reading:", (df.reindex(full).notna().mean() * 100).round(1).to_dict())

# %% [markdown]
# Coverage is close to complete for every station. Each station's gaps of up to 6 hours are filled by linear
# interpolation. The zone temperature is the mean of the stations that have a value in that hour, and any hour with
# no station at all is interpolated and flagged.

# %%
zone_temp = {}
for z, df in station_temp.items():
    full = pd.date_range("2002-01-01", "2018-12-31 23:00", freq="h")
    df = df.reindex(full).interpolate("time", limit=6, limit_area="inside")
    t = df.mean(axis=1)
    flag = t.isna()
    t = t.interpolate("time", limit_area="inside")
    zone_temp[z] = pd.DataFrame({"temp": t, "flag_temp_filled": flag})
    print(z, "hours with no station after per-station filling:", int(flag.sum()),
          "| station correlation (min pairwise):", round(df.corr().values.min(), 3))

# %% [markdown]
# Stations within a zone are strongly correlated, so averaging them loses little. Next we join the temperature to
# the load and add `temp_24h`, the 24-hour trailing mean temperature. Buildings warm up and cool down slowly, so
# demand responds to recent days as well as to the current hour. Heating and cooling terms (`hdd`, `cdd`) need a
# balance point, which notebook 02 estimates from the training data, so the model notebooks build them.
#
# All temperatures are *observed* values. A real operator would have only forecasts, so results that use
# temperature are an upper bound (see the report's limitations section).

# %%
for zone, out in clean.items():
    tt = zone_temp[zone].reindex(out.index)
    out["temp"] = tt["temp"]
    out["flag_temp_filled"] = tt["flag_temp_filled"].astype(bool)
    out["temp_24h"] = out["temp"].rolling(24, min_periods=1).mean()
    print(zone, "missing temperatures after join:", int(out["temp"].isna().sum()))

# %% [markdown]
# ## 4. Calendar and holidays
# `holiday` marks US federal holidays, moved to the observed weekday when they fall on a weekend (the `holidays`
# package). `bridge` marks the days that behave like part-holidays: the Friday after Thanksgiving, Christmas Eve
# and New Year's Eve. Hour, weekday and season features are built inside each model notebook. They are
# deterministic functions of the timestamp, so building them later cannot leak information.
#
# Because timestamps are *hour ending*, the hour ending at 00:00 belongs to the previous calendar day. We define each
# row's *day* from `ts - 1 h`, so a day runs from the hour ending 01:00 to the hour ending 00:00.

# %%
us_hol = holidays.US(years=range(2002, 2019), observed=True)
for zone, out in clean.items():
    day = (out.index - pd.Timedelta("1h")).normalize()
    out["holiday"] = pd.Index(day).isin(pd.DatetimeIndex(list(us_hol.keys())))
    thanks = [pd.Timestamp(d) for d, n in us_hol.items() if "Thanksgiving" in n]
    bridges = pd.DatetimeIndex([t + pd.Timedelta("1D") for t in thanks] +
                               [pd.Timestamp(f"{y}-12-24") for y in range(2002, 2019)] +
                               [pd.Timestamp(f"{y}-12-31") for y in range(2002, 2019)])
    out["bridge"] = pd.Index(day).isin(bridges) & ~out["holiday"]
print(sorted({n for n in us_hol.values()}))

# %% [markdown]
# ## 5. Save, and the date split
# The split is by date, never random. All model tuning uses only the training and validation years, and the test
# months are scored once at the end.
#
# | Split | Period | Use |
# |---|---|---|
# | Train | start of series to 31 Dec 2016 | fitting |
# | Validation | 2017 | model and hyperparameter choice, early stopping |
# | Test | 1 Jan to 3 Aug 2018 | one final rolling-origin evaluation, with models refit on data to the end of 2017 |
#
# Scaling statistics for the neural networks come from the training period only (notebook 05).

# %%
summary = []
for zone, out in clean.items():
    out = out[["load", "temp", "temp_24h", "holiday", "bridge",
               "flag_dst_avg", "flag_filled", "flag_long_gap", "flag_spike", "flag_temp_filled"]]
    assert out.index.is_monotonic_increasing and out.index.is_unique
    assert (out.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
    assert out["load"].notna().all() and out["temp"].notna().all()
    out.to_parquet(PROC / f"{zone}.parquet")
    clean[zone] = out
    for name, a, b in [("train", out.index[0], "2016-12-31 23:00"), ("validation", "2017-01-01", "2017-12-31 23:00"),
                       ("test", "2018-01-01", out.index[-1])]:
        part = out.loc[a:b]
        summary.append({"zone": zone, "split": name, "from": part.index[0], "to": part.index[-1], "hours": len(part),
                        "mean MW": round(part["load"].mean()), "mean °C": round(part["temp"].mean(), 1)})
    flags = out.filter(like="flag").sum().to_dict()
    print(zone, {k: int(v) for k, v in flags.items()})
split_table = pd.DataFrame(summary)
split_table.to_csv(TAB / "01_split_summary.csv", index=False)
quality.to_csv(TAB / "01_raw_quality.csv")
split_table

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=False)
for ax, zone in zip(axes, clean):
    s = clean[zone]["load"]
    ax.plot(s.index, s.values, lw=0.2, color="#4a6fa5", alpha=0.6)
    ax.plot(s.resample("MS").mean(), color="black", lw=1.2, label="monthly mean")
    ax.axvspan(pd.Timestamp("2017-01-01"), pd.Timestamp("2018-01-01"), color="orange", alpha=0.15, label="validation")
    ax.axvspan(pd.Timestamp("2018-01-01"), s.index[-1], color="green", alpha=0.15, label="test")
    ax.set_title(f"{zone} hourly load"); ax.set_ylabel("MW")
axes[0].legend(loc="upper left", ncol=3, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "01_series_and_split.png", bbox_inches="tight")

# %% [markdown]
# **Summary.** Both series are now regular hourly tables in local wall-clock time with no missing loads. Flags mark
# the 32 AEP values we created or changed (4 averaged DST hours, 27 interpolated hours, 1 spike) and the 34 PJME
# values (4 + 30). Every load hour has a zone temperature: the few hours with no station reading all fall outside
# the load period. Notebook 02 explores the cleaned series.
