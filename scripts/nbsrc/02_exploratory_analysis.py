# %% [markdown]
# # 02 · Exploratory analysis
# Before modelling we look at what the forecasters will face:
#
# 1. long-run trend (monthly and yearly averages),
# 2. the daily, weekly and yearly cycles, separated with multi-seasonal STL (MSTL),
# 3. autocorrelation (ACF) and partial autocorrelation (PACF) at hourly, daily and weekly lags,
# 4. stationarity tests (ADF and KPSS),
# 5. how load responds to temperature (heating in winter, cooling in summer),
# 6. holidays compared with ordinary days,
# 7. anomalies such as storm outages and extreme cold spells.
#
# Everything here uses only the **training period (to the end of 2016)** unless a cell says otherwise, so nothing we
# learn about the validation or test years feeds back into model design.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.nonparametric.smoothers_lowess import lowess
import warnings
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROC, FIG, TAB = ROOT / "data/processed", ROOT / "results/figures", ROOT / "results/tables"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
TRAIN_END = "2016-12-31 23:00"
data = {z: pd.read_parquet(PROC / f"{z}.parquet") for z in ["AEP", "PJME"]}
for z, d in data.items():
    d["day"] = (d.index - pd.Timedelta("1h")).normalize()      # hour-ending convention, see notebook 01
    d["hour"] = d.index.hour
train = {z: d.loc[:TRAIN_END] for z, d in data.items()}

# %% [markdown]
# ## 1. Trend: monthly and yearly averages

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
yearly_rows = []
for ax, (z, d) in zip(axes, data.items()):
    m = d["load"].resample("MS").mean()
    y = d.groupby(d.index.year)["load"].mean()
    full_years = d.groupby(d.index.year).size() >= 8700
    ax.plot(m.index, m.values, lw=1, label="monthly mean")
    yy = y[full_years]
    ax.plot(pd.to_datetime(yy.index.astype(str) + "-07-01"), yy.values, "o-", color="black", label="calendar-year mean")
    ax.set_title(f"{z}: monthly and yearly mean load"); ax.set_ylabel("MW"); ax.legend(fontsize=8)
    for yr, v in yy.items():
        yearly_rows.append({"zone": z, "year": yr, "mean_MW": round(v)})
fig.tight_layout(); fig.savefig(FIG / "02_trend.png", bbox_inches="tight")
yearly = pd.DataFrame(yearly_rows).pivot(index="year", columns="zone", values="mean_MW")
yearly.to_csv(TAB / "02_yearly_mean.csv")
yearly

# %% [markdown]
# There is no growth. AEP's yearly mean peaks at about 16,600 MW in 2007 and drifts down to about 14,500 MW in
# 2017 (−13%). PJME drifts down more gently, from about 33,600 MW in 2007 to 30,700 MW in 2017, with a dip in 2009,
# the recession year. Year-to-year changes of a few
# percent follow how cold the winters and how hot the summers were. For forecasting this means the level is
# **close to stable but drifts slowly**, so models should get the current level from recent lags rather than
# extrapolate a trend.

# %% [markdown]
# ## 2. Daily, weekly and yearly cycles (MSTL)
# MSTL removes several seasonal components in turn. On two years of hourly training data (2015-2016) we use daily
# (24 h) and weekly (168 h) periods. Two years is too short to pin down a yearly component at hourly resolution, so
# the yearly cycle comes from a separate STL on daily means over the whole training period.

# %%
z = "AEP"
s = train[z]["load"].loc["2015-01-01":]
mstl = MSTL(s, periods=(24, 168), stl_kwargs={"seasonal_deg": 0}).fit()
comp = pd.DataFrame({"observed": s, "trend": mstl.trend, "daily": mstl.seasonal["seasonal_24"],
                     "weekly": mstl.seasonal["seasonal_168"], "residual": mstl.resid})
fig, axes = plt.subplots(5, 1, figsize=(11, 8), sharex=True)
for ax, c in zip(axes, comp.columns):
    ax.plot(comp.index, comp[c], lw=0.3 if c != "trend" else 1)
    ax.set_ylabel(c, fontsize=9)
axes[0].set_title(f"{z}: MSTL decomposition of hourly load, 2015-2016 (MW)")
fig.tight_layout(); fig.savefig(FIG / "02_mstl_aep.png", bbox_inches="tight")
share = (comp[["trend", "daily", "weekly", "residual"]].var() / comp["observed"].var()).round(3)
print("variance of each component / variance of load:\n", share)

# %%
daily_mean = train[z]["load"].resample("D").mean()
stl_y = STL(daily_mean, period=365, robust=True).fit()
fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
week = comp.loc["2016-03-07":"2016-03-13 23:00"]
axes[0].plot(week.index, week["daily"] + week["weekly"]); axes[0].set_title("daily + weekly seasonal, one week (Mar 2016)")
import matplotlib.dates as mdates
axes[0].xaxis.set_major_locator(mdates.DayLocator()); axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%a"))
prof = train[z].groupby([train[z].index.dayofweek, train[z].index.hour])["load"].mean().unstack(0)
for dow, name in zip(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
    axes[1].plot(prof.index, prof[dow], label=name, lw=1.5 if dow >= 5 else 0.9)
axes[1].set_title("mean load by hour of day and weekday"); axes[1].set_xlabel("hour ending"); axes[1].legend(fontsize=7, ncol=2)
seas = stl_y.seasonal.groupby(stl_y.seasonal.index.dayofyear).mean()
axes[2].plot(seas.index, seas.values); axes[2].set_title("yearly seasonal (STL on daily means)"); axes[2].set_xlabel("day of year")
for a in axes: a.set_ylabel("MW")
fig.tight_layout(); fig.savefig(FIG / "02_cycles_aep.png", bbox_inches="tight")

# %% [markdown]
# * **Daily cycle:** a night low around 4-5 a.m., a morning rise, and an evening peak. In winter there is a second
#   morning peak; in summer the afternoon peak dominates (section 5).
# * **Weekly cycle:** Saturday and Sunday run well below weekdays, Monday morning starts a little lower, and Friday
#   evening drops. A forecast that ignores the weekday will be wrong every weekend.
# * **Yearly cycle:** two peaks, in winter (heating) and in summer (cooling), with low points in spring and autumn.
#
# The decomposition leaves a large residual, which is mostly weather. Weather is what the temperature feature is
# for.

# %% [markdown]
# ## 3. Autocorrelation at hourly, daily and weekly lags

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))
acf_rows = []
for col, (z, d) in enumerate(train.items()):
    y = d["load"].loc["2012-01-01":]
    a = acf(y, nlags=400, fft=True)
    p = pacf(y.iloc[-30000:], nlags=200, method="ywm")
    axes[0, col].bar(range(len(a)), a, width=1.0); axes[0, col].set_title(f"{z}: ACF to lag 400 h")
    axes[1, col].bar(range(len(p)), p, width=1.0); axes[1, col].set_title(f"{z}: PACF to lag 200 h")
    for ax in axes[:, col]:
        for L in (24, 168):
            ax.axvline(L, color="crimson", lw=0.6, ls="--")
    acf_rows.append({"zone": z, **{f"ACF lag {L}": round(a[L], 3) for L in (1, 2, 12, 24, 48, 168, 336)},
                     **{f"PACF lag {L}": round(p[L], 3) for L in (1, 2, 24, 25, 168)}})
fig.tight_layout(); fig.savefig(FIG / "02_acf_pacf.png", bbox_inches="tight")
pd.DataFrame(acf_rows).set_index("zone").T

# %% [markdown]
# The ACF stays high and rises again at every multiple of 24 h, with a further bump at 168 h: the same hour
# yesterday and the same hour last week carry a lot of information. The PACF has large spikes at lags 1 and 2 and
# around 24 and 25 (and smaller ones near 168). This is the textbook signature of a seasonal AR process with a
# 24-hour period. It motivates the SARIMA error structure in notebook 03 and the daily and weekly lag features in
# notebook 04.

# %% [markdown]
# ## 4. Stationarity: ADF and KPSS
# The two tests have opposite null hypotheses. ADF's null is a unit root (non-stationary); KPSS's null is
# stationarity around a constant. We run both on the hourly series, on its first difference, and on daily means.
# Lags are fixed at 168 for the hourly series so that the ADF regression can absorb the weekly structure.

# %%
rows = []
for z, d in train.items():
    y = d["load"].loc["2012-01-01":]
    for name, series, lags in [("hourly level", y, 168), ("hourly first difference", y.diff().dropna(), 168),
                               ("daily mean level", y.resample("D").mean(), 14)]:
        adf = adfuller(series, maxlag=lags, autolag=None)
        kp = kpss(series, regression="c", nlags=lags)
        rows.append({"zone": z, "series": name, "ADF stat": round(adf[0], 2), "ADF p": round(adf[1], 4),
                     "KPSS stat": round(kp[0], 3), "KPSS p": round(kp[1], 3)})
stat = pd.DataFrame(rows)
stat.to_csv(TAB / "02_stationarity.csv", index=False)
stat

# %% [markdown]
# ADF rejects a unit root in every case. KPSS rejects level-stationarity for AEP (hourly p = 0.01, daily
# p = 0.025) but not for PJME. Together with the falling yearly means, this suggests slow level changes rather
# than a random walk. The series is **mean-reverting around strong seasonal cycles plus a slowly drifting level**.
# Differencing is therefore not required. Seasonal terms (Fourier terms, seasonal AR) and recent-level features
# handle the structure better. Note that KPSS p-values are truncated to the range 0.01-0.10 by the lookup table.

# %% [markdown]
# ## 5. Load and temperature
# Load rises as the weather moves away from mild in either direction: heating in the cold, air conditioning in the
# heat. We fit a LOWESS curve of daily mean load against daily mean temperature, read off the **balance point**
# (the temperature with the lowest load), and check how the hourly response changes over the day.

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
bp_rows = []
for ax, (z, d) in zip(axes[:2], train.items()):
    dd = d.groupby("day").agg(load=("load", "mean"), temp=("temp", "mean"), holiday=("holiday", "max"))
    dd = dd[(dd.index.dayofweek < 5) & ~dd["holiday"]]                    # weekdays only, to remove the weekly effect
    fit = lowess(dd["load"], dd["temp"], frac=0.2)
    bp = fit[np.argmin(fit[:, 1]), 0]
    ax.scatter(dd["temp"], dd["load"], s=2, alpha=0.25)
    ax.plot(fit[:, 0], fit[:, 1], color="crimson", lw=2)
    ax.axvline(bp, color="black", ls="--", lw=0.8)
    ax.set_title(f"{z}: weekday load vs temperature\n(balance point ≈ {bp:.1f} °C)", fontsize=10)
    ax.set_xlabel("daily mean temperature (°C)"); ax.set_ylabel("MW")
    cold, hot = dd[dd["temp"] < bp - 5], dd[dd["temp"] > bp + 5]
    slope_c = np.polyfit(cold["temp"], cold["load"], 1)[0]
    slope_h = np.polyfit(hot["temp"], hot["load"], 1)[0]
    bp_rows.append({"zone": z, "balance point °C": round(bp, 1),
                    "MW per °C colder (below bp−5)": round(-slope_c), "MW per °C hotter (above bp+5)": round(slope_h),
                    "corr(load, temp) raw": round(dd["load"].corr(dd["temp"]), 3),
                    "corr(load, |temp−bp|)": round(dd["load"].corr((dd["temp"] - bp).abs()), 3)})
d = train["AEP"]
for season, months, c in [("winter (DJF)", [12, 1, 2], "#3a6ea5"), ("summer (JJA)", [6, 7, 8], "#d1603d")]:
    sub = d[d.index.month.isin(months) & (d.index.dayofweek < 5)]
    axes[2].plot(sub.groupby("hour")["load"].mean(), label=season, color=c)
axes[2].set_title("AEP weekday mean load by hour\nwinter vs summer", fontsize=10); axes[2].set_xlabel("hour ending"); axes[2].legend()
fig.tight_layout(); fig.savefig(FIG / "02_load_vs_temp.png", bbox_inches="tight")
bp = pd.DataFrame(bp_rows).set_index("zone")
bp.to_csv(TAB / "02_temperature_response.csv")
bp

# %% [markdown]
# * Both zones show the expected **U shape**. The straight-line correlation between load and temperature is
#   weak, because the two arms cancel, while the correlation with distance from the balance point is strong.
#   Linear models therefore need separate heating and cooling terms (`hdd`, `cdd`) rather than raw temperature.
# * The balance points (lowest load) are about **15.7 °C for AEP and 14.7 °C for PJME** in daily means, below the
#   18 °C (65 °F) degree-day convention. The model notebooks build `hdd` and `cdd` around **15 °C**.
# * Per degree, both zones respond about twice as strongly to heat as to cold: AEP +601 MW/°C hotter vs +288 MW/°C
#   colder, PJME +1,569 vs +609 MW/°C. Relative to size the response is similar (about 4-5% of mean load per °C of
#   heat and about 2% per °C of cold). The winter arm still produces large peaks, because winter days can be 30 °C
#   below the balance point while summer days rarely get 15 °C above it.
# * The **daily shape changes with the season**: winter weekdays have a morning and an evening peak, summer weekdays
#   a single broad afternoon peak. Models need hour-by-season interactions, either explicitly (Fourier products) or
#   learned (trees, neural networks).

# %% [markdown]
# ## 6. Holidays compared with ordinary days

# %%
d = train["AEP"]
dd = d.groupby("day").agg(load=("load", "mean"), holiday=("holiday", "max"), bridge=("bridge", "max"))
dd["dow"] = dd.index.dayofweek
# compare each holiday with the mean of the same weekday one week before and one week after
rows = []
for day in dd.index[dd["holiday"] | dd["bridge"]]:
    ref = dd["load"].reindex([day - pd.Timedelta("7D"), day + pd.Timedelta("7D")]).mean()
    rows.append({"day": day, "type": "holiday" if dd.at[day, "holiday"] else "bridge", "weekday": day.day_name(),
                 "load": dd.at[day, "load"], "ref": ref, "ratio": dd.at[day, "load"] / ref})
hol = pd.DataFrame(rows)
import holidays as _h
names = _h.US(years=range(2004, 2017), observed=True)
hol["name"] = [names.get(x.date(), "bridge day") for x in hol["day"]]
hol_tab = hol[hol.weekday.isin(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])].groupby("name")["ratio"] \
    .agg(["count", "mean"]).sort_values("mean")
hol_tab["mean"] = ((hol_tab["mean"] - 1) * 100).round(1)
hol_tab = hol_tab.rename(columns={"mean": "% vs same weekday ±1 week"})
hol_tab.to_csv(TAB / "02_holiday_effect.csv")

fig, ax = plt.subplots(figsize=(8, 3.2))
wk = d[(d.index.dayofweek < 5) & ~d["holiday"] & ~d["bridge"]].groupby("hour")["load"].mean()
we = d[d.index.dayofweek >= 5].groupby("hour")["load"].mean()
hh = d[d["holiday"] & (d.index.dayofweek < 5)].groupby("hour")["load"].mean()
for s_, lab in [(wk, "ordinary weekday"), (hh, "weekday holiday"), (we, "weekend")]:
    ax.plot(s_.index, s_.values, label=lab)
ax.set_title("AEP mean daily profile: weekday holidays look like weekends"); ax.set_xlabel("hour ending"); ax.set_ylabel("MW"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "02_holidays.png", bbox_inches="tight")
hol_tab

# %% [markdown]
# Weekday holidays such as Thanksgiving, Christmas, New Year's Day, Memorial Day, Independence Day and Labor Day run
# several percent below the same weekday a week either side, with a profile close to a weekend's. Columbus Day and
# Veterans Day barely move demand, because most businesses stay open. The bridge days (Black Friday, Christmas
# Eve, New Year's Eve) sit in between. Day-ahead models need a holiday flag, and the same-hour-last-week
# baseline will go wrong on every holiday and on the week after one.

# %% [markdown]
# ## 7. Anomalies: storm outages and extreme cold
# We use the MSTL residual over the full training period (fitted year by year to keep it cheap) and list the
# days with the largest negative and positive mean residuals.

# %%
z = "AEP"
y = train[z]["load"]
resid = []
for yr in range(2005, 2017):
    part = y.loc[f"{yr}-01-01":f"{yr}-12-31 23:00"]
    resid.append(MSTL(part, periods=(24, 168), stl_kwargs={"seasonal_deg": 0}).fit().resid)
resid = pd.concat(resid)
day_res = resid.groupby((resid.index - pd.Timedelta("1h")).normalize()).mean()
day_temp = train[z]["temp"].groupby((train[z].index - pd.Timedelta("1h")).normalize()).mean()
anom = pd.concat([day_res.nsmallest(6), day_res.nlargest(6)]).to_frame("mean residual MW")
anom["daily mean °C"] = day_temp.reindex(anom.index).round(1)
anom["weekday"] = anom.index.day_name()
anom.to_csv(TAB / "02_anomalies_aep.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
for ax, (a, b, title) in zip(axes, [("2012-06-24", "2012-07-10", "June 2012 derecho: outage after the storm of 29 June"),
                                    ("2017-12-22", "2018-01-12", "Cold spell at the start of the test period")]):
    src = data[z] if a.startswith("2017") else train[z]
    w = src.loc[a:b]
    ax.plot(w.index, w["load"], lw=1, label="load (MW)")
    ax2 = ax.twinx(); ax2.plot(w.index, w["temp"], color="crimson", lw=0.8, alpha=0.7); ax2.set_ylabel("°C", color="crimson")
    ax.set_title(title, fontsize=10); ax.set_ylabel("MW"); ax.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "02_anomalies.png", bbox_inches="tight")
anom

# %% [markdown]
# The largest residuals are mostly **weather and holidays**, which is what the calendar-only decomposition cannot
# explain: unusually warm January days (29-30 January 2013, about 14 °C) and holidays (New Year 2008, Christmas
# 2012, Independence Day 2016, Thanksgiving 2007) on the negative side, and cold snaps (December 2008, January 2009,
# the polar vortex of 7 January 2014 at −16 °C) and the July 2012 heat wave on the positive side. This is the
# variation that the temperature and holiday features should explain.
#
# The **derecho of 29 June 2012** is a different kind of event. On 30 June the daily mean load fell to about
# 12,900 MW at 27 °C, against about 18,100 MW the day before at similar temperatures, and it took several days to
# recover while hundreds of thousands of customers were without power. No calendar or weather model can predict an
# outage. It is a real event, so we keep it in the data.
#
# The **test period opens with a severe cold spell**: daily mean temperatures from −9 to −14 °C between 27 December
# 2017 and 6 January 2018, and the highest test-period load (22,759 MW on 3 January 2018). Extreme cold will
# therefore weigh heavily in the winter test errors.

# %% [markdown]
# ## What this means for the models
# | Finding | Consequence |
# |---|---|
# | Strong daily and weekly cycles, PACF spikes at 1-2 h and 24-25 h | same-hour-yesterday and same-hour-last-week baselines, seasonal AR errors, daily and weekly lag features |
# | Daily shape changes with season and weekday | Fourier interaction terms or learned interactions |
# | Level drifts slowly; ADF rejects a unit root | no differencing; take the level from recent lags |
# | U-shaped temperature response, balance point near 18 °C | `hdd`/`cdd` around 15 °C; trailing 24 h temperature for thermal inertia |
# | Holidays look like weekends | holiday and bridge flags; expect baseline errors on holidays |
# | Outages and extreme cold | large unavoidable errors in some origins; report the spread across origins, not just the mean |
