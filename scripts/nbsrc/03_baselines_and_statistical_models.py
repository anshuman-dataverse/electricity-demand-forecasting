# %% [markdown]
# # 03 · Evaluation harness, naive baselines, SARIMA and Prophet
# This notebook sets up the forecasting task that every later model follows, then fits the first three model
# families:
#
# 1. **Naive baselines**: last value, same hour yesterday, same hour last week, and a 7-day same-hour moving average.
# 2. **SARIMA with Fourier terms**: a regression on daily, weekly and yearly Fourier terms, holidays and (optionally)
#    temperature, with seasonal ARIMA errors.
# 3. **Prophet**, with holidays and (optionally) temperature as regressors.
#
# **The rolling-origin task.** Every day at midnight (origin *T*) a model forecasts the next 168 hours, *T*+1 h to
# *T*+168 h, using only data with timestamp ≤ *T*. Day-ahead accuracy is scored on hours 1-24 and week-ahead
# accuracy on hours 1-168. Models are tuned on the 2017 origins, then refit on data to the end of 2017 and run
# once on every test origin (1 January to 27 July 2018, the last origin whose full week is observed). Parameters
# stay fixed across test origins; only the information set grows.
#
# Each learned model runs **with and without temperature** so that we can measure what the weather adds. The
# temperatures are observed values, so results with temperature are an upper bound (see the report).

# %% [include common]

# %%
import logging
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

data = {z: load_zone(z) for z in ZONES}
orig = {z: split_origins(data[z]) for z in ZONES}
Y = {z: {s: target_matrix(data[z], o) for s, o in orig[z].items()} for z in ZONES}
SCALE = {z: mase_scale(data[z]) for z in ZONES}
for z in ZONES:
    print(f"{z}: {len(orig[z]['val'])} validation origins ({orig[z]['val'][0]:%Y-%m-%d} to {orig[z]['val'][-1]:%Y-%m-%d}), "
          f"{len(orig[z]['test'])} test origins ({orig[z]['test'][0]:%Y-%m-%d} to {orig[z]['test'][-1]:%Y-%m-%d}), "
          f"MASE scale = {SCALE[z]:,.0f} MW")

val_rows = []
def record_val(zone, model, P, note=""):
    m = horizon_metrics(Y[zone]["val"], P, SCALE[zone])
    val_rows.append({"zone": zone, "model": model, "note": note,
                     "day MAE": m["day"]["MAE"], "week MAE": m["week"]["MAE"], "week MAPE": m["week"]["MAPE"]})
    return m

# %% [markdown]
# ## 1. Naive baselines
# For an origin *T* and horizon *h*:
#
# | Baseline | Forecast for *T*+*h* |
# |---|---|
# | last value | y(*T*) |
# | same hour yesterday | y(*T* + *h* − 24·⌈*h*/24⌉): the most recent observed value at the same hour of day |
# | same hour last week | y(*T* + *h* − 168) |
# | 7-day moving average | mean of the same hour of day over the 7 days up to *T* |
#
# Same hour last week is the reference for MASE.

# %%
def naive_forecasts(df, origs):
    y = df["load"].to_numpy()
    pos = df.index.get_indexer(origs)[:, None]
    h = np.arange(1, H + 1)[None, :]
    out = {
        "naive_last": np.repeat(y[pos], H, axis=1),
        "naive_day": y[pos + h - 24 * np.ceil(h / 24).astype(int)],
        "naive_week": y[pos + h - 168],
    }
    hod = (h - 1) % 24 + 1                                    # hour of the day of the target, counted from T
    ma = np.zeros((len(origs), H))
    for k in range(7):
        ma += y[pos + hod - 24 - 24 * k]
    out["naive_ma7"] = ma / 7
    return out

for z in ZONES:
    for split in ("val", "test"):
        t0 = time.time()
        fc = naive_forecasts(data[z], orig[z][split])
        for name, P in fc.items():
            save_forecast(z, name, split, orig[z][split], P)
            if split == "val":
                record_val(z, name, P)
    for name in fc:
        log_timing(z, name, 0.0, (time.time() - t0) / len(fc))
pd.DataFrame(val_rows).round(1)

# %% [markdown]
# On the 2017 validation origins, same hour yesterday is the best baseline at day-ahead, because yesterday's level
# and weather are close to today's. At week-ahead the 7-day same-hour mean is best, because averaging smooths out
# one-off weather days, with same hour last week and same hour yesterday close behind. Last value is poor at every
# horizon, since it ignores the daily cycle.
#
# ## 2. SARIMA with Fourier terms (dynamic harmonic regression)
# A full SARIMA with 24-hour *and* 168-hour *and* yearly seasonal lags is not practical on hourly data, so we use
# the standard alternative. The deterministic cycles go into a regression on Fourier terms, and a seasonal ARIMA
# models what is left:
#
# load(t) = x(t)'β + η(t),  η ~ SARIMA(p,0,q)(P,0,Q)₂₄
#
# The regressors x(t):
#
# * daily (K=5), weekly (K=3) and yearly (K=3) Fourier pairs;
# * the daily terms interacted with a day-off flag (weekend or holiday) and with the first yearly pair, since the
#   daily shape changes between workdays and days off and between seasons (notebook 02);
# * holiday and bridge-day flags;
# * *with temperature*: `hdd`, `cdd`, their squares, the 24-hour trailing versions `hdd24`/`cdd24`, and `hdd`/`cdd`
#   interacted with the first two daily pairs (the hour of day at which heat or cold matters most).
#
# We estimate in two steps. β comes from ordinary least squares on the last four years of the fitting period.
# The SARIMA error model is then fitted by maximum likelihood on the last year of regression residuals. At each
# origin the fitted error model is run through the 28 days of residuals before *T* (Kalman filter, parameters
# fixed) and forecast 168 hours ahead. Its forecast is added to x'β for the target hours. Temperature enters only
# through x(t).

# %%
def fourier(phase, K, prefix):
    cols = {}
    for k in range(1, K + 1):
        cols[f"{prefix}_s{k}"] = np.sin(2 * np.pi * k * phase)
        cols[f"{prefix}_c{k}"] = np.cos(2 * np.pi * k * phase)
    return pd.DataFrame(cols)

def design(df, with_temp):
    hod = df.index.hour.to_numpy() / 24
    how = (df["dow"].to_numpy() * 24 + df.index.hour.to_numpy()) / 168
    doy = (df.index.dayofyear.to_numpy() - 1 + df.index.hour.to_numpy() / 24) / 365.25
    D, W, Yr = fourier(hod, 5, "d"), fourier(how, 3, "w"), fourier(doy, 3, "y")
    off = df["dayoff"].to_numpy().astype(float)
    parts = [D, W, Yr, D.mul(off, axis=0).add_suffix("_off")]
    for c in ("y_s1", "y_c1"):
        parts.append(D.iloc[:, :6].mul(Yr[c].to_numpy(), axis=0).add_suffix(f"_x{c}"))
    X = pd.concat(parts, axis=1)
    X["holiday"], X["bridge"] = df["holiday"].to_numpy().astype(float), df["bridge"].to_numpy().astype(float)
    if with_temp:
        for c in ("hdd", "cdd", "hdd24", "cdd24"):
            X[c] = df[c].to_numpy()
        X["hdd2"], X["cdd2"] = df["hdd"].to_numpy() ** 2, df["cdd"].to_numpy() ** 2
        for c in ("hdd", "cdd"):
            for f in ("d_s1", "d_c1", "d_s2", "d_c2"):
                X[f"{c}_x{f}"] = df[c].to_numpy() * D[f].to_numpy()
    X.insert(0, "const", 1.0)
    X.index = df.index
    return X

SARIMA_CANDIDATES = [((2, 0, 0), (1, 0, 1, 24)), ((2, 0, 1), (1, 0, 1, 24)), ((3, 0, 1), (2, 0, 0, 24))]
WINDOW = 28 * 24

def fit_sarima(df, fit_end, with_temp, order, sorder):
    X = design(df, with_temp)
    a = fit_end - pd.DateOffset(years=4)
    beta, *_ = np.linalg.lstsq(X.loc[a:fit_end].to_numpy(), df.loc[a:fit_end, "load"].to_numpy(), rcond=None)
    resid = df["load"] - X.to_numpy() @ beta
    r_fit = resid.loc[fit_end - pd.DateOffset(years=1):fit_end].to_numpy()
    res = SARIMAX(r_fit, order=order, seasonal_order=sorder, trend="n").fit(disp=False, maxiter=200)
    return {"X": X, "beta": beta, "resid": resid.to_numpy(), "res": res}

def forecast_sarima(df, model, origs):
    pos = df.index.get_indexer(origs)
    reg = model["X"].to_numpy() @ model["beta"]
    P = np.empty((len(origs), H))
    for i, p in enumerate(pos):
        r_hist = model["resid"][p - WINDOW + 1: p + 1]
        P[i] = reg[p + 1: p + 1 + H] + model["res"].apply(r_hist).forecast(H)
    return P

sarima_choice = {}
for z in ZONES:
    for with_temp in (True, False):
        name = "sarima_temp" if with_temp else "sarima_notemp"
        best = None
        for order, sorder in SARIMA_CANDIDATES:
            t0 = time.time()
            mdl = fit_sarima(data[z], TRAIN_END, with_temp, order, sorder)
            P = forecast_sarima(data[z], mdl, orig[z]["val"])
            m = record_val(z, name, P, note=f"{order}x{sorder}")
            print(f"{z} {name} {order}x{sorder}: val week MAE {m['week']['MAE']:,.0f}  ({time.time()-t0:.0f}s)")
            if best is None or m["week"]["MAE"] < best[0]:
                best = (m["week"]["MAE"], order, sorder, P)
        sarima_choice[(z, name)] = best[1:3]
        save_forecast(z, name, "val", orig[z]["val"], best[3], {"order": str(best[1]), "seasonal_order": str(best[2])})

# %% [markdown]
# The error model is chosen by validation week-ahead MAE. Now each chosen specification is refit on data to the
# end of 2017 (regression on 2014-2017, errors on 2017) and run on the test origins.

# %%
for z in ZONES:
    for with_temp in (True, False):
        name = "sarima_temp" if with_temp else "sarima_notemp"
        order, sorder = sarima_choice[(z, name)]
        t0 = time.time()
        mdl = fit_sarima(data[z], VAL_END, with_temp, order, sorder)
        t1 = time.time()
        P = forecast_sarima(data[z], mdl, orig[z]["test"])
        t2 = time.time()
        save_forecast(z, name, "test", orig[z]["test"], P, {"order": str(order), "seasonal_order": str(sorder)})
        log_timing(z, name, t1 - t0, t2 - t1, {"n_features": mdl["X"].shape[1]})
        print(f"{z} {name}: {order}x{sorder}, {mdl['X'].shape[1]} regressors, "
              f"AR/MA params {np.round(mdl['res'].params[:-1], 3).tolist()}")

# %% [markdown]
# ## 3. Prophet
# Prophet fits an additive model: a piecewise-linear trend, Fourier seasonalities and regressors. Our settings:
#
# * yearly seasonality with 10 Fourier pairs and weekly with 3;
# * two **conditional daily seasonalities** (workday and day off, 6 pairs each) in place of a single daily one;
# * holidays and bridge days as Prophet holiday events;
# * *with temperature*: `hdd`, `cdd`, `hdd24`, `cdd24` as extra regressors.
#
# Prophet does not use recent observations, so its forecast for a given hour is the same from every origin.
# What it does is learn the calendar and weather shape very well. It is fitted on the last four years of each
# fitting period (2013-2016 for validation, 2014-2017 for test). The one tuned setting is the trend flexibility
# (`changepoint_prior_scale`), chosen from {0.001, 0.01, 0.1} on validation. A stiff trend is expected to win,
# because without lags a flexible trend chases the last months of the fitting period.

# %%
def prophet_frame(df, a, b, with_temp):
    part = df.loc[a:b]
    f = pd.DataFrame({"ds": part.index, "y": part["load"].to_numpy(),
                      "workday": ~part["dayoff"].to_numpy(), "off": part["dayoff"].to_numpy()})
    if with_temp:
        for c in ("hdd", "cdd", "hdd24", "cdd24"):
            f[c] = part[c].to_numpy()
    return f

def prophet_holidays(df):
    d = df.assign(day=(df.index - pd.Timedelta("1h")).normalize())
    hol = pd.DataFrame({"holiday": "holiday", "ds": d.loc[d["holiday"], "day"].unique()})
    brg = pd.DataFrame({"holiday": "bridge", "ds": d.loc[d["bridge"], "day"].unique()})
    out = pd.concat([hol, brg])
    out["lower_window"], out["upper_window"] = 0, 0
    return out

def fit_prophet(df, fit_end, with_temp, cps):
    m = Prophet(changepoint_prior_scale=cps, yearly_seasonality=10, weekly_seasonality=3, daily_seasonality=False,
                holidays=prophet_holidays(df))
    m.add_seasonality("daily_workday", period=1, fourier_order=6, condition_name="workday")
    m.add_seasonality("daily_off", period=1, fourier_order=6, condition_name="off")
    if with_temp:
        for c in ("hdd", "cdd", "hdd24", "cdd24"):
            m.add_regressor(c)
    m.fit(prophet_frame(df, fit_end - pd.DateOffset(years=4), fit_end, with_temp))
    return m

def forecast_prophet(df, m, origs, with_temp):
    a, b = origs[0] + pd.Timedelta("1h"), origs[-1] + pd.Timedelta(hours=H)
    pred = m.predict(prophet_frame(df, a, b, with_temp).drop(columns="y")).set_index("ds")["yhat"]
    pred = pred.reindex(df.index).to_numpy()
    pos = df.index.get_indexer(origs)
    return pred[pos[:, None] + np.arange(1, H + 1)[None, :]]

prophet_choice = {}
for z in ZONES:
    for with_temp in (True, False):
        name = "prophet_temp" if with_temp else "prophet_notemp"
        best = None
        for cps in (0.001, 0.01, 0.1):
            t0 = time.time()
            m = fit_prophet(data[z], TRAIN_END, with_temp, cps)
            P = forecast_prophet(data[z], m, orig[z]["val"], with_temp)
            res = record_val(z, name, P, note=f"cps={cps}")
            print(f"{z} {name} cps={cps}: val week MAE {res['week']['MAE']:,.0f}  ({time.time()-t0:.0f}s)")
            if best is None or res["week"]["MAE"] < best[0]:
                best = (res["week"]["MAE"], cps, P)
        prophet_choice[(z, name)] = best[1]
        save_forecast(z, name, "val", orig[z]["val"], best[2], {"changepoint_prior_scale": best[1]})

for z in ZONES:
    for with_temp in (True, False):
        name = "prophet_temp" if with_temp else "prophet_notemp"
        t0 = time.time()
        m = fit_prophet(data[z], VAL_END, with_temp, prophet_choice[(z, name)])
        t1 = time.time()
        P = forecast_prophet(data[z], m, orig[z]["test"], with_temp)
        t2 = time.time()
        save_forecast(z, name, "test", orig[z]["test"], P, {"changepoint_prior_scale": prophet_choice[(z, name)]})
        log_timing(z, name, t1 - t0, t2 - t1)

# %% [markdown]
# ## 4. Validation summary
# All the choices above were made on 2017. The test forecasts are saved in `results/forecasts/` and are scored
# only in notebook 06.

# %%
val = pd.DataFrame(val_rows)
val.to_csv(TAB / "03_validation.csv", index=False)
val.round(1)

# %%
z = "AEP"
o = orig[z]["val"]
i = int(np.where(o == pd.Timestamp("2017-07-17"))[0][0])
fig, ax = plt.subplots(figsize=(11, 3.4))
t = o[i] + pd.to_timedelta(np.arange(1, H + 1), "h")
ax.plot(t, Y[z]["val"][i], color="black", lw=1.6, label="actual")
for name in ("naive_week", "sarima_temp", "prophet_temp"):
    _, P, _ = load_forecast(z, name, "val")
    ax.plot(t, P[i], lw=1, label=name)
ax.set_title("AEP, validation origin 17 July 2017: one week-ahead forecast"); ax.set_ylabel("MW"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "03_example_week.png", bbox_inches="tight")
