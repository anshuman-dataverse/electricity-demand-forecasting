# %% [markdown]
# # 04 · Gradient boosting (LightGBM)
# One LightGBM model per zone forecasts all 168 horizons. Each training row is an (origin *T*, horizon *h*) pair,
# and the target is the load at *T*+*h*. Horizon is a feature, so one model learns how much weight to give recent
# values at short horizons and how much to give calendar and weather at long ones. This is the *direct*
# multi-horizon strategy. Unlike a recursive model, it never feeds its own forecasts back in.
#
# **Features** (all built from data at or before *T*, except calendar and temperature at the target hour):
#
# | Group | Features |
# |---|---|
# | horizon | `h` |
# | calendar of the target hour | hour of day, weekday, month, day of year, day off, holiday, bridge day |
# | seasonal lags | most recent same hour of day (`lag_day`), same hour 1 and 2 weeks back (`lag_week`, `lag_week2`), 7-day same-hour mean (`ma7`) |
# | recent level at *T* | y(*T*), y(*T*−24), mean / std / min / max of the last 24 h, mean of the last 168 h |
# | temperature (*with-temperature model only*) | temperature, `temp_24h`, `hdd`, `cdd` at the target hour; temperature at the `lag_day` and `lag_week` hours and the differences from them; temperature at *T* |
#
# The temperature-difference features let the model adjust last week's load for a change in the weather, which a
# naive forecast cannot do.

# %% [include common]

# %%
import lightgbm as lgb
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
N_THREADS = 8

data = {z: load_zone(z) for z in ZONES}
orig = {z: split_origins(data[z]) for z in ZONES}
Y = {z: {s: target_matrix(data[z], o) for s, o in orig[z].items()} for z in ZONES}
SCALE = {z: mase_scale(data[z]) for z in ZONES}

def train_origins(df, end):
    """Midnight origins from 15 days after the series start whose 168 targets end by `end`."""
    first = (df.index[0] + pd.Timedelta("15D")).normalize()
    return origins(df, first, end)

BASE = ["h", "hour", "dow", "month", "doy", "dayoff", "holiday", "bridge",
        "lag_day", "lag_week", "lag_week2", "ma7", "y_T", "y_T24", "mean24", "std24", "min24", "max24", "mean168"]
TEMP = ["temp", "temp_24h", "hdd", "cdd", "temp_lagday", "dtemp_day", "temp_lagweek", "dtemp_week", "temp_T"]

def build_rows(df, origs):
    y = df["load"].to_numpy()
    tmp, t24 = df["temp"].to_numpy(), df["temp_24h"].to_numpy()
    hdd, cdd = df["hdd"].to_numpy(), df["cdd"].to_numpy()
    p = np.repeat(df.index.get_indexer(origs), H)
    h = np.tile(np.arange(1, H + 1), len(origs))
    q = p + h
    qd = q - 24 * np.ceil(h / 24).astype(int)
    # rolling statistics at each origin
    s = pd.Series(y)
    r24, r168 = s.rolling(24), s.rolling(168)
    mean24, std24, min24, max24 = (r24.mean().to_numpy(), r24.std().to_numpy(), r24.min().to_numpy(), r24.max().to_numpy())
    mean168 = r168.mean().to_numpy()
    hod = (h - 1) % 24 + 1
    ma7 = np.mean([y[p + hod - 24 - 24 * k] for k in range(7)], axis=0)
    idx = df.index
    day = (idx - pd.Timedelta("1h")).normalize()
    X = pd.DataFrame({
        "h": h, "hour": idx.hour.to_numpy()[q], "dow": df["dow"].to_numpy()[q], "month": day.month.to_numpy()[q],
        "doy": day.dayofyear.to_numpy()[q], "dayoff": df["dayoff"].to_numpy()[q].astype(int),
        "holiday": df["holiday"].to_numpy()[q].astype(int), "bridge": df["bridge"].to_numpy()[q].astype(int),
        "lag_day": y[qd], "lag_week": y[q - 168], "lag_week2": y[q - 336], "ma7": ma7,
        "y_T": y[p], "y_T24": y[p - 24], "mean24": mean24[p], "std24": std24[p], "min24": min24[p],
        "max24": max24[p], "mean168": mean168[p],
        "temp": tmp[q], "temp_24h": t24[q], "hdd": hdd[q], "cdd": cdd[q],
        "temp_lagday": tmp[qd], "dtemp_day": tmp[q] - tmp[qd],
        "temp_lagweek": tmp[q - 168], "dtemp_week": tmp[q] - tmp[q - 168], "temp_T": tmp[p],
    })
    return X, y[q]

rows = {}
for z in ZONES:
    df = data[z]
    rows[z] = {
        "train": build_rows(df, train_origins(df, TRAIN_END + pd.Timedelta("1h"))),
        "trainval": build_rows(df, train_origins(df, VAL_END + pd.Timedelta("1h"))),
        "val": build_rows(df, orig[z]["val"]),
        "test": build_rows(df, orig[z]["test"]),
    }
    print(z, {k: v[0].shape for k, v in rows[z].items()})

# %% [markdown]
# **Leakage checks.** For every row the lag features must come from at or before the origin, and the targets
# must be exactly the values that the evaluation harness scores.

# %%
for z in ZONES:
    df = data[z]
    Xv, yv = rows[z]["val"]
    assert np.allclose(yv.reshape(-1, H), Y[z]["val"])                  # same targets as the harness
    # lag_day must equal the same-hour-yesterday baseline, lag_week the same-hour-last-week baseline
    _, Pd, _ = load_forecast(z, "naive_day", "val")
    _, Pw, _ = load_forecast(z, "naive_week", "val")
    assert np.allclose(Xv["lag_day"].to_numpy().reshape(-1, H), Pd)
    assert np.allclose(Xv["lag_week"].to_numpy().reshape(-1, H), Pw)
    # recompute y_T and mean24 independently from the index
    o = orig[z]["val"][5]
    r = Xv.iloc[5 * H]
    assert r["y_T"] == df.at[o, "load"]
    assert np.isclose(r["mean24"], df.loc[o - pd.Timedelta("23h"):o, "load"].mean())
print("leakage checks passed")

# %% [markdown]
# ## Tuning on 2017
# A small random search (8 settings) over tree size, regularisation and the loss (L2 or L1), with a learning rate
# of 0.05 and early stopping on the 2017 validation rows (patience 100 rounds). The search is run separately for
# each zone and each feature set. The best setting by validation week-ahead MAE is then refit on all origins to the
# end of 2017, using 10% more rounds than its early-stopping point to allow for the extra year of data.

# %%
rng = np.random.default_rng(7)
SPACE = {"num_leaves": [31, 63, 127, 255], "min_child_samples": [20, 100, 400], "feature_fraction": [0.6, 0.8, 1.0],
         "bagging_fraction": [0.7, 1.0], "lambda_l2": [0.0, 1.0, 10.0], "objective": ["l2", "l1"]}
CONFIGS = [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(8)]

def params(cfg, seed=0):
    return {**cfg, "learning_rate": 0.05, "bagging_freq": 1, "metric": "l1", "verbose": -1,
            "num_threads": N_THREADS, "seed": seed}

search, best_cfg = [], {}
for z in ZONES:
    for with_temp in (True, False):
        name = "lgbm_temp" if with_temp else "lgbm_notemp"
        feats = BASE + (TEMP if with_temp else [])
        (Xt, yt), (Xv, yv) = rows[z]["train"], rows[z]["val"]
        dtr = lgb.Dataset(Xt[feats], yt, categorical_feature=["dow"], free_raw_data=False,
                          params={"feature_pre_filter": False})
        dva = lgb.Dataset(Xv[feats], yv, reference=dtr)
        best = None
        for j, cfg in enumerate(CONFIGS):
            t0 = time.time()
            b = lgb.train(params(cfg), dtr, num_boost_round=4000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            P = b.predict(Xv[feats], num_iteration=b.best_iteration).reshape(-1, H)
            m = horizon_metrics(Y[z]["val"], P, SCALE[z])
            search.append({"zone": z, "model": name, "config": j, **cfg, "rounds": b.best_iteration,
                           "val day MAE": m["day"]["MAE"], "val week MAE": m["week"]["MAE"],
                           "seconds": round(time.time() - t0, 1)})
            if best is None or m["week"]["MAE"] < best[0]:
                best = (m["week"]["MAE"], cfg, b.best_iteration, P)
        best_cfg[(z, name)] = (best[1], best[2])
        save_forecast(z, name, "val", orig[z]["val"], best[3], {**best[1], "rounds": best[2]})
        print(f"{z} {name}: best val week MAE {best[0]:,.0f} with {best[1]} at {best[2]} rounds")
search = pd.DataFrame(search)
search.to_csv(TAB / "04_lgbm_search.csv", index=False)
search.sort_values(["zone", "model", "val week MAE"]).groupby(["zone", "model"]).head(3).round(1)

# %% [markdown]
# ## Refit to the end of 2017 and forecast the test origins

# %%
importances = []
for z in ZONES:
    for with_temp in (True, False):
        name = "lgbm_temp" if with_temp else "lgbm_notemp"
        feats = BASE + (TEMP if with_temp else [])
        cfg, rounds = best_cfg[(z, name)]
        Xa, ya = rows[z]["trainval"]
        t0 = time.time()
        b = lgb.train(params(cfg), lgb.Dataset(Xa[feats], ya, categorical_feature=["dow"]),
                      num_boost_round=int(rounds * 1.1))
        t1 = time.time()
        P = b.predict(rows[z]["test"][0][feats]).reshape(-1, H)
        t2 = time.time()
        save_forecast(z, name, "test", orig[z]["test"], P, {**cfg, "rounds": int(rounds * 1.1)})
        log_timing(z, name, t1 - t0, t2 - t1, {"n_features": len(feats), "train_rows": len(ya)})
        gain = b.feature_importance("gain")
        importances += [{"zone": z, "model": name, "feature": f, "gain_share": g / gain.sum()} for f, g in zip(feats, gain)]
imp = pd.DataFrame(importances)
imp.to_csv(TAB / "04_lgbm_importance.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, z in zip(axes, ZONES):
    s = imp[(imp.zone == z) & (imp.model == "lgbm_temp")].sort_values("gain_share").tail(15)
    ax.barh(s["feature"], s["gain_share"])
    ax.set_title(f"{z} LightGBM (with temperature): top features by gain share")
fig.tight_layout(); fig.savefig(FIG / "04_lgbm_importance.png", bbox_inches="tight")
imp[imp.model == "lgbm_temp"].pivot(index="feature", columns="zone", values="gain_share").sort_values("AEP", ascending=False).round(3).head(12)

# %% [markdown]
# ## How the horizon changes what the model relies on
# SHAP-style contributions (LightGBM `pred_contrib`) on the 2017 validation rows of the AEP with-temperature
# model, averaged in absolute value by horizon band. The table and chart are read in the note below them.

# %%
z, name = "AEP", "lgbm_temp"
feats = BASE + TEMP
cfg, rounds = best_cfg[(z, name)]
b = lgb.train(params(cfg), lgb.Dataset(rows[z]["train"][0][feats], rows[z]["train"][1], categorical_feature=["dow"]),
              num_boost_round=rounds)
Xv = rows[z]["val"][0][feats]
sub = Xv.sample(60000, random_state=0)
contrib = pd.DataFrame(b.predict(sub, pred_contrib=True)[:, :-1], columns=feats, index=sub.index).abs()
contrib["h_bin"] = pd.cut(sub["h"], [0, 6, 24, 48, 96, 168], labels=["1-6", "7-24", "25-48", "49-96", "97-168"])
groups = {"recent level": ["y_T", "y_T24", "mean24", "std24", "min24", "max24", "mean168"],
          "seasonal lags": ["lag_day", "lag_week", "lag_week2", "ma7"],
          "calendar": ["h", "hour", "dow", "month", "doy", "dayoff", "holiday", "bridge"],
          "temperature": TEMP}
by_h = pd.DataFrame({g: contrib[c].sum(axis=1).groupby(contrib["h_bin"], observed=True).mean()
                     for g, c in groups.items()})
by_h = by_h.div(by_h.sum(axis=1), axis=0)
by_h.to_csv(TAB / "04_contrib_by_horizon.csv")
ax = by_h.plot(kind="bar", stacked=True, figsize=(8, 3.5), rot=0)
ax.set_ylabel("share of mean |contribution|"); ax.set_xlabel("horizon (hours)")
ax.set_title("AEP LightGBM: what the forecast relies on, by horizon"); ax.legend(fontsize=8, bbox_to_anchor=(1, 1))
plt.tight_layout(); plt.savefig(FIG / "04_contrib_by_horizon.png", bbox_inches="tight")
by_h.round(3)

# %% [markdown]
# **Reading the result.** The seasonal lags carry the most weight at every horizon, and most of all at hours 1-6
# (42%). In that band `lag_day` is the last few observed hours, so it doubles as the most recent level. From hour 7
# on the shares settle: about 30% seasonal lags, 30% temperature, 23% calendar and 15% recent level. Temperature
# gains weight after the first few hours because the forecast can no longer lean on the last observation, while
# the explicit recent-level features stay at a modest, nearly constant share. The model's accuracy at long horizons
# therefore rests on the weather and calendar inputs, which is why removing temperature costs so much (notebook 06).
#
# The best AEP with-temperature setting stopped at 3,937 of the 4,000 allowed rounds. It was still improving
# slightly, so a longer run might gain a little; the other settings stopped well before the limit.
