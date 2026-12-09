# %% [markdown]
# # 06 · Evaluation on the 2018 test origins
# Every model was tuned on 2017 and refit on data to the end of 2017 (notebooks 03-05). Here the saved test
# forecasts are scored, once, under one procedure:
#
# 1. headline metrics at day-ahead (h 1-24) and week-ahead (h 1-168): MAE, RMSE, MAPE, sMAPE and MASE
#    (relative to the in-sample same-hour-last-week forecast, so that scores compare across zones);
# 2. error by forecast hour;
# 3. error by season, by on-peak vs off-peak hours, and on holidays;
# 4. stability: the spread of errors across forecast origins and, for the neural networks, across seeds;
# 5. Diebold-Mariano tests between the leading models;
# 6. what temperature adds to each model;
# 7. training and prediction time against accuracy;
# 8. the second-zone check on PJM East.
#
# Neural networks have 3 seeds on AEP and 1 on PJME. Their headline metrics are the **mean over seeds** of each
# seed's metric (the networks are not averaged into an ensemble), and their significance tests use seed 0.
# If the deep-learning forecasts from Colab are not yet in `results/forecasts/`, those models are skipped.

# %% [include common]

# %%
import re
import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

FAMILY = {"naive_last": "naive", "naive_day": "naive", "naive_week": "naive", "naive_ma7": "naive",
          "sarima": "SARIMA", "prophet": "Prophet", "lgbm": "LightGBM", "lstm": "LSTM", "gru": "GRU", "tcn": "TCN",
          "patchtst": "Patch Transformer"}
LABEL = {"naive_last": "Naive: last value", "naive_day": "Naive: same hour yesterday",
         "naive_week": "Naive: same hour last week", "naive_ma7": "Naive: 7-day same-hour mean"}
ORDER = ["naive_last", "naive_day", "naive_week", "naive_ma7", "sarima", "prophet", "lgbm", "lstm", "gru", "tcn", "patchtst"]

def label(m):
    if m in LABEL:
        return LABEL[m]
    base, t = m.rsplit("_", 1)
    return f"{FAMILY[base]} ({'with' if t == 'temp' else 'no'} temp.)"

def load_test(zone):
    """{model: list of (n_origins x 168) forecast arrays, one per seed}."""
    out = {}
    for f in sorted((FC_DIR / zone).glob("*__test.npz")):
        name = f.name.replace("__test.npz", "")
        base = re.sub(r"_seed\d+$", "", name)
        o, P, _ = load_forecast(zone, name, "test")
        out.setdefault(base, []).append(P)
    key = lambda m: (ORDER.index(m.rsplit("_", 1)[0] if not m.startswith("naive") else m), m.endswith("notemp"))
    return dict(sorted(out.items(), key=lambda kv: key(kv[0])))

data = {z: load_zone(z) for z in ZONES}
orig = {z: split_origins(data[z])["test"] for z in ZONES}
Y = {z: target_matrix(data[z], orig[z]) for z in ZONES}
SCALE = {z: mase_scale(data[z]) for z in ZONES}
FC = {z: load_test(z) for z in ZONES}
for z in ZONES:
    o_check, _, _ = load_forecast(z, "naive_week", "test")
    assert (o_check == orig[z]).all()
    print(z, f"{len(orig[z])} test origins;", "models:", {m: len(v) for m, v in FC[z].items()})
HAS_DL = any(m.split("_")[0] in ("lstm", "gru", "tcn", "patchtst") for m in FC["AEP"])

# %% [markdown]
# ## 1. Headline metrics

# %%
def table(zone):
    rows = []
    for m, Ps in FC[zone].items():
        per_seed = [horizon_metrics(Y[zone], P, SCALE[zone]) for P in Ps]
        row = {"model": label(m), "key": m, "seeds": len(Ps)}
        for hz in ("day", "week"):
            for k in ("MAE", "RMSE", "MAPE", "sMAPE", "MASE"):
                row[f"{hz} {k}"] = np.mean([s[hz][k] for s in per_seed])
            row[f"{hz} MAE sd(seeds)"] = np.std([s[hz]["MAE"] for s in per_seed], ddof=1) if len(Ps) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

main = {z: table(z) for z in ZONES}
for z in ZONES:
    main[z].to_csv(TAB / f"06_test_metrics_{z}.csv", index=False)
show = ["model", "day MAE", "day RMSE", "day MAPE", "day MASE", "week MAE", "week RMSE", "week MAPE", "week sMAPE", "week MASE"]
main["AEP"][show].round(3).set_index("model")

# %%
best = {}
for z in ZONES:
    t = main[z]
    best[z] = {hz: t.loc[t[f"{hz} MAE"].idxmin(), "key"] for hz in ("day", "week")}
    print(f"{z}: best day-ahead = {label(best[z]['day'])} ({t[f'day MAE'].min():,.0f} MW, "
          f"MAPE {t.loc[t['day MAE'].idxmin(), 'day MAPE']:.2f}%); best week-ahead = {label(best[z]['week'])} "
          f"({t['week MAE'].min():,.0f} MW, MAPE {t.loc[t['week MAE'].idxmin(), 'week MAPE']:.2f}%)")

# %% [markdown]
# ## 2. Error by forecast hour
# MAE at each of the 168 horizons, for the strongest baseline and each family's with-temperature model.

# %%
def mae_by_h(zone, m):
    return np.mean([np.abs(P - Y[zone]).mean(0) for P in FC[zone][m]], axis=0)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=False)
for ax, z in zip(axes, ZONES):
    for m in FC[z]:
        if m in ("naive_day", "naive_week") or m.endswith("_temp"):
            ax.plot(np.arange(1, H + 1), mae_by_h(z, m), label=label(m), lw=1.4 if "naive" not in m else 1,
                    ls="--" if "naive" in m else "-")
    ax.axvline(24, color="grey", lw=0.6)
    ax.set_title(f"{z}: test MAE by forecast hour"); ax.set_xlabel("hours ahead"); ax.set_ylabel("MAE (MW)")
    ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168])
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "06_mae_by_horizon.png", bbox_inches="tight")

hb = pd.DataFrame({label(m): [mae_by_h("AEP", m)[a:b].mean() for a, b in [(0, 6), (6, 24), (24, 48), (48, 96), (96, 168)]]
                   for m in FC["AEP"]}, index=["h 1-6", "h 7-24", "h 25-48", "h 49-96", "h 97-168"]).T
hb.to_csv(TAB / "06_mae_by_horizon_band_AEP.csv")
hb.round(0)

# %% [markdown]
# ## 3. Errors by season, peak hours and holidays
# Seasons follow the target hour: winter = January-February, spring = March-May, summer = June-August (the test
# period ends on 3 August). On-peak is PJM's definition: weekday hours ending 08:00-23:00 that are not holidays.

# %%
def target_attr(zone):
    df = data[zone]
    pos = df.index.get_indexer(orig[zone])[:, None] + np.arange(1, H + 1)[None, :]
    month = df.index.month.to_numpy()[pos]
    season = np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5])], ["winter", "spring"], "summer")
    hour = df.index.hour.to_numpy()[pos]
    peak = (~df["dayoff"].to_numpy()[pos]) & (hour >= 8) & (hour <= 23)
    hol = (df["holiday"] | df["bridge"]).to_numpy()[pos]
    return season, peak, hol

rows = []
for z in ZONES:
    season, peak, hol = target_attr(z)
    for m, Ps in FC[z].items():
        e = np.mean([np.abs(P - Y[z]) for P in Ps], axis=0)
        ape = np.mean([np.abs(P - Y[z]) / Y[z] * 100 for P in Ps], axis=0)
        r = {"zone": z, "model": label(m)}
        for s in ("winter", "spring", "summer"):
            r[f"{s} MAE"] = e[season == s].mean()
        r["on-peak MAE"], r["off-peak MAE"] = e[peak].mean(), e[~peak].mean()
        r["holiday MAPE"], r["other-day MAPE"] = ape[hol].mean(), ape[~hol].mean()
        rows.append(r)
seg = pd.DataFrame(rows)
seg.to_csv(TAB / "06_segments.csv", index=False)
seg[seg.zone == "AEP"].drop(columns="zone").set_index("model").round(1)

# %% [markdown]
# ## 4. Stability across origins and seeds
# Each origin gets its own week-ahead MAE. The distribution shows whether a model is consistently good or good on
# average but with bad weeks.

# %%
def per_origin(zone, m, hz="week"):
    cut = 24 if hz == "day" else H
    return np.mean([np.abs(P[:, :cut] - Y[zone][:, :cut]).mean(1) for P in FC[zone][m]], axis=0)

z = "AEP"
models = [m for m in FC[z] if m in ("naive_day", "naive_week") or m.endswith("_temp")]
po = pd.DataFrame({label(m): per_origin(z, m) for m in models}, index=orig[z])
spread = po.describe(percentiles=[0.1, 0.5, 0.9]).T[["mean", "std", "10%", "50%", "90%", "max"]]
spread["worst origin"] = po.idxmax().dt.strftime("%Y-%m-%d")
spread.to_csv(TAB / "06_origin_spread_AEP.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
axes[0].boxplot(po.values, orientation="horizontal", tick_labels=po.columns, showfliers=True, flierprops={"markersize": 2})
axes[0].set_xlabel("week-ahead MAE per origin (MW)"); axes[0].set_title("AEP: spread across 208 test origins")
axes[0].tick_params(axis="y", labelsize=7)
for c in po.columns:
    axes[1].plot(po.index, po[c].rolling(7, center=True).mean(), lw=1, label=c)
axes[1].set_title("AEP week-ahead MAE by origin (7-day rolling mean)"); axes[1].set_ylabel("MW")
axes[1].legend(fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "06_origin_spread.png", bbox_inches="tight")
spread.round(0)

# %%
if HAS_DL:
    seed_rows = []
    for m, Ps in FC["AEP"].items():
        if len(Ps) > 1:
            maes = [horizon_metrics(Y["AEP"], P, SCALE["AEP"]) for P in Ps]
            seed_rows.append({"model": label(m), "seeds": len(Ps),
                              "day MAE mean": np.mean([s["day"]["MAE"] for s in maes]),
                              "day MAE sd": np.std([s["day"]["MAE"] for s in maes], ddof=1),
                              "week MAE mean": np.mean([s["week"]["MAE"] for s in maes]),
                              "week MAE sd": np.std([s["week"]["MAE"] for s in maes], ddof=1),
                              "week MAE min": np.min([s["week"]["MAE"] for s in maes]),
                              "week MAE max": np.max([s["week"]["MAE"] for s in maes])})
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(TAB / "06_seed_spread_AEP.csv", index=False)
    display(seeds.round(1))
else:
    print("deep-learning forecasts not available yet")

# %% [markdown]
# ## 5. Diebold-Mariano tests
# The loss for each origin is that origin's mean absolute error (over hours 1-24 or 1-168). Week-ahead windows
# from consecutive origins overlap by 6 days, so the loss differences are autocorrelated. We use a Newey-West
# variance with 6 lags for week-ahead and 1 lag for day-ahead, plus the Harvey-Leybourne-Newbold small-sample
# correction, and compare against a t distribution with n − 1 degrees of freedom. A negative statistic means the
# first model has the smaller loss.

# %%
def dm_test(l1, l2, lag):
    d = l1 - l2
    n = len(d)
    dc = d - d.mean()
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(var / n)
    h = lag + 1
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return stat, p

def first_seed(zone, m, hz):
    cut = 24 if hz == "day" else H
    return np.abs(FC[zone][m][0][:, :cut] - Y[zone][:, :cut]).mean(1)

dm_rows = []
for z in ZONES:
    for hz, lag in (("day", 1), ("week", 6)):
        t = main[z].sort_values(f"{hz} MAE")
        top = t["key"].tolist()
        leader = top[0]
        # leader against the next four models, LightGBM against SARIMA, and each family's with- vs without-temperature version
        pairs = [(leader, m) for m in top[1:5]]
        pairs += [("lgbm_temp", "sarima_temp")]           # the best tree model against the best statistical one
        pairs +=[(f"{f}_temp", f"{f}_notemp") for f in ("sarima", "prophet", "lgbm", "lstm", "gru", "tcn", "patchtst")
                  if f"{f}_temp" in FC[z] and f"{f}_notemp" in FC[z]]
        seen = set()
        pairs = [pr for pr in pairs if not (frozenset(pr) in seen or seen.add(frozenset(pr)))]
        for a, b in pairs:
            s, p = dm_test(first_seed(z, a, hz), first_seed(z, b, hz), lag)
            dm_rows.append({"zone": z, "horizon": hz, "model A": label(a), "model B": label(b),
                            "MAE A": first_seed(z, a, hz).mean(), "MAE B": first_seed(z, b, hz).mean(),
                            "DM stat": s, "p-value": p})
dm = pd.DataFrame(dm_rows)
dm.to_csv(TAB / "06_diebold_mariano.csv", index=False)
dm[dm.zone == "AEP"].drop(columns="zone").round(4)

# %% [markdown]
# ## 6. What temperature adds

# %%
rows = []
for z in ZONES:
    t = main[z].set_index("key")
    for f in ("sarima", "prophet", "lgbm", "lstm", "gru", "tcn", "patchtst"):
        if f"{f}_temp" in t.index and f"{f}_notemp" in t.index:
            r = {"zone": z, "family": FAMILY[f]}
            for hz in ("day", "week"):
                w, wo = t.at[f"{f}_temp", f"{hz} MAE"], t.at[f"{f}_notemp", f"{hz} MAE"]
                r[f"{hz} MAE no temp"], r[f"{hz} MAE with temp"] = wo, w
                r[f"{hz} change %"] = 100 * (w - wo) / wo
            rows.append(r)
temp_gain = pd.DataFrame(rows)
temp_gain.to_csv(TAB / "06_temperature_effect.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 3.4))
tg = temp_gain[temp_gain.zone == "AEP"].set_index("family")[["day change %", "week change %"]]
tg.plot(kind="barh", ax=ax)
ax.axvline(0, color="black", lw=0.6); ax.set_xlabel("% change in test MAE from adding temperature (negative = better)")
ax.set_title("AEP: effect of observed temperature, by model family")
fig.tight_layout(); fig.savefig(FIG / "06_temperature_effect.png", bbox_inches="tight")
temp_gain.round(1)

# %% [markdown]
# ## 7. Accuracy against cost
# Fit time is the final refit (data to 2017), and prediction time covers all test origins. LightGBM, SARIMA and
# Prophet ran on a laptop CPU (Apple M-series), the networks on a Colab GPU, so the times are indicative only.
# For the networks the fit time is averaged over seeds.

# %%
tim = pd.read_csv(TAB / "timings.csv")
if (TAB / "05_timings.csv").exists():
    dl = pd.read_csv(TAB / "05_timings.csv")
    dl["model"] = dl["model"].str.replace(r"_seed\d+$", "", regex=True)
    dl = dl.groupby(["zone", "model"], as_index=False)[["fit_seconds", "predict_seconds"]].mean()
    tim = pd.concat([tim, dl], ignore_index=True)
cost = main["AEP"][["key", "model", "day MAE", "week MAE"]].merge(
    tim[tim.zone == "AEP"][["model", "fit_seconds", "predict_seconds"]].rename(columns={"model": "key"}), on="key", how="left")
cost.to_csv(TAB / "06_cost_vs_accuracy_AEP.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4))
c = cost.dropna(subset=["fit_seconds"])
x = c["fit_seconds"].clip(lower=0.01)
ax.scatter(x, c["week MAE"])
for _, r in c.iterrows():
    ax.annotate(r["model"], (max(r["fit_seconds"], 0.01), r["week MAE"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("fit time (s, log scale)"); ax.set_ylabel("week-ahead MAE (MW)")
ax.set_title("AEP: accuracy against training cost")
fig.tight_layout(); fig.savefig(FIG / "06_cost_vs_accuracy.png", bbox_inches="tight")
cost.drop(columns="key").round(1)

# %% [markdown]
# ## 8. Second zone: PJM East
# MASE divides by each zone's own in-sample same-hour-last-week error, so values are comparable across zones even
# though PJME is about twice AEP's size.

# %%
both = main["AEP"][["key", "model", "day MASE", "week MASE", "week MAPE"]].merge(
    main["PJME"][["key", "day MASE", "week MASE", "week MAPE"]], on="key", suffixes=(" AEP", " PJME"))
both["rank AEP (week)"] = both["week MASE AEP"].rank().astype(int)
both["rank PJME (week)"] = both["week MASE PJME"].rank().astype(int)
both.to_csv(TAB / "06_zone_comparison.csv", index=False)
print("Spearman rank correlation of week-ahead MASE across zones:",
      round(stats.spearmanr(both["week MASE AEP"], both["week MASE PJME"])[0], 3))
both.drop(columns="key").round(3)

# %% [markdown]
# ## 9. Two example weeks
# The first test origin (1 January 2018, in the middle of the cold spell) and a summer origin.

# %%
z = "AEP"
fig, axes = plt.subplots(2, 1, figsize=(11, 6.5))
for ax, day in zip(axes, ["2018-01-01", "2018-07-02"]):
    i = int(np.where(orig[z] == pd.Timestamp(day))[0][0])
    t = orig[z][i] + pd.to_timedelta(np.arange(1, H + 1), "h")
    ax.plot(t, Y[z][i], color="black", lw=1.8, label="actual")
    for m in ["naive_week", best[z]["day"], best[z]["week"], "sarima_temp", "prophet_temp"]:
        if m in FC[z]:
            ax.plot(t, FC[z][m][0][i], lw=1, label=label(m))
    ax.set_title(f"AEP, origin {day}"); ax.set_ylabel("MW")
    handles, labels_ = ax.get_legend_handles_labels()
    uniq = dict(zip(labels_, handles)); ax.legend(uniq.values(), uniq.keys(), fontsize=7, ncol=3)
fig.tight_layout(); fig.savefig(FIG / "06_example_weeks.png", bbox_inches="tight")

# %% [markdown]
# ## 10. Did validation pick the right models?
# Validation and test week-ahead MAE side by side, to check that the 2017 ranking carried over to 2018.

# %%
rows = []
for z in ZONES:
    oval = split_origins(data[z])["val"]
    Yv = target_matrix(data[z], oval)
    for m in FC[z]:
        f = FC_DIR / z / f"{m}__val.npz"
        if f.exists():
            _, Pv, _ = load_forecast(z, m, "val")
            rows.append({"zone": z, "model": label(m), "val week MAE": np.abs(Pv - Yv).mean(),
                         "test week MAE": main[z].set_index("key").at[m, "week MAE"]})
vt = pd.DataFrame(rows)
vt["val rank"] = vt.groupby("zone")["val week MAE"].rank().astype(int)
vt["test rank"] = vt.groupby("zone")["test week MAE"].rank().astype(int)
vt.to_csv(TAB / "06_val_vs_test.csv", index=False)
vt[vt.zone == "AEP"].drop(columns="zone").round(0)
