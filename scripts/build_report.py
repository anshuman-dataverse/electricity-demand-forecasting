"""Build reports/Group2_Project2_Final_Report.docx from results/ (tables and figures).

usage: python scripts/build_report.py [project_root]
PDF:   soffice --headless --convert-to pdf --outdir reports reports/Group2_Project2_Final_Report.docx
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
TAB, FIG, OUT = ROOT / "results/tables", ROOT / "results/figures", ROOT / "reports"
OUT.mkdir(exist_ok=True)
T = lambda n: pd.read_csv(TAB / n)

m_aep, m_pjm = T("06_test_metrics_AEP.csv"), T("06_test_metrics_PJME.csv")
DL_FAMS = ["lstm", "gru", "tcn", "patchtst"]
HAS_DL = any(k.split("_")[0] in DL_FAMS for k in m_aep["key"])
seg, spread, dm = T("06_segments.csv"), T("06_origin_spread_AEP.csv"), T("06_diebold_mariano.csv")
tgain, cost, zc, vt = T("06_temperature_effect.csv"), T("06_cost_vs_accuracy_AEP.csv"), T("06_zone_comparison.csv"), T("06_val_vs_test.csv")
hb = pd.read_csv(TAB / "06_mae_by_horizon_band_AEP.csv", index_col=0)
quality, split = pd.read_csv(TAB / "01_raw_quality.csv"), T("01_split_summary.csv")
tresp, hol, stat = T("02_temperature_response.csv"), T("02_holiday_effect.csv"), T("02_stationarity.csv")
val3, search = T("03_validation.csv"), T("04_lgbm_search.csv")
contrib = pd.read_csv(TAB / "04_contrib_by_horizon.csv", index_col=0)
seeds = T("06_seed_spread_AEP.csv") if (TAB / "06_seed_spread_AEP.csv").exists() else None
repl = T("07_replication_AEP.csv").set_index("key") if (TAB / "07_replication_AEP.csv").exists() else None

A = m_aep.set_index("key"); P = m_pjm.set_index("key")
f0 = lambda x: f"{x:,.0f}"
f1 = lambda x: f"{x:,.1f}"
f2 = lambda x: f"{x:,.2f}"
f3 = lambda x: f"{x:.3f}"

def best_key(df, col, pool=None):
    d = df if pool is None else df[df["key"].isin(pool)]
    return d.loc[d[col].idxmin(), "key"]

LAB = dict(zip(m_aep["key"], m_aep["model"]))
best_day, best_week = best_key(m_aep, "day MAE"), best_key(m_aep, "week MAE")
best_day_p, best_week_p = best_key(m_pjm, "day MAE"), best_key(m_pjm, "week MAE")
nb = ["naive_last", "naive_day", "naive_week", "naive_ma7"]
best_naive_day, best_naive_week = best_key(m_aep, "day MAE", nb), best_key(m_aep, "week MAE", nb)
dl_keys = [k for k in m_aep["key"] if k.split("_")[0] in DL_FAMS]
best_dl_week = best_key(m_aep, "week MAE", dl_keys) if HAS_DL else None
best_dl_day = best_key(m_aep, "day MAE", dl_keys) if HAS_DL else None
SH = lambda k: LAB[k].replace(" (with temp.)", "")   # short name, e.g. "GRU"

# ---------------------------------------------------------------- document helpers
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
for s in ("Heading 1", "Heading 2", "Heading 3"):
    doc.styles[s].font.name = "Times New Roman"; doc.styles[s].font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
doc.styles["Heading 1"].font.size = Pt(14); doc.styles["Heading 2"].font.size = Pt(12)
for sec in doc.sections:
    sec.left_margin = sec.right_margin = Inches(0.9); sec.top_margin = sec.bottom_margin = Inches(0.8)

def para(text, italic=False, size=None, align=None, space_after=6):
    p = doc.add_paragraph()
    parts = re.split(r"(\*[^*]+\*)", text)
    for part in parts:
        if part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            r = p.add_run(part); r.italic = italic
        if size: r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space_after)
    if align: p.alignment = align
    return p

def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet"); p.add_run(it); p.paragraph_format.space_after = Pt(2)

fig_n, tab_n = [0], [0]
def figure(name, caption, width=6.4):
    fig_n[0] += 1
    doc.add_picture(str(FIG / name), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(f"Figure {fig_n[0]}. {caption}", italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_); tcPr.append(sh)

def table(df, caption, widths=None, bold_rows=(), font=8.5):
    tab_n[0] += 1
    para(f"Table {tab_n[0]}. {caption}", italic=True, size=9, space_after=2)
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""; r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(font)
        shade(cell, "DCE3EE")
    for ri, (_, row) in enumerate(df.iterrows()):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(font)
            if ri in bold_rows: r.bold = True
            if i > 0: cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if widths:
        t.autofit = False
        tw = 6.7 / sum(widths)                      # scale to the text width
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[i] * tw * 1440)))
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w * tw)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

# ---------------------------------------------------------------- title
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Day-Ahead and Week-Ahead Forecasting of Hourly Electricity Demand"); r.bold = True; r.font.size = Pt(16)
para("Group 2, Project 2: Final Report", align=WD_ALIGN_PARAGRAPH.CENTER, size=11, space_after=2)
para("Anshuman Singh · Gauri Govind Matkar · Naksha Kaveri Kuppanda Venu · Sarah LaRue", align=WD_ALIGN_PARAGRAPH.CENTER, size=10, space_after=14)

# ---------------------------------------------------------------- abstract
dl_abs = (f" LightGBM with temperature was statistically indistinguishable from it ({f0(A.at['lgbm_temp', 'day MAE'])} "
          f"and {f0(A.at['lgbm_temp', 'week MAE'])} MW) and was better in winter, on holidays and in the first hours. On "
          f"PJM East the GRU and TCN were clearly best, about "
          f"{f0(100*(1-P.at[best_week_p,'week MAE']/P.at['lgbm_temp','week MAE']))}% below LightGBM at week-ahead."
          if HAS_DL else
          " The neural network runs (LSTM, GRU, TCN and a patch Transformer) are run on a GPU separately and are "
          "reported in Section 5 once available.")
doc.add_heading("Abstract", level=1)
para(f"We forecast hourly electricity load for the American Electric Power (AEP) zone of the PJM grid at two horizons, "
     f"the next 24 hours and the next 168 hours, from every midnight between 1 January and 27 July 2018 (208 forecast "
     f"origins), and repeat the comparison on PJM East. Naive baselines, SARIMA with Fourier terms, Prophet, LightGBM and "
     f"four neural networks are tuned on 2017 and scored once on 2018 under the same rolling-origin procedure, each with "
     f"and without hourly temperature from NOAA weather stations. The lowest mean error at both horizons on AEP came "
     f"from the {SH(best_week)} with temperature (mean of three seeds): a day-ahead MAE of {f0(A.at[best_day, 'day MAE'])} MW (MAPE {f2(A.at[best_day, 'day MAPE'])}%) and a "
     f"week-ahead MAE of {f0(A.at[best_week, 'week MAE'])} MW (MAPE {f2(A.at[best_week, 'week MAPE'])}%), against "
     f"{f0(A.at[best_naive_day, 'day MAE'])} and {f0(A.at[best_naive_week, 'week MAE'])} MW for the best naive "
     f"baselines.{dl_abs} Temperature is the dominant input: adding it cuts week-ahead error by "
     f"{f0(-tgain[(tgain.zone=='AEP')]['week change %'].max())}-{f0(-tgain[(tgain.zone=='AEP')]['week change %'].min())}% "
     f"in every learned model. Because we use observed rather than forecast temperatures, the with-temperature "
     f"results are an upper bound on what an operator could achieve."
     + (" An independent re-implementation by a team member reproduced the naive baselines to within 1 MW and the "
        f"neural networks' week-ahead accuracy to within {f0(repl.loc[[k for k in dl_keys if k.endswith('_temp')], 'week MAE difference %'].abs().max())}%." if repl is not None else ""))

# ---------------------------------------------------------------- 1 intro
doc.add_heading("1. Problem and motivation", level=1)
para("Grid operators commit generating units a day ahead and plan fuel purchases, maintenance and imports about a week "
     "ahead. Both decisions rest on a load forecast, and both are expensive to get wrong: under-forecasting forces costly "
     "peaking units or emergency purchases, while over-forecasting leaves committed capacity idle. We therefore treat the "
     "problem as two tasks, a day-ahead task (hours 1-24 after midnight) and a week-ahead task (hours 1-168), and ask three "
     "questions:")
bullets(["How accurate can baselines, statistical models, gradient boosting and deep learning be under one honest evaluation?",
         "How much of that accuracy comes from temperature, the main external driver of load?",
         "Which approach is worth its complexity at each horizon?"])
para("Load follows three overlapping cycles (daily, weekly and yearly) and responds to temperature in both directions, "
     "rising for heating in winter and for air conditioning in summer. A model can miss these patterns and still post a "
     "reasonable average error, so beyond the headline metrics we break errors down by forecast hour, season, peak period "
     "and forecast origin.")

# ---------------------------------------------------------------- 2 data
doc.add_heading("2. Data and preprocessing", level=1)
doc.add_heading("2.1 Sources", level=2)
para(f"Hourly load in megawatts comes from PJM Interconnection via the Kaggle dataset *Hourly Energy Consumption* "
     f"(robikscube). Our primary series is AEP ({quality.iloc[0]['rows']:,} rows, October 2004 to August 2018); the "
     f"second zone is PJM East (PJME, {quality.iloc[1]['rows']:,} rows, January 2002 to August 2018). Each file holds only "
     f"a timestamp and the load. We added hourly air temperature from the NOAA Integrated Surface Database (ISD-Lite): four "
     f"airport stations for AEP (Columbus OH, Charleston WV, Fort Wayne IN, Roanoke VA) and three for PJME (Philadelphia, "
     f"Newark, Baltimore), averaged with equal weight. Station coverage was 98.4-100%, and the stations within each zone "
     f"correlate at 0.89 or more. US federal holidays (observed dates) and three bridge days (the Friday after "
     f"Thanksgiving, Christmas Eve and New Year's Eve) come from the *holidays* package.")
doc.add_heading("2.2 Cleaning", level=2)
para("PJM timestamps are hour-ending in local prevailing time. Inspecting the raw files showed that:")
bullets(["neither file is sorted by time;",
         "the spring daylight-saving change leaves the hour ending 03:00 missing every year;",
         "the repeated autumn hour is missing up to 2013 and appears twice (duplicated timestamps) from 2014;",
         "three further isolated hours are missing (for example AEP 2010-12-10 00:00);",
         "there are no zero or negative loads, but one obvious recording error: AEP 25,695 MW at 14:00 on 20 October 2008 "
         "(the maximum of the whole series) between neighbours of about 16,000 MW."])
para("We kept the series on the local wall clock, since that is the clock that drives behaviour. We sorted it, averaged "
     "the two values of each repeated hour, reindexed it to a complete hourly range and interpolated gaps of up to three "
     "hours. All gaps were single hours, and none needed to be left as missing. One-hour spikes were defined as values more "
     "than 30% from the centred 5-hour median. Only the 2008 error qualified, and it was replaced by the mean of its "
     "neighbours. A smaller one-hour jump, AEP 15,488 MW at 14:00 on 27 December 2015 (about 25% above both neighbours), "
     "falls below this rule and was left in (see Limitations). Every changed value carries a flag: 32 for AEP and 34 for PJME. Genuine extremes such as the June 2012 "
     "derecho outage were kept. Station temperatures were converted from UTC to the same wall clock, gaps of up to six hours "
     "were interpolated per station, and a 24-hour trailing mean (temp_24h) was added to capture the thermal inertia of "
     "buildings.")
doc.add_heading("2.3 Split", level=2)
sp = split[split.zone == "AEP"][["split", "from", "to", "hours", "mean MW", "mean °C"]].copy()
sp["from"] = sp["from"].str[:10]; sp["to"] = sp["to"].str[:10]
sp["hours"] = sp["hours"].map(lambda x: f"{x:,}"); sp["mean MW"] = sp["mean MW"].map(lambda x: f"{x:,}")
table(sp, "Date-based split (AEP; PJME is the same except that training starts in January 2002).", [1.1, 1.1, 1.1, 0.8, 0.9, 0.8])
para("Splits are by date, never random. Every modelling choice was made on 2017; the 2018 test months were scored once, "
     "at the end. Scaling statistics for the neural networks come from the training period only.")
figure("01_series_and_split.png", "Hourly load with monthly means; validation (orange) and test (green) periods.")

# ---------------------------------------------------------------- 3 EDA
doc.add_heading("3. Exploratory analysis", level=1)
tr = tresp.set_index("zone")
para("All exploratory analysis used the training years only. The main findings, and what each implied for the models:")
bullets([
    "Trend: there is no growth. AEP's yearly mean fell from about 16,600 MW in 2007 to 14,500 MW in 2017 (−13%), and "
    "PJME's drifted down more gently. Models should therefore take the level from recent lags rather than extrapolate a trend.",
    "Cycles: an MSTL decomposition of 2015-2016 attributes 37% of the variance to the daily cycle and 9% to the weekly "
    "cycle, 42% to the slow level (which includes the yearly cycle) and 7% to the residual. Weekends run well "
    "below weekdays, and the daily shape changes with the season: winter weekdays have a morning and an evening peak, "
    "summer weekdays a single afternoon peak.",
    "Autocorrelation: the ACF is 0.98 at lag 1, 0.87 at lag 24 and 0.74 at lag 168. The PACF has large spikes at lags "
    "1-2 and 24-25, the signature of a seasonal AR process with a 24-hour period. This motivates seasonal ARIMA errors "
    "and the daily and weekly lag features.",
    "Stationarity: ADF rejects a unit root for every series. KPSS rejects level-stationarity for AEP (p = 0.01) but not "
    "for PJME, which fits a slowly drifting level around strong cycles rather than a random walk. We therefore did not "
    "difference the series.",
    f"Temperature: weekday daily load against temperature is U-shaped, with its minimum (the balance point) at "
    f"{tr.at['AEP','balance point °C']} °C for AEP and {tr.at['PJME','balance point °C']} °C for PJME, below the "
    f"conventional 18 °C; we built heating and cooling degree terms (hdd, cdd) around 15 °C. The straight-line "
    f"correlation of load with temperature is weak ({tr.at['AEP','corr(load, temp) raw']} for AEP) because the two arms "
    f"cancel, while the correlation with distance from the balance point is {tr.at['AEP','corr(load, |temp−bp|)']}. "
    f"Per degree, load rises about twice as fast with heat (AEP +{tr.at['AEP','MW per °C hotter (above bp+5)']:,} MW/°C) "
    f"as with cold (+{tr.at['AEP','MW per °C colder (below bp−5)']:,} MW/°C).",
    "Holidays: weekday holidays such as Independence Day, Thanksgiving and Christmas run 12-17% below the same weekday "
    "a week either side, with a weekend-like profile, while Columbus Day, Veterans Day, Martin Luther King Day and "
    "Presidents' Day barely move demand. Bridge days average −10%.",
    "Anomalies: the largest MSTL residuals are cold snaps (the January 2014 polar vortex), heat waves and holidays, "
    "which are exactly what temperature and calendar features should explain. The June 2012 derecho cut AEP load from "
    "about 18,100 to 12,900 MW at similar temperatures while customers were without power; this is an outage no model "
    "can foresee. The test period itself opens with a severe cold spell (daily means of −9 to −14 °C, 27 December 2017 "
    "to 6 January 2018)."])
figure("02_load_vs_temp.png", "Weekday daily load against temperature with LOWESS fit (left, centre); AEP winter and summer daily profiles (right).")
figure("02_cycles_aep.png", "AEP daily+weekly seasonal component for one week, mean profile by weekday, and yearly seasonal component.")

# ---------------------------------------------------------------- 4 methods
doc.add_heading("4. Methods", level=1)
doc.add_heading("4.1 Evaluation procedure", level=2)
para("We used rolling-origin evaluation. At every midnight origin T, each model forecasts hours T+1 to T+168 using only "
     "data with timestamp up to T. There are 359 validation origins (1 January to 25 December 2017) and 208 test origins "
     "(1 January to 27 July 2018, the last origin whose full week is observed). Models were tuned on the validation "
     "origins, refit on data to the end of 2017, and then run on every test origin with fixed parameters, so only the "
     "information set grows. Day-ahead metrics use hours 1-24, and week-ahead metrics hours 1-168.")
para("Metrics are MAE, RMSE, MAPE and sMAPE, plus MASE, the MAE divided by the in-sample MAE of the same-hour-last-week "
     "forecast on the training period (1,317 MW for AEP and 2,985 MW for PJME). MASE makes the two zones comparable. "
     "We test differences between models with Diebold-Mariano tests on the per-origin mean absolute errors. These use a "
     "Newey-West variance (1 lag for day-ahead; 6 lags for week-ahead, because consecutive week-long windows overlap by "
     "six days) and the Harvey-Leybourne-Newbold small-sample correction.")
doc.add_heading("4.2 Models", level=2)
para("The models were built in order of complexity, so that each gain can be traced to a specific addition. Every "
     "learned model was run with and without temperature.")
sar = val3[val3.model.str.startswith("sarima")]
bullets([
    "Naive baselines: the last value; the same hour yesterday (the most recent observed value at the target's hour of "
    "day); the same hour last week; and a 7-day same-hour mean.",
    "SARIMA with Fourier terms (dynamic harmonic regression). A regression on daily (K=5), weekly (K=3) and yearly (K=3) "
    "Fourier pairs, the daily pairs interacted with a day-off flag and with the first yearly pair, and holiday and bridge "
    "flags, plus hdd, cdd, their squares, the 24-hour trailing versions and hour-of-day interactions in the "
    "with-temperature variant. The errors follow a seasonal ARIMA with period 24. The regression was fitted by least "
    "squares on four years, and the error model by maximum likelihood on the last year of residuals. Three error orders "
    "were compared on validation; (2,0,1)(1,0,1)24 or (2,0,0)(1,0,1)24 was chosen. At each origin the Kalman filter is "
    "run over the previous 28 days of residuals and forecast forward.",
    "Prophet with yearly and weekly seasonality, separate daily seasonalities for workdays and days off, holidays as "
    "events and, in the with-temperature variant, hdd, cdd, hdd24 and cdd24 as regressors. It was fitted on four years. "
    "The trend flexibility was chosen from {0.001, 0.01, 0.1}, and 0.001 (the stiffest setting) won every time. Prophet "
    "uses no recent observations, so its forecast for a given hour is the same from every origin.",
    "LightGBM: one direct multi-horizon model per zone, trained on (origin, horizon) rows: about 750,000 for AEP, from "
    "every midnight in the training data times 168 horizons. Features are the horizon, the calendar of the target hour, "
    "seasonal lags (same hour yesterday and 1 and 2 weeks back, and the 7-day same-hour mean), recent-level statistics at "
    "the origin and, with temperature, target-hour temperature terms and the change in temperature from the lag hours. "
    "Eight random settings were tried with early stopping on 2017, and the best was refit on data to 2017 with 10% more "
    "rounds. Leakage checks confirm that every lag equals the corresponding baseline forecast.",
    "Neural networks (LSTM, GRU, TCN, patch Transformer), trained on a Colab GPU. All four see the same 336-hour past "
    "window (load, calendar encodings and, optionally, temperature) and the same known future inputs (calendar, holiday "
    "flags, same-hour-yesterday and last-week loads, and target-hour temperature terms), and share one output head: a "
    "per-hour MLP over [past encoding, future inputs, horizon embedding] that emits all 168 hours at once. They differ "
    "only in the encoder: a 2-layer LSTM or GRU with 128 units; 8 dilated causal convolution blocks (TCN); or 14 daily "
    "patches passed through 3 Transformer layers (in the style of PatchTST). Each window's load is centred on its last "
    "168-hour mean, which removes the level drift. Training uses L1 loss, AdamW and a cosine schedule over at most 25 "
    "epochs, with the epoch chosen on 2017; the final models are trained on data to 2017 with 3 seeds (AEP) or 1 (PJME)."])

# ---------------------------------------------------------------- 5 results
doc.add_heading("5. Results", level=1)
doc.add_heading("5.1 Headline comparison (AEP)", level=2)
tb = m_aep[["model", "day MAE", "day RMSE", "day MAPE", "day MASE", "week MAE", "week RMSE", "week MAPE", "week MASE"]].copy()
for c in tb.columns[1:]:
    tb[c] = tb[c].map(f3 if "MASE" in c else f2 if "MAPE" in c else f0)
if HAS_DL:
    tb["model"] = [m + (" †" if k.split("_")[0] in DL_FAMS else "") for m, k in zip(m_aep["model"], m_aep["key"])]
bold = [int(np.where(m_aep["key"] == best_week)[0][0])]
table(tb.rename(columns={"model": "Model"}), "Test-period metrics for AEP (208 origins). MAE and RMSE in MW, MAPE in %."
      + (" † Mean over three seeds." if HAS_DL else ""), [1.9] + [0.6] * 8, bold_rows=bold)
lg, sa = A.loc["lgbm_temp"], A.loc["sarima_temp"]
dm_a = dm[dm.zone == "AEP"]
def dmrow(hz, a, b, zone="AEP"):
    d = dm[(dm.zone == zone) & (dm.horizon == hz)]
    r = d[((d["model A"] == LAB[a]) & (d["model B"] == LAB[b])) | ((d["model A"] == LAB[b]) & (d["model B"] == LAB[a]))]
    return r.iloc[0]
pv = lambda r: f"p = {r['p-value']:.2f}" if r["p-value"] >= 0.01 else ("p < 0.001" if r["p-value"] < 0.001 else f"p = {r['p-value']:.3f}")
r_day, r_week = dmrow("day", "lgbm_temp", "sarima_temp"), dmrow("week", "lgbm_temp", "sarima_temp")
if HAS_DL:
    bw = A.loc[best_week]
    temp_keys = [k for k in m_aep["key"] if k.endswith("_temp") and not k.startswith(("sarima", "prophet"))]
    g_day, g_week = dmrow("day", best_week, "lgbm_temp"), dmrow("week", best_week, "lgbm_temp")
    para(f"With temperature, the {SH(best_week)} has the lowest mean error at both horizons: a day-ahead MAE of "
         f"{f0(bw['day MAE'])} MW (MAPE {f2(bw['day MAPE'])}%) and a week-ahead MAE of {f0(bw['week MAE'])} MW (MAPE "
         f"{f2(bw['week MAPE'])}%), averaged over three seeds. That is "
         f"{f0(100*(1-bw['day MAE']/A.at[best_naive_day,'day MAE']))}% below the best day-ahead baseline (same hour "
         f"yesterday) and {f0(100*(1-bw['week MAE']/A.at[best_naive_week,'week MAE']))}% below the best week-ahead baseline "
         f"(7-day same-hour mean). Its lead is not significant, however. LightGBM with temperature is within a few MW "
         f"({f0(lg['day MAE'])} and {f0(lg['week MAE'])} MW; DM {pv(g_day)} at day-ahead and {pv(g_week)} at week-ahead), "
         f"and the four networks and LightGBM form a leading group whose week-ahead MAEs span only "
         f"{f0(A.loc[temp_keys,'week MAE'].min())}-{f0(A.loc[temp_keys,'week MAE'].max())} MW. None of the "
         f"{SH(best_week)}'s week-ahead differences from the other four is significant at the 5% level.")
    para(f"SARIMA with temperature follows ({f0(sa['day MAE'])} and {f0(sa['week MAE'])} MW). Its gap to LightGBM is "
         f"significant at day-ahead (DM = {f2(r_day['DM stat'])}, {pv(r_day)}) but only marginal at week-ahead "
         f"(DM = {f2(r_week['DM stat'])}, {pv(r_week)}). Prophet is clearly last among the models with "
         f"temperature ({f0(A.at['prophet_temp','week MAE'])} MW). Without the recent level, it cannot correct a day that is "
         f"running above or below its calendar-and-weather expectation.")
if not HAS_DL:
    para(f"{LAB[best_week]} is the most accurate model at both horizons: a day-ahead MAE of {f0(lg['day MAE'])} MW and a "
         f"week-ahead MAE of {f0(lg['week MAE'])} MW. SARIMA with temperature comes second ({f0(sa['day MAE'])} and "
         f"{f0(sa['week MAE'])} MW).")
    para("[Neural-network results pending: they are produced by notebook 05 on a Colab GPU, and this section is "
         "regenerated once those forecasts are added.]", italic=True)

doc.add_heading("5.2 Error by forecast hour", level=2)
figure("06_mae_by_horizon.png", "Test MAE at each of the 168 forecast hours; the vertical line marks the day-ahead boundary.")
para(f"The baselines behave as expected. Same hour yesterday is good in the first hours ({f0(hb.loc[LAB['naive_day'],'h 1-6'])} "
     f"MW for hours 1-6) and worsens by day, with spikes at the start of each day where yesterday's weekday no longer "
     f"matches. Same hour last week is flat at about 1,600 MW. SARIMA and LightGBM with temperature are far below the "
     f"baselines throughout, and their error grows only slightly with horizon. LightGBM rises from {f0(hb.loc[LAB['lgbm_temp'],'h 1-6'])} "
     f"MW in hours 1-6 to {f0(hb.loc[LAB['lgbm_temp'],'h 97-168'])} MW in hours 97-168, and SARIMA from "
     f"{f0(hb.loc[LAB['sarima_temp'],'h 1-6'])} to {f0(hb.loc[LAB['sarima_temp'],'h 97-168'])} MW. Because the test "
     f"uses observed temperatures, the weather is as well known on day 7 as on day 1; with real weather forecasts, "
     f"errors would grow with horizon. Without temperature the picture changes. LightGBM's error nearly triples, from "
     f"{f0(hb.loc[LAB['lgbm_notemp'],'h 1-6'])} to {f0(hb.loc[LAB['lgbm_notemp'],'h 97-168'])} MW, which shows how much "
     f"of the long-horizon skill depends on knowing the weather. Within each day, errors peak in the afternoon and "
     f"evening hours, when load and its sensitivity to temperature are highest."
     + (f" LightGBM is clearly the best model in the first six hours ({f0(hb.loc[LAB['lgbm_temp'],'h 1-6'])} MW against "
        f"{f0(hb.loc[LAB['gru_temp'],'h 1-6'])}-{f0(hb.loc[LAB['tcn_temp'],'h 1-6'])} MW for the networks), because its "
        f"origin-level features pass the latest observation straight through. From hour 7 onwards the GRU is slightly "
        f"ahead in every band ({f0(hb.loc[LAB['gru_temp'],'h 97-168'])} vs {f0(hb.loc[LAB['lgbm_temp'],'h 97-168'])} MW "
        f"in hours 97-168), which is where its overall lead comes from." if HAS_DL else ""))
hbt = hb.copy().reset_index().rename(columns={"index": "Model"})
for c in hbt.columns[1:]: hbt[c] = hbt[c].map(f0)
table(hbt, "AEP test MAE (MW) by horizon band.", [2.0] + [0.85] * 5)

doc.add_heading("5.3 Season, peak hours and holidays", level=2)
sg = seg[seg.zone == "AEP"].drop(columns="zone").copy()
for c in sg.columns[1:]: sg[c] = sg[c].map(f1 if "MAPE" in c else f0)
table(sg.rename(columns={"model": "Model"}), "AEP test errors by season of the target hour, PJM on-peak (weekday hours ending 08-23) vs off-peak, and holidays (MAPE, %).",
      [1.9, 0.65, 0.65, 0.65, 0.7, 0.7, 0.7, 0.75], font=8)
sl = seg[(seg.zone == "AEP")].set_index("model")
para(f"Winter is the hardest season for SARIMA, LightGBM and most baselines (Prophet and the last-value baseline do "
     f"worst in summer instead). For LightGBM with temperature, winter MAE is "
     f"{f0(sl.at[LAB['lgbm_temp'],'winter MAE'])} MW against {f0(sl.at[LAB['lgbm_temp'],'summer MAE'])} MW in summer; for "
     f"the baselines the gap is much larger ({f0(sl.at[LAB['naive_week'],'winter MAE'])} vs "
     f"{f0(sl.at[LAB['naive_week'],'summer MAE'])} MW for same hour last week), because January 2018 swung between the "
     f"extreme cold spell and a thaw. SARIMA is slightly better than LightGBM in summer "
     f"({f0(sl.at[LAB['sarima_temp'],'summer MAE'])} vs {f0(sl.at[LAB['lgbm_temp'],'summer MAE'])} MW), when the cooling "
     f"response is smooth, and LightGBM pulls ahead in winter and spring. "
     + (f"The networks follow the same seasonal pattern as SARIMA. The GRU is the best model in summer "
        f"({f0(sl.at[LAB['gru_temp'],'summer MAE'])} MW) and spring ({f0(sl.at[LAB['gru_temp'],'spring MAE'])} MW), but "
        f"LightGBM beats every network in winter ({f0(sl.at[LAB['lgbm_temp'],'winter MAE'])} MW against "
        f"{f0(sl.at[LAB['gru_temp'],'winter MAE'])}-{f0(sl.at[LAB['tcn_temp'],'winter MAE'])} MW), mostly because of the "
        f"first days of January, during the cold spell (Section 5.4). " if HAS_DL else "")
     + f"On-peak hours are harder than off-peak hours. "
     f"Holidays expose the models that lack a good calendar: LightGBM with temperature keeps a holiday MAPE of "
     f"{f1(sl.at[LAB['lgbm_temp'],'holiday MAPE'])}%, close to its ordinary-day {f1(sl.at[LAB['lgbm_temp'],'other-day MAPE'])}%, "
     f"while SARIMA rises to {f1(sl.at[LAB['sarima_temp'],'holiday MAPE'])}% and Prophet to "
     f"{f1(sl.at[LAB['prophet_temp'],'holiday MAPE'])}%"
     + (f", and the networks to {f1(sl.loc[[LAB[k] for k in dl_keys if k.endswith('_temp')],'holiday MAPE'].min())}-"
        f"{f1(sl.loc[[LAB[k] for k in dl_keys if k.endswith('_temp')],'holiday MAPE'].max())}%, as holidays are rare in "
        f"their training windows" if HAS_DL else "")
     + f". With only a handful of holidays in the test period (New Year, "
     f"Martin Luther King Day, Presidents' Day, Memorial Day, Independence Day), these holiday figures are indicative.")

doc.add_heading("5.4 Stability across origins and seeds", level=2)
figure("06_origin_spread.png", "Distribution of week-ahead MAE across the 208 AEP test origins, and its 7-day rolling mean through the test period.")
spr = spread.set_index(spread.columns[0])
para(f"Averages can hide bad weeks. LightGBM with temperature has a median per-origin week-ahead MAE of "
     f"{f0(spr.at[LAB['lgbm_temp'],'50%'])} MW, a 90th percentile of {f0(spr.at[LAB['lgbm_temp'],'90%'])} MW and a worst "
     f"week of {f0(spr.at[LAB['lgbm_temp'],'max'])} MW (origin {spr.at[LAB['lgbm_temp'],'worst origin']}). SARIMA's "
     f"spread is similar ({f0(spr.at[LAB['sarima_temp'],'50%'])} / {f0(spr.at[LAB['sarima_temp'],'90%'])} / "
     f"{f0(spr.at[LAB['sarima_temp'],'max'])} MW), with its worst week at the very first origin, in the cold spell. The "
     f"baselines' worst weeks are four to five times larger and come in mid-January, when a thaw followed the cold. "
     f"The temperature-aware models are therefore not only better on average; their bad weeks are much smaller too."
     + (f" The networks trade typical weeks for bad ones. The GRU's median week ({f0(spr.at[LAB['gru_temp'],'50%'])} MW) "
        f"and 90th percentile ({f0(spr.at[LAB['gru_temp'],'90%'])} MW) are better than LightGBM's, but every network's "
        f"worst week is far larger ({f0(spr.loc[[LAB[k] for k in dl_keys if k.endswith('_temp')],'max'].min())}-"
        f"{f0(spr.loc[[LAB[k] for k in dl_keys if k.endswith('_temp')],'max'].max())} MW, all from origins in the first "
        f"week of January, during the cold spell), while LightGBM's worst week ({f0(spr.at[LAB['lgbm_temp'],'max'])} MW) "
        f"falls in April. An operator who cares most about extreme cold would prefer LightGBM." if HAS_DL else ""))
if HAS_DL and seeds is not None:
    sd = seeds.copy()
    for c in sd.columns[2:]: sd[c] = sd[c].map(f0)
    table(sd.rename(columns={"model": "Model"}), "Seed-to-seed variation of the neural networks on AEP (3 seeds, MW).", [2.0, 0.5] + [0.75] * 6)
    st_ = seeds[seeds.model.str.contains("with temp")]
    para(f"Across seeds, the standard deviation of week-ahead MAE is {f0(st_['week MAE sd'].min())}-"
         f"{f0(st_['week MAE sd'].max())} MW for the networks with temperature (up to "
         f"{f0(seeds['week MAE sd'].max())} MW without), so the {f0(lg['week MAE'] - A.at[best_week,'week MAE'])} MW "
         f"gap between the GRU and LightGBM is about one to two seed standard deviations. Significance tests use seed 0.")

doc.add_heading("5.5 What temperature adds", level=2)
figure("06_temperature_effect.png", "Change in AEP test MAE from adding observed temperature, by model family.", width=5.6)
ta = tgain[tgain.zone == "AEP"].set_index("family")
para(f"Temperature is the single most valuable input. Adding it cuts week-ahead MAE by {f0(-ta['week change %'].max())}-"
     f"{f0(-ta['week change %'].min())}% and day-ahead MAE by {f0(-ta['day change %'].max())}-{f0(-ta['day change %'].min())}% "
     f"across the learned models on AEP, and by similar amounts on PJME. Every with- vs without-temperature difference is "
     f"significant (Diebold-Mariano p < 0.001). The gain is larger at week-ahead, because recent lags carry the "
     f"day-ahead forecast part of the way but say little about the weather five days later. Without temperature, "
     f"LightGBM and SARIMA still beat the naive baselines comfortably at day-ahead, but at week-ahead they are only "
     f"{f0(100*(1-A.at['lgbm_notemp','week MAE']/A.at[best_naive_week,'week MAE']))}% better than the 7-day same-hour mean.")

doc.add_heading("5.6 Accuracy against cost", level=2)
cst = cost.dropna(subset=["fit_seconds"]).copy()
para(f"Fitting the final LightGBM with temperature took {f0(cost.set_index('key').at['lgbm_temp','fit_seconds'])} s "
     f"on a laptop CPU, SARIMA {f1(cost.set_index('key').at['sarima_temp','fit_seconds'])} s and Prophet "
     f"{f1(cost.set_index('key').at['prophet_temp','fit_seconds'])} s; forecasting all 208 test origins takes about a "
     f"second or two for each."
     + (f" Each neural network took {f0(cost.set_index('key').loc[dl_keys,'fit_seconds'].min())}-"
        f"{f0(cost.set_index('key').loc[dl_keys,'fit_seconds'].max())} s per seed on a Colab GPU."
        if HAS_DL and cost.set_index('key').loc[dl_keys, 'fit_seconds'].notna().all() else "")
     + " All models are cheap enough to retrain daily, so the choice comes down to accuracy, robustness and maintenance "
       "effort rather than compute.")
figure("06_cost_vs_accuracy.png", "AEP week-ahead MAE against fit time (log scale).", width=5.2)

doc.add_heading("5.7 Second zone: PJM East", level=2)
z2 = zc[["model", "day MASE AEP", "day MASE PJME", "week MASE AEP", "week MASE PJME", "week MAPE PJME", "rank AEP (week)", "rank PJME (week)"]].copy()
for c in z2.columns[1:6]: z2[c] = z2[c].map(f3 if "MASE" in c else f2)
table(z2.rename(columns={"model": "Model"}), "AEP and PJME compared through MASE (relative to each zone's in-sample same-hour-last-week error).",
      [1.9, 0.6, 0.6, 0.6, 0.6, 0.6, 0.55, 0.55], font=8)
from scipy.stats import spearmanr
rho = spearmanr(zc["week MASE AEP"], zc["week MASE PJME"])[0]
if HAS_DL:
    p_day, p_week = dmrow("day", best_day_p, "lgbm_temp", "PJME"), dmrow("week", best_week_p, "lgbm_temp", "PJME")
    p_tie = dmrow("week", "tcn_temp", "gru_temp", "PJME")
    para(f"The broad ranking carries over (Spearman rank correlation of week-ahead MASE = {rho:.2f}): naive baselines "
         f"last, Prophet behind SARIMA, and temperature essential everywhere. The top of the table differs, though. On "
         f"PJME the GRU and TCN pull clearly ahead of LightGBM. The {SH(best_week_p)} has the best week-ahead MAE "
         f"({f0(P.at[best_week_p,'week MAE'])} MW, MAPE {f2(P.at[best_week_p,'week MAPE'])}%), tied with the GRU "
         f"({f0(P.at['gru_temp','week MAE'])} MW, {pv(p_tie)}), and "
         f"{f0(100*(1-P.at[best_week_p,'week MAE']/P.at['lgbm_temp','week MAE']))}% below LightGBM "
         f"({f0(P.at['lgbm_temp','week MAE'])} MW, {pv(p_week)}). The {SH(best_day_p)} is the best day-ahead model "
         f"({f0(P.at[best_day_p,'day MAE'])} MW, MAPE {f2(P.at[best_day_p,'day MAPE'])}%, against "
         f"{f0(P.at['lgbm_temp','day MAE'])} MW for LightGBM, {pv(p_day)}). PJME's load is larger and more strongly "
         f"summer-peaking, and its steeper cooling response may suit the networks' learned temperature response "
         f"better than LightGBM's piecewise-constant one. The PJME networks were trained with one seed, so their exact "
         f"order is less certain than on AEP, but the margin over LightGBM is several times the seed spread seen on AEP. "
         f"PJME is slightly harder in relative terms (higher MASE and MAPE for most models).")
else:
    para(f"The ranking carries over almost unchanged (Spearman rank correlation of week-ahead MASE = {rho:.3f}). On PJME, "
         f"{LAB[best_week_p]} is again the best week-ahead model (MAE {f0(P.at[best_week_p,'week MAE'])} MW).")

doc.add_heading("5.8 Did validation choose well?", level=2)
v = vt[vt.zone == "AEP"]
nv = v[v.model.str.startswith("Naive")]
nv_chg = 100 * (nv["test week MAE"] / nv["val week MAE"] - 1)
nv_lo, nv_hi = nv_chg.min(), nv_chg.max()
vv = 100 * (v.set_index('model')['test week MAE'] / v.set_index('model')['val week MAE'] - 1)
dl_lab = [LAB[k] for k in dl_keys if k.endswith('_temp')]
para(f"The 2017 validation ranking matched the 2018 test ranking closely (Spearman ρ = "
     f"{spearmanr(v['val rank'], v['test rank'])[0]:.2f} for AEP). Test errors were somewhat higher than validation "
     f"errors for most models (for example LightGBM {f0(v.set_index('model').at[LAB['lgbm_temp'],'val week MAE'])} → "
     f"{f0(v.set_index('model').at[LAB['lgbm_temp'],'test week MAE'])} MW). This reflects a harder test period rather "
     f"than overfitting to 2017: the naive baselines, which have nothing to tune, also worsened, by "
     f"{f0(nv_lo)}-{f0(nv_hi)}%."
     + (f" The networks worsened more ({f0(vv[dl_lab].min())}-"
        f"{f0(vv[dl_lab].max())}% with temperature, against "
        f"{f0(vv[LAB['lgbm_temp']])}% for LightGBM). Their training epoch was chosen on 2017, the same year that scores "
        f"them on validation, so their validation errors are slightly optimistic. The clearest case is the TCN, ranked "
        f"first on validation and {int(v.set_index('model').at[LAB['tcn_temp'],'test rank'])}th on test. Validation "
        f"still separated the leading group from the rest correctly, but it could not reliably order the models within it."
        if HAS_DL else ""))

if repl is not None:
    doc.add_heading("5.9 Independent replication", level=2)
    R = repl
    rd = lambda k: R.at[k, "week MAE difference %"]
    nets = [k for k in dl_keys if k.endswith("_temp")] if HAS_DL else []
    para("A team member built a second, separate implementation of the AEP study (notebooks/replication/), with its "
         "own cleaning, features, models and evaluation code, on the same load file, weather stations, split and 208 "
         "test origins. Table " + str(tab_n[0] + 1) + " sets its test results beside ours. Its networks use the first of "
         "three seeds; ours are the mean of three.")
    keys = ["naive_day", "naive_week", "sarima_temp", "prophet_temp", "lgbm_temp"] + nets
    rt = pd.DataFrame({
        "Model": [LAB[k] for k in keys],
        "Day MAE, ours": [f0(R.at[k, "ours day MAE"]) for k in keys],
        "Day MAE, replication": [f0(R.at[k, "replication day MAE"]) for k in keys],
        "Week MAE, ours": [f0(R.at[k, "ours week MAE"]) for k in keys],
        "Week MAE, replication": [f0(R.at[k, "replication week MAE"]) for k in keys],
        "Week difference": [f"{rd(k):+.0f}%" for k in keys]})
    table(rt, "AEP test MAE (MW): main study against the independent replication.", widths=[2.4, 1, 1.1, 1, 1.1, 1])
    fams = ["sarima", "prophet", "lgbm"] + [k.split("_")[0] for k in nets]
    rgain = [100 * (1 - R.at[f + "_temp", "replication week MAE"] / R.at[f + "_notemp", "replication week MAE"]) for f in fams]
    nd = max(abs(R.at[k, "replication week MAE"] - R.at[k, "ours week MAE"]) for k in ["naive_day", "naive_week"])
    para(f"The two seasonal naive baselines agree to within {nd:.1f} MW, which confirms independently that the data "
         f"cleaning, the forecast origins and the scoring match. The networks with temperature land in the same range "
         f"({f0(min(R.at[k,'replication week MAE'] for k in nets))}-{f0(max(R.at[k,'replication week MAE'] for k in nets))} "
         f"MW week-ahead, against {f0(min(A.at[k,'week MAE'] for k in nets))}-{f0(max(A.at[k,'week MAE'] for k in nets))} "
         f"MW here), and adding temperature again cuts week-ahead error in every learned model, by {f0(min(rgain))}-"
         f"{f0(max(rgain))}% (against {f0(-tgain[tgain.zone=='AEP']['week change %'].max())}-"
         f"{f0(-tgain[tgain.zone=='AEP']['week change %'].min())}% here). The "
         f"replication's patch Transformer has the lowest day-ahead MAE of either study "
         f"({f0(R.at['patchtst_temp','replication day MAE'])} MW, against {f0(A.at[best_day,'day MAE'])} MW for our "
         f"{SH(best_day)}), so its simpler design (one week of input, squared-error loss, one output head that predicts "
         f"all 168 hours at once) is worth testing in our framework.")
    para(f"The large differences are in the non-neural models, and each traces to a design choice. The replication's "
         f"LightGBM has {f0(rd('lgbm_temp'))}% more week-ahead error than ours: it uses only lags of 24 hours or more, so "
         f"its first hours ignore the latest load and from the second day its newest inputs are a week old, and it is "
         f"not tuned. "
         f"Its SARIMA (+{f0(rd('sarima_temp'))}%) estimates its error model on eight weeks of data, and its Prophet "
         f"(+{f0(rd('prophet_temp'))}%) is fitted once on data to 2016 and never refitted on 2017. The replication "
         f"therefore supports our conclusions on the networks and on temperature, while showing that the tie between "
         f"LightGBM and the networks holds only when LightGBM is given the most recent observations: for gradient "
         f"boosting, the lag design matters as much as the choice of algorithm.")

# ---------------------------------------------------------------- 6 discussion
doc.add_heading("6. Discussion", level=1)
if HAS_DL:
    para("Which approach is worth its complexity? On AEP, a well-featured gradient-boosting model and the neural networks "
         "end in a statistical tie, and LightGBM gets there with a few lines of feature code, about a minute of CPU "
         "time and no seeds to average. Its advantage comes from combining exact seasonal lags, the recent level and "
         "temperature-change features, which let it correct last week's load for this week's weather, and it is the "
         "more robust choice in the conditions that matter most to an operator: the first hours after the forecast origin, "
         "holidays and the extreme cold of early January. The networks, especially the GRU, are slightly better on "
         "ordinary days and in summer, and on PJM East, the larger and more weather-sensitive zone, the GRU and TCN beat "
         "LightGBM by a clear and significant margin. Their advantage therefore depends on the series, and it should be "
         "checked zone by zone rather than assumed.")
    para("SARIMA with Fourier terms is behind the leading group, but close enough at week-ahead and fully interpretable, "
         "so it remains a strong and transparent benchmark. Prophet captures the calendar-and-weather shape well but "
         f"ignores the recent level, which costs it about {f0(100*(A.at['prophet_temp','week MAE']/lg['week MAE']-1))}% "
         "more error than LightGBM; it is useful mainly for decomposition and explanation. Among the networks, the "
         "simplest recurrent model (GRU) was at least as good as the TCN and the patch Transformer, so architecture "
         "mattered less than the shared inputs and output head. Across all families, the quality of the weather input "
         "matters more than the choice of algorithm: switching algorithms within the leading group moves week-ahead "
         "error by a few percent, while removing temperature more than doubles it.")
else:
    para("Which approach is worth its complexity? At both horizons, a well-featured gradient-boosting model gave the best "
         "accuracy for little cost. Across all families, the quality of the weather input matters more than the choice "
         "of algorithm.")
doc.add_heading("Limitations", level=2)
bullets(["Observed temperatures stand in for weather forecasts, which an operator would not have, so all with-temperature "
         "results are an upper bound. Day-ahead temperature forecast errors of 1-2 °C would add roughly 300-1,200 MW of "
         "load error in AEP at the slopes we estimated, more at long horizons. The without-temperature results bound "
         "the problem from the other side.",
         "Four (or three) equally weighted airport stations only roughly represent a service area spanning several states.",
         "The data are load only, so we cannot explain demand beyond calendar and weather effects. Outages such as the 2012 "
         "derecho and any changes to PJM zone boundaries appear as unexplained shifts.",
         "The data end in August 2018, before remote work and the growth of data centres changed demand; the level "
         "drift we handle is gentle compared with what those changes have produced since.",
         "The test period covers January to early August only, so autumn performance is untested, and it contains few "
         "holidays.",
         "Hyperparameter searches were deliberately small (8 LightGBM settings, 3 SARIMA orders, 3 Prophet settings, one "
         "neural configuration per architecture). The best LightGBM setting stopped near its round limit, and Prophet's "
         "best trend setting sat at the edge of its grid, so both might improve slightly with a wider search.",
         "The neural networks were run with three seeds on AEP but one on PJME, and their significance tests use a "
         "single seed. An ensemble over seeds, which we did not use, would likely reduce their error slightly.",
         "Our spike rule (30% from the local median) left one probable recording error in the AEP training data, a "
         "one-hour jump to 15,488 MW on 27 December 2015 that the replication flagged. As one hour among about 107,000 "
         "training hours it should have no material effect, but a looser rule would have caught it."])

doc.add_heading("7. Conclusion", level=1)
if HAS_DL:
    bw = A.loc[best_week]
    para(f"Under one rolling-origin evaluation on 208 test origins, the best models forecast AEP load with a MAPE of "
         f"about {f2(min(bw['day MAPE'], lg['day MAPE']))}% day-ahead and {f2(bw['week MAPE'])}-{f2(lg['week MAPE'])}% "
         f"week-ahead, about {f1(A.at[best_naive_day,'day MAE']/bw['day MAE'])} and "
         f"{f1(A.at[best_naive_week,'week MAE']/bw['week MAE'])} times lower error than the best naive baselines. The "
         f"{SH(best_week)} had the lowest mean error, but LightGBM with temperature was statistically tied with it and "
         f"more robust in cold weather and on holidays. On PJM East the GRU and TCN were clearly best. Temperature removes "
         f"roughly half or more of the error of every learned model, and since we used observed temperatures, that half "
         f"is the part of the problem that depends on the quality of the weather forecast. For an operator, the practical "
         f"recommendation is a gradient-boosting model with seasonal lags and temperature features as the default, a "
         f"GRU alongside it where it proves better on that zone (or as an ensemble partner), and a harmonic-regression "
         f"SARIMA as a transparent benchmark, with effort spent on the weather inputs rather than on model complexity.")
else:
  para(f"Under one rolling-origin evaluation on 208 test origins, LightGBM with temperature forecast AEP load with a MAPE "
     f"of {f2(lg['day MAPE'])}% day-ahead and {f2(lg['week MAPE'])}% week-ahead, "
     f"{f1(A.at[best_naive_day,'day MAE']/lg['day MAE'])} and {f1(A.at[best_naive_week,'week MAE']/lg['week MAE'])} times "
     f"lower error than the best naive baselines, with SARIMA with Fourier terms a close and interpretable second. Temperature removes roughly half or more of the "
     f"error of every learned model, and since we used observed temperatures, that half is the part of the problem that "
     f"depends on the quality of the weather forecast. The same ranking holds on PJM East. For an operator, the practical "
     f"recommendation is a gradient-boosting model with seasonal lags and temperature features, benchmarked against a "
     f"harmonic-regression SARIMA, with effort spent on the weather inputs rather than on model complexity.")

doc.add_heading("Appendix: reproducibility", level=1)
para("The analysis is a sequence of six notebooks, each containing all the code it runs: 01 data preparation, "
     "02 exploratory analysis, 03 baselines, SARIMA and Prophet, 04 LightGBM, 05 deep learning (GPU, Colab) and "
     "06 evaluation. All forecasts are saved in results/forecasts/ as origin-by-horizon arrays and scored only in notebook "
     "06. All tables in this report are in results/tables/ and all figures in results/figures/. Random seeds are fixed "
     "throughout. The README lists setup and run order."
     + (" The independent replication is notebooks/replication/AEP_independent_replication.ipynb; "
        "scripts/extract_replication.py collects its saved results into results/tables/07_replication_AEP.csv."
        if repl is not None else ""))

path = OUT / "Group2_Project2_Final_Report.docx"
doc.core_properties.author = "Group 2"
doc.core_properties.title = "Day-Ahead and Week-Ahead Forecasting of Hourly Electricity Demand"
doc.core_properties.comments = ""
doc.save(path)
print("saved", path, "| deep learning included:", HAS_DL)
