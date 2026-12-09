"""Collect the AEP test metrics saved in the independent replication notebook into a results table.

The replication notebook (notebooks/replication/AEP_independent_replication.ipynb) prints its results table but
does not save its forecasts, so this script reads that printed table from the notebook's saved output and lines it
up with our own test metrics.

usage: python scripts/extract_replication.py
writes: results/tables/07_replication_AEP.csv
"""
import json
from io import StringIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks" / "replication" / "AEP_independent_replication.ipynb"
OURS = ROOT / "results" / "tables" / "06_test_metrics_AEP.csv"
OUT = ROOT / "results" / "tables" / "07_replication_AEP.csv"

# replication model name -> our model key (the 4-week moving average has no counterpart in our study)
NAME_TO_KEY = {
    "Naive (last value)": "naive_last", "Naive (same hour, 1 day)": "naive_day",
    "Naive (same hour, 1 week)": "naive_week",
    "SARIMA + Fourier": "sarima_notemp", "SARIMA + Fourier + temp": "sarima_temp",
    "Prophet": "prophet_notemp", "Prophet + temp": "prophet_temp",
    "LightGBM": "lgbm_notemp", "LightGBM + temp": "lgbm_temp",
    "LSTM": "lstm_notemp", "LSTM + temp": "lstm_temp", "GRU": "gru_notemp", "GRU + temp": "gru_temp",
    "TCN": "tcn_notemp", "TCN + temp": "tcn_temp",
    "Transformer": "patchtst_notemp", "Transformer + temp": "patchtst_temp",
}


def results_table(nb_path):
    """The model-by-task metrics table that the replication notebook displays (MAE, RMSE, MAPE, sMAPE, MASE)."""
    nb = json.loads(nb_path.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and "results.pivot(index='Model'" in "".join(cell["source"]):
            html = "".join(cell["outputs"][0]["data"]["text/html"])
            return pd.read_html(StringIO(html), header=[0, 1], index_col=0)[0]
    raise ValueError("results table not found in the replication notebook")


rep = results_table(NB)
rep.index = rep.index.map(lambda s: str(s).strip())
rep = rep[rep.index.isin(NAME_TO_KEY)]
day, week = "Day-ahead (1–24 h)", "Week-ahead (1–168 h)"

ours = pd.read_csv(OURS).set_index("key")
rows = []
for name, key in NAME_TO_KEY.items():
    rows.append({
        "key": key, "model": ours.at[key, "model"], "replication name": name,
        "ours day MAE": ours.at[key, "day MAE"], "replication day MAE": rep.at[name, ("MAE", day)],
        "ours week MAE": ours.at[key, "week MAE"], "replication week MAE": rep.at[name, ("MAE", week)],
        "ours week MAPE": ours.at[key, "week MAPE"], "replication week MAPE": rep.at[name, ("MAPE", week)],
    })
out = pd.DataFrame(rows)
out["week MAE difference %"] = 100 * (out["replication week MAE"] / out["ours week MAE"] - 1)
out.to_csv(OUT, index=False)
print(out.round(1).to_string(index=False))
print("wrote", OUT)
