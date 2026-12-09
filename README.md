# Day-Ahead and Week-Ahead Forecasting of Hourly Electricity Demand

**Group 2, Project 2:** Anshuman Singh, Gauri Govind Matkar, Naksha Kaveri Kuppanda Venu, Sarah LaRue

We forecast hourly electricity load for the AEP zone of the PJM grid at two horizons, the next 24 hours and the
next 168 hours, from every midnight in the test period. Naive baselines, SARIMA with Fourier terms, Prophet,
LightGBM and four neural networks (LSTM, GRU, TCN, patch Transformer) are compared under one rolling-origin
evaluation. Every learned model is run with and without hourly temperature, and the main comparison is repeated
on PJM East.

[Final report (PDF)](reports/Group2_Project2_Final_Report.pdf) ·
[Slides](reports/Group2_Project2_Slides.pptx) ·
[Topic proposal](docs/Group2_Project2_Topic_Proposal.pdf)

![Example test weeks: actual load and forecasts](results/figures/06_example_weeks.png)

## Key findings

- **GRU and LightGBM with temperature are the most accurate on AEP and statistically tied.** Week-ahead MAE is
  379 MW (2.48% MAPE) for the GRU and 389 MW for LightGBM; Diebold-Mariano p = 0.84 week-ahead, 0.80 day-ahead.
- **LightGBM is the safer choice for day-ahead work.** It is best in the first six hours, in winter and on
  holidays, and its worst test week (864 MW) is much milder than the networks' (1,189–1,535 MW, in the January
  2018 cold spell). It trains in under a minute on a laptop CPU.
- **On PJM East the TCN and GRU pull ahead**, 14% below LightGBM at week-ahead (p < 0.001).
- **Temperature is worth more than any change of model.** It cuts week-ahead MAE by 56–68% in every learned
  model on AEP. Because observed temperatures are used, this is an upper bound on what an operator using
  weather forecasts would see.
- **An independent rebuild by a team member confirms the results.** Built separately on the same data, split and
  origins, it matches our naive baselines to within 0.6 MW and our neural networks to within 11%. Its weaker
  LightGBM (+56%), which has no lag shorter than a day, shows that lag design matters as much as the algorithm.

## Results (AEP, test period)

| Model | Day-ahead MAE (MW) | Day-ahead MAPE | Week-ahead MAE (MW) | Week-ahead MAPE | Week MASE |
|---|---|---|---|---|---|
| Naive: same hour yesterday | 996 | 6.51% | 1,516 | 10.00% | 1.151 |
| Naive: 7-day same-hour mean | 1,240 | 8.13% | 1,387 | 9.14% | 1.053 |
| SARIMA + Fourier (with temp.) | 424 | 2.84% | 433 | 2.89% | 0.329 |
| Prophet (with temp.) | 662 | 4.27% | 655 | 4.25% | 0.497 |
| LightGBM (with temp.) | 346 | 2.28% | 389 | 2.59% | 0.295 |
| LightGBM (no temp.) | 664 | 4.24% | 1,060 | 6.87% | 0.805 |
| LSTM (with temp.)\* | 362 | 2.38% | 393 | 2.58% | 0.298 |
| **GRU (with temp.)\*** | **344** | **2.24%** | **379** | **2.48%** | **0.288** |
| TCN (with temp.)\* | 384 | 2.48% | 414 | 2.68% | 0.314 |
| Patch Transformer (with temp.)\* | 373 | 2.42% | 409 | 2.66% | 0.311 |

\* mean of three seeds. Full tables for both zones are in [`results/tables/`](results/tables) (`06_*.csv`).

## Repository structure

```
.
├── README.md
├── Makefile                 shortcuts to set up and run every step
├── requirements.txt
├── data/
│   ├── README.md            data sources and how to download them
│   ├── raw/                 Kaggle load files and NOAA weather files (not committed)
│   └── processed/           cleaned hourly table per zone (output of notebook 01)
├── notebooks/               the six project steps, with their code and saved outputs
│   └── replication/         a team member's independent re-implementation of the AEP study
├── results/
│   ├── figures/             every figure in the report
│   ├── tables/              every table in the report (CSV)
│   └── forecasts/           every model's validation and test forecasts (origins × 168 hours)
├── reports/                 final report (docx, PDF) and slides (pptx)
├── docs/                    topic proposal
└── scripts/
    ├── nbsrc/               plain-Python sources of the notebooks (jupytext)
    ├── build_notebook.sh    builds and runs a notebook from its source
    ├── build_report.py      builds the report from results/
    └── extract_replication.py  collects the replication's results into results/tables/07_*
```

## Project steps

The analysis is a sequence of notebooks; run them in order. Each notebook contains all the code it runs and saves
what the next one needs.

| # | Notebook | What it does | Runtime |
|---|---|---|---|
| 01 | [Data preparation](notebooks/01_data_preparation.ipynb) | DST repair, sorting, gap filling and spike repair with flags; NOAA station temperatures; holidays; split | ~10 s |
| 02 | [Exploratory analysis](notebooks/02_exploratory_analysis.ipynb) | trend, MSTL cycles, ACF/PACF, ADF/KPSS, load vs temperature, holidays, anomalies | ~1 min |
| 03 | [Baselines, SARIMA, Prophet](notebooks/03_baselines_and_statistical_models.ipynb) | rolling-origin harness, 4 naive baselines, dynamic harmonic regression with SARIMA errors, Prophet | ~6 min |
| 04 | [LightGBM](notebooks/04_lightgbm.ipynb) | direct multi-horizon model, leakage checks, random search, feature contributions by horizon | ~15 min |
| 05 | [Deep learning](notebooks/05_deep_learning.ipynb) | LSTM, GRU, TCN and patch Transformer; **run on a Colab GPU** (see below) | GPU, ~1–2 h |
| 06 | [Evaluation](notebooks/06_evaluation.ipynb) | headline metrics, error by horizon, season and peak, origin and seed spread, Diebold-Mariano tests, temperature effect, cost, second zone | ~30 s |
| R | [Independent replication](notebooks/replication/AEP_independent_replication.ipynb) | a separate implementation of the AEP study by a team member, compared with ours in report section 5.9 | GPU recommended |

## Quick start

```bash
git clone https://github.com/anshuman-dataverse/electricity-demand-forecasting.git
cd electricity-demand-forecasting
make setup        # .venv, requirements and the "Python (electricity)" Jupyter kernel
```

The cleaned data in `data/processed/` and all model forecasts in `results/forecasts/` are committed, so notebooks
02 to 06 can be opened or rerun straight away (`make eda`, `make baselines`, `make lightgbm`, `make evaluate`).
To rerun notebook 01 from scratch, download the raw files first as described in [`data/README.md`](data/README.md),
then `make data`. `make help` lists every target.

### Running notebook 05 on Colab

1. In the top level of Google Drive ("My Drive"), create an `electricity_project` folder holding `data/processed/`
   and `notebooks/05_deep_learning.ipynb` from this repository.
2. Open the notebook in Colab and choose a GPU runtime (a T4 is enough).
3. Run all cells. Every finished run is saved to Drive, so after a disconnect you can run all again and finished
   runs are skipped.
4. Unzip the downloaded `dl_outputs.zip` into the repository, which adds `results/forecasts/*/lstm_*` etc. and
   `results/tables/05_*`. Then rerun notebook 06.

## Evaluation procedure

| Split | Period | Use |
|---|---|---|
| Training | start of series (AEP Oct 2004, PJME Jan 2002) to 31 Dec 2016 | fitting |
| Validation | 2017, 359 midnight origins | model and hyperparameter choice, early stopping |
| Test | 1 Jan to 27 Jul 2018, 208 midnight origins | one final evaluation; models refit on data to end of 2017 |

At each origin *T* a model forecasts *T*+1 h to *T*+168 h using only data up to *T*. Day-ahead is scored on hours
1–24, week-ahead on hours 1–168. MASE is relative to the in-sample same-hour-last-week forecast. Temperatures are
observed values, so the results with temperature are an upper bound on what an operator with weather forecasts
could achieve.

## Data

Hourly load from PJM Interconnection via the Kaggle dataset
[hourly-energy-consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption), and hourly
temperature from NOAA's Integrated Surface Database (ISD-Lite). See [`data/README.md`](data/README.md).
