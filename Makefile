PY      := .venv/bin/python
RUN_NB  := $(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1

.PHONY: help setup data eda baselines lightgbm evaluate all report

help:
	@echo "make setup      create .venv, install requirements and the Jupyter kernel"
	@echo "make data       01 data preparation (needs data/raw, see data/README.md)"
	@echo "make eda        02 exploratory analysis"
	@echo "make baselines  03 naive baselines, SARIMA and Prophet"
	@echo "make lightgbm   04 LightGBM"
	@echo "make evaluate   06 evaluation (needs the 05 outputs from Colab)"
	@echo "make all        01-04 and 06 in order; 05 runs on a Colab GPU (see README)"
	@echo "make report     rebuild reports/ (docx and PDF) from results/"

setup:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt
	$(PY) -m ipykernel install --user --name electricity --display-name "Python (electricity)"

data:
	cd notebooks && ../$(RUN_NB) 01_data_preparation.ipynb
eda:
	cd notebooks && ../$(RUN_NB) 02_exploratory_analysis.ipynb
baselines:
	cd notebooks && ../$(RUN_NB) 03_baselines_and_statistical_models.ipynb
lightgbm:
	cd notebooks && ../$(RUN_NB) 04_lightgbm.ipynb
evaluate:
	cd notebooks && ../$(RUN_NB) 06_evaluation.ipynb

all: data eda baselines lightgbm evaluate

report:
	$(PY) scripts/build_report.py
	soffice --headless --convert-to pdf --outdir reports reports/Group2_Project2_Final_Report.docx
