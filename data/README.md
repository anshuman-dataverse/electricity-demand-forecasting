# Data

## `raw/` (not in the repository)

| Source | Files | How to get them |
|---|---|---|
| PJM hourly load, via Kaggle ([hourly-energy-consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)) | `AEP_hourly.csv`, `PJME_hourly.csv` | download the dataset and unzip it into `data/raw/`; only these two files are used |
| NOAA Integrated Surface Database, ISD-Lite | `isd/USAF-WBAN-YEAR.gz` | notebook 01 downloads them from the public `noaa-isd-pds` bucket if they are missing |

Weather stations (equal weights, averaged into one hourly temperature per zone):

| Zone | Stations (USAF-WBAN) |
|---|---|
| AEP | Columbus OH 724280-14821, Charleston WV 724140-13866, Fort Wayne IN 725330-14827, Roanoke VA 724110-13741 |
| PJME | Philadelphia PA 724080-13739, Newark NJ 725020-14734, Baltimore MD 724060-93721 |

## `processed/` (in the repository)

`AEP.parquet` and `PJME.parquet` are the output of notebook 01: a complete hourly index (local time, daylight-saving
repaired), the load in MW (`load`), the zone temperature in °C and its 24-hour mean (`temp`, `temp_24h`), holiday and
bridge-day flags, and a `flag_*` column for every kind of value that was averaged, filled or repaired. They are included so that notebooks 02 to 06 run without the raw downloads.
