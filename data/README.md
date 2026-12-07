# data/

Put your local files here. Nothing in this folder is uploaded to GitHub (see `.gitignore`).

Needed before running the notebooks:

* `KIDPAN_DATA_columns.csv`: column names of `KIDPAN_DATA.DAT`, in file order, comma-separated on one line
* `KIDNEY_FOLLOWUP_DATA_columns.csv`: column names of `KIDNEY_FOLLOWUP_DATA.DAT`, in the same format

Created by the notebooks:

* `kidney_tx_cohort.parquet` (notebook 01)
* `followup_visits.parquet` (notebook 02)
* `landmarks.parquet` and `landmark_summary.json` (notebook 03)

The STAR `.DAT` files themselves can stay where they are; set `STAR_DIR` in notebooks 01 and 02.
