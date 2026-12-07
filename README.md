# Interpretable Machine Learning for Post-Transplant Kidney Graft Monitoring

Code for the paper *"Interpretable Machine Learning for Post-Transplant Kidney Graft Monitoring"*, submitted to the
International Journal of Intelligent Systems and Applications (IJISA).

At each routine follow-up visit of a kidney transplant recipient, the model estimates the probability that the
graft fails (death-censored) within the next 12 months. It is built from the UNOS Standard Transplant Analysis and
Research (STAR) files, with a landmark design that uses only the information available at each visit. The
repository also contains a Streamlit prototype that runs the final nine-feature model and explains each prediction
with SHAP.

> **Research prototype.** The tool has not been validated for clinical use and must not be used to make
> treatment decisions.

## Main results (held-out test set)

| | Value |
|---|---|
| Cohort | 1,114,463 follow-up visits of 220,214 adult kidney-alone recipients, transplanted 2012–2023 |
| Outcome | Death-censored graft failure within 12 months (event rate 1.6%) |
| Best model (XGBoost, 32 features) | AUC-ROC 0.910 (95% CI 0.904–0.915), PR-AUC 0.361, Brier score after recalibration 0.0123 |
| Temporal validation (train 2012–2018, test 2019–2023) | AUC-ROC 0.880 |
| Transplant-time variables only | AUC-ROC 0.686 |
| Tool model (XGBoost, 9 features, no ethnicity) | AUC-ROC 0.905 |

The full set of results is written to `results/RESULTS_SUMMARY.json` when the notebooks are run.

## Repository structure

```
├── notebooks/
│   ├── 01_extract_transplants.ipynb             KIDPAN_DATA.DAT -> data/kidney_tx_cohort.parquet
│   ├── 02_extract_followup.ipynb                KIDNEY_FOLLOWUP_DATA.DAT -> data/followup_visits.parquet
│   ├── 03_build_landmarks.ipynb                 landmark rows, 12-month outcome, leakage screens -> data/landmarks.parquet
│   └── 04_model_training_and_evaluation.ipynb   12 models, evaluation, SHAP, GraftRiskThreshold, tool model
├── tool/
│   ├── graft_model.py                           loads the fitted objects and makes predictions
│   └── kidney_graft_monitor.py                  Streamlit interface
├── data/                                        your local copy of the data (not tracked by git)
├── results/                                     tables, figures and fitted objects (not tracked by git)
├── requirements.txt
└── README.md
```

## Data

The data are the UNOS STAR files for kidney, pancreas and kidney–pancreas transplantation (files created from data as
of 2 January 2026, covering transplants up to 31 December 2025). They are available to researchers from the United
Network for Organ Sharing / Organ Procurement and Transplantation Network under a data use agreement.
**No patient-level data are included in this repository, and none may be shared.**

Two files are used:

* `KIDPAN_DATA.DAT`: one row per transplant (recipient, donor and graft outcome variables)
* `Individual Follow-up Records/KIDNEY_FOLLOWUP_DATA.DAT`: one row per follow-up form

The `.DAT` files are tab-delimited and have no header row. Before running notebooks 01 and 02, save the column names
of each file (in file order, comma-separated on one line) as `data/KIDPAN_DATA_columns.csv` and
`data/KIDNEY_FOLLOWUP_DATA_columns.csv`. The column order is given in the format files that come with the STAR
delivery. Then set `STAR_DIR` in the first code cell of notebooks 01 and 02 to the folder that holds the files.

## How to run

1. Install Python 3.11 or later and the packages:
   ```
   pip install -r requirements.txt
   ```
2. Run the notebooks in order, from the `notebooks/` folder:
   01 → 02 → 03 → 04. Notebooks 01–03 take a few minutes; the grid search in notebook 04 takes several hours on a
   laptop CPU (the results in the paper were produced on a 16-core laptop with 16 GB RAM and no GPU).
3. Start the tool from the repository folder:
   ```
   streamlit run tool/kidney_graft_monitor.py
   ```
   The tool reads `results/tool_artifacts.pkl`, which notebook 04 creates.

## Method in brief

* **Landmark design.** Every routine visit of a functioning graft (6 months, 1 year, then yearly up to 10 years) is a
  landmark. Predictors use only that visit and earlier visits; forms filed after graft failure (codes 800–811) and
  forms 998/999 are removed before any feature is computed. A failure within 7 days of death is counted as death.
* **Split.** By recipient, 72% training, 8% validation, 20% test; no recipient appears in two partitions.
* **Preprocessing** (fitted on training data only): missing-value flags for variables with more than 5% missing,
  MICE imputation, standardisation, VIF screening (threshold 10), one-hot encoding.
* **Models.** Logistic regression, ridge, SGD, linear SVC, decision tree, random forest, extra trees, histogram
  gradient boosting, Gaussian naive Bayes, KNN, XGBoost and LightGBM, tuned by 5-fold grid search grouped by patient,
  with class weighting.
* **Evaluation.** AUC-ROC with DeLong confidence intervals and paired tests, PR-AUC, threshold chosen by Youden's index
  on the validation set, isotonic recalibration and Brier score, temporal validation, ablation and a leakage audit.
* **Interpretation.** SHAP (TreeSHAP) and an age-stratified GraftRiskThreshold algorithm based on Wilson confidence
  bounds.
* **Tool model.** The nine features kept are current creatinine, its ratio to the lowest earlier value, its change since
  the previous visit, recipient age, hospitalisation since the previous visit, dialysis years before transplant,
  primary kidney diagnosis, functional status (Karnofsky) and sex. Notebook 04 (Section 14) checks that the tool gives
  exactly the same score as the model.

All random seeds are set to 42.

## Citation

If you use this code, please cite the paper (details will be added after publication).

## Contact

Dr. Ch. Rajendra Babu, Department of Artificial Intelligence and Data Science,
Lakireddy Bali Reddy College of Engineering, Mylavaram, India.
