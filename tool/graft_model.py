"""
graft_model.py: model logic for the Kidney Transplant Health Monitor.

Loads results/tool_artifacts.pkl written by notebooks/04_model_training_and_evaluation.ipynb
(Sections 9-11) and uses the nine-feature XGBoost model exactly as it was trained:

    raw row  ->  prep.transform()  ->  keep the model's columns  ->  XGBoost
             ->  raw probability   ->  isotonic calibrator       ->  12-month risk

There are no hand-written scoring rules: every number shown by the tool comes from the
trained model, its calibrator, or the GraftRiskThreshold table computed on the
training patients.
"""
import os
import pickle
import __main__
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# The preprocessing object was pickled from the notebook, where its class lived
# in __main__. Streamlit does not run this file as __main__, so the same class
# (identical transform) is defined here and registered before unpickling.
# ─────────────────────────────────────────────────────────────────────────────
class Prep:
    def transform(self, X, scaled=True):
        Xi = self.imp.transform(X[self.num_cols].values.astype(float))
        Xs = self.sc.transform(Xi) if scaled else Xi
        idx = [self.num_cols.index(c) for c in self.num_keep]
        return np.hstack([Xs[:, idx], X[self.flag_cols].isna().values.astype(float),
                          self.ohe.transform(X[self.cat_cols].astype(str))]).astype(np.float32)


if not hasattr(__main__, "Prep"):
    __main__.Prep = Prep


# ─────────────────────────────────────────────────────────────────────────────
# Labels
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_LABELS = {
    "CREAT": "Serum creatinine (current visit)",
    "CREAT_RATIO_NADIR": "Creatinine / best previous creatinine",
    "CREAT_DELTA": "Creatinine change since previous visit",
    "AGE": "Recipient age",
    "HOSP": "Hospitalised since last visit",
    "DIAL_YEARS_PRETX": "Dialysis years before transplant",
    "DIAG_KI": "Primary kidney diagnosis",
    "ETHCAT": "Ethnicity category",
    "KPS": "Functional status (Karnofsky)",
    "GENDER": "Sex",
    "PRIOR_HOSP_COUNT": "Number of previous hospitalisations",
}

# UNOS STAR ETHCAT codes
ETHCAT_LABELS = {"1": "White, non-Hispanic", "2": "Black, non-Hispanic", "4": "Hispanic/Latino",
                 "5": "Asian, non-Hispanic", "6": "American Indian/Alaska Native",
                 "7": "Native Hawaiian/Other Pacific Islander", "9": "Multiracial",
                 "998": "Unknown", "Other": "Other (grouped)", "Missing": "Not recorded"}
HOSP_LABELS = {"N": "No", "Y": "Yes", "U": "Unknown", "Missing": "Not recorded", "Other": "Other"}
GENDER_LABELS = {"M": "Male", "F": "Female", "Missing": "Not recorded", "Other": "Other"}
# DIAG_KI descriptions from the STAR data dictionary (format ALL_DGN).
DIAG_LABELS = {
    "3001": "Membranous glomerulonephritis", "3004": "IgA nephropathy",
    "3006": "Focal segmental glomerulosclerosis (FSGS)", "3007": "Chronic pyelonephritis / reflux nephropathy",
    "3008": "Polycystic kidney disease", "3009": "Nephritis", "3018": "Systemic lupus erythematosus",
    "3031": "Alport syndrome", "3034": "Malignant hypertension", "3037": "Retransplant / previous graft failure",
    "3040": "Hypertensive nephrosclerosis", "3041": "Chronic glomerulonephritis, unspecified",
    "3048": "Calcineurin-inhibitor nephrotoxicity", "3052": "Congenital obstructive uropathy",
    "3054": "Granulomatosis with polyangiitis (Wegener's)", "3069": "Diabetes mellitus, type 1",
    "3070": "Diabetes mellitus, type 2", "3072": "Hepatorenal syndrome", "999": "Other (specified on form)",
    "Other": "Other diagnosis (grouped, <0.5% each)", "Missing": "Not recorded"}

AGE_GROUPS = [("18\u201334", 18, 35), ("35\u201349", 35, 50), ("50\u201364", 50, 65), ("65+", 65, 200)]


def age_group(age):
    for lab, lo, hi in AGE_GROUPS:
        if lo <= age < hi:
            return lab
    return None


def level_label(col, code):
    code = str(code)
    table = {"ETHCAT": ETHCAT_LABELS, "HOSP": HOSP_LABELS, "GENDER": GENDER_LABELS, "DIAG_KI": DIAG_LABELS}.get(col, {})
    if code in table:
        return table[code]
    return f"Diagnosis code {code}" if col == "DIAG_KI" else code


def _num(v):
    try:
        v = float(v)
        return None if np.isnan(v) else v
    except (TypeError, ValueError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper
# ─────────────────────────────────────────────────────────────────────────────
class GraftModel:
    """use_racefree=True (default): the nine-feature tool model without ethnicity (notebook 04, Section 11).
    use_racefree=False: the ten-feature compact model with ethnicity (notebook 04, Section 10)."""
    def __init__(self, path, use_racefree=True):
        with open(path, "rb") as fh:
            art = pickle.load(fh)
        pre = "racefree" if use_racefree else "compact"
        keys = [f"{pre}_model", f"{pre}_features", f"{pre}_calibrator", f"{pre}_threshold", f"{pre}_cols"]
        missing = [k for k in ["prep"] + keys if k not in art]
        if missing:
            raise KeyError(f"tool_artifacts.pkl has no {missing}. Run Sections 9-11 of notebook 04 first.")
        self.art = art
        self.variant = pre
        self.prep = art["prep"]
        self.model = art[f"{pre}_model"]
        self.features = list(art[f"{pre}_features"])
        self.calibrator = art[f"{pre}_calibrator"]
        self.threshold = float(art[f"{pre}_threshold"])
        self.medians = art.get("medians", {})
        self.cat_levels = art.get("cat_levels", {})
        self.grt = pd.DataFrame(art.get("graftriskthreshold", []))

        # encoded columns used by the model (indices into the prep.transform output)
        cols = art.get(f"{pre}_cols")
        if cols is None:
            cols = [i for i, s in enumerate(self.prep.source) if s in self.features]
        cols = list(cols)
        if cols and isinstance(cols[0], str):
            cols = [self.prep.names.index(c) for c in cols]
        self.cols = [int(c) for c in cols]
        self.col_names = [self.prep.names[i] for i in self.cols]
        self.col_source = [self.prep.source[i] for i in self.cols]

        n_in = getattr(self.model, "n_features_in_", len(self.cols))
        if n_in != len(self.cols):
            raise ValueError(f"The model expects {n_in} inputs but {len(self.cols)} encoded columns were found.")

        # population baseline (training event rate) for "times average" display
        self.baseline = None
        if not self.grt.empty:
            r = self.grt[(self.grt["Age group"] == "All ages")]
            if len(r):
                self.baseline = _num(r.iloc[0]["Baseline rate %"])

    # categorical levels the model knows, for the drop-down menus
    def levels(self, col):
        lv = [str(v) for v in self.cat_levels.get(col, [])]
        if not lv and hasattr(self.prep, "ohe"):
            i = self.prep.cat_cols.index(col)
            lv = [str(v) for v in self.prep.ohe.categories_[i]]
        return lv

    def _row(self, p):
        """Build one raw row with every column prep expects. The model's inputs come
        from the form; the other columns are not used by the model."""
        # Notebook 03 stores creatinine and the derived features as float32;
        # compute them the same way so the tool matches the trained model exactly.
        f32 = lambda v: None if v is None else np.float32(v)
        creat, prev, best = f32(p["CREAT"]), f32(p.get("CREAT_PREV")), f32(p.get("CREAT_NADIR_PRIOR"))
        row = {c: np.nan for c in self.prep.num_cols}
        row.update({
            "CREAT": creat,
            "CREAT_DELTA": np.float32(creat - prev) if prev is not None else np.nan,
            "CREAT_RATIO_NADIR": np.float32(creat / best) if best else np.nan,
            "CREAT_NADIR_PRIOR": best if best is not None else np.nan,
            "CREAT_MAX_PRIOR": p.get("CREAT_MAX_PRIOR", prev) if prev is not None else np.nan,
            "AGE": p["AGE"],
            "DIAL_YEARS_PRETX": p.get("DIAL_YEARS_PRETX", np.nan),
            "KPS": p.get("KPS", np.nan) if p.get("KPS") is not None else np.nan,
        })
        for c in self.prep.cat_cols:
            lv = self.levels(c)
            default = "Missing" if "Missing" in lv else (lv[0] if lv else "Missing")
            row[c] = str(p.get(c, default))
        row = {k: v for k, v in row.items() if k in self.prep.num_cols or k in self.prep.cat_cols}
        return pd.DataFrame([row])

    def _encode(self, df):
        return self.prep.transform(df)[:, self.cols]

    def raw_prob(self, X):
        return self.model.predict_proba(X)[:, 1]

    def calibrated(self, raw):
        return np.clip(self.calibrator.predict(raw), 0, 1)

    def predict(self, p):
        X = self._encode(self._row(p))
        raw = float(self.raw_prob(X)[0])
        risk = float(self.calibrated(np.array([raw]))[0])
        return {"raw": raw, "risk": risk, "flag": raw >= self.threshold, "X": X}

    def contributions(self, X):
        """Per-patient SHAP values (log-odds of the model's raw score), summed per clinical feature."""
        try:
            import xgboost as xgb
            phi = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
            vals, bias = phi[:-1], float(phi[-1])
        except Exception:
            import shap
            ex = shap.TreeExplainer(self.model)
            sv = np.asarray(ex.shap_values(X))
            sv = sv[1] if sv.ndim == 3 and sv.shape[0] == 2 else sv
            vals = sv.reshape(-1)[:len(self.cols)]
            ev = ex.expected_value
            bias = float(np.ravel(ev)[-1])
        agg = {}
        for s, v in zip(self.col_source, vals):
            agg[s] = agg.get(s, 0.0) + float(v)
        return dict(sorted(agg.items(), key=lambda kv: -abs(kv[1]))), bias

    def creatinine_curve(self, p, grid=None):
        """Model-computed risk for this patient if only the current creatinine changed
        (change-since-previous and ratio-to-best are recomputed from it)."""
        grid = np.round(np.linspace(0.5, 6.0, 111), 3) if grid is None else grid
        rows = []
        for c in grid:
            q = dict(p)
            q["CREAT"] = float(c)
            rows.append(self._row(q))
        X = self._encode(pd.concat(rows, ignore_index=True))
        raw = self.raw_prob(X)
        # creatinine at which this patient would cross the model's alert threshold:
        # the lowest value above which the score stays over the threshold (brief crossings at
        # implausibly low creatinine, where ratio and change fall outside the training range, are ignored)
        above = raw >= self.threshold
        cross = None
        if above[-1]:
            below_idx = np.where(~above)[0]
            cross = float(grid[0]) if len(below_idx) == 0 else float(grid[below_idx[-1] + 1])
        return grid, self.calibrated(raw), cross

    def threshold_alerts(self, p, prior_hosp=None):
        """GraftRiskThreshold rules for the patient's age group (computed on training data)."""
        if self.grt.empty:
            return [], None
        grp = age_group(p["AGE"])
        sub = self.grt[self.grt["Age group"] == grp]
        values = {
            "Serum creatinine (current visit)": p["CREAT"],
            "Creatinine / best previous creatinine": (p["CREAT"] / p["CREAT_NADIR_PRIOR"]) if p.get("CREAT_NADIR_PRIOR") else None,
            "Creatinine change since previous visit": (p["CREAT"] - p["CREAT_PREV"]) if p.get("CREAT_PREV") is not None else None,
            "Functional status (Karnofsky)": p.get("KPS"),
            "Number of previous hospitalisations": prior_hosp,
            "Dialysis years before transplant": p.get("DIAL_YEARS_PRETX"),
        }
        out = []
        for _, r in sub.iterrows():
            tau = _num(r.get("Threshold \u03c4"))
            if tau is None or r["Marker"] not in values:
                continue
            v = values[r["Marker"]]
            hit = None if v is None else (v >= tau if r["Direction"] == "DIRECT" else v <= tau)
            out.append({"marker": r["Marker"], "value": v, "tau": tau, "direction": r["Direction"], "hit": hit,
                        "rate_beyond": _num(r.get("Rate beyond \u03c4 %")), "rate_otherwise": _num(r.get("Rate otherwise %")),
                        "lift": _num(r.get("Lift")), "baseline": _num(r.get("Baseline rate %"))})
        return out, grp


def find_artifacts(here=None):
    here = here or os.path.dirname(os.path.abspath(__file__))
    for p in [os.path.join(here, "tool_artifacts.pkl"),
              os.path.join(here, "results", "tool_artifacts.pkl"),
              os.path.join(here, "..", "results", "tool_artifacts.pkl")]:
        if os.path.exists(p):
            return p
    return None
