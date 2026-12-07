"""
Kidney Post-Transplant Health Monitor (Streamlit)

Estimates the risk that a kidney graft fails within the next 12 months, at a
routine follow-up visit, using the nine-feature XGBoost model (no ethnicity) trained in
notebooks/04_model_training_and_evaluation.ipynb on UNOS STAR follow-up records
(transplants 2012-2023).

Run:   streamlit run tool/kidney_graft_monitor.py
Needs: graft_model.py in the same folder, and results/tool_artifacts.pkl
       (or tool_artifacts.pkl next to this file).
Research prototype: not validated for clinical decisions.
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from graft_model import GraftModel, find_artifacts, level_label, FEATURE_LABELS

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Kidney Transplant Health Monitor", page_icon="🩺",
                   layout="wide", initial_sidebar_state="collapsed")

# ─────────────────────────────────────────────────────────────────────────────
# Page style (dark theme)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #0D1117 !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 3rem 2.5rem !important; max-width: 1300px; }
.page-header { background: linear-gradient(135deg, #0F3460 0%, #16213E 50%, #1A1A2E 100%);
  border: 1px solid #30363D; border-radius: 16px; padding: 1.6rem 2.2rem; margin-bottom: 1.5rem; }
.page-header h1 { font-size: 1.9rem; color: #FFFFFF !important; margin: 0 0 0.3rem 0; }
.page-header p { color: #8B949E !important; font-size: 0.88rem; margin: 0; }
.sec-hdr { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1.5px;
  color: #63B3ED !important; border-bottom: 1px solid #21262D; padding-bottom: 0.5rem; margin: 1.3rem 0 0.9rem 0; }
.kpi { background: #161B22; border-radius: 12px; padding: 1.1rem 0.8rem; border: 1px solid #21262D;
  text-align: center; margin-bottom: 1rem; }
.kpi-value { font-size: 1.9rem; font-weight: 800; line-height: 1.1; margin-bottom: 0.25rem; }
.kpi-label { font-size: 0.68rem; color: #6E7681 !important; text-transform: uppercase; letter-spacing: 0.8px; font-weight: 600; }
.kpi-red { color: #FC8181 !important; } .kpi-orange { color: #F6AD55 !important; }
.kpi-green { color: #68D391 !important; } .kpi-blue { color: #63B3ED !important; }
.risk-banner { border-radius: 10px; padding: 1rem 1.3rem; margin: 0.6rem 0; font-size: 0.92rem; line-height: 1.6; color: #F0F6FC !important; }
.risk-high { background: rgba(252,129,129,0.12); border-left: 4px solid #FC8181; }
.risk-low  { background: rgba(104,211,145,0.12); border-left: 4px solid #68D391; }
.thr-row { display: flex; align-items: center; justify-content: space-between; padding: 0.75rem 1rem;
  border-radius: 10px; margin-bottom: 0.5rem; border: 1px solid #21262D; background: #161B22; }
.thr-flag-red { border-color: rgba(252,129,129,0.4); background: rgba(252,129,129,0.07); }
.thr-flag-green { border-color: rgba(104,211,145,0.3); background: rgba(104,211,145,0.06); }
.thr-flag-grey { border-color: #30363D; }
.thr-name { font-weight: 600; font-size: 0.87rem; color: #E2E8F0 !important; }
.thr-val { font-size: 0.78rem; color: #8B949E !important; margin-top: 2px; }
.thr-badge { font-size: 0.68rem; font-weight: 700; padding: 4px 10px; border-radius: 20px; text-transform: uppercase; white-space: nowrap; }
.badge-danger { background: rgba(252,129,129,0.2); color: #FC8181 !important; border: 1px solid rgba(252,129,129,0.3); }
.badge-ok { background: rgba(104,211,145,0.2); color: #68D391 !important; border: 1px solid rgba(104,211,145,0.3); }
.badge-grey { background: rgba(139,148,158,0.15); color: #8B949E !important; border: 1px solid #30363D; }
label, .stMarkdown p, .stMarkdown span, p { color: #C9D1D9 !important; }
.stMarkdown strong { color: #E2E8F0 !important; }
.stButton > button { background: linear-gradient(135deg, #1D4ED8, #2563EB) !important; color: #FFFFFF !important;
  border: none !important; border-radius: 10px !important; font-weight: 700 !important; width: 100% !important; }
.placeholder-box { background: #161B22; border: 1px dashed #30363D; border-radius: 14px; padding: 3rem 2rem; text-align: center; }
.footer { text-align: center; color: #6E7681 !important; font-size: 0.74rem; margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #21262D; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load model + study summary
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load():
    path = find_artifacts()
    if path is None:
        return None, None, "tool_artifacts.pkl not found. Put it in a 'results' folder next to this file."
    try:
        gm = GraftModel(path)
    except Exception as e:
        return None, None, f"Could not load {path}: {e}"
    summary = None
    js = os.path.join(os.path.dirname(path), "RESULTS_SUMMARY.json")
    if os.path.exists(js):
        try:
            with open(js, encoding="utf-8") as fh:
                summary = json.load(fh)
        except Exception:
            summary = None
    return gm, summary, None


def dark_style():
    plt.rcParams.update({
        "figure.facecolor": "#161B22", "axes.facecolor": "#1C2128", "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#C9D1D9", "xtick.color": "#8B949E", "ytick.color": "#8B949E", "text.color": "#E2E8F0",
        "grid.color": "#21262D", "axes.titlecolor": "#F0F6FC", "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "legend.facecolor": "#161B22", "legend.edgecolor": "#30363D", "legend.labelcolor": "#C9D1D9"})


def pct(x):
    return "<0.1%" if x < 0.001 else f"{x*100:.1f}%"


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────
def plot_contributions(contrib, display_values):
    dark_style()
    items = list(contrib.items())[::-1]
    labels = [f"{FEATURE_LABELS.get(k, k)}\n= {display_values.get(k, '')}" for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#FC8181" if v > 0 else "#68D391" for v in vals]
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(items) + 1.2))
    ax.barh(labels, vals, color=colors, height=0.6, zorder=3)
    ax.axvline(0, color="#8B949E", lw=1.4, zorder=4)
    for i, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=9, color="#FC8181" if v > 0 else "#68D391", fontweight="bold")
    lim = max(0.3, max(abs(v) for v in vals) * 1.35)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("SHAP contribution (log-odds)   ← lowers risk  |  raises risk →", color="#8B949E")
    ax.tick_params(axis="y", labelsize=8.5, colors="#C9D1D9")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    fig.tight_layout()
    return fig


def plot_curve(grid, risk, patient_creat, patient_risk, cross, grt_tau, baseline):
    dark_style()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(grid, risk * 100, color="#63B3ED", lw=2.8, zorder=4, label="Model-estimated 12-month risk for this patient")
    if baseline is not None:
        ax.axhline(baseline, color="#8B949E", ls="--", lw=1.3, label=f"Average risk in training data ({baseline:.1f}%)")
    if cross is not None:
        ax.axvline(cross, color="#F6AD55", ls="-.", lw=1.6, label=f"Model alert threshold crossed at {cross:.2f} mg/dL")
    if grt_tau is not None:
        ax.axvline(grt_tau, color="#FC8181", ls=":", lw=2.0, label=f"GraftRiskThreshold τ for age group ({grt_tau:.2f} mg/dL)")
    ax.scatter([patient_creat], [patient_risk * 100], s=170, color="#FFFFFF", edgecolor="#63B3ED", lw=2.5, zorder=6,
               label=f"This visit: {patient_creat:.2f} mg/dL → {pct(patient_risk)}")
    ax.set_xlabel("Serum creatinine at this visit (mg/dL)")
    ax.set_ylabel("12-month graft-failure risk (%)")
    ax.set_xlim(grid.min(), grid.max())
    ax.set_ylim(0, max(5, float(np.nanmax(risk)) * 100 * 1.1))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.85)
    fig.tight_layout()
    return fig


def thr_card(name, val_str, rule_str, hit, extra):
    if hit is None:
        cls, badge, txt = "thr-flag-grey", "badge-grey", "Not entered"
    elif hit:
        cls, badge, txt = "thr-flag-red", "badge-danger", "Beyond threshold"
    else:
        cls, badge, txt = "thr-flag-green", "badge-ok", "Within threshold"
    st.markdown(f"""<div class="thr-row {cls}"><div><div class="thr-name">{name}</div>
        <div class="thr-val">{val_str} &nbsp;·&nbsp; {rule_str}<br>{extra}</div></div>
        <span class="thr-badge {badge}">{txt}</span></div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
def main():
    gm, summary, err = load()
    st.markdown("""<div class="page-header"><h1>🩺 Kidney Transplant Health Monitor</h1>
        <p>Risk of graft failure within the next 12 months, estimated at a routine follow-up visit ·
        research prototype trained on UNOS STAR follow-up records</p></div>""", unsafe_allow_html=True)
    if err:
        st.error(err)
        st.stop()

    perf = (summary or {}).get("tool_model", {})

    left, right = st.columns([1, 1.45], gap="large")

    # ── Inputs ────────────────────────────────────────────────────────────
    with left:
        st.markdown('<div class="sec-hdr">Patient at this visit</div>', unsafe_allow_html=True)
        st.markdown("**Kidney function (serum creatinine, mg/dL)**")
        creat = st.number_input("Creatinine at this visit", 0.2, 20.0, 1.30, 0.05, format="%.2f")
        first = st.checkbox("No earlier creatinine value available", value=False)
        prev = best = None
        if not first:
            c1, c2 = st.columns(2)
            prev = c1.number_input("At previous visit", 0.2, 20.0, 1.25, 0.05, format="%.2f")
            best = c2.number_input("Lowest earlier value", 0.2, 20.0, 1.10, 0.05, format="%.2f",
                                   help="Best (lowest) creatinine recorded at any earlier follow-up visit.")
            if best > prev:
                st.warning("The lowest earlier value cannot be higher than the previous visit's value; "
                           "the previous value is used as the lowest.")
                best = prev
            st.caption(f"Change since previous visit: {creat - prev:+.2f} mg/dL · "
                       f"ratio to lowest earlier value: {creat / best:.2f}")

        st.markdown("**Clinical status**")
        hosp_lv = gm.levels("HOSP")
        hosp = st.selectbox("Hospitalised since last visit", hosp_lv,
                            index=hosp_lv.index("N") if "N" in hosp_lv else 0,
                            format_func=lambda c: level_label("HOSP", c))
        kps_opts = ["Unknown"] + list(range(100, 0, -10))
        kps = st.selectbox("Functional status (Karnofsky score)", kps_opts, index=2,
                           format_func=lambda v: v if v == "Unknown" else f"{v}%")
        kps = None if kps == "Unknown" else float(kps)

        st.markdown("**Recipient background**")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age (years)", 18, 90, 52, 1)
        sex_lv = gm.levels("GENDER")
        sex = c2.selectbox("Sex", sex_lv, format_func=lambda c: level_label("GENDER", c))
        dial = st.number_input("Years on dialysis before transplant (0 if pre-emptive)", 0.0, 30.0, 2.0, 0.25)
        diag_lv = gm.levels("DIAG_KI")
        diag = st.selectbox("Primary kidney diagnosis", diag_lv, format_func=lambda c: level_label("DIAG_KI", c))
        eth = None
        if "ETHCAT" in gm.features:
            eth_lv = gm.levels("ETHCAT")
            eth = st.selectbox("Ethnicity category (as recorded by UNOS)", eth_lv,
                               index=eth_lv.index("1") if "1" in eth_lv else 0,
                               format_func=lambda c: level_label("ETHCAT", c))
        with st.expander("Optional: for the threshold alerts only (not used by the model)"):
            n_hosp = st.number_input("Number of earlier follow-up visits with a hospitalisation", 0, 50, 0, 1)

        run = st.button("Estimate 12-month risk", use_container_width=True)
        if run:
            st.session_state["patient"] = {
                "CREAT": float(creat), "CREAT_PREV": prev, "CREAT_NADIR_PRIOR": best,
                "CREAT_MAX_PRIOR": max(prev, best) if prev is not None else None,
                "AGE": float(age), "GENDER": sex, "DIAG_KI": diag, "HOSP": hosp,
                "KPS": kps, "DIAL_YEARS_PRETX": float(dial)}
            if eth is not None:
                st.session_state["patient"]["ETHCAT"] = eth
            st.session_state["n_hosp"] = int(n_hosp)

    p = st.session_state.get("patient")

    # ── Headline result ───────────────────────────────────────────────────
    with right:
        st.markdown('<div class="sec-hdr">Result</div>', unsafe_allow_html=True)
        if p is None:
            st.markdown("""<div class="placeholder-box"><div style="font-size:2.6rem;">🩺</div>
                <div style="color:#63B3ED;font-size:1rem;font-weight:600;margin-top:0.6rem;">
                Enter the visit details and press <b>Estimate 12-month risk</b></div></div>""", unsafe_allow_html=True)
        else:
            res = gm.predict(p)
            risk, flag = res["risk"], res["flag"]
            st.session_state["res"] = res
            k1, k2, k3 = st.columns(3)
            col = "kpi-red" if flag else "kpi-green"
            k1.markdown(f'<div class="kpi"><div class="kpi-value {col}">{pct(risk)}</div>'
                        f'<div class="kpi-label">12-month failure risk</div></div>', unsafe_allow_html=True)
            if gm.baseline:
                ratio = risk * 100 / gm.baseline
                k2.markdown(f'<div class="kpi"><div class="kpi-value kpi-blue">{ratio:.1f}×</div>'
                            f'<div class="kpi-label">vs average ({gm.baseline:.1f}%)</div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="kpi"><div class="kpi-value {col}" style="font-size:1.45rem;white-space:nowrap;">{"Alert" if flag else "No alert"}</div>'
                        f'<div class="kpi-label">Model alert threshold</div></div>', unsafe_allow_html=True)

            sens, spec = perf.get("sensitivity"), perf.get("specificity")
            rule = (f" At this threshold the model flagged {sens*100:.0f}% of grafts that failed within 12 months "
                    f"and cleared {spec*100:.0f}% of those that did not, in the held-out test patients.") if sens else ""
            if flag:
                msg = (f"<b>Flagged for closer review.</b> The estimated probability that this graft fails within 12 months "
                       f"is {pct(risk)}.{rule} Most flagged patients will not lose their graft; the alert means "
                       f"this visit deserves a closer look (repeat creatinine, review of rejection, adherence and infection).")
                st.markdown(f'<div class="risk-banner risk-high">{msg}</div>', unsafe_allow_html=True)
            else:
                msg = (f"<b>Below the alert threshold.</b> The estimated probability that this graft fails within 12 months "
                       f"is {pct(risk)}.{rule} Continue routine follow-up.")
                st.markdown(f'<div class="risk-banner risk-low">{msg}</div>', unsafe_allow_html=True)

    if p is None:
        footer(summary)
        return
    res = st.session_state["res"]

    # ── Explanation + threshold alerts ─────────────────────────────────────
    shown = {
        "CREAT": f"{p['CREAT']:.2f} mg/dL",
        "CREAT_RATIO_NADIR": f"{p['CREAT']/p['CREAT_NADIR_PRIOR']:.2f}" if p["CREAT_NADIR_PRIOR"] else "not available",
        "CREAT_DELTA": f"{p['CREAT']-p['CREAT_PREV']:+.2f} mg/dL" if p["CREAT_PREV"] is not None else "not available",
        "AGE": f"{p['AGE']:.0f} y", "HOSP": level_label("HOSP", p["HOSP"]),
        "DIAL_YEARS_PRETX": f"{p['DIAL_YEARS_PRETX']:.1f} y", "DIAG_KI": level_label("DIAG_KI", p["DIAG_KI"]),
        "KPS": f"{p['KPS']:.0f}%" if p["KPS"] is not None else "unknown",
        "GENDER": level_label("GENDER", p["GENDER"])}
    if "ETHCAT" in p:
        shown["ETHCAT"] = level_label("ETHCAT", p["ETHCAT"])
    st.markdown("<hr>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        st.markdown('<div class="sec-hdr">What drives this patient\'s estimate (SHAP)</div>', unsafe_allow_html=True)
        try:
            contrib, _ = gm.contributions(res["X"])
            fig = plot_contributions(contrib, shown)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Each bar is this patient's SHAP value for one input, computed from the trained model. "
                       "Red bars push the estimate up, green bars push it down.")
        except Exception as e:
            st.info(f"Per-patient explanation unavailable: {e}")

    with c2:
        alerts, grp = gm.threshold_alerts(p, st.session_state.get("n_hosp"))
        st.markdown(f'<div class="sec-hdr">GraftRiskThreshold alerts · age {grp}</div>', unsafe_allow_html=True)
        if not alerts:
            st.info("No age-specific thresholds available.")
        for a in alerts:
            v = a["value"]
            unit = " mg/dL" if "creatinine (" in a["marker"] or "change" in a["marker"] else ""
            if v is None:
                vs = "not entered"
            elif "change" in a["marker"]:
                vs = f"{v:+.2f}{unit}"
            elif "hospitalisations" in a["marker"] or "Karnofsky" in a["marker"]:
                vs = f"{v:.0f}"
            else:
                vs = f"{v:.2f}{unit}"
            sign = "≥" if a["direction"] == "DIRECT" else "≤"
            extra = (f"Training patients aged {grp}: {a['rate_beyond']:.1f}% failed within 12 months beyond τ "
                     f"vs {a['rate_otherwise']:.1f}% otherwise") if a["rate_beyond"] is not None else ""
            thr_card(a["marker"], vs, f"τ: {sign} {a['tau']:g}", a["hit"], extra)
        st.caption("Thresholds come from the GraftRiskThreshold algorithm run on the training patients of the same "
                   "age group: τ is the first decile whose 95% lower confidence bound exceeds twice the group's average failure rate.")

    # ── Creatinine curve ──────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">How this patient\'s risk would change with creatinine</div>', unsafe_allow_html=True)
    grid, curve, cross = gm.creatinine_curve(p)
    tau_c = next((a["tau"] for a in alerts if a["marker"] == "Serum creatinine (current visit)"), None)
    fig = plot_curve(grid, curve, p["CREAT"], res["risk"], cross, tau_c, gm.baseline)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Computed by running the model for this patient at each creatinine value, keeping every other input fixed "
               "(change-since-previous and ratio-to-lowest are recalculated from the new value).")

    # ── Input summary ─────────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">Inputs used</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"Input": [FEATURE_LABELS[k] for k in shown], "Value": list(shown.values())}),
                 use_container_width=True, hide_index=True)
    footer(summary)


def footer(summary):
    s = summary or {}
    flow, ch = s.get("cohort_flow", {}), s.get("tool_model", {})
    bits = []
    if flow:
        bits.append(f"UNOS STAR: {flow.get('final_patients', 0):,} adult kidney-alone recipients transplanted 2012–2023, "
                    f"{flow.get('final_landmark_rows', 0):,} follow-up visits")
    if ch:
        bits.append(f"XGBoost, {len(ch.get('features', [])) or 9} inputs (no ethnicity), test AUC {ch.get('AUC', 0):.3f}")
    bits.append("research prototype — not validated for clinical decisions")
    st.markdown(f'<div class="footer">{" · ".join(bits)}</div>', unsafe_allow_html=True)


main()
