"""DataVolt - Data-Center Site Suitability, Riyadh Province (5 km grid).
Streamlit dashboard: ML (Logistic Regression) vs DL (MLP) on one map.  Run:  streamlit run app.py
All predictions are PRECOMPUTED in data/cells.csv (train cells = out-of-fold, validation/test = final models)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="DataVolt Site Suitability", layout="wide")
BASE = Path(__file__).parent
NAVY, TEAL, ORANGE, PURPLE, GREY = [1, 5, 79], [0, 143, 168], [231, 111, 81], [124, 58, 237], [200, 205, 222]

@st.cache_data
def load():
    d = pd.read_csv(BASE / "data" / "cells.csv"); th = json.load(open(BASE / "data" / "thresholds.json"))
    d["role"] = d["cell_role"].map({"train": "Training (out-of-fold)", "validation": "Validation", "test": "Test"})
    return d, th
df, TH = load()
LAYERS = {"land_score": "Land", "power_score": "Power", "connectivity_score": "Connectivity", "water_score": "Water", "livability_score": "Livability"}

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Controls")
view = st.sidebar.radio("Map layer", ["Model prediction", "ML vs DL agreement", "Predicted score (DL regressor)", "Unusual areas", "Area types", "Weighted score (rule, sliders)"])
model = st.sidebar.radio("Model (for 'Model prediction')", ["ML: Logistic Regression", "DL: MLP classifier"], disabled=view != "Model prediction")
only_tia = st.sidebar.checkbox("Only cells that pass TIA-942-B (Annex E guidance)", False)
roles = st.sidebar.multiselect("Show cells from", ["Training (out-of-fold)", "Validation", "Test"], ["Training (out-of-fold)", "Validation", "Test"])
only_flag = st.sidebar.checkbox("Only flagged cells", False)
if view == "Unusual areas":
    detector = st.sidebar.radio("Detector", ["Isolation Forest (ML)", "Autoencoder (DL)", "Both"])
if view == "Area types":
    cl_src = st.sidebar.radio("Grouping", ["K-Means on raw features (Phase 4)", "K-Means on autoencoder code (DL)"])
if view.startswith("Weighted"):
    st.sidebar.caption("This layer is a plain rule: it does NOT use the models, which were trained on the equal-weight label.")
    w = {k: st.sidebar.slider(v, 0, 100, 20, 5) for k, v in LAYERS.items()}
    cut = st.sidebar.slider("High-potential cut-off (score)", 50, 95, 76)

# ------------------------------------------------------------------ derive layer
d = df.copy()
if only_tia: d = d[d.passes_tia_gate == 1]
d = d[d.role.isin(roles)]
if view == "Model prediction":
    p, f, nm = (d.ml_prob, d.ml_flag, "ML") if model.startswith("ML") else (d.dl_prob, d.dl_flag, "DL")
    d["val"] = p; d["flag"] = f
    d["color"] = [TEAL + [210] if x else GREY + [110] for x in f]
    legend = "Teal = flagged as high-potential. Grey = not flagged."
elif view == "ML vs DL agreement":
    def c(m, dl): return (TEAL if m and dl else ORANGE if m else PURPLE if dl else GREY) + [210 if (m or dl) else 90]
    d["flag"] = ((d.ml_flag == 1) | (d.dl_flag == 1)).astype(int); d["val"] = (d.ml_prob + d.dl_prob) / 2
    d["color"] = [c(a, b) for a, b in zip(d.ml_flag, d.dl_flag)]
    legend = "Teal = both flag. Orange = only ML. Purple = only DL. Grey = neither."
elif view == "Predicted score (DL regressor)":
    d["val"] = d.dl_score_pred; d["flag"] = (d.dl_score_pred >= 76).astype(int)
    t = (d.val.clip(0, 100) / 100).values
    d["color"] = [[int(240 - 240 * x), int(245 - 100 * x), int(250 - 80 * x), 200] for x in t]
    legend = "Light = low predicted score, dark teal = high. Red/teal split at 76 is the label cut-off."
elif view == "Unusual areas":
    fl = {"Isolation Forest (ML)": d.iso_flag, "Autoencoder (DL)": d.ae_flag, "Both": ((d.iso_flag == 1) & (d.ae_flag == 1)).astype(int)}[detector]
    d["flag"] = fl; d["val"] = d.ae_err
    d["color"] = [ORANGE + [220] if x else GREY + [80] for x in fl]
    legend = "Orange = flagged for a HUMAN CHECK. This is a review list, not a verdict."
elif view == "Area types":
    col = "p4_group" if cl_src.startswith("K-Means on raw") else "dl_group"
    order = d.groupby(col).live_score_equal.mean().sort_values(ascending=False).index.tolist()
    pal = [TEAL, [176, 211, 90], ORANGE, NAVY]
    names = ["Prime: close to everything", "Promising", "Remote", "Edge: farthest from everything"]
    d["flag"] = (d[col] == order[0]).astype(int); d["val"] = d[col].map({g: i for i, g in enumerate(order)})
    d["color"] = [pal[order.index(g)] + [200] for g in d[col]]
    legend = " | ".join(f"{n}" for n in names) + " (colours: teal, lime, orange, navy). Groups are ordered by average score."
else:
    tw = sum(w.values()) or 1
    d["val"] = sum(d[k] * w[k] / tw for k in LAYERS); d["flag"] = (d.val >= cut).astype(int)
    d["color"] = [TEAL + [210] if x else GREY + [110] for x in d.flag]
    legend = "Teal = weighted score at or above the cut-off. Weights are normalised to 100%."
if only_flag: d = d[d.flag == 1]
d["tip"] = ("Cell " + d.cell_id.astype(str) + " | live score " + d.live_score_equal.round(1).astype(str) + " | ML prob " + d.ml_prob.round(2).astype(str) + " | DL prob " + d.dl_prob.round(2).astype(str))

# ------------------------------------------------------------------ main
st.title("Data-Center Site Suitability: Riyadh Province")
st.caption("5 km grid, 14,854 cells. Target is a PROXY label (live suitability score >= 76), not real data-center sites. Train cells show out-of-fold predictions, so no cell is scored by a model that saw it.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cells shown", f"{len(d):,}"); c2.metric("Flagged", f"{int(d.flag.sum()):,}")
c3.metric("Flagged that pass TIA", f"{int(((d.flag == 1) & (d.passes_tia_gate == 1)).sum()):,}")
both = int(((df.ml_flag == 1) & (df.dl_flag == 1)).sum()); either = int(((df.ml_flag == 1) | (df.dl_flag == 1)).sum())
c4.metric("ML and DL agree (flagged)", f"{both:,} of {either:,}")

layer = pdk.Layer("ScatterplotLayer", d, get_position=["center_longitude", "center_latitude"], get_fill_color="color", get_radius=2600, pickable=True, stroked=False)
view_state = pdk.ViewState(latitude=24.7, longitude=46.7, zoom=5.2)
st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip={"text": "{tip}"}, map_style="light"), width='stretch')
st.caption(legend)

tab1, tab2, tab3 = st.tabs(["Inspect a cell", "How good is each model (test cells)", "About"])
with tab1:
    pool = d.sort_values("val", ascending=False).head(500) if len(d) else d
    if len(pool):
        cid = st.selectbox("Pick a cell (top 500 of the current layer, highest first)", pool.cell_id.tolist())
        r = df[df.cell_id == cid].iloc[0]
        a, b, c = st.columns(3)
        a.subheader("Truth (proxy)"); a.write(f"Live score **{r.live_score_equal:.1f}**; high-potential: **{'yes' if r.target_class else 'no'}**; passes TIA: **{'yes' if r.passes_tia_gate else 'no'}**")
        a.write(" · ".join(f"{v} {r[k]:.0f}" for k, v in LAYERS.items())); a.caption(f"Role: {r.role}")
        b.subheader("ML: Logistic"); b.write(f"Probability **{r.ml_prob:.2f}** → {'FLAGGED' if r.ml_flag else 'not flagged'} (cut-off {TH['ml_threshold']:.2f})"); b.caption("Main drivers (+ pushes up, − pushes down): " + r.ml_drivers)
        c.subheader("DL: MLP"); c.write(f"Probability **{r.dl_prob:.2f}** → {'FLAGGED' if r.dl_flag else 'not flagged'} (cut-off {TH['dl_threshold']:.2f}); predicted score **{r.dl_score_pred:.1f}**"); c.caption("Main drivers (Integrated Gradients): " + r.dl_drivers)
        st.write(f"Unusual? Isolation Forest: **{'yes' if r.iso_flag else 'no'}** · Autoencoder: **{'yes' if r.ae_flag else 'no'}** (reconstruction error {r.ae_err:.2f})")
with tab2:
    t = df[df.cell_role == "test"]; rows = []
    for nm_, f in (("ML: Logistic", t.ml_flag), ("DL: MLP", t.dl_flag)):
        tp = int(((f == 1) & (t.target_class == 1)).sum()); fn = int(((f == 0) & (t.target_class == 1)).sum()); fp = int(((f == 1) & (t.target_class == 0)).sum())
        rec, prec = tp / (tp + fn), tp / max(tp + fp, 1); rows.append({"Model": nm_, "Good sites found": f"{tp} of {tp + fn}", "Missed": fn, "False alarms": fp, "Recall": f"{rec:.1%}", "Precision": f"{prec:.1%}", "F2": f"{5 * prec * rec / (4 * prec + rec):.1%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.write(f"Test cells: {len(t):,}. Regression MLP average error on test: **{(t.dl_score_pred - t.live_score_equal).abs().mean():.2f} points**.")
    st.info("The two classifiers are statistically tied (paired bootstrap, 95% interval for the F2 gap includes zero), so the maps are nearly identical. The agreement layer shows where they differ.")
with tab3:
    st.markdown("""
- **Label:** `live_score_equal >= 76` (equal-weight composite of Land, Power, Connectivity, Water, Livability). 1,496 of 14,854 cells.
- **ML model:** Logistic Regression (C=3, balanced), cut-off 0.698 from Phase 4. **DL model:** plain MLP (3 x 128, ELU), cut-off chosen on out-of-fold F2.
- **Regressor:** MLP 256-128-64 predicting the 0-100 score. **Unusual areas:** Isolation Forest (ML) and a 3-number autoencoder (DL); they flag different cells and complement each other.
- **Weighted score layer:** a transparent rule driven by the sliders. Models were trained on equal weights, so they do not react to the sliders.
- **TIA-942-B:** shown as a pass/fail filter applied after the model (aligned with Annex E guidance, not a compliance claim).
- **Limits:** proxy label, one snapshot of Riyadh, 227 high-potential cells in validation. Not proof of real-world site success.""")
