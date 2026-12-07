"""
zeocoke web app: an interactive front end for the coupled coking model.

Run from the project folder:
    python -m streamlit run app.py
"""
import io
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from zeocoke.coupled import simulate, state
from zeocoke.effectiveness import regime, weisz_prater
from zeocoke.runner import (
    TEMPLATE, case_from_dict, make_figure, timeseries_csv_text, CaseFileError,
)

ROOT = pathlib.Path(__file__).parent
CASES_DIR = ROOT / "cases"

st.set_page_config(page_title="zeocoke: zeolite coking model", layout="wide")


# ---------------------------------------------------------------- presets
def load_presets():
    """Every JSON file in cases/ becomes a preset, keyed by its display name."""
    presets = {}
    for f in sorted(CASES_DIR.glob("*.json")):
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
            presets[raw.get("name", f.stem)] = raw
        except (json.JSONDecodeError, OSError):
            continue                        # skip broken files instead of crashing
    if not presets:
        presets[TEMPLATE["name"]] = TEMPLATE
    return presets


@st.cache_data(show_spinner=False)
def run_model(raw_json):
    """Cached so moving an unrelated widget doesn't re-solve the ODE."""
    raw = json.loads(raw_json)
    case, settings = case_from_dict(raw)
    out = simulate(case, settings["t_end_s"], rate_fraction=settings["rate_fraction"])
    return case, settings, out


# ---------------------------------------------------------------- sidebar
presets = load_presets()
st.sidebar.title("Inputs")
preset_name = st.sidebar.selectbox("Start from preset", list(presets))
base = presets[preset_name]
K = preset_name            # widget keys include the preset, so switching resets them


def sec(section, key, fallback=None):
    v = base.get(section, {}).get(key)
    return fallback if v is None else v


with st.sidebar.expander("Operating conditions", expanded=True):
    T_C = st.slider("Temperature (°C)", 200, 700, int(sec("conditions", "T_C", 450)), 5, key=K + "T")
    C_s = st.number_input("Reactant conc. at pellet surface, C_s (mol/m³)", 0.1, 1e4,
                          float(sec("conditions", "C_s_mol_m3", 20.0)), key=K + "Cs")
    hours = st.number_input("Time on stream to simulate (h)", 1.0, 1e5,
                            float(sec("conditions", "time_on_stream_h", 1500)), 100.0, key=K + "h")
    frac = st.slider("Catalyst counts as spent when rate falls to", 0.05, 0.95,
                     float(sec("conditions", "lifetime_rate_fraction", 0.5)), 0.05,
                     format="%.2f", key=K + "f",
                     help="0.5 = lifetime is when the rate drops to half of the fresh rate")

with st.sidebar.expander("Pellet", expanded=True):
    d_mm = st.slider("Pellet diameter (mm)", 0.1, 10.0,
                     float(sec("pellet", "diameter_mm", 3.0)), 0.1, key=K + "d")
    D_e0 = st.number_input("Fresh effective diffusivity, D_e0 (m²/s)", 1e-14, 1e-4,
                           float(sec("pellet", "D_e0_m2_s", 5e-9)), format="%.3e",
                           step=1e-9, key=K + "De")

with st.sidebar.expander("Main reaction (first order)"):
    k_ref = st.number_input("k at reference T (1/s)", 1e-8, 1e6,
                            float(sec("reaction", "k_ref_1_s", 2.0)), format="%.4g", key=K + "k")
    k_Tref = st.number_input("Reference T for k (°C)", 0.0, 1000.0,
                             float(sec("reaction", "T_ref_C", T_C)), key=K + "kT")
    k_Ea = st.number_input("Activation energy (kJ/mol)", 0.0, 500.0,
                           float(sec("reaction", "Ea_kJ_mol", 80)), key=K + "kE")

with st.sidebar.expander("Coking"):
    kc_ref = st.number_input("k_c at reference T", 1e-15, 1.0,
                             float(sec("coking", "k_c_ref", 1e-8)), format="%.3e",
                             step=1e-9, key=K + "kc")
    kc_Tref = st.number_input("Reference T for k_c (°C)", 0.0, 1000.0,
                              float(sec("coking", "T_ref_C", T_C)), key=K + "kcT")
    kc_Ea = st.number_input("Coking activation energy (kJ/mol)", 0.0, 500.0,
                            float(sec("coking", "Ea_kJ_mol", 120)), key=K + "kcE")
    n = st.number_input("Coking order n", 0.0, 3.0, float(sec("coking", "n", 1.0)), 0.5, key=K + "n")
    alpha = st.slider("Deactivation sensitivity α (kg cat / kg coke)", 1.0, 100.0,
                      float(sec("coking", "alpha", 20.0)), 1.0, key=K + "a")
    laws = ["exponential", "hyperbolic"]
    law = st.radio("Activity law", laws, horizontal=True,
                   index=laws.index(sec("coking", "law", "exponential")), key=K + "law")
    from_reactant = st.checkbox("Coke forms from the reactant itself",
                                bool(sec("coking", "precursor_is_reactant", True)), key=K + "pr",
                                help="If checked, blocked pores also slow down further coking.")
    C_A = None
    if not from_reactant:
        C_A = st.number_input("Coke precursor concentration, C_A (mol/m³)", 0.01, 1e4,
                              float(sec("coking", "C_A_mol_m3", 20.0)), key=K + "CA")

with st.sidebar.expander("Pore blockage"):
    Ccmax_pct = st.slider("Coke that fully blocks pores (wt%)", 1.0, 60.0,
                          float(sec("pore_blockage", "C_c_max", 0.25)) * 100, 0.5, key=K + "cm")
    beta = st.slider("Blockage severity β (0 = no blockage)", 0.0, 10.0,
                     float(sec("pore_blockage", "beta", 2.0)), 0.5, key=K + "b")

raw = {
    "name": base.get("name", preset_name),
    "source": base.get("source", "user inputs"),
    "conditions": {"T_C": T_C, "C_s_mol_m3": C_s, "time_on_stream_h": hours,
                   "lifetime_rate_fraction": frac},
    "pellet": {"diameter_mm": d_mm, "D_e0_m2_s": D_e0},
    "reaction": {"k_ref_1_s": k_ref, "T_ref_C": k_Tref, "Ea_kJ_mol": k_Ea},
    "coking": {"k_c_ref": kc_ref, "T_ref_C": kc_Tref, "Ea_kJ_mol": kc_Ea, "n": n,
               "alpha": alpha, "law": law, "precursor_is_reactant": from_reactant,
               "C_A_mol_m3": C_A},
    "pore_blockage": {"C_c_max": Ccmax_pct / 100, "beta": beta},
}

# ---------------------------------------------------------------- main page
st.title("Zeolite catalyst coking model")
st.caption("How coke deactivates a porous catalyst pellet through site poisoning "
           "and pore blockage. Change the inputs on the left; results update live.")

if "PLACEHOLDER" in str(raw["source"]).upper():
    st.warning("This preset uses illustrative placeholder parameters, not literature data. "
               "Trends are meaningful; absolute numbers are not.")
else:
    st.caption(f"Source: {raw['source']}")

try:
    case, settings, out = run_model(json.dumps(raw, sort_keys=True))
except (CaseFileError, ValueError, RuntimeError) as e:
    st.error(f"Couldn't run the model with these inputs: {e}")
    st.stop()

fresh = state(0.0, case)
phi0, eta0, r0 = float(fresh["phi"]), float(fresh["eta"]), float(fresh["rate"])
life = out["lifetime"]
pct = int(round(frac * 100))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fresh Thiele modulus φ", f"{phi0:.3g}")
c2.metric("Fresh effectiveness η", f"{eta0:.3f}")
if life:
    c3.metric(f"Lifetime (rate → {pct}%)", f"{life/3600:,.0f} h")
    c4.metric("Coke at end of life", f"{np.interp(life, out['t'], out['C_c'])*100:.2f} wt%")
else:
    c3.metric(f"Lifetime (rate → {pct}%)", f"> {hours:,.0f} h")
    c4.metric("Coke at end of run", f"{out['C_c'][-1]*100:.2f} wt%")
st.info(f"**Fresh catalyst regime:** {regime(phi0)}.  "
        f"Weisz–Prater number = {float(weisz_prater(r0, case.R, case.D_e0, case.C_s)):.3g}.  "
        f"At {T_C} °C: k = {case.k:.3g} s⁻¹, k_c = {case.k_c:.3g}.")
if not life:
    st.caption("Lifetime not reached. Increase the simulated time on stream to see it.")

fig = make_figure(case, settings, out)
st.pyplot(fig)

png = io.BytesIO()
fig.savefig(png, dpi=150, format="png")
plt.close(fig)                 # free memory; the app re-runs on every input change
d1, d2, d3 = st.columns(3)
d1.download_button("Download results (CSV)", timeseries_csv_text(out),
                   file_name="zeocoke_results.csv", mime="text/csv")
d2.download_button("Download plot (PNG)", png.getvalue(),
                   file_name="zeocoke_plot.png", mime="image/png")
d3.download_button("Download these inputs as a case file", json.dumps(raw, indent=2),
                   file_name="my_case.json", mime="application/json",
                   help="Put it in the cases/ folder and it appears as a preset.")

with st.expander("The model"):
    st.markdown("At every moment, the coke loading $C_c$ sets everything else:")
    st.latex(r"a = e^{-\alpha C_c}\ \text{or}\ \frac{1}{1+\alpha C_c} \qquad "
             r"D_e = D_{e,0}\left(1-\frac{C_c}{C_{c,\max}}\right)^{\beta}")
    st.latex(r"\phi = \frac{R}{3}\sqrt{\frac{k\,a}{D_e}} \qquad "
             r"\eta = \frac{1}{\phi}\left(\frac{1}{\tanh 3\phi}-\frac{1}{3\phi}\right) "
             r"\qquad r = \eta\,k\,a\,C_s")
    st.latex(r"\frac{dC_c}{dt} = k_c\,(\eta C_s)^n\,a \quad "
             r"\text{(coke from the reactant)}")
    st.markdown("Rate constants follow Arrhenius: "
                "$k = k_{ref}\\exp\\left[-\\frac{E_a}{R}\\left(\\frac{1}{T}-\\frac{1}{T_{ref}}\\right)\\right]$.")
    st.markdown("**Assumptions:** isothermal spherical pellet, first-order main reaction, "
                "coke spread uniformly through the pellet, no external film resistance, "
                "$D_e$ independent of temperature.")
