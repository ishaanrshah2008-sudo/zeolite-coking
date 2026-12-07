"""
Run the coupled model from a JSON case file and save the results.

A case file describes one catalyst + operating condition in friendly units
(mm, hours, deg C, kJ/mol). This module converts everything to SI, builds a
CatalystCase, runs the simulation, and writes:
    results/<case name>/summary.txt
    results/<case name>/timeseries.csv
    results/<case name>/plots.png
"""

import csv
import io
import json
import math
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")            # save plots to file, no pop-up windows
import matplotlib.pyplot as plt

from .coupled import CatalystCase, simulate, state
from .effectiveness import regime, weisz_prater

R_GAS = 8.314  # J/mol/K

TEMPLATE = {
    "name": "my catalyst",
    "source": "PLACEHOLDER values - replace with numbers from a cited paper",
    "conditions": {
        "T_C": 450,
        "C_s_mol_m3": 20.0,
        "time_on_stream_h": 1500,
        "lifetime_rate_fraction": 0.5
    },
    "pellet": {
        "diameter_mm": 3.0,
        "D_e0_m2_s": 5e-9
    },
    "reaction": {
        "k_ref_1_s": 2.0,
        "T_ref_C": 450,
        "Ea_kJ_mol": 80
    },
    "coking": {
        "k_c_ref": 1e-8,
        "T_ref_C": 450,
        "Ea_kJ_mol": 120,
        "n": 1,
        "alpha": 20.0,
        "law": "exponential",
        "precursor_is_reactant": True,
        "C_A_mol_m3": None
    },
    "pore_blockage": {
        "C_c_max": 0.25,
        "beta": 2.0
    }
}


class CaseFileError(ValueError):
    """Raised with a plain-language message when a case file has a problem."""


def arrhenius(k_ref, Ea_kJ_mol, T_ref_C, T_C):
    """Shift a rate constant from T_ref to T:  k = k_ref * exp(-Ea/R (1/T - 1/T_ref))."""
    if Ea_kJ_mol is None:
        return k_ref
    T, T_ref = T_C + 273.15, T_ref_C + 273.15
    return k_ref * math.exp(-(Ea_kJ_mol * 1e3) / R_GAS * (1.0 / T - 1.0 / T_ref))


def _get(section, key, where, default="__required__"):
    if key in section and section[key] is not None:
        return section[key]
    if default == "__required__":
        raise CaseFileError(f'Missing "{key}" in the "{where}" section of the case file.')
    return default


def _positive(value, label):
    if not isinstance(value, (int, float)) or value <= 0:
        raise CaseFileError(f"{label} must be a positive number (got {value!r}).")
    return float(value)


def load_case(path):
    """Read a JSON case file and return (CatalystCase, settings dict)."""
    path = pathlib.Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CaseFileError(f"Can't find the case file: {path}")
    except json.JSONDecodeError as e:
        raise CaseFileError(f"{path.name} isn't valid JSON (line {e.lineno}): {e.msg}. "
                            "Check for a missing comma or quote.")
    return case_from_dict(raw, default_name=path.stem)


def case_from_dict(raw, default_name="unnamed case"):
    """Build (CatalystCase, settings) from case data already in a Python dict.
    Used by load_case (JSON files) and by the Streamlit app (sidebar inputs)."""
    for section in ("conditions", "pellet", "reaction", "coking", "pore_blockage"):
        if section not in raw:
            raise CaseFileError(f'The case file needs a "{section}" section.')
    cond, pel, rxn, cok, blk = (raw[s] for s in
                                ("conditions", "pellet", "reaction", "coking", "pore_blockage"))

    T_C = float(_get(cond, "T_C", "conditions"))
    if T_C <= -273.15:
        raise CaseFileError("T_C must be above absolute zero.")

    k = arrhenius(_positive(_get(rxn, "k_ref_1_s", "reaction"), "reaction k_ref_1_s"),
                  _get(rxn, "Ea_kJ_mol", "reaction", None),
                  _get(rxn, "T_ref_C", "reaction", T_C), T_C)
    k_c = arrhenius(_positive(_get(cok, "k_c_ref", "coking"), "coking k_c_ref"),
                    _get(cok, "Ea_kJ_mol", "coking", None),
                    _get(cok, "T_ref_C", "coking", T_C), T_C)

    law = _get(cok, "law", "coking", "exponential")
    if law not in ("exponential", "hyperbolic"):
        raise CaseFileError('coking "law" must be "exponential" or "hyperbolic".')
    from_reactant = bool(_get(cok, "precursor_is_reactant", "coking", True))
    C_A = cok.get("C_A_mol_m3")
    if not from_reactant and C_A is None:
        raise CaseFileError('Set coking "C_A_mol_m3" when "precursor_is_reactant" is false.')

    case = CatalystCase(
        name=raw.get("name", default_name),
        R=_positive(_get(pel, "diameter_mm", "pellet"), "pellet diameter_mm") / 2 / 1000,
        k=k,
        D_e0=_positive(_get(pel, "D_e0_m2_s", "pellet"), "pellet D_e0_m2_s"),
        C_s=_positive(_get(cond, "C_s_mol_m3", "conditions"), "conditions C_s_mol_m3"),
        k_c=k_c,
        n=float(_get(cok, "n", "coking", 1.0)),
        alpha=_positive(_get(cok, "alpha", "coking"), "coking alpha"),
        law=law,
        C_c_max=_positive(_get(blk, "C_c_max", "pore_blockage"), "pore_blockage C_c_max"),
        beta=float(_get(blk, "beta", "pore_blockage", 2.0)),
        precursor_is_reactant=from_reactant,
        C_A=None if C_A is None else _positive(C_A, "coking C_A_mol_m3"),
    )
    if case.beta < 0:
        raise CaseFileError("pore_blockage beta can't be negative.")

    frac = float(_get(cond, "lifetime_rate_fraction", "conditions", 0.5))
    if not 0 < frac < 1:
        raise CaseFileError("lifetime_rate_fraction must be between 0 and 1 (e.g. 0.5).")
    settings = {
        "T_C": T_C,
        "t_end_s": _positive(_get(cond, "time_on_stream_h", "conditions"),
                             "conditions time_on_stream_h") * 3600,
        "rate_fraction": frac,
        "source": raw.get("source", "not given"),
    }
    return case, settings


def run_case(path, out_root="results"):
    """Load, simulate, and save results. Returns (summary_text, output_folder)."""
    case, settings = load_case(path)
    out = simulate(case, settings["t_end_s"], rate_fraction=settings["rate_fraction"])

    folder = pathlib.Path(out_root) / pathlib.Path(path).stem
    folder.mkdir(parents=True, exist_ok=True)

    summary = _summary_text(case, settings, out)
    (folder / "summary.txt").write_text(summary, encoding="utf-8")
    _write_csv(folder / "timeseries.csv", out)
    _plot(folder / "plots.png", case, settings, out)
    return summary, folder


def _summary_text(case, settings, out):
    fresh = state(0.0, case)
    phi0, eta0, r0 = float(fresh["phi"]), float(fresh["eta"]), float(fresh["rate"])
    cwp0 = float(weisz_prater(r0, case.R, case.D_e0, case.C_s))
    hrs = settings["t_end_s"] / 3600
    life = out["lifetime"]
    pct = int(round(settings["rate_fraction"] * 100))

    lines = [
        f"Case:    {case.name}",
        f"Source:  {settings['source']}",
        f"T = {settings['T_C']:g} C   ->   k = {case.k:.4g} 1/s,   k_c = {case.k_c:.4g}",
        "",
        "FRESH CATALYST",
        f"  Thiele modulus phi   {phi0:.3f}",
        f"  Effectiveness eta    {eta0:.3f}",
        f"  Weisz-Prater C_WP    {cwp0:.3g}",
        f"  Regime               {regime(phi0)}",
        f"  Rate                 {r0:.4g} mol/m^3/s",
        "",
        f"AFTER {hrs:g} h ON STREAM",
        f"  Coke                 {out['C_c'][-1]*100:.2f} wt%  (pores fully blocked at {case.C_c_max*100:g} wt%)",
        f"  Activity a           {out['a'][-1]:.3f}",
        f"  D_e / D_e0           {out['D_e'][-1]/case.D_e0:.3f}",
        f"  eta                  {out['eta'][-1]:.3f}",
        f"  Rate / fresh rate    {out['rate_rel'][-1]:.3f}",
        "",
    ]
    if life:
        coke_at_life = float(np.interp(life, out["t"], out["C_c"]))
        lines.append(f"LIFETIME (rate down to {pct}% of fresh):  {life/3600:.1f} h"
                     f"  (~{coke_at_life*100:.2f} wt% coke)")
    else:
        lines.append(f"LIFETIME (rate down to {pct}% of fresh):  not reached within {hrs:g} h"
                     " - try a longer time_on_stream_h")
    return "\n".join(lines) + "\n"


def timeseries_csv_text(out):
    """Results over time as CSV text (hours, wt%, and SI units)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["time_h", "coke_wt_pct", "activity", "D_e_m2_s", "phi",
                "eta", "rate_mol_m3_s", "rate_relative"])
    cols = ["t", "C_c", "a", "D_e", "phi", "eta", "rate", "rate_rel"]
    for row in zip(*(out[c] for c in cols)):
        t, C_c, *rest = row
        w.writerow([f"{t/3600:.4f}", f"{C_c*100:.5f}"] + [f"{v:.6g}" for v in rest])
    return buf.getvalue()


def _write_csv(path, out):
    pathlib.Path(path).write_text(timeseries_csv_text(out), encoding="utf-8")


def _plot(path, case, settings, out):
    fig = make_figure(case, settings, out)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figure(case, settings, out):
    """The 4-panel results figure (returned, not saved)."""
    h = out["t"] / 3600
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    ax = ax.ravel()
    ax[0].plot(h, out["C_c"] * 100); ax[0].set(ylabel="coke (wt%)", title="Coke build-up")
    ax[1].plot(h, out["a"], label="activity a")
    ax[1].plot(h, out["D_e"] / case.D_e0, label=r"$D_e/D_{e,0}$")
    ax[1].set(ylabel="fraction of fresh", title="Sites and pores"); ax[1].legend()
    ax[2].plot(h, out["eta"]); ax[2].set(ylabel=r"$\eta$", title="Effectiveness factor")
    ax[3].plot(h, out["rate_rel"])
    ax[3].axhline(settings["rate_fraction"], color="gray", lw=0.8, ls=":")
    if out["lifetime"]:
        ax[3].axvline(out["lifetime"] / 3600, color="gray", lw=0.8, ls=":")
    ax[3].set(ylabel="rate / fresh rate", title="Observed rate")
    for a in ax:
        a.set_xlabel("time on stream (h)")
        a.grid(alpha=0.3)
    fig.suptitle(f"{case.name}  ({settings['T_C']:g} °C)")
    fig.tight_layout()
    return fig


def write_template(path):
    path = pathlib.Path(path)
    if path.exists():
        raise CaseFileError(f"{path} already exists - pick a different name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(TEMPLATE, indent=2), encoding="utf-8")
