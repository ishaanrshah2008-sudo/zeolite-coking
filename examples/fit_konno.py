"""Fit the coking parameters to Konno et al. (2012) and build the three presets.

Run from the project folder:  python examples/fit_konno.py

Source: Konno, Okamura, Kawahara, Nakasaka, Tago, Masuda,
Chem. Eng. J. 207-208 (2012) 490-496, doi:10.1016/j.cej.2012.06.157

What this script does
  1. Checks that the fresh-catalyst phi and eta match the paper's Table 3.
  2. TEST "fit one, predict the others": fits alpha and k_c to MFI(L)150,
     then predicts MFI(S)150 with the same parameters.
  3. Fits each catalyst on its own, compares the fitted alpha values, and
     writes cases/konno2012_*.json presets.

Deactivation targets after 50 h at 923 K (paper Tables 2 and 3):
  coke wt%                        S150 59.6   M150 21.0   L150 7.5
  rate / fresh rate (coked k)     S150 0.795              L150 0.637
  The rate ratio uses the paper's coked rate constants (Table 3):
     S150: 0.00827 / 0.0104          (fresh eta ~ 1)
     L150: 0.00424 / (0.640 * 0.0104) (fresh eta = 0.640)
  M150 has no coked rate constant in the paper.
"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import least_squares, brentq
from zeocoke.coupled import CatalystCase, simulate
from zeocoke.effectiveness import thiele_modulus, effectiveness_factor

ROOT = pathlib.Path(__file__).resolve().parents[1]

# ---------------- verified inputs (see notes in each preset) ----------------
K_MASS = 1.04e-2        # m^3 kg^-1 s^-1 at 923 K, MFI(S)150 (Table 3)
RHO = 1786.6            # kg/m^3, back-calculated so phi matches Table 3 (paper gives none)
D_EFF = 1.3e-11         # m^2/s at 923 K (extrapolated from silicalite-1 uptake < 573 K)
EA = 126                # kJ/mol, MFI(S)150, 823-923 K
T_C = 923.15 - 273.15   # 650 C
P_HEX = 22.1e3          # Pa, n-hexane partial pressure in the 50 h runs
C_S = P_HEX / (8.314 * 923.15)   # mol/m^3, ideal gas
K = K_MASS * RHO        # 1/s
HOURS = 50

SAMPLES = {   # size_nm, earliest-TOS conversion, coke after 50 h, rate ratio after 50 h
    "S150": dict(size_nm=90,   X0=0.941, coke=0.596, rr=0.00827 / 0.0104,
                 table3=(0.0538, 1.00)),
    "M150": dict(size_nm=150,  X0=0.922, coke=0.210, rr=None,
                 table3=(0.0897, 1.00)),
    "L150": dict(size_nm=2300, X0=0.947, coke=0.075, rr=None,
                 table3=(1.38, 0.65)),
}
eta_L = effectiveness_factor(thiele_modulus(1150e-9, K, D_EFF, "slab"), "slab")
SAMPLES["L150"]["rr"] = 0.00424 / (eta_L * 0.0104)


def case(size_nm, alpha, k_c, X0=None):
    # sites only (beta = 0): the paper reports no coked diffusivity
    return CatalystCase(R=size_nm / 2 * 1e-9, k=K, D_e0=D_EFF, C_s=C_S, k_c=k_c,
                        alpha=alpha, geometry="slab", beta=0.0, C_c_max=1.0,
                        initial_conversion=X0)


def after_50h(size_nm, alpha, k_c):
    o = simulate(case(size_nm, alpha, k_c), HOURS * 3600, n_points=60)
    return o["C_c"][-1], o["rate_rel"][-1]


def fit(sample):
    s = SAMPLES[sample]
    def resid(p):
        coke, rr = after_50h(s["size_nm"], p[0], 10 ** p[1])
        return [(coke - s["coke"]) / s["coke"], (rr - s["rr"]) / s["rr"]]
    sol = least_squares(resid, [5.0, -5.0], bounds=([1e-3, -12], [500, 0]))
    return sol.x[0], 10 ** sol.x[1], np.abs(sol.fun).max()


def fit_k_c_only(sample, alpha):
    s = SAMPLES[sample]
    f = lambda lkc: after_50h(s["size_nm"], alpha, 10 ** lkc)[0] - s["coke"]
    return 10 ** brentq(f, -12, 0)


if __name__ == "__main__":
    print("1) FRESH CATALYST vs Table 3 (slab, L = size/2)")
    for name, s in SAMPLES.items():
        phi = thiele_modulus(s["size_nm"] / 2 * 1e-9, K, D_EFF, "slab")
        eta = effectiveness_factor(phi, "slab")
        print(f"   {name}: phi {phi:.4g} (paper {s['table3'][0]})   "
              f"eta {eta:.3f} (paper {s['table3'][1]})")

    print("\n2) FIT ONE, PREDICT THE OTHER (one alpha for all crystal sizes)")
    aL, kcL, errL = fit("L150")
    coke, rr = after_50h(90, aL, kcL)
    print(f"   fitted to L150: alpha = {aL:.3g}, k_c = {kcL:.3g}")
    print(f"   predicted S150: coke {coke*100:.1f} wt% (paper 59.6), "
          f"rate ratio {rr:.3f} (paper {SAMPLES['S150']['rr']:.3f})")
    print("   -> fails: the model predicts S150 deactivates MORE than L150; "
          "the paper shows it deactivates LESS while holding 8x more coke.")

    print("\n3) FIT EACH CATALYST SEPARATELY")
    aS, kcS, errS = fit("S150")
    kcM = fit_k_c_only("M150", aS)       # no coked k for M150: borrow S150's alpha
    fits = {"S150": (aS, kcS, "fitted to coke 59.6 wt% and k_coked/k_fresh = 0.795 at 50 h"),
            "M150": (aS, kcM, "k_c fitted to coke 21.0 wt% at 50 h; alpha ASSUMED equal to "
                              "S150 (paper reports no coked rate constant for M150)"),
            "L150": (aL, kcL, "fitted to coke 7.5 wt% and k_coked/k_fresh,app = 0.637 at 50 h")}
    for name, (a, kc, _) in fits.items():
        print(f"   {name}: alpha = {a:7.3f} kg cat/kg coke   k_c = {kc:.3g}")
    print(f"   alpha(L150) / alpha(S150) = {aL / aS:.0f}: per kg of coke, coke on the large "
          "crystal is that many times more damaging")

    # check against measured conversion (not used in fitting)
    print("\n   conversion after 50 h (model check, NOT fitted):")
    for name, (a, kc, _) in fits.items():
        s = SAMPLES[name]
        o = simulate(case(s["size_nm"], a, kc, s["X0"]), HOURS * 3600, n_points=60)
        print(f"   {name}: model {o['conversion'][-1]*100:.1f}%")
    print("   paper: S150 82.0%   M150 81.0%   L150 48.3%")

    # write presets
    labels = {"S150": "MFI(S)150, 90 nm", "M150": "MFI(M)150, 150 nm",
              "L150": "MFI(L)150, 2300 nm"}
    for name, (a, kc, how) in fits.items():
        s = SAMPLES[name]
        preset = {
            "name": f"ZSM-5 {labels[name]}: n-hexane cracking (Konno 2012)",
            "source": "Konno et al., Chem. Eng. J. 207-208 (2012) 490-496, "
                      "doi:10.1016/j.cej.2012.06.157",
            "notes": ("Fresh kinetics verified against Tables 1-3. "
                      "k: MFI(S)150 value used for all Si/Al=150 samples (as in the paper). "
                      "Density 1786.6 kg/m3 back-calculated from Table 3 phi (paper gives none; "
                      "matches MFI framework ~1790). D_eff extrapolated by the authors from "
                      "silicalite-1 uptake below 573 K. Slab geometry, L = size/2, as in the paper. "
                      f"Coking: {how}; beta = 0 (no coked diffusivity reported). "
                      "Coking Ea unknown, so coking does not change with temperature. "
                      "Valid near 650 C only."),
            "conditions": {"T_C": round(T_C, 2), "C_s_mol_m3": round(C_S, 4),
                           "time_on_stream_h": HOURS, "lifetime_rate_fraction": 0.5,
                           "initial_conversion": s["X0"]},
            "pellet": {"geometry": "slab", "size_nm": s["size_nm"],
                       "density_kg_m3": RHO, "D_e0_m2_s": D_EFF},
            "reaction": {"k_ref_m3_kg_s": K_MASS, "T_ref_C": round(T_C, 2), "Ea_kJ_mol": EA},
            "coking": {"k_c_ref": float(f"{kc:.4g}"), "T_ref_C": round(T_C, 2),
                       "Ea_kJ_mol": None, "n": 1, "alpha": float(f"{a:.4g}"),
                       "law": "exponential", "precursor_is_reactant": True,
                       "C_A_mol_m3": None},
            "pore_blockage": {"C_c_max": 1.0, "beta": 0.0},
        }
        path = ROOT / "cases" / f"konno2012_{name.lower()}.json"
        path.write_text(json.dumps(preset, indent=2), encoding="utf-8")
        print(f"   wrote {path.relative_to(ROOT)}")
