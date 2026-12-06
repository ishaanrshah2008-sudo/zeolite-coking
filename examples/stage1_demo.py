"""Stage 1 demo: effectiveness factor curve + one example pellet.

Run from the project folder:  python examples/stage1_demo.py
The parameter values below are ILLUSTRATIVE placeholders, not literature data.
Replace them with values from a cited paper before showing results to anyone.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from zeocoke.effectiveness import (
    thiele_modulus, effectiveness_factor, observed_rate, weisz_prater, regime,
)

# --- example pellet (placeholder values) ---
R = 1.5e-3      # m   (3 mm diameter pellet)
k = 2.0         # 1/s
D_e = 5e-9      # m^2/s
C_s = 20.0      # mol/m^3

phi = float(thiele_modulus(R, k, D_e))
eta = effectiveness_factor(phi)
r = float(observed_rate(R, k, D_e, C_s))
cwp = float(weisz_prater(r, R, D_e, C_s))

print(f"Thiele modulus phi = {phi:.3f}")
print(f"Effectiveness  eta = {eta:.3f}")
print(f"Observed rate    r = {r:.3e} mol/m^3/s")
print(f"Weisz-Prater  C_WP = {cwp:.2f}")
print(f"Regime: {regime(phi)}")

# --- eta vs phi curve ---
phis = np.logspace(-2, 2, 400)
plt.figure(figsize=(6, 4.2))
plt.loglog(phis, effectiveness_factor(phis), label=r"$\eta(\phi)$, sphere, 1st order")
plt.loglog(phis[phis > 1], 1 / phis[phis > 1], "--", lw=1, label=r"asymptote $1/\phi$")
plt.plot(phi, eta, "o", ms=8, label="example pellet")
plt.xlabel(r"Thiele modulus $\phi$")
plt.ylabel(r"Effectiveness factor $\eta$")
plt.ylim(1e-2, 1.5)
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
out = pathlib.Path(__file__).with_name("stage1_eta_vs_phi.png")
plt.savefig(out, dpi=150)
print(f"Saved plot to {out}")
