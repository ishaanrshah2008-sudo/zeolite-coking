"""Stage 2 demo: coke build-up, activity loss, and catalyst lifetime.

Run from the project folder:  python examples/stage2_demo.py
Parameter values are ILLUSTRATIVE placeholders, not literature data.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from zeocoke.deactivation import simulate_coking, rate_with_site_loss

# --- pellet (same as Stage 1 demo) ---
R, k, D_e, C_s = 1.5e-3, 2.0, 5e-9, 20.0

# --- coking (placeholders) ---
C_A = 20.0      # mol/m^3, coke precursor concentration
k_c = 1e-8      # (kg coke/kg cat)/s/(mol/m^3)
n = 1
alpha = 20.0    # kg cat / kg coke
a_min = 0.5     # call the catalyst "spent" at 50% activity

t_end = 200 * 3600  # 200 hours, in seconds

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for law, style in [("exponential", "-"), ("hyperbolic", "--")]:
    out = simulate_coking(t_end, C_A, k_c, n, alpha, law, a_min=a_min)
    hours = out["t"] / 3600
    rate, eta = rate_with_site_loss(out["a"], R, k, D_e, C_s)

    axes[0].plot(hours, out["C_c"] * 100, style, label=law)
    axes[1].plot(hours, out["a"], style, label=law)
    axes[2].plot(hours, rate / rate[0], style, label=f"{law}: rate")
    axes[2].plot(hours, eta / eta[0], style, alpha=0.5, label=f"{law}: η (relative)")

    life = out["lifetime"]
    msg = f"{life/3600:.1f} h" if life else f"> {t_end/3600:.0f} h"
    print(f"{law:12s} lifetime (a = {a_min}): {msg}   "
          f"coke at end: {out['C_c'][-1]*100:.1f} wt%")

axes[0].set(xlabel="time on stream (h)", ylabel="coke (wt%)", title="Coke build-up")
axes[1].axhline(a_min, color="gray", lw=0.8, ls=":")
axes[1].set(xlabel="time on stream (h)", ylabel="activity a", title="Activity", ylim=(0, 1.05))
axes[2].set(xlabel="time on stream (h)", ylabel="relative to fresh",
            title="Rate falls while η rises")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
out_path = pathlib.Path(__file__).with_name("stage2_coking.png")
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
