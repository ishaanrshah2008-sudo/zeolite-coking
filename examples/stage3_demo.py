"""Stage 3 demo: site poisoning vs. site poisoning + pore blockage.

Run from the project folder:  python examples/stage3_demo.py
Parameter values are ILLUSTRATIVE placeholders, not literature data.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import replace
import matplotlib.pyplot as plt
from zeocoke.coupled import CatalystCase, simulate

base = CatalystCase(
    name="placeholder zeolite pellet",
    R=1.5e-3, k=2.0, D_e0=5e-9, C_s=20.0,          # pellet + reaction
    k_c=1e-8, n=1, alpha=20.0, law="exponential",   # coking
    C_c_max=0.25, beta=2.0,                          # pore blockage
    precursor_is_reactant=True,
)

scenarios = {
    "sites only (no pore blockage)": replace(base, beta=0.0),
    "sites + pore blockage, beta = 2": base,
    "sites + severe blockage, beta = 5": replace(base, beta=5.0),
}

t_end = 1500 * 3600
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
ax = axes.ravel()
for label, case in scenarios.items():
    out = simulate(case, t_end, rate_fraction=0.5)
    h = out["t"] / 3600
    ax[0].plot(h, out["C_c"] * 100, label=label)
    ax[1].plot(h, out["D_e"] / case.D_e0, label=label)
    ax[2].plot(h, out["eta"], label=label)
    ax[3].plot(h, out["rate_rel"], label=label)
    life = out["lifetime"]
    print(f"{label:36s} lifetime (50% rate): "
          f"{(f'{life/3600:7.1f} h') if life else '  not reached'}   "
          f"eta: {out['eta'][0]:.3f} -> {out['eta'][-1]:.3f}")

ax[0].set(ylabel="coke (wt%)", title="Coke build-up")
ax[1].set(ylabel=r"$D_e / D_{e,0}$", title="Pore diffusivity")
ax[2].set(ylabel=r"$\eta$", title="Effectiveness factor")
ax[3].axhline(0.5, color="gray", lw=0.8, ls=":")
ax[3].set(ylabel="rate / fresh rate", title="Observed rate")
for a in ax:
    a.set_xlabel("time on stream (h)")
    a.grid(alpha=0.3)
ax[3].legend(fontsize=8)
plt.tight_layout()
out_path = pathlib.Path(__file__).with_name("stage3_coupled.png")
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
