"""
Stage 3: the full coupled model. Coke kills sites AND clogs pores.

At every moment in time:
    a    = activity(C_c)                          site poisoning      (Stage 2)
    D_e  = D_e0 * (1 - C_c / C_c_max)^beta        pore blockage       (Stage 3)
    phi  = (R/3) * sqrt(k * a / D_e)              Thiele modulus      (Stage 1)
    eta  = eta(phi)                                effectiveness       (Stage 1)
    rate = eta * k * a * C_s                       observed rate

Coke formation:
    precursor_is_reactant = False:
        dC_c/dt = k_c * C_A^n * a
        (coke comes from something whose concentration we hold fixed, like Stage 2)
    precursor_is_reactant = True:
        dC_c/dt = k_c * (eta * C_s)^n * a
        (coke comes from the reactant itself, so if the reactant can't get into
         the pellet, coke can't form there either. eta * C_s is the average reactant
         concentration inside the pellet; exact for n = 1, an approximation otherwise.)
        This makes coking self-limiting: blocked pores slow further coking.

Assumptions: isothermal, spherical pellet, first-order main reaction,
coke spread uniformly through the pellet, constant surface concentration C_s.
"""

from dataclasses import dataclass, asdict

import numpy as np
from scipy.integrate import solve_ivp

from .effectiveness import thiele_modulus, effectiveness_factor
from .deactivation import activity

_D_E_FLOOR = 1e-30   # keeps D_e > 0 when pores are fully blocked


@dataclass
class CatalystCase:
    """Everything the model needs to describe one catalyst + operating condition."""
    # pellet and main reaction
    R: float            # m, sphere radius or slab half-thickness (half the particle size)
    k: float            # 1/s, first-order rate constant (fresh)
    D_e0: float         # m^2/s, effective diffusivity (fresh)
    C_s: float          # mol/m^3, reactant concentration at pellet surface
    # coking
    k_c: float          # (kg coke/kg cat)/s/(mol/m^3)^n
    n: float = 1.0      # order of the coke-forming reaction
    alpha: float = 20.0 # kg cat/kg coke, deactivation sensitivity
    law: str = "exponential"
    # pore blockage
    C_c_max: float = 0.25   # kg coke/kg cat at which pores are fully blocked
    beta: float = 2.0       # shape exponent of D_e drop
    # coke precursor
    precursor_is_reactant: bool = True
    C_A: float = None       # mol/m^3, only used if precursor_is_reactant is False
    # particle shape: "sphere" (R = radius) or "slab" (R = half-thickness)
    geometry: str = "sphere"
    # optional: initial conversion in a fixed-bed reactor, to report conversion vs time
    initial_conversion: float = None
    name: str = "unnamed case"

    def as_dict(self):
        return asdict(self)


def effective_diffusivity(C_c, D_e0, C_c_max, beta):
    """D_e after pore blockage; reaches (almost) zero at C_c = C_c_max."""
    frac = np.clip(1.0 - np.asarray(C_c, float) / C_c_max, 0.0, 1.0)
    return np.maximum(D_e0 * frac**beta, _D_E_FLOOR)


def state(C_c, case: CatalystCase):
    """All derived quantities at a given coke loading. Returns a dict of arrays."""
    a = activity(C_c, case.alpha, case.law)
    D_e = effective_diffusivity(C_c, case.D_e0, case.C_c_max, case.beta)
    phi = thiele_modulus(case.R, case.k * a, D_e, case.geometry)
    eta = effectiveness_factor(phi, case.geometry)
    rate = eta * case.k * a * case.C_s
    return {"a": a, "D_e": D_e, "phi": phi, "eta": eta, "rate": rate}


def coke_rate(C_c, case: CatalystCase):
    s = state(C_c, case)
    if case.precursor_is_reactant:
        conc = s["eta"] * case.C_s
    else:
        if case.C_A is None:
            raise ValueError("Set C_A when precursor_is_reactant is False.")
        conc = case.C_A
    return case.k_c * conc**case.n * s["a"]


def fixed_bed_conversion(rate_rel, X0):
    """Conversion in an isothermal plug-flow (fixed-bed) reactor, first order.

    For first-order kinetics X = 1 - exp(-Da), where the Damkohler number Da is
    proportional to the observed rate constant. Da at t = 0 follows from the
    measured initial conversion X0, and later Da scales with the relative rate:

        Da0 = -ln(1 - X0),     X(t) = 1 - exp(-Da0 * rate_rel(t))

    Assumes the catalyst deactivates uniformly along the bed (no axial coke
    profile) and that the bed itself is isothermal.
    """
    if not 0 < X0 < 1:
        raise ValueError("initial conversion must be between 0 and 1 (e.g. 0.94).")
    Da0 = -np.log(1.0 - X0)
    return 1.0 - np.exp(-Da0 * np.asarray(rate_rel, float))


def simulate(case: CatalystCase, t_end, rate_fraction=0.5, n_points=400):
    """Run the coupled model from fresh catalyst to t_end (seconds).

    Lifetime = first time the observed rate falls to `rate_fraction` of the fresh rate.
    Returns a dict with arrays t, C_c, a, D_e, phi, eta, rate, rate_rel,
    'conversion' (array if case.initial_conversion is set, else None),
    plus 'lifetime' (s, or None if not reached).
    """
    if case.law not in ("exponential", "hyperbolic"):
        raise ValueError("law must be 'exponential' or 'hyperbolic'")
    if case.geometry not in ("sphere", "slab"):
        raise ValueError("geometry must be 'sphere' or 'slab'")
    r0 = float(state(0.0, case)["rate"])

    def rhs(t, y):
        return [float(coke_rate(y[0], case))]

    def hit_threshold(t, y):
        return float(state(y[0], case)["rate"]) / r0 - rate_fraction
    hit_threshold.terminal = False
    hit_threshold.direction = -1

    t_eval = np.linspace(0.0, t_end, n_points)
    sol = solve_ivp(rhs, (0.0, t_end), [0.0], t_eval=t_eval,
                    events=[hit_threshold], method="LSODA",
                    rtol=1e-8, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)

    C_c = sol.y[0]
    out = {"t": sol.t, "C_c": C_c, **state(C_c, case)}
    out["rate_rel"] = out["rate"] / r0
    out["conversion"] = (None if case.initial_conversion is None
                         else fixed_bed_conversion(out["rate_rel"], case.initial_conversion))
    out["lifetime"] = float(sol.t_events[0][0]) if len(sol.t_events[0]) else None
    return out
