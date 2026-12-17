"""
Stage 2: coke formation and loss of catalyst activity over time.

Coke builds up on active sites:
    dC_c/dt = k_c * C_A^n * a(C_c)
and the activity a (rate on aged catalyst / rate on fresh catalyst) drops as coke builds up:
    exponential:  a = exp(-alpha * C_c)
    hyperbolic:   a = 1 / (1 + alpha * C_c)

Assumptions (Stage 2):
  - C_A (concentration of the coke precursor) is held constant
  - isothermal
  - D_e does NOT change yet (pore blockage is Stage 3)

Units:
  C_c   [kg coke / kg catalyst]
  alpha [kg cat / kg coke]          (deactivation sensitivity)
  k_c   [(kg coke/kg cat) / s / (mol/m^3)^n]
  C_A   [mol/m^3]
  t     [s]
"""

import numpy as np
from scipy.integrate import solve_ivp

from .effectiveness import thiele_modulus, effectiveness_factor

ACTIVITY_LAWS = ("exponential", "hyperbolic")


def activity(C_c, alpha, law="exponential"):
    """Fraction of the catalyst's original activity remaining at coke loading C_c."""
    C_c = np.asarray(C_c, float)
    if law == "exponential":
        return np.exp(-alpha * C_c)
    if law == "hyperbolic":
        return 1.0 / (1.0 + alpha * C_c)
    raise ValueError(f"law must be one of {ACTIVITY_LAWS}")


def coke_rate(C_c, C_A, k_c, n, alpha, law="exponential"):
    """dC_c/dt: coke only forms on sites that are still active, hence the factor a."""
    return k_c * C_A**n * activity(C_c, alpha, law)


def simulate_coking(t_end, C_A, k_c, n, alpha, law="exponential",
                    a_min=None, n_points=400):
    """Integrate coke build-up from a fresh catalyst (C_c = 0) up to t_end.

    If a_min is given, also report the time when activity first falls to a_min
    (a simple definition of catalyst lifetime).

    Returns a dict with arrays t, C_c, a, and 'lifetime' (s, or None).
    """
    def rhs(t, y):
        return [coke_rate(y[0], C_A, k_c, n, alpha, law)]

    events = None
    if a_min is not None:
        def hit_a_min(t, y):
            return activity(y[0], alpha, law) - a_min
        hit_a_min.terminal = False
        hit_a_min.direction = -1
        events = [hit_a_min]

    t_eval = np.linspace(0.0, t_end, n_points)
    sol = solve_ivp(rhs, (0.0, t_end), [0.0], t_eval=t_eval, events=events,
                    method="LSODA", rtol=1e-8, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)

    C_c = sol.y[0]
    lifetime = None
    if events and len(sol.t_events[0]) > 0:
        lifetime = float(sol.t_events[0][0])

    return {"t": sol.t, "C_c": C_c, "a": activity(C_c, alpha, law),
            "lifetime": lifetime}


def rate_with_site_loss(a, R, k, D_e, C_s, geometry="sphere"):
    """Observed rate per pellet volume when a fraction (1 - a) of sites is dead.

    Dead sites lower the effective rate constant to k*a. This also lowers the
    Thiele modulus, so eta goes UP slightly even while the overall rate goes down.
    Returns (rate, eta).
    """
    a = np.asarray(a, float)
    k_eff = k * a
    eta = effectiveness_factor(thiele_modulus(R, k_eff, D_e, geometry), geometry)
    return eta * k_eff * C_s, eta
