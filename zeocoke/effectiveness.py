"""
Stage 1: internal effectiveness of a fresh spherical catalyst pellet.

Assumptions (state these in the README too):
  - spherical pellet, isothermal
  - first-order, irreversible reaction
  - uniform effective diffusivity D_e inside the pellet
  - no external (film) mass-transfer resistance, so C_s = bulk concentration

Units: use SI throughout.
  R   [m]       pellet radius
  k   [1/s]     first-order rate constant (per pellet volume)
  D_e [m^2/s]   effective diffusivity
  C_s [mol/m^3] surface concentration
"""

import numpy as np


def thiele_modulus(R, k, D_e):
    """Thiele modulus with characteristic length L = V/S = R/3.

    phi = (R/3) * sqrt(k / D_e)
    Small phi -> reaction-limited (whole pellet works).
    Large phi -> diffusion-limited (only the outer shell works).
    """
    R, k, D_e = np.asarray(R, float), np.asarray(k, float), np.asarray(D_e, float)
    if np.any(R <= 0) or np.any(D_e <= 0) or np.any(k < 0):
        raise ValueError("Need R > 0, D_e > 0, k >= 0.")
    return (R / 3.0) * np.sqrt(k / D_e)


def effectiveness_factor(phi):
    """Effectiveness factor for a first-order reaction in a sphere.

    eta = (1/phi) * (1/tanh(3 phi) - 1/(3 phi))

    For very small phi the formula subtracts two huge numbers, so we
    switch to its series expansion: eta ~ 1 - 0.6 phi^2.
    """
    phi = np.asarray(phi, float)
    if np.any(phi < 0):
        raise ValueError("phi must be >= 0.")
    eta = np.ones_like(phi)
    small = phi < 1e-3
    big = ~small
    p = phi[big]
    eta[big] = (1.0 / p) * (1.0 / np.tanh(3.0 * p) - 1.0 / (3.0 * p))
    eta[small] = 1.0 - 0.6 * phi[small] ** 2
    return eta if eta.ndim else float(eta)


def observed_rate(R, k, D_e, C_s):
    """Rate per pellet volume actually achieved: r = eta * k * C_s  [mol/m^3/s]."""
    eta = effectiveness_factor(thiele_modulus(R, k, D_e))
    return eta * k * np.asarray(C_s, float)


def weisz_prater(r_obs, R, D_e, C_s):
    """Weisz-Prater number, built only from measurable quantities.

    C_WP = r_obs * R^2 / (D_e * C_s)
    C_WP << 1 -> no internal diffusion limitation
    C_WP >> 1 -> severe internal diffusion limitation
    """
    return np.asarray(r_obs, float) * np.asarray(R, float) ** 2 / (
        np.asarray(D_e, float) * np.asarray(C_s, float)
    )


def regime(phi):
    """Plain-language label for the transport regime."""
    if phi < 0.3:
        return "reaction-limited (eta ~ 1, whole pellet active)"
    if phi > 3.0:
        return "diffusion-limited (eta ~ 1/phi, outer shell only)"
    return "intermediate (both reaction and diffusion matter)"
