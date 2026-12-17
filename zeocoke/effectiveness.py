"""
Stage 1: internal effectiveness of a fresh catalyst particle.

Two particle geometries are supported, both written with the same
characteristic length L = V/S (particle volume / external surface):

    sphere of radius R:            L = R/3
    slab of half-thickness R:      L = R      (thickness 2R, reacting from both faces)

    phi = L * sqrt(k / D_e)

    sphere:  eta = (1/phi) * (1/tanh(3 phi) - 1/(3 phi))
    slab:    eta = tanh(phi) / phi

With L = V/S the two curves agree at small and large phi and differ by at most
~15-20% in between (Aris, 1957). Papers often use the slab form even for
roughly isometric zeolite crystals, so match the paper's convention when
validating against it, and say which one you used.

In every function, R is HALF the particle size: the radius of a sphere or the
half-thickness of a slab.

Assumptions: isothermal, first-order irreversible reaction, uniform D_e,
no external (film) mass-transfer resistance.

Units: SI.  R [m], k [1/s], D_e [m^2/s], C_s [mol/m^3]
"""

import numpy as np

GEOMETRIES = ("sphere", "slab")


def _check_geometry(geometry):
    if geometry not in GEOMETRIES:
        raise ValueError(f'geometry must be one of {GEOMETRIES}, got {geometry!r}')


def characteristic_length(R, geometry="sphere"):
    """L = V/S. R is the sphere radius or the slab half-thickness."""
    _check_geometry(geometry)
    R = np.asarray(R, float)
    return R / 3.0 if geometry == "sphere" else R


def thiele_modulus(R, k, D_e, geometry="sphere"):
    """phi = L * sqrt(k / D_e), with L = V/S for the chosen geometry.

    Small phi -> reaction-limited (whole particle works).
    Large phi -> diffusion-limited (only the outer shell works).
    """
    R, k, D_e = np.asarray(R, float), np.asarray(k, float), np.asarray(D_e, float)
    if np.any(R <= 0) or np.any(D_e <= 0) or np.any(k < 0):
        raise ValueError("Need R > 0, D_e > 0, k >= 0.")
    return characteristic_length(R, geometry) * np.sqrt(k / D_e)


def effectiveness_factor(phi, geometry="sphere"):
    """Effectiveness factor for a first-order reaction.

    sphere: eta = (1/phi)(1/tanh(3 phi) - 1/(3 phi))   small phi: 1 - 0.6 phi^2
    slab:   eta = tanh(phi)/phi                        small phi: 1 - phi^2/3

    For very small phi the exact formulas lose precision, so we switch to the
    series expansions shown.
    """
    _check_geometry(geometry)
    phi = np.asarray(phi, float)
    if np.any(phi < 0):
        raise ValueError("phi must be >= 0.")
    eta = np.ones_like(phi)
    small = phi < 1e-3
    big = ~small
    p = phi[big]
    if geometry == "sphere":
        eta[big] = (1.0 / p) * (1.0 / np.tanh(3.0 * p) - 1.0 / (3.0 * p))
        eta[small] = 1.0 - 0.6 * phi[small] ** 2
    else:
        eta[big] = np.tanh(p) / p
        eta[small] = 1.0 - phi[small] ** 2 / 3.0
    return eta if eta.ndim else float(eta)


def observed_rate(R, k, D_e, C_s, geometry="sphere"):
    """Rate per particle volume actually achieved: r = eta * k * C_s  [mol/m^3/s]."""
    eta = effectiveness_factor(thiele_modulus(R, k, D_e, geometry), geometry)
    return eta * k * np.asarray(C_s, float)


def weisz_prater(r_obs, R, D_e, C_s):
    """Weisz-Prater number, built only from measurable quantities.

    C_WP = r_obs * R^2 / (D_e * C_s)     (R = radius or half-thickness)
    C_WP << 1 -> no internal diffusion limitation
    C_WP >> 1 -> severe internal diffusion limitation
    """
    return np.asarray(r_obs, float) * np.asarray(R, float) ** 2 / (
        np.asarray(D_e, float) * np.asarray(C_s, float)
    )


def regime(phi):
    """Plain-language label for the transport regime (phi based on L = V/S)."""
    if phi < 0.3:
        return "reaction-limited (eta ~ 1, whole particle active)"
    if phi > 3.0:
        return "diffusion-limited (eta ~ 1/phi, outer shell only)"
    return "intermediate (both reaction and diffusion matter)"
