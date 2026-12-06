import numpy as np
import pytest
from dataclasses import replace

from zeocoke.coupled import CatalystCase, simulate, effective_diffusivity
from zeocoke.deactivation import simulate_coking, rate_with_site_loss

BASE = CatalystCase(R=1.5e-3, k=2.0, D_e0=5e-9, C_s=20.0,
                    k_c=1e-8, n=1, alpha=20.0, law="exponential",
                    C_c_max=0.25, beta=2.0, precursor_is_reactant=True)
T_END = 200 * 3600


def test_diffusivity_limits():
    assert effective_diffusivity(0.0, 5e-9, 0.25, 2.0) == pytest.approx(5e-9)
    assert effective_diffusivity(0.25, 5e-9, 0.25, 2.0) < 1e-25
    D = effective_diffusivity(np.linspace(0, 0.25, 50), 5e-9, 0.25, 2.0)
    assert np.all(np.diff(D) <= 0)


def test_no_blockage_reduces_to_stage2():
    # beta = 0 -> D_e never changes; external precursor -> same ODE as Stage 2
    case = replace(BASE, beta=0.0, precursor_is_reactant=False, C_A=20.0)
    full = simulate(case, T_END)
    s2 = simulate_coking(T_END, 20.0, 1e-8, 1, 20.0, "exponential")
    assert full["C_c"] == pytest.approx(s2["C_c"], rel=1e-5, abs=1e-12)
    r_s2, _ = rate_with_site_loss(s2["a"], 1.5e-3, 2.0, 5e-9, 20.0)
    assert full["rate"] == pytest.approx(r_s2, rel=1e-5)


def test_pore_blockage_shortens_lifetime():
    site_only = simulate(replace(BASE, beta=0.0), 2000 * 3600)
    blocked = simulate(BASE, 2000 * 3600)
    assert blocked["lifetime"] < site_only["lifetime"]


def test_trends_are_physical():
    out = simulate(BASE, T_END)
    assert out["rate_rel"][0] == pytest.approx(1.0)
    assert np.all(np.diff(out["C_c"]) >= -1e-15)     # coke never disappears
    assert np.all(np.diff(out["rate"]) <= 1e-15)     # rate never recovers
    assert np.all(np.diff(out["D_e"]) <= 1e-30)      # pores only get worse


def test_self_limiting_coke_stays_below_max():
    out = simulate(replace(BASE, k_c=1e-6), 2000 * 3600)
    assert out["C_c"][-1] < BASE.C_c_max


def test_reactant_precursor_cokes_slower_than_fixed_precursor():
    # when coke comes from the reactant, diffusion limits coke formation too
    fixed = simulate(replace(BASE, precursor_is_reactant=False, C_A=20.0), T_END)
    from_reactant = simulate(BASE, T_END)
    assert from_reactant["C_c"][-1] < fixed["C_c"][-1]


def test_missing_C_A_raises():
    with pytest.raises(ValueError):
        simulate(replace(BASE, precursor_is_reactant=False, C_A=None), T_END)
