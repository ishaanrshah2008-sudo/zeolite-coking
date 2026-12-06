import numpy as np
import pytest

from zeocoke.effectiveness import (
    thiele_modulus, effectiveness_factor, observed_rate, weisz_prater,
)


def test_eta_at_phi_1_matches_hand_calc():
    # (1/tanh 3 - 1/3) = 1.004970 - 0.333333 = 0.671637
    assert effectiveness_factor(1.0) == pytest.approx(0.671637, rel=1e-5)


def test_eta_limits():
    assert effectiveness_factor(1e-6) == pytest.approx(1.0, abs=1e-9)
    assert effectiveness_factor(0.0) == 1.0
    # large phi -> eta ~ 1/phi
    assert effectiveness_factor(100.0) == pytest.approx(1 / 100.0, rel=0.01)


def test_series_switch_is_smooth():
    a = effectiveness_factor(0.999e-3)
    b = effectiveness_factor(1.001e-3)
    assert a == pytest.approx(b, rel=1e-6)


def test_eta_decreases_with_phi():
    phi = np.logspace(-3, 2, 200)
    assert np.all(np.diff(effectiveness_factor(phi)) < 0)


def test_weisz_prater_identity():
    # Theory: C_WP = eta * (3 phi)^2 for a sphere with phi based on R/3
    R, k, D_e, C_s = 1e-3, 5.0, 1e-8, 10.0
    phi = thiele_modulus(R, k, D_e)
    r = observed_rate(R, k, D_e, C_s)
    assert weisz_prater(r, R, D_e, C_s) == pytest.approx(
        effectiveness_factor(phi) * (3 * phi) ** 2, rel=1e-10
    )


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        thiele_modulus(-1e-3, 1.0, 1e-8)
    with pytest.raises(ValueError):
        thiele_modulus(1e-3, 1.0, 0.0)
