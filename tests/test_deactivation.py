import numpy as np
import pytest

from zeocoke.deactivation import activity, simulate_coking, rate_with_site_loss
from zeocoke.effectiveness import observed_rate

# Placeholder parameters (same as the demo)
C_A, k_c, n, alpha = 20.0, 1e-8, 1, 20.0
K = k_c * C_A**n           # coke rate on fresh catalyst


def test_activity_starts_at_one_and_decreases():
    for law in ("exponential", "hyperbolic"):
        a = activity(np.linspace(0, 0.3, 50), alpha, law)
        assert a[0] == 1.0
        assert np.all(np.diff(a) < 0)


def test_bad_law_rejected():
    with pytest.raises(ValueError):
        activity(0.1, alpha, "linear")


# With constant C_A, both ODEs can be solved by hand (separation of variables):
#   exponential: C_c = ln(1 + alpha K t)/alpha,         a = 1/(1 + alpha K t)
#   hyperbolic:  C_c = (sqrt(1 + 2 alpha K t) - 1)/alpha, a = 1/sqrt(1 + 2 alpha K t)
def test_exponential_matches_analytical_solution():
    out = simulate_coking(5e5, C_A, k_c, n, alpha, "exponential")
    t = out["t"]
    assert out["C_c"] == pytest.approx(np.log(1 + alpha * K * t) / alpha, rel=1e-5, abs=1e-12)
    assert out["a"] == pytest.approx(1 / (1 + alpha * K * t), rel=1e-5)


def test_hyperbolic_matches_analytical_solution():
    out = simulate_coking(5e5, C_A, k_c, n, alpha, "hyperbolic")
    t = out["t"]
    assert out["a"] == pytest.approx(1 / np.sqrt(1 + 2 * alpha * K * t), rel=1e-5)


def test_lifetime_matches_analytical():
    # exponential: a = 0.5 when alpha K t = 1  ->  t = 1/(alpha K)
    out = simulate_coking(1e6, C_A, k_c, n, alpha, "exponential", a_min=0.5)
    assert out["lifetime"] == pytest.approx(1 / (alpha * K), rel=1e-4)


def test_fresh_catalyst_rate_matches_stage1():
    R, k, D_e, C_s = 1.5e-3, 2.0, 5e-9, 20.0
    r, _ = rate_with_site_loss(1.0, R, k, D_e, C_s)
    assert r == pytest.approx(observed_rate(R, k, D_e, C_s))


def test_site_loss_raises_eta_but_lowers_rate():
    R, k, D_e, C_s = 1.5e-3, 2.0, 5e-9, 20.0
    r_fresh, eta_fresh = rate_with_site_loss(1.0, R, k, D_e, C_s)
    r_aged, eta_aged = rate_with_site_loss(0.3, R, k, D_e, C_s)
    assert eta_aged > eta_fresh
    assert r_aged < r_fresh
