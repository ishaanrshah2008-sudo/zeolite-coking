"""The three Konno et al. (2012) presets reproduce the paper's numbers."""
import pathlib
import pytest

from zeocoke.runner import load_case
from zeocoke.coupled import simulate

CASES = pathlib.Path(__file__).resolve().parents[1] / "cases"

# name: (Table 3 phi, Table 3 eta, coke wt% after 50 h, k_coked/k_fresh or None)
PAPER = {
    "s150": (0.0538, 1.00, 59.6, 0.795),
    "m150": (0.0897, 1.00, 21.0, None),
    "l150": (1.38,   0.65,  7.5, 0.637),
}


@pytest.mark.parametrize("name", PAPER)
def test_fresh_catalyst_matches_table3(name):
    case, settings = load_case(CASES / f"konno2012_{name}.json")
    out = simulate(case, settings["t_end_s"])
    phi, eta, _, _ = PAPER[name]
    assert out["phi"][0] == pytest.approx(phi, rel=0.005)
    assert out["eta"][0] == pytest.approx(eta, abs=0.015)


@pytest.mark.parametrize("name", PAPER)
def test_fitted_deactivation_matches_50h_data(name):
    case, settings = load_case(CASES / f"konno2012_{name}.json")
    out = simulate(case, settings["t_end_s"])
    _, _, coke, rr = PAPER[name]
    assert out["C_c"][-1] * 100 == pytest.approx(coke, rel=0.02)
    if rr is not None:
        assert out["rate_rel"][-1] == pytest.approx(rr, rel=0.02)


def test_larger_crystal_has_more_damaging_coke():
    # the key finding: alpha (damage per kg of coke) is ~20x higher for 2300 nm crystals
    a_small = load_case(CASES / "konno2012_s150.json")[0].alpha
    a_large = load_case(CASES / "konno2012_l150.json")[0].alpha
    assert a_large / a_small > 10
