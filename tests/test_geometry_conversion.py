"""Tests for the slab/sphere geometry option and the fixed-bed conversion output."""
import json
import numpy as np
import pytest
from dataclasses import replace

from zeocoke.effectiveness import (
    thiele_modulus, effectiveness_factor, characteristic_length,
)
from zeocoke.coupled import CatalystCase, simulate, fixed_bed_conversion
from zeocoke.runner import case_from_dict, CaseFileError, TEMPLATE


# ---------------------------------------------------------------- geometry
def test_characteristic_length():
    assert characteristic_length(3.0, "sphere") == pytest.approx(1.0)
    assert characteristic_length(3.0, "slab") == pytest.approx(3.0)


def test_slab_eta_formula():
    for phi in (0.1, 0.5, 1.0, 1.38, 2.41, 10.0):
        assert effectiveness_factor(phi, "slab") == pytest.approx(np.tanh(phi) / phi)


def test_slab_limits_and_smooth_series_switch():
    assert effectiveness_factor(0.0, "slab") == 1.0
    assert effectiveness_factor(100.0, "slab") == pytest.approx(1 / 100.0, rel=1e-6)
    assert effectiveness_factor(0.999e-3, "slab") == pytest.approx(
        effectiveness_factor(1.001e-3, "slab"), rel=1e-6)


def test_sphere_and_slab_agree_at_extremes_differ_in_middle():
    # With phi based on L = V/S, both shapes give eta -> 1 and eta -> 1/phi
    for phi in (1e-3, 50.0):
        assert effectiveness_factor(phi, "sphere") == pytest.approx(
            effectiveness_factor(phi, "slab"), rel=0.02)
    assert effectiveness_factor(1.0, "sphere") < effectiveness_factor(1.0, "slab")


def test_bad_geometry_rejected():
    with pytest.raises(ValueError):
        effectiveness_factor(1.0, "cylinder")


# --------------------------------------------- Konno et al. (2012) reproduction
# Verified against the paper's Tables 1-3 (Dec 2026). The paper uses the slab
# formulas with L = half the stated crystal size. It gives no density, so
# 1786.6 kg/m^3 was back-calculated from Table 3 (matches MFI ~1790 kg/m^3).
K_S150 = 1.04e-2 * 1786.6     # 1/s
D_EFF = 1.30e-11


@pytest.mark.parametrize("size_nm, phi_paper", [(90, 5.38e-2), (150, 8.97e-2), (2300, 1.38)])
def test_konno_fresh_thiele_modulus(size_nm, phi_paper):
    phi = thiele_modulus(size_nm / 2 * 1e-9, K_S150, D_EFF, "slab")
    assert phi == pytest.approx(phi_paper, rel=0.005)


@pytest.mark.parametrize("phi, eta_paper", [(1.38, 0.65), (0.903, 0.80), (2.41, 0.41)])
def test_konno_effectiveness_factors(phi, eta_paper):
    assert effectiveness_factor(phi, "slab") == pytest.approx(eta_paper, abs=0.015)


def test_sphere_convention_would_not_match_konno():
    # Same crystal treated as a sphere (L = R/3) gives a much higher eta at L150.
    phi_sphere = thiele_modulus(2300 / 2 * 1e-9, K_S150, D_EFF, "sphere")
    assert effectiveness_factor(phi_sphere, "sphere") == pytest.approx(0.89, abs=0.01)


# ---------------------------------------------------------------- conversion
def test_conversion_starts_at_X0():
    assert fixed_bed_conversion(1.0, 0.94) == pytest.approx(0.94)
    assert fixed_bed_conversion(0.0, 0.94) == pytest.approx(0.0)


def test_conversion_inverts_correctly():
    # 94% -> 48.3% means the rate fell to ln(1-0.483)/ln(1-0.94) of fresh
    rr = np.log(1 - 0.483) / np.log(1 - 0.94)
    assert rr == pytest.approx(0.2346, abs=1e-3)
    assert fixed_bed_conversion(rr, 0.94) == pytest.approx(0.483)


def test_conversion_bad_X0():
    with pytest.raises(ValueError):
        fixed_bed_conversion(0.5, 94)


def test_simulate_reports_conversion_only_when_asked():
    case = CatalystCase(R=1.5e-3, k=2.0, D_e0=5e-9, C_s=20.0, k_c=1e-8)
    assert simulate(case, 100 * 3600)["conversion"] is None
    out = simulate(replace(case, initial_conversion=0.94), 100 * 3600)
    assert out["conversion"][0] == pytest.approx(0.94)
    assert np.all(np.diff(out["conversion"]) <= 1e-12)


def test_slab_case_runs_end_to_end():
    case = CatalystCase(R=1150e-9, k=K_S150, D_e0=D_EFF, C_s=20.0, k_c=1e-6,
                        geometry="slab", initial_conversion=0.94)
    out = simulate(case, 50 * 3600)
    assert out["phi"][0] == pytest.approx(1.38, rel=0.02)
    assert out["eta"][0] == pytest.approx(np.tanh(out["phi"][0]) / out["phi"][0])


# ---------------------------------------------------------------- case files
def _tmpl():
    return json.loads(json.dumps(TEMPLATE))


def test_size_in_nm_and_mass_based_k():
    d = _tmpl()
    d["pellet"] = {"geometry": "slab", "size_nm": 90, "density_kg_m3": 1800,
                   "D_e0_m2_s": 1.3e-11}
    d["reaction"] = {"k_ref_m3_kg_s": 1.04e-2, "T_ref_C": 450, "Ea_kJ_mol": 125}
    d["conditions"]["initial_conversion"] = 0.94
    case, _ = case_from_dict(d)
    assert case.R == pytest.approx(45e-9)
    assert case.k == pytest.approx(1.04e-2 * 1800)
    assert case.geometry == "slab"
    assert case.initial_conversion == 0.94


@pytest.mark.parametrize("edit, message", [
    (lambda d: d["pellet"].update(size_nm=90), "exactly one particle size"),
    (lambda d: d["reaction"].update(k_ref_m3_kg_s=1e-2), "exactly one of"),
    (lambda d: (d["reaction"].pop("k_ref_1_s"), d["reaction"].update(k_ref_m3_kg_s=1e-2)),
     "density_kg_m3"),
    (lambda d: d["pellet"].update(geometry="cube"), "sphere"),
    (lambda d: d["conditions"].update(initial_conversion=94), "0.94"),
])
def test_case_file_errors(edit, message):
    d = _tmpl()
    edit(d)
    with pytest.raises(CaseFileError, match=message):
        case_from_dict(d)
