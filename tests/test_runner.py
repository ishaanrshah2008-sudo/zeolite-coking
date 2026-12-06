import json
import pytest

from zeocoke.runner import (
    arrhenius, load_case, run_case, write_template, CaseFileError, TEMPLATE,
)
from zeocoke.__main__ import main


def _write(tmp_path, data, name="case.json"):
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _template():
    return json.loads(json.dumps(TEMPLATE))   # deep copy


def test_arrhenius_basics():
    assert arrhenius(2.0, 80, 450, 450) == pytest.approx(2.0)      # same T -> same k
    assert arrhenius(2.0, 80, 450, 500) > 2.0                       # hotter -> faster
    assert arrhenius(2.0, None, 450, 500) == 2.0                    # no Ea -> unchanged


def test_units_converted_to_SI(tmp_path):
    case, settings = load_case(_write(tmp_path, _template()))
    assert case.R == pytest.approx(1.5e-3)           # 3 mm diameter -> 1.5e-3 m radius
    assert settings["t_end_s"] == pytest.approx(1500 * 3600)


def test_run_matches_stage3_demo(tmp_path):
    summary, folder = run_case(_write(tmp_path, _template()), tmp_path / "results")
    assert "976.8 h" in summary                       # same lifetime as stage3_demo
    for f in ("summary.txt", "timeseries.csv", "plots.png"):
        assert (folder / f).exists()


def test_hotter_catalyst_dies_sooner(tmp_path):
    cold, hot = _template(), _template()
    hot["conditions"]["T_C"] = 500
    s_cold, _ = run_case(_write(tmp_path, cold, "cold.json"), tmp_path / "r")
    s_hot, _ = run_case(_write(tmp_path, hot, "hot.json"), tmp_path / "r")
    life = lambda s: float(s.split("LIFETIME")[1].split(":")[1].split("h")[0])
    assert life(s_hot) < life(s_cold)


@pytest.mark.parametrize("edit, message", [
    (lambda d: d["pellet"].pop("diameter_mm"), "diameter_mm"),
    (lambda d: d["pellet"].update(diameter_mm=-3), "positive"),
    (lambda d: d["coking"].update(law="linear"), "exponential"),
    (lambda d: d["coking"].update(precursor_is_reactant=False), "C_A_mol_m3"),
    (lambda d: d["conditions"].update(lifetime_rate_fraction=1.5), "between 0 and 1"),
    (lambda d: d.pop("pore_blockage"), "pore_blockage"),
])
def test_helpful_error_messages(tmp_path, edit, message):
    d = _template()
    edit(d)
    with pytest.raises(CaseFileError, match=message):
        load_case(_write(tmp_path, d))


def test_broken_json_reported(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"name": "x",, }', encoding="utf-8")
    with pytest.raises(CaseFileError, match="valid JSON"):
        load_case(p)


def test_command_line_new_and_run(tmp_path, capsys):
    case_file = tmp_path / "cases" / "mine.json"
    assert main(["new", str(case_file)]) == 0
    assert main(["new", str(case_file)]) == 1           # refuses to overwrite
    assert main(["run", str(case_file), "--out", str(tmp_path / "res")]) == 0
    assert "LIFETIME" in capsys.readouterr().out
