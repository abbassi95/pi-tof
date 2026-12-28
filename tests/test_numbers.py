"""The numbers in the README and in the figures come from the result files."""

import re

import numpy as np
import pytest

from visualization import data
from visualization.figures import results

README = (data.ROOT / "README.md").read_text(encoding="utf-8")


def table_rows(first_cell: str) -> list[list[str]]:
    """Rows of the README table whose header starts with first_cell."""
    lines = README.splitlines()
    i = next(n for n, q in enumerate(lines) if q.startswith(f"| {first_cell} |"))
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip(" *") for c in line.strip("|").split("|")])
    return rows


def numbers(text: str) -> list[float]:
    return [float(q) for q in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]


def test_summary_values_follow_from_the_errors():
    for name, r in data.evaluation()["methods"].items():
        e = np.array(r["errors_cm"])
        assert e.shape == (28,), name
        assert np.isclose(e.mean(), r["mean_cm"], atol=5e-3), name
        assert np.isclose(np.median(e), r["median_cm"], atol=5e-3), name
        assert int((e <= 3).sum()) == r["within_3cm"], name
        assert r["mean_ci90"][0] < r["mean_cm"] < r["mean_ci90"][1], name


def test_readme_result_table():
    rows = table_rows("Method")
    assert len(rows) == len(results.METHODS)
    for row, (key, _, _, _, protocol) in zip(rows, results.METHODS):
        r = data.evaluation()["methods"][key]
        mean, low, high = numbers(row[2])
        assert row[1] == protocol
        assert (mean, low, high) == tuple(float(f"{q:.1f}") for q in (r["mean_cm"], *r["mean_ci90"])), row
        assert numbers(row[3]) == [float(f"{r['median_cm']:.1f}")], row
        assert numbers(row[4]) == [r["within_3cm"]], row


def test_readme_ablation_table():
    rows = table_rows("Change")
    assert len(rows) == len(results.ABLATIONS)
    for row, (key, *_) in zip(rows, results.ABLATIONS):
        r = data.evaluation()["ablations"][key]
        v = r["vs_full"]
        assert numbers(row[1]) == [float(f"{r['mean_cm']:.1f}")], row
        assert numbers(row[2].replace(" to ", " ")) == [float(f"{q:+.1f}") for q in (v["mean_diff_cm"], *v["diff_ci90"])], row


def test_held_out_estimates_give_the_reported_errors():
    e = np.linalg.norm(data.estimates() - data.truth(), axis=1)
    assert np.allclose(e, data.errors(), atol=0.01)


def test_fixed_and_held_out_setting_differ_only_for_d20():
    differs = ~np.isclose(data.errors(), data.errors(data.FIXED), atol=1e-6)
    assert list(np.where(differs)[0]) == [data.D20]
    shares = [data.fold_share(k) for k in range(28)]
    assert shares[data.D20] == 0.4 and shares.count(0.2) == 27


def test_example_damage_is_close_to_the_median():
    e = data.errors()
    assert abs(e[data.EXAMPLE] - np.median(e)) < 0.2
    assert int(np.argmax(e)) == data.WORST


def test_coverage_counts():
    r = data.evaluation()["posterior_nested"]
    level = np.array(r["truth_level"])
    assert round(r["coverage_90"]) == int((level <= 0.9).sum()) == 24
    assert round(r["coverage_50"]) == int((level <= 0.5).sum()) == 15


def test_calibration_uses_only_the_other_damages():
    try:
        p = data.posterior(data.EXAMPLE)
    except data.MissingResults:
        pytest.skip("needs the maps written by Phase 6")
    assert np.isclose(p.sum(), 1)
    cal = data.calibration(data.EXAMPLE)
    assert cal["chosen"] == cal["T"][np.argmin(cal["nll"])]
