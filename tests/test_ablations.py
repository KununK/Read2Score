"""Check the ablation replay against the published precision of Tables 3 and 17."""

from importlib import import_module

import pytest

from reproduction.replay import MODES


ablations = import_module("reproduction.04_ablations.run")


def assert_mae_tau(actual, expected):
    # The readout report prints one extra decimal, which can land on a rounding tie.
    assert actual[0] == pytest.approx(expected[0], abs=.005001)
    assert actual[1] == pytest.approx(expected[1], abs=.000501)


@pytest.mark.parametrize("view,rho,expected", [
    ("structure", 1, (7.99, .754)),
    ("structure", .75, (7.52, .747)),
    ("difficulty", 1, (6.96, .793)),
    ("difficulty", .75, (6.92, .754)),
])
def test_table_3_single_views(view, rho, expected):
    expanded = ablations.sensitivity(view=view, rho=rho)[2:]
    assert_mae_tau(expanded, expected)


@pytest.mark.parametrize("settings,main,expanded", [
    ({"rho": 1}, (6.61, .743), (6.42, .786)),
    ({}, (6.63, .741), (6.10, .785)),
    ({"rho": 0}, (7.20, .711), (7.09, .735)),
], ids=["static", "adaptive", "empty-core"])
def test_table_17_core_ratios(settings, main, expanded):
    # The two defaults also supply Table 3a's dual-view row.
    values = ablations.sensitivity(**settings)
    assert_mae_tau(values[:2], main)
    assert_mae_tau(values[2:], expanded)


def test_table_3_fixed_sample_readouts(capsys):
    # Table 3b reports static and adaptive (MAE, tau), then adaptive bias and
    # the mean number of distinct adaptive scores across the 30 settings.
    expected = {
        "Raw mean": ((7.49, .786), (6.55, .786), -1.24, 14.8),
        "Laplace": ((6.64, .786), (6.57, .786), -2.93, 14.8),
        "Jeffreys": ((6.86, .786), (6.39, .786), -2.18, 14.8),
        "Difficulty-free Rasch": ((6.78, .786), (6.40, .786), -2.30, 14.8),
        "Rasch Readout": ((6.42, .786), (6.10, .785), .33, 27.0),
    }
    ablations.readout()
    rows = {}
    for line in capsys.readouterr().out.splitlines():
        mode, _, rest = line.partition(" ")
        if mode in MODES:
            label, *values = rest.rsplit(maxsplit=4)
            rows[mode, label.strip()] = tuple(map(float, values))

    for label, (static, adaptive, bias, unique) in expected.items():
        assert_mae_tau(rows["static", label][:2], static)
        values = rows["adaptive", label]
        assert_mae_tau(values[:2], adaptive)
        assert values[2] == pytest.approx(bias, abs=.005001)
        assert values[3] == pytest.approx(unique, abs=.050001)
