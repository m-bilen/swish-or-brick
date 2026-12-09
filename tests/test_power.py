import pandas as pd
import pytest

from swish_or_brick.power import mde_slope, mde_two_groups, power_table


def test_mde_two_groups_matches_the_formula():
    assert mde_two_groups(0.5, 100, 100) == pytest.approx(0.1758, abs=1e-4)


def test_mde_grows_with_a_stricter_alpha_and_two_sides():
    base = mde_two_groups(0.5, 200, 800)
    assert mde_two_groups(0.5, 200, 800, alpha=0.05 / 7) > base
    assert mde_two_groups(0.5, 200, 800, sides=2) > base


def test_mde_slope_matches_the_formula():
    assert mde_slope(0.5, 2500) == pytest.approx(0.0280, abs=1e-4)


def test_power_table_one_row_per_shooter_and_both():
    table = pd.DataFrame({"shooter": ["me"] * 4 + ["dad"] * 4, "session_id": ["S1", "S1", "S2", "S2"] * 2,
                          "made": [1, 0, 1, None, 1, 1, 0, 0]})
    result = power_table(table).set_index("shooter")
    assert result.loc["me", "shots"] == 3
    assert result.loc["me", "make_rate"] == pytest.approx(2 / 3)
    assert result.loc["both", "shots"] == 7