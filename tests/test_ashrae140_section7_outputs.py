"""ASHRAE 140-2023 Section 7.3 outputs that Annex A3 does not grade.

Peak loads, free-float temperatures, annual incident solar radiation, sky
temperature and the monthly loads of Cases 600 and 900 have no acceptance
range: they are compared with the spread (min-max) of the six example programs
of Informative Annex B8 (``Std140_TF_Results.xlsx``). Those values are
copyright ASHRAE and are installed only locally
(``examples/ashrae140_bestest/section7_example_results.py``); without them the
comparison test is skipped.

The comparison is a regression guard, not a compliance claim: outputs inside
the spread must stay inside, and the outputs listed in ``KNOWN_OUTSIDE`` (the
open gaps, mostly the summer solar gains of the south window) may not grow in
number.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "ashrae140_bestest"
sys.path.insert(0, str(EXAMPLES_DIR))

import section7_outputs as s7  # noqa: E402
from case_definitions import WEATHER_FILE  # noqa: E402
from section7_example_results import load  # noqa: E402

EXAMPLES = load()
needs_examples = pytest.mark.skipif(
    EXAMPLES is None,
    reason="ASHRAE 140-2023 Annex B8 example results not installed (Standards/local_reference_data/)",
)

# Outputs outside the example-program spread today (window g-value applied
# hour by hour from Table 7-12). The sky of the default radiation model (outdoor
# air - 11 K) is warmer than the programs on average and at its minimum; the free-float maxima of the low-mass cases and
# some shoulder-season monthly loads are high.


def _labels(group, *labels):
    return {(group, label) for label in labels}


KNOWN_OUTSIDE = (
    _labels("peak_kW", "630 cooling", "960 cooling")
    | _labels("free_float_C", "600FF max", "650FF mean", "650FF max", "680FF min", "680FF max")
    | _labels("sky_C", "mean", "min")
    | _labels("monthly_heating_kWh", "600 04", "600 08", "600 09", "600 10", "900 04", "900 10")
    | _labels("monthly_cooling_kWh", "600 02", "600 03", "600 09", "600 11", "900 03", "900 04",
              "900 09", "900 10", "900 11", "900 12")
    | _labels("monthly_peak_heating_kW", "900 04", "900 10", "900 12")
    | _labels("monthly_peak_cooling_kW", "600 05", "900 01", "900 02", "900 03", "900 04",
              "900 05", "900 11")
)


def test_weather_frame_is_the_simulated_year():
    df = s7._weather_frame()
    assert len(df) == 8760
    assert df.index[0] == pd.Timestamp("2009-01-01 00:00")


def test_horizontal_incident_solar_equals_the_weather_file_global_horizontal():
    """On a horizontal surface the ISO 52010-1 total must give back the
    measured global horizontal irradiance of the EPW (column 14)."""
    epw = pd.read_csv(WEATHER_FILE, skiprows=8, header=None)
    ghi_kWh_m2 = epw[13].sum() / 1000.0
    assert s7.incident_solar_kWh_m2()["horizontal"] == pytest.approx(ghi_kWh_m2, rel=0.005)


@pytest.mark.parametrize("case", ["650", "950"])
def test_night_ventilation_cases_cool_only_from_7_to_18(case):
    """Sections 7.2.2.1.5 and 7.2.2.2.5: cooling is available 07:00-18:00 only."""
    q_c = s7.hourly_results(case)["Q_C"]
    night = (q_c.index.hour < 7) | (q_c.index.hour >= 18)
    assert q_c[night].max() == 0.0
    assert q_c[~night].max() > 0.0


@needs_examples
def test_section7_outputs_against_the_example_programs():
    rows = s7.comparison_rows(EXAMPLES)
    assert all(row["spread"] is not None for row in rows)
    outside = {(row["group"], row["label"]) for row in rows if not row["inside"]}
    new = sorted(outside - KNOWN_OUTSIDE)
    assert not new, "outside the example-program spread: " + ", ".join(
        f"{g} {lab} = {next(r['value'] for r in rows if (r['group'], r['label']) == (g, lab)):.3f}"
        for g, lab in new
    )


@needs_examples
def test_incident_solar_is_inside_the_example_spread_on_every_surface():
    rows = [r for r in s7.comparison_rows(EXAMPLES) if r["group"] == "incident_kWh_m2"]
    assert len(rows) == 5 and all(r["inside"] for r in rows)


def test_sky_temperature_of_the_table_model_is_air_minus_delta_theta_er():
    sky = s7.sky_temperature_C()
    t_air = s7._weather_frame()["T2m"].astype(float)
    assert sky["mean"] == pytest.approx(t_air.mean() - 11.0)
    assert sky["min"] == pytest.approx(t_air.min() - 11.0)


def test_dynamic_sky_models_are_colder_than_the_air_on_average():
    t_air = s7._weather_frame()["T2m"].astype(float).mean()
    for stats in s7.sky_temperature_models_C().values():
        assert np.isfinite(list(stats.values())).all()
        assert stats["mean"] < t_air
