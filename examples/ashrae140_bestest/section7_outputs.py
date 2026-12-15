"""pybuildingenergy results for the Section 7.3 outputs without Annex A3 ranges.

ASHRAE 140-2023 Section 7.3 asks for more outputs than the annual loads that
Annex A3 grades: annual hourly-integrated peak loads (7.3.1.2), free-float
zone temperatures (7.3.1.4), annual incident solar radiation (7.3.1.5), sky
temperature (7.3.1.7) and the monthly loads and peaks of Cases 600 and 900
(7.3.2). They are compared with the spread of the example programs of
Informative Annex B8 (see section7_example_results.py); that comparison is a
diagnostic, not an acceptance test.

Not computed here, because pybuildingenergy has no matching quantity:

* annual transmitted solar radiation (7.3.1.6): ISO 52016-1 models a window
  with its total solar energy transmittance (SHGC, direct transmission plus
  the inward-flowing absorbed part), not the transmitted radiation alone;
* the specific-day hourly outputs and the 900FF temperature bins, which are
  only charted in Annex B8.

Usage: python examples/ashrae140_bestest/section7_outputs.py
"""

from __future__ import annotations

import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLES_DIR.parent.parent / "src"))
sys.path.insert(0, str(EXAMPLES_DIR))

from case_definitions import WEATHER_FILE, build_bestest_case, build_case, build_case_960  # noqa: E402
from section7_example_results import LOAD_CASES, load, spread  # noqa: E402
from pybuildingenergy.source import utils as _utils  # noqa: E402
from pybuildingenergy.source.utils import ISO52016  # noqa: E402

FREE_FLOAT_CASES = ("600FF", "900FF", "650FF", "950FF", "680FF", "980FF")
SURFACE_COLUMNS = {"horizontal": "HOR", "north": "NV", "east": "EV", "south": "SV", "west": "WV"}


def _simulate(bui):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = ISO52016.Temperature_and_Energy_needs_calculation(
            bui, weather_source="epw", path_weather_file=str(WEATHER_FILE),
            c_int_per_A_us=0.0, hvac_control_variable="air",
        )
    return out[0] if isinstance(out, tuple) else out


@lru_cache(maxsize=None)
def hourly_results(case: str):
    """Hourly result frame of one Section 7 case ("600", "900FF", ...)."""
    if case == "960":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = ISO52016.simulate_envelope_multizone_free_floating(
                build_case_960(), path_weather_file=str(WEATHER_FILE),
                weather_source="epw", c_int_per_A_us=0.0, hvac_control_variable="air",
            )
        return out[0] if isinstance(out, tuple) else out
    free_float = case.endswith("FF")
    bui = build_bestest_case(int(case.removesuffix("FF")))
    if free_float:
        bui["building_parameters"]["system_capacities"].update(
            {"heating_capacity": 0.0, "cooling_capacity": 0.0})
    return _simulate(bui)


def peak_loads_kW(case: str) -> dict:
    """Annual hourly-integrated peak heating and sensible cooling (Section 7.3.1.2)."""
    df = hourly_results(case)
    if case == "960":  # back zone: +heating, -cooling
        q = df["Q_HVAC_back"]
        return {"heating": q.max() / 1000.0, "cooling": -q.min() / 1000.0}
    return {"heating": df["Q_H"].max() / 1000.0, "cooling": df["Q_C"].max() / 1000.0}


def free_float_C(case: str) -> dict:
    """Annual mean, minimum and maximum zone-air temperature (Section 7.3.1.4);
    for Case 960 the sun zone."""
    df = hourly_results(case)
    t = df["T_air_sun"] if case == "960" else df["T_air"]
    return {"mean": float(t.mean()), "min": float(t.min()), "max": float(t.max())}


def monthly(case: str) -> dict:
    """Monthly loads [kWh] and hourly-integrated peaks [kW] (Section 7.3.2)."""
    df = hourly_results(case)
    by_month = df.groupby(df.index.month)
    return {
        "heating_kWh": list(by_month["Q_H"].sum() / 1000.0),
        "cooling_kWh": list(by_month["Q_C"].sum() / 1000.0),
        "peak_heating_kW": list(by_month["Q_H"].max() / 1000.0),
        "peak_cooling_kW": list(by_month["Q_C"].max() / 1000.0),
    }


@lru_cache(maxsize=None)
def _weather_frame():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = _utils.Calculation_ISO_52010(build_case("light"), str(WEATHER_FILE),
                                          weather_source="epw").sim_df
    # The frame starts with a December warm-up month; keep the simulated year.
    return df.iloc[-8760:]


def incident_solar_kWh_m2() -> dict:
    """Annual total incident solar radiation on the Case 600 surfaces (Section
    7.3.1.5), as the ISO 52010-1 calculation feeding the simulation gives it."""
    df = _weather_frame()
    return {surface: float(df[f"I_sol_tot_{col}"].sum()) / 1000.0
            for surface, col in SURFACE_COLUMNS.items()}


def sky_temperature_C(delta_theta_er: float = 11.0) -> dict:
    """Annual mean, minimum and maximum sky temperature (Section 7.3.1.7) that
    the Section 7 cases use.

    The cases run the default external radiation model ("table"): the sky is
    the outdoor air minus a constant delta_Theta_er (ISO 52016-1, 6.5.13.3,
    11 K by default), so that is the sky temperature reported here. The
    ``sky_temperature_model`` options (Berdahl-Fromberg, Swinbank, EPW
    infrared) apply only with ``external_radiation_model="dynamic"``; see
    ``sky_temperature_models_C``.
    """
    t = _weather_frame()["T2m"].astype(float).to_numpy() - float(delta_theta_er)
    return {"mean": float(t.mean()), "min": float(t.min()), "max": float(t.max())}


def sky_temperature_models_C() -> dict:
    """Sky temperature of each ``sky_temperature_model`` (dynamic radiation model only)."""
    df = _weather_frame()
    out = {}
    for model in ("berdahl_fromberg", "swinbank", "epw_ir"):
        t = np.array([_utils._sky_temperature_from_weather(df, i, model) for i in range(len(df))])
        out[model] = {"mean": float(t.mean()), "min": float(t.min()), "max": float(t.max())}
    return out


def comparison_rows(examples: dict | None = None) -> list[dict]:
    """Every compared output with the example-program spread, when installed."""
    examples = load() if examples is None else examples
    rows = []

    def add(group, label, value, *keys, index=None):
        lim = None
        if examples is not None:
            if index is None:
                lim = spread(examples, *keys)
            else:
                values = [p[keys[0]][keys[1]][keys[2]][index] for p in examples["programs"].values()
                          if p[keys[0]][keys[1]][keys[2]][index] is not None]
                lim = (min(values), max(values)) if values else None
        rows.append({"group": group, "label": label, "value": value, "spread": lim,
                     "inside": None if lim is None else lim[0] <= value <= lim[1]})

    for case in LOAD_CASES:
        for metric, value in peak_loads_kW(case).items():
            add("peak_kW", f"{case} {metric}", value, "peak_loads_kW", case, metric)
    for case in FREE_FLOAT_CASES + ("960",):
        for stat, value in free_float_C(case).items():
            add("free_float_C", f"{case} {stat}", value, "free_float_C", case, stat)
    for surface, value in incident_solar_kWh_m2().items():
        add("incident_kWh_m2", surface, value, "incident_solar_kWh_m2", surface)
    for stat, value in sky_temperature_C().items():
        add("sky_C", stat, value, "sky_temperature_C", stat)
    for case in ("600", "900"):
        for metric, values in monthly(case).items():
            for i, value in enumerate(values):
                add(f"monthly_{metric}", f"{case} {i + 1:02d}", value, "monthly", case, metric, index=i)
    return rows


def main():
    rows = comparison_rows()
    for row in rows:
        lim = row["spread"]
        where = ("no example results installed" if lim is None
                 else "inside the example spread" if row["inside"]
                 else ("below" if row["value"] < lim[0] else "above") + " the example spread")
        print(f"{row['group']:<26} {row['label']:<16} {row['value']:10.3f}  {where}")
    graded = [r for r in rows if r["inside"] is not None]
    if graded:
        print(f"\n{sum(r['inside'] for r in graded)}/{len(graded)} outputs inside the example spread "
              "(diagnostic only: Annex A3 gives no range for these outputs)")


if __name__ == "__main__":
    main()
