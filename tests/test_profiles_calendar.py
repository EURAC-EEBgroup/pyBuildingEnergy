"""Seasonal / hourly use profiles and the holiday calendar (generate_profile.py)."""

import warnings
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from pybuildingenergy.source import generate_profile as gp
from pybuildingenergy.source.generate_profile import (
    HourlyProfileGenerator,
    normalize_country,
    normalize_profile,
    resolve_holiday_calendar,
)
from pybuildingenergy.source.utils import ISO52016

WD = [0.5] * 24
WE = [0.2] * 24


def _gen(profile, country="IT", region=None, start_year=2025):
    g = HourlyProfileGenerator(
        country=country, region=region, start_year=start_year,
        category_profiles={"appliances": profile},
    )
    return g.generate().set_index("datetime")


# ---------------------------------------------------------------- country / region
@pytest.mark.parametrize(
    "value, code",
    [("AT", "AT"), ("aut", "AT"), ("Austria", "AT"), ("Italy", "IT"), ("United Kingdom", "GB"),
     ("Czechia", "CZ"), ("de", "DE"), ("Atlantis", None), ("", None), (None, None)],
)
def test_normalize_country(value, code):
    assert normalize_country(value) == code


def test_country_and_region_from_the_building():
    cal = resolve_holiday_calendar({"country": "Germany", "region": "by"})
    assert (cal.country, cal.region, cal.source) == ("DE", "BY", "building")


def test_unknown_region_raises():
    with pytest.raises(ValueError, match="region 'XX'"):
        resolve_holiday_calendar({"country": "IT", "region": "XX"})


def test_invalid_lookup_raises():
    with pytest.raises(ValueError, match="country_lookup"):
        resolve_holiday_calendar({"country_lookup": "opencage"})


def test_fallback_to_italy_with_a_warning():
    with pytest.warns(RuntimeWarning, match="IT holidays are used"):
        cal = resolve_holiday_calendar({"latitude": 48.1, "longitude": 11.6, "country_lookup": "none"})
    assert (cal.country, cal.source) == ("IT", "default")


def test_unknown_country_name_warns_and_uses_the_coordinates():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cal = resolve_holiday_calendar({"country": "Atlantis", "country_lookup": "none"})
    msgs = [str(w.message) for w in caught]
    assert any("Atlantis" in m for m in msgs)
    assert cal.country == "IT"


def test_offline_lookup_from_the_coordinates():
    pytest.importorskip("reverse_geocode")
    assert resolve_holiday_calendar({"latitude": 48.14, "longitude": 11.58}).country == "DE"
    # border towns
    assert gp.get_country_code_from_latlon(47.697, 8.69) == "DE"  # Buesingen, enclave in CH
    assert gp.get_country_code_from_latlon(45.956, 13.648) == "SI"  # Nova Gorica
    cal = resolve_holiday_calendar({"latitude": 46.5, "longitude": 11.35, "region": "BZ"})
    assert (cal.country, cal.region, cal.source) == ("IT", "BZ", "reverse_geocode")


def test_offline_lookup_without_the_package_returns_the_default(monkeypatch):
    monkeypatch.setattr(gp, "_offline_country", lambda lat, lon: None)
    assert gp.get_country_code_from_latlon(48.14, 11.58) == "IT"


def test_nominatim_lookup_reads_country_and_region(monkeypatch):
    gp._nominatim_lookup.cache_clear()
    resp = MagicMock()
    resp.json.return_value = {"address": {"country_code": "it", "ISO3166-2-lvl4": "IT-32",
                                          "ISO3166-2-lvl6": "IT-BZ"}}
    with patch("requests.get", return_value=resp) as get:
        cal = resolve_holiday_calendar({"latitude": 46.5, "longitude": 11.35,
                                        "country_lookup": "nominatim"})
        resolve_holiday_calendar({"latitude": 46.5, "longitude": 11.35,
                                  "country_lookup": "nominatim"})
    assert (cal.country, cal.region, cal.source) == ("IT", "BZ", "nominatim")
    assert get.call_count == 1  # cached per location
    assert get.call_args.kwargs["headers"]["User-Agent"].startswith("pybuildingenergy/")
    gp._nominatim_lookup.cache_clear()


def test_nominatim_failure_falls_back_with_a_warning(monkeypatch):
    gp._nominatim_lookup.cache_clear()
    with patch("requests.get", side_effect=OSError("offline")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cal = resolve_holiday_calendar({"latitude": 1.0, "longitude": 2.0,
                                            "country_lookup": "nominatim"})
    assert cal.source == "default"
    assert any("Nominatim lookup failed" in str(w.message) for w in caught)
    gp._nominatim_lookup.cache_clear()


def test_regional_holidays_are_used():
    # Whit Monday 2026-05-25 is a holiday in Bolzano, not in the rest of Italy
    day = pd.Timestamp("2026-05-25 10:00")
    assert _gen({"weekday": WD, "weekend": WE}, region="BZ").loc[day, "is_holiday"]
    assert not _gen({"weekday": WD, "weekend": WE}).loc[day, "is_holiday"]


def test_generator_accepts_country_names():
    assert HourlyProfileGenerator(country="Austria").country == "AT"
    with pytest.raises(ValueError, match="not available"):
        HourlyProfileGenerator(country="Atlantis")


# ---------------------------------------------------------------- periods
def test_month_periods_and_rest_of_the_year():
    df = _gen({"weekday": WD, "weekend": WE,
               "periods": [{"months": [6, 7, 8], "weekday": [1.0] * 24, "weekend": [0.9] * 24}]})
    p = df["appliances_profile"]
    assert p.loc["2026-07-01 10:00"] == 1.0  # Wednesday
    assert p.loc["2026-07-04 10:00"] == 0.9  # Saturday
    assert p.loc["2026-03-04 10:00"] == 0.5
    assert p.loc["2026-03-07 10:00"] == 0.2
    assert p.loc["2026-09-01 00:00"] == 0.5


def test_date_period_wraps_over_the_new_year():
    df = _gen({"weekday": WD, "weekend": WE,
               "periods": [{"name": "xmas", "from": "12-20", "to": "01-06",
                            "weekday": [0.0] * 24, "weekend": [0.0] * 24}]})
    p = df["appliances_profile"]
    assert p.loc["2025-12-19 23:00"] > 0
    assert p.loc["2025-12-20 00:00"] == 0
    assert p.loc["2026-01-06 23:00"] == 0
    assert p.loc["2026-01-07 00:00"] > 0
    assert p.loc["2026-12-31 12:00"] == 0


def test_holidays_use_the_weekend_profile_of_the_period():
    df = _gen({"weekday": WD, "weekend": WE,
               "periods": [{"months": [8], "weekday": [1.0] * 24, "weekend": [0.7] * 24}]})
    assert df.loc["2026-08-14 10:00", "appliances_profile"] == 1.0  # Friday
    assert df.loc["2026-08-15 10:00", "appliances_profile"] == 0.7  # Ferragosto


@pytest.mark.parametrize(
    "periods, match",
    [
        ([{"months": [6, 7]}, {"months": [7, 8]}], "overlap"),
        ([{"months": [6]}, {"from": "06-30", "to": "07-02"}], "overlap"),
        ([{"month": [6]}], "unknown keys"),
        ([{"months": [13]}], "1-12"),
        ([{"from": "02-30", "to": "03-01"}], "not a valid date"),
        ([{"from": "6/1", "to": "07-01"}], "MM-DD"),
        ([{"from": "06-01"}], "both 'from' and 'to'"),
        ([{"months": [6], "from": "06-01", "to": "06-30"}], "either"),
    ],
)
def test_invalid_periods(periods, match):
    for p in periods:
        p.setdefault("weekday", WD)
        p.setdefault("weekend", WE)
    with pytest.raises(ValueError, match=match):
        _gen({"weekday": WD, "weekend": WE, "periods": periods})


def test_period_needs_both_day_types():
    with pytest.raises(ValueError, match="'weekend'"):
        normalize_profile({"weekday": WD, "weekend": WE,
                           "periods": [{"months": [1], "weekday": WD}]}, "x")


@pytest.mark.parametrize(
    "profile, match",
    [
        ({"weekday": [1.0] * 23, "weekend": WE}, "24 values"),
        ({"weekday": WD}, "'weekend'"),
        ({"weekday": [-0.1] * 24, "weekend": WE}, "not negative"),
        ({"weekday": [np.nan] * 24, "weekend": WE}, "finite"),
        ({"hourly": [1.0] * 100}, "8760 or 8784"),
        ({"hourly": [1.0] * 8760, "weekday": WD, "weekend": WE}, "cannot be combined"),
    ],
)
def test_invalid_profiles(profile, match):
    with pytest.raises(ValueError, match=match):
        normalize_profile(profile, "appliances")


# ---------------------------------------------------------------- hourly series
def test_hourly_series_is_read_by_date():
    series = np.arange(8760, dtype=float)
    p = _gen({"hourly": series})["appliances_profile"]
    assert p.loc["2026-01-01 00:00"] == 0
    assert p.loc["2026-01-02 05:00"] == 29
    assert p.loc["2026-12-31 23:00"] == 8759
    assert p.loc["2025-12-01 00:00"] == p.loc["2026-12-01 00:00"]  # warm-up December


def test_hourly_series_in_a_leap_year():
    series = np.arange(8760, dtype=float)
    p = _gen({"hourly": series}, start_year=2027)["appliances_profile"]  # 2028 is a leap year
    assert p.loc["2028-02-29 10:00"] == p.loc["2028-02-28 10:00"]
    assert p.loc["2028-03-01 00:00"] == 59 * 24
    leap = np.arange(8784, dtype=float)
    q = _gen({"hourly": leap}, start_year=2027)["appliances_profile"]
    assert q.loc["2028-02-29 00:00"] == 59 * 24
    assert q.loc["2028-12-31 23:00"] == 8783


# ---------------------------------------------------------------- building input
def _bui(**bp):
    return {"building": {"building_type_class": "Residential_apartment"},
            "building_parameters": {"internal_gains": [], **bp}}


def _defaults():
    d = {"Residential_apartment": [1.0] * 24}
    return dict(occupants_schedule_workdays=d, occupants_schedule_weekend=d,
                appliances_schedule_workdays=d, appliances_schedule_weekend=d,
                lighting_schedule_workdays=d, lighting_schedule_weekend=d)


def test_category_profiles_keep_the_periods():
    period = {"months": [7], "weekday": [0.0] * 24, "weekend": [0.0] * 24}
    bui = _bui(
        internal_gains=[{"name": "appliances", "full_load": 3.0, "weekday": WD, "weekend": WE,
                         "periods": [period]}],
        ventilation_profile={"hourly": np.ones(8760)},
    )
    cp = ISO52016.generate_category_profile(bui, **_defaults())
    assert len(cp["appliances"]["periods"]) == 1
    assert cp["ventilation"]["hourly"] is not None
    df = HourlyProfileGenerator(start_year=2025, category_profiles=cp).generate().set_index("datetime")
    assert df.loc["2026-07-15 12:00", "appliances_profile"] == 0.0
    assert df.loc["2026-06-15 12:00", "appliances_profile"] == 0.5


def test_malformed_building_profile_raises():
    bui = _bui(heating_profile={"weekday": [1] * 24, "weekend": [1] * 23})
    with pytest.raises(ValueError, match="heating_profile.weekend"):
        ISO52016.generate_category_profile(bui, **_defaults())


def test_missing_profiles_use_the_defaults():
    bui = _bui(internal_gains=[{"name": "occupants", "full_load": 2.0}])
    cp = ISO52016.generate_category_profile(bui, **_defaults())
    assert np.all(cp["occupancy"]["weekday"] == 1.0)
    assert cp["heating"]["weekday"] is not cp["occupancy"]["weekday"]


def test_zone_period_reaches_the_multizone_simulation():
    from tests.test_ventilation_boundary import _one_zone_building, _patched_weather

    def run(zone_profile):
        bui = _one_zone_building(custom_h_ve=400.0)
        bui["building"]["country"] = "IT"
        if zone_profile:
            bui["zones"][0]["appliances_profile"] = zone_profile
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with _patched_weather(72, -5.0):
                out = ISO52016.simulate_envelope_multizone_free_floating(
                    building_object=bui, use_profiles=True
                )
        return out["Phi_int_zone1"].to_numpy()

    on = {"weekday": [1.0] * 24, "weekend": [1.0] * 24}
    off_in_dec = dict(on, periods=[{"months": [12], "weekday": [0.0] * 24, "weekend": [0.0] * 24}])
    # the patched weather covers the first days of December
    assert run(off_in_dec).sum() < run(on).sum()


def test_generate_calendar_uses_the_holidays_package():
    """DHW calendar (EN 12831-3): public holidays of the holidays package, weekly rest days."""
    import pybuildingenergy as pybui

    cal = pybui.generate_calendar("Italy", 2025)
    assert len(cal) == 365
    assert set(cal["values"]) == {"Working", "Non-Working", "Holiday"}
    status = dict(zip(cal["days"].dt.strftime("%Y-%m-%d"), cal["values"]))
    assert status["2025-04-25"] == "Holiday"        # Liberazione (Friday)
    assert status["2025-04-20"] == "Holiday"        # Easter Sunday is a public holiday
    assert status["2025-01-11"] == "Non-Working"    # Saturday
    assert status["2025-01-13"] == "Working"
    # ISO code and English name give the same calendar; regions are supported
    assert pybui.generate_calendar("IT", 2025)["values"].equals(cal["values"])
    bz = pybui.generate_calendar("Italy", 2025, region="BZ")
    assert dict(zip(bz["days"].dt.strftime("%Y-%m-%d"), bz["values"]))["2025-06-09"] == "Holiday"  # Whit Monday
    # countries with another weekly rest (Israel: Friday-Saturday)
    il = pybui.generate_calendar("Israel", 2025)
    assert dict(zip(il["days"].dt.strftime("%Y-%m-%d"), il["values"]))["2025-01-03"] == "Non-Working"
    with pytest.raises(ValueError, match="Cannot resolve calendar"):
        pybui.generate_calendar("Atlantis", 2025)
