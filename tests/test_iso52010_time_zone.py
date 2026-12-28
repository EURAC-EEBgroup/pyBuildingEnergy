"""Sun position and time zone: daylight saving time (PVGIS) and half-hour zones (EPW)."""

import numpy as np
import pandas as pd
import pytest
from pvlib.solarposition import get_solarposition

from pybuildingenergy.source.utils import Calculation_ISO_52010, ISO52010, WeatherDataResult


def _clear_day_weather(latitude, longitude, start, tz):
    """Beam only while the sun is up, stamped at the start of each hour of ``tz``."""
    index = pd.date_range(start, periods=8760, freq="h", tz=tz)
    # ISO 52010-1 takes the sun position at the middle of the hour
    sun = get_solarposition(index + pd.Timedelta(minutes=30), latitude, longitude)
    altitude = np.radians(sun["elevation"].to_numpy())
    azimuth = np.radians(sun["azimuth"].to_numpy())
    dni = np.where(altitude > np.radians(5.0), 800.0, 0.0)
    weather = pd.DataFrame({"T2m": 20.0, "Gb(n)": dni, "Gd(h)": 0.0}, index=index.tz_localize(None))
    beam = {
        "HOR": dni * np.sin(altitude),
        "EV": dni * np.clip(np.cos(altitude) * np.sin(azimuth), 0.0, None),
        "SV": dni * np.clip(-np.cos(altitude) * np.cos(azimuth), 0.0, None),
        "WV": dni * np.clip(-np.cos(altitude) * np.sin(azimuth), 0.0, None),
    }
    return weather, beam


def _assert_beam_matches(sim_df, beam):
    sim_df = sim_df.iloc[-8760:]  # without the December warm-up
    for orientation, expected in beam.items():
        calculated = sim_df[f"I_sol_dir_w_{orientation}"].to_numpy()
        assert np.abs(calculated - expected).max() < 15.0, orientation


@pytest.mark.parametrize("latitude, longitude, january_offset", [
    (45.0, 8.0, 1),        # Italy, summer time from March to October
    (-33.9, 151.2, 11),    # Sydney, summer time from October to April
    (28.6, 77.2, 5),       # New Delhi, UTC+5:30, no summer time
    (47.6, -52.7, -3),     # St. John's, UTC-3:30 with summer time
])
def test_pvgis_sun_position_follows_the_clock(monkeypatch, latitude, longitude, january_offset):
    weather, beam = _clear_day_weather(latitude, longitude, "2009-01-01", "UTC")
    monkeypatch.setattr(ISO52010, "get_tmy_data_pvgis", lambda building_object: WeatherDataResult(
        elevation=0.0, weather_data=weather, utc_offset=january_offset,
        latitude=latitude, longitude=longitude))

    sim_df = Calculation_ISO_52010({"building_surface": []}, None, weather_source="pvgis").sim_df

    _assert_beam_matches(sim_df, beam)


def test_epw_half_hour_time_zone(monkeypatch):
    weather, beam = _clear_day_weather(28.6, 77.2, "2009-01-01", "Asia/Kolkata")
    columns = ["temp_air", "relative_humidity", "ghi", "dni", "dhi", "ghi_infrared",
               "wind_speed", "wind_direction", "atmospheric_pressure"]
    data = pd.DataFrame(0.0, index=weather.index.tz_localize("Asia/Kolkata"), columns=columns)
    data["dni"] = weather["Gb(n)"].to_numpy()
    header = {"altitude": 216.0, "TZ": 5.5, "latitude": 28.6, "longitude": 77.2}
    monkeypatch.setattr("pvlib.iotools.epw.read_epw", lambda path: (data, header))

    sim_df = Calculation_ISO_52010({"building_surface": []}, "delhi.epw", weather_source="epw").sim_df

    _assert_beam_matches(sim_df, beam)
