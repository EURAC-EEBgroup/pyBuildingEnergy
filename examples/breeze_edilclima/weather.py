"""Read and validate the supplied TMY and feed local ISO 52010 transposition."""

from collections import defaultdict

import numpy as np
import pandas as pd
from pvlib.iotools import read_pvgis_tmy
from pvlib.solarposition import get_solarposition

from pybuildingenergy.source.utils import ISO52010, _classify_surface_orientation, _prepend_december_warmup_to_previous_year

from .mapping import expand_week


def load_pvgis(path, year):
    weather, meta = read_pvgis_tmy(path, map_variables=False)
    weather["source_timestamp_utc"] = weather.index
    timestamps = pd.to_datetime(dict(year=year, month=weather.index.month, day=weather.index.day, hour=weather.index.hour))
    weather.index = pd.DatetimeIndex(timestamps, name="timestamp")
    target = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", inclusive="left", freq="h")
    if len(weather) != 8760 or not weather.index.equals(target) or weather.isna().any().any():
        raise ValueError("The supplied PVGIS file must cover one complete non-leap year")
    metadata = dict(meta["inputs"], months_selected=meta["months_selected"], filename=path.name)
    return weather, metadata


def _error_stats(error):
    return dict(mean=float(error.mean()), mae=float(error.abs().mean()), rmse=float(np.sqrt((error**2).mean())),
                max_abs=float(error.abs().max()), n=int(error.count()))


def compare_climate(connection, weather, metadata):
    climate = pd.read_sql_query('SELECT * FROM "0-Dati_Climatici_Orari" ORDER BY MM, GG, HH', connection)
    climate.index = pd.DatetimeIndex(pd.to_datetime(dict(year=weather.index[0].year, month=climate.pop("MM"),
                                                         day=climate.pop("GG"), hour=climate.pop("HH"))), name="timestamp")
    if not climate.index.equals(weather.index):
        raise ValueError("Edilclima climate and PVGIS TMY have different hourly keys")
    comparison = climate.add_prefix("EC_").join(weather)
    comparison["PVGIS_BHI"] = weather["G(h)"] - weather["Gd(h)"]
    comparison["EC_GHI"] = climate["RDIR"] + climate["RDIF"]
    comparison["PVGIS_sky_temperature_C"] = (weather["IR(h)"] / 5.670374419e-8)**0.25 - 273.15
    irradiance_time = pd.DatetimeIndex(weather["source_timestamp_utc"]) + pd.to_timedelta(metadata["irradiance time offset"], unit="h")
    solar = get_solarposition(irradiance_time, metadata["latitude"], metadata["longitude"], altitude=metadata["elevation"])
    comparison["SPA_solar_elevation_deg"] = solar["elevation"].to_numpy()
    comparison["SPA_solar_azimuth_deg"] = solar["azimuth"].to_numpy()
    projected_beam = weather["Gb(n)"] * np.clip(np.sin(np.deg2rad(comparison["SPA_solar_elevation_deg"])), 0, 1)
    comparison = comparison.assign(PVGIS_DNI_times_sin_SPA_elevation=projected_beam.to_numpy())
    deltas = {"air_temperature_C": climate["TEMP"] - weather["T2m"], "relative_humidity_pct": climate["UREL"] - weather["RH"],
              "wind_speed_m_s": climate["VELV"] - weather["WS10m"], "diffuse_horizontal_W_m2": climate["RDIF"] - weather["Gd(h)"],
              "global_horizontal_W_m2": comparison["EC_GHI"] - weather["G(h)"],
              "RDIR_minus_PVGIS_BHI_W_m2": climate["RDIR"] - comparison["PVGIS_BHI"],
              "RDIR_minus_PVGIS_DNI_W_m2": climate["RDIR"] - weather["Gb(n)"],
              "BHI_minus_projected_DNI_W_m2": comparison["PVGIS_BHI"] - projected_beam}
    summaries = {key: _error_stats(value) for key, value in deltas.items()}
    summaries["temperature_shift_MAE_C"] = {str(shift): _error_stats(climate["TEMP"] - weather["T2m"].shift(shift))["mae"]
                                             for shift in (-2, -1, 0, 1, 2)}
    summaries["sky_temperature_C_range"] = [float(comparison["PVGIS_sky_temperature_C"].min()),
                                           float(comparison["PVGIS_sky_temperature_C"].max())]
    return comparison, summaries


def _solar_planes(weather, building, metadata, solar_hour_shift):
    """Use actual roof tilts and provide area-weighted irradiance for the engine's HOR group."""
    planes = defaultdict(lambda: defaultdict(float))
    for surface in building["building_surface"]:
        if surface["boundary"] != "EXTERNAL":
            continue
        azimuth, tilt = (surface["orientation"][key] for key in ("azimuth", "tilt"))
        orientation = _classify_surface_orientation(azimuth, tilt)
        plane = (round(azimuth, 3) % 360, round(tilt, 3))
        planes[orientation][plane] += surface["area"]
    calendar = pd.DataFrame({"day of year": weather.index.dayofyear,
                             "hour of day": weather.index.hour + metadata["irradiance time offset"] + solar_hour_shift},
                            index=weather.index)
    grouped = {}
    for orientation, areas in sorted(planes.items()):
        weighted = np.zeros((len(weather), 3))
        for (azimuth, tilt), area in sorted(areas.items()):
            result, *_ = ISO52010.Solar_irradiance_calculation(
                latitude_deg=metadata["latitude"], longitude_deg=metadata["longitude"], timezone=0.0,
                beta_ic_deg=tilt, gamma_ic_deg=180 - azimuth, DHI=weather["Gd(h)"], DNI=weather["Gb(n)"],
                ground_solar_reflectivity=0.2, calendar=calendar, n_timesteps=len(weather), n_days=365,
                building_object=building,
            )
            weighted += area * result.solar_irradiance.to_numpy()
        group = weighted / sum(areas.values())
        for column, series in zip(("I_sol_tot", "I_sol_dif", "I_sol_dir_w"), group.T, strict=True):
            grouped[f"{column}_{orientation}"] = series
    return pd.DataFrame(grouped, index=weather.index)


def simulation_weather(weather, config, *, solar_hour_shift=0.0, close_shutters=True):
    building = config["building"]
    base = weather.drop(columns="source_timestamp_utc").copy()
    base["hour of day"] = base.index.hour + 1
    base["day of year"] = base.index.dayofyear
    base = base.join(_solar_planes(base, building, config["weather"], solar_hour_shift))
    full_year = _prepend_december_warmup_to_previous_year(base)
    factors = {}
    for name, schedule in config["closure_schedules"].items():
        curtain = expand_week(schedule["curtain"], full_year.index)
        shutter = expand_week(schedule["shutter"], full_year.index)
        factor = 1 - curtain * (1 - schedule["curtain_g_factor"])
        factors[f"W_{name}"] = factor * (1 - shutter) if close_shutters else factor
    return full_year.join(pd.DataFrame(factors, index=full_year.index))
