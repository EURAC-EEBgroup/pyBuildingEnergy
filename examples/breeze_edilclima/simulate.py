"""Run the unmodified single-zone thermal solver with declared local boundaries."""

from copy import deepcopy
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from pybuildingenergy.source import generate_profile, utils

from .weather import simulation_weather


VARIANTS = {
    "baseline": "Documented independent sensible benchmark",
    "air_control": "Change the thermostat variable to air temperature",
    "solar_plus_1h": "Advance sun position by one hour without moving weather or schedules",
    "no_shutter_solar": "Keep curtain and thermal shutter state but transmit solar through the shutter",
    "native_ground": "Use the library's ISO 13370 ground calculation with its fixed floor resistance",
    "without_internal_mass": "Remove same-zone partitions and floors from the lumped thermal capacity",
}


def simulate(weather, config, variant="baseline", *, trace=None, prepared_weather=None):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown simulation variant {variant}")
    building = deepcopy(config["building"])
    options = dict(config["solver"])
    if variant == "air_control":
        options["hvac_control_variable"] = "air"
    if variant == "without_internal_mass":
        for surface in building["building_surface"]:
            if surface["boundary"] == "ADIABATIC":
                surface["thermal_capacity"] = 0.0
    prepared = prepared_weather if prepared_weather is not None else simulation_weather(
        weather, config, solar_hour_shift=float(variant == "solar_plus_1h"), close_shutters=variant != "no_shutter_solar")
    ground = config["ground"]
    native_ground = utils.ISO52016.Temp_calculation_of_ground

    def ground_boundary(building_object, **kwargs):
        if variant == "native_ground":
            ground_building = deepcopy(building_object)
            ground_building["building_parameters"]["temperature_setpoints"]["cooling_setpoint"] = config["reported_cooling_setpoint_C"]
            return native_ground(ground_building, lambda_gr=ground["soil_conductivity_W_mK"], psi_k=0, **kwargs)
        return utils.temp_ground(R_gr_ve=ground["virtual_resistance_m2K_W"], Theta_gr_ve=np.full(12, ground["temperature_C"]),
                                 thermal_bridge_heat=0.0, ground_contact_area=ground["area_m2"])

    # The local engine has neither an offline PVGIS CSV entry point nor an explicit
    # ground-R override. Patch the calling boundaries only, as in the offline BESTEST
    # example. All matrix assembly, controls and state integration remain in ISO52016.
    make_profile = partial(generate_profile.HourlyProfileGenerator, start_year=config["calendar_year"] - 1)
    with (patch.object(utils, "Calculation_ISO_52010", return_value=utils.simdf_52010(sim_df=prepared)),
          patch.object(utils.ISO52016, "Temp_calculation_of_ground", side_effect=ground_boundary),
          patch.object(generate_profile, "HourlyProfileGenerator", new=make_profile),
          patch.object(utils, "tqdm", new=partial(utils.tqdm, disable=True)),
          trace.capture() if trace is not None else nullcontext()):
        hourly, _ = utils.ISO52016.Temperature_and_Energy_needs_calculation(building, weather_source="pvgis", **options)
    if not hourly.index.equals(weather.index):
        raise ValueError("Solver output is misaligned with the annual weather index")
    required = ["Q_H", "Q_C", "T_air", "T_op", "T_ext", "Q_ve", "Q_internal_gains", "Q_solar_gains",
                "Q_tr_window", "Q_tr_opaque", "Q_ground", "Q_tb", "H_ve"]
    if not np.isfinite(hourly[required]).all().all() or (hourly["Q_H"] < 0).any() or (hourly["Q_C"] != 0).any():
        raise ValueError("Unexpected nonfinite outputs, negative heating, or active cooling")
    available = np.array(building["building_parameters"]["heating_profile"]["hourly"], dtype=bool)
    if (hourly.loc[~available, "Q_H"] != 0).any():
        raise ValueError("Solver used heating outside the season")
    return hourly[required].assign(T_rad=2 * hourly["T_op"] - hourly["T_air"], heating_available=available)
