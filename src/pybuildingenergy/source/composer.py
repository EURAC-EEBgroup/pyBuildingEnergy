"""Compose a single-zone building with selectable HVAC systems into ONE combined
JSON, then run the pybuildingenergy simulation from that single file.

This is the library-side counterpart of ``examples/compose_single_zone_systems.py``
(which is now a thin CLI wrapper around this module). Any project that does
``pip install pybuildingenergy`` gets this natively - no ``sys.path`` hacks, no
copying example scripts around:

    import pybuildingenergy as pybui
    config = pybui.load_config("example_combined_config.json")
    result = pybui.simulate(config)
    print(result.report())

The catalog of selectable options (used by ``compose_config()`` to build a NEW
combined config from named options) is read from reference JSON files shipped
as package data under ``pybuildingenergy/data/generation_catalog/``:

    emission     <- emission_system_configuration_reference.json
    distribution <- distribution_system_configuration_reference.json
    generation   <- heat_pump_configuration_reference.json (+ a real EN 15316-4-1
                    BoilerGeneratorCalculator config, plus biomass/district/CHP)
    pv           <- pv_system_configuration_reference.json
    ahu          <- ahu_system_configuration_reference.json

Step 1 (compose): building + emission + distribution + generation are merged into
ONE JSON document with top-level keys:

    {
      "building": { ... single-zone BUI, as consumed by ISO 52016 ... },
      "hvac_system": { ... ONE flat dict, the exact shape pybuildingenergy's
                        HeatingSystemCalculator itself consumes (see
                        source/example_inputs.py::get_example_hvac_input) ... },
      "dhw": {...}, "pv": {...} or null
    }

``hvac_system`` merges the emission keys (emitter_type, nominal_power,
selected_emm_cont_circuit, emission_15316_2_config, ...) and the distribution
keys (distribution_calculation_mode, distribution_15316_3_config) at the SAME
flat level HeatingSystemCalculator expects, since that class computes emission +
distribution for SPACE HEATING in one call. Generation is always run
separately, for every kind including the EN 15316-4-1 boiler: the full
generator configuration is namespaced under "external_generation":
{"kind": ..., "config": {...}} so the document stays self-describing.

Why the boiler is NOT run through HeatingSystemCalculator's own
'boiler_15316_4_1' branch: that branch (and compute_step() in general) only
ever receives Q_H - there is no channel for Q_W (DHW), so it cannot couple the
boiler's efficiency curve to DHW load. BoilerGeneratorCalculator - the class
that actually implements EN 15316-4-1 - natively accepts Q_H_gen_out_kWh AND
Q_W_gen_out_kWh in the SAME call: it sizes the loss/efficiency curve on the
COMBINED load and splits the input energy back proportionally to each service
(E_H_gen_in / E_W_gen_in), mirroring the standard's own separate expenditure
factors epsilon_H,gen / epsilon_W,gen (Table 4). simulate() calls it that way.

Step 2 (simulate): ISO 52016 runs the building; HeatingSystemCalculator runs
emission + distribution for space heating; EmissionSystemCalculator /
DistributionSystemCalculator (reusing the SAME config's cooling/dhw blocks)
resolve cooling and DHW; then the chosen generator (from "external_generation")
is run ONCE with heating + DHW (+ cooling, for reversible generators) together.
"""

from __future__ import annotations

import copy
import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .check_input import sanitize_and_validate_BUI
from .cogeneration_15316_4_4 import CogenerationSystemCalculator
from .distribution_15316_3 import DistributionSystemCalculator
from .district_15316_4_5 import DistrictEnergySystemCalculator
from .emission_15316_2 import EmissionSystemCalculator
from .generation_15316_4_1 import BoilerGeneratorCalculator
from .heat_pump_15316_4_2 import HeatPumpSystemCalculator
from .iso_15316_1 import HeatingSystemCalculator
from .lighting_15193_1 import LightingSystemCalculator
from .primary_energy_52000_1 import PrimaryEnergyAccountingCalculator
from .renewables_15316_4_3_4_6 import RenewableEnergySystemCalculator
from .utils import ISO52016

CATALOG_DIR = Path(__file__).resolve().parent.parent / "data" / "generation_catalog"

DEFAULT_SCENARIO: dict[str, Any] = {
    "building": None,                       # None = built-in demo; or path to a single-zone BUI JSON
    "weather_source": "pvgis",              # "pvgis" needs no local file; "epw" needs weather_file
    "weather_file": None,
    "emission": "fan_coil_en15316_2_heating_cooling",
    "distribution": "analytical_detailed_dict",
    "generation": "boiler_15316_4_1",
    "pv": None,                             # e.g. "pv_with_battery_dispatch"
    "ahu": None,                            # e.g. "ahu_fixed_supply_basic"
    # EN 15193-1 lighting: LightingSystemCalculator options (installed_power_density_W_m2, F_D, F_O, F_C,
    # daylight_control_fraction, parasitic_power_W_m2, emergency_lighting_kWh_m2_a, ...) plus the optional
    # profile_24h / weekend_profile_24h (hourly use fractions); None = lighting not counted. Its electricity
    # joins the site load (PV self-consumption, grid import, primary energy); the zone heat gains stay those
    # of the building JSON, so do not enter the lighting heat there twice.
    "lighting": None,
    "dhw": {"enabled": True, "daily_volume_l": 150.0, "draw_temperature_C": 40.0, "cold_water_temperature_C": 12.0},
    "options": {
        "autosize": True,                   # set nominal powers / capacities from the peak load
        "sizing_margin": 1.2,
        "ahu_coils_to_generation": True,    # AHU coil energy is added to the generation demand
        "fallback_cooling_eer": None,       # ideal chiller for cooling the chosen generator cannot serve
        "baseline_electricity_kWh_per_year": 0.0,   # other electric loads (flat profile) seen by the PV
        "primary_energy_factors": None,     # override of PrimaryEnergyAccountingCalculator factors
        "export_primary_energy_factors": None,  # Step-B factors for exported energy; defaults to delivered factors
        "pe_perimeters": None,               # carrier -> onsite|nearby|distant, for RER
        "pe_rer_perimeters_ren": None,       # e.g. ["onsite", "nearby"] (Table B.24 default)
        "pe_rer_perimeters_tot": None,       # e.g. ["onsite", "nearby", "distant"]
        "pe_time_factors": None,             # delivered/exported time-series factors, see PrimaryEnergyAccountingCalculator
        "pe_factor_set": "default",         # 'default' (STREPIN) | 'iso_52000_1_b16' (EN ISO 52000-1 Table B.16)
        "pe_k_exp": 1.0,                    # EN ISO 52000-1 Table B.17: share of the export credited (0 = export ignored)
        "pe_allow_negative": True,          # EN ISO 52000-1 Formula (2): a negative annual balance is valid (ISO/TR 52000-2 11.6.2.3); False floors the total at 0
        "ahu_flow_ach": 0.5,                # AHU supply flow = ach x zone volume (None keeps supply_flow_m3_h of the JSON option)
        "ahu_infiltration_ach": None,       # infiltration kept alongside the AHU (None = building airflow_rates.infiltration_rate)
        "pe_balance": "monthly",            # 'annual' | 'monthly' | 'hourly': period over which export credit offsets deliveries
        "non_epb_electricity_kWh_per_year": 0.0,  # on-site surplus used by non-EPB services (Formulae 24/27)
        "hourly_cache_dir": None,           # reuse the ISO 52016 result when only the systems change
    },
}

# Real EN 15316-4-1 BoilerGeneratorCalculator fields (same shape HeatingSystemCalculator's
# own 'boiler_generation_config' expects; values from tests/test_general.py's
# test_boiler_generator_calculator_table_driven).
BOILER_15316_4_1_CONFIG: dict[str, Any] = {
    "boiler_type": "condensing", "fuel_type": "natural_gas", "rated_power_kW": 24.0,
    "intermediate_load_fraction": 0.30, "eta_Pn_test_pct": 98.0, "eta_Pint_test_pct": 106.0,
    "theta_test_Pn_C": 60.0, "theta_test_Pint_C": 40.0, "f_corr_pct_per_K": 0.04,
    "P_gen_ls_P0_W": 100.0, "P_aux_on_W": 80.0, "P_aux_off_W": 5.0, "f_jacket": 0.40,
    "f_location": 1.0, "f_aux_recoverable": 0.75, "dew_point_C": 55.0, "condensing_gain_pct": 11.0,
    "efficiency_table": {"condensing": {"eta_Pn_test_pct": 98.0, "eta_Pint_test_pct": 106.0, "theta_test_Pn_C": 60.0, "theta_test_Pint_C": 40.0}},
    "loss_table": {"condensing": {"P_gen_ls_P0_W": 100.0}},
    "boiler_location": "inside_heated",
}

# Biomass pellet boiler, same BoilerGeneratorCalculator shape as above (EN
# 15316-4-1:2017 absorbed the former EN 15316-4-7 biomass-boiler standard, so
# this is the SAME calculator and formulas, just a different case/fuel_type).
# Typical catalogue figures for a condensing-grade pellet boiler; lower
# full-load efficiency and higher standby loss than the gas case above.
BIOMASS_BOILER_CONFIG: dict[str, Any] = {
    "boiler_type": "biomass_pellet", "fuel_type": "biomass_pellet", "rated_power_kW": 20.0,
    "intermediate_load_fraction": 0.30, "eta_Pn_test_pct": 90.0, "eta_Pint_test_pct": 92.0,
    "theta_test_Pn_C": 70.0, "theta_test_Pint_C": 50.0, "f_corr_pct_per_K": 0.02,
    "P_gen_ls_P0_W": 250.0, "P_aux_on_W": 90.0, "P_aux_off_W": 8.0, "f_jacket": 0.50,
    "f_location": 1.0, "f_aux_recoverable": 0.75, "dew_point_C": 55.0, "condensing_gain_pct": 0.0,
    "efficiency_table": {"biomass_pellet": {"eta_Pn_test_pct": 90.0, "eta_Pint_test_pct": 92.0, "theta_test_Pn_C": 70.0, "theta_test_Pint_C": 50.0}},
    "loss_table": {"biomass_pellet": {"P_gen_ls_P0_W": 250.0}},
    "boiler_location": "inside_heated",
}

# Generators HeatingSystemCalculator has NO internal path for: run externally,
# fed with the heating/cooling/DHW demand produced by the shared emission/distribution config.
EXTERNAL_GENERATORS: dict[str, dict[str, Any]] = {
    "biomass_boiler": {"kind": "boiler_15316_4_1", "description": "Biomass pellet boiler, EN 15316-4-1 (sized to the peak).", "config": copy.deepcopy(BIOMASS_BOILER_CONFIG)},
    "district_heating": {"kind": "district", "description": "District heating substation (with cooling branch).", "config": {"cooling_enabled": True, "heating_substation_efficiency": 0.97}},
    "cogeneration": {"kind": "cogeneration", "description": "CHP EN 15316-4-4 (thermal 0.56, electric 0.30), sized at 40% of the peak.", "config": {"nominal_thermal_power_kW": 5.0, "thermal_efficiency": 0.56, "electrical_efficiency": 0.30}},
}

# Defaults completing a HeatingSystemCalculator dict when a catalog entry does not specify them
# (generator-side keys the constructor always reads, and a fallback emission shell for the
# emission-only entry that ships as a standalone EmissionSystemCalculator config).
HVAC_DEFAULTS: dict[str, Any] = {
    "nominal_power": 8.0, "emission_efficiency": 90, "mixing_valve": True, "mixing_valve_delta": 2,
    "selected_emm_cont_circuit": 0, "flow_temp_control_type": "Type 2 - Based on outdoor temperature",
    "full_load_power": 24.0, "generator_circuit": "independent",
    "gen_flow_temp_control_type": "Type A - Based on outdoor temperature",
    "gen_outdoor_temp_data": {"θext_min_gen": -7.0, "θext_max_gen": 15.0, "θflw_gen_max": 60.0, "θflw_gen_min": 35.0},
    "efficiency_model": "simple", "calc_when_QH_positive_only": False, "off_compute_mode": "full",
}


# --------------------------------------------------------------------------------------
# Catalog
# --------------------------------------------------------------------------------------

def _read(name: str) -> dict:
    return json.loads((CATALOG_DIR / name).read_text(encoding="utf-8"))


def _resolve_refs(obj: Any, maps: dict[str, Any]) -> Any:
    if isinstance(obj, str) and obj.startswith("@"):
        return copy.deepcopy(maps[obj[1:]])
    if isinstance(obj, dict):
        return {k: _resolve_refs(v, maps) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_refs(v, maps) for v in obj]
    return obj


def build_catalog() -> dict[str, dict[str, dict[str, Any]]]:
    """Read the reference JSON files and normalise every usable example into a spec.

    Emission entries keep their RAW flat 'hvac_keys' (emitter_type, nominal_power,
    selected_emm_cont_circuit, emission_15316_2_config, ...) so they can be merged
    verbatim into the single combined hvac_system dict.
    """

    catalog: dict[str, dict[str, dict[str, Any]]] = {
        "emission": {}, "distribution": {}, "generation": {}, "pv": {}, "ahu": {},
    }

    # emission -----------------------------------------------------------------------
    for name, e in _read("emission_system_configuration_reference.json")["example_configurations"].items():
        if name.startswith("_"):
            continue
        if "emission_system_config" in e:
            hvac_keys = {
                "emitter_type": "Fan coil", "nominal_power": HVAC_DEFAULTS["nominal_power"],
                "emission_calculation_mode": "en15316-2",
                "emission_15316_2_config": copy.deepcopy(e["emission_system_config"]),
            }
            catalog["emission"][name] = {"mode": "en15316-2", "description": e["description"], "hvac_keys": hvac_keys}
            continue
        keys = e.get("hvac_emission_keys")
        if not keys:
            continue
        mode = "en15316-2" if str(keys.get("emission_calculation_mode", "simplified")).lower() == "en15316-2" else "simplified"
        catalog["emission"][name] = {"mode": mode, "description": e["description"], "hvac_keys": copy.deepcopy(keys)}

    # distribution -------------------------------------------------------------------
    for name, e in _read("distribution_system_configuration_reference.json")["example_configurations"].items():
        cfg = e.get("distribution_system_config") or (e.get("hvac_distribution_keys", {}) or {}).get("distribution_15316_3_config")
        if cfg:
            catalog["distribution"][name] = {"description": e["description"], "config": copy.deepcopy(cfg)}
    catalog["distribution"]["ideal_no_losses"] = {"description": "Ideal distribution: no losses, no pump energy.", "config": {}}

    # generation ---------------------------------------------------------------------
    catalog["generation"]["boiler_15316_4_1"] = {
        "kind": "boiler_15316_4_1",
        "description": "Condensing gas boiler EN 15316-4-1, computed INSIDE HeatingSystemCalculator (no external call).",
        "config": copy.deepcopy(BOILER_15316_4_1_CONFIG),
    }
    hp = _read("heat_pump_configuration_reference.json")["example_configurations"]
    maps = hp["_shared_maps"]
    for name, e in hp.items():
        if name.startswith("_") or "config" not in e:
            continue
        catalog["generation"][name] = {"kind": "heat_pump", "description": e["description"], "config": _resolve_refs(e["config"], maps)}
    for name, spec in EXTERNAL_GENERATORS.items():
        catalog["generation"][name] = copy.deepcopy(spec)

    # pv -----------------------------------------------------------------------------
    for name, e in _read("pv_system_configuration_reference.json")["example_configurations"].items():
        if "pv" in e.get("config", {}):
            catalog["pv"][name] = {"description": e["description"], "config": copy.deepcopy(e["config"])}

    # ahu ----------------------------------------------------------------------------
    for name, e in _read("ahu_system_configuration_reference.json")["example_configurations"].items():
        comp = e.get("component", {})
        if comp.get("ventilation_type") == "mechanical_supply":
            catalog["ahu"][name] = {"description": e["description"], "component": copy.deepcopy(comp)}
    return catalog


def print_catalog(catalog: dict) -> None:
    for category, items in catalog.items():
        print(f"\n[{category}]")
        for name, spec in items.items():
            tag = spec.get("kind") or spec.get("mode") or ""
            print(f"  {name:52s} {('(' + tag + ') ') if tag else ''}{spec['description'][:80]}")


def _pick(catalog: dict, category: str, name: str) -> dict[str, Any]:
    try:
        return copy.deepcopy(catalog[category][name])
    except KeyError:
        raise KeyError(f"Unknown {category} option {name!r}. Available: {', '.join(catalog[category])}") from None


# --------------------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------------------

def demo_building() -> dict[str, Any]:
    """100 m2 single-zone dwelling near Milan with a moderately insulated envelope."""

    def opaque(name, area, u, az, tilt, cap, svf):
        return {"name": name, "type": "opaque", "area": area, "sky_view_factor": svf, "u_value": u, "solar_absorptance": 0.5,
                "thermal_capacity": cap, "orientation": {"azimuth": az, "tilt": tilt}, "name_adj_zone": None}

    def window(name, area, az, h, w):
        return {"name": name, "type": "transparent", "area": area, "sky_view_factor": 0.5, "u_value": 1.4, "g_value": 0.45, "height": h, "width": w,
                "parapet": 0.9, "orientation": {"azimuth": az, "tilt": 90}, "shading": False, "shading_type": "horizontal_overhang",
                "width_or_distance_of_shading_elements": 0.5, "overhang_properties": {"width_of_horizontal_overhangs": 0.8}, "name_adj_zone": None}

    day = [0.0] * 5 + [1.0] * 18 + [0.0]
    return {
        "building": {"name": "demo_dwelling", "azimuth_relative_to_true_north": 0.0, "latitude": 45.47, "longitude": 9.19,
                     "exposed_perimeter": 40, "height": 3.0, "wall_thickness": 0.35, "n_floors": 1, "building_type_class": "Residential_apartment",
                     "adj_zones_present": False, "number_adj_zone": 0, "net_floor_area": 100, "construction_class": "class_i"},
        "adjacent_zones": [],
        "building_surface": [
            opaque("Roof", 110, 0.25, 0, 0, 741500.0, 1.0),
            opaque("Wall N", 28, 0.30, 0, 90, 1416240.0, 0.5),
            opaque("Wall S", 22, 0.30, 180, 90, 1416240.0, 0.5),
            opaque("Wall E", 27, 0.30, 90, 90, 1416240.0, 0.5),
            opaque("Wall W", 27, 0.30, 270, 90, 1416240.0, 0.5),
            opaque("Slab", 100, 0.30, 0, 0, 405801.0, 0.0),
            window("Window N", 2, 0, 1.2, 1.7), window("Window S", 6, 180, 1.4, 4.3),
            window("Window E", 2, 90, 1.4, 1.4), window("Window W", 2, 270, 1.4, 1.4),
        ],
        "units": {"area": "m2", "u_value": "W/m2K"},
        "building_parameters": {
            "temperature_setpoints": {"heating_setpoint": 20.0, "heating_setback": 17.0, "cooling_setpoint": 26.0, "cooling_setback": 30.0},
            "system_capacities": {"heating_capacity": 1e7, "cooling_capacity": 1e7},
            "airflow_rates": {"infiltration_rate": 0.5},
            "internal_gains": [
                {"name": "occupants", "full_load": 3.0, "weekday": [0.9] * 6 + [0.5] * 3 + [0.1] * 8 + [0.6] * 3 + [0.9] * 4, "weekend": [1.0] * 8 + [0.8] * 14 + [1.0] * 2},
                {"name": "appliances", "full_load": 1.5, "weekday": [0.4] * 24, "weekend": [0.5] * 24},
            ],
            "construction": {"wall_thickness": 0.35, "thermal_bridge_heat_W_K": 8.0},
            "climate_parameters": {"coldest_month": 1},
            "heating_profile": {"weekday": day, "weekend": day},
            "cooling_profile": {"weekday": day, "weekend": day},
            "ventilation_profile": {"weekday": day, "weekend": day},
        },
    }


def load_building(path: str | None) -> dict[str, Any]:
    bui = demo_building() if path is None else json.loads(Path(path).read_text(encoding="utf-8"))
    if "zones" in bui:
        raise ValueError("This composer handles single-zone buildings only (the BUI has a 'zones' key).")
    return bui


def attach_ahu(bui: dict[str, Any], component: dict[str, Any], infiltration_ach: float | None = None) -> dict[str, Any]:
    """Add the AHU to the zone as a ventilation component (infiltration is kept as a constant_ach component)."""

    b = bui["building"]
    b.setdefault("zone_volume_m3", float(b["net_floor_area"]) * float(b.get("height", 3.0)))
    vent = bui["building_parameters"].setdefault("ventilation", {})
    ach = float(infiltration_ach if infiltration_ach is not None else bui["building_parameters"].get("airflow_rates", {}).get("infiltration_rate", 0.3))
    vent["components"] = [
        {"name": "infiltration", "ventilation_type": "constant_ach", "air_changes_per_hour": ach, "source_temperature": "outdoor"},
        {**component, "name": "ahu"},
    ]
    return bui


# --------------------------------------------------------------------------------------
# Step 1: compose ONE combined JSON (building + hvac_system + dhw + pv)
# --------------------------------------------------------------------------------------

def build_hvac_system(catalog: dict, emission_name: str, distribution_name: str, generation_name: str) -> dict[str, Any]:
    """Merge the chosen emission + distribution + generation options into ONE flat
    dict, in the exact shape pybuildingenergy.HeatingSystemCalculator consumes
    (see source/example_inputs.py::get_example_hvac_input)."""

    em = _pick(catalog, "emission", emission_name)
    di = _pick(catalog, "distribution", distribution_name)
    ge = _pick(catalog, "generation", generation_name)

    hvac: dict[str, Any] = copy.deepcopy(em["hvac_keys"])
    for k in ("nominal_power", "emission_efficiency", "mixing_valve", "mixing_valve_delta", "selected_emm_cont_circuit", "flow_temp_control_type"):
        hvac.setdefault(k, HVAC_DEFAULTS[k])

    hvac["distribution_calculation_mode"] = "analytical" if di["config"] else "simplified"
    if di["config"]:
        hvac["distribution_15316_3_config"] = copy.deepcopy(di["config"])
    hvac.setdefault("heat_losses_recovered", True)
    hvac.setdefault("distribution_loss_recovery", 90)
    hvac.setdefault("simplified_approach", 80)
    hvac.setdefault("distribution_aux_recovery", 80)
    hvac.setdefault("distribution_aux_power", 30)
    hvac.setdefault("distribution_loss_coeff", 48)
    hvac.setdefault("distribution_operation_time", 1)

    for k in ("full_load_power", "generator_circuit", "gen_flow_temp_control_type", "gen_outdoor_temp_data", "efficiency_model", "calc_when_QH_positive_only", "off_compute_mode"):
        hvac.setdefault(k, HVAC_DEFAULTS[k])

    # HeatingSystemCalculator.compute_step() only ever receives Q_H: it has no channel for
    # Q_W (DHW), so its internal 'boiler_15316_4_1' branch cannot couple the boiler's
    # efficiency curve to DHW load. Every generator - including the boiler - is therefore
    # run EXTERNALLY by simulate(), which for the boiler calls BoilerGeneratorCalculator
    # once per hour with BOTH Q_H_gen_out_kWh and Q_W_gen_out_kWh: the calculator applies
    # its loss/efficiency model to the COMBINED load and splits the input energy back
    # proportionally to each service (E_H_gen_in / E_W_gen_in) - the same idea as the
    # standard's separate expenditure factors epsilon_H,gen / epsilon_W,gen (EN 15316-4-1,
    # Table 4). generation_calculation_mode stays 'legacy' purely as a harmless placeholder;
    # its own (heating-only) output is never read.
    kind = ge["kind"]
    hvac["generation_calculation_mode"] = "legacy"
    hvac["external_generation"] = {"kind": kind, "name": generation_name, "config": copy.deepcopy(ge["config"])}
    return hvac


def compose_config(scenario: dict[str, Any] | None = None, catalog: dict | None = None) -> dict[str, Any]:
    """Build the SINGLE combined JSON document: {"building", "hvac_system", "dhw", "pv", ...}.

    This is the artifact meant to travel between repos: one file that fully
    describes the building, the emission system, the distribution system and
    the generator, ready to be handed to `simulate()`.
    """

    sc = copy.deepcopy(DEFAULT_SCENARIO)
    for k, v in (scenario or {}).items():
        if k == "options":
            sc["options"].update(v or {})
        else:
            sc[k] = v
    opt = sc["options"]
    catalog = catalog or build_catalog()
    notes: list[str] = []

    bui = load_building(sc["building"])
    ahu_spec = _pick(catalog, "ahu", sc["ahu"]) if sc["ahu"] else None
    if ahu_spec:
        comp = ahu_spec["component"]
        volume = float(bui["building"].get("zone_volume_m3") or float(bui["building"]["net_floor_area"]) * float(bui["building"].get("height", 3.0)))
        if opt["ahu_flow_ach"]:
            comp["supply_flow_m3_h"] = round(float(opt["ahu_flow_ach"]) * volume, 1)
            comp.pop("extract_flow_m3_h", None)
            notes.append(f"AHU supply flow set to {opt['ahu_flow_ach']} ach x {volume:.0f} m3 = {comp['supply_flow_m3_h']:.0f} m3/h (options.ahu_flow_ach).")
        attach_ahu(bui, comp, opt["ahu_infiltration_ach"])

    hvac_system = build_hvac_system(catalog, sc["emission"], sc["distribution"], sc["generation"])

    pv_config = _pick(catalog, "pv", sc["pv"])["config"] if sc["pv"] else None

    config = {
        "$schema": "pybuildingenergy-composed-config-v1",
        "selection": {"emission": sc["emission"], "distribution": sc["distribution"], "generation": sc["generation"], "pv": sc["pv"], "ahu": sc["ahu"]},
        "weather": {"source": sc["weather_source"], "file": sc["weather_file"]},
        "building": bui,
        "hvac_system": hvac_system,
        "dhw": sc["dhw"],
        "pv": pv_config,
        "lighting": copy.deepcopy(sc["lighting"]),
        "options": opt,
        "compose_notes": notes,
    }
    return config


def save_config(config: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, default=float), encoding="utf-8")
    return path


def load_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# General component-document schema (building + optional systems)
# --------------------------------------------------------------------------------------

def _component(systems: dict[str, Any], name: str) -> dict[str, Any]:
    """Return a normalized optional component declaration."""
    value = systems.get(name, {})
    if value is None:
        return {"enabled": False}
    if isinstance(value, bool):
        return {"enabled": value}
    if not isinstance(value, dict):
        raise ValueError(f"systems.{name} must be an object, true, false or null.")
    return {"enabled": bool(value.get("enabled", True)), **value}


def normalize_system_config(config: dict[str, Any]) -> dict[str, Any]:
    """Translate the public modular JSON schema to the established simulator schema.

    The public schema keeps independently selectable subsystems under
    ``systems``.  Only enabled components are passed downstream.  The returned
    document is deliberately an internal compatibility representation; callers
    should retain the modular document as their source configuration.
    """
    if "systems" not in config:
        return copy.deepcopy(config)
    if "building" not in config or "weather" not in config:
        raise ValueError("A system configuration requires top-level 'building' and 'weather'.")

    systems = config["systems"]
    if not isinstance(systems, dict):
        raise ValueError("systems must be an object.")
    emission = _component(systems, "emission")
    control = _component(systems, "control")
    distribution = _component(systems, "distribution")
    generation = _component(systems, "generation")
    dhw = _component(systems, "dhw")
    pv = _component(systems, "pv")
    ahu = _component(systems, "ahu")

    if not emission["enabled"]:
        raise ValueError("systems.emission must be enabled: it is the interface from building load to HVAC.")
    emission_cfg = copy.deepcopy(emission.get("config") or emission.get("emission_system_config"))
    if not isinstance(emission_cfg, dict):
        raise ValueError("systems.emission.config must be an EN 15316-2 emission configuration.")

    # An emission-only document is a valid simulation in its own right.
    active_beyond_emission = any(
        component["enabled"] for component in (distribution, generation, dhw, pv, ahu)
    )
    if not active_beyond_emission:
        return {
            "$schema": "pybuildingenergy-emission-only-v2",
            "building": copy.deepcopy(config["building"]),
            "weather": copy.deepcopy(config["weather"]),
            "emission_system_config": emission_cfg,
        }
    if not generation["enabled"]:
        raise ValueError(
            "A configuration with distribution, DHW, PV or AHU requires systems.generation.enabled=true. "
            "Use only systems.emission for an emission-only simulation."
        )

    hvac = copy.deepcopy(HVAC_DEFAULTS)
    hvac.update(copy.deepcopy(emission.get("hvac_keys", {})))
    if control["enabled"]:
        control_cfg = copy.deepcopy(control.get("config", {}))
        if not isinstance(control_cfg, dict):
            raise ValueError("systems.control.config must be an object when enabled.")
        hvac.update(control_cfg)
    hvac.update({
        "emitter_type": emission.get("emitter_type", hvac.get("emitter_type", "Fan coil")),
        "nominal_power": float(emission.get(
            "nominal_power_kW", emission_cfg.get("heating", {}).get("nominal_power_kW", hvac["nominal_power"])
        )),
        "emission_calculation_mode": "en15316-2",
        "emission_15316_2_config": emission_cfg,
    })
    if distribution["enabled"]:
        distribution_cfg = copy.deepcopy(distribution.get("config"))
        if not isinstance(distribution_cfg, dict):
            raise ValueError("systems.distribution.config must be a distribution configuration when enabled.")
        hvac["distribution_calculation_mode"] = "analytical"
        hvac["distribution_15316_3_config"] = distribution_cfg
    else:
        # Explicit ideal distribution: no thermal or auxiliary contribution.
        hvac.update({"distribution_calculation_mode": "simplified", "distribution_loss_coeff": 0.0,
                     "distribution_aux_power": 0.0})

    generation_cfg = copy.deepcopy(generation.get("config"))
    generation_kind = generation.get("kind")
    if not generation_kind or not isinstance(generation_cfg, dict):
        raise ValueError("systems.generation requires both 'kind' and object 'config' when enabled.")
    hvac["external_generation"] = {
        "kind": generation_kind,
        "name": generation.get("name", generation_kind),
        "config": generation_cfg,
    }
    hvac["generation_calculation_mode"] = "legacy"

    bui = copy.deepcopy(config["building"])
    if ahu["enabled"]:
        ahu_cfg = copy.deepcopy(ahu.get("config") or ahu.get("component"))
        if not isinstance(ahu_cfg, dict):
            raise ValueError("systems.ahu.config must be an AHU component when enabled.")
        attach_ahu(bui, ahu_cfg, ahu.get("infiltration_ach"))

    options = copy.deepcopy(DEFAULT_SCENARIO["options"])
    options.update(copy.deepcopy(config.get("options", {})))
    return {
        "$schema": "pybuildingenergy-composed-config-v1",
        "weather": copy.deepcopy(config["weather"]), "building": bui,
        "hvac_system": hvac,
        "dhw": copy.deepcopy(dhw.get("config", {})) if dhw["enabled"] else {"enabled": False},
        "pv": copy.deepcopy(pv.get("config")) if pv["enabled"] else None,
        "options": options,
        "compose_notes": ["Normalized from pybuildingenergy-system-config-v2."],
    }


def simulate_config(config: dict[str, Any], hourly: pd.DataFrame | None = None):
    """Simulate a modular ``systems`` document or a legacy configuration."""
    normalized = normalize_system_config(config)
    if "hvac_system" not in normalized:
        if hourly is not None:
            raise ValueError("hourly override is not supported by the emission-only simulation path.")
        method = str((normalized.get("options") or {}).get("emission_inc_method", "recalculate"))
        return simulate_emission_only(normalized, emission_inc=method)
    return simulate(normalized, hourly=hourly)


# --------------------------------------------------------------------------------------
# Step 2: simulate FROM the combined JSON
# --------------------------------------------------------------------------------------

def run_zone(bui: dict[str, Any], weather_source: str, weather_file: str | None, cache_dir: str | None) -> pd.DataFrame:
    if weather_source == "epw":
        if not weather_file:
            raise ValueError("weather.source is 'epw' but weather.file is empty. Set an absolute path to an .epw "
                              "file reachable from where simulate() runs, or switch weather.source to 'pvgis'.")
        if not Path(weather_file).exists():
            raise FileNotFoundError(
                f"EPW weather file not found: {weather_file!r}. This path travels with the config JSON as-is - "
                "if you moved the JSON to another machine/repo, either copy the .epw file to that path, edit "
                "weather.file to a path valid there, or set weather.source to 'pvgis' (fetched live, no local file)."
            )

    key = hashlib.sha1(json.dumps([bui, weather_source, weather_file], sort_keys=True, default=str).encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f"zone_{key}.pkl" if cache_dir else None
    if cache and cache.exists():
        return pd.read_pickle(cache)

    checked, issues = sanitize_and_validate_BUI(copy.deepcopy(bui), fix=True)
    errors = [i for i in issues if i["level"] == "ERROR"]
    if errors:
        raise ValueError(f"Building validation errors: {errors}")
    kwargs: dict[str, Any] = {"weather_source": weather_source}
    if weather_source == "epw":
        kwargs["path_weather_file"] = weather_file
    out = ISO52016.Temperature_and_Energy_needs_calculation(checked, **kwargs)
    hourly = out[0]
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        hourly.to_pickle(cache)
    return hourly


# Hourly inputs of DistributionSystemCalculator (EN 15316-3 Table 10 / ISO 52032-1 Table 8)
# that simulate() passes through from the hourly input when present: water temperatures,
# part loads, pump modes and DHW tapping data.
_DISTRIBUTION_HOURLY_INPUTS = (
    "theta_H_dis_supply_C", "theta_H_dis_return_C", "T_H_supply_C", "T_H_return_C",
    "theta_C_dis_supply_C", "theta_C_dis_return_C", "T_C_supply_C", "T_C_return_C",
    "theta_W_dis_hot_C", "T_W_supply_C", "dhw_temperature_C", "theta_W_avg_C",
    "beta_C_dis", "beta_W_dis", "pump_mode_C", "pump_mode_W",
    "V_tap_W", "V_tap_W_l_h", "dhw_tapping", "tapping", "n_tap_W",
    "t_tap_W_h", "dhw_tapping_hours",
)


# Hourly inputs of the emission calculators (EN 15316-2 / ISO 52031) passed through by
# simulate(): the emitter fan running time t_h_rl [h per step].
_EMISSION_HOURLY_INPUTS = ("t_h_rl",)

# Hourly inputs of the heating path (HeatingSystemCalculator, analytic distribution):
# supply / return water temperatures, part load, pump mode and the emitter fan time.
_HEATING_HOURLY_INPUTS = ("theta_H_dis_supply_C", "theta_H_dis_return_C", "T_H_supply_C", "T_H_return_C",
                          "beta_H_dis", "pump_mode_H") + _EMISSION_HOURLY_INPUTS


def _with_hourly(frame: pd.DataFrame, hourly: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Copy the optional hourly input columns present in ``hourly`` into ``frame``."""

    for col in columns:
        if col in hourly.columns:
            frame[col] = hourly[col].reindex(frame.index).to_numpy()
    return frame


def dhw_demand_kwh(index: pd.DatetimeIndex, dhw: dict[str, Any] | None) -> pd.Series:
    """Simplified DHW demand: V * 0.001163 * dT per day, spread on a fixed hourly profile (not EN 12831-3)."""

    if not dhw or not dhw.get("enabled", True):
        return pd.Series(0.0, index=index)
    e_day = float(dhw["daily_volume_l"]) * 0.001163 * (float(dhw["draw_temperature_C"]) - float(dhw["cold_water_temperature_C"]))
    w = np.zeros(24)
    w[[6, 7]] = 0.15
    w[[12, 13]] = 0.075
    w[[18, 19, 20, 21]] = 0.1
    w[[22]] = 0.05
    w = w / w.sum()
    # energy of each step = integral of the hourly profile over [t, t + dt): a step inside
    # one hour takes its share x dt, a step across hours (40 min, 90 min, 2 h ...) the
    # exact pieces of each hour it covers.  Hourly steps keep the plain hourly share.
    n = len(index)
    if n > 1:
        step = pd.Series(index).diff().dt.total_seconds().to_numpy()[1:] / 3600.0
        step = np.append(step, np.median(step))
    else:
        step = np.array([1.0])
    if np.allclose(step, 1.0, rtol=0.0, atol=1e-12) and (index.minute == 0).all() and (index.second == 0).all():
        return pd.Series(e_day * w[index.hour], index=index)
    cum = np.concatenate(([0.0], np.cumsum(w)))            # cum[k] = share of hours 0..k-1

    def _share_until(x):                                   # profile integral from midnight
        days = np.floor(x / 24.0)
        r = x - 24.0 * days
        k = np.minimum(np.floor(r).astype(int), 23)
        return days + cum[k] + w[k] * (r - k)

    start = (index.hour + index.minute / 60.0 + index.second / 3600.0).to_numpy(dtype=float)
    return pd.Series(e_day * (_share_until(start + step) - _share_until(start)), index=index)


def _series(hourly: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(hourly[col], errors="coerce").fillna(default) if col in hourly.columns else pd.Series(default, index=hourly.index)


def _gen_outdoor_df(spec: Any) -> pd.DataFrame:
    if isinstance(spec, pd.DataFrame):
        return spec
    return pd.DataFrame({k: [v] for k, v in spec.items()}, index=["Generator curve"])


def _scale_map_to_peak(map_rows: list[dict] | pd.DataFrame, cfg: dict, service: str, peak_kw: float, margin: float) -> tuple[Any, float]:
    df = pd.DataFrame(map_rows).copy()
    if service == "heating":
        src_row = df["source_temperature_C"].min()
        target_sink = float(cfg.get("heating_sink_temp_at_design_C", 45.0))
    else:
        src_row = df["source_temperature_C"].max()
        target_sink = float(cfg.get("cooling_sink_temperature_C", 7.0))
    rows = df[df["source_temperature_C"] == src_row]
    ref = rows.iloc[(rows["sink_temperature_C"] - target_sink).abs().argsort().iloc[0]]
    design_cap = float(ref["capacity_kW"])
    factor = margin * peak_kw / design_cap if design_cap > 0 else 1.0
    df["capacity_kW"] = df["capacity_kW"] * factor
    return df, factor


@dataclass
class CompositionResult:
    config: dict[str, Any]
    hourly: pd.DataFrame
    summary: dict[str, float]
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def report(self) -> str:
        s = self.summary
        area = s["floor_area_m2"]
        sel = self.config["selection"]
        lines = [
            "=" * 78,
            f"emission: {sel['emission']} | distribution: {sel['distribution']}",
            f"generation: {sel['generation']} | pv: {sel['pv']} | ahu: {sel['ahu']}",
            "=" * 78,
            f"{'Zone need (ISO 52016)':34s} H {s['Q_H_need_kWh']:9.0f}  C {s['Q_C_need_kWh']:8.0f}  DHW {s['Q_W_need_kWh']:7.0f} kWh   ({(s['Q_H_need_kWh'] + s['Q_C_need_kWh']) / area:.1f} kWh/m2a H+C)",
            f"{'Emission input':34s} H {s['Q_H_em_in_kWh']:9.0f}  C {s['Q_C_em_in_kWh']:8.0f}                    aux {s['W_em_aux_kWh']:.1f} kWh_el",
            f"{'Distribution input':34s} H {s['Q_H_dis_in_kWh']:9.0f}  C {s['Q_C_dis_in_kWh']:8.0f}  DHW {s['Q_W_dis_in_kWh']:7.0f} kWh   pumps {s['W_dis_aux_kWh']:.1f} kWh_el",
        ]
        if s.get("ahu_fan_kWh") is not None:
            lines.append(f"{'AHU (system side)':34s} heating coil {s['ahu_coil_heat_kWh']:.0f}  cooling coil {s['ahu_coil_cool_kWh']:.0f} kWh   fans {s['ahu_fan_kWh']:.0f} kWh_el")
        if s.get("E_lighting_kWh") is not None:
            lines.append(f"{'Lighting (EN 15193-1)':34s} {s['E_lighting_kWh']:.0f} kWh_el   LENI {s['LENI_kWh_m2a']:.1f} kWh/m2a")
        lines += [
            f"{'Generation demand':34s} H {s['Q_H_gen_demand_kWh']:9.0f}  C {s['Q_C_gen_demand_kWh']:8.0f}  DHW {s['Q_W_gen_demand_kWh']:7.0f} kWh   unmet {s['Q_unmet_kWh']:.0f} kWh",
            "-" * 78,
            "Final energy (before PV):  " + "  ".join(f"{k.replace('_kWh', '')} {v:,.0f}" for k, v in s["final_energy_by_carrier_kWh"].items() if abs(v) > 0.5) + "  kWh",
        ]
        if s.get("E_PV_gen_kWh") is not None:
            lines.append(f"PV: generation {s['E_PV_gen_kWh']:.0f} | self-consumed {s['E_PV_self_consumed_kWh']:.0f} ({100 * s['f_PV_self_consumed']:.0f}%) | exported {s['E_PV_export_kWh']:.0f} kWh")
        lines += [
            f"Grid electricity: import {s['E_grid_import_kWh']:.0f}  export {s['E_export_kWh']:.0f} kWh",
            f"Primary energy ({s['PE_balance']} balance): delivered nren {s['PE_delivered_nonren_kWh']:.0f} - export credit {s['PE_export_credit_nonren_kWh']:.0f}"
            f" -> net nren {s['PE_net_nonren_kWh']:.0f}, total {s['PE_net_total_kWh']:.0f} kWh ({s['PE_net_total_kWh'] / area:.1f} kWh/m2a)",
            f"EN ISO 52000-1: EP_ren {s['PE_net_ren_kWh']:.0f} kWh | RER {s['RER']:.2f} | CO2 {s['CO2_net_kg']:.0f} kg | k_exp {s['PE_k_exp']:.2f}",
            f"Overall system efficiency (need / final energy): {s['system_efficiency']:.2f}",
        ]
        if self.notes:
            lines += ["-" * 78, "Notes:"] + [f"  * {n}" for n in self.notes]
        if self.warnings:
            lines += ["-" * 78, "WARNINGS:"] + [f"  ! {w}" for w in self.warnings]
        return "\n".join(lines)


def _lighting_electricity(lcfg, hourly: pd.DataFrame, idx: pd.DatetimeIndex, dt: float, area: float, notes: list[str], warnings: list[str]):
    """Hourly lighting electricity [kWh] of the EN 15193-1 calculator, or zeros when no lighting is configured.

    Returns ``(series, summary)``; the summary is empty when lighting is not configured.
    """
    if not lcfg:
        return pd.Series(0.0, index=idx), {}
    cfg = dict(lcfg)
    weekday_24h, weekend_24h = cfg.pop("profile_24h", None), cfg.pop("weekend_profile_24h", None)
    cfg.setdefault("area_m2", area)
    cfg["time_step_hours"] = dt
    data = pd.DataFrame({"dt_h": dt}, index=idx)
    for col in ("GHI", "G(h)", "I_sol_global_W_m2"):  # global horizontal irradiance for the daylight control
        if col in hourly.columns:
            data["GHI"] = hourly[col].astype(float)
            break
    if "GHI" not in data.columns and float(cfg.get("daylight_control_fraction", 0.0) or 0.0) > 0.0:
        warnings.append(
            "lighting.daylight_control_fraction is set but the zone results carry no global horizontal "
            "irradiance (G(h)/GHI): no daylight reduction is applied."
        )
    for name, prof in (("profile_24h", weekday_24h), ("weekend_profile_24h", weekend_24h)):
        if prof is not None and len(prof) != 24:
            raise ValueError(f"lighting.{name} needs 24 hourly values.")
    if weekday_24h is not None:
        values = np.asarray(weekday_24h, dtype=float)[idx.hour]
        if weekend_24h is not None:
            values = np.where(idx.dayofweek >= 5, np.asarray(weekend_24h, dtype=float)[idx.hour], values)
        data["lighting_profile"] = values
    result = LightingSystemCalculator(cfg).run_timeseries(data)
    ts, summ = result.timeseries["E_L_total_kWh"], result.summary
    notes.append(
        f"Lighting (EN 15193-1): {summ['E_L_total_kWh']:.0f} kWh_el added to the site load; its heat "
        f"({summ['Q_L_internal_gain_kWh']:.0f} kWh) is NOT fed back to the zone, whose gains are those of the building JSON."
    )
    return ts, {
        "E_lighting_kWh": float(summ["E_L_total_kWh"]),
        "E_lighting_use_kWh": float(summ["E_L_lighting_kWh"]),
        "E_lighting_parasitic_kWh": float(summ["E_L_parasitic_kWh"]),
        "E_lighting_emergency_kWh": float(summ["E_L_emergency_kWh"]),
        "LENI_kWh_m2a": float(summ["LENI_kWh_m2a"]),
        "Q_lighting_internal_gain_kWh": float(summ["Q_L_internal_gain_kWh"]),
    }


# zones tried first when matching the clock shifts of a naive local-time index (the
# others of the tz database are tried after these)
_DST_ZONES_FIRST = (
    "Europe/Rome", "Europe/London", "Europe/Athens", "America/New_York", "America/Chicago",
    "America/Denver", "America/Los_Angeles", "Australia/Sydney", "Pacific/Auckland",
    "America/Santiago", "America/Sao_Paulo", "Asia/Jerusalem", "America/Havana",
)


def _dst_transitions(zone: str, first: pd.Timestamp, last: pd.Timestamp):
    """UTC instants (naive) of the offset changes of ``zone`` between two dates, with the
    offset before and after each one."""
    utc = pd.date_range(first.floor("D") - pd.Timedelta(days=2), last.ceil("D") + pd.Timedelta(days=2),
                        freq="15min", tz="UTC")
    local = utc.tz_convert(zone)
    offset = (local.tz_localize(None) - utc.tz_localize(None)).to_numpy()
    change = np.flatnonzero(offset[1:] != offset[:-1]) + 1
    return [(utc[i].tz_localize(None), offset[i - 1], offset[i]) for i in change]


def _clock_shift_zone(idx, off, dt) -> str | None:
    """Name of a time zone whose daylight-saving transitions explain every off-size step of a
    naive local-time index, or None.

    The rows are taken as a uniform UTC grid shown in local time: across a transition at UTC
    instant u, from offset o1 to o2, a step from t_a to t_b is a clock shift when
    (t_b - o2) - (t_a - o1) is the time step and u falls in that UTC step.  A skipped hour
    shows up as dt + 1 h, a repeated hour as dt - 1 h (0 for hourly rows).  Gaps or
    duplicated rows elsewhere match no zone.
    """
    if getattr(idx, "tz", None) is not None:
        return None  # a tz-aware index has absolute steps: no shift can appear
    from zoneinfo import available_timezones

    ts = pd.DatetimeIndex(idx)
    pos = np.flatnonzero(off)
    t_a, t_b = ts[pos], ts[pos + 1]
    step = pd.Timedelta(hours=dt)
    first, last = ts.min(), ts.max()
    tried = set()
    for zone in list(_DST_ZONES_FIRST) + sorted(available_timezones()):
        if zone in tried:
            continue
        tried.add(zone)
        try:
            trans = _dst_transitions(zone, first, last)
        except Exception:  # pragma: no cover - zone unknown to this tz database
            continue
        if not trans:
            continue
        used = set()
        for a, b in zip(t_a, t_b):
            hit = None
            for k, (u, o1, o2) in enumerate(trans):
                if k in used:
                    continue
                u_a, u_b = a - pd.Timedelta(o1), b - pd.Timedelta(o2)
                if u_b - u_a == step and u_a < u <= u_b:
                    hit = k
                    break
            if hit is None:
                break
            used.add(hit)
        else:
            return zone
    return None


def simulate(config: dict[str, Any], hourly: pd.DataFrame | None = None) -> CompositionResult:
    """Run the pybuildingenergy simulation FROM the single combined JSON produced by compose_config()."""

    if "systems" in config and "hvac_system" not in config:
        return simulate_config(config, hourly=hourly)

    bui = config["building"]
    hvac = copy.deepcopy(config["hvac_system"])
    opt = config["options"]
    warnings: list[str] = []
    notes: list[str] = list(config.get("compose_notes", []))
    margin = float(opt["sizing_margin"])

    if hourly is None:
        hourly = run_zone(bui, config["weather"]["source"], config["weather"]["file"], opt["hourly_cache_dir"])
    idx = hourly.index
    steps_h = pd.Series(idx).diff().dt.total_seconds().dropna().to_numpy() / 3600.0
    dt = float(np.median(steps_h)) if len(steps_h) else float("nan")
    off = np.abs(steps_h - dt) > 1e-6 if len(steps_h) else np.zeros(0, dtype=bool)
    if off.any():
        # One step length is used throughout (W -> kWh, emitter power, generator, storage,
        # lighting, PV).  Accepted: the clock shifts of a naive local-time index, when they
        # fall on the daylight-saving transitions of one time zone (_clock_shift_zone):
        # every row is still one step of data.  Anything else (gaps, duplicated rows,
        # steps of different length) would be misread.
        zone = _clock_shift_zone(idx, off, dt)
        if zone is not None:
            n_shift = int(off.sum())
            notes.append(f"time index with {n_shift} clock shift(s) (repeated / skipped hour, "
                         f"daylight-saving transitions as in {zone}): every row taken as one "
                         f"{dt:g} h step.")
        else:
            raise ValueError(
                "simulate(): the hourly input must have a uniform time step; found steps from "
                f"{steps_h.min():g} h to {steps_h.max():g} h. Resample the series to one step "
                "(e.g. hourly.resample('30min').mean()) before calling simulate()."
            )
    area = float(bui["building"]["net_floor_area"])
    ahu_active = "ventilation" in bui.get("building_parameters", {}) and any(
        c.get("ventilation_type") == "mechanical_supply" for c in bui["building_parameters"]["ventilation"].get("components", [])
    )

    q_h = _series(hourly, "Q_H").clip(lower=0.0) / 1000.0 * dt          # W -> kWh
    q_c = _series(hourly, "Q_C").clip(lower=0.0) / 1000.0 * dt
    # DHW need: an hourly column of the input (Q_W_kWh / Q_DHW_kWh, kWh per step) when
    # given, otherwise the simplified daily profile of dhw_demand_kwh
    dhw_col = next((c for c in ("Q_W_kWh", "Q_DHW_kWh") if c in hourly.columns), None)
    if dhw_col is not None:
        q_w = _series(hourly, dhw_col).clip(lower=0.0)
        notes.append(f"DHW need from the hourly input column {dhw_col!r}.")
    else:
        q_w = dhw_demand_kwh(idx, config["dhw"])
    t_ext = _series(hourly, "T_ext")
    t_op = _series(hourly, "T_op", 20.0)
    peak_h = float(q_h.max() / dt)
    peak_c = float(q_c.max() / dt)

    # ---- autosize (mutates the local hvac copy only; the saved config keeps the catalog defaults) ----
    if opt["autosize"]:
        hvac["nominal_power"] = round(peak_h * margin, 3)
        if hvac.get("emission_calculation_mode") == "en15316-2":
            cfg2 = hvac.setdefault("emission_15316_2_config", {})
            cfg2.setdefault("heating", {})["nominal_power_kW"] = hvac["nominal_power"]
            if peak_c > 0.05:
                cfg2.setdefault("cooling", {})["nominal_power_kW"] = round(peak_c * margin, 3)
        if "distribution_15316_3_config" in hvac:
            for svc, pk in (("heating", peak_h), ("cooling", peak_c), ("dhw", float(q_w.max() / dt))):
                block = hvac["distribution_15316_3_config"].get(svc)
                if block is not None and pk > 0.05:
                    block["nominal_power_kW"] = round(pk * margin, 3)
        notes.append(f"autosize: emission/distribution nominal power set to {margin:g} x peak (heating {peak_h:.1f} kW, cooling {peak_c:.1f} kW).")

    # ============================================================================
    # HEATING (emission + distribution ONLY): ONE call to HeatingSystemCalculator.
    # Its own generation branch is never read - see build_hvac_system() for why.
    # ============================================================================
    ext_gen = hvac["external_generation"]
    kind = ext_gen["kind"]

    hsc_input = copy.deepcopy(hvac)
    hsc_input["gen_outdoor_temp_data"] = _gen_outdoor_df(hsc_input["gen_outdoor_temp_data"])
    if abs(dt - 1.0) > 1e-9:
        # sub-hourly (or longer) steps: HeatingSystemCalculator turns the step energy into
        # emitter power with its operation time (1 h by default), so it is set to the step
        hsc_input["emission_operation_time"] = dt
        hsc_input["emission_time_step_hours"] = dt
    heat_ts = pd.DataFrame({"Q_H_kWh": q_h, "T_op": t_op, "T_ext": t_ext, "time_step_hours": dt}, index=idx)
    # hourly heating supply / return water temperatures (ISO 52032-1 Table 8), if given:
    # used for the distribution losses instead of the internally computed ones
    # plus the heating part load / pump mode (Table 10 / Table 8) and the emitter fan
    # running time t_h_rl (EN 15316-2 / ISO 52031), when given in the hourly input
    for col in _HEATING_HOURLY_INPUTS:
        if col in hourly.columns:
            heat_ts[col] = hourly[col].reindex(idx).to_numpy()
    # pipe sections whose surrounding temperature is an hourly column (name as a string)
    for blk in (hvac.get("distribution_15316_3_config") or {}).values():
        for sec in (blk.get("pipe_sections", []) if isinstance(blk, dict) else []):
            amb = sec.get("ambient_temperature_C")
            if isinstance(amb, str) and amb in hourly.columns:
                heat_ts[amb] = hourly[amb].reindex(idx).to_numpy()
    heat_out = HeatingSystemCalculator(hsc_input).run_timeseries(heat_ts)

    q_h_em = _series(heat_out, "QH_em_i_in(kWh)")
    w_em = _series(heat_out, "W_H_em_aux(kWh)")
    q_h_dis = _series(heat_out, "QH_dis_i_in(kWh)")
    w_dis_h = _series(heat_out, "Q_w_dis_i_aux(kWh)")
    # Heating emitter capacity (EN 15316-2 / ISO 52031 nominal_power_kW): the backup is
    # already in QH_em_i_in (same network and generator); the unmet part goes to Q_unmet_kWh.
    q_h_em_unmet = _series(heat_out, "QH_em_unmet(kWh)")
    q_h_em_back = _series(heat_out, "QH_em_back_out(kWh)")
    if float(q_h_em_back.sum()) > 0.0:
        notes.append(f"heating emitter undersized: {float(q_h_em_back.sum()):.1f} kWh covered by the "
                     "declared backup, supplied through the same distribution and generator.")
    if float(q_h_em_unmet.sum()) > 0.0:
        warnings.append(f"heating emitter undersized: {float(q_h_em_unmet.sum()):.1f} kWh of heating need "
                        "not delivered (nominal_power_kW, no backup declared); counted in Q_unmet_kWh.")

    # ============================================================================
    # COOLING + DHW: HeatingSystemCalculator is heating-only. Reuse the SAME
    # merged config's "cooling"/"dhw" blocks with the standalone EN 15316-2 /
    # EN 15316-3 calculators (a real gap in the library, not something to hide).
    # ============================================================================
    q_c_em = q_c.copy()
    w_c_em = pd.Series(0.0, index=idx)
    q_c_em_unmet = pd.Series(0.0, index=idx)
    q_c_em_back = pd.Series(0.0, index=idx)
    # any cooling load (no threshold: a small load still has emission losses)
    if hvac.get("emission_calculation_mode") == "en15316-2" and float(q_c.sum()) > 0.0:
        em_cfg = hvac.get("emission_15316_2_config", {})
        em_side = EmissionSystemCalculator(em_cfg).run_timeseries(
            _with_hourly(pd.DataFrame({"T_ext": t_ext, "T_op": t_op, "Q_H_kWh": 0.0, "Q_C_kWh": q_c,
                                       "time_step_hours": dt}, index=idx), hourly, _EMISSION_HOURLY_INPUTS)
        ).timeseries
        q_c_em = em_side["Q_C_em_in_kWh"]
        w_c_em = em_side["W_C_em_aux_kWh"]
        # Emitter capacity (nominal_power_kW): the part of the need above P_n * t is either
        # covered by the declared backup (backup_available) or unmet.  The backup is assumed
        # to be supplied through the same network and generator, so it is added to the
        # energy sent to the distribution; the unmet part is reported in Q_unmet_kWh.
        q_c_em_unmet = em_side.get("Q_C_em_unmet_kWh", q_c_em_unmet).fillna(0.0)
        q_c_em_back = em_side.get("Q_C_em_back_out_kWh", q_c_em_back).fillna(0.0)
        if float(q_c_em_back.sum()) > 0.0:
            q_c_em = q_c_em + q_c_em_back
            notes.append(f"cooling emitter undersized: {float(q_c_em_back.sum()):.1f} kWh covered by the "
                         "declared backup, supplied through the same distribution and generator.")
        if float(q_c_em_unmet.sum()) > 0.0:
            warnings.append(f"cooling emitter undersized: {float(q_c_em_unmet.sum()):.1f} kWh of cooling need "
                            "not delivered (nominal_power_kW, no backup declared); counted in Q_unmet_kWh.")

    q_c_dis, q_w_dis, w_dis_cw = q_c_em.copy(), q_w.copy(), pd.Series(0.0, index=idx)
    dcfg_all = hvac.get("distribution_15316_3_config") or {}
    dhw_blk = dcfg_all.get("dhw") or dcfg_all.get("domestic_hot_water") or {}
    # a DHW circulation loop not tied to the tapping loses heat (and runs its pump) also
    # when nothing is drawn: the distribution is then computed even with zero DHW need
    dhw_loop_running = str(dhw_blk.get("operation_mode", "demand")).lower() != "demand" and any(
        bool(sec.get("circulating", True)) for sec in dhw_blk.get("pipe_sections", [])
    )
    # any cooling / DHW load or a running DHW loop (no threshold: pipe losses and pumps
    # do not scale with the size of the load)
    if "distribution_15316_3_config" in hvac and (
        float(q_c_em.sum()) > 0.0 or float(q_w.sum()) > 0.0 or dhw_loop_running
    ):
        dcfg = hvac["distribution_15316_3_config"]
        dist_in = pd.DataFrame({"T_ext": t_ext, "Q_H_kWh": 0.0, "Q_C_kWh": q_c_em, "Q_W_kWh": q_w, "time_step_hours": dt}, index=idx)
        for col in _DISTRIBUTION_HOURLY_INPUTS:
            if col in hourly.columns:  # Table 8 / Table 10 hourly inputs, passed through
                dist_in[col] = hourly[col].reindex(idx).to_numpy()
        for blk in dcfg_all.values():
            for sec in (blk.get("pipe_sections", []) if isinstance(blk, dict) else []):
                amb = sec.get("ambient_temperature_C")
                if isinstance(amb, str) and amb in hourly.columns:  # named ambient columns
                    dist_in[amb] = hourly[amb].reindex(idx).to_numpy()
        dist_side = DistributionSystemCalculator(dcfg).run_timeseries(dist_in).timeseries
        if "cooling" in dcfg:
            q_c_dis = dist_side["Q_C_dis_in_kWh"]
            w_dis_cw = w_dis_cw + dist_side["W_C_dis_aux_kWh"].abs()
        if "dhw" in dcfg or "domestic_hot_water" in dcfg:
            q_w_dis = dist_side["Q_W_dis_in_kWh"]
            w_dis_cw = w_dis_cw + dist_side["W_W_dis_aux_kWh"].abs()

    w_em = w_em + w_c_em
    w_dis = w_dis_h + w_dis_cw
    for svc, q_in_s, q_out_s in (("heating", q_h_dis, q_h_em), ("cooling", q_c_dis, q_c_em), ("DHW", q_w_dis, q_w)):
        out_sum = float(q_out_s.sum())
        if out_sum > 1.0 and (float(q_in_s.sum()) - out_sum) / out_sum > 0.5:
            warnings.append(f"distribution losses for {svc} are {100 * (float(q_in_s.sum()) - out_sum) / out_sum:.0f}% of the demand ({float(q_in_s.sum()) - out_sum:.0f} kWh): check pipe lengths, psi and operation_mode.")

    # ---- AHU (system side) ----------------------------------------------------------
    ahu_coil_h = ahu_coil_c = ahu_fan = pd.Series(0.0, index=idx)
    if ahu_active:
        ahu_coil_h = _series(hourly, "Q_ahu_coil_ahu") / 1000.0 * dt
        ahu_coil_c = _series(hourly, "Q_ahu_cool_ahu") / 1000.0 * dt
        ahu_fan = _series(hourly, "P_ahu_fan_ahu") / 1000.0 * dt
        req_cool = _series(hourly, "Q_ahu_cool_req_ahu").sum() / 1000 * dt
        if req_cool > ahu_coil_c.sum() + 0.5:
            warnings.append(f"AHU cooling coil disabled or undersized: unmet AHU cooling {req_cool - float(ahu_coil_c.sum()):.0f} kWh (reported, not served).")
        if opt["ahu_coils_to_generation"]:
            notes.append("AHU coil energy is added to the generation demand (it is a system-side diagnostic in the zone solver, not part of Q_H/Q_C).")
        else:
            ahu_coil_h = ahu_coil_c = pd.Series(0.0, index=idx)

    q_h_gen = q_h_dis + ahu_coil_h
    q_c_gen = q_c_dis + ahu_coil_c
    q_w_gen = q_w_dis
    peak_gen = float((q_h_gen + q_w_gen).max() / dt)
    peak_cool = float(q_c_gen.max() / dt)

    # ============================================================================
    # GENERATION: every kind - including the EN 15316-4-1 boiler - is run in ONE
    # call that receives heating AND DHW together, so the generator's loss/
    # efficiency model is applied to the COMBINED load (see build_hvac_system()
    # for why the boiler can no longer go through HeatingSystemCalculator).
    # ============================================================================
    baseline = pd.Series(float(opt["baseline_electricity_kWh_per_year"]) / len(idx), index=idx)
    e_light, lighting_summary = _lighting_electricity(config.get("lighting"), hourly, idx, dt, area, notes, warnings)
    site_load_pre = w_em + w_dis + ahu_fan + baseline + e_light

    gcfg = ext_gen["config"]
    if opt["autosize"]:
        if kind == "heat_pump":
            gcfg["heating_performance_map"], f_h = _scale_map_to_peak(gcfg["heating_performance_map"], gcfg, "heating", peak_gen, margin)
            dhw_note = ""
            if "dhw_performance_map" in gcfg:
                # The DHW map generally has a different design-point capacity than
                # the heating map, so scaling both to the same target peak_gen
                # yields a DIFFERENT factor for each - keep it, don't discard it.
                gcfg["dhw_performance_map"], f_w = _scale_map_to_peak(gcfg["dhw_performance_map"], gcfg, "heating", peak_gen, margin)
                dhw_note = f", DHW map x{f_w:.2f}"
            if "cooling_performance_map" in gcfg and peak_cool > 0.05:
                gcfg["cooling_performance_map"], f_c = _scale_map_to_peak(gcfg["cooling_performance_map"], gcfg, "cooling", peak_cool, margin)
                notes.append(f"heat pump cooling map capacities scaled x{f_c:.2f} to the cooling peak {peak_cool:.1f} kW")
            notes.append(f"heat pump heating map capacities scaled x{f_h:.2f}{dhw_note} so capacity at the design point = {margin:.1f} x peak {peak_gen:.1f} kW")
        elif kind == "cogeneration":
            gcfg["nominal_thermal_power_kW"] = round(0.4 * peak_gen, 3)
            notes.append(f"CHP thermal power = 40% of the peak = {0.4 * peak_gen:.1f} kW (heuristic; the remainder is covered by its backup)")
        elif kind == "boiler_15316_4_1":
            gcfg["rated_power_kW"] = round(peak_gen * margin, 3)
            notes.append(f"boiler rated_power_kW sized to {gcfg['rated_power_kW']:.1f} kW (heating + DHW combined peak).")

    carriers = {"electricity_kWh": 0.0, "natural_gas_kWh": 0.0, "biomass_kWh": 0.0, "district_heat_kWh": 0.0, "district_cooling_kWh": 0.0}
    gr_timeseries = None
    gs: dict[str, float] = {}

    if kind == "boiler_15316_4_1":
        # BoilerGeneratorCalculator (the class BEHIND EN 15316-4-1) natively accepts
        # Q_H_gen_out_kWh and Q_W_gen_out_kWh in the SAME call: by default (gcfg's
        # priority_mode left unset, i.e. "proportional") it sizes the loss/efficiency
        # curve on the combined load and splits E_gen_in back into E_H_gen_in/
        # E_W_gen_in proportionally - the same idea as the standard's separate
        # expenditure factors epsilon_H,gen / epsilon_W,gen (Table 4). A caller who
        # wants clause 6.10's DHW-priority sequential-operation treatment instead
        # (separate beta_H/beta_W, DHW served first out of the hour's capacity when
        # demand exceeds it) can set gcfg["priority_mode"] = "dhw_priority" on the
        # generation config BEFORE calling simulate() (e.g. on the catalog entry, or
        # the composed config's hvac_system.external_generation.config) - no further
        # change to this function is needed, since gcfg flows straight into
        # BoilerGeneratorCalculator. This does NOT remove the temperature-blending
        # simplification just below (compute_step() still takes ONE operating
        # temperature per hour in either mode).
        dcfg = hvac.get("distribution_15316_3_config", {})
        heat_supply = float(dcfg.get("heating", {}).get("supply_temperature_C", 45.0))
        heat_return = float(dcfg.get("heating", {}).get("return_temperature_C", 35.0))
        dhw_cfg = dcfg.get("dhw") or dcfg.get("domestic_hot_water") or {}
        dhw_temp = float(dhw_cfg.get("dhw_temperature_C", 55.0))
        dhw_return = dhw_temp - float(dhw_cfg.get("dhw_return_deltaT_K", 5.0))
        # compute_step takes one operating temperature per hour, but heating and
        # DHW output can be simultaneous and generally differ in magnitude within
        # the same hour. Blend the two design temperatures by each end-use's
        # share of that hour's combined output, instead of jumping to the DHW
        # setpoint for the WHOLE hour as soon as any DHW is drawn (which would
        # understate the boiler's efficiency - and overstate its fuel use - for
        # the heating share of hours where DHW is only a small fraction of the
        # load). This still reduces to the DHW setpoint for DHW-only hours and
        # to the heating setpoint for heating-only hours.
        q_h_arr = q_h_gen.to_numpy(dtype=float)
        q_w_arr = q_w_gen.to_numpy(dtype=float)
        total_out = q_h_arr + q_w_arr
        w_dhw = np.divide(
            q_w_arr, total_out, out=np.zeros_like(total_out), where=total_out > 1e-9
        )
        theta_avg = heat_supply + w_dhw * (dhw_temp - heat_supply)
        theta_ret = heat_return + w_dhw * (dhw_return - heat_return)
        notes.append(
            f"boiler operating temperature: {heat_supply:.0f}/{heat_return:.0f} degC during space heating, "
            f"{dhw_temp:.0f}/{dhw_return:.0f} degC during DHW, blended hour-by-hour by each end-use's share "
            "of that hour's combined output where both occur together (a simplification since compute_step "
            "models one temperature per hour)."
        )
        boiler_ts = pd.DataFrame({
            "Q_H_gen_out_kWh": q_h_gen, "Q_W_gen_out_kWh": q_w_gen,
            "t_use_h": dt, "theta_avg_C": theta_avg, "theta_return_C": theta_ret,
        }, index=idx)
        gr = BoilerGeneratorCalculator(gcfg).run_timeseries(boiler_ts)
        gr_timeseries, gs = gr.timeseries, gr.summary
        # Demand beyond rated_power_kW is capped and reported as unmet by
        # BoilerGeneratorCalculator itself (consistent with the heat pump/
        # district/cogeneration generators below), so these are the SERVED
        # amounts, not simply the requested q_h_gen/q_w_gen sums.
        out_h, out_w, out_c = gs["QH_gen_out_kWh"], gs["QW_gen_out_kWh"], 0.0
        e_gen_in = gs["EHW_gen_in_kWh"]
        e_h_gen_in, e_w_gen_in = gs["EH_gen_in_kWh"], gs["EW_gen_in_kWh"]
        e_gen_aux = gs["WHW_gen_aux_kWh"]
        fuel_carrier = "natural_gas_kWh" if str(gcfg.get("fuel_type", "natural_gas")).lower() in ("natural_gas", "gas", "lpg") else "biomass_kWh"
        carriers[fuel_carrier] = e_gen_in
        carriers["electricity_kWh"] = e_gen_aux
        split_note = (
            "DHW served first out of each hour's capacity, clause 6.10 priority_mode='dhw_priority'"
            if str(gcfg.get("priority_mode", "proportional")).lower() == "dhw_priority"
            else "split proportionally to each service's share of the hourly combined load"
        )
        notes.append(f"boiler EN 15316-4-1: {e_h_gen_in:.0f} kWh of fuel attributed to heating, {e_w_gen_in:.0f} kWh to DHW ({split_note}).")
    else:
        gen_loads = pd.DataFrame({"T_ext": t_ext, "Q_H_kWh": q_h_gen, "Q_W_kWh": q_w_gen, "Q_C_kWh": q_c_gen, "time_step_hours": dt}, index=idx)
        if kind == "cogeneration":
            gen_loads["E_site_el_load_kWh"] = site_load_pre

        cls = {
            "heat_pump": HeatPumpSystemCalculator,
            "district": DistrictEnergySystemCalculator, "cogeneration": CogenerationSystemCalculator,
        }[kind]
        gr = cls(gcfg).run_timeseries(gen_loads)
        gs = gr.summary
        gr_timeseries = getattr(gr, "timeseries", None)  # HeatPumpSystemCalculator returns bins, not an hourly timeseries
        out_h, out_w, out_c = gs.get("QH_gen_out_kWh", 0.0), gs.get("QW_gen_out_kWh", 0.0), gs.get("QC_gen_out_kWh", 0.0)
        carriers["electricity_kWh"] = float(gs.get("E_total_electricity_kWh", 0.0))
        if kind == "cogeneration":
            carriers["natural_gas_kWh"] = float(gs.get("E_total_fuel_kWh", 0.0))
        elif kind == "district":
            carriers["district_heat_kWh"] = float(gs.get("EHW_district_in_kWh", 0.0))
            carriers["district_cooling_kWh"] = float(gs.get("EC_district_in_kWh", 0.0))

    unmet_h = max(float(q_h_gen.sum()) - out_h, 0.0)
    unmet_w = max(float(q_w_gen.sum()) - out_w, 0.0)
    unmet_c = max(float(q_c_gen.sum()) - out_c, 0.0)
    if unmet_h > 0.5:
        warnings.append(f"generation does not cover {unmet_h:.0f} kWh of heating demand.")
    if unmet_w > 0.5:
        warnings.append(f"generation does not cover {unmet_w:.0f} kWh of DHW demand.")

    chiller_el = pd.Series(0.0, index=idx)
    if unmet_c > 0.5:
        eer = opt["fallback_cooling_eer"]
        if eer:
            served_share = out_c / max(float(q_c_gen.sum()), 1e-9)
            chiller_el = q_c_gen * (1.0 - served_share) / float(eer)
            carriers["electricity_kWh"] += float(chiller_el.sum())
            notes.append(f"unserved cooling {unmet_c:.0f} kWh covered by an ideal chiller with EER {eer}.")
        else:
            warnings.append(f"{unmet_c:.0f} kWh of cooling is not served (set options.fallback_cooling_eer to add a chiller).")

    # ============================================================================
    # Site electricity balance, PV, primary energy
    # ============================================================================
    thermal_w = (q_h_gen + q_w_gen + q_c_gen).clip(lower=0.0)
    weights = thermal_w / thermal_w.sum() if thermal_w.sum() > 0 else pd.Series(0.0, index=idx)
    if kind == "boiler_15316_4_1":
        gen_el_alloc = gr_timeseries["W_gen_aux(kWh)"].astype(float)  # real hourly series, not an allocation
    elif kind == "cogeneration":
        gen_el_alloc = weights * float(gs.get("E_total_electricity_kWh", 0.0))
    else:
        gen_el_alloc = weights * (carriers["electricity_kWh"] - float(chiller_el.sum()))
    site_load = site_load_pre + gen_el_alloc + chiller_el
    if kind == "heat_pump":
        notes.append("hourly generator electricity is an allocation of the annual total in proportion to the hourly thermal demand (the bin method has no hourly series).")

    residual = site_load.copy()
    if kind == "cogeneration" and gr_timeseries is not None and "E_chp_el_self_consumed_kWh" in gr_timeseries.columns:
        residual = (site_load - gr_timeseries["E_chp_el_self_consumed_kWh"]).clip(lower=0.0)

    pv_summary: dict[str, float] = {}
    pv_ts = None
    if config.get("pv"):
        pv_in = pd.DataFrame({"E_site_el_load_kWh": residual, "time_step_hours": dt}, index=idx)
        pvr = RenewableEnergySystemCalculator(config["pv"]).run_timeseries(pv_in)
        pv_summary, pv_ts = pvr.summary, pvr.timeseries
        grid_h, export_h = pv_ts["E_grid_after_PV_kWh"].astype(float), pv_ts["E_PV_export_kWh"].astype(float)
    else:
        grid_h, export_h = residual.astype(float), pd.Series(0.0, index=idx)
    if kind == "cogeneration" and gr_timeseries is not None and "E_chp_el_export_kWh" in gr_timeseries.columns:
        export_h = export_h + gr_timeseries["E_chp_el_export_kWh"].astype(float)

    # Electricity from on-site generation used by non-EPB services is outside the
    # EPB delivered-energy demand but is an exported flow in EN ISO 52000-1
    # Formulae (24)/(27). It can only consume actual residual on-site export;
    # any requested amount beyond that remains outside this assessment boundary.
    non_epb_annual = float(opt.get("non_epb_electricity_kWh_per_year", 0.0) or 0.0)
    if non_epb_annual < 0.0:
        raise ValueError("options.non_epb_electricity_kWh_per_year must be >= 0.")
    if non_epb_annual > 0.0:
        non_epb_requested_h = pd.Series(non_epb_annual / max(len(idx), 1), index=idx)
        non_epb_export_h = pd.concat([export_h, non_epb_requested_h], axis=1).min(axis=1)
        if float(non_epb_export_h.sum()) + 1e-9 < non_epb_annual:
            warnings.append(
                "non-EPB electricity demand exceeds available on-site export; only the available "
                "surplus is reported as non-EPB export."
            )
    else:
        non_epb_export_h = pd.Series(0.0, index=idx)
    grid_export_h = (export_h - non_epb_export_h).clip(lower=0.0)

    # The accounting calculator clips the net primary energy at 0 PER ROW it receives, so
    # the balance period decides how far export credit offsets deliveries.
    pe_hourly = pd.DataFrame({
        "E_delivered_electricity_kWh": grid_h,
        # Keep the total stream too: it is the aggregation weight for the
        # export factors, whereas the two destination streams preserve the
        # EN ISO 52000-1 reporting boundary.
        "E_exported_electricity_kWh": export_h,
        "E_exported_electricity_to_grid_kWh": grid_export_h,
        "E_exported_electricity_to_non_epb_kWh": non_epb_export_h,
        "E_delivered_natural_gas_kWh": weights * carriers["natural_gas_kWh"],
        "E_biomass_delivered_kWh": weights * carriers["biomass_kWh"],
        "E_delivered_district_heat_kWh": weights * carriers["district_heat_kWh"],
        "E_delivered_district_cooling_kWh": weights * carriers["district_cooling_kWh"],
    }, index=idx)
    pe_cfg = {"factor_set": opt["pe_factor_set"], "k_exp": opt["pe_k_exp"], "allow_negative": opt["pe_allow_negative"]}
    if opt["primary_energy_factors"]:
        pe_cfg["primary_energy_factors"] = opt["primary_energy_factors"]
    if opt.get("export_primary_energy_factors"):
        pe_cfg["export_primary_energy_factors"] = opt["export_primary_energy_factors"]
    if opt.get("pe_perimeters"):
        pe_cfg["perimeters"] = opt["pe_perimeters"]
    if opt.get("pe_rer_perimeters_ren") is not None:
        pe_cfg["rer_perimeters_ren"] = opt["pe_rer_perimeters_ren"]
    if opt.get("pe_rer_perimeters_tot") is not None:
        pe_cfg["rer_perimeters_tot"] = opt["pe_rer_perimeters_tot"]

    time_factors = opt.get("pe_time_factors")
    if time_factors:
        if not isinstance(time_factors, dict):
            raise TypeError("options.pe_time_factors must be a mapping with 'delivered' and/or 'exported' keys.")
        for direction, prefix in (("delivered", "f_delivered"), ("exported", "f_exported")):
            by_carrier = time_factors.get(direction, {})
            if not isinstance(by_carrier, dict):
                raise TypeError(f"options.pe_time_factors.{direction} must be a carrier mapping.")
            for carrier, factors in by_carrier.items():
                if not isinstance(factors, dict):
                    raise TypeError(f"time factors for carrier {carrier!r} must be a mapping.")
                for key, value in factors.items():
                    suffix = {"nonrenewable": "nonren", "renewable": "ren"}.get(key, key)
                    if suffix not in {"nonren", "ren", "co2"}:
                        raise ValueError(f"Unknown primary-energy factor component {key!r}.")
                    if np.isscalar(value):
                        pe_hourly[f"{prefix}_{carrier}_{suffix}"] = float(value)
                    else:
                        series = pd.Series(value, index=idx, dtype=float)
                        if len(series) != len(idx):
                            raise ValueError(
                                f"time factors for {carrier!r}/{key!r} must have {len(idx)} values."
                            )
                        pe_hourly[f"{prefix}_{carrier}_{suffix}"] = series.to_numpy()
    pe_calc = PrimaryEnergyAccountingCalculator(pe_cfg)

    # On-site renewable energy counted as delivered (EN ISO 52000-1 Table B.30)
    if pv_ts is not None:
        pe_hourly["E_onsite_pv_kWh"] = pv_ts["E_PV_gen_kWh"].astype(float)
    if kind == "heat_pump" and float(gs.get("QHW_environment_in_kWh", 0.0)) > 0:
        hw = (q_h_gen + q_w_gen).clip(lower=0.0)
        pe_hourly["E_onsite_environment_heat_kWh"] = (hw / hw.sum() if hw.sum() > 0 else hw) * float(gs["QHW_environment_in_kWh"])
    # Step A weighting of the exported cogenerated electricity (Formulas 4-7, energy allocation of the
    # fuel to electricity and heat), averaged with the PV export (Formula 8)
    chp_export = gr_timeseries["E_chp_el_export_kWh"].astype(float) if kind == "cogeneration" and gr_timeseries is not None and "E_chp_el_export_kWh" in gr_timeseries.columns else None
    if chp_export is not None and float(chp_export.sum()) > 0:
        chp_out = float(gs.get("E_chp_el_generated_kWh", 0.0)) + float(gs.get("QHW_chp_out_kWh", 0.0))
        fuel_share = float(gs.get("E_chp_fuel_in_kWh", 0.0)) / chp_out if chp_out > 0 else 1.0
        f_gas, f_pv = pe_calc.factors("natural_gas"), pe_calc.onsite_factors["pv"]
        pv_exp = grid_export_h + non_epb_export_h - chp_export
        for key, fkey in (("nonren", "nonrenewable"), ("ren", "renewable"), ("co2", "co2")):
            f_chp = f_gas[fkey] * fuel_share
            pv_part = pv_exp * f_pv[fkey] if "E_onsite_pv_kWh" in pe_hourly else 0.0
            pe_hourly[f"fA_electricity_{key}"] = ((pv_part + chp_export * f_chp) / export_h.where(export_h > 1e-12)).fillna(f_chp)

    def _aggregate(df: pd.DataFrame, rule: str | None) -> pd.DataFrame:
        """Sum energies and average factors with their applicable energy stream."""
        factor_cols = [
            c for c in df.columns
            if c.startswith(("fA_", "f_delivered_", "f_exported_"))
        ]

        def _carrier(column: str) -> str:
            prefix = next(p for p in ("fA_", "f_delivered_", "f_exported_") if column.startswith(p))
            return column[len(prefix):].rsplit("_", 1)[0]

        def _exported(carrier: str) -> pd.Series:
            total = f"E_exported_{carrier}_kWh"
            if total in df:
                return df[total]
            destinations = [c for c in df if c.startswith(f"E_exported_{carrier}_to_") and c.endswith("_kWh")]
            return df[destinations].sum(axis=1) if destinations else pd.Series(0.0, index=df.index)

        weights: dict[str, pd.Series] = {}
        work = df.drop(columns=factor_cols)
        for c in factor_cols:
            carrier = _carrier(c)
            if c.startswith("f_delivered_"):
                weight = df.get(f"E_delivered_{carrier}_kWh", pd.Series(0.0, index=df.index))
            else:
                weight = _exported(carrier)
            weights[c] = weight
            work[c] = df[c] * weight
        agg = work.resample(rule).sum() if rule else work.sum().to_frame().T
        for c, weight in weights.items():
            denominator = weight.resample(rule).sum() if rule else pd.Series([weight.sum()], index=agg.index)
            denominator = denominator.where(denominator > 1e-12)
            agg[c] = (agg[c] / denominator).fillna(df[c].mean())
        return agg

    balance = str(opt["pe_balance"]).lower()
    if balance == "hourly":
        pe = pe_calc.run_timeseries(pe_hourly).summary
    elif balance == "monthly":
        shifted = pe_hourly.copy()
        shifted.index = shifted.index - pd.Timedelta(hours=dt)
        pe = pe_calc.run_timeseries(_aggregate(shifted, "MS")).summary
    elif balance == "annual":
        pe = pe_calc.run_timeseries(_aggregate(pe_hourly, None)).summary
    else:
        raise ValueError("options.pe_balance must be 'annual', 'monthly' or 'hourly'")
    if not opt["pe_allow_negative"] and pe["PE_export_credit_nonren_kWh"] > pe["PE_delivered_nonren_kWh"] + 1e-9:
        notes.append(f"export credit ({pe['PE_export_credit_nonren_kWh']:.0f} kWh non-renewable PE) exceeds the deliveries of the {balance} balance: the total is floored at 0 (pe_allow_negative=False).")
    grid_import, export_total = float(pe["E_delivered_electricity_kWh"]), float(pe["E_exported_electricity_kWh"])
    export_grid = float(pe["E_exported_electricity_grid_kWh"])
    export_non_epb = float(pe["E_exported_electricity_non_epb_kWh"])

    need_total = float(q_h.sum() + q_c.sum() + q_w.sum())
    final_total = sum(carriers.values())
    final_by_carrier = dict(carriers)
    final_by_carrier["electricity_kWh"] = carriers["electricity_kWh"] + float(w_em.sum() + w_dis.sum() + ahu_fan.sum() + baseline.sum() + e_light.sum())

    summary: dict[str, float] = {
        "floor_area_m2": area,
        "Q_H_need_kWh": float(q_h.sum()), "Q_C_need_kWh": float(q_c.sum()), "Q_W_need_kWh": float(q_w.sum()),
        "Q_H_em_in_kWh": float(q_h_em.sum()), "Q_C_em_in_kWh": float(q_c_em.sum()), "W_em_aux_kWh": float(w_em.sum()),
        "Q_H_dis_in_kWh": float(q_h_dis.sum()), "Q_C_dis_in_kWh": float(q_c_dis.sum()), "Q_W_dis_in_kWh": float(q_w_dis.sum()), "W_dis_aux_kWh": float(w_dis.sum()),
        "Q_H_gen_demand_kWh": float(q_h_gen.sum()), "Q_C_gen_demand_kWh": float(q_c_gen.sum()), "Q_W_gen_demand_kWh": float(q_w_gen.sum()),
        "Q_unmet_kWh": unmet_h + unmet_w + (0.0 if opt["fallback_cooling_eer"] else unmet_c) + float(q_c_em_unmet.sum())
                       + float(q_h_em_unmet.sum()),
        "Q_H_em_unmet_kWh": float(q_h_em_unmet.sum()), "Q_H_em_backup_kWh": float(q_h_em_back.sum()),
        "Q_C_em_unmet_kWh": float(q_c_em_unmet.sum()), "Q_C_em_backup_kWh": float(q_c_em_back.sum()),
        "PE_balance": balance, "PE_delivered_nonren_kWh": float(pe["PE_delivered_nonren_kWh"]), "PE_export_credit_nonren_kWh": float(pe["PE_export_credit_nonren_kWh"]),
        "final_energy_by_carrier_kWh": final_by_carrier,
        "E_grid_import_kWh": grid_import, "E_export_kWh": export_total,
        "E_export_grid_kWh": export_grid, "E_export_non_epb_kWh": export_non_epb,
        "PE_net_nonren_kWh": float(pe["PE_net_nonren_kWh"]), "PE_net_total_kWh": float(pe["PE_net_total_kWh"]),
        "PE_net_ren_kWh": float(pe["PE_net_ren_kWh"]), "PE_k_exp": float(pe["k_exp"]),
        "E_exp_avl_kWh": float(pe["E_exp_avl_total_kWh"]), "PE_exp_avl_nonren_kWh": float(pe["PE_exp_avl_nonren_kWh"]),
        "PE_exp_avl_ren_kWh": float(pe["PE_exp_avl_ren_kWh"]),
        "E_onsite_renewable_kWh": float(pe["E_onsite_total_kWh"]),
        "RER": float(pe["RER"]), "CO2_net_kg": float(pe["CO2_net_kg"]),
        "system_efficiency": need_total / max(final_total + float(w_em.sum() + w_dis.sum() + ahu_fan.sum()), 1e-9),
        "peak_H_kW": peak_h, "peak_C_kW": peak_c,
    }
    if lighting_summary:
        summary.update(lighting_summary)
    if ahu_active:
        summary.update({"ahu_coil_heat_kWh": float(ahu_coil_h.sum()), "ahu_coil_cool_kWh": float(ahu_coil_c.sum()), "ahu_fan_kWh": float(ahu_fan.sum())})
    if pv_summary:
        summary.update({k: float(pv_summary[k]) for k in ("E_PV_gen_kWh", "E_PV_self_consumed_kWh", "E_PV_export_kWh", "f_PV_self_consumed")})
    summary["generator_summary"] = {k: float(v) for k, v in gs.items() if isinstance(v, (int, float, np.floating))}

    hourly_out = pd.DataFrame({
        "T_ext": t_ext, "T_op": t_op, "Q_H_need_kWh": q_h, "Q_C_need_kWh": q_c, "Q_W_need_kWh": q_w,
        "Q_H_em_in_kWh": q_h_em, "Q_C_em_in_kWh": q_c_em, "Q_H_dis_in_kWh": q_h_dis, "Q_C_dis_in_kWh": q_c_dis, "Q_W_dis_in_kWh": q_w_dis,
        "AHU_coil_heat_kWh": ahu_coil_h, "AHU_coil_cool_kWh": ahu_coil_c, "AHU_fan_kWh": ahu_fan,
        "W_aux_kWh": w_em + w_dis, "E_site_el_load_kWh": site_load,
    }, index=idx)
    if lighting_summary:
        hourly_out["E_lighting_kWh"] = e_light
    if pv_ts is not None:
        for col in ("E_PV_gen_kWh", "E_PV_self_consumed_kWh", "E_PV_export_kWh", "E_grid_after_PV_kWh", "E_battery_state_of_charge_kWh"):
            if col in pv_ts.columns:
                hourly_out[col] = pv_ts[col]
    hourly_out["E_exported_electricity_to_grid_kWh"] = grid_export_h
    hourly_out["E_exported_electricity_to_non_epb_kWh"] = non_epb_export_h

    return CompositionResult(config=config, hourly=hourly_out, summary=summary, warnings=warnings, notes=notes)


def run_scenario(scenario: dict[str, Any] | None = None, catalog: dict | None = None, hourly: pd.DataFrame | None = None) -> CompositionResult:
    """Convenience: compose the combined JSON, then simulate it. See compose_config() + simulate()."""

    config = compose_config(scenario, catalog=catalog)
    return simulate(config, hourly=hourly)


def compare_generation(base: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run the same building/emission/distribution/PV/AHU with every generation option."""

    catalog = build_catalog()
    base = copy.deepcopy(base or {})
    base.setdefault("options", {}).setdefault("fallback_cooling_eer", 3.0)
    hourly = None
    rows = []
    for name in catalog["generation"]:
        res = run_scenario({**base, "generation": name}, catalog=catalog, hourly=hourly)
        s = res.summary
        rows.append({
            "generation": name, "final_el_kWh": s["final_energy_by_carrier_kWh"]["electricity_kWh"], "gas_kWh": s["final_energy_by_carrier_kWh"]["natural_gas_kWh"],
            "biomass_kWh": s["final_energy_by_carrier_kWh"]["biomass_kWh"], "district_kWh": s["final_energy_by_carrier_kWh"]["district_heat_kWh"],
            "grid_import_kWh": s["E_grid_import_kWh"], "PE_nonren_kWh": s["PE_net_nonren_kWh"], "PE_total_kWh": s["PE_net_total_kWh"],
            "unmet_kWh": s["Q_unmet_kWh"], "efficiency": s["system_efficiency"],
        })
    return pd.DataFrame(rows).set_index("generation").round(1)


def save_outputs(res: CompositionResult, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.hourly.to_csv(out_dir / "composed_hourly.csv")
    save_config(res.config, out_dir / "composed_config.json")
    payload = {"summary": res.summary, "warnings": res.warnings, "notes": res.notes}
    (out_dir / "composed_summary.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Minimal chain: building + emission system ONLY (no distribution, no generation, no AHU)
# --------------------------------------------------------------------------------------

EMISSION_INC_METHODS = ("recalculate", "approximate")


@dataclass
class EmissionOnlyResult:
    """Result of simulate_emission_only(): building need -> emission input, nothing further."""

    config: dict[str, Any]
    hourly: pd.DataFrame
    summary: dict[str, float]
    emission_inc_method: str = "recalculate"

    def report(self) -> str:
        s = self.summary
        area = s["floor_area_m2"]
        return "\n".join([
            "=" * 60,
            f"{'Zone need (ISO 52016)':30s} H {s['QH_em_out_kWh']:8.0f}  C {s['QC_em_out_kWh']:8.0f} kWh",
            f"{'Emission input (EN 15316-2)':30s} H {s['QH_em_in_kWh']:8.0f}  C {s['QC_em_in_kWh']:8.0f} kWh",
            f"{'Emission auxiliary electricity':30s} H {s['WH_em_aux_kWh']:8.1f}  C {s['WC_em_aux_kWh']:8.1f} kWh_el",
            f"({(s['QH_em_in_kWh'] + s['QC_em_in_kWh']) / area:.1f} kWh/m2a at the emission input, H+C)",
            "=" * 60,
            "Note: this is energy at the EMITTERS, not final/delivered energy -",
            "no distribution or generation step is modelled here.",
            f"Emission output at modified set point: {self.emission_inc_method}"
            + (" (building need recalculated with ISO 52016)" if self.emission_inc_method == "recalculate"
               else " (temperature-ratio approximation: shorter computation time, approximate results)"),
        ])


def _shift_setpoints(building: dict[str, Any], h_delta: float, c_delta: float) -> dict[str, Any]:
    """Copy of the building with heating/cooling set-points moved by the EN 15316-2 equivalent
    temperature increase (eq. 16: theta_inc = theta_ini + delta, cooling deltas are negative)."""
    shifted = copy.deepcopy(building)
    sp = shifted["building_parameters"]["temperature_setpoints"]
    for key in ("heating_setpoint", "heating_setback"):
        if key in sp:
            sp[key] = float(sp[key]) + h_delta
    for key in ("cooling_setpoint", "cooling_setback"):
        if key in sp:
            sp[key] = float(sp[key]) + c_delta
    return shifted


def simulate_emission_only(config: dict[str, Any], emission_inc: str = "recalculate") -> EmissionOnlyResult:
    """Run ONLY ISO 52016 (building need) -> EmissionSystemCalculator (EN 15316-2).

    ``config`` is a plain ``{"building": {...}, "weather": {...},
    "emission_system_config": {...}}`` document (see
    examples/example_building_emission_only.json) - no "hvac_system", no
    distribution, no generation, no AHU. EmissionSystemCalculator is used
    standalone here, unlike HeatingSystemCalculator (which always bundles
    emission + distribution for space heating) or simulate()/compose_config()
    (which always require a generator under "external_generation").

    ``emission_inc`` selects how the emission output at the modified set point
    (EN 15316-2 Q_em,out,inc) is obtained:
      * ``"recalculate"`` (default): the building need is recalculated with ISO 52016
        at the equivalent set points, as the standard requires (M2-2);
      * ``"approximate"``: scaled by the temperature ratios. Faster, but the results
        are approximate and a notification is raised.
    """
    if emission_inc not in EMISSION_INC_METHODS:
        raise ValueError(f"emission_inc must be one of {EMISSION_INC_METHODS}, got {emission_inc!r}")
    if "emission_system_config" not in config:
        config = normalize_system_config(config)

    bui = config["building"]
    weather = config["weather"]

    checked, issues = sanitize_and_validate_BUI(copy.deepcopy(bui), fix=True)
    errors = [i for i in issues if i["level"] == "ERROR"]
    if errors:
        raise ValueError(f"Building validation errors: {errors}")

    kwargs: dict[str, Any] = {"weather_source": weather["source"]}
    if weather["source"] == "epw":
        kwargs["path_weather_file"] = weather["file"]
    hourly = ISO52016.Temperature_and_Energy_needs_calculation(checked, **kwargs)[0]

    dt = float(pd.Series(hourly.index).diff().dt.total_seconds().median() / 3600.0)
    emission_cfg = copy.deepcopy(config["emission_system_config"])
    if emission_inc == "approximate":
        for svc in ("heating", "cooling"):
            emission_cfg.setdefault(svc, {})["notify_inc_fallback"] = False
    calc = EmissionSystemCalculator(emission_cfg)
    em_input = pd.DataFrame({
        "T_ext": hourly["T_ext"], "T_op": hourly["T_op"],
        "Q_H_kWh": hourly["Q_H"].clip(lower=0.0) / 1000.0 * dt,   # W -> kWh
        "Q_C_kWh": hourly["Q_C"].clip(lower=0.0) / 1000.0 * dt,
        "time_step_hours": dt,
    }, index=hourly.index)

    if not getattr(calc, "requires_recalculated_need", True):
        pass  # ISO 52031 (method="iso_52031"): Formula (10) uses the need as is, no recalculation
    elif emission_inc == "recalculate":
        shifted = _shift_setpoints(checked, calc.temperature_increase_K("H"), calc.temperature_increase_K("C"))
        hourly_inc = ISO52016.Temperature_and_Energy_needs_calculation(shifted, **kwargs)[0]
        em_input["Q_H_em_out_inc_kWh"] = hourly_inc["Q_H"].clip(lower=0.0).reindex(hourly.index).to_numpy() / 1000.0 * dt
        em_input["Q_C_em_out_inc_kWh"] = hourly_inc["Q_C"].clip(lower=0.0).reindex(hourly.index).to_numpy() / 1000.0 * dt
    else:
        warnings.warn(
            "Emission output at the modified set point is approximated by temperature ratios: "
            "shorter computation time, but approximate results (EN 15316-2 requires the building "
            "need to be recalculated at the equivalent set point; use emission_inc='recalculate').",
            UserWarning,
            stacklevel=2,
        )

    result = calc.run_timeseries(em_input)
    summary = dict(result.summary)
    summary["floor_area_m2"] = float(bui["building"]["net_floor_area"])
    return EmissionOnlyResult(config=config, hourly=result.timeseries, summary=summary,
                              emission_inc_method=emission_inc)


# --------------------------------------------------------------------------------------
# Multizone ideal-envelope documents (schema "pybuildingenergy-building-config-v2":
# top-level "weather" / "building" / "simulation", building.zones has 2+ entries)
# --------------------------------------------------------------------------------------

@dataclass
class MultizoneResult:
    """Result of simulate_multizone(): per-zone ISO 52016 energy need, no HVAC/emission step."""

    config: dict[str, Any]
    hourly: pd.DataFrame
    annual: pd.DataFrame

    def coupling_report(self) -> str:
        """Partitioning and input data of the coupled-zone calculation (ISO 52016-1 Annex D)."""
        from .multizone_52016_1 import format_multizone_report, multizone_report

        return format_multizone_report(
            multizone_report(self.config["building"], self.hourly, self.annual)
        )

    def report(self) -> str:
        lines = ["=" * 60, f"{'Zone':12s} {'Q_H [kWh]':>12s} {'Q_C [kWh]':>12s}"]
        zones_only = self.annual[self.annual["zone"] != "TOTAL"]
        for _, row in zones_only.iterrows():
            lines.append(f"{row['zone']:12s} {row['Q_H_annual_kWh']:12.0f} {row['Q_C_annual_kWh']:12.0f}")
        total_h = float(zones_only["Q_H_annual_kWh"].sum())
        total_c = float(zones_only["Q_C_annual_kWh"].sum())
        lines.append("-" * 60)
        lines.append(f"{'Total':12s} {total_h:12.0f} {total_c:12.0f}")
        lines.append("=" * 60)
        return "\n".join(lines)


def simulate_multizone(config: dict[str, Any], **kwargs: Any) -> MultizoneResult:
    """Run the multizone ideal-envelope calculation from a combined JSON document.

    ``config`` has top-level ``"weather"`` / ``"building"`` / ``"simulation"`` keys
    (see examples/FH_Poland_DC_multizone_ideal_envelope.json), where
    ``building["zones"]`` lists two or more heated zones. This is the library-side
    counterpart of examples/multizone_ideal_envelope.py: any project that does
    ``pip install pybuildingenergy`` can call it directly on the parsed JSON.

    It calls ``ISO52016.Temperature_and_Energy_needs_calculation_multizone``
    directly and does NOT go through the single-zone composer pipeline above
    (``normalize_system_config``/``simulate_config``), which only accepts BUI
    documents without a ``"zones"`` key.

    Extra ``kwargs`` (e.g. ``warmup_hours``, ``hvac_control_variable``) are
    forwarded to the underlying calculation.
    """
    building_object = config["building"]
    weather = config.get("weather", {})
    simulation = config.get("simulation", {})

    params: dict[str, Any] = {
        "weather_source": weather.get("source", "epw"),
        "path_weather_file": weather.get("file"),
        "include_solar": simulation.get("include_solar", True),
        "include_internal_gains": simulation.get("include_internal_gains", True),
        "include_ventilation": simulation.get("include_ventilation", True),
    }
    params.update(kwargs)

    hourly, annual = ISO52016.Temperature_and_Energy_needs_calculation_multizone(
        building_object=building_object, **params
    )
    return MultizoneResult(config=config, hourly=hourly, annual=annual)


# --------------------------------------------------------------------------------------
# Multizone + EN 15316-2 emission per zone
# --------------------------------------------------------------------------------------

_ZONE_SETPOINT_DEFAULTS = {
    "heating_setpoint": 20.0, "heating_setback": 16.0,
    "cooling_setpoint": 26.0, "cooling_setback": 30.0,
}


def _shift_zone_setpoints(building: dict[str, Any], deltas: dict[str, tuple]) -> dict[str, Any]:
    """Copy of a multizone building with the set-points of each zone moved by its EN 15316-2
    equivalent temperature increase ``(dH, dC)`` (eq. 16; cooling deltas are negative).

    The value moved is the one the engine would use: zone value, else
    ``building_parameters.temperature_setpoints``, else the engine default.
    """
    shifted = copy.deepcopy(building)
    global_sp = (shifted.get("building_parameters") or {}).get("temperature_setpoints") or {}
    for zone in shifted["zones"]:
        d_h, d_c = deltas.get(str(zone["name"]), (0.0, 0.0))
        if d_h == 0.0 and d_c == 0.0:
            continue
        for key, default in _ZONE_SETPOINT_DEFAULTS.items():
            base = zone.get(key)
            if base is None:
                base = global_sp.get(key, default)
            zone[key] = float(base) + (d_h if key.startswith("heating") else d_c)
    return shifted


def _apply_emitter_capacities(
    building: dict[str, Any], emission_by_zone: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Copy of a multizone building whose zone ``heating_capacity`` / ``cooling_capacity`` [W]
    are limited by the emitter ``nominal_power_kW`` of the zone, so the thermal solver (and
    the adaptive-facade control that follows it) sees the emitter limit.

    The capacity used is min(zone capacity, global capacity, P_n * 1000).  A missing
    ``nominal_power_kW`` leaves the zone capacity unchanged.  Returns the building and the
    capacities applied per zone.
    """
    out = copy.deepcopy(building)
    global_caps = (out.get("building_parameters") or {}).get("system_capacities") or {}
    applied: dict[str, dict[str, float]] = {}
    for zone in out.get("zones") or []:
        em_cfg = emission_by_zone.get(str(zone["name"]))
        if not em_cfg:
            continue
        for svc, key in (("heating", "heating_capacity"), ("cooling", "cooling_capacity")):
            p_kw = (em_cfg.get(svc) or {}).get("nominal_power_kW")
            if p_kw is None:
                continue
            p_w = max(0.0, float(p_kw)) * 1000.0
            current = zone.get(key, global_caps.get(key))
            cap = p_w if current is None else min(float(current), p_w)
            zone[key] = cap
            applied.setdefault(str(zone["name"]), {})[key] = cap
    return out, applied


@dataclass
class MultizoneEmissionResult:
    """Multizone need with an EN 15316-2 emission system per zone."""

    config: dict[str, Any]
    hourly: pd.DataFrame                    # need at the nominal set-points
    hourly_inc: pd.DataFrame | None         # need at the equivalent set-points (recalculate)
    annual: pd.DataFrame                    # one row per zone (+ TOTAL)
    emission: dict[str, Any]                # zone -> EmissionSimulationResult
    delta_theta_K: dict[str, tuple]         # zone -> (dH, dC)
    emission_inc_method: str
    hydraulic: Any = None                   # MultiZoneHeatingSystemCalculator result, if requested
    applied_capacities: dict = field(default_factory=dict)  # zone -> {capacity key: W}
    free_floating_zones: list = field(default_factory=list)  # zones run without HVAC

    def comfort(self, method: str = "adaptive", run: str = "base", **kwargs) -> pd.DataFrame:
        """EN 16798-1 comfort categories and capacity-shortage indicators per zone.

        ``run="base"``: run at the nominal set-points (the temperatures the occupants get);
        ``run="inc"``: run at the equivalent set-points (the one used for the energy).
        With ``couple_emitter_capacity=True`` an undersized emitter shows here as hours with
        the capacity limit, degree-hours off the set-point and energy not delivered.
        """
        from .comfort_16798_1 import multizone_comfort_table

        hourly = self.hourly if run == "base" or self.hourly_inc is None else self.hourly_inc
        zones = [z for z in self.annual["zone"] if z != "TOTAL"]
        return multizone_comfort_table(hourly, zones, method=method, **kwargs)

    def report(self) -> str:
        z = self.annual[self.annual["zone"] != "TOTAL"]
        lines = ["=" * 92,
                 f"{'Zone':12s} {'dH[K]':>6s} {'Q_H need':>10s} {'Q_H inc':>10s} {'Q_H em in':>10s} "
                 f"{'Q_C need':>10s} {'Q_C inc':>10s} {'Q_C em in':>10s}"]
        for _, r in z.iterrows():
            lines.append(
                f"{r['zone']:12s} {r['delta_theta_H_K']:6.2f} {r['Q_H_need_kWh']:10.0f} "
                f"{r['Q_H_need_inc_kWh']:10.0f} {r.get('QH_em_in_kWh', float('nan')):10.0f} "
                f"{r['Q_C_need_kWh']:10.0f} {r['Q_C_need_inc_kWh']:10.0f} "
                f"{r.get('QC_em_in_kWh', float('nan')):10.0f}"
            )
        lines.append("=" * 92)
        return "\n".join(lines)


def simulate_multizone_emission(
    config: dict[str, Any],
    emission_by_zone: dict[str, dict[str, Any]],
    emission_inc: str = "recalculate",
    hydraulic_systems: dict[str, dict[str, Any]] | None = None,
    couple_emitter_capacity: bool = True,
    unlisted_zones: str = "free_floating",
    **kwargs: Any,
) -> MultizoneEmissionResult:
    """Multizone ISO 52016 need -> EN 15316-2 emission per zone.

    ``emission_by_zone`` maps a zone name to the ``EmissionSystemCalculator`` input of that
    zone (as ``systems.emission.config`` of the single-zone schema).  A zone without an entry
    has no emitter (no set-point shift, no emission results).

    ``emission_inc="recalculate"`` (default, EN 15316-2 / M2-2): a second multizone run with
    the set-points of *all* zones moved together by their own equivalent temperature
    increase.  With coupled zones the shift of one zone also changes the need of its
    neighbours through the partitions, which only this recalculation captures.
    ``"approximate"``: temperature-ratio approximation of the emission module, zone by zone
    (coupling ignored).

    ``hydraulic_systems`` (optional): ``HeatingSystemCalculator`` inputs per zone, run with
    ``MultiZoneHeatingSystemCalculator`` (EN 15316-1 Annex C, common node at the highest
    required flow temperature).  For a zone with an emitter the circuit is forced to the
    EN 15316-2 mode with the same emitter configuration, so it reuses the emission result.

    ``couple_emitter_capacity=True`` (default): the emitter ``nominal_power_kW`` limits the
    zone ``heating_capacity`` / ``cooling_capacity`` in both thermal runs, so a power
    shortage shows up as a zone temperature off the set-point, which the adaptive-facade
    control then sees.  The shortage is then a temperature deviation, not unmet energy:
    the need delivered never exceeds P_n * t.  With ``False`` the capacity is checked only
    after the thermal simulation; the emission module reports unmet energy and the zone
    temperature is unaffected.  ``result.applied_capacities`` lists the limits used [W].

    Limits:

    ``unlisted_zones`` sets what happens to a zone missing from ``emission_by_zone``:
    ``"free_floating"`` (default) runs it without heating or cooling (``free_floating: true``,
    6.4.2.3), so it does not take an ideal load that no emitter delivers; ``"ideal"`` keeps
    the ideal system of the thermal solver (need without emission results).  A zone with an
    explicit ``free_floating`` key keeps its own setting.  The zones made free-floating are
    in ``result.free_floating_zones``.

    Limits:

    * a free-floating zone is still coupled to its neighbours through the partitions;
    * ``nominal_power_kW = 0`` means no emitter for that service: the whole need is
      backup/unmet energy.
    """
    if emission_inc not in EMISSION_INC_METHODS:
        raise ValueError(f"emission_inc must be one of {EMISSION_INC_METHODS}, got {emission_inc!r}")
    building = config["building"]
    zone_names = [str(z["name"]) for z in building.get("zones") or []]
    unknown = sorted(set(emission_by_zone) - set(zone_names))
    if unknown:
        raise ValueError(f"emission_by_zone has unknown zones: {unknown}")

    if unlisted_zones not in ("free_floating", "ideal"):
        raise ValueError(f"unlisted_zones must be 'free_floating' or 'ideal', got {unlisted_zones!r}")
    unlisted = [zn for zn in zone_names if zn not in emission_by_zone]
    free_floated: list[str] = []
    if unlisted and unlisted_zones == "free_floating":
        config = dict(config)
        building = copy.deepcopy(building)
        for zone in building["zones"]:
            # a zone the user marked explicitly (free_floating true/false) keeps its choice
            if str(zone["name"]) in unlisted and "free_floating" not in zone:
                zone["free_floating"] = True
                free_floated.append(str(zone["name"]))
        config["building"] = building
        if free_floated:
            warnings.warn(
                f"Multizone emission: zones without an emitter {free_floated} are free-floating "
                "(no heating or cooling); pass unlisted_zones='ideal' to condition them with "
                "the ideal system, or set 'free_floating': false on the zone.",
                UserWarning, stacklevel=2,
            )

    applied_capacities: dict[str, dict[str, float]] = {}
    if couple_emitter_capacity:
        config = dict(config)
        config["building"], applied_capacities = _apply_emitter_capacities(building, emission_by_zone)
        building = config["building"]

    base = simulate_multizone(config, include_total=False, **kwargs)
    hourly = base.hourly
    dt = float(pd.Series(hourly.index).diff().dt.total_seconds().median() / 3600.0)

    calcs = {}
    deltas = {}
    for zn, em_cfg in emission_by_zone.items():
        cfg = copy.deepcopy(em_cfg)
        if emission_inc == "approximate":
            for svc in ("heating", "cooling"):
                cfg.setdefault(svc, {})["notify_inc_fallback"] = False
        calc = EmissionSystemCalculator(cfg)
        calcs[zn] = calc
        deltas[zn] = (calc.temperature_increase_K("H"), calc.temperature_increase_K("C"))

    hourly_inc = None
    # Zones with ISO 52031 (method="iso_52031") use the need as is (Formula 10): in the
    # recalculation for the EN 15316-2 zones their set points stay unchanged.
    shift_deltas = {
        zn: (d if getattr(calcs[zn], "requires_recalculated_need", True) else (0.0, 0.0))
        for zn, d in deltas.items()
    }
    needs_inc = any(getattr(c, "requires_recalculated_need", True) for c in calcs.values())
    if not needs_inc:
        pass  # all zones use ISO 52031: no recalculation at the modified set point
    elif emission_inc == "recalculate" and any(d != (0.0, 0.0) for d in shift_deltas.values()):
        shifted_cfg = dict(config)
        shifted_cfg["building"] = _shift_zone_setpoints(building, shift_deltas)
        hourly_inc = simulate_multizone(shifted_cfg, include_total=False, **kwargs).hourly
    elif emission_inc == "approximate":
        warnings.warn(
            "Multizone emission: the output at the modified set point is approximated zone by zone; "
            "the coupling between zones through the partitions is ignored.",
            UserWarning, stacklevel=2,
        )

    def _need(df, zn):
        q = pd.to_numeric(df[f"Q_HVAC_{zn}"], errors="coerce").fillna(0.0)
        return q.clip(lower=0.0) / 1000.0 * dt, (-q.clip(upper=0.0)) / 1000.0 * dt

    emission = {}
    rows = []
    for zn in zone_names:
        q_h, q_c = _need(hourly, zn)
        if hourly_inc is not None:
            q_h_inc, q_c_inc = _need(hourly_inc.reindex(hourly.index), zn)
        else:
            q_h_inc, q_c_inc = q_h, q_c
        row = {
            "zone": zn,
            "delta_theta_H_K": deltas.get(zn, (0.0, 0.0))[0],
            "delta_theta_C_K": deltas.get(zn, (0.0, 0.0))[1],
            "Q_H_need_kWh": float(q_h.sum()),
            "Q_C_need_kWh": float(q_c.sum()),
            "Q_H_need_inc_kWh": float(q_h_inc.sum()),
            "Q_C_need_inc_kWh": float(q_c_inc.sum()),
        }
        if zn in calcs:
            em_input = pd.DataFrame({
                "T_ext": hourly["T_ext"], "T_op": hourly[f"T_op_{zn}"],
                "Q_H_kWh": q_h, "Q_C_kWh": q_c, "time_step_hours": dt,
            }, index=hourly.index)
            # emitter fan running time (ISO 52031 formula 17 / EN 15316-2): "<col>_<zone>"
            # if given, else "<col>" - the same columns as the hydraulic circuit of the zone
            for col in _EMISSION_HOURLY_INPUTS:
                src = f"{col}_{zn}" if f"{col}_{zn}" in hourly.columns else col
                if src in hourly.columns:
                    em_input[col] = hourly[src].to_numpy()
            if hourly_inc is not None:
                em_input["Q_H_em_out_inc_kWh"] = q_h_inc.to_numpy()
                em_input["Q_C_em_out_inc_kWh"] = q_c_inc.to_numpy()
            res = calcs[zn].run_timeseries(em_input)
            emission[zn] = res
            row.update({k: v for k, v in res.summary.items() if isinstance(v, (int, float))})
        rows.append(row)
    annual = pd.DataFrame(rows)
    tot = {"zone": "TOTAL"}
    for col in annual.columns:
        if col == "zone":
            continue
        if col.startswith(("Q", "W")) and col.endswith("kWh"):
            tot[col] = float(annual[col].sum())
    annual = pd.concat([annual, pd.DataFrame([tot])], ignore_index=True)

    hydraulic = None
    if hydraulic_systems:
        from .iso_15316_1 import MultiZoneHeatingSystemCalculator

        # One emission calculation for both passes: a zone with an emitter runs its hydraulic
        # circuit in EN 15316-2 mode with the same emitter configuration, the base need and the
        # recalculated need, so the circuit receives exactly the emission input computed above
        # (no second, different emission correction).  A zone without an emitter keeps its own
        # emission assumptions and receives the need at its unchanged set-point.
        hyd_cfgs = {}
        series = {}
        for zn, hcfg in hydraulic_systems.items():
            hcfg = copy.deepcopy(hcfg)
            q_h = _need(hourly, zn)[0]
            df_zn = pd.DataFrame({
                "Q_H_kWh": q_h, "T_op": hourly[f"T_op_{zn}"], "T_ext": hourly["T_ext"],
                "time_step_hours": dt,
            }, index=hourly.index)
            # hourly heating distribution / emitter inputs: "<col>_<zone>" if given, else "<col>"
            for col in _HEATING_HOURLY_INPUTS:
                src = f"{col}_{zn}" if f"{col}_{zn}" in hourly.columns else col
                if src in hourly.columns:
                    df_zn[col] = hourly[src].to_numpy()
            for blk in (hcfg.get("distribution_15316_3_config") or {}).values():
                for sec in (blk.get("pipe_sections", []) if isinstance(blk, dict) else []):
                    amb = sec.get("ambient_temperature_C")
                    if isinstance(amb, str) and amb in hourly.columns:   # named ambient columns
                        df_zn[amb] = hourly[amb].to_numpy()
            if zn in calcs:
                hcfg["emission_calculation_mode"] = "en15316-2"
                hcfg["emission_15316_2_config"] = copy.deepcopy(emission_by_zone[zn])
                hcfg["emission_time_step_hours"] = dt
                if emission_inc == "approximate":
                    hcfg["emission_15316_2_config"].setdefault("heating", {})["notify_inc_fallback"] = False
                if hourly_inc is not None:
                    df_zn["Q_H_em_out_inc_kWh"] = _need(hourly_inc.reindex(hourly.index), zn)[0].to_numpy()
            else:
                warnings.warn(
                    f"Multizone emission: zone {zn!r} has a hydraulic system but no emitter in "
                    "emission_by_zone; its circuit uses its own emission assumptions.",
                    UserWarning, stacklevel=2,
                )
            hyd_cfgs[zn] = hcfg
            series[zn] = df_zn
        hydraulic = MultiZoneHeatingSystemCalculator(hyd_cfgs).run_timeseries(series)

    return MultizoneEmissionResult(
        config=config, hourly=hourly, hourly_inc=hourly_inc, annual=annual, emission=emission,
        delta_theta_K=deltas, emission_inc_method=emission_inc, hydraulic=hydraulic,
        applied_capacities=applied_capacities, free_floating_zones=free_floated,
    )
