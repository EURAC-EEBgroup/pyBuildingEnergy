__author__ = "Daniele Antonucci, Ulrich Filippi Oberegger, Olga Somova"
__credits__ = ["Daniele Antonucci", "Ulrich Filippi Oberegger", "Olga Somova"]
__license__ = "MIT"
__version__ = "0.1"
__maintainer__ = "Daniele Antonucci"

import requests
import pandas as pd
import datetime as dt

import math
import io
from pathlib import Path
import tempfile

import copy
import re
import time
import warnings
# timezonefinder imported lazily -- avoids ~0.7s startup cost
from pytz import timezone
import numpy as np
from dataclasses import dataclass
from tqdm import tqdm
# pvlib imported lazily -- avoids ~1.9s startup cost
from .ventilation import (
    VentilationInternalGains,
    VentilationStream,
    VentilationBoundary,
    resolve_ventilation_boundary,
)
from .functions import *
from .adaptive_envelope_52016_3 import AdaptiveEnvelopeContext, has_adaptive_envelope
from .daylight_control import lighting_step
from .internal_surfaces import (
    INSULATED_PARTITION,
    InternalPartitionBalance,
    prepare_same_zone_internal_elements,
    reject_explicit_midplane_in_multizone,
)
from . import multizone_52016_1 as _mz52016
from .unconditioned_zone_52016_1 import (
    UnconditionedZoneSet,
    corrected_thermal_resistance,
    legacy_iso13789_coefficients,
)
# generate_profile imported lazily -- avoids ~0.8s startup cost
from .table_iso_16798_1 import * 
from . import table_iso_16798_1 as iso16798_profiles


P_ATM = 101325.0
# EN ISO 52016-1:2017 Table 20 (6.3.6): constants of the moisture/latent calculation
ISO52016_CA_J_KG_K = 1006.0      # specific heat of air
ISO52016_RHO_A_KG_M3 = 1.204     # air density at 20 degC
ISO52016_HWE_J_KG = 2.466e6      # latent heat of vaporisation of water (Table 20 prints "2 466 x 10^3")
ISO52016_P_ATM_PA = 101325.0
# areal heat capacity of the fixed ground layer kgr (EN ISO 52016-1 eq. 50f), J/(m2 K);
# placeholder until the value is taken from ISO 13370/13789
KAPPA_GR_FIXED_GROUND = 1.0e6
# default humidity set-points: the EN 16798-1 category limits already tabulated in
# table_iso_16798_1.py (min/max relative humidity 25 / 60 %); ISO 52016-1 takes them
# from module M1-6 and gives no default of its own
DEFAULT_RH_SET_HUMIDIFICATION_PCT = 25.0
DEFAULT_RH_SET_DEHUMIDIFICATION_PCT = 60.0


def _x_set_point(theta_c, rh_pct, p_atm: float = ISO52016_P_ATM_PA):
    """Moisture content [kg/kg dry air] at a temperature and relative humidity,
    EN ISO 52016-1 eq. (75)-(77)."""
    theta_c = np.asarray(theta_c, dtype=float)
    p_sat = 611.2 * np.exp(17.62 * theta_c / (243.12 + theta_c))  # (77)
    p_v = np.asarray(rh_pct, dtype=float) / 100.0 * p_sat
    return 0.622 * p_v / (p_atm - p_v)  # (75)/(76)


def _ahu_supply_moisture(building_object, hourly, mode="auto", zone=None):
    """EN 16798-5-1 AHU moisture processes for the zone moisture balance (6.5.14, eq. 80).

    Returns ``{"fn", "q_m3_s", "record"}`` or None.  ``fn(i, x_zone_prev, x_ext_i)`` reruns
    the AHU step of hour ``i`` with the outdoor humidity ratio and the zone moisture content
    of the previous hour as extract air, and returns the supply humidity ratio; ``record``
    collects the hourly latent coil power, humidifier energy and water, and supply humidity.

    ``mode``: ``"auto"`` (default) - only when a ``mechanical_supply`` component declares
    moisture data (``supply_humidity_max_kg_kg``, ``supply_humidity_min_kg_kg`` or
    ``heat_recovery_type``); True - always for a mechanical supply; False - never.
    """
    if mode is False or not isinstance(building_object, dict):
        return None
    vent = ((building_object.get("building_parameters") or {}).get("ventilation") or {})
    raw = vent.get("components") or []
    sfx = ""
    if zone is not None:
        # multizone: zone-local components override the global ones (as in the solver)
        zv = zone.get("ventilation") or {}
        if isinstance(zv, dict) and "components" in zv:
            raw = zv["components"] or []
        sfx = f"_{zone['name']}"
    comps = [c for c in raw
             if str(c.get("ventilation_type", "")).lower() == "mechanical_supply"]
    if not comps:
        return None
    if mode == "auto":
        comps = [c for c in comps if _ahu_declares_moisture(c)]
        if not comps:
            return None
    if len(comps) > 1:
        warnings.warn("EN 16798-5-1 moisture: only the first mechanical_supply component is "
                      "used for the supply moisture content", stacklevel=3)
    comp = comps[0]
    name = str(comp.get("name", "mechanical_supply"))
    from .ventilation_16798_5_1 import (AHUStepInputs, calculate_sensible_ahu_step,
                                        sensible_ahu_config_from_dict)
    cfg = sensible_ahu_config_from_dict(comp)
    n = len(hourly)
    col_q = f"q_sup_m3h_{name}{sfx}"
    q = (pd.to_numeric(hourly[col_q], errors="coerce").fillna(0.0).to_numpy(dtype=float)
         if col_q in hourly.columns else np.full(n, float(comp.get("supply_flow_m3_h", 0.0))))
    t_ext = pd.to_numeric(hourly["T_ext"], errors="coerce").to_numpy(dtype=float)
    t_air = pd.to_numeric(hourly[f"T_air{sfx}"], errors="coerce").to_numpy(dtype=float)
    name = f"{name}{sfx}"
    rec = {f"X_ahu_sup_{name}": np.full(n, np.nan), f"Q_ahu_cool_lat_{name}": np.zeros(n),
           f"Q_ahu_hum_{name}": np.zeros(n), f"m_ahu_hum_water_kg_h_{name}": np.zeros(n)}

    def fn(i, x_prev, x_ext_i):
        if q[i] <= 0.0:
            return x_ext_i
        out = calculate_sensible_ahu_step(cfg, AHUStepInputs(
            outdoor_temperature_c=float(t_ext[i]),
            extract_temperature_c=float(t_air[i - 1] if i > 0 else t_air[0]),
            required_supply_flow_m3_h=float(q[i]), required_extract_flow_m3_h=float(q[i]),
            outdoor_humidity_ratio=float(x_ext_i), extract_humidity_ratio=float(x_prev)))
        rec[f"X_ahu_sup_{name}"][i] = out.supply_humidity_ratio
        rec[f"Q_ahu_cool_lat_{name}"][i] = out.latent_cooling_coil_power_w
        rec[f"Q_ahu_hum_{name}"][i] = out.humidification_power_w
        rec[f"m_ahu_hum_water_kg_h_{name}"][i] = out.humidification_water_kg_h
        return float(out.supply_humidity_ratio)

    return {"fn": fn, "q_m3_s": q / 3600.0, "record": rec}


def _zone_moisture_balance(
    h_ve_w_k,
    theta_int_c,
    theta_ext_c,
    rh_ext_pct,
    zone_volume_m3: float,
    dt_s,
    rh_set_hu_pct,
    rh_set_dhu_pct,
    g_int_kg_s=0.0,
    g_abs_kg_s=0.0,
    x_sup_ss_kg_kg=None,
    q_mech_rho_kg_s=None,
):
    """Moisture content and (de)humidification load of a thermal zone with ideal
    humidity control, EN ISO 52016-1:2017 6.5.14 (per time step).

    ``h_ve_w_k / ca`` is the mass flow of the air entering the zone (the sum of
    ``rho_a * q_V,k``); all of it is taken from outdoors (6.5.14.1.3: mechanical supply
    is untreated for the load determination).

    * eq. (71)-(72): humidification / dehumidification moisture load, including the
      storage term ``rho_a * V / dt * (x_set - x_{t-1})``. The zone moisture content is
      carried from step to step: the set-point when a load acts, the free evolution
      (eq. 84 with no system) otherwise.
    * eq. (73)-(74): latent heat load ``hwe * G``.
    * eq. (78)-(79): moisture content the mechanical supply would need to cover the
      load, with ``q_mech_rho_kg_s`` (default: the whole air flow).
    * optional ``x_sup_ss_kg_kg`` (system-specific supply moisture content from the
      system standards M6-5/M7-5): zone moisture content eq. (80) and system-specific
      loads eq. (81)-(83).

    Returns a dict of arrays; loads in kg/s and W, contents in kg/kg dry air.
    """
    h_ve = np.nan_to_num(np.asarray(h_ve_w_k, dtype=float), nan=0.0).clip(min=0.0)
    n = h_ve.size
    th_e = np.asarray(theta_ext_c, dtype=float)
    th_i = np.asarray(theta_int_c, dtype=float)
    th_i = np.where(np.isfinite(th_i), th_i, th_e)
    rh_e = np.asarray(rh_ext_pct, dtype=float)
    rh_e = np.where(np.isfinite(rh_e), np.clip(rh_e, 0.0, 100.0), 50.0)
    dt = np.broadcast_to(np.asarray(dt_s, dtype=float), (n,))
    rho_q = h_ve / ISO52016_CA_J_KG_K  # sum(rho_a * q_V,k), kg/s
    cap = ISO52016_RHO_A_KG_M3 * max(float(zone_volume_m3), 0.0) / np.maximum(dt, 1e-9)  # rho*V/dt
    x_ext = _x_set_point(th_e, rh_e)
    x_min = _x_set_point(th_i, np.broadcast_to(np.asarray(rh_set_hu_pct, dtype=float), (n,)))
    x_max = _x_set_point(th_i, np.broadcast_to(np.asarray(rh_set_dhu_pct, dtype=float), (n,)))
    if np.any(x_min > x_max + 1e-12):
        raise ValueError("The humidification set-point must not exceed the dehumidification set-point.")
    g_int = np.broadcast_to(np.asarray(g_int_kg_s, dtype=float), (n,))
    g_abs = np.broadcast_to(np.asarray(g_abs_kg_s, dtype=float), (n,))
    mech = rho_q if q_mech_rho_kg_s is None else np.broadcast_to(np.asarray(q_mech_rho_kg_s, dtype=float), (n,))

    g_hu, g_dhu, x_int = np.zeros(n), np.zeros(n), np.zeros(n)
    x_prev = float(np.clip(x_ext[0], x_min[0], x_max[0])) if n else 0.0
    x_start = x_prev
    for i in range(n):
        g_hu[i] = max(rho_q[i] * (x_min[i] - x_ext[i]) - g_int[i] + g_abs[i]
                      + cap[i] * (x_min[i] - x_prev), 0.0)  # (71)
        g_dhu[i] = max(-rho_q[i] * (x_max[i] - x_ext[i]) + g_int[i] - g_abs[i]
                       - cap[i] * (x_max[i] - x_prev), 0.0)  # (72)
        if g_hu[i] > 0.0:
            x_prev = x_min[i]
        elif g_dhu[i] > 0.0:
            x_prev = x_max[i]
        else:
            denom = rho_q[i] + cap[i]
            if denom > 0.0:
                x_prev = (rho_q[i] * x_ext[i] + g_int[i] - g_abs[i] + cap[i] * x_prev) / denom
        x_int[i] = x_prev
    out = {
        "x_ext": x_ext, "x_set_min": x_min, "x_set_max": x_max, "rho_q_kg_s": rho_q,
        "x_int": x_int, "g_hu_kg_s": g_hu, "g_dhu_kg_s": g_dhu,
        "phi_hu_w": ISO52016_HWE_J_KG * g_hu,  # (73)
        "phi_dhu_w": ISO52016_HWE_J_KG * g_dhu,  # (74)
        # ventilation part of the dehumidification load: what the outdoor air brings above x_set_max
        "phi_dhu_vent_w": np.maximum(ISO52016_HWE_J_KG * rho_q * (x_ext - x_max), 0.0),
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        out["x_sup_hu_req"] = np.where(mech > 0.0, x_ext + g_hu / mech, np.nan)  # (78)
        out["x_sup_dhu_req"] = np.where(mech > 0.0, x_ext - g_dhu / mech, np.nan)  # (79)
    if x_sup_ss_kg_kg is not None:
        # a callable f(i, x_zone_prev, x_ext_i) gives the supply moisture content of the hour
        # from the zone state (e.g. an EN 16798-5-1 AHU whose extract air is the zone air)
        dynamic = callable(x_sup_ss_kg_kg)
        x_ss = (np.zeros(n) if dynamic
                else np.broadcast_to(np.asarray(x_sup_ss_kg_kg, dtype=float), (n,)).copy())
        x_zone, x_p = np.zeros(n), x_start
        for i in range(n):
            if dynamic:
                x_ss[i] = float(x_sup_ss_kg_kg(i, x_p, float(x_ext[i])))
            other = rho_q[i] - mech[i]  # air that does not come from the mechanical system
            denom = rho_q[i] + cap[i]
            if denom > 0.0:
                x_p = (mech[i] * x_ss[i] + other * x_ext[i] + g_int[i] - g_abs[i] + cap[i] * x_p) / denom  # (80)
            x_zone[i] = x_p
        g_ss = mech * (x_ss - x_ext)  # (81): positive humidifies, negative dehumidifies
        out["x_sup_ss"] = x_ss
        out.update({
            "x_int_ss": x_zone,
            "g_ss_hu_kg_s": np.maximum(g_ss, 0.0), "g_ss_dhu_kg_s": np.maximum(-g_ss, 0.0),
            "phi_ss_hu_w": ISO52016_HWE_J_KG * np.maximum(g_ss, 0.0),  # (82)
            "phi_ss_dhu_w": ISO52016_HWE_J_KG * np.maximum(-g_ss, 0.0),  # (83)
        })
    return out


@dataclass
class WeatherDataResult:
    elevation: float
    weather_data: pd.DataFrame
    utc_offset: int
    latitude: float
    longitude: float


@dataclass
class Solar_irradiance:
    """
    Hourly solar irradiance
    Output of `Solar_irradiance_calculation`
    """

    solar_irradiance: pd.DataFrame

@dataclass
class Shading_Reduction_factor_window :
    """
    Hourly shading reduction factor calculated as Annex F
    """

    shading_reduction_factor_window: pd.DataFrame

@dataclass
class simdf_52010:
    sim_df: pd.DataFrame


@dataclass
class numb_nodes_facade_elements:
    Rn: int
    Pln: np.array
    PlnSum: np.array


@dataclass
class conductance_elements:
    h_pli_eli: np.array


@dataclass
class solar_absorption_elements:
    a_sol_pli_eli: np.array


@dataclass
class aeral_heat_capacity:
    kappa_pli_eli: np.array


@dataclass
class simulation_df:
    simulation_df: pd.DataFrame


@dataclass
class temp_ground:
    R_gr_ve: float
    Theta_gr_ve: np.array
    thermal_bridge_heat: float
    ground_contact_area: float = 0.0
    soil_conductivity_W_mK: float = 2.0
    steady_u_W_m2K: float | None = None


@dataclass
class h_vent_and_int_gains:
    H_ve: pd.Series
    # Phi_int: pd.Series
    sim_df_update: pd.DataFrame


@dataclass
class h_natural_vent:
    H_ve_nat: np.array


def _make_sched_resolver(kwargs, iso16798_profiles_obj):
    """Return a schedule-kwarg resolver that handles explicit None correctly.

    ``kwargs.get(key, default)`` only returns *default* when the key is absent;
    it returns ``None`` when the caller passes the key explicitly as ``None``
    (e.g. the multizone hybrid caller always passes ``occupants_schedule_workdays=None``).
    Using an explicit ``is None`` check avoids this and also avoids the ``v or default``
    anti-pattern, which silently replaces falsey-but-valid inputs such as ``{}`` and
    raises ``ValueError`` for array-like inputs whose truth value is ambiguous.
    """
    def _sched(key, attr):
        v = kwargs.get(key)
        return (
            getattr(iso16798_profiles_obj, attr, {"Residential_apartment": [1.0] * 24})
            if v is None else v
        )
    return _sched


_VENTILATION_COMPONENT_PROFILE_COLUMNS = {
    "occupancy_profile",
    "appliances_profile",
    "lighting_profile",
    "heating_profile",
    "cooling_profile",
    "ventilation_profile",
}

_VENTILATION_MISSING_PROFILE_POLICIES = {"error", "warn"}


def _ventilation_component_type(component):
    return str(component.get("ventilation_type", "")).strip().lower()


def _ventilation_missing_profile_policy(component):
    """Return the missing-profile policy for a ventilation component.

    Mechanical supply components represent active AHU flow. If their schedule is
    misspelled, silently running them at 100% flow is a large modelling error, so
    the default is strict. Passive/prescribed legacy components retain the older
    warning fallback unless callers opt into strictness.
    """
    raw_policy = component.get("missing_profile_policy")
    if raw_policy is None:
        return "error" if _ventilation_component_type(component) == "mechanical_supply" else "warn"

    policy = str(raw_policy).strip().lower().replace("-", "_")
    aliases = {
        "raise": "error",
        "strict": "error",
        "warning": "warn",
        "use_default": "warn",
        "default": "warn",
        "fallback": "warn",
    }
    policy = aliases.get(policy, policy)
    if policy not in _VENTILATION_MISSING_PROFILE_POLICIES:
        raise ValueError(
            "Unsupported ventilation component missing_profile_policy "
            f"{raw_policy!r}; expected one of {sorted(_VENTILATION_MISSING_PROFILE_POLICIES)}."
        )
    return policy


def _resolve_ventilation_component_profile_multiplier(
    *,
    component,
    component_name,
    profile_columns,
    value_getter,
    context,
):
    """Resolve one component profile multiplier or None when it should default to 1.0."""
    profile_name = component.get("profile")
    if profile_name is None:
        return None

    profile_name = str(profile_name).strip()
    if not profile_name:
        return None

    available_columns = {str(col) for col in profile_columns}
    if profile_name in available_columns:
        return float(value_getter(profile_name))

    policy = _ventilation_missing_profile_policy(component)
    message = (
        f"{context} component {component_name!r}: profile {profile_name!r} is not "
        f"available; available columns are {sorted(available_columns)}. "
        "Add the profile column or set missing_profile_policy='warn' to use 1.0 explicitly."
    )
    if policy == "error":
        raise ValueError(message)

    warnings.warn(f"{message} Using 1.0.", stacklevel=3)
    return None


# Initial operative temperature assumed for the first hour of the adjacent-zone model (6.5.9).
_ZTU_INITIAL_OPERATIVE_C = 20.0


def _hour_of_year(sim_df, i) -> float:
    """Hour of the year of step ``i`` (t_an = 0 at the start of the year, Annex C)."""
    try:
        ts = pd.Timestamp(sim_df.index[i])
        return float((ts.dayofyear - 1) * 24 + ts.hour)
    except Exception:
        return float(i % 8760)


def _resolve_single_zone_vent_boundary(
    building_object, T_zone, Tstepi, sim_df, profile_df,
    ahu_outputs_collector=None,
    adjacent_zone_state=None,
    moisture_state=None,
    load_state=None,
):
    """Build the affine ventilation boundary for legacy and causal single-zone solvers.

    Reads zone volume and ventilation config from *building_object*, resolves per-component
    profile multipliers from *profile_df* at timestep *Tstepi*, and delegates to
    resolve_ventilation_boundary.  Centralises logic that is otherwise duplicated in the
    legacy and causal solver timestep loops.

    When *ahu_outputs_collector* is a dict it is passed through to
    resolve_ventilation_boundary -> _resolve_component_streams, which will write
    {component_name: AHUStepOutputs} entries for every mechanical_supply component.
    The caller is responsible for snapshotting the dict after each timestep.
    """
    _bld = building_object.get("building", {})
    _zone_vol = float(
        _bld.get("zone_volume_m3") or _bld.get("zone_volume") or _bld.get("volume") or 0.0
    )
    _vent_cfg = building_object.get("building_parameters", {}).get("ventilation", {}) or {}
    _comp_mult: dict = {}
    for _comp in _vent_cfg.get("components", []):
        _cname = str(_comp.get("name", "")).strip()
        if not _cname:
            continue
        _mult = _resolve_ventilation_component_profile_multiplier(
            component=_comp,
            component_name=_cname,
            profile_columns=profile_df.columns,
            value_getter=lambda col: profile_df[col].iloc[Tstepi],
            context="Single-zone ventilation",
        )
        if _mult is not None:
            _comp_mult[_cname] = _mult
    return resolve_ventilation_boundary(
        building_object,
        float(T_zone),
        float(sim_df.iloc[Tstepi]["T2m"]),
        float(sim_df.iloc[Tstepi].get("WS10m", 0.0) or 0.0),
        profile_multiplier=float(profile_df["ventilation_profile"].iloc[Tstepi]),
        component_multipliers=_comp_mult if _comp_mult else None,
        zone_volume_m3=_zone_vol if _zone_vol > 0.0 else None,
        ahu_outputs_collector=ahu_outputs_collector,
        adjacent_zone_state=adjacent_zone_state,
        moisture_state=moisture_state,
        hour_of_year=_hour_of_year(sim_df, Tstepi),
        load_state=load_state,
    )


# Ordered specification of AHU diagnostic output fields: (column_prefix, attribute_name, dtype).
# Used by both _ahu_coll_to_columns (legacy/causal paths) and the multizone buffer, so that
# all solver paths expose the same 12 diagnostic columns.
# AHU coil energy must NOT be added to the zone Sankey - the ventilation term already uses
# the conditioned supply temperature, so adding coil energy would double-count.
_AHU_DIAG_SPEC: tuple = (
    ("Q_ahu_coil",     "actual_heating_coil_power_w",    float),
    ("Q_ahu_coil_req", "required_heating_coil_power_w",  float),
    ("Q_ahu_cool",     "actual_cooling_coil_power_w",    float),
    ("Q_ahu_cool_req", "required_cooling_coil_power_w",  float),
    ("Q_ahu_hr",       "heat_recovery_power_w",          float),
    ("P_ahu_fan",      "fan_electric_power_w",           float),
    ("T_ahu_sup",      "actual_supply_temperature_c",    float),
    ("T_ahu_sup_req",  "requested_supply_temperature_c", float),
    ("q_sup_m3h",      "actual_supply_flow_m3_h",        float),
    ("q_ext_m3h",      "actual_extract_flow_m3_h",       float),
    ("ahu_bypass",     "bypass_fraction",                float),
    ("ahu_frost",      "frost_protection_required",      int),
    # EN 16798-5-1 moisture processes (NaN / 0 when the AHU has no moisture data)
    ("X_ahu_sup",      "supply_humidity_ratio",          float),
    ("Q_ahu_cool_lat", "latent_cooling_coil_power_w",    float),
    ("Q_ahu_hum",      "humidification_power_w",         float),
    ("m_ahu_hum_water_kg_h", "humidification_water_kg_h", float),
    # EN 16798-5-1 distribution, recirculation, frost protection, adiabatic cooling
    ("Q_ahu_duct_loss",     "duct_heat_loss_w",              float),
    ("Q_ahu_duct_loss_rbl", "duct_heat_loss_recoverable_w",  float),
    ("Q_ahu_rca",           "recirculation_power_w",         float),
    ("Q_ahu_frost_preh",    "frost_preheat_power_w",         float),
    ("f_ahu_oda",           "outdoor_air_fraction",          float),
    ("q_ahu_makeup_m3h",    "makeup_outdoor_air_flow_m3_h",  float),
    ("m_ahu_ac_water_kg_h", "adiabatic_cooling_water_kg_h",  float),
    # ground preheating (76), casing losses (85)-(86), auxiliary energy (87), (92), (81)
    ("Q_ahu_gnd",             "ground_heat_transfer_w",            float),
    ("Q_ahu_casing_loss",     "ahu_heat_loss_w",                   float),
    ("Q_ahu_casing_loss_rbl", "ahu_heat_loss_recoverable_w",       float),
    ("P_ahu_aux",             "auxiliary_power_w",                 float),
    ("P_ahu_hum_aux",         "humidifier_auxiliary_w",            float),
    ("Q_ahu_dhu_req",         "dehumidification_power_required_w", float),
)

def _ahu_declares_moisture(component: dict) -> bool:
    """A mechanical_supply component on the EN 16798-5-1 moisture path (moisture data or
    an enabled cooling coil)."""
    from .ventilation_16798_5_1 import ahu_declares_moisture
    return ahu_declares_moisture(component)


class _SingleZoneAHUMoisture:
    """EN 16798-5-1 AHU moisture coupled to the single-zone heat balance.

    Carries the zone moisture content hour by hour (EN ISO 52016-1 eq. 80) so the AHU of
    each hour sees the outdoor humidity ratio and the zone moisture content of the
    previous step.  Shared by the standard and the ``ahu_causal`` engines.
    """

    def __init__(self, building_object, sim_df, rh_arr, n_steps, kwargs):
        comps = ((building_object.get("building_parameters") or {}).get("ventilation") or {}).get("components", []) or []
        self.names = [str(c.get("name", "")) for c in comps if _ahu_declares_moisture(c)]
        self.on = bool(self.names) and kwargs.get("latent_ahu_moisture", "auto") is not False
        if not self.on:
            return
        n = int(n_steps)
        t2m = _series_to_float_array(sim_df, "T2m", default=np.nan)[:n]
        rh = np.asarray(rh_arr, dtype=float)
        rh = np.where(np.isfinite(rh[:n]), np.clip(rh[:n], 0.0, 100.0), 50.0) if rh.size >= n else np.full(n, 50.0)
        self.x_ext = _x_set_point(t2m, rh)
        bld = building_object.get("building", {}) or {}
        self.vol = float(bld.get("zone_volume_m3") or bld.get("zone_volume") or bld.get("volume") or 0.0)
        self.x_zone = float(self.x_ext[0]) if n else 0.0
        self.x_sup = np.full(n, np.nan)
        self.q_mech = np.zeros(n)               # m3/s of the moisture-treated supply
        self.x_int = np.full(n, np.nan)
        g_prod = kwargs.get("moisture_production_kg_s", 0.0)
        self.g_prod = np.asarray(0.0 if g_prod is None else g_prod, dtype=float).reshape(-1)
        self.g_abs = kwargs.get("moisture_absorption_kg_s", 0.0)

    def state(self, i):
        """Moisture state to pass to the ventilation boundary of hour ``i`` (or None)."""
        return {"x_ext": float(self.x_ext[i]), "x_zone": self.x_zone} if self.on else None

    def step(self, i, ahu_outputs, h_ve_w_k, dt_s, g_lat_int_kg_s):
        """Eq. (80) for hour ``i``: flow-weighted supply of the AHUs with moisture data,
        the rest of the air from outdoors."""
        if not self.on:
            return
        q_sum = qx_sum = 0.0
        for nm in self.names:
            ao = ahu_outputs.get(nm)
            if ao is None or ao.supply_humidity_ratio is None:
                continue
            q = float(ao.actual_supply_flow_m3_h) / 3600.0
            q_sum += q
            qx_sum += q * float(ao.supply_humidity_ratio)
        xe = float(self.x_ext[i])
        xs = qx_sum / q_sum if q_sum > 0.0 else xe
        self.x_sup[i] = xs
        self.q_mech[i] = q_sum
        rho_q = max(float(h_ve_w_k), 0.0) / ISO52016_CA_J_KG_K
        mech = min(ISO52016_RHO_A_KG_M3 * q_sum, rho_q)
        cap = ISO52016_RHO_A_KG_M3 * max(self.vol, 0.0) / max(float(dt_s), 1e-9)
        g_abs = float(self.g_abs if np.ndim(self.g_abs) == 0 else np.asarray(self.g_abs, dtype=float).reshape(-1)[i])
        g = float(self.g_prod[min(i, self.g_prod.size - 1)]) + float(g_lat_int_kg_s) - g_abs
        if rho_q + cap > 0.0:
            self.x_zone = (mech * xs + (rho_q - mech) * xe + g + cap * self.x_zone) / (rho_q + cap)
        self.x_int[i] = self.x_zone


def _single_zone_latent_balance(hourly_results, building_object, kwargs, RH_act, int_gains_act,
                                ahu_mst=None, act_slice=slice(None)):
    """EN ISO 52016-1 6.5.14 latent columns of a single-zone result (standard and
    ``ahu_causal`` engines).  Writes the columns into ``hourly_results`` in place."""
    f_lat_int = float(kwargs.get("latent_internal_fraction", 0.0) or 0.0)
    # EN ISO 52016-1 6.5.14: moisture content and (de)humidification / latent load
    # of the zone with ideal humidity control. Set-points: the dehumidification and
    # humidification relative humidity (latent_rh_dehumidification_pct /
    # latent_rh_humidification_pct); latent_indoor_rh_pct, when given, sets both.
    _both_rh = kwargs.get("latent_indoor_rh_pct")
    _rh_hu = kwargs.get("latent_rh_humidification_pct",
                        DEFAULT_RH_SET_HUMIDIFICATION_PCT if _both_rh is None else _both_rh)
    _rh_dhu = kwargs.get("latent_rh_dehumidification_pct",
                         DEFAULT_RH_SET_DEHUMIDIFICATION_PCT if _both_rh is None else _both_rh)
    _bld_m = building_object.get("building", {}) or {}
    _zone_vol_m3 = float(_bld_m.get("zone_volume_m3") or _bld_m.get("zone_volume") or _bld_m.get("volume") or 0.0)
    _dt_h_lat = _infer_timestep_hours_from_index(hourly_results.index, default=1.0)
    # moisture production G_int [kg/s]: kwarg moisture_production_kg_s (scalar or hourly array)
    # plus the legacy latent fraction of the sensible internal gains (latent_internal_fraction)
    _phi_lat_int = f_lat_int * np.asarray(int_gains_act, dtype=float)
    _g_int = np.asarray(kwargs.get("moisture_production_kg_s", 0.0), dtype=float) + _phi_lat_int / ISO52016_HWE_J_KG
    _mech_q = kwargs.get("latent_mechanical_supply_m3_s")
    _x_sup_ss = kwargs.get("latent_system_supply_moisture_kg_kg")
    _ahu_moist = None
    _coupled = _x_sup_ss is None and ahu_mst is not None and ahu_mst.on
    if _coupled:
        # EN 16798-5-1 AHU coupled in the heat balance: supply moisture recorded hour by hour
        _x_sup_ss, _mech_q = ahu_mst.x_sup[act_slice], ahu_mst.q_mech[act_slice]
    elif _x_sup_ss is None:
        _ahu_moist = _ahu_supply_moisture(
            building_object, hourly_results, kwargs.get("latent_ahu_moisture", "auto"))
    if _x_sup_ss is None and _ahu_moist is not None:
        # fallback: supply moisture of each hour from the zone moisture content
        _x_sup_ss, _mech_q = _ahu_moist["fn"], _ahu_moist["q_m3_s"]
    _mb = _zone_moisture_balance(
        hourly_results["H_ve"].to_numpy(dtype=float),
        hourly_results["T_air"].to_numpy(dtype=float),
        hourly_results["T_ext"].to_numpy(dtype=float),
        np.asarray(RH_act, dtype=float),
        _zone_vol_m3,
        _dt_h_lat * 3600.0,
        _rh_hu,
        _rh_dhu,
        g_int_kg_s=_g_int,
        g_abs_kg_s=kwargs.get("moisture_absorption_kg_s", 0.0),  # Table B.20: no absorption by default
        x_sup_ss_kg_kg=_x_sup_ss,
        q_mech_rho_kg_s=None if _mech_q is None else ISO52016_RHO_A_KG_M3 * np.asarray(_mech_q, dtype=float),
    )
    hourly_results["X_ext_kg_kg_da"] = _mb["x_ext"]
    hourly_results["X_set_min_kg_kg_da"] = _mb["x_set_min"]
    hourly_results["X_set_max_kg_kg_da"] = _mb["x_set_max"]
    hourly_results["X_int_kg_kg_da"] = _mb["x_int"]
    hourly_results["m_dot_vent_kg_s"] = _mb["rho_q_kg_s"]
    hourly_results["G_HU_kg_s"] = _mb["g_hu_kg_s"]
    hourly_results["G_DHU_kg_s"] = _mb["g_dhu_kg_s"]
    hourly_results["Phi_HU_W"] = _mb["phi_hu_w"]
    hourly_results["Phi_DHU_W"] = _mb["phi_dhu_w"]
    hourly_results["X_sup_HU_req_kg_kg_da"] = _mb["x_sup_hu_req"]
    hourly_results["X_sup_DHU_req_kg_kg_da"] = _mb["x_sup_dhu_req"]
    hourly_results["Q_latent_vent_W"] = _mb["phi_dhu_vent_w"]  # ventilation part of the dehumidification load
    hourly_results["Q_latent_vent_Wh"] = _mb["phi_dhu_vent_w"] * _dt_h_lat
    hourly_results["Q_int_latent_W"] = _phi_lat_int
    hourly_results["Q_latent_W_signed"] = _mb["phi_dhu_w"] - _mb["phi_hu_w"]  # >0 dehumidify, <0 humidify
    hourly_results["Q_latent_W"] = _mb["phi_dhu_w"]  # latent cooling need
    hourly_results["Q_latent_Wh"] = _mb["phi_dhu_w"] * _dt_h_lat
    hourly_results["Q_H_latent_W"] = _mb["phi_hu_w"]  # latent heating need (humidification)
    hourly_results["Q_H_latent_Wh"] = _mb["phi_hu_w"] * _dt_h_lat
    if _ahu_moist is not None and _x_sup_ss is _ahu_moist["fn"]:
        for _col, _arr in _ahu_moist["record"].items():
            hourly_results[_col] = _arr
    if "x_int_ss" in _mb and _coupled:
        # coupled AHU: report the zone moisture content the AHU actually saw, so the
        # reported state and the AHU extract air share the same initialisation
        _mb["x_int_ss"] = ahu_mst.x_int[act_slice]
    if "x_int_ss" in _mb:
        hourly_results["X_sup_ss_kg_kg_da"] = _mb["x_sup_ss"]
        hourly_results["X_int_ss_kg_kg_da"] = _mb["x_int_ss"]
        hourly_results["Phi_ss_HU_W"] = _mb["phi_ss_hu_w"]
        hourly_results["Phi_ss_DHU_W"] = _mb["phi_ss_dhu_w"]

    hourly_results["Q_C_sensible"] = hourly_results["Q_C"]
    hourly_results["Q_C_latent"]   = hourly_results["Q_latent_W"]   # total latent cooling need (vent + internal)
    hourly_results["Q_C_total"]    = hourly_results["Q_C_sensible"] + hourly_results["Q_C_latent"]
    if ahu_mst is not None and ahu_mst.on:
        hourly_results["X_sup_ahu_mix"] = ahu_mst.x_sup[act_slice]   # supply humidity used, eq. (80)
        hourly_results["q_sup_ahu_moist_m3_s"] = ahu_mst.q_mech[act_slice]
        hourly_results["X_int_ahu"] = ahu_mst.x_int[act_slice]       # zone moisture seen by the AHU


def _ahu_coll_to_columns(ahu_coll_act):
    """Convert per-timestep {component_name: AHUStepOutputs} dicts to hourly column arrays.

    Returns {col_name: np.array} for all mechanical_supply components found in the list.
    Only called when at least one such component is present.
    Column schema is defined by _AHU_DIAG_SPEC - identical to the multizone path.
    """
    names = sorted({k for d in ahu_coll_act for k in d})
    if not names:
        return {}

    cols: dict = {}
    n = len(ahu_coll_act)
    for name in names:
        sfx = f"_{name}"
        vv = [d.get(name) for d in ahu_coll_act]
        for col_pfx, attr, dtype in _AHU_DIAG_SPEC:
            a = np.empty(n, dtype=dtype)
            for i, v in enumerate(vv):
                raw = getattr(v, attr) if v is not None else None
                if dtype == float:
                    a[i] = float(raw) if raw is not None else np.nan
                else:
                    a[i] = int(bool(raw)) if raw is not None else 0
            cols[f"{col_pfx}{sfx}"] = a
    return cols


def _infer_timestep_hours_from_index(index, default=1.0):
    """
    Infer representative timestep duration [h] from an index.
    Fallback is `default` when index is not datetime-like or irregular/empty.
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return float(default)

    dt_h = (
        index.to_series()
        .diff()
        .dt.total_seconds()
        .div(3600.0)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    dt_h = dt_h[dt_h > 0.0]
    if dt_h.empty:
        return float(default)
    return float(dt_h.median())


def _prepend_december_warmup_to_previous_year(sim_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepend a copy of December shifted to the previous year.

    This keeps the warm-up block explicit and avoids timestamp overlap with the
    actual simulation December, which would otherwise be collapsed by duplicate
    index handling in downstream solvers.
    """
    if not isinstance(sim_df, pd.DataFrame) or sim_df.empty:
        return sim_df

    idx = pd.DatetimeIndex(sim_df.index)
    if len(idx) == 0:
        return sim_df

    dec_mask = idx.month == 12
    if not bool(np.any(dec_mask)):
        return sim_df

    warmup_df = sim_df.loc[dec_mask].copy()
    warmup_df.index = pd.DatetimeIndex(warmup_df.index) - pd.DateOffset(years=1)
    return pd.concat([warmup_df, sim_df], axis=0)


def _integrate_power_series_to_energy_wh(power_series, default_dt_h=1.0):
    """
    Integrate a power series [W] into energy [Wh].
    Uses per-step datetime deltas when available, otherwise assumes `default_dt_h`.
    """
    p = pd.to_numeric(power_series, errors="coerce").fillna(0.0)
    if p.empty:
        return 0.0

    idx = p.index
    if not isinstance(idx, pd.DatetimeIndex):
        return float(p.sum() * float(default_dt_h))

    if len(p) < 2:
        return float(p.iloc[0] * float(default_dt_h))

    idx_series = idx.to_series(index=p.index)
    dt_h = idx_series.shift(-1).sub(idx_series).dt.total_seconds().div(3600.0)
    fallback_dt_h = _infer_timestep_hours_from_index(idx, default=default_dt_h)
    dt_h = dt_h.fillna(fallback_dt_h)
    dt_h = dt_h.where(np.isfinite(dt_h) & (dt_h > 0.0), fallback_dt_h)
    return float((p * dt_h).sum())


def _safe_report_name(name: str) -> str:
    """Return a stable ASCII suffix for generated reporting columns."""

    safe = re.sub(r"[^0-9A-Za-z]+", "_", str(name or "").strip()).strip("_")
    return safe or "unnamed"


def _unique_report_names(names) -> list[str]:
    """Return unique safe names while preserving input order."""

    used: dict[str, int] = {}
    out: list[str] = []
    for name in names:
        base = _safe_report_name(name)
        count = used.get(base, 0)
        used[base] = count + 1
        out.append(base if count == 0 else f"{base}_{count + 1}")
    return out


def _integrate_w_to_kwh(series_w, default_dt_h=1.0) -> float:
    return _integrate_power_series_to_energy_wh(series_w, default_dt_h) / 1000.0


def _split_pos_neg_energy_kwh(series_w, default_dt_h=1.0) -> tuple[float, float]:
    """Return positive and negative-magnitude energy from a signed W series."""

    s = pd.to_numeric(series_w, errors="coerce").fillna(0.0)
    positive_kWh = _integrate_w_to_kwh(s.clip(lower=0.0), default_dt_h)
    negative_kWh = _integrate_w_to_kwh((-s.clip(upper=0.0)), default_dt_h)
    return positive_kWh, negative_kWh


def _has_ventilation_components(building_object) -> bool:
    if not isinstance(building_object, dict):
        return False
    vent_cfg = building_object.get("building_parameters", {}).get("ventilation", {}) or {}
    components = vent_cfg.get("components")
    return isinstance(components, list) and len(components) > 0


def _ventilation_stream_diag(boundary: VentilationBoundary, zone_temperature_c: float) -> dict[str, dict[str, float]]:
    """Return per-stream ventilation diagnostics for componentized boundaries."""

    diag: dict[str, dict[str, float]] = {}
    for stream in boundary.streams:
        h = float(stream.heat_transfer_coefficient_w_k)
        t_source = float(stream.source_temperature_c)
        diag[str(stream.name)] = {
            "H": h,
            "T_source": t_source,
            "Q": h * float(zone_temperature_c) - h * t_source,
        }
    return diag


def _ventilation_stream_diag_to_columns(diag_by_timestep: list[dict[str, dict[str, float]]]) -> tuple[dict[str, np.ndarray], list[str]]:
    """Convert per-timestep ventilation stream diagnostics to hourly columns."""

    raw_names = []
    for diag in diag_by_timestep:
        for name in diag:
            if name not in raw_names:
                raw_names.append(name)
    if not raw_names:
        return {}, []

    safe_by_raw = dict(zip(raw_names, _unique_report_names(raw_names)))
    n = len(diag_by_timestep)
    columns: dict[str, np.ndarray] = {}
    q_cols: list[str] = []
    for raw_name in raw_names:
        safe = safe_by_raw[raw_name]
        h_arr = np.zeros(n, dtype=float)
        t_arr = np.full(n, np.nan, dtype=float)
        q_arr = np.zeros(n, dtype=float)
        for i, diag in enumerate(diag_by_timestep):
            values = diag.get(raw_name)
            if not values:
                continue
            h_arr[i] = float(values.get("H", 0.0))
            t_arr[i] = float(values.get("T_source", np.nan))
            q_arr[i] = float(values.get("Q", 0.0))
        columns[f"H_ve_{safe}"] = h_arr
        columns[f"T_ve_source_{safe}"] = t_arr
        q_col = f"Q_ve_{safe}"
        columns[q_col] = q_arr
        q_cols.append(q_col)
    return columns, q_cols


def _proportional_part(total, part, denominator):
    total_arr = np.asarray(total, dtype=float)
    part_arr = np.asarray(part, dtype=float)
    denom_arr = np.asarray(denominator, dtype=float)
    return np.divide(
        total_arr * part_arr,
        denom_arr,
        out=np.zeros_like(total_arr, dtype=float),
        where=denom_arr > 0.0,
    )


def _add_need_attribution_columns(
    hourly_results: pd.DataFrame,
    surface_cols: list[str] | None = None,
    ve_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Add proportional useful-need attribution columns.

    These columns are reporting attributions, not independent ISO52016 state
    variables. Gross heat-balance terms do not generally sum to Q_H or Q_C
    because storage, controls, setpoints and timestep dynamics intervene.
    """

    hourly_results = hourly_results.copy()
    surface_cols = surface_cols or []
    ve_cols = ve_cols or []

    q_h = pd.to_numeric(hourly_results.get("Q_H", 0.0), errors="coerce").fillna(0.0)
    q_c = pd.to_numeric(hourly_results.get("Q_C", 0.0), errors="coerce").fillna(0.0)

    q_tr = pd.to_numeric(hourly_results.get("Q_tr_total", 0.0), errors="coerce").fillna(0.0)
    q_tb = pd.to_numeric(hourly_results.get("Q_tb", 0.0), errors="coerce").fillna(0.0)
    q_ground = pd.to_numeric(hourly_results.get("Q_ground", 0.0), errors="coerce").fillna(0.0)
    q_ve = pd.to_numeric(hourly_results.get("Q_ve", 0.0), errors="coerce").fillna(0.0)
    q_storage = pd.to_numeric(hourly_results.get("Q_storage", 0.0), errors="coerce").fillna(0.0)
    q_solar = pd.to_numeric(hourly_results.get("Q_solar_gains", 0.0), errors="coerce").fillna(0.0)
    q_internal = pd.to_numeric(hourly_results.get("Q_internal_gains", 0.0), errors="coerce").fillna(0.0)

    heating_drivers = {
        "transmission": q_tr.clip(lower=0.0),
        "thermal_bridges": q_tb.clip(lower=0.0),
        "ground": q_ground.clip(lower=0.0),
        "ventilation": q_ve.clip(lower=0.0),
        "storage": q_storage.clip(lower=0.0),
    }
    heating_den = sum(heating_drivers.values())
    heating_cols = []
    for name, driver in heating_drivers.items():
        col = f"Q_H_attr_{name}"
        hourly_results.loc[:, col] = _proportional_part(q_h, driver, heating_den)
        heating_cols.append(col)
    heating_sum = hourly_results[heating_cols].sum(axis=1)
    hourly_results.loc[:, "Q_H_attr_unallocated"] = (q_h - heating_sum).where(heating_den > 0.0, q_h)
    hourly_results.loc[:, "Q_H_attr_unallocated"] = hourly_results["Q_H_attr_unallocated"].where(
        hourly_results["Q_H_attr_unallocated"].abs() > 1e-9,
        0.0,
    )

    cooling_drivers = {
        "solar": q_solar.clip(lower=0.0),
        "internal": q_internal.clip(lower=0.0),
        "transmission": (-q_tr.clip(upper=0.0)),
        "thermal_bridges": (-q_tb.clip(upper=0.0)),
        "ground": (-q_ground.clip(upper=0.0)),
        "ventilation": (-q_ve.clip(upper=0.0)),
        "storage": (-q_storage.clip(upper=0.0)),
    }
    cooling_den = sum(cooling_drivers.values())
    cooling_cols = []
    for name, driver in cooling_drivers.items():
        col = f"Q_C_attr_{name}"
        hourly_results.loc[:, col] = _proportional_part(q_c, driver, cooling_den)
        cooling_cols.append(col)
    cooling_sum = hourly_results[cooling_cols].sum(axis=1)
    hourly_results.loc[:, "Q_C_attr_unallocated"] = (q_c - cooling_sum).where(cooling_den > 0.0, q_c)
    hourly_results.loc[:, "Q_C_attr_unallocated"] = hourly_results["Q_C_attr_unallocated"].where(
        hourly_results["Q_C_attr_unallocated"].abs() > 1e-9,
        0.0,
    )

    q_h_tr_attr = pd.to_numeric(hourly_results["Q_H_attr_transmission"], errors="coerce").fillna(0.0)
    q_c_tr_attr = pd.to_numeric(hourly_results["Q_C_attr_transmission"], errors="coerce").fillna(0.0)
    l_tr = heating_drivers["transmission"]
    g_tr = cooling_drivers["transmission"]
    for col in surface_cols:
        safe = col.replace("Q_tr_surface_", "", 1)
        q_surf = pd.to_numeric(hourly_results[col], errors="coerce").fillna(0.0)
        hourly_results.loc[:, f"Q_H_attr_tr_surface_{safe}"] = _proportional_part(
            q_h_tr_attr, q_surf.clip(lower=0.0), l_tr
        )
        hourly_results.loc[:, f"Q_C_attr_tr_surface_{safe}"] = _proportional_part(
            q_c_tr_attr, -q_surf.clip(upper=0.0), g_tr
        )

    q_h_ve_attr = pd.to_numeric(hourly_results["Q_H_attr_ventilation"], errors="coerce").fillna(0.0)
    q_c_ve_attr = pd.to_numeric(hourly_results["Q_C_attr_ventilation"], errors="coerce").fillna(0.0)
    l_ve = heating_drivers["ventilation"]
    g_ve = cooling_drivers["ventilation"]
    for col in ve_cols:
        safe = col.replace("Q_ve_", "", 1)
        q_stream = pd.to_numeric(hourly_results[col], errors="coerce").fillna(0.0)
        hourly_results.loc[:, f"Q_H_attr_ve_{safe}"] = _proportional_part(
            q_h_ve_attr, q_stream.clip(lower=0.0), l_ve
        )
        hourly_results.loc[:, f"Q_C_attr_ve_{safe}"] = _proportional_part(
            q_c_ve_attr, -q_stream.clip(upper=0.0), g_ve
        )

    return hourly_results


def _add_annual_balance_columns(
    hourly_results: pd.DataFrame,
    annual_results_dic: dict,
    area_m2: float,
    dt_h: float,
) -> None:
    """Add annual gross balance and attribution reporting columns."""

    signed_terms = {
        "Q_tr_total": ("Q_tr_total_loss_kWh", "Q_tr_total_gain_kWh"),
        "Q_tr_opaque": ("Q_tr_opaque_loss_kWh", "Q_tr_opaque_gain_kWh"),
        "Q_tr_window": ("Q_tr_window_loss_kWh", "Q_tr_window_gain_kWh"),
        "Q_tb": ("Q_tb_loss_kWh", "Q_tb_gain_kWh"),
        "Q_ground": ("Q_ground_loss_kWh", "Q_ground_gain_kWh"),
        "Q_ve": ("Q_ve_loss_kWh", "Q_ve_gain_kWh"),
    }
    for col, (loss_key, gain_key) in signed_terms.items():
        if col not in hourly_results:
            continue
        loss_kWh, gain_kWh = _split_pos_neg_energy_kwh(hourly_results[col], dt_h)
        annual_results_dic[loss_key] = loss_kWh
        annual_results_dic[gain_key] = gain_kWh

    for col in [c for c in hourly_results.columns if c.startswith("Q_ve_")]:
        if col.startswith(("Q_ve_loss", "Q_ve_gain")):
            continue
        loss_kWh, gain_kWh = _split_pos_neg_energy_kwh(hourly_results[col], dt_h)
        annual_results_dic[f"{col}_loss_kWh"] = loss_kWh
        annual_results_dic[f"{col}_gain_kWh"] = gain_kWh

    for col in [c for c in hourly_results.columns if c.startswith("Q_tr_surface_")]:
        loss_kWh, gain_kWh = _split_pos_neg_energy_kwh(hourly_results[col], dt_h)
        annual_results_dic[f"{col}_loss_kWh"] = loss_kWh
        annual_results_dic[f"{col}_gain_kWh"] = gain_kWh

    if "Q_solar_gains" in hourly_results:
        annual_results_dic["Q_solar_gains_kWh"] = _integrate_w_to_kwh(
            pd.to_numeric(hourly_results["Q_solar_gains"], errors="coerce").fillna(0.0).clip(lower=0.0),
            dt_h,
        )
    if "Q_internal_gains" in hourly_results:
        annual_results_dic["Q_internal_gains_kWh"] = _integrate_w_to_kwh(
            pd.to_numeric(hourly_results["Q_internal_gains"], errors="coerce").fillna(0.0).clip(lower=0.0),
            dt_h,
        )
    if "Q_storage" in hourly_results:
        q_storage = pd.to_numeric(hourly_results["Q_storage"], errors="coerce").fillna(0.0)
        annual_results_dic["Q_storage_charge_kWh"] = _integrate_w_to_kwh(q_storage.clip(lower=0.0), dt_h)
        annual_results_dic["Q_storage_discharge_kWh"] = _integrate_w_to_kwh((-q_storage.clip(upper=0.0)), dt_h)
        annual_results_dic["Q_storage_net_kWh"] = _integrate_w_to_kwh(q_storage, dt_h)

    for col in [
        c for c in hourly_results.columns
        if c.startswith("Q_H_attr_") or c.startswith("Q_C_attr_")
    ]:
        annual_results_dic[f"{col}_kWh"] = _integrate_w_to_kwh(hourly_results[col], dt_h)

    for key, value in list(annual_results_dic.items()):
        if key.endswith("_kWh"):
            annual_results_dic[f"{key}_per_sqm"] = (float(value) / area_m2) if area_m2 > 0 else 0.0


def _ground_contact_area(building_object):
    """
    Total slab-on-ground area [m2].
    Prefer explicit GROUND surfaces; fall back to legacy downward surfaces;
    finally use building net floor area when no surface metadata is available.
    """
    surfaces = building_object.get("building_surface", []) if isinstance(building_object, dict) else []

    area_ground = 0.0
    area_fallback = 0.0
    for surf in surfaces:
        if not isinstance(surf, dict):
            continue
        try:
            area = float(surf.get("area", 0.0))
        except Exception:
            continue
        if not np.isfinite(area) or area <= 0.0:
            continue

        boundary = str(surf.get("boundary", "")).upper()
        iso_type = str(surf.get("ISO52016_type_string", "")).upper()
        if boundary == "GROUND" or iso_type == "GR":
            area_ground += area
            continue

        # Legacy fallback for dictionaries that do not carry an explicit boundary.
        orientation = surf.get("orientation", {}) or {}
        tilt = orientation.get("tilt", None)
        sky_view_factor = surf.get("sky_view_factor", None)
        try:
            tilt = float(tilt) if tilt is not None else None
        except Exception:
            tilt = None
        try:
            sky_view_factor = (
                float(sky_view_factor) if sky_view_factor is not None else None
            )
        except Exception:
            sky_view_factor = None

        if (
            sky_view_factor is not None
            and abs(sky_view_factor) < 1e-9
            and tilt is not None
            and tilt > 170.0
        ):
            area_fallback += area

    if area_ground > 0.0:
        return float(area_ground)
    if area_fallback > 0.0:
        return float(area_fallback)

    floor_area = None
    if isinstance(building_object, dict):
        floor_area = building_object.get("building", {}).get("net_floor_area")
    try:
        floor_area = float(floor_area)
    except Exception:
        floor_area = None
    if floor_area is not None and np.isfinite(floor_area) and floor_area > 0.0:
        return float(floor_area)

    raise ValueError(
        "Ground-contact area is missing: provide GROUND surfaces or set building.net_floor_area."
    )


def _ground_conductance_w_per_k(area_m2: float, ground_data: temp_ground | None) -> float:
    """Convert area-specific virtual-ground resistance [m2K/W] into conductance [W/K]."""
    if ground_data is None:
        return 0.0
    try:
        area = float(area_m2)
        r_gr = float(ground_data.R_gr_ve)
    except Exception:
        return 0.0
    if not np.isfinite(area) or area <= 0.0:
        return 0.0
    if not np.isfinite(r_gr) or r_gr <= 0.0:
        return 0.0
    return area / r_gr


_SOLAR_DISTRIBUTION_CATEGORIES = ("floor", "ceiling", "east", "west", "north", "south")


def _solar_distribution_category(surface) -> str:
    """Interior-surface category of a surface for ``interior_solar_distribution``:
    floor, ceiling, or the cardinal direction its (vertical) normal faces."""
    tilt = _surface_tilt_for_internal_convection(surface)
    if tilt < 45.0 or tilt > 135.0:
        try:
            svf = float(surface.get("sky_view_factor", 1.0))
        except (TypeError, ValueError):
            svf = 1.0
        if tilt > 135.0 or _surface_is_ground_contact(surface) or svf < 0.5:
            return "floor"
        return "ceiling"
    ori = surface.get("orientation", {}) if isinstance(surface, dict) else {}
    try:
        azimuth = float(ori.get("azimuth")) % 360.0
    except (TypeError, ValueError):
        azimuth = {"NV": 0.0, "NEV": 45.0, "EV": 90.0, "SEV": 135.0, "SV": 180.0, "SWV": 225.0,
                   "WV": 270.0, "NWV": 315.0}.get(str(surface.get("ISO52016_orientation_string", "")).upper(), 0.0)
    return ("north", "east", "south", "west")[int(((azimuth + 45.0) % 360.0) // 90.0)]


def _interior_solar_distribution_factors(building_object, area_elements, surf_has_node):
    """Per-element weights for the transmitted solar radiation absorbed on the
    interior surfaces, from ``building_parameters["interior_solar_distribution"]``.

    The input gives, as fractions of the transmitted solar radiation, the share
    absorbed by the floor, the ceiling, the four walls (a wall's share includes
    its windows) and the share lost back through the windows
    (``{"floor": .., "ceiling": .., "east": .., "west": .., "north": ..,
    "south": .., "lost": ..}``; ASHRAE 140 Tables 7-13, 7-43 ... 7-45 are of this
    form).  Returns ``(factors, lost)``: ``factors[i]`` is the share of the
    absorbed radiation per unit area of element ``i`` (sums, times area, to 1),
    or ``None`` when no distribution is given (the ISO 52016-1 area-weighted
    distribution), and ``lost`` the fraction leaving the zone.
    """
    if not isinstance(building_object, dict):
        return None, 0.0
    cfg = (building_object.get("building_parameters") or {}).get("interior_solar_distribution")
    if not cfg:
        return None, 0.0
    unknown = set(cfg) - set(_SOLAR_DISTRIBUTION_CATEGORIES) - {"lost"}
    if unknown:
        raise ValueError(f"interior_solar_distribution: unknown keys {sorted(unknown)}")
    fractions = {k: float(cfg.get(k, 0.0)) for k in _SOLAR_DISTRIBUTION_CATEGORIES}
    lost = float(cfg.get("lost", 0.0))
    if any(v < 0.0 for v in fractions.values()) or not 0.0 <= lost < 1.0:
        raise ValueError("interior_solar_distribution: fractions must be >= 0 and lost in [0, 1)")
    if abs(sum(fractions.values()) + lost - 1.0) > 0.01:
        raise ValueError(
            "interior_solar_distribution: the fractions and 'lost' must add up to 1 "
            f"(got {sum(fractions.values()) + lost:.3f})"
        )
    surfaces = building_object["building_surface"]
    category = [_solar_distribution_category(sf) if surf_has_node[i] else None for i, sf in enumerate(surfaces)]
    cat_area = {c: float(sum(area_elements[i] for i, ci in enumerate(category) if ci == c))
                for c in _SOLAR_DISTRIBUTION_CATEGORIES}
    present = [c for c in _SOLAR_DISTRIBUTION_CATEGORIES if cat_area[c] > 0.0]
    share_present = sum(fractions[c] for c in present)
    if share_present <= 0.0:
        raise ValueError("interior_solar_distribution: no fraction falls on any interior surface")
    factors = np.zeros(len(surfaces), dtype=float)
    for i, c in enumerate(category):
        if c is not None:
            factors[i] = fractions[c] / share_present / cat_area[c]
    return factors, lost


def _single_zone_ground_flux_w(
    bui_eln,
    nodes,
    surface_types,
    VecB,
    colB_act,
    area_elements,
    heat_convective_elements_internal,
    heat_radiative_elements_internal,
    T_air,
    T_rad,
    q_rad_per_area,
    q_rad_solar_per_area=None,
):
    """Sum the instantaneous heat flux [W] from the zone into every
    ground-contact ("GR") element, at the current solved state ``VecB``.

    Shared by the two single-zone hourly cores (the "core" and "causal AHU"
    calculation paths), which otherwise assemble the exact same per-element
    conduction + area-weighted radiative-gain sum independently.

    ``q_rad_per_area`` is the area-weighted radiative share of internal,
    solar and heating/cooling gains (see the ground-flux call site for how
    it is derived) landing on each surface's internal node, same as for the
    OP/W transmission terms computed right after this one.  When an
    ``interior_solar_distribution`` is given, the solar share is excluded from
    it and passed per element in ``q_rad_solar_per_area`` instead.

    Sign convention: positive = heat leaving the zone towards the ground.
    """
    q_ground = 0.0
    for Eli in range(bui_eln):
        if surface_types[Eli] != "GR" or nodes.Pln[Eli] == 0:
            continue
        T_surf_int = float(VecB[nodes.PlnSum[Eli] + nodes.Pln[Eli], colB_act])
        A = float(area_elements[Eli])
        hci = float(heat_convective_elements_internal[Eli])
        hri = float(heat_radiative_elements_internal[Eli])
        q_sol = 0.0 if q_rad_solar_per_area is None else float(q_rad_solar_per_area[Eli])
        q_ground += A * (
            hci * (T_air - T_surf_int) + hri * (T_rad - T_surf_int) + q_rad_per_area + q_sol
        )
    return q_ground


def _sanitize_result_column_token(value) -> str:
    """Build a conservative ASCII-like token suitable for result column names."""
    token = []
    for ch in str(value):
        token.append(ch if ch.isalnum() else "_")
    out = "".join(token).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    return out or "unnamed"


def _ground_temperature_at_month_index(ground_data: temp_ground | None, month_index: int) -> float:
    """Return the virtual ground temperature [C] at the requested 0-based month index."""
    if ground_data is None:
        return float("nan")
    try:
        theta_gr = np.asarray(ground_data.Theta_gr_ve, dtype=float).reshape(-1)
    except Exception:
        return float("nan")
    if theta_gr.size == 0:
        return float("nan")
    try:
        month = int(month_index)
    except Exception:
        month = 0
    if month < 0 or month >= theta_gr.size:
        month = 0
    return float(theta_gr[month])


def _build_multizone_ground_flux_links(
    surfaces,
    nodes,
    zone_names,
    z_idx,
    ground_data: temp_ground | None,
    sys_row_from_surface_ri,
):
    """
    Build ground-boundary links for multizone post-processing of true solver fluxes.

    Returns:
      - ground_links: list of dicts with zone index, external-node row, conductance and column token
      - zone_h_ground: ndarray [W/K] aggregated by zone
    """
    zone_h_ground = np.zeros(len(zone_names), dtype=float)
    ground_links = []
    used_tokens = set()

    for Eli, surf in enumerate(surfaces):
        if str(surf.get("ISO52016_type_string", "")).upper() != "GR":
            continue

        try:
            n_nodes = int(nodes.Pln[Eli])
        except Exception:
            continue
        if n_nodes <= 0:
            continue

        zname = surf.get("zone", zone_names[0] if zone_names else "main")
        if zname not in z_idx:
            continue

        try:
            area_s = float(surf.get("area", 0.0))
        except Exception:
            continue
        h_gr = _ground_conductance_w_per_k(area_s, ground_data)
        if not np.isfinite(h_gr) or h_gr <= 0.0:
            continue

        try:
            ri_ext = 1 + int(nodes.PlnSum[Eli])
            row_ext = int(sys_row_from_surface_ri(ri_ext))
        except Exception:
            continue

        base_token = _sanitize_result_column_token(surf.get("name", f"ground_surface_{Eli}"))
        token = base_token
        counter = 2
        while token in used_tokens:
            token = f"{base_token}_{counter}"
            counter += 1
        used_tokens.add(token)

        zi = int(z_idx[zname])
        zone_h_ground[zi] += h_gr
        ground_links.append(
            {
                "zone_index": zi,
                "zone_name": zname,
                "surface_name": str(surf.get("name", f"ground_surface_{Eli}")),
                "surface_token": token,
                "row_ext": row_ext,
                "h_gr": float(h_gr),
            }
        )

    return ground_links, zone_h_ground


def _ground_fluxes_from_state(
    theta_state: np.ndarray,
    month_index: int,
    ground_data: temp_ground | None,
    ground_links,
    zone_names,
):
    """
    Compute actual ground-boundary fluxes from the solved state.

    Sign convention:
      - positive: heat leaves the building towards the ground
      - negative: heat enters the building from the ground
    """
    T_gr = _ground_temperature_at_month_index(ground_data, month_index)
    zone_flux = {str(name): 0.0 for name in zone_names}
    surface_flux = {}

    if not np.isfinite(T_gr):
        for link in ground_links:
            surface_flux[link["surface_token"]] = float("nan")
        return T_gr, zone_flux, surface_flux

    for link in ground_links:
        row_ext = int(link["row_ext"])
        if row_ext < 0 or row_ext >= len(theta_state):
            continue
        q_gr = float(link["h_gr"]) * (float(theta_state[row_ext]) - float(T_gr))
        zone_flux[str(link["zone_name"])] += q_gr
        surface_flux[link["surface_token"]] = q_gr

    return T_gr, zone_flux, surface_flux


def _build_multizone_opaque_inside_flux_links(
    surfaces,
    nodes,
    zone_names,
    z_idx,
    sys_row_from_surface_ri,
    h_pli_eli,
):
    """
    Build per-surface links for true inside-face opaque conduction fluxes.

    Exported surfaces are opaque envelope faces with OUTDOORS, GROUND or
    INTERNAL boundary.  An INTERNAL (zone-to-zone partition) surface produces
    TWO links, one per zone-facing node: the flux entering ``zone`` at the
    last node (Pli = n_nodes-1, same construction as for OUTDOORS/GROUND) and
    the flux entering ``adjacent_zone`` at the first node (Pli = 0).  The two
    generally differ once the partition has its own thermal mass, because
    heat can accumulate in/release from the nodes in between.

    Column-name stability: OUTDOORS/GROUND surfaces keep the plain
    ``<surface name>`` token as before.  INTERNAL surfaces use
    ``<surface name>_to_<zone>`` for both faces, so existing consumers of the
    OUTDOORS/GROUND columns are unaffected.

    Sign convention for the associated flux:
      - positive: heat enters the zone from the opaque surface
      - negative: heat leaves the zone towards the opaque surface
    """
    links = []
    used_tokens = set()

    def _new_token(base: str) -> str:
        token = base
        counter = 2
        while token in used_tokens:
            token = f"{base}_{counter}"
            counter += 1
        used_tokens.add(token)
        return token

    for Eli, surf in enumerate(surfaces):
        if str(surf.get("type", "")).lower() != "opaque":
            continue

        boundary = str(surf.get("boundary", "")).upper()
        if boundary not in {"OUTDOORS", "GROUND", "INTERNAL"}:
            continue

        try:
            n_nodes = int(nodes.Pln[Eli])
        except Exception:
            continue
        if n_nodes <= 1:
            continue

        zname = surf.get("zone", zone_names[0] if zone_names else "main")
        if zname not in z_idx:
            continue

        try:
            area_s = float(surf.get("area", 0.0))
        except Exception:
            continue

        is_internal = boundary == "INTERNAL"
        surf_name = str(surf.get("name", f"opaque_surface_{Eli}"))
        base_token = _sanitize_result_column_token(surf_name)
        pln_sum = int(nodes.PlnSum[Eli])

        def _add_face_link(zone_name, token, ri_face, ri_neighbor, h_index):
            try:
                h_cond_face = float(h_pli_eli[h_index, Eli]) * area_s
                row_face = int(sys_row_from_surface_ri(ri_face))
                row_neighbor = int(sys_row_from_surface_ri(ri_neighbor))
            except Exception:
                return
            if not np.isfinite(h_cond_face) or h_cond_face <= 0.0:
                return
            links.append(
                {
                    "zone_index": int(z_idx[zone_name]),
                    "zone_name": str(zone_name),
                    "surface_name": surf_name,
                    "surface_token": token,
                    "row_in": row_face,
                    "row_prev": row_neighbor,
                    "h_cond_face": h_cond_face,
                }
            )

        # Face towards `zname` (last node, Pli = n_nodes - 1).
        ri_last = 1 + pln_sum + (n_nodes - 1)
        token_a = (
            _new_token(f"{base_token}_to_{_sanitize_result_column_token(zname)}")
            if is_internal
            else _new_token(base_token)
        )
        _add_face_link(zname, token_a, ri_last, ri_last - 1, n_nodes - 2)

        # Face towards `adjacent_zone` (first node, Pli = 0) - INTERNAL only.
        if is_internal:
            zB = surf.get("adjacent_zone", None)
            if zB in z_idx:
                ri_first = 1 + pln_sum
                token_b = _new_token(f"{base_token}_to_{_sanitize_result_column_token(zB)}")
                _add_face_link(zB, token_b, ri_first, ri_first + 1, 0)

    return links


def _opaque_inside_fluxes_from_state(
    theta_state: np.ndarray,
    opaque_inside_links,
):
    """
    Compute true inside-face conduction fluxes for opaque envelope surfaces.

    Sign convention:
      - positive: heat enters the zone from the opaque surface
      - negative: heat leaves the zone towards the opaque surface
    """
    surface_flux = {}
    for link in opaque_inside_links:
        row_in = int(link["row_in"])
        row_prev = int(link["row_prev"])
        token = str(link["surface_token"])
        if (
            row_in < 0
            or row_prev < 0
            or row_in >= len(theta_state)
            or row_prev >= len(theta_state)
        ):
            surface_flux[token] = float("nan")
            continue
        q_in = float(link["h_cond_face"]) * (
            float(theta_state[row_prev]) - float(theta_state[row_in])
        )
        surface_flux[token] = q_in
    return surface_flux


def h_ci_tarp(
    T_air_C: float | np.ndarray,
    T_surf_C: float | np.ndarray,
    tilt_deg: float,
    h_min: float = 0.1,
) -> float | np.ndarray:
    """
    Internal natural convection coefficient using TARP/Walton (EnergyPlus default).

    Base law: h = C * |T_air - T_surf|^(1/3), where C depends on tilt and buoyancy stability.
    Inputs in degC, output in W/(m2 K).
    """
    dT = np.asarray(T_air_C, dtype=float) - np.asarray(T_surf_C, dtype=float)
    adT = np.abs(dT)
    coeff = np.where(adT > 1e-6, np.power(adT, 1.0 / 3.0), 0.0)

    if abs(float(tilt_deg) - 90.0) < 10.0:
        h = 1.31 * coeff
    elif float(tilt_deg) < 10.0:
        unstable = dT < 0.0
        h = np.where(unstable, 1.52, 0.76) * coeff
    elif float(tilt_deg) > 170.0:
        unstable = dT > 0.0
        h = np.where(unstable, 1.52, 0.76) * coeff
    else:
        h = 1.31 * coeff

    h = np.maximum(h, float(h_min))
    if np.ndim(h) == 0:
        return float(h)
    return h


SIGMA = 5.67e-8


def h_re_sky(
    T_surf_C: float | np.ndarray,
    T_sky_C: float | np.ndarray,
    epsilon: float = 0.9,
) -> float | np.ndarray:
    """
    Dynamic linearized external long-wave radiative coefficient.

    h_re = epsilon * sigma * (Ts^2 + Tref^2) * (Ts + Tref)  [W/(m2 K)]
    with temperatures in Kelvin.
    """
    Ts = np.asarray(T_surf_C, dtype=float) + 273.15
    Tsk = np.asarray(T_sky_C, dtype=float) + 273.15
    h = float(epsilon) * SIGMA * (Ts ** 2 + Tsk ** 2) * (Ts + Tsk)
    if np.ndim(h) == 0:
        return float(h)
    return h


def T_sky_berdahl_fromberg(
    T_air_C: float | np.ndarray,
    T_dew_C: float | np.ndarray,
) -> float | np.ndarray:
    """
    Equivalent sky temperature from Berdahl & Fromberg (1982).
    """
    eps_sky = 0.787 + 0.764 * np.log((np.asarray(T_dew_C, dtype=float) + 273.15) / 273.15)
    eps_sky = np.clip(eps_sky, 0.05, 1.0)
    T_sky_K = np.power(eps_sky, 0.25) * (np.asarray(T_air_C, dtype=float) + 273.15)
    out = T_sky_K - 273.15
    if np.ndim(out) == 0:
        return float(out)
    return out


def T_sky_swinbank(T_air_C: float | np.ndarray) -> float | np.ndarray:
    """
    Equivalent sky temperature from Swinbank (1963), clear-sky correlation.
    """
    T_air_K = np.asarray(T_air_C, dtype=float) + 273.15
    out = 0.0553 * np.power(T_air_K, 1.5) - 273.15
    if np.ndim(out) == 0:
        return float(out)
    return out


def q_re_surface(
    T_surf_C: float | np.ndarray,
    T_sky_C: float | np.ndarray,
    T_air_C: float | np.ndarray,
    tilt_deg: float,
    epsilon: float = 0.9,
    T_gnd_C: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """
    Net external long-wave radiative heat flux [W/m2], positive as heat loss from surface.
    """
    if T_gnd_C is None:
        T_gnd_C = T_air_C

    tilt_r = np.radians(float(tilt_deg))
    F_sky = (1.0 + np.cos(tilt_r)) / 2.0
    F_gnd = (1.0 - np.cos(tilt_r)) / 2.0

    q_sky = F_sky * h_re_sky(T_surf_C, T_sky_C, epsilon) * (np.asarray(T_surf_C) - np.asarray(T_sky_C))
    q_gnd = F_gnd * h_re_sky(T_surf_C, T_gnd_C, epsilon) * (np.asarray(T_surf_C) - np.asarray(T_gnd_C))
    out = q_sky + q_gnd
    if np.ndim(out) == 0:
        return float(out)
    return out


def _get_simulation_options(building_object) -> dict:
    if not isinstance(building_object, dict):
        return {}
    bp = building_object.get("building_parameters", {}) or {}
    sim_opt = bp.get("simulation_options", {}) or {}
    return sim_opt if isinstance(sim_opt, dict) else {}


def _normalize_ground_temperature_model(model_raw) -> str:
    if model_raw is None:
        return "iso13370"
    model = str(model_raw).strip().lower().replace("-", "_")
    aliases = {
        "default": "iso13370",
        "iso": "iso13370",
        "iso_13370": "iso13370",
        "monthly": "monthly",
        "monthly_profile": "monthly",
        "custom_monthly": "monthly",
        "energy_plus": "monthly",
        "eplus": "monthly",
        "energyplus": "monthly",
        "energyplus_monthly": "monthly",
        "fixed_monthly": "monthly",
        "site_ground_temperature_building_surface": "monthly",
    }
    model = aliases.get(model, model)
    if model not in {"iso13370", "monthly"}:
        raise ValueError("ground_temperature_model must be 'iso13370' or 'monthly'.")
    return model


def _normalize_ground_temperature_monthly(values_raw) -> np.ndarray:
    if values_raw is None:
        raise ValueError(
            "ground_temperature_monthly is required when ground_temperature_model='monthly' "
            "(or legacy alias 'energyplus')."
        )

    raw_values = values_raw
    if isinstance(values_raw, str):
        tokens = [token for token in re.split(r"[\s,;]+", values_raw.strip()) if token]
        raw_values = tokens

    try:
        values = np.asarray(raw_values, dtype=float).reshape(-1)
    except Exception as exc:
        raise ValueError(
            "ground_temperature_monthly must contain 12 numeric monthly values [degC]."
        ) from exc

    if values.size != 12:
        raise ValueError("ground_temperature_monthly must contain exactly 12 monthly values [degC].")
    if not np.all(np.isfinite(values)):
        raise ValueError("ground_temperature_monthly must contain only finite numeric values.")
    return values.astype(float, copy=True)


def _resolve_ground_temperature_model(building_object, model_override=None) -> str:
    if model_override is not None:
        return _normalize_ground_temperature_model(model_override)

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in ("ground_temperature_model", "soil_temperature_model"):
            if sim_opt.get(key) is not None:
                return _normalize_ground_temperature_model(sim_opt.get(key))
        bp = building_object.get("building_parameters", {}) or {}
        for key in ("ground_temperature_model", "soil_temperature_model"):
            if bp.get(key) is not None:
                return _normalize_ground_temperature_model(bp.get(key))

    return "iso13370"


def _resolve_ground_temperature_monthly(building_object, monthly_override=None) -> np.ndarray | None:
    if monthly_override is not None:
        return _normalize_ground_temperature_monthly(monthly_override)

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in (
            "ground_temperature_monthly",
            "energyplus_ground_temperature_monthly",
            "site_ground_temperature_building_surface",
        ):
            if sim_opt.get(key) is not None:
                return _normalize_ground_temperature_monthly(sim_opt.get(key))
        bp = building_object.get("building_parameters", {}) or {}
        for key in (
            "ground_temperature_monthly",
            "energyplus_ground_temperature_monthly",
            "site_ground_temperature_building_surface",
        ):
            if bp.get(key) is not None:
                return _normalize_ground_temperature_monthly(bp.get(key))

    return None


@dataclass(frozen=True)
class _SurfaceHeatTransferCoefficient:
    convective: float
    radiative: float

    @property
    def total(self) -> float:
        return self.convective + self.radiative


@dataclass(frozen=True)
class _Table25SurfaceHeatTransferDefaults:
    internal_upwards: _SurfaceHeatTransferCoefficient
    internal_horizontal: _SurfaceHeatTransferCoefficient
    internal_downwards: _SurfaceHeatTransferCoefficient
    external_outdoor_air: _SurfaceHeatTransferCoefficient
    zero: _SurfaceHeatTransferCoefficient


# EN ISO 52016-1 Table 25 conventional surface heat-transfer coefficients.
# The upwards/horizontal/downwards labels refer to heat-flow direction at the
# internal surface, not directly to roof/wall/floor construction type.
_TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS = _Table25SurfaceHeatTransferDefaults(
    internal_upwards=_SurfaceHeatTransferCoefficient(convective=5.0, radiative=5.13),
    internal_horizontal=_SurfaceHeatTransferCoefficient(convective=2.5, radiative=5.13),
    internal_downwards=_SurfaceHeatTransferCoefficient(convective=0.7, radiative=5.13),
    external_outdoor_air=_SurfaceHeatTransferCoefficient(convective=20.0, radiative=4.14),
    zero=_SurfaceHeatTransferCoefficient(convective=0.0, radiative=0.0),
)


_HEAT_TRANSFER_COEFFICIENT_KEYS = (
    "convective_heat_transfer_coefficient_internal",
    "radiative_heat_transfer_coefficient_internal",
    "convective_heat_transfer_coefficient_external",
    "radiative_heat_transfer_coefficient_external",
)


def _surface_boundary_type(surface: dict) -> str:
    if not isinstance(surface, dict):
        return "OUTDOORS"
    raw = surface.get("boundary", "OUTDOORS")
    boundary = str(raw).strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "OUTDOOR": "OUTDOORS",
        "OUTSIDE": "OUTDOORS",
        "EXTERNAL": "OUTDOORS",
        "EXTERIOR": "OUTDOORS",
        "OUTDOOR_AIR": "OUTDOORS",
        "GROUND_CONTACT": "GROUND",
        "GROUNDCONTACT": "GROUND",
        "SOIL": "GROUND",
        "EARTH": "GROUND",
        "BASEMENT": "GROUND",
        "INTERIOR": "INTERNAL",
        "INTERZONE": "INTERNAL",
        "ADJACENT_ZONE": "INTERNAL",
        "ADJACENT": "INTERNAL",
        "ADIABATIC_BOUNDARY": "ADIABATIC",
    }
    return aliases.get(boundary, boundary)


def _surface_iso_type(surface: dict) -> str:
    if not isinstance(surface, dict):
        return ""
    return str(surface.get("ISO52016_type_string", "")).strip().upper()


def _surface_is_adiabatic(surface: dict) -> bool:
    if not isinstance(surface, dict):
        return False
    surf_type = str(surface.get("type", "")).strip().lower()
    return (
        _surface_boundary_type(surface) == "ADIABATIC"
        or _surface_iso_type(surface) == "AD"
        or surf_type == "adiabatic"
    )


def _surface_is_ground_contact(surface: dict) -> bool:
    if not isinstance(surface, dict):
        return False
    surf_type = str(surface.get("type", "")).strip().lower().replace("-", "_").replace(" ", "_")
    if _surface_boundary_type(surface) == "GROUND" or _surface_iso_type(surface) == "GR":
        return True
    return surf_type in {
        "ground",
        "ground_floor",
        "ground_contact",
        "slab_on_ground",
        "basement_floor",
        "basement_wall",
        "earth_contact",
    }


def _surface_side_b_is_internal(surface: dict) -> bool:
    if not isinstance(surface, dict):
        return False
    surf_type = str(surface.get("type", "")).strip().lower()
    return (
        _surface_boundary_type(surface) == "INTERNAL"
        or _surface_iso_type(surface) == "ADJ"
        or surf_type == "adjacent"
    )


def _legacy_svf_zero_implies_ground_contact(surface: dict) -> bool:
    """Backward-compatible ground-contact inference for the single-zone BUI
    schema, which historically has no ``boundary`` field: an opaque surface
    with ``sky_view_factor == 0`` has always meant "slab on ground" there.

    This is gated on orientation so it can only ever fire for near-horizontal
    elements (tilt close to 0 or 180 degrees, i.e. a floor/roof-like
    element) -- never for a vertical one.  A vertical opaque surface with no
    sky view (a party wall between attached buildings, or an internal
    partition between two zones that was left un-tagged) must never be
    silently treated as ground contact just because ``sky_view_factor`` is
    0: it is not touching the ground, and the ground's mild virtual
    temperature is a very different (much warmer in winter) boundary than
    the correct one for a wall.
    """
    if not isinstance(surface, dict):
        return False
    try:
        svf = float(surface.get("sky_view_factor", 1.0))
    except (TypeError, ValueError):
        return False
    if svf != 0.0:
        return False
    orientation = surface.get("orientation", {}) or {}
    try:
        tilt = float(orientation.get("tilt", 0.0))
    except (TypeError, ValueError):
        tilt = 0.0
    return abs(tilt) < 45.0 or abs(tilt - 180.0) < 45.0


# Vertical-orientation buckets on a 45 degree grid (geographical azimuth: N=0,
# E=90, S=180, W=270): the 4 cardinals plus the 4 intermediate directions.
# Replaces the older 90 degree grid (N/E/S/W only), which forced any diagonal
# facade (e.g. 225 deg, south-west) onto the nearest cardinal -- up to 45 deg
# of error on its solar exposure. Used consistently by every surface
# classification in this module so aggregation, solar irradiance and shading
# all key on the same 9 labels (HOR + the 8 below).
_ORIENTATION_LABELS_8 = ("NV", "NEV", "EV", "SEV", "SV", "SWV", "WV", "NWV")
_ORIENTATION_AZIMUTHS_8 = np.array([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])


def _classify_surface_orientation(
    azimuth: float,
    tilt: float,
    horizontal_tilt_threshold: float = 45.0,
    fallback_vertical_label: str = "NV",
) -> str:
    """Classify a surface into one of the 9 ISO52016 orientation buckets.

    ``tilt`` close to 0 -> "HOR" (horizontal). ``tilt`` close to 90 -> one of
    the 8 vertical labels in ``_ORIENTATION_LABELS_8``, snapped to the
    nearest 45 degree point (exact cardinals/diagonals match themselves
    exactly; anything else -- e.g. a real-world facade at a non-standard
    angle -- is approximated by its closest neighbour). Any other tilt is a
    degenerate case (neither horizontal nor vertical) handled by the legacy
    45 degree threshold; ``fallback_vertical_label`` preserves whichever
    placeholder each call site used before this helper existed.
    """

    def is_close(x, target, tol=1e-6):
        return abs(x - target) <= tol

    if is_close(tilt, 0.0):
        return "HOR"
    if is_close(tilt, 90.0):
        az = float(azimuth) % 360.0
        diffs = np.abs(((az - _ORIENTATION_AZIMUTHS_8 + 180.0) % 360.0) - 180.0)
        return str(_ORIENTATION_LABELS_8[int(np.argmin(diffs))])
    return "HOR" if tilt < horizontal_tilt_threshold else fallback_vertical_label


def _single_zone_opaque_surface_iso_type(surface: dict) -> str:
    """Resolve the ISO52016 type string ("GR"/"AD"/"OP") for an *opaque*
    surface in the single-zone engine.

    Precedence:
      1. An explicit ``boundary`` (GROUND / ADIABATIC / INTERNAL, with the
         usual aliases handled by ``_surface_boundary_type``) always wins.
         A partition between two zones -- whether a vertical party wall or a
         horizontal floor/ceiling like a multizone "Floor_between_..."
         surface -- should be tagged ``boundary: "ADIABATIC"`` (or
         "INTERNAL"; the single-zone engine has no real two-zone coupling,
         so it treats both the same way, as inert/adiabatic). See the
         multizone engine for genuine zone-to-zone heat exchange.
      2. Otherwise, the legacy ``sky_view_factor == 0`` convention (see
         ``_legacy_svf_zero_implies_ground_contact``), which only ever
         applies to near-horizontal elements.
      3. Plain opaque, exposed to outdoor air.
    """
    bnd = _surface_boundary_type(surface)
    if bnd == "GROUND":
        return "GR"
    if bnd in ("ADIABATIC", "INTERNAL"):
        return "AD"
    if _legacy_svf_zero_implies_ground_contact(surface):
        return "GR"
    return "OP"


def _surface_side_b_is_outdoor_air(surface: dict) -> bool:
    if not isinstance(surface, dict):
        return False
    if _surface_is_adiabatic(surface) or _surface_is_ground_contact(surface):
        return False
    if _surface_side_b_is_internal(surface):
        return False
    iso_type = _surface_iso_type(surface)
    return _surface_boundary_type(surface) == "OUTDOORS" or iso_type in {"OP", "W", "EXT"}


def _thermal_bridge_heat_transfer_coefficient(
    building_object: dict,
    *,
    default_length_m: float,
    default_psi_W_mK: float,
) -> float:
    """Return the total thermal-bridge coefficient ``H_tb`` in W/K.

    ``thermal_bridge_heat_W_K`` is the preferred explicit input.  The legacy
    ``thermal_bridges`` input is retained as an alias for the same *total*, in
    W/K.  Alternatively, provide both ``thermal_bridge_length_m`` and
    ``thermal_bridge_psi_W_mK``.  A total and a length/psi pair are mutually
    exclusive so that an input cannot silently hide the other one.

    The historical spelling ``thermal_bridges_W/mK`` is deliberately rejected:
    a single number in W/(m K) is incomplete without a length and used to be
    interpreted ambiguously as a total W/K value.
    """
    construction = (
        building_object.get("building_parameters", {}).get("construction", {})
        if isinstance(building_object, dict)
        else {}
    )
    ambiguous_keys = {"thermal_bridges_W/mK", "thermal_bridges_W_mK"}
    present_ambiguous = ambiguous_keys.intersection(construction)
    if present_ambiguous:
        raise ValueError(
            "Use either thermal_bridge_heat_W_K (total W/K), or both "
            "thermal_bridge_length_m and thermal_bridge_psi_W_mK; "
            f"{sorted(present_ambiguous)[0]!r} is ambiguous."
        )

    total = construction.get(
        "thermal_bridge_heat_W_K",
        construction.get("thermal_bridges"),
    )
    length_given = "thermal_bridge_length_m" in construction
    psi_given = (
        "thermal_bridge_psi_W_mK" in construction
        or "linear_thermal_transmittance_W_mK" in construction
    )
    if total is not None and (length_given or psi_given):
        raise ValueError(
            "Provide either thermal_bridge_heat_W_K (total W/K), or "
            "thermal_bridge_length_m with thermal_bridge_psi_W_mK, not both."
        )
    if total is not None:
        total = float(total)
        if not np.isfinite(total) or total < 0.0:
            raise ValueError("thermal_bridge_heat_W_K must be finite and non-negative.")
        return total

    if length_given != psi_given:
        raise ValueError(
            "thermal_bridge_length_m and thermal_bridge_psi_W_mK must be "
            "provided together."
        )

    length_m = float(construction.get("thermal_bridge_length_m", default_length_m))
    psi_W_mK = float(
        construction.get(
            "thermal_bridge_psi_W_mK",
            construction.get("linear_thermal_transmittance_W_mK", default_psi_W_mK),
        )
    )
    if not np.isfinite(length_m) or length_m < 0.0:
        raise ValueError("thermal_bridge_length_m must be finite and non-negative.")
    if not np.isfinite(psi_W_mK) or psi_W_mK < 0.0:
        raise ValueError("thermal_bridge_psi_W_mK must be finite and non-negative.")
    return length_m * psi_W_mK


def _wall_thickness_for_ground_m(building_object: dict) -> float:
    """Return the unique wall thickness used by the ISO 13370 ground model.

    ``building_parameters.construction.wall_thickness`` is the canonical
    location.  ``building.wall_thickness`` is accepted for existing BUI files.
    Supplying conflicting values is an input error rather than an implicit,
    order-dependent choice.
    """
    building = building_object.get("building", {})
    construction = building_object.get("building_parameters", {}).get("construction", {})
    root_value = building.get("wall_thickness")
    construction_value = construction.get("wall_thickness")

    if root_value is None and construction_value is None:
        raise ValueError(
            "wall_thickness is required for the ground calculation; provide it "
            "in building_parameters.construction.wall_thickness."
        )

    def _validated(value, field):
        value = float(value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{field} must be finite and non-negative.")
        return value

    root = _validated(root_value, "building.wall_thickness") if root_value is not None else None
    construction_value = (
        _validated(construction_value, "building_parameters.construction.wall_thickness")
        if construction_value is not None
        else None
    )
    if root is not None and construction_value is not None and not np.isclose(root, construction_value):
        raise ValueError(
            "Conflicting wall_thickness values in building and "
            "building_parameters.construction. Keep one value or make them equal."
        )
    return construction_value if construction_value is not None else root


def _normalize_table25_heat_flow_direction(direction_raw) -> str:
    raw = str(direction_raw).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "up": "upwards",
        "upward": "upwards",
        "upwards": "upwards",
        "vertical_up": "upwards",
        "vertical_upwards": "upwards",
        "horizontal": "horizontal",
        "sideways": "horizontal",
        "lateral": "horizontal",
        "wall": "horizontal",
        "down": "downwards",
        "downward": "downwards",
        "downwards": "downwards",
        "vertical_down": "downwards",
        "vertical_downwards": "downwards",
    }
    try:
        return aliases[raw]
    except KeyError as exc:
        raise ValueError(
            "heat_flow_direction must be one of 'upwards', 'horizontal', or 'downwards'."
        ) from exc


def _surface_internal_heat_flow_direction(surface: dict) -> str:
    if not isinstance(surface, dict):
        return "horizontal"

    for key in (
        "internal_heat_flow_direction",
        "heat_flow_direction",
        "table25_internal_heat_flow_direction",
    ):
        value = surface.get(key, None)
        if value is not None and str(value).strip() != "":
            return _normalize_table25_heat_flow_direction(value)

    if _surface_is_ground_contact(surface):
        return "downwards"

    tilt = _surface_tilt_for_internal_convection(surface)
    if tilt < 45.0:
        return "upwards"
    if tilt > 135.0:
        return "downwards"
    return "horizontal"


def _table25_internal_surface_coefficient(surface: dict) -> _SurfaceHeatTransferCoefficient:
    direction = _surface_internal_heat_flow_direction(surface)
    if direction == "upwards":
        return _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.internal_upwards
    if direction == "downwards":
        return _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.internal_downwards
    return _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.internal_horizontal


def _surface_heat_transfer_default_values(surface: dict) -> dict[str, float]:
    if _surface_is_adiabatic(surface):
        internal = _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.zero
    else:
        internal = _table25_internal_surface_coefficient(surface)

    if _surface_side_b_is_outdoor_air(surface):
        side_b = _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.external_outdoor_air
    elif _surface_side_b_is_internal(surface):
        side_b = internal
    else:
        # Ground-contact and adiabatic side B boundaries are handled by their
        # own boundary model; the outdoor-air h_e = 24.14 must not be applied.
        side_b = _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.zero

    return {
        "convective_heat_transfer_coefficient_internal": internal.convective,
        "radiative_heat_transfer_coefficient_internal": internal.radiative,
        "convective_heat_transfer_coefficient_external": side_b.convective,
        "radiative_heat_transfer_coefficient_external": side_b.radiative,
    }


def _surface_heat_transfer_default_value(surface: dict, key: str) -> float:
    return float(_surface_heat_transfer_default_values(surface)[key])


def _apply_surface_heat_transfer_defaults(surface: dict) -> None:
    defaults = _surface_heat_transfer_default_values(surface)
    for key in _HEAT_TRANSFER_COEFFICIENT_KEYS:
        if surface.get(key, None) is None:
            surface[key] = defaults[key]


def _ground_soil_conductivity(building_object, conductivity):
    if conductivity is None:
        construction = building_object.get("building_parameters", {}).get("construction", {})
        conductivity = construction.get("soil_conductivity_W_mK", 2.0)
    conductivity = float(conductivity)
    if not np.isfinite(conductivity) or conductivity <= 0:
        raise ValueError("Soil conductivity must be finite and positive [W/(m K)]")
    return conductivity


def _uniform_slab_resistances(building_object):
    """Material and air-to-slab resistances for a homogeneous ground floor.

    The ISO 52016 ground-surface U input ends at the outside of the slab.
    It includes the inside film but excludes the outside film and soil.
    """
    resistances = []
    for surface in building_object.get("building_surface", []):
        if _surface_is_adiabatic(surface) or surface.get("type") == "transparent":
            continue
        legacy_ground = not _surface_iso_type(surface) and _legacy_svf_zero_implies_ground_contact(surface)
        if not (_surface_is_ground_contact(surface) or legacy_ground):
            continue
        u_value = surface.get("u_value")
        if u_value is None:
            return None
        u_value = float(u_value)
        ground_surface = dict(surface, ISO52016_type_string="GR")
        _apply_surface_heat_transfer_defaults(ground_surface)
        h_inside = (ground_surface["convective_heat_transfer_coefficient_internal"]
                    + ground_surface["radiative_heat_transfer_coefficient_internal"])
        if not np.isfinite(u_value) or u_value <= 0:
            raise ValueError(f"Ground surface {surface.get('name', '')!r} requires a positive construction U-value")
        r_air_to_slab = 1.0 / u_value
        r_material = r_air_to_slab - (1.0 / h_inside if h_inside > 0 else 0.0)
        if r_material <= 0:
            raise ValueError(f"Ground surface {surface.get('name', '')!r} has no positive slab material resistance")
        resistances.append((r_material, r_air_to_slab))
    if not resistances or not np.allclose(resistances, resistances[0], rtol=1e-8, atol=1e-10):
        return None
    return resistances[0]


def _partition_side_b_coefficients(surface: dict) -> tuple:
    """``(h_c, h_r)`` of the face of an INTERNAL partition that looks into the adjacent zone.

    EN ISO 52016-1 treats a partition between two simulated zones as an internal surface on
    both sides (Table 25).  The ``*_external`` fields are NOT used for it (they belong to
    the outdoor or unconditioned-space boundary):

    * explicit ``convective_heat_transfer_coefficient_internal_b`` /
      ``radiative_heat_transfer_coefficient_internal_b`` when given;
    * vertical partition (horizontal heat flow): the internal coefficients of the surface,
      the same on both faces;
    * floor/ceiling: Table 25 for the reversed heat-flow direction - the slab is a ceiling
      for one zone and a floor for the other (upwards 5.0 / downwards 0.7 W/(m2K)).
    """
    defaults = _surface_heat_transfer_default_values(surface)
    h_ci = surface.get("convective_heat_transfer_coefficient_internal")
    h_ri = surface.get("radiative_heat_transfer_coefficient_internal")
    h_ci = float(defaults["convective_heat_transfer_coefficient_internal"] if h_ci is None else h_ci)
    h_ri = float(defaults["radiative_heat_transfer_coefficient_internal"] if h_ri is None else h_ri)
    h_cb = surface.get("convective_heat_transfer_coefficient_internal_b")
    h_rb = surface.get("radiative_heat_transfer_coefficient_internal_b")
    if h_cb is None:
        direction = _surface_internal_heat_flow_direction(surface)
        if direction == "upwards":
            h_cb = _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.internal_downwards.convective
        elif direction == "downwards":
            h_cb = _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.internal_upwards.convective
        else:
            h_cb = h_ci
    if h_rb is None:
        h_rb = h_ri
    return float(h_cb), float(h_rb)


def _normalize_internal_convection_model(model_raw) -> str:
    if model_raw is None:
        return "table"
    model = str(model_raw).strip().lower().replace("-", "_")
    aliases = {
        "default": "table",
        "tabella": "table",
        "fixed": "table",
        "constant": "table",
        "tarp_walton": "tarp",
        "walton": "tarp",
    }
    model = aliases.get(model, model)
    if model not in {"table", "tarp"}:
        raise ValueError("internal_convection_model must be 'table' or 'tarp'.")
    return model


def _resolve_internal_convection_model(building_object, model_override=None) -> str:
    if model_override is not None:
        return _normalize_internal_convection_model(model_override)

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in ("internal_convection_model", "h_ci_model", "convective_internal_model"):
            if sim_opt.get(key) is not None:
                return _normalize_internal_convection_model(sim_opt.get(key))
        bp = building_object.get("building_parameters", {}) or {}
        for key in ("internal_convection_model", "h_ci_model", "convective_internal_model"):
            if bp.get(key) is not None:
                return _normalize_internal_convection_model(bp.get(key))

    return "table"


ANGULAR_G_KEY = "solar_transmittance_angular"


def _angular_window_spec(surface):
    """Validated angle-dependent g-value of a window, or None.

    Optional window input (pybuildingenergy extension of ISO 52016-1 E.3,
    where F_w is one constant)::

        "solar_transmittance_angular": {
            "incidence_angles_deg": [0, 10, 20, ..., 90],
            "g_values": [...],      # total solar energy transmittance (SHGC) at each angle
            "g_diffuse": 0.670,     # hemispherical value, for diffuse and ground-reflected radiation
        }

    Returns ``(cos_table, ratio_table, ratio_diffuse)``: the g-values divided
    by the normal-incidence one (first entry, angle 0), with the cosines in
    increasing order for interpolation (linear in cos theta).
    """
    spec = surface.get(ANGULAR_G_KEY) if isinstance(surface, dict) else None
    if spec is None:
        return None
    name = surface.get("name", "")
    if not isinstance(spec, dict):
        raise ValueError(f"Window '{name}': {ANGULAR_G_KEY} must be a dict")
    try:
        angles = np.asarray(spec["incidence_angles_deg"], dtype=float)
        g_vals = np.asarray(spec["g_values"], dtype=float)
        g_dif = float(spec["g_diffuse"])
    except KeyError as exc:
        raise ValueError(f"Window '{name}': {ANGULAR_G_KEY} needs {exc.args[0]!r}") from None
    if angles.ndim != 1 or angles.size < 2 or angles.shape != g_vals.shape:
        raise ValueError(f"Window '{name}': {ANGULAR_G_KEY} needs at least two angles "
                         "and one g-value per angle")
    if angles[0] != 0.0 or np.any(np.diff(angles) <= 0.0) or angles[-1] > 90.0:
        raise ValueError(f"Window '{name}': {ANGULAR_G_KEY} angles must increase from 0 to at most 90 deg")
    if (not np.all(np.isfinite(g_vals)) or np.any(g_vals < 0.0) or np.any(g_vals > 1.0)
            or not 0.0 <= g_dif <= 1.0 or g_vals[0] <= 0.0):
        raise ValueError(f"Window '{name}': {ANGULAR_G_KEY} g-values must be in [0, 1], "
                         "with a positive value at normal incidence")
    if surface.get("solar_transmittance_correction_factor") is not None:
        raise ValueError(f"Window '{name}': give either {ANGULAR_G_KEY} or "
                         "solar_transmittance_correction_factor, not both")
    cos_tab = np.cos(np.radians(angles))[::-1]
    ratio_tab = (g_vals / g_vals[0])[::-1]
    return cos_tab, ratio_tab, g_dif / g_vals[0]


def _has_angular_windows(building_object) -> bool:
    if not isinstance(building_object, dict):
        return False
    return any(
        isinstance(s, dict) and s.get(ANGULAR_G_KEY) is not None
        for s in building_object.get("building_surface", []) or []
    )


def _angular_window_fw_series(surface, sim_df) -> np.ndarray:
    """Hourly F_w of a window with an angle-dependent g-value.

    F_w(t) = (r(theta_t) * I_dir(t) + r_dif * I_dif(t)) / (I_dir(t) + I_dif(t)),
    with r the g-value relative to normal incidence and I_dir, I_dif the
    ISO 52010-1 direct (with circumsolar) and diffuse (with ground-reflected)
    irradiance on the window orientation. Cached on ``sim_df.attrs``.
    """
    cos_tab, ratio_tab, ratio_dif = _angular_window_spec(surface)
    ori = surface.get("ISO52016_orientation_string")
    cache = sim_df.attrs.setdefault("_angular_window_fw", {})
    key = (surface.get("name", ""), ori, tuple(cos_tab), tuple(ratio_tab), ratio_dif)
    if key in cache:
        return cache[key]
    cols = (f"I_sol_dir_w_{ori}", f"I_sol_dif_{ori}", f"cos_inc_{ori}")
    missing = [c for c in cols if c not in sim_df.columns]
    if missing:
        raise ValueError(f"Window '{surface.get('name', '')}': {ANGULAR_G_KEY} needs the "
                         f"ISO 52010-1 columns {missing} in the weather frame")
    i_dir = np.clip(pd.to_numeric(sim_df[cols[0]], errors="coerce").to_numpy(float), 0.0, None)
    i_dif = np.clip(pd.to_numeric(sim_df[cols[1]], errors="coerce").to_numpy(float), 0.0, None)
    cos_inc = np.clip(pd.to_numeric(sim_df[cols[2]], errors="coerce").to_numpy(float), 0.0, 1.0)
    i_dir = np.nan_to_num(i_dir)
    i_dif = np.nan_to_num(i_dif)
    r_dir = np.interp(np.nan_to_num(cos_inc), cos_tab, ratio_tab)
    total = i_dir + i_dif
    fw = np.full(total.shape, ratio_dif, dtype=float)
    lit = total > 0.0
    fw[lit] = (r_dir[lit] * i_dir[lit] + ratio_dif * i_dif[lit]) / total[lit]
    cache[key] = fw
    return fw


def _surface_frame_area_fraction(surface, default: float = 0.25) -> float:
    """Frame area fraction F_fr of a window; ``default`` (ISO 52016-1 Table B.21) when not given."""
    if not isinstance(surface, dict):
        return default
    try:
        ffr = float(surface.get("frame_area_fraction", default))
    except (TypeError, ValueError):
        return default
    if not np.isfinite(ffr):
        return default
    return min(1.0, max(0.0, ffr))


def _surface_tilt_for_internal_convection(surface: dict) -> float:
    ori = surface.get("orientation", {}) if isinstance(surface, dict) else {}
    if isinstance(ori, dict):
        tilt = ori.get("tilt", None)
        if tilt is not None:
            try:
                return float(tilt)
            except Exception:
                pass

    ori_tag = str(surface.get("ISO52016_orientation_string", "")).upper() if isinstance(surface, dict) else ""
    if _surface_is_ground_contact(surface):
        return 180.0
    if ori_tag in {"NV", "EV", "SV", "WV", "NEV", "SEV", "SWV", "NWV"}:
        return 90.0
    if ori_tag in {"HF"}:
        return 180.0
    if ori_tag in {"HR"}:
        return 0.0
    if ori_tag == "HOR":
        return 0.0
    return 90.0


def _surface_tilt_for_external_radiation(surface: dict) -> float:
    return _surface_tilt_for_internal_convection(surface)


def _surface_roughness_index(surface: dict) -> int:
    """
    Convert roughness tag to EnergyPlus-like roughness index (1..6).
    1=VeryRough, 2=Rough, 3=MediumRough, 4=MediumSmooth, 5=Smooth, 6=VerySmooth.
    """
    if not isinstance(surface, dict):
        return 3
    tag = str(
        surface.get("roughness", surface.get("surface_roughness", "MediumRough"))
    ).strip().lower()
    table = {
        "veryrough": 1,
        "very_rough": 1,
        "rough": 2,
        "mediumrough": 3,
        "medium_rough": 3,
        "mediumsmooth": 4,
        "medium_smooth": 4,
        "smooth": 5,
        "verysmooth": 6,
        "very_smooth": 6,
    }
    return int(table.get(tag, 3))


_DOE2_COEFF = {
    1: (11.58, 5.894, 0.0),    # VeryRough
    2: (12.49, 4.065, 0.028),  # Rough
    3: (10.79, 4.192, 0.0),    # MediumRough
    4: (8.23, 4.0, -0.057),    # MediumSmooth
    5: (10.22, 3.1, 0.0),      # Smooth
    6: (8.23, 3.33, -0.036),   # VerySmooth
}

_BLAST_COEFF = {
    1: (5.15, 3.78, 0.0),
    2: (3.17, 3.78, 0.0),
    3: (2.19, 3.78, 0.0),
    4: (1.67, 3.78, 0.0),
    5: (1.52, 3.78, 0.0),
    6: (1.13, 3.78, 0.0),
}

_MOWITT_VERT = (0.84, 1.7)   # Ct, a
_MOWITT_HORIZ = (9.4, 2.0)   # Ct, a


def _natural_convection_external_w_m2k(dT_abs: float, tilt_deg: float) -> float:
    dT = max(0.0, float(dT_abs))
    if dT <= 1.0e-6:
        return 0.0
    tilt = float(tilt_deg)
    coeff = dT ** (1.0 / 3.0)
    if abs(tilt - 90.0) < 10.0:
        return 1.31 * coeff
    if tilt < 10.0:
        return 1.52 * coeff
    return 0.76 * coeff


def _normalize_external_convection_model(model_raw) -> str:
    if model_raw is None:
        return "table"
    model = str(model_raw).strip().lower().replace("-", "_")
    aliases = {
        "default": "table",
        "iso": "table",
        "fixed": "table",
        "constant": "table",
        "simple": "simplecombined",
        "simple_combined": "simplecombined",
        "doe_2": "doe2",
        "mo_witt": "mowitt",
    }
    model = aliases.get(model, model)
    if model not in {"table", "doe2", "mowitt", "blast", "simplecombined"}:
        raise ValueError(
            "external_convection_model must be one of: "
            "'table', 'doe2', 'mowitt', 'blast', 'simplecombined'."
        )
    return model


def _resolve_external_convection_model(building_object, model_override=None) -> str:
    if model_override is not None:
        return _normalize_external_convection_model(model_override)

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in (
            "external_convection_model",
            "h_ce_model",
            "convective_external_model",
            "external_convection_algorithm",
        ):
            if sim_opt.get(key) is not None:
                return _normalize_external_convection_model(sim_opt.get(key))
        bp = building_object.get("building_parameters", {}) or {}
        for key in (
            "external_convection_model",
            "h_ce_model",
            "convective_external_model",
            "external_convection_algorithm",
        ):
            if bp.get(key) is not None:
                return _normalize_external_convection_model(bp.get(key))

    return "table"


def _resolve_external_convection_h_min(building_object, h_min_override=None) -> float:
    if h_min_override is not None:
        try:
            return max(0.1, float(h_min_override))
        except Exception:
            return 2.0

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in ("external_convection_h_min", "h_ce_min"):
            if sim_opt.get(key) is not None:
                try:
                    return max(0.1, float(sim_opt.get(key)))
                except Exception:
                    pass
        bp = building_object.get("building_parameters", {}) or {}
        for key in ("external_convection_h_min", "h_ce_min"):
            if bp.get(key) is not None:
                try:
                    return max(0.1, float(bp.get(key)))
                except Exception:
                    pass
    return 2.0


def _dynamic_external_convection_h(
    surface: dict,
    T_surf_C: float,
    T_air_C: float,
    u_wind_ms: float,
    model: str,
    h_min: float = 2.0,
    fallback_h_ce: float = _TABLE25_SURFACE_HEAT_TRANSFER_DEFAULTS.external_outdoor_air.convective,
) -> float:
    model_n = _normalize_external_convection_model(model)
    h_fallback = max(0.0, float(fallback_h_ce))
    if model_n == "table":
        return h_fallback

    u = max(0.0, float(u_wind_ms))
    dT = abs(float(T_air_C) - float(T_surf_C))
    tilt = _surface_tilt_for_external_radiation(surface)
    h = np.nan

    try:
        if model_n == "doe2":
            ri = _surface_roughness_index(surface)
            D, E, F = _DOE2_COEFF.get(ri, _DOE2_COEFF[3])
            h_forced = D + E * u + F * u ** 2
            h_nat = _natural_convection_external_w_m2k(dT, tilt)
            h = max(h_forced, h_nat)
        elif model_n == "mowitt":
            if abs(float(tilt) - 90.0) < 30.0:
                Ct, a = _MOWITT_VERT
            else:
                Ct, a = _MOWITT_HORIZ
            h_nat_sq = (Ct * dT ** (1.0 / 3.0)) ** 2 if dT > 1.0e-6 else 0.0
            h_forced_sq = (a * u ** 0.89) ** 2
            h = np.sqrt(h_nat_sq + h_forced_sq)
        elif model_n == "blast":
            ri = _surface_roughness_index(surface)
            W1, W2, _ = _BLAST_COEFF.get(ri, _BLAST_COEFF[3])
            h_forced = W1 + W2 * u
            if float(tilt) < 10.0 and dT > 1.0e-6:
                denom = 7.238 - abs(np.cos(np.radians(float(tilt))))
                h_nat = 9.482 * (dT ** (1.0 / 3.0)) / max(0.5, denom)
            else:
                h_nat = _natural_convection_external_w_m2k(dT, tilt)
            h = h_forced + h_nat
        elif model_n == "simplecombined":
            h = 4.0 + 4.0 * u
    except Exception:
        h = np.nan

    if not np.isfinite(h):
        h = h_fallback
    return max(float(h_min), float(h))


def _normalize_external_radiation_model(model_raw) -> str:
    if model_raw is None:
        return "table"
    model = str(model_raw).strip().lower().replace("-", "_")
    aliases = {
        "default": "table",
        "iso": "table",
        "fixed": "table",
        "constant": "table",
        "dynamic_h_re": "dynamic",
        "h_re_dynamic": "dynamic",
    }
    model = aliases.get(model, model)
    if model not in {"table", "dynamic"}:
        raise ValueError("external_radiation_model must be 'table' or 'dynamic'.")
    return model


def _resolve_external_radiation_model(building_object, model_override=None) -> str:
    if model_override is not None:
        return _normalize_external_radiation_model(model_override)

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in ("external_radiation_model", "h_re_model", "radiative_external_model"):
            if sim_opt.get(key) is not None:
                return _normalize_external_radiation_model(sim_opt.get(key))
        bp = building_object.get("building_parameters", {}) or {}
        for key in ("external_radiation_model", "h_re_model", "radiative_external_model"):
            if bp.get(key) is not None:
                return _normalize_external_radiation_model(bp.get(key))

    return "table"


def _normalize_sky_temperature_model(model_raw) -> str:
    if model_raw is None:
        return "berdahl_fromberg"
    model = str(model_raw).strip().lower().replace("-", "_")
    aliases = {
        "default": "berdahl_fromberg",
        "berdahl": "berdahl_fromberg",
        "fromberg": "berdahl_fromberg",
        "bf": "berdahl_fromberg",
        "epw": "epw_ir",
        "ir": "epw_ir",
        "infrared": "epw_ir",
    }
    model = aliases.get(model, model)
    if model not in {"berdahl_fromberg", "swinbank", "epw_ir"}:
        raise ValueError("sky_temperature_model must be 'berdahl_fromberg', 'swinbank', or 'epw_ir'.")
    return model


def _resolve_sky_temperature_model(building_object, model_override=None) -> str:
    if model_override is not None:
        return _normalize_sky_temperature_model(model_override)

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in ("sky_temperature_model", "t_sky_model"):
            if sim_opt.get(key) is not None:
                return _normalize_sky_temperature_model(sim_opt.get(key))
        bp = building_object.get("building_parameters", {}) or {}
        for key in ("sky_temperature_model", "t_sky_model"):
            if bp.get(key) is not None:
                return _normalize_sky_temperature_model(bp.get(key))

    return "berdahl_fromberg"


def _resolve_default_external_emissivity(building_object, epsilon_override=None) -> float:
    if epsilon_override is not None:
        try:
            return float(np.clip(float(epsilon_override), 0.01, 1.0))
        except Exception:
            return 0.9

    if isinstance(building_object, dict):
        sim_opt = _get_simulation_options(building_object)
        for key in ("external_emissivity_default", "surface_emissivity_external_default"):
            if sim_opt.get(key) is not None:
                try:
                    return float(np.clip(float(sim_opt.get(key)), 0.01, 1.0))
                except Exception:
                    pass
        bp = building_object.get("building_parameters", {}) or {}
        for key in ("external_emissivity_default", "surface_emissivity_external_default"):
            if bp.get(key) is not None:
                try:
                    return float(np.clip(float(bp.get(key)), 0.01, 1.0))
                except Exception:
                    pass

    return 0.9


def _surface_external_emissivity(surface: dict, epsilon_default: float = 0.9) -> float:
    if isinstance(surface, dict):
        for key in ("external_emissivity", "emissivity_external", "epsilon_external", "epsilon"):
            if surface.get(key) is not None:
                try:
                    return float(np.clip(float(surface.get(key)), 0.01, 1.0))
                except Exception:
                    pass
    return float(np.clip(float(epsilon_default), 0.01, 1.0))


def _dewpoint_from_t_rh(T_air_C, RH_pct):
    T = np.asarray(T_air_C, dtype=float)
    RH = np.asarray(RH_pct, dtype=float)
    RH = np.clip(RH, 1.0e-3, 100.0)
    a = 17.625
    b = 243.04
    gamma = np.log(RH / 100.0) + (a * T) / (b + T)
    return (b * gamma) / (a - gamma)


def _sky_temperature_from_weather(
    sim_df: pd.DataFrame,
    tstep: int,
    sky_temperature_model: str,
) -> float:
    T_air = float(pd.to_numeric(sim_df["T2m"], errors="coerce").iloc[tstep])
    if not np.isfinite(T_air):
        T_air = 0.0

    model = _normalize_sky_temperature_model(sky_temperature_model)
    if model == "epw_ir":
        if "IR(h)" in sim_df.columns:
            ir_h = float(pd.to_numeric(sim_df["IR(h)"], errors="coerce").iloc[tstep])
            if np.isfinite(ir_h) and ir_h > 0.0:
                return float(np.power(ir_h / SIGMA, 0.25) - 273.15)
        model = "berdahl_fromberg"

    if model == "swinbank":
        return float(T_sky_swinbank(T_air))

    # Berdahl-Fromberg fallback.
    dew_cols = ("Tdew", "T_dew", "T_dew_C", "dew_point", "temp_dew")
    T_dew = np.nan
    for c in dew_cols:
        if c in sim_df.columns:
            T_dew = float(pd.to_numeric(sim_df[c], errors="coerce").iloc[tstep])
            break
    if not np.isfinite(T_dew):
        if "RH" in sim_df.columns:
            RH = float(pd.to_numeric(sim_df["RH"], errors="coerce").iloc[tstep])
            if not np.isfinite(RH):
                RH = 70.0
            T_dew = float(_dewpoint_from_t_rh(T_air, RH))
        else:
            T_dew = T_air - 10.0
    return float(T_sky_berdahl_fromberg(T_air, T_dew))


def _dynamic_external_radiative_h_and_ref(
    surface: dict,
    T_surf_C: float,
    T_sky_C: float,
    T_air_C: float,
    epsilon: float = 0.9,
    T_gnd_C: float | None = None,
) -> tuple[float, float]:
    if T_gnd_C is None:
        T_gnd_C = T_air_C
    tilt = _surface_tilt_for_external_radiation(surface)
    tilt_r = np.radians(float(tilt))
    F_sky = (1.0 + np.cos(tilt_r)) / 2.0
    F_gnd = (1.0 - np.cos(tilt_r)) / 2.0
    h_sky = float(h_re_sky(T_surf_C, T_sky_C, epsilon))
    h_gnd = float(h_re_sky(T_surf_C, T_gnd_C, epsilon))
    h_re_eq = max(0.0, F_sky * h_sky + F_gnd * h_gnd)
    if h_re_eq <= 0.0:
        return 0.0, float(T_air_C)
    T_ref = (F_sky * h_sky * float(T_sky_C) + F_gnd * h_gnd * float(T_gnd_C)) / h_re_eq
    return float(h_re_eq), float(T_ref)


def _internal_h_ci_value(
    surface: dict,
    model: str,
    t_air_c: float,
    t_surf_c: float,
    fallback_h_ci: float,
) -> float:
    h_table = max(0.0, float(fallback_h_ci))
    if model != "tarp":
        return h_table
    try:
        tilt = _surface_tilt_for_internal_convection(surface)
        return float(h_ci_tarp(t_air_c, t_surf_c, tilt))
    except Exception:
        return h_table

# ===============================================================================================
#                                       MODULES SIMULATIONS
# ===============================================================================================

#                                       ISO 52010
# ===============================================================================================


class ISO52010:
    solar_constant = 1370  # [W/m2]
    K_eps = 1.104  # [rad^-3]
    Perez_coefficients_matrix = np.array(
        [
            [1.065, -0.008, 0.588, -0.062, -0.060, 0.072, -0.022],
            [1.230, 0.130, 0.683, -0.151, -0.019, 0.066, -0.029],
            [1.500, 0.330, 0.487, -0.221, 0.055, -0.064, -0.026],
            [1.950, 0.568, 0.187, -0.295, 0.109, -0.152, -0.014],
            [2.800, 0.873, -0.392, -0.362, 0.226, -0.462, 0.001],
            [4.500, 1.132, -1.237, -0.412, 0.288, -0.823, 0.056],
            [6.200, 1.060, -1.600, -0.359, 0.264, -1.127, 0.131],
            [99999, 0.678, -0.327, -0.250, 0.156, -1.377, 0.251],
        ]
    )  # # Values for clearness index and brightness coefficients as function of clearness parameter

    def __init__(self):
        pass

    # GET DATA FROM PVGIS
    @classmethod
    def get_tmy_data_pvgis(cls, building_object) -> WeatherDataResult:
        from timezonefinder import TimezoneFinder  # lazy: avoids ~0.7s cold import
        """
        Get Weather data from pvgis API

        :param building_object: Building object create according to the method ``Building``or ``Buildings_from_dictionary``.

        :return:
            * *elevation*: altitude of specifici location (type: **float**)
            * *weather_data*: dataframe with wetaher parameters (e.g. outdoor temperature, outdoor relative humidity, etc.) (type: **pd.DataFrame**)
            * *utc_offset*: refers to the difference in time between Coordinated Universal Time (UTC) and the local time of a specific location (type: **int**)
            * *latitude*: latitude of the building place (type: **float**)
            * *longitude*: longitude of the building place (type: **float**)

        .. note::
            In case only weather data is desired, the ``building_object`` can only have the **latitude** and **longitude** parameters.

        """
        from timezonefinder import TimezoneFinder  # lazy: avoids ~0.7s cold import

        # Connection to PVGIS API to get weather data
        if isinstance(building_object, dict):
            latitude = building_object["building"]["latitude"]
            longitude = building_object["building"]["longitude"]
        else:
            latitude = building_object.__getattribute__("latitude")
            longitude = building_object.__getattribute__("longitude")
        url = f"https://re.jrc.ec.europa.eu/api/tmy?lat={latitude}&lon={longitude}&outputformat=json&browser=1"
        response = requests.request("GET", url, allow_redirects=True)
        data = response.json()
        df_weather = pd.DataFrame(data["outputs"]["tmy_hourly"])

        # Time data into UTC
        df_weather["time(UTC)"] = [
            dt.datetime.strptime(x, "%Y%m%d:%H%M") for x in df_weather["time(UTC)"]
        ]

        # Change year to 2019 before sorting by date, because the months in the tmy file are stitched together from different years
        df_weather["time(UTC)"] = df_weather["time(UTC)"].apply(
            lambda x: x.replace(year=2019)
        )

        # Order data in date ascending order
        df_weather = df_weather.sort_values(by="time(UTC)")
        df_weather.index = df_weather["time(UTC)"]
        del df_weather["time(UTC)"]

        # Elevation is not needed for the energy demand calculation, only for the PV optimization
        loc_elevation = data["inputs"]["location"]["elevation"]
        latitude_ = data["inputs"]["location"]["latitude"]
        longitude_ = data["inputs"]["location"]["longitude"]
        # TIMEZONE FINDER
        tf = TimezoneFinder()
        utcoffset_in_hours = int(
            timezone(tf.timezone_at(lng=longitude, lat=latitude))
            .localize(df_weather.index[0])
            .utcoffset()
            .total_seconds()
            / 3600.0
        )

        return WeatherDataResult(
            elevation=loc_elevation,
            weather_data=df_weather,
            utc_offset=utcoffset_in_hours,
            latitude=latitude_,
            longitude=longitude_,
        )

    @classmethod
    def get_tmy_data_climatedataforbuildings(
        cls,
        building_object,
        dataset="EU",
        period="1991-2020",
        data_type="tmy",
        out_dir=None,
        in_memory=True, 
    ):
        """
        Get Weather data from climatedataforbuildings.eu and save to an EPW file.

        :param building_object: Building object create according to the method ``Building``or ``Buildings_from_dictionary``.
        :param dataset: dataset to use ("EU" or "NO").
        :param period: reference period ("1991-2020" or "2006-2020").
        :param data_type: data type to use (only "tmy" supported).
        :param out_dir: output directory for the downloaded EPW file.
        :param in_memory: if True, return an in-memory EPW buffer instead of saving to disk. True tends to be faster. 
        :param user_agent: custom User-Agent header for requests.

        :return: path of the downloaded EPW file or an in-memory buffer (type: **Path** or **io.BytesIO**)
        """
        # Extract latitude and longitude from building object
        if isinstance(building_object, dict):
            latitude = building_object["building"]["latitude"]
            longitude = building_object["building"]["longitude"]
        else:
            latitude = building_object.__getattribute__("latitude")
            longitude = building_object.__getattribute__("longitude")

        dataset = str(dataset).upper()
        data_type = str(data_type).lower()
        period = str(period)
        # Validate inputs
        valid_types = {"tmy"}
        valid_datasets = {"EU", "NO"}
        valid_periods = {"1991-2020", "2006-2020"}
        
        if data_type not in valid_types:
            raise ValueError("type must be tmy")
        if dataset not in valid_datasets:
            raise ValueError("dataset must be EU or NO")
        if period not in valid_periods:
            raise ValueError("period must be 1991-2020 or 2006-2020")

        # Set User-Agent header
        user_agent = f"pybuildingenergy"
        headers = {"User-Agent": user_agent}
        # Haversine formula to calculate distance between two lat/lon points
        def _haversine_km(lat1, lon1, lat2, lon2):
            radius_km = 6371
            to_rad = math.radians
            dlat = to_rad(lat2 - lat1)
            dlon = to_rad(lon2 - lon1)
            a = (
                math.sin(dlat / 2) ** 2
                + math.cos(to_rad(lat1))
                * math.cos(to_rad(lat2))
                * math.sin(dlon / 2) ** 2
            )
            return 2 * radius_km * math.asin(math.sqrt(a))
        # Fetch index file for locations
        index_url = f"https://www.climatedataforbuildings.eu/api/{data_type}-{dataset.lower()}.json"
        response = requests.get(index_url, headers=headers, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to fetch index file from {index_url}: HTTP Error {response.status_code}"
            )
        points = response.json()
        # Find closest point
        best = None
        best_dist = float("inf")
        for point in points:
            dist = _haversine_km(latitude, longitude, point["lat"], point["lon"])
            if dist < best_dist:
                best_dist = dist
                best = point

        if best is None:
            raise RuntimeError(f"No points returned by {index_url}")
        # Download EPW file for closest point
        file_path = best["files"].get(period)
        if not file_path:
            raise RuntimeError(f"No file available for period {period} in {index_url}")

        epw_url = f"https://www.climatedataforbuildings.eu/FA{data_type.upper()}/{file_path}"
        response = requests.get(epw_url, headers=headers, stream=True, timeout=60)
        # Save to disk or return in-memory buffer
        try:
            response.raise_for_status()
            # Return in-memory buffer
            if in_memory:
                # EPW is a text format; provide a text buffer
                return io.StringIO(response.content.decode(errors="ignore"))
            # Save to disk
            if out_dir is None:
                out_dir = Path.home() / "Downloads"
            else:
                out_dir = Path(out_dir)
            # Create output directory if it doesn't exist
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / Path(file_path).name
            # Write to file with permission error handling
            try:
                # Write to specified output directory
                with out_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            handle.write(chunk)
            except PermissionError: # Fallback to temp directory
                out_dir = Path(tempfile.gettempdir()) / "pybuildingenergy"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / Path(file_path).name
                with out_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            handle.write(chunk)
        finally: # Ensure response is closed
            response.close()

        return out_path

    # GET WEATHER DATA FROM .epw FILE
    @classmethod
    def get_tmy_data_epw(cls, path_weather_file):
        from pvlib.iotools import epw  # lazy: avoids ~1.9s cold import
        """
        Get Wetaher data from epw file

        :param path_weather_file: path of the .epw weather file or an in-memory buffer.

        :return:
            * *elevation*: altitude of specifici location (type: **float**)
            * *weather_data*: dataframe with wetaher parameters (e.g. outdoor temperature, outdoor relative humidity, etc.) (type: **pd.DataFrame**)
            * *utc_offset*: refers to the difference in time between Coordinated Universal Time (UTC) and the local time of a specific location (type: **int**)
            * *latitude*: latitude of the building place (type: **float**)
            * *longitude*: longitude of the building place (type: **float**)
        """
        from pvlib.iotools import epw  # lazy: avoids ~1.9s cold import

        # Read EPW file
        if isinstance(path_weather_file, (bytes, bytearray)):
            path_weather_file = io.StringIO(
                bytes(path_weather_file).decode(errors="ignore")
            )
        elif isinstance(path_weather_file, io.BytesIO):
            path_weather_file.seek(0)
            path_weather_file = io.StringIO(
                path_weather_file.read().decode(errors="ignore")
            )
        weather_data = epw.read_epw(path_weather_file)

        # Weather data filter in a format to be used by ISO52016 in a csv
        df_weather_time_series = weather_data[0]
        tmy_weather_data = df_weather_time_series.loc[
            :,
            [
                "temp_air",
                "relative_humidity",
                "ghi",
                "dni",
                "dhi",
                "ghi_infrared",
                "wind_speed",
                "wind_direction",
                "atmospheric_pressure",
            ],
        ]
        tmy_weather_data.index.name = "time(UTC)"

        # Convert DatetimeIndex to the desired format
        tmy_weather_data.index = df_weather_time_series.index.tz_convert(
            None
        )  # Remove timezone information
        tmy_weather_data.index = df_weather_time_series.index.strftime(
            "%Y-%m-%d %H:%M:%S"
        )  # Format datetime index
        tmy_weather_data.index = pd.DatetimeIndex(tmy_weather_data.index)
        #
        tmy_weather_data.columns = [
            "T2m",
            "RH",
            "G(h)",
            "Gb(n)",
            "Gd(h)",
            "IR(h)",
            "WS10m",
            "WD10m",
            "SP",
        ]

        #
        location_info = weather_data[1]
        elevation = location_info["altitude"]
        utcoffset_in_hours = int(location_info["TZ"])
        latitude_ = location_info["latitude"]
        longitude_ = location_info["longitude"]

        return WeatherDataResult(
            elevation=elevation,
            weather_data=tmy_weather_data,
            utc_offset=utcoffset_in_hours,
            latitude=latitude_,
            longitude=longitude_,
        )

    @staticmethod
    def _overhang_properties_of_window(window):
        """``overhang_properties`` of a window (depth D of the overhang, ISO 52016-1 F.3.3.1).

        The misspelled key ``overhang_proprieties`` used by older example files is accepted with a
        warning (it was silently ignored, which switched the overhang off).  A window declared with an
        overhang but without depth is reported: without depth the overhang casts no shadow.
        """
        props = window.get("overhang_properties")
        if props is None and window.get("overhang_proprieties") is not None:
            warnings.warn(
                f"Window '{window.get('name', '')}': 'overhang_proprieties' is a misspelling of "
                "'overhang_properties' and is accepted for now; rename the key.",
                UserWarning, stacklevel=3,
            )
            props = window.get("overhang_proprieties")
        props = props if isinstance(props, dict) else {}
        types = window.get("shading_type") or []
        types = {str(t).lower() for t in ([types] if isinstance(types, str) else types)}
        if types & {"horizontal_overhang", "vertical_overhang"} and props.get("width_of_horizontal_overhangs") is None:
            warnings.warn(
                f"Window '{window.get('name', '')}': shading_type declares an overhang but "
                "overhang_properties.width_of_horizontal_overhangs (depth D) is missing: no overhang shadow is calculated.",
                UserWarning, stacklevel=3,
            )
        return props

    @classmethod
    def Shading_reduction_factor_window(
        cls,
        solar_altitude_angle,
        solar_azimuth_angle,
        I_dir_tot,
        I_dif_tot,
        calendar,
        n_timesteps,
        orientation,
        building_object,
        I_ref_tot=None,
    ):
        """
        Calculates the shading reduction factor for each window.

        Annex F Method 1 (default) shades the direct radiation only.  Method 2
        (``building_parameters["annex_f_shading_method"] = 2``, needs
        ``I_ref_tot``, the ground-reflected part of ``I_dif_tot``) also reduces the
        diffuse and reflected radiation (ISO/TR 52016-2:2017, F.6.3).
        Returns a Shading_Reduction_factor_window object, or None if not applicable.
        """

        orientation = str(orientation).upper() if orientation is not None else None

        # 1) Trivial / invalid cases
        if orientation is None:
            # No orientation specified: either returns None, or you may decide to iterate over all of them.
            return None

        if orientation == "HOR":
            # Horizontal: no vertical window to calculate
            return None

        # 2) Use the project-wide geographical azimuth convention:
        #    N=0, E=90, S=180, W=270 (45 deg grid: cardinals + intermediates)
        #    (solar_azimuth_angle from ISO52010 is converted below)
        orientation_lookup = {
            "NV": 0.0,
            "NEV": 45.0,
            "EV": 90.0,
            "SEV": 135.0,
            "SV": 180.0,
            "SWV": 225.0,
            "WV": 270.0,
            "NWV": 315.0,
        }
        if orientation not in orientation_lookup:
            raise ValueError(f"Unknown orientation '{orientation}' passed to shading calculation.")

        orientation_angle = float(orientation_lookup[orientation])

        # 3) Transparent window filter by orientation label (9 buckets: HOR +
        #    the 8 directions above). This keeps filtering independent from
        #    the azimuth convention used for gamma in shading_reduction_factor.
        def _surface_orientation_label(surface):
            ori_tag = str(surface.get("ISO52016_orientation_string", "")).upper()
            if ori_tag in {"HOR"} | set(_ORIENTATION_LABELS_8):
                return ori_tag

            ori = surface.get("orientation", {}) or {}
            az = ori.get("azimuth", None)
            tilt = ori.get("tilt", None)
            try:
                az_f = float(az) % 360.0
                tilt_f = float(tilt)
            except (TypeError, ValueError):
                return None

            return _classify_surface_orientation(az_f, tilt_f, fallback_vertical_label="SV")

        def _matches_orientation(surface):
            return _surface_orientation_label(surface) == orientation

        filtered_windows = [
            s for s in building_object.get("building_surface", [])
            if s.get("type") == "transparent" and _matches_orientation(s)
        ]
        if not filtered_windows:
            return None

        method = int(((building_object.get("building_parameters") or {}).get("annex_f_shading_method", 1)) or 1)
        if method not in (1, 2):
            raise ValueError("annex_f_shading_method must be 1 or 2")
        if method == 2 and I_ref_tot is None:
            raise ValueError("Annex F Method 2 needs the ground-reflected irradiance I_ref_tot")

        # 4) Calculate factors for each window
        F_sh_dir_df = pd.DataFrame(index=calendar.index)

        for window in filtered_windows:
            F_sh_dir_k_ts_hour = pd.Series(np.zeros(n_timesteps), index=calendar.index, dtype=float)
            h_k_sun_t_hour     = pd.Series(np.zeros(n_timesteps), index=calendar.index, dtype=float)
            overhang_properties = cls._overhang_properties_of_window(window)

            for i in range(n_timesteps):
                # Protect from NaN in angle values
                alpha_deg = float(np.degrees(solar_altitude_angle.iloc[i])) if pd.notna(solar_altitude_angle.iloc[i]) else 0.0
                # solar_azimuth_angle is produced by ISO52010 in ISO convention
                # (S=0, E=+90, W=-90). Convert to geographical (N=0, E=90, S=180, W=270).
                if pd.notna(solar_azimuth_angle.iloc[i]):
                    phi_iso_deg = float(np.degrees(solar_azimuth_angle.iloc[i]))
                    phi_deg = (180.0 - phi_iso_deg) % 360.0
                else:
                    phi_deg = 0.0

                F_sh_dir_k_t = shading_reduction_factor(
                    alpha_sol_t=alpha_deg,
                    phi_sol_t=phi_deg,
                    beta_k_t=90,
                    gamma_k_t=orientation_angle,
                    D_k_ovh_q=overhang_properties.get("width_of_horizontal_overhangs"),
                    L_k_ovh_q=window.get("width_or_distance_of_shading_elements"),
                    elements_shading_type=window.get("shading_type"),
                    H_k=window.get("height"),
                    W_k=window.get("width"),
                    annex_f_shading_objects=window.get(
                        "annex_f_shading_objects",
                        window.get("shading_objects", window.get("skyline_segments")),
                    ),
                    side_fins=window.get("side_fins"),
                )

                # F_sh_dir_k_t = (direct-beam factor, sunlit height).
                # Annex F Method 1 converts that direct factor to the combined
                # obstacle factor used with total irradiance: diffuse remains
                # unaffected while direct irradiance is reduced.
                direct_shading_factor = F_sh_dir_k_t[0] if F_sh_dir_k_t is not None else 0.0
                direct_shading_factor = float(np.clip(direct_shading_factor, 0.0, 1.0)) if np.isfinite(direct_shading_factor) else 0.0
                I_dir = float(I_dir_tot.iloc[i]) if pd.notna(I_dir_tot.iloc[i]) else 0.0
                I_dif = float(I_dif_tot.iloc[i]) if pd.notna(I_dif_tot.iloc[i]) else 0.0
                I_dir = max(0.0, I_dir)
                I_dif = max(0.0, I_dif)
                denom = I_dir + I_dif
                if denom <= 0.0:
                    F_sh_obst_k_t = 1.0
                else:
                    if method == 2:
                        # ISO/TR 52016-2 F.6.3: sky/horizon-diffuse and reflected
                        # radiation have their own reduction factors; the
                        # circumsolar part follows the direct one (already in I_dir).
                        I_ref = min(I_dif, max(0.0, float(I_ref_tot.iloc[i]) if pd.notna(I_ref_tot.iloc[i]) else 0.0))
                        types = window.get("shading_type") or []
                        types = {str(t).lower() for t in ([types] if isinstance(types, str) else types)}
                        F_dif, F_ref = diffuse_shading_reduction_factors(
                            beta_k_t=90,
                            H_k=window.get("height"),
                            W_k=window.get("width"),
                            D_k_ovh_q=overhang_properties.get("width_of_horizontal_overhangs"),
                            L_k_ovh_q=window.get("width_or_distance_of_shading_elements"),
                            side_fins=window.get("side_fins"),
                            obstruction_angle_deg=window.get("skyline_elevation_deg", 0.0),
                            has_overhang=bool(types & {"horizontal_overhang", "vertical_overhang"}),
                        )
                        shaded = direct_shading_factor * I_dir + F_dif * (I_dif - I_ref) + F_ref * I_ref
                    else:
                        shaded = direct_shading_factor * I_dir + I_dif
                    F_sh_obst_k_t = float(np.clip(shaded / denom, 0.0, 1.0))

                    try:
                        solar_shading_transmittance = float(
                            window.get(
                                "solar_shading_transmittance",
                                window.get("shading_transmittance", 1.0),
                            )
                        )
                    except (TypeError, ValueError):
                        solar_shading_transmittance = 1.0
                    if not np.isfinite(solar_shading_transmittance):
                        solar_shading_transmittance = 1.0
                    solar_shading_transmittance = float(
                        np.clip(solar_shading_transmittance, 0.0, 1.0)
                    )

                    activation_threshold = window.get(
                        "solar_shading_activation_irradiance_W_m2"
                    )
                    try:
                        activation_threshold = float(activation_threshold)
                    except (TypeError, ValueError):
                        activation_threshold = None
                    if (
                        activation_threshold is not None
                        and np.isfinite(activation_threshold)
                        and denom < max(0.0, activation_threshold)
                    ):
                        solar_shading_transmittance = 1.0

                    F_sh_obst_k_t = float(
                        np.clip(F_sh_obst_k_t * solar_shading_transmittance, 0.0, 1.0)
                    )

                F_sh_dir_k_ts_hour.iat[i] = F_sh_obst_k_t
                h_k_sun_t_hour.iat[i]     = (
                    F_sh_dir_k_t[1] if F_sh_dir_k_t is not None and I_dir > 0.0 else 0.0
                )

            name = window.get('name', 'unknown')
            F_sh_dir_df[f"W_{name}"]     = F_sh_dir_k_ts_hour
            F_sh_dir_df[f"H_sun_{name}"] = h_k_sun_t_hour

        return Shading_Reduction_factor_window(shading_reduction_factor_window=F_sh_dir_df)



    # @classmethod
    # def Shading_reduction_factor_window(
    #     cls,
    #     solar_altitude_angle,
    #     solar_azimuth_angle,
    #     I_dir_tot,
    #     I_dif_tot,
    #     calendar,
    #     n_timesteps,
    #     orientation,
    #     building_object
    # ) -> pd.DataFrame:
    #     """
    #     Calculate the shading reduction factor for each window.
    #     :param solar_altitude_angle: Solar altitude angle
    #     :param solar_azimuth_angle: Solar azimuth angle
    #     :param I_dir_tot: Direct solar radiation
    #     :param I_dif_tot: Diffuse solar radiation
    #     :param calendar: Calendar
    #     :param n_timesteps: Number of timesteps
    #     :param orientation: Orientation of the window
    #     :param building_object: Building object

    #     :return: Shading reduction factor for each window
    #     """
    #     orientation_df  =pd.DataFrame({
    #         "name": ['NV', 'SV', 'EV', 'WV'],
    #         "angle": [0,180,90,270]
    #     })
    #     try:
    #         # Extract data from trasparent surfaces 
    #         orientation_angle = orientation_df.loc[orientation_df['name'] == orientation,'angle'].values[0]
    #         filtered_windows = [
    #             s for s in building_object.get("building_surface", [])
    #             if s.get("type") == "transparent"
    #             and s.get("orientation", {}).get("azimuth") == orientation_angle
    #         ]
    #         F_sh_dir_df = pd.DataFrame(index=calendar.index)
    #         for window in filtered_windows:
    #             # orientation_angle = orientation_df.loc[orientation_df['name'] == orientation_w,'angle'].values[0]
    #             F_sh_dir_k_ts_hour = pd.Series(np.zeros(n_timesteps), index=calendar.index)
    #             h_k_sun_t_hour = pd.Series(np.zeros(n_timesteps), index=calendar.index)                    
    #             for i in range(n_timesteps):
    #                 F_sh_dir_k_t = shading_reduction_factor(
    #                     alpha_sol_t=np.degrees(solar_altitude_angle.iloc[i]),
    #                     phi_sol_t=np.degrees(solar_azimuth_angle.iloc[i]),
    #                     beta_k_t=90,
    #                     gamma_k_t=orientation_angle,
    #                     D_k_ovh_q=window.get("overhang_properties", {}).get("width_of_horizontal_overhangs"),
    #                     L_k_ovh_q=window.get("width_or_distance_of_shading_elements"),
    #                     elements_shading_type=window.get("shading_type"),
    #                     H_k=window.get("height"),
    #                     W_k=window.get("width")
    #                 )
    #                 if F_sh_dir_k_t[0] > 0:
    #                     if (I_dir_tot.iloc[i] + I_dif_tot.iloc[i]) == 0:
    #                         F_sh_obst_k_t = 0
    #                     else:       
    #                         F_sh_obst_k_t = (F_sh_dir_k_t[0] * I_dir_tot.iloc[i] + I_dif_tot.iloc[i]) / (I_dir_tot.iloc[i] + I_dif_tot.iloc[i])
    #                         # F_sh_obst_k_t = (F_sh_dir_k_t[0] * I_dir_tot[i] + I_dif_tot[i]) / (I_dir_tot[i] + I_dif_tot[i])
    #                 else:
    #                     F_sh_obst_k_t = 0
    #                 F_sh_dir_k_ts_hour.iloc[i] = F_sh_obst_k_t
    #                 h_k_sun_t_hour.iloc[i] = F_sh_dir_k_t[1]
    #             F_sh_dir_df[f"W_{window.get('name')}"] = F_sh_dir_k_ts_hour
    #             F_sh_dir_df[f"H_sun_{window.get('name')}"] = h_k_sun_t_hour
    #         return Shading_Reduction_factor_window(shading_reduction_factor_window=F_sh_dir_df)
    #     except:
    #         pass

 

    @classmethod
    def Solar_irradiance_calculation(
        cls,
        latitude_deg,
        longitude_deg,
        timezone,
        beta_ic_deg,
        gamma_ic_deg,
        DHI,
        DNI,
        ground_solar_reflectivity,
        calendar,
        n_timesteps,
        n_days,
        building_object,
        return_ground_reflected=False,
    ):
        """
        ISO 52010-1:2017 specifies a calculation procedure for the conversion of climatic data for energy calculations.
        The main element in ISO 52010-1:2017 is the calculation of solar irradiance on a surface with arbitrary orientation and tilt.
        A simple method for conversion of solar irradiance to illuminance is also provided.
        The solar irradiance and illuminance on an arbitrary surface are applicable as input for energy and daylighting calculations, for building elements
        (such as roofs, facades and windows) and for components of technical building systems (such as thermal solar collectors, PV panels)

        :param timezone_utc: The UTC offset (or time offset) is an amount of time subtracted from or added to Coordinated Universal Time (UTC) time to specify the local solar time. (type: **int**)
        :param beta_ic_deg: Tilt angle of inclined surface from horizontal is measured upwards facing (hor.facing upw=0, vert=90, hor.facing down=180). (type: **int**)
        :param gamma_ic_deg: Orientation angle of the inclined (ic) surface, expressed as the geographical azimuth angle of the horizontal projection of the inclined (S=0, E=pos., W=neg.) surface normal. (type: **int**)
        :param DHI: Diffuse horizontal irradiance - [W/m2] (type: **float**)
        :param DNI: Direct (beam) irradiance - [W/m2] (type: **float**)
        :param ground_solar_reflectivity: solar reflectivity of the ground (type: **float**)
        :param calendar: dataframe with days of the year (from 1 to 365) and hour of day (1 to 24) (type: **int**)
        :param n_timesteps: number of hour in a year = 8760 (type: **int**)

        :return: **solar_irradiance**: hourly solar irradiance (type: **pd.DataFrame**)
        """

        beta_ic = np.radians(beta_ic_deg)
        gamma_ic = np.radians(gamma_ic_deg)
        DayWeekJan1 = 1  # doy of week of 1 January; 1=Monday, 7=Sunday
        latitude = np.radians(latitude_deg)
        earth_orbit_deviation_deg = 360 / n_days * calendar["day of year"]  # [deg]
        earth_orbit_deviation = np.radians(earth_orbit_deviation_deg)  # [rad]
        declination_deg = (
            0.33281
            - 22.984 * np.cos(earth_orbit_deviation)
            - 0.3499 * np.cos(2 * earth_orbit_deviation)
            - 0.1398 * np.cos(3 * earth_orbit_deviation)
            + 3.7872 * np.sin(earth_orbit_deviation)
            + 0.03205 * np.sin(2 * earth_orbit_deviation)
            + 0.07187 * np.sin(3 * earth_orbit_deviation)
        )  # [deg]
        declination = np.radians(declination_deg)
        t_eq = Equation_of_time(calendar["day of year"])  # [min]
        time_shift = timezone - (longitude_deg / 15)  # [h]
        solar_time = calendar["hour of day"] - t_eq / 60 - time_shift  # [h]
        hour_angle_deg = Hour_angle_calc(solar_time)  # [deg]
        hour_angle = np.radians(hour_angle_deg)
        solar_altitude_angle_sin = np.sin(declination) * np.sin(latitude) + np.cos(declination) * np.cos(latitude) * np.cos(hour_angle)
        solar_altitude_angle = np.arcsin(np.sin(declination) * np.sin(latitude)+ np.cos(declination) * np.cos(latitude) * np.cos(hour_angle))
        solar_altitude_angle[solar_altitude_angle < 1e-4] = 0
        solar_incidence_angle_ic_cos = (
            np.sin(declination) * np.sin(latitude) * np.cos(beta_ic)
            - np.sin(declination)
            * np.cos(latitude)
            * np.sin(beta_ic)
            * np.cos(gamma_ic)
            + np.cos(declination)
            * np.cos(latitude)
            * np.cos(beta_ic)
            * np.cos(hour_angle)
            + np.cos(declination)
            * np.sin(latitude)
            * np.sin(beta_ic)
            * np.cos(gamma_ic)
            * np.cos(hour_angle)
            + np.cos(declination)
            * np.sin(beta_ic)
            * np.sin(gamma_ic)
            * np.sin(hour_angle)
        )  # ic=inclined surface
        solar_incidence_angle_ic = np.arccos(solar_incidence_angle_ic_cos)
        air_mass = Air_mass_calc(solar_altitude_angle)  # [-]
        solar_constant = 1370  # [W/m2]
        I_ext = solar_constant * (
            1 + 0.033 * np.cos(earth_orbit_deviation)
        )  # extra-terrestrial radiation [W/m2]
        solar_zenith_angle = np.pi / 2 - solar_altitude_angle
        solar_azimuth_angle_aux_1_sin = (
            np.cos(declination) * np.sin(np.pi - hour_angle)
        ) / np.cos(np.arcsin(solar_altitude_angle_sin))
        solar_azimuth_angle_aux_1_cos = (
            np.cos(latitude) * np.sin(declination)
            + np.sin(latitude) * np.cos(declination) * np.cos(np.pi - hour_angle)
        ) / np.cos(np.arcsin(solar_altitude_angle_sin))
        solar_azimuth_angle_aux_2 = np.arcsin(
            np.cos(declination)
            * np.sin(np.pi - hour_angle)
            / np.cos(np.arcsin(solar_altitude_angle_sin))
        )
        solar_azimuth_angle = -(np.pi + solar_azimuth_angle_aux_2)
        mask = (solar_azimuth_angle_aux_1_cos > 0) & (
            solar_azimuth_angle_aux_1_sin >= 0
        )
        solar_azimuth_angle[mask] = np.pi - solar_azimuth_angle_aux_2[mask]
        mask = solar_azimuth_angle_aux_1_cos < 0
        solar_azimuth_angle[mask] = solar_azimuth_angle_aux_2[mask]
        a_perez = pd.Series(np.zeros(n_timesteps), index=calendar.index)
        mask = solar_incidence_angle_ic_cos > 0
        a_perez[mask] = solar_incidence_angle_ic_cos[mask]
        b_perez = np.maximum(
            np.cos(np.radians(85)) * np.ones(n_timesteps), np.cos(solar_zenith_angle)
        )
        clearness = pd.Series(999 * np.ones(n_timesteps), index=calendar.index)  # [-]
        K_eps = 1.104  # [rad^-3]
        mask = (
            DHI > 0
        )  # DHI=diffuse horizontal irradiance; DNI=direct (beam) normal irradiance; GHI=global horizontal irradiance
        clearness[mask] = (
            (DHI[mask] + DNI[mask]) / DHI[mask]
            + K_eps * np.float_power(solar_altitude_angle[mask], 3)
        ) / (1 + K_eps * np.float_power(solar_altitude_angle[mask], 3))
        sky_brightness = pd.Series(np.zeros(n_timesteps), index=calendar.index)  # [-]
        sky_brightness[mask] = air_mass[mask] * DHI[mask] / I_ext[mask]
        Perez_coefficients_matrix = np.array(
            [
                [1.065, -0.008, 0.588, -0.062, -0.060, 0.072, -0.022],
                [1.230, 0.130, 0.683, -0.151, -0.019, 0.066, -0.029],
                [1.500, 0.330, 0.487, -0.221, 0.055, -0.064, -0.026],
                [1.950, 0.568, 0.187, -0.295, 0.109, -0.152, -0.014],
                [2.800, 0.873, -0.392, -0.362, 0.226, -0.462, 0.001],
                [4.500, 1.132, -1.237, -0.412, 0.288, -0.823, 0.056],
                [6.200, 1.060, -1.600, -0.359, 0.264, -1.127, 0.131],
                [99999, 0.678, -0.327, -0.250, 0.156, -1.377, 0.251],
            ]
        )  # see Excel implementation of ISO 52010-1; columns in this order: epsilon, f11, f12, f13, f21, f22, f23
        PerezF = np.zeros(
            (n_timesteps, 6)
        )  # columns in the order: F11, F12, F13, F21, F22, F23

        mask_DHI = DHI > 0
        for i in range(6):
            mask_clearness = clearness < Perez_coefficients_matrix[0, 0]
            mask = mask_DHI & mask_clearness
            PerezF[mask, i] = Perez_coefficients_matrix[0, i + 1]
            for j in range(6):
                mask_clearness = (clearness >= Perez_coefficients_matrix[j, 0]) & (
                    clearness < Perez_coefficients_matrix[j + 1, 0]
                )
                mask = mask_DHI & mask_clearness
                PerezF[mask, i] = Perez_coefficients_matrix[j + 1, i + 1]
            mask_clearness = clearness >= Perez_coefficients_matrix[6, 0]
            mask = mask_DHI & mask_clearness
            PerezF[mask, i] = Perez_coefficients_matrix[7, i + 1]

        PerezF1 = np.maximum(
            0,
            PerezF[:, 0]
            + PerezF[:, 1] * sky_brightness
            + PerezF[:, 2] * solar_zenith_angle,
        )
        PerezF2 = (
            PerezF[:, 3]
            + PerezF[:, 4] * sky_brightness
            + PerezF[:, 5] * solar_zenith_angle
        )
        I_dir = pd.Series(np.zeros(n_timesteps), index=calendar.index)  # [W/m2]
        mask = solar_incidence_angle_ic_cos > 0
        I_dir[mask] = DNI[mask] * solar_incidence_angle_ic_cos[mask]
        I_dif = pd.Series(np.zeros(n_timesteps), index=calendar.index)  # [W/m2]
        mask = DHI > 0
        I_dif[mask] = DHI[mask] * (
            (1 - PerezF1[mask]) * (1 + np.cos(beta_ic)) / 2
            + PerezF1[mask] * a_perez[mask] / b_perez[mask]
            + PerezF2[mask] * np.sin(beta_ic)
        )
        I_dif_ground = (
            (DHI + DNI * np.sin(solar_altitude_angle))
            * ground_solar_reflectivity
            * (1 - np.cos(beta_ic))
            / 2
        )  # [W/m2]
        I_circum = DHI * PerezF1 * a_perez / b_perez  # [W/m2]
        I_dif_tot = I_dif - I_circum + I_dif_ground
        I_dir_tot = I_dir + I_circum
        #
        I_tot = pd.DataFrame({"I_sol_tot":I_dif_tot + I_dir_tot})
        I_tot['I_sol_dif'] = I_dif_tot
        I_tot['I_sol_dir'] = I_dir_tot
        # cos of the angle of incidence on the surface (negative: sun behind it),
        # used by the optional angle-dependent window g-value.
        I_tot.attrs["cos_incidence"] = np.asarray(solar_incidence_angle_ic_cos, dtype=float)

        if return_ground_reflected:
            # the ground-reflected part of I_dif_tot, needed by Annex F Method 2
            return (Solar_irradiance(solar_irradiance=I_tot), solar_altitude_angle,
                    solar_azimuth_angle, I_dir_tot, I_dif_tot, I_dif_ground)
        return Solar_irradiance(solar_irradiance=I_tot), solar_altitude_angle, solar_azimuth_angle, I_dir_tot, I_dif_tot


def Calculation_ISO_52010(building_object, path_weather_file, weather_source="pvgis") -> simdf_52010:
    """
    Calculation procedure for the conversion of climatic data for energy calculation.
    The main element in ISO 52010-1:2017 is the calculation of solar irradiance on a surface with arbitrary orientation and tilt


    :param building_object:  Building object create according to the method ``Building``or ``Buildings_from_dictionary``
    :param path_weather_file: path of the .epw weather file. (e.g (../User/documents/epw/athens.epw))

    :return: **sim_df**: climatic data for energy simulation (type: **pd.DataFrame**)
    """

    # Get weather dataframe
    if weather_source == "pvgis":
        weatherData = ISO52010.get_tmy_data_pvgis(building_object)
    elif weather_source == "epw":
        weatherData = ISO52010.get_tmy_data_epw(path_weather_file)
    elif weather_source == "climatedata":
        if path_weather_file is None:
            path_weather_file = ISO52010.get_tmy_data_climatedataforbuildings(
                building_object, in_memory=True
            )
        weatherData = ISO52010.get_tmy_data_epw(path_weather_file)
    else:
        raise ValueError("select the right weather source: 'epw', 'pvgis', or 'climatedata'")

    sim_df = weatherData.weather_data
    timezoneW = weatherData.utc_offset

    # Change time index
    if len(sim_df) > 8760:  # In the case of a leap year
        pass
    else:
        sim_df.index = pd.to_datetime(
            {
                "year": 2009,
                "month": sim_df.index.month,
                "day": sim_df.index.day,
                "hour": sim_df.index.hour,
            }
        )

    # Time handling by weather source:
    # - PVGIS data are UTC -> convert to local civil time using site timezone.
    # - EPW read via pvlib is already in local weather-file time -> keep as-is.
    if weather_source == "pvgis":
        from timezonefinder import TimezoneFinder  # lazy: only needed for PVGIS timezone conversion

        tf = TimezoneFinder()
        tz_name = tf.timezone_at(lng=weatherData.longitude, lat=weatherData.latitude) or "UTC"
        idx = pd.DatetimeIndex(sim_df.index)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        sim_df.index = idx.tz_convert(tz_name).tz_localize(None)
    elif weather_source == "epw":
        idx = pd.DatetimeIndex(sim_df.index)
        if idx.tz is not None:
            sim_df.index = idx.tz_localize(None)

    sim_df.rename_axis(index={"time(UTC)": "time(local)"}, inplace=True)
    sim_df["day of year"] = sim_df.index.dayofyear
    sim_df["hour of day"] = sim_df.index.hour + 1  # 1 to 24
    or_tilt_azim_dic = {
        "HOR": (0, 0),
        "SV": (90, 0),
        "SEV": (90, 45),
        "EV": (90, 90),
        "NEV": (90, 135),
        "NV": (90, 180),
        "NWV": (90, -135),
        "WV": (90, -90),
        "SWV": (90, -45),
    }  # dictionary mapping orientation in orientation_elements with (beta_ic_deg=elevation/tilt, gamma_ic_deg=azimuth), see util.util.ISO52010_calc()

    if len(sim_df) > 8760:
        n_tsteps = 8784
        n_days_year = 366
    else:
        n_tsteps = 8760
        n_days_year = 365
    # Convert the NumPy array to a tuple
    if isinstance(building_object, dict):
        orientation_elements = ["EV", "HOR", "SV", "NV", "WV", "NEV", "SEV", "SWV", "NWV"]
    else:
        orientation_elements = building_object.__getattribute__("orientation_elements")

    for orientation in set(orientation_elements):

        Solar_irradiance, alt, az, I_dir_tot, I_dif_tot, I_ref_tot = ISO52010.Solar_irradiance_calculation(
            n_timesteps=n_tsteps,
            n_days=n_days_year,
            latitude_deg=weatherData.latitude,
            longitude_deg=weatherData.longitude,
            timezone=timezoneW,
            beta_ic_deg=or_tilt_azim_dic[orientation][0],
            gamma_ic_deg=or_tilt_azim_dic[orientation][1],
            DHI=sim_df["Gd(h)"],
            DNI=sim_df["Gb(n)"],
            ground_solar_reflectivity=0.2,
            calendar=sim_df[["day of year", "hour of day"]],
            building_object=building_object,
            return_ground_reflected=True,
        )
        _cos_incidence = Solar_irradiance.solar_irradiance.attrs.get("cos_incidence")
        Solar_irradiance.solar_irradiance.columns = [f'I_sol_tot_{orientation}',f'I_sol_dif_{orientation}',f'I_sol_dir_w_{orientation}']
        sim_df = pd.concat([sim_df, Solar_irradiance.solar_irradiance], axis=1)
        if _cos_incidence is not None and _has_angular_windows(building_object):
            sim_df[f"cos_inc_{orientation}"] = _cos_incidence

        Shading_factor = ISO52010.Shading_reduction_factor_window(
            solar_altitude_angle=alt,
            solar_azimuth_angle=az,
            I_dir_tot=I_dir_tot,
            I_dif_tot=I_dif_tot,
            calendar=sim_df[["day of year", "hour of day"]],
            n_timesteps=n_tsteps,
            building_object=building_object,
            orientation=orientation,
            I_ref_tot=I_ref_tot,
        )
        if Shading_factor != None:
            sim_df = pd.concat([sim_df, Shading_factor.shading_reduction_factor_window], axis=1)

    # Add an explicit December warm-up block at the beginning, shifted to the
    # previous year so it remains distinguishable from the actual December of
    # the simulation year.
    sim_df = _prepend_december_warmup_to_previous_year(sim_df)

    # sim_df.to_csv('sim_df_with_shadingf.csv')
    return simdf_52010(sim_df=sim_df)


#                                       ISO 52016
# ===============================================================================================


def _series_to_float_array(df, col: str, default: float | None = None):
    """Return a column of df as a float64 NumPy array.
    Used to replace hot-path .iloc[t] accesses with O(1) array indexing.
    """
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    if default is None:
        raise KeyError(f"Missing required weather/profile column: {col!r}")
    return np.full(len(df), float(default), dtype=float)


def _safe_load(P_max, T_set, T0, Tupper, clip_factor=2000.0):
    """Return HVAC load [W] using ISO 52016 Eq. (27) with robust fallback.
    Positive = heating, negative = cooling.
    Defined at module level so it is not recreated on every timestep.
    """
    try:
        pmax = float(P_max)
        t_set = float(T_set)
        t0 = float(T0)
        t_upper = float(Tupper)
    except (TypeError, ValueError):
        return 0.0
    dT = t_set - t0
    if not np.isfinite(dT) or abs(dT) < 1e-9:
        return 0.0
    denom = t_upper - t0
    if np.isfinite(denom) and abs(denom) >= 0.05:
        load = pmax * dT / denom
    else:
        load = clip_factor * dT
    if not np.isfinite(load):
        return 0.0
    if pmax >= 0.0:
        return float(min(pmax, max(0.0, load)))
    return float(max(pmax, min(0.0, load)))


class ISO52016:

    or_tilt_azim_dic = {
        "HOR": (0, 0),
        "SV": (90, 0),
        "SEV": (90, 45),
        "EV": (90, 90),
        "NEV": (90, 135),
        "NV": (90, 180),
        "NWV": (90, -135),
        "WV": (90, -90),
        "SWV": (90, -45),
    }  # dictionary mapping orientation in orientation_elements with (beta_ic_deg=elevation/tilt, gamma_ic_deg=azimuth), see util.util.ISO52010_calc()

    def __init__(self):
        pass

        """
        Simulate the Final Energy consumption of the building using the ISO52016
        """

    @staticmethod
    def _add_zone_longwave_radiative_exchange(A_matrix: np.ndarray, faces) -> None:
        """
        Add long-wave radiative exchange terms for one zone-facing surface network.

        The assembly uses one area-weighted equivalent h_ri for the zone and
        the coupling form:
            + A_i * h_ri_eq on diagonal,
            - A_i * (A_k / A_tot) * h_ri_eq on all columns k
        which yields:
          - symmetric radiative sub-matrix
          - row-sum zero (energy-conservative exchange operator)
        """
        if not faces:
            return

        valid_faces = []
        for (R_i, A_i, h_ri_i) in faces:
            A_i_f = float(A_i)
            h_ri_i_f = float(h_ri_i)
            if (
                A_i_f > 0.0
                and np.isfinite(A_i_f)
                and np.isfinite(h_ri_i_f)
                and h_ri_i_f >= 0.0
            ):
                valid_faces.append((R_i, A_i_f, h_ri_i_f))

        if not valid_faces:
            return

        area_tot = float(sum(A_i_f for _, A_i_f, _ in valid_faces))
        if area_tot <= 0.0:
            return

        h_ri_eq = float(
            sum(A_i_f * h_ri_i_f for _, A_i_f, h_ri_i_f in valid_faces) / area_tot
        )
        if not np.isfinite(h_ri_eq) or h_ri_eq < 0.0:
            return

        for (R_i, A_i_f, _) in valid_faces:
            A_matrix[R_i, R_i] += A_i_f * h_ri_eq
            for (R_k, A_k_f, _) in valid_faces:
                A_matrix[R_i, R_k] -= A_i_f * (A_k_f / area_tot) * h_ri_eq

    @staticmethod
    def _window_shading_series(sim_df, surface):
        """Hourly F_sh;obst of a window element as an array, or ``None`` if there is no shading data.

        EN ISO 52016-1 evaluates the shading per window (Formula 69, Annex F).  An element made
        of several windows (``_aggregate_surfaces_by_direction``) gets the average of the factors
        of its windows weighted by g * A * (1 - F_fr), which keeps the solar gain exact because
        the gain is linear in the factor.  A window without a ``W_<name>`` column is unshaded.
        """
        components = surface.get("window_components")
        if not components:
            name = surface.get("name")
            components = [{"name": name, "weight": 1.0}] if name else []
        columns, weights = [], []
        for comp in components:
            col = f"W_{comp['name']}"
            if col in sim_df.columns:
                columns.append(pd.to_numeric(sim_df[col], errors="coerce").fillna(1.0).to_numpy(dtype=float))
            else:
                columns.append(np.ones(len(sim_df), dtype=float))
            weights.append(float(comp.get("weight", 1.0)))
        if not columns or not any(f"W_{c['name']}" in sim_df.columns for c in components):
            return None
        w = np.asarray(weights, dtype=float)
        if not np.isfinite(w).all() or w.sum() <= 0.0:
            w = np.asarray([float(c.get("area_weight", 1.0)) for c in components], dtype=float)
        if not np.isfinite(w).all() or w.sum() <= 0.0:
            w = np.ones(len(columns), dtype=float)
        return np.column_stack(columns) @ w / w.sum()

    @staticmethod
    def _surface_shading_factor_from_timeseries(
        sim_df: pd.DataFrame,
        tstep: int,
        surface: dict,
        shading_components_by_zone_orientation: dict,
        default_zone: str = "main",
    ) -> float:
        """
        Return the shading reduction factor [0..1] of one window element (Formula 69, Annex F).

        * an element made of several windows (``window_components``, set by
          ``_aggregate_surfaces_by_direction``): average of the factors of *its* windows,
          weighted by g * A * (1 - F_fr), so the solar gain stays exact;
        * a single window (including a movable/adaptive window kept as its own element):
          its own column ``W_<name>``;
        * no shading data: 1.0.

        ``shading_components_by_zone_orientation`` is no longer used: averaging over all the
        windows of a zone and orientation gave every window the same factor (two windows with
        factors 0 and 1 both received 0.5).  The argument is kept for compatibility.
        """
        def _column_value(col_name: str):
            if not col_name or col_name not in sim_df.columns:
                return None
            try:
                raw = sim_df[col_name].iloc[tstep]
                arr = np.asarray(raw, dtype=float).reshape(-1)
            except Exception:
                return None
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return None
            return float(np.clip(np.mean(arr), 0.0, 1.0))

        components = surface.get("window_components") or []
        if components:
            values, found = [], False
            for comp in components:
                f_val = _column_value(f"W_{comp.get('name')}")
                if f_val is None:
                    f_val = 1.0          # window without shading data: unshaded
                else:
                    found = True
                values.append(f_val)
            if found:
                # weights g*A*(1-F_fr); if they all vanish (base g = 0, e.g. an adaptive
                # window whose later state has g > 0) fall back to A*(1-F_fr), then equal
                for key in ("weight", "area_weight", None):
                    w = np.array(
                        [float(c.get(key, 1.0)) if key else 1.0 for c in components],
                        dtype=float,
                    )
                    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
                    if w.sum() > 0.0:
                        return float(np.clip(np.dot(w, values) / w.sum(), 0.0, 1.0))

        surface_name = str(surface.get("name", "")).strip()
        f_direct = _column_value(f"W_{surface_name}")
        if f_direct is not None:
            return f_direct

        return 1.0

    @staticmethod
    def _solar_irradiance_after_method1_shading(
        diffuse_irradiance_w_m2: float,
        direct_irradiance_w_m2: float,
        shading_factor_obstacles: float,
    ) -> float:
        """
        Return total irradiance after ISO 52016-1 Annex F Method 1 shading.

        ``shading_factor_obstacles`` is the combined Method 1 factor
        F_sh;obst, i.e. the direct-beam shading result already weighted with
        the unaffected diffuse term. It therefore multiplies the total
        irradiance, not the direct component alone.
        """

        i_dif = max(0.0, float(diffuse_irradiance_w_m2))
        i_dir = max(0.0, float(direct_irradiance_w_m2))
        f_sh = float(shading_factor_obstacles)
        f_sh = float(np.clip(f_sh, 0.0, 1.0)) if np.isfinite(f_sh) else 1.0
        return (i_dif + i_dir) * f_sh

    @staticmethod
    def _movable_shading_properties(surface, timestamp, irradiance_w_m2):
        """Return ``(closed, g_value, u_value)`` for one transparent element.

        This implements the hourly-state principle of EN ISO 52016-1,
        Annex G: the transparent element has its normal (open) properties and
        a second set of properties when the movable shutter/blind is closed.
        The control rule is an input assumption; it is deliberately separate
        from the fixed-obstruction factor of Annex F.

        ``movable_shading`` is optional.  In its absence the original window
        ``g_value`` and ``u_value`` are returned exactly, preserving legacy
        input files and results.
        """
        g_open = float(surface.get("g_value", 0.0))
        u_open = float(surface.get("u_value", 0.0))
        shading = surface.get("movable_shading")
        if shading is None:
            return False, g_open, u_open
        if not isinstance(shading, dict):
            raise ValueError(
                f"movable_shading for window '{surface.get('name', '')}' must be an object"
            )

        kind = str(shading.get("type", "")).strip().lower().replace(" ", "_").replace("-", "_")
        accepted_kinds = {
            "roller_shutter", "external_shutter", "shutter", "tapparella", "persiana",
            "venetian_blind", "venetian_blind_mobile", "veneziana", "veneziana_mobile",
        }
        if kind not in accepted_kinds:
            raise ValueError(
                f"Window '{surface.get('name', '')}': movable_shading.type must be one of "
                "roller_shutter, external_shutter, venetian_blind"
            )

        closed = shading.get("closed", {})
        if not isinstance(closed, dict):
            raise ValueError(
                f"Window '{surface.get('name', '')}': movable_shading.closed must be an object"
            )
        if "g_value" not in closed:
            raise ValueError(
                f"Window '{surface.get('name', '')}': movable_shading.closed.g_value is required"
            )
        g_closed = float(closed["g_value"])
        u_closed = float(closed.get("u_value", u_open))
        if not (0.0 <= g_closed <= 1.0):
            raise ValueError(f"Window '{surface.get('name', '')}': closed.g_value must be between 0 and 1")
        if u_closed <= 0.0:
            raise ValueError(f"Window '{surface.get('name', '')}': closed.u_value must be > 0")

        control = shading.get("control", {})
        if not isinstance(control, dict):
            raise ValueError(
                f"Window '{surface.get('name', '')}': movable_shading.control must be an object"
            )
        mode = str(control.get("mode", "solar")).strip().lower().replace("-", "_")
        aliases = {"automatic": "solar", "automatic_solar": "solar", "manual_schedule": "schedule"}
        mode = aliases.get(mode, mode)
        if mode not in {"always_closed", "night", "solar", "night_and_solar", "schedule"}:
            raise ValueError(
                f"Window '{surface.get('name', '')}': unsupported movable_shading control mode '{mode}'"
            )

        ts = pd.to_datetime(timestamp, errors="coerce")
        hour = int(ts.hour) if pd.notna(ts) else 12
        month = int(ts.month) if pd.notna(ts) else 1
        months = control.get("months", control.get("active_months", list(range(1, 13))))
        if not isinstance(months, (list, tuple, np.ndarray)) or not months:
            raise ValueError(f"Window '{surface.get('name', '')}': control.months must be a non-empty list")
        active_month = month in {int(m) for m in months}

        def _hour_window(start, end):
            start, end = int(start) % 24, int(end) % 24
            if start == end:
                return True
            return start <= hour < end if start < end else hour >= start or hour < end

        night_closed = _hour_window(
            control.get("night_start_hour", 22), control.get("night_end_hour", 7)
        )
        schedule_closed = _hour_window(
            control.get("closed_start_hour", 22), control.get("closed_end_hour", 7)
        )
        threshold = float(control.get("solar_irradiance_threshold_W_m2", 150.0))
        solar_closed = max(0.0, float(irradiance_w_m2)) >= threshold

        if mode == "always_closed":
            is_closed = active_month
        elif mode == "night":
            is_closed = active_month and night_closed
        elif mode == "solar":
            is_closed = active_month and solar_closed
        elif mode == "night_and_solar":
            is_closed = active_month and (night_closed or solar_closed)
        else:  # schedule
            is_closed = active_month and schedule_closed
        return is_closed, (g_closed if is_closed else g_open), (u_closed if is_closed else u_open)

    @classmethod
    def _window_movable_shading_properties(cls, surface, sim_df, tstep):
        """Evaluate the Annex-G state using the window-plane total irradiance."""
        ori = str(surface.get("ISO52016_orientation_string", "SV"))
        col = f"I_sol_tot_{ori}"
        irradiance = float(sim_df[col].iloc[tstep]) if col in sim_df.columns else 0.0
        if surface.get("adaptive_envelope") is not None:
            # multizone engine: one context per thermal zone, looked up by window name
            ctx_map = sim_df.attrs.get("adaptive_envelope_ctx_map") or {}
            ctx = ctx_map.get(str(surface.get("name", ""))) or sim_df.attrs.get("adaptive_envelope_ctx")
            if ctx is None or str(surface.get("name", "")) not in ctx.controllers:
                raise ValueError(
                    f"Window '{surface.get('name', '')}': adaptive_envelope (EN ISO 52016-3) "
                    "has no control context (the zone of the window is unknown)"
                )
            return ctx.properties(surface, tstep, irradiance)
        return cls._movable_shading_properties(surface, sim_df.index[tstep], irradiance)

    @staticmethod
    def _has_dynamic_window_state(surface) -> bool:
        """True if the window has hour-dependent U/g (Annex G or EN ISO 52016-3)."""
        return (
            surface.get("movable_shading") is not None
            or surface.get("adaptive_envelope") is not None
        )

    @classmethod
    def _dynamic_window_link(cls, surface, sim_df, tstep, h_inside, h_outside):
        """Areal conductance of the single link shared by the two window nodes."""
        _, _, u_value = cls._window_movable_shading_properties(surface, sim_df, tstep)
        r_inside = 1.0 / h_inside if h_inside > 0 else 0.0
        r_outside = 1.0 / h_outside if h_outside > 0 else 0.0
        r_core = 1.0 / u_value - r_inside - r_outside
        if r_core <= 0.0:
            raise ValueError(
                f"Window '{surface.get('name', '')}': closed/open U-value is incompatible "
                "with its surface heat-transfer coefficients"
            )
        return 1.0 / r_core

    @staticmethod
    def _attach_adaptive_envelope(building_object, sim_df, profile_df):
        """Create the EN ISO 52016-3 context of the zone, if any window needs it."""
        if not isinstance(building_object, dict):
            return None
        surfaces = building_object.get("building_surface") or []
        if not any(has_adaptive_envelope(s) for s in surfaces):
            sim_df.attrs.pop("adaptive_envelope_ctx", None)
            return None
        occupancy = (
            pd.to_numeric(profile_df["occupancy_profile"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if profile_df is not None and "occupancy_profile" in profile_df.columns else None
        )
        ctx = AdaptiveEnvelopeContext(
            surfaces, sim_df, occupancy=occupancy,
            dt_h=_infer_timestep_hours_from_index(sim_df.index, default=1.0),
        )
        sim_df.attrs["adaptive_envelope_ctx"] = ctx
        return ctx

    @staticmethod
    def _corrected_window_g_value(surface, g_value_normal, sim_df=None, tstep=None):
        """Return effective glazing g-value according to ISO 52016-1 E.3.

        Formula (E.3) is ``g_gl = F_w * g_gl,n``.  Table B.22 gives 0.90
        as the informative default for non-scattering glazing.  Set
        ``solar_transmittance_correction_factor`` to 1.0 only when the input
        ``g_value`` is already an incidence-corrected effective value.

        Optional: a window with ``solar_transmittance_angular`` gets an hourly
        F_w from its angle-dependent g-value (see ``_angular_window_spec``);
        this needs ``sim_df`` and ``tstep``.
        """
        if isinstance(surface, dict) and surface.get(ANGULAR_G_KEY) is not None:
            if sim_df is None or tstep is None:
                raise ValueError(f"Window '{surface.get('name', '')}': {ANGULAR_G_KEY} "
                                 "needs the hourly weather frame")
            return float(g_value_normal) * float(_angular_window_fw_series(surface, sim_df)[tstep])
        fw = float(surface.get("solar_transmittance_correction_factor", 0.90))
        if not np.isfinite(fw) or not 0.0 <= fw <= 1.0:
            raise ValueError(
                f"Window '{surface.get('name', '')}': "
                "solar_transmittance_correction_factor must be between 0 and 1"
            )
        return float(g_value_normal) * fw

    @classmethod
    def Number_of_nodes_element(cls, building_object) -> numb_nodes_facade_elements:
        """
        Calculation of the number of nodes for each element.
        Resolved opaque elements have five nodes and transparent elements have two.
        Lumped adiabatic elements have no construction nodes.

        :param building_object: Building object create according to the method ``Building``or ``Buildings_from_dictionary``
        :return:
            * *Rn*: value of last node to be used in the definition of the element vector
            * *Pln*: inizial number of nodes according to the type of element (5 - opaque element, 2 - transparent element)
            * *PlnSum*: sequential number of nodes based on the list of opaque and transparent elements
        """
        # Number of envelop building elements
        el_list = len(building_object["building_surface"])
        # Initialize Pln with all elements as 5
        Pln = np.full(el_list, 5)
        # Replace elements with value 2 where type is "transparent",
        # 0 if adiabatic (type or boundary).
        for i, surf in enumerate(building_object["building_surface"]):
            surf_type = str(surf.get("type", "")).lower()
            surf_boundary = str(surf.get("boundary", "")).upper()
            if surf_type == "transparent":
                Pln[i] = 2
            elif (
                surf_type == "adiabatic"
                or surf_boundary == "ADIABATIC"
                # Only the single-zone path classifies an INTERNAL partition as AD.
                or (surf_type == "opaque" and _surface_iso_type(surf) == "AD"
                    and _surface_boundary_type(surf) == "INTERNAL")
            ):
                Pln[i] = 0
        # Calculation fo number of nodes for each building element (wall, roof, window)
        PlnSum = np.array([0] * el_list)
        for Eli in range(1, el_list):
            PlnSum[Eli] = (
                PlnSum[Eli - 1] + Pln[Eli - 1]
            )  # Index of matrix , each row is a node

        Rn = (
            PlnSum[-1] + Pln[-1] + 1
        )  # value of last node to be used in the definition of the vector

        return numb_nodes_facade_elements(Rn, Pln, PlnSum)

    @classmethod
    def Conductance_node_of_element(
        cls, building_object, lambda_gr=None
    ) -> conductance_elements:
        """
        Calculation of the conductance between node "pli" and node "pli-1", as determined per type of construction
        element in 6.5.7 in W/m2K

        :param building_object: Building object create according to the method ``Building``or ``Buildings_from_dictionary``.
        :param lambda_gr: Soil conductivity [W/(m K)]. Defaults to the construction input or 2.

        .. note:: Required parameters of building_object:

            * type: type of building element opaque, transparent or adiabatic
            * res: theraml ressistance of opaque building element
            * kappa_m: heat_capacity of the element in Table B.14
            * solar_absorption_coeff: solar absorption coefficient of element provided by user or using values of Table A.15 and B.15 of ISO 52016
            * area: area of each element [m2]
            * ori_tilt: orientation and tilt values
            * g_value: onyl for window

        :return: h_pli_eli: conductance coefficient between nodes (W/m2K). *type*: np.array
        """
        R_gr = 0.5 / _ground_soil_conductivity(building_object, lambda_gr)
        # Number of envelop building elements
        el_type = [surf["ISO52016_type_string"] for surf in building_object["building_surface"]]
        # Initialization of conductance coefficient calculation
        h_pli_eli = np.zeros((4, len(el_type)))
        U_eli = [None if kind == INSULATED_PARTITION else surf["u_value"]
                 for surf, kind in zip(building_object["building_surface"], el_type)]
        R_c_eli = [0.0] * len(el_type)
        for surf in building_object["building_surface"]:
            _apply_surface_heat_transfer_defaults(surf)
        h_ci_eli = [
            surf["convective_heat_transfer_coefficient_internal"]
            for surf in building_object["building_surface"]
        ]
        h_ri_eli = [
            surf["radiative_heat_transfer_coefficient_internal"]
            for surf in building_object["building_surface"]
        ]
        h_ce_eli = [
            surf["convective_heat_transfer_coefficient_external"]
            for surf in building_object["building_surface"]
        ]
        h_re_eli = [
            surf["radiative_heat_transfer_coefficient_external"]
            for surf in building_object["building_surface"]
        ]

        _ztu_set_for_resistance = UnconditionedZoneSet(building_object)
        for i in range(0, len(el_type)):
            if el_type[i] == INSULATED_PARTITION:
                # Equation (43) on the material path from the cut to the room.
                R_core = building_object["building_surface"][i]["material_resistance_m2K_W"]
                h_pli_eli[:, i] = np.array([6.0, 3.0, 3.0, 6.0]) / R_core
                continue
            if el_type[i] == "AD":
                R_c_eli[i] = float("inf")
            if R_c_eli[i] == 0.0:
                r_si = 1 / (h_ci_eli[i] + h_ri_eli[i]) if (h_ci_eli[i] + h_ri_eli[i]) > 0 else 0.0
                _u_i = float(U_eli[i])
                if not np.isfinite(_u_i) or _u_i <= 0.0:
                    raise ValueError(
                        f"building_surface[{i}] ({building_object['building_surface'][i].get('name', '')!r}): "
                        f"u_value must be a positive number, got {U_eli[i]!r}"
                    )
                if el_type[i] == "GR":
                    # Ground-contact surfaces use the ground/soil boundary model
                    # downstream; do not subtract the outdoor-air surface resistance.
                    r_se = 0.0
                    R_c_eli[i] = 1 / _u_i - r_si
                else:
                    _surf_b = building_object["building_surface"][i]
                    if str(_surf_b.get("boundary", "")).upper() == "INTERNAL":
                        # partition between two simulated zones: the second face is an
                        # internal surface of the adjacent zone, so U stays air-to-air
                        _hcb, _hrb = _partition_side_b_coefficients(_surf_b)
                        r_se = 1 / (_hcb + _hrb) if (_hcb + _hrb) > 0 else 0.0
                    else:
                        r_se = (
                            1 / (h_ce_eli[i] + h_re_eli[i])
                            if (h_ce_eli[i] + h_re_eli[i]) > 0
                            else 0.0
                        )
                    R_c_eli[i] = 1 / _u_i - r_si - r_se
                if R_c_eli[i] <= 0.0:
                    # 1/U must exceed the surface resistances: otherwise the core conductance is
                    # negative (or zero, which would leave the element without conduction)
                    raise ValueError(
                        f"building_surface[{i}] ({building_object['building_surface'][i].get('name', '')!r}): "
                        f"u_value {_u_i:g} W/(m2K) gives a core resistance 1/U - R_si - R_se = "
                        f"{R_c_eli[i]:.4f} m2K/W <= 0 (R_si = {r_si:.4f}, R_se = {r_se:.4f}); "
                        f"the maximum U with these surface coefficients is {1.0 / (r_si + r_se):.3f} W/(m2K)"
                    )
                if el_type[i] == "ADJ":
                    # 6.5.8.4: internal-type unconditioned zone -> Formula (54)
                    _surf_i = building_object["building_surface"][i]
                    _zc = _ztu_set_for_resistance.coefficients_for(_surf_i.get("name_adj_zone"))
                    if _zc is not None and _zc.ztu_type == "internal":
                        R_c_eli[i] = corrected_thermal_resistance(
                            R_c_eli[i], _zc.b,
                            h_ci_eli[i] + h_ri_eli[i], h_ce_eli[i] + h_re_eli[i],
                        )

        # layer = 1
        layer_no = 0
        for i in range(len(el_type)):
            if R_c_eli[i] != 0:
                if el_type[i] == "OP" or el_type[i] == "ADJ":
                    h_pli_eli[0, i] = 6 / R_c_eli[i]
                elif el_type[i] == "W":
                    h_pli_eli[0, i] = 1 / R_c_eli[i]
                elif el_type[i] == "GR":
                    h_pli_eli[0, i] = 2 / R_gr

        # layer = 2
        layer_no = 1
        for i in range(len(el_type)):
            if R_c_eli[i] != 0:
                if el_type[i] == "OP" or el_type[i] == "ADJ":                    
                    h_pli_eli[layer_no, i] = 3 / R_c_eli[i]
                elif el_type[i] == "GR":
                    h_pli_eli[layer_no, i] = 1 / (R_c_eli[i] / 4 + R_gr / 2)

        # layer = 3
        layer_no = 2
        for i in range(len(el_type)):
            if R_c_eli[i] != 0:
                if el_type[i] == "OP" or el_type[i] == "ADJ":
                    h_pli_eli[layer_no, i] = 3 / R_c_eli[i]
                elif el_type[i] == "GR":
                    h_pli_eli[layer_no, i] = 2 / R_c_eli[i]

        # layer = 4
        layer_no = 3
        for i in range(len(el_type)):
            if R_c_eli[i] != 0:
                if el_type[i] == "OP" or el_type[i] == "ADJ":
                    h_pli_eli[layer_no, i] = 6 / R_c_eli[i]
                elif el_type[i] == "GR":
                    h_pli_eli[layer_no, i] = 4 / R_c_eli[i]

        return conductance_elements(h_pli_eli=h_pli_eli)

    @classmethod
    def Solar_absorption_of_element(cls, building_object) -> solar_absorption_elements:
        """
        Calculation of solar absorption for each single elements

        :param building_object: building object create according to the method ``Building``or ``Buildings_from_dictionary``.

        :return: a_sol_pli_eli: solar absorption of each single nodes (type: *np.array*)

        .. note:: 
            EXAMPLE:

            a_sol_pli_eli = array(
                [
                    [0. , 0.6, 0.6, 0.6, 0.6, 0.6, 0. , 0. , 0. , 0. ],
                    [0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. ],
                    [0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. ],
                    [0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. ],
                    [0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. ]
                ]
            )

        """
        # Number of envelop building elements
        el_list = len(building_object["building_surface"])

        # Coefficient list of elements
        solar_abs_elements = [0.0] * el_list
        for i, surf in enumerate(building_object["building_surface"]):
            if surf.get("type") == "transparent" or surf.get("ISO52016_type_string") == "W":
                # ISO 52016-1 6.5.7.3: a_sol = 0 for transparent elements; their solar
                # gain enters only through g_gl (transmitted + inward-absorbed share).
                solar_abs_elements[i] = 0.0
            elif surf.get("ISO52016_type_string") in ("AD", "ADJ", INSULATED_PARTITION):
                solar_abs_elements[i] = 0.0
            else:  # Opaque element (0.6 = check_input default)
                solar_abs_elements[i] = float(surf.get("solar_absorptance", 0.6))

        # Initialization of solar_abs_coeff
        a_sol_pli_eli = np.zeros((5, el_list))
        a_sol_pli_eli[0, :] = solar_abs_elements

        return solar_absorption_elements(a_sol_pli_eli=a_sol_pli_eli)

    @classmethod
    def Areal_heat_capacity_of_element(cls, building_object) -> aeral_heat_capacity:
        """
        Calculation of the areal heat capacity of the node "pli" and node "pli-1" as
        determined per type of construction element [W/m2K] - 6.5.7 ISO 52016

        :param building_object: Building object create according to the method ``Building``or ``Buildings_from_dictionary``.

        .. note:: Required parameters of building_object:

            * type: type of building element OPAQUE -'OP', TRANSPARENT - 'W', GROUND -'GR'
            * kappa_m: heat_capacity of the element in Table B.14
            * construction_class: class of construction with respect to the distribution of the mass in the construction
                        Table B.13. Possible choice: class_i, class_e, class_ie, class_d, class_m.
                        May also be set per surface (``building_surface[i]["construction_class"]``,
                        e.g. ISO 52016-1's own Case 600/900 worked example uses a different class for
                        wall/roof than for the floor); a surface without its own value falls back to
                        this building-level default, so existing single-class buildings are unaffected.

        :return: aeral_heat_capacity: areal heat capacity of each facade element (type: *np.array*)
        """
        # Number of envelop building elements
        el_type = ["OP" if _surface_iso_type(surf) == INSULATED_PARTITION else surf["ISO52016_type_string"]
                   for surf in building_object["building_surface"]]
        list_kappa_el = [0] * len(el_type)
        for i, surf in enumerate(building_object["building_surface"]):
            if "thermal_capacity" in surf:
                list_kappa_el[i] = surf["thermal_capacity"]

        default_class = building_object['building']['construction_class']
        surf_class = [
            str(surf.get("construction_class", default_class))
            for surf in building_object["building_surface"]
        ]

        # Initialization of heat capacity of nodes
        kappa_pli_eli_ = np.zeros((5, len(el_type)))

        idx_class_i = [i for i in range(len(el_type)) if surf_class[i] == "class_i"]
        if idx_class_i:
            # Mass concentrated at internal side
            # OPAQUE: kpl5 = km_eli ; kpl1=kpl2=kpl3=kpl4=0
            # GROUND: kpl5 = km_eli ; kpl3=kpl4=0
            node = 4
            for i in idx_class_i:
                if el_type[i] != "W":
                    kappa_pli_eli_[node, i] = list_kappa_el[i]

        idx_class_e = [i for i in range(len(el_type)) if surf_class[i] == "class_e"]
        if idx_class_e:
            # mass concentrated at external side
            # OPAQUE: kpl1 = km_eli ; kpl2=kpl3=kpl4=kpl5=0
            # GROUND: kpl3 = km_eli ; kpl4=kpl5=0
            for i in idx_class_e:
                if el_type[i] == "OP" or el_type[i] == "ADJ":
                    kappa_pli_eli_[0, i] = list_kappa_el[i]
                elif el_type[i] == "GR":
                    kappa_pli_eli_[2, i] = list_kappa_el[i]

        idx_class_ie = [i for i in range(len(el_type)) if surf_class[i] == "class_ie"]
        if idx_class_ie:
            # mass divided over internal and external side)
            # OPAQUE: kpl1 = kpl5 = km_eli/2 ; kpl2=kpl3=kpl4=0
            # GROUND: kpl3 = kpl5 = km_eli/2; kpl4=0 (eq. 50c)
            node = 0
            for i in idx_class_ie:
                if el_type[i] == "OP" or el_type[i] == "ADJ":
                    kappa_pli_eli_[node, i] = list_kappa_el[i] / 2
                elif el_type[i] == "GR":
                    kappa_pli_eli_[2, i] = list_kappa_el[i] / 2
            node = 4
            for i in idx_class_ie:
                if el_type[i] == "OP" or el_type[i] == "ADJ":
                    kappa_pli_eli_[node, i] = list_kappa_el[i] / 2
                elif el_type[i] == "GR":
                    kappa_pli_eli_[node, i] = list_kappa_el[i] / 2

        idx_class_d = [i for i in range(len(el_type)) if surf_class[i] == "class_d"]
        if idx_class_d:
            # (mass equally distributed)
            # OPAQUE: kpl2=kpl3=kpl4=km_eli/4
            # GROUND: kpl3=km_eli/4; kpl4=km_eli/2
            node_list_1 = [1, 2, 3]
            for node in node_list_1:
                for i in idx_class_d:
                    if el_type[i] == "OP" or el_type[i] == "ADJ":
                        kappa_pli_eli_[node, i] = list_kappa_el[i] / 4
                    if el_type[i] == "GR":
                        if node == 2:
                            kappa_pli_eli_[node, i] = list_kappa_el[i] / 4
                        if node == 3:
                            kappa_pli_eli_[node, i] = list_kappa_el[i] / 2

            # OPAQUE kpl1=kpl5= km_eli/8
            # GROUND:kpl5=km_eli/4
            node_list_2 = [0, 4]
            for node in node_list_2:
                for i in idx_class_d:
                    if el_type[i] == "OP" or el_type[i] == "ADJ":
                        kappa_pli_eli_[node, i] = list_kappa_el[i] / 8
                    if el_type[i] == "GR":
                        if node == 4:
                            kappa_pli_eli_[node, i] = list_kappa_el[i] / 4

        idx_class_m = [i for i in range(len(el_type)) if surf_class[i] == "class_m"]
        if idx_class_m:
            # mass concentrated inside
            # OPAQUE: kpl1=kpl2=kpl4=kpl5=0; kpl3= km_eli
            # GROUND: kpl4=km_eli; kpl3=kpl5=0
            for i in idx_class_m:
                if el_type[i] == "OP" or el_type[i] == "ADJ":
                    kappa_pli_eli_[2, i] = list_kappa_el[i]
                if el_type[i] == "GR":
                    kappa_pli_eli_[3, i] = list_kappa_el[i]

        # Fixed ground layer, for all classes (eq. 50f): kpl2 = kgr, kpl1 = kgr;vi = 0.
        # kgr should come from ISO 13370/13789 (0.5 m ground layer); 1e6 J/(m2 K) is a
        # placeholder kept until those standards are applied.
        for i in range(len(el_type)):
            if el_type[i] == "GR":
                kappa_pli_eli_[1, i] = KAPPA_GR_FIXED_GROUND

        return aeral_heat_capacity(kappa_pli_eli=kappa_pli_eli_)

    @classmethod
    def Temp_calculation_of_ground(
        cls, building_object, lambda_gr=None, R_si=0.17, R_se=0.04, psi_k=0.05, **kwargs
    ) -> temp_ground:
        """
        Virtual ground temperature calculation of ground according to ISO 13370-1:2017
        for salb-on-ground (sog) floor

        :param building_object: Building object create according to the method ``Building``or ``Buildings_from_dictionary``.
        :param lambda_gr: Ground conductivity [W/(m K)]. Defaults to
            ``building_parameters.construction.soil_conductivity_W_mK`` or 2.0.
        :param R_se: external surface resistance (for ground floor calculation). Default 0.04
        :param R_si: internal surface resistance (for ground floor calculation). Default 0.17
        :param psi_k: linear thermal transmittance associated with wall/floor junction [W/(m K)]. Default 0.05

        .. note:: Required parameters of building_object:

            * heating: TRUE or FALSE. Is there a heating system?
            * cooling: TRUE or FALSE. Is there a cooling system?
            * heating_setpoint: setpoint for the heating system (default 20degC)
            * cooling_setpoint: setpoint for cooling system (default 26degC)
            * latitude_deg: latitude of location in degrees
            * slab_on_ground_area: area of the building in contact with the ground
            * perimeter: perimeter of the building [m]
            * wall_thickness: thickness of the wall [m]
            * ground surface ``u_value``: air-to-slab transmittance, including the
              inside film and excluding the outside film and ground resistance
            * thermal_bridge_heat: Thermal bridges heat transfer coefficient - sum of thermal bridges (clause 6.6.5.3)
            * coldest_month: coldest month, if not provided automatically selected according to the hemisphere

        :return:
            * **R_gr_ve**: Thermal resistance of virtual layer (floor_slab)
            * **thermal_bridge_heat**: Heat transfer coefficient of overall thermal briges
            * **Theta_gr_ve**: Internal Temperature of the ground

        .. caution:: 
            The calculation is only for buildings with a ground floor slab. That is, in direct contact with the ground and not for unheated rooms.
            To be integrated: code related to different types of contacts based on the presence of an unheated room or other.

        .. note:: 
            Calculation of annual_mean_internal_temperature and its amplitude variations
            if heating and colling are selected:

                * the annual mean internal temperature is the average between Heating and Cooling setpoints
                * the amplitude variations is the mean of the difference between Heating and Cooling setpoints

            if not heating and cooling the value should be provided by the user:

                * if the user doesn't provide any value, the following values are used: 
                    * annual_mean_internal_temperature = 23 <- ((26 (standard C set point) + 20 (standard H setpoint))/2)
                    * amplitude_of_internal_temperature_variations = 3 <- (26-20)/2

        .. note:: 
            Defintion of the coldest month accoriding to the position.
            If the user doesn't provide a value between 1 (January) and 12 (Decemebr)
            the default values: 1 for northern hemisphere or 7 in southern hemisphere are used

        .. note::
            Optional override through ``building_parameters.simulation_options``:

                * ``ground_temperature_model = "iso13370"`` (default)
                * ``ground_temperature_model = "monthly"`` plus
                  ``ground_temperature_monthly = [T_jan, ..., T_dec]`` [degC]
                * ``ground_temperature_model = "energyplus"`` is still accepted
                  as backward-compatible alias of ``"monthly"``

        """

        # ============================
        #
        lambda_gr = _ground_soil_conductivity(building_object, lambda_gr)
        R_gr = 0.5 / lambda_gr  # thermal resistance of 0.5 m of ground [m2 K/W]

        ground_temperature_model = _resolve_ground_temperature_model(
            building_object,
            model_override=kwargs.get("ground_temperature_model"),
        )
        ground_temperature_monthly = None
        if ground_temperature_model == "monthly":
            ground_temperature_monthly = _resolve_ground_temperature_monthly(
                building_object,
                monthly_override=kwargs.get(
                    "ground_temperature_monthly",
                    kwargs.get("energyplus_ground_temperature_monthly"),
                ),
            )
            if ground_temperature_monthly is None:
                raise ValueError(
                    "ground_temperature_model='monthly' requires "
                    "simulation_options.ground_temperature_monthly with 12 monthly values [degC]."
                )

        # ============================
        # GET MIN, MAX AND MEAN of External temperature values at monthly(M) resolution
        path_weather_file_ = kwargs.get("path_weather_file")
        weather_source = kwargs.get("weather_source", "pvgis")
        sim_df = Calculation_ISO_52010(building_object, path_weather_file_, weather_source=weather_source).sim_df

        try:
            external_temperature_monthly_averages = sim_df["T2m"].resample("ME").mean()
            external_temperature_monthly_minima = sim_df["T2m"].resample("ME").min()
            external_temperature_monthly_maxima = sim_df["T2m"].resample("ME").max()
        except:
            external_temperature_monthly_averages = sim_df["T2m"].resample("M").mean()
            external_temperature_monthly_minima = sim_df["T2m"].resample("M").min()
            external_temperature_monthly_maxima = sim_df["T2m"].resample("M").max()

        # amplitude of external temperature variations
        amplitude_of_external_temperature_variations = (
            external_temperature_monthly_maxima - external_temperature_monthly_minima
        ).mean() / 2
        # annual mean of external temperature
        # Use monthly average external temperature as fallback
        annual_mean_external_temperature = (external_temperature_monthly_averages.mean())

        # ============================

        # ============================
        # For the Grins Beat project, we assume active heating and cooling setpoints
        annual_mean_internal_temperature = (
            building_object["building_parameters"]["temperature_setpoints"][
                "heating_setpoint"
            ]
            + building_object["building_parameters"]["temperature_setpoints"][
                "cooling_setpoint"
            ]
        ) / 2
        amplitude_of_internal_temperature_variations = (
            building_object["building_parameters"]["temperature_setpoints"][
                "cooling_setpoint"
            ]
            - building_object["building_parameters"]["temperature_setpoints"][
                "heating_setpoint"
            ]
        ) / 2
        
        # ============================

        # ============================

        coldest_month = 1
        building_object["building_parameters"]["coldest_month"] = coldest_month

        internal_temperature_by_month = np.zeros(12)
        for month in range(12):
            internal_temperature_by_month[month] = (
                annual_mean_internal_temperature
                - amplitude_of_internal_temperature_variations
                * np.cos(2 * np.pi * (month + 1 - coldest_month) / 12)
            )  # estimate
        # ============================

        # ============================
        # Total slab-on-ground area across all ground-contact surfaces.
        sog_area = _ground_contact_area(building_object)
        # ============================

        # ============================
        """
        Calculation of the perimeter.
        If the value is not provided by the user a rectangluar shape of the building is considered.
        The perimeter is calcuated according to the area of the south and east facade
        """
        
        exposed_perimeter = building_object["building"]["exposed_perimeter"]
        characteristic_floor_dimension = sog_area / (0.5 * exposed_perimeter)
        # ============================

        # ============================
        """
        Calculation of temperature of the ground using:
            1. the thermal Resistance (R) and Transmittance (U) of the floor
            2. External Temperature [degC]
        """
        wall_thickness = _wall_thickness_for_ground_m(building_object)
        slab = _uniform_slab_resistances(building_object)
        if slab is None:
            # Preserve the historical fallback for missing slab data and mixed
            # constructions, for which there is no per-floor ground geometry.
            r_air_to_slab = R_si + 5.3
            r_for_equivalent_thickness = 5.3 + R_se
        else:
            r_material, r_air_to_slab = slab
            r_for_equivalent_thickness = R_si + r_material + R_se

        # ISO 13370 §7.1, equations (3)–(5). The conventional films used for
        # the geometry calculation are separate from the RC films in F.1.
        equivalent_ground_thickness = wall_thickness + lambda_gr * r_for_equivalent_thickness

        if (
            equivalent_ground_thickness < characteristic_floor_dimension
        ):  # uninsulated and moderately insulated floors
            U_sog = (2 * lambda_gr/ (np.pi * characteristic_floor_dimension + equivalent_ground_thickness)
                * np.log(
                    np.pi * characteristic_floor_dimension / equivalent_ground_thickness
                    + 1
                )
            )  # thermal transmittance of slab on ground including effect of ground [W/(m2 K)]
        else:  # well-insulated floors
            U_sog = lambda_gr / (0.457 * characteristic_floor_dimension + equivalent_ground_thickness)

        # Annex F.1: subtract the series resistance already in the RC network.
        R_gr_ve_raw = 1 / U_sog - r_air_to_slab - R_gr
        steady_u = None
        if (not np.isfinite(R_gr_ve_raw)) or (R_gr_ve_raw <= 0.0):
            if slab is not None:
                warnings.warn(
                    "Ground geometry cannot be represented by the fixed 0.5 m soil layer and a positive virtual "
                    "resistance. The fallback boundary does not reproduce the ISO 13370 steady U.",
                    RuntimeWarning, stacklevel=2,
                )
            R_gr_ve = max(R_gr, 0.05)
        else:
            R_gr_ve = float(R_gr_ve_raw)
            if slab is not None:
                steady_u = float(U_sog)

        # Overall transmission coefficient of all thermal bridges [W/K].
        thermal_bridge_heat = _thermal_bridge_heat_transfer_coefficient(
            building_object,
            default_length_m=exposed_perimeter,
            default_psi_W_mK=psi_k,
        )

        # Calculation of steady-state  ground  heat  transfer  coefficients  are  related  to  the  ratio  of  equivalent  thickness
        # to  characteristic floor dimension, and the periodic heat transfer coefficients are related to the ratio
        # of equivalent thickness to periodic penetration depth
        steady_state_heat_transfer_coefficient = (
            sog_area * U_sog + exposed_perimeter * psi_k
        )  # [W/K]
        periodic_penetration_depth = 3.2  # [m]
        H_pi = (
            sog_area
            * lambda_gr
            / equivalent_ground_thickness
            * np.sqrt(
                2
                / (
                    np.float_power(
                        1 + periodic_penetration_depth / equivalent_ground_thickness, 2
                    )
                    + 1
                )
            )
        )  # periodic heat transfer coefficient related to internal temperature variations [W/K]
        H_pe = (
            0.37
            * exposed_perimeter
            * lambda_gr
            * np.log(periodic_penetration_depth / equivalent_ground_thickness + 1)
        )  # periodic heat transfer coefficient related to external temperature variations [W/K]
        annual_average_heat_flow_rate = steady_state_heat_transfer_coefficient * (
            annual_mean_internal_temperature - annual_mean_external_temperature
        )  # [W]
        periodic_heat_flow_due_to_internal_temperature_variation = np.zeros(12)
        a_tl = 0  # time lead of the heat flow cycle compared with that of the internal temperature [months]
        b_tl = 1  # time lag of the heat flow cycle compared with that of the external temperature [months]
        for month in range(12):
            periodic_heat_flow_due_to_internal_temperature_variation[month] = (
                -H_pi
                * amplitude_of_internal_temperature_variations
                * np.cos(2 * np.pi * (month + 1 - coldest_month + a_tl) / 12)
            )
        periodic_heat_flow_due_to_external_temperature_variation = np.zeros(12)
        for month in range(12):
            periodic_heat_flow_due_to_external_temperature_variation[month] = (
                H_pe
                * amplitude_of_external_temperature_variations
                * np.cos(2 * np.pi * (month + 1 - coldest_month - b_tl) / 12)
            )
        average_heat_flow_rate = (
            annual_average_heat_flow_rate
            + periodic_heat_flow_due_to_internal_temperature_variation
            + periodic_heat_flow_due_to_external_temperature_variation
        )
        Theta_gr_ve = internal_temperature_by_month - (
            average_heat_flow_rate
            - exposed_perimeter
            * psi_k
            * (annual_mean_internal_temperature - annual_mean_external_temperature)
        ) / (sog_area * U_sog)
        if ground_temperature_model == "monthly":
            Theta_gr_ve = ground_temperature_monthly.copy()

        return temp_ground(
            R_gr_ve=R_gr_ve,
            Theta_gr_ve=Theta_gr_ve,
            thermal_bridge_heat=thermal_bridge_heat,
            ground_contact_area=float(sog_area),
            soil_conductivity_W_mK=lambda_gr,
            steady_u_W_m2K=steady_u,
        )

    @classmethod
    def Weather_data_bui(cls, building_object, path_weather_file, weather_source="pvgis") -> simulation_df:
        """
        Get weather data for the building object.

        :param path_weather_file: path of the .epw weather file. (e.g (../User/documents/epw/athens.epw))

        :retrun: sim_df: dataframe with inputs for simulation having information of weather, occupancy, heating and cooling setpoint and setback
        """
        # WEATHER DATA
        if weather_source == "pvgis":
            sim_df = pd.DataFrame(Calculation_ISO_52010(building_object, path_weather_file, weather_source=weather_source).sim_df)
        
        elif weather_source == "epw":
            sim_df = pd.DataFrame(Calculation_ISO_52010(building_object, path_weather_file, weather_source=weather_source).sim_df)

        elif weather_source == "climatedata":
            sim_df = pd.DataFrame(Calculation_ISO_52010(building_object, path_weather_file, weather_source=weather_source).sim_df)
        
        sim_df.index = pd.DatetimeIndex(sim_df.index)
        
        return simulation_df(simulation_df=sim_df)
    
    @classmethod
    def transmission_heat_transfer_coefficient_ISO13789(cls, adj_zone, n_ue=None, qui=0):
        """Adjustment factor of a thermally unconditioned adjacent zone (ISO 52016-1, 6.4.5.4).

        Returns ``(H_ztu_tot, b_ztu, F_ztc_ztu)``.  ``H_ztu;e`` follows Formula (6)
        with ``c_ztu;ve = 0.5`` (Table B.5) unless ``n_ue`` is given, in which case the
        ISO 13789 ventilation term ``0.33 * V * n_ue`` is used (legacy behaviour).
        See :mod:`pybuildingenergy.source.unconditioned_zone_52016_1` for the full model
        (internal zone type, default ``b_ztu``, E.3 gains).
        """
        return legacy_iso13789_coefficients(adj_zone, n_ue=n_ue, qui=qui)


    @classmethod
    def _aggregate_single_zone_surfaces(cls, building_object, internal_branches):
        if not internal_branches:
            return cls._aggregate_surfaces_by_direction(building_object)
        surfaces = building_object["building_surface"]
        nodes = cls.Number_of_nodes_element(building_object) if surfaces else None
        active = [s for s, n in zip(surfaces, nodes.Pln) if n] if nodes is not None else []
        key = "radiative_heat_transfer_coefficient_internal"
        for branch in internal_branches:
            _apply_surface_heat_transfer_defaults(branch)
            azimuth, tilt = (branch["orientation"][k] for k in ("azimuth", "tilt"))
            branch["ISO52016_orientation_string"] = _classify_surface_orientation(azimuth, tilt)
        common = internal_branches[0][key]
        area = 0.0
        for surface in active + internal_branches:
            surface_area = float(surface["area"])
            if not np.isfinite(surface_area) or surface_area <= 0:
                raise ValueError("explicit_midplane requires positive finite active face areas")
            area += surface_area
            if not np.isfinite(common) or common < 0 or surface[key] != common:
                raise ValueError("explicit_midplane requires a common internal longwave coefficient")
        if not np.isfinite(area):
            raise ValueError("explicit_midplane requires finite total active face area")
        aggregated = cls._aggregate_surfaces_by_direction(building_object)
        surfaces = aggregated["building_surface"]
        for surface, count in zip(surfaces, cls.Number_of_nodes_element(aggregated).Pln if surfaces else ()):
            if count:
                # Keep the validated common value exactly after area-weighted aggregation.
                surface[key] = common
        aggregated["building_surface"] = surfaces + internal_branches
        return aggregated

    @classmethod
    def _aggregate_surfaces_by_direction(cls, building_object):
        """
        Collapse multiple surfaces that share the same direction into a single
        equivalent surface so transmission & solar terms are computed on aggregates.

        Key = (
            ISO52016_type_string,
            ISO52016_orientation_string,
            type,
            boundary,
            zone,
            adjacent_zone,
        )

        - Additive: area
        - Area-weighted: u_value, g_value, sky_view_factor,
                        h_conv/rad (int & ext), solar_absorptance,
                        thermal_capacity (areal heat capacity [J/(m2 K)])
        - Non-aggregated fields: keep first reasonable 'name' with a suffix
        """
        if not isinstance(building_object, dict):
            # Only implemented for dict-style building_object here
            return building_object

        # If the tags are not present yet, do nothing
        for s in building_object.get("building_surface", []):
            if "ISO52016_type_string" not in s or "ISO52016_orientation_string" not in s:
                return building_object

        from collections import defaultdict

        buckets = defaultdict(lambda: {
            "name": [],
            "type": None,
            "boundary": None,
            "zone": None,
            "adjacent_zone": None,
            "name_adj_zone": None,
            "orientation": None,
            "area": 0.0,
            "uA": 0.0,            # accumulator for U*A
            "gA": 0.0,            # accumulator for g*A (windows only)
            "svfA": 0.0,          # sky_view_factor * A
            "hciA": 0.0,          # convective int * A
            "hriA": 0.0,          # radiative  int * A
            "hceA": 0.0,          # convective ext * A
            "hreA": 0.0,          # radiative  ext * A
            "a_sol_A": 0.0,       # solar_absorptance * A
            "CthA": 0.0,          # thermal_capacity [J/(m2 K)] * A
            "ISO52016_type_string": None,
            "ISO52016_orientation_string": None,
            "width_sum": 0.0,
            "height_sum": 0.0,
            "parapet_sum": 0.0,
            "parapetA": 0.0,
            "ffrA": 0.0,          # frame_area_fraction * A (windows only)
            "has_ffr": False,
            "components": [],     # original windows: shading is evaluated per window (Formula 69)
        })

        for s in building_object["building_surface"]:
            tstr = s["ISO52016_type_string"]
            ostr = s["ISO52016_orientation_string"]
            bnd = str(s.get("boundary", "OUTDOORS")).upper()
            zone = s.get("zone", None)
            adjacent_zone = s.get("adjacent_zone", None)
            if adjacent_zone is None and str(s.get("boundary", "")).upper() in ("UNCONDITIONED", "ADJACENT"):
                adjacent_zone = s.get("name_adj_zone", None)
            # A movable shading device has a per-window, time-dependent state
            # (Annex G).  Do not merge it with another window: otherwise a
            # south-facing blind and shutter with different controls would be
            # incorrectly represented by one averaged control.
            movable_key = s.get("name", "surface") if (
                s.get("movable_shading") is not None or s.get("adaptive_envelope") is not None
            ) else None
            angular_spec = _angular_window_spec(s) if s.get("type") == "transparent" else None
            if angular_spec is not None:
                fw_key = ("angular", tuple(angular_spec[0]), tuple(angular_spec[1]), angular_spec[2])
            else:
                fw_key = (
                    float(s.get("solar_transmittance_correction_factor", 0.90))
                    if s.get("type") == "transparent"
                    else None
                )
            construction_class_key = s.get("construction_class", None)
            key = (
                tstr, ostr, s["type"], bnd, zone, adjacent_zone, movable_key, fw_key,
                construction_class_key,
            )

            A = float(s.get("area", 0.0))
            U = float(s.get("u_value", 0.0))
            width_ = float(s.get("width", 0.0))
            height_ = float(s.get("height", 0.0))
            parapet_ = float(s.get("parapet", 0.0))
            g = float(s.get("g_value", 0.0)) if s.get("type") == "transparent" else 0.0
            svf = float(s.get("sky_view_factor", 0.0))
            hci = float(s.get("convective_heat_transfer_coefficient_internal", 0.0))
            hri = float(s.get("radiative_heat_transfer_coefficient_internal", 0.0))
            hce = float(s.get("convective_heat_transfer_coefficient_external", 0.0))
            hre = float(s.get("radiative_heat_transfer_coefficient_external", 0.0))
            a_sol = float(s.get("solar_absorptance", 0.0))
            Cth = float(s.get("thermal_capacity", 0.0))

            b = buckets[key]
            b["name"].append(s.get("name", "surface"))
            b["type"] = s["type"]
            b["ISO52016_type_string"] = tstr
            b["ISO52016_orientation_string"] = ostr
            b["boundary"] = bnd
            b["zone"] = zone
            b["adjacent_zone"] = adjacent_zone
            if b["name_adj_zone"] is None and s.get("name_adj_zone", None) is not None:
                b["name_adj_zone"] = s.get("name_adj_zone")
            if b["orientation"] is None and isinstance(s.get("orientation", None), dict):
                b["orientation"] = copy.deepcopy(s["orientation"])
            if b.get("movable_shading") is None and s.get("movable_shading") is not None:
                b["movable_shading"] = copy.deepcopy(s["movable_shading"])
            if b.get("adaptive_envelope") is None and s.get("adaptive_envelope") is not None:
                b["adaptive_envelope"] = copy.deepcopy(s["adaptive_envelope"])
            if angular_spec is not None:
                if b.get(ANGULAR_G_KEY) is None:
                    b[ANGULAR_G_KEY] = copy.deepcopy(s[ANGULAR_G_KEY])
            elif b.get("solar_transmittance_correction_factor") is None and s.get("type") == "transparent":
                b["solar_transmittance_correction_factor"] = fw_key
            if b.get("construction_class") is None and construction_class_key is not None:
                b["construction_class"] = construction_class_key
            for _bk in ("convective_heat_transfer_coefficient_internal_b",
                        "radiative_heat_transfer_coefficient_internal_b"):
                if s.get(_bk) is not None:
                    b.setdefault(_bk + "_A", 0.0)
                    b.setdefault(_bk + "_area", 0.0)
                    b[_bk + "_A"] += float(s[_bk]) * A
                    b[_bk + "_area"] += A

            b["area"] += A
            b["uA"]   += U * A
            b["gA"]   += g * A
            b["svfA"] += svf * A
            b["hciA"] += hci * A
            b["hriA"] += hri * A
            b["hceA"] += hce * A
            b["hreA"] += hre * A
            b["a_sol_A"] += a_sol * A
            b["CthA"] += Cth * A
            b["width_sum"] += width_
            b["height_sum"] += height_
            b["parapet_sum"] += parapet_
            if b["type"] == "transparent":
                # Formula (69): the solar gain of window wi weighs g * A * (1 - F_fr)
                b["components"].append({
                    "name": s.get("name", "surface"),
                    "weight": max(0.0, g * A * (1.0 - _surface_frame_area_fraction(s))),
                    # fallback when the base g is zero (e.g. an adaptive window whose
                    # later state has g > 0): the shading factor stays geometric
                    "area_weight": max(0.0, A * (1.0 - _surface_frame_area_fraction(s))),
                })
                b["parapetA"] += parapet_ * A
                b["ffrA"] += _surface_frame_area_fraction(s) * A
                b["has_ffr"] = b["has_ffr"] or ("frame_area_fraction" in s)

        # Build new surfaces list
        new_surfaces = []
        for key, b in buckets.items():
            area_tot = float(b["area"])
            A = area_tot if area_tot > 0 else 1.0  # safety for area-weighted averages

            # Equivalent geometry for aggregated transparent surfaces:
            # assume side-by-side windows -> widths add; keep area coherence.
            if b["type"] == "transparent":
                width_equiv = float(b["width_sum"])
                if width_equiv > 0.0 and area_tot > 0.0:
                    height_equiv = area_tot / width_equiv
                else:
                    height_equiv = float(b["height_sum"])

                if area_tot > 0.0:
                    parapet_equiv = float(b["parapetA"]) / area_tot
                else:
                    parapet_equiv = float(b["parapet_sum"])
            else:
                width_equiv = float(b["width_sum"])
                height_equiv = float(b["height_sum"])
                parapet_equiv = float(b["parapet_sum"])

            agg = {
                "name": " + ".join(b["name"])[:120],  # trimmed
                "type": b["type"],
                "boundary": b["boundary"],
                "zone": b["zone"],
                "area": b["area"],
                "u_value": b["uA"] / A,
                "sky_view_factor": b["svfA"] / A,
                "solar_absorptance": b["a_sol_A"] / A,
                "thermal_capacity": b["CthA"] / A,
                "ISO52016_type_string": b["ISO52016_type_string"],
                "ISO52016_orientation_string": b["ISO52016_orientation_string"],
                # carry typical window fields if present (area-weighted g)
                "g_value": b["gA"] / A if b["type"] == "transparent" else 0.0,
                # re-attach heat transfer coefficients (area-weighted)
                "convective_heat_transfer_coefficient_internal": b["hciA"] / A,
                "radiative_heat_transfer_coefficient_internal": b["hriA"] / A,
                "convective_heat_transfer_coefficient_external": b["hceA"] / A,
                "radiative_heat_transfer_coefficient_external": b["hreA"] / A,
                "width": width_equiv,
                "height": height_equiv,
                "parapet": parapet_equiv,
            }
            if b["type"] == "transparent":
                agg["window_components"] = list(b["components"])
            if b["type"] == "transparent" and b["has_ffr"]:
                agg["frame_area_fraction"] = b["ffrA"] / A
            if b["type"] == "transparent" and area_tot > 0.0:
                # Formula (69) is linear in g * A * (1 - F_fr): choose the equivalent g so
                # that g_eq * A_tot * (1 - F_fr,eq) equals the sum over the windows.  The
                # area-weighted g times the area-weighted F_fr differs when the windows
                # have different g and frame fractions.
                one_minus_ffr = 1.0 - _surface_frame_area_fraction(agg)
                if one_minus_ffr > 0.0:
                    gf_sum = sum(c["weight"] for c in b["components"])
                    agg["g_value"] = gf_sum / (area_tot * one_minus_ffr)
            if b["type"] == "transparent" and b.get(ANGULAR_G_KEY) is not None:
                agg[ANGULAR_G_KEY] = b[ANGULAR_G_KEY]
            elif b["type"] == "transparent":
                agg["solar_transmittance_correction_factor"] = b.get(
                    "solar_transmittance_correction_factor", 0.90
                )
            if b.get("construction_class") is not None:
                agg["construction_class"] = b["construction_class"]
            for _bk in ("convective_heat_transfer_coefficient_internal_b",
                        "radiative_heat_transfer_coefficient_internal_b"):
                if b.get(_bk + "_A") is not None and b.get(_bk + "_area", 0.0) > 0.0:
                    agg[_bk] = b[_bk + "_A"] / b[_bk + "_area"]
            if b["adjacent_zone"] is not None:
                agg["adjacent_zone"] = b["adjacent_zone"]
            if b["name_adj_zone"] is not None:
                agg["name_adj_zone"] = b["name_adj_zone"]
            if b.get("movable_shading") is not None:
                agg["movable_shading"] = b["movable_shading"]
            if b.get("adaptive_envelope") is not None:
                agg["adaptive_envelope"] = b["adaptive_envelope"]

            # Preserve the first valid orientation seen in the bucket.
            if isinstance(b["orientation"], dict):
                agg["orientation"] = copy.deepcopy(b["orientation"])
            else:
                orientation_map = {
                    "HOR": {"azimuth": 0, "tilt": 0},
                    "NV": {"azimuth": 0, "tilt": 90},
                    "NEV": {"azimuth": 45, "tilt": 90},
                    "EV": {"azimuth": 90, "tilt": 90},
                    "SEV": {"azimuth": 135, "tilt": 90},
                    "SV": {"azimuth": 180, "tilt": 90},
                    "SWV": {"azimuth": 225, "tilt": 90},
                    "WV": {"azimuth": 270, "tilt": 90},
                    "NWV": {"azimuth": 315, "tilt": 90},
                }
                agg["orientation"] = orientation_map.get(
                    b["ISO52016_orientation_string"],
                    {"azimuth": 0, "tilt": 90},
                )

            new_surfaces.append(agg)

        # Return a shallow-copied object with compacted surfaces
        new_bui = dict(building_object)
        new_bui["building_surface"] = new_surfaces
        return new_bui

    
    
    @classmethod
    def generate_category_profile(
            cls,
            building_object,
            occupants_schedule_workdays,
            occupants_schedule_weekend,
            appliances_schedule_workdays,
            appliances_schedule_weekend,
            lighting_schedule_workdays,
            lighting_schedule_weekend,
        ):
        """
        Generate category_profiles using the profiles defined in the BUI if present.
        If there are NO ventilation/heating/cooling profiles, use the default
        OCCUPANCY profiles (based on building_type_class).
        :param building_object: building object
        :param occupants_schedule_workdays: occupants schedule workdays
        :param occupants_schedule_weekend: occupants schedule weekend
        :param appliances_schedule_workdays: appliances schedule workdays
        :param appliances_schedule_weekend: appliances schedule weekend
        :param lighting_schedule_workdays: lighting schedule workdays
        :param lighting_schedule_weekend: lighting schedule weekend

        :return: dict category_profiles
        """

        from .generate_profile import has_profile, normalize_profile

        bt = building_object["building"]["building_type_class"]
        bp = building_object["building_parameters"]
        gains = bp.get("internal_gains", []) or []

        def _default(workdays_map, weekend_map, name):
            """Default (weekday, weekend) profiles of the building type."""
            if bt not in workdays_map or bt not in weekend_map:
                raise KeyError(f"{name}: '{bt}' not present in default profiles.")
            return normalize_profile((workdays_map[bt], weekend_map[bt]), f"{name} default")

        def _from_bui(entry, name):
            """Profile given in the BUI, or None. Malformed profiles raise ValueError
            (up to 2.3.0 they silently fell back to the defaults)."""
            if not has_profile(entry):
                return None
            return normalize_profile(entry, name)

        def _gain(gname):
            for g in gains:
                if g.get("name") == gname:
                    return g
            return None

        occ = _from_bui(_gain("occupants"), "internal_gains.occupants") or _default(
            occupants_schedule_workdays, occupants_schedule_weekend, "occupancy"
        )
        app = _from_bui(_gain("appliances"), "internal_gains.appliances") or _default(
            appliances_schedule_workdays, appliances_schedule_weekend, "appliances"
        )
        lig = _from_bui(_gain("lighting"), "internal_gains.lighting") or _default(
            lighting_schedule_workdays, lighting_schedule_weekend, "lighting"
        )
        # Ventilation / heating / cooling: without a BUI profile, the occupancy profile.
        vent = _from_bui(bp.get("ventilation_profile"), "ventilation_profile") or copy.deepcopy(occ)
        heat = _from_bui(bp.get("heating_profile"), "heating_profile") or copy.deepcopy(occ)
        cool = _from_bui(bp.get("cooling_profile"), "cooling_profile") or copy.deepcopy(occ)

        category_profiles = {
            "ventilation": vent,
            "heating": heat,
            "cooling": cool,
            "occupancy": occ,
            "lighting": lig,
            "appliances": app,
        }

        return category_profiles

    @classmethod
    def simulate_envelope_multizone_free_floating(
        cls,
        building_object: dict,
        path_weather_file=None,
        weather_source="epw",
        include_solar=True,
        delta_Theta_er=11.0,
        dt_s=3600.0,
        warmup_hours=744,
        f_int_c=0.4,
        f_sol_c=0.1,
        use_profiles=True,
        include_internal_gains=True,
        include_ventilation=True,
        include_thermal_bridges=True,
        occupants_schedule_workdays=None,
        occupants_schedule_weekend=None,
        appliances_schedule_workdays=None,
        appliances_schedule_weekend=None,
        lighting_schedule_workdays=None,
        lighting_schedule_weekend=None,
        hvac_control_variable="operative",
        internal_convection_model=None,
        external_convection_model=None,
        external_convection_h_min=None,
        external_radiation_model=None,
        sky_temperature_model=None,
        external_emissivity_default=None,
        progress_log_every_steps=None,
        progress_logger=None,
        c_int_per_A_us=10000.0,
        validate=True,
        latent_options=None,
    ):
        """
        Multizone envelope simulation with coupled internal partitions and ideal HVAC.
        Supports profile-driven setpoints, internal gains and ventilation terms.

        Thermal coupling follows ISO 52016-1 Annex D (INTERNAL partitions, optional air flow
        between zones through ``building_object["interzone_airflows"]``, see
        :mod:`pybuildingenergy.source.multizone_52016_1`).  All zones are solved together in
        each hour (no previous-hour boundary condition, no oscillation), which deviates from
        the letter of D.2.  A zone with ``"free_floating": true`` never receives heating or
        cooling (a thermally unconditioned space modelled as a zone, 6.4.2.3).

        ``validate=True`` checks the input (zone names, partitions, air flows; errors raise
        ``ValueError``) and emits warnings for the zoning criteria of 6.4.2.

        ``c_int_per_A_us`` [J/(m2 K)] is the areal heat capacity of the zone air
        and furniture lumped in each zone air node (ISO 52016-1 default 10000),
        as in the single-zone core.

        Output columns per zone:
          - T_air_<zone>
          - T_rad_<zone>
          - T_op_<zone>
          - Q_HVAC_<zone>  [W, +heating, -cooling]
          - mode_<zone>    ["H", "C", "0"]
          - Phi_int_<zone> [W]
          - H_ve_<zone>    [W/K]
          - H_ground_<zone> [W/K, ground-equivalent conductance]
          - Q_ground_<zone> [W, +building -> ground, -ground -> building]
          - night_purge_factor_<zone>  [1.0 when inactive]
          - night_purge_active_<zone>  [0/1]

        Additional global columns when ground-contact surfaces are present:
          - T_ground_virtual [degC]
          - Q_ground_surface_<surface> [W, +building -> ground]
          - Q_opaque_inside_surface_<surface> [W, +surface -> zone]
            (an INTERNAL/zone-to-zone partition exports two such columns,
            one per side: ..._<surface>_to_<zone_A> and ..._to_<zone_B>)

        HVAC control variable:
          - "operative": setpoint check/enforcement on T_op (default).
          - "air":       setpoint check/enforcement on T_air (EnergyPlus-like thermostat variable).

        Internal convection model:
          - "table": fixed h_ci from surface/table defaults (default).
          - "tarp":  dynamic h_ci (TARP/Walton), evaluated from previous-step air/surface temperatures.

        External convection model:
          - "table": fixed h_ce from surface/table defaults (default).
          - "doe2":  EnergyPlus DOE-2 wind-dependent correlation.
          - "mowitt": MoWiTT model (often used for glazing).
          - "blast": BLAST mixed forced+natural approximation.
          - "simplecombined": simple linear model h_ce = 4 + 4 * v.

        External long-wave radiation model:
          - "table": fixed h_re from surface/table defaults (default ISO-like behavior).
          - "dynamic": dynamic h_re(T_surf, T_sky) with geometric sky/ground view factors.

        Progress logging:
          - set `progress_log_every_steps` to an integer > 0 to emit periodic progress messages.
          - `progress_logger` can be any callable accepting a single string.
        """
        from .generate_profile import HourlyProfileGenerator, resolve_holiday_calendar  # lazy

        reject_explicit_midplane_in_multizone(building_object)
        if validate and building_object.get("zones"):
            _mz_issues = _mz52016.validate_multizone_input(building_object)
            _mz52016.raise_on_errors(_mz_issues)
            _mz52016.emit_zoning_warnings(
                [i for i in _mz_issues if i.level == "WARN"]
                + _mz52016.check_zoning_rules(building_object)
            )

        # ------------------------
        # 0) Weather
        # ------------------------
        sim_df = cls().Weather_data_bui(
            building_object, path_weather_file, weather_source=weather_source
        ).simulation_df
        sim_df = sim_df.copy()
        sim_df.index = pd.DatetimeIndex(sim_df.index)
        sim_df = sim_df.loc[~sim_df.index.duplicated(keep="first")].copy()
        sim_df = sim_df.sort_index()
        T2m_arr = _series_to_float_array(sim_df, "T2m")

        # ------------------------
        # 0.1) Time profiles (occupancy/heating/cooling/ventilation)
        # ------------------------
        zones_for_profiles = building_object.get("zones", None)
        if not zones_for_profiles:
            zones_for_profiles = [
                {
                    "name": "main",
                    "net_floor_area": float(building_object["building"]["net_floor_area"]),
                }
            ]

        zone_profile_columns = [
            "occupancy_profile",
            "appliances_profile",
            "lighting_profile",
            "heating_profile",
            "cooling_profile",
            "ventilation_profile",
        ]
        zone_profiles = {
            str(z["name"]): pd.DataFrame(
                {
                    "occupancy_profile": np.ones(len(sim_df), dtype=float),
                    "appliances_profile": np.ones(len(sim_df), dtype=float),
                    "lighting_profile": np.ones(len(sim_df), dtype=float),
                    "heating_profile": np.ones(len(sim_df), dtype=float),
                    "cooling_profile": np.ones(len(sim_df), dtype=float),
                    "ventilation_profile": np.ones(len(sim_df), dtype=float),
                },
                index=sim_df.index,
            )
            for z in zones_for_profiles
        }

        if occupants_schedule_workdays is None:
            occupants_schedule_workdays = getattr(
                iso16798_profiles,
                "occupants_schedule_workdays",
                {"Residential_apartment": [1.0] * 24},
            )
        if occupants_schedule_weekend is None:
            occupants_schedule_weekend = getattr(
                iso16798_profiles,
                "occupants_schedule_weekend",
                {"Residential_apartment": [1.0] * 24},
            )
        if appliances_schedule_workdays is None:
            appliances_schedule_workdays = getattr(
                iso16798_profiles,
                "appliances_schedule_workdays",
                {"Residential_apartment": [1.0] * 24},
            )
        if appliances_schedule_weekend is None:
            appliances_schedule_weekend = getattr(
                iso16798_profiles,
                "appliances_schedule_weekend",
                {"Residential_apartment": [1.0] * 24},
            )
        if lighting_schedule_workdays is None:
            lighting_schedule_workdays = getattr(
                iso16798_profiles,
                "lighting_schedule_workdays",
                {"Residential_apartment": [1.0] * 24},
            )
        if lighting_schedule_weekend is None:
            lighting_schedule_weekend = getattr(
                iso16798_profiles,
                "lighting_schedule_weekend",
                {"Residential_apartment": [1.0] * 24},
            )

        _profile_keys = ("weekday", "weekend", "holiday", "periods", "hourly")

        def _clone_profile_dict(profile_dict):
            """Copy of the profile keys (weekday/weekend, periods, hourly), or None."""
            if not isinstance(profile_dict, dict):
                return None
            clone = {k: copy.deepcopy(profile_dict[k]) for k in _profile_keys if k in profile_dict}
            return clone or None

        def _upsert_internal_gain_profile(internal_gains_list, gain_name, profile_dict):
            profile_clone = _clone_profile_dict(profile_dict)
            if profile_clone is None:
                return
            for gain in internal_gains_list:
                if gain.get("name") == gain_name:
                    for k in _profile_keys:  # the zone profile replaces the whole schedule
                        gain.pop(k, None)
                    gain.update(profile_clone)
                    return
            internal_gains_list.append({"name": gain_name, **profile_clone})

        def _build_zone_profile_input(zone_obj):
            def _normalize_bt(bt_value):
                if bt_value is None:
                    return None
                bt_str = str(bt_value).strip()
                if bt_str == "" or bt_str.lower() in {"none", "null", "nan"}:
                    return None
                return bt_str

            zone_building_type = zone_obj.get(
                "building_type_class",
                building_object.get("building", {}).get("building_type_class"),
            )
            zone_building_type = _normalize_bt(zone_building_type) or "Residential_apartment"
            zone_profile_bui = {
                "building": {"building_type_class": zone_building_type},
                "building_parameters": copy.deepcopy(building_object.get("building_parameters", {})),
            }
            bp = zone_profile_bui["building_parameters"]
            bp.setdefault("internal_gains", [])

            for key in ("ventilation_profile", "heating_profile", "cooling_profile"):
                cloned = _clone_profile_dict(zone_obj.get(key))
                if cloned is not None:
                    bp[key] = cloned

            if isinstance(zone_obj.get("internal_gains"), list):
                bp["internal_gains"] = copy.deepcopy(zone_obj.get("internal_gains"))
            elif not isinstance(bp.get("internal_gains"), list):
                bp["internal_gains"] = []

            _upsert_internal_gain_profile(
                bp["internal_gains"],
                "occupants",
                zone_obj.get("occupants_profile", zone_obj.get("occupancy_profile")),
            )
            _upsert_internal_gain_profile(
                bp["internal_gains"],
                "appliances",
                zone_obj.get("appliances_profile"),
            )
            _upsert_internal_gain_profile(
                bp["internal_gains"],
                "lighting",
                zone_obj.get("lighting_profile", zone_obj.get("ligthing_profile")),
            )

            return zone_profile_bui

        def _align_profile_raw_to_weather(profile_raw: pd.DataFrame):
            if profile_raw is None or len(profile_raw) == 0:
                return None
            aligned = profile_raw.copy().reset_index(drop=True)
            target_len = len(sim_df)
            warmup_h = int(max(0, warmup_hours or 0))

            # Common case: weather has 13 months (Dec warm-up + full year), profile has 12 months.
            if warmup_h > 0 and (len(aligned) + warmup_h) == target_len and len(aligned) >= warmup_h:
                aligned = pd.concat([aligned.iloc[-warmup_h:].copy(), aligned], ignore_index=True)
            elif len(aligned) < target_len:
                reps = int(np.ceil(target_len / len(aligned)))
                aligned = pd.concat([aligned] * reps, ignore_index=True).iloc[:target_len].copy()
            elif len(aligned) > target_len:
                aligned = aligned.iloc[:target_len].copy()

            aligned.index = sim_df.index
            return aligned

        if use_profiles:
            holiday_calendar = resolve_holiday_calendar(building_object.get("building"))

            for zone_obj in zones_for_profiles:
                zname = str(zone_obj.get("name", "main"))
                if zname not in zone_profiles:
                    zone_profiles[zname] = pd.DataFrame(
                        {k: np.ones(len(sim_df), dtype=float) for k in zone_profile_columns},
                        index=sim_df.index,
                    )
                try:
                    profile_input = _build_zone_profile_input(zone_obj)
                    category_profiles = cls().generate_category_profile(
                        profile_input,
                        occupants_schedule_workdays,
                        occupants_schedule_weekend,
                        appliances_schedule_workdays,
                        appliances_schedule_weekend,
                        lighting_schedule_workdays,
                        lighting_schedule_weekend,
                    )
                    gen = HourlyProfileGenerator(
                        country=holiday_calendar.country,
                        region=holiday_calendar.region,
                        num_months=13,
                        category_profiles=category_profiles,
                    )
                    profile_raw = gen.generate()
                    aligned = _align_profile_raw_to_weather(profile_raw)
                    if aligned is None:
                        continue
                    for col in zone_profile_columns:
                        if col in aligned.columns:
                            arr = pd.to_numeric(aligned[col], errors="coerce").fillna(0.0).clip(lower=0.0)
                            zone_profiles[zname][col] = arr.values
                except ValueError:
                    raise  # malformed profile or holiday region: an input error, not a fallback
                except Exception as exc:
                    # Fallback to flat profiles for this zone only, but say so: a silent
                    # fallback hid a missing import (all zones flat 1.0) up to 2.2.0.
                    warnings.warn(
                        f"Zone '{zname}': hourly profiles could not be generated "
                        f"({type(exc).__name__}: {exc}); flat profiles (1.0) used.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue

        def _profile_value(zone_name: str, col: str, tstep: int, default: float = 1.0) -> float:
            if zone_name not in zone_profiles:
                zone_name = next(iter(zone_profiles.keys()), None)
            if zone_name is None:
                return float(default)
            zone_profile_df = zone_profiles[zone_name]
            if col not in zone_profile_df.columns:
                return float(default)
            v = float(zone_profile_df[col].iloc[tstep])
            if not np.isfinite(v):
                return float(default)
            return max(0.0, v)

        # ------------------------
        # 1) Zone indexing (air nodes)
        # ------------------------
        zones_input = building_object.get("zones", None)
        zones = copy.deepcopy(zones_input) if zones_input else None
        if not zones:
            zones = [
                {
                    "name": "main",
                    "net_floor_area": float(building_object["building"]["net_floor_area"]),
                }
            ]

        zone_names = [z["name"] for z in zones]
        Z = len(zone_names)
        z_idx = {name: i for i, name in enumerate(zone_names)}
        # Air flow between zones (Annex D.2 1): H_ve,z->y = rho c q.  _iz_state holds the
        # coupling matrix / source vector of the current hour (read by the HVAC balance).
        _iz_flows = _mz52016.parse_interzone_airflows(building_object)
        _iz_state = {"H": np.zeros((Z, Z), dtype=float), "S": np.zeros(Z, dtype=float)}
        _free_floating_z = np.array([bool(z.get("free_floating", False)) for z in zones], dtype=bool)
        # Shared generators (``building_object["generator_groups"]``): each group lists the zones
        # one generator serves and its heating/cooling power [W].  Every hour the power is
        # shared among the zones in proportion to their request of that hour; heating and
        # cooling requested together share the generator time in the order ``space_priority``.
        _gen_groups = []
        for _gk, _g in enumerate(building_object.get("generator_groups") or []):
            _zs = [str(_n) for _n in _g.get("zones", [])]
            _bad = [_n for _n in _zs if _n not in [str(z.get("name")) for z in zones]]
            if _bad or not _zs:
                raise ValueError(f"generator_groups[{_gk}]: unknown or missing zones {_bad or _zs}")
            _prio = str(_g.get("space_priority", "heating"))
            if _prio not in ("heating", "cooling", "larger"):
                raise ValueError(f"generator_groups[{_gk}]: space_priority must be heating, cooling or larger")
            _gen_groups.append({
                "zi": [i for i, z in enumerate(zones) if str(z.get("name")) in _zs],
                "H": float(_g.get("heating_capacity", np.inf)),
                "C": float(_g.get("cooling_capacity", np.inf)),
                "priority": _prio,
            })
        h_ci_model = _resolve_internal_convection_model(
            building_object,
            internal_convection_model,
        )
        h_ce_model = _resolve_external_convection_model(
            building_object,
            external_convection_model,
        )
        h_ce_min = _resolve_external_convection_h_min(
            building_object,
            external_convection_h_min,
        )
        h_re_model = _resolve_external_radiation_model(
            building_object,
            external_radiation_model,
        )
        sky_t_model = _resolve_sky_temperature_model(
            building_object,
            sky_temperature_model,
        )
        eps_ext_default = _resolve_default_external_emissivity(
            building_object,
            external_emissivity_default,
        )
        hvac_control_mode = str(hvac_control_variable).strip().lower()
        if hvac_control_mode not in ("operative", "air"):
            raise ValueError("hvac_control_variable must be 'operative' or 'air'")

        # setpoints/capacities/ventilation: zone override -> global fallback -> default
        global_sp = building_object.get("building_parameters", {}).get("temperature_setpoints", {})
        global_caps = building_object.get("building_parameters", {}).get("system_capacities", {})
        global_vent = building_object.get("building_parameters", {}).get("ventilation", {})
        def _normalize_building_type(bt_value):
            if bt_value is None:
                return None
            bt_str = str(bt_value).strip()
            if bt_str == "" or bt_str.lower() in {"none", "null", "nan"}:
                return None
            return bt_str

        global_building_type = _normalize_building_type(
            building_object.get("building", {}).get("building_type_class")
        )
        if global_building_type is None:
            global_building_type = "Residential_apartment"

        def _zone_sp(zone_obj, key, default):
            if key in zone_obj and zone_obj[key] is not None:
                return float(zone_obj[key])
            if key in global_sp and global_sp[key] is not None:
                return float(global_sp[key])
            return float(default)

        def _zone_cap(zone_obj, key, default=np.inf):
            if key in zone_obj and zone_obj[key] is not None:
                return max(0.0, float(zone_obj[key]))
            if key in global_caps and global_caps[key] is not None:
                return max(0.0, float(global_caps[key]))
            return float(default)

        def _zone_vent(zone_obj, key, default):
            if key in zone_obj and zone_obj[key] is not None:
                return zone_obj[key]
            if key in global_vent and global_vent[key] is not None:
                return global_vent[key]
            return default

        for zone in zones:
            zone.setdefault("heating_setpoint", _zone_sp(zone, "heating_setpoint", 20.0))
            zone.setdefault("cooling_setpoint", _zone_sp(zone, "cooling_setpoint", 26.0))
            zone.setdefault("heating_setback", _zone_sp(zone, "heating_setback", 16.0))
            zone.setdefault("cooling_setback", _zone_sp(zone, "cooling_setback", 30.0))
            zone.setdefault("heating_capacity", _zone_cap(zone, "heating_capacity", np.inf))
            zone.setdefault("cooling_capacity", _zone_cap(zone, "cooling_capacity", np.inf))
            zone_bt = _normalize_building_type(zone.get("building_type_class", global_building_type))
            zone["building_type_class"] = zone_bt if zone_bt is not None else global_building_type
            zone.setdefault("ventilation_type", _zone_vent(zone, "ventilation_type", "none"))
            zone.setdefault("flow_rate_per_person", float(_zone_vent(zone, "flow_rate_per_person", 0.0)))
            zone.setdefault(
                "custom_heat_transfer_coefficient_ventilation",
                float(_zone_vent(zone, "custom_heat_transfer_coefficient_ventilation", 0.0)),
            )
            zone.setdefault(
                "infiltration_flow_per_exterior_area_m3_s_m2",
                float(_zone_vent(zone, "infiltration_flow_per_exterior_area_m3_s_m2", 0.0)),
            )
            zone.setdefault(
                "infiltration_coeff_constant",
                float(_zone_vent(zone, "infiltration_coeff_constant", 0.0)),
            )
            zone.setdefault(
                "infiltration_coeff_temperature",
                float(_zone_vent(zone, "infiltration_coeff_temperature", 0.0)),
            )
            zone.setdefault(
                "infiltration_coeff_velocity",
                float(_zone_vent(zone, "infiltration_coeff_velocity", 0.0)),
            )
            zone.setdefault(
                "infiltration_coeff_velocity_squared",
                float(_zone_vent(zone, "infiltration_coeff_velocity_squared", 0.0)),
            )
            zone.setdefault(
                "infiltration_include_transparent_area",
                bool(_zone_vent(zone, "infiltration_include_transparent_area", True)),
            )
            zone.setdefault(
                "infiltration_exterior_area_mode",
                str(_zone_vent(zone, "infiltration_exterior_area_mode", "outdoors_only")),
            )
            zone.setdefault(
                "infiltration_wind_reduction_factor",
                float(_zone_vent(zone, "infiltration_wind_reduction_factor", 1.0)),
            )
            zone.setdefault(
                "infiltration_effective_leakage_area_m2",
                float(_zone_vent(zone, "infiltration_effective_leakage_area_m2", 0.0)),
            )
            zone.setdefault(
                "infiltration_stack_coefficient",
                float(_zone_vent(zone, "infiltration_stack_coefficient", 0.0)),
            )
            zone.setdefault(
                "infiltration_wind_coefficient",
                float(_zone_vent(zone, "infiltration_wind_coefficient", 0.0)),
            )
            zone.setdefault(
                "infiltration_schedule_multiplier",
                float(_zone_vent(zone, "infiltration_schedule_multiplier", 1.0)),
            )

        # ------------------------
        # 2) Surface preprocessing
        # ------------------------
        surfaces = building_object["building_surface"]
        Nsurf = len(surfaces)

        # Keep compatibility with existing helper methods:
        # OP/W for outdoors, GR for ground, AD for adiabatic, ADJ for internal partition
        for surf in surfaces:
            bnd = surf.get("boundary", "OUTDOORS").upper()
            if bnd == "GROUND":
                surf["ISO52016_type_string"] = "GR"
            elif bnd == "ADIABATIC":
                surf["ISO52016_type_string"] = "AD"
            elif bnd in ("INTERNAL", "UNCONDITIONED", "ADJACENT"):
                surf["ISO52016_type_string"] = "ADJ"
            else:
                surf["ISO52016_type_string"] = (
                    "W" if surf.get("type", "").lower() == "transparent" else "OP"
                )

        def _orientation_string(surf):
            ori_existing = str(surf.get("ISO52016_orientation_string", "")).upper()
            if ori_existing in {"HOR"} | set(_ORIENTATION_LABELS_8):
                return ori_existing
            ori = surf.get("orientation", {}) or {}
            az = ori.get("azimuth", None)
            tilt = ori.get("tilt", None)
            try:
                az_f = float(az) % 360.0
                tilt_f = float(tilt)
            except Exception:
                return "SV"
            return _classify_surface_orientation(az_f, tilt_f, fallback_vertical_label="SV")

        # coefficients and orientation defaults
        for surf in surfaces:
            surf.setdefault("sky_view_factor", 0.0)
            surf["ISO52016_orientation_string"] = _orientation_string(surf)
            _apply_surface_heat_transfer_defaults(surf)

        # Keep link to pre-aggregation windows so multizone transmitted solar gains
        # can use area-weighted shading factors from per-window W_<name> columns.
        shading_components_by_zone_orientation = {}
        for surf in surfaces:
            if str(surf.get("type", "")).lower() != "transparent":
                continue
            if str(surf.get("boundary", "OUTDOORS")).upper() != "OUTDOORS":
                continue
            win_name = str(surf.get("name", "")).strip()
            if not win_name:
                continue
            try:
                win_area = float(surf.get("area", 0.0))
            except Exception:
                continue
            if not np.isfinite(win_area) or win_area <= 0.0:
                continue
            zname = surf.get("zone", zone_names[0])
            if zname not in z_idx:
                zname = zone_names[0]
            ori = str(surf.get("ISO52016_orientation_string", "SV")).upper()
            key = (zname, ori)
            shading_components_by_zone_orientation.setdefault(key, []).append((win_name, win_area))

        # Keep alignment with single-zone core:
        # aggregate surfaces with equal ISO type/orientation while preserving
        # zone/boundary partitioning.
        building_object = cls()._aggregate_surfaces_by_direction(building_object)
        surfaces = building_object["building_surface"]
        Nsurf = len(surfaces)

        def _get(surf, key, default):
            value = surf.get(key, None)
            return float(value) if value is not None else float(default)

        # ------------------------
        # 3) Nodes for surfaces
        # ------------------------
        nodes = cls().Number_of_nodes_element(building_object)

        # force boundary ADIABATIC -> 0 nodes
        for i, surf in enumerate(surfaces):
            if surf.get("boundary", "").upper() == "ADIABATIC":
                nodes.Pln[i] = 0

        # rebuild PlnSum and Rn coherently
        PlnSum = np.array([0] * Nsurf, dtype=int)
        for i in range(1, Nsurf):
            PlnSum[i] = PlnSum[i - 1] + int(nodes.Pln[i - 1])
        Rn = int(PlnSum[-1] + int(nodes.Pln[-1]) + 1)
        nodes.PlnSum = PlnSum
        nodes.Rn = Rn

        # ------------------------
        # 4) Coefficients (ISO52016)
        # ------------------------
        has_ground = any(surf["ISO52016_type_string"] == "GR" for surf in surfaces)
        t_Th = (
            cls().Temp_calculation_of_ground(
                building_object,
                path_weather_file=path_weather_file,
                weather_source=weather_source,
            )
            if has_ground
            else None
        )
        h_pli_eli = cls().Conductance_node_of_element(building_object).h_pli_eli
        kappa_pli_eli = cls().Areal_heat_capacity_of_element(building_object).kappa_pli_eli
        a_sol_pli_eli = cls().Solar_absorption_of_element(building_object).a_sol_pli_eli

        # ------------------------
        # 5) Total system size: air nodes + surface nodes
        # ------------------------
        Ntot = Z + (nodes.Rn - 1)

        def _sys_row_from_surface_ri(ri: int) -> int:
            return Z + (ri - 1)  # ri in [1..Rn-1]

        # ------------------------
        # 6) Initial conditions
        # ------------------------
        Tstepn = len(sim_df)
        Theta = np.full((Ntot,), 20.0, dtype=float)  # state at t-1
        zone_output_buffers = []
        for name in zone_names:
            zone_output_buffers.append(
                {
                    "name": name,
                    "zi": int(z_idx[name]),
                    "T_air": np.empty(Tstepn, dtype=float),
                    "T_rad": np.empty(Tstepn, dtype=float),
                    "T_op": np.empty(Tstepn, dtype=float),
                    "Q_HVAC": np.empty(Tstepn, dtype=float),
                    "mode": np.empty(Tstepn, dtype=object),
                    "Phi_int": np.empty(Tstepn, dtype=float),
                    "H_ve": np.empty(Tstepn, dtype=float),
                    "S_ve": np.empty(Tstepn, dtype=float),
                    "T_ve_source_eq": np.full(Tstepn, np.nan, dtype=float),
                    "Q_ve": np.empty(Tstepn, dtype=float),
                    "Q_ve_interzone": np.zeros(Tstepn, dtype=float),
                    "H_ground": np.empty(Tstepn, dtype=float),
                    "Q_ground": np.empty(Tstepn, dtype=float),
                    "night_purge_factor": np.empty(Tstepn, dtype=float),
                    "night_purge_active": np.empty(Tstepn, dtype=np.int8),
                    "T_set_H": np.full(Tstepn, np.nan, dtype=float),
                    "T_set_C": np.full(Tstepn, np.nan, dtype=float),
                    "Q_HVAC_req": np.zeros(Tstepn, dtype=float),
                    "cap_limited": np.zeros(Tstepn, dtype=np.int8),
                }
            )

        # Per-zone AHU output buffers: keyed by (zone_index, component_name).
        # Populated lazily on first encounter. Keys are the _AHU_DIAG_SPEC column prefixes,
        # so the multizone output schema matches _ahu_coll_to_columns (legacy/causal paths).
        _ahu_buffers: dict = {}  # (zi, comp_name) -> {col_pfx: np.array}

        # ------------------------
        # 7) Ground virtual temperature (optional)
        # ------------------------
        ground_links, zone_h_ground = _build_multizone_ground_flux_links(
            surfaces=surfaces,
            nodes=nodes,
            zone_names=zone_names,
            z_idx=z_idx,
            ground_data=t_Th,
            sys_row_from_surface_ri=_sys_row_from_surface_ri,
        )
        ground_temperature_buffer = np.full(Tstepn, np.nan, dtype=float)
        ground_surface_output_buffers = [
            {
                "surface_token": str(link["surface_token"]),
                "Q_ground": np.empty(Tstepn, dtype=float),
            }
            for link in ground_links
        ]
        opaque_inside_links = _build_multizone_opaque_inside_flux_links(
            surfaces=surfaces,
            nodes=nodes,
            zone_names=zone_names,
            z_idx=z_idx,
            sys_row_from_surface_ri=_sys_row_from_surface_ri,
            h_pli_eli=h_pli_eli,
        )
        opaque_inside_surface_output_buffers = [
            {
                "surface_token": str(link["surface_token"]),
                "Q_inside": np.empty(Tstepn, dtype=float),
            }
            for link in opaque_inside_links
        ]

        # Thermal bridges distributed by zone area share
        zone_area_vec = np.array([float(z.get("net_floor_area", 50.0)) for z in zones], dtype=float)
        zone_area_tot = float(np.sum(zone_area_vec)) if float(np.sum(zone_area_vec)) > 0 else 1.0
        H_tb_tot = float(t_Th.thermal_bridge_heat) if (t_Th is not None and include_thermal_bridges) else 0.0
        H_tb_zone = H_tb_tot * (zone_area_vec / zone_area_tot)
        C_air_zone = float(c_int_per_A_us) * zone_area_vec
        # Align with core behavior: adiabatic element capacity is lumped in zone air node once.
        C_ad_zone = np.zeros(Z, dtype=float)
        for surf in surfaces:
            if surf.get("ISO52016_type_string") != "AD":
                continue
            zname = surf.get("zone", zone_names[0])
            if zname in z_idx:
                kappa_ad = float(surf.get("thermal_capacity", 0.0))  # [J/(m2 K)]
                area_ad = float(surf.get("area", 1.0))               # [m2]
                if np.isfinite(kappa_ad) and np.isfinite(area_ad) and area_ad > 0.0:
                    C_ad_zone[z_idx[zname]] += kappa_ad * area_ad    # [J/K]
        C_air_zone += C_ad_zone

        # Internal-node maps for radiative distribution of transmitted solar gains.
        zone_rad_nodes = [[] for _ in range(Z)]  # (row, area)
        zone_rad_area = np.zeros(Z, dtype=float)
        for Eli, surf in enumerate(surfaces):
            n_nodes = int(nodes.Pln[Eli])
            if n_nodes == 0:
                continue
            area_s = float(surf.get("area", 0.0))
            zA = surf.get("zone", zone_names[0])
            if zA in z_idx:
                r_in = _sys_row_from_surface_ri(1 + nodes.PlnSum[Eli] + (n_nodes - 1))
                ziA = z_idx[zA]
                zone_rad_nodes[ziA].append((r_in, area_s))
                zone_rad_area[ziA] += area_s
            if surf.get("boundary", "OUTDOORS").upper() == "INTERNAL":
                zB = surf.get("adjacent_zone", None)
                if zB in z_idx:
                    r_out = _sys_row_from_surface_ri(1 + nodes.PlnSum[Eli] + 0)
                    ziB = z_idx[zB]
                    zone_rad_nodes[ziB].append((r_out, area_s))
                    zone_rad_area[ziB] += area_s

        # Zone-facing surface nodes used for long-wave radiative exchange between surfaces.
        # Entries are (row, area, h_ri_face), with coefficients on the side facing that zone.
        zone_radiative_faces = [[] for _ in range(Z)]
        zone_radiative_area = np.zeros(Z, dtype=float)
        for Eli, surf in enumerate(surfaces):
            n_nodes = int(nodes.Pln[Eli])
            if n_nodes == 0:
                continue
            area_s = float(surf.get("area", 0.0))
            if area_s <= 0.0:
                continue

            h_ri_a = _get(
                surf,
                "radiative_heat_transfer_coefficient_internal",
                _surface_heat_transfer_default_value(
                    surf,
                    "radiative_heat_transfer_coefficient_internal",
                ),
            )
            zA = surf.get("zone", zone_names[0])
            if zA in z_idx:
                r_in = _sys_row_from_surface_ri(1 + nodes.PlnSum[Eli] + (n_nodes - 1))
                ziA = z_idx[zA]
                zone_radiative_faces[ziA].append((r_in, area_s, h_ri_a))
                zone_radiative_area[ziA] += area_s

            if surf.get("boundary", "OUTDOORS").upper() == "INTERNAL":
                zB = surf.get("adjacent_zone", None)
                if zB in z_idx:
                    # internal surface also on the side of the adjacent simulated zone
                    h_rb = _partition_side_b_coefficients(surf)[1]
                    r_out = _sys_row_from_surface_ri(1 + nodes.PlnSum[Eli] + 0)
                    ziB = z_idx[zB]
                    zone_radiative_faces[ziB].append((r_out, area_s, h_rb))
                    zone_radiative_area[ziB] += area_s

        # Dynamic air/surface links used in zone air balances.
        # With TARP, h_ci is re-evaluated every timestep from previous temperatures.
        def _build_zone_air_links_from_theta(theta_ref: np.ndarray):
            zone_air_links_t = [[] for _ in range(Z)]  # (surface_row, h_tot_WK)
            h_ci_internal_t = np.full(Nsurf, np.nan, dtype=float)
            h_ci_side_b_t = np.full(Nsurf, np.nan, dtype=float)   # INTERNAL partitions, zone B face

            for Eli, surf in enumerate(surfaces):
                n_nodes = int(nodes.Pln[Eli])
                if n_nodes == 0:
                    continue
                area_s = float(surf.get("area", 0.0))
                if area_s <= 0.0:
                    continue

                h_ci_tab = _get(
                    surf,
                    "convective_heat_transfer_coefficient_internal",
                    _surface_heat_transfer_default_value(
                        surf,
                        "convective_heat_transfer_coefficient_internal",
                    ),
                )
                zA = surf.get("zone", zone_names[0])
                if zA in z_idx:
                    r_in = _sys_row_from_surface_ri(1 + nodes.PlnSum[Eli] + (n_nodes - 1))
                    h_ci_a = _internal_h_ci_value(
                        surf,
                        h_ci_model,
                        t_air_c=float(theta_ref[z_idx[zA]]),
                        t_surf_c=float(theta_ref[r_in]),
                        fallback_h_ci=h_ci_tab,
                    )
                    h_ci_internal_t[Eli] = h_ci_a
                    # Long-wave radiation is handled separately by
                    # _add_zone_longwave_radiative_exchange().
                    h_tot_a = h_ci_a * area_s
                    zone_air_links_t[z_idx[zA]].append((r_in, h_tot_a))

                if surf.get("boundary", "OUTDOORS").upper() == "INTERNAL":
                    zB = surf.get("adjacent_zone", None)
                    if zB in z_idx:
                        r_out = _sys_row_from_surface_ri(1 + nodes.PlnSum[Eli] + 0)
                        # same convection model as the zone-A face (TARP or table), seen from
                        # zone B: reversed tilt for floors/ceilings
                        _tilt_b = 180.0 - _surface_tilt_for_internal_convection(surf)
                        h_cb = _internal_h_ci_value(
                            {"orientation": {"tilt": _tilt_b}},
                            h_ci_model,
                            t_air_c=float(theta_ref[z_idx[zB]]),
                            t_surf_c=float(theta_ref[r_out]),
                            fallback_h_ci=_partition_side_b_coefficients(surf)[0],
                        )
                        h_ci_side_b_t[Eli] = h_cb
                        h_tot_b = h_cb * area_s
                        zone_air_links_t[z_idx[zB]].append((r_out, h_tot_b))

            zone_hsurf_sum_t = np.array(
                [sum(float(h) for _, h in links) for links in zone_air_links_t],
                dtype=float,
            )
            return zone_air_links_t, zone_hsurf_sum_t, h_ci_internal_t, h_ci_side_b_t

        def _zone_radiant_temperature(theta_vec: np.ndarray) -> np.ndarray:
            t_rad = np.zeros(Z, dtype=float)
            for zi in range(Z):
                area_tot = float(zone_rad_area[zi])
                if area_tot <= 0.0:
                    t_rad[zi] = float(theta_vec[zi])
                    continue
                num = 0.0
                for (R_surf, area_surf) in zone_rad_nodes[zi]:
                    if R_surf < 0 or R_surf >= len(theta_vec):
                        continue
                    num += float(area_surf) * float(theta_vec[R_surf])
                t_rad[zi] = num / area_tot
            return t_rad

        def _zone_air_radiant_operative(theta_vec: np.ndarray):
            t_air = np.asarray(theta_vec[:Z], dtype=float)
            t_rad = _zone_radiant_temperature(theta_vec)
            t_op = 0.5 * (t_air + t_rad)
            return t_air, t_rad, t_op

        def _apply_operative_setpoint_constraint(
            A_mat: np.ndarray,
            B_vec: np.ndarray,
            zi: int,
            t_set: float,
        ) -> None:
            A_mat[zi, :] = 0.0
            area_tot = float(zone_rad_area[zi])
            if area_tot <= 0.0 or len(zone_rad_nodes[zi]) == 0:
                # Fallback for zones without radiative faces.
                A_mat[zi, zi] = 1.0
                B_vec[zi] = float(t_set)
                return

            # Enforce operative setpoint:
            # T_air + T_rad = 2*T_set, where
            # T_rad = sum_j(w_j * T_surf_j), w_j = A_j / A_tot.
            A_mat[zi, zi] = 1.0
            for (R_surf, area_surf) in zone_rad_nodes[zi]:
                if float(area_surf) <= 0.0:
                    continue
                A_mat[zi, R_surf] += float(area_surf) / area_tot
            B_vec[zi] = 2.0 * float(t_set)

        def _apply_air_setpoint_constraint(
            A_mat: np.ndarray,
            B_vec: np.ndarray,
            zi: int,
            t_set: float,
        ) -> None:
            A_mat[zi, :] = 0.0
            A_mat[zi, zi] = 1.0
            B_vec[zi] = float(t_set)

        # Per-zone proxy objects for internal gains / ventilation models
        zone_surfaces = {name: [] for name in zone_names}
        for surf in surfaces:
            zn = surf.get("zone", zone_names[0])
            bnd = surf.get("boundary", "OUTDOORS").upper()
            if zn in zone_surfaces and bnd != "INTERNAL":
                zone_surfaces[zn].append(surf)

        internal_gains_input = building_object.get("building_parameters", {}).get("internal_gains", [])
        zone_proxies = {}
        for zone in zones:
            zname = zone["name"]
            bld = dict(building_object.get("building", {}))
            bld["net_floor_area"] = float(zone.get("net_floor_area", 50.0))
            bld["zone_name"] = zname
            if zone.get("building_type_class") is not None:
                bld["building_type_class"] = zone.get("building_type_class")
            zone_internal_gains = zone.get("internal_gains", internal_gains_input)
            zone_vent_params = {
                "ventilation_type": str(zone.get("ventilation_type", "none")).strip().lower(),
                "flow_rate_per_person": float(zone.get("flow_rate_per_person", 0.0)),
                "custom_heat_transfer_coefficient_ventilation": float(
                    zone.get("custom_heat_transfer_coefficient_ventilation", 0.0)
                ),
                "infiltration_flow_per_exterior_area_m3_s_m2": float(
                    zone.get("infiltration_flow_per_exterior_area_m3_s_m2", 0.0)
                ),
                "infiltration_coeff_constant": float(zone.get("infiltration_coeff_constant", 0.0)),
                "infiltration_coeff_temperature": float(zone.get("infiltration_coeff_temperature", 0.0)),
                "infiltration_coeff_velocity": float(zone.get("infiltration_coeff_velocity", 0.0)),
                "infiltration_coeff_velocity_squared": float(
                    zone.get("infiltration_coeff_velocity_squared", 0.0)
                ),
                "infiltration_include_transparent_area": bool(
                    zone.get("infiltration_include_transparent_area", True)
                ),
                "infiltration_exterior_area_mode": str(
                    zone.get("infiltration_exterior_area_mode", "outdoors_only")
                ),
                "infiltration_wind_reduction_factor": float(
                    zone.get("infiltration_wind_reduction_factor", 1.0)
                ),
                "infiltration_effective_leakage_area_m2": float(
                    zone.get("infiltration_effective_leakage_area_m2", 0.0)
                ),
                "infiltration_stack_coefficient": float(
                    zone.get("infiltration_stack_coefficient", 0.0)
                ),
                "infiltration_wind_coefficient": float(
                    zone.get("infiltration_wind_coefficient", 0.0)
                ),
                "infiltration_schedule_multiplier": float(
                    zone.get("infiltration_schedule_multiplier", 1.0)
                ),
            }
            # Components: zone-local overrides global; global is the fallback
            _zone_vent_obj = zone.get("ventilation", {})
            if isinstance(_zone_vent_obj, dict) and "components" in _zone_vent_obj:
                zone_vent_params["components"] = _zone_vent_obj["components"]
            elif "components" in global_vent:
                zone_vent_params["components"] = global_vent["components"]

            # Store zone-specific volume so constant_ach uses per-zone air not
            # building-total air.  Must be set before building the proxy so the
            # bld dict carries the correct value.
            _zone_vol_raw = (
                zone.get("zone_volume_m3")
                or zone.get("zone_volume")
                or zone.get("volume")
            )
            if _zone_vol_raw is not None:
                bld["zone_volume_m3"] = float(_zone_vol_raw)

            zone_proxies[zname] = {
                "zone_name": zname,
                "building": bld,
                "building_surface": list(zone_surfaces.get(zname, [])),
                "internal_gains": copy.deepcopy(zone_internal_gains),
                "building_parameters": {"ventilation": zone_vent_params},
            }

        def _zone_internal_gain_w(zone_obj: dict, tstep: int) -> float:
            if not include_internal_gains:
                return 0.0

            bt = zone_obj.get("building_type_class", None)
            if bt is None:
                return 0.0

            # fallback to first known type if an unknown building class is provided
            if "internal_gains_occupants" in globals() and bt not in internal_gains_occupants:
                bt = next(iter(internal_gains_occupants.keys()), None)
            if bt is None:
                return 0.0

            zname = str(zone_obj.get("name", zone_names[0]))
            if zname not in zone_proxies:
                zname = zone_names[0]
            a_use = float(zone_obj.get("net_floor_area", 50.0))
            h_occ = _profile_value(zname, "occupancy_profile", tstep, 1.0)
            h_app = _profile_value(zname, "appliances_profile", tstep, 1.0)
            h_light = 0.0 if zone_obj.get("daylight_lighting") is not None else _profile_value(zname, "lighting_profile", tstep, 1.0)
            try:
                phi = VentilationInternalGains(zone_proxies[zname]).internal_gains(
                    building_type_class=bt,
                    a_use=a_use,
                    unconditioned_zones_nearby=False,
                    h_occup=h_occ,
                    h_app=h_app,
                    h_light=h_light,
                )
            except Exception:
                phi = 0.0
            phi = float(phi) if np.isfinite(phi) else 0.0
            return max(0.0, phi)

        def _zone_ventilation_h_wk(
            zone_obj: dict,
            theta_air_prev: float,
            tstep: int,
            T_out: float,
        ) -> tuple:  # (VentilationBoundary, float, int, dict)
            _empty = VentilationBoundary(streams=())
            _empty_ahu: dict = {}
            if not include_ventilation:
                return _empty, 1.0, 0, _empty_ahu

            zname = str(zone_obj.get("name", zone_names[0]))
            if zname not in zone_proxies:
                zname = zone_names[0]

            proxy = zone_proxies[zname]
            vent_cfg = proxy.get("building_parameters", {}).get("ventilation", {})
            vent_type = str(vent_cfg.get("ventilation_type", "none")).strip().lower()
            has_components = "components" in vent_cfg

            if not has_components and vent_type in ("none", "off", "disabled", ""):
                return _empty, 1.0, 0, _empty_ahu

            ws = float(sim_df["WS10m"].iloc[tstep]) if "WS10m" in sim_df.columns else 0.0
            profile_mult = _profile_value(zname, "ventilation_profile", tstep, 1.0)

            # Zone volume: zone-specific keys only; do NOT fall back to the
            # global building volume (proxy["building"] is a copy of the global
            # building dict and would give full-building air to every zone).
            _bld = proxy.get("building", {})
            zone_vol = float(
                zone_obj.get("zone_volume_m3")
                or zone_obj.get("zone_volume")
                or zone_obj.get("volume")
                or _bld.get("zone_volume_m3")  # set from zone data during proxy build
                or 0.0
            )

            # Per-component schedules: each component may have a "profile" key.
            # Components without a profile key run at full capacity (1.0), so
            # infiltration remains active independently of AHU schedules.
            _comp_mult: dict = {}
            for _comp in vent_cfg.get("components", []):
                _cname = str(_comp.get("name", "")).strip()
                if not _cname:
                    continue
                _mult = _resolve_ventilation_component_profile_multiplier(
                    component=_comp,
                    component_name=_cname,
                    profile_columns=_VENTILATION_COMPONENT_PROFILE_COLUMNS,
                    value_getter=lambda col, _zname=zname, _tstep=tstep: _profile_value(
                        _zname, col, _tstep, 1.0
                    ),
                    context=f"Zone {zname!r}",
                )
                if _mult is not None:
                    _comp_mult[_cname] = _mult

            _ahu_coll: dict = {}
            try:
                base_bdy = resolve_ventilation_boundary(
                    proxy,
                    float(theta_air_prev),
                    float(T_out),
                    float(ws),
                    profile_multiplier=profile_mult,
                    component_multipliers=_comp_mult if _comp_mult else None,
                    zone_volume_m3=zone_vol if zone_vol > 0.0 else None,
                    ahu_outputs_collector=_ahu_coll,
                    moisture_state=_mz_moist_state.get(zname),
                    hour_of_year=_hour_of_year(sim_df, tstep),
                    # LOAD_COMP (29c): zone load and AHU outputs of the previous step
                    load_state={
                        "q_hvac_prev_w": (float(_zone_out_by_zi[z_idx[zname]]["Q_HVAC"][tstep - 1])
                                          if tstep > 0 else 0.0),
                        "ahu_prev": _ahu_step_z.get(z_idx[zname]) or {},
                    },
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Zone {zname!r}: ventilation boundary resolution failed "
                    f"(ventilation_type={vent_type!r}): {exc}"
                ) from exc

            purge_factor_applied = 1.0
            purge_active = 0

            # Optional summer night purge: represented as an additional outdoor-air stream.
            # H_purge = max(0, boost_factor - 1) * H_base so total equals boost_factor * H_base.
            purge_cfg = zone_obj.get("summer_night_purge", None)
            if not isinstance(purge_cfg, dict):
                purge_cfg = (
                    building_object.get("building_parameters", {}).get("summer_night_purge", None)
                    if isinstance(building_object, dict)
                    else None
                )
            if isinstance(purge_cfg, dict) and bool(purge_cfg.get("enabled", False)):
                month_start, month_end = 6, 9
                months = purge_cfg.get("months", None)
                if isinstance(months, (list, tuple)) and len(months) == 2:
                    try:
                        month_start = int(months[0])
                        month_end = int(months[1])
                    except Exception:
                        month_start, month_end = 6, 9
                else:
                    try:
                        month_start = int(purge_cfg.get("month_start", purge_cfg.get("start_month", 6)))
                    except Exception:
                        month_start = 6
                    try:
                        month_end = int(purge_cfg.get("month_end", purge_cfg.get("end_month", 9)))
                    except Exception:
                        month_end = 9
                month_start = max(1, min(12, month_start))
                month_end = max(1, min(12, month_end))

                hour_start, hour_end = 22, 7
                hours = purge_cfg.get("hours", None)
                if isinstance(hours, (list, tuple)) and len(hours) == 2:
                    try:
                        hour_start = int(hours[0])
                        hour_end = int(hours[1])
                    except Exception:
                        hour_start, hour_end = 22, 7
                else:
                    try:
                        hour_start = int(purge_cfg.get("hour_start", 22))
                    except Exception:
                        hour_start = 22
                    try:
                        hour_end = int(purge_cfg.get("hour_end", 7))
                    except Exception:
                        hour_end = 7
                hour_start = hour_start % 24
                hour_end = hour_end % 24

                try:
                    delta_t_min = float(purge_cfg.get("delta_t_min", 0.5))
                except Exception:
                    delta_t_min = 0.5
                if not np.isfinite(delta_t_min):
                    delta_t_min = 0.5

                try:
                    boost_factor = float(purge_cfg.get("boost_factor", 1.0))
                except Exception:
                    boost_factor = 1.0
                if not np.isfinite(boost_factor) or boost_factor <= 1.0:
                    boost_factor = 1.0

                ts = pd.to_datetime(sim_df.index[tstep], errors="coerce")
                if pd.notna(ts):
                    month_now = int(ts.month)
                    hour_now = int(ts.hour)
                else:
                    month_now = int(_month_at_tstep(tstep) + 1)
                    hour_now = int(tstep % 24)

                if month_start <= month_end:
                    month_ok = month_start <= month_now <= month_end
                else:
                    month_ok = (month_now >= month_start) or (month_now <= month_end)

                if hour_start == hour_end:
                    # Equal start/end means full-day availability.
                    hour_ok = True
                elif hour_start <= hour_end:
                    hour_ok = hour_start <= hour_now < hour_end
                else:
                    hour_ok = (hour_now >= hour_start) or (hour_now < hour_end)

                if month_ok and hour_ok:
                    if float(theta_air_prev) - float(T_out) >= delta_t_min:
                        H_base = base_bdy.heat_transfer_coefficient_w_k
                        H_purge = max(0.0, boost_factor - 1.0) * H_base
                        if H_purge > 0.0:
                            purge_stream = VentilationStream(
                                name="summer_night_purge",
                                heat_transfer_coefficient_w_k=H_purge,
                                source_temperature_c=float(T_out),
                                category="outdoor_air",
                            )
                            base_bdy = VentilationBoundary(
                                streams=base_bdy.streams + (purge_stream,)
                            )
                        purge_factor_applied = float(boost_factor)
                        purge_active = 1

            return base_bdy, purge_factor_applied, purge_active, _ahu_coll

        _fsh_buffers: dict = {}   # window element -> hourly F_sh;obst actually applied

        def _zone_solar_transmitted_w(tstep: int) -> np.ndarray:
            phi_sol = np.zeros(Z, dtype=float)
            if not include_solar:
                return phi_sol
            for surf in surfaces:
                if surf.get("ISO52016_type_string") != "W":
                    continue
                if surf.get("boundary", "OUTDOORS").upper() != "OUTDOORS":
                    continue
                zname = surf.get("zone", zone_names[0])
                if zname not in z_idx:
                    continue
                ori = surf.get("ISO52016_orientation_string", "SV")
                col = f"I_sol_tot_{ori}"
                if col not in sim_df.columns:
                    continue
                _, g_val, _ = cls._window_movable_shading_properties(surf, sim_df, tstep)
                g_val = cls._corrected_window_g_value(surf, g_val, sim_df, tstep)
                area = float(surf.get("area", 0.0))
                i_tot = float(sim_df[col].iloc[tstep])
                try:
                    ffr_wi = float(surf.get("frame_area_fraction", 0.25))
                except Exception:
                    ffr_wi = 0.25
                if not np.isfinite(ffr_wi):
                    ffr_wi = 0.25
                ffr_wi = min(1.0, max(0.0, ffr_wi))
                f_sh = cls._surface_shading_factor_from_timeseries(
                    sim_df=sim_df,
                    tstep=tstep,
                    surface=surf,
                    shading_components_by_zone_orientation=shading_components_by_zone_orientation,
                    default_zone=zone_names[0],
                )
                _wname = str(surf.get("name", ""))
                if _wname not in _fsh_buffers:
                    _fsh_buffers[_wname] = np.ones(Tstepn, dtype=float)
                _fsh_buffers[_wname][tstep] = f_sh
                gain = max(0.0, g_val * area * i_tot * f_sh * (1.0 - ffr_wi))
                phi_sol[z_idx[zname]] += gain
            return phi_sol

        def _month_at_tstep(tstep: int) -> int:
            try:
                m = int(sim_df.index.month[tstep])
                if 1 <= m <= 12:
                    return m - 1
            except Exception:
                pass
            if "day of year" in sim_df.columns:
                try:
                    doy = int(sim_df["day of year"].iloc[tstep])
                    doy = max(1, min(366, doy))
                    base_year = 2008 if doy == 366 else 2009
                    m = int((pd.Timestamp(base_year, 1, 1) + pd.Timedelta(days=doy - 1)).month)
                    return m - 1
                except Exception:
                    pass
            ts = pd.to_datetime(sim_df.index[tstep], errors="coerce")
            if pd.notna(ts):
                return int(ts.month) - 1
            return 0

        # ------------------------
        # helper: assemble linear system
        # ------------------------
        def assemble_system(
            theta_prev: np.ndarray,
            tstep: int,
            phi_int_z: np.ndarray,
            h_ve_z: np.ndarray,
            s_ve_z: np.ndarray,
            phi_sol_z: np.ndarray,
        ):
            A = np.zeros((Ntot, Ntot), dtype=float)
            B = np.zeros((Ntot,), dtype=float)
            zone_air_links_t, zone_hsurf_sum_t, h_ci_internal_t, h_ci_side_b_t = _build_zone_air_links_from_theta(theta_prev)

            T_out = float(T2m_arr[tstep])
            u_wind = 0.0
            if "WS10m" in sim_df.columns:
                u_wind = float(pd.to_numeric(sim_df["WS10m"], errors="coerce").iloc[tstep])
            if not np.isfinite(u_wind):
                u_wind = 0.0
            T_sky = _sky_temperature_from_weather(sim_df, tstep, sky_t_model)
            for zi in range(Z):
                C_air = float(C_air_zone[zi])
                h_ve = float(h_ve_z[zi])
                s_ve = float(s_ve_z[zi])
                h_tb = float(H_tb_zone[zi])
                phi_int = float(phi_int_z[zi])
                phi_sol_conv = float(f_sol_c) * float(phi_sol_z[zi])

                A[zi, zi] += C_air / dt_s + h_ve + h_tb
                B[zi] += (C_air / dt_s) * float(theta_prev[zi])
                B[zi] += s_ve + h_tb * T_out
                B[zi] += float(f_int_c) * phi_int + phi_sol_conv

            # surfaces
            for Eli, surf in enumerate(surfaces):
                n_nodes = int(nodes.Pln[Eli])
                if n_nodes == 0:
                    continue

                A_s = float(surf["area"])
                h_ci = h_ci_internal_t[Eli]
                if not np.isfinite(h_ci):
                    h_ci = _get(
                        surf,
                        "convective_heat_transfer_coefficient_internal",
                        _surface_heat_transfer_default_value(
                            surf,
                            "convective_heat_transfer_coefficient_internal",
                        ),
                    )
                h_ce_tab = _get(
                    surf,
                    "convective_heat_transfer_coefficient_external",
                    _surface_heat_transfer_default_value(
                        surf,
                        "convective_heat_transfer_coefficient_external",
                    ),
                )
                h_re_tab = _get(
                    surf,
                    "radiative_heat_transfer_coefficient_external",
                    _surface_heat_transfer_default_value(
                        surf,
                        "radiative_heat_transfer_coefficient_external",
                    ),
                )
                svf = _get(surf, "sky_view_factor", 0.0)

                zone_A = surf.get("zone", zone_names[0])
                if zone_A not in z_idx:
                    raise ValueError(
                        f"Surface '{surf.get('name')}' has unknown zone '{zone_A}'"
                    )
                air_A = z_idx[zone_A]

                bnd = surf.get("boundary", "OUTDOORS").upper()
                is_internal = bnd == "INTERNAL"
                if is_internal:
                    zone_B = surf.get("adjacent_zone", None)
                    if zone_B is None or zone_B not in z_idx:
                        raise ValueError(
                            f"Internal surface '{surf.get('name')}' missing/invalid adjacent_zone"
                        )
                    air_B = z_idx[zone_B]
                else:
                    air_B = None

                links = h_pli_eli[:, Eli]
                if surf.get("ISO52016_type_string") == "W" and cls._has_dynamic_window_state(surf):
                    h_ri = _get(
                        surf,
                        "radiative_heat_transfer_coefficient_internal",
                        _surface_heat_transfer_default_value(surf, "radiative_heat_transfer_coefficient_internal"),
                    )
                    links = (cls._dynamic_window_link(surf, sim_df, tstep, h_ci + h_ri, h_ce_tab + h_re_tab),)

                for Pli in range(n_nodes):
                    ri = 1 + nodes.PlnSum[Eli] + Pli
                    R = _sys_row_from_surface_ri(ri)

                    # Surface equations assembled in absolute power [W].
                    cap = (float(kappa_pli_eli[Pli, Eli]) * A_s) / dt_s
                    A[R, R] += cap
                    B[R] += cap * float(theta_prev[R])

                    # conduction to neighboring nodes
                    if Pli > 0:
                        h = float(links[Pli - 1]) * A_s
                        r_prev = _sys_row_from_surface_ri(ri - 1)
                        A[R, R] += h
                        A[R, r_prev] -= h
                    if Pli < n_nodes - 1:
                        h = float(links[Pli]) * A_s
                        r_next = _sys_row_from_surface_ri(ri + 1)
                        A[R, R] += h
                        A[R, r_next] -= h

                    # internal face towards zone_A (last node)
                    if Pli == n_nodes - 1:
                        # Surface-to-surface long-wave radiation is assembled
                        # separately below; air/surface coupling stays convective.
                        h_tot_a = h_ci * A_s
                        A[R, R] += h_tot_a
                        A[R, air_A] -= h_tot_a
                        A[air_A, air_A] += h_tot_a
                        A[air_A, R] -= h_tot_a

                    # external/adjacent face (first node)
                    if Pli == 0:
                        if is_internal:
                            # Side B is an internal surface of the adjacent zone (Table 25,
                            # reversed heat flow for floors/ceilings); not the external fields.
                            h_cb = h_ci_side_b_t[Eli]
                            if not np.isfinite(h_cb):
                                h_cb = _partition_side_b_coefficients(surf)[0]
                            h_tot_b = h_cb * A_s
                            A[R, R] += h_tot_b
                            A[R, air_B] -= h_tot_b
                            A[air_B, air_B] += h_tot_b
                            A[air_B, R] -= h_tot_b
                        else:
                            tstr = surf["ISO52016_type_string"]
                            if tstr == "OP" or tstr == "W":
                                h_ce_use = _dynamic_external_convection_h(
                                    surface=surf,
                                    T_surf_C=float(theta_prev[R]),
                                    T_air_C=float(T_out),
                                    u_wind_ms=float(u_wind),
                                    model=h_ce_model,
                                    h_min=h_ce_min,
                                    fallback_h_ce=h_ce_tab,
                                )
                                if h_re_model == "dynamic":
                                    eps_ext = _surface_external_emissivity(
                                        surf,
                                        eps_ext_default,
                                    )
                                    h_re_use, T_ref_re = _dynamic_external_radiative_h_and_ref(
                                        surface=surf,
                                        T_surf_C=float(theta_prev[R]),
                                        T_sky_C=float(T_sky),
                                        T_air_C=float(T_out),
                                        epsilon=eps_ext,
                                    )
                                    h_ext = (h_ce_use + h_re_use) * A_s
                                    A[R, R] += h_ext
                                    B[R] += (h_ce_use * T_out + h_re_use * T_ref_re) * A_s
                                else:
                                    h_ext = (h_ce_use + h_re_tab) * A_s
                                    A[R, R] += h_ext
                                    B[R] += h_ext * T_out
                                    phi_sky = svf * h_re_tab * float(delta_Theta_er) * A_s
                                    B[R] += -phi_sky
                                # solar absorption on external node: opaque only
                                if include_solar and tstr == "OP":
                                    ori = surf.get("ISO52016_orientation_string", "SV")
                                    col = f"I_sol_tot_{ori}"
                                    if col in sim_df.columns:
                                        B[R] += float(a_sol_pli_eli[Pli, Eli]) * A_s * float(
                                            sim_df[col].iloc[tstep]
                                        )
                            elif tstr == "ADJ" and Eli in _ztu_surf:
                                # Thermally unconditioned adjacent zone (6.4.5, 6.5.9): the
                                # external face sees theta_ztu (external type) or theta_e through
                                # the corrected resistance of Formula 54 (internal type).
                                _st = _ztu_states_t[_ztu_surf[Eli]]
                                h_e = float(h_ce_tab) + float(h_re_tab)
                                if _st["type"] == "internal":
                                    _b = float(_st["b"])
                                    _u = float(surf.get("u_value", 0.0))
                                    if _u > 0.0 and _b < 1.0:
                                        # R_c,tot = R_tot / (1 - b): extra series resistance
                                        h_e = 1.0 / (1.0 / h_e + (1.0 / _u) * _b / (1.0 - _b))
                                A[R, R] += h_e * A_s
                                B[R] += h_e * A_s * float(_st["theta_boundary"])
                            elif tstr == "GR" and t_Th is not None:
                                month = _month_at_tstep(tstep)
                                T_gr = float(t_Th.Theta_gr_ve[month])
                                # R_gr_ve is area-specific [m2K/W]; convert it to a
                                # per-surface conductance so total ground coupling
                                # scales with the actual slab area of each zone.
                                h_gr = _ground_conductance_w_per_k(A_s, t_Th)
                                A[R, R] += h_gr
                                B[R] += h_gr * T_gr

            # Long-wave radiative exchange between zone-facing internal surfaces.
            # Analogous to the single-zone core formulation, but in absolute-power [W] rows.
            for zi in range(Z):
                cls._add_zone_longwave_radiative_exchange(A, zone_radiative_faces[zi])

            # Radiative part of transmitted solar gains AND internal gains,
            # distributed on internal surface nodes (area-weighted).  Mirrors
            # the single-zone core (see the analogous `(1 - f_int_c) * int_gains
            # + (1 - f_sol_c) * Phi_sol_dir_zt_t` term there): only the
            # convective fractions (f_int_c, f_sol_c) go straight onto the
            # zone air node (see the `B[zi] += ...` above); the remainder must
            # reach the zone air through the surfaces' radiative/convective
            # exchange, or it is lost from the balance.
            for zi in range(Z):
                phi_rad = (1.0 - float(f_sol_c)) * float(phi_sol_z[zi]) + (
                    1.0 - float(f_int_c)
                ) * float(phi_int_z[zi])
                area_tot = float(zone_rad_area[zi])
                if area_tot <= 0.0 or abs(phi_rad) < 1e-12:
                    continue
                for (R_surf, area_surf) in zone_rad_nodes[zi]:
                    if float(area_surf) <= 0.0:
                        continue
                    # Distribute zone-level radiant gain [W] by internal-surface area share.
                    B[R_surf] += phi_rad * (float(area_surf) / area_tot)

            return A, B, zone_air_links_t, zone_hsurf_sum_t

        def _solve_with_diag_guard(A: np.ndarray, B: np.ndarray) -> np.ndarray:
            diag_min = max(1e-6, 1e-9 * np.linalg.norm(A, ord=np.inf))
            d = np.diag(A).copy()
            np.maximum(d, diag_min, out=d)
            np.fill_diagonal(A, d)
            return np.linalg.solve(A, B)

        def _compute_q_hvac_from_balance(
            theta_new: np.ndarray,
            theta_prev: np.ndarray,
            mode_vec,
            h_ve_z: np.ndarray,
            s_ve_z: np.ndarray,
            phi_int_z: np.ndarray,
            phi_sol_z: np.ndarray,
            T_out: float,
            zone_air_links_step,
            zone_hsurf_sum_step: np.ndarray,
        ) -> np.ndarray:
            q = np.zeros(Z, dtype=float)
            for zi in range(Z):
                if mode_vec[zi] == "0":
                    continue
                C = float(C_air_zone[zi])
                h_ve = float(h_ve_z[zi])
                s_ve = float(s_ve_z[zi])
                h_tb = float(H_tb_zone[zi])
                T_air = float(theta_new[zi])
                T_prev = float(theta_prev[zi])
                sum_h = float(zone_hsurf_sum_step[zi])
                sum_hTs = 0.0
                for (R_surf, h_tot) in zone_air_links_step[zi]:
                    sum_hTs += float(h_tot) * float(theta_new[R_surf])

                gains_conv = float(f_int_c) * float(phi_int_z[zi]) + float(f_sol_c) * float(phi_sol_z[zi])
                q[zi] = (
                    (C / dt_s + sum_h + h_ve + h_tb) * T_air
                    - sum_hTs
                    - (C / dt_s) * T_prev
                    - s_ve
                    - h_tb * T_out
                    - gains_conv
                    + float(_iz_state["H"][zi] @ np.asarray(theta_new[:Z], dtype=float))
                    - float(_iz_state["S"][zi])
                )
            return np.asarray(q, dtype=float)

        def _clamp_q_hvac_by_mode(q_vec: np.ndarray, mode_vec) -> np.ndarray:
            q_out = np.asarray(q_vec, dtype=float).copy()
            for zi in range(Z):
                m = str(mode_vec[zi])
                if m == "H":
                    q_out[zi] = max(0.0, float(q_out[zi]))
                elif m == "C":
                    q_out[zi] = min(0.0, float(q_out[zi]))
                else:
                    q_out[zi] = 0.0
            return q_out

        # EN ISO 52016-3 adaptive windows: one control context per thermal zone, created
        # only for the zones that have at least one adaptive window.  Each context sees the
        # operative temperature and HVAC load of its own zone (previous time steps, 6.8.4).
        _adaptive_zone_ctx = {}
        _adaptive_ctx_map = {}
        for _zn in zone_names:
            _zs = [
                _s for _s in surfaces
                if _s.get("zone", zone_names[0]) == _zn and has_adaptive_envelope(_s)
            ]
            if not _zs:
                continue
            for _s in _zs:
                if str(_s.get("name", "")) in _adaptive_ctx_map:
                    raise ValueError(
                        f"adaptive window name {_s.get('name')!r} is used in more than one zone"
                    )
            _occ = (
                zone_profiles[_zn]["occupancy_profile"].to_numpy(dtype=float)
                if _zn in zone_profiles else None
            )
            _ctx = AdaptiveEnvelopeContext(_zs, sim_df, occupancy=_occ, dt_h=float(dt_s) / 3600.0)
            _adaptive_zone_ctx[_zn] = _ctx
            for _s in _zs:
                _adaptive_ctx_map[str(_s.get("name", ""))] = _ctx
        if _adaptive_ctx_map:
            sim_df.attrs["adaptive_envelope_ctx_map"] = _adaptive_ctx_map
        else:
            sim_df.attrs.pop("adaptive_envelope_ctx_map", None)

        # Optional reference-point lighting model. Detailed illuminance is an
        # externally calculated series for the actual shading schedule.
        _light_buffers = {str(z["name"]): np.zeros((Tstepn, 5)) for z in zones
                          if z.get("daylight_lighting") is not None}

        def _zone_lighting(zone, t):
            cfg = zone["daylight_lighting"]
            zn = str(zone["name"])
            method = cfg.get("method", "simplified")
            if method == "external":
                series = cfg.get("illuminance_lux")
                if not isinstance(series, dict):
                    raise ValueError("external illuminance_lux must map timestamps to lux")
                stamp = str(sim_df.index[t])
                value = series.get(stamp, series.get(sim_df.index[t].isoformat()))
                if value is None:
                    raise ValueError(f"missing external daylight illuminance for {zn} at {stamp}")
                natural = float(value)
            elif method == "simplified":
                natural = 0.0
                for surf in surfaces:
                    if surf.get("zone", zone_names[0]) != zn or surf.get("type") != "transparent":
                        continue
                    params = (cfg.get("windows") or {}).get(str(surf.get("name")))
                    if params is None:
                        raise ValueError(f"missing daylight parameters for window {surf.get('name')!r}")
                    ori = surf.get("ISO52016_orientation_string", "SV")
                    irr = max(0.0, float(sim_df[f"I_sol_tot_{ori}"].iloc[t]))
                    fsh = cls._surface_shading_factor_from_timeseries(sim_df, t, surf, shading_components_by_zone_orientation)
                    if has_adaptive_envelope(surf):
                        ctx = _adaptive_ctx_map[str(surf["name"])]
                        state = ctx.controllers[str(surf["name"])].state_at(ctx, t, irr)
                        tau = state.properties.tau_v
                    else:
                        tau = float(params["tau_v"])
                    a, h = float(params["a_dayl"]), float(params["H_gl_1m"])
                    b = float(params.get("b_dayl", 0.0))
                    if not np.isfinite([a, h, b, tau]).all() or min(a, h, b, tau) < 0 or tau > 1:
                        raise ValueError(f"invalid daylight parameters for window {surf.get('name')!r}")
                    external_lux = 115.0 * irr * fsh
                    natural += min(external_lux, a * tau * h * external_lux + b)
            else:
                raise ValueError("daylight_lighting.method must be simplified or external")
            occupied = _profile_value(zn, "occupancy_profile", t, 1.0) > 0 and _profile_value(zn, "lighting_profile", t, 1.0) > 0
            return lighting_step(natural, occupied, cfg["target_lux"], cfg["design_lux"], cfg["installed_power_w"], cfg.get("mode", "continuous"), cfg.get("heat_fraction", 1.0))

        # EN 16798-5-1 AHU moisture coupled to the heat balance, per zone: the zone moisture
        # content is carried hour by hour (EN ISO 52016-1 eq. 80) and given to the AHU of the
        # zone (outdoor humidity ratio, zone moisture content of the previous step).
        _mz_moist_state = {}
        _mz_moist = {}
        _latent_options = dict(latent_options or {})

        def _mz_opt(zone, key, default=None):
            # same resolution as _multizone_latent_balance: zone value first, then the option
            if zone.get(key) is not None:
                return zone[key]
            return _latent_options.get(key, default)

        def _mz_series_at(value, t):
            arr = np.asarray(value if value is not None else 0.0, dtype=float)
            return float(arr) if arr.ndim == 0 else float(arr.reshape(-1)[min(t, arr.size - 1)])

        _gv_comps = ((building_object.get("building_parameters") or {}).get("ventilation") or {}).get("components") or []
        for _zi, _zone in enumerate(zones):
            _zv = _zone.get("ventilation") or {}
            _zc = _zv["components"] if isinstance(_zv, dict) and "components" in _zv else _gv_comps
            _names = [str(_c.get("name", "")) for _c in (_zc or []) if _ahu_declares_moisture(_c)]
            if (_names and _mz_opt(_zone, "latent_ahu_moisture", "auto") is not False
                    and _mz_opt(_zone, "latent_system_supply_moisture_kg_kg") is None):
                _mz_moist[_zi] = _names
        # EN 16798-5-1 central AHUs serving several zones through a duct network (VAV)
        from .central_ahu_16798_5_1 import central_ahus_from_building
        _central_ahus = central_ahus_from_building(building_object, zone_names) if include_ventilation else []
        _central_buf = {}
        _central_q_zone = {}
        _central_q_oda = {}
        _mz_track = {}          # zone index -> central AHU, moisture state for its extract only
        for _cahu in _central_ahus:
            _central_buf[_cahu.name] = {
                col_pfx: (np.full(Tstepn, np.nan, dtype=float) if dtype == float
                          else np.zeros(Tstepn, dtype=dtype))
                for col_pfx, _, dtype in _AHU_DIAG_SPEC}
            for _zn in _cahu.zone_names:
                _central_q_zone[(_cahu.name, _zn)] = np.zeros(Tstepn)
                _central_q_oda[(_cahu.name, _zn)] = np.zeros(Tstepn)
                _zi_c = z_idx[_zn]
                if not _cahu.declares_moisture:
                    continue
                if (_mz_opt(zones[_zi_c], "latent_ahu_moisture", "auto") is not False
                        and _mz_opt(zones[_zi_c], "latent_system_supply_moisture_kg_kg") is None):
                    _mz_moist.setdefault(_zi_c, []).append(_cahu.name)
                else:
                    # zone outside the AHU moisture path: its moisture content is still
                    # carried, only to give the central AHU the extract air mix
                    _mz_track[_zi_c] = _cahu.name
        for _zi_c in list(_mz_track):
            if _zi_c in _mz_moist:          # coupled through a zone component: state exists
                _mz_track.pop(_zi_c)
        _zone_out_by_zi = {_zo["zi"]: _zo for _zo in zone_output_buffers}
        if _mz_moist or _mz_track:
            _t2m_mz = _series_to_float_array(sim_df, "T2m", default=np.nan)
            _rh_mz = _series_to_float_array(sim_df, "RH", default=np.nan)
            _rh_mz = np.where(np.isfinite(_rh_mz), np.clip(_rh_mz, 0.0, 100.0), 50.0)
            _x_ext_mz = _x_set_point(_t2m_mz, _rh_mz)
            _x_zone_mz = {zi: float(_x_ext_mz[0]) for zi in list(_mz_moist) + list(_mz_track)}
            _x_sup_mz = {zi: np.full(Tstepn, np.nan) for zi in _mz_moist}
            _q_mech_mz = {zi: np.zeros(Tstepn) for zi in _mz_moist}
            _x_int_mz = {zi: np.full(Tstepn, np.nan) for zi in _mz_moist}
        _ahu_step_z = {}

        # Thermally unconditioned adjacent zones (EN ISO 52016-1 6.4.5, 6.5.9, E.3), declared in
        # ``adjacent_zones`` and reached by surfaces with ``boundary: "UNCONDITIONED"`` and
        # ``name_adj_zone``.  The state of hour t uses the operative temperature of hour t-1 of
        # the conditioned zones next to it (weighted by U * A of the shared surfaces).
        _ztu_mz = UnconditionedZoneSet(building_object)
        _ztu_surf = {}
        _ztu_states_t = []
        _ztu_w = None
        _ztu_irr_mz = {}
        if _ztu_mz.active:
            _ztu_mz.init_history(Tstepn)
            _ztu_w = np.zeros((len(_ztu_mz), Z), dtype=float)
            for _Eli, _s in enumerate(surfaces):
                if str(_s.get("boundary", "")).upper() not in ("UNCONDITIONED", "ADJACENT"):
                    continue
                _k = (_ztu_mz.names.index(_s.get("name_adj_zone"))
                      if _s.get("name_adj_zone") in _ztu_mz.names else None)
                if _k is None:
                    raise ValueError(
                        f"Surface {_s.get('name')!r}: name_adj_zone {_s.get('name_adj_zone')!r} "
                        f"is not one of the adjacent_zones {_ztu_mz.names}"
                    )
                _ztu_surf[_Eli] = _k
                _ztu_w[_k, z_idx[_s.get("zone", zone_names[0])]] += (
                    float(_s.get("u_value", 0.0)) * float(_s.get("area", 0.0))
                )
            for _c in _ztu_mz.coeffs:
                for _a in _c.absorbing:
                    _o = _a["orientation"]
                    if _o not in _ztu_irr_mz:
                        _ztu_irr_mz[_o] = (
                            _series_to_float_array(sim_df, f"I_sol_dif_{_o}", default=0.0),
                            _series_to_float_array(sim_df, f"I_sol_dir_w_{_o}", default=0.0),
                        )
            _ztu_vig = VentilationInternalGains(zone_proxies[zone_names[0]])
        elif any(str(_s.get("boundary", "")).upper() in ("UNCONDITIONED", "ADJACENT") for _s in surfaces):
            raise ValueError(
                "surfaces with boundary 'UNCONDITIONED' need building.adj_zones_present = true "
                "and the adjacent_zones list"
            )
        _theta_op_last = np.full(Z, _ZTU_INITIAL_OPERATIVE_C, dtype=float)

        # ------------------------
        # 8) Time loop (free-float -> setpoint solve -> capacity-limited solve)
        # ------------------------
        start_idx = 0
        if warmup_hours:
            warmup_h = int(max(0, warmup_hours))
            if len(sim_df) > warmup_h:
                try:
                    # Warm-up present when a December block is prepended before January.
                    if int(sim_df.index[0].month) == 12 and int(sim_df.index[warmup_h].month) == 1:
                        start_idx = warmup_h
                except Exception:
                    if len(sim_df) >= (8760 + warmup_h):
                        start_idx = warmup_h

        for t in range(Tstepn):
            # compute timestep forcings once (used by all solves)
            T_out = float(sim_df["T2m"].iloc[t])
            phi_int_z_t = np.zeros(Z, dtype=float)
            h_ve_z_t = np.zeros(Z, dtype=float)
            s_ve_z_t = np.zeros(Z, dtype=float)
            purge_factor_z_t = np.ones(Z, dtype=float)
            purge_active_z_t = np.zeros(Z, dtype=int)
            if _mz_moist:
                _mz_moist_state = {
                    str(zones[zi].get("name")): {"x_ext": float(_x_ext_mz[t]), "x_zone": _x_zone_mz[zi]}
                    for zi in _mz_moist
                }
            for zi, zone in enumerate(zones):
                phi_int_z_t[zi] = _zone_internal_gain_w(zone, t)
                if str(zone["name"]) in _light_buffers:
                    _light_buffers[str(zone["name"])][t] = _zone_lighting(zone, t)
                    if include_internal_gains:
                        phi_int_z_t[zi] += _light_buffers[str(zone["name"])][t, 4]
                # Theta[zi] is the zone AIR node (first Z rows of state vector),
                # not the operative temperature - explicit lag, no algebraic loop.
                vent_bdy, purge_factor_z_t[zi], purge_active_z_t[zi], _ahu_step = (
                    _zone_ventilation_h_wk(zone, Theta[zi], t, T_out)
                )
                h_ve_z_t[zi] = vent_bdy.heat_transfer_coefficient_w_k
                s_ve_z_t[zi] = vent_bdy.source_term_w
                _ahu_step_z[zi] = _ahu_step
                for _cn, _ao in _ahu_step.items():
                    _key = (zi, _cn)
                    if _key not in _ahu_buffers:
                        _ahu_buffers[_key] = {
                            col_pfx: (
                                np.full(Tstepn, np.nan, dtype=float) if dtype == float
                                else np.zeros(Tstepn, dtype=dtype)
                            )
                            for col_pfx, _, dtype in _AHU_DIAG_SPEC
                        }
                    _buf = _ahu_buffers[_key]
                    for col_pfx, attr, dtype in _AHU_DIAG_SPEC:
                        raw = getattr(_ao, attr)
                        if dtype == float:
                            _buf[col_pfx][t] = float(raw) if raw is not None else np.nan
                        else:
                            _buf[col_pfx][t] = int(bool(raw))
            for _cahu in _central_ahus:
                # central AHU: one step for all its zones, VAV flows from the previous step
                _ts_c = pd.to_datetime(sim_df.index[t], errors="coerce")
                _hod = int(_ts_c.hour) if pd.notna(_ts_c) else int(t % 24)
                _zn_c = _cahu.zone_names
                _c_out, _c_zone = _cahu.step(
                    _hod, T_out,
                    {zn: float(Theta[z_idx[zn]]) for zn in _zn_c},
                    {zn: (float(_zone_out_by_zi[z_idx[zn]]["Q_HVAC"][t - 1]) if t > 0 else 0.0)
                     for zn in _zn_c},
                    x_ext=(float(_x_ext_mz[t]) if _cahu.declares_moisture else None),
                    zone_x_prev=({zn: _x_zone_mz[z_idx[zn]] for zn in _zn_c}
                                 if _cahu.declares_moisture else None),
                    hour_of_year=_hour_of_year(sim_df, t),
                )
                for zn, _pz in _c_zone.items():
                    _zi_c = z_idx[zn]
                    for _st in _pz["streams"]:
                        h_ve_z_t[_zi_c] += _st.heat_transfer_coefficient_w_k
                        s_ve_z_t[_zi_c] += _st.heat_transfer_coefficient_w_k * _st.source_temperature_c
                    _ahu_step_z.setdefault(_zi_c, {})[_cahu.name] = _pz["outputs"]
                    _central_q_zone[(_cahu.name, zn)][t] = _pz["q_delivered"]
                    _central_q_oda[(_cahu.name, zn)][t] = _pz["q_oda"]
                for col_pfx, attr, dtype in _AHU_DIAG_SPEC:
                    raw = getattr(_c_out, attr)
                    if dtype == float:
                        _central_buf[_cahu.name][col_pfx][t] = float(raw) if raw is not None else np.nan
                    else:
                        _central_buf[_cahu.name][col_pfx][t] = int(bool(raw))
            phi_sol_z_t = _zone_solar_transmitted_w(t)
            if _ztu_mz.active:
                _z0 = zone_names[0]
                _ztu_gains = _ztu_mz.gains_direct(
                    lambda _cls, _a, _t=t: _ztu_vig.internal_gains(
                        building_type_class=_cls, a_use=_a,
                        h_occup=_profile_value(_z0, "occupancy_profile", _t, 1.0),
                        h_app=_profile_value(_z0, "appliances_profile", _t, 1.0),
                        h_light=_profile_value(_z0, "lighting_profile", _t, 1.0),
                        use_overrides=False,
                    ),
                    {_o: {"dif": float(_v[0][t]), "dir": float(_v[1][t])} for _o, _v in _ztu_irr_mz.items()},
                )
                _wsum = _ztu_w.sum(axis=1)
                _op_prev = [
                    float(_ztu_w[_k] @ _theta_op_last / _wsum[_k]) if _wsum[_k] > 0 else float(_theta_op_last.mean())
                    for _k in range(len(_ztu_mz))
                ]
                _ztu_states_t = _ztu_mz.step(t, _op_prev, T_out, _ztu_gains)
                # Formulae 65 and 68: gains of internal-type zones, shared by U * A
                for _k, _st in enumerate(_ztu_states_t):
                    if _st["type"] != "internal" or _wsum[_k] <= 0:
                        continue
                    _f = (1.0 - _st["b"]) * _st["F"]
                    _share = _ztu_w[_k] / _wsum[_k]
                    phi_int_z_t = phi_int_z_t + _f * _st["phi_int_dir"] * _share
                    phi_sol_z_t = np.asarray(phi_sol_z_t, dtype=float) + _f * _st["phi_sol_dir"] * _share

            # Base matrix for this timestep
            A_base, B_base, zone_air_links_t, zone_hsurf_sum_t = assemble_system(
                Theta,
                t,
                phi_int_z_t,
                h_ve_z_t,
                s_ve_z_t,
                phi_sol_z_t,
            )

            # Annex D.2 (1): air flow between zones, in the zone air equations
            if _iz_flows:
                _iz_state["H"], _iz_state["S"] = _mz52016.interzone_coupling(
                    _iz_flows, z_idx, Z, T_out,
                    profile_value=lambda _zn, _col, _t=t: _profile_value(_zn, _col, _t, 1.0),
                )
                A_base[:Z, :Z] += _iz_state["H"]
                B_base[:Z] += _iz_state["S"]

            # 8.1 free-floating solve
            Theta_ff = _solve_with_diag_guard(A_base.copy(), B_base.copy())
            Theta_air_ff, _, Theta_op_ff = _zone_air_radiant_operative(Theta_ff)

            # 8.2 decide mode per zone
            mode = ["0"] * Z
            T_set = np.full(Z, np.nan, dtype=float)
            Th_z = np.full(Z, np.nan, dtype=float)
            Tc_z = np.full(Z, np.nan, dtype=float)
            for zi, zone in enumerate(zones):
                zname_mode = str(zone.get("name", zone_names[zi]))
                if use_profiles:
                    heat_active = _profile_value(zname_mode, "heating_profile", t, 1.0) > 0.0
                    cool_active = _profile_value(zname_mode, "cooling_profile", t, 1.0) > 0.0
                    Th = float(zone["heating_setpoint"] if heat_active else zone["heating_setback"])
                    Tc = float(zone["cooling_setpoint"] if cool_active else zone["cooling_setback"])
                else:
                    Th = float(zone["heating_setpoint"])
                    Tc = float(zone["cooling_setpoint"])
                Th_z[zi], Tc_z[zi] = Th, Tc
                if _free_floating_z[zi]:
                    continue
                if hvac_control_mode == "air":
                    T0 = float(Theta_air_ff[zi])
                else:
                    T0 = float(Theta_op_ff[zi])
                if T0 < Th:
                    mode[zi] = "H"
                    T_set[zi] = Th
                elif T0 > Tc:
                    mode[zi] = "C"
                    T_set[zi] = Tc
                else:
                    mode[zi] = "0"

            # 8.3 setpoint solve with ideal clamps where mode != 0.
            # The modes were chosen on the free-floating state; once the zones are coupled a
            # zone left at "0" may leave its set-point range because a neighbour is
            # conditioned, and a conditioned zone may need no energy (Q of the wrong sign).
            # Re-check the modes and re-solve until they are consistent (Annex D.3 steps 2-4).
            _seen_modes = set()
            for _mode_it in range(Z + 2):
                A_sp = A_base.copy()
                B_sp = B_base.copy()
                for zi in range(Z):
                    if mode[zi] != "0":
                        if hvac_control_mode == "air":
                            _apply_air_setpoint_constraint(A_sp, B_sp, zi, float(T_set[zi]))
                        else:
                            _apply_operative_setpoint_constraint(A_sp, B_sp, zi, float(T_set[zi]))
                Theta_sp = _solve_with_diag_guard(A_sp, B_sp)
                Q_req_raw = _compute_q_hvac_from_balance(
                    Theta_sp,
                    Theta,
                    mode,
                    h_ve_z_t,
                    s_ve_z_t,
                    phi_int_z_t,
                    phi_sol_z_t,
                    T_out,
                    zone_air_links_t,
                    zone_hsurf_sum_t,
                )
                _seen_modes.add(tuple(mode))
                if Z < 2:
                    break
                _air_sp, _, _op_sp = _zone_air_radiant_operative(Theta_sp)
                _ctrl_sp = _air_sp if hvac_control_mode == "air" else _op_sp
                _mode_prev = list(mode)
                _changed = False
                for zi in range(Z):
                    if _free_floating_z[zi]:
                        continue
                    if mode[zi] == "0":
                        if _ctrl_sp[zi] < Th_z[zi] - 1e-6:
                            mode[zi], T_set[zi], _changed = "H", Th_z[zi], True
                        elif _ctrl_sp[zi] > Tc_z[zi] + 1e-6:
                            mode[zi], T_set[zi], _changed = "C", Tc_z[zi], True
                    elif mode[zi] == "H" and Q_req_raw[zi] < -1e-3:
                        mode[zi], _changed = "0", True
                    elif mode[zi] == "C" and Q_req_raw[zi] > 1e-3:
                        mode[zi], _changed = "0", True
                if not _changed:
                    break
                if tuple(mode) in _seen_modes:
                    mode = _mode_prev      # cycle: keep the last consistent solution
                    break
            Q_req = Q_req_raw
            Q_req = _clamp_q_hvac_by_mode(Q_req, mode)

            # 8.4 check capacities (if provided) and, if needed, re-solve with limited HVAC power
            capacity_limited = np.zeros(Z, dtype=bool)
            Q_target = np.zeros(Z, dtype=float)
            for zi in range(Z):
                if mode[zi] == "0":
                    Q_target[zi] = 0.0
                    continue
                if mode[zi] == "H":
                    cap_h = float(zones[zi].get("heating_capacity", np.inf))
                    if np.isfinite(cap_h) and Q_req[zi] > cap_h:
                        capacity_limited[zi] = True
                        Q_target[zi] = cap_h
                    else:
                        Q_target[zi] = Q_req[zi]
                elif mode[zi] == "C":
                    cap_c = float(zones[zi].get("cooling_capacity", np.inf))
                    q_c_min = -max(0.0, cap_c)
                    if np.isfinite(cap_c) and Q_req[zi] < q_c_min:
                        capacity_limited[zi] = True
                        Q_target[zi] = q_c_min
                    else:
                        Q_target[zi] = Q_req[zi]

            # shared generators: the power of the hour goes to the zones in proportion to
            # their request; heating and cooling together share the generator time
            for _g in _gen_groups:
                _dem = {
                    "H": [zi for zi in _g["zi"] if mode[zi] == "H" and Q_target[zi] > 0.0],
                    "C": [zi for zi in _g["zi"] if mode[zi] == "C" and Q_target[zi] < 0.0],
                }
                _tot = {"H": float(sum(Q_target[zi] for zi in _dem["H"])),
                        "C": float(sum(-Q_target[zi] for zi in _dem["C"]))}
                if _g["priority"] == "larger":
                    _order = ("H", "C") if _tot["H"] >= _tot["C"] else ("C", "H")
                else:
                    _order = ("H", "C") if _g["priority"] == "heating" else ("C", "H")
                _f = 1.0
                for _svc in _order:
                    if _tot[_svc] <= 0.0 or not np.isfinite(_g[_svc]):
                        continue
                    _avail = max(_f, 0.0) * _g[_svc]
                    if _tot[_svc] > _avail:
                        _scale = _avail / _tot[_svc]
                        for zi in _dem[_svc]:
                            Q_target[zi] *= _scale
                            capacity_limited[zi] = True
                    _f -= min(_tot[_svc], _avail) / _g[_svc] if _g[_svc] > 0 else 1.0

            if np.any(capacity_limited):
                # The limited zones change the request of their neighbours through the
                # partitions: re-check after each solve until no zone and no shared
                # generator exceeds its power.
                for _cap_it in range(Z + 2):
                    A_cap = A_base.copy()
                    B_cap = B_base.copy()

                    for zi in range(Z):
                        if mode[zi] == "0":
                            continue
                        if capacity_limited[zi]:
                            # Air equation right-hand side includes known HVAC term
                            B_cap[zi] += float(Q_target[zi])
                        else:
                            # Keep ideal operative setpoint where capacity is sufficient
                            if hvac_control_mode == "air":
                                _apply_air_setpoint_constraint(A_cap, B_cap, zi, float(T_set[zi]))
                            else:
                                _apply_operative_setpoint_constraint(A_cap, B_cap, zi, float(T_set[zi]))

                    Theta_new = _solve_with_diag_guard(A_cap, B_cap)
                    Q_hvac = _compute_q_hvac_from_balance(
                        Theta_new,
                        Theta,
                        mode,
                        h_ve_z_t,
                        s_ve_z_t,
                        phi_int_z_t,
                        phi_sol_z_t,
                        T_out,
                        zone_air_links_t,
                        zone_hsurf_sum_t,
                    )
                    _changed = False
                    for zi in range(Z):
                        if capacity_limited[zi] or mode[zi] == "0":
                            continue
                        if mode[zi] == "H":
                            _c = float(zones[zi].get("heating_capacity", np.inf))
                            if np.isfinite(_c) and Q_hvac[zi] > _c + 1e-6:
                                capacity_limited[zi], Q_target[zi], _changed = True, _c, True
                        elif mode[zi] == "C":
                            _c = float(zones[zi].get("cooling_capacity", np.inf))
                            if np.isfinite(_c) and Q_hvac[zi] < -_c - 1e-6:
                                capacity_limited[zi], Q_target[zi], _changed = True, -_c, True
                    for _g in _gen_groups:
                        for _svc, _sgn in (("H", 1.0), ("C", -1.0)):
                            if not np.isfinite(_g[_svc]):
                                continue
                            _zs = [zi for zi in _g["zi"] if mode[zi] == _svc]
                            _val = {zi: _sgn * (Q_target[zi] if capacity_limited[zi] else Q_hvac[zi]) for zi in _zs}
                            _limit = _g[_svc]
                            if _g["priority"] != ("heating" if _svc == "H" else "cooling") and _g["priority"] != "larger":
                                # second service: what the first one left
                                _other = "C" if _svc == "H" else "H"
                                _used = sum(abs(Q_target[zi] if capacity_limited[zi] else Q_hvac[zi])
                                            for zi in _g["zi"] if mode[zi] == _other)
                                if np.isfinite(_g[_other]) and _g[_other] > 0:
                                    _limit = max(1.0 - _used / _g[_other], 0.0) * _g[_svc]
                            if sum(_val.values()) > _limit + 1e-6:
                                _req = {zi: max(_sgn * Q_req[zi], 0.0) for zi in _zs}
                                _rs = sum(_req.values())
                                for zi in _zs:
                                    share = _req[zi] / _rs if _rs > 0 else 1.0 / len(_zs)
                                    Q_target[zi] = _sgn * _limit * share
                                    capacity_limited[zi] = True
                                _changed = True
                    if not _changed:
                        break
            else:
                Theta_new = Theta_sp
                Q_hvac = Q_req

            Q_hvac = _clamp_q_hvac_by_mode(Q_hvac, mode)

            # advance state
            Theta = Theta_new
            Theta_air_t, Theta_rad_t, Theta_op_t = _zone_air_radiant_operative(Theta_new)
            for _zn, _ctx in _adaptive_zone_ctx.items():
                _ctx.record(t, float(Theta_op_t[z_idx[_zn]]), float(Q_hvac[z_idx[_zn]]))
            month_t = _month_at_tstep(t)
            T_ground_t, q_ground_zone_t, q_ground_surface_t = _ground_fluxes_from_state(
                theta_state=Theta_new,
                month_index=month_t,
                ground_data=t_Th,
                ground_links=ground_links,
                zone_names=zone_names,
            )
            q_opaque_inside_surface_t = _opaque_inside_fluxes_from_state(
                theta_state=Theta_new,
                opaque_inside_links=opaque_inside_links,
            )
            ground_temperature_buffer[t] = float(T_ground_t) if np.isfinite(T_ground_t) else np.nan

            # save outputs
            ts = sim_df.index[t]
            for zone_out in zone_output_buffers:
                zi = zone_out["zi"]
                zone_out["T_air"][t] = float(Theta_air_t[zi])
                zone_out["T_rad"][t] = float(Theta_rad_t[zi])
                zone_out["T_op"][t] = float(Theta_op_t[zi])
                _theta_op_last[zi] = float(Theta_op_t[zi])
                if zi in _mz_moist or zi in _mz_track:
                    _xe = float(_x_ext_mz[t])
                    _q_sum = _qx_sum = 0.0
                    if zi in _mz_moist:
                        # eq. (80): flow-weighted supply of the zone AHUs with moisture data
                        for _mn in _mz_moist[zi]:
                            _ao = (_ahu_step_z.get(zi) or {}).get(_mn)
                            if _ao is None or _ao.supply_humidity_ratio is None:
                                continue
                            _q = float(_ao.actual_supply_flow_m3_h) / 3600.0
                            _q_sum += _q
                            _qx_sum += _q * float(_ao.supply_humidity_ratio)
                        _xs = _qx_sum / _q_sum if _q_sum > 0.0 else _xe
                        _x_sup_mz[zi][t] = _xs
                        _q_mech_mz[zi][t] = _q_sum
                    else:
                        # zone outside the AHU moisture path: the central AHU supply enters
                        # with the declared supply moisture content, else as outdoor air
                        _ao = (_ahu_step_z.get(zi) or {}).get(_mz_track[zi])
                        _q_sum = float(_ao.actual_supply_flow_m3_h) / 3600.0 if _ao is not None else 0.0
                        _x_dec = _mz_opt(zones[zi], "latent_system_supply_moisture_kg_kg")
                        _xs = _mz_series_at(_x_dec, t) if _x_dec is not None else _xe
                    _rho_q = max(float(h_ve_z_t[zi]), 0.0) / ISO52016_CA_J_KG_K
                    _mech = min(ISO52016_RHO_A_KG_M3 * _q_sum, _rho_q)
                    _vol = float(zones[zi].get("volume") or zones[zi].get("zone_volume_m3") or 0.0)
                    _cap = ISO52016_RHO_A_KG_M3 * max(_vol, 0.0) / max(float(dt_s), 1e-9)
                    _zd = zones[zi]
                    _g = (_mz_series_at(_mz_opt(_zd, "moisture_production_kg_s", 0.0), t)
                          + float(_mz_opt(_zd, "latent_internal_fraction", 0.0) or 0.0)
                          * float(phi_int_z_t[zi]) / ISO52016_HWE_J_KG
                          - _mz_series_at(_mz_opt(_zd, "moisture_absorption_kg_s", 0.0), t))
                    if _rho_q + _cap > 0.0:
                        _x_zone_mz[zi] = (_mech * _xs + (_rho_q - _mech) * _xe + _g
                                          + _cap * _x_zone_mz[zi]) / (_rho_q + _cap)
                    if zi in _x_int_mz:
                        _x_int_mz[zi][t] = _x_zone_mz[zi]
                # set-points active in the hour and ideal request: a capacity shortage shows
                # as Q_HVAC_req - Q_HVAC and as an operative temperature off the set-point
                zone_out["T_set_H"][t] = float(Th_z[zi])
                zone_out["T_set_C"][t] = float(Tc_z[zi])
                zone_out["Q_HVAC_req"][t] = float(Q_req[zi])
                zone_out["cap_limited"][t] = int(bool(capacity_limited[zi]))
                zone_out["Q_HVAC"][t] = float(Q_hvac[zi])
                zone_out["mode"][t] = mode[zi]
                zone_out["Phi_int"][t] = float(phi_int_z_t[zi])
                zone_out["H_ve"][t] = float(h_ve_z_t[zi])
                zone_out["S_ve"][t] = float(s_ve_z_t[zi])
                _h_ve_i = float(h_ve_z_t[zi])
                _s_ve_i = float(s_ve_z_t[zi])
                zone_out["T_ve_source_eq"][t] = (
                    _s_ve_i / _h_ve_i if _h_ve_i > 0.0 else np.nan
                )
                zone_out["Q_ve"][t] = _h_ve_i * float(Theta_air_t[zi]) - _s_ve_i
                if _iz_flows:
                    # heat gained by the zone air from air flow between zones [W]
                    zone_out["Q_ve_interzone"][t] = float(
                        -(_iz_state["H"][zi] @ np.asarray(Theta_new[:Z], dtype=float))
                        + _iz_state["S"][zi]
                    )
                zone_out["H_ground"][t] = float(zone_h_ground[zi]) if zi < len(zone_h_ground) else 0.0
                zone_out["Q_ground"][t] = float(q_ground_zone_t.get(str(zone_out["name"]), 0.0))
                zone_out["night_purge_factor"][t] = float(purge_factor_z_t[zi])
                zone_out["night_purge_active"][t] = int(purge_active_z_t[zi])
            for surface_out in ground_surface_output_buffers:
                surface_out["Q_ground"][t] = float(
                    q_ground_surface_t.get(surface_out["surface_token"], 0.0)
                )
            for surface_out in opaque_inside_surface_output_buffers:
                surface_out["Q_inside"][t] = float(
                    q_opaque_inside_surface_t.get(surface_out["surface_token"], 0.0)
                )

            if progress_logger is not None:
                try:
                    log_every = int(progress_log_every_steps)
                except Exception:
                    log_every = 0
                if log_every > 0:
                    step_i = t + 1
                    if step_i == 1 or step_i == Tstepn or (step_i % log_every) == 0:
                        progress_logger(
                            "Multizone V1 progress: "
                            f"{step_i}/{Tstepn} "
                            f"({100.0 * step_i / max(1, Tstepn):.1f}%), "
                            f"timestamp={ts}"
                        )

        out_data = {}
        if len(ground_links) > 0:
            out_data["T_ground_virtual"] = ground_temperature_buffer
        for zone_out in zone_output_buffers:
            name = str(zone_out["name"])
            out_data[f"T_air_{name}"] = zone_out["T_air"]
            out_data[f"T_rad_{name}"] = zone_out["T_rad"]
            out_data[f"T_op_{name}"] = zone_out["T_op"]
            out_data[f"Q_HVAC_{name}"] = zone_out["Q_HVAC"]
            out_data[f"mode_{name}"] = zone_out["mode"]
            out_data[f"Phi_int_{name}"] = zone_out["Phi_int"]
            out_data[f"H_ve_{name}"] = zone_out["H_ve"]
            out_data[f"S_ve_{name}"] = zone_out["S_ve"]
            out_data[f"T_ve_source_eq_{name}"] = zone_out["T_ve_source_eq"]
            out_data[f"Q_ve_{name}"] = zone_out["Q_ve"]
            if _iz_flows:
                out_data[f"Q_ve_interzone_{name}"] = zone_out["Q_ve_interzone"]
            out_data[f"H_ground_{name}"] = zone_out["H_ground"]
            out_data[f"Q_ground_{name}"] = zone_out["Q_ground"]
            out_data[f"night_purge_factor_{name}"] = zone_out["night_purge_factor"]
            out_data[f"night_purge_active_{name}"] = zone_out["night_purge_active"]
            out_data[f"T_set_H_{name}"] = zone_out["T_set_H"]
            out_data[f"T_set_C_{name}"] = zone_out["T_set_C"]
            out_data[f"Q_HVAC_req_{name}"] = zone_out["Q_HVAC_req"]
            out_data[f"cap_limited_{name}"] = zone_out["cap_limited"]
        for surface_out in ground_surface_output_buffers:
            out_data[f"Q_ground_surface_{surface_out['surface_token']}"] = surface_out["Q_ground"]
        for surface_out in opaque_inside_surface_output_buffers:
            out_data[f"Q_opaque_inside_surface_{surface_out['surface_token']}"] = surface_out["Q_inside"]

        # AHU component diagnostics - 12 fields per component (from _AHU_DIAG_SPEC).
        # Column names: {col_pfx}_{comp_name}_{zone_name}.  Same field set as the
        # legacy/causal paths (_ahu_coll_to_columns), different suffix convention.
        # Columns appear only when at least one mechanical_supply component ran.
        for (zi, comp_name), _buf in _ahu_buffers.items():
            _zn = zone_names[zi]
            for col_pfx, _, _ in _AHU_DIAG_SPEC:
                out_data[f"{col_pfx}_{comp_name}_{_zn}"] = _buf[col_pfx]

        out_data["T_ext"] = T2m_arr
        for _zn, _values in _light_buffers.items():
            for _i, _field in enumerate(("daylight_lux", "electric_lux", "total_lux", "lighting_power_W", "lighting_heat_W")):
                out_data[f"{_field}_{_zn}"] = _values[:, _i]
        if _ztu_mz.active:
            for _j, _name in enumerate(_ztu_mz.names):
                out_data[f"theta_ztu_{_name}"] = _ztu_mz.theta_history[:, _j]
        for _cname, _cbuf in _central_buf.items():
            for col_pfx, _, _ in _AHU_DIAG_SPEC:
                out_data[f"{col_pfx}_{_cname}"] = _cbuf[col_pfx]
        for (_cname, _zn), _qz in _central_q_zone.items():
            out_data[f"q_vav_m3h_{_cname}_{_zn}"] = _qz          # supply delivered to the zone
        for (_cname, _zn), _qo in _central_q_oda.items():
            out_data[f"q_oda_m3h_{_cname}_{_zn}"] = _qo           # outdoor air reaching the zone
        for _zi in _mz_moist:
            _zn = str(zones[_zi].get("name"))
            out_data[f"X_sup_ahu_mix_{_zn}"] = _x_sup_mz[_zi]          # supply humidity used, eq. (80)
            out_data[f"q_sup_ahu_moist_m3_s_{_zn}"] = _q_mech_mz[_zi]
            out_data[f"X_int_ahu_{_zn}"] = _x_int_mz[_zi]              # zone moisture seen by the AHU
        # F_sh;obst applied to each window element (only the shaded ones)
        for _wname, _buf in _fsh_buffers.items():
            if np.any(_buf < 1.0 - 1e-12):
                out_data[f"F_sh_{_wname}"] = _buf
        out_data["RH_ext"] = _series_to_float_array(sim_df, "RH", default=np.nan)
        out = pd.DataFrame(out_data, index=sim_df.index)
        if _adaptive_zone_ctx:
            _logs = [c.to_dataframe().reindex(sim_df.index) for c in _adaptive_zone_ctx.values()]
            out = pd.concat([out] + _logs, axis=1)
            sim_df.attrs.pop("adaptive_envelope_ctx_map", None)
        out = out.iloc[start_idx:].copy()
        return out

    @classmethod
    def Temperature_and_Energy_needs_calculation_multizone(
        cls,
        building_object,
        path_weather_file=None,
        weather_source="epw",
        include_solar=True,
        warmup_hours=744,
        include_total=True,
        include_latent=True,
        **kwargs,
    ):
        """
        Multizone hourly/annual energy-need calculation.
        This extends the multizone coupled model with profile-driven setpoints,
        ventilation and internal gains, and returns annual KPIs per zone.

        Moisture and latent load (EN ISO 52016-1 6.5.14, ideal humidity control), per zone:
        ``include_latent=True`` adds ``X_int_kg_kg_da_<zone>``, ``G_HU_kg_s_<zone>``,
        ``G_DHU_kg_s_<zone>``, ``Phi_HU_W_<zone>``, ``Phi_DHU_W_<zone>``, ``Q_latent_W_<zone>``
        (dehumidification, latent cooling need) and ``Q_H_latent_W_<zone>`` and the annual
        ``Q_latent_annual_kWh`` / ``Q_H_latent_annual_kWh``.  Options, as in the single-zone
        engine, in the zone dictionary or as keyword arguments (zone value first):
        ``latent_rh_humidification_pct`` / ``latent_rh_dehumidification_pct`` (default 25 / 60 %)
        or ``latent_indoor_rh_pct``, ``moisture_production_kg_s``, ``moisture_absorption_kg_s``,
        ``latent_internal_fraction``, ``latent_mechanical_supply_m3_s``.  The air flow of each
        zone is its outdoor ventilation/infiltration ``H_ve``; moisture carried by air flows
        between zones (``interzone_airflows``) is not modelled.

        ``include_total=True`` appends a ``zone == "TOTAL"`` row (sum of the zones, specific
        values over the total useful floor area).  Sum the ``annual`` columns only after
        excluding that row, or pass ``include_total=False`` for the per-zone rows alone.

        Returns:
            hourly_results (pd.DataFrame):
                Contains T_air_*, T_rad_*, T_op_*, Q_HVAC_*, mode_*, Phi_int_*, H_ve_*,
                H_ground_*, Q_ground_* and, when present, T_ground_virtual plus
                per-surface Q_ground_surface_* and Q_opaque_inside_surface_* columns.
            annual_results (pd.DataFrame):
                One row per zone with heating/cooling annual needs in Wh
                (plus explicit kWh columns) and specific values.
        """
        from .generate_profile import HourlyProfileGenerator, resolve_holiday_calendar  # lazy
        _latent_keys = (
            "latent_rh_humidification_pct", "latent_rh_dehumidification_pct", "latent_indoor_rh_pct",
            "latent_internal_fraction", "moisture_production_kg_s", "moisture_absorption_kg_s",
            "latent_mechanical_supply_m3_s", "latent_ahu_moisture",
            "latent_system_supply_moisture_kg_kg",
        )
        latent_opts = {k: kwargs.pop(k) for k in _latent_keys if k in kwargs}
        hourly_results = cls.simulate_envelope_multizone_free_floating(
            building_object=building_object,
            path_weather_file=path_weather_file,
            weather_source=weather_source,
            include_solar=include_solar,
            warmup_hours=warmup_hours,
            latent_options=latent_opts,
            **kwargs,
        )

        zones = building_object.get("zones", None)
        if not zones:
            zones = [
                {
                    "name": "main",
                    "net_floor_area": float(building_object["building"]["net_floor_area"]),
                }
            ]

        annual_rows = []
        dt_h = _infer_timestep_hours_from_index(hourly_results.index, default=1.0)
        latent_by_zone = {}
        if include_latent:
            hourly_results, latent_by_zone = cls._multizone_latent_balance(
                hourly_results, zones, latent_opts, dt_h, building_object=building_object
            )
        for zone in zones:
            zname = zone["name"]
            qcol = f"Q_HVAC_{zname}"
            if qcol not in hourly_results.columns:
                continue

            area = float(zone.get("net_floor_area", building_object["building"].get("net_floor_area", 0.0)))
            q_h_w = pd.to_numeric(hourly_results[qcol], errors="coerce").fillna(0.0).clip(lower=0.0)
            q_c_w = (-pd.to_numeric(hourly_results[qcol], errors="coerce").fillna(0.0).clip(upper=0.0))
            q_h = _integrate_power_series_to_energy_wh(q_h_w, default_dt_h=dt_h)
            q_c = _integrate_power_series_to_energy_wh(q_c_w, default_dt_h=dt_h)

            annual_rows.append(
                {
                    "zone": zname,
                    "Q_H_annual": q_h,
                    "Q_C_annual": q_c,
                    "Q_H_annual_per_sqm": (q_h / area) if area > 0 else 0.0,
                    "Q_C_annual_per_sqm": (q_c / area) if area > 0 else 0.0,
                    "Q_H_annual_kWh": q_h / 1000.0,
                    "Q_C_annual_kWh": q_c / 1000.0,
                    "Q_H_annual_kWh_per_sqm": (q_h / 1000.0 / area) if area > 0 else 0.0,
                    "Q_C_annual_kWh_per_sqm": (q_c / 1000.0 / area) if area > 0 else 0.0,
                    "time_step_h": dt_h,
                }
            )
            if zname in latent_by_zone:
                q_lat, q_hlat = latent_by_zone[zname]
                annual_rows[-1].update(
                    {
                        "Q_latent_annual_kWh": q_lat / 1000.0,
                        "Q_H_latent_annual_kWh": q_hlat / 1000.0,
                        "Q_latent_annual_kWh_per_sqm": (q_lat / 1000.0 / area) if area > 0 else 0.0,
                        "Q_H_latent_annual_kWh_per_sqm": (q_hlat / 1000.0 / area) if area > 0 else 0.0,
                    }
                )

        annual_results = pd.DataFrame(annual_rows)
        if include_total:
            annual_results = _mz52016.annual_with_total(annual_results, zones)
        return hourly_results, annual_results

    @classmethod
    def _multizone_latent_balance(cls, hourly_results, zones, options, dt_h, building_object=None):
        """Moisture content and latent load per zone (EN ISO 52016-1, 6.5.14).

        Applies the single-zone balance (:func:`_zone_moisture_balance`) to each zone with
        the zone volume, its outdoor air flow ``H_ve_<zone>`` and air temperature, and the
        outdoor temperature / relative humidity.  Returns the hourly frame with the new
        columns and ``{zone: (latent cooling Wh, latent heating Wh)}``.
        """
        if "RH_ext" not in hourly_results.columns or not np.isfinite(
            hourly_results["RH_ext"].to_numpy(dtype=float)
        ).any():
            warnings.warn(
                "multizone latent balance skipped: the weather data has no relative humidity",
                stacklevel=3,
            )
            return hourly_results, {}
        new_cols = {}
        result = {}
        t_ext = hourly_results["T_ext"].to_numpy(dtype=float)
        rh_ext = hourly_results["RH_ext"].to_numpy(dtype=float)
        for zone in zones:
            zn = str(zone["name"])
            if f"H_ve_{zn}" not in hourly_results.columns:
                continue

            def opt(key, default=None):
                if zone.get(key) is not None:
                    return zone[key]
                return options.get(key, default)

            both = opt("latent_indoor_rh_pct")
            rh_hu = opt("latent_rh_humidification_pct",
                        DEFAULT_RH_SET_HUMIDIFICATION_PCT if both is None else both)
            rh_dhu = opt("latent_rh_dehumidification_pct",
                         DEFAULT_RH_SET_DEHUMIDIFICATION_PCT if both is None else both)
            phi_int = hourly_results[f"Phi_int_{zn}"].to_numpy(dtype=float)
            phi_lat_int = float(opt("latent_internal_fraction", 0.0)) * phi_int
            g_int = np.asarray(opt("moisture_production_kg_s", 0.0), dtype=float) \
                + phi_lat_int / ISO52016_HWE_J_KG
            mech_q = opt("latent_mechanical_supply_m3_s")
            x_sup_ss = opt("latent_system_supply_moisture_kg_kg")
            ahu = None
            if x_sup_ss is None and f"X_sup_ahu_mix_{zn}" in hourly_results.columns:
                # AHU moisture coupled in the heat balance: supply humidity recorded hour by hour
                x_sup_ss = hourly_results[f"X_sup_ahu_mix_{zn}"].to_numpy(dtype=float)
                x_sup_ss = np.where(np.isfinite(x_sup_ss), x_sup_ss, np.nan)
                mech_q = hourly_results[f"q_sup_ahu_moist_m3_s_{zn}"].to_numpy(dtype=float)
            elif x_sup_ss is None:
                ahu = _ahu_supply_moisture(building_object, hourly_results,
                                           opt("latent_ahu_moisture", "auto"), zone=zone)
            if ahu is not None:
                # fallback: supply moisture from the zone moisture content after the simulation
                x_sup_ss, mech_q = ahu["fn"], ahu["q_m3_s"]
            mb = _zone_moisture_balance(
                hourly_results[f"H_ve_{zn}"].to_numpy(dtype=float),
                hourly_results[f"T_air_{zn}"].to_numpy(dtype=float),
                t_ext,
                rh_ext,
                float(zone.get("volume") or zone.get("zone_volume_m3") or 0.0),
                dt_h * 3600.0,
                rh_hu,
                rh_dhu,
                g_int_kg_s=g_int,
                g_abs_kg_s=opt("moisture_absorption_kg_s", 0.0),
                x_sup_ss_kg_kg=x_sup_ss,
                q_mech_rho_kg_s=None if mech_q is None
                else ISO52016_RHO_A_KG_M3 * np.asarray(mech_q, dtype=float),
            )
            new_cols[f"X_int_kg_kg_da_{zn}"] = mb["x_int"]
            if "x_int_ss" in mb and f"X_int_ahu_{zn}" in hourly_results.columns:
                # coupled AHU: report the zone moisture content the AHU actually saw
                mb["x_int_ss"] = hourly_results[f"X_int_ahu_{zn}"].to_numpy(dtype=float)
            if "x_int_ss" in mb:
                new_cols[f"X_sup_ss_kg_kg_da_{zn}"] = mb["x_sup_ss"]
                new_cols[f"X_int_ss_kg_kg_da_{zn}"] = mb["x_int_ss"]
                new_cols[f"Phi_ss_HU_W_{zn}"] = mb["phi_ss_hu_w"]
                new_cols[f"Phi_ss_DHU_W_{zn}"] = mb["phi_ss_dhu_w"]
            if ahu is not None and x_sup_ss is ahu["fn"]:
                new_cols.update(ahu["record"])
            new_cols[f"G_HU_kg_s_{zn}"] = mb["g_hu_kg_s"]
            new_cols[f"G_DHU_kg_s_{zn}"] = mb["g_dhu_kg_s"]
            new_cols[f"Phi_HU_W_{zn}"] = mb["phi_hu_w"]
            new_cols[f"Phi_DHU_W_{zn}"] = mb["phi_dhu_w"]
            new_cols[f"Q_latent_W_{zn}"] = mb["phi_dhu_w"]
            new_cols[f"Q_H_latent_W_{zn}"] = mb["phi_hu_w"]
            result[zn] = (
                _integrate_power_series_to_energy_wh(pd.Series(mb["phi_dhu_w"], index=hourly_results.index),
                                                     default_dt_h=dt_h),
                _integrate_power_series_to_energy_wh(pd.Series(mb["phi_hu_w"], index=hourly_results.index),
                                                     default_dt_h=dt_h),
            )
        if new_cols:
            hourly_results = pd.concat(
                [hourly_results, pd.DataFrame(new_cols, index=hourly_results.index)], axis=1
            )
        return hourly_results, result

    @classmethod
    def _build_single_zone_building_object_for_core(cls, building_object: dict, zone_name: str) -> dict:
        """
        Build a single-zone BUI view for the legacy `_Temperature_and_Energy_needs_calculation_core`.
        INTERNAL partitions are converted to adiabatic surfaces for the per-zone core run.
        """
        def _normalize_building_type(bt_value):
            if bt_value is None:
                return None
            bt_str = str(bt_value).strip()
            if bt_str == "" or bt_str.lower() in {"none", "null", "nan"}:
                return None
            return bt_str

        bui = copy.deepcopy(building_object)
        zones = building_object.get("zones", []) or [
            {
                "name": "main",
                "net_floor_area": float(building_object["building"]["net_floor_area"]),
            }
        ]
        zone = next((z for z in zones if z.get("name") == zone_name), None)
        if zone is None:
            raise ValueError(f"Unknown zone '{zone_name}'")

        zone_area = float(zone.get("net_floor_area", building_object["building"].get("net_floor_area", 50.0)))

        bui["building"] = copy.deepcopy(building_object.get("building", {}))
        bui["zone_name"] = zone_name
        bui["building"]["zone_name"] = zone_name
        bui["building"]["net_floor_area"] = zone_area
        bui["building"]["adj_zones_present"] = False
        bui["building"]["number_adj_zone"] = 0
        # Zone-specific volume: set from zone dict if present, then remove any
        # inherited global keys so the legacy lookup cannot silently use building-total
        # airflow for per-zone constant_ach.
        _hybrid_zone_vol = (
            zone.get("zone_volume_m3")
            or zone.get("zone_volume")
            or zone.get("volume")
        )
        # Remove ALL inherited global volume keys before optionally setting
        # the zone-specific one. zone_volume_m3 must be cleared too, otherwise
        # a global "zone_volume_m3" in building_object["building"] survives the
        # deepcopy and is preferred by the legacy lookup at building.zone_volume_m3.
        for _vk in ("volume", "zone_volume", "zone_volume_m3"):
            bui["building"].pop(_vk, None)
        if _hybrid_zone_vol is not None:
            bui["building"]["zone_volume_m3"] = float(_hybrid_zone_vol)

        zone_bt = _normalize_building_type(zone.get("building_type_class"))
        global_bt = _normalize_building_type(building_object.get("building", {}).get("building_type_class"))
        bui["building"]["building_type_class"] = zone_bt or global_bt or "Residential_apartment"

        bui["adjacent_zones"] = []
        selected_surfaces = []
        for surf in building_object.get("building_surface", []):
            s = copy.deepcopy(surf)
            bnd = str(s.get("boundary", "OUTDOORS")).upper()
            s_zone = s.get("zone", zone_name)
            s_adj = s.get("adjacent_zone", None)

            if bnd == "INTERNAL":
                if s_zone == zone_name or s_adj == zone_name:
                    s["boundary"] = "ADIABATIC"
                    s["type"] = "adiabatic"
                    s["zone"] = zone_name
                    s.pop("adjacent_zone", None)
                    s["sky_view_factor"] = 0.0
                    s["name"] = f"{s.get('name', 'internal')}_{zone_name}_adiabatic"
                    s.setdefault("name_adj_zone", None)
                    selected_surfaces.append(s)
            elif s_zone == zone_name:
                s.setdefault("name_adj_zone", None)
                selected_surfaces.append(s)

        if len(selected_surfaces) == 0:
            raise ValueError(f"Zone '{zone_name}' has no surfaces for core simulation")

        bui["building_surface"] = selected_surfaces

        bp = bui.setdefault("building_parameters", {})
        sp = bp.setdefault("temperature_setpoints", {})
        sp["heating_setpoint"] = float(zone.get("heating_setpoint", sp.get("heating_setpoint", 20.0)))
        sp["cooling_setpoint"] = float(zone.get("cooling_setpoint", sp.get("cooling_setpoint", 26.0)))
        sp["heating_setback"] = float(zone.get("heating_setback", sp.get("heating_setback", 16.0)))
        sp["cooling_setback"] = float(zone.get("cooling_setback", sp.get("cooling_setback", 30.0)))

        caps = bp.setdefault("system_capacities", {})
        if zone.get("heating_capacity") is not None:
            caps["heating_capacity"] = float(zone["heating_capacity"])
        if zone.get("cooling_capacity") is not None:
            caps["cooling_capacity"] = float(zone["cooling_capacity"])

        vent = bp.setdefault("ventilation", {})
        vent_type = str(zone.get("ventilation_type", "none")).strip().lower()
        if vent_type in ("none", "off", "disabled", ""):
            vent_type = "custom"
        vent["ventilation_type"] = vent_type
        vent["flow_rate_per_person"] = float(zone.get("flow_rate_per_person", 0.0))
        vent["custom_heat_transfer_coefficient_ventilation"] = float(
            zone.get("custom_heat_transfer_coefficient_ventilation", 0.0)
        )
        vent["infiltration_flow_per_exterior_area_m3_s_m2"] = float(
            zone.get("infiltration_flow_per_exterior_area_m3_s_m2", 0.0)
        )
        vent["infiltration_coeff_constant"] = float(zone.get("infiltration_coeff_constant", 0.0))
        vent["infiltration_coeff_temperature"] = float(zone.get("infiltration_coeff_temperature", 0.0))
        vent["infiltration_coeff_velocity"] = float(zone.get("infiltration_coeff_velocity", 0.0))
        vent["infiltration_coeff_velocity_squared"] = float(
            zone.get("infiltration_coeff_velocity_squared", 0.0)
        )
        vent["infiltration_include_transparent_area"] = bool(
            zone.get("infiltration_include_transparent_area", True)
        )
        vent["infiltration_exterior_area_mode"] = str(
            zone.get("infiltration_exterior_area_mode", "outdoors_only")
        )
        vent["infiltration_wind_reduction_factor"] = float(
            zone.get("infiltration_wind_reduction_factor", 1.0)
        )
        vent["infiltration_effective_leakage_area_m2"] = float(
            zone.get("infiltration_effective_leakage_area_m2", 0.0)
        )
        vent["infiltration_stack_coefficient"] = float(
            zone.get("infiltration_stack_coefficient", 0.0)
        )
        vent["infiltration_wind_coefficient"] = float(
            zone.get("infiltration_wind_coefficient", 0.0)
        )
        vent["infiltration_schedule_multiplier"] = float(
            zone.get("infiltration_schedule_multiplier", 1.0)
        )
        # Pass through new components list when present in "ventilation" sub-key
        _zone_vent_obj = zone.get("ventilation", {})
        if isinstance(_zone_vent_obj, dict) and "components" in _zone_vent_obj:
            vent["components"] = _zone_vent_obj["components"]

        # Forward zone-level ventilation/heating/cooling profiles when present.
        # The legacy profile generator reads these top-level building_parameters
        # keys; occupancy/appliances/lighting go through internal_gains instead.
        for _pkey in ("ventilation_profile", "heating_profile", "cooling_profile"):
            _zone_prof = zone.get(_pkey)
            if _zone_prof is not None:
                bp[_pkey] = copy.deepcopy(_zone_prof)

        # Forward zone-level internal_gains (occupancy/appliances/lighting
        # schedules) when present.  Direct assignment is required because bp is
        # already deep-copied from global building_parameters, so setdefault()
        # would be a no-op when the global already has the key.
        _zone_gains = zone.get("internal_gains")
        _global_gains = building_object.get("building_parameters", {}).get("internal_gains", [])
        bp["internal_gains"] = copy.deepcopy(
            _zone_gains if _zone_gains is not None else _global_gains
        )

        return bui

    @classmethod
    def compute_internal_partition_coupling_from_zone_temperatures(
        cls,
        building_object: dict,
        zone_temperature_df: pd.DataFrame,
        path_weather_file=None,
        weather_source="epw",
        include_solar=True,
        delta_Theta_er=11.0,
        dt_s=3600.0,
        internal_convection_model=None,
        external_convection_model=None,
        external_convection_h_min=None,
        external_radiation_model=None,
        sky_temperature_model=None,
        external_emissivity_default=None,
    ) -> pd.DataFrame:
        """
        Compute INTERNAL partition heat exchange by clamping zone air temperatures and
        solving envelope nodes. Returns `Q_cpl_<zone>` [W], positive when heat enters zone air.
        """
        sim_df = cls().Weather_data_bui(
            building_object, path_weather_file, weather_source=weather_source
        ).simulation_df
        sim_df = sim_df.copy()
        sim_df.index = pd.DatetimeIndex(sim_df.index)
        sim_df = sim_df.loc[~sim_df.index.duplicated(keep="first")].copy()
        sim_df = sim_df.sort_index()
        T2m_arr = _series_to_float_array(sim_df, "T2m")

        zones = building_object.get("zones", None)
        if not zones:
            zones = [
                {
                    "name": "main",
                    "net_floor_area": float(building_object["building"]["net_floor_area"]),
                }
            ]
        zone_names = [z["name"] for z in zones]
        Z = len(zone_names)
        z_idx = {name: i for i, name in enumerate(zone_names)}
        h_ci_model = _resolve_internal_convection_model(
            building_object,
            internal_convection_model,
        )
        h_ce_model = _resolve_external_convection_model(
            building_object,
            external_convection_model,
        )
        h_ce_min = _resolve_external_convection_h_min(
            building_object,
            external_convection_h_min,
        )
        h_re_model = _resolve_external_radiation_model(
            building_object,
            external_radiation_model,
        )
        sky_t_model = _resolve_sky_temperature_model(
            building_object,
            sky_temperature_model,
        )
        eps_ext_default = _resolve_default_external_emissivity(
            building_object,
            external_emissivity_default,
        )

        # Accept columns as bare zone name or prefixed names
        temp_df = zone_temperature_df.copy()
        temp_df.index = pd.DatetimeIndex(temp_df.index)
        temp_df = temp_df.loc[~temp_df.index.duplicated(keep="first")].copy()
        temp_df = temp_df.sort_index()
        zone_t = pd.DataFrame(index=temp_df.index)
        for name in zone_names:
            if name in temp_df.columns:
                col = name
            elif f"T_air_{name}" in temp_df.columns:
                col = f"T_air_{name}"
            elif f"T_op_core_{name}" in temp_df.columns:
                col = f"T_op_core_{name}"
            elif f"T_op_{name}" in temp_df.columns:
                col = f"T_op_{name}"
            else:
                raise ValueError(f"Missing temperature column for zone '{name}' in zone_temperature_df")
            zone_t[name] = pd.to_numeric(temp_df[col], errors="coerce")

        common_idx = sim_df.index.intersection(zone_t.index)
        if len(common_idx) == 0:
            raise ValueError("No overlapping timestamps between weather and zone temperatures")
        sim_df = sim_df.loc[common_idx].copy()
        zone_t = zone_t.loc[common_idx].copy().ffill().bfill()
        zone_t = zone_t.loc[~zone_t.index.duplicated(keep="first")].copy()
        n_steps = min(len(sim_df), len(zone_t))
        sim_df = sim_df.iloc[:n_steps].copy()
        zone_t = zone_t.iloc[:n_steps].copy()

        surfaces = building_object["building_surface"]
        Nsurf = len(surfaces)
        for surf in surfaces:
            bnd = surf.get("boundary", "OUTDOORS").upper()
            if bnd == "GROUND":
                surf["ISO52016_type_string"] = "GR"
            elif bnd == "ADIABATIC":
                surf["ISO52016_type_string"] = "AD"
            elif bnd in ("INTERNAL", "UNCONDITIONED", "ADJACENT"):
                surf["ISO52016_type_string"] = "ADJ"
            else:
                surf["ISO52016_type_string"] = (
                    "W" if surf.get("type", "").lower() == "transparent" else "OP"
                )

        def _orientation_string(surf):
            ori_existing = str(surf.get("ISO52016_orientation_string", "")).upper()
            if ori_existing in {"HOR"} | set(_ORIENTATION_LABELS_8):
                return ori_existing
            ori = surf.get("orientation", {}) or {}
            az = ori.get("azimuth", None)
            tilt = ori.get("tilt", None)
            try:
                az_f = float(az) % 360.0
                tilt_f = float(tilt)
            except Exception:
                return "SV"
            return _classify_surface_orientation(az_f, tilt_f, fallback_vertical_label="SV")

        for surf in surfaces:
            surf.setdefault("sky_view_factor", 0.0)
            surf["ISO52016_orientation_string"] = _orientation_string(surf)
            _apply_surface_heat_transfer_defaults(surf)

        def _get(surf, key, default):
            v = surf.get(key, None)
            return float(v) if v is not None else float(default)

        nodes = cls().Number_of_nodes_element(building_object)
        for i, surf in enumerate(surfaces):
            if surf.get("boundary", "").upper() == "ADIABATIC":
                nodes.Pln[i] = 0

        PlnSum = np.array([0] * Nsurf, dtype=int)
        for i in range(1, Nsurf):
            PlnSum[i] = PlnSum[i - 1] + int(nodes.Pln[i - 1])
        nodes.PlnSum = PlnSum
        nodes.Rn = int(PlnSum[-1] + int(nodes.Pln[-1]) + 1)

        has_ground = any(surf["ISO52016_type_string"] == "GR" for surf in surfaces)
        t_Th = (
            cls().Temp_calculation_of_ground(
                building_object,
                path_weather_file=path_weather_file,
                weather_source=weather_source,
            )
            if has_ground
            else None
        )
        h_pli_eli = cls().Conductance_node_of_element(building_object).h_pli_eli
        kappa_pli_eli = cls().Areal_heat_capacity_of_element(building_object).kappa_pli_eli
        a_sol_pli_eli = cls().Solar_absorption_of_element(building_object).a_sol_pli_eli

        Ntot = Z + (nodes.Rn - 1)

        def _sys_row_from_surface_ri(ri: int) -> int:
            return Z + (ri - 1)

        def _solve(A: np.ndarray, B: np.ndarray) -> np.ndarray:
            diag_min = max(1e-6, 1e-9 * np.linalg.norm(A, ord=np.inf))
            d = np.diag(A).copy()
            np.maximum(d, diag_min, out=d)
            np.fill_diagonal(A, d)
            return np.linalg.solve(A, B)

        def _month_at_tstep(tstep: int) -> int:
            try:
                m = int(sim_df.index.month[tstep])
                if 1 <= m <= 12:
                    return m - 1
            except Exception:
                pass
            if "day of year" in sim_df.columns:
                try:
                    doy = int(sim_df["day of year"].iloc[tstep])
                    doy = max(1, min(366, doy))
                    base_year = 2008 if doy == 366 else 2009
                    m = int((pd.Timestamp(base_year, 1, 1) + pd.Timedelta(days=doy - 1)).month)
                    return m - 1
                except Exception:
                    pass
            ts = pd.to_datetime(sim_df.index[tstep], errors="coerce")
            if pd.notna(ts):
                return int(ts.month) - 1
            return 0


        def assemble(theta_prev: np.ndarray, tstep: int, t_air_vec: np.ndarray):
            A = np.zeros((Ntot, Ntot), dtype=float)
            B = np.zeros((Ntot,), dtype=float)
            zone_internal_links = [[] for _ in range(Z)]
            T_out = float(T2m_arr[tstep])
            u_wind = 0.0
            if "WS10m" in sim_df.columns:
                u_wind = float(pd.to_numeric(sim_df["WS10m"], errors="coerce").iloc[tstep])
            if not np.isfinite(u_wind):
                u_wind = 0.0
            T_sky = _sky_temperature_from_weather(sim_df, tstep, sky_t_model)

            # Clamp air nodes to provided zone temperatures
            for zi in range(Z):
                A[zi, zi] = 1.0
                B[zi] = float(t_air_vec[zi])

            for Eli, surf in enumerate(surfaces):
                n_nodes = int(nodes.Pln[Eli])
                if n_nodes == 0:
                    continue

                A_s = float(surf["area"])
                h_ci_tab = _get(
                    surf,
                    "convective_heat_transfer_coefficient_internal",
                    _surface_heat_transfer_default_value(
                        surf,
                        "convective_heat_transfer_coefficient_internal",
                    ),
                )
                h_ri = _get(
                    surf,
                    "radiative_heat_transfer_coefficient_internal",
                    _surface_heat_transfer_default_value(
                        surf,
                        "radiative_heat_transfer_coefficient_internal",
                    ),
                )
                h_ce_tab = _get(
                    surf,
                    "convective_heat_transfer_coefficient_external",
                    _surface_heat_transfer_default_value(
                        surf,
                        "convective_heat_transfer_coefficient_external",
                    ),
                )
                h_re_tab = _get(
                    surf,
                    "radiative_heat_transfer_coefficient_external",
                    _surface_heat_transfer_default_value(
                        surf,
                        "radiative_heat_transfer_coefficient_external",
                    ),
                )
                svf = _get(surf, "sky_view_factor", 0.0)

                zone_A = surf.get("zone", zone_names[0])
                if zone_A not in z_idx:
                    continue
                air_A = z_idx[zone_A]
                r_in = _sys_row_from_surface_ri(1 + nodes.PlnSum[Eli] + (n_nodes - 1))
                h_ci = _internal_h_ci_value(
                    surf,
                    h_ci_model,
                    t_air_c=float(t_air_vec[air_A]),
                    t_surf_c=float(theta_prev[r_in]),
                    fallback_h_ci=h_ci_tab,
                )

                bnd = surf.get("boundary", "OUTDOORS").upper()
                is_internal = bnd == "INTERNAL"
                if is_internal:
                    zone_B = surf.get("adjacent_zone", None)
                    if zone_B is None or zone_B not in z_idx:
                        continue
                    air_B = z_idx[zone_B]
                else:
                    air_B = None

                for Pli in range(n_nodes):
                    ri = 1 + nodes.PlnSum[Eli] + Pli
                    R = _sys_row_from_surface_ri(ri)

                    cap = (float(kappa_pli_eli[Pli, Eli]) * A_s) / dt_s
                    A[R, R] += cap
                    B[R] += cap * theta_prev[R]

                    if Pli > 0:
                        h = float(h_pli_eli[Pli - 1, Eli]) * A_s
                        r_prev = _sys_row_from_surface_ri(ri - 1)
                        A[R, R] += h
                        A[R, r_prev] -= h
                    if Pli < n_nodes - 1:
                        h = float(h_pli_eli[Pli, Eli]) * A_s
                        r_next = _sys_row_from_surface_ri(ri + 1)
                        A[R, R] += h
                        A[R, r_next] -= h

                    if Pli == n_nodes - 1:
                        h_tot = (h_ci + h_ri) * A_s
                        A[R, R] += h_tot
                        A[R, air_A] -= h_tot
                        if is_internal:
                            zone_internal_links[air_A].append((R, h_tot))

                    if Pli == 0:
                        if is_internal:
                            # internal surface of the adjacent zone (Table 25, reversed
                            # heat flow for floors/ceilings), not the external fields
                            h_cb, h_rb = _partition_side_b_coefficients(surf)
                            h_tot = (h_cb + h_rb) * A_s
                            A[R, R] += h_tot
                            A[R, air_B] -= h_tot
                            zone_internal_links[air_B].append((R, h_tot))
                        else:
                            tstr = surf["ISO52016_type_string"]
                            if tstr == "OP" or tstr == "W":
                                h_ce_use = _dynamic_external_convection_h(
                                    surface=surf,
                                    T_surf_C=float(theta_prev[R]),
                                    T_air_C=float(T_out),
                                    u_wind_ms=float(u_wind),
                                    model=h_ce_model,
                                    h_min=h_ce_min,
                                    fallback_h_ce=h_ce_tab,
                                )
                                if h_re_model == "dynamic":
                                    eps_ext = _surface_external_emissivity(
                                        surf,
                                        eps_ext_default,
                                    )
                                    h_re_use, T_ref_re = _dynamic_external_radiative_h_and_ref(
                                        surface=surf,
                                        T_surf_C=float(theta_prev[R]),
                                        T_sky_C=float(T_sky),
                                        T_air_C=float(T_out),
                                        epsilon=eps_ext,
                                    )
                                    h_ext = (h_ce_use + h_re_use) * A_s
                                    A[R, R] += h_ext
                                    B[R] += (h_ce_use * T_out + h_re_use * T_ref_re) * A_s
                                else:
                                    h_ext = (h_ce_use + h_re_tab) * A_s
                                    A[R, R] += h_ext
                                    B[R] += h_ext * T_out
                                    B[R] += -(svf * h_re_tab * float(delta_Theta_er) * A_s)
                                if include_solar and tstr == "OP":
                                    ori = surf.get("ISO52016_orientation_string", "SV")
                                    col = f"I_sol_tot_{ori}"
                                    if col in sim_df.columns:
                                        B[R] += float(a_sol_pli_eli[Pli, Eli]) * A_s * float(sim_df[col].iloc[tstep])
                            elif tstr == "GR" and t_Th is not None:
                                month = _month_at_tstep(tstep)
                                T_gr = float(t_Th.Theta_gr_ve[month])
                                # R_gr_ve is area-specific [m2K/W]; convert it to a
                                # per-surface conductance so total ground coupling
                                # scales with the actual slab area of each zone.
                                h_gr = _ground_conductance_w_per_k(A_s, t_Th)
                                A[R, R] += h_gr
                                B[R] += h_gr * T_gr

            return A, B, zone_internal_links

        Theta = np.full((Ntot,), 20.0, dtype=float)
        for zi, name in enumerate(zone_names):
            Theta[zi] = float(zone_t[name].iloc[0])

        out = pd.DataFrame(index=sim_df.index)
        for t in range(len(sim_df)):
            t_air_vec = np.array([float(zone_t[name].iloc[t]) for name in zone_names], dtype=float)
            A, B, internal_links = assemble(Theta, t, t_air_vec)
            Theta_new = _solve(A, B)

            for zi, name in enumerate(zone_names):
                q_cpl = 0.0
                for (R_surf, h_tot) in internal_links[zi]:
                    q_cpl += float(h_tot) * (float(Theta_new[R_surf]) - float(t_air_vec[zi]))
                out.loc[sim_df.index[t], f"Q_cpl_{name}"] = float(q_cpl)

            Theta = Theta_new

        out = out.loc[~out.index.duplicated(keep="first")].copy()
        out = out.sort_index()
        return out

    @classmethod
    def Temperature_and_Energy_needs_calculation_multizone_hybrid(
        cls,
        building_object,
        path_weather_file=None,
        weather_source="epw",
        include_solar=True,
        max_iterations=6,
        tolerance_w=10.0,
        relaxation=0.6,
        occupants_schedule_workdays=None,
        occupants_schedule_weekend=None,
        appliances_schedule_workdays=None,
        appliances_schedule_weekend=None,
        lighting_schedule_workdays=None,
        lighting_schedule_weekend=None,
        **kwargs,
    ):
        """
        Hybrid iterative multizone:
          1) run `_Temperature_and_Energy_needs_calculation_core` per zone
          2) compute INTERNAL coupling from coupled envelope nodes
          3) feed coupling back as external internal gain series
          4) iterate until convergence.

        Returns:
            hourly_hybrid, annual_hybrid, iterations_df
        """
        reject_explicit_midplane_in_multizone(building_object)
        zones = building_object.get("zones", None)
        if not zones:
            zones = [
                {
                    "name": "main",
                    "net_floor_area": float(building_object["building"]["net_floor_area"]),
                }
            ]
        if (
            building_object.get("interzone_airflows")
            or any(z.get("free_floating") for z in zones)
            or any(str(s.get("boundary", "")).upper() in ("UNCONDITIONED", "ADJACENT")
                   for s in building_object.get("building_surface", []))
        ):
            raise NotImplementedError(
                "the hybrid iterative multizone method couples zones only through the INTERNAL "
                "partitions: air flow between zones (interzone_airflows), free-floating zones "
                "and unconditioned adjacent zones (boundary UNCONDITIONED) need "
                "Temperature_and_Energy_needs_calculation_multizone"
            )
        zone_names = [z["name"] for z in zones]
        if kwargs.get("plant") is not None:
            raise ValueError(
                "plant is supported only by the single-zone calculation "
                "(Temperature_and_Energy_needs_calculation); the hybrid multizone "
                "runs each zone several times and would share one plant between zones."
            )
        coupling_h_ci_model = kwargs.get("internal_convection_model", None)
        coupling_h_ce_model = kwargs.get("external_convection_model", None)
        coupling_h_ce_min = kwargs.get("external_convection_h_min", None)
        coupling_h_re_model = kwargs.get("external_radiation_model", None)
        coupling_sky_model = kwargs.get("sky_temperature_model", None)
        coupling_eps_ext = kwargs.get("external_emissivity_default", None)

        zone_models = {
            name: cls._build_single_zone_building_object_for_core(building_object, name)
            for name in zone_names
        }

        coupling_map = {name: None for name in zone_names}
        uncoupled_hourly = {}
        iteration_rows = []

        final_zone_hourly = None
        for it in range(1, int(max_iterations) + 1):
            zone_hourly = {}
            for name in zone_names:
                ext_series = coupling_map[name]
                ext_values = None if ext_series is None else np.asarray(ext_series.values, dtype=float)
                hourly, _, _ = cls._Temperature_and_Energy_needs_calculation_core(
                    zone_models[name],
                    weather_source=weather_source,
                    path_weather_file=path_weather_file,
                    external_internal_gains_series=ext_values,
                    occupants_schedule_workdays=occupants_schedule_workdays,
                    occupants_schedule_weekend=occupants_schedule_weekend,
                    appliances_schedule_workdays=appliances_schedule_workdays,
                    appliances_schedule_weekend=appliances_schedule_weekend,
                    lighting_schedule_workdays=lighting_schedule_workdays,
                    lighting_schedule_weekend=lighting_schedule_weekend,
                    **kwargs,
                )
                hourly = hourly.loc[~hourly.index.duplicated(keep="first")].copy()
                hourly = hourly.sort_index()
                zone_hourly[name] = hourly
                if it == 1:
                    uncoupled_hourly[name] = hourly.copy()

            common_idx = None
            for name in zone_names:
                common_idx = zone_hourly[name].index if common_idx is None else common_idx.intersection(zone_hourly[name].index)
            if common_idx is None or len(common_idx) == 0:
                raise ValueError("No overlapping timestamps across zone core simulations")
            common_idx = common_idx.sort_values()

            zone_temp_df = pd.DataFrame(index=common_idx)
            for name in zone_names:
                zone_temp_df[name] = pd.to_numeric(
                    zone_hourly[name].reindex(common_idx)["T_op"], errors="coerce"
                ).ffill().bfill()

            coupling_now = cls.compute_internal_partition_coupling_from_zone_temperatures(
                building_object=building_object,
                zone_temperature_df=zone_temp_df,
                path_weather_file=path_weather_file,
                weather_source=weather_source,
                include_solar=include_solar,
                internal_convection_model=coupling_h_ci_model,
                external_convection_model=coupling_h_ce_model,
                external_convection_h_min=coupling_h_ce_min,
                external_radiation_model=coupling_h_re_model,
                sky_temperature_model=coupling_sky_model,
                external_emissivity_default=coupling_eps_ext,
            )
            coupling_now = coupling_now.loc[~coupling_now.index.duplicated(keep="first")].copy()
            coupling_now = coupling_now.reindex(common_idx).fillna(0.0)

            max_delta = 0.0
            mean_delta = 0.0
            new_coupling_map = {}
            for name in zone_names:
                col = f"Q_cpl_{name}"
                now = pd.to_numeric(coupling_now[col], errors="coerce").fillna(0.0)
                prev = coupling_map[name]
                if prev is None:
                    prev = pd.Series(0.0, index=common_idx)
                else:
                    prev = pd.to_numeric(prev.reindex(common_idx), errors="coerce").fillna(0.0)

                delta = (now - prev).abs()
                max_delta = max(max_delta, float(delta.max()))
                mean_delta += float(delta.mean())
                new_coupling_map[name] = (1.0 - float(relaxation)) * prev + float(relaxation) * now

            mean_delta = mean_delta / max(len(zone_names), 1)
            iteration_rows.append(
                {
                    "iteration": it,
                    "max_abs_delta_coupling_W": max_delta,
                    "mean_abs_delta_coupling_W": mean_delta,
                }
            )

            coupling_map = new_coupling_map
            final_zone_hourly = zone_hourly
            if max_delta <= float(tolerance_w):
                break

        # Final coherent pass with latest coupling map
        final_zone_hourly = {}
        for name in zone_names:
            ext_values = np.asarray(coupling_map[name].values, dtype=float) if coupling_map[name] is not None else None
            hourly, _, _ = cls._Temperature_and_Energy_needs_calculation_core(
                zone_models[name],
                weather_source=weather_source,
                path_weather_file=path_weather_file,
                external_internal_gains_series=ext_values,
                occupants_schedule_workdays=occupants_schedule_workdays,
                occupants_schedule_weekend=occupants_schedule_weekend,
                appliances_schedule_workdays=appliances_schedule_workdays,
                appliances_schedule_weekend=appliances_schedule_weekend,
                lighting_schedule_workdays=lighting_schedule_workdays,
                lighting_schedule_weekend=lighting_schedule_weekend,
                **kwargs,
            )
            hourly = hourly.loc[~hourly.index.duplicated(keep="first")].copy()
            hourly = hourly.sort_index()
            final_zone_hourly[name] = hourly

        common_idx = None
        for name in zone_names:
            common_idx = final_zone_hourly[name].index if common_idx is None else common_idx.intersection(final_zone_hourly[name].index)
        if common_idx is None or len(common_idx) == 0:
            raise ValueError("No overlapping timestamps in final hybrid zone runs")
        common_idx = common_idx.sort_values()

        zone_temp_df = pd.DataFrame(index=common_idx)
        for name in zone_names:
            zone_temp_df[name] = pd.to_numeric(
                final_zone_hourly[name].reindex(common_idx)["T_op"], errors="coerce"
            ).ffill().bfill()

        coupling_final = cls.compute_internal_partition_coupling_from_zone_temperatures(
            building_object=building_object,
            zone_temperature_df=zone_temp_df,
            path_weather_file=path_weather_file,
            weather_source=weather_source,
            include_solar=include_solar,
            internal_convection_model=coupling_h_ci_model,
            external_convection_model=coupling_h_ce_model,
            external_convection_h_min=coupling_h_ce_min,
            external_radiation_model=coupling_h_re_model,
            sky_temperature_model=coupling_sky_model,
            external_emissivity_default=coupling_eps_ext,
        )
        coupling_final = coupling_final.loc[~coupling_final.index.duplicated(keep="first")].copy()
        coupling_final = coupling_final.reindex(common_idx).fillna(0.0)

        hourly_hybrid = pd.DataFrame(index=common_idx)
        annual_rows = []
        dt_h = _infer_timestep_hours_from_index(common_idx, default=1.0)
        for zone in zones:
            name = zone["name"]
            h_fin = final_zone_hourly[name].reindex(common_idx)
            h_unc = uncoupled_hourly.get(name, h_fin).reindex(common_idx)
            q_col = f"Q_HC_hybrid_{name}"
            hourly_hybrid[f"T_op_core_{name}"] = pd.to_numeric(h_fin["T_op"], errors="coerce")
            hourly_hybrid[f"Q_HC_uncoupled_{name}"] = pd.to_numeric(h_unc["Q_HC"], errors="coerce")
            hourly_hybrid[f"Q_cpl_{name}"] = pd.to_numeric(coupling_final[f"Q_cpl_{name}"], errors="coerce")
            hourly_hybrid[q_col] = pd.to_numeric(h_fin["Q_HC"], errors="coerce")

            area = float(zone.get("net_floor_area", building_object["building"].get("net_floor_area", 0.0)))
            q = pd.to_numeric(hourly_hybrid[q_col], errors="coerce").fillna(0.0)
            q_unc = pd.to_numeric(hourly_hybrid[f"Q_HC_uncoupled_{name}"], errors="coerce").fillna(0.0)
            q_h = _integrate_power_series_to_energy_wh(q.clip(lower=0.0), default_dt_h=dt_h)
            q_c = _integrate_power_series_to_energy_wh((-q.clip(upper=0.0)), default_dt_h=dt_h)
            q_h_unc = _integrate_power_series_to_energy_wh(q_unc.clip(lower=0.0), default_dt_h=dt_h)
            q_c_unc = _integrate_power_series_to_energy_wh((-q_unc.clip(upper=0.0)), default_dt_h=dt_h)
            annual_rows.append(
                {
                    "zone": name,
                    "Q_H_annual_hybrid": q_h,
                    "Q_C_annual_hybrid": q_c,
                    "Q_H_annual_uncoupled": q_h_unc,
                    "Q_C_annual_uncoupled": q_c_unc,
                    "Delta_Q_H_annual": q_h - q_h_unc,
                    "Delta_Q_C_annual": q_c - q_c_unc,
                    "Q_H_annual_hybrid_per_sqm": (q_h / area) if area > 0 else 0.0,
                    "Q_C_annual_hybrid_per_sqm": (q_c / area) if area > 0 else 0.0,
                    "Q_H_annual_hybrid_kWh": q_h / 1000.0,
                    "Q_C_annual_hybrid_kWh": q_c / 1000.0,
                    "Q_H_annual_uncoupled_kWh": q_h_unc / 1000.0,
                    "Q_C_annual_uncoupled_kWh": q_c_unc / 1000.0,
                    "Delta_Q_H_annual_kWh": (q_h - q_h_unc) / 1000.0,
                    "Delta_Q_C_annual_kWh": (q_c - q_c_unc) / 1000.0,
                    "time_step_h": dt_h,
                }
            )

        annual_hybrid = pd.DataFrame(annual_rows)
        iterations_df = pd.DataFrame(iteration_rows)
        hourly_hybrid = hourly_hybrid.sort_index()
        return hourly_hybrid, annual_hybrid, iterations_df

    @classmethod
    def compare_multizone_methods(
        cls,
        building_object,
        path_weather_file=None,
        weather_source="epw",
        include_solar=True,
        warmup_hours=744,
        hybrid_max_iterations=6,
        hybrid_tolerance_w=10.0,
        hybrid_relaxation=0.6,
        occupants_schedule_workdays=None,
        occupants_schedule_weekend=None,
        appliances_schedule_workdays=None,
        appliances_schedule_weekend=None,
        lighting_schedule_workdays=None,
        lighting_schedule_weekend=None,
        **kwargs,
    ):
        """
        Run and compare:
          - Version 1: `Temperature_and_Energy_needs_calculation_multizone`
          - Version 2: `Temperature_and_Energy_needs_calculation_multizone_hybrid`

        Returns dict with hourly/annual outputs and difference summaries.
        """
        compare_start_s = time.perf_counter()
        building_object_v1 = copy.deepcopy(building_object)
        building_object_v2 = copy.deepcopy(building_object)

        v1_start_s = time.perf_counter()
        v1_hourly, v1_annual = cls.Temperature_and_Energy_needs_calculation_multizone(
            building_object=building_object_v1,
            path_weather_file=path_weather_file,
            weather_source=weather_source,
            include_solar=include_solar,
            warmup_hours=warmup_hours,
            occupants_schedule_workdays=occupants_schedule_workdays,
            occupants_schedule_weekend=occupants_schedule_weekend,
            appliances_schedule_workdays=appliances_schedule_workdays,
            appliances_schedule_weekend=appliances_schedule_weekend,
            lighting_schedule_workdays=lighting_schedule_workdays,
            lighting_schedule_weekend=lighting_schedule_weekend,
            **kwargs,
        )
        v1_elapsed_s = float(time.perf_counter() - v1_start_s)

        v2_start_s = time.perf_counter()
        v2_hourly, v2_annual, v2_iter = cls.Temperature_and_Energy_needs_calculation_multizone_hybrid(
            building_object=building_object_v2,
            path_weather_file=path_weather_file,
            weather_source=weather_source,
            include_solar=include_solar,
            max_iterations=hybrid_max_iterations,
            tolerance_w=hybrid_tolerance_w,
            relaxation=hybrid_relaxation,
            occupants_schedule_workdays=occupants_schedule_workdays,
            occupants_schedule_weekend=occupants_schedule_weekend,
            appliances_schedule_workdays=appliances_schedule_workdays,
            appliances_schedule_weekend=appliances_schedule_weekend,
            lighting_schedule_workdays=lighting_schedule_workdays,
            lighting_schedule_weekend=lighting_schedule_weekend,
            **kwargs,
        )
        v2_elapsed_s = float(time.perf_counter() - v2_start_s)
        post_start_s = time.perf_counter()

        zones = building_object.get("zones", None)
        if not zones:
            zones = [
                {
                    "name": "main",
                    "net_floor_area": float(building_object["building"]["net_floor_area"]),
                }
            ]
        zone_names = [z["name"] for z in zones]

        common_idx = v1_hourly.index.intersection(v2_hourly.index)
        v1 = v1_hourly.reindex(common_idx)
        v2 = v2_hourly.reindex(common_idx)

        hourly_diff = pd.DataFrame(index=common_idx)
        dt_h = _infer_timestep_hours_from_index(common_idx, default=1.0)
        summary_rows = []
        for zone in zones:
            name = zone["name"]
            q1_col = f"Q_HVAC_{name}"
            q2_col = f"Q_HC_hybrid_{name}"
            t1_col = f"T_air_{name}"
            t2_col = f"T_op_core_{name}"
            if q1_col not in v1.columns or q2_col not in v2.columns:
                continue

            q1 = pd.to_numeric(v1[q1_col], errors="coerce").fillna(0.0)
            q2 = pd.to_numeric(v2[q2_col], errors="coerce").fillna(0.0)
            dq = q2 - q1
            hourly_diff[f"dQ_{name}"] = dq

            if t1_col in v1.columns and t2_col in v2.columns:
                t1 = pd.to_numeric(v1[t1_col], errors="coerce").ffill().bfill()
                t2 = pd.to_numeric(v2[t2_col], errors="coerce").ffill().bfill()
                dt = t2 - t1
                hourly_diff[f"dT_{name}"] = dt
                max_abs_dt = float(dt.abs().max())
                mean_abs_dt = float(dt.abs().mean())
            else:
                max_abs_dt = np.nan
                mean_abs_dt = np.nan

            qh1 = _integrate_power_series_to_energy_wh(q1.clip(lower=0.0), default_dt_h=dt_h)
            qc1 = _integrate_power_series_to_energy_wh((-q1.clip(upper=0.0)), default_dt_h=dt_h)
            qh2 = _integrate_power_series_to_energy_wh(q2.clip(lower=0.0), default_dt_h=dt_h)
            qc2 = _integrate_power_series_to_energy_wh((-q2.clip(upper=0.0)), default_dt_h=dt_h)

            summary_rows.append(
                {
                    "zone": name,
                    "Q_H_annual_v1": qh1,
                    "Q_C_annual_v1": qc1,
                    "Q_H_annual_v2": qh2,
                    "Q_C_annual_v2": qc2,
                    "Delta_Q_H_annual_v2_minus_v1": qh2 - qh1,
                    "Delta_Q_C_annual_v2_minus_v1": qc2 - qc1,
                    "Q_H_annual_v1_kWh": qh1 / 1000.0,
                    "Q_C_annual_v1_kWh": qc1 / 1000.0,
                    "Q_H_annual_v2_kWh": qh2 / 1000.0,
                    "Q_C_annual_v2_kWh": qc2 / 1000.0,
                    "Delta_Q_H_annual_v2_minus_v1_kWh": (qh2 - qh1) / 1000.0,
                    "Delta_Q_C_annual_v2_minus_v1_kWh": (qc2 - qc1) / 1000.0,
                    "Mean_abs_hourly_dQ_W": float(dq.abs().mean()),
                    "Max_abs_hourly_dQ_W": float(dq.abs().max()),
                    "Mean_abs_hourly_dT_C": mean_abs_dt,
                    "Max_abs_hourly_dT_C": max_abs_dt,
                    "time_step_h": dt_h,
                }
            )

        summary_df = pd.DataFrame(summary_rows)
        post_elapsed_s = float(time.perf_counter() - post_start_s)
        total_elapsed_s = float(time.perf_counter() - compare_start_s)
        return {
            "version1_hourly": v1_hourly,
            "version1_annual": v1_annual,
            "version2_hourly": v2_hourly,
            "version2_annual": v2_annual,
            "hybrid_iterations": v2_iter,
            "hourly_difference": hourly_diff,
            "summary_difference": summary_df,
            "timing_seconds": {
                "fully_integrated_v1": v1_elapsed_s,
                "hybrid_v2": v2_elapsed_s,
                "postprocessing": post_elapsed_s,
                "total": total_elapsed_s,
            },
        }


    @classmethod
    def Temperature_and_Energy_needs_calculation(
        cls,
        building_object,
        nrHCmodes=2,
        c_int_per_A_us=10000,
        f_int_c=0.4,
        f_sol_c=0.1,
        f_H_c=1,
        f_C_c=1,
        delta_Theta_er=11,
        **kwargs,
    ):
        """
        Hourly ISO 52016-1 single-zone calculation of the sensible and latent
        energy needs for heating and cooling and of the internal temperatures.
        Wrapper that runs the core calculation and surfaces any simulation error.

        :param building_object: building dictionary (see ``sanitize_and_validate_BUI``).
        :param nrHCmodes: number of heating/cooling modes (3 columns of the system matrix).
        :param c_int_per_A_us: areal heat capacity of the zone air and furniture [J/(m2 K)].
        :param f_int_c: convective fraction of the internal gains.
        :param f_sol_c: convective fraction of the solar gains.
        :param f_H_c, f_C_c: convective fractions of the heating and cooling systems.
        :param delta_Theta_er: average difference between air and apparent sky temperature [K].

        Useful keyword arguments:

        * ``weather_source`` ("pvgis" | "epw") and ``path_weather_file``.
        * ``hvac_control_variable``: "operative" (default, ISO 52016-1) or "air"
          (zone air temperature thermostat, as required by ASHRAE 140).
        * ``internal_convection_model``: "table" (default) or "tarp".
        * ``external_convection_model``: "table" (default), "doe2", "mowitt",
          "blast" or "simplecombined"; ``external_convection_h_min`` [W/(m2 K)].
        * ``external_radiation_model``: "table" (default) or "dynamic";
          ``sky_temperature_model``; ``external_emissivity_default``.
        * ``return_sankey_data``: also return the data of the energy-flow diagram.
        * Moisture and latent load (EN ISO 52016-1 6.5.14, ideal humidity control):
          ``latent_rh_humidification_pct`` / ``latent_rh_dehumidification_pct`` (set-point
          relative humidity, default 25 / 60 %, the EN 16798-1 limits;
          ``latent_indoor_rh_pct`` sets both), ``moisture_production_kg_s`` (G_int, scalar
          or hourly array), ``moisture_absorption_kg_s`` (G_abs, default 0, Table B.20),
          ``latent_internal_fraction`` (latent share of the internal gains, added to G_int),
          ``latent_mechanical_supply_m3_s`` (flow for eq. 78-79) and
          ``latent_system_supply_moisture_kg_kg`` (system-specific supply moisture content
          for eq. 80-83). Results: ``Phi_HU_W``, ``Phi_DHU_W``, ``G_HU_kg_s``,
          ``G_DHU_kg_s``, ``X_int_kg_kg_da``, ``X_set_min/max_kg_kg_da``,
          ``X_sup_HU/DHU_req_kg_kg_da`` and the ``Q_latent_*`` / ``Q_H_latent_*`` columns.

        Per-surface optional inputs of the building dictionary: ``construction_class``
        (Table B.13), ``solar_transmittance_correction_factor`` and
        ``frame_area_fraction`` of windows, ``side_fins`` and
        ``overhang_properties`` of shaded windows.

        The optional top-level ``same_zone_internal_elements`` mapping selects
        ``legacy_lumped`` (default) or ``explicit_midplane`` for paired opaque
        constructions. Explicit branches require a common zone longwave
        coefficient and an air/furniture factor that excludes their mass.

        :return: hourly results DataFrame (Q_H, Q_C [Wh], T_op, T_air, ...) and
            the annual summary.
        """
        try:
            result = cls._Temperature_and_Energy_needs_calculation_core(
                building_object,
                nrHCmodes=nrHCmodes,
                c_int_per_A_us=c_int_per_A_us,
                f_int_c=f_int_c,
                f_sol_c=f_sol_c,
                f_H_c=f_H_c,
                f_C_c=f_C_c,
                delta_Theta_er=delta_Theta_er,
                **kwargs,
            )
            if kwargs.get("return_sankey_data", False):
                return result
            if isinstance(result, tuple) and len(result) == 3:
                return result[0], result[1]
            return result
        except Exception as exc:
            print(f"ERROR: Simulation error in Temperature_and_Energy_needs_calculation: {exc}")
            raise

    @classmethod
    def _spatial_setpoint_adjustment_months(cls, building_object, sim_df, profile_df, h_tb):
        """Monthly decrease of the heating set-point, 6.4.6 Option B (Formulae 7-8).

        Enabled with ``building_parameters.spatial_setpoint_adjustment = {"enabled": true,
        "f_mod_t": 0.8, "f_mod_sp": 0.5, "H_int_spec": 2.0}`` (Table B.6 defaults).  The
        reduction applies to the heating set-point (not to the set-back).  H_tr is the sum of
        U*A of the thermal envelope plus the thermal bridges (elements to an unconditioned zone
        weighted with b, or 1 - b for the internal type); H_ve is the monthly mean of the
        ventilation heat transfer coefficient.  Returns ``None`` when not enabled.
        """
        bp = building_object.get("building_parameters") or {}
        cfg = bp.get("spatial_setpoint_adjustment")
        if not cfg or not bool(cfg.get("enabled", False)):
            return None
        f_mod_t = float(cfg.get("f_mod_t", 0.8))
        f_mod_sp = float(cfg.get("f_mod_sp", 0.5))
        h_int_spec = float(cfg.get("H_int_spec", 2.0))
        a_use = float(building_object["building"]["net_floor_area"])
        theta_set = float(bp["temperature_setpoints"]["heating_setpoint"])

        ztu = UnconditionedZoneSet(building_object)
        h_tr = float(h_tb)
        for surf in building_object["building_surface"]:
            typ = str(surf.get("type", "")).lower()
            if typ == "adiabatic" or str(surf.get("ISO52016_type_string", "")).upper() == "AD":
                continue
            ua = float(surf.get("u_value", 0.0)) * float(surf.get("area", 0.0))
            if typ == "adjacent":
                c = ztu.coefficients_for(surf.get("name_adj_zone"))
                if c is not None:
                    ua *= c.b if c.ztu_type == "external" else (1.0 - c.b)
            h_tr += ua

        n = len(sim_df)
        h_ve_hourly = np.zeros(n, dtype=float)
        for t in range(n):
            bdy = _resolve_single_zone_vent_boundary(building_object, theta_set, t, sim_df, profile_df)
            h_ve_hourly[t] = float(bdy.heat_transfer_coefficient_w_k)
        months = sim_df.index.month.to_numpy() - 1
        t_out = _series_to_float_array(sim_df, "T2m")
        out = np.zeros(12, dtype=float)
        for m in range(12):
            sel = months == m
            if not sel.any():
                continue
            out[m] = _mz52016.spatial_setpoint_reduction(
                h_tr, float(h_ve_hourly[sel].mean()), a_use, theta_set, float(t_out[sel].mean()),
                f_mod_t=f_mod_t, f_mod_sp=f_mod_sp, h_int_spec=h_int_spec,
            )
        return out

    @classmethod
    def _single_zone_52016_engine(
        cls,
        building_object,
        nrHCmodes=2,
        c_int_per_A_us=10000,
        f_int_c=0.4,
        f_sol_c=0.1,
        f_H_c=1,
        f_C_c=1,
        delta_Theta_er=11,
        control_mode="standard",
        sankey_graph=False,
        **kwargs,
    ):
        """Shared private single-zone dispatch used by legacy wrappers and tests."""
        control_mode = str(control_mode).strip().lower()
        valid_control_modes = {"standard", "external_current", "external_series", "ahu_causal"}
        if control_mode not in valid_control_modes:
            raise ValueError(
                f"Unsupported single-zone ISO 52016 control_mode {control_mode!r}; "
                f"expected one of {sorted(valid_control_modes)}."
            )

        if control_mode != "standard" and kwargs.get("plant") is not None:
            raise ValueError(
                f"plant is supported only with control_mode='standard', not {control_mode!r}."
            )
        target = (
            cls._Temperature_and_Energy_needs_calculation_core
            if control_mode == "standard"
            else cls._Temperature_and_Energy_needs_calculation_core_ahu_causal
        )
        return target(
            building_object,
            nrHCmodes=nrHCmodes,
            c_int_per_A_us=c_int_per_A_us,
            f_int_c=f_int_c,
            f_sol_c=f_sol_c,
            f_H_c=f_H_c,
            f_C_c=f_C_c,
            delta_Theta_er=delta_Theta_er,
            sankey_graph=sankey_graph,
            **kwargs,
        )

    @classmethod
    def _Temperature_and_Energy_needs_calculation_core(
        cls,
        building_object,
        nrHCmodes=2,
        c_int_per_A_us=10000,
        f_int_c=0.4,
        f_sol_c=0.1,
        f_H_c=1,
        f_C_c=1,
        delta_Theta_er=11,
        sankey_graph=False,
        hvac_control_variable="operative",
        **kwargs,
    ):
        from .generate_profile import HourlyProfileGenerator, resolve_holiday_calendar  # lazy
        """
        Calculation of energy needs according to equation (37) of ISO 52016:2017. Page 60.

        [Matrix A] x [Node temperature vector X] = [State vector B]

        where:
        Theta_int_air: internal air temperature [degC]
        Theta_op_act: actual operative temperature [degC]

        :param building_object: Building object created according to the method ``Building`` or ``Buildings_from_dictionary``.
        :param nrHCmodes: initialization of system mode: 0 for Heating, 1 for Cooling, 2 for Heating and Cooling. Default: 2
        :param hvac_control_variable: which temperature the ideal heating/cooling
            system controls to the heating/cooling setpoint: ``"operative"``
            (default, ISO 52016-1's own Eq.(25)-(28) convention) or ``"air"``
            (zone air temperature, matching EnergyPlus's default
            ``ZoneHVAC:IdealLoadsAirSystem`` thermostat behaviour -- e.g. the
            ASHRAE 140/BESTEST reference cases). The reported ``T_op``/``T_air``
            outputs always reflect the true resulting operative/air
            temperature regardless of which one was controlled; only the
            control decision (whether/how much heating or cooling runs)
            changes. Mirrors the same option on
            ``simulate_envelope_multizone_free_floating``.
        :param k_m_int_a_zt: areal thermal capacity of air and furniture per thermally conditioned zone. Default: 10000 J/m2K
        :param f_int_c: convective fraction of the internal gains into the zone. Default: 0.4
        :param f_sol_c: convective fraction of the solar radiation into the zone. Default: 0.1
        :param f_H_c: convective fraction of the heating system per thermally conditioned zone (if system specific). Default: 1
        :param f_C_c: convective fraction of the cooling system per thermally conditioned zone (if system specific). Default: 1
        :param delta_Theta_er: average difference between external air temperature and sky temperature. Default: 11 for intermediate zones, 13 for tropical areas, and 9 for subpolar areas
        :param plant: optional, keyword only (library extension, not the ISO 52016-1 method). Default
            ``None``: the heating/cooling limits are the constant ``system_capacities`` (unchanged
            behaviour). When given, after the warm-up the hourly loop calls
            ``plant.available(theta_ext, theta_room, phi_dhw_w)`` every hour, where ``theta_room`` is
            the operative temperature of the previous hour; the returned object must have
            ``heating_w`` and ``cooling_w`` (W, >= 0) and replaces the heating/cooling limits of that
            hour (a limit of 0, i.e. no heating or no cooling set point, stays 0). When the power is
            not enough the zone temperature drifts from the set point, as with the constant
            capacity. If the plant has ``settle(phi_hc_w, theta_op)`` it is called after each hour
            with the delivered power (heating > 0, cooling < 0) and the resulting operative
            temperature. Outputs ``plant_heating_capacity_W`` / ``plant_cooling_capacity_W``.
        :param plant_dhw_w: optional hourly DHW load in W passed to ``plant.available``, with the
            warm-up hours (length of the simulation) or without them (length of the results).

        .. note::
            INPUT:
            **sim_df**: dataframe with:

                * index: time of simulation at hourly resolution and time index typology (13 months at hourly resolution)
                * T2m: External temperature [degC]
                * RH: External humidity [%]
                * G(h):
                * Gb(n):
                * Gd(h):
                * IR(h):
                * WS10m:
                * WD10m:
                * SP:
                * day of year:
                * hour of day:
                * HOR:
                * NV:
                * WV:
                * EV:
                * SV:
                * occupancy_level:
                * comfort_level:
                * Heating:
                * Cooling:
                * air_flow_rate:
                * internal_gains

            * **power_heating_max**: maximum power of the heating system (provided by the user) in W
            * **power_cooling_max**: maximum power of the cooling system (provided by the user) in W
            * **Rn**: ... result of function ``Number_of_nodes_element``
            * **Htb**: heat transmission coefficient for thermal bridges (provided by the user)
            * **H_ve**: ... result of function ``Ventilation_heat_transfer_coefficient``
            * **Phi_int**: ... result of function ``Internal_heat_gains``
            * **a_use**: building area [m2]
            * **Pln**: ... result of function ``Number_of_nodes_element``
            * **PlnSum**: ... result of function ``Number_of_nodes_element``
            * **a_sol_pli_eli**: ... result of function ``Solar_absorption_of_element``
            * **kappa_pli_eli**: ... result of function ``Areal_heat_capacity_of_element``
            * **heat_convective_elements_internal**: internal convective heat transfer coefficient for each element as defined in Table 25 of UNI 52016 - 7.2.2.10
            * **heat_convective_elements_external**: external convective heat transfer coefficient for each element as defined in Table 25 of UNI 52016 - 7.2.2.10
            * **heat_radiative_elements_external**: external radiative heat transfer coefficient for each element as defined in Table 25 of UNI 52016 - 7.2.2.10
            * **heat_radiative_elements_internal**: internal radiative heat transfer coefficient for each element as defined in Table 25 of UNI 52016 - 7.2.2.10
            * **sky_factor_elements**: view factor between element and sky
            * **R_gr_ve**: ... result of function ``Temp_calculation_of_ground`` (thermal resistance of virtual layer)
            * **Theta_gr_ve**: ... result of function ``Temp_calculation_of_ground``
            * **h_pli_eli**: ... result of function ``Conductance_node_of_element``
        """

        from .generate_profile import HourlyProfileGenerator, resolve_holiday_calendar  # lazy
        building_object, internal_branches, internal_provenance = prepare_same_zone_internal_elements(
            building_object, _surface_boundary_type
        )
        if internal_branches and not all(0 <= f <= 1 for f in (f_int_c, f_sol_c, f_H_c, f_C_c)):
            raise ValueError("explicit_midplane requires convective fractions in [0, 1]")
        _sched = _make_sched_resolver(kwargs, iso16798_profiles)
        occupants_schedule_workdays = _sched("occupants_schedule_workdays", "occupants_schedule_workdays")
        occupants_schedule_weekend = _sched("occupants_schedule_weekend", "occupants_schedule_weekend")
        appliances_schedule_workdays = _sched("appliances_schedule_workdays", "appliances_schedule_workdays")
        appliances_schedule_weekend = _sched("appliances_schedule_weekend", "appliances_schedule_weekend")
        lighting_schedule_workdays = _sched("lighting_schedule_workdays", "lighting_schedule_workdays")
        lighting_schedule_weekend = _sched("lighting_schedule_weekend", "lighting_schedule_weekend")

        h_ci_model = _resolve_internal_convection_model(
            building_object,
            kwargs.get("internal_convection_model", None),
        )
        h_re_model = _resolve_external_radiation_model(
            building_object,
            kwargs.get("external_radiation_model", None),
        )
        h_ce_model = _resolve_external_convection_model(
            building_object,
            kwargs.get("external_convection_model", None),
        )
        h_ce_min = _resolve_external_convection_h_min(
            building_object,
            kwargs.get("external_convection_h_min", None),
        )
        sky_t_model = _resolve_sky_temperature_model(
            building_object,
            kwargs.get("sky_temperature_model", None),
        )
        eps_ext_default = _resolve_default_external_emissivity(
            building_object,
            kwargs.get("external_emissivity_default", None),
        )
        hvac_control_mode = str(hvac_control_variable).strip().lower()
        if hvac_control_mode not in ("operative", "air"):
            raise ValueError("hvac_control_variable must be 'operative' or 'air'")
        i = 1
        with tqdm(total=12) as pbar:

            pbar.set_postfix({"Info": f"Initialization {i}"})

            path_weather_file_ = kwargs.get("path_weather_file", None)
            if kwargs["weather_source"] == "pvgis":
                path_weather_file_ = None
            sim_df = ISO52016().Weather_data_bui(building_object, path_weather_file_, weather_source=kwargs["weather_source"]).simulation_df
            Tstepn = len(sim_df)  # number of timesteps

            # Heating/cooling load (heating +, cooling -)
            Phi_HC_nd_calc = np.zeros(3)  # calculated
            Phi_HC_nd_act = np.zeros(Tstepn)  # actual

            # Names of adjacent zones (if any)
            name_adjacent_zones = [surface.get("name_adj_zone") for surface in building_object["building_surface"]]

            # Temperature (indoor and operative)
            '''
            Initialize temperature vector
            Theta_int_air: internal air temperature
            Theta_int_r_mn: mean radiant temperature
                calculated as:
                Theta_int_r_min = sum(eli=1 to n)(A_eli * theta_pli=pln,eli,t)/sum(eli=1 to n)(A_eli)
                where:
                A_eli: area of element eli
                theta_pli=pln,eli,t: is the temperature at node pli=pln of the building element eli

            Theta_int_op: operative temperature
            '''
            Theta_int_air = np.zeros((Tstepn, 3))
            Theta_int_r_mn = np.zeros((Tstepn, 3))
            Theta_int_op = np.zeros((Tstepn, 3))
            Theta_op_act = np.zeros(Tstepn)
            pbar.update(1)

            # Time
            Dtime = 3600.0 * np.ones(Tstepn)
            pbar.update(1)

            # Mode
            colB_act = 0  # the vector B has 3 columns (1st column actual value, 2nd: maximum value reachable in heating, 3rd: maximum value reachable in cooling)
            pbar.update(1)
            
            # # Number of building elements
            bui_eln = len(building_object["building_surface"])

            # Element types and orientations
            typology_elements = np.array(bui_eln * ["EXT"], dtype="object")
            for i, surf in enumerate(building_object["building_surface"]):
                if surf["type"] == "opaque":
                    typology_elements[i] = _single_zone_opaque_surface_iso_type(surf)
                elif surf["type"] == "adiabatic":
                    typology_elements[i] = "AD"
                elif surf["type"] == "transparent":
                    typology_elements[i] = "W"
                elif surf["type"] == "adjacent":
                    typology_elements[i] = "ADJ"
                surf["ISO52016_type_string"] = typology_elements[i]

            Type_eli = bui_eln * ["EXT"]
            for i, t in enumerate(typology_elements):
                if t == "GR":
                    Type_eli[i] = "GR"
                elif t == "ADJ":
                    Type_eli[i] = "ADJ"
                elif t == "AD":
                    Type_eli[i] = "AD"
                else:
                    Type_eli[i] = "EXT"
            
            # --- HYDRATION: set the coefficients for the surfaces if missing ---
            if isinstance(building_object, dict):
                for surf in building_object["building_surface"]:
                    _apply_surface_heat_transfer_defaults(surf)
            pbar.update(1)
            if isinstance(building_object, dict):
                g_values = np.zeros(bui_eln, dtype=float)
                for i, surf in enumerate(building_object["building_surface"]):
                    if surf["type"] == "transparent":
                        g_values[i] = surf["g_value"]
                g_gl_wi_t = g_values
            else:
                g_gl_wi_t = np.array(building_object.g_factor_windows)
            
            # Surface area of building elements
            if isinstance(building_object, dict):
                area_elements = np.zeros(bui_eln, dtype=float)
                for i, surf in enumerate(building_object["building_surface"]):
                    area_elements[i] = surf["area"]
            else:
                area_elements = np.array(building_object.area_elements)
            
            area_elements_tot = np.sum(area_elements)  # Sum of all areas
            pbar.update(1)

            # Orientation and tilt
        
            # 1) Assign the orientation string to all surfaces (without aggregating here)
            orientation_elements = np.empty(bui_eln, dtype=object)
            for i, surf in enumerate(building_object["building_surface"]):
                azimuth = float(surf["orientation"]["azimuth"])
                tilt = float(surf["orientation"]["tilt"])
                orientation_elements[i] = _classify_surface_orientation(azimuth, tilt)
                surf["ISO52016_orientation_string"] = orientation_elements[i]

            # 2) Aggregate (once only) and recalculate helpers
            building_object = cls._aggregate_single_zone_surfaces(building_object, internal_branches)

            # 3) Reconstruct helpers after aggregation
            bui_eln = len(building_object["building_surface"])
            typology_elements = np.array([s["ISO52016_type_string"] for s in building_object["building_surface"]], dtype=object)
            Type_eli = ["EXT" if t not in ("GR", "ADJ", "AD", INSULATED_PARTITION) else t
                        for t in typology_elements]
            orientation_elements = np.array([s["ISO52016_orientation_string"] for s in building_object["building_surface"]], dtype=object)
            heat_convective_elements_internal = np.array(
                    [s["convective_heat_transfer_coefficient_internal"] for s in building_object["building_surface"]],
                    dtype=float
            )
            heat_radiative_elements_internal = np.array(
                [s["radiative_heat_transfer_coefficient_internal"] for s in building_object["building_surface"]],
                dtype=float
            )
            heat_convective_elements_external = np.array(
                [s["convective_heat_transfer_coefficient_external"] for s in building_object["building_surface"]],
                dtype=float
            )
            heat_radiative_elements_external = np.array(
                [s["radiative_heat_transfer_coefficient_external"] for s in building_object["building_surface"]],
                dtype=float
            )

            g_gl_wi_t = np.array(
                [float(s.get("g_value", 0.0)) if s["type"] == "transparent" else 0.0
                for s in building_object["building_surface"]],
                dtype=float
            )

            sky_factor_elements = np.array(
                [float(s.get("sky_view_factor", 0.0)) for s in building_object["building_surface"]],
                dtype=float
            )    
            area_elements = np.array([float(s["area"]) for s in building_object["building_surface"]], dtype=float)
            area_elements_tot = float(np.sum(area_elements))

            # W

            pbar.update(1)

            # External temperature ... (to be checked)
            theta_sup = sim_df["T2m"]
            
            # Thermal capacity of the internal environment of the thermal zone
            C_int = (c_int_per_A_us * building_object["building"]["net_floor_area"])
            pbar.update(1)

            # Internal radiative coefficients are already stored per surface and
            # used directly in the matrix assembly below.

            
            # Initialization vectorB and temperature
            nodes = ISO52016().Number_of_nodes_element(building_object)
            Theta_old = 20 * np.ones(nodes.Rn)
            VecB = 20 * np.ones((nodes.Rn, 3))

            surf_has_node = np.asarray(nodes.Pln) > 0
            active_faces = np.flatnonzero(surf_has_node)
            surf_int_row  = np.full(bui_eln, -1, dtype=int)
            surf_ext_row  = np.full(bui_eln, -1, dtype=int)
            for Eli in range(bui_eln):
                if surf_has_node[Eli]:
                    # Index of the internal face node in the solved vector:
                    # row 0 is air node; surface nodes start at 1.
                    # last node of element Eli = 1 + PlnSum[Eli] + (Pln[Eli]-1)
                    surf_int_row[Eli] = 1 + int(nodes.PlnSum[Eli]) + (int(nodes.Pln[Eli]) - 1)
                    surf_ext_row[Eli] = 1 + int(nodes.PlnSum[Eli])

            # Total area of internal surfaces
            area_int_surfaces_tot = float(area_elements[surf_has_node].sum()) or 1.0
            _sol_flux_factor, _sol_lost = _interior_solar_distribution_factors(
                building_object, area_elements, surf_has_node
            )

            heat_convective_elements_internal_tab = np.asarray(
                heat_convective_elements_internal,
                dtype=float,
            )
            surfaces_for_hci = (
                building_object["building_surface"]
                if isinstance(building_object, dict)
                else [None] * bui_eln
            )
            heat_radiative_elements_external_tab = np.asarray(
                heat_radiative_elements_external,
                dtype=float,
            )

            def _compute_h_ci_internal_t(theta_air_prev: float, theta_state_prev: np.ndarray) -> np.ndarray:
                h_ci_t = heat_convective_elements_internal_tab.copy()
                if h_ci_model != "tarp" or not isinstance(building_object, dict):
                    return h_ci_t
                for Eli in range(bui_eln):
                    if not surf_has_node[Eli]:
                        continue
                    ri_int = surf_int_row[Eli]
                    if ri_int < 0 or ri_int >= len(theta_state_prev):
                        continue
                    h_ci_t[Eli] = _internal_h_ci_value(
                        surfaces_for_hci[Eli],
                        h_ci_model,
                        t_air_c=float(theta_air_prev),
                        t_surf_c=float(theta_state_prev[ri_int]),
                        fallback_h_ci=float(heat_convective_elements_internal_tab[Eli]),
                    )
                return h_ci_t

            def _compute_h_re_external_t(theta_state_prev: np.ndarray, tstep: int):
                h_re_t = heat_radiative_elements_external_tab.copy()
                t_ref_t = np.full(bui_eln, float(T2m_arr[tstep]), dtype=float)
                if h_re_model != "dynamic" or not isinstance(building_object, dict):
                    return h_re_t, t_ref_t

                T_out_t = float(T2m_arr[tstep])
                T_sky_t = _sky_temperature_from_weather(sim_df, tstep, sky_t_model)
                for Eli in range(bui_eln):
                    if Type_eli[Eli] != "EXT" or not surf_has_node[Eli]:
                        continue
                    r_ext = surf_ext_row[Eli]
                    if r_ext < 0 or r_ext >= len(theta_state_prev):
                        continue
                    surf_obj = building_object["building_surface"][Eli]
                    eps_ext = _surface_external_emissivity(surf_obj, eps_ext_default)
                    h_re_dyn, t_ref_dyn = _dynamic_external_radiative_h_and_ref(
                        surface=surf_obj,
                        T_surf_C=float(theta_state_prev[r_ext]),
                        T_sky_C=float(T_sky_t),
                        T_air_C=float(T_out_t),
                        epsilon=eps_ext,
                    )
                    h_re_t[Eli] = h_re_dyn
                    t_ref_t[Eli] = t_ref_dyn
                return h_re_t, t_ref_t

            heat_convective_elements_external_tab = np.asarray(
                heat_convective_elements_external,
                dtype=float,
            )
            ws10m_for_hce = _series_to_float_array(sim_df, "WS10m", default=0.0)

            def _compute_h_ce_external_t(theta_state_prev: np.ndarray, tstep: int) -> np.ndarray:
                # Outdoor-facing opaque/window faces only; ADJ/GR keep their own coefficients.
                h_ce_t = heat_convective_elements_external_tab.copy()
                if h_ce_model == "table" or not isinstance(building_object, dict):
                    return h_ce_t
                T_out_t = float(T2m_arr[tstep])
                u_wind_t = float(ws10m_for_hce[tstep])
                if not np.isfinite(u_wind_t):
                    u_wind_t = 0.0
                for Eli in range(bui_eln):
                    if Type_eli[Eli] != "EXT" or not surf_has_node[Eli]:
                        continue
                    r_ext = surf_ext_row[Eli]
                    if r_ext < 0 or r_ext >= len(theta_state_prev):
                        continue
                    surf_obj = building_object["building_surface"][Eli]
                    if surf_obj.get("ISO52016_type_string") not in ("OP", "W"):
                        continue
                    h_ce_t[Eli] = _dynamic_external_convection_h(
                        surface=surf_obj,
                        T_surf_C=float(theta_state_prev[r_ext]),
                        T_air_C=T_out_t,
                        u_wind_ms=u_wind_t,
                        model=h_ce_model,
                        h_min=h_ce_min,
                        fallback_h_ce=float(heat_convective_elements_external_tab[Eli]),
                    )
                return h_ce_t

            pbar.update(1)

            # Temperature ground and thermal bridges
            _tth_kw = {"path_weather_file": path_weather_file_,
                        "weather_source": kwargs["weather_source"]}
            t_Th = ISO52016().Temp_calculation_of_ground(building_object, **_tth_kw)
            #
            pbar.set_postfix({"Info": f"Calculating ground temperature"})
            pbar.update(1)
            h_pli_eli = ISO52016().Conductance_node_of_element(building_object).h_pli_eli

            pbar.set_postfix({"Info": f"Calculating conductance of elements"})
            pbar.update(1)
            kappa_pli_eli = (ISO52016().Areal_heat_capacity_of_element(building_object).kappa_pli_eli)

            pbar.set_postfix({"Info": f"Calculating areal heat capacity of elements"})
            pbar.update(1)
            a_sol_pli_eli = (ISO52016().Solar_absorption_of_element(building_object).a_sol_pli_eli)

            pbar.set_postfix({"Info": f"Calculating solar absorption of element"})
            pbar.update(1)

        # ------------------------------------------------------------------
        # LUMP CAPACITY: add once only the capacity of the AD floors
        # ------------------------------------------------------------------
        if isinstance(building_object, dict):
            for _surf in building_object["building_surface"]:
                if _surf.get("ISO52016_type_string") == "AD":
                    # thermal_capacity is areal [J/(m2 K)]; C_int is in J/K
                    C_int += float(_surf.get("thermal_capacity", 0.0)) * float(_surf.get("area", 0.0))

        """
        CALCULATION OF SENSIBLE HEATING AND COOLING LOAD (following the procedure of poin 6.5.5.2 of UNI ISO 52016)
        For each hour and each zone the actual internal operative temperature theta and the actual int;ac;op;zt;t 6.5.5.2 Sensible heating and cooling load
        heating or cooling load, PhiHC;ld;ztc;t, is calculated using the following step-wise procedure: 
        """
        H_ve_nat_all = [0]
        S_ve_nat_all = [0.0]
        _ahu_coll_all: list = []   # per-timestep {comp_name: AHUStepOutputs}; appended once per timestep after HVAC loop
        # Thermally unconditioned adjacent zones (ISO 52016-1, 6.4.5, 6.5.9, E.3)
        _ztu_set = UnconditionedZoneSet(building_object)
        _ztu_states: list = []
        _ztu_irr = {}
        if _ztu_set.active:
            _ztu_set.init_history(Tstepn)
            for _c in _ztu_set.coeffs:
                for _a in _c.absorbing:
                    _o = _a["orientation"]
                    if _o in _ztu_irr:
                        continue
                    _ztu_irr[_o] = (
                        _series_to_float_array(sim_df, f"I_sol_dif_{_o}", default=0.0),
                        _series_to_float_array(sim_df, f"I_sol_dir_w_{_o}", default=0.0),
                    )
                
        
        # Generate profiles
        category_profiles = ISO52016().generate_category_profile(
            building_object, 
            occupants_schedule_workdays,
            occupants_schedule_weekend,
            appliances_schedule_workdays,
            appliances_schedule_weekend,
            lighting_schedule_workdays,
            lighting_schedule_weekend,
            )
        holiday_calendar = resolve_holiday_calendar(building_object.get("building"))
        gen = HourlyProfileGenerator(
            country=holiday_calendar.country,
            region=holiday_calendar.region,
            num_months=13,
            category_profiles=category_profiles,
        )
        profile_df = gen.generate()

        def _has_energy(arrlike):
            a = np.asarray(arrlike, dtype=float)
            return np.isfinite(a).all() and a.max() > 0 and a.sum() > 0

        # Fallback: if heating/cooling/ventilation profiles are flat (all 0), use occupancy
        for cat in ("heating","cooling","ventilation"):
            col = f"{cat}_profile"
            if not _has_energy(profile_df[col].values):
                profile_df[col] = profile_df["occupancy_profile"].values

        # keep weather and profiles strictly aligned on the same hourly horizon
        n_common = min(len(sim_df), len(profile_df))
        if n_common <= 0:
            raise ValueError("No common timesteps between weather data and generated profiles.")
        sim_df = sim_df.iloc[:n_common].copy()
        profile_df = profile_df.iloc[:n_common].copy()
        profile_df.index = sim_df.index
        Tstepn = int(n_common)
        external_internal_gains_series = kwargs.get("external_internal_gains_series", None)
        if external_internal_gains_series is None:
            external_internal_gains_series = np.zeros(Tstepn, dtype=float)
        else:
            ext_arr = np.asarray(external_internal_gains_series, dtype=float).reshape(-1)
            if ext_arr.size < Tstepn:
                ext_arr = np.pad(ext_arr, (0, Tstepn - ext_arr.size), mode="constant", constant_values=0.0)
            external_internal_gains_series = ext_arr[:Tstepn]
        RH_arr = _series_to_float_array(sim_df, "RH", default=np.nan)

        # EN 16798-5-1 AHU moisture processes coupled to the heat balance: the zone moisture
        # content is carried hour by hour (EN ISO 52016-1 eq. 80) so the AHU of each hour
        # sees the outdoor humidity ratio and the zone moisture content (previous step).
        _ahu_mst = _SingleZoneAHUMoisture(building_object, sim_df, RH_arr, Tstepn, kwargs)
        _moist_on = _ahu_mst.on

        # ====================================
        # Get info of porfiles
        # ====================================

        # summury_profile = gen.get_summary()

        # fig = gen.plot_annual_profiles(freq="H", include_weekend_shading=True,
        #                        title="Annual Profiles — Hourly")
        # fig.show()

        # # daily-mean chart for some categories only
        # fig_day = gen.plot_annual_profiles(categories=["ventilation","heating","cooling","occupancy"],
        #                                 freq="D", include_weekend_shading=True,
        #                                 title="Annual Profiles — Daily Average")
        # fig_day.show()
                            
                         
        # === ACCUMULATORS FOR SANKEY (Wh) ===
        dt_h = 1.0  # hours per timestep (Dtime is in s)
        # NB: the accumulators will be reset before the start index of the analysis (after warm-up)
        E_solar_Wh = 0.0
        E_internal_Wh = 0.0
        E_heating_Wh = 0.0
        E_cooling_Wh = 0.0
        E_vent_loss_Wh = 0.0
        E_tb_loss_Wh = 0.0
        E_ground_loss_Wh = 0.0
        E_storage_Wh = 0.0

        # ------------------------------------------------------------------
        # STATE CAPACITY (J/K) aligned to the nodes of the equation
        # ------------------------------------------------------------------
        C_state = np.zeros(nodes.Rn, dtype=float)
        C_state[0] = float(C_int)  # node air+furniture (+ AD already lumped)
        for Eli in range(bui_eln):
            n_nodes = nodes.Pln[Eli]
            if n_nodes == 0:
                continue
            for Pli in range(n_nodes):
                ri_state = 1 + nodes.PlnSum[Eli] + Pli
                # Surface equations are per m². This reporting vector is in J/K.
                C_state[ri_state] = float(kappa_pli_eli[Pli, Eli] * area_elements[Eli])

        # Previous state for storage (degC): initialized ONCE
        internal_balance = InternalPartitionBalance(
            internal_provenance, building_object["building_surface"], nodes, C_state,
            area_int_surfaces_tot,
        ) if internal_branches else None
        Theta_prev_state = np.full(nodes.Rn, 20.0, dtype=float)

        # --- new structures for TRASMISSIONS per element (only OP and W) ---
        surface_names = [surf["name"] for surf in building_object["building_surface"]]
        surface_types  = [surf["ISO52016_type_string"] for surf in building_object["building_surface"]]
        surface_report_names = _unique_report_names(surface_names)
        surface_report_cols = {
            i: f"Q_tr_surface_{surface_report_names[i]}"
            for i, stype in enumerate(surface_types)
            if stype in ("OP", "W")
        }
        E_trans_loss_by_surface_Wh = {name: 0.0 for name in surface_names}  # filled only for OP/W


        win_col_for_index = {}
        for i, s in enumerate(building_object["building_surface"]):
            if s.get("type") == "transparent":
                nm = s.get("name")
                if nm:
                    win_col_for_index[i] = f"W_{nm}"

        # ------------------------------------------------------------------
        # Remove warm-up period from Sankey
        # ------------------------------------------------------------------
        warmup_hours = int(kwargs.get("warmup_hours", 744))
        Tstep_first_act = max(0, min(warmup_hours, Tstepn))
        start_idx = 0
        E_solar_Wh = 0.0
        E_internal_Wh = 0.0
        E_heating_Wh = 0.0
        E_cooling_Wh = 0.0
        E_vent_loss_Wh = 0.0
        E_tb_loss_Wh = 0.0
        E_ground_loss_Wh = 0.0
        E_storage_Wh = 0.0
        _report_q_solar_gains_all: list[float] = []
        _report_q_internal_gains_all: list[float] = []
        _report_q_storage_all: list[float] = []
        _report_q_tb_all: list[float] = []
        _report_q_ground_all: list[float] = []
        _report_q_adj_all: list[float] = []
        _report_theta_ztu_all: list = []
        _report_q_tr_total_all: list[float] = []
        _report_q_tr_opaque_all: list[float] = []
        _report_q_tr_window_all: list[float] = []
        _report_q_tr_surface_all: dict[str, list[float]] = {
            col: [] for col in surface_report_cols.values()
        }
        _report_ve_stream_diag_all: list[dict[str, dict[str, float]]] = []
        _report_component_ventilation = _has_ventilation_components(building_object)

        # --- Commit-1 pre-loop allocations ---
        vig = VentilationInternalGains(building_object)
        _MatA = np.zeros((nodes.Rn, nodes.Rn), dtype=float)
        _VecB = np.zeros((nodes.Rn, 3), dtype=float)
        # -------------------------------------
        int_gains_arr = np.zeros(Tstepn, dtype=float)  # stores sensible internal gains per timestep
        f_lat_int = float(kwargs.get("latent_internal_fraction", 0.0))  # latent fraction of int. gains (ISO 52016 §6.5.6)

        # --- Commit-2: pre-extract time-series as NumPy arrays ---
        T2m_arr       = _series_to_float_array(sim_df, "T2m")
        WS10m_arr     = _series_to_float_array(sim_df, "WS10m", default=0.0)
        heat_prof_arr = _series_to_float_array(profile_df, "heating_profile", default=1.0)
        cool_prof_arr = _series_to_float_array(profile_df, "cooling_profile", default=1.0)
        vent_prof_arr = _series_to_float_array(profile_df, "ventilation_profile", default=1.0)
        occ_prof_arr  = _series_to_float_array(profile_df, "occupancy_profile", default=0.0)
        app_prof_arr  = _series_to_float_array(profile_df, "appliances_profile", default=0.0)
        light_prof_arr= _series_to_float_array(profile_df, "lighting_profile", default=0.0)
        month_arr     = (sim_df.index.month.to_numpy() - 1).astype(int)
        # solar irradiance and shading factor pre-indexed per element
        _Tstepn_c2 = len(sim_df)
        I_sol_dif_el = np.zeros((_Tstepn_c2, bui_eln), dtype=float)
        I_sol_dir_el = np.zeros((_Tstepn_c2, bui_eln), dtype=float)
        I_sol_tot_el = np.zeros((_Tstepn_c2, bui_eln), dtype=float)
        F_sh_el      = np.ones((_Tstepn_c2, bui_eln), dtype=float)
        for _c2_Eli in range(bui_eln):
            if Type_eli[_c2_Eli] == INSULATED_PARTITION:
                continue
            _c2_ori  = orientation_elements[_c2_Eli]
            _c2_dif  = f"I_sol_dif_{_c2_ori}"
            _c2_dir  = f"I_sol_dir_w_{_c2_ori}"
            _c2_tot  = f"I_sol_tot_{_c2_ori}"
            if _c2_dif in sim_df.columns:
                I_sol_dif_el[:, _c2_Eli] = (
                    pd.to_numeric(sim_df[_c2_dif], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                )
            if _c2_dir in sim_df.columns:
                I_sol_dir_el[:, _c2_Eli] = (
                    pd.to_numeric(sim_df[_c2_dir], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                )
            if _c2_tot in sim_df.columns:
                I_sol_tot_el[:, _c2_Eli] = (
                    pd.to_numeric(sim_df[_c2_tot], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                )
            if _c2_Eli in win_col_for_index:
                _c2_series = cls._window_shading_series(sim_df, building_object["building_surface"][_c2_Eli])
                if _c2_series is not None:
                    F_sh_el[:, _c2_Eli] = _c2_series
        # -----------------------------------------------------------

        _adaptive_ctx = cls._attach_adaptive_envelope(building_object, sim_df, profile_df)
        _dtheta_spatial = cls._spatial_setpoint_adjustment_months(
            building_object, sim_df, profile_df, t_Th.thermal_bridge_heat
        )
        # Optional plant coupling (library extension, not the ISO 52016-1 method; off by default).
        # Without ``plant`` the heating/cooling limits are the constant system capacities as before.
        plant = kwargs.get("plant")            # object with available() and, optionally, settle()
        plant_dhw = kwargs.get("plant_dhw_w")  # hourly DHW load in W, optional
        if plant is not None and not callable(getattr(plant, "available", None)):
            raise TypeError("plant must provide available(theta_ext, theta_room, phi_dhw_w)")
        _plant_settle = getattr(plant, "settle", None) if plant is not None else None
        _plant_dhw_offset = 0
        if plant is not None and plant_dhw is not None:
            plant_dhw = np.asarray(plant_dhw, dtype=float).ravel()
            if len(plant_dhw) == Tstepn:
                _plant_dhw_offset = 0
            elif len(plant_dhw) == Tstepn - Tstep_first_act:
                _plant_dhw_offset = Tstep_first_act   # series without the warm-up hours
            else:
                raise ValueError(
                    f"plant_dhw_w has {len(plant_dhw)} values; expected {Tstepn} "
                    f"(with warm-up) or {Tstepn - Tstep_first_act} (without warm-up)"
                )
            if not np.all(np.isfinite(plant_dhw)):
                raise ValueError("plant_dhw_w must contain only finite values")
        _plant_cap_H = np.full(Tstepn, np.nan) if plant is not None else None
        _plant_cap_C = np.full(Tstepn, np.nan) if plant is not None else None
        with tqdm(total=Tstepn) as pbar:
            n_w = 0
            for Tstepi in range(start_idx, Tstepn):

                if heat_prof_arr[Tstepi] > 0:
                    Theta_H_set = building_object["building_parameters"]["temperature_setpoints"]["heating_setpoint"]
                else:
                    Theta_H_set = building_object["building_parameters"]["temperature_setpoints"]["heating_setback"]
                if _dtheta_spatial is not None and heat_prof_arr[Tstepi] > 0 and Theta_H_set > -995:
                    # 6.4.6 Option B: spatial average temperature of the moderately conditioned spaces
                    Theta_H_set = Theta_H_set - _dtheta_spatial[month_arr[Tstepi]]
                if cool_prof_arr[Tstepi] > 0:
                    Theta_C_set = building_object["building_parameters"]["temperature_setpoints"]["cooling_setpoint"]
                else:
                    Theta_C_set = building_object["building_parameters"]["temperature_setpoints"]["cooling_setback"]

                Theta_old = VecB[:, colB_act].copy()

                # first step:
                # HEATING:
                # if there is no set point for heating (heating system not installed) -> heating power = 0
                # otherwise the actual power is equal to the maximum one
                if Theta_H_set < -995:  #
                    power_heating_max_act = 0
                else:
                    # Reasonable caps
                    A_use = building_object["building"]["net_floor_area"]
                    design_P = max(150.0 * A_use, 15_000.0)  # e.g., 150 W/m2 or 15 kW minimum
                    warmup_P = 3.0 * design_P

                    if isinstance(building_object, dict):
                        if Tstepi < warmup_hours:  # During warmup, almost unlimited heating power to ensure convergence to setpoint
                            power_heating_max = warmup_P
                        else:
                            power_heating_max = building_object["building_parameters"]["system_capacities"]["heating_capacity"]
                    else:
                        power_heating_max = building_object.power_heating_max
                    power_heating_max_act = power_heating_max

                # COOLING:
                # if there is no set point for heating (cooling system not installed) -> cooling power = 0
                # otherwise the actual power is equal to the maximum one
                if Theta_C_set > 995:
                    power_cooling_max_act = 0
                else:
                    if isinstance(building_object, dict):
                        if Tstepi < warmup_hours:  # During warmup, almost unlimited cooling power to ensure convergence to setpoint
                            power_cooling_max = -1e6
                        else:
                            power_cooling_max = -building_object["building_parameters"]["system_capacities"]["cooling_capacity"]
                        power_cooling_max_act = power_cooling_max
                    else:
                        power_cooling_max = building_object.power_cooling_max
                        power_cooling_max_act = power_cooling_max

                # Optional plant: hourly available capacity instead of the constant one
                # (only after the warm-up; a limit of 0 means the system is absent and stays 0).
                capacity = None
                if plant is not None and Tstepi >= warmup_hours:
                    room = Theta_op_act[Tstepi - 1] if Tstepi > 0 else float(T2m_arr[Tstepi])
                    if plant_dhw is not None:
                        _k = Tstepi - _plant_dhw_offset
                        phi_dhw = float(plant_dhw[_k]) if _k >= 0 else 0.0
                    else:
                        phi_dhw = 0.0
                    capacity = plant.available(float(T2m_arr[Tstepi]), float(room), phi_dhw)
                    _cap_h = float(capacity.heating_w)
                    _cap_c = float(capacity.cooling_w)
                    if not (np.isfinite(_cap_h) and np.isfinite(_cap_c)) or _cap_h < 0 or _cap_c < 0:
                        raise ValueError(
                            f"plant.available() returned heating_w={_cap_h}, cooling_w={_cap_c} "
                            f"at step {Tstepi}: both must be finite and >= 0"
                        )
                    if power_heating_max_act:                 # 0 = heating absent
                        power_heating_max_act = _cap_h
                    if power_cooling_max_act:
                        power_cooling_max_act = -_cap_c       # cooling is negative in the solver
                    _plant_cap_H[Tstepi] = _cap_h
                    _plant_cap_C[Tstepi] = _cap_c

                # Default HVAC mode columns (0 = free-float, 1 = heating candidate, 2 = cooling candidate).
                # Keep them always defined to avoid accidental references in single-mode branches.
                colB_H = 1
                colB_C = 2
                Phi_HC_nd_calc[0] = 0  # the load has three values:  0 no heating e no cooling, 1  heating, 2 cooling
                if power_heating_max_act == 0 and power_cooling_max_act == 0:  #
                    nrHCmodes = 1
                elif power_cooling_max_act == 0:
                    nrHCmodes = 2
                    Phi_HC_nd_calc[colB_H] = power_heating_max_act
                elif power_heating_max_act == 0:
                    colB_C = 1
                    nrHCmodes = 2
                    Phi_HC_nd_calc[colB_C] = power_cooling_max_act
                else:
                    nrHCmodes = 3
                    Phi_HC_nd_calc[colB_H] = power_heating_max_act
                    Phi_HC_nd_calc[colB_C] = power_cooling_max_act

                iterate = True
                _H_ve_nat_tstep = 0.0
                _S_ve_nat_tstep = 0.0
                _ahu_coll_tstep: dict = {}   # overwritten each while iteration; final value captured after loop
                _vent_bdy_tstep = None
                dynamic_window_links = {}
                while iterate:

                    iterate = False

                    _VecB.fill(0.0)
                    VecB = _VecB
                    _MatA.fill(0.0)
                    MatA = _MatA
                    Phi_sol_dir_zt_t = 0 # initialize solar gain

                    # Solar heat gain source inside the thermal zone 6.5.13.2
                    for Eli in range(bui_eln):

                        if isinstance(building_object, dict):
                            if (building_object["building_surface"][Eli]["ISO52016_type_string"]== "AD"):
                                continue

                        if Type_eli[Eli] == "EXT" or Type_eli[Eli] == "ADJ":
                            '''
                            Solar gains for each elements, the sim_df['SV' or 'EV', etc.] is calculated based on the
                            UNI 52010:
                            Phi_sol_dir_zt_t: solar gain [W]
                            g_gl_wi_t: g-value of windows
                            sim_df[orientation_elements[Eli]].iloc[Tstepi]: UNI52010
                            '''
                            
                            # case with shading reduction factor
                            Ffr_wi = (
                                _surface_frame_area_fraction(building_object["building_surface"][Eli])
                                if isinstance(building_object, dict)
                                else 0.25
                            )
                            if isinstance(building_object, dict):
                                _, g_step, _ = cls._window_movable_shading_properties(
                                    building_object["building_surface"][Eli], sim_df, Tstepi
                                )
                                g_step = cls._corrected_window_g_value(
                                    building_object["building_surface"][Eli], g_step, sim_df, Tstepi
                                )
                            else:
                                g_step = 0.90 * g_gl_wi_t[Eli]
                            F_sh_obst_wi_t = F_sh_el[Tstepi, Eli] if g_step != 0 else 1.0

                            Phi_sol_dir_zt_t += (
                                g_step
                                * cls._solar_irradiance_after_method1_shading(
                                    I_sol_dif_el[Tstepi, Eli],
                                    I_sol_dir_el[Tstepi, Eli],
                                    F_sh_obst_wi_t,
                                )
                                * area_elements[Eli] * (1 - Ffr_wi)
                            )
                            
                            '''
                            FRAME AREA FRACTION OF THE WINDOW 
                            ----------------------------------
                            Ffr_wi: frame area fraction of window
                            calculated according to Annex E 
                            Ffr_wi = 1 - (Agl_wi/A_wi)
                            where:
                            Agl_wi: glazing area of window
                            A_wi: total area of window
                            if not provided a value of 0.25 is considered according to the table B21 in the annex B of the ISO

                            SHADING REDUCTION FACTOR DUE TO OBSTACLES FOR DIRECT SOLAR IRRADIATION
                            ----------------------------------------------------------------------
                            # Example balcony or obstacles
                            F_sh_dir_k_t = (h_k_sun_t * w_k_sun_t)/(H_k* W_k)
                            where:
                            h_k_sun_t: horizontal distance from the window to the obstacle
                            w_k_sun_t: vertical distance from the window to the obstacle
                            H_k: height of the facade element k, obtained from the geometry data of the element in [m]. if tilted the vertical projection of the height. For example the height of the window under a balcony
                            W_k: width of the facade element k, obtained from the geometry data of the element in [m]. 
                            '''
                            # Phi_sol_dir_zt_t_tot_new.append(Phi_sol_dir_zt_t)

                    # Share of the transmitted solar radiation reflected back out through
                    # the windows (interior_solar_distribution["lost"]); 0 by default.
                    Phi_sol_dir_zt_t *= (1.0 - _sol_lost)

                    ri = 0
                    '''
                    Energy balacne on zone level. Eq. (38) UNI 52016
                    XTemp = Thermal capacity at specific time (t) and for  a specific degree degC [W] +
                    + Ventilation loss (at time t)[W] + Transmission loss (at time t)[W] + intrnal gain[W] + solar gain [W]. Missed the
                    the convective fraction of the heating/cooling system
                    '''

                    # Adjacent thermally unconditioned zones at this hour (6.5.9): the state
                    # depends only on the previous-hour operative temperature.
                    if _ztu_set.active:
                        _ztu_gains = _ztu_set.gains_direct(
                            lambda _cls, _a, _t=Tstepi: vig.internal_gains(
                                building_type_class=_cls, a_use=_a,
                                h_occup=occ_prof_arr[_t], h_app=app_prof_arr[_t],
                                h_light=light_prof_arr[_t], use_overrides=False,
                            ),
                            {
                                _o: {"dif": float(_v[0][Tstepi]), "dir": float(_v[1][Tstepi])}
                                for _o, _v in _ztu_irr.items()
                            },
                        )
                        _ztu_states = _ztu_set.step(
                            Tstepi,
                            float(Theta_int_op[Tstepi - 1, 0]) if Tstepi > 0 else _ZTU_INITIAL_OPERATIVE_C,
                            float(T2m_arr[Tstepi]),
                            _ztu_gains,
                        )
                    _vent_bdy = _resolve_single_zone_vent_boundary(
                        building_object, float(Theta_old[ri]), Tstepi, sim_df, profile_df,
                        ahu_outputs_collector=_ahu_coll_tstep,
                        adjacent_zone_state=_ztu_set.ventilation_state(_ztu_states) if _ztu_set.active else None,
                        moisture_state=_ahu_mst.state(Tstepi),
                        # LOAD_COMP (29c): zone load and AHU outputs of the previous step
                        load_state={"q_hvac_prev_w": float(Phi_HC_nd_act[Tstepi - 1]) if Tstepi > 0 else 0.0,
                                    "ahu_prev": _ahu_coll_all[-1] if _ahu_coll_all else {}},
                    )
                    H_ve_nat = _vent_bdy.heat_transfer_coefficient_w_k
                    S_ve_nat = _vent_bdy.source_term_w
                    # Record for this timestep; do NOT append here - the while
                    # loop may iterate again for HVAC re-solving and we must
                    # emit exactly one entry per timestep to keep diagnostics
                    # aligned.
                    _H_ve_nat_tstep = H_ve_nat
                    _S_ve_nat_tstep = S_ve_nat
                    _vent_bdy_tstep = _vent_bdy
                    
                    
                    
                    # ===========================================================================
                    #                       INTERNAL GAINS (6.5.12.1)
                    # ===========================================================================
                    # Phi_int,ztc = Phi_int,dir,ztc (+ sum (1-b) F Phi_int,dir,ztu for the
                    # internal-type unconditioned zones only, Formula 65).
                    int_gains = vig.internal_gains(
                        building_type_class=building_object['building']['building_type_class'],
                        a_use=building_object['building']['net_floor_area'],
                        h_occup=occ_prof_arr[Tstepi],
                        h_app=app_prof_arr[Tstepi],
                        h_light=light_prof_arr[Tstepi],
                        ztu_contributions=[
                            (_s["phi_int_dir"], _s["b"], _s["F"])
                            for _s in _ztu_states if _s["type"] == "internal"
                        ],
                    )
                    # Formula 68: solar gains of internal-type unconditioned zones
                    Phi_sol_dir_zt_t += UnconditionedZoneSet.attributed_gains(_ztu_states)["sol"]

                    ext_int_gain = float(external_internal_gains_series[Tstepi])
                    if not np.isfinite(ext_int_gain):
                        ext_int_gain = 0.0
                    
                    XTemp = (
                        t_Th.thermal_bridge_heat * sim_df.iloc[Tstepi]["T2m"]
                        + S_ve_nat
                        + f_int_c * int_gains
                        + ext_int_gain
                        + f_sol_c * Phi_sol_dir_zt_t
                        + (C_int / Dtime[Tstepi]) * Theta_old[ri]
                    )
                    # X_temp_old.append(int_gains_vent.H_ve)
                    
                    # adding the convective fraction of the heating/cooling system according to the type of system available (heating, cooling and heating and cooling)
                    for cBi in range(nrHCmodes):
                        if Phi_HC_nd_calc[cBi] > 0:
                            f_HC_c = f_H_c
                        else:
                            f_HC_c = f_C_c
                        VecB[ri, cBi] += XTemp + f_HC_c * Phi_HC_nd_calc[cBi]

                    ci = 0

                    '''
                    First part of the equation of energy balance on zone level(38)
                    [C_int/deltaT] +sum(eli=1 to n)(A_eli + h_ci_eli) + sum(vei = 1 to ven)H_ve,_vei_t + Ht_tb_ztc] * theta_int_a_ztc_t -
                    sum(eli=1 to n)(Aeli * h_ci_eli * theta_pln_eli_t) 
                    '''
                    
                    # ==================================================================
                    heat_convective_elements_internal_t = _compute_h_ci_internal_t(
                        theta_air_prev=float(Theta_old[ri]),
                        theta_state_prev=Theta_old,
                    )
                    heat_radiative_elements_external_t, ext_rad_ref_temp_t = _compute_h_re_external_t(
                        theta_state_prev=Theta_old,
                        tstep=Tstepi,
                    )
                    heat_convective_elements_external_t = _compute_h_ce_external_t(
                        theta_state_prev=Theta_old,
                        tstep=Tstepi,
                    )
                    Ah_ci_t = float(
                        (
                            area_elements[surf_has_node]
                            * heat_convective_elements_internal_t[surf_has_node]
                        ).sum()
                    )
                    MatA[ri, ci] += (
                        (C_int / Dtime[Tstepi])
                        + Ah_ci_t
                        + t_Th.thermal_bridge_heat
                        + H_ve_nat
                    )
                    
                    for Eli in range(bui_eln):
                        Pli = nodes.Pln[Eli]
                        if Pli == 0:  # adiabatic element
                            continue
                        ci = nodes.PlnSum[Eli] + Pli 
                        MatA[ri, ci] -= (
                            area_elements[Eli] * heat_convective_elements_internal_t[Eli]
                        )
                    # ==================================================================

                    # (temperature of the unconditioned zones: computed at the start of the hour)

                    for Eli in range(bui_eln):
                        n_nodes = nodes.Pln[Eli]
                        if n_nodes == 0:  # adiabatic element
                            continue
                        links = h_pli_eli[:, Eli]
                        if Type_eli[Eli] == "EXT" and surface_types[Eli] == "W":
                            surface = building_object["building_surface"][Eli]
                            if cls._has_dynamic_window_state(surface):
                                if Eli not in dynamic_window_links:
                                    h_inside = heat_convective_elements_internal_t[Eli] + heat_radiative_elements_internal[Eli]
                                    h_outside = heat_convective_elements_external[Eli] + heat_radiative_elements_external[Eli]
                                    dynamic_window_links[Eli] = cls._dynamic_window_link(surface, sim_df, Tstepi, h_inside, h_outside)
                                links = (dynamic_window_links[Eli],)
                        for Pli in range(n_nodes):
                            ri += 1
                            XTemp = (
                                + (kappa_pli_eli[Pli, Eli] / Dtime[Tstepi])
                                * Theta_old[ri]
                            )
                            for cBi in range(nrHCmodes):
                                VecB[ri, cBi] += XTemp
                            
                            if Pli == (n_nodes - 1): 
                                '''
                                Internal surface node 
                                formula (39) from pli=pln (surface node facing calculation zone ztc)
                                '''
                                # XTemp = (1 - f_int_c) * int_gains_vent.Phi_int.iloc[
                                XTemp = (1 - f_int_c) * int_gains
                                if _sol_flux_factor is None:  # ISO 52016-1: area-weighted
                                    XTemp += (1 - f_sol_c) * Phi_sol_dir_zt_t
                                    _sol_inject = 0.0
                                else:  # interior_solar_distribution
                                    _sol_inject = (1 - f_sol_c) * Phi_sol_dir_zt_t * _sol_flux_factor[Eli]
                                for cBi in range(nrHCmodes):
                                    if Phi_HC_nd_calc[cBi] > 0:
                                        f_HC_c = f_H_c
                                    else:
                                        f_HC_c = f_C_c
                                    VecB[ri, cBi] += (XTemp + (1 - f_HC_c) * Phi_HC_nd_calc[cBi]) / area_int_surfaces_tot + _sol_inject
                                    # VecB[ri, cBi] += (XTemp + (1 - f_HC_c) * Phi_HC_nd_calc[cBi]) / area_elements_tot

                            elif Pli == 0:
                                if Type_eli[Eli] == "EXT":
                                    '''
                                    External surface node - formuala (41) 
                                    phi_sky_eli_t:  (extra) thermal radiation to the sky in W/m2 calculated by formula 6.5.13.3

                                    '''
                                    if h_re_model == "dynamic":
                                        XTemp = (
                                            heat_convective_elements_external_t[Eli] * T2m_arr[Tstepi]
                                            + heat_radiative_elements_external_t[Eli] * ext_rad_ref_temp_t[Eli]
                                            + a_sol_pli_eli[Pli, Eli] * I_sol_tot_el[Tstepi, Eli]
                                        )
                                    else:
                                        phi_sky_eli_t = (
                                            sky_factor_elements[Eli]
                                            * heat_radiative_elements_external_t[Eli]
                                            * delta_Theta_er
                                        )
                                        XTemp = (
                                            (heat_convective_elements_external_t[Eli] + heat_radiative_elements_external_t[Eli])
                                            * T2m_arr[Tstepi]
                                            - phi_sky_eli_t
                                            + a_sol_pli_eli[Pli, Eli] * I_sol_tot_el[Tstepi, Eli]
                                        )
                                    for cBi in range(nrHCmodes):
                                        VecB[ri, cBi] += XTemp
                                
                                elif Type_eli[Eli] == "ADJ":
                                    '''
                                    Case Opaque wall is adjacent to unconditioned thermal zone
                                    phi_sky_eli_t = 0
                                    a_sol_pli_eli = 0
                                    '''
                                    XTemp = 0.0
                                    if _ztu_set.active:
                                        _k_ztu = _ztu_set.index_of(name_adjacent_zones[Eli])
                                        if _k_ztu is not None:
                                            XTemp = (
                                                (heat_convective_elements_external[Eli] + heat_radiative_elements_external_t[Eli])
                                                * _ztu_states[_k_ztu]["theta_boundary"]
                                            )
                                    
                                    for cBi in range(nrHCmodes):
                                        VecB[ri, cBi] += XTemp                                    

                                elif Type_eli[Eli] == "GR":
                                    # Legacy single-zone core is assembled in areal form [W/m2]:
                                    # R_gr_ve is area-specific [m2K/W], so 1 / R_gr_ve is the
                                    # correct areal conductance here. The total-area scaling is
                                    # applied later only in post-processing energy balances.
                                    XTemp = (1 / t_Th.R_gr_ve) * t_Th.Theta_gr_ve[month_arr[Tstepi]]
                                    for cBi in range(nrHCmodes):
                                        VecB[ri, cBi] += XTemp

                            ci = 1 + nodes.PlnSum[Eli] + Pli
                            MatA[ri, ci] += kappa_pli_eli[Pli, Eli] / Dtime[Tstepi]
                            
                            if Pli == (n_nodes - 1):
                                '''
                                in formula (39) Internal surface node - sum/elk=1 to eln)(A_elk/Atot * h_ri_eli  * Teta_pli_elk_t)
                                '''
                      
                                Area_ratio = 0.0
                                for Elk in active_faces:
                                    Plk = nodes.Pln[Elk] - 1
                                    ck = 1 + nodes.PlnSum[Elk] + Plk
                                    Area_ratio += area_elements[Elk] / area_int_surfaces_tot
                                    MatA[ri, ck] -= (area_elements[Elk] / area_int_surfaces_tot) * heat_radiative_elements_internal[Eli]
                                '''
                                in formula 39  [.. + h_ci_eli  + h_re_eli * sum(elk=1 to eln)(A_elk/Atot) + ..]
                                '''
                                MatA[ri, ci] += (
                                    heat_convective_elements_internal_t[Eli] + 
                                    heat_radiative_elements_internal[Eli] * Area_ratio
                                )
                                MatA[ri, 0] -= heat_convective_elements_internal_t[Eli]


                            elif Pli == 0:
                                
                                if Type_eli[Eli] == "EXT":
                                    MatA[ri, ci] += (
                                        heat_convective_elements_external_t[Eli]+
                                        heat_radiative_elements_external_t[Eli]
                                    )
                                
                                elif Type_eli[Eli] == "ADJ":
                                    MatA[ri, ci] += (
                                        heat_convective_elements_external[Eli]+ 
                                        heat_radiative_elements_external_t[Eli]
                                    )
                                
                                elif Type_eli[Eli] == "GR":
                                    # Areal conductance [W/m2K], consistent with the legacy core.
                                    MatA[ri, ci] += 1 / t_Th.R_gr_ve
                            
                            if Pli > 0:
                                MatA[ri, ci] += links[Pli - 1]
                                MatA[ri, ci - 1] -= links[Pli - 1]

                            if Pli < n_nodes - 1:
                                MatA[ri, ci] += links[Pli]
                                MatA[ri, ci + 1] -= links[Pli]
                    
                    '''
                    Temperature calculation of:
                    - internal air
                    - mean radiant temperature
                    - operative temperature

                    '''
                    ######## solve system of equations #######
                    if not internal_branches:
                        # Keep the legacy diagonal regularization for legacy inputs.
                        diag_min = max(1e-6, 1e-9 * np.linalg.norm(MatA, ord=np.inf))
                        d = np.diag(MatA).copy()
                        np.maximum(d, diag_min, out=d)
                        np.fill_diagonal(MatA, d)
                    try:
                        theta = np.linalg.solve(MatA, VecB)
                    except np.linalg.LinAlgError:
                        rank = np.linalg.matrix_rank(MatA)
                        print(f"WARNING: MatA solve failed at t={Tstepi}: rank={rank}/{MatA.shape[0]}")
                        print("MatA diagonal:", np.diag(MatA))
                        raise
                    VecB[:, :] = theta
                    
                    # Air Temperature
                    Theta_int_air[Tstepi, :] = VecB[0, :]
                    
                    # --- Mean Radiant Temperature (only internal surfaces) ---
                    Theta_int_r_mn[Tstepi, :] = 0.0
                    A_sum = 0.0
                    for Eli in active_faces:
                        ri_surf = int(surf_int_row[Eli])
                        if ri_surf <= 0 or ri_surf >= VecB.shape[0]:
                            continue
                        Theta_int_r_mn[Tstepi, :] += area_elements[Eli] * VecB[ri_surf, :]
                        A_sum += area_elements[Eli]

                    # uses ONLY the area of internal surfaces; fallback for safety
                    if A_sum == 0.0:
                        A_sum = 1.0
                    Theta_int_r_mn[Tstepi, :] /= A_sum

                    # Operative Temperature
                    Theta_int_op[Tstepi, :] = 0.5 * (Theta_int_air[Tstepi, :] + Theta_int_r_mn[Tstepi, :])

                    # Temperature metric the ideal HVAC control decision is
                    # based on (see hvac_control_variable above). Reported
                    # Theta_op_act below is always the true resulting
                    # operative temperature regardless of this choice.
                    Theta_ctrl = Theta_int_air if hvac_control_mode == "air" else Theta_int_op

                    '''
                    STEP 2: ISO
                    Case heating: Determinates if the heating or the cooling temperature set-point applies and calcualte the heating or cooling load:
                    Use formaula (27):
                    Phi_HC_ld_zd = Phi_HC_upper*((theta_int_op_set - thet_int_op_0)/(theta_int_op_upper - theta_int_op_0))
                    where:
                    Phi_HC_ld_zd: unrestricted heating or cooling load to reach the required setpoint in W
                    Phi_HC_upper: is the upper value of the heating or cooling load in W
                    theta_int_op_set: required internal operative setpoint temperature in degC
                    thet_int_op_0: operating temperature in free floating condition in degC
                    theta_int_op_upper: is the internal operational temperature, obtained for the upper heating or cooling load degC
                    '''
                    if nrHCmodes > 1:
                        # HEATING
                        if Theta_ctrl[Tstepi, 0] < Theta_H_set:
                            Theta_op_set = Theta_H_set
                            Phi_HC_nd_act[Tstepi] = _safe_load(power_heating_max_act, Theta_op_set,
                                                            Theta_ctrl[Tstepi, 0], Theta_ctrl[Tstepi, colB_H])
                            if Phi_HC_nd_act[Tstepi] > power_heating_max_act:
                                Phi_HC_nd_act[Tstepi] = power_heating_max_act
                                Theta_op_act[Tstepi] = Theta_int_op[Tstepi, colB_H]
                                colB_act = colB_H
                            else:
                                Phi_HC_nd_calc[0] = Phi_HC_nd_act[Tstepi]
                                Theta_op_act[Tstepi] = Theta_op_set
                                colB_act = 0
                                nrHCmodes = 1
                                iterate = True

                        # COOLING
                        elif Theta_ctrl[Tstepi, 0] > Theta_C_set:
                            Theta_op_set = Theta_C_set
                            Phi_HC_nd_act[Tstepi] = _safe_load(power_cooling_max_act, Theta_op_set,
                                                            Theta_ctrl[Tstepi, 0], Theta_ctrl[Tstepi, colB_C])
                            if Phi_HC_nd_act[Tstepi] < power_cooling_max_act:
                                Phi_HC_nd_act[Tstepi] = power_cooling_max_act
                                Theta_op_act[Tstepi] = Theta_int_op[Tstepi, colB_C]
                                colB_act = colB_C
                            else:
                                Phi_HC_nd_calc[0] = Phi_HC_nd_act[Tstepi]
                                Theta_op_act[Tstepi] = Theta_op_set
                                colB_act = 0
                                nrHCmodes = 1
                                iterate = True

                        else:
                            Phi_HC_nd_act[Tstepi] = 0.0
                            Theta_op_act[Tstepi] = Theta_int_op[Tstepi, 0]
                            colB_act = 0
                    else:
                        Phi_HC_nd_act[Tstepi] = Phi_HC_nd_calc[0]
                        Theta_op_act[Tstepi] = Theta_int_op[Tstepi, 0]
                        colB_act = 0

                # Optional plant: report the power actually delivered and the resulting
                # operative temperature, so the plant can update its state (storage, etc.).
                if capacity is not None and callable(_plant_settle):
                    _plant_settle(float(Phi_HC_nd_act[Tstepi]), float(Theta_op_act[Tstepi]))

                # Append ventilation diagnostics once per timestep (outside the
                # while loop so HVAC re-solving iterations do not duplicate entries).
                H_ve_nat_all.append(_H_ve_nat_tstep)
                S_ve_nat_all.append(_S_ve_nat_tstep)
                _ahu_coll_all.append(dict(_ahu_coll_tstep))
                H_ve_nat = _H_ve_nat_tstep
                S_ve_nat = _S_ve_nat_tstep
                _ahu_mst.step(Tstepi, _ahu_coll_tstep, _H_ve_nat_tstep, Dtime[Tstepi],
                              f_lat_int * float(int_gains) / ISO52016_HWE_J_KG)

                # =========================
                # === SANKEY (per timestep)
                # =========================
                dt_h = float(Dtime[Tstepi]) / 3600.0

                # 1) Storage (air + envelope): always update state tracking,
                # but accumulate only after warm-up.
                Theta_curr_state = VecB[:, colB_act].copy()  # copy: VecB is a reused buffer (_VecB.fill), a view would alias Theta_prev_state
                dTheta_state = Theta_curr_state - Theta_prev_state
                if Tstepi >= Tstep_first_act:
                    q_storage = float(np.dot(C_state, dTheta_state)) / float(Dtime[Tstepi])
                    E_storage_Wh += q_storage * dt_h
                Theta_prev_state = Theta_curr_state

                if Tstepi >= Tstep_first_act:
                    # 2) Direct inputs
                    phi_solar = float(Phi_sol_dir_zt_t)
                    phi_int   = float(int_gains)
                    E_solar_Wh    += phi_solar * dt_h
                    E_internal_Wh += phi_int   * dt_h
                    int_gains_arr[Tstepi] = phi_int  # store for latent post-processing (ISO 52016 §6.5.6)

                    # 3) Heating/Cooling (uses current load)
                    phi_hc = float(Phi_HC_nd_act[Tstepi])
                    if   phi_hc > 0: E_heating_Wh +=  phi_hc * dt_h
                    elif phi_hc < 0: E_cooling_Wh += (-phi_hc) * dt_h

                    # 4) Ventilation: Q_ve = H_ve * T_in - S_ve (positive = heat leaving zone)
                    T_in  = float(Theta_int_air[Tstepi, 0])
                    T_out = float(sim_df["T2m"].iloc[Tstepi])
                    q_vent = float(H_ve_nat) * T_in - float(S_ve_nat)
                    if q_vent > 0:  E_vent_loss_Wh += q_vent * dt_h
                    else:           E_solar_Wh     += (-q_vent) * dt_h

                    # 5) Thermal bridges
                    q_tb = float(t_Th.thermal_bridge_heat) * (T_in - T_out)
                    if q_tb > 0:  E_tb_loss_Wh += q_tb * dt_h
                    else:         E_solar_Wh   += (-q_tb) * dt_h

                    # 6) Ground: heat flowing from the zone into the ground-contact
                    # elements (same balance as the transmission terms below).
                    # The radiative share of internal/solar/HC gains is injected
                    # on the internal surface nodes (area-weighted) and leaves
                    # through the envelope, so it is added to each element flux.
                    T_air = float(Theta_int_air[Tstepi, 0])
                    T_rad = float(Theta_int_r_mn[Tstepi, 0])
                    f_hc_c = f_H_c if phi_hc > 0 else f_C_c
                    phi_rad_surf = (
                        (1.0 - f_int_c) * phi_int
                        + (1.0 - f_hc_c) * phi_hc
                    )
                    if _sol_flux_factor is None:
                        phi_rad_surf += (1.0 - f_sol_c) * phi_solar
                        q_rad_solar_per_area = None
                    else:  # solar radiation is not area-weighted (interior_solar_distribution)
                        q_rad_solar_per_area = (1.0 - f_sol_c) * phi_solar * _sol_flux_factor
                    q_rad_per_area = phi_rad_surf / area_int_surfaces_tot
                    if internal_balance is not None:
                        internal_balance.record(
                            Theta_curr_state, dTheta_state, Dtime[Tstepi],
                            heat_convective_elements_internal_t, T_rad, q_rad_per_area,
                        )
                    q_ground = _single_zone_ground_flux_w(
                        bui_eln, nodes, surface_types, VecB, colB_act, area_elements,
                        heat_convective_elements_internal, heat_radiative_elements_internal,
                        T_air, T_rad, q_rad_per_area, q_rad_solar_per_area,
                    )
                    if q_ground > 0:  E_ground_loss_Wh += q_ground * dt_h
                    else:             E_solar_Wh       += (-q_ground) * dt_h

                    # 7) Transmission for element (OP, W)
                    q_tr_by_surface = {col: 0.0 for col in surface_report_cols.values()}
                    q_tr_total = 0.0
                    q_tr_opaque = 0.0
                    q_tr_window = 0.0
                    for Eli in range(bui_eln):
                        if surface_types[Eli] not in ("OP", "W"):  continue
                        n_nodes_Eli = nodes.Pln[Eli]
                        if n_nodes_Eli == 0:                       continue
                        vecb_row_surface = nodes.PlnSum[Eli] + n_nodes_Eli
                        T_surf_int = float(VecB[vecb_row_surface, colB_act])
                        A   = float(area_elements[Eli])
                        hci = float(heat_convective_elements_internal[Eli])
                        hri = float(heat_radiative_elements_internal[Eli])
                        q_cond = A * (
                            hci * (T_air - T_surf_int) + hri * (T_rad - T_surf_int) + q_rad_per_area
                            + (0.0 if q_rad_solar_per_area is None else float(q_rad_solar_per_area[Eli]))
                        )
                        if   q_cond > 0: E_trans_loss_by_surface_Wh[surface_names[Eli]] += q_cond * dt_h
                        elif q_cond < 0: E_solar_Wh += (-q_cond) * dt_h
                        q_tr_total += q_cond
                        if surface_types[Eli] == "OP":
                            q_tr_opaque += q_cond
                        elif surface_types[Eli] == "W":
                            q_tr_window += q_cond
                        q_tr_by_surface[surface_report_cols[Eli]] = q_cond

                    q_adj_total = 0.0
                    for Eli in range(bui_eln):
                        if surface_types[Eli] != "ADJ" or nodes.Pln[Eli] == 0:  continue
                        T_surf_int = float(VecB[nodes.PlnSum[Eli] + nodes.Pln[Eli], colB_act])
                        A   = float(area_elements[Eli])
                        hci = float(heat_convective_elements_internal[Eli])
                        hri = float(heat_radiative_elements_internal[Eli])
                        q_cond = A * (
                            hci * (T_air - T_surf_int) + hri * (T_rad - T_surf_int) + q_rad_per_area
                            + (0.0 if q_rad_solar_per_area is None else float(q_rad_solar_per_area[Eli]))
                        )
                        if   q_cond > 0: E_trans_loss_by_surface_Wh[surface_names[Eli]] += q_cond * dt_h
                        elif q_cond < 0: E_solar_Wh += (-q_cond) * dt_h
                        q_adj_total += q_cond
                    _report_q_adj_all.append(q_adj_total)
                    if _ztu_set.active:
                        _report_theta_ztu_all.append(np.array([_s['theta'] for _s in _ztu_states], dtype=float))
                    _report_q_solar_gains_all.append(phi_solar)
                    _report_q_internal_gains_all.append(phi_int)
                    _report_q_storage_all.append(q_storage)
                    _report_q_tb_all.append(q_tb)
                    _report_q_ground_all.append(q_ground)
                    _report_q_tr_total_all.append(q_tr_total)
                    _report_q_tr_opaque_all.append(q_tr_opaque)
                    _report_q_tr_window_all.append(q_tr_window)
                    for col in _report_q_tr_surface_all:
                        _report_q_tr_surface_all[col].append(q_tr_by_surface.get(col, 0.0))
                    if _report_component_ventilation and _vent_bdy_tstep is not None:
                        _report_ve_stream_diag_all.append(
                            _ventilation_stream_diag(_vent_bdy_tstep, T_in)
                        )


                if _adaptive_ctx is not None:
                    _adaptive_ctx.record(Tstepi, Theta_op_act[Tstepi], Phi_HC_nd_act[Tstepi])
                pbar.update(1)
            n_w=n_w+1

        # =========================
        #  Close balance
        # =========================
        # numeric clamp to avoid -0.0 or microscopically negative values
        def _clamp(x: float) -> float:
            return 0.0 if abs(x) < 1e-9 else x

        # total inputs (Wh)
        inputs_Wh = _clamp(E_heating_Wh) + _clamp(E_internal_Wh) + _clamp(E_solar_Wh)

        # total losses (Wh)
        E_transmission_surfaces_Wh = sum(max(0.0, v) for v in E_trans_loss_by_surface_Wh.values())

        # total outputs (Wh)
        outputs_Wh = (
            _clamp(E_cooling_Wh)      # extracted energy
            + _clamp(E_vent_loss_Wh)  # ventilation
            + _clamp(E_tb_loss_Wh)    # thermal bridges
            + _clamp(E_ground_loss_Wh)# ground
            + _clamp(E_transmission_surfaces_Wh)  # transmission OP/W
        )

        # balance residual (Wh)
        E_transmission_residual_Wh = inputs_Wh - outputs_Wh - _clamp(E_storage_Wh)

        # if the residual is small (<1% of the input) I absorb it into the storage to close the balance
        if inputs_Wh > 0 and abs(E_transmission_residual_Wh) < 0.01 * inputs_Wh:
            E_storage_Wh += E_transmission_residual_Wh
            E_transmission_residual_Wh = 0.0

        # =========================
        #  DATA FOR SANKEY
        # =========================
        sankey_inputs = {
            "Heating": _clamp(E_heating_Wh),
            "Internal gains": _clamp(E_internal_Wh),
            "Solar & free-gain": _clamp(E_solar_Wh),
        }

        sankey_outputs = {
            "Cooling (extracted energy)": _clamp(E_cooling_Wh),
            "Ventilation (losses)": _clamp(E_vent_loss_Wh),
            "Thermal bridges": _clamp(E_tb_loss_Wh),
            "Ground": _clamp(E_ground_loss_Wh),
        }

        # add transmission for each element (only positive branches)
        for name, E_Wh in E_trans_loss_by_surface_Wh.items():
            if E_Wh > 0:
                sankey_outputs[f"Transmission - {name}"] = _clamp(E_Wh)

        # display a non-zero residual (pathological case)
        if E_transmission_residual_Wh > 0:
            sankey_outputs["Transmission (residual)"] = _clamp(E_transmission_residual_Wh)

        sankey_data = {
            "inputs": sankey_inputs,
            "outputs": sankey_outputs,
            "energy_accumulated_zone": _clamp(E_storage_Wh),  # can be non-zero on hourly basis, ~0 on annual basis
        }

        # =========================
        #  HOURLY AND ANNUAL RESULTS
        # =========================
        act_slice = slice(Tstep_first_act, Tstepn)
        sim_df_act = sim_df.iloc[Tstep_first_act:Tstepn]
        hourly_results = pd.DataFrame(
            data=np.vstack(
                (
                    Phi_HC_nd_act[act_slice],
                    Theta_op_act[act_slice],
                    sim_df_act["T2m"].to_numpy(),
                )
            ).T,
            index=sim_df_act.index,
            columns=["Q_HC", "T_op", "T_ext"],
        )
        if _adaptive_ctx is not None:
            _adaptive_log = _adaptive_ctx.to_dataframe()
            for _col in _adaptive_log.columns:
                hourly_results[_col] = _adaptive_log[_col].reindex(hourly_results.index)
        if _plant_cap_H is not None:
            hourly_results["plant_heating_capacity_W"] = _plant_cap_H[act_slice]
            hourly_results["plant_cooling_capacity_W"] = _plant_cap_C[act_slice]

        # Zone air and ventilation diagnostics
        _h_ve_arr = np.array(H_ve_nat_all[1:Tstepn + 1], dtype=float)[act_slice]
        _s_ve_arr = np.array(S_ve_nat_all[1:Tstepn + 1], dtype=float)[act_slice]
        _t_air_arr = Theta_int_air[act_slice, 0]
        hourly_results["T_air"] = _t_air_arr
        hourly_results["H_ve"] = _h_ve_arr
        hourly_results["S_ve"] = _s_ve_arr
        _t_eq = np.full_like(_h_ve_arr, np.nan, dtype=float)
        np.divide(
            _s_ve_arr,
            _h_ve_arr,
            out=_t_eq,
            where=_h_ve_arr > 0.0,
        )
        hourly_results["T_ve_source_eq"] = _t_eq
        hourly_results["Q_ve"] = _h_ve_arr * _t_air_arr - _s_ve_arr

        hourly_results["Q_solar_gains"] = np.asarray(_report_q_solar_gains_all, dtype=float)
        hourly_results["Q_internal_gains"] = np.asarray(_report_q_internal_gains_all, dtype=float)
        hourly_results["Q_storage"] = np.asarray(_report_q_storage_all, dtype=float)
        if internal_balance is not None:
            internal_balance.attach(hourly_results)
        hourly_results["Q_tr_total"] = np.asarray(_report_q_tr_total_all, dtype=float)
        hourly_results["Q_tr_opaque"] = np.asarray(_report_q_tr_opaque_all, dtype=float)
        hourly_results["Q_tr_window"] = np.asarray(_report_q_tr_window_all, dtype=float)
        hourly_results["Q_tb"] = np.asarray(_report_q_tb_all, dtype=float)
        hourly_results["Q_ground"] = np.asarray(_report_q_ground_all, dtype=float)
        hourly_results["Q_adj"] = np.asarray(_report_q_adj_all, dtype=float)
        if _report_theta_ztu_all:
            _theta_ztu_arr = np.vstack(_report_theta_ztu_all)
            _ztu_names = list(_ztu_set.names)
            if len(_ztu_names) == 1:
                hourly_results["theta_ztu"] = _theta_ztu_arr[:, 0]
            else:
                for _j, _name in enumerate(_ztu_names):
                    hourly_results[f"theta_ztu_{_name}"] = _theta_ztu_arr[:, _j]
        for _surface_col, _surface_values in _report_q_tr_surface_all.items():
            hourly_results[_surface_col] = np.asarray(_surface_values, dtype=float)
        _ve_stream_cols, _ve_stream_q_cols = _ventilation_stream_diag_to_columns(
            _report_ve_stream_diag_all
        )
        for _col_name, _col_arr in _ve_stream_cols.items():
            hourly_results[_col_name] = _col_arr

        # AHU per-component diagnostics - only populated when mechanical_supply
        # components are present. NOT added to the Sankey: AHU coil heat crosses
        # the zone boundary from the system side and must not double-count Q_HC.
        for _col_name, _col_arr in _ahu_coll_to_columns(_ahu_coll_all[act_slice]).items():
            hourly_results[_col_name] = _col_arr

        # separate H/C
        hourly_results["Q_H"] = 0.0
        hourly_results.loc[hourly_results["Q_HC"] > 0, "Q_H"] = hourly_results.loc[hourly_results["Q_HC"] > 0, "Q_HC"]

        hourly_results["Q_C"] = 0.0
        hourly_results.loc[hourly_results["Q_HC"] < 0, "Q_C"] = -hourly_results.loc[hourly_results["Q_HC"] < 0, "Q_HC"]
        hourly_results = _add_need_attribution_columns(
            hourly_results,
            surface_cols=list(_report_q_tr_surface_all.keys()),
            ve_cols=_ve_stream_q_cols,
        )

        RH_act = RH_arr[act_slice] if len(RH_arr) >= Tstepn else np.full(len(hourly_results), np.nan)
        int_gains_act = int_gains_arr[act_slice]
        _single_zone_latent_balance(hourly_results, building_object, kwargs, RH_act, int_gains_act,
                                    ahu_mst=_ahu_mst, act_slice=act_slice)

        dt_h_annual = _infer_timestep_hours_from_index(hourly_results.index, default=1.0)
        Q_H_annual = _integrate_power_series_to_energy_wh(hourly_results["Q_H"], default_dt_h=dt_h_annual)
        Q_C_annual = _integrate_power_series_to_energy_wh(hourly_results["Q_C"], default_dt_h=dt_h_annual)
        Q_latent_annual = _integrate_power_series_to_energy_wh(hourly_results["Q_latent_W"], default_dt_h=dt_h_annual)
        A_use = float(building_object['building']['net_floor_area'])

        annual_results_dic = {
            "Q_H_annual": Q_H_annual,
            "Q_C_annual": Q_C_annual,
            "Q_H_annual_per_sqm": Q_H_annual / A_use if A_use > 0 else 0.0,
            "Q_C_annual_per_sqm": Q_C_annual / A_use if A_use > 0 else 0.0,
            "Q_H_annual_kWh": Q_H_annual / 1000.0,
            "Q_C_annual_kWh": Q_C_annual / 1000.0,
            "Q_latent_annual_Wh": Q_latent_annual,
            "Q_latent_annual_kWh": Q_latent_annual / 1000.0,
            "Q_H_annual_kWh_per_sqm": (Q_H_annual / 1000.0 / A_use) if A_use > 0 else 0.0,
            "Q_C_annual_kWh_per_sqm": (Q_C_annual / 1000.0 / A_use) if A_use > 0 else 0.0,
            "Q_latent_annual_kWh_per_sqm": (Q_latent_annual / 1000.0 / A_use) if A_use > 0 else 0.0,
            "time_step_h": dt_h_annual,
        }
        _add_annual_balance_columns(hourly_results, annual_results_dic, A_use, dt_h_annual)
        annual_results_df = pd.DataFrame([annual_results_dic])

        # Sankey
        if sankey_graph:
            fig = plot_sankey_building(sankey_data)
            fig.show()

        return hourly_results, annual_results_df, sankey_data

    @classmethod
    def _Temperature_and_Energy_needs_calculation_core_ahu_causal(
        cls,
        building_object,
        nrHCmodes=2,
        c_int_per_A_us=10000,
        f_int_c=0.4,
        f_sol_c=0.1,
        f_H_c=1,
        f_C_c=1,
        delta_Theta_er=11,
        sankey_graph=False,
        **kwargs,
    ):
        from .generate_profile import HourlyProfileGenerator, resolve_holiday_calendar  # lazy
        """
        Calcualation of energy needs according to the equation (37) of ISO 52016:2017. Page 60.

        [Matrix A] x [Node temperature vector X] = [State vector B]

        where:
        Theta_int_air: internal air temperature [degC]
        Theta_op_act: Actual operative temperature [degC]

        :param building_object: Building object create according to the method ``Building`` or ``Buildings_from_dictionary``.
        :param nrHCmodes:  inizailization of system mode: 0 for Heating, 1 for Cooling, 2 for Heating and Cooling. Default: 2
        :param k_m_int_a_zt: areal thermal capacity of air and furniture per thermally conditioned zone. Default: 10000 J/m2K
        :param f_int_c: convective fraction of the internal gains into the zone. Default: 0.4
        :param f_sol_c: convective fraction of the solar radiation into the zone. Default: 0.1
        :param f_H_c: convective fraction of the heating system per thermally conditioned zone (if system specific). Deafult: 1
        :param f_C_c: convective fraction of the cooling system per thermally conditioned zone (if system specific). Default: 1
        :param delta_Theta_er: Average difference between external air temperature and sky temperature. Default: 11 fro intermediate zones, 13 Tropics and 9 Sub polar areas

        .. note:: 
            INPUT:
            **sim_df*: dataframe with:

                * index: time of simulation on hourly resolution and timeindex typology (13 months on hourly resolution)
                * T2m: Exteranl temperarture [degC]
                * RH: External humidity [%]
                * G(h):
                * Gb(n):
                * Gd(h):
                * IR(h):
                * WS10m:
                * WD10m:
                * SP:
                * day of year:
                * hour of day:
                * HOR:
                * NV:
                * WV:
                * EV:
                * SV:
                * occupancy_level:
                * comfort_level:
                * Heating:
                * Cooling:
                * air_flow_rate:
                * internal_gains

            * **power_heating_max**: max power of the heating system (provided by the user) in W
            * **power_cooling_max**: max power of the cooling system (provided by the user) in W
            * **Rn**: ... result of function ``Number_of_nodes_element``
            * **Htb**: Heat transmission coefficient for Thermal bridges (provided by the user)
            * **H_ve**: ... result of function ``Ventilation_heat_transfer_coefficient``
            * **Phi_int**: ... result of function ``Internal_heat_gains``
            * **a_use**: building area [m2]
            * **Pln**: ... result of function ``Number_of_nodes_element``
            * **PlnSum**: ... result of function ``Number_of_nodes_element``
            * **a_sol_pli_eli**: ... result of function ``Solar_absorption_of_elment``
            * **kappa_pli_eli**: ... result of function  ``Areal_heat_capacity_of_element``
            * **heat_convective_elements_internal**: internal convective heat transfer coefficient for each element as defined int Table 25 of UNI 52016 - 7.2.2.10
            * **heat_convective_elements_external**: external convective heat transfer coefficient for each element as defined int Table 25 of UNI 52016 - 7.2.2.10
            * **heat_radiative_elements_external**: external radiative  heat transfer coefficient for each element as defined int Table 25 of UNI 52016 - 7.2.2.10
            * **heat_radiative_elements_internal**: internal radiative  heat transfer coefficient for each element as defined int Table 25 of UNI 52016 - 7.2.2.10
            * **sky_factor_elements**: View factor between element and sky
            * **R_gr_ve**: ... result of function ``Temp_calculation_of_ground`` (Thermal Resitance of virtual layer)
            * **Theta_gr_ve**: ... result of function ``Temp_calculation_of_ground``
            * **h_pli_eli**: ... result of function ``Conductance_node_of_element``

        """
        from .generate_profile import HourlyProfileGenerator, resolve_holiday_calendar  # lazy
        building_object, internal_branches, internal_provenance = prepare_same_zone_internal_elements(
            building_object, _surface_boundary_type
        )
        if internal_branches and not all(0 <= f <= 1 for f in (f_int_c, f_sol_c, f_H_c, f_C_c)):
            raise ValueError("explicit_midplane requires convective fractions in [0, 1]")
        _sched = _make_sched_resolver(kwargs, iso16798_profiles)
        occupants_schedule_workdays = _sched("occupants_schedule_workdays", "occupants_schedule_workdays")
        occupants_schedule_weekend = _sched("occupants_schedule_weekend", "occupants_schedule_weekend")
        appliances_schedule_workdays = _sched("appliances_schedule_workdays", "appliances_schedule_workdays")
        appliances_schedule_weekend = _sched("appliances_schedule_weekend", "appliances_schedule_weekend")
        lighting_schedule_workdays = _sched("lighting_schedule_workdays", "lighting_schedule_workdays")
        lighting_schedule_weekend = _sched("lighting_schedule_weekend", "lighting_schedule_weekend")

        external_heating_power_fn = kwargs.get("external_heating_power_fn", None)
        if external_heating_power_fn is not None and not callable(external_heating_power_fn):
            raise TypeError("external_heating_power_fn must be callable or None.")
        external_heating_power_causal_fn = kwargs.get("external_heating_power_causal_fn", None)
        if external_heating_power_causal_fn is not None and not callable(external_heating_power_causal_fn):
            raise TypeError("external_heating_power_causal_fn must be callable or None.")
        external_heating_power_series = kwargs.get("external_heating_power_series", None)
        h_ci_model = _resolve_internal_convection_model(
            building_object,
            kwargs.get("internal_convection_model", None),
        )
        h_re_model = _resolve_external_radiation_model(
            building_object,
            kwargs.get("external_radiation_model", None),
        )
        h_ce_model = _resolve_external_convection_model(
            building_object,
            kwargs.get("external_convection_model", None),
        )
        h_ce_min = _resolve_external_convection_h_min(
            building_object,
            kwargs.get("external_convection_h_min", None),
        )
        sky_t_model = _resolve_sky_temperature_model(
            building_object,
            kwargs.get("sky_temperature_model", None),
        )
        eps_ext_default = _resolve_default_external_emissivity(
            building_object,
            kwargs.get("external_emissivity_default", None),
        )
        
        i = 1
        with tqdm(total=12) as pbar:

            pbar.set_postfix({"Info": f"Initialization {i}"})

            # INIZIALIZATION
            path_weather_file_ = kwargs.get("path_weather_file", None)
            if kwargs["weather_source"] == "pvgis":
                path_weather_file_ = None

            elif kwargs["weather_source"] == "epw":
                path_weather_file_ = (kwargs["path_weather_file"] if "path_weather_file" in kwargs else None)

            elif kwargs["weather_source"] == "climatedata":
                path_weather_file_ = None


            sim_df = ISO52016().Weather_data_bui(building_object, path_weather_file_, weather_source=kwargs["weather_source"]).simulation_df
            Tstepn = len(sim_df)  # number of hours to perform the simulation

            # Heating and cooling Load
            Phi_HC_nd_calc = np.zeros(3)  # Load of Heating or Cooling needed to heat/cool the zone - calculated
            Phi_HC_nd_act = np.zeros(Tstepn)  # Load of Heating or Cooling needed to heat/cool the zone - actual
            Phi_H_AHU_act = np.zeros(Tstepn)  # External AHU heating power effectively used [W]

            # Name adjacent zones (optional in many BUI inputs)
            name_adjacent_zones = [surface.get("name_adj_zone") for surface in building_object["building_surface"]]

            # Temperature (indoor and operative)
            '''
            Initialize vector temperature
            Theta_int_air: internal air temperature
            Theta_int_r_mn: mean radiant temperature
                caluclated as:
                Theta_int_r_min = sum(eli=1 to n)(A_eli * teta_pli=oln,eli,t)/sum(eli=1 to n)(A_eli)
                where:
                A_eli: area of element eli
                teta_pli=oln,eli,t: is the temperature at node pli=pln of the building element eli

            Theta_int_op: operative temperature
            '''
            Theta_int_air = np.zeros((Tstepn, 3))
            Theta_int_r_mn = np.zeros((Tstepn, 3))  # <---
            Theta_int_op = np.zeros((Tstepn, 3))
            Theta_op_act = np.zeros(Tstepn)
            pbar.update(1)

            # Time
            Dtime = 3600.0 * np.ones(Tstepn)
            pbar.update(1)

            # Mode
            colB_act = 0  # the vector B has 3 columns (1st column actual value, 2nd: maximum value reachable in heating, 3rd: maximum value reachbale in cooling)
            pbar.update(1)
            
            # # Number of building element
            bui_eln = len(building_object["building_surface"])

            # Element types and orientations
            typology_elements = np.array(bui_eln * ["EXT"], dtype="object")
            for i, surf in enumerate(building_object["building_surface"]):
                if surf["type"] == "opaque":
                    typology_elements[i] = _single_zone_opaque_surface_iso_type(surf)
                elif surf["type"] == "adiabatic":
                    typology_elements[i] = "AD"
                elif surf["type"] == "transparent":
                    typology_elements[i] = "W"
                elif surf["type"] == "adjacent":
                    typology_elements[i] = "ADJ"
                surf["ISO52016_type_string"] = typology_elements[i]

            Type_eli = bui_eln * ["EXT"]
            for i, t in enumerate(typology_elements):
                if t == "GR":
                    Type_eli[i] = "GR"
                elif t == "ADJ":
                    Type_eli[i] = "ADJ"
                elif t == "AD":
                    Type_eli[i] = "AD"
                else:
                    Type_eli[i] = "EXT"
            
            # --- HYDRATION: set the coefficients for the surfaces if missing ---
            if isinstance(building_object, dict):
                for surf in building_object["building_surface"]:
                    _apply_surface_heat_transfer_defaults(surf)
            pbar.update(1)
            if isinstance(building_object, dict):
                g_values = np.zeros(bui_eln, dtype=float)
                for i, surf in enumerate(building_object["building_surface"]):
                    if surf["type"] == "transparent":
                        g_values[i] = surf["g_value"]
                g_gl_wi_t = g_values
            else:
                g_gl_wi_t = np.array(building_object.g_factor_windows)
            
            # Building Area of elements
            if isinstance(building_object, dict):
                area_elements = np.zeros(bui_eln, dtype=float)
                for i, surf in enumerate(building_object["building_surface"]):
                    area_elements[i] = surf["area"]
            else:
                area_elements = np.array(building_object.area_elements)
            
            area_elements_tot = np.sum(area_elements)  # Sum of all areas
            pbar.update(1)

            # Orientation and tilt
        
            # 1) Assign the orientation string to all surfaces (without aggregating here)
            orientation_elements = np.empty(bui_eln, dtype=object)
            for i, surf in enumerate(building_object["building_surface"]):
                azimuth = float(surf["orientation"]["azimuth"])
                tilt = float(surf["orientation"]["tilt"])
                orientation_elements[i] = _classify_surface_orientation(azimuth, tilt)
                surf["ISO52016_orientation_string"] = orientation_elements[i]

            # 2) Aggregate (once only) and recalculate helpers
            building_object = cls._aggregate_single_zone_surfaces(building_object, internal_branches)

            # 3) Reconstruct helpers after aggregation
            bui_eln = len(building_object["building_surface"])
            typology_elements = np.array([s["ISO52016_type_string"] for s in building_object["building_surface"]], dtype=object)
            Type_eli = ["EXT" if t not in ("GR", "ADJ", "AD", INSULATED_PARTITION) else t
                        for t in typology_elements]
            orientation_elements = np.array([s["ISO52016_orientation_string"] for s in building_object["building_surface"]], dtype=object)
            heat_convective_elements_internal = np.array(
                    [s["convective_heat_transfer_coefficient_internal"] for s in building_object["building_surface"]],
                    dtype=float
            )
            heat_radiative_elements_internal = np.array(
                [s["radiative_heat_transfer_coefficient_internal"] for s in building_object["building_surface"]],
                dtype=float
            )
            heat_convective_elements_external = np.array(
                [s["convective_heat_transfer_coefficient_external"] for s in building_object["building_surface"]],
                dtype=float
            )
            heat_radiative_elements_external = np.array(
                [s["radiative_heat_transfer_coefficient_external"] for s in building_object["building_surface"]],
                dtype=float
            )

            g_gl_wi_t = np.array(
                [float(s.get("g_value", 0.0)) if s["type"] == "transparent" else 0.0
                for s in building_object["building_surface"]],
                dtype=float
            )

            sky_factor_elements = np.array(
                [float(s.get("sky_view_factor", 0.0)) for s in building_object["building_surface"]],
                dtype=float
            )    
            area_elements = np.array([float(s["area"]) for s in building_object["building_surface"]], dtype=float)
            area_elements_tot = float(np.sum(area_elements))

            # W

            pbar.update(1)

            # External temperature ... (to be checked)
            theta_sup = sim_df["T2m"]
            
            # Thermal capacity of the internal environment of the thermal zone
            C_int = (c_int_per_A_us * building_object["building"]["net_floor_area"])
            pbar.update(1)

            # Internal radiative coefficients are already stored per surface and
            # used directly in the matrix assembly below.

            
            # inizialiazation vectorB and temperature
            nodes = ISO52016().Number_of_nodes_element(building_object)
            Theta_old = 20 * np.ones(nodes.Rn)
            VecB = 20 * np.ones((nodes.Rn, 3))

            surf_has_node = np.asarray(nodes.Pln) > 0
            active_faces = np.flatnonzero(surf_has_node)
            surf_int_row  = np.full(bui_eln, -1, dtype=int)
            surf_ext_row  = np.full(bui_eln, -1, dtype=int)
            for Eli in range(bui_eln):
                if surf_has_node[Eli]:
                    # Index of the internal face node in the solved vector:
                    # row 0 is air node; surface nodes start at 1.
                    # last node of element Eli = 1 + PlnSum[Eli] + (Pln[Eli]-1)
                    surf_int_row[Eli] = 1 + int(nodes.PlnSum[Eli]) + (int(nodes.Pln[Eli]) - 1)
                    surf_ext_row[Eli] = 1 + int(nodes.PlnSum[Eli])

            # Total area of internal surfaces
            area_int_surfaces_tot = float(area_elements[surf_has_node].sum()) or 1.0
            _sol_flux_factor, _sol_lost = _interior_solar_distribution_factors(
                building_object, area_elements, surf_has_node
            )

            heat_convective_elements_internal_tab = np.asarray(
                heat_convective_elements_internal,
                dtype=float,
            )
            surfaces_for_hci = (
                building_object["building_surface"]
                if isinstance(building_object, dict)
                else [None] * bui_eln
            )
            heat_radiative_elements_external_tab = np.asarray(
                heat_radiative_elements_external,
                dtype=float,
            )

            def _compute_h_ci_internal_t(theta_air_prev: float, theta_state_prev: np.ndarray) -> np.ndarray:
                h_ci_t = heat_convective_elements_internal_tab.copy()
                if h_ci_model != "tarp" or not isinstance(building_object, dict):
                    return h_ci_t
                for Eli in range(bui_eln):
                    if not surf_has_node[Eli]:
                        continue
                    ri_int = surf_int_row[Eli]
                    if ri_int < 0 or ri_int >= len(theta_state_prev):
                        continue
                    h_ci_t[Eli] = _internal_h_ci_value(
                        surfaces_for_hci[Eli],
                        h_ci_model,
                        t_air_c=float(theta_air_prev),
                        t_surf_c=float(theta_state_prev[ri_int]),
                        fallback_h_ci=float(heat_convective_elements_internal_tab[Eli]),
                    )
                return h_ci_t

            def _compute_h_re_external_t(theta_state_prev: np.ndarray, tstep: int):
                h_re_t = heat_radiative_elements_external_tab.copy()
                t_ref_t = np.full(bui_eln, float(T2m_arr[tstep]), dtype=float)
                if h_re_model != "dynamic" or not isinstance(building_object, dict):
                    return h_re_t, t_ref_t

                T_out_t = float(T2m_arr[tstep])
                T_sky_t = _sky_temperature_from_weather(sim_df, tstep, sky_t_model)
                for Eli in range(bui_eln):
                    if Type_eli[Eli] != "EXT" or not surf_has_node[Eli]:
                        continue
                    r_ext = surf_ext_row[Eli]
                    if r_ext < 0 or r_ext >= len(theta_state_prev):
                        continue
                    surf_obj = building_object["building_surface"][Eli]
                    eps_ext = _surface_external_emissivity(surf_obj, eps_ext_default)
                    h_re_dyn, t_ref_dyn = _dynamic_external_radiative_h_and_ref(
                        surface=surf_obj,
                        T_surf_C=float(theta_state_prev[r_ext]),
                        T_sky_C=float(T_sky_t),
                        T_air_C=float(T_out_t),
                        epsilon=eps_ext,
                    )
                    h_re_t[Eli] = h_re_dyn
                    t_ref_t[Eli] = t_ref_dyn
                return h_re_t, t_ref_t

            heat_convective_elements_external_tab = np.asarray(
                heat_convective_elements_external,
                dtype=float,
            )
            ws10m_for_hce = _series_to_float_array(sim_df, "WS10m", default=0.0)

            def _compute_h_ce_external_t(theta_state_prev: np.ndarray, tstep: int) -> np.ndarray:
                # Outdoor-facing opaque/window faces only; ADJ/GR keep their own coefficients.
                h_ce_t = heat_convective_elements_external_tab.copy()
                if h_ce_model == "table" or not isinstance(building_object, dict):
                    return h_ce_t
                T_out_t = float(T2m_arr[tstep])
                u_wind_t = float(ws10m_for_hce[tstep])
                if not np.isfinite(u_wind_t):
                    u_wind_t = 0.0
                for Eli in range(bui_eln):
                    if Type_eli[Eli] != "EXT" or not surf_has_node[Eli]:
                        continue
                    r_ext = surf_ext_row[Eli]
                    if r_ext < 0 or r_ext >= len(theta_state_prev):
                        continue
                    surf_obj = building_object["building_surface"][Eli]
                    if surf_obj.get("ISO52016_type_string") not in ("OP", "W"):
                        continue
                    h_ce_t[Eli] = _dynamic_external_convection_h(
                        surface=surf_obj,
                        T_surf_C=float(theta_state_prev[r_ext]),
                        T_air_C=T_out_t,
                        u_wind_ms=u_wind_t,
                        model=h_ce_model,
                        h_min=h_ce_min,
                        fallback_h_ce=float(heat_convective_elements_external_tab[Eli]),
                    )
                return h_ce_t

            pbar.update(1)

            # Temperature ground and thermal bridges
            _tth_kw = {"path_weather_file": path_weather_file_,
                        "weather_source": kwargs["weather_source"]}
            t_Th = ISO52016().Temp_calculation_of_ground(building_object, **_tth_kw)
            #
            pbar.set_postfix({"Info": f"Calculating ground temperature"})
            pbar.update(1)
            h_pli_eli = ISO52016().Conductance_node_of_element(building_object).h_pli_eli

            pbar.set_postfix({"Info": f"Calculating conductance of elements"})
            pbar.update(1)
            kappa_pli_eli = (ISO52016().Areal_heat_capacity_of_element(building_object).kappa_pli_eli)

            pbar.set_postfix({"Info": f"Calculating areal heat capacity of elements"})
            pbar.update(1)
            a_sol_pli_eli = (ISO52016().Solar_absorption_of_element(building_object).a_sol_pli_eli)

            pbar.set_postfix({"Info": f"Calculating solar absorption of element"})
            pbar.update(1)

        # ------------------------------------------------------------------
        # LUMP CAPACITY: add once only the capacity of the AD floors
        # ------------------------------------------------------------------
        if isinstance(building_object, dict):
            for _surf in building_object["building_surface"]:
                if _surf.get("ISO52016_type_string") == "AD":
                    # thermal_capacity is areal [J/(m2 K)]; C_int is in J/K
                    C_int += float(_surf.get("thermal_capacity", 0.0)) * float(_surf.get("area", 0.0))

        """
        CALCULATION OF SENSIBLE HEATING AND COOLING LOAD (following the procedure of poin 6.5.5.2 of UNI ISO 52016)
        For each hour and each zone the actual internal operative temperature theta and the actual int;ac;op;zt;t 6.5.5.2 Sensible heating and cooling load
        heating or cooling load, PhiHC;ld;ztc;t, is calculated using the following step-wise procedure: 
        """
        H_ve_nat_all = [0]
        S_ve_nat_all = [0.0]
        _ahu_coll_all: list = []   # per-timestep {comp_name: AHUStepOutputs}; appended once per timestep after HVAC loop
        # EN 16798-5-1 AHU moisture coupled to the heat balance (as in the standard engine)
        _ahu_mst = _SingleZoneAHUMoisture(building_object, sim_df,
                                          _series_to_float_array(sim_df, "RH", default=np.nan),
                                          Tstepn, kwargs)
        _f_lat_int_c = float(kwargs.get("latent_internal_fraction", 0.0) or 0.0)
        # Thermally unconditioned adjacent zones (ISO 52016-1, 6.4.5, 6.5.9, E.3)
        _ztu_set = UnconditionedZoneSet(building_object)
        _ztu_states: list = []
        _ztu_irr = {}
        if _ztu_set.active:
            _ztu_set.init_history(Tstepn)
            for _c in _ztu_set.coeffs:
                for _a in _c.absorbing:
                    _o = _a["orientation"]
                    if _o in _ztu_irr:
                        continue
                    _ztu_irr[_o] = (
                        _series_to_float_array(sim_df, f"I_sol_dif_{_o}", default=0.0),
                        _series_to_float_array(sim_df, f"I_sol_dir_w_{_o}", default=0.0),
                    )
                
        
        # Generate profiles
        category_profiles = ISO52016().generate_category_profile(
            building_object, 
            occupants_schedule_workdays,
            occupants_schedule_weekend,
            appliances_schedule_workdays,
            appliances_schedule_weekend,
            lighting_schedule_workdays,
            lighting_schedule_weekend,
            )
        holiday_calendar = resolve_holiday_calendar(building_object.get("building"))
        gen = HourlyProfileGenerator(
            country=holiday_calendar.country,
            region=holiday_calendar.region,
            num_months=13,
            category_profiles=category_profiles,
        )
        profile_df = gen.generate()

        def _has_energy(arrlike):
            a = np.asarray(arrlike, dtype=float)
            return np.isfinite(a).all() and a.max() > 0 and a.sum() > 0

        # fallback: if the heating/cooling/ventilation profiles are flat (all 0), use occupancy
        for cat in ("heating","cooling","ventilation"):
            col = f"{cat}_profile"
            if not _has_energy(profile_df[col].values):
                profile_df[col] = profile_df["occupancy_profile"].values

        # keep weather and profiles strictly aligned on the same hourly horizon
        n_common = min(len(sim_df), len(profile_df))
        if n_common <= 0:
            raise ValueError("No common timesteps between weather data and generated profiles.")
        sim_df = sim_df.iloc[:n_common].copy()
        profile_df = profile_df.iloc[:n_common].copy()
        profile_df.index = sim_df.index
        Tstepn = int(n_common)
        if external_heating_power_series is not None:
            ext_heat = np.asarray(external_heating_power_series, dtype=float).reshape(-1)
            if ext_heat.size < Tstepn:
                ext_heat = np.pad(ext_heat, (0, Tstepn - ext_heat.size), mode="constant", constant_values=0.0)
            external_heating_power_series = ext_heat[:Tstepn]
        external_internal_gains_series = kwargs.get("external_internal_gains_series", None)
        if external_internal_gains_series is None:
            external_internal_gains_series = np.zeros(Tstepn, dtype=float)
        else:
            ext_arr = np.asarray(external_internal_gains_series, dtype=float).reshape(-1)
            if ext_arr.size < Tstepn:
                ext_arr = np.pad(ext_arr, (0, Tstepn - ext_arr.size), mode="constant", constant_values=0.0)
            external_internal_gains_series = ext_arr[:Tstepn]

        # ====================================
        # Get info of porfiles
        # ====================================

        # summury_profile = gen.get_summary()

        # fig = gen.plot_annual_profiles(freq="H", include_weekend_shading=True,
        #                        title="Annual Profiles - Hourly")
        # fig.show()

        # # daily-mean chart for some categories only
        # fig_day = gen.plot_annual_profiles(categories=["ventilation","heating","cooling","occupancy"],
        #                                 freq="D", include_weekend_shading=True,
        #                                 title="Annual Profiles - Daily Average")
        # fig_day.show()
                            
        # === ACCUMULATORS FOR SANKEY (Wh) ===
        dt_h = 1.0  # hours per timestep (Dtime is in s)
        # NB: the accumulators will be reset before the start index of the analysis (after warm-up)
        E_solar_Wh = 0.0
        E_internal_Wh = 0.0
        E_heating_Wh = 0.0
        E_cooling_Wh = 0.0
        E_vent_loss_Wh = 0.0
        E_tb_loss_Wh = 0.0
        E_ground_loss_Wh = 0.0
        E_storage_Wh = 0.0

        # ------------------------------------------------------------------
        # STATE CAPACITY (J/K) aligned to the nodes of the equation
        # ------------------------------------------------------------------
        C_state = np.zeros(nodes.Rn, dtype=float)
        C_state[0] = float(C_int)  # node air+furniture (+ AD already lumped)
        for Eli in range(bui_eln):
            n_nodes = nodes.Pln[Eli]
            if n_nodes == 0:
                continue
            for Pli in range(n_nodes):
                ri_state = 1 + nodes.PlnSum[Eli] + Pli
                # Surface equations are per m². This reporting vector is in J/K.
                C_state[ri_state] = float(kappa_pli_eli[Pli, Eli] * area_elements[Eli])

        # Previous state for storage (degC): initialized ONCE
        internal_balance = InternalPartitionBalance(
            internal_provenance, building_object["building_surface"], nodes, C_state,
            area_int_surfaces_tot,
        ) if internal_branches else None
        Theta_prev_state = np.full(nodes.Rn, 20.0, dtype=float)
        # Causal controller state: previous-step operative/air/radiant temperatures.
        theta_air_prev_causal = 20.0
        theta_op_prev_causal = 20.0
        theta_rad_prev_causal = 20.0

        # --- new structures for TRASMISSIONS per element (only OP and W) ---
        surface_names = [surf["name"] for surf in building_object["building_surface"]]
        surface_types  = [surf["ISO52016_type_string"] for surf in building_object["building_surface"]]
        surface_report_names = _unique_report_names(surface_names)
        surface_report_cols = {
            i: f"Q_tr_surface_{surface_report_names[i]}"
            for i, stype in enumerate(surface_types)
            if stype in ("OP", "W")
        }
        E_trans_loss_by_surface_Wh = {name: 0.0 for name in surface_names}  # filled only for OP/W


        win_col_for_index = {}
        for i, s in enumerate(building_object["building_surface"]):
            if s.get("type") == "transparent":
                nm = s.get("name")
                if nm:
                    win_col_for_index[i] = f"W_{nm}"

        # ------------------------------------------------------------------
        # EXCLUDE THE WARM-UP MONTH FROM THE SANKEY
        # ------------------------------------------------------------------
        warmup_hours = int(kwargs.get("warmup_hours", 744))
        Tstep_first_act = max(0, min(warmup_hours, Tstepn))
        start_idx = 0
        E_solar_Wh = 0.0
        E_internal_Wh = 0.0
        E_heating_Wh = 0.0
        E_cooling_Wh = 0.0
        E_vent_loss_Wh = 0.0
        E_tb_loss_Wh = 0.0
        E_ground_loss_Wh = 0.0
        E_storage_Wh = 0.0
        _report_q_solar_gains_all: list[float] = []
        _report_q_internal_gains_all: list[float] = []
        _report_q_storage_all: list[float] = []
        _report_q_tb_all: list[float] = []
        _report_q_ground_all: list[float] = []
        _report_q_adj_all: list[float] = []
        _report_theta_ztu_all: list = []
        _report_q_tr_total_all: list[float] = []
        _report_q_tr_opaque_all: list[float] = []
        _report_q_tr_window_all: list[float] = []
        _report_q_tr_surface_all: dict[str, list[float]] = {
            col: [] for col in surface_report_cols.values()
        }
        _report_ve_stream_diag_all: list[dict[str, dict[str, float]]] = []
        _report_component_ventilation = _has_ventilation_components(building_object)

        # --- Commit-1 pre-loop allocations ---
        vig = VentilationInternalGains(building_object)
        _MatA = np.zeros((nodes.Rn, nodes.Rn), dtype=float)
        _VecB = np.zeros((nodes.Rn, 3), dtype=float)
        # -------------------------------------

        # --- Commit-2: pre-extract time-series as NumPy arrays ---
        T2m_arr       = _series_to_float_array(sim_df, "T2m")
        WS10m_arr     = _series_to_float_array(sim_df, "WS10m", default=0.0)
        heat_prof_arr = _series_to_float_array(profile_df, "heating_profile", default=1.0)
        cool_prof_arr = _series_to_float_array(profile_df, "cooling_profile", default=1.0)
        vent_prof_arr = _series_to_float_array(profile_df, "ventilation_profile", default=1.0)
        occ_prof_arr  = _series_to_float_array(profile_df, "occupancy_profile", default=0.0)
        app_prof_arr  = _series_to_float_array(profile_df, "appliances_profile", default=0.0)
        light_prof_arr= _series_to_float_array(profile_df, "lighting_profile", default=0.0)
        month_arr     = (sim_df.index.month.to_numpy() - 1).astype(int)
        # solar irradiance and shading factor pre-indexed per element
        _Tstepn_c2 = len(sim_df)
        I_sol_dif_el = np.zeros((_Tstepn_c2, bui_eln), dtype=float)
        I_sol_dir_el = np.zeros((_Tstepn_c2, bui_eln), dtype=float)
        I_sol_tot_el = np.zeros((_Tstepn_c2, bui_eln), dtype=float)
        F_sh_el      = np.ones((_Tstepn_c2, bui_eln), dtype=float)
        for _c2_Eli in range(bui_eln):
            if Type_eli[_c2_Eli] == INSULATED_PARTITION:
                continue
            _c2_ori  = orientation_elements[_c2_Eli]
            _c2_dif  = f"I_sol_dif_{_c2_ori}"
            _c2_dir  = f"I_sol_dir_w_{_c2_ori}"
            _c2_tot  = f"I_sol_tot_{_c2_ori}"
            if _c2_dif in sim_df.columns:
                I_sol_dif_el[:, _c2_Eli] = (
                    pd.to_numeric(sim_df[_c2_dif], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                )
            if _c2_dir in sim_df.columns:
                I_sol_dir_el[:, _c2_Eli] = (
                    pd.to_numeric(sim_df[_c2_dir], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                )
            if _c2_tot in sim_df.columns:
                I_sol_tot_el[:, _c2_Eli] = (
                    pd.to_numeric(sim_df[_c2_tot], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                )
            if _c2_Eli in win_col_for_index:
                _c2_series = cls._window_shading_series(sim_df, building_object["building_surface"][_c2_Eli])
                if _c2_series is not None:
                    F_sh_el[:, _c2_Eli] = _c2_series
        # -----------------------------------------------------------

        _adaptive_ctx = cls._attach_adaptive_envelope(building_object, sim_df, profile_df)
        _dtheta_spatial = cls._spatial_setpoint_adjustment_months(
            building_object, sim_df, profile_df, t_Th.thermal_bridge_heat
        )
        with tqdm(total=Tstepn) as pbar:
            n_w = 0
            for Tstepi in range(start_idx, Tstepn):

                if heat_prof_arr[Tstepi] > 0:
                    Theta_H_set = building_object["building_parameters"]["temperature_setpoints"]["heating_setpoint"]
                else:
                    Theta_H_set = building_object["building_parameters"]["temperature_setpoints"]["heating_setback"]
                if _dtheta_spatial is not None and heat_prof_arr[Tstepi] > 0 and Theta_H_set > -995:
                    # 6.4.6 Option B: spatial average temperature of the moderately conditioned spaces
                    Theta_H_set = Theta_H_set - _dtheta_spatial[month_arr[Tstepi]]
                if cool_prof_arr[Tstepi] > 0:
                    Theta_C_set = building_object["building_parameters"]["temperature_setpoints"]["cooling_setpoint"]
                else:
                    Theta_C_set = building_object["building_parameters"]["temperature_setpoints"]["cooling_setback"]

                Theta_old = VecB[:, colB_act].copy()

                # firs step:
                # HEATING:
                # if there is no set point for heating (heating system not installed) -> heating power = 0
                # otherwise the actual power is equal to the maximum one
                if Theta_H_set < -995:  #
                    power_heating_max_act = 0
                else:
                    # Reasonable caps
                    A_use = building_object["building"]["net_floor_area"]
                    design_P = max(150.0 * A_use, 15_000.0)  # e.g., 150 W/m2 or 15 kW minimum
                    warmup_P = 3.0 * design_P


                    if isinstance(building_object, dict):
                        if Tstepi < warmup_hours:  # During warmup, almost unlimited heating power to ensure convergence to setpoint
                            power_heating_max = warmup_P
                        else:
                            power_heating_max = building_object["building_parameters"]["system_capacities"]["heating_capacity"]
                    else:
                        power_heating_max = building_object.power_heating_max  
                    power_heating_max_act = power_heating_max
                    # power_heating_max_act = building_object.power_heating_max

                # COOLING:
                # if there is no set point for heating (cooling system not installed) -> cooling power = 0
                # otherwise the actual power is equal to the maximum one
                if Theta_C_set > 995:
                    power_cooling_max_act = 0
                else:
                    if isinstance(building_object, dict):
                        if Tstepi < warmup_hours:  # During warmup, almost unlimited cooling power to ensure convergence to setpoint
                            power_cooling_max = -1e6
                        else:
                            power_cooling_max = -building_object["building_parameters"]["system_capacities"]["cooling_capacity"]
                        power_cooling_max_act = power_cooling_max
                    else:
                        power_cooling_max = building_object.power_cooling_max
                        power_cooling_max_act = power_cooling_max
                    # power_cooling_max_act = building_object.power_cooling_max

                # Default HVAC mode columns (0 = free-float, 1 = heating candidate, 2 = cooling candidate).
                # Keep them always defined to avoid accidental references in single-mode branches.
                colB_H = 1
                colB_C = 2
                ahu_causal_heat_t = None
                if external_heating_power_causal_fn is not None:
                    try:
                        ahu_causal_heat_t = external_heating_power_causal_fn(
                            tstep=Tstepi,
                            theta_air_prev=float(theta_air_prev_causal),
                            theta_op_prev=float(theta_op_prev_causal),
                            theta_rad_prev=float(theta_rad_prev_causal),
                            theta_h_set=float(Theta_H_set),
                            theta_c_set=float(Theta_C_set),
                            weather_row=sim_df.iloc[Tstepi],
                            profile_row=profile_df.iloc[Tstepi],
                            power_heating_max=float(power_heating_max_act),
                        )
                    except TypeError:
                        # Backward-compatible minimal signature:
                        # fn(tstep, theta_air_prev)
                        ahu_causal_heat_t = external_heating_power_causal_fn(
                            Tstepi,
                            float(theta_air_prev_causal),
                        )

                    try:
                        ahu_causal_heat_t = float(ahu_causal_heat_t)
                    except (TypeError, ValueError):
                        ahu_causal_heat_t = 0.0
                    if (not np.isfinite(ahu_causal_heat_t)) or (ahu_causal_heat_t < 0.0):
                        ahu_causal_heat_t = 0.0
                    ahu_causal_heat_t = min(ahu_causal_heat_t, float(power_heating_max_act))

                Phi_HC_nd_calc[0] = 0  # the load has three values:  0 no heating e no cooling, 1  heating, 2 cooling
                if ahu_causal_heat_t is not None and ahu_causal_heat_t > 0.0:
                    # Causal control mode: use the AHU heating power computed from k-1 state
                    # directly for timestep k, then solve temperatures for k.
                    nrHCmodes = 1
                    Phi_HC_nd_calc[0] = ahu_causal_heat_t
                    Phi_H_AHU_act[Tstepi] = ahu_causal_heat_t
                elif power_heating_max_act == 0 and power_cooling_max_act == 0:  #
                    nrHCmodes = 1
                elif power_cooling_max_act == 0:
                    nrHCmodes = 2
                    Phi_HC_nd_calc[colB_H] = power_heating_max_act
                elif power_heating_max_act == 0:
                    colB_C = 1
                    nrHCmodes = 2
                    Phi_HC_nd_calc[colB_C] = power_cooling_max_act
                else:
                    nrHCmodes = 3
                    Phi_HC_nd_calc[colB_H] = power_heating_max_act
                    Phi_HC_nd_calc[colB_C] = power_cooling_max_act

                iterate = True
                _H_ve_nat_tstep = 0.0
                _S_ve_nat_tstep = 0.0
                _ahu_coll_tstep: dict = {}   # overwritten each while iteration; final value captured after loop
                _vent_bdy_tstep = None
                dynamic_window_links = {}
                while iterate:

                    iterate = False

                    _VecB.fill(0.0)
                    VecB = _VecB
                    _MatA.fill(0.0)
                    MatA = _MatA
                    Phi_sol_dir_zt_t = 0 # inizialize solar gain

                    # Solar  heat gain source inside the thermal zone 6.5.13.2
                    for Eli in range(bui_eln):

                        if isinstance(building_object, dict):
                            if (building_object["building_surface"][Eli]["ISO52016_type_string"]== "AD"):
                                continue

                        if Type_eli[Eli] == "EXT" or Type_eli[Eli] == "ADJ":
                            '''
                            Solar gains for each elements, the sim_df['SV' or 'EV', etc.] is calculated based on the
                            UNI 52010:
                            Phi_sol_dir_zt_t: solar gain [W]
                            g_gl_wi_t: g-value of windows
                            sim_df[orientation_elements[Eli]].iloc[Tstepi]: UNI52010
                            '''
                            
                            # case with shading reduction factor
                            Ffr_wi = (
                                _surface_frame_area_fraction(building_object["building_surface"][Eli])
                                if isinstance(building_object, dict)
                                else 0.25
                            )
                            if isinstance(building_object, dict):
                                _, g_step, _ = cls._window_movable_shading_properties(
                                    building_object["building_surface"][Eli], sim_df, Tstepi
                                )
                                g_step = cls._corrected_window_g_value(
                                    building_object["building_surface"][Eli], g_step, sim_df, Tstepi
                                )
                            else:
                                g_step = 0.90 * g_gl_wi_t[Eli]
                            F_sh_obst_wi_t = F_sh_el[Tstepi, Eli] if g_step != 0 else 1.0

                            Phi_sol_dir_zt_t += (
                                g_step
                                * cls._solar_irradiance_after_method1_shading(
                                    I_sol_dif_el[Tstepi, Eli],
                                    I_sol_dir_el[Tstepi, Eli],
                                    F_sh_obst_wi_t,
                                )
                                * area_elements[Eli] * (1 - Ffr_wi)
                            )
                            
                            '''
                            FRAME AREA FRACTION OF THE WINDOW 
                            ----------------------------------
                            Ffr_wi: frame area fraction of window
                            calculated according to Annex E 
                            Ffr_wi = 1 - (Agl_wi/A_wi)
                            where:
                            Agl_wi: glazing area of window
                            A_wi: total area of window
                            if not provided a value of 0.25 is considered according to the table B21 in the annex B of the ISO

                            SHADING REDUCTION FACTOR DUE TO OBSTACLES FOR DIRECT SOLAR IRRADIATION
                            ----------------------------------------------------------------------
                            # Example balcony or obstacles
                            F_sh_dir_k_t = (h_k_sun_t * w_k_sun_t)/(H_k* W_k)
                            where:
                            h_k_sun_t: horizontal distance from the window to the obstacle
                            w_k_sun_t: vertical distance from the window to the obstacle
                            H_k: height of the facade element k, obtained from the geometry data of the element in [m]. if tilted the vertical projection of the height. For example the height of the window under a balcony
                            W_k: width of the facade element k, obtained from the geometry data of the element in [m]. 
                            '''
                            # Phi_sol_dir_zt_t_tot_new.append(Phi_sol_dir_zt_t)

                    # Share of the transmitted solar radiation reflected back out through
                    # the windows (interior_solar_distribution["lost"]); 0 by default.
                    Phi_sol_dir_zt_t *= (1.0 - _sol_lost)

                    ri = 0
                    '''
                    Energy balacne on zone level. Eq. (38) UNI 52016
                    XTemp = Thermal capacity at specific time (t) and for  a specific degree degC [W] +
                    + Ventilation loss (at time t)[W] + Transmission loss (at time t)[W] + intrnal gain[W] + solar gain [W]. Missed the
                    the convective fraction of the heating/cooling system
                    '''

                    # Adjacent thermally unconditioned zones at this hour (6.5.9): the state
                    # depends only on the previous-hour operative temperature.
                    if _ztu_set.active:
                        _ztu_gains = _ztu_set.gains_direct(
                            lambda _cls, _a, _t=Tstepi: vig.internal_gains(
                                building_type_class=_cls, a_use=_a,
                                h_occup=occ_prof_arr[_t], h_app=app_prof_arr[_t],
                                h_light=light_prof_arr[_t], use_overrides=False,
                            ),
                            {
                                _o: {"dif": float(_v[0][Tstepi]), "dir": float(_v[1][Tstepi])}
                                for _o, _v in _ztu_irr.items()
                            },
                        )
                        _ztu_states = _ztu_set.step(
                            Tstepi,
                            float(Theta_int_op[Tstepi - 1, 0]) if Tstepi > 0 else _ZTU_INITIAL_OPERATIVE_C,
                            float(T2m_arr[Tstepi]),
                            _ztu_gains,
                        )
                    _vent_bdy = _resolve_single_zone_vent_boundary(
                        building_object, float(Theta_old[ri]), Tstepi, sim_df, profile_df,
                        ahu_outputs_collector=_ahu_coll_tstep,
                        adjacent_zone_state=_ztu_set.ventilation_state(_ztu_states) if _ztu_set.active else None,
                        moisture_state=_ahu_mst.state(Tstepi),
                        # LOAD_COMP (29c): zone load and AHU outputs of the previous step
                        load_state={"q_hvac_prev_w": float(Phi_HC_nd_act[Tstepi - 1]) if Tstepi > 0 else 0.0,
                                    "ahu_prev": _ahu_coll_all[-1] if _ahu_coll_all else {}},
                    )
                    H_ve_nat = _vent_bdy.heat_transfer_coefficient_w_k
                    S_ve_nat = _vent_bdy.source_term_w
                    # Record for this timestep; do NOT append here - the while
                    # loop may iterate again for HVAC re-solving and we must
                    # emit exactly one entry per timestep to keep diagnostics
                    # aligned.
                    _H_ve_nat_tstep = H_ve_nat
                    _S_ve_nat_tstep = S_ve_nat
                    _vent_bdy_tstep = _vent_bdy
                    
                    
                    
                    # ===========================================================================
                    #                       INTERNAL GAINS (6.5.12.1)
                    # ===========================================================================
                    # Phi_int,ztc = Phi_int,dir,ztc (+ sum (1-b) F Phi_int,dir,ztu for the
                    # internal-type unconditioned zones only, Formula 65).
                    int_gains = vig.internal_gains(
                        building_type_class=building_object['building']['building_type_class'],
                        a_use=building_object['building']['net_floor_area'],
                        h_occup=occ_prof_arr[Tstepi],
                        h_app=app_prof_arr[Tstepi],
                        h_light=light_prof_arr[Tstepi],
                        ztu_contributions=[
                            (_s["phi_int_dir"], _s["b"], _s["F"])
                            for _s in _ztu_states if _s["type"] == "internal"
                        ],
                    )
                    # Formula 68: solar gains of internal-type unconditioned zones
                    Phi_sol_dir_zt_t += UnconditionedZoneSet.attributed_gains(_ztu_states)["sol"]

                    ext_int_gain = float(external_internal_gains_series[Tstepi])
                    if not np.isfinite(ext_int_gain):
                        ext_int_gain = 0.0
                    
                    XTemp = (
                        t_Th.thermal_bridge_heat * sim_df.iloc[Tstepi]["T2m"]
                        + S_ve_nat
                        + f_int_c * int_gains
                        + ext_int_gain
                        + f_sol_c * Phi_sol_dir_zt_t
                        + (C_int / Dtime[Tstepi]) * Theta_old[ri]
                    )
                    # X_temp_old.append(int_gains_vent.H_ve)
                    
                    # adding the convective fraction of the heating/cooling system according to the type of system available (heating, cooling and heating and cooling)
                    for cBi in range(nrHCmodes):
                        if Phi_HC_nd_calc[cBi] > 0:
                            f_HC_c = f_H_c
                        else:
                            f_HC_c = f_C_c
                        VecB[ri, cBi] += XTemp + f_HC_c * Phi_HC_nd_calc[cBi]

                    ci = 0

                    '''
                    First part of the equation of energy balance on zone level(38)
                    [C_int/deltaT] +sum(eli=1 to n)(A_eli + h_ci_eli) + sum(vei = 1 to ven)H_ve,_vei_t + Ht_tb_ztc] * theta_int_a_ztc_t -
                    sum(eli=1 to n)(Aeli * h_ci_eli * theta_pln_eli_t) 
                    '''
                    
                    # ==================================================================
                    heat_convective_elements_internal_t = _compute_h_ci_internal_t(
                        theta_air_prev=float(Theta_old[ri]),
                        theta_state_prev=Theta_old,
                    )
                    heat_radiative_elements_external_t, ext_rad_ref_temp_t = _compute_h_re_external_t(
                        theta_state_prev=Theta_old,
                        tstep=Tstepi,
                    )
                    heat_convective_elements_external_t = _compute_h_ce_external_t(
                        theta_state_prev=Theta_old,
                        tstep=Tstepi,
                    )
                    Ah_ci_t = float(
                        (
                            area_elements[surf_has_node]
                            * heat_convective_elements_internal_t[surf_has_node]
                        ).sum()
                    )
                    MatA[ri, ci] += (
                        (C_int / Dtime[Tstepi])
                        + Ah_ci_t
                        + t_Th.thermal_bridge_heat
                        + H_ve_nat
                    )
                    
                    for Eli in range(bui_eln):
                        Pli = nodes.Pln[Eli]
                        if Pli == 0:  # adiabatic element
                            continue
                        ci = nodes.PlnSum[Eli] + Pli 
                        MatA[ri, ci] -= (
                            area_elements[Eli] * heat_convective_elements_internal_t[Eli]
                        )
                    # ==================================================================

                    # (temperature of the unconditioned zones: computed at the start of the hour)

                    for Eli in range(bui_eln):
                        n_nodes = nodes.Pln[Eli]
                        if n_nodes == 0:  # adiabatic element
                            continue
                        links = h_pli_eli[:, Eli]
                        if Type_eli[Eli] == "EXT" and surface_types[Eli] == "W":
                            surface = building_object["building_surface"][Eli]
                            if cls._has_dynamic_window_state(surface):
                                if Eli not in dynamic_window_links:
                                    h_inside = heat_convective_elements_internal_t[Eli] + heat_radiative_elements_internal[Eli]
                                    h_outside = heat_convective_elements_external[Eli] + heat_radiative_elements_external[Eli]
                                    dynamic_window_links[Eli] = cls._dynamic_window_link(surface, sim_df, Tstepi, h_inside, h_outside)
                                links = (dynamic_window_links[Eli],)
                        for Pli in range(n_nodes):
                            ri += 1
                            XTemp = (
                                + (kappa_pli_eli[Pli, Eli] / Dtime[Tstepi])
                                * Theta_old[ri]
                            )
                            for cBi in range(nrHCmodes):
                                VecB[ri, cBi] += XTemp
                            
                            if Pli == (n_nodes - 1): 
                                '''
                                Internal surface node 
                                formula (39) from pli=pln (surface node facing calculation zone ztc)
                                '''
                                # XTemp = (1 - f_int_c) * int_gains_vent.Phi_int.iloc[
                                XTemp = (1 - f_int_c) * int_gains
                                if _sol_flux_factor is None:  # ISO 52016-1: area-weighted
                                    XTemp += (1 - f_sol_c) * Phi_sol_dir_zt_t
                                    _sol_inject = 0.0
                                else:  # interior_solar_distribution
                                    _sol_inject = (1 - f_sol_c) * Phi_sol_dir_zt_t * _sol_flux_factor[Eli]
                                for cBi in range(nrHCmodes):
                                    if Phi_HC_nd_calc[cBi] > 0:
                                        f_HC_c = f_H_c
                                    else:
                                        f_HC_c = f_C_c
                                    VecB[ri, cBi] += (XTemp + (1 - f_HC_c) * Phi_HC_nd_calc[cBi]) / area_int_surfaces_tot + _sol_inject
                                    # VecB[ri, cBi] += (XTemp + (1 - f_HC_c) * Phi_HC_nd_calc[cBi]) / area_elements_tot

                            elif Pli == 0:
                                if Type_eli[Eli] == "EXT":
                                    '''
                                    External surface node - formuala (41) 
                                    phi_sky_eli_t:  (extra) thermal radiation to the sky in W/m2 calculated by formula 6.5.13.3

                                    '''
                                    if h_re_model == "dynamic":
                                        XTemp = (
                                            heat_convective_elements_external_t[Eli] * T2m_arr[Tstepi]
                                            + heat_radiative_elements_external_t[Eli] * ext_rad_ref_temp_t[Eli]
                                            + a_sol_pli_eli[Pli, Eli] * I_sol_tot_el[Tstepi, Eli]
                                        )
                                    else:
                                        phi_sky_eli_t = (
                                            sky_factor_elements[Eli]
                                            * heat_radiative_elements_external_t[Eli]
                                            * delta_Theta_er
                                        )
                                        XTemp = (
                                            (heat_convective_elements_external_t[Eli] + heat_radiative_elements_external_t[Eli])
                                            * T2m_arr[Tstepi]
                                            - phi_sky_eli_t
                                            + a_sol_pli_eli[Pli, Eli] * I_sol_tot_el[Tstepi, Eli]
                                        )
                                    for cBi in range(nrHCmodes):
                                        VecB[ri, cBi] += XTemp
                                
                                elif Type_eli[Eli] == "ADJ":
                                    '''
                                    Case Opaque wall is adjacent to unconditioned thermal zone
                                    phi_sky_eli_t = 0
                                    a_sol_pli_eli = 0
                                    '''
                                    XTemp = 0.0
                                    if _ztu_set.active:
                                        _k_ztu = _ztu_set.index_of(name_adjacent_zones[Eli])
                                        if _k_ztu is not None:
                                            XTemp = (
                                                (heat_convective_elements_external[Eli] + heat_radiative_elements_external_t[Eli])
                                                * _ztu_states[_k_ztu]["theta_boundary"]
                                            )
                                    
                                    for cBi in range(nrHCmodes):
                                        VecB[ri, cBi] += XTemp                                    

                                elif Type_eli[Eli] == "GR":
                                    # Legacy single-zone core is assembled in areal form [W/m2]:
                                    # R_gr_ve is area-specific [m2K/W], so 1 / R_gr_ve is the
                                    # correct areal conductance here. The total-area scaling is
                                    # applied later only in post-processing energy balances.
                                    XTemp = (1 / t_Th.R_gr_ve) * t_Th.Theta_gr_ve[month_arr[Tstepi]]
                                    for cBi in range(nrHCmodes):
                                        VecB[ri, cBi] += XTemp

                            ci = 1 + nodes.PlnSum[Eli] + Pli
                            MatA[ri, ci] += kappa_pli_eli[Pli, Eli] / Dtime[Tstepi]
                            
                            if Pli == (n_nodes - 1):
                                '''
                                in formula (39) Internal surface node - sum/elk=1 to eln)(A_elk/Atot * h_ri_eli  * Teta_pli_elk_t)
                                '''
                      
                                Area_ratio = 0.0
                                for Elk in active_faces:
                                    Plk = nodes.Pln[Elk] - 1
                                    ck = 1 + nodes.PlnSum[Elk] + Plk
                                    Area_ratio += area_elements[Elk] / area_int_surfaces_tot
                                    MatA[ri, ck] -= (area_elements[Elk] / area_int_surfaces_tot) * heat_radiative_elements_internal[Eli]
                                '''
                                in formula 39  [.. + h_ci_eli  + h_re_eli * sum(elk=1 to eln)(A_elk/Atot) + ..]
                                '''
                                MatA[ri, ci] += (
                                    heat_convective_elements_internal_t[Eli] + 
                                    heat_radiative_elements_internal[Eli] * Area_ratio
                                )
                                MatA[ri, 0] -= heat_convective_elements_internal_t[Eli]


                            elif Pli == 0:
                                
                                if Type_eli[Eli] == "EXT":
                                    MatA[ri, ci] += (
                                        heat_convective_elements_external_t[Eli]+
                                        heat_radiative_elements_external_t[Eli]
                                    )
                                
                                elif Type_eli[Eli] == "ADJ":
                                    MatA[ri, ci] += (
                                        heat_convective_elements_external[Eli]+ 
                                        heat_radiative_elements_external_t[Eli]
                                    )
                                
                                elif Type_eli[Eli] == "GR":
                                    # Areal conductance [W/m2K], consistent with the legacy core.
                                    MatA[ri, ci] += 1 / t_Th.R_gr_ve
                            
                            if Pli > 0:
                                MatA[ri, ci] += links[Pli - 1]
                                MatA[ri, ci - 1] -= links[Pli - 1]

                            if Pli < n_nodes - 1:
                                MatA[ri, ci] += links[Pli]
                                MatA[ri, ci + 1] -= links[Pli]
                    
                    '''
                    Temperature calculation of:
                    - internal air
                    - mean radiant temperature
                    - operative temperature

                    '''
                    ######## solve system of equations #######
                    if not internal_branches:
                        # Keep the legacy diagonal regularization for legacy inputs.
                        diag_min = max(1e-6, 1e-9 * np.linalg.norm(MatA, ord=np.inf))
                        d = np.diag(MatA).copy()
                        np.maximum(d, diag_min, out=d)
                        np.fill_diagonal(MatA, d)
                    try:
                        theta = np.linalg.solve(MatA, VecB)
                    except np.linalg.LinAlgError:
                        rank = np.linalg.matrix_rank(MatA)
                        print(f"WARNING: MatA solve failed at t={Tstepi}: rank={rank}/{MatA.shape[0]}")
                        print("MatA diagonal:", np.diag(MatA))
                        raise
                    VecB[:, :] = theta
                    
                    # Air Temperature
                    Theta_int_air[Tstepi, :] = VecB[0, :]
                    
                    # --- Mean Radiant Temperature (only internal surfaces) ---
                    Theta_int_r_mn[Tstepi, :] = 0.0
                    A_sum = 0.0
                    for Eli in active_faces:
                        ri_surf = int(surf_int_row[Eli])
                        if ri_surf <= 0 or ri_surf >= VecB.shape[0]:
                            continue
                        Theta_int_r_mn[Tstepi, :] += area_elements[Eli] * VecB[ri_surf, :]
                        A_sum += area_elements[Eli]

                    # uses ONLY the area of internal surfaces; fallback for safety
                    if A_sum == 0.0:
                        A_sum = 1.0
                    Theta_int_r_mn[Tstepi, :] /= A_sum

                    # Operative Temperature
                    Theta_int_op[Tstepi, :] = 0.5 * (Theta_int_air[Tstepi, :] + Theta_int_r_mn[Tstepi, :])
                                        
                    '''
                    STEP 2: ISO 
                    Case heating: Determinates if the heating or the cooling temperature set-point applies and calcualte the heating or cooling load: 
                    Use formaula (27):
                    Phi_HC_ld_zd = Phi_HC_upper*((theta_int_op_set - thet_int_op_0)/(theta_int_op_upper - theta_int_op_0))
                    where:
                    Phi_HC_ld_zd: unrestricted heating or cooling load to reach the required setpoint in W
                    Phi_HC_upper: is the upper value of the heating or cooling load in W  
                    theta_int_op_set: required internal operative setpoint temperature in degC
                    thet_int_op_0: operating temperature in free floating condition in degC
                    theta_int_op_upper: is the internal operational temperature, obtained for the upper heating or cooling load degC
                    '''
                    if nrHCmodes > 1:
                        # HEATING
                        if Theta_int_op[Tstepi, 0] < Theta_H_set:
                            Theta_op_set = Theta_H_set
                            ahu_heat_t = None
                            if external_heating_power_fn is not None:
                                try:
                                    ahu_heat_t = external_heating_power_fn(
                                        tstep=Tstepi,
                                        theta_op=float(Theta_int_op[Tstepi, 0]),
                                        theta_air=float(Theta_int_air[Tstepi, 0]),
                                        theta_rad=float(Theta_int_r_mn[Tstepi, 0]),
                                        theta_h_set=float(Theta_H_set),
                                        theta_c_set=float(Theta_C_set),
                                        weather_row=sim_df.iloc[Tstepi],
                                        profile_row=profile_df.iloc[Tstepi],
                                        power_heating_max=float(power_heating_max_act),
                                    )
                                except TypeError:
                                    # Backward-compatible minimal signature:
                                    # fn(tstep, theta_op, theta_air)
                                    ahu_heat_t = external_heating_power_fn(
                                        Tstepi,
                                        float(Theta_int_op[Tstepi, 0]),
                                        float(Theta_int_air[Tstepi, 0]),
                                    )
                            elif external_heating_power_series is not None:
                                ahu_heat_t = external_heating_power_series[Tstepi]

                            if ahu_heat_t is None:
                                Phi_HC_nd_act[Tstepi] = _safe_load(power_heating_max_act, Theta_op_set,
                                                                Theta_int_op[Tstepi, 0], Theta_int_op[Tstepi, colB_H])
                            else:
                                try:
                                    ahu_heat_t = float(ahu_heat_t)
                                except (TypeError, ValueError):
                                    ahu_heat_t = 0.0
                                if not np.isfinite(ahu_heat_t):
                                    ahu_heat_t = 0.0
                                ahu_heat_t = min(max(ahu_heat_t, 0.0), float(power_heating_max_act))
                                Phi_HC_nd_act[Tstepi] = ahu_heat_t
                                Phi_H_AHU_act[Tstepi] = ahu_heat_t

                            if Phi_HC_nd_act[Tstepi] > power_heating_max_act:
                                Phi_HC_nd_act[Tstepi] = power_heating_max_act
                                Theta_op_act[Tstepi] = Theta_int_op[Tstepi, colB_H]
                                colB_act = colB_H
                            else:
                                Phi_HC_nd_calc[0] = Phi_HC_nd_act[Tstepi]
                                Theta_op_act[Tstepi] = Theta_op_set
                                colB_act = 0
                                nrHCmodes = 1
                                iterate = True

                        # COOLING
                        elif Theta_int_op[Tstepi, 0] > Theta_C_set:
                            Theta_op_set = Theta_C_set
                            Phi_HC_nd_act[Tstepi] = _safe_load(power_cooling_max_act, Theta_op_set,
                                                            Theta_int_op[Tstepi, 0], Theta_int_op[Tstepi, colB_C])
                            if Phi_HC_nd_act[Tstepi] < power_cooling_max_act:
                                Phi_HC_nd_act[Tstepi] = power_cooling_max_act
                                Theta_op_act[Tstepi] = Theta_int_op[Tstepi, colB_C]
                                colB_act = colB_C
                            else:
                                Phi_HC_nd_calc[0] = Phi_HC_nd_act[Tstepi]
                                Theta_op_act[Tstepi] = Theta_op_set
                                colB_act = 0
                                nrHCmodes = 1
                                iterate = True

                        else:
                            Phi_HC_nd_act[Tstepi] = 0.0
                            Theta_op_act[Tstepi] = Theta_int_op[Tstepi, 0]
                            colB_act = 0
                    else:
                        Phi_HC_nd_act[Tstepi] = Phi_HC_nd_calc[0]
                        Theta_op_act[Tstepi] = Theta_int_op[Tstepi, 0]
                        colB_act = 0

                # Append ventilation diagnostics once per timestep (outside the
                # while loop so HVAC re-solving iterations do not duplicate entries).
                H_ve_nat_all.append(_H_ve_nat_tstep)
                S_ve_nat_all.append(_S_ve_nat_tstep)
                _ahu_coll_all.append(dict(_ahu_coll_tstep))
                H_ve_nat = _H_ve_nat_tstep
                S_ve_nat = _S_ve_nat_tstep
                _ahu_mst.step(Tstepi, _ahu_coll_tstep, _H_ve_nat_tstep, Dtime[Tstepi],
                              _f_lat_int_c * float(int_gains) / ISO52016_HWE_J_KG)

                # =========================
                # === SANKEY (per timestep)
                # =========================
                dt_h = float(Dtime[Tstepi]) / 3600.0

                # 1) Storage (air + envelope): always update state tracking,
                # but accumulate only after warm-up.
                Theta_curr_state = VecB[:, colB_act].copy()  # copy: VecB is a reused buffer (_VecB.fill), a view would alias Theta_prev_state
                dTheta_state = Theta_curr_state - Theta_prev_state
                if Tstepi >= Tstep_first_act:
                    q_storage = float(np.dot(C_state, dTheta_state)) / float(Dtime[Tstepi])
                    E_storage_Wh += q_storage * dt_h
                Theta_prev_state = Theta_curr_state

                if Tstepi >= Tstep_first_act:
                    # 2) Direct inputs
                    phi_solar = float(Phi_sol_dir_zt_t)
                    phi_int   = float(int_gains)
                    E_solar_Wh    += phi_solar * dt_h
                    E_internal_Wh += phi_int   * dt_h

                    # 3) Heating/Cooling (uses current load)
                    phi_hc = float(Phi_HC_nd_act[Tstepi])
                    if   phi_hc > 0: E_heating_Wh +=  phi_hc * dt_h
                    elif phi_hc < 0: E_cooling_Wh += (-phi_hc) * dt_h

                    # 4) Ventilation: Q_ve = H_ve * T_in - S_ve (positive = heat leaving zone)
                    T_in  = float(Theta_int_air[Tstepi, 0])
                    T_out = float(sim_df["T2m"].iloc[Tstepi])
                    q_vent = float(H_ve_nat) * T_in - float(S_ve_nat)
                    if q_vent > 0:  E_vent_loss_Wh += q_vent * dt_h
                    else:           E_solar_Wh     += (-q_vent) * dt_h

                    # 5) Thermal bridges
                    q_tb = float(t_Th.thermal_bridge_heat) * (T_in - T_out)
                    if q_tb > 0:  E_tb_loss_Wh += q_tb * dt_h
                    else:         E_solar_Wh   += (-q_tb) * dt_h

                    # 6) Ground: heat flowing from the zone into the ground-contact
                    # elements (same balance as the transmission terms below).
                    # The radiative share of internal/solar/HC gains is injected
                    # on the internal surface nodes (area-weighted) and leaves
                    # through the envelope, so it is added to each element flux.
                    T_air = float(Theta_int_air[Tstepi, 0])
                    T_rad = float(Theta_int_r_mn[Tstepi, 0])
                    f_hc_c = f_H_c if phi_hc > 0 else f_C_c
                    phi_rad_surf = (
                        (1.0 - f_int_c) * phi_int
                        + (1.0 - f_hc_c) * phi_hc
                    )
                    if _sol_flux_factor is None:
                        phi_rad_surf += (1.0 - f_sol_c) * phi_solar
                        q_rad_solar_per_area = None
                    else:  # solar radiation is not area-weighted (interior_solar_distribution)
                        q_rad_solar_per_area = (1.0 - f_sol_c) * phi_solar * _sol_flux_factor
                    q_rad_per_area = phi_rad_surf / area_int_surfaces_tot
                    if internal_balance is not None:
                        internal_balance.record(
                            Theta_curr_state, dTheta_state, Dtime[Tstepi],
                            heat_convective_elements_internal_t, T_rad, q_rad_per_area,
                        )
                    q_ground = _single_zone_ground_flux_w(
                        bui_eln, nodes, surface_types, VecB, colB_act, area_elements,
                        heat_convective_elements_internal, heat_radiative_elements_internal,
                        T_air, T_rad, q_rad_per_area, q_rad_solar_per_area,
                    )
                    if q_ground > 0:  E_ground_loss_Wh += q_ground * dt_h
                    else:             E_solar_Wh       += (-q_ground) * dt_h

                    # 7) Transmission for element (OP, W)
                    q_tr_by_surface = {col: 0.0 for col in surface_report_cols.values()}
                    q_tr_total = 0.0
                    q_tr_opaque = 0.0
                    q_tr_window = 0.0
                    for Eli in range(bui_eln):
                        if surface_types[Eli] not in ("OP", "W"):  continue
                        n_nodes_Eli = nodes.Pln[Eli]
                        if n_nodes_Eli == 0:                       continue
                        vecb_row_surface = nodes.PlnSum[Eli] + n_nodes_Eli
                        T_surf_int = float(VecB[vecb_row_surface, colB_act])
                        A   = float(area_elements[Eli])
                        hci = float(heat_convective_elements_internal[Eli])
                        hri = float(heat_radiative_elements_internal[Eli])
                        q_cond = A * (
                            hci * (T_air - T_surf_int) + hri * (T_rad - T_surf_int) + q_rad_per_area
                            + (0.0 if q_rad_solar_per_area is None else float(q_rad_solar_per_area[Eli]))
                        )
                        if   q_cond > 0: E_trans_loss_by_surface_Wh[surface_names[Eli]] += q_cond * dt_h
                        elif q_cond < 0: E_solar_Wh += (-q_cond) * dt_h
                        q_tr_total += q_cond
                        if surface_types[Eli] == "OP":
                            q_tr_opaque += q_cond
                        elif surface_types[Eli] == "W":
                            q_tr_window += q_cond
                        q_tr_by_surface[surface_report_cols[Eli]] = q_cond

                    q_adj_total = 0.0
                    for Eli in range(bui_eln):
                        if surface_types[Eli] != "ADJ" or nodes.Pln[Eli] == 0:  continue
                        T_surf_int = float(VecB[nodes.PlnSum[Eli] + nodes.Pln[Eli], colB_act])
                        A   = float(area_elements[Eli])
                        hci = float(heat_convective_elements_internal[Eli])
                        hri = float(heat_radiative_elements_internal[Eli])
                        q_cond = A * (
                            hci * (T_air - T_surf_int) + hri * (T_rad - T_surf_int) + q_rad_per_area
                            + (0.0 if q_rad_solar_per_area is None else float(q_rad_solar_per_area[Eli]))
                        )
                        if   q_cond > 0: E_trans_loss_by_surface_Wh[surface_names[Eli]] += q_cond * dt_h
                        elif q_cond < 0: E_solar_Wh += (-q_cond) * dt_h
                        q_adj_total += q_cond
                    _report_q_adj_all.append(q_adj_total)
                    if _ztu_set.active:
                        _report_theta_ztu_all.append(np.array([_s['theta'] for _s in _ztu_states], dtype=float))
                    _report_q_solar_gains_all.append(phi_solar)
                    _report_q_internal_gains_all.append(phi_int)
                    _report_q_storage_all.append(q_storage)
                    _report_q_tb_all.append(q_tb)
                    _report_q_ground_all.append(q_ground)
                    _report_q_tr_total_all.append(q_tr_total)
                    _report_q_tr_opaque_all.append(q_tr_opaque)
                    _report_q_tr_window_all.append(q_tr_window)
                    for col in _report_q_tr_surface_all:
                        _report_q_tr_surface_all[col].append(q_tr_by_surface.get(col, 0.0))
                    if _report_component_ventilation and _vent_bdy_tstep is not None:
                        _report_ve_stream_diag_all.append(
                            _ventilation_stream_diag(_vent_bdy_tstep, T_in)
                        )


                theta_air_prev_causal = float(Theta_int_air[Tstepi, colB_act])
                theta_op_prev_causal = float(Theta_int_op[Tstepi, colB_act])
                theta_rad_prev_causal = float(Theta_int_r_mn[Tstepi, colB_act])
                if _adaptive_ctx is not None:
                    _adaptive_ctx.record(Tstepi, Theta_op_act[Tstepi], Phi_HC_nd_act[Tstepi])
                pbar.update(1)
            n_w=n_w+1

        # =========================
        #  Close balance
        # =========================
        # numeric clamp to avoid -0.0 or microscopically negative values
        def _clamp(x: float) -> float:
            return 0.0 if abs(x) < 1e-9 else x

        # total inputs (Wh)
        inputs_Wh = _clamp(E_heating_Wh) + _clamp(E_internal_Wh) + _clamp(E_solar_Wh)

        # total losses (Wh)
        E_transmission_surfaces_Wh = sum(max(0.0, v) for v in E_trans_loss_by_surface_Wh.values())

        # total outputs (Wh)
        outputs_Wh = (
            _clamp(E_cooling_Wh)      # extracted energy
            + _clamp(E_vent_loss_Wh)  # ventilation
            + _clamp(E_tb_loss_Wh)    # thermal bridges
            + _clamp(E_ground_loss_Wh)# ground
            + _clamp(E_transmission_surfaces_Wh)  # transmission OP/W
        )

        # balance residual (Wh)
        E_transmission_residual_Wh = inputs_Wh - outputs_Wh - _clamp(E_storage_Wh)

        # if the residual is small (<1% of the input) I absorb it into the storage to close the balance
        if inputs_Wh > 0 and abs(E_transmission_residual_Wh) < 0.01 * inputs_Wh:
            E_storage_Wh += E_transmission_residual_Wh
            E_transmission_residual_Wh = 0.0

        # =========================
        #  DATA FOR SANKEY
        # =========================
        sankey_inputs = {
            "Heating": _clamp(E_heating_Wh),
            "Internal gains": _clamp(E_internal_Wh),
            "Solar & free-gain": _clamp(E_solar_Wh),
        }

        sankey_outputs = {
            "Cooling (extracted energy)": _clamp(E_cooling_Wh),
            "Ventilation (losses)": _clamp(E_vent_loss_Wh),
            "Thermal bridges": _clamp(E_tb_loss_Wh),
            "Ground": _clamp(E_ground_loss_Wh),
        }

        # add transmission for each element (only positive branches)
        for name, E_Wh in E_trans_loss_by_surface_Wh.items():
            if E_Wh > 0:
                sankey_outputs[f"Transmission - {name}"] = _clamp(E_Wh)

        # display a non-zero residual (pathological case)
        if E_transmission_residual_Wh > 0:
            sankey_outputs["Transmission (residual)"] = _clamp(E_transmission_residual_Wh)

        sankey_data = {
            "inputs": sankey_inputs,
            "outputs": sankey_outputs,
            "energy_accumulated_zone": _clamp(E_storage_Wh),  # can be non-zero on hourly basis, ~0 on annual basis
        }

        # =========================
        #  HOURLY AND ANNUAL RESULTS
        # =========================
        act_slice = slice(Tstep_first_act, Tstepn)
        sim_df_act = sim_df.iloc[Tstep_first_act:Tstepn]
        hourly_results = pd.DataFrame(
            data=np.vstack(
                (
                    Phi_HC_nd_act[act_slice],
                    Theta_op_act[act_slice],
                    sim_df_act["T2m"].to_numpy(),
                )
            ).T,
            index=sim_df_act.index,
            columns=["Q_HC", "T_op", "T_ext"],
        )
        if _adaptive_ctx is not None:
            _adaptive_log = _adaptive_ctx.to_dataframe()
            for _col in _adaptive_log.columns:
                hourly_results[_col] = _adaptive_log[_col].reindex(hourly_results.index)
        hourly_results["T_air"] = Theta_int_air[act_slice, 0]
        hourly_results["T_rad"] = Theta_int_r_mn[act_slice, 0]

        # Zone air and ventilation diagnostics
        _h_ve_arr = np.array(H_ve_nat_all[1:Tstepn + 1], dtype=float)[act_slice]
        _s_ve_arr = np.array(S_ve_nat_all[1:Tstepn + 1], dtype=float)[act_slice]
        _t_air_arr = Theta_int_air[act_slice, 0]
        hourly_results["T_air"] = _t_air_arr
        hourly_results["H_ve"] = _h_ve_arr
        hourly_results["S_ve"] = _s_ve_arr
        _t_eq = np.full_like(_h_ve_arr, np.nan, dtype=float)
        np.divide(
            _s_ve_arr,
            _h_ve_arr,
            out=_t_eq,
            where=_h_ve_arr > 0.0,
        )
        hourly_results["T_ve_source_eq"] = _t_eq
        hourly_results["Q_ve"] = _h_ve_arr * _t_air_arr - _s_ve_arr

        hourly_results["Q_solar_gains"] = np.asarray(_report_q_solar_gains_all, dtype=float)
        hourly_results["Q_internal_gains"] = np.asarray(_report_q_internal_gains_all, dtype=float)
        hourly_results["Q_storage"] = np.asarray(_report_q_storage_all, dtype=float)
        if internal_balance is not None:
            internal_balance.attach(hourly_results)
        hourly_results["Q_tr_total"] = np.asarray(_report_q_tr_total_all, dtype=float)
        hourly_results["Q_tr_opaque"] = np.asarray(_report_q_tr_opaque_all, dtype=float)
        hourly_results["Q_tr_window"] = np.asarray(_report_q_tr_window_all, dtype=float)
        hourly_results["Q_tb"] = np.asarray(_report_q_tb_all, dtype=float)
        hourly_results["Q_ground"] = np.asarray(_report_q_ground_all, dtype=float)
        hourly_results["Q_adj"] = np.asarray(_report_q_adj_all, dtype=float)
        if _report_theta_ztu_all:
            _theta_ztu_arr = np.vstack(_report_theta_ztu_all)
            _ztu_names = list(_ztu_set.names)
            if len(_ztu_names) == 1:
                hourly_results["theta_ztu"] = _theta_ztu_arr[:, 0]
            else:
                for _j, _name in enumerate(_ztu_names):
                    hourly_results[f"theta_ztu_{_name}"] = _theta_ztu_arr[:, _j]
        for _surface_col, _surface_values in _report_q_tr_surface_all.items():
            hourly_results[_surface_col] = np.asarray(_surface_values, dtype=float)
        _ve_stream_cols, _ve_stream_q_cols = _ventilation_stream_diag_to_columns(
            _report_ve_stream_diag_all
        )
        for _col_name, _col_arr in _ve_stream_cols.items():
            hourly_results[_col_name] = _col_arr

        # AHU per-component diagnostics - only populated when mechanical_supply
        # components are present. NOT added to the Sankey: AHU coil heat crosses
        # the zone boundary from the system side and must not double-count Q_HC.
        for _col_name, _col_arr in _ahu_coll_to_columns(_ahu_coll_all[act_slice]).items():
            hourly_results[_col_name] = _col_arr

        # separate H/C
        hourly_results["Q_H"] = 0.0
        hourly_results.loc[hourly_results["Q_HC"] > 0, "Q_H"] = hourly_results.loc[hourly_results["Q_HC"] > 0, "Q_HC"]

        hourly_results["Q_C"] = 0.0
        hourly_results.loc[hourly_results["Q_HC"] < 0, "Q_C"] = -hourly_results.loc[hourly_results["Q_HC"] < 0, "Q_HC"]
        hourly_results = _add_need_attribution_columns(
            hourly_results,
            surface_cols=list(_report_q_tr_surface_all.keys()),
            ve_cols=_ve_stream_q_cols,
        )
        if (
            external_heating_power_fn is not None
            or external_heating_power_causal_fn is not None
            or external_heating_power_series is not None
        ):
            hourly_results.loc[:, "Q_H_AHU_used"] = Phi_H_AHU_act[act_slice]

        # EN ISO 52016-1 6.5.14 latent balance, same columns as the standard engine
        _rh_c = _series_to_float_array(sim_df, "RH", default=np.nan)
        _single_zone_latent_balance(
            hourly_results, building_object, kwargs,
            _rh_c[act_slice] if len(_rh_c) >= Tstepn else np.full(len(hourly_results), np.nan),
            np.asarray(_report_q_internal_gains_all, dtype=float),
            ahu_mst=_ahu_mst, act_slice=act_slice)

        dt_h_annual = _infer_timestep_hours_from_index(hourly_results.index, default=1.0)
        Q_H_annual = _integrate_power_series_to_energy_wh(hourly_results["Q_H"], default_dt_h=dt_h_annual)
        Q_C_annual = _integrate_power_series_to_energy_wh(hourly_results["Q_C"], default_dt_h=dt_h_annual)
        Q_latent_annual = _integrate_power_series_to_energy_wh(hourly_results["Q_latent_W"], default_dt_h=dt_h_annual)
        A_use = float(building_object['building']['net_floor_area'])

        annual_results_dic = {
            "Q_H_annual": Q_H_annual,
            "Q_C_annual": Q_C_annual,
            "Q_H_annual_per_sqm": Q_H_annual / A_use if A_use > 0 else 0.0,
            "Q_C_annual_per_sqm": Q_C_annual / A_use if A_use > 0 else 0.0,
            "Q_H_annual_kWh": Q_H_annual / 1000.0,
            "Q_C_annual_kWh": Q_C_annual / 1000.0,
            "Q_latent_annual_Wh": Q_latent_annual,
            "Q_latent_annual_kWh": Q_latent_annual / 1000.0,
            "Q_H_annual_kWh_per_sqm": (Q_H_annual / 1000.0 / A_use) if A_use > 0 else 0.0,
            "Q_C_annual_kWh_per_sqm": (Q_C_annual / 1000.0 / A_use) if A_use > 0 else 0.0,
            "Q_latent_annual_kWh_per_sqm": (Q_latent_annual / 1000.0 / A_use) if A_use > 0 else 0.0,
            "time_step_h": dt_h_annual,
        }
        _add_annual_balance_columns(hourly_results, annual_results_dic, A_use, dt_h_annual)
        annual_results_df = pd.DataFrame([annual_results_dic])

        # Sankey
        if sankey_graph:
            fig = plot_sankey_building(sankey_data)
            fig.show()

        return hourly_results, annual_results_df, sankey_data
