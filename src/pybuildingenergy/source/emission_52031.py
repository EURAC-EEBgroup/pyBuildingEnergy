"""Space emission losses according to ISO 52031:2020 (optional method).

ISO 52031:2020 is the international version of the EN 15316-2 emission method.  It keeps
only the *equivalent internal temperature* method (6.4.2) and allows it for hourly, monthly
and yearly intervals.  The default emission calculation of the library remains
EN 15316-2:2017 (``emission_15316_2.EmissionSystemCalculator``, hourly path with the need
recalculated at the modified set point).  This module is used only when the user selects it
with ``{"method": "iso_52031"}`` in the emission configuration.

Implemented
-----------
* Formula (1): Delta_theta_im = Delta_theta_im,emt + Delta_theta_im,ctr.
* Formulae (2)-(7): equivalent internal temperature and total temperature variation
  Delta_theta_int,inc = str + ctr + emb + rad + im + hydr + roomaut.
* Formula (8): stratification for room heights >= 4 m from the air temperature gradient
  (Table B.8).
* Formula (9): radiation effect of radiant luminous / tube heaters (RF, Table B.9) for
  room heights >= 4 m.
* Formula (10)-(12): additional emission loss Q_em,ls = Q_em,out * Dtheta / (theta_inc -
  theta_e,comb), with theta_e,comb = theta_e,avg (heating) or theta_e,avg + Dtheta_e,sol
  (cooling).
* Formulae (13)-(15): annual sums and expenditure factor.
* Formulae (16)-(17): fan auxiliary energy; Formula (18): auxiliary energy of directly
  heated generators in large indoor spaces (Table B.14).
* Annex B default values: Tables B.1-B.8, B.10, B.11, B.12-B.15, B.17.

Choices and interpretations (stated, not hidden)
------------------------------------------------
* Cooling sign convention (``cooling_sign_convention``).  Table B.11 gives the cooling
  losses as negative temperature variations (e.g. Dtheta_ctr = -2.5 K), while Formula (3)
  is printed as theta_C,int,inc = theta_C,int,ini - Delta_theta_int,inc.  The two readings
  give different equivalent temperatures and therefore different denominators in
  Formula (10), hence different losses:

  - ``"physical"`` (default): the equivalent cooling temperature is *lower* than the set
    point, theta_C,int,inc = theta_C,int,ini + Delta_theta with Delta_theta <= 0 for the
    losses of Table B.11 (i.e. Formula (3) with Delta_theta read as a magnitude), as in the
    EN 15316-2 module (``equivalent_cooling_setpoint_C = setpoint + Delta``).  The terms
    that *reduce* the loss (intermittent operation, room automation), printed with the
    heating sign (-0.3 K, -0.5 K ...), enter the cooling sum with the opposite sign;
    Delta_theta_hydr (Table B.1, positive) enters as a loss.
  - ``"literal"``: the printed text unchanged: Formula (4) with the printed values of
    Annex B and Formula (3) with the minus sign.  With the negative values of Table B.11
    this raises the equivalent temperature above the set point and gives a larger loss;
    taken literally, a better control also increases the cooling loss.
* A negative total variation (e.g. good control plus room automation) would give a
  negative loss; Q_em,ls is limited to >= 0 (Table 2: validity 0...inf) and the unclipped
  Delta_theta is reported.
* Hours where theta_inc - theta_e,comb has the wrong sign (heating need with the outdoor
  air warmer than the room, or the reverse in cooling) give no loss: Formula (10) is not
  defined there.
* Q_em,out is the need delivered by the emitter.  With ``nominal_power_kW`` the part above
  P_n * t is reported as backup / unmet energy, as in the EN 15316-2 module.

Not implemented: product-specific values of Annex C (they can be passed as explicit
temperature variations), the Delta_theta_rad formulae for radiant panels (national annexes).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

_KWH_EPS = 1e-12

METHOD_NAMES = {"iso_52031", "iso52031", "iso 52031", "iso_52031_2020"}

# --------------------------------------------------------------------------- Annex B
# Table B.1 - hydronic balancing [K]
HYDRONIC_BALANCING_ONE_PIPE = {
    "none": 0.7,
    "static_per_circuit": 0.4,
    "dynamic_per_circuit": 0.3,
    "dynamic_per_circuit_return_temperature": 0.2,
    "dynamic_per_circuit_supply_return_difference": 0.1,
}
# two-pipe: (n <= 10, n > 10), n = number of emitters
HYDRONIC_BALANCING_TWO_PIPE = {
    "none": (0.6, 0.6),
    "static_per_emitter": (0.3, 0.4),
    "static_per_emitter_group_valve": (0.2, 0.3),
    "static_per_emitter_dynamic_group": (0.1, 0.2),
    "dynamic_per_emitter": (0.0, 0.0),
}

# Tables B.2 / B.3 / B.7 (heating) - control variation (Dtheta_ctr,1 not certified,
# Dtheta_ctr,2 certified) [K]
CONTROL_HEATING = {
    "unregulated": (2.5, 2.5),
    "master_room": (2.0, 1.8),            # also one-pipe heating
    "room_temperature_control": (1.8, 1.6),  # electromechanical / electronic, 2-step
    "p_before_1988": (1.4, 1.4),
    "p": (1.2, 0.7),
    "pi": (1.2, 0.7),
    "pi_optimised": (0.9, 0.5),
}
# Table B.7 (large indoor spaces) uses a "two-step controller" row equal to B.2 row 3
CONTROL_HEATING["two_step"] = CONTROL_HEATING["room_temperature_control"]
# Table B.11 (cooling): same magnitudes, negative
CONTROL_COOLING = {k: (-a, -b) for k, (a, b) in CONTROL_HEATING.items()}

# Table B.2 - radiators: Dtheta_str,1 over-temperature (reference theta_i = 20 C)
RADIATOR_OVERTEMPERATURE_TWO_PIPE = {60.0: 1.2, 42.5: 0.7, 30.0: 0.5, 20.0: 0.4}
RADIATOR_OVERTEMPERATURE_ONE_PIPE = {60.0: 1.6, 42.5: 1.2}
RADIATOR_STR1_MECHANICAL_VENTILATION = 0.2
RADIATOR_STR1_FAN_ASSISTED = 0.0
# Table B.2 - Dtheta_str,2 specific heat losses via external components, and Dtheta_emb
RADIATOR_LOCATION = {
    "internal_wall": (1.3, 0.0),
    "external_wall_glass": (1.7, 0.0),            # glass surface without radiation protection
    "external_wall_glass_protected": (1.2, 0.0),  # glass surface with radiation protection
    "external_wall": (0.3, 0.0),
}

# Table B.3 - component integrated heating surfaces: (Dtheta_str, Dtheta_emb,1)
EMBEDDED_SYSTEM = {
    "floor_screed": (0.0, 0.7),
    "floor_dry": (0.0, 0.4),
    "floor_low_cover": (0.0, 0.2),
    "wall": (0.4, 0.7),
    "ceiling": (0.7, 0.7),
}
# Table B.3 - Dtheta_emb,2 specific heat losses via laying surfaces
EMBEDDED_LAYING_INSULATION = {
    "none": 1.4,       # without minimum insulation according to EN 1264-2
    "minimum": 0.5,    # with minimum insulation according to EN 1264-2
    "double": 0.1,     # 100 % better insulation than required by EN 1264-2
}
# Table B.4 - thermally activated building systems, overall Dtheta [K]
TABS_CONTROL = {"constant_supply": 3.0, "central_supply": 2.7}

# Table B.5 - electrical heating and air heating, overall Dtheta [K]: (external, internal wall region)
ELECTRIC_SYSTEM = {
    "air_zone_p": (1.2, 1.6),
    "air_master_pilot_p": (1.1, 1.5),
    "direct_p": (1.1, 1.5),                 # e-direct heating P or air single-room P
    "direct_pi_optimised": (0.7, 1.1),
    "storage_unregulated": (2.7, 3.1),
    "storage_p_external_charging": (1.5, 1.9),
    "storage_pid_external_charging": (1.1, 1.5),
    "ventilation_supply_below_room": (0.0, 0.0),
}
# Table B.6 - air heating (ventilation systems), overall Dtheta [K]: (low, high quality of control)
VENTILATION_AIR_HEATING = {
    "room_temperature": (1.8, 1.3),
    "additional_heater_cascade": (1.2, 1.0),
    "additional_heater_exhaust": (1.9, 1.5),
    "recirculation_room_temperature": (1.1, 0.7),
}

# Tables B.7-B.8, footnotes c and d: Dtheta_str [K] of the low temperature warm air
# units for ceiling heights above 6 m (their gradient is valid only up to 6 m)
LOW_TEMPERATURE_ABOVE_6M = {"warm_air_wall_low_temperature": 2.93,
                            "warm_air_ceiling_low_temperature": 1.76}

# Table B.8 - air temperature gradient theta'_str [K/m] for rooms >= 4 m, and
# Table B.7 - Dtheta_emb for the same emitters
LARGE_SPACE_EMITTER = {
    "warm_air_wall": (1.0, 0.0),
    "warm_air_wall_low_temperature": (0.35, 0.0),
    "warm_air_ceiling": (0.60, 0.0),
    "warm_air_ceiling_low_temperature": (0.35, 0.0),
    "warm_air_recirculation_two_step": (0.35, 0.0),
    "warm_air_recirculation_pi": (0.25, 0.0),
    "radiant_tube_standard": (0.2, 0.0),
    "radiant_tube_improved": (0.2, 0.0),
    "luminous_standard": (0.2, 0.0),
    "luminous_improved": (0.2, 0.0),
    "radiant_panel_standard": (0.4, 0.5),
    "radiant_panel_improved": (0.3, 0.3),
    "radiant_panel_improved_distance": (0.3, 0.0),
    "floor_uninsulated_cover_le_10cm": (0.1, 1.4),
    "floor_uninsulated_cover_gt_10cm": (0.1, 1.9),
    "floor_insulated_cover_le_10cm": (0.1, 0.5),
    "floor_insulated_cover_gt_10cm": (0.1, 1.0),
    "floor_decoupled": (0.1, 0.0),
}
# Table B.9 - standard radiant factors
RADIANT_FACTOR = {
    "radiant_tube_standard": 0.55,
    "radiant_tube_improved": 0.69,
    "luminous_standard": 0.55,
    "luminous_improved": 0.69,
}

# Table B.10 - room heaters fired by solid fuel
SOLID_FUEL_STRATIFICATION = {1: 0.9, 2: 1.4}
SOLID_FUEL_CONTROL = {"manual": (2.5, 2.5), "room_thermostat": (2.0, 2.0)}

# Table B.11 - water-based cooling systems: (Dtheta_str, Dtheta_emb)
COOLING_SYSTEM = {
    "floor_cooling": (-0.7, -0.7),
    "wall_cooling": (-0.4, -0.7),
    "ceiling_cooling": (0.0, -0.2),
    "fan_coil_ceiling": (0.0, 0.0),
    "fan_coil_external_wall": (-0.4, 0.0),
}
SOLAR_INTERNAL_GAINS = {"average": 8.0, "high": 12.0}  # Dtheta_e,sol [K]

# Room automation (B.2-B.4, B.9) [K]
ROOM_AUTOMATION = {
    "none": 0.0,
    "stand_alone": -0.5,
    "self_adaptive": -1.0,     # stand alone with self-adaption start/stop
    "networked": -1.2,         # networked with self-adaption and interaction
}

# Intermittent operation defaults per emitter family: (Dtheta_im,emt, Dtheta_im,ctr) [K]
INTERMITTENT = {
    "radiator": (-0.3, 0.0),
    "embedded": (-0.2, 0.0),
    "tabs": (-0.2, 0.0),
    "air_heating": (0.0, 0.0),
    "electric": (-0.3, 0.0),
    "ventilation_air_heating": (0.0, 0.0),
    "large_space": (0.0, 0.0),
    "solid_fuel_stove": (0.0, 0.0),
    "cooling": (0.0, -0.3),
}

# Table B.17 - convective fraction f_em,conv
CONVECTIVE_FRACTION = {
    "radiator": 0.70,
    "floor_screed": 0.50, "floor_dry": 0.50, "floor_low_cover": 0.50,
    "wall": 0.35, "ceiling": 0.20, "tabs": 0.20,
    "air_heating": 0.95, "ventilation_air_heating": 0.95, "electric": 0.95,
    "solid_fuel_stove": 0.50, "large_space": 0.50,
    "floor_cooling": 0.20, "wall_cooling": 0.35, "ceiling_cooling": 0.50,
    "fan_coil_ceiling": 0.95, "fan_coil_external_wall": 0.95, "chilled_beams": 0.80,
}

# Tables B.12-B.14 - auxiliary powers [W]
CONTROL_ACTUATOR_POWER_W = {"motor": 0.1, "electro_thermal": 1.0, "electromagnetic": 1.0}
FAN_POWER_W = {"fan_coil": 10.0, "electric_fan_coil": 10.0, "storage_dynamic": 12.0}
DIRECT_HEATING_AUX_POWER_W = {
    "luminous": 25.0,
    "radiant_tube_le_50kW": 80.0,
    "radiant_tube_gt_50kW": 100.0,
}
DIRECT_HEATING_AUX_FACTOR = {   # P = factor * Phi_HL [W]
    "warm_air_atmospheric": 0.014,
    "warm_air_fan_burner": 0.022,
}

# emitters whose fan power defaults to Table B.13 when fan_power_W is not given
_FAN_TYPE_BY_EMITTER = {"fan_coil_ceiling": "fan_coil", "fan_coil_external_wall": "fan_coil"}


def _default_fan_power_W(emitter: str, cfg: dict[str, Any]) -> float:
    """P_fan: ``fan_power_W`` (product data) or Table B.13 from ``fan_type`` / the emitter."""

    if cfg.get("fan_power_W") is not None:
        return max(float(cfg["fan_power_W"]), 0.0)
    fan_type = cfg.get("fan_type", _FAN_TYPE_BY_EMITTER.get(emitter))
    if fan_type is None:
        return 0.0
    return float(_lookup(FAN_POWER_W, fan_type, "fan_type"))


def _default_control_power_W(cfg: dict[str, Any]) -> float:
    """P_ctr per actuator: ``control_power_W`` or Table B.12 from ``actuator_type``."""

    if cfg.get("control_power_W") is not None:
        return max(float(cfg["control_power_W"]), 0.0)
    if cfg.get("actuator_type") is None:
        return 0.0
    return float(_lookup(CONTROL_ACTUATOR_POWER_W, cfg["actuator_type"], "actuator_type"))


_HEATING_EMITTERS = {
    "radiator", "floor_screed", "floor_dry", "floor_low_cover", "wall", "ceiling", "tabs",
    "air_heating", "electric", "ventilation_air_heating", "large_space", "solid_fuel_stove",
}
_COOLING_EMITTERS = set(COOLING_SYSTEM)


def is_iso_52031(method: Any) -> bool:
    """True when ``method`` selects ISO 52031 (case and separators ignored)."""

    return str(method or "").strip().lower().replace("-", "_") in METHOD_NAMES


def stratification_high_room_K(gradient_K_m: float, room_height_m: float) -> float:
    """Formula (8): Dtheta_str = 10 * theta'_str / a * (0.5 h_R - b), a = 16 K, b = 1.1 m."""

    return 10.0 * float(gradient_K_m) / 16.0 * (0.5 * float(room_height_m) - 1.1)


def radiation_high_room_K(radiant_factor: float, specific_power_W_m2: float, room_height_m: float) -> float:
    """Formula (9): Dtheta_rad of radiant luminous / tube heaters, rooms >= 4 m."""

    rf = float(radiant_factor)
    ph = float(specific_power_W_m2)
    hr = float(room_height_m)
    if ph <= 0 or hr <= 0:
        raise ValueError("specific_heat_power_W_m2 and room_height_m must be > 0 for Formula (9)")
    return 10.0 * (0.36 / (rf + 0.2) + 0.354 * (70.0 / ph) ** 0.12 * (10.0 / hr) ** 0.15 - 0.9)


def _nearest(table: dict[float, float], value: float, label: str) -> float:
    keys = sorted(table)
    v = float(value)
    if v <= keys[0]:
        return table[keys[0]]
    if v >= keys[-1]:
        return table[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= v <= hi:
            return table[lo] + (table[hi] - table[lo]) * (v - lo) / (hi - lo)
    raise ValueError(f"{label}: cannot interpolate {value!r}")  # pragma: no cover


def _lookup(table: dict, key: Any, label: str):
    k = str(key).strip().lower()
    if k not in table:
        raise ValueError(f"ISO 52031 {label}: unknown value {key!r}; expected one of {sorted(table)}")
    return table[k]


def resolve_temperature_variations(service: str, cfg: dict[str, Any]) -> dict[str, float]:
    """Return the temperature variations [K] of Formula (4) for one service.

    Explicit values in ``cfg`` (``stratification_K``, ``control_K``, ``embedded_K``,
    ``radiation_K``, ``intermittent_emitter_K``, ``intermittent_control_K``,
    ``hydraulic_balancing_K``, ``room_automation_K``) take precedence over the Annex B
    defaults selected with ``emitter``, ``control`` and the other descriptive keys.
    """

    heating = service == "H"
    cfg = dict(cfg or {})
    emitter = str(cfg.get("emitter", "radiator" if heating else "fan_coil_ceiling")).strip().lower()
    if heating and emitter not in _HEATING_EMITTERS:
        raise ValueError(f"ISO 52031 heating emitter {emitter!r}; expected one of {sorted(_HEATING_EMITTERS)}")
    if not heating and emitter not in _COOLING_EMITTERS:
        raise ValueError(f"ISO 52031 cooling emitter {emitter!r}; expected one of {sorted(_COOLING_EMITTERS)}")
    certified = bool(cfg.get("certified_control", False))
    ctrl_idx = 1 if certified else 0
    control = cfg.get("control", "p" if heating else "p")

    comp = dict(str=0.0, ctr=0.0, emb=0.0, rad=0.0, im_emt=0.0, im_ctr=0.0, hydr=0.0, roomaut=0.0)
    room_height = cfg.get("room_height_m")
    high_room = room_height is not None and float(room_height) >= 4.0

    if not heating:
        comp["str"], comp["emb"] = _lookup(COOLING_SYSTEM, emitter, "cooling emitter")
        comp["ctr"] = _lookup(CONTROL_COOLING, control, "control")[ctrl_idx]
        comp["im_emt"], comp["im_ctr"] = INTERMITTENT["cooling"]
    elif emitter == "radiator":
        if bool(cfg.get("fan_assisted", False)):
            str1 = RADIATOR_STR1_FAN_ASSISTED
        elif bool(cfg.get("mechanical_ventilation", False)):
            str1 = RADIATOR_STR1_MECHANICAL_VENTILATION
        else:
            table = (RADIATOR_OVERTEMPERATURE_ONE_PIPE
                     if bool(cfg.get("one_pipe_not_renovated", False))
                     else RADIATOR_OVERTEMPERATURE_TWO_PIPE)
            str1 = _nearest(table, float(cfg.get("over_temperature_K", 30.0)), "over_temperature_K")
        str2, emb = _lookup(RADIATOR_LOCATION, cfg.get("radiator_location", "external_wall"), "radiator_location")
        comp["str"] = (str1 + str2) / 2.0                         # (B.1)
        comp["emb"] = emb
        comp["ctr"] = _lookup(CONTROL_HEATING, control, "control")[ctrl_idx]
        comp["im_emt"], comp["im_ctr"] = INTERMITTENT["radiator"]
    elif emitter in EMBEDDED_SYSTEM:
        str_, emb1 = EMBEDDED_SYSTEM[emitter]
        if bool(cfg.get("mechanical_ventilation", False)):
            str_ = 0.0
        emb2 = _lookup(EMBEDDED_LAYING_INSULATION, cfg.get("laying_insulation", "minimum"), "laying_insulation")
        comp["str"] = str_
        comp["emb"] = (emb1 + emb2) / 2.0                         # (B.2)
        comp["ctr"] = _lookup(CONTROL_HEATING, control, "control")[ctrl_idx]
        comp["im_emt"], comp["im_ctr"] = INTERMITTENT["embedded"]
    elif emitter == "tabs":
        comp["ctr"] = _lookup(TABS_CONTROL, cfg.get("tabs_control", "central_supply"), "tabs_control")
        comp["im_emt"], comp["im_ctr"] = INTERMITTENT["tabs"]
    elif emitter == "air_heating":                                # B.4 (mixing case)
        comp["ctr"] = _lookup(CONTROL_HEATING, control, "control")[ctrl_idx]
        comp["im_emt"], comp["im_ctr"] = INTERMITTENT["air_heating"]
    elif emitter == "electric":                                   # Table B.5
        external, internal = _lookup(ELECTRIC_SYSTEM, cfg.get("electric_system", "direct_p"), "electric_system")
        comp["ctr"] = internal if str(cfg.get("wall_region", "external")).lower() == "internal" else external
        comp["im_emt"], comp["im_ctr"] = INTERMITTENT["electric"]
    elif emitter == "ventilation_air_heating":                    # Table B.6
        low, high = _lookup(VENTILATION_AIR_HEATING, cfg.get("ventilation_system", "room_temperature"), "ventilation_system")
        comp["ctr"] = high if str(cfg.get("control_quality", "low")).lower() == "high" else low
    elif emitter == "large_space":                                # Tables B.7-B.9, (8)-(9)
        if not high_room:
            raise ValueError("ISO 52031 emitter 'large_space' needs room_height_m >= 4")
        key = cfg.get("large_space_emitter", "warm_air_wall")
        gradient, emb = _lookup(LARGE_SPACE_EMITTER, key, "large_space_emitter")
        key_n = str(key).strip().lower()
        if key_n in LOW_TEMPERATURE_ABOVE_6M and float(room_height) > 6.0:
            # Tables B.7-B.8, footnotes c and d: the low temperature gradient is valid only
            # up to 6 m ceiling height; above it the fixed Dtheta_str of the footnote applies
            comp["str"] = LOW_TEMPERATURE_ABOVE_6M[key_n]
        else:
            comp["str"] = stratification_high_room_K(gradient, float(room_height))
        comp["emb"] = emb
        comp["ctr"] = _lookup(CONTROL_HEATING, control, "control")[ctrl_idx]
        key_l = str(key).lower()
        if key_l in RADIANT_FACTOR:
            rf = float(cfg.get("radiant_factor", RADIANT_FACTOR[key_l]))
            ph = cfg.get("specific_heat_power_W_m2")
            if ph is None:
                raise ValueError(
                    "ISO 52031 Formula (9) for radiant tube / luminous heaters needs "
                    "specific_heat_power_W_m2 (product value)")
            comp["rad"] = radiation_high_room_K(rf, float(ph), float(room_height))
    elif emitter == "solid_fuel_stove":                           # Table B.10
        floors = int(cfg.get("floors", 1))
        if floors not in SOLID_FUEL_STRATIFICATION:
            raise ValueError(f"ISO 52031 floors: unknown value {floors!r}; expected one of "
                             f"{sorted(SOLID_FUEL_STRATIFICATION)}")
        comp["str"] = SOLID_FUEL_STRATIFICATION[floors]
        comp["ctr"] = _lookup(SOLID_FUEL_CONTROL, cfg.get("stove_control", "room_thermostat"), "stove_control")[ctrl_idx]

    # Table B.1 - hydronic balancing (water-based systems only)
    hb = cfg.get("hydronic_balancing")
    if hb is not None:
        if str(cfg.get("pipe_system", "two_pipe")).lower() == "one_pipe":
            comp["hydr"] = _lookup(HYDRONIC_BALANCING_ONE_PIPE, hb, "hydronic_balancing")
        else:
            small, large = _lookup(HYDRONIC_BALANCING_TWO_PIPE, hb, "hydronic_balancing")
            comp["hydr"] = small if int(cfg.get("n_emitters", 10)) <= 10 else large
    comp["roomaut"] = _lookup(ROOM_AUTOMATION, cfg.get("room_automation", "none"), "room_automation")

    # explicit values (product data, Annex C) override the defaults
    explicit = {
        "str": "stratification_K", "ctr": "control_K", "emb": "embedded_K", "rad": "radiation_K",
        "im_emt": "intermittent_emitter_K", "im_ctr": "intermittent_control_K",
        "hydr": "hydraulic_balancing_K", "roomaut": "room_automation_K",
    }
    for key, name in explicit.items():
        if cfg.get(name) is not None:
            comp[key] = float(cfg[name])
    if heating and high_room and cfg.get("stratification_K") is None and cfg.get("air_temperature_gradient_K_m") is not None:
        comp["str"] = stratification_high_room_K(float(cfg["air_temperature_gradient_K_m"]), float(room_height))

    for key, value in comp.items():
        if not np.isfinite(value):
            raise ValueError(f"ISO 52031 {service}: temperature variation {key} is not finite")
    return comp


def total_variation_K(service: str, comp: dict[str, float], cooling_sign_convention: str = "physical") -> float:
    """Formula (4) (= (5)-(7)) with the sign convention described in the module docstring."""

    if service == "H" or str(cooling_sign_convention).lower() == "literal":
        hydr = comp["hydr"] if service == "H" else -abs(comp["hydr"])
        return (comp["str"] + comp["ctr"] + comp["emb"] + comp["rad"]
                + comp["im_emt"] + comp["im_ctr"] + hydr + comp["roomaut"])
    # cooling, physical reading: losses negative, reductions positive
    losses = comp["str"] + comp["ctr"] + comp["emb"] + comp["rad"] - abs(comp["hydr"])
    reductions = abs(comp["im_emt"]) + abs(comp["im_ctr"]) + abs(comp["roomaut"])
    return losses + reductions


class Emission52031Calculator:
    """ISO 52031:2020 emission calculator with the interface of the EN 15316-2 one.

    Configuration (``heating`` / ``cooling`` blocks)::

        {"method": "iso_52031",
         "heating": {"emitter": "radiator", "control": "pi", "certified_control": False,
                     "over_temperature_K": 30, "radiator_location": "external_wall",
                     "hydronic_balancing": "static_per_emitter", "n_emitters": 8,
                     "room_automation": "none", "nominal_power_kW": 8.0,
                     "fan_power_W": 0, "fan_count": 0},
         "cooling": {"emitter": "ceiling_cooling", "control": "pi",
                     "solar_internal_gains": "average"}}

    Input columns as for ``EmissionSystemCalculator`` (``T_ext``, ``T_op`` or
    ``T_H_int_ini_C`` / ``T_C_int_ini_C``, ``Q_H_kWh``/``Q_C_kWh`` or ``Q_HC`` ...).
    ``Q_*_em_out_inc_kWh`` is not used: ISO 52031 does not recalculate the need.
    """

    method = "iso_52031"
    requires_recalculated_need = False

    def __init__(self, input_data: dict[str, Any] | None = None):
        from .emission_15316_2 import EmissionSystemCalculator  # lazy: shared input handling

        self.input_data: dict[str, Any] = dict(input_data or {})
        self.cooling_sign_convention = str(self.input_data.get("cooling_sign_convention", "physical")).lower()
        if self.cooling_sign_convention not in {"physical", "literal"}:
            raise ValueError("cooling_sign_convention must be 'physical' or 'literal'")
        # reuse the EN 15316-2 input preparation (aliases, units, time step)
        base_cfg = {k: v for k, v in self.input_data.items() if k not in {"heating", "cooling", "method"}}
        self._base = EmissionSystemCalculator(base_cfg)
        self.default_time_step_h = self._base.default_time_step_h
        self.services = {
            "H": self._service_options("H", self.input_data.get("heating", {})),
            "C": self._service_options("C", self.input_data.get("cooling", {})),
        }

    # ----------------------------------------------------------------- options
    def _service_options(self, service: str, data: dict[str, Any]) -> dict[str, Any]:
        cfg = dict(data or {})
        comp = resolve_temperature_variations(service, cfg)
        delta = total_variation_K(service, comp, self.cooling_sign_convention)
        emitter = str(cfg.get("emitter", "radiator" if service == "H" else "fan_coil_ceiling")).lower()
        if service == "C":
            if cfg.get("delta_theta_e_sol_K") is not None:
                e_sol = float(cfg["delta_theta_e_sol_K"])
            else:
                e_sol = _lookup(SOLAR_INTERNAL_GAINS, cfg.get("solar_internal_gains", "average"), "solar_internal_gains")
        else:
            e_sol = 0.0
        p_dir = cfg.get("direct_heating_aux_power_W")
        if p_dir is None and cfg.get("direct_heating_unit") is not None:
            unit = str(cfg["direct_heating_unit"]).lower()
            if unit in DIRECT_HEATING_AUX_POWER_W:
                p_dir = DIRECT_HEATING_AUX_POWER_W[unit]
            else:
                factor = _lookup(DIRECT_HEATING_AUX_FACTOR, unit, "direct_heating_unit")
                if cfg.get("design_heat_load_W") is None:
                    raise ValueError("ISO 52031 Table B.14: design_heat_load_W (Phi_HL, EN 12831) is required")
                p_dir = factor * float(cfg["design_heat_load_W"])
        nominal = float(cfg.get("nominal_power_kW", np.inf))
        if np.isnan(nominal) or nominal < 0:
            raise ValueError(f"ISO 52031 {service}: nominal_power_kW must be >= 0")
        return {
            "emitter": emitter,
            "components_K": comp,
            "temperature_increase_K": float(delta),
            "delta_theta_e_sol_K": float(e_sol),
            "nominal_power_kW": nominal,
            "backup_available": bool(cfg.get("backup_available", False)),
            "fan_power_W": _default_fan_power_W(emitter, cfg),
            "fan_count": max(float(cfg.get("fan_count", cfg.get("n_fans", 0.0))), 0.0),
            "control_power_W": _default_control_power_W(cfg),
            "control_count": max(float(cfg.get("control_count", cfg.get("n_controls", 0.0))), 0.0),
            "direct_heating_aux_power_W": max(float(p_dir or 0.0), 0.0),
            "direct_heating_units": max(float(cfg.get("direct_heating_units", 1.0 if p_dir else 0.0)), 0.0),
            "convective_fraction": float(np.clip(float(cfg.get(
                "convective_fraction", CONVECTIVE_FRACTION.get(emitter, 0.7))), 0.0, 1.0)),
        }

    # ------------------------------------------------------------ public API
    def temperature_increase_K(self, service: str) -> float:
        return float(self.services[self._base._service_key(service)]["temperature_increase_K"])

    def equivalent_heating_setpoint_C(self, setpoint_C: float) -> float:
        return float(setpoint_C) + self.temperature_increase_K("H")          # Formula (2)

    def equivalent_cooling_setpoint_C(self, setpoint_C: float) -> float:
        # (3): "physical" reads Delta as signed (<= 0 for losses), "literal" as printed (minus)
        sign = -1.0 if self.cooling_sign_convention == "literal" else 1.0
        return float(setpoint_C) + sign * self.temperature_increase_K("C")

    def run_timeseries(self, data: pd.DataFrame):
        from .emission_15316_2 import EmissionSimulationResult

        prepared = self._base._prepare_timeseries(data)
        results = pd.concat(
            [prepared, self._simulate_service(prepared, "H"), self._simulate_service(prepared, "C")],
            axis=1,
        )
        return EmissionSimulationResult(timeseries=results, summary=self._summarize(results),
                                        inputs=dict(self.input_data))

    # ----------------------------------------------------------- calculation
    def _simulate_service(self, prepared: pd.DataFrame, service: str) -> pd.DataFrame:
        opts = self.services[service]
        p = service
        heating = service == "H"
        hours = prepared["hours"].astype(float)
        q_need = prepared[f"Q_{p}_em_out_kWh"].astype(float)
        theta_ini = prepared[f"T_{p}_int_ini_C"].astype(float)
        delta = float(opts["temperature_increase_K"])
        if heating or self.cooling_sign_convention != "literal":
            theta_inc = theta_ini + delta                                      # (2); (3) physical
        else:
            theta_inc = theta_ini - delta                                      # (3) as printed
        e_comb = prepared["T_ext_C"].astype(float) + (0.0 if heating else opts["delta_theta_e_sol_K"])  # (11)/(12)

        nominal = float(opts["nominal_power_kW"])
        q_out = q_need.copy()
        if np.isfinite(nominal):
            q_out = np.minimum(q_need, nominal * hours)
        deficit = (q_need - q_out).clip(lower=0.0)
        backup = bool(opts["backup_available"])
        q_back = deficit if backup else deficit * 0.0
        q_unmet = deficit * 0.0 if backup else deficit
        if not backup and nominal > 0 and bool((deficit > 0.05 * q_need).where(q_need > _KWH_EPS, False).any()):
            warnings.warn(f"ISO 52031 {service}: emitter undersized in "
                          f"{int((deficit > 0.05 * q_need).sum())} step(s), no backup declared.",
                          RuntimeWarning, stacklevel=2)

        denom = theta_inc - e_comb
        valid = (denom > _KWH_EPS) if heating else (denom < -_KWH_EPS)
        ratio = (delta / denom).where(valid, 0.0)
        q_ls = (q_out * ratio).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(lower=0.0)   # (10)
        q_in = q_out + q_ls

        if "t_h_rl" in prepared.columns:
            op_h = prepared["t_h_rl"].astype(float).clip(upper=hours)
        elif np.isfinite(nominal) and nominal > 0:
            op_h = hours * (q_out / (nominal * hours).replace(0.0, np.nan)).clip(0.0, 1.0).fillna(0.0)
        else:
            op_h = hours
        op_h = op_h.where(q_out > _KWH_EPS, 0.0)
        w_fan = opts["fan_count"] * opts["fan_power_W"] * op_h / 1000.0                     # (17)
        w_ctrl = opts["control_count"] * opts["control_power_W"] * op_h / 1000.0           # Table 3 / B.12
        w_direct = opts["direct_heating_units"] * opts["direct_heating_aux_power_W"] * op_h / 1000.0  # (18)

        out = pd.DataFrame(index=prepared.index)
        out[f"theta_{p}_int_inc_delta_K"] = delta
        out[f"theta_{p}_int_inc_C"] = theta_inc
        out[f"theta_{p}_e_comb_C"] = e_comb
        out[f"Q_{p}_em_out_inc_kWh"] = q_out          # same column as EN 15316-2: emitter output
        out[f"Q_{p}_em_temp_effect_kWh"] = q_ls
        out[f"Q_{p}_emb_ls_kWh"] = 0.0                # embedded effect is inside Delta_theta (Formula 4)
        out[f"Q_{p}_em_ls_kWh"] = q_ls
        out[f"Q_{p}_em_back_out_kWh"] = q_back
        out[f"Q_{p}_em_unmet_kWh"] = q_unmet
        out[f"Q_{p}_em_in_kWh"] = q_in
        out[f"W_{p}_em_fan_aux_kWh"] = w_fan + w_direct
        out[f"W_{p}_em_control_aux_kWh"] = w_ctrl
        out[f"W_{p}_em_aux_kWh"] = w_fan + w_ctrl + w_direct
        out[f"f_{p}_em_conv"] = float(opts["convective_fraction"])
        return out

    def _summarize(self, results: pd.DataFrame) -> dict[str, float]:
        from .emission_15316_2 import _ratio, _weighted_mean

        def s(col: str) -> float:
            return float(results[col].sum()) if col in results else 0.0

        out: dict[str, float] = {}
        for p in ("H", "C"):
            q_out, q_ls = s(f"Q_{p}_em_out_inc_kWh"), s(f"Q_{p}_em_ls_kWh")
            out.update({
                f"Q{p}_em_out_kWh": s(f"Q_{p}_em_out_kWh"),
                f"Q{p}_em_out_inc_kWh": q_out,
                f"Q{p}_em_temp_effect_kWh": q_ls,
                f"Q{p}_emb_ls_kWh": 0.0,
                f"Q{p}_em_ls_kWh": q_ls,
                f"Q{p}_em_in_kWh": s(f"Q_{p}_em_in_kWh"),
                f"W{p}_em_aux_kWh": s(f"W_{p}_em_aux_kWh"),
                f"theta_{p}_int_inc_K": self.temperature_increase_K(p),
                f"theta_{p}_int_inc_mean_C": _weighted_mean(results[f"theta_{p}_int_inc_C"],
                                                            results[f"Q_{p}_em_out_kWh"] + _KWH_EPS),
                f"f{p}_em_conv": float(self.services[p]["convective_fraction"]),
                f"e_{p}_em_ls_an": _ratio(q_out + q_ls, q_out),                      # (15)
                f"Q{p}_em_back_out_kWh": s(f"Q_{p}_em_back_out_kWh"),
                f"Q{p}_em_unmet_kWh": s(f"Q_{p}_em_unmet_kWh"),
            })
            for k, v in self.services[p]["components_K"].items():
                out[f"dtheta_{p}_{k}_K"] = float(v)
        out["W_em_aux_kWh"] = out["WH_em_aux_kWh"] + out["WC_em_aux_kWh"]
        out["Q_em_ls_kWh"] = out["QH_em_ls_kWh"] + out["QC_em_ls_kWh"]
        return out
