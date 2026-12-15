"""Water-based distribution according to ISO 52032-1:2022 (optional method).

ISO 52032-1:2022 is the international version of EN 15316-3:2017.  Space heating, space
cooling and the pumps use the same formulae ((1), (3)-(7), (12)-(30) of ISO 52032-1 =
(1), (3)-(7), (17)-(35) of EN 15316-3), so the library calculator
``distribution_15316_3.DistributionSystemCalculator`` is used for both.  The default stays
EN 15316-3:2017; ``{"method": "iso_52032_1"}`` in the distribution configuration selects
the ISO rules where they differ, i.e. the domestic hot water (DHW) heat loss:

* 6.4.3.5: when DHW is drawn in the hour, all pipe sections S, V and A (stubs) are in
  operation; with the circulation running but no tapping, S and V are in operation and the
  stubs A are not; otherwise no section is in operation.
* 6.4.3.3: mean water temperature in operation: theta_W - Delta_theta_W / 2 (Formula 2)
  for the circulation loop, theta_W for the stubs.
* Formula (7) during operation, Formula (8) without operation with the average water
  temperature theta_W,avg, either from the cooling-down of the water after the last
  operation (Formula 9, needs the water volume of the section ``pipe_volume_m3``) or from
  the simplified Formula (10) theta_W,avg = 25 * Psi^-0.2.
* Formulae (3)-(6): Psi of a section from its geometry (``pipe_type`` and diameters,
  see :func:`psi_from_section`), used when ``linear_thermal_transmittance_W_mK`` is not
  given (both methods: the formulae are the same in EN 15316-3).
* Clause 7: ``DistributionSystemCalculator.quality_control_report`` lists, per service, the
  pipe lengths per section, losses, auxiliary energy, expenditure factor, mean part load
  and hydraulic balancing.
* There is no separate stub term (EN 15316-3 Formulae (8)-(9), ``stub_volume_m3``): the
  stubs are pipe sections (``circulating: false``).  EN 15316-3 Formulae (11)-(14) (pipe
  thermal mass) are replaced by Formula (9) (water only).

Formula (9) as printed has the exponent -Psi L (theta_avg,t-1 - theta_amb) / (c rho V) * t;
dimensionally the temperature difference cancels with the one of the stored heat, so the
decay used here is the exponential cooling of the water in the pipe,
theta(t) = theta_amb + (theta_0 - theta_amb) exp(-Psi L t / (1000 c_w rho_w V)) (t in h,
c_w in kWh/(kg K), Psi in W/(m K)), and Formula (8) is applied with the mean temperature over
the hour.  The chain restarts at the operating temperature after each operation.

This module also provides the Annex B correlations (Tables B.2-B.7, B.12-B.17) to build the
pipe sections and the pump design data from the building dimensions when the real network is
not known: :func:`default_distribution_config`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

_EPS = 1e-12
METHOD_NAMES = {"iso_52032_1", "iso52032_1", "iso_52032", "iso52032", "iso_52032_1_2022"}

# Table 9 - constants
WATER_SPECIFIC_HEAT_KWH_KGK = 1.163e-3
WATER_DENSITY_KG_M3 = 990.0

# Table B.7 - typical linear thermal transmittance [W/(m K)]: (V, S, A)
PSI_BY_AGE = {
    "from_1995": (0.2, 0.3, 0.3),
    "1980_1995": (0.3, 0.4, 0.4),
    "before_1980": (0.4, 0.4, 0.4),
    "non_insulated_le_200m2": (1.0, 1.0, 1.0),
    "non_insulated_200_500m2": (2.0, 2.0, 2.0),
    "non_insulated_gt_500m2": (3.0, 3.0, 3.0),
}
# Table B.7 - non-insulated pipes in external walls, section S: (total, usable = recoverable)
PSI_EXTERNAL_WALL = {
    "non_insulated_wall": (1.35, 0.80),
    "externally_insulated_wall": (1.00, 0.90),
    "low_u_wall": (0.75, 0.55),
}
# Table B.12 - pressure loss per length [kPa/m]
PRESSURE_LOSS_PER_M = {"standard": 0.10, "swaged_sockets": 0.15, "district": 0.20}
# Table B.13 - resistance ratio
RESISTANCE_RATIO = {"common": 0.3, "many_changes_of_direction": 0.4}
# Table B.14 - additional resistances [kPa]
ADDITIONAL_RESISTANCE_EMITTER = {"radiator": 2.0, "floor_heating": 4.5}
HEAT_METER_KPA = 10.0
# Table B.15 - hydraulic balance
HYDRAULIC_BALANCE_FACTOR = {True: 1.00, False: 1.15}
# Table B.16 - recoverable auxiliary energy
RECOVERABLE_AUX = {"insulated": 0.10, "not_insulated": 0.25, "dry_running": 1.00}
# Table B.17 - EEI standard value for heating circulators
EEI_DEFAULT = 0.23


def is_iso_52032_1(method: Any) -> bool:
    """True when ``method`` selects ISO 52032-1 (case and separators ignored)."""

    return str(method or "").strip().lower().replace("-", "_").replace(" ", "_") in METHOD_NAMES


def simplified_average_temperature_C(psi_W_mK: float) -> float:
    """Formula (10): theta_W,avg = 25 * Psi^-0.2 [degC]."""

    return 25.0 * float(psi_W_mK) ** -0.2


# ------------------------------------------------------------------ Psi, 6.4.3.4
def psi_insulated(d_inner_m: float, d_outer_m: float, lambda_insulation: float, h_a: float) -> float:
    """Formula (3): insulated pipe in air, Psi = pi / (ln(d_a/d_i)/(2 lambda_D) + 1/(h_a d_a))."""

    d_i, d_a = float(d_inner_m), float(d_outer_m)
    if not (0 < d_i < d_a) or lambda_insulation <= 0 or h_a <= 0:
        raise ValueError("Formula (3): need 0 < d_inner < d_outer, lambda_D > 0, h_a > 0")
    return math.pi / (math.log(d_a / d_i) / (2.0 * lambda_insulation) + 1.0 / (h_a * d_a))


def psi_embedded(d_inner_m: float, d_outer_m: float, lambda_insulation: float,
                 lambda_embedding: float, depth_m: float) -> float:
    """Formula (4): embedded pipe, Psi_em = pi / (0.5 (ln(d_a/d_i)/lambda_D + ln(4 z/d_a)/lambda_em))."""

    d_i, d_a, z = float(d_inner_m), float(d_outer_m), float(depth_m)
    if not (0 < d_i <= d_a) or lambda_embedding <= 0 or z <= d_a / 4.0:
        raise ValueError("Formula (4): need 0 < d_inner <= d_outer, lambda_em > 0, depth z > d_outer/4")
    ins = math.log(d_a / d_i) / float(lambda_insulation) if d_a > d_i else 0.0
    return math.pi / (0.5 * (ins + math.log(4.0 * z / d_a) / float(lambda_embedding)))


def psi_non_insulated(d_inner_m: float, d_outer_m: float, lambda_pipe: float | None, h_a: float) -> float:
    """Formula (5); with ``lambda_pipe=None`` the approximation of Formula (6), Psi = h_a pi d_a."""

    d_a = float(d_outer_m)
    if d_a <= 0 or h_a <= 0:
        raise ValueError("Formulae (5)-(6): need d_outer > 0 and h_a > 0")
    if lambda_pipe is None:
        return float(h_a) * math.pi * d_a
    d_i = float(d_inner_m)
    if not (0 < d_i < d_a) or lambda_pipe <= 0:
        raise ValueError("Formula (5): need 0 < d_inner < d_outer and lambda_p > 0")
    return math.pi / (math.log(d_a / d_i) / (2.0 * float(lambda_pipe)) + 1.0 / (float(h_a) * d_a))


def psi_from_section(cfg: dict[str, Any]) -> float | None:
    """Psi of a pipe section from its geometry, or ``None`` when no geometry is given.

    Keys: ``pipe_type`` = ``"insulated"`` (Formula 3: ``inner_diameter_m``,
    ``outer_diameter_m`` with insulation, ``insulation_conductivity_W_mK``, ``h_a_W_m2K``),
    ``"embedded"`` (Formula 4: + ``embedding_conductivity_W_mK``, ``depth_m``) or
    ``"non_insulated"`` (Formula 5: ``pipe_conductivity_W_mK``; without it Formula 6).
    ISO 52032-1 Table B.8 gives no default for h_a: it has to be supplied.
    """

    kind = cfg.get("pipe_type")
    if kind is None:
        return None
    kind = str(kind).lower()
    h_a = cfg.get("h_a_W_m2K")
    if kind == "insulated":
        if h_a is None:
            raise ValueError("Formula (3) needs h_a_W_m2K (ISO 52032-1 Table B.8 has no default)")
        return psi_insulated(cfg["inner_diameter_m"], cfg["outer_diameter_m"],
                             float(cfg["insulation_conductivity_W_mK"]), float(h_a))
    if kind == "embedded":
        return psi_embedded(cfg["inner_diameter_m"], cfg["outer_diameter_m"],
                            float(cfg.get("insulation_conductivity_W_mK", 1.0)),
                            float(cfg["embedding_conductivity_W_mK"]), float(cfg["depth_m"]))
    if kind == "non_insulated":
        if h_a is None:
            raise ValueError("Formulae (5)-(6) need h_a_W_m2K (ISO 52032-1 Table B.8 has no default)")
        lam = cfg.get("pipe_conductivity_W_mK")
        return psi_non_insulated(cfg.get("inner_diameter_m", 0.0), cfg["outer_diameter_m"],
                                 None if lam is None else float(lam), float(h_a))
    raise ValueError("pipe_type must be 'insulated', 'embedded' or 'non_insulated'")


# ------------------------------------------------------------------ Annex B lengths
def pipe_lengths_heating(L: float, B: float, floor_height: float, n_floors: int,
                         system: str = "two_pipe", shafts: str = "inside") -> dict[str, float]:
    """Tables B.2 / B.3: pipe lengths [m] of sections V, S, A for space heating / cooling."""

    L, B, H, n = float(L), float(B), float(floor_height), float(n_floors)
    if system == "one_pipe":
        return {
            "V": 2 * L + 0.0325 * L * B + 6,
            "S": 0.025 * L * B * H * n + 2 * (L + B) * n,
            "A": 0.1 * L * B * n,
        }
    if system != "two_pipe":
        raise ValueError("system must be 'two_pipe' or 'one_pipe'")
    v = 2 * L + 0.01625 * L * B ** 2 if shafts == "outside" else 2 * L + 0.0325 * L * B + 6
    return {"V": v, "S": 0.025 * L * B * H * n, "A": 0.55 * L * B * n}


def max_length_heating(L: float, B: float, floor_height: float, n_floors: int, system: str = "two_pipe") -> float:
    """Table B.4, Formula (B.1): L_max = 2 (L + B/2 + n_fl H_fl + l_c)."""

    l_c = 10.0 if system == "two_pipe" else float(L) + float(B)
    return 2.0 * (float(L) + float(B) / 2.0 + float(n_floors) * float(floor_height) + l_c)


def pipe_lengths_dhw(L: float, B: float, floor_height: float, n_floors: int,
                     circulation: bool = True, adjacent_rooms: bool = False) -> dict[str, float]:
    """Table B.5: DHW pipe lengths [m] of sections V, S (circulation loop or main pipe) and A."""

    L, B, H, n = float(L), float(B), float(floor_height), float(n_floors)
    if circulation:
        v, s = 2 * L + 0.0125 * L * B, 0.075 * L * B * n * H
    else:
        v, s = L + 0.0625 * L * B, 0.038 * L * B * n * H
    a = (0.05 if adjacent_rooms else 0.075) * L * B * n
    return {"V": v, "S": s, "A": a}


def max_length_dhw(L: float, floor_height: float, n_floors: int) -> float:
    """Table B.6, Formula (B.2): L_max = 2 L + 2.5 + n_fl H_fl."""

    return 2.0 * float(L) + 2.5 + float(n_floors) * float(floor_height)


def default_distribution_config(
    service: str,
    length_m: float,
    width_m: float,
    floor_height_m: float,
    n_floors: int,
    *,
    building_age: str = "from_1995",
    system: str = "two_pipe",
    shafts: str = "inside",
    circulation: bool = True,
    adjacent_rooms: bool = False,
    basement_heated: bool = False,
    heating_season: bool = True,
    emitter: str | None = "radiator",
    heat_meter: bool = False,
    network: str = "standard",
    network_layout: str = "common",
    hydraulically_balanced: bool = True,
    pump: str = "not_insulated",
) -> dict[str, Any]:
    """Annex B defaults for one service of :class:`DistributionSystemCalculator`.

    ``service`` is ``"heating"``, ``"cooling"`` or ``"dhw"``.  The returned dict has the
    pipe sections V, S, A (length, Psi, surrounding temperature, recoverable flag) and the
    pump design data (L_max, R, f_comp, Delta_p_add, f_HCW,corr, f_aux,rbl, EEI).  The
    surrounding temperature of section V is 13 degC in an unheated basement and 20 degC in
    a heated one (Tables B.2, B.5); for DHW outside the heating season all sections are at
    22 degC (Table B.5).  The generator resistance of Table B.14 is not included (it needs
    the generator data): add it to ``additional_pressure_kPa``.
    """

    service = str(service).lower()
    psi = PSI_BY_AGE[str(building_age).lower()]
    if service in {"heating", "cooling"}:
        lengths = pipe_lengths_heating(length_m, width_m, floor_height_m, n_floors, system, shafts)
        l_max = max_length_heating(length_m, width_m, floor_height_m, n_floors, system)
        theta_v = 20.0 if basement_heated else 13.0
        ambient = {"V": theta_v, "S": 20.0, "A": 20.0}
        add = ADDITIONAL_RESISTANCE_EMITTER.get(str(emitter).lower(), 0.0) if emitter else 0.0
    elif service in {"dhw", "w"}:
        lengths = pipe_lengths_dhw(length_m, width_m, floor_height_m, n_floors, circulation, adjacent_rooms)
        l_max = max_length_dhw(length_m, floor_height_m, n_floors)
        if heating_season:
            ambient = {"V": 20.0 if basement_heated else 13.0, "S": 20.0, "A": 20.0}
        else:
            ambient = {"V": 22.0, "S": 22.0, "A": 22.0}
        add = 0.0
    else:
        raise ValueError("service must be 'heating', 'cooling' or 'dhw'")
    if heat_meter:
        add += HEAT_METER_KPA
    sections = []
    for i, name in enumerate(("V", "S", "A")):
        sec = {
            "name": name,
            "length_m": float(lengths[name]),
            "linear_thermal_transmittance_W_mK": psi[i],
            "ambient_temperature_C": ambient[name],
            "recoverable": not (name == "V" and not basement_heated),
        }
        if service in {"dhw", "w"}:
            # the stubs A are open-circuited; V and S are the circulation loop (if any)
            sec["circulating"] = bool(circulation) and name != "A"
        sections.append(sec)
    if service in {"dhw", "w"} and not circulation:
        sections = [s for s in sections if s["length_m"] > 0]
    return {
        "pipe_sections": sections,
        "max_length_m": float(l_max),
        "pressure_loss_per_m_kPa": PRESSURE_LOSS_PER_M[network],
        "resistance_ratio": RESISTANCE_RATIO[network_layout],
        "additional_pressure_kPa": float(add),
        "hydraulic_correction_factor": HYDRAULIC_BALANCE_FACTOR[bool(hydraulically_balanced)],
        "recoverable_aux_fraction": RECOVERABLE_AUX[pump],
        "pump_type": "dry_running" if pump == "dry_running" else "wet_rotor",
        "eei": EEI_DEFAULT,
    }


# ------------------------------------------------------------------ DHW heat loss
def dhw_section_loss(
    *,
    hours: np.ndarray,
    tapping: np.ndarray,
    circulation_op_h: np.ndarray,
    theta_hot: np.ndarray,
    delta_theta_w: float,
    ambient: np.ndarray,
    psi: float,
    length_m: float,
    circulating: bool,
    water_volume_m3: float = 0.0,
    theta_avg_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heat loss [kWh] of one DHW pipe section per time step, ISO 52032-1 6.4.3.5-6.4.3.8.

    Returns ``(loss_total, loss_in_operation, theta_avg_idle)``.

    * circulating section (S, V): in operation for ``circulation_op_h`` hours (and whenever
      water is drawn) at theta_W - Delta_theta_W/2 (Formula 2);
    * stub (A, ``circulating=False``): in operation only in the hours with tapping, at theta_W.
    The rest of the hour is without operation (Formula 8) at theta_W,avg.
    """

    n = len(hours)
    tap = np.asarray(tapping)
    # tapping: per-step flags (drawn during the whole step) or tapping hours per step
    tap_h = (np.where(tap, hours, 0.0) if tap.dtype == bool
             else np.clip(tap.astype(float), 0.0, np.asarray(hours, dtype=float)))
    loss = np.zeros(n)
    loss_op = np.zeros(n)
    theta_idle = np.full(n, np.nan)
    if psi <= _EPS or length_m <= _EPS:
        return loss, loss_op, theta_idle
    theta_simpl = simplified_average_temperature_C(psi)                       # Formula (10)
    k_per_h = (psi * length_m / (1000.0 * WATER_SPECIFIC_HEAT_KWH_KGK * WATER_DENSITY_KG_M3 * water_volume_m3)
               if water_volume_m3 > _EPS else None)                            # Formula (9)
    carry = None
    for i in range(n):
        h = hours[i]
        if circulating:
            op = min(h, max(circulation_op_h[i], tap_h[i]))
            theta_op = theta_hot[i] - 0.5 * delta_theta_w
        else:
            op = min(h, tap_h[i])
            theta_op = theta_hot[i]
        if op > _EPS:
            loss_op[i] = psi * max(theta_op - ambient[i], 0.0) * length_m * op / 1000.0   # Formula (7)
            carry = theta_op
        idle = max(h - op, 0.0)
        if idle <= _EPS:
            continue
        if theta_avg_override is not None and np.isfinite(theta_avg_override[i]):
            t_avg = theta_avg_override[i]
        elif k_per_h is not None:
            start = theta_op if carry is None else carry
            k = k_per_h * idle
            t_avg = ambient[i] + (start - ambient[i]) * ((1.0 - math.exp(-k)) / k if k > 1e-9 else 1.0)
            carry = ambient[i] + (start - ambient[i]) * math.exp(-min(k, 50.0))
        else:
            t_avg = min(theta_simpl, theta_op)
        t_avg = max(t_avg, ambient[i])
        theta_idle[i] = t_avg
        loss[i] = psi * (t_avg - ambient[i]) * length_m * idle / 1000.0        # Formula (8)
    return loss + loss_op, loss_op, theta_idle


DHW_TAPPING_HOURS_COLUMNS = ("t_tap_W_h", "dhw_tapping_hours")


def dhw_tapping_hours(prepared: pd.DataFrame, q_out: pd.Series, hours: np.ndarray) -> np.ndarray:
    """Hours with DHW drawn in each step (6.4.3.5).

    Column ``t_tap_W_h`` / ``dhw_tapping_hours`` if given (clipped to the step length);
    otherwise the whole step of every step flagged by :func:`dhw_tapping_flags`.  With
    hourly steps the two coincide; with longer steps (daily, monthly) the flag alone puts
    the network in operation for the whole step.
    """

    h = np.asarray(hours, dtype=float)
    for col in DHW_TAPPING_HOURS_COLUMNS:
        if col in prepared.columns:
            t = pd.to_numeric(prepared[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            return np.clip(t, 0.0, h)
    return np.where(dhw_tapping_flags(prepared, q_out), h, 0.0)


def dhw_tapping_flags(prepared: pd.DataFrame, q_out: pd.Series) -> np.ndarray:
    """Hours with DHW drawn (6.4.3.5): column ``V_tap_W`` / ``dhw_tapping`` if given, else Q_W > 0."""

    for col in ("V_tap_W", "V_tap_W_l_h", "dhw_tapping", "tapping"):
        if col in prepared.columns:
            return pd.to_numeric(prepared[col], errors="coerce").fillna(0.0).to_numpy() > 0
    return q_out.to_numpy(dtype=float) > _EPS
