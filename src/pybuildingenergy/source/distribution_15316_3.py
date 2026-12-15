"""Water-based distribution calculation according to EN 15316-3:2017.

The module implements the hourly distribution calculation for space heating,
water-based space cooling and domestic hot water distribution systems, modules
M3-6, M4-6 and M8-6. It is designed to sit between emission/tapping demand and
generation: users provide the useful thermal output required downstream of the
distribution network and the calculator returns the thermal input that has to
be supplied by the generator, distribution thermal losses and pump auxiliary
electricity.

The implementation follows the EN 15316-3:2017 hourly structure:

* mean water temperature in the distribution system;
* pipe thermal losses from linear thermal transmittance, pipe length,
  surrounding temperature and operation time;
* recoverable thermal losses in conditioned spaces;
* hydraulic design pump power, pump expenditure factor and auxiliary energy;
* recoverable and fluid-recovered auxiliary energy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


_KWH_EPS = 1e-12
_WATER_HEAT_CAPACITY_DENSITY_KWH_M3K = 1.15
_WATER_DENSITY_KG_M3 = 990.0
_WATER_SPECIFIC_HEAT_KWH_KGK = 1.163e-3


@dataclass
class DistributionSimulationResult:
    """Container returned by :class:`DistributionSystemCalculator`."""

    timeseries: pd.DataFrame
    summary: dict[str, float]
    inputs: dict[str, Any]


class DistributionSystemCalculator:
    """EN 15316-3:2017 water-based distribution calculator."""

    def __init__(self, input_data: dict[str, Any] | None = None):
        self.input_data: dict[str, Any] = dict(input_data or {})
        self._load_options()

    def run_timeseries(self, data: pd.DataFrame) -> DistributionSimulationResult:
        """Run the hourly distribution calculation."""

        prepared = self._prepare_timeseries(data)
        service_frames = [
            self._simulate_service(prepared, service) for service in ("H", "C", "W")
        ]
        # `prepared` passes caller columns through untouched (see
        # _prepare_timeseries), which lets e.g. a "beta_H_dis" override be
        # read by _simulate_service above. That same name is also an output
        # column of the H service frame, so it must be dropped from the base
        # frame here or the two would collide into a duplicate column.
        produced = {col for frame in service_frames for col in frame.columns}
        base = prepared.drop(columns=[c for c in prepared.columns if c in produced])
        results = pd.concat([base, *service_frames], axis=1)
        summary = self._summarize(results)
        return DistributionSimulationResult(
            timeseries=results,
            summary=summary,
            inputs=dict(self.input_data),
        )

    def _load_options(self) -> None:
        cfg = self.input_data
        self.default_time_step_h = _positive_float(
            cfg.get("time_step_hours", 1.0), "time_step_hours"
        )
        self.demand_unit = str(cfg.get("demand_unit", "kWh")).lower()
        if self.demand_unit not in {"wh", "kwh"}:
            raise ValueError("demand_unit must be 'Wh' or 'kWh'.")

        # Optional method (default EN 15316-3:2017, unchanged). "iso_52032_1" applies the
        # ISO 52032-1:2022 DHW rules (distribution_52032_1); heating, cooling and pumps use
        # the same formulae in both standards.
        from .distribution_52032_1 import is_iso_52032_1

        method = str(cfg.get("method", "en_15316_3") or "en_15316_3")
        if is_iso_52032_1(method):
            self.method = "iso_52032_1"
        elif method.strip().lower().replace("-", "_").replace(" ", "_") in {
            "en_15316_3", "en15316_3", "en_15316_3_2017"
        }:
            self.method = "en_15316_3"
        else:
            raise ValueError(
                f"distribution method {method!r} not supported; use 'en_15316_3' (default) or 'iso_52032_1'."
            )

        self.services = {
            "H": self._service_options("heating", cfg.get("heating", {})),
            "C": self._service_options("cooling", cfg.get("cooling", {})),
            "W": self._service_options("dhw", cfg.get("dhw", cfg.get("domestic_hot_water", {}))),
        }

    def _service_options(self, name: str, data: dict[str, Any]) -> dict[str, Any]:
        cfg = dict(data or {})
        sections = [_section_options(item) for item in cfg.get("pipe_sections", [])]

        # Derive max_length_m from pipe_sections when not provided explicitly,
        # by summing them. Eq.(21) wants the length of the single most
        # unfavourable circuit (generator to most distant tap/emitter), which
        # equals this sum ONLY if pipe_sections lists that one path's segments
        # in series (Annex B's convention: Section V + Section S + Section A).
        # If pipe_sections instead lists multiple parallel branches, this sum
        # overstates L_max - pass max_length_m explicitly in that case.
        # Falling back to 0 would zero out the pump auxiliary energy, which is
        # non-physical.
        _sections_length = sum(
            float(s.get("length_m", 0.0)) + float(s.get("equivalent_length_m", 0.0))
            for s in sections
        )
        _max_length_default = max(_sections_length, 0.0)

        return {
            "pipe_sections": sections,
            "operation_mode": str(cfg.get("operation_mode", "demand")).lower(),
            "nominal_power_kW": max(float(cfg.get("nominal_power_kW", 0.0)), 0.0),
            "design_flow_m3_h": max(float(cfg.get("design_flow_m3_h", 0.0)), 0.0),
            "design_deltaT_K": max(float(cfg.get("design_deltaT_K", 10.0)), _KWH_EPS),
            # Defaults are service-specific: a cooling circuit silently
            # defaulting to heating-circuit temperatures (e.g. 45/35 degC)
            # would sit above any realistic ambient, clip Eq.(7)'s delta to 0
            # and report zero distribution loss for every unconfigured
            # cooling service.
            "supply_temperature_C": float(
                cfg.get("supply_temperature_C", 7.0 if name == "cooling" else 45.0)
            ),
            "return_temperature_C": float(
                cfg.get("return_temperature_C", 12.0 if name == "cooling" else 35.0)
            ),
            "dhw_temperature_C": float(cfg.get("dhw_temperature_C", cfg.get("hot_water_temperature_C", 55.0))),
            "dhw_return_deltaT_K": max(float(cfg.get("dhw_return_deltaT_K", 5.0)), 0.0),
            "max_length_m": max(float(cfg.get("max_length_m", _max_length_default)), 0.0),
            "pressure_loss_per_m_kPa": max(float(cfg.get("pressure_loss_per_m_kPa", 0.10)), 0.0),
            "additional_pressure_kPa": max(float(cfg.get("additional_pressure_kPa", 0.0)), 0.0),
            "resistance_ratio": max(float(cfg.get("resistance_ratio", cfg.get("f_comp", 0.30))), 0.0),
            "design_delta_pressure_kPa": max(
                float(cfg.get("design_delta_pressure_kPa", 0.0)), 0.0
            ),
            # Table B.5 defines code 4 for heating pumps; Tables B.6/B.7 only
            # define codes 0 and 3 for cooling/DHW, so 4 is not a meaningful
            # default there (see _pump_control_constants).
            "pump_control_code": int(
                cfg.get("pump_control_code", cfg.get("control_code", 4 if name == "heating" else 3))
            ),
            "pump_selection_factor": max(float(cfg.get("pump_selection_factor", 1.0)), 0.0),
            "pump_label_power_kW": max(float(cfg.get("pump_label_power_kW", 0.0)), 0.0),
            # "wet_rotor" (circulator) or "dry_running": Formula (21) / Eq.(26) only for
            # wet rotor pumps; None keeps the selection on the hydraulic power alone
            "pump_type": _pump_type(cfg.get("pump_type")),
            "eei": _fraction(cfg.get("eei", 0.23), f"{name}.eei"),
            "hydraulic_correction_factor": max(
                float(cfg.get("hydraulic_correction_factor", cfg.get("f_corr", 1.0))),
                0.0,
            ),
            "part_load_mode": str(cfg.get("part_load_mode", "load")).lower(),
            # Table B.11: 0.10 for an insulated pump, 0.25 otherwise (the
            # conservative default below, when neither is given).
            "recoverable_aux_fraction": _fraction(
                cfg.get(
                    "recoverable_aux_fraction",
                    cfg.get("f_aux_rbl", 0.10 if bool(cfg.get("pump_insulated", False)) else 0.25),
                ),
                f"{name}.recoverable_aux_fraction",
            ),
            # EN 15316-3 Eq.(8)-(9): open-circuited DHW stubs, lumped per zone.
            "stub_volume_m3": max(float(cfg.get("stub_volume_m3", 0.0)), 0.0),
            "stub_ambient_temperature_C": cfg.get("stub_ambient_temperature_C", 20.0),
            "taps_per_hour": max(float(cfg.get("taps_per_hour", 1.0)), 0.0),
            "stub_recoverable": bool(cfg.get("stub_recoverable", False)),
            # EN 15316-3 Eq.(31): ribbon heater auxiliary energy for DHW.
            "ribbon_heater": bool(cfg.get("ribbon_heater", False)),
        }

    def _prepare_timeseries(self, data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if data.empty:
            raise ValueError("data must contain at least one row.")

        df = data.copy()
        # Start from a copy of the caller's own data (not a blank frame) so that
        # columns this module does not itself recognize - a named ambient-
        # temperature series (Table 10: ambient temperatures are "Varying:
        # YES"), a "beta_{H,C,W}_dis" override, or a "pump_mode_{H,C}" column
        # for Eq.(29)/(30) - pass through untouched and are still resolvable
        # by name downstream.
        out = df.copy()
        out["hours"] = self._time_step_hours(df)
        out["T_ext_C"] = _series_from_aliases(
            df, ["T_ext", "theta_ext", "outdoor_temperature_C", "T_external_C"], default=np.nan
        ).astype(float)
        out["T_op_C"] = _series_from_aliases(
            df, ["T_op", "operative_temperature_C", "T_zone_C"], default=20.0
        ).astype(float)

        q_hc = _series_from_aliases(df, ["Q_HC"], default=0.0).astype(float)
        out["Q_H_dis_out_kWh"] = self._demand_from_columns(
            df,
            kwh_aliases=["Q_H_kWh", "QH_kWh", "Q_H_em_in_kWh", "space_heating_kWh"],
            raw_aliases=["Q_H", "Q_h", "Heating_needs"],
            fallback=np.maximum(q_hc, 0.0),
        )
        out["Q_C_dis_out_kWh"] = self._demand_from_columns(
            df,
            kwh_aliases=["Q_C_kWh", "QC_kWh", "Q_C_em_in_kWh", "space_cooling_kWh"],
            raw_aliases=["Q_C", "Cooling_needs"],
            fallback=np.maximum(-q_hc, 0.0),
        )
        out["Q_W_dis_out_kWh"] = self._demand_from_columns(
            df,
            kwh_aliases=["Q_W_kWh", "QW_kWh", "Q_DHW_kWh", "DHW_kWh", "dhw_kWh"],
            raw_aliases=["Q_W", "Q_DHW"],
            fallback=0.0,
        )

        for col in ["Q_H_dis_out_kWh", "Q_C_dis_out_kWh", "Q_W_dis_out_kWh"]:
            out.loc[:, col] = out[col].fillna(0.0).clip(lower=0.0)

        temperature_columns = [
            "theta_H_dis_supply_C",
            "theta_H_dis_return_C",
            "theta_C_dis_supply_C",
            "theta_C_dis_return_C",
            "theta_W_dis_hot_C",
            "T_H_supply_C",
            "T_H_return_C",
            "T_C_supply_C",
            "T_C_return_C",
            "T_W_supply_C",
            "dhw_temperature_C",
        ]
        for col in temperature_columns:
            if col in df.columns:
                out.loc[:, col] = df[col].astype(float)

        return out

    def _demand_from_columns(
        self,
        df: pd.DataFrame,
        kwh_aliases: list[str],
        raw_aliases: list[str],
        fallback: pd.Series | np.ndarray | float,
    ) -> pd.Series:
        series = _series_from_aliases(df, kwh_aliases, default=None)
        if series is not None:
            return series.astype(float).clip(lower=0.0)

        raw = _series_from_aliases(df, raw_aliases, default=None)
        if raw is not None:
            values = raw.astype(float)
            if self.demand_unit == "wh":
                values = values / 1000.0
            return values.clip(lower=0.0)

        if isinstance(fallback, pd.Series):
            return fallback.reindex(df.index).astype(float).clip(lower=0.0)
        return pd.Series(fallback, index=df.index, dtype=float).clip(lower=0.0)

    def _simulate_service(self, prepared: pd.DataFrame, service: str) -> pd.DataFrame:
        opts = dict(self.services[service])
        q_out = prepared[f"Q_{service}_dis_out_kWh"].astype(float)
        hours = prepared["hours"].astype(float)
        op_hours = self._operation_hours(
            q_out, hours, opts, prepared if service == "W" and self.method == "iso_52032_1" else None)
        mean_temp = self._mean_water_temperature(prepared, service, opts)

        thermal = self._thermal_losses(prepared, mean_temp, op_hours, hours, service, opts)

        # Table 10 lists beta_H,dis / beta_C,dis as external "Varying: YES"
        # operating-conditions inputs (sourced from the emission module,
        # M3-5), not something this module derives on its own. When the
        # caller supplies it directly, use it as-is; otherwise fall back to
        # the Q/nominal-power heuristic.
        beta_col = f"beta_{service}_dis"
        if beta_col in prepared.columns:
            beta = prepared[beta_col].astype(float).clip(0.0, 1.0)
        else:
            beta = self._part_load(q_out, hours, op_hours, opts)

        mode_col = f"pump_mode_{service}"
        opts["pump_mode"] = prepared[mode_col] if mode_col in prepared.columns else None

        if service == "W" and self.method == "iso_52032_1":
            # ISO 52032-1: the DHW pump is the circulation-loop pump. It runs in the
            # circulation operation time (operation_mode) at the constant loop flow v_W
            # (Table 8), not at a part load derived from the tapped energy; without a
            # circulating section there is no circulation pump.
            loop = [sec for sec in opts["pipe_sections"] if bool(sec["circulating"])]
            if not loop:
                # no circulation loop -> no circulation pump, also in setback/boost mode
                pump_op_hours = op_hours * 0.0
                opts["pump_mode"] = None
                opts["design_flow_m3_h"] = 0.0
                opts["design_delta_pressure_kPa"] = 0.0
                opts["max_length_m"] = 0.0
                opts["additional_pressure_kPa"] = 0.0
            else:
                pump_op_hours = op_hours
                if float(opts["design_flow_m3_h"]) <= _KWH_EPS and float(opts["dhw_return_deltaT_K"]) > _KWH_EPS:
                    # v_W not given (Table 8 input): loop flow that covers the design heat
                    # loss of the circulating sections with the drop Delta_theta_W
                    # (library assumption, stated in the docs).
                    theta_hot = float(opts["dhw_temperature_C"])
                    loss_kW = sum(
                        float(sec["linear_thermal_transmittance_W_mK"])
                        * (float(sec["length_m"]) + float(sec["equivalent_length_m"]))
                        * max(theta_hot - float(self._resolve_series(prepared, sec["ambient_temperature_C"]).min()), 0.0)
                        for sec in loop
                    ) / 1000.0
                    opts["design_flow_m3_h"] = loss_kW / (
                        _WATER_HEAT_CAPACITY_DENSITY_KWH_M3K * float(opts["dhw_return_deltaT_K"])
                    )
            if beta_col not in prepared.columns:
                beta = pd.Series(1.0, index=q_out.index).where(pump_op_hours > _KWH_EPS, 0.0)
            pump = self._pump_auxiliary(q_out, hours, pump_op_hours, beta, opts, service)
        else:
            pump = self._pump_auxiliary(q_out, hours, op_hours, beta, opts, service)

        # Eq.(32)-(35) (clause 6.4.7) follow directly from the pump auxiliary
        # energy of clause 6.4.5; the ribbon heater (6.4.6) is not folded into
        # that recoverable/recovered split.
        aux_rbl = pump["W_aux_kWh"] * opts["recoverable_aux_fraction"]
        aux_rvd = pump["W_aux_kWh"] * (1.0 - opts["recoverable_aux_fraction"])

        if service == "C":
            thermal_rbl = -thermal["Q_loss_recoverable_kWh"]
            aux_rbl = -aux_rbl
            aux_rvd = -aux_rvd
        else:
            thermal_rbl = thermal["Q_loss_recoverable_kWh"]

        # Eq.(31): a ribbon heater compensates its pipes' loss electrically,
        # at the pipe itself. That portion of Q_dis_ls therefore does not
        # need to be replenished thermally by the generator (it is removed
        # from the thermal balance below) and the electricity it consumes is
        # part of the DHW distribution system's total auxiliary energy
        # (Table 4 has a single "Auxiliary energy ... W_W,dis" output, not a
        # separate ribbon-heater category) - previously it was computed but
        # added to neither.
        rib_thermal_covered = (
            thermal["Q_rib_kWh"] if (service == "W" and opts["ribbon_heater"])
            else pd.Series(0.0, index=q_out.index)
        )
        w_aux_total = pump["W_aux_kWh"] + rib_thermal_covered
        net_thermal_loss = (thermal["Q_loss_kWh"] - rib_thermal_covered).clip(lower=0.0)
        q_in = (q_out + net_thermal_loss - aux_rvd).clip(lower=0.0)

        out = pd.DataFrame(index=prepared.index)
        out[f"theta_{service}_dis_mean_C"] = mean_temp
        out[f"Q_{service}_dis_ls_kWh"] = thermal["Q_loss_kWh"]
        out[f"Q_{service}_dis_th_rbl_kWh"] = thermal_rbl
        out[f"W_{service}_dis_hydr_kWh"] = pump["W_hydr_kWh"]
        out[f"W_{service}_dis_aux_kWh"] = w_aux_total
        out[f"Q_{service}_dis_aux_rbl_kWh"] = aux_rbl
        out[f"Q_{service}_dis_aux_rvd_kWh"] = aux_rvd
        out[f"Q_{service}_dis_rbl_kWh"] = thermal_rbl + aux_rbl
        out[f"Q_{service}_dis_in_kWh"] = q_in
        out[f"beta_{service}_dis"] = beta
        out[f"epsilon_{service}_dis"] = pump["epsilon"]
        out[f"P_{service}_hydr_des_kW"] = pump["P_hydr_des_kW"]
        out[f"delta_p_{service}_des_kPa"] = pump["delta_p_des_kPa"]
        out[f"V_{service}_des_m3_h"] = pump["design_flow_m3_h"]
        out[f"t_{service}_dis_op_h"] = op_hours
        if service == "W":
            out["Q_W_dis_stub_kWh"] = thermal["Q_stub_kWh"]
            if opts["ribbon_heater"]:
                # Included in W_W_dis_aux_kWh above; also reported standalone.
                out["W_W_dis_rib_kWh"] = thermal["Q_rib_kWh"]
        return out

    def _operation_hours(
        self, q_out: pd.Series, hours: pd.Series, opts: dict[str, Any],
        prepared: pd.DataFrame | None = None,
    ) -> pd.Series:
        mode = opts["operation_mode"]
        if mode == "continuous":
            return hours
        if mode.startswith("fixed_fraction:"):
            fraction = _fraction(mode.split(":", 1)[1], "operation fixed fraction")
            return hours * fraction
        on_demand = hours.where(q_out > _KWH_EPS, 0.0)
        if prepared is not None:
            # DHW on demand: with the tapping hours of each step given (t_tap_W_h), the
            # loop and its pump run only for those hours, not for the whole (long) step
            from .distribution_52032_1 import DHW_TAPPING_HOURS_COLUMNS, dhw_tapping_hours

            if any(c in prepared.columns for c in DHW_TAPPING_HOURS_COLUMNS):
                tap = dhw_tapping_hours(prepared, q_out, hours.to_numpy(dtype=float))
                on_demand = pd.Series(np.minimum(on_demand.to_numpy(dtype=float), tap), index=hours.index)
        return on_demand

    def _mean_water_temperature(
        self, prepared: pd.DataFrame, service: str, opts: dict[str, Any]
    ) -> pd.Series:
        if service == "W":
            hot = _series_from_aliases(
                prepared,
                ["theta_W_dis_hot_C", "T_W_supply_C", "dhw_temperature_C"],
                default=opts["dhw_temperature_C"],
            ).astype(float)
            return hot - 0.5 * float(opts["dhw_return_deltaT_K"])

        supply_default = opts["supply_temperature_C"]
        return_default = opts["return_temperature_C"]
        supply = _series_from_aliases(
            prepared,
            [f"theta_{service}_dis_supply_C", f"T_{service}_supply_C"],
            default=supply_default,
        ).astype(float)
        ret = _series_from_aliases(
            prepared,
            [f"theta_{service}_dis_return_C", f"T_{service}_return_C"],
            default=return_default,
        ).astype(float)
        return (supply + ret) / 2.0

    def _thermal_losses(
        self,
        prepared: pd.DataFrame,
        mean_temp: pd.Series,
        op_hours: pd.Series,
        hours: pd.Series,
        service: str,
        opts: dict[str, Any],
    ) -> dict[str, pd.Series]:
        if service == "W" and self.method == "iso_52032_1":
            return self._thermal_losses_dhw_iso_52032_1(prepared, op_hours, hours, opts)
        total = pd.Series(0.0, index=mean_temp.index)
        recoverable = pd.Series(0.0, index=mean_temp.index)
        rib_flagged = pd.Series(0.0, index=mean_temp.index)
        rib_all = pd.Series(0.0, index=mean_temp.index)
        non_op_hours = (hours - op_hours).clip(lower=0.0)
        any_rib_target = False

        for section in opts["pipe_sections"]:
            ambient = self._resolve_series(prepared, section["ambient_temperature_C"])
            length = float(section["length_m"]) + float(section["equivalent_length_m"])
            psi = float(section["linear_thermal_transmittance_W_mK"])
            circulating = bool(section["circulating"])

            if service == "W" and not circulating:
                # Eq.(15): simplified hourly method for a distribution pipe
                # without circulation (a branch/stub run) - applies for the
                # WHOLE time step, since such a pipe never carries hot water
                # in steady state the way a circulation loop does.
                theta_mean = ambient if psi <= _KWH_EPS else 25.0 * (psi ** -0.2)
                delta = (theta_mean - ambient).clip(lower=0.0)
                op_loss = psi * length * delta * hours / 1000.0
                section_total = op_loss
            else:
                if service == "C":
                    delta_op = (ambient - mean_temp).clip(lower=0.0)
                else:
                    delta_op = (mean_temp - ambient).clip(lower=0.0)
                op_loss = psi * length * delta_op * op_hours / 1000.0
                section_total = op_loss

                if service == "W":
                    # Eq.(10): circulation-loop loss while NOT tapping, via
                    # the Eq.(11)-(14) decay model. Eq.(15) is NOT a valid
                    # stand-in here: the standard scopes it explicitly to
                    # "distribution systems without circulation and also for
                    # pipes with open circuited stubs" - a different physical
                    # case (a dead-end run that never carries actively
                    # reheated water) from a circulation loop that is merely
                    # idle between taps.
                    #
                    # Eq.(11)-(14) need the pipe's own thermal mass
                    # (pipe_volume_m3, pipe_mass_kg, pipe_specific_heat_kWh_kgK).
                    # Without that data this module cannot honestly produce a
                    # number for this term, so it contributes 0 rather than
                    # guessing - see _dhw_standby_loss.
                    section_total = section_total + self._dhw_standby_loss(
                        prepared, mean_temp, op_hours, non_op_hours, hours, length, psi, ambient, section
                    )

            total = total + section_total
            if bool(section["recoverable"]):
                recoverable = recoverable + section_total

            if service == "W":
                rib_all = rib_all + op_loss
                if bool(section["ribbon_target"]):
                    any_rib_target = True
                    rib_flagged = rib_flagged + op_loss

        stub_loss = pd.Series(0.0, index=mean_temp.index)
        if service == "W":
            stub_loss = self._dhw_stub_loss(prepared, op_hours, opts)
            total = total + stub_loss
            if opts["stub_recoverable"]:
                recoverable = recoverable + stub_loss

        return {
            "Q_loss_kWh": total,
            "Q_loss_recoverable_kWh": recoverable,
            "Q_stub_kWh": stub_loss,
            # Eq.(31): ribbon heater energy = Eq.(7) taking into account only
            # the hot-water pipe length. Sections flagged "ribbon_target" are
            # used when given; otherwise this falls back to the whole
            # service's operating-time loss (an approximation when the
            # supply-only pipe length is not singled out).
            "Q_rib_kWh": rib_flagged if any_rib_target else rib_all,
        }

    def _thermal_losses_dhw_iso_52032_1(
        self,
        prepared: pd.DataFrame,
        op_hours: pd.Series,
        hours: pd.Series,
        opts: dict[str, Any],
    ) -> dict[str, pd.Series]:
        """ISO 52032-1:2022 6.4.3.3-6.4.3.8 DHW loss (``method="iso_52032_1"``).

        Stubs are pipe sections with ``circulating: false``; the EN 15316-3 stub term
        (``stub_volume_m3``) does not exist in ISO 52032-1 and is ignored with a warning.
        """

        import warnings

        from .distribution_52032_1 import DHW_TAPPING_HOURS_COLUMNS, dhw_section_loss, dhw_tapping_hours

        index = hours.index
        if float(opts["stub_volume_m3"]) > _KWH_EPS:
            warnings.warn(
                "ISO 52032-1: stub_volume_m3 (EN 15316-3 Formulae 8-9) is ignored; describe the "
                "stubs as pipe sections with circulating=false.",
                RuntimeWarning,
                stacklevel=3,
            )
        q_out = prepared["Q_W_dis_out_kWh"].astype(float)
        h_steps = hours.to_numpy(dtype=float)
        tapping = dhw_tapping_hours(prepared, q_out, h_steps)
        long_tap = (tapping > 1.0 + 1e-9) & (tapping >= h_steps - 1e-9)
        if long_tap.any() and not any(c in prepared.columns for c in DHW_TAPPING_HOURS_COLUMNS):
            warnings.warn(
                f"ISO 52032-1 DHW: {int(long_tap.sum())} step(s) longer than 1 h with water drawn and "
                "no tapping hours: the network is taken in operation for the whole step, which "
                "overstates the loss. Give the tapping hours per step (column t_tap_W_h) or run "
                "the hourly profile and aggregate its losses.",
                RuntimeWarning,
                stacklevel=3,
            )
        hot = _series_from_aliases(
            prepared, ["theta_W_dis_hot_C", "T_W_supply_C", "dhw_temperature_C"],
            default=opts["dhw_temperature_C"],
        ).astype(float).to_numpy()
        override = (prepared["theta_W_avg_C"].astype(float).to_numpy()
                    if "theta_W_avg_C" in prepared.columns else None)
        h_arr = hours.to_numpy(dtype=float)
        op_arr = op_hours.to_numpy(dtype=float)

        total = np.zeros(len(index))
        recoverable = np.zeros(len(index))
        rib_flagged = np.zeros(len(index))
        rib_all = np.zeros(len(index))
        any_rib_target = False
        for section in opts["pipe_sections"]:
            ambient = self._resolve_series(prepared, section["ambient_temperature_C"]).to_numpy(dtype=float)
            loss, loss_op, _ = dhw_section_loss(
                hours=h_arr,
                tapping=tapping,
                circulation_op_h=op_arr,
                theta_hot=hot,
                delta_theta_w=float(opts["dhw_return_deltaT_K"]),
                ambient=ambient,
                psi=float(section["linear_thermal_transmittance_W_mK"]),
                length_m=float(section["length_m"]) + float(section["equivalent_length_m"]),
                circulating=bool(section["circulating"]),
                water_volume_m3=float(section["pipe_volume_m3"]),
                theta_avg_override=override,
            )
            total += loss
            if bool(section["recoverable"]):
                recoverable += loss                                    # Formulae (12)-(13)
            rib_all += loss_op
            if bool(section["ribbon_target"]):
                any_rib_target = True
                rib_flagged += loss_op
        zero = pd.Series(0.0, index=index)
        return {
            "Q_loss_kWh": pd.Series(total, index=index),
            "Q_loss_recoverable_kWh": pd.Series(recoverable, index=index),
            "Q_stub_kWh": zero,
            # Formula (26): ribbon heater = Formula (7) loss of the hot-water pipes
            "Q_rib_kWh": pd.Series(rib_flagged if any_rib_target else rib_all, index=index),
        }

    def _dhw_standby_loss(
        self,
        prepared: pd.DataFrame,
        mean_temp: pd.Series,
        op_hours: pd.Series,
        non_op_hours: pd.Series,
        hours: pd.Series,
        length: float,
        psi: float,
        ambient: pd.Series,
        section: dict[str, Any],
    ) -> pd.Series:
        """Eq.(10), via Eq.(11)-(14): circulation-loop DHW loss while idle.

        theta_W,avg,begin for each idle interval is chained from the previous
        idle hour's decayed end temperature (theta_W,dis,atap), not reset to
        the operating mean on every idle row: a pipe idle for several
        consecutive hours keeps cooling, it does not jump back to its hot
        operating temperature at the start of every hour-bin. The chain
        restarts at the operating mean (Eq.2) the first idle hour after a
        tap. This needs a sequential pass over the timeseries (Eq.11's
        theta_W,dis,atap of one interval feeds the next as theta_W,avg,begin),
        which cannot be vectorised like the rest of this module.

        A caller-supplied "theta_W_avg_C" column (Table 10-style override)
        bypasses the decay model entirely and is used directly as theta_W,avg.

        Returns 0 when the section carries no pipe thermal-mass data
        (pipe_volume_m3 and pipe_mass_kg both 0) and no override is given:
        Eq.(11)-(14) are undefined without it, and guessing a value here
        would repeat the Eq.(15) mix-up this method replaces.
        """

        index = mean_temp.index
        if "theta_W_avg_C" in prepared.columns:
            theta_avg = prepared["theta_W_avg_C"].astype(float)
            delta_standby = (theta_avg - ambient).clip(lower=0.0)
            return psi * length * delta_standby * non_op_hours / 1000.0

        volume_m3 = float(section["pipe_volume_m3"])
        mass_kg = float(section["pipe_mass_kg"])
        if volume_m3 <= _KWH_EPS and mass_kg <= _KWH_EPS:
            return pd.Series(0.0, index=index)

        specific_heat = float(section["pipe_specific_heat_kWh_kgK"])
        hot_water = _series_from_aliases(
            prepared,
            ["theta_W_dis_hot_C", "T_W_supply_C", "dhw_temperature_C"],
            default=self.services["W"]["dhw_temperature_C"],
        ).astype(float)

        thermal_capacitance_kWh_K = (
            _WATER_SPECIFIC_HEAT_KWH_KGK * _WATER_DENSITY_KG_M3 * volume_m3
            + specific_heat * mass_kg
        )
        delta_full = (hot_water - ambient).clip(lower=_KWH_EPS)  # Eq.(12) denominator term
        q_L_kW = psi * delta_full * length / 1000.0  # Eq.(13) q_i * L_i, in kW
        if thermal_capacitance_kWh_K <= _KWH_EPS:
            c_i_per_h = pd.Series(np.inf, index=index)  # effectively instant decay
        else:
            c_i_per_h = (q_L_kW / thermal_capacitance_kWh_K) / delta_full  # Eq.(12) / t_atap

        n = len(index)
        op_arr = op_hours.to_numpy(dtype=float)
        non_op_arr = non_op_hours.to_numpy(dtype=float)
        mean_arr = mean_temp.to_numpy(dtype=float)
        ambient_arr = ambient.to_numpy(dtype=float)
        c_i_per_h_arr = c_i_per_h.to_numpy(dtype=float)

        loss = np.zeros(n, dtype=float)
        carry_temp: float | None = None  # theta_W,dis,atap of the previous idle hour
        for i in range(n):
            if op_arr[i] > _KWH_EPS:
                carry_temp = None  # tapping resets the chain
            if non_op_arr[i] <= _KWH_EPS:
                continue
            begin_temp = mean_arr[i] if carry_temp is None else carry_temp
            t_atap = non_op_arr[i]
            c_i = min(c_i_per_h_arr[i] * t_atap, 50.0)  # cap: avoid exp() under/overflow
            theta_atap = ambient_arr[i] + (begin_temp - ambient_arr[i]) * np.exp(-c_i)  # Eq.(11)
            theta_avg_i = (begin_temp + theta_atap) / 2.0  # Eq.(14)
            loss[i] = psi * length * max(theta_avg_i - ambient_arr[i], 0.0) * t_atap / 1000.0  # Eq.(7)/(10)
            carry_temp = theta_atap

        return pd.Series(loss, index=index)

    def _resolve_series(self, prepared: pd.DataFrame, value: Any) -> pd.Series:
        if isinstance(value, str):
            if value not in prepared.columns:
                raise KeyError(
                    f"ambient_temperature_C references column {value!r}, "
                    "which is not present in the input data."
                )
            return prepared[value].astype(float)
        return pd.Series(float(value), index=prepared.index)

    def _dhw_stub_loss(
        self, prepared: pd.DataFrame, op_hours: pd.Series, opts: dict[str, Any]
    ) -> pd.Series:
        """Eq.(8)-(9): additional loss of open-circuited DHW stubs while tapping."""

        volume_m3 = float(opts["stub_volume_m3"])
        if volume_m3 <= _KWH_EPS:
            return pd.Series(0.0, index=op_hours.index)

        ambient = self._resolve_series(prepared, opts["stub_ambient_temperature_C"])
        hot_water = _series_from_aliases(
            prepared,
            ["theta_W_dis_hot_C", "T_W_supply_C", "dhw_temperature_C"],
            default=self.services["W"]["dhw_temperature_C"],
        ).astype(float)

        # Eq.(9): mass flow of hot water in the open-circuited stub(s) during
        # tapping [kg/h], from the stub pipe volume, water density and the
        # number of tappings per hour. "taps_per_hour" is a single configured
        # value by default (Table 6's n_tap is a per-zone-and-time-step
        # input); a "n_tap_W" column, if supplied, overrides it with a real
        # per-interval tapping-count profile.
        taps_per_hour = (
            prepared["n_tap_W"].astype(float)
            if "n_tap_W" in prepared.columns
            else float(opts["taps_per_hour"])
        )
        m_stub_kg_h = volume_m3 * _WATER_DENSITY_KG_M3 * taps_per_hour
        delta = (hot_water - ambient).clip(lower=0.0)
        return m_stub_kg_h * _WATER_SPECIFIC_HEAT_KWH_KGK * delta * op_hours

    def _part_load(
        self,
        q_out: pd.Series,
        hours: pd.Series,
        op_hours: pd.Series,
        opts: dict[str, Any],
    ) -> pd.Series:
        mode = opts["part_load_mode"]
        if mode == "constant_when_on":
            return pd.Series(1.0, index=q_out.index).where(op_hours > _KWH_EPS, 0.0)

        nominal = float(opts["nominal_power_kW"])
        if nominal <= _KWH_EPS:
            power = q_out / hours.replace(0.0, np.nan)
            nominal = max(float(power.max(skipna=True) or 0.0), _KWH_EPS)
        beta = q_out / hours.replace(0.0, np.nan) / nominal
        beta = beta.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)
        return beta.where(op_hours > _KWH_EPS, 0.0)

    def _pump_auxiliary(
        self,
        q_out: pd.Series,
        hours: pd.Series,
        op_hours: pd.Series,
        beta: pd.Series,
        opts: dict[str, Any],
        service: str,
    ) -> dict[str, pd.Series | float]:
        design_flow = self._design_flow(q_out, hours, opts)
        delta_p = self._design_delta_pressure(opts)
        p_hydr = delta_p * design_flow / 3600.0
        if p_hydr <= _KWH_EPS or design_flow <= _KWH_EPS or delta_p <= _KWH_EPS:
            zero = pd.Series(0.0, index=q_out.index)
            return {
                "W_hydr_kWh": zero,
                "W_aux_kWh": zero,
                "epsilon": zero,
                "P_hydr_des_kW": 0.0,
                "delta_p_des_kPa": delta_p,
                "design_flow_m3_h": design_flow,
            }

        epsilon = self._pump_expenditure_factor(beta, p_hydr, opts, service)
        w_hydr = p_hydr * beta * op_hours * float(opts["hydraulic_correction_factor"])
        w_aux = w_hydr * epsilon

        pump_mode = opts.get("pump_mode")
        if pump_mode is not None:
            # Eq.(29)/(30): intermittent circulation-pump operation in space
            # heating/cooling systems has a setback phase (minimum speed, a
            # 30% mean pump efficiency is assumed) and a boost phase (full
            # electrical design power), on top of the regular mode above.
            mode = pump_mode.reindex(q_out.index).astype(str).str.lower()
            is_setback = mode == "setback"
            is_boost = mode == "boost"
            w_setback = p_hydr * hours
            w_boost = 3.3 * p_hydr * hours
            w_hydr = w_hydr.where(~is_setback, w_setback).where(~is_boost, w_boost)
            w_aux = w_aux.where(~is_setback, w_setback).where(~is_boost, w_boost)

        return {
            "W_hydr_kWh": w_hydr,
            "W_aux_kWh": w_aux,
            "epsilon": epsilon,
            "P_hydr_des_kW": p_hydr,
            "delta_p_des_kPa": delta_p,
            "design_flow_m3_h": design_flow,
        }

    def _design_flow(
        self, q_out: pd.Series, hours: pd.Series, opts: dict[str, Any]
    ) -> float:
        direct = float(opts["design_flow_m3_h"])
        if direct > _KWH_EPS:
            return direct

        nominal_power = float(opts["nominal_power_kW"])
        if nominal_power <= _KWH_EPS:
            power = q_out / hours.replace(0.0, np.nan)
            nominal_power = max(float(power.max(skipna=True) or 0.0), 0.0)
        if nominal_power <= _KWH_EPS:
            return 0.0
        return nominal_power / (
            _WATER_HEAT_CAPACITY_DENSITY_KWH_M3K * float(opts["design_deltaT_K"])
        )

    def _design_delta_pressure(self, opts: dict[str, Any]) -> float:
        direct = float(opts["design_delta_pressure_kPa"])
        if direct > _KWH_EPS:
            return direct
        return (
            (1.0 + float(opts["resistance_ratio"]))
            * float(opts["pressure_loss_per_m_kPa"])
            * float(opts["max_length_m"])
            + float(opts["additional_pressure_kPa"])
        )

    def _pump_expenditure_factor(
        self,
        beta: pd.Series,
        p_hydr_kW: float,
        opts: dict[str, Any],
        service: str,
    ) -> pd.Series:
        cp1, cp2 = _pump_control_constants(service, int(opts["pump_control_code"]))
        f_e, eei_override = self._pump_efficiency_factor(p_hydr_kW, opts)
        eei = eei_override if eei_override is not None else float(opts["eei"])
        beta_pos = beta.where(beta > _KWH_EPS, np.nan)
        epsilon = f_e * (cp1 + cp2 / beta_pos) * eei / 0.25
        return epsilon.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def _pump_efficiency_factor(
        self, p_hydr_kW: float, opts: dict[str, Any]
    ) -> tuple[float, float | None]:
        label_power = float(opts["pump_label_power_kW"])
        if label_power > _KWH_EPS:
            return label_power / p_hydr_kW, None  # Eq.(28): existing installation

        p_hydr_W = p_hydr_kW * 1000.0
        # ISO 52032-1 6.4.5: Formula (21) is for circulation pumps (wet rotor) only; a
        # dry running pump takes Formula (22) with EEI = 0.25 at any hydraulic power
        if opts.get("pump_type") != "dry_running" and 1.0 < p_hydr_W < 2500.0:
            # Eq.(26): EU Regulation 622/2012 reference power for wet-running
            # circulation pumps. The formula is evaluated in W (the "17"
            # constant is not scale-invariant); the final x1000 conversion to
            # kW in the standard cancels in this ratio, so it is omitted here.
            p_ref_W = 1.7 * p_hydr_W + 17.0 * (1.0 - np.exp(-0.3 * p_hydr_W))
            return float(p_ref_W / p_hydr_W), None

        # Eq.(27): all other pumps. The standard requires EEI = 0.25 here,
        # which makes the EEI/0.25 term in Eq.(24) equal to 1.
        b = float(opts["pump_selection_factor"])
        f_e = (1.25 + (0.2 / p_hydr_kW) ** 0.5) * b
        return float(f_e), 0.25

    def quality_control_report(self, result: DistributionSimulationResult) -> pd.DataFrame:
        """Clause 7 report (EN 15316-3 / ISO 52032-1), one row per configured service.

        Physical pipe lengths per section (L_V, L_S, L_A from the section labels ``section``
        or ``name``; unlabelled sections in L_other) and the total equivalent length L_equi
        of fittings (used with L in Formula 7, not a pipe length), thermal loss Q_dis,ls, auxiliary energy
        W_dis, expenditure factor epsilon_dis and mean part load beta_dis (weighted with the
        operation time), hydraulic balancing (f_HB from ``hydraulic_correction_factor``:
        1.00 balanced, 1.15 not balanced, Table B.15; ``hydraulically_balanced`` if given).
        """

        rows = []
        summary = result.summary
        names = {"H": "heating", "C": "cooling", "W": "dhw"}
        for p, name in names.items():
            opts = self.services[p]
            raw = self.input_data.get(name, self.input_data.get("domestic_hot_water", {}) if p == "W" else {}) or {}
            if not opts["pipe_sections"] and not raw:
                continue
            # physical pipe lengths per section (clause 7); the equivalent lengths of
            # valves, hangers ... (used together with L in Formula 7) are reported apart
            lengths = {"L_V_m": 0.0, "L_S_m": 0.0, "L_A_m": 0.0, "L_other_m": 0.0, "L_equi_m": 0.0}
            for sec in opts["pipe_sections"]:
                key = f"L_{sec['section'].upper()}_m" if sec["section"].upper() in {"V", "S", "A"} else "L_other_m"
                lengths[key] += float(sec["length_m"])
                lengths["L_equi_m"] += float(sec["equivalent_length_m"])
            f_hb = float(opts["hydraulic_correction_factor"])
            balanced = raw.get("hydraulically_balanced")
            rows.append({
                "service": name,
                "method": self.method,
                **lengths,
                "Q_dis_ls_kWh": summary.get(f"Q{p}_dis_ls_kWh", 0.0),
                "W_dis_aux_kWh": summary.get(f"W{p}_dis_aux_kWh", 0.0),
                "epsilon_dis_mean": summary.get(f"epsilon_{p}_dis_mean", 0.0),
                "beta_dis_mean": summary.get(f"beta_{p}_dis_mean", 0.0),
                "f_HCW_corr": f_hb,
                "hydraulically_balanced": bool(balanced) if balanced is not None else f_hb <= 1.0 + 1e-9,
            })
        return pd.DataFrame(rows)

    def _time_step_hours(self, df: pd.DataFrame) -> pd.Series:
        step = _series_from_aliases(df, ["time_step_hours", "dt_h"], default=np.nan)
        if not step.isna().all():
            return step.astype(float).clip(lower=0.0)

        if isinstance(df.index, pd.DatetimeIndex) and len(df.index) > 1:
            diffs = df.index.to_series().diff().dt.total_seconds().dropna() / 3600.0
            if not diffs.empty and np.isfinite(diffs.median()) and diffs.median() > 0:
                return pd.Series(float(diffs.median()), index=df.index)

        return pd.Series(self.default_time_step_h, index=df.index)

    def _summarize(self, results: pd.DataFrame) -> dict[str, float]:
        def s(col: str) -> float:
            return float(results[col].sum()) if col in results else 0.0

        summary: dict[str, float] = {}
        for prefix in ["H", "C", "W"]:
            q_out = s(f"Q_{prefix}_dis_out_kWh")
            q_in = s(f"Q_{prefix}_dis_in_kWh")
            q_ls = s(f"Q_{prefix}_dis_ls_kWh")
            w_aux = s(f"W_{prefix}_dis_aux_kWh")
            summary.update(
                {
                    f"Q{prefix}_dis_out_kWh": q_out,
                    f"Q{prefix}_dis_ls_kWh": q_ls,
                    f"Q{prefix}_dis_th_rbl_kWh": s(f"Q_{prefix}_dis_th_rbl_kWh"),
                    f"W{prefix}_dis_aux_kWh": w_aux,
                    f"Q{prefix}_dis_aux_rbl_kWh": s(f"Q_{prefix}_dis_aux_rbl_kWh"),
                    f"Q{prefix}_dis_aux_rvd_kWh": s(f"Q_{prefix}_dis_aux_rvd_kWh"),
                    f"Q{prefix}_dis_rbl_kWh": s(f"Q_{prefix}_dis_rbl_kWh"),
                    f"Q{prefix}_dis_in_kWh": q_in,
                    f"e_{prefix}_dis_an": _ratio(q_in, q_out),
                    f"beta_{prefix}_dis_mean": _weighted_mean(
                        results[f"beta_{prefix}_dis"], results[f"t_{prefix}_dis_op_h"]
                    ),
                    f"epsilon_{prefix}_dis_mean": _weighted_mean(
                        results[f"epsilon_{prefix}_dis"], results[f"t_{prefix}_dis_op_h"]
                    ),
                    f"t_{prefix}_dis_op_h": s(f"t_{prefix}_dis_op_h"),
                }
            )
        summary["QW_dis_stub_kWh"] = s("Q_W_dis_stub_kWh")
        if "W_W_dis_rib_kWh" in results:
            summary["WW_dis_rib_kWh"] = s("W_W_dis_rib_kWh")

        summary["Q_dis_ls_kWh"] = (
            summary["QH_dis_ls_kWh"]
            + summary["QC_dis_ls_kWh"]
            + summary["QW_dis_ls_kWh"]
        )
        summary["W_dis_aux_kWh"] = (
            summary["WH_dis_aux_kWh"]
            + summary["WC_dis_aux_kWh"]
            + summary["WW_dis_aux_kWh"]
        )
        summary["Q_dis_rbl_kWh"] = (
            summary["QH_dis_rbl_kWh"]
            + summary["QC_dis_rbl_kWh"]
            + summary["QW_dis_rbl_kWh"]
        )
        return summary


def _section_options(data: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(data or {})
    psi = cfg.get("linear_thermal_transmittance_W_mK", cfg.get("psi_W_mK"))
    if psi is None:
        # Formulae (3)-(6) (EN 15316-3 = ISO 52032-1) from the pipe geometry, if given
        from .distribution_52032_1 import psi_from_section

        psi = psi_from_section(cfg)
    return {
        # section label (V, S, A ...) for the clause 7 report; no effect on the results
        "section": str(cfg.get("section", cfg.get("name", ""))),
        "length_m": max(float(cfg.get("length_m", 0.0)), 0.0),
        "equivalent_length_m": max(float(cfg.get("equivalent_length_m", 0.0)), 0.0),
        "linear_thermal_transmittance_W_mK": max(float(psi or 0.0), 0.0),
        # A number is a constant ambient temperature; a string names a column
        # in the input timeseries, for EN 15316-3 Table 10's "Varying: YES"
        # ambient temperatures (e.g. different value in/out of heating season).
        "ambient_temperature_C": cfg.get("ambient_temperature_C", 20.0),
        "recoverable": bool(cfg.get("recoverable", True)),
        # DHW only. False = distribution pipe without circulation (a branch or
        # stub run): EN 15316-3 Eq.(15) applies for its whole duration, not
        # just while not tapping.
        "circulating": bool(cfg.get("circulating", True)),
        # DHW only, used by Eq.(31) (ribbon heater): if no section in the
        # service is flagged, Eq.(31) falls back to the service's total
        # operating-time loss.
        "ribbon_target": bool(cfg.get("ribbon_target", False)),
        # DHW circulating sections only, for Eq.(11)-(14)'s standby decay
        # (see _dhw_standby_loss). All default to 0 - i.e. no standby loss is
        # added unless real pipe thermal-mass data is supplied.
        "pipe_volume_m3": max(float(cfg.get("pipe_volume_m3", 0.0)), 0.0),
        "pipe_mass_kg": max(float(cfg.get("pipe_mass_kg", 0.0)), 0.0),
        "pipe_specific_heat_kWh_kgK": max(
            float(cfg.get("pipe_specific_heat_kWh_kgK", 0.0)), 0.0
        ),
    }


def _series_from_aliases(
    df: pd.DataFrame, aliases: list[str], default: Any | None
) -> pd.Series | None:
    for name in aliases:
        if name in df.columns:
            return df[name]
    if default is None:
        return None
    if isinstance(default, pd.Series):
        return default.reindex(df.index)
    return pd.Series(default, index=df.index)


def _positive_float(value: Any, name: str) -> float:
    value = float(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _pump_type(value: Any) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if v not in {"wet_rotor", "dry_running"}:
        raise ValueError(f"pump_type must be 'wet_rotor' or 'dry_running', got {value!r}")
    return v


def _fraction(value: Any, name: str) -> float:
    try:
        fraction = float(value)
    except Exception as exc:  # pragma: no cover - defensive type context
        raise ValueError(f"{name} must be a fraction between 0 and 1.") from exc
    return float(np.clip(fraction, 0.0, 1.0))


def _pump_control_constants(service: str, control_code: int) -> tuple[float, float]:
    # Table B.5 (heating) defines codes 0, 3 AND 4. Tables B.6 (cooling) and
    # B.7 (DHW) define ONLY codes 0 and 3 - any other code (including 4, used
    # for heating's variable-Delta-p-variable control) falls back to the
    # table's "controlled" (code 3) constants, since the standard gives no
    # values for it there.
    if service == "H":
        return {0: (0.25, 0.75), 3: (0.75, 0.25), 4: (0.90, 0.10)}.get(
            control_code, (0.90, 0.10)
        )
    if service == "C":
        return {0: (0.25, 0.75), 3: (0.85, 0.15)}.get(control_code, (0.85, 0.15))
    return {0: (0.25, 0.94), 3: (0.50, 0.63)}.get(control_code, (0.50, 0.63))


def _ratio(numerator: float, denominator: float) -> float:
    if abs(denominator) <= _KWH_EPS:
        return float("nan")
    return float(numerator / denominator)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.Series(values, dtype=float)
    w = pd.Series(weights, dtype=float).clip(lower=0.0)
    mask = v.notna() & w.notna()
    if not mask.any() or float(w[mask].sum()) <= _KWH_EPS:
        return float(v[mask].mean()) if mask.any() else 0.0
    return float(np.average(v[mask], weights=w[mask]))
