"""Run one engine revision against the preserved Phase A2 input and reference outputs."""

import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd

from pybuildingenergy.source import utils

from .extract import HERE, source_file, source_manifest, write_json
from .phase_a2 import _write_trace, common_hours, read_hourly
from .phase_a2_rc import RCTrace
from .report import heating_totals
from .simulate import simulate
from .weather import load_pvgis


def run(case, phase_a, phase_a2, source, output, native_ground=False, engine_revision=None,
        native_reference=None):
    inputs = phase_a2 / "corrected_pybuildingenergy_input.json"
    config = json.loads(inputs.read_text(encoding="utf-8"))
    reference = read_hourly(phase_a / "edilclima_hourly_reference.csv")
    weather_audit = read_hourly(phase_a / "weather_hourly_audit.csv")
    a2_case = "native_ground" if native_ground else "corrected"
    a2_heating_file = phase_a2 / "sensitivity_hourly.csv"
    a2_heating = read_hourly(a2_heating_file)[f"{a2_case}_heating_W"]
    weather_file = source_file(source, "tmy*.csv")
    weather, _ = load_pvgis(weather_file, config["calendar_year"])
    if not all(data.index.equals(weather.index) for data in (reference, weather_audit, a2_heating)):
        raise ValueError("The historical reference and simulation inputs have different hourly indices")

    probe = RCTrace()
    result = simulate(weather, config, "native_ground" if native_ground else "baseline", trace=probe)
    output = output / case
    output.mkdir(parents=True, exist_ok=True)
    trace = _write_trace(probe, result, output, case)
    capacity = config["building"]["building_parameters"]["system_capacities"]["heating_capacity"]
    pad = 1e-4
    setpoint = config["building"]["building_parameters"]["temperature_setpoints"]["heating_setpoint"]
    area = config["building"]["building"]["net_floor_area"]
    heat = result.Q_H
    result.assign(reference_heating_W=reference.Carico.clip(lower=0), a2_heating_W=a2_heating,
                  delta_from_a2_W=heat - a2_heating).to_csv(output / "hourly.csv", float_format="%.10f")
    summaries = []
    comparators = {"EC700": reference.Carico.clip(lower=0), f"A2_{a2_case}": a2_heating}
    for label, loads in comparators.items():
        totals = heating_totals(pd.DataFrame({"EC_heating_W": loads, "PBE_heating_W": heat}), area)
        totals = totals.rename(columns={key: key.replace("Edilclima_", "reference_") for key in totals if key.startswith("Edilclima_")})
        summaries.append(totals.assign(reference=label))
    pd.concat(summaries).to_csv(output / "heating_metrics.csv", float_format="%.10f")

    # Use the same common hours for the EC700, corrected Phase A2 and new case
    # unless the historical native-ground variant lacks a saved RC trace.
    a2_trace_file = phase_a2 / "corrected_energy_balance.csv"
    runs, traces = {case: result}, {case: trace}
    additional_sources = []
    if native_ground and native_reference is not None:
        hourly_file = native_reference / "hourly.csv"
        trace_file = native_reference / "ground_only_energy_balance.csv"
        replay = read_hourly(hourly_file)
        replay_trace = read_hourly(trace_file)
        if not replay.index.equals(weather.index) or not replay_trace.index.equals(weather.index):
            raise ValueError("The A2 native temperature replay has a different hourly index")
        np.testing.assert_allclose(replay.Q_H, a2_heating, rtol=0, atol=2e-6)
        runs["A2_native_ground"] = replay
        traces["A2_native_ground"] = replay_trace
        additional_sources.extend([hourly_file, trace_file, native_reference / "manifest.json"])
    elif not native_ground:
        a2_trace = read_hourly(a2_trace_file)
        # Phase A2 only changed mass in this reference. Its solar and weather
        # forcing are identical to the preserved Phase A solver inputs.
        a2_forcing = read_hourly(phase_a / "pybuildingenergy_hourly.csv")[["Q_solar_gains", "T_ext"]]
        runs["A2_corrected"] = a2_forcing.assign(Q_H=a2_heating)
        traces["A2_corrected"] = a2_trace
        additional_sources.extend([a2_trace_file, phase_a / "pybuildingenergy_hourly.csv"])
    common, quantities = common_hours(reference, weather_audit, runs, traces, capacity)
    common.to_csv(output / "common_hours.csv", float_format="%.10f")
    quantities.to_csv(output / "common_hour_metrics.csv", index=False, float_format="%.10f")

    controls = {}
    for label, power in {**comparators, case: heat}.items():
        controls[label] = {"peak_W": float(power.max()), "first_peak": str(power.idxmax()),
                           "hours_at_capacity": int((power >= capacity - pad).sum())}
    controls[case]["unconstrained_operative_max_error_K"] = float(
        (trace.operative_C[heat.between(pad, capacity - pad)] - setpoint).abs().max())
    balance = {}
    for field in ("matrix_max_abs_residual_W", "air_residual_W", "max_abs_surface_residual_W", "whole_network_residual_W",
                  "storage_reporting_error_W", "max_link_conductance_asymmetry_W_K"):
        series = trace[field]
        balance[field] = {"max_abs": float(series.abs().max()), "mae": float(series.abs().mean())}
    balance["whole_network_residual_kWh"] = float(trace.whole_network_residual_W.sum() / 1000)
    write_json(output / "verification.json", {"controls": controls, "balance": balance, "common_hours": len(common),
        "delta_annual_from_a2_kWh": float((heat - a2_heating).sum() / 1000),
        "peak_hourly_delta_from_a2_W": float((heat - a2_heating).abs().max())})

    harness_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parents[1], text=True).strip()
    write_json(output / "manifest.json", {"harness_git_head": harness_revision,
        "engine_revision": engine_revision or harness_revision, "engine": source_manifest([Path(utils.__file__)]),
        "python": platform.python_version(), "ground": "native" if native_ground else "preserved A2 proxy",
        "sources": source_manifest([inputs, phase_a / "edilclima_hourly_reference.csv", phase_a / "weather_hourly_audit.csv",
                                    phase_a / "run_manifest.json", phase_a2 / "phase_a2_manifest.json", a2_heating_file,
                                    weather_file, *additional_sources])})
    print(f"{case}: {heat.sum() / 1000:,.6f} kWh, peak {heat.max():,.2f} W, "
          f"physical closure {max(np.abs(trace.whole_network_residual_W)):.6g} W", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("shutter_only", "storage_only", "ground_only", "combined", "combined_native"))
    parser.add_argument("--phase-a", type=Path, default=HERE / "output" / "phase_a_original")
    parser.add_argument("--phase-a2", type=Path, default=HERE / "output" / "phase_a2")
    parser.add_argument("--source", type=Path, default=HERE / "data" / "source")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "phase_a3")
    parser.add_argument("--engine-revision", help="Git revision or composition of an isolated engine checkout")
    parser.add_argument("--native-reference", type=Path, help="directory containing a Phase A2 native ground replay")
    args = parser.parse_args()
    run(args.case, args.phase_a, args.phase_a2, args.source, args.output,
        native_ground=args.case in ("ground_only", "combined_native"), engine_revision=args.engine_revision,
        native_reference=args.native_reference)
