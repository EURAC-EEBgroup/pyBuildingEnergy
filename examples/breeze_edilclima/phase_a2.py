"""Run the bounded Phase A2 diagnostics from saved Phase A artifacts."""

import argparse
from copy import deepcopy
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from pybuildingenergy.source import utils

from .extract import HERE, source_file, source_manifest, write_json
from .mapping import report_mass
from .phase_a2_audit import audit_saved
from .phase_a2_rc import RCTrace
from .report import heating_totals, metrics
from .simulate import simulate
from .weather import load_pvgis, simulation_weather


CASE_DESCRIPTIONS = {
    "original": "Preserve the 15,104.37 kWh Phase A case",
    "report_classes": "Report hourly classes with Phase A capacities",
    "report_capacities": "Report hourly capacities with Phase A classes",
    "corrected": "Both verified mass mapping corrections, still using operative control",
    "material_resistance": "Preserve wall and roof material resistance with the solver Table 25 films",
    "inside_tarp": "Use the optional temperature-dependent TARP interior convection model",
    "convective_heating_limit": "Apply all heating to the zone air as a limiting case of radiant load allocation",
    "native_ground": "Library's native ground resistance and virtual temperature instead of the declared proxy",
    "pvgis_longwave": "Use the dynamic exterior longwave model and sky temperature from supplied PVGIS IR(h)",
    "explicit_inside_faces": "Replace the lumped same-zone mass with insulated-midplane internal faces",
}


def opaque_codes(model):
    return {f"opaque_{row['id']}": row["construction_id"] for row in model["surfaces"] if row["kind"] == "opaque"}


def mass_case(config, model, report, fields):
    result = deepcopy(config)
    codes = opaque_codes(model)
    for surface in result["building"]["building_surface"]:
        code = codes.get(surface["name"])
        if code is not None:
            mapped = report_mass(code, surface["boundary"], report)
            surface.update({field: mapped[field] for field in fields})
    return result


def _film_resistance(surface, inside):
    keys = utils._HEAT_TRANSFER_COEFFICIENT_KEYS[:2] if inside else utils._HEAT_TRANSFER_COEFFICIENT_KEYS[2:]
    utils._apply_surface_heat_transfer_defaults(surface)
    return 1 / sum(surface[key] for key in keys)


def diagnostic_case(name, corrected, model, audit):
    result = deepcopy(corrected)
    if name == "inside_tarp":
        result["solver"]["internal_convection_model"] = "tarp"
    elif name == "convective_heating_limit":
        result["solver"]["f_H_c"] = 1.0
    elif name == "pvgis_longwave":
        result["solver"].update(external_radiation_model="dynamic", sky_temperature_model="epw_ir")
    elif name in ("material_resistance", "explicit_inside_faces"):
        r_layers = audit.loc[audit.material_R_m2K_W.notna()].set_index("construction_id")["material_R_m2K_W"]
        codes = opaque_codes(model)
        for surface in result["building"]["building_surface"]:
            code = codes.get(surface["name"])
            if name == "material_resistance" and code in (1, 3):
                resistance = r_layers[code] + _film_resistance(surface, inside=True) + _film_resistance(surface, inside=False)
                surface["u_value"] = 1 / resistance
            if name == "explicit_inside_faces" and surface["boundary"] == "ADIABATIC":
                direction = "downwards" if code == 16 else "upwards" if code == 14 else "horizontal"
                # The single-zone API can solve an opaque face with zero outside
                # convection, radiation and absorption. The negligible positive
                # view factor avoids the historical zero-view horizontal slab inference.
                surface.update(boundary="EXTERNAL", zone="same-zone internal mass", sky_view_factor=1e-12,
                               convective_heat_transfer_coefficient_external=0.0,
                               radiative_heat_transfer_coefficient_external=0.0, solar_absorptance=0.0,
                               internal_heat_flow_direction=direction)
                surface["u_value"] = 1 / (0.5 * r_layers[code] + _film_resistance(surface, inside=True))
    return result


def read_hourly(path):
    data = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    if not data.index.is_unique or len(data) != 8760:
        raise ValueError(f"Expected a unique complete Phase A year at {path}")
    return data


def common_hours(reference, weather_audit, runs, traces, capacity):
    common = reference.Carico.between(1e-4, capacity - 1e-4)
    for run in runs.values():
        common &= run.Q_H.between(1e-4, capacity - 1e-4)
    mask = common.index[common]
    ec = reference.loc[mask]
    base = pd.DataFrame({"heating_W": ec.Carico, "air_C": ec.TempInterna, "mean_radiant_C": ec.TempMediaRad,
                         "operative_C": (ec.TempInterna + ec.TempMediaRad) / 2,
                         "outdoor_C": weather_audit.loc[mask, "EC_TEMP"], "window_solar_W": ec.Qsol_w})
    selected = {"EC": base}
    for name in runs:
        r = runs[name].loc[mask]
        nodes = traces[name].loc[mask]
        selected[name] = nodes[["air_C", "mean_radiant_C", "operative_C"]].assign(
            heating_W=r.Q_H, outdoor_C=r.T_ext, window_solar_W=r.Q_solar_gains)
    for frame in selected.values():
        frame["air_minus_radiant_K"] = frame.air_C - frame.mean_radiant_C
        frame["operative_minus_setpoint_K"] = frame.operative_C - ec.TempSetPointH
    joined = pd.concat([frame.add_prefix(f"{name}_") for name, frame in selected.items()], axis=1)
    rows = [{"case": name, "quantity": col, "mean": frame[col].mean(), "min": frame[col].min(), "max": frame[col].max(),
             **metrics(base[col], frame[col], normalize=False)} for name, frame in selected.items() for col in base.columns]
    return joined, pd.DataFrame(rows)


def _write_trace(trace, result, destination, name):
    values, temperatures, residual, nodes = trace.frames()
    if not values.index.equals(result.index):
        raise ValueError(f"RC observations are missing or misaligned for {name}")
    values["reported_air_minus_selected_K"] = result.T_air - values.air_C
    values["reported_op_minus_selected_K"] = result.T_op - values.operative_C
    values["reported_opaque_minus_selected_W"] = result.Q_tr_opaque - values.inside_opaque_W_actual
    values["reported_openings_minus_selected_W"] = result.Q_tr_window - values.inside_openings_W_actual
    values["reported_ground_minus_selected_W"] = result.Q_ground - values.inside_ground_W_actual
    values["reported_ventilation_minus_selected_W"] = result.Q_ve - values.ventilation_out_W_actual
    values["storage_reporting_error_W"] = values.reported_storage_W - values.physical_storage_W
    for key, frame in (("energy_balance", values), ("node_temperatures", temperatures), ("node_residuals", residual)):
        frame.to_csv(destination / f"{name}_{key}.csv", float_format="%.10f")
    nodes.to_csv(destination / f"{name}_node_index.csv", index=False, float_format="%.10f")
    return values


def run(phase_a, source, output):
    model, base, report, audit = audit_saved(phase_a, source, output)
    original = read_hourly(phase_a / "pybuildingenergy_hourly.csv")
    reference = read_hourly(phase_a / "edilclima_hourly_reference.csv")
    weather_audit = read_hourly(phase_a / "weather_hourly_audit.csv")
    weather_path = source_file(source, "tmy*.csv")
    weather, _ = load_pvgis(weather_path, base["calendar_year"])
    if not all(df.index.equals(weather.index) for df in (original, reference, weather_audit)):
        raise ValueError("Phase A hourly artifacts disagree on timestamps")
    if not np.isclose(original.Q_H.sum() / 1000, 15104.370864219, atol=1e-5, rtol=0):
        raise ValueError("Use the preserved original Phase A simulation as the Phase A2 source")
    prepared = simulation_weather(weather, base)
    classes = ["construction_class"]
    capacities = ["thermal_capacity"]
    corrected = mass_case(base, model, report, classes + capacities)
    write_json(output / "corrected_pybuildingenergy_input.json", corrected)

    cases = {"original": base, "report_classes": mass_case(base, model, report, classes),
             "report_capacities": mass_case(base, model, report, capacities), "corrected": corrected}
    cases.update({name: diagnostic_case(name, corrected, model, audit) for name in CASE_DESCRIPTIONS if name not in cases})
    series = {"reference_heating_W": reference.Carico.clip(lower=0)}
    tables, runs, traces = [], {}, {}
    area = base["building"]["building"]["net_floor_area"]
    source_by_case = {name: "original" if name in ("original", "report_classes", "report_capacities", "corrected") else "corrected"
                      for name in cases}
    for name, config in cases.items():
        probe = RCTrace() if name in ("original", "corrected") else None
        result = simulate(weather, config, "native_ground" if name == "native_ground" else "baseline",
                          trace=probe, prepared_weather=prepared)
        if name == "original":
            np.testing.assert_allclose(result.Q_H, original.Q_H, rtol=0, atol=2e-6)
        if probe is not None:
            runs[name] = result
            traces[name] = _write_trace(probe, result, output, name)
        series[f"{name}_heating_W"] = result.Q_H
        series[f"{name}_residual_W"] = result.Q_H - series["reference_heating_W"]
        summary = heating_totals(pd.DataFrame({"EC_heating_W": series["reference_heating_W"], "PBE_heating_W": result.Q_H}), area)
        tables.append(summary.reset_index().assign(case=name, compared_with=source_by_case[name]))
        print(f"{name}: {result.Q_H.sum() / 1000:,.2f} kWh", flush=True)

    summary = pd.concat(tables, ignore_index=True)
    for name, compare_to in source_by_case.items():
        mask = summary.case == name
        values = summary.loc[summary.case == compare_to, "pyBuildingEnergy_kWh"].to_numpy()
        summary.loc[mask, "delta_from_comparison_case_kWh"] = summary.loc[mask, "pyBuildingEnergy_kWh"] - values
    summary.to_csv(output / "sensitivity_metrics.csv", index=False, float_format="%.9f")
    pd.DataFrame(series).to_csv(output / "sensitivity_hourly.csv", float_format="%.9f")
    capacity = base["building"]["building_parameters"]["system_capacities"]["heating_capacity"]
    common, common_summary = common_hours(reference, weather_audit, runs, traces, capacity)
    common.to_csv(output / "common_hours.csv", float_format="%.10f")
    common_summary.to_csv(output / "common_hour_metrics.csv", index=False, float_format="%.10f")

    # Retain anomalous reference terms for traceability. The criterion is a
    # diagnostic rank, and the annual reference load includes all 8,760 hours.
    dawn = reference.nlargest(25, "Qsol_op").join(weather_audit[["EC_TEMP", "EC_RDIR", "G(h)", "Gb(n)", "SPA_solar_elevation_deg"]])
    dawn = dawn.join(traces["corrected"][["external_absorbed_solar_W"]]).join(runs["corrected"][["Q_H"]])
    dawn.to_csv(output / "reference_high_opaque_solar_hours.csv", float_format="%.9f")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parents[1], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    write_json(output / "phase_a2_manifest.json", {"git_head": revision, "cases": CASE_DESCRIPTIONS,
        "historical_artifacts": source_manifest([phase_a / filename for filename in (
            "building_description.json", "pybuildingenergy_input.json", "pybuildingenergy_hourly.csv", "run_manifest.json",
            "edilclima_hourly_reference.csv", "weather_hourly_audit.csv")]),
        "original_inputs": source_manifest([weather_path, source_file(source, "*Dinamico*.RTF")]),
        "benchmark_sources": source_manifest([HERE / name for name in (
            "extract.py", "mapping.py", "simulate.py", "phase_a2.py", "phase_a2_audit.py", "phase_a2_rc.py")])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-a", type=Path, default=HERE / "output" / "phase_a_original")
    parser.add_argument("--source", type=Path, default=HERE / "data" / "source")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "phase_a2")
    args = parser.parse_args()
    run(args.phase_a, args.source, args.output)
