"""Aligned hourly metrics and graphical/numerical benchmark artifacts."""

from __future__ import annotations

import calendar

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .extract import write_json


COLORS = ("#35566c", "#bd502d")
MODELS = ("Edilclima", "pyBuildingEnergy")


def metrics(reference, simulation, normalize=True):
    reference = np.asarray(reference, dtype=float)
    simulation = np.asarray(simulation, dtype=float)
    error = simulation - reference
    mb = float(np.mean(error))
    rmse = float(np.sqrt(np.mean(error**2)))
    result = {"n": len(error), "mean_bias": mb, "mae": float(np.mean(np.abs(error))), "rmse": rmse}
    if normalize:
        mean = float(reference.mean())
        result.update(nmbe_pct=100 * mb / mean if mean > 0 else None,
                      cv_rmse_pct=100 * rmse / mean if mean > 0 else None)
    return result


def make_hourly(reference, simulation, weather_audit):
    if not reference.index.equals(simulation.index) or not reference.index.equals(weather_audit.index):
        raise ValueError("Compare only series with identical unique hourly timestamps")
    aligned = reference.add_prefix("EC_").join(simulation.add_prefix("PBE_")).join(weather_audit[["EC_TEMP"]])
    aligned["EC_heating_W"] = aligned["EC_Carico"].clip(lower=0)
    aligned["PBE_heating_W"] = aligned["PBE_Q_H"]  # 1 h intervals, so Wh / 1 h
    aligned["heating_residual_W"] = aligned["PBE_heating_W"] - aligned["EC_heating_W"]
    aligned["EC_operative_C"] = (aligned["EC_TempInterna"] + aligned["EC_TempMediaRad"]) / 2
    available = aligned["EC_TempSetPointH"] > -995
    aligned["EC_heating_available"] = available
    aligned["EC_heating_setpoint_C"] = aligned["EC_TempSetPointH"].where(available)
    outdoor_difference = aligned["EC_TempInterna"] - aligned["EC_TEMP"]
    aligned["EC_Hve_inferred_W_K"] = aligned["EC_Qve"] / outdoor_difference.where(outdoor_difference.abs() > 1)
    for label, left, right in (("air", "EC_TempInterna", "PBE_T_air"), ("radiant", "EC_TempMediaRad", "PBE_T_rad"),
                               ("operative", "EC_operative_C", "PBE_T_op")):
        aligned[f"{label}_residual_K"] = aligned[right] - aligned[left]
    return aligned


def heating_totals(hourly, area):
    rows = []
    for label, data in [*hourly.groupby(hourly.index.month), ("Annual", hourly)]:
        ref, sim = data["EC_heating_W"], data["PBE_heating_W"]
        ref_kwh, sim_kwh = ref.sum() / 1000, sim.sum() / 1000
        delta = sim_kwh - ref_kwh
        row = dict(period=calendar.month_abbr[label] if isinstance(label, int) else label,
                   Edilclima_kWh=ref_kwh, pyBuildingEnergy_kWh=sim_kwh, signed_deviation_kWh=delta,
                   absolute_deviation_kWh=abs(delta), relative_deviation_pct=100 * delta / ref_kwh if ref_kwh else np.nan,
                   Edilclima_kWh_m2=ref_kwh / area, pyBuildingEnergy_kWh_m2=sim_kwh / area,
                   Edilclima_peak_W=ref.max(), pyBuildingEnergy_peak_W=sim.max(), peak_deviation_W=sim.max() - ref.max(),
                   **metrics(ref, sim))
        rows.append(row)
    return pd.DataFrame(rows).set_index("period")


def control_checks(hourly, capacity, setpoint):
    result = {"availability_mismatch_hours": int((hourly.EC_heating_available != hourly.PBE_heating_available).sum())}
    active = hourly.EC_heating_available
    for name, load_key, air_key, op_key in (
            ("Edilclima", "EC_heating_W", "EC_TempInterna", "EC_operative_C"),
            ("pyBuildingEnergy", "PBE_heating_W", "PBE_T_air", "PBE_T_op")):
        load, air, operative = (hourly[key] for key in (load_key, air_key, op_key))
        heating = (load > 1e-4) & (load < capacity - 1e-4)
        result[name] = {"heating_hours": int((load > 1e-4).sum()), "capacity_limited_hours": int((load >= capacity - 1e-4).sum()),
                        "max_setpoint_error_K_when_unconstrained": float((operative[heating] - setpoint).abs().max()),
                        "mean_air_offset_K_when_unconstrained": float((air[heating] - setpoint).mean()),
                        "season_hours_below_setpoint_by_0_1_K": int((active & (operative < setpoint - 0.1)).sum()),
                        "peak_timestamp": str(load.idxmax())}
    return result


def heat_balance(hourly):
    definitions = [
        ("Internal sensible gains", "EC_Qint", "PBE_Q_internal_gains", "gain", "Comparable"),
        ("Ventilation", "EC_Qve", "PBE_Q_ve", "loss", "Comparable; EC outdoor temperature rounded"),
        ("Window solar gains", "EC_Qsol_w", "PBE_Q_solar_gains", "gain", "Approximate equivalence; angular and closure conventions unverified"),
        ("Opaque transmission", "EC_Qtr_op", "PBE_Q_tr_opaque", "loss", "Diagnostic only; EC boundary, storage and inclusion of slab unverified"),
        ("Opening transmission", "EC_Qtr_fin", "PBE_Q_tr_window", "loss", "Diagnostic only; reference node boundary unverified"),
        ("Explicit thermal bridging", "EC_Qtr_pt", "PBE_Q_tb", "loss", "Both zero"),
        ("Ground", None, "PBE_Q_ground", "loss", "No verified separate EC field"),
        ("Reference opaque solar", "EC_Qsol_op", None, "gain", "Opaque exterior node absorbs solar in pyBuildingEnergy; no comparable exported term"),
        ("Reference Qh_r", "EC_Qh_r", None, "unverified", "No verified definition or equivalent output"),
    ]
    rows = []
    for period, frame in (("annual", hourly), ("heating season", hourly[hourly.EC_heating_available])):
        for term, ref, sim, positive, interpretation in definitions:
            rows.append({"period": period, "term": term, "Edilclima_field": ref, "pyBuildingEnergy_field": sim,
                         "Edilclima_kWh": frame[ref].sum() / 1000 if ref else np.nan,
                         "pyBuildingEnergy_kWh": frame[sim].sum() / 1000 if sim else np.nan,
                         "positive_sign": positive, "interpretation": interpretation})
    return pd.DataFrame(rows)


def _plots(out, hourly, totals, balance, sensitivity):
    plots = out / "plots"
    plots.mkdir(exist_ok=True)

    def save(figure, name):
        figure.savefig(plots / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(figure)

    pair = ["Edilclima_kWh", "pyBuildingEnergy_kWh"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [4, 1]})
    for axis, data, title in zip(axes, (totals.iloc[:-1], totals.iloc[-1:]), ("Monthly heating", "Annual heating"), strict=True):
        data[pair].set_axis(MODELS, axis=1).plot.bar(ax=axis, color=COLORS, rot=0, legend=axis is axes[0])
        axis.set(xlabel="", ylabel="Heating energy (kWh)", title=title)
    save(fig, "heating_energy")

    weeks = [hourly.loc[f"{hourly.index[0].year}-{first}":f"{hourly.index[0].year}-{last}"]
             for first, last in (("01-12", "01-18"), ("04-09", "04-15"), ("10-29", "11-04"))]
    for name, columns, ylabel in (
            ("weekly_loads", ["EC_heating_W", "PBE_heating_W"], "Heating load (kW)"),
            ("weekly_temperature", ["EC_TempInterna", "PBE_T_air", "EC_operative_C", "PBE_T_op"], "Temperature (°C)")):
        fig, axes = plt.subplots(len(weeks), 1, figsize=(10, 7), constrained_layout=True)
        for ax, data in zip(axes, weeks, strict=True):
            for i, column in enumerate(columns):
                is_load = name == "weekly_loads"
                label = MODELS[i % 2] if is_load else f"{MODELS[i % 2]} {'air' if i < 2 else 'operative'}"
                ax.plot(data.index, data[column] / (1000 if is_load else 1), color=COLORS[i % 2],
                        linestyle="--" if i > 1 else "-", label=label, linewidth=1)
            ax.set_ylabel(ylabel)
        axes[0].legend(ncol=2)
        save(fig, name)

    load = hourly[["EC_heating_W", "PBE_heating_W"]] / 1000
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for i, column in enumerate(load):
        axes[0].plot(np.arange(1, len(load) + 1), np.sort(load[column])[::-1], color=COLORS[i], label=MODELS[i])
    axes[0].set(xlabel="Ranked hour", ylabel="Heating load (kW)", title="Load duration")
    axes[0].legend()
    axes[1].scatter(load.iloc[:, 0], load.iloc[:, 1], alpha=0.25, s=5, color=COLORS[1], rasterized=True)
    bound = float(load.max().max())
    axes[1].plot([0, bound], [0, bound], color="#333333", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Edilclima (kW)", ylabel="pyBuildingEnergy (kW)", title="Hourly loads")
    save(fig, "load_duration_and_scatter")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    totals["signed_deviation_kWh"].iloc[:-1].plot.bar(ax=axes[0], color=COLORS[1], rot=0)
    axes[0].set(xlabel="", ylabel="Deviation (kWh)", title="Monthly residuals")
    axes[1].plot(hourly.index, hourly["heating_residual_W"] / 1000, color=COLORS[1], linewidth=0.5)
    axes[1].set(ylabel="Deviation (kW)", title="Hourly residuals")
    save(fig, "residuals")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    paired = balance[(balance["period"] == "heating season") & (balance["Edilclima_field"].notna()) &
                     (balance["pyBuildingEnergy_field"].notna())]
    paired.set_index("term")[pair].set_axis(MODELS, axis=1).plot.barh(ax=ax, color=COLORS)
    ax.set(xlabel="Signed seasonal integral (kWh)", ylabel="", title="Reported heat-balance terms (see equivalence table)")
    save(fig, "heat_balance")

    if len(sensitivity) > 1:
        fig, ax = plt.subplots(figsize=(9, 3.4))
        sensitivity["difference_from_baseline_kWh"].iloc[1:].plot.barh(ax=ax, color=COLORS[1])
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set(xlabel="Heating energy change from baseline (kWh)", ylabel="", title="One-at-a-time sensitivity cases")
        save(fig, "sensitivity")


def markdown_table(frame, digits=2):
    def cell(value):
        if pd.isna(value):
            return "—"
        return f"{value:,.{digits}f}" if isinstance(value, (int, float, np.number)) else str(value).replace("|", "\\|")
    heading = "| " + " | ".join(map(str, frame.columns)) + " |"
    divider = "|" + " --- |" * len(frame.columns)
    return "\n".join([heading, divider, *("| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None))])


def generate_report(output, baseline, reference, config, weather_audit, weather_metrics, alternatives):
    hourly = make_hourly(reference, baseline, weather_audit)
    area = config["building"]["building"]["net_floor_area"]
    totals = heating_totals(hourly, area)
    balance = heat_balance(hourly)
    parameters = config["building"]["building_parameters"]
    capacity = parameters["system_capacities"]["heating_capacity"]
    checks = control_checks(hourly, capacity, parameters["temperature_setpoints"]["heating_setpoint"])
    temperature = pd.DataFrame({
        label: metrics(hourly[reference_column], hourly[simulation_column], normalize=False)
        for label, reference_column, simulation_column in (("Air", "EC_TempInterna", "PBE_T_air"),
             ("Radiant", "EC_TempMediaRad", "PBE_T_rad"), ("Operative", "EC_operative_C", "PBE_T_op"))
    }).T
    comparison = totals.loc["Annual"]
    sensitivity = pd.DataFrame([
        (name, data["Q_H"].sum() / 1000, data["Q_H"].sum() / 1000 - comparison.pyBuildingEnergy_kWh,
         data["Q_H"].sum() / 1000 - comparison.Edilclima_kWh)
        for name, data in {"baseline": baseline, **alternatives}.items()
    ], columns=["case", "heating_kWh", "difference_from_baseline_kWh", "difference_from_EC700_kWh"]).set_index("case")
    hourly.to_csv(output / "hourly_comparison.csv", float_format="%.9f")
    totals.iloc[:-1].to_csv(output / "monthly_comparison.csv", float_format="%.9f")
    totals.iloc[-1:].to_csv(output / "annual_comparison.csv", float_format="%.9f")
    temperature.to_csv(output / "temperature_metrics.csv", float_format="%.9f")
    balance.to_csv(output / "heat_balance.csv", index=False, float_format="%.9f")
    sensitivity.to_csv(output / "sensitivity.csv", float_format="%.9f")
    checks["Edilclima_inferred_Hve_W_K"] = float(hourly["EC_Hve_inferred_W_K"].median())
    checks["pyBuildingEnergy_Hve_W_K"] = float(hourly["PBE_H_ve"].median())
    checks["internal_gain_max_absolute_difference_W"] = float((hourly.EC_Qint - hourly.PBE_Q_internal_gains).abs().max())
    checks["heating_metrics_active_season"] = metrics(hourly.loc[hourly.EC_heating_available, "EC_heating_W"],
                                                       hourly.loc[hourly.EC_heating_available, "PBE_heating_W"])
    write_json(output / "control_checks.json", checks)
    _plots(output, hourly, totals, balance, sensitivity)

    monthly_columns = ["Edilclima_kWh", "pyBuildingEnergy_kWh", "signed_deviation_kWh", "relative_deviation_pct"]
    monthly_table = markdown_table(totals[monthly_columns].reset_index().set_axis(
        ["Period", "Edilclima (kWh)", "pyBuildingEnergy (kWh)", "Deviation (kWh)", "Deviation (%)"], axis=1))
    heat_table = markdown_table(balance.loc[balance.period == "heating season",
        ["term", "Edilclima_kWh", "pyBuildingEnergy_kWh", "positive_sign", "interpretation"]])
    name = output / "REPORT.md"
    report = f"""# BREEZE WP2 Rome hourly comparison

The independent baseline produced **{comparison.pyBuildingEnergy_kWh:,.2f} kWh** ({comparison.pyBuildingEnergy_kWh_m2:.2f} kWh/m²) against **{comparison.Edilclima_kWh:,.2f} kWh** ({comparison.Edilclima_kWh_m2:.2f} kWh/m²) in the EC700 14.26.16 dynamic cache. The difference is **{comparison.signed_deviation_kWh:+,.2f} kWh ({comparison.relative_deviation_pct:+.2f}%)**. The regulatory APE case reported approximately 13,801 kWh; it uses a separate assessment method and is excluded from the hourly metrics.

## Heating energy and load

{monthly_table}

![Annual and monthly heating](plots/heating_energy.png)

Across all 8,760 hours the heating MBE was **{comparison.mean_bias:.1f} W**, MAE **{comparison.mae:.1f} W**, RMSE **{comparison.rmse:.1f} W**, NMBE **{comparison.nmbe_pct:.2f}%**, and CV(RMSE) **{comparison.cv_rmse_pct:.2f}%**. Maximum output reached {comparison.pyBuildingEnergy_peak_W / 1000:.3f} kW in pyBuildingEnergy and {comparison.Edilclima_peak_W / 1000:.3f} kW in EC700. Capacity-limited hours were {checks['pyBuildingEnergy']['capacity_limited_hours']} and {checks['Edilclima']['capacity_limited_hours']}, respectively.

Hourly residuals are simulated minus reference watts. MBE is their arithmetic mean, MAE is the mean absolute residual and RMSE is the square root of the mean squared residual. NMBE and CV(RMSE) divide MBE and RMSE by the arithmetic mean of the reference load. Annual and monthly energy sum the nonnegative hourly loads over one-hour steps. A zero-reference period has no relative deviation or normalized metric. The scatter and RMSE retain zero-load hours. The heating-season-only metrics are in `control_checks.json`.

![Representative winter and shoulder-season heating loads](plots/weekly_loads.png)

![Heating load duration and hourly scatter](plots/load_duration_and_scatter.png)

![Monthly and hourly heating residuals](plots/residuals.png)

## Temperature and controls

{markdown_table(temperature.reset_index().rename(columns={'index': 'Temperature'}))}

Temperature errors are in kelvins. EC700 operative temperature is reconstructed as the arithmetic mean of the stored air and mean radiant temperatures. pyBuildingEnergy mean radiant temperature is reconstructed from its reported air and operative temperatures. Heating availability matched across all hours except {checks['availability_mismatch_hours']}. In EC700, when heating is positive and below capacity, the arithmetic operative temperature follows the 20 °C setpoint with maximum error {checks['Edilclima']['max_setpoint_error_K_when_unconstrained']:.2g} K. Mean air temperature is {checks['Edilclima']['mean_air_offset_K_when_unconstrained']:+.3f} K above that setpoint in the same hours.

![Indoor air and operative temperatures](plots/weekly_temperature.png)

## Weather and heat-balance diagnostics

EC700 `RDIR` matches PVGIS `G(h) − Gd(h)` with an annual MAE of {weather_metrics['RDIR_minus_PVGIS_BHI_W_m2']['mae']:.3f} W/m². Reading it as DNI would yield MAE {weather_metrics['RDIR_minus_PVGIS_DNI_W_m2']['mae']:.2f} W/m². For temperature, zero-shift MAE is {weather_metrics['air_temperature_C']['mae']:.5f} K, while ±1 h shifts produce {weather_metrics['temperature_shift_MAE_C']['-1']:.3f} and {weather_metrics['temperature_shift_MAE_C']['1']:.3f} K. The weather index uses UTC month/day/hour labels on the 2026 EC700 calendar. The irradiation transposition evaluates the sun at the PVGIS +0.1722 h offset. EC700’s solar time, sky temperature and fixed shading methods still require confirmation.

{heat_table}

The table integrates each hourly quantity over 1 November–15 April on the synthetic calendar. Reference gains are positive where corroborated by the source or profile. Positive ventilation and transmission indicate heat leaving the zone. EC700 `Qtr_op`, `Qtr_fin` and `Qh_r` lack a verified node-by-node definition, so the plotted magnitudes provide diagnostics only. Ventilation conductance is {checks['Edilclima_inferred_Hve_W_K']:.5f} W/K in EC700 (inferred from its heat flow and temperature difference) and {checks['pyBuildingEnergy_Hve_W_K']:.5f} W/K in pyBuildingEnergy. The maximum absolute hourly sensible internal gain difference is {checks['internal_gain_max_absolute_difference_W']:.5f} W.

![Available heat-balance terms](plots/heat_balance.png)

## Sensitivity cases

{markdown_table(sensitivity.reset_index())}

The cases change one declared input or modelling assumption at a time. The baseline uses the original PVGIS series and the extracted input assumptions documented in the benchmark README.
"""
    if len(sensitivity) > 1:
        report += "\n![Heating sensitivity cases](plots/sensitivity.png)\n"
    name.write_text(report, encoding="utf-8")
