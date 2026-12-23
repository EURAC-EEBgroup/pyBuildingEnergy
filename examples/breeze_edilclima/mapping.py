"""Translate the extracted physical description to the single-zone ISO 52016 API."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .extract import REPORT_CODES


def expand_week(week, index):
    values = np.asarray([row["hours"] for row in week], dtype=float)
    return values[index.dayofweek, index.hour]


def in_season(index, start, end):
    days = index.strftime("%m-%d")
    if start <= end:
        return (days >= start) & (days <= end)
    return (days >= start) | (days <= end)


class Provenance:
    def __init__(self, source):
        self.source = source
        self.rows = []

    def add(self, group, name, table, field, record, original, unit, mapped, mapped_unit,
            target, transformation="identity", status="directly extracted", limitation="", comments="", source=None):
        self.rows.append(dict(zip((
            "parameter_group", "parameter_name", "source_file", "source_table", "source_field",
            "record_identifier", "original_value", "original_unit", "mapped_value", "mapped_unit",
            "pybuildingenergy_input_field", "transformation", "interpretation_status", "uncertainty_or_limitation",
            "comments",
        ), (group, name, source or self.source, table, field, record,
            json.dumps(original, ensure_ascii=False), unit, json.dumps(mapped, ensure_ascii=False),
            mapped_unit, target, transformation, status, limitation, comments), strict=True)))


def constant_profile(description, name):
    days = description["zone_profiles"][name]
    value = days[0]["hours"][0]
    if any(v != value for row in days for v in row["hours"]):
        raise ValueError(f"This case expects a constant {name}")
    return value


def opening_schedule(model, surface, room, material):
    direction = int(round(surface["azimuth_north_deg"] / 45)) % 8
    closures = model["closure_profiles"]
    curtain = closures[room["CalcOraIDProfiloTendaggi"]][direction]
    shutter = closures[room["CalcOraIDProfiloChiusureOscuranti"]][direction]
    return {
        "curtain": curtain, "shutter": shutter,
        "curtain_g_factor": 1.0 if room["CalcOraTendaggiInterniAssenti"] else room["CalcOraFattoreTendaggi"],
        "shutter_resistance_m2K_W": material["DResSchermo"],
    }


def shutter_u_state(schedule, u_open, g_open):
    resistance = schedule["shutter_resistance_m2K_W"]
    if resistance <= 0:
        return None
    days = np.asarray([row["hours"] for row in schedule["shutter"]])
    if not np.all(days == days[0]):
        raise ValueError("The thermal shutter API requires the same closing hours each day")
    changes = days[0] - np.roll(days[0], 1)
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("The thermal shutter API requires one contiguous closing interval")
    return {"type": "external_shutter", "closed": {"g_value": g_open, "u_value": 1 / (1 / u_open + resistance)},
            "control": {"mode": "schedule", "closed_start_hour": int(starts[0]), "closed_end_hour": int(ends[0])}}


def report_mass(construction_id, boundary, report):
    record = report[REPORT_CODES[construction_id]]
    factor = 0.5 if boundary == "ADIABATIC" else 1.0
    return {"construction_class": f"class_{record['class']}", "thermal_capacity": 1000 * factor * record["capacity_kJ_m2K"]}


def map_surfaces(model, provenance, legacy_mass=False):
    rooms = {row["ID"]: row for row in model["rooms"]}
    report = model["report_inputs"]
    construction_u = report["report_construction_u_W_m2K"]
    surfaces, windows = [], {}
    for row in model["surfaces"]:
        key, kind = row["construction_id"], row["kind"]
        name = f"{kind}_{row['id']}"
        prefix = f"building_surface[{name}]"
        is_opening = kind == "opening"
        table = "3-CompSecondari" if is_opening else "3-CompPrincipali"
        tilt = row["tilt_deg"]
        boundary = {"same_zone": "ADIABATIC", "ground": "GROUND", "outdoors": "EXTERNAL"}[row["boundary"]]
        surface = {"name": name, "type": "transparent" if is_opening else "opaque", "boundary": boundary,
                   "area": row["net_area_m2"], "orientation": {"azimuth": row["azimuth_north_deg"], "tilt": tilt},
                   "sky_view_factor": float((1 + np.cos(np.deg2rad(tilt))) / 2) if boundary == "EXTERNAL" else 0.0}
        provenance.add("geometry", "surface area", table, "DimExpr; DimExprNetta", row["id"], row["gross_area_m2"],
                       "m²", surface["area"], "m²", f"{prefix}.area",
                       "CAD opening area" if is_opening else "subtract the apertures joined to this parent", "derived")
        provenance.add("geometry", "surface orientation", table, "Azimuth; Inclinazione", row["id"],
                       {"azimuth_south_zero": row["azimuth_ec700_deg"],
                        "tilt": tilt, "parent": row.get("parent_id")}, "deg", surface["orientation"], "deg",
                       f"{prefix}.orientation", "inherit parent for openings; convert south-zero to north-zero", "derived")
        provenance.add("geometry", "boundary", table, "IDStr -> TipoTrasm", row["id"], row["boundary"], "", boundary,
                       "", f"{prefix}.boundary", "join construction to identify boundary", "inferred",
                       "Single-zone internal faces contribute lumped capacity; explicit RC nodes are unavailable." if boundary == "ADIABATIC" else "")

        if is_opening:
            material = model["opening_constructions"][key]
            frame = model["report_openings"][material["Descr"]]
            if not np.isclose(frame["area_m2"], surface["area"], atol=0.005):
                raise ValueError(f"CAD opening area and report type area differ for {name}")
            frame_fraction = frame["frame_area_m2"] / frame["area_m2"]
            surface.update(u_value=material["Uw"], g_value=material["FattGLN_E"], frame_area_fraction=frame_fraction,
                           solar_transmittance_correction_factor=0.90, width=row["width_m"], height=row["height_m"],
                           thermal_capacity=0.0, shading=False)
            windows[name] = opening_schedule(model, row, rooms[row["room_id"]], material)
            shutter = shutter_u_state(windows[name], surface["u_value"], surface["g_value"])
            if shutter is not None:
                surface["movable_shading"] = shutter
            for source_field, target in (("Uw", "u_value"), ("FattGLN_E", "g_value")):
                unit = "W/(m² K)" if source_field == "Uw" else "1"
                provenance.add("thermal", target, "1-StrTrasp", source_field, key, material[source_field], unit,
                               surface[target], unit, f"{prefix}.{target}")
            provenance.add("geometry", "frame area fraction", "window technical properties", "Area telaio Af; Area totale Aw",
                           frame["code"], [frame["frame_area_m2"], frame["area_m2"]], "m²", frame_fraction, "1",
                           f"{prefix}.frame_area_fraction", "frame area / opening area", "derived",
                           "Report areas take precedence over conflicting frame geometry in the database.", source=model["report_source"])
            provenance.add("solar", "orthogonal-to-effective solar transmission", "1-StrTrasp", "FattGLN_E", key,
                           material["FattGLN_E"], "1", 0.90, "1", f"{prefix}.solar_transmittance_correction_factor",
                           "ISO library's explicit default angle correction", "assumed", "EC700 incidence treatment unavailable")
            provenance.add("solar", "curtain and shutter schedules", "3-Locali; 2-ProfiliChiusureSerramentiDatiOra",
                           "CalcOraIDProfiloTendaggi; CalcOraFattoreTendaggi; CalcOraIDProfiloChiusureOscuranti; ValoreOra00..23",
                           row["room_id"], windows[name], "1; m² K/W", windows[name], "1; m² K/W",
                           f"closure_schedules.{name}", "select weekly rows by parent facade orientation", "derived",
                           "Closed shutter solar transmission assumed zero; thermal increment applied where configured.")
        else:
            material = model["opaque_constructions"][key]
            base_u = construction_u.get(str(key), material["Uenergia"])
            mass = material["Km"] * 1000
            mass_basis = "Km × 1000"
            if mass <= 0:
                # Roof database has a strongly ventilated cavity. Thermally active
                # layers are inside that cavity. The roof layers are ordered outside-in.
                layer_list = material["layers"]
                cavity = next(i for i, layer in enumerate(layer_list) if layer["conductivity_W_mK"] == 0)
                mass = sum(layer["thickness_m"] * layer["density_kg_m3"] * layer["specific_heat_J_kgK"]
                           for layer in layer_list[cavity + 1:])
                mass_basis = "sum(d × rho × cp), inward of ventilated cavity"
            mass_factor = 0.5 if boundary == "ADIABATIC" else 1.0
            # The ground node conductance takes air-to-construction U excluding the
            # outdoor film. Remaining soil resistance is applied in the ground adapter.
            u_value = 1 / (1 / base_u - material["ResSupEst_E"]) if boundary == "GROUND" else base_u
            surface.update(u_value=u_value, thermal_capacity=mass * mass_factor,
                           solar_absorptance=material["FattAssorbimento"],
                           external_emissivity=material["EmissSup"],
                           construction_class="class_i" if material["EditClasseElemento"] and material["ClasseElemento"] == 1 else "class_d",
                           internal_heat_flow_direction="upwards" if tilt < 45 else "horizontal")
            if not legacy_mass:
                surface.update(report_mass(key, boundary, model["report_hourly_opaque"]))
            if boundary == "GROUND":
                surface["internal_heat_flow_direction"] = "downwards"
            provenance.add("thermal", "opaque U", "opaque construction report" if str(key) in construction_u else "1-StrOpache",
                           "construction U; ResSupEst_E" if boundary == "GROUND" else "construction U",
                           report["report_opaque_codes"].get(str(key), key), base_u, "W/(m² K)", u_value, "W/(m² K)",
                           f"{prefix}.u_value", "remove outdoor surface film in resistance space" if boundary == "GROUND" else "identity",
                           "derived" if boundary == "GROUND" else "directly extracted",
                           f"Raw database Uenergia={material['Uenergia']:.6g}; exact hourly construction resistance unavailable.",
                           source=model["report_source"] if str(key) in construction_u else None)
            if legacy_mass:
                provenance.add("thermal", "RC mass", "1-StrOpache and 1-StrStrati", "Km and layers", key, material["Km"],
                               "kJ/(m² K)", surface["thermal_capacity"], "J/(m² K)", f"{prefix}.thermal_capacity",
                               f"{mass_basis}, multiply by {mass_factor:g}", "derived")
                provenance.add("thermal", "RC mass placement", "1-StrOpache", "ClasseElemento and EditClasseElemento", key,
                               [material["ClasseElemento"], material["EditClasseElemento"]], "code and flag", surface["construction_class"],
                               "", f"{prefix}.construction_class", status="assumed", limitation="Historical Phase A mapping.")
            else:
                report_code = REPORT_CODES[key]
                data = model["report_hourly_opaque"][report_code]
                provenance.add("thermal", "RC mass", "Dati per calcolo orario", "Capacità termica", report_code, data["capacity_kJ_m2K"],
                               "kJ/(m² K)", surface["thermal_capacity"], "J/(m² K)", f"{prefix}.thermal_capacity",
                               f"multiply by 1000 × {mass_factor:g}", "derived", source=model["report_source"])
                provenance.add("thermal", "RC mass placement", "Dati per calcolo orario", "Classe della struttura", report_code,
                               data["class"].upper(), "ISO class", surface["construction_class"], "", f"{prefix}.construction_class",
                               "translate the report class to the engine identifier", "derived",
                               "Same-zone surfaces contribute capacity to the air node." if mass_factor == 0.5 else "",
                               source=model["report_source"])
            for field, target in (("FattAssorbimento", "solar_absorptance"), ("EmissSup", "external_emissivity")):
                provenance.add("thermal", target, "1-StrOpache", field, key, material[field], "1", surface[target], "1", f"{prefix}.{target}")
        surfaces.append(surface)
    return surfaces, windows


def map_building(model, metadata, source_name, legacy_mass=False):
    provenance = Provenance(source_name)
    zone, report, settings = (model[name] for name in ("zone", "report_inputs", "calculation_conditions"))
    ground = model["opaque_constructions"][report["ground_construction_id"]]
    raw = model["hourly_inputs"]
    year = int(model["project"]["DataInizioCalcoloOrario"][:4])
    index = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", inclusive="left", freq="h")
    profiles = model["zone_profiles"]
    if not all(room["CalcOraUsaProfiliZona"] and not room["CalcOraApportiAggiuntiviPresenti"] for room in model["rooms"]):
        raise ValueError("Room-specific gains require an explicit mapping")
    heating = in_season(index, report["heating_season_start"], report["heating_season_end_inclusive"])
    heat_set, cool_set = (constant_profile(model, f"{service}_setpoint") for service in ("heating", "cooling"))
    if (heat_set, cool_set) != (raw["SetPointRiscAcceso"], raw["SetPointRaffrAcceso"]):
        raise ValueError("Hourly setpoints differ from the zone's nominal inputs")
    appliance = expand_week(profiles["appliances_sensible"], index)
    if not np.allclose(appliance, raw["ApportiSensApparecchiature"] * expand_week(profiles["appliances_factor"], index)):
        raise ValueError("Appliance profile and rated gains disagree")
    occupants = expand_week(profiles["occupants_sensible"], index) * expand_week(profiles["occupancy"], index)
    lighting = expand_week(profiles["lighting_sensible"], index)
    airflows = [r["CalcOraQve0"] for r in model["rooms"]]
    volume = zone["VolumeNetto"]
    if not all(r["CalcOraVentilazioneDatiNoti"] and not r["CalcOraEditN_min"] and not r["CalcOraEditQve0_min"]
               for r in model["rooms"]):
        raise ValueError("Room ventilation needs a case-specific mapping")
    surfaces, windows = map_surfaces(model, provenance, legacy_mass)
    slab = next(s for s in surfaces if s["boundary"] == "GROUND")
    ueq = report["ground_equivalent_u_W_m2K"]
    ground_residual = 1 / ueq - 1 / slab["u_value"] - 0.5 / ground["Condut_Terreno"]
    if ground_residual <= 0:
        raise ValueError("Ground virtual resistance must be positive")
    ground_inputs = {"virtual_resistance_m2K_W": ground_residual, "temperature_C": ground["TempTerrenoStagionale"],
                     "area_m2": sum(s["area"] for s in surfaces if s["boundary"] == "GROUND"),
                     "soil_conductivity_W_mK": ground["Condut_Terreno"]}
    gains = [dict(name=name, full_load=1.0, hourly=values.tolist()) for name, values in
             (("occupants", occupants), ("appliances", appliance), ("lighting", lighting))]
    parameters = {
        "temperature_setpoints": {"heating_setpoint": heat_set, "heating_setback": -999.0,
                                  "cooling_setpoint": 999.0, "cooling_setback": 999.0, "units": "degC"},
        "system_capacities": {"heating_capacity": settings["PotRiscDisp"], "cooling_capacity": 0.0, "units": "W"},
        "heating_profile": {"hourly": heating.astype(int).tolist()},
        # A nonzero profile avoids the core's all-zero fallback. The sentinel also disables warm-up cooling.
        "cooling_profile": {"weekday": [1] * 24, "holiday": [1] * 24},
        "ventilation_profile": {"weekday": [1] * 24, "holiday": [1] * 24},
        "internal_gains": gains,
        "construction": {"wall_thickness": ground["Spess_Perim"] / 1000,
                         "thermal_bridge_heat_W_K": report["explicit_thermal_bridge_W_K"]},
        "ventilation": {"components": [{"name": "natural_outdoor_air", "ventilation_type": "constant_ach",
                                        "air_changes_per_hour": sum(airflows) / volume}]},
    }
    building = {
        "building": {"name": "BREEZE ENEA Rome", "building_type_class": "Residential_apartment", "country": "IT",
                     "net_floor_area": zone["SupPiantaNetta"], "volume": volume, "construction_class": "class_d",
                     "latitude": metadata["latitude"], "longitude": metadata["longitude"],
                     "exposed_perimeter": ground["Perimetro"], "adj_zones_present": False,
                     "azimuth_relative_to_true_north": 0},
        "building_surface": surfaces, "building_parameters": parameters,
        "units": {"area": "m2", "u_value": "W/m2K", "thermal_capacity": "J/m2K"},
    }
    solver = dict(c_int_per_A_us=settings["K_m_int_a"], f_int_c=settings["f_int_c"], f_sol_c=settings["f_sol_c"],
                  f_H_c=settings["f_H_c"], f_C_c=settings["f_C_c"], hvac_control_variable="operative", warmup_hours=744,
                  delta_Theta_er=11.0)
    for field, target, unit in (("SupPiantaNetta", "net_floor_area", "m²"), ("VolumeNetto", "volume", "m³"),
                                ("VolumeLordo", "", "m³"), ("SupPiantaLorda", "", "m²"), ("SupDispLorda", "", "m²")):
        provenance.add("geometry", field, "3-ZoneRisc", field, zone["ID"], zone[field], unit, zone[field], unit,
                       f"building.{target}" if target else "reporting only")
    for field, target, unit in (("PotRiscDisp", "heating_capacity", "W"), ("K_m_int_a", "c_int_per_A_us", "J/(m² K)"),
                                ("f_int_c", "f_int_c", "1"), ("f_sol_c", "f_sol_c", "1"),
                                ("f_H_c", "f_H_c", "1"), ("f_C_c", "f_C_c", "1")):
        provenance.add("operation", target, "3-ZoneRisc-CodizioniCalcoloOrario", field, "zone 2; TipoDato 0",
                       settings[field], unit, settings[field], unit, target, limitation=
                       "EditPotRiscDisp is false; stored effective limit corroborated by the circuit and hourly peak." if field == "PotRiscDisp" else "")
    for key, construction in model["opaque_constructions"].items():
        for layer in construction["layers"]:
            for field, original_unit, target, unit, multiplier, transformation in (
                ("Spessore", "mm", "thickness_m", "m", 1000, "divide by 1000"),
                ("Conduttivita", "W/(m K)", "conductivity_W_mK", "W/(m K)", 1, "identity"),
                ("MassaVol", "kg/m³", "density_kg_m3", "kg/m³", 1, "identity"),
                ("CapacitaTerm", "kJ/(kg K)", "specific_heat_J_kgK", "J/(kg K)", 0.001, "multiply by 1000"),
            ):
                provenance.add("materials", target, "1-StrStrati", field, layer["id"], layer[target] * multiplier,
                               original_unit, layer[target], unit, f"building_description.opaque_constructions.{key}.layers",
                               transformation, "derived" if multiplier != 1 else "directly extracted",
                               "The single-zone RC input takes effective U and areal capacity; layer properties are retained upstream.")
        for field in ("ResSupInt_E", "ResSupEst_E", "CapTermAreica", "Uenergia", "Km"):
            unit = "m² K/W" if field.startswith("Res") else "W/(m² K)" if field == "Uenergia" else "kJ/(m² K)"
            provenance.add("thermal", field, "1-StrOpache", field, key, construction[field], unit, construction[field], unit,
                           "building_description.opaque_constructions", limitation="Stored value; applicability to the hourly RC model varies.")
    for name in profiles:
        days = profiles[name]
        latent = name.endswith("_latent") or name.startswith(("humidification", "dehumidification"))
        unit = ("% RH" if name.startswith(("humidification", "dehumidification")) else "W/m²" if name.endswith(("_sensible", "_latent"))
                else "°C" if name.endswith("setpoint") else "1")
        provenance.add("operation", name, "3-ZoneRisc-ProfiliOrari", "ValoreOra00..23", [day["id"] for day in days],
                       [day["hours"] for day in days], unit, [day["hours"] for day in days] if not latent else None, unit,
                       "temperature_setpoints" if name in ("heating_setpoint", "cooling_setpoint") else "" if latent else "internal_gains",
                       "retain source schedule" if latent else "expand by day of week; sensible occupancy multiplied by factor",
                       "directly extracted" if latent else "derived",
                       "Latent inputs are outside this sensible benchmark." if latent else "")
    provenance.add("operation", "outdoor air flow", "3-Locali", "CalcOraQve0", [r["ID"] for r in model["rooms"]],
                   airflows, "m³/h", sum(airflows) / volume, "h⁻¹", "ventilation.components[0].air_changes_per_hour",
                   "sum room flow and divide by net zone volume", "derived", "No separate infiltration flow identified.")
    provenance.add("operation", "heating season", "Stagione di riscaldamento", "Convenzionale", zone["ID"],
                   [report["heating_season_start"], report["heating_season_end_inclusive"]], "MM-DD", int(heating.sum()), "h",
                   "building_parameters.heating_profile", "inclusive dates, full days", "derived", source=model["report_source"])
    provenance.add("operation", "control temperature", "UNI EN ISO 52016-1 hourly settings/report", "setpoint", zone["ID"],
                   heat_set, "°C", "operative", "", "hvac_control_variable", "arithmetic mean of air and radiant temperatures",
                   "inferred", "Checked against positive, non-capacity-limited reference hours after simulation.")
    provenance.add("operation", "cooling unavailable", "dynamic report; 3-ZoneRisc-DatiInputOrari", "SetPointRaffrAcceso",
                   zone["ID"], cool_set, "°C", 0, "W", "system_capacities.cooling_capacity; temperature_setpoints.cooling_setpoint",
                   "disable cooling with zero capacity and +999 °C engine sentinel", "derived")
    provenance.add("ground", "steady-state ground U and virtual resistance", "ground-floor report and 1-StrOpache", "P1 U; ResSupEst_E",
                   report["ground_construction_id"], ueq, "W/(m² K)", ground_residual, "m² K/W", "ground.R_gr_ve",
                   "1/Ueq − 1/Uconstruction,API − 0.5/soil conductivity", "derived",
                   "Equivalent U comes from the regulatory construction report; exact dynamic model boundary is unverified.", source=model["report_source"])
    provenance.add("ground", "ground boundary temperature", "1-StrOpache; 1-StrOpacheProfiliOra", "TempTerrenoStagionale; UsaProfiloOraTempTerreno",
                   report["ground_construction_id"], [ground["TempTerrenoStagionale"], ground["UsaProfiloOraTempTerreno"]], "°C; flag",
                   ground_inputs["temperature_C"], "°C", "ground.Theta_gr_ve", "constant for 12 months", "inferred",
                   "Profile switch is off. Stored temperature is used as a declared proxy for the unverified active boundary.")
    provenance.add("thermal", "explicit thermal bridges", "benchmark brief", "baseline scope", zone["ID"], 0, "W/K", 0, "W/K",
                   "construction.thermal_bridge_heat_W_K", status="assumed", limitation="Checked against Qtr_pt after simulation.")
    provenance.add("operation", "initialisation and warm-up", "local engine", "warmup_hours", "single zone", None, "", 744, "h",
                   "warmup_hours", "previous synthetic December at model initial temperature 20 °C", "assumed", "EC700 initial state unavailable.")
    for field, unit in (("latitude", "deg"), ("longitude", "deg"), ("elevation", "m"), ("irradiance time offset", "h")):
        provenance.add("weather", field, "PVGIS CSV", field, "header", metadata[field], unit, metadata[field], unit,
                       "weather." + field, source=metadata["filename"])
    provenance.add("weather", "clock", "0-Dati_Climatici_Orari; PVGIS CSV", "MM; GG; HH; time(UTC)", "all 8760 records",
                   "UTC month/day/hour", "", year, "synthetic calendar year", "calendar_year",
                   "retain UTC hour labels and map to project year without DST", "derived",
                   "Calendar clock verified by climate data equality; proprietary solar timestamp convention remains unverified.")
    provenance.add("thermal", "surface transfer coefficients", "local engine", "ISO 52016 Table 25", "all modelled surface nodes",
                   None, "", {"h_ci": {"upwards": 5.0, "horizontal": 2.5, "downwards": 0.7}, "h_ri": 5.13,
                                "outdoor_h_ce": 20.0, "outdoor_h_re": 4.14}, "W/(m² K)",
                   "building_surface coefficient defaults", "assign according to boundary and internal heat-flow direction", "assumed",
                   "Dynamic EC700 coefficient decomposition and Italian NA choices unavailable.")
    return {"building": building, "solver": solver, "weather": metadata, "ground": ground_inputs,
            "reported_cooling_setpoint_C": cool_set,
            "closure_schedules": windows, "calendar_year": year}, pd.DataFrame(provenance.rows)
