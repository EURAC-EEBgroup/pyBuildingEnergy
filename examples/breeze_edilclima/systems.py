"""Extract active systems and verify annual primary-energy weighting independently."""

import argparse
from pathlib import Path
import re

import pandas as pd

from pybuildingenergy.source.primary_energy_52000_1 import PrimaryEnergyAccountingCalculator

from .extract import HERE, ZONE_ID, database, decimal, one, records, report_text, source_file, source_manifest, write_json
from .mapping import Provenance


def active_systems(connection, zone_id=ZONE_ID):
    circuit = one(records(connection, '''SELECT DISTINCT c.* FROM "4-CircuitiRisc" c
        JOIN "3-Locali" l ON l.ID_Circuito = c.ID WHERE l.ID_Zona = ?''', (zone_id,)), "active heating circuit")
    plant_id = circuit["ID_Impianto"]
    plant = one(records(connection, 'SELECT * FROM "4-Impianti" WHERE ID = ? AND IsBackup = 0', (plant_id,)), "active plant")
    boiler = one(records(connection, '''SELECT * FROM "4-Generatori"
        WHERE ID_Impianto = ? AND COALESCE(Unused, 0) = 0''', (plant_id,)), "active generator")
    analytical = one(records(connection, 'SELECT * FROM "4-Generatori-Caldaia-analitico" WHERE ID_Generatore = ?', (boiler["ID"],)),
                     "analytic boiler configuration")
    dhw = one(records(connection, 'SELECT * FROM "3-ZoneRisc-ACS" WHERE ID_Zona = ?', (zone_id,)), "zone DHW settings")
    if dhw["ID_ImpiantoACS"] != plant["ID_SUPERIMPIANTO"]:
        raise ValueError("Heating and DHW apply to different parent systems")
    project = one(records(connection, 'SELECT FpElNRen, FpElRen, CO2EnergiaElettrica FROM "0-Progetto"'), "project factors")
    return {
        "circuit": circuit, "plant": plant, "boiler": boiler, "boiler_analytical": analytical,
        "dhw_zone": dhw, "project": project,
        "superplant": one(records(connection, 'SELECT * FROM "4-SuperImpianti" WHERE ID = ?', (plant["ID_SUPERIMPIANTO"],)), "parent system"),
        "heating_plant": one(records(connection, 'SELECT * FROM "4-Impianti-Riscaldamento" WHERE ID_Impianto = ?', (plant_id,)), "heating plant settings"),
        "dhw_plant": one(records(connection, 'SELECT * FROM "4-Impianti-ACS" WHERE ID_Impianto = ?', (plant_id,)), "DHW plant settings"),
        "dhw_profile": one(records(connection, 'SELECT * FROM "4-ProfiloCaricoOrarioACS" WHERE ID_ImpiantoACS = ?', (plant_id,)), "DHW plant schedule"),
        "factors": {"natural_gas": {"nonrenewable": boiler["Fp_nren"], "renewable": boiler["Fp_ren"], "co2": boiler["CO2"]},
                    "electricity": {"nonrenewable": project["FpElNRen"], "renewable": project["FpElRen"], "co2": project["CO2EnergiaElettrica"]}},
    }


def read_report_accounting(path):
    text = report_text(path)
    match = re.search(
        r"TOTALE (\d+) (\d+) (\d+) ([\d,]+) ([\d,]+) ([\d,]+) Vettori energetici ed emissioni di CO 2 "
        r"Vettore energetico Consumo U\.M\. CO 2 \[kg/anno\] Servizi Metano (\d+) Nm\S*\s*/anno (\d+) "
        r"Riscaldamento, Acqua calda sanitaria Energia elettrica (\d+) kWhel/anno (\d+) Riscaldamento, Acqua calda sanitaria", text)
    daily = re.search(r"Fabbisogno giornaliero di acqua sanitaria \[l/g\]\s*:\s*Gen Feb Mar Apr Mag Giu Lug Ago Set Ott Nov Dic ((?:[\d,]+\s+){12})", text)
    if not match or not daily:
        raise ValueError(f"Missing heating + DHW carrier totals or DHW consumption from {path.name}")
    nren, ren, pe, ep_nren, ep_ren, ep, gas, gas_co2, electricity, el_co2 = map(decimal, match.groups())
    return {"file": path.name, "report_DHW_l_day_by_month": list(map(decimal, daily.group(1).split())),
            "gas_Nm3": gas, "electricity_kWh": electricity, "ec_nonren_kWh": nren, "ec_ren_kWh": ren, "ec_total_kWh": pe,
            "ec_nonren_kWh_m2": ep_nren, "ec_ren_kWh_m2": ep_ren, "ec_total_kWh_m2": ep,
            "ec_gas_CO2_kg": gas_co2, "ec_electricity_CO2_kg": el_co2, "ec_CO2_kg": gas_co2 + el_co2}


def account_from_reference(systems, report):
    heating_value = systems["boiler"]["PCI"]
    gas_kwh = heating_value * report["gas_Nm3"]
    gas_factors = systems["factors"]["natural_gas"]
    electricity_factors = systems["factors"]["electricity"]
    result = PrimaryEnergyAccountingCalculator({"primary_energy_factors": systems["factors"],
                                                "carriers": ["natural_gas", "electricity"]}).run_annual({
        "E_delivered_natural_gas_kWh": gas_kwh, "E_delivered_electricity_kWh": report["electricity_kWh"],
    }).summary
    primary_rounding_kWh = 0.5 * (heating_value * (gas_factors["nonrenewable"] + gas_factors["renewable"])
                                  + electricity_factors["nonrenewable"] + electricity_factors["renewable"] + 1)
    co2_rounding_kg = 0.5 * (heating_value * gas_factors["co2"] + electricity_factors["co2"]) + 1.0
    return dict(report, gas_LHV_kWh_Nm3=heating_value, gas_delivered_kWh_LHV=gas_kwh,
                py_nonren_kWh=result["PE_net_nonren_kWh"], py_ren_kWh=result["PE_net_ren_kWh"],
                py_total_kWh=result["PE_net_total_kWh"], py_CO2_kg=result["CO2_net_kg"],
                total_primary_difference_kWh=result["PE_net_total_kWh"] - report["ec_total_kWh"],
                CO2_difference_kg=result["CO2_net_kg"] - report["ec_CO2_kg"],
                total_primary_rounding_bound_kWh=primary_rounding_kWh, CO2_rounding_bound_kg=co2_rounding_kg)


def system_mapping(systems, report, model_name):
    p = Provenance(model_name)
    circuit, boiler, analytical, dhw = (systems[k] for k in ("circuit", "boiler", "boiler_analytical", "dhw_zone"))
    for group, source_table, row, id_field, field, unit, target, limitation in (
        ("emission", "4-CircuitiRisc", circuit, "ID", "EmissPotUnitTerm", "W", "EmissionSystemCalculator nominal output", "Use 10.424 kW only for terminal capacity"),
        ("emission", "4-CircuitiRisc", circuit, "ID", "EmissEta", "%", "monthly efficiency cross-check", "EN 15316-2 requires equivalent temperature increments"),
        ("control", "4-CircuitiRisc", circuit, "ID", "RegolazEta", "%", "monthly efficiency cross-check", "Need mapping from on/off zone control to EN 15316-2 control increment"),
        ("distribution", "4-CircuitiRisc", circuit, "ID", "DistribEta", "%", "monthly efficiency cross-check", "Need pipe lengths, environmental temperatures and hydraulic duty for EN 15316-3"),
        ("generation", "4-Generatori", boiler, "ID", "PotNominale", "kW fuel", "BoilerGeneratorCalculator input cross-check", "Nameplate fuel input differs from useful rated power"),
        ("generation", "4-Generatori-Caldaia-analitico", analytical, "ID_Generatore", "PotUtileNominale", "kW useful", "BoilerGeneratorCalculator rated_power_kW", "Check test conditions and lower/higher calorific basis"),
        ("generation", "4-Generatori-Caldaia-analitico", analytical, "ID_Generatore", "EtaNom100", "%", "BoilerGeneratorCalculator eta_Pn_test_pct", "Verify test temperature and efficiency basis"),
        ("generation", "4-Generatori-Caldaia-analitico", analytical, "ID_Generatore", "EtaNom30", "%", "BoilerGeneratorCalculator eta_Pint_test_pct", "Verify intermediate load test conditions"),
        ("auxiliaries", "4-Generatori", boiler, "ID", "PotElettrBruciatore", "W", "BoilerGeneratorCalculator P_aux_Pn_W", "Burner alone; also reconcile circulation pump allocations and recovery"),
        ("auxiliaries", "4-Generatori-Caldaia-analitico", analytical, "ID_Generatore", "PotElettrPompeCirc", "W", "auxiliary electricity", "152 W is nominal power; EC700 monthly duty and interaction with burner are unresolved"),
        ("DHW", "3-ZoneRisc-ACS", dhw, "ID_Zona", "TempACS", "°C", "DHW use temperature", "Use report's 138 L/day; raw zone volume and service factor require confirmation"),
        ("DHW", "3-ZoneRisc-ACS", dhw, "ID_Zona", "FabbACSGiornoGen", "L/day", "DHW draw input candidate", "Raw approximately 152.67 L/day and factor 0.9 imply approximately 137.41 L/day"),
        ("DHW", "3-ZoneRisc-ACS", dhw, "ID_Zona", "TempAlimentazACSGen", "°C", "DHW cold water temperature", "Common constant over all 12 months in the active records"),
    ):
        p.add(group, field, source_table, field, row[id_field], row[field], unit, row[field], unit, target, limitation=limitation)
    for carrier, factors in systems["factors"].items():
        origin = "4-Generatori" if carrier == "natural_gas" else "0-Progetto"
        fields = "Fp_nren; Fp_ren; CO2" if carrier == "natural_gas" else "FpElNRen; FpElRen; CO2EnergiaElettrica"
        p.add("accounting", carrier, origin, fields, boiler["ID"] if carrier == "natural_gas" else "project",
              factors, "kWh/kWh; kg CO₂/kWh", factors, "kWh/kWh; kg CO₂/kWh", f"primary_energy_factors.{carrier}")
    p.add("accounting", "gas lower heating value", "4-Generatori", "PCI", boiler["ID"], boiler["PCI"], "kWh/Nm³",
          report["gas_delivered_kWh_LHV"], "kWh", "E_delivered_natural_gas_kWh", "report gas volume × PCI", "derived",
          "Report gas volume is rounded to a whole Nm³.")
    return pd.DataFrame(p.rows)


def run_systems(source, output):
    output.mkdir(parents=True, exist_ok=True)
    comparisons = []
    for label, pattern in (("dynamic", "*Dinamico*"), ("APE", "*APE*")):
        model = source_file(source, f"{pattern}.E0001")
        report_path = source_file(source, f"{pattern}.RTF")
        with database(model) as connection:
            systems = active_systems(connection)
        report = read_report_accounting(report_path)
        comparison = account_from_reference(systems, report)
        comparisons.append({"case": label, **comparison})
        write_json(output / f"systems_{label}_source.json", dict(systems, report=report,
                                                                 sources=source_manifest([model, report_path])))
        system_mapping(systems, comparison, model.name).to_csv(output / f"systems_{label}_mapping.csv", index=False, encoding="utf-8-sig")
    table = pd.DataFrame(comparisons)
    table.to_csv(output / "systems_primary_accounting.csv", index=False, float_format="%.6f")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "data" / "source")
    parser.add_argument("--output", type=Path, default=HERE / "output")
    options = parser.parse_args()
    table = run_systems(options.source, options.output)
    print(table[["case", "ec_total_kWh", "py_total_kWh", "total_primary_difference_kWh", "CO2_difference_kg"]].to_string(index=False))


if __name__ == "__main__":
    main()
