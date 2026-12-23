"""Audit the Phase A snapshot against the dynamic report and runtime RC construction rules."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pybuildingenergy.source import utils

from .extract import HERE, REPORT_CODES, opaque_report, report_text, source_file, write_json


def layer_properties(layers):
    """Use stored conductivities as printed in the RTF and identify the ventilated roof leaf."""
    cavity = [i for i, row in enumerate(layers) if row["conductivity_W_mK"] == 0]
    if cavity and (len(cavity) != 1 or "fortemente ventilata" not in layers[cavity[0]]["description"].lower()):
        raise ValueError("Zero conductivity needs a documented air layer interpretation")
    start = cavity[0] + 1 if cavity else 0
    result = []
    for i, row in enumerate(layers):
        mass = row["thickness_m"] * row["density_kg_m3"] * row["specific_heat_J_kgK"] / 1000
        resistance = row["thickness_m"] / row["conductivity_W_mK"] if row["conductivity_W_mK"] else None
        result.append(dict(row, counted_in_R=i >= start, R_layer_m2K_W=resistance, capacity_kJ_m2K=mass))
    return result


def network_surfaces(config):
    """Call the same surface defaults and link builders used by the single-zone solver."""
    building = deepcopy(config["building"])
    for surface in building["building_surface"]:
        surface["ISO52016_type_string"] = ("W" if surface["type"] == "transparent"
                                           else utils._single_zone_opaque_surface_iso_type(surface))
        utils._apply_surface_heat_transfer_defaults(surface)
    nodes = utils.ISO52016.Number_of_nodes_element(building)
    links = utils.ISO52016.Conductance_node_of_element(building).h_pli_eli
    capacity = utils.ISO52016.Areal_heat_capacity_of_element(building).kappa_pli_eli
    return {s["name"]: (s, links[:max(0, nodes.Pln[i] - 1), i], capacity[:nodes.Pln[i], i])
            for i, s in enumerate(building["building_surface"])}


def audit(model, config, report):
    network = network_surfaces(config)
    layer_rows, rows = [], []
    groups = defaultdict(list)
    for row in model["surfaces"]:
        groups[row["kind"], row["construction_id"]].append(row)
    for kind, code in sorted(groups):
        records = groups[kind, code]
        first = records[0]
        surface, links, node_caps = network[f"{kind}_{first['id']}"]
        hci, hri, hce, hre = (surface[key] for key in utils._HEAT_TRANSFER_COEFFICIENT_KEYS)
        rsi = 1 / (hci + hri) if hci + hri else None
        rse = 1 / (hce + hre) if hce + hre else None
        soil = 0.5 / config["ground"]["soil_conductivity_W_mK"] if surface["boundary"] == "GROUND" else 0.0
        virtual = config["ground"]["virtual_resistance_m2K_W"] if soil else 0.0
        rc_series = float(np.sum(1 / links)) if len(links) else None
        rc_material = rc_series - soil if rc_series is not None else None
        common = dict(construction_id=code, area_m2=sum(r["net_area_m2"] for r in records), boundary=surface["boundary"],
                      PBE_original_input_U_W_m2K=surface["u_value"], PBE_hci_W_m2K=hci, PBE_hri_W_m2K=hri,
                      PBE_hce_W_m2K=hce, PBE_hre_W_m2K=hre, PBE_Rsi_m2K_W=rsi, PBE_Rse_m2K_W=rse,
                      PBE_material_R_m2K_W=rc_material, PBE_soil_R_m2K_W=soil, PBE_virtual_R_m2K_W=virtual,
                      PBE_total_R_m2K_W=(rc_series + (rsi or 0) + (rse or 0) + virtual) if rc_series is not None else None,
                      PBE_original_class=surface.get("construction_class"),
                      PBE_original_capacity_kJ_m2K=surface["thermal_capacity"] / 1000,
                      PBE_node_capacity_kJ_m2K=json.dumps((node_caps / 1000).tolist()))
        if kind == "opening":
            db = model["opening_constructions"][str(code)]
            opening = model["report_openings"][db["Descr"]]
            rows.append(dict(common, name=db["Descr"], report_code=opening["code"], U_db_energy_W_m2K=db["Uw"],
                             Rsi_db_m2K_W=db["ResSupInt_E"], Rse_db_m2K_W=db["ResSupEst_E"],
                             note="Whole-opening U; no stratigraphy. Open-state symmetric series shown."
                             if not surface.get("movable_shading") else "Door. Open series shown; closed-state link tested separately."))
            continue

        report_code = REPORT_CODES[code]
        db = model["opaque_constructions"][str(code)]
        source = report[report_code]
        layers = layer_properties(db["layers"])
        layer_rows.extend(dict(layer, construction_id=code, report_code=report_code) for layer in layers)
        r_layers = sum(l["R_layer_m2K_W"] for l in layers if l["counted_in_R"])
        # Directional still-air film for the thermally active roof leaf (ISO 6946 §6.9.4).
        effective_rse = source["printed_Rsi_m2K_W"] if report_code == "S1" else db["ResSupEst_E"]
        rows.append(dict(common, name=db["Descr"], report_code=report_code, report_U_W_m2K=source["U_W_m2K"],
                         U_db_energy_W_m2K=db["Uenergia"], Rsi_db_m2K_W=db["ResSupInt_E"], Rse_db_m2K_W=db["ResSupEst_E"],
                         Rsi_report_display_m2K_W=source["printed_Rsi_m2K_W"], Rse_report_display_m2K_W=source["printed_Rse_m2K_W"],
                         Rse_used_in_layer_reconciliation_m2K_W=effective_rse, material_R_m2K_W=r_layers,
                         layer_U_with_db_films_W_m2K=1 / (r_layers + db["ResSupInt_E"] + db["ResSupEst_E"]),
                         layer_U_with_reconciled_films_W_m2K=1 / (r_layers + db["ResSupInt_E"] + effective_rse),
                         db_class_code=db["ClasseElemento"], db_class_edited=db["EditClasseElemento"],
                         report_class=source["class"], report_hourly_capacity_kJ_m2K=source["capacity_kJ_m2K"],
                         db_Km_kJ_m2K=db["Km"], db_effective_cap_term_areica_kJ_m2K=db["CapTermAreica"],
                         layer_capacity_kJ_m2K=sum(l["capacity_kJ_m2K"] for l in layers),
                         note="Same-zone faces are lumped into air; resistance and class are inactive."
                         if surface["boundary"] == "ADIABATIC" else "Half-metre soil layer and virtual R are separate."
                         if soil else "Strongly ventilated cavity and outer tile excluded from resistance."
                         if report_code == "S1" else "Hourly film defaults are subtracted from the report U."))
    return pd.DataFrame(rows), pd.DataFrame(layer_rows)


def ground_resistance_audit(model, config, table):
    db = model["opaque_constructions"]["10"]
    rsi, rse, conductivity = (db[key] for key in ("ResSupInt_E", "ResSupEst_E", "Condut_Terreno"))
    slab = table.loc[table.report_code == "P1"].iloc[0]
    r_ground = 0.5 / conductivity
    rows = []
    for label, floor_area, floor_r in (
            ("report_geometry_layer_resistance", db["Area"], slab.material_R_m2K_W),
            ("active_geometry_layer_resistance", config["ground"]["area_m2"], slab.material_R_m2K_W),
            ("legacy_native_intermediate", config["ground"]["area_m2"], 5.3)):
        legacy = label == "legacy_native_intermediate"
        width = 2 * floor_area / db["Perimetro"]
        thickness = db["Spess_Perim"] / 1000 + conductivity * (floor_r + rse + (0 if legacy else rsi))
        if thickness < width:
            u_ground = 2 * conductivity / (np.pi * width + thickness) * np.log1p(np.pi * width / thickness)
        else:
            u_ground = conductivity / (0.457 * width + thickness)
        # The legacy helper subtracts its fixed floor R, then the actual hourly
        # RC path adds its independently mapped slab resistance back in series.
        virtual = 1 / u_ground - r_ground - (floor_r + 0.17 if legacy else 1 / slab.PBE_original_input_U_W_m2K)
        u_assembled = 1 / (1 / slab.PBE_original_input_U_W_m2K + r_ground + virtual)
        rows.append(dict(case=label, area_m2=floor_area, perimeter_m=db["Perimetro"], floor_R_m2K_W=floor_r,
                         characteristic_width_m=width, equivalent_thickness_m=thickness,
                         intermediate_U_W_m2K=u_ground, virtual_R_m2K_W=virtual, assembled_U_W_m2K=u_assembled))
    rows.append(dict(case="benchmark_report_proxy", area_m2=config["ground"]["area_m2"],
                     virtual_R_m2K_W=config["ground"]["virtual_resistance_m2K_W"],
                     assembled_U_W_m2K=1 / slab.PBE_total_R_m2K_W))
    return pd.DataFrame(rows)


def audit_saved(phase_a, source, output):
    model = json.loads((phase_a / "building_description.json").read_text(encoding="utf-8"))
    config = json.loads((phase_a / "pybuildingenergy_input.json").read_text(encoding="utf-8"))
    report_path = source_file(source, "*Dinamico*.RTF")
    report = opaque_report(report_text(report_path))
    table, layers = audit(model, config, report)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "construction_audit.csv", index=False, float_format="%.9f", encoding="utf-8-sig")
    layers.to_csv(output / "layer_audit.csv", index=False, float_format="%.9f", encoding="utf-8-sig")
    ground_resistance_audit(model, config, table).to_csv(output / "ground_resistance_audit.csv", index=False, float_format="%.9f")
    write_json(output / "report_opaque_inputs.json", report)
    return model, config, report, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-a", type=Path, default=HERE / "output" / "phase_a_original")
    parser.add_argument("--source", type=Path, default=HERE / "data" / "source")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "phase_a2")
    args = parser.parse_args()
    _, _, _, table = audit_saved(args.phase_a, args.source, args.output)
    print(table[["report_code", "PBE_original_class", "report_class", "PBE_material_R_m2K_W", "material_R_m2K_W"]].to_string(index=False))
