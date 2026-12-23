"""Read the case-specific EC700 schema and emit a software-independent description."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import re
import sqlite3
from zipfile import ZipFile

import pandas as pd


HERE = Path(__file__).resolve().parent
ZONE_ID = 2
HOURS = [f"ValoreOra{hour:02d}" for hour in range(24)]
PROFILE_NAMES = {
    1: "heating_setpoint", 2: "cooling_setpoint", 3: "occupancy",
    4: "occupants_sensible", 5: "appliances_factor", 6: "appliances_sensible",
    7: "lighting_factor", 8: "lighting_sensible", 12: "humidification_setpoint",
    13: "dehumidification_setpoint", 14: "occupants_latent", 15: "appliances_latent",
}
BOUNDARIES = {1: "outdoors", 2: "ground", 8: "same_zone"}
# P2 and S2 are opposite directions of the same intermediate-floor assembly.
REPORT_CODES = {1: "M1", 3: "S1", 10: "P1", 14: "S2", 16: "P2", 20: "M2"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def unpack(archive, target):
    """Keep the source archive intact and confine extraction to the data directory."""
    target = target.resolve()
    with ZipFile(archive) as source:
        for member in source.infolist():
            if not (target / member.filename).resolve().is_relative_to(target):
                raise ValueError(f"Archive member escapes the data directory: {member.filename}")
        source.extractall(target)


def source_file(source, pattern):
    matches = sorted((source / "original").glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one file matching {pattern!r} in {source / 'original'}, got {matches}")
    return matches[0]


@contextmanager
def database(path):
    with ZipFile(path) as model:
        original = model.read("Ec700.db")
    connection = sqlite3.connect(":memory:")
    try:
        connection.deserialize(original)
        connection.execute("PRAGMA query_only = ON")
        connection.row_factory = sqlite3.Row
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"Invalid Ec700.db in {path.name}")
        yield connection
    finally:
        connection.close()


def records(connection, sql, params=()):
    return [dict(row) for row in connection.execute(sql, params)]


def one(rows, label):
    if len(rows) != 1:
        raise ValueError(f"Expected one {label}, got {len(rows)}")
    return rows[0]


def decimal(value):
    """The active CAD dimensions are decimal literals using an Italian comma."""
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
    return float(value)


def week(rows):
    """Handle the verified 7-day input profile format, with Sunday/festivo last."""
    if sorted(row["TipoPeriodo"] for row in rows) != list(range(1, 8)):
        raise ValueError("Expected exactly one profile row for each of the seven day types")
    return [{"id": row["ID"], "day": row["TipoPeriodo"],
             "hours": [float(row[field]) for field in HOURS]}
            for row in sorted(rows, key=lambda row: row["TipoPeriodo"])]


def report_text(path):
    """Flatten RTF for text checks. Embedded drawings are irrelevant to these checks."""
    source = path.read_text(encoding="cp1252", errors="replace")
    source = re.sub(r"(?m)^[0-9a-fA-F]{40,}$", "", source)
    source = re.sub(r"\\'([\da-fA-F]{2})", lambda m: bytes.fromhex(m[1]).decode("cp1252", "replace"), source)
    source = re.sub(r"\\[a-zA-Z]+-?\d* ?|[{}]", " ", source)
    return " ".join(source.split())


def report_openings(text):
    pattern = r"Descrizione della finestra: (.*?) Codice: (W\d+) Caratteristiche del serramento"
    matches = list(re.finditer(pattern, text))
    openings = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else match.end() + 10000
        section = text[match.end():end]
        areas = re.search(r"Area totale A w ([\d,]+) m 2 Area vetro A g ([\d,]+) m 2 Area telaio A f ([\d,]+) m 2", section)
        if not areas:
            raise ValueError(f"Missing glazing geometry for report opening {match.group(2)}")
        gross, glass, frame = map(decimal, areas.groups())
        if gross <= 0 or min(glass, frame) < 0 or abs(gross - glass - frame) > 0.002:
            raise ValueError(f"Invalid report areas for opening {match.group(2)}")
        openings[match.group(1)] = dict(code=match.group(2), area_m2=gross, glass_area_m2=glass, frame_area_m2=frame)
    return openings


def opaque_report(text):
    starts = list(re.finditer(r"Descrizione della struttura: (.*?) Codice: ([MPS]\d+) Trasmittanza termica ([\d,]+)", text))
    output = {}
    for i, match in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else text.index("Descrizione della finestra:", match.end())
        section = text[match.end():end]
        code = match.group(2)
        class_data = re.search(r"Classe della struttura (I|E|IE|D|M) - .*? Capacit. termica ([\d,]+) kJ/m 2 K", section)
        films = dict(re.findall(r"Resistenza superficiale (interna|esterna) - - ([\d,]+)", section))
        if class_data is None or films.keys() != {"interna", "esterna"}:
            raise ValueError(f"Incomplete hourly mass or film rows for {code}")
        output[code] = {
            "U_W_m2K": decimal(match.group(3)), "class": class_data.group(1).lower(),
            "capacity_kJ_m2K": decimal(class_data.group(2)),
            "printed_Rsi_m2K_W": decimal(films["interna"]), "printed_Rse_m2K_W": decimal(films["esterna"]),
        }
    if output.keys() != set(REPORT_CODES.values()):
        raise ValueError(f"Unexpected opaque construction report codes {sorted(output)}")
    return output


def extract_geometry(connection, zone_id):
    main = records(connection, '''
        SELECT e.*, r.ID AS room_id FROM "3-CompPrincipali" e
        JOIN "3-Prospetti" p ON p.ID = e.ID_Prospetto
        JOIN "3-Locali" r ON r.ID = p.Parent
        WHERE r.ID_Zona = ? ORDER BY e.ID''', (zone_id,))
    children = records(connection, '''
        SELECT w.* FROM "3-CompSecondari" w JOIN "3-CompPrincipali" e ON e.ID = w.ID_Principale
        JOIN "3-Prospetti" p ON p.ID = e.ID_Prospetto
        JOIN "3-Locali" r ON r.ID = p.Parent WHERE r.ID_Zona = ? ORDER BY w.ID''', (zone_id,))
    openings = defaultdict(list)
    for row in children:
        if row["TipoStr"] != 5:
            raise ValueError(f"Unmapped secondary component type {row['TipoStr']}")
        openings[row["ID_Principale"]].append(row)

    opaque_catalog = {r["Codice"]: r for r in records(connection, 'SELECT * FROM "1-StrOpache"')}
    window_catalog = {r["Codice"]: r for r in records(connection, 'SELECT * FROM "1-StrTrasp"')}
    layers = defaultdict(list)
    for row in records(connection, 'SELECT * FROM "1-StrStrati" ORDER BY Codice, Strato'):
        layers[row["Codice"]].append({
            "id": row["ID"], "position": row["Strato"], "description": row["Descr"],
            "thickness_m": row["Spessore"] / 1000, "conductivity_W_mK": row["Conduttivita"],
            "density_kg_m3": row["MassaVol"], "specific_heat_J_kgK": row["CapacitaTerm"] * 1000,
            "conductivity_markup_raw": row["Maggiorazione"], "conductivity_factor_raw": row["CoeffCorrCond"],
        })

    surfaces = []
    for row in main:
        material = opaque_catalog[row["IDStr"]]
        boundary = BOUNDARIES[material["TipoTrasm"]]
        gross = decimal(row["DimExpr"])
        hole_area = sum(decimal(child["DimExpr"]) for child in openings[row["ID"]])
        if gross <= hole_area:
            raise ValueError(f"Invalid opaque net area for component {row['ID']}")
        common = {"room_id": row["room_id"], "boundary": boundary, "azimuth_ec700_deg": row["Azimuth"],
                  "azimuth_north_deg": (180 + row["Azimuth"]) % 360, "tilt_deg": row["Inclinazione"]}
        surfaces.append(dict(common, kind="opaque", id=row["ID"], construction_id=row["IDStr"],
                             gross_area_m2=gross, net_area_m2=gross - hole_area,
                             fixed_shadow_angle_deg=row["ShadowAngleHorizontal"], shadow_id=row["IDOmb"]))
        for child in openings[row["ID"]]:
            material = window_catalog[child["IDStr"]]
            surfaces.append(dict(
                common, kind="opening", id=child["ID"], parent_id=row["ID"],
                construction_id=child["IDStr"], gross_area_m2=decimal(child["DimExpr"]),
                net_area_m2=decimal(child["DimExprNetta"]), width_m=child["FrameWidth"] / 100,
                height_m=child["FrameHeight"] / 100, fixed_shadow_angle_deg=child["ShadowAngleHorizontal"],
                fixed_shadow_vertical_deg=child["ShadowAngleVertical"], shadow_id=child["IDOmb"],
            ))

    opaque_ids = {row["construction_id"] for row in surfaces if row["kind"] == "opaque"}
    opening_ids = {row["construction_id"] for row in surfaces if row["kind"] == "opening"}
    return {
        "surfaces": surfaces,
        "opaque_constructions": {key: dict(opaque_catalog[key], layers=layers[key]) for key in sorted(opaque_ids)},
        "opening_constructions": {key: window_catalog[key] for key in sorted(opening_ids)},
        "frame_records": [r for r in records(connection, 'SELECT * FROM "1-StrTelai" ORDER BY Codice, NumTelaio')
                          if r["Codice"] in opening_ids],
        "roof_cad": records(connection, 'SELECT ID, Inclinazione, Azimuth, Esposizione, Area FROM "3-FaldeTetti" ORDER BY ID'),
    }


def extract_inputs(connection, report_path, zone_id=ZONE_ID):
    zone = one(records(connection, 'SELECT * FROM "3-ZoneRisc" WHERE ID = ?', (zone_id,)), "conditioned zone")
    room_fields = ('ID, Descr, Altezza, SupPiantaExp, CalcOraUsaProfiliZona, CalcOraVentilazioneDatiNoti, '
                   'CalcOraN, CalcOraQve0, CalcOraEditN_min, CalcOraN_min, CalcOraEditQve0_min, '
                   'CalcOraQve0_min, CalcOraFattoreTendaggi, CalcOraTendaggiInterniAssenti, '
                   'CalcOraIDProfiloTendaggi, CalcOraIDProfiloChiusureOscuranti, CalcOraApportiAggiuntiviPresenti')
    rooms = records(connection, f'SELECT {room_fields} FROM "3-Locali" WHERE ID_Zona = ? ORDER BY ID', (zone_id,))
    inputs = one(records(connection, 'SELECT * FROM "3-ZoneRisc-DatiInputOrari" WHERE ID_Zona = ?', (zone_id,)), "hourly inputs")
    conditions = one(records(connection, '''SELECT * FROM "3-ZoneRisc-CodizioniCalcoloOrario"
                         WHERE ID_Zona = ? AND TipoDato = 0''', (zone_id,)), "normal hourly calculation settings")
    project = one(records(connection, '''SELECT DataInizioCalcoloOrario, MetodoCalcoloOrario, CalcoloOrario,
                          CalcInvEnergiaStagione, CalcInvEnergiaCheckStagReale FROM "0-Progetto"'''), "project")
    profiles = defaultdict(list)
    for row in records(connection, 'SELECT * FROM "3-ZoneRisc-ProfiliOrari" WHERE IDParent = ?', (zone_id,)):
        profiles[PROFILE_NAMES[row["TipoDato"]]].append(row)
    closure_profiles = defaultdict(lambda: defaultdict(list))
    closure_ids = {room[key] for room in rooms for key in ("CalcOraIDProfiloTendaggi", "CalcOraIDProfiloChiusureOscuranti")}
    for row in records(connection, 'SELECT * FROM "2-ProfiliChiusureSerramentiDatiOra"'):
        if row["IDParent"] in closure_ids:
            closure_profiles[row["IDParent"]][row["TipoDato"]].append(row)

    rules = json.loads((HERE / "report_inputs.json").read_text(encoding="utf-8"))
    report = report_text(report_path)
    for token in rules["report_checks"]:
        if token not in report:
            raise ValueError(f"Dynamic report does not contain expected value/label {token!r}")
    geometry = extract_geometry(connection, zone_id)
    envelope = sum(s["net_area_m2"] for s in geometry["surfaces"] if s["boundary"] != "same_zone")
    if abs(envelope - zone["SupDispLorda"]) > 0.05:
        raise ValueError(f"Active surfaces ({envelope:g} m²) differ from zone envelope ({zone['SupDispLorda']:g} m²)")
    ground_profiles = records(connection, 'SELECT * FROM "1-StrOpacheProfiliOra" WHERE IDParent = ? ORDER BY TipoPeriodo',
                              (rules["ground_construction_id"],))
    return dict(geometry, zone=zone, conditioned_zone_count=1, rooms=rooms, hourly_inputs=inputs,
                calculation_conditions=conditions, project=project, report_source=report_path.name,
                report_inputs=rules, report_openings=report_openings(report), report_hourly_opaque=opaque_report(report),
                envelope_area_m2=envelope,
                ground_temperature_profiles=ground_profiles,
                zone_profiles={key: week(rows) for key, rows in profiles.items()},
                closure_profiles={key: {orientation: week(rows) for orientation, rows in directions.items()}
                                  for key, directions in closure_profiles.items()})


def hourly_reference(connection, zone_id):
    frame = pd.read_sql_query('''SELECT Anno, Mese, Giorno, Ora, TempInterna, TempMediaRad,
        TempSetPointH, TempSetPointC, Carico, Qtr_op, Qtr_fin, Qtr_pt, Qh_r, Qve, Qint, Qsol_w, Qsol_op
        FROM "3-ZoneRisc-RisultatiOrari" WHERE ID_Zona = ? ORDER BY Anno, Mese, Giorno, Ora''', connection, params=(zone_id,))
    timestamps = pd.to_datetime(frame.pop("Anno").to_frame("year").assign(
        month=frame.pop("Mese"), day=frame.pop("Giorno"), hour=frame.pop("Ora")))
    frame.index = pd.DatetimeIndex(timestamps, name="timestamp")
    if len(frame) != 8760 or not frame.index.equals(pd.date_range(frame.index[0], periods=8760, freq="h")):
        raise ValueError("Expected one continuous non-leap year of active-zone reference outputs")
    return frame


def source_manifest(paths):
    return {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}
            for path in paths}
