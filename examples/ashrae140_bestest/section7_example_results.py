"""Example-program results of ASHRAE 140-2023 Section 7 (Informative Annex B8).

The Section 7.3 outputs that Annex A3 gives no acceptance range for (peak
loads, free-float temperatures, incident solar radiation, sky temperature,
monthly loads of Cases 600 and 900) can only be compared with the results of
the example programs in ``Std140_TF_Results.xlsx``, an accompanying file of
the standard. Those values are copyright ASHRAE and are not distributed with
pybuildingenergy: this module extracts them, once, into a local file that
git ignores, and the tests that use them are skipped where it is missing.

Usage (from the project root, with the accompanying files in Standards/):

    python examples/ashrae140_bestest/section7_example_results.py [path/to/Std140_TF_Results.xlsx]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_XLSX = (PROJECT_ROOT / "Standards" / "Accompanying FIles" / "Std140_TF_Files"
                / "Informative Materials" / "Std140_TF_Results.xlsx")
LOCAL_FILE = PROJECT_ROOT / "Standards" / "local_reference_data" / "ashrae140_2023_section7_examples.json"

# One sheet per example program, all laid out as the Std140_TF_Output.xlsx form.
PROGRAM_SHEETS = ("BSIMAC", "CSE", "DeST", "EnergyPlus", "ESP-r", "TRNSYS")

LOAD_CASES = ("600", "610", "620", "630", "640", "650", "660", "670", "680", "685", "695",
              "900", "910", "920", "930", "940", "950", "960", "980", "985", "995")
LOAD_ROWS = range(70, 91)  # output form rows of LOAD_CASES, in this order
FREE_FLOAT_ROWS = {"600FF": 130, "900FF": 131, "650FF": 132, "950FF": 133,
                   "680FF": 134, "980FF": 135, "960": 136}
INCIDENT_ROWS = {"horizontal": 155, "north": 156, "east": 157, "south": 158, "west": 159}
SKY_ROW = 178
MONTH_ROWS = range(190, 202)  # Jan..Dec
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _number(value):
    return float(value) if isinstance(value, (int, float)) else None


def extract_program(ws) -> dict:
    """Section 7.3 outputs of one example program (one sheet of the workbook)."""
    def cell(ref):
        return _number(ws[ref].value)

    out = {"peak_loads_kW": {}, "free_float_C": {}, "incident_solar_kWh_m2": {},
           "sky_temperature_C": None, "monthly": {}}
    for case, row in zip(LOAD_CASES, LOAD_ROWS):
        label = str(ws[f"B{row}"].value).strip()
        if label != case:
            raise ValueError(f"{ws.title}: row {row} is case {label!r}, expected {case}")
        out["peak_loads_kW"][case] = {"heating": cell(f"E{row}"), "cooling": cell(f"I{row}")}
    for case, row in FREE_FLOAT_ROWS.items():
        out["free_float_C"][case] = {"mean": cell(f"C{row}"), "min": cell(f"D{row}"),
                                     "max": cell(f"H{row}")}
    for surface, row in INCIDENT_ROWS.items():
        out["incident_solar_kWh_m2"][surface] = cell(f"C{row}")
    out["sky_temperature_C"] = {"mean": cell(f"C{SKY_ROW}"), "min": cell(f"D{SKY_ROW}"),
                                "max": cell(f"H{SKY_ROW}")}
    for case, cols in (("600", "CDEH"), ("900", "KLMP")):
        out["monthly"][case] = {
            name: [cell(f"{col}{row}") for row in MONTH_ROWS]
            for name, col in zip(("heating_kWh", "cooling_kWh", "peak_heating_kW", "peak_cooling_kW"),
                                 cols)
        }
    return out


def extract(xlsx_path: Path = DEFAULT_XLSX) -> dict:
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=False)
    return {
        "source": "ANSI/ASHRAE Standard 140-2023, Informative Annex B8, Section B8.1 "
                  "(accompanying file Std140_TF_Results.xlsx)",
        "programs": {name: extract_program(wb[name]) for name in PROGRAM_SHEETS},
    }


def load(path: Path = LOCAL_FILE) -> dict | None:
    """The locally extracted example results, or None where they are not installed."""
    if not Path(path).is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def spread(data: dict, *keys) -> tuple[float, float] | None:
    """(min, max) over the example programs of one output, skipping blanks."""
    values = []
    for program in data["programs"].values():
        value = program
        for key in keys:
            value = value[key] if value is not None else None
        if value is not None:
            values.append(value)
    return (min(values), max(values)) if values else None


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_XLSX
    LOCAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_FILE.write_text(json.dumps(extract(source), indent=1), encoding="utf-8")
    print(f"Section 7 example results written to {LOCAL_FILE} (not distributed: keep it out of git).")
