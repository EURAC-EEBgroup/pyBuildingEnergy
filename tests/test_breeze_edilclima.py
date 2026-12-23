"""Extraction and mapping checks for the BREEZE benchmark, with optional source data."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from examples.breeze_edilclima.extract import (
    HERE, HOURS, database, extract_inputs, hourly_reference, report_openings, source_file, unpack, week,
)
from examples.breeze_edilclima.mapping import expand_week, in_season, map_building
from examples.breeze_edilclima.report import metrics
from examples.breeze_edilclima.systems import account_from_reference, active_systems, read_report_accounting
from examples.breeze_edilclima.weather import compare_climate, load_pvgis, simulation_weather


def test_profile_preserves_all_seven_day_types():
    rows = [dict(ID=i + 10, TipoPeriodo=i, **dict.fromkeys(HOURS, i)) for i in range(7, 0, -1)]
    index = pd.date_range("2026-01-05", periods=7 * 24, freq="h")  # Monday
    assert expand_week(week(rows), index)[::24].tolist() == list(range(1, 8))
    with pytest.raises(ValueError, match="seven day types"):
        week(rows[:-1])


def test_heating_season_wraps_year_and_includes_end_day():
    index = pd.to_datetime(["2026-04-15 23:00", "2026-04-16 00:00", "2026-10-31 23:00", "2026-11-01 00:00"])
    assert in_season(index, "11-01", "04-15").tolist() == [True, False, False, True]


def test_report_frame_and_curtain_are_distinct_fields():
    text = ("Descrizione della finestra: F2 Codice: W2 Caratteristiche del serramento "
            "Fattore tendaggi (invernale) f c inv 0,65 - Area totale A w 0,960 m 2 "
            "Area vetro A g 0,734 m 2 Area telaio A f 0,226 m 2 Fattore di forma F f 0,76")
    result = report_openings(text)["F2"]
    assert result == {"code": "W2", "area_m2": 0.96, "glass_area_m2": 0.734, "frame_area_m2": 0.226}


def test_archive_rejects_directory_traversal(tmp_path):
    archive = tmp_path / "input.zip"
    with ZipFile(archive, "w") as source:
        source.writestr("../outside.txt", "outside")
    with pytest.raises(ValueError, match="escapes"):
        unpack(archive, tmp_path / "inside")
    assert not (tmp_path / "outside.txt").exists()


def test_zero_reference_normalization_is_undefined():
    assert metrics([0, 0], [1, 3]) == {"n": 2, "mean_bias": 2.0, "mae": 2.0, "rmse": np.sqrt(5),
                                       "nmbe_pct": None, "cv_rmse_pct": None}


@pytest.fixture(scope="module")
def archive_case():
    source = HERE / "data" / "source"
    if not (source / "original").is_dir():
        pytest.skip("the original benchmark archive is distributed separately")
    model_path = source_file(source, "*Dinamico*.E0001")
    with database(model_path) as connection:
        model = extract_inputs(connection, source_file(source, "*Dinamico*.RTF"))
        weather, metadata = load_pvgis(source_file(source, "tmy*.csv"), 2026)
        _, report = compare_climate(connection, weather, metadata)
        reference = hourly_reference(connection, model["zone"]["ID"])
    config, provenance = map_building(model, metadata, model_path.name)
    return model, config, provenance, weather, report, reference


def test_active_geometry_and_api_mapping(archive_case):
    model, config, provenance, *_ = archive_case
    assert model["zone"]["ID"] == 2
    assert config["building"]["building"]["net_floor_area"] == pytest.approx(95.16, abs=1e-4)
    assert config["building"]["building"]["volume"] == pytest.approx(302.2808, abs=1e-4)
    envelope = [s for s in config["building"]["building_surface"] if s["boundary"] != "ADIABATIC"]
    assert sum(s["area"] for s in envelope) == pytest.approx(322.38)
    assert sum(s["area"] for s in envelope if s["type"] == "transparent") == pytest.approx(15.58)
    by_name = {s["name"]: s for s in envelope}
    assert by_name["opening_1000"]["frame_area_fraction"] == pytest.approx(0.226 / 0.960)
    assert by_name["opening_1003"]["frame_area_fraction"] == 1.0
    assert by_name["opening_1003"]["movable_shading"]["closed"]["u_value"] == pytest.approx(1 / (0.25 + 0.3))
    assert not provenance.original_value.str.contains("Carico").any()


def test_ground_resistance_composes_to_report_equivalent_u(archive_case):
    _, config, *_ = archive_case
    ground = config["ground"]
    floor = next(s for s in config["building"]["building_surface"] if s["boundary"] == "GROUND")
    assert floor["u_value"] == pytest.approx(1 / (1 / 1.212 - 0.04))
    resistance = 1 / floor["u_value"] + 0.5 / ground["soil_conductivity_W_mK"] + ground["virtual_resistance_m2K_W"]
    assert 1 / resistance == pytest.approx(0.567)


def test_opaque_mass_mapping_uses_explicit_report_fields(archive_case):
    model, config, provenance, *_ = archive_case
    by_id = {surface["name"]: surface for surface in config["building"]["building_surface"]}
    expected = {1: ("class_ie", 412_000), 3: ("class_i", 351_840), 10: ("class_e", 485_500),
                14: ("class_e", 269_750), 16: ("class_i", 269_750), 20: ("class_d", 36_040)}
    for row in model["surfaces"]:
        if row["kind"] == "opaque":
            surface = by_id[f"opaque_{row['id']}"]
            assert (surface["construction_class"], surface["thermal_capacity"]) == expected[row["construction_id"]]
    assert provenance.query('parameter_name == "RC mass placement"').source_file.str.endswith(".RTF").all()


def test_pvgis_alignment_and_reference_energy_checks(archive_case):
    _, config, _, weather, report, reference = archive_case
    assert weather.index.equals(reference.index)
    assert report["RDIR_minus_PVGIS_BHI_W_m2"]["max_abs"] == 0
    assert report["RDIR_minus_PVGIS_DNI_W_m2"]["mae"] > 80
    assert report["temperature_shift_MAE_C"]["0"] < 0.05
    assert reference.Carico.clip(lower=0).sum() / 1000 == pytest.approx(12974.322506, abs=1e-5)
    available = config["building"]["building_parameters"]["heating_profile"]["hourly"]
    assert np.array_equal(available, reference.TempSetPointH == 20)
    solar = simulation_weather(weather, config)
    assert solar.index[-8760:].equals(reference.index)
    assert solar.index[0] == pd.Timestamp("2025-12-01")
    assert "I_sol_tot_HOR" in solar and "W_opening_1000" in solar


@pytest.mark.parametrize("pattern", ["*Dinamico*", "*APE*"])
def test_system_join_and_carrier_weighting(archive_case, pattern):
    source = HERE / "data" / "source"
    with database(source_file(source, f"{pattern}.E0001")) as connection:
        systems = active_systems(connection)
    assert systems["boiler"]["CombDescr"] == "Metano"
    assert systems["boiler"]["ID_Impianto"] == systems["circuit"]["ID_Impianto"]
    assert systems["dhw_zone"]["ID_ImpiantoACS"] == systems["superplant"]["ID"]
    assert systems["boiler_analytical"]["PotUtileNominale"] == pytest.approx(24.21)
    report = read_report_accounting(source_file(source, f"{pattern}.RTF"))
    assert report["report_DHW_l_day_by_month"] == [138.0] * 12
    result = account_from_reference(systems, report)
    assert abs(result["total_primary_difference_kWh"]) <= result["total_primary_rounding_bound_kWh"]
    assert abs(result["CO2_difference_kg"]) <= result["CO2_rounding_bound_kg"]
