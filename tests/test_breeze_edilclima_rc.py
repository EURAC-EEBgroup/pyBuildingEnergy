"""Small independent checks for the legacy RC solver findings in BREEZE Phase A2."""

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from examples.breeze_edilclima.phase_a2_rc import RCTrace
from pybuildingenergy.source.utils import ISO52016, SIGMA, _dynamic_external_radiative_h_and_ref, _sky_temperature_from_weather
from tests.test_ventilation_boundary import (
    _legacy_building, _minimal_sim_df, _one_zone_building, _patched_weather, _run_single_zone_engine,
)


def run_probe(building, **kwargs):
    # Keep these synthetic checks independent of weather files and real archetype data.
    building["building"]["country"] = "IT"
    building["building_parameters"]["temperature_setpoints"].update(cooling_setpoint=999, cooling_setback=999)
    probe = RCTrace()
    with probe.capture():
        result = _run_single_zone_engine(building, n=8, **kwargs)
    hourly, node_temperatures, _, node_index = probe.frames()
    return result, hourly, node_temperatures, node_index


def test_operative_control_uses_area_weighted_inside_temperatures():
    building = _legacy_building([])
    wall = building["building_surface"][0]
    wall.update(area=12.0, u_value=0.4)
    building["building_surface"].append(dict(wall, name="second wall", area=37.0, u_value=1.5,
                                             orientation={"azimuth": 90, "tilt": 90}))
    result, trace, temperatures, nodes = run_probe(building, f_H_c=0.4)
    faces = nodes[nodes.side == "inside"]
    expected = temperatures[faces.node].to_numpy() @ faces.area_m2.to_numpy() / faces.area_m2.sum()
    np.testing.assert_allclose(trace.mean_radiant_C, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.T_op, (result.T_air + expected) / 2, rtol=0, atol=1e-10)
    heating = result.Q_H.between(0.001, 9999)
    assert heating.any()
    assert (result.T_op[heating] - 21).abs().max() < 1e-10
    np.testing.assert_allclose(trace.heating_radiant_W[heating], 0.6 * result.Q_H[heating], atol=1e-10)
    assert trace.matrix_max_abs_residual_W.max() < 1e-8


def window(name, area, schedule=None, resistance=0.30):
    opening = {"name": name, "type": "transparent", "boundary": "OUTDOORS", "area": area, "u_value": 4.0,
               "g_value": 0.0, "thermal_capacity": 0.0, "sky_view_factor": 0.0,
               "orientation": {"azimuth": 180, "tilt": 90}}
    if schedule is not None:
        opening["movable_shading"] = {
            "type": "external_shutter", "closed": {"g_value": 0.0, "u_value": 1 / (0.25 + resistance)}, "control": schedule,
        }
    return opening


@pytest.mark.parametrize("control_mode", ["standard", "ahu_causal"])
def test_closed_shutter_should_use_reciprocal_conductance(control_mode):
    building = _legacy_building([])
    building["building_surface"] = [window("Door", 2.0, {"mode": "always_closed"})]
    _, trace, *_ = run_probe(building, control_mode=control_mode)
    assert trace.matrix_max_abs_residual_W.max() < 1e-8
    assert trace.max_link_conductance_asymmetry_W_K.max() < 1e-8
    assert trace.whole_network_residual_W.abs().max() < 1e-8


def test_shutter_links_follow_independent_opening_schedules():
    building = _legacy_building([])
    first = window("First", 2.0, {"mode": "schedule", "closed_start_hour": 2, "closed_end_hour": 5})
    second = window("Second", 3.5, {"mode": "schedule", "closed_start_hour": 4, "closed_end_hour": 6}, resistance=0.16)
    building["building_surface"] = [first, second]
    # This counter catches recomputing the link in a second HVAC trial or node row.
    with patch.object(ISO52016, "_dynamic_window_link", wraps=ISO52016._dynamic_window_link) as calls:
        _, trace, temperatures, nodes = run_probe(building)
    assert calls.call_count == 16
    assert trace.max_link_conductance_asymmetry_W_K.max() < 1e-8
    assert trace.whole_network_residual_W.abs().max() < 1e-8
    for surface, closed in ((first, [2, 3, 4]), (second, [4, 5])):
        inside, outside = (nodes.loc[nodes.surface.str.startswith(surface["name"]) & (nodes.side == side), "node"].iloc[0]
                           for side in ("inside", "outside"))
        u_value = np.full(len(temperatures), surface["u_value"])
        u_value[closed] = surface["movable_shading"]["closed"]["u_value"]
        h_link = surface["area"] / (1 / u_value - 1 / 7.63 - 1 / 24.14)
        from_outside = 24.14 * surface["area"] * (-5 - temperatures[outside])
        np.testing.assert_allclose(h_link * (temperatures[outside] - temperatures[inside]), from_outside, atol=1e-8)


def test_solar_control_alternates_the_conductive_link_hour_by_hour():
    building = _legacy_building([])
    building["building_surface"] = [window("Opening", 2.0, {"mode": "solar", "solar_irradiance_threshold_W_m2": 100})]

    def alternating_weather(n, t_out):
        weather = _minimal_sim_df(n, t_out)
        weather["I_sol_tot_SV"] = np.where(np.arange(n) % 2, 200.0, 0.0)
        return weather

    with patch("tests.test_ventilation_boundary._minimal_sim_df", new=alternating_weather):
        _, trace, temperatures, _ = run_probe(building)
    assert trace.max_link_conductance_asymmetry_W_K.max() < 1e-8
    assert trace.whole_network_residual_W.abs().max() < 1e-8
    inferred = 24.14 * (-5 - temperatures.node_1) / (temperatures.node_1 - temperatures.node_2)
    film_r = 1 / 7.63 + 1 / 24.14
    np.testing.assert_allclose(inferred, np.tile([1 / (0.25 - film_r), 1 / (0.55 - film_r)], 4), atol=1e-8)


@pytest.mark.parametrize("schedule", [
    {"mode": "schedule", "closed_start_hour": 10, "closed_end_hour": 12},
    {"mode": "always_closed"},
])
def test_static_window_is_invariant_with_open_or_zero_resistance_shutter(schedule):
    building = _legacy_building([])
    building["building_surface"] = [window("Opening", 3.0)]
    static, *_ = run_probe(deepcopy(building))
    resistance = 0.0 if schedule["mode"] == "always_closed" else 0.3
    building["building_surface"] = [window("Opening", 3.0, schedule, resistance)]
    with_shutter, *_ = run_probe(building)
    np.testing.assert_allclose(with_shutter[["Q_H", "T_air", "T_op"]], static[["Q_H", "T_air", "T_op"]], rtol=0, atol=1e-9)


def test_multizone_window_matrix_uses_the_same_closed_link_on_both_rows():
    building = _one_zone_building()
    building["building"]["country"] = "IT"
    building["building_surface"] = [dict(window("Opening", 2.5, {"mode": "always_closed"}), zone="zone1")]
    matrices = []
    solve = np.linalg.solve

    def observe(matrix, rhs):
        if matrix.shape == (3, 3):
            matrices.append(matrix.copy())
        return solve(matrix, rhs)

    with _patched_weather(n=8), patch.object(np.linalg, "solve", new=observe):
        ISO52016.simulate_envelope_multizone_free_floating(building, warmup_hours=0, use_profiles=False)
    assert matrices
    expected = -2.5 / (0.25 + 0.30 - 1 / 7.63 - 1 / 24.14)
    for matrix in matrices:
        assert matrix[1, 2] == pytest.approx(expected)
        assert matrix[2, 1] == pytest.approx(expected)


@pytest.mark.parametrize("control_mode", ["standard", "ahu_causal"])
def test_sensible_storage_output_should_match_total_capacity_times_temperature_change(control_mode):
    building = _legacy_building([])
    wall = building["building_surface"][0]
    wall.update(area=18, thermal_capacity=140_000, construction_class="class_i")
    building["building_surface"].extend([
        dict(wall, name="second wall", area=7, thermal_capacity=80_000, orientation={"azimuth": 90, "tilt": 90}),
        dict(wall, name="lumped partition", area=9, thermal_capacity=50_000, boundary="ADIABATIC"),
    ])
    result, trace, temperatures, nodes = run_probe(building, control_mode=control_mode)
    assert trace.whole_network_residual_W.abs().max() < 1e-8
    assert trace.fabric_storage_W.abs().max() > 10
    np.testing.assert_allclose(result.Q_storage, trace.physical_storage_W, rtol=0, atol=1e-8)
    first, second = nodes.loc[nodes.side == "inside", "node"]
    previous = temperatures.shift().fillna(20.0)
    delta = temperatures - previous
    c_air = 100 * 10_000 + 9 * 50_000
    expected = (delta.air * c_air + delta[first] * 18 * 140_000 + delta[second] * 7 * 80_000) / 3600
    np.testing.assert_allclose(result.Q_storage, expected, rtol=0, atol=1e-8)


def test_ground_boundary_should_respond_to_slab_resistance():
    original = _legacy_building([])
    original["building_surface"][0].update(boundary="GROUND", u_value=1.2)
    insulated = deepcopy(original)
    insulated["building_surface"][0]["u_value"] = 0.2
    with _patched_weather(n=8, t_out=-2):
        a = ISO52016.Temp_calculation_of_ground(original, weather_source="epw", psi_k=0)
        b = ISO52016.Temp_calculation_of_ground(insulated, weather_source="epw", psi_k=0)
    assert a.R_gr_ve != pytest.approx(b.R_gr_ve)
    assert a.steady_u_W_m2K > b.steady_u_W_m2K


def slab_case(material_r, area, perimeter, conductivity):
    building = _legacy_building([])
    building["building"]["exposed_perimeter"] = perimeter
    building["building"]["wall_thickness"] = 0.265
    building["building_parameters"]["construction"] = {"soil_conductivity_W_mK": conductivity}
    slab = building["building_surface"][0]
    slab.update(boundary="GROUND", ISO52016_type_string="GR", area=area,
                orientation={"azimuth": 0, "tilt": 180}, u_value=1 / (material_r + 1 / 5.83))
    return building


@pytest.mark.parametrize("material_r,area,perimeter,conductivity", [
    (0.10, 62.0, 32.0, 2.0),     # uninsulated
    (0.614965989, 62.0, 32.0, 2.0),  # Rome nominal footprint
    (0.614965989, 62.69, 32.0, 2.0),  # Rome active area
    (1.35, 100.0, 40.0, 2.0),    # moderately insulated
    (3.85, 100.0, 40.0, 2.0),    # insulation retrofit
    (8.0, 100.0, 40.0, 2.0),     # highly insulated
    (1.35, 165.0, 72.0, 1.1),
    (1.35, 165.0, 72.0, 2.7),
])
def test_slab_series_recovers_iso13370_steady_transmittance(material_r, area, perimeter, conductivity):
    building = slab_case(material_r, area, perimeter, conductivity)
    with _patched_weather(n=8, t_out=-2):
        boundary = ISO52016.Temp_calculation_of_ground(building, weather_source="epw", psi_k=0)
    links = ISO52016.Conductance_node_of_element(building, lambda_gr=boundary.soil_conductivity_W_mK).h_pli_eli[:, 0]
    width = 2 * area / perimeter
    thickness = 0.265 + conductivity * (0.17 + material_r + 0.04)
    if thickness < width:
        expected = 2 * conductivity / (np.pi * width + thickness) * np.log1p(np.pi * width / thickness)
    else:
        expected = conductivity / (0.457 * width + thickness)
    r_soil = 0.5 / conductivity
    assert boundary.ground_contact_area == pytest.approx(area)
    assert sum(1 / links) == pytest.approx(material_r + r_soil)
    assert boundary.steady_u_W_m2K == pytest.approx(expected)
    assert 1 / (1 / 5.83 + sum(1 / links) + boundary.R_gr_ve) == pytest.approx(expected)
    if material_r == 0.614965989 and area == 62.0:
        assert boundary.steady_u_W_m2K == pytest.approx(0.567, abs=0.0005)


@pytest.mark.parametrize("control_mode", ["standard", "ahu_causal"])
def test_slab_solver_uses_the_same_soil_conductivity_as_the_ground_helper(control_mode):
    building = slab_case(0.615, 62.69, 32, 1.4)
    matrices = []
    solve = np.linalg.solve

    def observe(matrix, rhs):
        if matrix.shape == (6, 6):
            matrices.append(matrix.copy())
        return solve(matrix, rhs)

    with patch.object(np.linalg, "solve", new=observe):
        _, trace, _, nodes = run_probe(building, control_mode=control_mode)
    assert matrices
    for matrix in matrices:
        assert matrix[1, 2] == pytest.approx(-2 / (0.5 / 1.4))
        assert matrix[2, 1] == pytest.approx(matrix[1, 2])
    assert nodes.loc[nodes.local_node == 2, "capacity_J_K"].iloc[0] == pytest.approx(62.69 * 1_000_000)
    assert trace.whole_network_residual_W.abs().max() < 1e-8


@pytest.mark.parametrize("tilt, sky_view", [(0, 1.0), (90, 0.5), (180, 0.0)])
def test_pvgis_longwave_sky_and_ground_view_factors(tilt, sky_view):
    sky, air, surface, emissivity = -5.0, 10.0, 14.0, 0.9
    frame = pd.DataFrame({"T2m": [air], "IR(h)": [SIGMA * (sky + 273.15)**4]})
    assert _sky_temperature_from_weather(frame, 0, "epw_ir") == pytest.approx(sky)
    coefficient, reference = _dynamic_external_radiative_h_and_ref(
        {"orientation": {"tilt": tilt}}, surface, sky, air, emissivity)
    kelvin_fourth = np.power(np.array([surface, sky, air]) + 273.15, 4)
    expected = emissivity * SIGMA * np.dot([1, -sky_view, -(1 - sky_view)], kelvin_fourth)
    assert coefficient * (surface - reference) == pytest.approx(expected)
