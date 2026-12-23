"""Small independent checks for the legacy RC solver findings in BREEZE Phase A2."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from examples.breeze_edilclima.phase_a2_rc import RCTrace
from pybuildingenergy.source.utils import ISO52016, SIGMA, _dynamic_external_radiative_h_and_ref, _sky_temperature_from_weather
from tests.test_ventilation_boundary import _legacy_building, _patched_weather, _run_single_zone_engine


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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Legacy shutter updates only the exterior node's link coefficient")
def test_closed_shutter_should_use_reciprocal_conductance():
    building = _legacy_building([])
    door = dict(building["building_surface"][0], name="Door", type="transparent", area=2.0, u_value=4.0, g_value=0.0,
                movable_shading={"type": "external_shutter", "closed": {"g_value": 0.0, "u_value": 1 / (0.25 + 0.30)},
                                 "control": {"mode": "always_closed"}})
    building["building_surface"] = [door]
    _, trace, *_ = run_probe(building)
    assert trace.matrix_max_abs_residual_W.max() < 1e-8
    assert trace.max_link_conductance_asymmetry_W_K.max() < 1e-8
    assert trace.whole_network_residual_W.abs().max() < 1e-8


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Legacy Q_storage sums areal capacities as if each surface were 1 m²")
def test_sensible_storage_output_should_match_total_capacity_times_temperature_change():
    building = _legacy_building([])
    building["building_surface"][0].update(area=18, thermal_capacity=140_000)
    result, trace, *_ = run_probe(building)
    assert trace.whole_network_residual_W.abs().max() < 1e-8
    assert trace.fabric_storage_W.abs().max() > 10
    np.testing.assert_allclose(result.Q_storage, trace.physical_storage_W, rtol=0, atol=1e-8)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Legacy ISO 13370 helper hardcodes 5.3 m² K/W rather than reading the slab")
def test_ground_boundary_should_respond_to_slab_resistance():
    original = _legacy_building([])
    original["building_surface"][0].update(boundary="GROUND", u_value=1.2)
    insulated = deepcopy(original)
    insulated["building_surface"][0]["u_value"] = 0.2
    with _patched_weather(n=8, t_out=-2):
        a = ISO52016.Temp_calculation_of_ground(original, weather_source="epw", psi_k=0)
        b = ISO52016.Temp_calculation_of_ground(insulated, weather_source="epw", psi_k=0)
    assert a.R_gr_ve != pytest.approx(b.R_gr_ve)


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
