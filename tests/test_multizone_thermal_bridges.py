"""Envelope-only regression for explicit bridges in buildings without a ground slab."""

import numpy as np
import pytest

from pybuildingenergy.source.utils import ISO52016
from tests.test_ventilation_boundary import _adiabatic_surface, _one_zone_building, _patched_weather


def _solve(construction, *, enabled=True, outdoor=5.0, floating=False):
    building = _one_zone_building(custom_h_ve=0.0)
    building["building_parameters"]["construction"] = construction
    building["zones"] = [
        dict(building["zones"][0], name=name, net_floor_area=area,
             heating_setpoint=20.0, cooling_setpoint=20.0, free_floating=floating)
        for name, area in (("small", 25.0), ("large", 75.0))
    ]
    building["building_surface"] = [_adiabatic_surface(z["name"]) for z in building["zones"]]
    with _patched_weather(n=3, t_out=outdoor):
        return ISO52016.simulate_envelope_multizone_free_floating(
            building, warmup_hours=0, use_profiles=False, include_thermal_bridges=enabled,
            include_internal_gains=False, include_solar=False, include_ventilation=False,
            hvac_control_variable="air", c_int_per_A_us=10000.0,
        )


@pytest.mark.parametrize("construction", [
    {"thermal_bridge_heat_W_K": 100.0},
    {"thermal_bridges": 100.0},
    {"thermal_bridge_length_m": 200.0, "thermal_bridge_psi_W_mK": 0.5},
])
@pytest.mark.parametrize("outdoor", [5.0, 30.0])
def test_no_ground_bridge_load_follows_floor_area(construction, outdoor):
    result = _solve(construction, outdoor=outdoor)
    for name, share in (("small", 0.25), ("large", 0.75)):
        expected = 100.0 * share * (20.0 - outdoor)
        np.testing.assert_allclose(result[f"Q_HVAC_{name}"], expected, atol=1e-8)


@pytest.mark.parametrize("construction, enabled", [
    ({}, True),
    ({"thermal_bridge_heat_W_K": 0.0}, True),
    ({"thermal_bridge_heat_W_K": 100.0}, False),
])
def test_no_ground_no_implicit_bridge_load(construction, enabled):
    result = _solve(construction, enabled=enabled)
    np.testing.assert_allclose(result[["Q_HVAC_small", "Q_HVAC_large"]], 0.0, atol=1e-8)


def test_no_ground_free_floating_bridge_energy_balance():
    result = _solve({"thermal_bridge_heat_W_K": 100.0}, floating=True)
    for name, area in (("small", 25.0), ("large", 75.0)):
        air = result[f"T_air_{name}"].to_numpy()
        storage_w = area * 10000.0 * np.diff(air, prepend=20.0) / 3600.0
        np.testing.assert_allclose(storage_w, area * (5.0 - air), atol=1e-8)


def test_no_ground_rejects_mixed_bridge_inputs():
    with pytest.raises(ValueError, match="not both"):
        _solve({"thermal_bridge_heat_W_K": 100.0, "thermal_bridge_length_m": 20.0,
                "thermal_bridge_psi_W_mK": 0.5})
