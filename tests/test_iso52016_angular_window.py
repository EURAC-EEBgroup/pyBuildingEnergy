"""Optional angle-dependent window g-value (``solar_transmittance_angular``).

ISO 52016-1 Formula (E.3) uses one constant F_w per window. With
``solar_transmittance_angular`` the engine computes F_w every hour from the
g-value at the angle of incidence (beam and circumsolar) and the hemispherical
g-value (diffuse and ground-reflected). Windows without the key are unchanged.
"""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from pybuildingenergy.source import utils
from pybuildingenergy.source.utils import ISO52016
from tests.test_iso52016_frame_area_fraction import _south_window
from tests.test_ventilation_boundary import _legacy_building, _minimal_profile_df, _patched_profiles

ANGLES = list(range(0, 100, 10))
G_ANGULAR = [0.769, 0.768, 0.766, 0.761, 0.748, 0.718, 0.651, 0.509, 0.267, 0.0]  # ASHRAE 140 Table 7-12
SPEC = {"incidence_angles_deg": ANGLES, "g_values": G_ANGULAR, "g_diffuse": 0.670}

I_DIR, I_DIF, COS_INC = 200.0, 100.0, np.cos(np.radians(60.0))


@contextmanager
def _weather(n=24):
    """Sun on the south facade only, at 60 deg incidence."""
    idx = pd.date_range("2023-06-01", periods=n, freq="h")
    sim_df = pd.DataFrame(index=idx)
    sim_df["T2m"] = 10.0
    sim_df["WS10m"] = 0.0
    for ori in ("HOR", "NV", "EV", "SV", "WV"):
        lit = ori == "SV"
        sim_df[f"I_sol_dif_{ori}"] = I_DIF if lit else 0.0
        sim_df[f"I_sol_dir_w_{ori}"] = I_DIR if lit else 0.0
        sim_df[f"I_sol_tot_{ori}"] = I_DIR + I_DIF if lit else 0.0
        sim_df[f"cos_inc_{ori}"] = COS_INC if lit else -1.0
    mock_wb = MagicMock()
    mock_wb.simulation_df = sim_df
    mock_ci = MagicMock()
    mock_ci.sim_df = sim_df
    with patch.object(ISO52016, "Weather_data_bui", return_value=mock_wb), \
         patch("pybuildingenergy.source.utils.Calculation_ISO_52010", return_value=mock_ci):
        yield sim_df


def _solar_gains(window, control_mode="standard", n=24):
    bld = _legacy_building([{
        "name": "inf", "ventilation_type": "prescribed",
        "heat_transfer_coefficient_w_k": 50.0, "source_temperature_c": 10.0,
    }])
    bld["building_surface"].append(window)
    with _weather(n), _patched_profiles(_minimal_profile_df(n)):
        result = ISO52016._single_zone_52016_engine(
            bld, control_mode=control_mode, weather_source="epw",
            path_weather_file=None, warmup_hours=0,
        )
    out = result[0] if isinstance(result, tuple) else result
    return out["Q_solar_gains"].to_numpy()


def _expected_fw():
    g_60 = G_ANGULAR[6]
    return (g_60 / 0.769 * I_DIR + 0.670 / 0.769 * I_DIF) / (I_DIR + I_DIF)


@pytest.mark.parametrize("control_mode", ["standard", "ahu_causal"])
def test_hourly_fw_from_the_angle_of_incidence(control_mode):
    reference = _solar_gains(_south_window(solar_transmittance_correction_factor=1.0),
                             control_mode=control_mode)
    angular = _solar_gains(_south_window(solar_transmittance_angular=SPEC),
                           control_mode=control_mode)
    assert reference.max() > 0.0
    np.testing.assert_allclose(angular, reference * _expected_fw(), rtol=1e-9, atol=1e-9)


def test_flat_angular_table_equals_a_unit_fw():
    flat = {"incidence_angles_deg": [0, 90], "g_values": [0.6, 0.6], "g_diffuse": 0.6}
    reference = _solar_gains(_south_window(solar_transmittance_correction_factor=1.0))
    np.testing.assert_allclose(_solar_gains(_south_window(solar_transmittance_angular=flat)),
                               reference, rtol=1e-12)


def test_fw_series_formula_and_dark_hours():
    sim_df = pd.DataFrame({
        "I_sol_dir_w_SV": [0.0, 300.0, 0.0],
        "I_sol_dif_SV": [0.0, 100.0, 50.0],
        "cos_inc_SV": [-0.5, 1.0, 0.0],
    })
    surface = {"name": "w", "ISO52016_orientation_string": "SV", "solar_transmittance_angular": SPEC}
    fw = utils._angular_window_fw_series(surface, sim_df)
    r_dif = 0.670 / 0.769
    np.testing.assert_allclose(fw, [r_dif, (300.0 + r_dif * 100.0) / 400.0, r_dif])


@pytest.mark.parametrize("spec,match", [
    ({"g_values": G_ANGULAR, "g_diffuse": 0.67}, "incidence_angles_deg"),
    ({**SPEC, "incidence_angles_deg": [10, 20]}, "at least two angles|increase"),
    ({**SPEC, "incidence_angles_deg": list(range(90, -10, -10))}, "increase"),
    ({**SPEC, "g_values": [1.2] + G_ANGULAR[1:]}, r"\[0, 1\]"),
    ({**SPEC, "g_diffuse": -0.1}, r"\[0, 1\]"),
    ("table", "must be a dict"),
])
def test_invalid_angular_spec_is_rejected(spec, match):
    with pytest.raises(ValueError, match=match):
        utils._angular_window_spec({"name": "w", "solar_transmittance_angular": spec})


def test_angular_and_constant_fw_together_are_rejected():
    with pytest.raises(ValueError, match="not both"):
        utils._angular_window_spec({"name": "w", "solar_transmittance_angular": SPEC,
                                    "solar_transmittance_correction_factor": 0.9})


def test_angular_window_needs_the_weather_frame():
    with pytest.raises(ValueError, match="hourly weather frame"):
        ISO52016._corrected_window_g_value({"name": "w", "solar_transmittance_angular": SPEC}, 0.769)


def test_windows_without_the_key_keep_the_constant_fw():
    assert ISO52016._corrected_window_g_value({"name": "w"}, 0.5) == pytest.approx(0.45)
    assert ISO52016._corrected_window_g_value(
        {"name": "w", "solar_transmittance_correction_factor": 0.8}, 0.5, pd.DataFrame(), 0
    ) == pytest.approx(0.4)
    assert not utils._has_angular_windows({"building_surface": [{"name": "w"}]})


def test_aggregation_keeps_the_angular_table_and_separates_different_tables():
    def window(name, spec):
        return dict(_south_window(name, area=2.0, solar_transmittance_angular=spec),
                    ISO52016_type_string="W", ISO52016_orientation_string="SV",
                    boundary="OUTDOORS")

    other = {**SPEC, "g_diffuse": 0.5}
    bui = {"building_surface": [window("a", SPEC), window("b", SPEC), window("c", other)]}
    merged = ISO52016._aggregate_surfaces_by_direction(bui)["building_surface"]
    windows = [s for s in merged if s["type"] == "transparent"]
    assert len(windows) == 2
    assert sorted(s["area"] for s in windows) == [2.0, 4.0]
    for s in windows:
        assert s["solar_transmittance_angular"] in (SPEC, other)
        assert "solar_transmittance_correction_factor" not in s
