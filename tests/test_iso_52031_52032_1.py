"""ISO 52031:2020 (emission) and ISO 52032-1:2022 (distribution) optional methods.

Expected values are worked out by hand from the formulae and Annex B tables of the
standards.  The default methods (EN 15316-2 / EN 15316-3) must stay unchanged.
"""

import copy
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator
from pybuildingenergy.source.distribution_52032_1 import (
    default_distribution_config,
    max_length_dhw,
    max_length_heating,
    pipe_lengths_dhw,
    pipe_lengths_heating,
    simplified_average_temperature_C,
)
from pybuildingenergy.source.emission_15316_2 import EmissionSystemCalculator
from pybuildingenergy.source.emission_52031 import (
    Emission52031Calculator,
    radiation_high_room_K,
    resolve_temperature_variations,
    stratification_high_room_K,
)


def _frame(n=4, **cols):
    idx = pd.date_range("2025-01-01", periods=n, freq="h")
    return pd.DataFrame({k: (v if np.ndim(v) else [v] * n) for k, v in cols.items()}, index=idx)


# ---------------------------------------------------------------- ISO 52031
RADIATOR = {
    "emitter": "radiator", "control": "pi", "over_temperature_K": 30,
    "radiator_location": "external_wall", "hydronic_balancing": "static_per_emitter", "n_emitters": 8,
}


def test_default_emission_method_is_en_15316_2_and_unchanged():
    cfg = {"heating": {"control_K": 1.2, "stratification_K": 0.4}}
    data = _frame(T_ext=0.0, T_op=20.0, Q_H_kWh=5.0, Q_C_kWh=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = EmissionSystemCalculator(cfg).run_timeseries(data)
        b = EmissionSystemCalculator({**cfg, "method": "en_15316_2"}).run_timeseries(data)
    pd.testing.assert_frame_equal(a.timeseries, b.timeseries)
    assert a.summary.keys() == b.summary.keys()
    assert all(a.summary[k] == b.summary[k] or (np.isnan(a.summary[k]) and np.isnan(b.summary[k])) for k in a.summary)
    assert EmissionSystemCalculator(cfg).requires_recalculated_need is True


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        EmissionSystemCalculator({"method": "iso_99999"})
    with pytest.raises(ValueError):
        DistributionSystemCalculator({"method": "iso_99999"})


def test_annex_b_radiator_variations():
    comp = resolve_temperature_variations("H", RADIATOR)
    assert comp["str"] == pytest.approx((0.5 + 0.3) / 2)      # Table B.2, (B.1)
    assert comp["ctr"] == pytest.approx(1.2)                  # PI, not certified
    assert comp["im_emt"] == pytest.approx(-0.3)
    assert comp["hydr"] == pytest.approx(0.3)                 # Table B.1, n <= 10
    comp2 = resolve_temperature_variations("H", {**RADIATOR, "certified_control": True, "n_emitters": 12})
    assert comp2["ctr"] == pytest.approx(0.7) and comp2["hydr"] == pytest.approx(0.4)


def test_formula_10_heating_loss():
    calc = EmissionSystemCalculator({"method": "iso_52031", "heating": RADIATOR})
    assert calc.requires_recalculated_need is False
    delta = 0.4 + 1.2 + 0.0 + 0.0 - 0.3 + 0.3 + 0.0
    assert calc.temperature_increase_K("H") == pytest.approx(delta)
    res = calc.run_timeseries(_frame(T_ext=0.0, T_op=20.0, Q_H_kWh=10.0, Q_C_kWh=0.0))
    expected = 10.0 * delta / (20.0 + delta - 0.0)            # Formula (10), (11)
    assert res.timeseries["Q_H_em_ls_kWh"].iloc[0] == pytest.approx(expected)
    assert res.timeseries["Q_H_em_in_kWh"].iloc[0] == pytest.approx(10.0 + expected)
    assert res.summary["e_H_em_ls_an"] == pytest.approx((10 + expected) / 10)   # Formula (15)


def test_formula_10_cooling_loss_and_sign_convention():
    cfg = {"emitter": "ceiling_cooling", "control": "pi", "solar_internal_gains": "average"}
    calc = Emission52031Calculator({"cooling": cfg})
    delta = 0.0 - 1.2 - 0.2 + 0.3          # losses (Table B.11) + intermittent control reduction
    assert calc.temperature_increase_K("C") == pytest.approx(delta)
    res = calc.run_timeseries(_frame(T_ext=30.0, T_op=26.0, Q_H_kWh=0.0, Q_C_kWh=4.0))
    expected = 4.0 * delta / ((26.0 + delta) - (30.0 + 8.0))  # Formula (10), (12)
    assert expected > 0
    assert res.timeseries["Q_C_em_ls_kWh"].iloc[0] == pytest.approx(expected)
    literal = Emission52031Calculator({"cooling": cfg, "cooling_sign_convention": "literal"})
    assert literal.temperature_increase_K("C") == pytest.approx(0.0 - 1.2 - 0.2 - 0.3)


def test_negative_variation_gives_no_negative_loss():
    cfg = {"heating": {**RADIATOR, "certified_control": True, "room_automation": "networked",
                       "hydronic_balancing": "dynamic_per_emitter"}}
    calc = Emission52031Calculator(cfg)
    assert calc.temperature_increase_K("H") < 0
    res = calc.run_timeseries(_frame(T_ext=0.0, T_op=20.0, Q_H_kWh=10.0, Q_C_kWh=0.0))
    assert (res.timeseries["Q_H_em_ls_kWh"] == 0).all()


def test_formulae_8_and_9_high_rooms():
    assert stratification_high_room_K(0.2, 10.0) == pytest.approx(10 * 0.2 / 16 * (5 - 1.1))
    rad = radiation_high_room_K(0.55, 70.0, 10.0)
    assert rad == pytest.approx(10 * (0.36 / 0.75 + 0.354 - 0.9))
    comp = resolve_temperature_variations("H", {
        "emitter": "large_space", "large_space_emitter": "radiant_tube_standard",
        "room_height_m": 10.0, "specific_heat_power_W_m2": 70.0, "control": "pi",
    })
    assert comp["str"] == pytest.approx(stratification_high_room_K(0.2, 10.0))
    assert comp["rad"] == pytest.approx(rad)


def test_auxiliary_energy_formulae_17_18():
    calc = Emission52031Calculator({"heating": {**RADIATOR, "fan_power_W": 10.0, "fan_count": 3,
                                                "direct_heating_unit": "luminous", "direct_heating_units": 2}})
    data = _frame(T_ext=0.0, T_op=20.0, Q_H_kWh=2.0, Q_C_kWh=0.0, t_h_rl=0.5)
    res = calc.run_timeseries(data)
    assert res.timeseries["W_H_em_aux_kWh"].iloc[0] == pytest.approx((10 * 3 + 25 * 2) * 0.5 / 1000)


def test_explicit_product_values_override_defaults():
    comp = resolve_temperature_variations("H", {**RADIATOR, "control_K": 0.35, "radiation_K": -0.2})
    assert comp["ctr"] == 0.35 and comp["rad"] == -0.2


# ---------------------------------------------------------------- ISO 52032-1
def test_annex_b_pipe_lengths():
    v = pipe_lengths_heating(20, 10, 3, 2)
    assert v == pytest.approx({"V": 2 * 20 + 0.0325 * 200 + 6, "S": 0.025 * 200 * 3 * 2, "A": 0.55 * 200 * 2})
    assert pipe_lengths_heating(20, 10, 3, 2, shafts="outside")["V"] == pytest.approx(40 + 0.01625 * 20 * 100)
    assert max_length_heating(20, 10, 3, 2) == pytest.approx(2 * (20 + 5 + 6 + 10))
    d = pipe_lengths_dhw(20, 10, 3, 2)
    assert d == pytest.approx({"V": 40 + 0.0125 * 200, "S": 0.075 * 200 * 2 * 3, "A": 0.075 * 200 * 2})
    assert max_length_dhw(20, 3, 2) == pytest.approx(40 + 2.5 + 6)
    cfg = default_distribution_config("heating", 20, 10, 3, 2, building_age="1980_1995", heat_meter=True)
    assert cfg["pipe_sections"][0]["linear_thermal_transmittance_W_mK"] == 0.3
    assert cfg["pipe_sections"][0]["ambient_temperature_C"] == 13.0
    assert cfg["additional_pressure_kPa"] == pytest.approx(2.0 + 10.0)


def _dhw_cfg(method, sections, **extra):
    return {"method": method, "dhw": {"pipe_sections": sections, "dhw_temperature_C": 55.0,
                                      "dhw_return_deltaT_K": 5.0, **extra}}


def test_dhw_stub_operation_and_formula_10():
    stub = {"length_m": 10.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": False}
    data = _frame(n=2, Q_W_kWh=[1.0, 0.0])
    ts = DistributionSystemCalculator(_dhw_cfg("iso_52032_1", [stub])).run_timeseries(data).timeseries
    assert ts["Q_W_dis_ls_kWh"].iloc[0] == pytest.approx(0.3 * 35 * 10 / 1000)        # (7), theta_W
    t_avg = simplified_average_temperature_C(0.3)
    assert ts["Q_W_dis_ls_kWh"].iloc[1] == pytest.approx(0.3 * (t_avg - 20) * 10 / 1000)  # (8), (10)


def test_dhw_circulation_loop_formula_2():
    loop = {"length_m": 10.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": True}
    data = _frame(n=3, Q_W_kWh=[0.0, 0.5, 0.0])
    cfg = _dhw_cfg("iso_52032_1", [loop], operation_mode="continuous")
    ts = DistributionSystemCalculator(cfg).run_timeseries(data).timeseries
    assert ts["Q_W_dis_ls_kWh"].to_numpy() == pytest.approx([0.3 * (52.5 - 20) * 10 / 1000] * 3)


def test_dhw_cooling_down_formula_9_energy_bound():
    vol = 0.002
    stub = {"length_m": 10.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": False,
            "pipe_volume_m3": vol}
    data = _frame(n=48, Q_W_kWh=[1.0] + [0.0] * 47)
    ts = DistributionSystemCalculator(_dhw_cfg("iso_52032_1", [stub])).run_timeseries(data).timeseries
    idle = ts["Q_W_dis_ls_kWh"].iloc[1:].to_numpy()
    assert np.all(np.diff(idle) <= 1e-15)                     # cooling down
    stored = 1.163e-3 * 990 * vol * (55 - 20)
    assert idle.sum() == pytest.approx(stored, rel=1e-3)       # all the stored heat, no more
    k = 0.3 * 10 / (1000 * 1.163e-3 * 990 * vol)
    first = 0.3 * 10 / 1000 * (55 - 20) * (1 - math.exp(-k)) / k
    assert idle[0] == pytest.approx(first)


def test_stub_volume_term_ignored_with_warning():
    cfg = _dhw_cfg("iso_52032_1", [], stub_volume_m3=0.001)
    with pytest.warns(RuntimeWarning, match="stub_volume_m3"):
        DistributionSystemCalculator(cfg).run_timeseries(_frame(n=2, Q_W_kWh=[1.0, 0.0]))


def test_heating_and_pumps_identical_between_methods():
    cfg = {"heating": {"pipe_sections": [{"length_m": 50, "psi_W_mK": 0.3, "ambient_temperature_C": 13}],
                       "nominal_power_kW": 10, "max_length_m": 60, "additional_pressure_kPa": 2}}
    data = _frame(n=5, Q_H_kWh=[0, 2, 5, 8, 1], T_ext=0.0)
    a = DistributionSystemCalculator(cfg).run_timeseries(data)
    b = DistributionSystemCalculator({**cfg, "method": "iso_52032_1"}).run_timeseries(data)
    pd.testing.assert_frame_equal(a.timeseries, b.timeseries)


# ---------------------------------------------------------------- review fixes
def test_cooling_literal_applies_formula_3_with_minus():
    cfg = {"emitter": "ceiling_cooling", "control": "pi", "solar_internal_gains": "average"}
    data = _frame(T_ext=30.0, T_op=26.0, Q_H_kWh=0.0, Q_C_kWh=4.0)
    lit = Emission52031Calculator({"cooling": cfg, "cooling_sign_convention": "literal"})
    delta = 0.0 - 1.2 - 0.2 - 0.3                              # Formula (4), printed values
    res = lit.run_timeseries(data).timeseries
    assert res["theta_C_int_inc_C"].iloc[0] == pytest.approx(26.0 - delta)   # Formula (3)
    assert res["Q_C_em_ls_kWh"].iloc[0] == pytest.approx(4.0 * delta / ((26.0 - delta) - 38.0))
    assert lit.equivalent_cooling_setpoint_C(26.0) == pytest.approx(26.0 - delta)
    phys = Emission52031Calculator({"cooling": cfg}).run_timeseries(data).timeseries
    assert phys["Q_C_em_ls_kWh"].iloc[0] == pytest.approx(4.0 * -1.1 / ((26.0 - 1.1) - 38.0))


def test_annex_b_auxiliary_power_defaults():
    data = _frame(T_ext=30.0, T_op=26.0, Q_H_kWh=0.0, Q_C_kWh=1.0, t_h_rl=1.0)
    fc = Emission52031Calculator({"cooling": {"emitter": "fan_coil_ceiling", "fan_count": 1}})
    assert fc.run_timeseries(data).timeseries["W_C_em_fan_aux_kWh"].iloc[0] == pytest.approx(0.010)  # B.13
    act = Emission52031Calculator({"cooling": {"emitter": "ceiling_cooling", "control_count": 4,
                                               "actuator_type": "electro_thermal"}})
    assert act.run_timeseries(data).timeseries["W_C_em_control_aux_kWh"].iloc[0] == pytest.approx(0.004)  # B.12
    own = Emission52031Calculator({"cooling": {"emitter": "fan_coil_ceiling", "fan_count": 1, "fan_power_W": 25}})
    assert own.run_timeseries(data).timeseries["W_C_em_fan_aux_kWh"].iloc[0] == pytest.approx(0.025)


def test_multizone_mixed_methods_shift_only_en_zones(monkeypatch):
    from types import SimpleNamespace

    from pybuildingenergy.source import composer

    idx = pd.date_range("2025-01-01", periods=3, freq="h")
    hourly = pd.DataFrame({"T_ext": 0.0, "T_op_EN": 20.0, "T_op_ISO": 20.0,
                           "Q_HVAC_EN": 1000.0, "Q_HVAC_ISO": 1000.0}, index=idx)
    seen = []

    def fake(cfg, include_total=False, **kw):
        seen.append(copy.deepcopy(cfg["building"]))
        return SimpleNamespace(hourly=hourly)

    monkeypatch.setattr(composer, "simulate_multizone", fake)
    config = {"building": {"zones": [{"name": "EN"}, {"name": "ISO"}]}}
    em = {"EN": {"heating": {"control_K": 1.0}}, "ISO": {"method": "iso_52031", "heating": RADIATOR}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        composer.simulate_multizone_emission(config, em, couple_emitter_capacity=False)
    assert len(seen) == 2                                     # base + recalculation for the EN zone
    zones = {z["name"]: z for z in seen[1]["zones"]}
    assert zones["EN"]["heating_setpoint"] == pytest.approx(21.0)
    assert "heating_setpoint" not in zones["ISO"]             # ISO zone not shifted


def test_dhw_circulation_pump_follows_circulation():
    loop = {"length_m": 30.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": True}
    stub = {"length_m": 10.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": False}
    data = _frame(n=3, Q_W_kWh=[0.0, 0.5, 0.0])
    base = {"max_length_m": 30.0, "additional_pressure_kPa": 5.0, "operation_mode": "continuous"}
    r = DistributionSystemCalculator(_dhw_cfg("iso_52032_1", [loop, stub], **base)).run_timeseries(data)
    w = r.timeseries["W_W_dis_aux_kWh"].to_numpy()
    assert np.all(w > 0) and w == pytest.approx([w[0]] * 3)   # runs also without tapping, constant flow
    v_loop = 0.3 * 30 * (55 - 20) / 1000 / (1.15 * 5.0)       # design loop flow (stated assumption)
    assert r.timeseries["V_W_des_m3_h"].iloc[0] == pytest.approx(v_loop)
    no_loop = DistributionSystemCalculator(_dhw_cfg("iso_52032_1", [stub], **base)).run_timeseries(data)
    assert (no_loop.timeseries["W_W_dis_aux_kWh"] == 0).all()  # no circulation, no circulation pump


def test_psi_formulae_3_to_6_and_quality_report():
    from pybuildingenergy.source.distribution_52032_1 import psi_insulated, psi_non_insulated

    psi = psi_insulated(0.022, 0.062, 0.035, 8.0)
    assert psi == pytest.approx(math.pi / (math.log(0.062 / 0.022) / 0.07 + 1 / (8 * 0.062)))
    assert psi_non_insulated(0.0, 0.028, None, 10.0) == pytest.approx(10 * math.pi * 0.028)   # (6)
    sec = {"section": "V", "length_m": 20.0, "ambient_temperature_C": 13.0, "pipe_type": "insulated",
           "inner_diameter_m": 0.022, "outer_diameter_m": 0.062,
           "insulation_conductivity_W_mK": 0.035, "h_a_W_m2K": 8.0}
    cfg = {"method": "iso_52032_1", "heating": {
        "pipe_sections": [sec, {"section": "A", "length_m": 5.0, "psi_W_mK": 0.3}],
        "nominal_power_kW": 5, "max_length_m": 40, "hydraulic_correction_factor": 1.15}}
    calc = DistributionSystemCalculator(cfg)
    assert calc.services["H"]["pipe_sections"][0]["linear_thermal_transmittance_W_mK"] == pytest.approx(psi)
    res = calc.run_timeseries(_frame(n=3, Q_H_kWh=[1.0, 2.0, 0.0], T_ext=0.0))
    rep = calc.quality_control_report(res).set_index("service")
    assert rep.loc["heating", "L_V_m"] == 20.0 and rep.loc["heating", "L_A_m"] == 5.0
    assert not rep.loc["heating", "hydraulically_balanced"]
    assert rep.loc["heating", "Q_dis_ls_kWh"] == pytest.approx(res.summary["QH_dis_ls_kWh"])
    with pytest.raises(ValueError, match="h_a"):
        DistributionSystemCalculator({"heating": {"pipe_sections": [{**sec, "h_a_W_m2K": None}]}})


# ---------------------------------------------------------------- second review
def test_public_api_cooling_setpoint_follows_iso_reading():
    cfg = {"emitter": "ceiling_cooling", "control": "pi"}
    data = _frame(T_ext=30.0, T_op=26.0, Q_H_kWh=0.0, Q_C_kWh=4.0)
    for conv in ("physical", "literal"):
        calc = EmissionSystemCalculator({"method": "iso_52031", "cooling": cfg, "cooling_sign_convention": conv})
        series = calc.run_timeseries(data).timeseries["theta_C_int_inc_C"].iloc[0]
        assert calc.equivalent_cooling_setpoint_C(26.0) == pytest.approx(series)
        assert calc.equivalent_heating_setpoint_C(20.0) == pytest.approx(20.0 + calc.temperature_increase_K("H"))


def test_no_circulation_pump_even_in_boost_mode_and_report_lengths():
    stub = {"section": "A", "length_m": 10.0, "equivalent_length_m": 2.0, "psi_W_mK": 0.3,
            "ambient_temperature_C": 20.0, "circulating": False}
    cfg = _dhw_cfg("iso_52032_1", [stub], design_flow_m3_h=0.5, design_delta_pressure_kPa=20.0)
    data = _frame(n=2, Q_W_kWh=[1.0, 0.0], pump_mode_W=["boost", "setback"])
    calc = DistributionSystemCalculator(cfg)
    res = calc.run_timeseries(data)
    assert (res.timeseries["W_W_dis_aux_kWh"] == 0).all()
    rep = calc.quality_control_report(res).set_index("service")
    assert rep.loc["dhw", "L_A_m"] == 10.0 and rep.loc["dhw", "L_equi_m"] == 2.0


def _composed(hvac_patch):
    import pybuildingenergy as pybui

    cfg = pybui.compose_config({"generation": "boiler_15316_4_1", "weather_source": "pvgis", "options": {}},
                               catalog=pybui.build_catalog())
    hvac_patch(cfg["hvac_system"])
    return cfg


def _hourly(**extra):
    idx = pd.date_range("2025-01-15", periods=24, freq="h")
    return pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0, **extra}, index=idx)


def test_simulate_dhw_loop_without_draws_and_hourly_columns():
    import pybuildingenergy as pybui

    loop = {"length_m": 30.0, "psi_W_mK": 0.3, "ambient_temperature_C": "T_cellar", "circulating": True}

    def patch(hv):
        hv["distribution_15316_3_config"]["method"] = "iso_52032_1"
        hv["distribution_15316_3_config"]["dhw"] = {"operation_mode": "continuous", "pipe_sections": [loop],
                                                    "max_length_m": 30.0, "additional_pressure_kPa": 5.0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pybui.simulate(_composed(patch), hourly=_hourly(Q_W_kWh=0.0, T_cellar=12.0))
    assert res.summary["Q_W_need_kWh"] == 0.0
    expected_loss = 0.3 * 30 * (55 - 2.5 - 12) / 1000 * 24      # Formula (7), loop at T_cellar
    assert res.summary["Q_W_dis_in_kWh"] > 0.9 * expected_loss  # minus the recovered pump heat
    assert res.summary["Q_W_dis_in_kWh"] <= expected_loss + 1e-9

    stub = {"length_m": 10.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": False}

    def patch_stub(hv):
        hv["distribution_15316_3_config"]["method"] = "iso_52032_1"
        hv["distribution_15316_3_config"]["dhw"] = {"pipe_sections": [stub]}

    q_w = np.r_[np.full(12, 0.5), np.zeros(12)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = pybui.simulate(_composed(patch_stub), hourly=_hourly(Q_W_kWh=q_w))
        b = pybui.simulate(_composed(patch_stub), hourly=_hourly(Q_W_kWh=q_w, V_tap_W=np.r_[np.ones(6), np.zeros(18)]))
    assert a.summary["Q_W_need_kWh"] == pytest.approx(6.0)     # hourly DHW column used
    assert b.summary["Q_W_dis_in_kWh"] < a.summary["Q_W_dis_in_kWh"]  # V_tap_W: fewer tapping hours


def test_simulate_heating_pipes_with_hourly_ambient_column():
    import pybuildingenergy as pybui

    def to(amb):
        def patch(hv):
            for sec in hv["distribution_15316_3_config"]["heating"]["pipe_sections"]:
                sec["ambient_temperature_C"] = amb
        return patch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        const = pybui.simulate(_composed(to(20.0)), hourly=_hourly(T_cellar=5.0)).summary["Q_H_dis_in_kWh"]
        col = pybui.simulate(_composed(to("T_cellar")), hourly=_hourly(T_cellar=5.0)).summary["Q_H_dis_in_kWh"]
    # sections Psi*L = 0.2*22 + 0.3*14 = 8.6 W/K, 15 K colder for 24 h
    assert col - const == pytest.approx(8.6 * 15 * 24 / 1000, rel=1e-6)


# ---------------------------------------------------------------- third review
def test_simulate_passes_hourly_water_temperatures():
    import pybuildingenergy as pybui

    loop = {"length_m": 30.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": True}

    def patch(hv):
        hv["distribution_15316_3_config"]["method"] = "iso_52032_1"
        hv["distribution_15316_3_config"]["dhw"] = {"operation_mode": "continuous", "pipe_sections": [loop]}
        hv["distribution_15316_3_config"]["cooling"] = {"pipe_sections": [
            {"length_m": 20.0, "psi_W_mK": 0.3, "ambient_temperature_C": 26.0}]}

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in (45.0, 65.0):
            h = _hourly(Q_W_kWh=0.0, theta_W_dis_hot_C=t, Q_C=500.0,
                        theta_C_dis_supply_C=t - 38.0, theta_C_dis_return_C=t - 33.0)
            out[t] = pybui.simulate(_composed(patch), hourly=h).summary
    # Formula (7): loop at theta_W - 2.5, 24 h, psi*L = 9 W/K -> 20 K more = 4.32 kWh
    dw = out[65.0]["Q_W_dis_in_kWh"] - out[45.0]["Q_W_dis_in_kWh"]
    assert dw == pytest.approx(9.0 * 20 * 24 / 1000, rel=1e-6)
    # cooling pipes 6 W/K: mean 9.5 -> 29.5 C against 26 C ambient: less loss when warmer
    assert out[65.0]["Q_C_dis_in_kWh"] < out[45.0]["Q_C_dis_in_kWh"]


def test_simulate_small_loads_not_skipped():
    import pybuildingenergy as pybui

    stub = {"length_m": 10.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": False}

    def patch(hv):
        hv["distribution_15316_3_config"]["method"] = "iso_52032_1"
        hv["distribution_15316_3_config"]["dhw"] = {"pipe_sections": [stub]}

    q_w = np.r_[0.4, np.zeros(23)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pybui.simulate(_composed(patch), hourly=_hourly(Q_W_kWh=q_w, Q_C=np.r_[40.0, np.zeros(23)]))
    assert res.summary["Q_W_need_kWh"] == pytest.approx(0.4)
    assert res.summary["Q_W_dis_in_kWh"] > 0.4 + 0.1          # stub losses over the day are counted
    direct = DistributionSystemCalculator(_dhw_cfg("iso_52032_1", [stub])).run_timeseries(
        _frame(n=24, Q_W_kWh=q_w)).summary["QW_dis_in_kWh"]
    assert res.summary["Q_W_dis_in_kWh"] == pytest.approx(direct, rel=0.05)  # same network (55 C default)


# ---------------------------------------------------------------- fourth review
def test_simulate_heating_supply_return_from_hourly_input():
    import pybuildingenergy as pybui

    def keep(hv):
        pass

    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sup, ret in ((35.0, 25.0), (55.0, 45.0)):
            h = _hourly(theta_H_dis_supply_C=sup, theta_H_dis_return_C=ret)
            res[sup] = pybui.simulate(_composed(keep), hourly=h).summary["Q_H_dis_in_kWh"]
        base = pybui.simulate(_composed(keep), hourly=_hourly()).summary["Q_H_dis_in_kWh"]
    # default sections: Psi*(L+L_eq) = 0.2*22 + 0.3*14 = 8.6 W/K, mean +20 K, 24 h
    assert res[55.0] - res[35.0] == pytest.approx(8.6 * 20 * 24 / 1000, rel=1e-6)
    assert base not in (res[35.0], res[55.0])


@pytest.mark.parametrize("method", ["en_15316_2", "iso_52031"])
def test_simulate_cooling_emitter_capacity_unmet_and_backup(method):
    import pybuildingenergy as pybui

    def with_backup(backup):
        def patch(hv):
            hv["emission_calculation_mode"] = "en15316-2"
            em = hv.setdefault("emission_15316_2_config", {})
            em["method"] = method
            em["cooling"] = {"nominal_power_kW": 1.0, "backup_available": backup, "notify_inc_fallback": False}
            if method == "iso_52031":
                em["cooling"].update({"emitter": "fan_coil_ceiling", "control": "pi"})
                em["heating"] = RADIATOR
            hv["distribution_15316_3_config"].pop("cooling", None)
        return patch

    h = _hourly(Q_H=0.0, Q_C=4000.0, T_ext=30.0, T_op=26.0)   # 96 kWh in 24 h, terminal 1 kW

    def run(backup):
        cfg = _composed(with_backup(backup))
        cfg["options"]["autosize"] = False                    # keep the 1 kW terminal
        return pybui.simulate(cfg, hourly=h).summary

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        no, yes = run(False), run(True)
    assert no["Q_C_em_unmet_kWh"] == pytest.approx(72.0)
    assert no["Q_unmet_kWh"] >= 72.0
    assert yes["Q_C_em_unmet_kWh"] == 0.0 and yes["Q_C_em_backup_kWh"] == pytest.approx(72.0)
    assert yes["Q_C_gen_demand_kWh"] == pytest.approx(no["Q_C_gen_demand_kWh"] + 72.0)


# ---------------------------------------------------------------- fifth review
@pytest.mark.parametrize("method", ["en_15316_2", "iso_52031"])
def test_simulate_heating_emitter_capacity_unmet_and_backup(method):
    import pybuildingenergy as pybui

    def run(backup):
        def patch(hv):
            hv["emission_calculation_mode"] = "en15316-2"
            em = hv.setdefault("emission_15316_2_config", {})
            em["method"] = method
            base = RADIATOR if method == "iso_52031" else em.get("heating", {})
            em["heating"] = {**base, "nominal_power_kW": 1.0, "backup_available": backup,
                             "notify_inc_fallback": False}
        cfg = _composed(patch)
        cfg["options"]["autosize"] = False                    # keep the 1 kW terminal
        return pybui.simulate(cfg, hourly=_hourly(Q_H=4000.0)).summary   # 96 kWh in 24 h

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        no, yes = run(False), run(True)
    gap = no["Q_H_em_unmet_kWh"]
    if method == "iso_52031":
        assert gap == pytest.approx(72.0)     # 96 - 1 kW * 24 h (no need recalculation)
    else:
        assert gap > 72.0                      # EN 15316-2: on the recalculated need
    assert no["Q_unmet_kWh"] >= gap
    assert yes["Q_H_em_unmet_kWh"] == 0.0 and yes["Q_H_em_backup_kWh"] == pytest.approx(gap)
    assert yes["Q_H_gen_demand_kWh"] > no["Q_H_gen_demand_kWh"] + 0.9 * gap


def test_simulate_heating_pump_part_load_and_mode_from_hourly_input():
    import pybuildingenergy as pybui
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator

    w = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b in (0.25, 1.0):
            w[b] = pybui.simulate(_composed(lambda hv: None), hourly=_hourly(beta_H_dis=b)).summary["W_dis_aux_kWh"]
        cfg = _composed(lambda hv: None)
        base = pybui.simulate(cfg, hourly=_hourly()).summary["W_dis_aux_kWh"]
        boost = pybui.simulate(_composed(lambda hv: None),
                               hourly=_hourly(pump_mode_H="boost")).summary["W_dis_aux_kWh"]
    assert w[0.25] < base < w[1.0]
    # the fast HSC path gives the same heating pump energy as DistributionSystemCalculator
    # (differences between runs: the DHW pump in W_dis_aux_kWh cancels out)
    dcfg = cfg["hvac_system"]["distribution_15316_3_config"]

    def ref(**col):
        df = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 2.0, "Q_C_kWh": 0.0, "Q_W_kWh": 0.0,
                           "time_step_hours": 1.0, **col}, index=_hourly().index)
        return DistributionSystemCalculator(dcfg).run_timeseries(df).timeseries["W_H_dis_aux_kWh"].sum()

    assert w[0.25] - w[1.0] == pytest.approx(ref(beta_H_dis=0.25) - ref(beta_H_dis=1.0), abs=1e-9)
    assert boost - w[1.0] == pytest.approx(ref(pump_mode_H="boost") - ref(beta_H_dis=1.0), abs=1e-9)  # Eq.(30)


@pytest.mark.parametrize("method", ["en_15316_2", "iso_52031"])
def test_simulate_fan_running_time_t_h_rl(method):
    import pybuildingenergy as pybui

    def patch(hv):
        hv["emission_calculation_mode"] = "en15316-2"
        em = hv.setdefault("emission_15316_2_config", {})
        em["method"] = method
        if method == "iso_52031":
            em["heating"] = RADIATOR
        em["cooling"] = {"emitter": "fan_coil_ceiling", "control": "pi", "fan_count": 1,
                         "fan_power_W": 10.0, "notify_inc_fallback": False}

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in (0.25, 1.0):
            h = _hourly(Q_H=0.0, Q_C=2000.0, T_ext=30.0, T_op=26.0, t_h_rl=t)
            out[t] = pybui.simulate(_composed(patch), hourly=h).summary["W_em_aux_kWh"]
    assert out[0.25] == pytest.approx(10 * 0.25 * 24 / 1000)   # Formula (17)
    assert out[1.0] == pytest.approx(10 * 1.0 * 24 / 1000)


# ---------------------------------------------------------------- sixth review
def test_simulate_heating_distribution_follows_the_input_time_step():
    import pybuildingenergy as pybui

    def run(freq, n, mode):
        idx = pd.date_range("2025-01-15", periods=n, freq=freq)
        h = pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0, "pump_mode_H": mode,
                          "Q_W_kWh": 0.0}, index=idx)
        return pybui.simulate(_composed(lambda hv: None), hourly=h).summary

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hourly, half = run("h", 24, "boost"), run("30min", 48, "boost")
    # same 24 h: Eq.(30) boost energy and pipe losses must not double with 30-minute steps
    assert half["W_dis_aux_kWh"] == pytest.approx(hourly["W_dis_aux_kWh"], rel=1e-9)
    assert half["Q_H_dis_in_kWh"] - half["Q_H_em_in_kWh"] == pytest.approx(
        hourly["Q_H_dis_in_kWh"] - hourly["Q_H_em_in_kWh"], rel=1e-6)


def test_simulate_heating_design_flow_from_power_uses_1_15():
    import pybuildingenergy as pybui
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator

    def drop_flow(hv):
        hv["distribution_15316_3_config"]["heating"].pop("design_flow_m3_h")

    sim, ref = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, patch in (("given", lambda hv: None), ("from_power", drop_flow)):
            cfg = _composed(patch)
            cfg["options"]["autosize"] = False          # same nominal power in both paths
            cfg["hvac_system"]["nominal_power"] = cfg["hvac_system"]["distribution_15316_3_config"]["heating"]["nominal_power_kW"]
            sim[key] = pybui.simulate(cfg, hourly=_hourly(beta_H_dis=1.0)).summary["W_dis_aux_kWh"]
            df = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 2.0, "Q_C_kWh": 0.0, "Q_W_kWh": 0.0,
                               "time_step_hours": 1.0, "beta_H_dis": 1.0}, index=_hourly().index)
            ref[key] = DistributionSystemCalculator(cfg["hvac_system"]["distribution_15316_3_config"]
                                                    ).run_timeseries(df).timeseries["W_H_dis_aux_kWh"].sum()
    # V = P_n / (1.15 * dT) in both paths (ISO 52032-1 Table 9)
    assert sim["from_power"] - sim["given"] == pytest.approx(ref["from_power"] - ref["given"], abs=1e-9)
    assert ref["from_power"] != ref["given"]


# ---------------------------------------------------------------- seventh review
def _hsc_input(patch=lambda hv: None):
    import copy
    from pybuildingenergy.source.composer import _gen_outdoor_df

    cfg = _composed(patch)
    hv = copy.deepcopy(cfg["hvac_system"])
    hv["gen_outdoor_temp_data"] = _gen_outdoor_df(hv["gen_outdoor_temp_data"])
    return hv


def _hsc_series(**extra):
    idx = pd.date_range("2025-01-15", periods=24, freq="h")
    q = 1.0 + 2.0 * np.sin(np.linspace(0, np.pi, 24))           # variable load, peak ~3 kWh
    return pd.DataFrame({"Q_H_kWh": q, "T_op": 20.0, "T_ext": 0.0, "time_step_hours": 1.0, **extra}, index=idx)


def test_fast_distribution_pump_from_peak_when_flow_and_power_omitted():
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator
    from pybuildingenergy.source.iso_15316_1 import HeatingSystemCalculator

    def drop(hv):
        hv["distribution_15316_3_config"]["heating"].pop("design_flow_m3_h")
        hv["distribution_15316_3_config"]["heating"].pop("nominal_power_kW")

    hv = _hsc_input(drop)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = HeatingSystemCalculator(hv).run_timeseries(_hsc_series())
    q_em = out["QH_em_i_in(kWh)"].astype(float)
    ref = DistributionSystemCalculator(hv["distribution_15316_3_config"]).run_timeseries(
        pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": q_em, "Q_C_kWh": 0.0, "Q_W_kWh": 0.0,
                      "time_step_hours": 1.0}, index=q_em.index)).timeseries
    w_fast = out["Q_w_dis_i_aux(kWh)"].astype(float).sum()
    assert w_fast > 0.0
    assert w_fast == pytest.approx(ref["W_H_dis_aux_kWh"].sum(), rel=1e-9)


def test_multizone_hydraulic_reads_hourly_distribution_inputs():
    from pybuildingenergy.source.iso_15316_1 import HeatingSystemCalculator, MultiZoneHeatingSystemCalculator

    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sup, ret, beta in ((35.0, 25.0, 0.25), (55.0, 45.0, 1.0)):
            df = _hsc_series(theta_H_dis_supply_C=sup, theta_H_dis_return_C=ret, beta_H_dis=beta)
            mz = MultiZoneHeatingSystemCalculator({"Z1": _hsc_input(), "Z2": _hsc_input()}).run_timeseries(
                {"Z1": df, "Z2": df})["zones"]["Z1"]
            single = HeatingSystemCalculator(_hsc_input()).run_timeseries(df)
            for col in ("Q_w_dis_i_ls(kWh)", "Q_w_dis_i_aux(kWh)"):
                assert mz[col].astype(float).sum() == pytest.approx(single[col].astype(float).sum(), rel=1e-9)
            res[sup] = mz
    for col in ("Q_w_dis_i_ls(kWh)", "Q_w_dis_i_aux(kWh)"):
        assert res[55.0][col].astype(float).sum() > res[35.0][col].astype(float).sum()


# ---------------------------------------------------------------- eighth review
def test_fast_distribution_reused_calculator_takes_the_new_peak():
    from pybuildingenergy.source.iso_15316_1 import HeatingSystemCalculator

    def drop(hv):
        hv["distribution_15316_3_config"]["heating"].pop("design_flow_m3_h")
        hv["distribution_15316_3_config"]["heating"].pop("nominal_power_kW")

    first = _hsc_series()
    second = first.assign(Q_H_kWh=2.0 * first["Q_H_kWh"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = HeatingSystemCalculator(_hsc_input(drop))
        calc.run_timeseries(first)
        reused = calc.run_timeseries(second)["Q_w_dis_i_aux(kWh)"].astype(float).sum()
        fresh = HeatingSystemCalculator(_hsc_input(drop)).run_timeseries(second)["Q_w_dis_i_aux(kWh)"].astype(float).sum()
    assert reused == pytest.approx(fresh, rel=1e-12)


def test_fast_distribution_pump_efficiency_outside_formula_21_range():
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator
    from pybuildingenergy.source.iso_15316_1 import HeatingSystemCalculator

    def small_pump(hv):   # P_hydr = 0.5 W: Eq.(27) / ISO 52032-1 (22) with EEI = 0.25
        heat = hv["distribution_15316_3_config"]["heating"]
        heat["design_delta_pressure_kPa"] = 15.0
        heat["design_flow_m3_h"] = 0.5e-3 * 3600.0 / 15.0

    hv = _hsc_input(small_pump)
    df = _hsc_series(beta_H_dis=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = HeatingSystemCalculator(hv).run_timeseries(df)
    ref = DistributionSystemCalculator(hv["distribution_15316_3_config"]).run_timeseries(
        pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": out["QH_em_i_in(kWh)"].astype(float), "Q_C_kWh": 0.0,
                      "Q_W_kWh": 0.0, "time_step_hours": 1.0, "beta_H_dis": 1.0}, index=df.index)).timeseries
    assert out["Q_w_dis_i_aux(kWh)"].astype(float).sum() == pytest.approx(ref["W_H_dis_aux_kWh"].sum(), rel=1e-9)


# ---------------------------------------------------------------- ninth review
def test_compute_step_after_run_timeseries_matches_a_new_instance():
    from pybuildingenergy.source.iso_15316_1 import HeatingSystemCalculator, MultiZoneHeatingSystemCalculator

    def en(hv):
        hv["emission_calculation_mode"] = "en15316-2"

    series = _hsc_series(beta_H_dis=0.3, theta_H_dis_supply_C=60.0, theta_H_dis_return_C=50.0)
    series["Q_H_kWh"] *= 4.0
    keys = ("QH_em_i_in(kWh)", "QH_dis_i_in(kWh)", "Q_w_dis_i_aux(kWh)", "Q_w_dis_i_ls(kWh)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reused = HeatingSystemCalculator(_hsc_input(en))
        reused.run_timeseries(series)
        after = reused.compute_step(1.0, 20.0, 0.0)
        fresh = HeatingSystemCalculator(_hsc_input(en)).compute_step(1.0, 20.0, 0.0)
        for k in keys:
            assert after[k] == pytest.approx(fresh[k], rel=1e-12), k

        step = {"Z1": {"Q_H_kWh": 1.0, "T_op": 20.0, "T_ext": 0.0}}
        mz = MultiZoneHeatingSystemCalculator({"Z1": _hsc_input(en)})
        mz.run_timeseries({"Z1": series})
        mz_after = mz.compute_step(step)["zones"]["Z1"]
        mz_fresh = MultiZoneHeatingSystemCalculator({"Z1": _hsc_input(en)}).compute_step(step)["zones"]["Z1"]
        for k in keys:
            assert mz_after[k] == pytest.approx(mz_fresh[k], rel=1e-12), k


# ---------------------------------------------------------------- tenth review
def test_multizone_emission_reads_zone_fan_running_time(monkeypatch):
    import json
    import types
    from pathlib import Path
    from pybuildingenergy.source import composer

    config_file = Path(__file__).resolve().parents[1] / "examples" / "FH_Poland_DC_multizone_ideal_envelope.json"
    if not config_file.exists():
        pytest.skip("inputs missing")
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    idx = pd.date_range("2025-07-15", periods=24, freq="h")
    hourly = pd.DataFrame({"T_ext": 30.0}, index=idx)
    for z in (z["name"] for z in cfg["building"]["zones"]):
        hourly[f"T_op_{z}"] = 26.0
        hourly[f"Q_HVAC_{z}"] = -2000.0
    hourly["t_h_rl_Z_first"] = 0.25                      # 15 min per hour, zone column
    # the thermal run is stubbed: only the emission pass-through is under test
    monkeypatch.setattr(composer, "simulate_multizone", lambda c, **k: types.SimpleNamespace(hourly=hourly.copy()))
    em = {"method": "iso_52031", "heating": RADIATOR,
          "cooling": {"emitter": "fan_coil_ceiling", "control": "pi", "fan_count": 1, "fan_power_W": 10.0,
                      "notify_inc_fallback": False}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = composer.simulate_multizone_emission(cfg, {"Z_first": em}, emission_inc="approximate",
                                                   couple_emitter_capacity=False, unlisted_zones="ideal")
    row = res.annual.set_index("zone").loc["Z_first"]
    assert row["WC_em_aux_kWh"] == pytest.approx(10 * 0.25 * 24 / 1000)   # Formula (17)


def test_default_dhw_profile_independent_of_the_time_step():
    from pybuildingenergy.source.composer import dhw_demand_kwh

    dhw = {"daily_volume_l": 100.0, "draw_temperature_C": 55.0, "cold_water_temperature_C": 10.0}
    e_day = 100 * 0.001163 * 45
    for freq, n in (("h", 24), ("30min", 48), ("15min", 96), ("2h", 12)):
        q = dhw_demand_kwh(pd.date_range("2025-01-15", periods=n, freq=freq), dhw)
        assert q.sum() == pytest.approx(e_day, rel=1e-12), freq

    import pybuildingenergy as pybui

    def run(freq, n):
        idx = pd.date_range("2025-01-15", periods=n, freq=freq)
        h = pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0}, index=idx)
        return pybui.simulate(_composed(lambda hv: None), hourly=h).summary

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hourly, half = run("h", 24), run("30min", 48)
    assert half["Q_W_need_kWh"] == pytest.approx(hourly["Q_W_need_kWh"], rel=1e-12)
    assert half["Q_W_gen_demand_kWh"] == pytest.approx(hourly["Q_W_gen_demand_kWh"], rel=1e-9)


# ---------------------------------------------------------------- eleventh review
def test_default_dhw_profile_steps_across_hours():
    from pybuildingenergy.source.composer import dhw_demand_kwh

    dhw = {"daily_volume_l": 100.0, "draw_temperature_C": 55.0, "cold_water_temperature_C": 10.0}
    e_day = 100 * 0.001163 * 45
    for freq, n in (("40min", 36), ("90min", 16), ("45min", 32), ("3h", 8)):
        q = dhw_demand_kwh(pd.date_range("2025-01-15", periods=n, freq=freq), dhw)
        assert q.sum() == pytest.approx(e_day, rel=1e-12), freq
    # 06:40-07:20 covers 20 min of hour 6 and 20 min of hour 7 (same share, 0.15 / 0.90)
    q = dhw_demand_kwh(pd.date_range("2025-01-15", periods=36, freq="40min"), dhw)
    assert q[pd.Timestamp("2025-01-15 06:40")] == pytest.approx(e_day * 0.15 / 0.90 * 40 / 60)
    # 05:20-06:00 is all in hour 5 (no draw)
    assert q[pd.Timestamp("2025-01-15 05:20")] == 0.0


def test_multizone_system_passes_hourly_dhw_temperature(monkeypatch):
    import types
    from pybuildingenergy.source import composer
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator
    from pybuildingenergy.source.multizone_system import simulate_multizone_system

    idx = pd.date_range("2025-01-15", periods=24, freq="h")
    hourly = pd.DataFrame({"T_ext": 0.0, "T_op_Z1": 20.0, "Q_HVAC_Z1": 0.0}, index=idx)
    # emission run stubbed (zone without emitter, no load): only the distribution is under test
    monkeypatch.setattr(composer, "simulate_multizone_emission",
                        lambda cfg, em, **k: types.SimpleNamespace(hourly=hourly, emission={}))
    dist = {"method": "iso_52032_1",
            "dhw": {"operation_mode": "continuous", "max_length_m": 30.0, "additional_pressure_kPa": 5.0,
                    "pipe_sections": [{"length_m": 30.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0,
                                       "circulating": True}]}}
    config = {"building": {"zones": [{"name": "Z1"}]}}
    system = {"topology": "central", "distribution": dist, "generation": {"kind": "ideal"}}

    def run(**kw):
        return simulate_multizone_system(config, system, emission_by_zone={"Z1": {}},
                                         couple_generator_capacity=False, **kw).annual

    def direct(theta):
        df = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 0.0, "Q_C_kWh": 0.0, "Q_W_kWh": 0.0,
                           "time_step_hours": 1.0, "theta_W_dis_hot_C": theta}, index=idx)
        return DistributionSystemCalculator(copy_dict(dist)).run_timeseries(df).summary["QW_dis_in_kWh"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = {t: run(dhw={"Q_W_kWh": 0.0, "theta_W_dis_hot_C": t}) for t in (45.0, 65.0)}
        via_inputs = run(dhw={"Q_W_kWh": 0.0}, distribution_inputs={"theta_W_dis_hot_C": 65.0})
    for t in (45.0, 65.0):
        assert float(res[t]["Q_W_dis_in_kWh"].iloc[0]) == pytest.approx(direct(t), rel=1e-12)
    assert direct(65.0) > direct(45.0)
    assert float(via_inputs["Q_W_dis_in_kWh"].iloc[0]) == pytest.approx(direct(65.0), rel=1e-12)


def copy_dict(d):
    import copy
    return copy.deepcopy(d)


# ---------------------------------------------------------------- twelfth review
def test_simulate_rejects_a_non_uniform_time_step():
    import pybuildingenergy as pybui

    idx = pd.DatetimeIndex(list(pd.date_range("2025-01-15 00:00", periods=8, freq="30min"))
                           + list(pd.date_range("2025-01-15 04:00", periods=16, freq="h")))
    h = pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0}, index=idx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="uniform time step"):
            pybui.simulate(_composed(lambda hv: None), hourly=h)

    # a real local-time index (Europe/Rome 2025, naive): the spring skipped hour and the
    # autumn repeated hour are accepted, every row taken as one step
    local = (pd.date_range("2025-01-01", periods=8760, freq="h", tz="UTC")
             .tz_convert("Europe/Rome").tz_localize(None))
    h2 = pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0}, index=local)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pybui.simulate(_composed(lambda hv: None), hourly=h2)
    assert res.summary["Q_H_need_kWh"] == pytest.approx(17520.0)   # 8760 rows x 2 kWh
    assert any("2 clock shift" in n for n in res.notes)

    # half-hourly rows in local time (Europe/Rome, 30 March 2025: 01:30 -> 03:00, a 1.5 h
    # step; 26 October: 02:30 -> 02:00) are clock shifts too
    half = (pd.date_range("2025-03-29", "2025-10-28", freq="30min", tz="UTC", inclusive="left")
            .tz_convert("Europe/Rome").tz_localize(None))
    h_half = pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0}, index=half)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pybui.simulate(_composed(lambda hv: None), hourly=h_half)
    assert res.summary["Q_H_need_kWh"] == pytest.approx(len(half) * 1.0)   # 2 kW x 0.5 h per row
    assert any("Europe/Rome" in n for n in res.notes)

    # a real gap on a Sunday night (no transition on 12 January) is NOT a clock shift
    gap = pd.date_range("2025-01-01", periods=24 * 40, freq="h").drop(pd.Timestamp("2025-01-12 02:00"))
    h_gap = pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0}, index=gap)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="uniform time step"):
            pybui.simulate(_composed(lambda hv: None), hourly=h_gap)

    # a duplicated row and an independent gap on a January weekday are NOT a clock shift
    hours = list(pd.date_range("2025-01-15 00:00", periods=24, freq="h"))
    bad = pd.DatetimeIndex(hours[:5] + [hours[4]] + hours[5:10] + hours[11:])
    h3 = pd.DataFrame({"Q_H": 2000.0, "Q_C": 0.0, "T_ext": 0.0, "T_op": 20.0}, index=bad)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="uniform time step"):
            pybui.simulate(_composed(lambda hv: None), hourly=h3)


def test_simulate_reads_dhw_distribution_under_the_alias():
    import pybuildingenergy as pybui

    loop = {"length_m": 30.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0, "circulating": True}
    out = {}
    for name in ("dhw", "domestic_hot_water"):
        def patch(hv, name=name):
            hv["distribution_15316_3_config"]["method"] = "iso_52032_1"
            hv["distribution_15316_3_config"][name] = {
                "operation_mode": "continuous", "pipe_sections": [loop], "dhw_temperature_C": 65.0,
                "max_length_m": 30.0, "additional_pressure_kPa": 5.0}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[name] = pybui.simulate(_composed(patch), hourly=_hourly(Q_W_kWh=0.0)).summary
    assert out["dhw"]["Q_W_dis_in_kWh"] > 1.0
    assert out["domestic_hot_water"]["Q_W_dis_in_kWh"] == pytest.approx(out["dhw"]["Q_W_dis_in_kWh"])
    assert out["domestic_hot_water"]["W_dis_aux_kWh"] == pytest.approx(out["dhw"]["W_dis_aux_kWh"])


def test_multizone_system_accepts_the_domestic_hot_water_alias(monkeypatch):
    import copy
    import types
    from pybuildingenergy.source import composer
    from pybuildingenergy.source.multizone_system import simulate_multizone_system

    idx = pd.date_range("2025-01-15", periods=24, freq="h")
    hourly = pd.DataFrame({"T_ext": 0.0, "T_op_Z1": 20.0, "Q_HVAC_Z1": 0.0}, index=idx)
    monkeypatch.setattr(composer, "simulate_multizone_emission",
                        lambda cfg, em, **k: types.SimpleNamespace(hourly=hourly, emission={}))
    block = {"operation_mode": "continuous", "max_length_m": 30.0, "additional_pressure_kPa": 5.0,
             "pipe_sections": [{"length_m": 30.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0,
                                "circulating": True}]}
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("dhw", "domestic_hot_water"):
            system = {"topology": "central", "generation": {"kind": "ideal"},
                      "distribution": {"method": "iso_52032_1", name: copy.deepcopy(block)}}
            out[name] = simulate_multizone_system(
                {"building": {"zones": [{"name": "Z1"}]}}, system, emission_by_zone={"Z1": {}},
                couple_generator_capacity=False, dhw={"Q_W_kWh": 0.0, "theta_W_dis_hot_C": 65.0}).annual.iloc[0]
    assert out["dhw"]["Q_W_dis_in_kWh"] > 0.0
    for col in ("Q_W_dis_in_kWh", "W_dis_aux_kWh"):
        assert out["domestic_hot_water"][col] == pytest.approx(out["dhw"][col], rel=1e-12)


# ---------------------------------------------------------------- thirteenth review
@pytest.mark.parametrize("floors, expected", [(1, 0.9), (2, 1.4)])
def test_solid_fuel_stove_stratification_table_b10(floors, expected):
    from pybuildingenergy.source.emission_52031 import resolve_temperature_variations

    comp = resolve_temperature_variations("H", {"emitter": "solid_fuel_stove", "floors": floors})
    assert comp["str"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="floors"):
        resolve_temperature_variations("H", {"emitter": "solid_fuel_stove", "floors": 3})


def _pump_block(**extra):
    # P_hydr = 15 kPa x 2.4 m3/h = 10 W, full load all day
    return {"pipe_sections": [{"length_m": 1.0, "psi_W_mK": 0.0, "ambient_temperature_C": 20.0}],
            "nominal_power_kW": 10.0, "design_delta_pressure_kPa": 15.0, "design_flow_m3_h": 2.4,
            "pump_control_code": 4, **extra}


def _pump_energy(block):
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator

    idx = pd.date_range("2025-01-15", periods=24, freq="h")
    df = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 10.0, "Q_C_kWh": 0.0, "Q_W_kWh": 0.0,
                       "time_step_hours": 1.0, "beta_H_dis": 1.0}, index=idx)
    ts = DistributionSystemCalculator({"method": "iso_52032_1", "heating": block}).run_timeseries(df).timeseries
    return float(ts["W_H_dis_aux_kWh"].sum())


def test_dry_running_pump_uses_formula_22_with_eei_025():
    from pybuildingenergy.source.distribution_15316_3 import _pump_control_constants

    cp1, cp2 = _pump_control_constants("H", 4)
    p_hydr_kw = 0.010
    f_e_22 = 1.25 + (0.2 / p_hydr_kw) ** 0.5                       # Formula (22), b = 1
    expected = f_e_22 * (cp1 + cp2) * p_hydr_kw * 24.0              # EEI = 0.25
    assert _pump_energy(_pump_block(pump_type="dry_running")) == pytest.approx(expected, rel=1e-9)
    # a wet rotor circulator (and the default, no type) keeps Formula (21)
    wet = _pump_energy(_pump_block(pump_type="wet_rotor"))
    assert wet == pytest.approx(_pump_energy(_pump_block()), rel=1e-12)
    assert wet < expected
    with pytest.raises(ValueError, match="pump_type"):
        _pump_energy(_pump_block(pump_type="magnetic"))


def test_annex_b_defaults_carry_the_pump_type():
    from pybuildingenergy.source.distribution_52032_1 import default_distribution_config

    dry = default_distribution_config("heating", 10.0, 8.0, 3.0, 2, pump="dry_running")
    wet = default_distribution_config("heating", 10.0, 8.0, 3.0, 2)
    assert dry["pump_type"] == "dry_running" and wet["pump_type"] == "wet_rotor"


def test_fast_distribution_dry_running_pump_matches_the_reference():
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator
    from pybuildingenergy.source.iso_15316_1 import HeatingSystemCalculator

    def dry(hv):   # P_hydr = 10 W, inside the Formula (21) power range
        heat = hv["distribution_15316_3_config"]["heating"]
        heat["design_delta_pressure_kPa"] = 15.0
        heat["design_flow_m3_h"] = 2.4
        heat["pump_type"] = "dry_running"

    hv = _hsc_input(dry)
    df = _hsc_series(beta_H_dis=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = HeatingSystemCalculator(hv).run_timeseries(df)
        wet = HeatingSystemCalculator(_hsc_input(lambda h: (dry(h), h["distribution_15316_3_config"]["heating"]
                                                            .pop("pump_type")))).run_timeseries(df)
    ref = DistributionSystemCalculator(hv["distribution_15316_3_config"]).run_timeseries(
        pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": out["QH_em_i_in(kWh)"].astype(float), "Q_C_kWh": 0.0,
                      "Q_W_kWh": 0.0, "time_step_hours": 1.0, "beta_H_dis": 1.0}, index=df.index)).timeseries
    w_fast = out["Q_w_dis_i_aux(kWh)"].astype(float).sum()
    assert w_fast == pytest.approx(ref["W_H_dis_aux_kWh"].sum(), rel=1e-9)
    assert w_fast > wet["Q_w_dis_i_aux(kWh)"].astype(float).sum()


# ---------------------------------------------------------------- fourteenth review
@pytest.mark.parametrize("key, high_value, gradient", [
    ("warm_air_wall_low_temperature", 2.93, 0.35),
    ("warm_air_ceiling_low_temperature", 1.76, 0.35),
])
def test_low_temperature_warm_air_above_6_m_uses_footnote_value(key, high_value, gradient):
    from pybuildingenergy.source.emission_52031 import (
        resolve_temperature_variations, stratification_high_room_K,
    )

    def strat(h):
        return resolve_temperature_variations(
            "H", {"emitter": "large_space", "large_space_emitter": key, "room_height_m": h})["str"]

    assert strat(6.0) == pytest.approx(stratification_high_room_K(gradient, 6.0))   # Table B.8
    assert strat(10.0) == pytest.approx(high_value)                                 # footnote c / d
    # the other warm air units keep Formula (8) at any height
    other = resolve_temperature_variations(
        "H", {"emitter": "large_space", "large_space_emitter": "warm_air_wall", "room_height_m": 10.0})["str"]
    assert other == pytest.approx(stratification_high_room_K(1.0, 10.0))


def _dhw_stub_run(df):
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator

    cfg = {"method": "iso_52032_1", "dhw": {"operation_mode": "demand", "dhw_temperature_C": 55.0,
           "pipe_sections": [{"length_m": 20.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0,
                              "circulating": False}]}}
    return DistributionSystemCalculator(cfg).run_timeseries(df).summary["QW_dis_in_kWh"] - 100.0


def test_dhw_long_step_uses_the_tapping_hours():
    idx = pd.date_range("2025-01-01", periods=720, freq="h")
    hourly = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 0.0, "Q_C_kWh": 0.0, "Q_W_kWh": 0.0,
                           "time_step_hours": 1.0}, index=idx)
    hourly.iloc[0, hourly.columns.get_loc("Q_W_kWh")] = 100.0           # one draw in the month
    month = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 0.0, "Q_C_kWh": 0.0, "Q_W_kWh": 100.0,
                          "time_step_hours": 720.0}, index=idx[:1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = _dhw_stub_run(hourly)
        assert _dhw_stub_run(month.assign(t_tap_W_h=1.0)) == pytest.approx(ref, rel=1e-12)
    # without the tapping hours the whole month is in operation: flagged
    with pytest.warns(RuntimeWarning, match="tapping hours"):
        assert _dhw_stub_run(month) > 2.0 * ref


def test_dhw_long_step_circulation_on_demand_uses_the_tapping_hours():
    from pybuildingenergy.source.distribution_15316_3 import DistributionSystemCalculator

    cfg = {"method": "iso_52032_1", "dhw": {"operation_mode": "demand", "dhw_temperature_C": 55.0,
           "max_length_m": 30.0, "additional_pressure_kPa": 5.0,
           "pipe_sections": [{"length_m": 20.0, "psi_W_mK": 0.3, "ambient_temperature_C": 20.0,
                              "circulating": True}]}}
    idx = pd.date_range("2025-01-01", periods=720, freq="h")
    hourly = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 0.0, "Q_C_kWh": 0.0, "Q_W_kWh": 0.0,
                           "time_step_hours": 1.0}, index=idx)
    hourly.iloc[0, hourly.columns.get_loc("Q_W_kWh")] = 100.0
    month = pd.DataFrame({"T_ext": 0.0, "Q_H_kWh": 0.0, "Q_C_kWh": 0.0, "Q_W_kWh": 100.0,
                          "time_step_hours": 720.0, "t_tap_W_h": 1.0}, index=idx[:1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = DistributionSystemCalculator(cfg).run_timeseries(hourly)
        mon = DistributionSystemCalculator(cfg).run_timeseries(month)
    assert mon.summary["QW_dis_in_kWh"] == pytest.approx(ref.summary["QW_dis_in_kWh"], rel=1e-9)
    assert mon.timeseries["W_W_dis_aux_kWh"].sum() == pytest.approx(ref.timeseries["W_W_dis_aux_kWh"].sum(), rel=1e-9)
    assert mon.timeseries["t_W_dis_op_h"].iloc[0] == pytest.approx(1.0)
