"""Physical verification of optional insulated same-zone constructions."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from pybuildingenergy.source.internal_surfaces import prepare_same_zone_internal_elements
from pybuildingenergy.source.utils import ISO52016, _surface_boundary_type
from examples.breeze_edilclima.phase_a2_rc import RCTrace
from tests.test_breeze_edilclima_rc import run_probe, window
from tests.test_ventilation_boundary import (
    _legacy_building, _minimal_profile_df, _minimal_sim_df, _run_single_zone_engine,
)


def _assembly(area=2.0):
    return {
        "id": "p1", "construction_id": "solid", "source": "synthetic paired patch",
        "zone_id": "zone1", "area_m2": area, "capacity_basis": "layer_derived",
        "cut": {"rule": "depth", "depth_from_a_m": 0.075, "source": "symmetry"},
        "layers_a_to_b": [{
            "thickness_m": 0.15, "conductivity_W_mK": 0.5,
            "density_kg_m3": 1200, "specific_heat_J_kgK": 800,
        }],
        "faces": {
            side: {
                "id": f"p1-{side}", "area_m2": area,
                "orientation": {"tilt": 90, "azimuth": azimuth},
                "heat_flow_direction": "horizontal",
                "construction_class": "class_d", "class_source": "uniform solid",
                "convective_heat_transfer_coefficient_internal": 3.0,
            }
            for side, azimuth in (("a", 0), ("b", 180))
        },
    }


def _building(assembly=None):
    building = _legacy_building([])
    building["building_surface"] = []
    building["building_parameters"]["system_capacities"].update(heating_capacity=0.0, cooling_capacity=0.0)
    building["building_parameters"]["construction"] = {"thermal_bridge_heat_W_K": 0.0}
    building["same_zone_internal_elements"] = {
        "mode": "explicit_midplane", "zone_id": "zone1",
        "air_furniture_capacity_basis": "excludes_explicit_assemblies",
        "assemblies": [_assembly() if assembly is None else assembly],
    }
    return building


def _compiled(building):
    return prepare_same_zone_internal_elements(building, _surface_boundary_type)


def _reference(loads, *, joined, h_rad=5.13, air_inputs=None):
    """Solve an absolute W/K network independent of the production assembler."""
    capacities = [36_000] + ([18_000] + [36_000] * 7 + [18_000] if joined
                             else [18_000, 36_000, 36_000, 36_000, 18_000] * 2)
    ends = [1, 9] if joined else [1, 6]
    material_links = [80, 40, 40, 80]
    links = ([(i, i + 1, g) for i, g in enumerate(material_links * 2, 1)] if joined else
             [(i, i + 1, g) for start in ends for i, g in enumerate(material_links, start)])
    links += [(0, face, 6) for face in ends] + [(ends[0], ends[1], h_rad)]
    identity = np.eye(len(capacities))
    incidence = np.stack([identity[i] - identity[j] for i, j, _ in links])
    mass = np.asarray(capacities) / 3600
    matrix = np.diag(mass) + incidence.T @ np.diag([g for _, _, g in links]) @ incidence
    state = np.full(len(mass), 20.0)
    states = []
    if air_inputs is None:
        air_inputs = np.zeros(len(loads))
    for (a, b), air in zip(loads, air_inputs, strict=True):
        source = np.zeros(len(mass))
        source[[0, *ends]] = [air, a, b]
        previous = state
        state = np.linalg.solve(matrix, mass * previous + source)
        assert mass @ (state - previous) == pytest.approx(sum(source), abs=1e-10)
        states.append(state)
    return np.asarray(states)


def _zero_gain_profile():
    profile = _minimal_profile_df(8)
    profile[["occupancy_profile", "appliances_profile", "lighting_profile"]] = 0.0
    return profile


@pytest.mark.parametrize("control_mode", ["standard", "ahu_causal"])
@pytest.mark.parametrize("gain", [0.0, 200.0])
def test_closed_zone_matches_independent_cut_network_and_connected_symmetry(control_mode, gain):
    building = _building()
    profile = _zero_gain_profile()
    result, trace, temperatures, _ = run_probe(
        building, control_mode=control_mode, c_int_per_A_us=360.0,
        external_convection_model="doe2", external_radiation_model="dynamic",
        profile_df=profile, external_internal_gains_series=np.full(8, gain),
    )
    info = result.attrs["same_zone_internal_elements"]
    assert info["radiant_area_m2"] == 4.0
    assert info["air_node_capacity_J_K"] == 36_000
    # Replay only the imposed air and uniform face sources. The trace verifies the full network.
    air_power = trace.air_storage_W + trace.air_to_face_convection_W
    assert np.max(np.abs(air_power - gain)) < 1e-8
    imposed = [(0.0, 0.0)] * 8
    split = _reference(imposed, joined=False, air_inputs=np.full(8, gain))
    connected = _reference(imposed, joined=True, air_inputs=np.full(8, gain))
    np.testing.assert_allclose(split[:, :6], connected[:, :6], atol=1e-10, rtol=0)
    np.testing.assert_allclose(split[:, 6:], connected[:, 9:4:-1], atol=1e-10, rtol=0)
    observed = temperatures.to_numpy()[:, [0, 5, 4, 3, 2, 1, 10, 9, 8, 7, 6]]
    np.testing.assert_allclose(observed, split, atol=1e-9, rtol=0)
    np.testing.assert_allclose(result.Q_storage, gain, atol=1e-8, rtol=0)
    assert result.Q_same_zone_internal_max_balance_residual_W.max() < 1e-8
    assert trace.whole_network_residual_W.abs().max() < 1e-8
    assert trace.external_convection_into_W.eq(0).all()
    assert trace.external_longwave_into_W.eq(0).all()
    assert trace.external_absorbed_solar_W.eq(0).all()


def test_connected_comparator_transfers_heat_under_asymmetric_forcing():
    split = _reference([(200, 0)], joined=False, h_rad=5)
    joined = _reference([(200, 0)], joined=True, h_rad=5)
    assert split[0, 0] == pytest.approx(joined[0, 0], abs=1e-12)
    assert split[0, 1] == pytest.approx(26.39475279)
    assert joined[0, 1] == pytest.approx(26.20057080)
    cut_flux = 80 * (joined[0, 4] - joined[0, 5]) - 5 * (joined[0, 5] - 20)
    assert cut_flux == pytest.approx(21.80347067)


def test_uniform_radiant_pulse_reproduces_reference_at_heating_limit():
    building = _building()
    building["building_parameters"]["system_capacities"]["heating_capacity"] = 200
    building["building_parameters"]["temperature_setpoints"]["heating_setpoint"] = 35
    result, trace, temperatures, _ = run_probe(
        building, f_H_c=0.0, c_int_per_A_us=360.0, profile_df=_zero_gain_profile(),
    )
    expected = _reference([(100, 100)], joined=False)[0]
    assert result.Q_H.iloc[0] == 200
    assert result.T_op.iloc[0] < 35.0
    np.testing.assert_allclose(temperatures.iloc[0].to_numpy()[[0, 5, 4, 3, 2, 1, 10, 9, 8, 7, 6]],
                               expected, atol=1e-10, rtol=0)
    assert trace.whole_network_residual_W.abs().max() < 1e-8


@pytest.mark.parametrize("control_mode", ["standard", "ahu_causal"])
def test_signed_cooling_with_operative_control_and_massless_cuts(control_mode):
    assembly = _assembly()
    for face in assembly["faces"].values():
        face.update(construction_class="class_i", class_source="synthetic concentrated mass")
    building = _building(assembly)
    building["building"]["country"] = "IT"
    building["building_parameters"]["system_capacities"]["cooling_capacity"] = 1000
    building["building_parameters"]["temperature_setpoints"]["cooling_setpoint"] = 22
    trace = RCTrace()
    with trace.capture():
        result = _run_single_zone_engine(
            building, n=8, control_mode=control_mode, c_int_per_A_us=360.0,
            profile_df=_zero_gain_profile(), f_C_c=.25,
            external_internal_gains_series=np.full(8, 200.0),
        )
    audit, temperatures, *_ = trace.frames()
    cooling = result.Q_C.between(0.01, 999.99)
    assert cooling.any()
    np.testing.assert_allclose(result.T_op[cooling], 22.0, atol=1e-10, rtol=0)
    for cut, neighbour in ((1, 2), (6, 7)):
        np.testing.assert_allclose(temperatures[f"node_{cut}"], temperatures[f"node_{neighbour}"],
                                   atol=1e-10, rtol=0)
    assert audit.whole_network_residual_W.abs().max() < 1e-8


def test_asymmetric_layer_cut_and_reversed_stack():
    assembly = _assembly()
    assembly["layers_a_to_b"] = [
        {"thickness_m": .06, "conductivity_W_mK": .3, "density_kg_m3": 500, "specific_heat_J_kgK": 1200},
        {"thickness_m": .04, "conductivity_W_mK": 1., "density_kg_m3": 2000, "specific_heat_J_kgK": 900},
    ]
    assembly["cut"] = {"rule": "mass_median", "source": "dry mass median"}
    _, pair, ledger = _compiled(_building(assembly))
    entry = ledger["assemblies"][0]
    assert entry["cut_depth_from_a_m"] == pytest.approx(0.0725)
    assert entry["full_resistance_m2K_W"] == pytest.approx(0.24)
    assert entry["capacity_J_K"] == pytest.approx(216_000)
    assert [face["thermal_capacity"] for face in pair] == pytest.approx([58_500, 49_500])
    assert [face["material_resistance_m2K_W"] for face in pair] == pytest.approx([0.2125, 0.0275])
    assert entry["faces"][0]["layers_cut_to_room"][0][0] == pytest.approx(.0125)
    assembly["layers_a_to_b"].reverse()
    _, reverse, _ = _compiled(_building(assembly))
    assert [face["thermal_capacity"] for face in reverse] == pytest.approx([49_500, 58_500])
    assert [face["material_resistance_m2K_W"] for face in reverse] == pytest.approx([.0275, .2125])


def test_declared_classes_and_exclusive_capacity_ownership():
    assembly = _assembly()
    assembly.pop("layers_a_to_b")
    assembly.update(capacity_basis="class_based", capacity_source="declared branch budgets",
                    full_capacity_J_m2K=144_000, full_resistance_m2K_W=.3,
                    cut={"rule": "supplied_split", "source": "declared properties"})
    building = _building(assembly)
    for side, core_r, capacity, cls in (("a", .2, 90_000, "class_e"), ("b", .1, 54_000, "class_i")):
        face = assembly["faces"][side]
        name = f"old-{side}"
        face.update(resistance_m2K_W=core_r, capacity_J_m2K=capacity,
                    construction_class=cls, replaces_legacy_surface=name)
        building["building_surface"].append({
            "type": "opaque", "boundary": "ADIABATIC", "name": name, "area": 2.0,
            "orientation": face["orientation"], "thermal_capacity": 72_000, "u_value": 1.0,
        })
    result, *_ = run_probe(building, c_int_per_A_us=360.0, profile_df=_zero_gain_profile())
    provenance = result.attrs["same_zone_internal_elements"]
    entry = provenance["assemblies"][0]
    assert entry["replaced_legacy_surfaces"] == {"old-a": 144_000, "old-b": 144_000}
    assert len(building["building_surface"]) == 2
    assert provenance["air_node_capacity_J_K"] == 36_000
    assert entry["faces"][0]["nodal_capacity_J_K"] == [180_000, 0, 0, 0, 0]
    assert entry["faces"][1]["nodal_capacity_J_K"] == [0, 0, 0, 0, 108_000]


@pytest.mark.parametrize("control_mode", ["standard", "ahu_causal"])
def test_mixed_solar_and_heating_gain_allocation_with_opening(control_mode, monkeypatch):
    opening = window("sun-facing", 3)
    opening.update(g_value=.5, frame_area_fraction=0.0)
    building = _building()
    building["building_surface"] = [opening]
    building["building_parameters"]["system_capacities"]["heating_capacity"] = 120.0

    def weather(n, t_out):
        frame = _minimal_sim_df(n, t_out)
        frame["I_sol_dif_SV"] = np.where(np.arange(n) % 2, 35., 0.)
        return frame

    monkeypatch.setattr("tests.test_ventilation_boundary._minimal_sim_df", weather)
    result, trace, temperatures, nodes = run_probe(
        building, control_mode=control_mode, f_H_c=.4, c_int_per_A_us=360.0,
        profile_df=_zero_gain_profile(),
    )
    assert np.any(result.Q_H == 120.0)
    assert np.any(result.Q_solar_gains > 0)
    assert (result.loc[result.Q_H == 120, "T_op"] < 21).all()
    faces = nodes[nodes.side == "inside"]
    assert faces.area_m2.sum() == 7.0
    mrt = temperatures[faces.node].to_numpy() @ faces.area_m2.to_numpy() / 7.0
    np.testing.assert_allclose(result.T_op, (result.T_air + mrt) / 2, atol=1e-10, rtol=0)
    assert trace.max_abs_surface_residual_W.max() < 1e-8
    assert trace.whole_network_residual_W.abs().max() < 1e-8
    assert result.Q_same_zone_internal_max_balance_residual_W.max() < 1e-8
    assert not any("p1-" in column and column.startswith("Q_tr_") for column in result)


def test_subdivision_and_order_preserve_zone_response():
    building = _building()
    one, *_ = run_probe(deepcopy(building), external_internal_gains_series=np.full(8, 200.0))
    pieces = [_assembly(0.75), _assembly(1.25)]
    for i, piece in enumerate(pieces):
        piece["id"] = f"patch-{i}"
        for side, face in piece["faces"].items():
            face["id"] = f"patch-{i}-{side}"
    building["same_zone_internal_elements"]["assemblies"] = pieces[::-1]
    two, *_ = run_probe(building, external_internal_gains_series=np.full(8, 200.0))
    cols = ["T_air", "T_op", "Q_storage", "Q_same_zone_internal_storage_W"]
    np.testing.assert_allclose(one[cols], two[cols], atol=1e-8, rtol=0)


@pytest.mark.parametrize(("change", "message"), [
    (lambda a: a["faces"].pop("b"), "two faces"),
    (lambda a: a["faces"]["b"].update(area_m2=2.1), "area does not reconcile"),
    (lambda a: a["faces"]["b"].update(id="p1-a"), "Duplicate face"),
    (lambda a: a["faces"]["b"].update(replaces_legacy_surface="missing"), "unused surface"),
    (lambda a: a.update(full_capacity_J_m2K=72_000), "Full capacity"),
    (lambda a: a.update(full_resistance_m2K_W=.15), "Full resistance"),
    (lambda a: a["cut"].update(depth_from_a_m=.15), "inside the construction"),
    (lambda a: a["layers_a_to_b"][0].update(conductivity_W_mK=0), "conductivity"),
    (lambda a: a.update(zone_id="other"), "same zone"),
])
def test_rejects_unreconciled_assembly(change, message):
    assembly = _assembly()
    change(assembly)
    with pytest.raises(ValueError, match=message):
        _compiled(_building(assembly))


def test_rejects_heterogeneous_longwave_before_aggregation():
    building = _building()
    first = window("a", 3)
    second = window("b", 3)
    first["radiative_heat_transfer_coefficient_internal"] = 4.13
    second["radiative_heat_transfer_coefficient_internal"] = 6.13
    building["building_surface"] = [first, second]
    with pytest.raises(ValueError, match="common internal longwave"):
        run_probe(building)


def test_default_and_explicit_legacy_mode_are_identical():
    building = _legacy_building([])
    expected = _run_single_zone_engine(deepcopy(building), n=8)
    building["same_zone_internal_elements"] = {"mode": "legacy_lumped", "assemblies": [_assembly()]}
    pd.testing.assert_frame_equal(_run_single_zone_engine(building, n=8), expected, check_exact=True)


def test_multizone_entry_points_reject_explicit_midplane():
    for engine in (ISO52016.simulate_envelope_multizone_free_floating,
                   ISO52016.Temperature_and_Energy_needs_calculation_multizone_hybrid):
        with pytest.raises(ValueError, match="only by the single-zone"):
            engine(_building())
