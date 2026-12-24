"""Compile physical same-zone assemblies into insulated opaque branches."""

from copy import deepcopy
from math import isclose, isfinite

import numpy as np


INSULATED_PARTITION = "IP"
_OPTION = "same_zone_internal_elements"
_CLASSES = {"class_i", "class_e", "class_ie", "class_d", "class_m"}
_DIRECTIONS = {"upwards", "downwards", "horizontal"}


def _record(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _label(record, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _number(record, key, *, minimum=0.0, positive=False):
    value = record.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < minimum or (positive and value == 0)):
        raise ValueError(f"Invalid {key}: {value!r}")
    return float(value)


def _require_same(actual, expected, label):
    if not isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{label} does not reconcile: {actual} vs {expected}")


def _branches(assembly):
    """Return two branch surfaces and a ledger for one physical patch."""
    identifier = _label(assembly, "id")
    _label(assembly, "construction_id")
    _label(assembly, "source")
    area = _number(assembly, "area_m2", positive=True)
    cut = _record(assembly.get("cut"), "cut")
    cut_source = _label(cut, "source")
    layers = assembly.get("layers_a_to_b")
    basis = assembly.get("capacity_basis")
    if basis not in ("layer_derived", "class_based"):
        raise ValueError("capacity_basis must be layer_derived or class_based")
    stacks = [[], []]
    if layers is not None:
        if not isinstance(layers, list) or not layers:
            raise ValueError("layers_a_to_b must be a nonempty list")
        layer_data = []
        for layer in layers:
            _record(layer, "layer")
            layer_data.append((
                _number(layer, "thickness_m", positive=True),
                _number(layer, "conductivity_W_mK", positive=True),
                _number(layer, "density_kg_m3", positive=True),
                _number(layer, "specific_heat_J_kgK", positive=True),
            ))
        depth = sum(layer[0] for layer in layer_data)
        if cut.get("rule") == "mass_median":
            remaining = sum(d * rho for d, _, rho, _ in layer_data) / 2
            cut_depth = 0.0
            for d, _, rho, _ in layer_data:
                segment = min(d, remaining / rho)
                cut_depth += segment
                remaining = max(0.0, remaining - segment * rho)
        elif cut.get("rule") == "depth":
            cut_depth = _number(cut, "depth_from_a_m", positive=True)
        else:
            raise ValueError("cut rule must be depth or mass_median for layered assemblies")
        if not 0 < cut_depth < depth:
            raise ValueError("cut must lie inside the construction")
        remaining = cut_depth
        for d, conductivity, density, cp in layer_data:
            da = min(d, remaining)
            remaining -= da
            for stack, thickness in zip(stacks, (da, d - da)):
                if thickness > 0:
                    stack.append((thickness, conductivity, density, cp))
        stacks[0].reverse()  # Both compiled stacks run from cut to room.
        layer_resistance = sum(d / k for d, k, _, _ in layer_data)
        layer_capacity = sum(d * rho * cp for d, _, rho, cp in layer_data)
    elif basis == "class_based" and cut.get("rule") == "supplied_split":
        cut_depth = None
        layer_resistance = layer_capacity = None
    else:
        raise ValueError("Provide layers or a class_based supplied_split")
    if basis == "class_based":
        _label(assembly, "capacity_source")
        full_capacity = _number(assembly, "full_capacity_J_m2K")
    else:
        full_capacity = layer_capacity
        if "full_capacity_J_m2K" in assembly:
            _require_same(_number(assembly, "full_capacity_J_m2K"), full_capacity, "Full capacity")
    full_resistance = (
        _number(assembly, "full_resistance_m2K_W", positive=True)
        if layers is None or "full_resistance_m2K_W" in assembly else layer_resistance
    )
    if layers is not None:
        _require_same(full_resistance, layer_resistance, "Full resistance")

    branches = []
    replacements = {}
    faces = _record(assembly.get("faces"), "faces")
    if set(faces) != {"a", "b"}:
        raise ValueError("Each assembly needs exactly two faces, a and b")
    for side, stack in zip(("a", "b"), stacks):
        face = _record(faces[side], f"Face {side}")
        face_id = _label(face, "id")
        _require_same(_number(face, "area_m2", positive=True), area, f"Face {face_id} area")
        direction = _label(face, "heat_flow_direction")
        if direction not in _DIRECTIONS:
            raise ValueError(f"Invalid heat_flow_direction on {face_id}")
        orientation = _record(face.get("orientation"), "orientation")
        tilt = _number(orientation, "tilt")
        azimuth = _number(orientation, "azimuth")
        if tilt > 180 or azimuth >= 360:
            raise ValueError(f"Invalid orientation on {face_id}")
        construction_class = _label(face, "construction_class")
        if construction_class not in _CLASSES:
            raise ValueError(f"Invalid construction_class on {face_id}")
        _label(face, "class_source")
        resistance = (sum(d / k for d, k, _, _ in stack) if stack
                      else _number(face, "resistance_m2K_W", positive=True))
        if stack and "resistance_m2K_W" in face:
            _require_same(_number(face, "resistance_m2K_W", positive=True), resistance, "Face resistance")
        capacity = (sum(d * rho * cp for d, _, rho, cp in stack) if basis == "layer_derived"
                    else _number(face, "capacity_J_m2K"))
        if basis == "layer_derived" and "capacity_J_m2K" in face:
            _require_same(_number(face, "capacity_J_m2K"), capacity, "Face capacity")
        if not isfinite(resistance) or resistance <= 0 or not isfinite(6 / resistance):
            raise ValueError(f"Invalid core resistance on {face_id}")
        branch = {
            "name": face_id, "type": "opaque", "boundary": "INSULATED_CUT",
            "ISO52016_type_string": INSULATED_PARTITION, "zone": assembly["zone_id"],
            "area": area, "orientation": {"tilt": tilt, "azimuth": azimuth},
            "internal_heat_flow_direction": direction,
            "material_resistance_m2K_W": resistance, "thermal_capacity": capacity,
            "construction_class": construction_class, "solar_absorptance": 0.0,
            "convective_heat_transfer_coefficient_external": 0.0,
            "radiative_heat_transfer_coefficient_external": 0.0,
        }
        for key in ("convective_heat_transfer_coefficient_internal",
                    "radiative_heat_transfer_coefficient_internal"):
            if key in face:
                branch[key] = _number(face, key)
        if "replaces_legacy_surface" in face:
            name = _label(face, "replaces_legacy_surface")
            if name in replacements:
                raise ValueError(f"Duplicate legacy replacement: {name}")
            replacements[name] = area
        branches.append(branch)
    _require_same(sum(b["material_resistance_m2K_W"] for b in branches), full_resistance, "Branch resistances")
    _require_same(sum(b["thermal_capacity"] for b in branches), full_capacity, "Branch capacities")
    if not isfinite(area * full_capacity):
        raise ValueError("Invalid total construction capacity")
    return branches, replacements, {
        "id": identifier, "construction_id": assembly["construction_id"], "source": assembly["source"],
        "zone_id": assembly["zone_id"], "physical_area_m2": area, "exposed_area_m2": 2 * area,
        "cut_rule": cut["rule"], "cut_depth_from_a_m": cut_depth, "cut_source": cut_source,
        "capacity_basis": basis, "capacity_source": assembly.get("capacity_source", assembly["source"]),
        "full_capacity_J_m2K": full_capacity, "layer_capacity_J_m2K": layer_capacity,
        "full_resistance_m2K_W": full_resistance, "capacity_J_K": area * full_capacity,
        "faces": [
            {"id": b["name"], "side": side, "resistance_m2K_W": b["material_resistance_m2K_W"],
             "capacity_J_m2K": b["thermal_capacity"], "construction_class": b["construction_class"],
             "class_source": faces[side]["class_source"], "source_id": faces[side].get("source_id"),
             "room_id": faces[side].get("room_id"), "layers_cut_to_room": stack}
            for side, b, stack in zip(("a", "b"), branches, stacks)
        ],
    }


def prepare_same_zone_internal_elements(building, boundary_type):
    """Validate opt-in input. Return ordinary surfaces and separate compiled branches."""
    if _OPTION not in building:
        return building, [], None
    option = _record(building[_OPTION], _OPTION)
    mode = option.get("mode", "legacy_lumped")
    if mode == "legacy_lumped":
        return building, [], None
    if mode != "explicit_midplane":
        raise ValueError(f"Unknown {_OPTION} mode: {mode!r}")
    if (building.get("building_parameters") or {}).get("interior_solar_distribution"):
        raise ValueError("explicit_midplane requires area-weighted solar distribution")
    if option.get("air_furniture_capacity_basis") != "excludes_explicit_assemblies":
        raise ValueError("Declare air_furniture_capacity_basis='excludes_explicit_assemblies'")
    zone = _label(option, "zone_id")
    zones = building.get("zones")
    if zones and (len(zones) != 1 or zones[0].get("name") != zone):
        raise ValueError("explicit_midplane requires a single matching thermal zone")
    assemblies = option.get("assemblies")
    if not isinstance(assemblies, list) or not assemblies:
        raise ValueError("explicit_midplane requires a nonempty assemblies list")
    ordinary = deepcopy(building)
    surfaces = ordinary["building_surface"]
    by_name = {}
    for surface in surfaces:
        by_name.setdefault(surface.get("name"), []).append(surface)
    ids, face_ids, replaced = set(), set(), set()
    branches, ledger = [], []
    for assembly in assemblies:
        _record(assembly, "assembly")
        if assembly.get("zone_id") != zone:
            raise ValueError("Each assembly must belong to the configured same zone")
        pair, replacements, entry = _branches(assembly)
        if entry["id"] in ids:
            raise ValueError(f"Duplicate assembly ID: {entry['id']}")
        ids.add(entry["id"])
        entry["replaced_legacy_surfaces"] = {}
        for name, area in replacements.items():
            matches = by_name.get(name, [])
            if name in replaced or len(matches) != 1:
                raise ValueError(f"Legacy replacement must identify one unused surface: {name}")
            old = matches[0]
            old_zone = old.get("zone")
            if (old.get("type") not in ("opaque", "adiabatic")
                    or (old.get("type") != "adiabatic" and boundary_type(old) not in ("ADIABATIC", "INTERNAL"))
                    or (old_zone is not None and old_zone != zone)
                    or old.get("adjacent_zone") not in (None, zone)):
                raise ValueError(f"Legacy replacement is not a same-zone lump: {name}")
            _require_same(_number(old, "area", positive=True), area, f"Legacy {name} area")
            replaced.add(name)
            entry["replaced_legacy_surfaces"][name] = area * _number(old, "thermal_capacity")
        for branch in pair:
            name = branch["name"]
            if name in face_ids or (name in by_name and name not in replacements):
                raise ValueError(f"Duplicate face ID: {name}")
            face_ids.add(name)
        branches.extend(pair)
        ledger.append(entry)
    ordinary["building_surface"] = [s for s in surfaces if s.get("name") not in replaced]
    return ordinary, branches, {"mode": mode, "zone_id": zone, "assemblies": ledger}


class InternalPartitionBalance:
    """Replay the room-side power and area-scaled storage of insulated branches."""

    def __init__(self, provenance, surfaces, nodes, capacity, radiant_area):
        self.provenance = provenance
        self.capacity = capacity
        faces = {face["id"]: face for assembly in provenance["assemblies"] for face in assembly["faces"]}
        self.branches = []
        for i, surface in enumerate(surfaces):
            if surface["ISO52016_type_string"] != INSULATED_PARTITION:
                continue
            start = 1 + int(nodes.PlnSum[i])
            end = start + int(nodes.Pln[i])
            h_rad = surface["radiative_heat_transfer_coefficient_internal"]
            area = surface["area"]
            self.branches.append((i, start, end, area, h_rad))
            faces[surface["name"]].update(
                cut_row=start, room_row=end - 1, area_m2=area, nodal_capacity_J_K=capacity[start:end].tolist()
            )
        self.provenance.update(radiant_area_m2=radiant_area, air_node_capacity_J_K=float(capacity[0]))
        self.storage = []
        self.residual = []

    def record(self, state, delta, dt, convection, radiant_temperature, gains_per_area):
        stored = 0.0
        residual = 0.0
        for i, start, end, area, h_rad in self.branches:
            face_temperature = state[end - 1]
            power = area * (
                convection[i] * (state[0] - face_temperature)
                + h_rad * (radiant_temperature - face_temperature)
                + gains_per_area
            )
            storage = float(np.dot(self.capacity[start:end], delta[start:end])) / dt
            stored += storage
            residual = max(residual, abs(storage - power))
        self.storage.append(stored)
        self.residual.append(residual)

    def attach(self, hourly):
        hourly["Q_same_zone_internal_storage_W"] = self.storage
        hourly["Q_same_zone_internal_max_balance_residual_W"] = self.residual
        hourly.attrs[_OPTION] = self.provenance


def reject_explicit_midplane_in_multizone(building):
    option = building.get(_OPTION)
    if isinstance(option, dict) and option.get("mode") == "explicit_midplane":
        raise ValueError("explicit_midplane is supported only by the single-zone calculation")
