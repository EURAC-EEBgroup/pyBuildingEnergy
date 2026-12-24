"""Observe the selected ISO 52016 single-zone solve and audit its physical balance."""

from contextlib import contextmanager
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

from pybuildingenergy.source import utils
from pybuildingenergy.source.internal_surfaces import INSULATED_PARTITION


def reciprocal_core_flux(temperature, left, right, conductance):
    """One heat flow per interface, added to the colder side and removed from the warmer side."""
    flux = conductance * (temperature[right] - temperature[left])
    result = np.zeros_like(temperature)
    np.add.at(result, left, flux)
    np.add.at(result, right, -flux)
    return result


class RCTrace:
    """Benchmark-local read-only probe for the legacy core's final state each active hour.

    The private call sites are checked explicitly so an engine refactor cannot
    silently change the state or timestep captured by this diagnostic.
    """

    def __init__(self):
        self.nodes = []
        self.hourly = []
        self.temperatures = []
        self.node_residuals = []
        self.timestamps = []
        self.cores = {
            utils.ISO52016._Temperature_and_Energy_needs_calculation_core.__func__.__code__,
            utils.ISO52016._Temperature_and_Energy_needs_calculation_core_ahu_causal.__func__.__code__,
        }

    @contextmanager
    def capture(self):
        ground_flux = utils._single_zone_ground_flux_w
        solve = np.linalg.solve

        def capture_rhs(matrix, rhs):
            frame = sys._getframe(1)
            if frame.f_code in self.cores:
                self.rhs = rhs.copy()
                self.step = frame.f_locals["Tstepi"]
            return solve(matrix, rhs)

        def capture_state(*args, **kwargs):
            frame = sys._getframe(1)
            if frame.f_code not in self.cores or frame.f_locals["Tstepi"] != self.step:
                raise RuntimeError("The RC probe requires the legacy single-zone solve and its post-solve flux call")
            self.record(frame.f_locals)
            return ground_flux(*args, **kwargs)

        with (patch.object(np.linalg, "solve", new=capture_rhs),
              patch.object(utils, "_single_zone_ground_flux_w", new=capture_state)):
            yield

    def _initialize(self, state):
        surfaces = state["building_object"]["building_surface"]
        topology = state["nodes"]
        self.surfaces = np.flatnonzero(topology.Pln)
        self.inner = state["surf_int_row"][self.surfaces]
        self.outer = state["surf_ext_row"][self.surfaces]
        self.areas = state["area_elements"][self.surfaces]
        self.node_areas = np.ones(topology.Rn)
        self.capacity = np.zeros(topology.Rn)
        self.capacity[0] = state["C_int"]
        self.nodes = [{"node": "air", "surface": "zone", "side": "air", "area_m2": None,
                       "capacity_J_K": self.capacity[0]}]
        self.left = []
        for surface_no, outer, inner, area in zip(self.surfaces, self.outer, self.inner, self.areas, strict=True):
            name = surfaces[surface_no]["name"]
            outer_side = "cut" if state["Type_eli"][surface_no] == INSULATED_PARTITION else "outside"
            self.left.extend(range(outer, inner))
            self.node_areas[outer:inner + 1] = area
            for idx in range(outer, inner + 1):
                cap = area * state["kappa_pli_eli"][idx - outer, surface_no]
                self.capacity[idx] = cap
                self.nodes.append({"node": f"node_{idx}", "surface": name,
                                   "side": outer_side if idx == outer else "inside" if idx == inner else "core",
                                   "local_node": idx - outer + 1, "area_m2": area, "capacity_J_K": cap})
        self.left = np.array(self.left, dtype=int)
        self.right = self.left + 1
        self.outdoors = np.array([state["Type_eli"][i] == "EXT" for i in self.surfaces])
        self.ground = np.array([state["Type_eli"][i] == "GR" for i in self.surfaces])
        self.types = np.array([state["surface_types"][i] for i in self.surfaces])
        cuts = self.types == INSULATED_PARTITION
        if not (self.outdoors | self.ground | cuts).all() or state["_sol_flux_factor"] is not None:
            raise ValueError("The BREEZE probe expects exterior, ground or insulated cuts with area-weighted solar gains")

    def record(self, state):
        if not self.nodes:
            self._initialize(state)
        j, step = state["colB_act"], state["Tstepi"]
        t = state["VecB"][:, j].copy()
        matrix = state["MatA"]
        matrix_residual = (matrix @ t - self.rhs[:, j]) * self.node_areas

        # W on the zone row, W/m² on all surface rows. The physical replay
        # applies each outside-to-inside link symmetrically in both energy balances.
        g_forward = -matrix[self.left, self.right] * self.node_areas[self.left]
        g_reverse = -matrix[self.right, self.left] * self.node_areas[self.right]
        gain = reciprocal_core_flux(t, self.left, self.right, g_forward)
        area = self.areas
        s = self.surfaces
        t_rad = float(np.dot(t[self.inner], area) / area.sum())
        t_air = float(t[0])
        t_out = state["T2m_arr"][step]
        hci = state["heat_convective_elements_internal_t"][s]
        hri = state["heat_radiative_elements_internal"][s]
        q_in_conv = area * hci * (t_air - t[self.inner])
        q_in_rad = area * hri * (t_rad - t[self.inner])
        q_heat = state["Phi_HC_nd_act"][step]
        q_int, q_solar = state["int_gains"], state["Phi_sol_dir_zt_t"]
        f_heat = state["f_H_c"] if q_heat > 0 else state["f_C_c"]
        q_air = f_heat * q_heat + state["f_int_c"] * q_int + state["f_sol_c"] * q_solar + state["ext_int_gain"]
        q_radiant = (1 - f_heat) * q_heat + (1 - state["f_int_c"]) * q_int + (1 - state["f_sol_c"]) * q_solar
        q_radiant_by_face = area / area.sum() * q_radiant
        q_ve = state["H_ve_nat"] * t_air - state["S_ve_nat"]
        q_bridge = state["t_Th"].thermal_bridge_heat * (t_air - t_out)
        gain[0] += q_air - q_in_conv.sum() - q_ve - q_bridge
        gain[self.inner] += q_in_conv + q_in_rad + q_radiant_by_face

        q_out_conv = area * state["heat_convective_elements_external_t"][s] * (t_out - t[self.outer])
        h_re = state["heat_radiative_elements_external_t"][s]
        if state["h_re_model"] == "dynamic":
            target = state["ext_rad_ref_temp_t"][s]
        else:
            target = t_out - state["sky_factor_elements"][s] * state["delta_Theta_er"]
        q_out_rad = area * h_re * (target - t[self.outer])
        q_out_solar = area * state["a_sol_pli_eli"][0, s] * state["I_sol_tot_el"][step, s]
        q_ext = q_out_conv + q_out_rad + q_out_solar
        gain[self.outer[self.outdoors]] += q_ext[self.outdoors]
        boundary = state["t_Th"]
        virtual_temperature = boundary.Theta_gr_ve[state["month_arr"][step]]
        q_ground = area[self.ground] * (virtual_temperature - t[self.outer[self.ground]]) / boundary.R_gr_ve
        gain[self.outer[self.ground]] += q_ground
        storage = self.capacity * (t - state["Theta_old"]) / state["Dtime"][step]
        physical_residual = gain - storage
        inner_flux = q_in_conv + q_in_rad + q_radiant_by_face
        nonreciprocity = (g_forward - g_reverse) * (t[self.right] - t[self.left])
        self.timestamps.append(state["sim_df"].index[step])
        self.temperatures.append(t)
        self.node_residuals.append(physical_residual)
        self.hourly.append({
            "selected_column": j, "air_C": t_air, "mean_radiant_C": t_rad, "operative_C": (t_air + t_rad) / 2,
            "matrix_max_abs_residual_W": float(np.max(np.abs(matrix_residual))),
            "air_residual_W": physical_residual[0], "max_abs_surface_residual_W": float(np.max(np.abs(physical_residual[1:]))),
            "whole_network_residual_W": float(physical_residual.sum()), "internal_rad_net_W": float(q_in_rad.sum()),
            "air_to_face_convection_W": float(q_in_conv.sum()), "air_storage_W": storage[0],
            "fabric_storage_W": float(storage[1:].sum()), "reported_storage_W": state["q_storage"],
            "physical_storage_W": float(storage.sum()), "external_convection_into_W": float(q_out_conv[self.outdoors].sum()),
            "external_longwave_into_W": float(q_out_rad[self.outdoors].sum()),
            "external_absorbed_solar_W": float(q_out_solar[self.outdoors].sum()),
            "virtual_ground_into_W": float(q_ground.sum()), "ventilation_out_W_actual": q_ve, "bridges_out_W": q_bridge,
            "inside_opaque_W_actual": float(inner_flux[self.types == "OP"].sum()),
            "inside_openings_W_actual": float(inner_flux[self.types == "W"].sum()),
            "inside_ground_W_actual": float(inner_flux[self.ground].sum()),
            "max_link_conductance_asymmetry_W_K": float(np.max(np.abs(g_forward - g_reverse))),
            "net_link_asymmetry_W": float(nonreciprocity.sum()),
            "heating_convective_W": f_heat * q_heat, "heating_radiant_W": (1 - f_heat) * q_heat,
        })

    def frames(self):
        if not self.timestamps:
            raise ValueError("No RC states were observed")
        index = pd.DatetimeIndex(self.timestamps, name="timestamp")
        columns = [row["node"] for row in self.nodes]
        return (pd.DataFrame(self.hourly, index=index), pd.DataFrame(self.temperatures, index=index, columns=columns),
                pd.DataFrame(self.node_residuals, index=index, columns=columns), pd.DataFrame(self.nodes))
