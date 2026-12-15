# Declaration of scope: multizone, adaptive façades, emission

This document defines the declared scope and the inputs to provide. It is a
traceability declaration, not a declaration of conformity already demonstrated.
Conformity also requires the checks of the procedures and results required by
the standards (section 6).

The script `examples/multizone_declaration_example.py` contains a complete,
commented example of every field listed here. Each field to declare is marked
`[DECLARE]`.

## 1. Scope

Hourly calculation of multizone buildings to EN ISO 52016-1:2017. The
calculation covers:

- coupled thermal zones, conditioned or free-floating;
- adjacent unconditioned zones;
- given interzone air exchange;
- simplified adaptive transparent elements to EN ISO 52016-3, with the state
  properties given as input and the control declared;
- emission systems per zone, for heating and cooling, to EN 15316-2;
- an optional heating hydraulic circuit with a common node (EN 15316-1, Annex C).

The calculation runs with `simulate_multizone_emission(config, emission_by_zone, ...)`.
Without emission, use `ISO52016.Temperature_and_Energy_needs_calculation_multizone`.

## 2. Inputs to declare

### 2.0 Location and climate

Building coordinates, climate source (EPW file or PVGIS at the same coordinates)
and use calendar must refer to the same site. A building simulated in a climate
other than its own must be declared as such and does not represent a real case.

### 2.1 Zones (`building.zones[]`)

| Field | Content |
|---|---|
| `name`, `building_type_class` | identifier and use |
| `net_floor_area`, `volume` | useful floor area [m²] and volume [m³] |
| `heating_setpoint`, `heating_setback`, `cooling_setpoint`, `cooling_setback` | °C |
| `heating_profile`, `cooling_profile` | hourly availability (working day and holiday) |
| `heating_capacity`, `cooling_capacity` | W, used by the thermal solver |
| `internal_gains[]` | `full_load` and hourly profiles for occupants, appliances and lighting |
| ventilation and infiltration | flow rates, profiles and supply-air conditions |
| `free_floating` | `true`: the zone receives neither heating nor cooling |

The zoning criteria of §6.4.2 (5 %/1 %, 4 K/3 h, 0.003 m²/m², 3 dm³/(s·m²)) are
checked automatically. The warnings must be reported or justified.

### 2.2 Partitions between zones (`building_surface[]`, `boundary: "INTERNAL"`)

| Field | Content |
|---|---|
| `zone`, `adjacent_zone` | zones on the two sides |
| `area`, `orientation` | m², azimuth and tilt |
| `u_value`, `thermal_capacity`, `construction_class` | thermal transmittance, areal heat capacity, mass distribution |
| internal surface coefficients | on both faces |

Each shared wall must be entered only once. `validate_multizone_input` reports
non-existent zone names and inconsistent partitions.

### 2.3 Interzone air exchange (`building.interzone_airflows[]`)

| Field | Content |
|---|---|
| `from`, `to` | source zone and receiving zone |
| `q_v_m3_s` / `q_v_m3_h` / `ach_from_zone` | flow rate; `ach_from_zone` requires the `volume` of the source zone |
| `makeup_from_outdoor` | the air leaving the source zone is replaced with outdoor air |
| `follow_ventilation_profile` | the flow follows the ventilation profile |

Only one direction is allowed for each pair of zones: flow in both directions is
rejected. The exchange covers sensible heat only.

### 2.4 Adjacent unconditioned zones (`adjacent_zones[]`)

`type` (`external` / `internal`), `b_ztu` (optional; if given, it sets the
gains to zero), `c_ztu_ve` (default 0.5), `c_ztu_h_max`, `g_value` and the
geometry of the elements; also `building.adj_zones_present: true`.

In the multizone engine the surface facing the unconditioned zone is declared
with `boundary: "UNCONDITIONED"` and `name_adj_zone`, the name of the adjacent
zone.
- θ_ztu uses the operative temperature at the previous hour of the adjoining
  conditioned zones, weighted with the U·A of the shared surfaces.
- The gains of the internal type (Formulae 65, 68) are split with the same
  weights.
- The hybrid method does not support this boundary.
- Ventilation coming from the unconditioned zone (6.5.10.2) is connected only
  in the single-zone engines.

### 2.5 Windows and adaptive façades

For each window:

- `zone`, `area`, `width`, `height`, `orientation`. The shading calculation uses
  `width` and `height`, so `width × height` must match the declared `area` of
  the window. If the data describe an aggregated glazed band, declare the
  convention adopted (for example equivalent height = area / width);
- `u_value`, `g_value`, `frame_area_fraction`, `solar_transmittance_correction_factor`
  or, as an alternative, `solar_transmittance_angular` (g-value as a function of
  the angle of incidence, applied hour by hour; an optional extension not
  provided by ISO 52016-1, see `docs/README_ISO52016_deviations.md`);
- the external shading (Annex F).

For an adaptive window (`adaptive_envelope`):

| Field | Content |
|---|---|
| `type`, `position` | device and position (external, internal, cavity) |
| `control_type` | manual, motorised, automated, passive |
| `space_category`, `system` | control scenario, consistent with the use of the zone (a different scenario must be justified), and services served |
| `states{}` | for each state: `u_value`, `g_value`, `tau_v` |
| optional | `hysteresis`, `environment_variable`, `daytime_hours`, `sleeping_hours`, `daylight`, `glare_policy`, `glare_limit_lx`, `annex_c_edition` |

For each state, declare whether U, g and τᵥ refer to the **combined system**
glazing + device in that state. Also declare where the data come from:
manufacturer, test, calculation or assumed value.

### 2.6 Emission per zone (`emission_by_zone[zone]`, `heating` and `cooling` blocks)

| Field | Content |
|---|---|
| `stratification_K`, `control_K`, `radiation_K`, `hydraulic_balancing_K`, `room_automation_K`, `embedded_K` | components of Δθ (EN 15316-2) |
| `nominal_power_kW` | power at the declared nominal conditions; `0` = no emitter for the service; if omitted the power is unlimited |
| `fan_power_W`, `fan_count` | fans (always counted) |
| `control_power_W`, `control_count`, `electric_control_aux` | electrical control: counted **only** with `electric_control_aux: true` |
| `convective_fraction`, `backup_available` | convective share and presence of a backup |

Call options to declare:

| Option | Default | Meaning |
|---|---|---|
| `emission_inc` | `"recalculate"` | second multizone simulation at the equivalent set-point (M2-2); `"approximate"` ignores the coupling between zones |
| `couple_emitter_capacity` | `True` | `nominal_power_kW` limits `heating_capacity` and `cooling_capacity` in the solver: an undersized emitter changes the zone temperature and the façade control |
| `unlisted_zones` | `"free_floating"` | a zone without an emitter is free-floating; `"ideal"` conditions it with the ideal system |
| `hydraulic_systems` | `None` | circuit per zone with a common node; for zones with an emitter it reuses the emission result |

## 3. Method choices

| Aspect | Choice | Reference |
|---|---|---|
| Coupling between conditioned zones | simultaneous solution in the same hour, without a previous-hour boundary | departure from the letter of Annex D.2, allowed by ISO/TR 52016-2 §6.3.6 |
| Adjacent unconditioned zones | previous-hour boundary (θ_op(t−1)), Formulae 58–59 | EN ISO 52016-1 §6.5.9 |
| Option B | Formulae 7–8 | values matching ISO/TR 52016-2, Table 2 |
| c_ztu,h;max | follows Formula 59 | the text of the TR contradicts it: see `docs/standards_errata.md` |
| Window aggregation | equivalent g that preserves Σ g·A·(1−F_fr); each window keeps its own shading | Formula 69 |
| DIN EN ISO 52016-1:2018 edition | identical text; the national annex excludes the hourly method for compliance checks in Germany | DIN NA |

For the choice on adjacent zones, a comparison was made with the calculation at
time t, on an annual case with b = 0.5. The heating need changes by +0.08 %;
θ_ztu differs by at most 0.55 K in single hours.

## 4. Exclusions

- moisture transport between zones (the latent balance is computed per zone);
- solar radiation transmitted through internal glazing between zones (coupled
  sunspaces and conservatories);
- an air-flow network with pressures and bidirectional flow between the same
  zones;
- a detailed fan-coil coil model;
- detailed adaptive ventilated cavities;
- the façade state is not linked to the artificial lighting consumption;
- with `emission_inc="approximate"` the undersized-emitter warning can appear
  even when the solver is already limited.

## 5. Results to report

- hourly and annual heating and cooling needs per zone: `Q_HVAC_<zone>`, annual
  table;
- zone temperatures and flows through partitions and interzone air
  (`Q_ve_interzone_<zone>`);
- hourly façade states and applied U, g and τᵥ values (log of the adaptive
  context per zone) and shading factors `F_sh_<element>`;
- energy input to the emitter, auxiliaries, backup and unmet energy;
- capacities set in the input and capacities applied in the solver
  (`result.applied_capacities`), labelled separately; free-floating zones
  (`result.free_floating_zones`);
- comfort to EN 16798-1, Annex B (`result.comfort(method="adaptive" | "static")`):
  hours per category I–IV and K·h outside category II per zone. Declare the
  chosen method (adaptive B.2.2 for buildings without mechanical cooling;
  static according to Table B.1) and the occupancy profile used;
- insufficient power: hours at the capacity limit, K·h outside the set-point and
  energy not delivered (`Q_HVAC_req − Q_HVAC`). With
  `couple_emitter_capacity=True` a shortfall shows up as a temperature outside
  the set-point, not as unmet energy of the emission module: a zero value of the
  latter does not, on its own, demonstrate compliance with comfort;
- comparison between adaptive façade and reference per zone
  (`compare_adaptive_with_reference_multizone`): Table 6 indicators, state
  statistics, §8 report, with the same building, climate, profiles and applied
  capacities. Percentages on K·h are not computed when the reference value is
  below 1 K·h;
- `multizone_report` and `coupling_report()`, warnings issued, version of the
  standards and of the application, origin of the inputs.

## 6. Available checks

| Check | Result |
|---|---|
| ASHRAE 140, Case 960 (coupled sunspace) | passes: heating Δ 1.045 MWh and cooling Δ −1.699 MWh, both within their Annex A3 ranges (Tables A3-3 and A3-4; values not reproduced) |
| Adjacent zones: Formulae 54, 58–59, 65, 68, E.5–E.6, previous-hour boundary | analytical tests (`tests/test_unconditioned_zone_52016_1.py`); in the multizone engine `tests/test_multizone_unconditioned_zone.py` |
| EN 16798-1 comfort and insufficient power | `tests/test_comfort_16798_1.py`, `tests/test_multizone_emission.py` |
| Coupling and interzone flows, zoning, TR Table 2 | `tests/test_multizone_52016_1.py` |
| Multizone adaptive façades and per-window shading | `tests/test_adaptive_envelope_52016_3_multizone.py` |
| Multizone emission, capacities, hydraulic node, zones without emitter | `tests/test_multizone_emission.py`, `tests/test_emission_capacity_15316_2.py` |

Still to do before a formal declaration:

- rerun the full test suite on the declared version;
- a multizone comparison with an external reference: the EnergyPlus files in
  the repository cannot be used (see `CHANGELOG`);
- replace the illustrative values (shading device states, fan-coil powers) with
  data whose origin and reference conditions are declared;
- compare with external reference results on multizone cases with adaptive
  façades, beyond the 168-hour integration check already done.
