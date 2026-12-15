# ISO 52016-1 engine: extensions and departures from the standard

This document lists the features of the pybuildingenergy hourly engine
(`ISO52016.Temperature_and_Energy_needs_calculation` and
`ISO52016.simulate_envelope_multizone_free_floating`) that **depart** from
EN ISO 52016-1:2017 and EN ISO 52010-1:2017. For each one it explains what the
standard prescribes, what the library does, why the feature exists and when to
use it.

The document has two parts:

1. **extensions**: alternative or more detailed methods, which must be enabled
   explicitly;
2. **simplifications**: points where the engine, even with its default values,
   is simpler than the standard. They matter when interpreting the results.

## Principle: the default is the standard

All extensions are **optional and off by default**. If none of the options
below is set, the engine follows the ISO 52016-1 method (with the
simplifications of the second part). Enabling an extension means that the
calculation **no longer follows the letter** of ISO 52016-1: say so in a
report or a declaration.

Options are passed as function arguments or in the building dictionary, in
`building_parameters["simulation_options"]` (or directly in
`building_parameters`). The function argument takes precedence.

```python
ISO52016.Temperature_and_Energy_needs_calculation(
    bui, weather_source="epw", path_weather_file="weather.epw",
    hvac_control_variable="air",          # extension 1
    external_convection_model="doe2",     # extension 4
)
```

## Summary

| # | Extension | Default (ISO) | Alternative | Where to set it |
|---|---|---|---|---|
| 1 | Temperature controlled by the thermostat | operative temperature | air temperature | `hvac_control_variable="air"` |
| 2 | Window solar energy transmittance | constant F_w (E.3) | g as a function of the angle of incidence, hour by hour | window: `solar_transmittance_angular` |
| 3 | Interior distribution of solar radiation | proportional to area | fractions given per surface | `building_parameters["interior_solar_distribution"]` |
| 4 | External convection | constant coefficient (Table 25) | wind correlations: DOE-2, MoWiTT, BLAST, linear | `external_convection_model` |
| 5 | Internal convection | constant coefficient (Table 25) | TARP/Walton, depending on ΔT | `internal_convection_model="tarp"` |
| 6 | External long-wave exchange and sky | constant h_re and fixed ΔΘ_er | h_re and sky temperature computed every hour | `external_radiation_model="dynamic"`, `sky_temperature_model` |
| 7 | Ground temperature | ISO 13370 | 12 given monthly values | `ground_temperature_model="monthly"` |
| 8 | Heating/cooling power | constant (`system_capacities`) | power available hour by hour from a plant model | `plant=` |
| 9 | Multizone coupling between zones | Annex D.2, adjacent zones at the previous hour | all zones solved together in the same hour | always on in the multizone engine |

## 1. Thermostat on the air temperature

**Standard.** ISO 52016-1 (Formulae 25–28) compares the set-point with the
**operative temperature** of the zone, that is the mean of the air temperature
and the mean radiant temperature.

**Library.** With `hvac_control_variable="air"` the ideal heating and cooling
bring the **air temperature** to the set-point. The `T_op` and `T_air` outputs
are the actual ones in both cases: only the decision on how much power to
deliver changes.

**Why.** Many simulation programs (EnergyPlus with
`ZoneHVAC:IdealLoadsAirSystem`, TRNSYS) and ASHRAE Standard 140 (Section
7.2.1.13) control the air temperature. Without this option the BESTEST cases
cannot be compared.

**When to use it.** For comparisons with other programs or with measurements
on air systems. For EPB calculations to ISO 52016-1 keep the default
`"operative"`.

## 2. Window solar energy transmittance as a function of the angle of incidence

**Standard.** ISO 52016-1 (Formula E.3) computes the effective solar energy
transmittance as g = F_w · g_n, with F_w **constant** over the year (0.90 for
non-scattering glazing, Table B.22). F_w represents, on average, the reduction
of the g-value when the sun is not normal to the glass.

**Library.** Instead of F_w, a window can carry the table of its g-value
against the angle of incidence:

```python
"solar_transmittance_angular": {
    "incidence_angles_deg": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90],
    "g_values": [0.769, 0.768, 0.766, 0.761, 0.748, 0.718, 0.651, 0.509, 0.267, 0.0],
    "g_diffuse": 0.670,   # hemispherical value, for diffuse radiation
}
```

Every hour the engine computes

F_w(t) = [ r(θ_t) · I_dir(t) + r_dif · I_dif(t) ] / [ I_dir(t) + I_dif(t) ]

where:
- r(θ) = g(θ)/g(0), interpolated linearly in cos θ;
- r_dif = g_diffuse/g(0);
- I_dir is the direct plus circumsolar irradiance and I_dif the diffuse plus
  ground-reflected irradiance, both computed with ISO 52010-1 for the window
  orientation;
- θ_t is the angle of incidence of the sun on the window in that hour.

The g-value used is g_n · F_w(t). Windows without the key are computed exactly
as before. Giving both `solar_transmittance_angular` and
`solar_transmittance_correction_factor` is an error (`ValueError`).

**Why.** The angle of incidence changes a lot with the seasons. On a
south-facing window in Denver (ASHRAE 140 double glazing), the same calculation
done month by month gives F_w = 0.72 in June and 0.96 in December, against 0.86
as an annual mean. A constant F_w therefore over-predicts summer solar gains
and under-predicts winter ones. In the ASHRAE 140 cases:

| | Constant annual F_w | Hourly angular g |
|---|---|---|
| Case 900 annual cooling | 2.944 MWh | 2.711 MWh |
| Case 600 June cooling | 656 kWh (example programs: 497–578) | 551 kWh |
| Annex A3 ranges met, High Mass group | 16/19 (fails) | 17/19 (passes) |
| Section 7.3 outputs inside the example-program spread | 111/167 | 132/167 |

**When to use it.** When the glazing manufacturer gives the g-value against the
angle of incidence (for example from LBNL WINDOW files or from the ASHRAE 140
tables) and monthly, peak or cooling loads matter. For an EPB calculation that
follows the letter of the standard, use F_w.

## 3. Interior distribution of solar radiation

**Standard.** ISO 52016-1 distributes the solar radiation entering through the
windows over the interior surfaces in proportion to their area. A share
(`f_sol_c`, default 0.1) goes directly to the air.

**Library.** `building_parameters["interior_solar_distribution"]` gives the
fractions absorbed by the floor, the ceiling and the walls, and the fraction
that leaves again through the windows:

```python
"interior_solar_distribution": {   # illustrative example, sum = 1
    "floor": 0.60, "ceiling": 0.15, "east": 0.05, "west": 0.05,
    "north": 0.05, "south": 0.05, "lost": 0.05,
}
```

Each fraction is shared among the surfaces of that category in proportion to
their area. The `lost` share leaves the zone.

**Why.** In a real room the beam radiation falls mostly on the floor, and part
of it leaves again through the windows. The area-weighted distribution moves
part of it to the lightweight walls and keeps all of it inside, which matters
in rooms with a lot of mass in the floor. ASHRAE 140 (Tables 7-13, 7-15, 7-20,
7-24) prescribes these fractions.

**When to use it.** For comparisons with ASHRAE 140, or when the fractions are
known from a detailed calculation (ray tracing, view factors).

## 4. Wind-dependent external convection

**Standard.** ISO 52016-1 uses a constant external convective coefficient
(Table 25: h_ce = 20 W/m²K).

**Library.** With `external_convection_model` the coefficient is recomputed
every hour for the outward-facing surfaces, from the wind speed of the weather
file and the difference between air and surface (surface temperature of the
previous hour):

| Model | Formula | Origin |
|---|---|---|
| `"doe2"` | max(forced D + E·v + F·v², natural), with coefficients by roughness | DOE-2 / EnergyPlus |
| `"mowitt"` | √[(C_t·ΔT^⅓)² + (a·v^0.89)²] | MoWiTT measurements (LBNL), suited to glazing |
| `"blast"` | forced W1 + W2·v plus natural | BLAST |
| `"simplecombined"` | 4 + 4·v | simple linear correlation |

The roughness is read from the surface `roughness` (default `MediumRough`).
The minimum value is `external_convection_h_min` (default 2 W/m²K). With the
default `"table"` nothing changes.

**Why.** The external coefficient varies widely (from about 3 W/m²K in calm
air to over 30 W/m²K in strong wind). For well-insulated surfaces the effect on
the energy need is small, for glazing and lightweight roofs it is not.

**When to use it.** For sensitivity studies and comparisons with other
programs. It is not an ISO 52016-1 method.

## 5. TARP internal convection

**Standard.** Constant internal convective coefficient by heat-flow direction
(Table 25).

**Library.** `internal_convection_model="tarp"` uses the TARP/Walton
correlation (EnergyPlus default): h = C · |T_air − T_surface|^⅓, with C = 1.31
for vertical walls and 1.52 or 0.76 for floor and ceiling depending on whether
the flow is unstable or stable. The temperatures of the previous hour are used.

**Why.** Natural convection grows with the temperature difference: it is
weaker than the table value when air and surfaces are close in temperature, and
stronger with large differences (radiant floors, cold glazing).

**When to use it.** For sensitivity studies and comparisons with EnergyPlus. It
is not an ISO 52016-1 method.

## 6. External long-wave exchange and sky temperature

**Standard.** ISO 52016-1 (6.5.13.3) uses a constant external radiative
coefficient and accounts for the sky with an extra flow to a sky colder than
the air by a fixed amount: ΔΘ_er = 11 K (13 K in the tropics, 9 K in subpolar
areas), weighted by the sky view factor.

**Library.** With `external_radiation_model="dynamic"`, every hour:

- h_re is computed from the surface temperature and the sky temperature
  (linearised Stefan-Boltzmann law, emissivity `external_emissivity_default`,
  default 0.9);
- the surface sees the sky with factor (1 + cos β)/2 and the ground, at air
  temperature, with factor (1 − cos β)/2;
- the sky temperature comes from `sky_temperature_model`:

| `sky_temperature_model` | Calculation |
|---|---|
| `"berdahl_fromberg"` (default) | sky emissivity from the dew-point temperature (from the relative humidity of the weather file) |
| `"swinbank"` | from the air temperature only |
| `"epw_ir"` | from the horizontal infrared radiation measured in the EPW file; Berdahl-Fromberg if missing |

**Why.** The real difference between air and sky ranges from a few kelvin
under overcast sky to over 20 K on clear, dry nights. A fixed value
under-predicts the night-time cooling of roofs in dry climates and
over-predicts it under overcast sky. In the ASHRAE 140 cases (Denver, a dry
climate) the ISO sky (air − 11 K) has a mean of −0.1 °C and a minimum of
−30.4 °C. The example programs give a mean between −5.9 and −2.0 °C and a
minimum between −46.9 and −38.0 °C; `epw_ir` gives a mean of −2.0 °C and a
minimum of −38.1 °C.

**When to use it.** With weather files that contain measured infrared radiation
(`epw_ir`), or in very dry or very humid climates. It is not an ISO 52016-1
method.

## 7. Given monthly ground temperature

**Standard.** Heat exchange with the ground follows ISO 13370: the equivalent
ground temperature is derived from the annual mean internal and external
temperatures, their amplitudes of variation and the phase lag due to the
ground.

**Library.** With `ground_temperature_model="monthly"` and
`ground_temperature_monthly=[T_jan, ..., T_dec]` the ground has 12 given
monthly temperatures (for example measured, or from the EnergyPlus
`Site:GroundTemperature:BuildingSurface` object; `"energyplus"` is accepted as
an alias).

**Why.** To reproduce another program exactly, or to use measured ground
temperatures.

**When to use it.** Only for comparisons or with measured data. EPB
calculations use ISO 13370.

## 8. Heating/cooling power varying hour by hour (`plant`)

**Standard.** ISO 52016-1 computes the energy need with an ideal system with a
constant maximum power (`system_capacities`).

**Library.** With `plant=` (function argument only, and only with the standard
control), after the warm-up the engine calls
`plant.available(theta_ext, theta_room, phi_dhw_w)` every hour, where
`theta_room` is the operative temperature of the previous hour and `phi_dhw_w`
the domestic hot water load (optional, `plant_dhw_w`). The returned object,
with `heating_w` and `cooling_w`, replaces the maximum power of that hour. If
`plant` has `settle(phi_hc_w, theta_op)`, it is called after each hour with the
delivered power. The outputs `plant_heating_capacity_W` and
`plant_cooling_capacity_W` report the available power.

**Why.** A heat pump has a capacity that depends on the outdoor temperature and
may be shared with domestic hot water. With a constant power the calculation
cannot see the hours in which the plant is not enough and the indoor
temperature drops.

**When to use it.** For sizing and comfort checks with a real generator. The
ideal EPB energy need is computed without `plant`.

## 9. Multizone: zones solved together

**Standard.** ISO 52016-1 Annex D.2 couples adjacent zones using the
temperatures of the neighbouring zone at the previous hour.

**Library.** `simulate_envelope_multizone_free_floating` solves **all zones in
the same system of equations** every hour. Internal partitions and air flows
between zones (`interzone_airflows`) are coupled without a one-hour lag.

**Why.** With coupling at the previous hour, strongly coupled zones (large
openings, lightweight partitions) can oscillate from one hour to the next. The
simultaneous solution is stable, and the energy balance between zones closes
exactly within the same hour.

**When to use it.** It is the behaviour of the multizone engine and cannot be
switched off. Results can differ slightly from a literal application of D.2.

## Simplifications compared with the standard

These points apply with the default values too.

- **Fixed orientations.** Solar radiation is computed for 9 orientations:
  horizontal and 8 vertical (N, NE, E, SE, S, SW, W, NW). ISO 52010-1 allows any
  tilt and orientation. In the engine:
  - a surface with a tilt of exactly 90° goes to the vertical orientation
    closest to its azimuth (at most 22.5° off);
  - a surface with a tilt of exactly 0°, or below 45°, is horizontal: a roof
    at 30° receives the radiation of a horizontal surface;
  - a surface with a tilt between 45° and 180° other than 90° (for example a
    roof pitch at 60° or a wall at 85°) **does not use its azimuth**: it is
    treated as a north-facing vertical wall in the single-zone engine and as a
    south-facing one in the multizone engine. For these surfaces, declare a
    tilt of 90° (walls) or 0° (roofs), whichever is the closer approximation.
- **Merged surfaces.** Surfaces with the same type, orientation, boundary and
  zone are merged into one equivalent surface: areas added, U, g and
  coefficients area-weighted, g·(1 − F_fr) preserved for windows. Windows with
  movable shading or an adaptive envelope, with different F_w or different
  angular tables, and surfaces with a different construction class stay
  separate.
- **Shading of diffuse radiation.** Overhangs and fins (Annex F, Method 1)
  shade direct radiation only. Method 2, which refers to ISO/TR 52016-2, is not
  implemented.
- **Radiation transmitted by windows.** The engine uses the total solar energy
  transmittance g (direct transmission plus the absorbed part flowing inwards),
  as ISO 52016-1 does, and does not compute the transmitted radiation alone.

## How to get the plain ISO 52016-1 calculation

Do not set any of options 1–8. In particular:

- `hvac_control_variable` not set (or `"operative"`);
- windows with `solar_transmittance_correction_factor` (or the default 0.90),
  without `solar_transmittance_angular`;
- no `interior_solar_distribution`;
- convection and radiation models `"table"` (default);
- `ground_temperature_model` not set (`"iso13370"`);
- no `plant` argument.

## References

- EN ISO 52016-1:2017, Formulae 25–28, 6.5.13.3, Table 25, Table B.22, Annex D,
  Annex E (Formula E.3), Annex F.
- EN ISO 52010-1:2017 (solar irradiance on inclined surfaces, Perez model).
- EN ISO 13370 (heat transfer via the ground).
- ANSI/ASHRAE Standard 140-2023, Sections 7.2.1.11–7.2.1.13 and Tables 7-12 and
  7-13: the comparison cases that motivated options 1–3. Results and limits in
  [`examples/ashrae140_bestest/README.md`](../examples/ashrae140_bestest/README.md).
