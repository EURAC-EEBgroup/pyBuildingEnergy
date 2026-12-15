# Daylight and artificial lighting in the multizone engine

The optional model `zone.daylight_lighting` evaluates one reference point: it is not a spatial map and it is not an EN 17037 assessment. It is off by default. Artificial light first covers the difference between the target and the daylight, within the installed power. Its heat replaces the existing lighting gains of the zone: do not configure them twice. Lighting is on only when the occupancy and lighting profiles are both positive.

```python
zone["daylight_lighting"] = {
    "method": "simplified", "target_lux": 300, "design_lux": 400,
    "installed_power_w": 200, "heat_fraction": 0.9, "mode": "continuous",
    "windows": {
        "Window name": {"a_dayl": 0.1, "b_dayl": 0.0, "H_gl_1m": 1.2},
        # For a fixed window add "tau_v": 0.7.
    },
}
```

The method uses 115 lm/W, the simplified ISO 52016-3 formula with user-supplied coefficients, the transmittance of the actual adaptive state and the shading factor. Adding up the contributions of several windows is an approximation and requires coefficients calibrated for the room and for that point. The parameters must refer to the element names after the solver's aggregation. `mode` can be `continuous` or `on_off`; `design_lux` is the artificial light produced at full power at the point and can be lower than the target. The computed artificial light is a linear estimate without minimum dimming, standby or ballast.

The series returned by the solver are `daylight_lux_<zone>`, `electric_lux_<zone>`, `total_lux_<zone>`, `lighting_power_W_<zone>` and `lighting_heat_W_<zone>`. For energy, integrate the power over time. The states are in the fields `adaptive_<window>_*` at the same timestamp.

## External results (for example Radiance)

With `method: "external"`, `illuminance_lux` is a dictionary `{timestamp: lux}` with one value for each solver step, including any warm-up. The values are the actual daylight illuminance at the point, already computed with climate, geometry, shading and **actual states**; `tau_v` is not applied again. Missing or invalid data raise an error. The timestamp format accepts `YYYY-MM-DD HH:MM:SS` or ISO 8601, like the index of the simulation.

The library does not run Radiance: you have to model geometry, surfaces, BSDFs and climate, compute the series for the states and combine them using the window log. Since artificial light changes the thermal gains and can change the following adaptive states, a simple two-pass import does not guarantee consistency: iterate thermal and lighting simulations until the states converge, or set up a co-simulation. For several windows, their combinations and optical interactions must be considered. External results computed with a different calendar, weather or states must not be interpreted as coupled results.
