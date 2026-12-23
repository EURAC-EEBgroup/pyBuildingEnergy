# BREEZE WP2 benchmark progress

## Scope and implementation plan

1. Extract the active hourly model from EC700 14.26.16 and cross-check it against its technical report. Record weather alignment and input provenance.
2. Map the active zone to the local pyBuildingEnergy API and run an independent sensible energy-needs baseline with the supplied PVGIS weather.
3. Generate aligned results and reports, then run bounded diagnostics and prepare the technical systems mapping.

## Working state

- Engine source is pyBuildingEnergy 2.5.0 at `7cda1bfbbd7d656939a153f306d300daaf6dc153`. The existing environment imports local `src` with Python 3.14.5, pandas 2.3.2, NumPy 2.3.3, pvlib 0.13.0 and Matplotlib 3.10.6.
- The supplied archive was unpacked into ignored `examples/breeze_edilclima/data/source/`. Original model and weather files remain local. The Git worktree already contained unrelated untracked directories.
- The dynamic database has one report-sized conditioned zone, ID 2. The remaining records include two placeholders and a 5 m² template. The selected zone reports 95.16 m² net floor area, 302.28 m³ net volume, 424.63 m³ gross volume and 322.38 m² envelope area.
- The single-zone ISO 52016 API accepts convective fractions and operative temperature control. The repository's offline BESTEST cases demonstrate how to supply local weather without a network request. Inspect active geometry, profiles and ground boundary before running this route.
- Pending source interpretation, simulation and results. The APE case remains separate from the dynamic hourly comparison.
