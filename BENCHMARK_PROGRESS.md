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
- Source extraction and mapping are runnable in `examples/breeze_edilclima/extract.py`, `mapping.py`, and `weather.py`. They select active records via zone → room → façade → parent → opening joins, retain source construction and profile records, and generate provenance alongside the mapped model. The selected surfaces sum to 322.38 m² including 15.58 m² of openings. Roof planes sum to 58.34 m² and the modelled slab to 62.69 m².
- The dynamic RTF corroborates 1 November–15 April heating, 20 °C, no cooling and 0.20 h⁻¹ of natural ventilation. The hourly conditions table records 10,424 W of heating capacity, 0.4 heating/internal convective fractions, 0.1 solar convective fraction and 10,000 J/(m² K) of zone air/furniture capacity. The seven operational profile days were extracted numerically.
- Report U-values were mapped explicitly because the stored `Uenergia` fields differ for wall/slab and are zero for the ventilated roof. The slab mapping keeps construction and ground-equivalent U distinct. It derives a 0.72859 m² K/W virtual resistance and uses the stored 16.69167 °C scalar ground temperature as a proxy pending EC700 confirmation. Same-zone RC faces are represented by lumped mass. Explicit thermal bridges are zero.
- Full-year weather audit found exact agreement for `RDIR = G(h) − Gd(h)`, `RDIF = Gd(h)` and reconstructed global horizontal. Temperature MAE is 0.02474 °C at zero shift versus at least 0.656 °C at ±1 h. The PVGIS 0.1722 h offset is used only for sun position. The solar and shading interpretations require checking against the first run.
- Next run the first independent sensible baseline with the mapped model and write aligned comparisons. Keep APE reference results separate.
