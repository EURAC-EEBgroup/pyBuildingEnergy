# BREEZE WP2 | Rome Edilclima benchmark

This example compares EC700 14.26.16 and the local pyBuildingEnergy ISO 52016-1 single-zone solver for the ENEA BREEZE residential archetype. The benchmark starts with the supplied model files and PVGIS TMY. See [PHASE_A2_REPORT.md](PHASE_A2_REPORT.md) for the corrected mass mapping, RC diagnostics and sensitivity results, [BENCHMARK_PROGRESS.md](../../BENCHMARK_PROGRESS.md) for the implementation history, and [ASSUMPTIONS.md](ASSUMPTIONS.md) for the remaining equivalence questions.

## Reproduce the baseline and sensitivities

Run the following PowerShell commands from the repository root with the project dependencies installed in `.venv`. `PYTHONPATH` points to the local engine source. The run uses the supplied archive and requires no network weather lookup.

```powershell
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
$archive = 'C:\path\to\BREEZE_Edilclima_pyBuildingEnergy_benchmark_inputs.zip'
.\.venv\Scripts\python.exe -m examples.breeze_edilclima.run --archive $archive `
  --output examples/breeze_edilclima/output/corrected `
  --variant air_control --variant solar_plus_1h --variant no_shutter_solar `
  --variant native_ground --variant without_internal_mass
.\.venv\Scripts\python.exe -m examples.breeze_edilclima.systems
```

If the source is already under `examples/breeze_edilclima/data/source`, omit `--archive`. `--source` accepts a different unpacked directory with `original/` beneath it. `--extract-only` writes the model, provenance and weather audit without running the solver. Omit the `--variant` arguments for the baseline alone. Use a separate `--output` directory for another run you want to retain.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_breeze_edilclima.py
```

The archive-backed tests automatically use the default source directory when available. They check active zone and envelope totals, correct window fractions, a single ground correction, year-long weather and timestamp alignment, and the reported reference energy. Existing engine tests can be run with the module paths listed in the progress file.

## Reproduce Phase A2

Use the existing original Phase A snapshot under `output/phase_a_original/`. The diagnostics read the saved building, mapped input, reference and weather audit, with one targeted read of the original report and one load of the supplied weather. If the snapshot is missing, create it using the historical mass mapping.

```powershell
.\.venv\Scripts\python.exe -m examples.breeze_edilclima.run --legacy-mass-mapping `
  --output examples/breeze_edilclima/output/phase_a_original
.\.venv\Scripts\python.exe -m examples.breeze_edilclima.phase_a2
.\.venv\Scripts\python.exe -m pytest -q -rx -p no:cacheprovider `
  tests/test_breeze_edilclima.py tests/test_breeze_edilclima_rc.py
```

The Phase A2 numerical outputs are in `output/phase_a2/`. Run `python -m examples.breeze_edilclima.phase_a2_audit` for the audit tables alone. The tests include three strict expected failures for legacy engine issues. `--runxfail` exposes the assertions for use when developing a fix.

## Outputs

The default results directory is `examples/breeze_edilclima/output/`. Source files, derived inputs and full results are held locally in Git-ignored directories.

| File | Content |
| --- | --- |
| `building_description.json` | Active geometry, layer and window properties, schedules and reference settings |
| `pybuildingenergy_input.json` | API input dictionary plus ground, calendar, weather, closure and solver settings |
| `input_provenance.csv` | Source, field, record, unit, transformation, status and limitation |
| `run_manifest.json` | Source SHA-256, Git revision, source revision and dependency versions |
| `weather_hourly_audit.csv`, `weather_metrics.json` | Aligned weather, rounding, hour-shift and irradiance checks |
| `pybuildingenergy_hourly.csv`, `edilclima_hourly_reference.csv`, `hourly_comparison.csv` | Independent output, reference cache, and joined comparison |
| `monthly_comparison.csv`, `annual_comparison.csv`, `temperature_metrics.csv`, `control_checks.json` | Energy and hourly errors, control checks and temperature metrics |
| `heat_balance.csv`, `sensitivity.csv`, `variants/` | Balance terms, changes under individual assumptions and variant time series |
| `REPORT.md`, `plots/` | Numerical results, definitions and graphical comparisons |
| `systems_*_source.json`, `systems_*_mapping.csv`, `systems_primary_accounting.csv` | Active system records and delivered-to-primary accounting checks |

## Workflow

`extract.py` reads original E0001 SQLite databases in memory under `query_only`, and checks the corresponding technical report. The geometry joins zone 2 to its rooms, façades, primary components and apertures. It preserves room and construction identifiers. The gross opaque surfaces are reduced by attached openings, and same-zone surfaces are excluded from the thermal envelope.

`mapping.py` translates the physical description into the single-zone building dictionary. It applies the dynamic technical report’s window frame fractions, opaque U-values, and hourly mass classes and capacities. It expands all seven profile days and models the conventional heating season with a 10.424 kW limit. `weather.py` uses supplied DNI/DHI and the repository’s ISO 52010 transposition on the actual exterior planes, with area-weighted irradiance for the solver’s roof group. `simulate.py` supplies the weather and declared virtual ground boundary through local adapters. The library solves all node equations and controls. The baseline uses 744 hours of December warm-up.

`run.py` loads the hourly reference output after solving the baseline. `report.py` checks timestamp equality and produces the comparisons. `systems.py` follows the active circuit and installation IDs and uses the reported delivered carriers to check the downstream weighting step. See [SYSTEMS.md](SYSTEMS.md) for how to continue that comparison.

For another archetype, supply its own report bindings, select its active zones, and verify database enums and boundary assignments before reusing the thermal mapping. The weather, comparison and reporting components can be reused on the same one-year hourly contract. Multiple conditioned zones, different EC700 schema versions and explicit interzone exchange require their own mapping.
