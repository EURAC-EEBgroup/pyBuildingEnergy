# BREEZE WP2 | Rome Edilclima benchmark

This example compares EC700 14.26.16 and the pyBuildingEnergy ISO 52016-1 single-zone solver for the ENEA BREEZE residential archetype. The input archive includes the supplied model and PVGIS TMY. See [Phase A3](PHASE_A3_REPORT.md) for engine verification, [Phase A2](PHASE_A2_REPORT.md) for the mass mapping and sensitivities, and the [benchmark progress log](../../BENCHMARK_PROGRESS.md) for the implementation history.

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

Use revision `ce30fce` for the historical engine and tests. The Phase A2 diagnostics read the original Phase A artifacts under `output/phase_a_original/`. If that snapshot is missing, first generate it with the historical mass mapping. Run the following in a checkout of `ce30fce` with the supplied data and dependencies available.

```powershell
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m examples.breeze_edilclima.run --legacy-mass-mapping `
  --output examples/breeze_edilclima/output/phase_a_original
.\.venv\Scripts\python.exe -m examples.breeze_edilclima.phase_a2
.\.venv\Scripts\python.exe -m pytest -q -rx -p no:cacheprovider `
  tests/test_breeze_edilclima.py tests/test_breeze_edilclima_rc.py
```

The Phase A2 outputs are in `output/phase_a2/`. Use `--output` to preserve an existing run. Run `python -m examples.breeze_edilclima.phase_a2_audit` for the audit tables alone. At `ce30fce` the three legacy regression tests are strict expected failures. The Phase A3 tests exercise the corrected behavior.

## Reproduce Phase A3

The runner reads the preserved Phase A and A2 artifacts plus the unpacked PVGIS file and writes to a separate directory. Run from the Phase A3 branch root. Use a fresh directory under the ignored `data/` path when exporting each isolated engine. The compatibility follow-up `07eea31` shares soil-conductivity input resolution through the existing method calls.

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$data = 'examples/breeze_edilclima/data'
$output = 'examples/breeze_edilclima/output/phase_a3'
function Export-Engine($name, $revision, $patchRevision) {
    $folder = "$data/$name"
    New-Item -ItemType Directory -Path $folder -ErrorAction Stop | Out-Null
    git archive --format=zip --output="$folder/engine.zip" $revision src
    if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
    tar -xf "$folder/engine.zip" -C $folder
    if ($LASTEXITCODE -ne 0) { throw 'tar failed' }
    if ($patchRevision) {
        git diff --binary --output="$folder/engine.patch" "$patchRevision^" $patchRevision -- src
        if ($LASTEXITCODE -ne 0) { throw 'git diff failed' }
        git apply --directory=$folder "$folder/engine.patch"
        if ($LASTEXITCODE -ne 0) { throw 'git apply failed' }
    }
    $env:PYTHONPATH = "$folder/src"
}
Export-Engine reproduce_a3_shutter 7981859
& $python -m examples.breeze_edilclima.phase_a3 shutter_only --engine-revision 7981859
Export-Engine reproduce_a3_storage ce30fce 955ef7e
& $python -m examples.breeze_edilclima.phase_a3 storage_only --engine-revision 'ce30fce + 955ef7e engine diff'
Export-Engine reproduce_a3_a2 ce30fce
& $python -m examples.breeze_edilclima.phase_a3 ground_only --engine-revision ce30fce --output "$output/a2_native_replay"
$native = "$output/a2_native_replay/ground_only"
Export-Engine reproduce_a3_ground ce30fce 14ee25b
& $python -m examples.breeze_edilclima.phase_a3 ground_only --engine-revision 'ce30fce + 14ee25b engine diff' --native-reference $native
$env:PYTHONPATH = 'src'
& $python -m examples.breeze_edilclima.phase_a3 combined
& $python -m examples.breeze_edilclima.phase_a3 combined_native --native-reference $native
```

Each case writes a manifest, annual and monthly heating comparisons, matched hourly series, common-hour temperature metrics and the traced node balances. Use `--output` to retain additional runs. The native reference replay adds temperatures for the historical native ground case after checking its heating series against the saved Phase A2 results.

Run the relevant regression groups from the same branch. The broad HVAC group includes live weather tests. For a historical comparison of those tests, pre-import the archived engine before pytest collection. The test package ordinarily puts the worktree engine first.

```powershell
$envelope = '^test_(breeze_edilclima|iso52016|ashrae140|adaptive_envelope_52016_3|adaptive_lighting_52016_3|window_)'
$systems = '^test_(multizone|ventilation|ahu_|cooling_chain|general\.py|unconditioned_zone|adjacent_unheated_zone|composer_boiler_integration|areal_capacity_order|emission_capacity_15316_2)'
$files = rg --files tests | Sort-Object
foreach ($group in @($envelope, $systems)) {
    $selected = $files | Where-Object { (Split-Path -Leaf $_) -match $group }
    & $python -m pytest -q -p no:cacheprovider $selected
}
```

```powershell
Export-Engine reproduce_a3_pre_tests ce30fce
$failed = @(rg '^FAILED' "$output/tests-coupled-final.log" | ForEach-Object { ($_ -split ' ')[1] })
& $python -c 'import sys, pytest; from pybuildingenergy.source import utils; print(utils.__file__, flush=True); sys.exit(pytest.main(sys.argv[1:]))' -q $failed
```

The same archived engine can reproduce the adaptive-blind diagnosis. Run this with `PYTHONPATH` still pointing at the archived engine and again with `PYTHONPATH=src`.

```powershell
@'
from functools import partial
from unittest.mock import patch
from pybuildingenergy.source import utils
from examples.breeze_edilclima.phase_a2_rc import RCTrace
from tests.test_adaptive_envelope_52016_3_engine import EXTENDED, _adaptive, _run

probe = RCTrace()
with patch.object(utils, "tqdm", new=partial(utils.tqdm, disable=True)), probe.capture():
    result = _run(_adaptive(EXTENDED))
trace, *_ = probe.frames()
print(utils.__file__)
print(result[["Q_H", "Q_C"]].sum() / 1000)
print(trace.loc[result.index, ["whole_network_residual_W", "max_link_conductance_asymmetry_W_K"]].abs().max())
'@ | & $python -
```

## Explicit same-zone internal elements

The hourly single-zone building dictionary accepts a top-level `same_zone_internal_elements` mapping alongside `building`, `building_parameters` and `building_surface`. The library defaults to `legacy_lumped`. Select `explicit_midplane` to resolve verified paired opaque patches in the standard or causal AHU path. Keep each occurrence separate from its reusable construction type.

The following example adds two 2 m² room faces and one 2 m² physical wall:

```json
{
  "same_zone_internal_elements": {
    "mode": "explicit_midplane",
    "zone_id": "zone1",
    "air_furniture_capacity_basis": "excludes_explicit_assemblies",
    "assemblies": [{
      "id": "wall-17",
      "construction_id": "solid-150",
      "source": "Paired net patch from room geometry",
      "zone_id": "zone1",
      "area_m2": 2.0,
      "capacity_basis": "layer_derived",
      "cut": {"rule": "depth", "depth_from_a_m": 0.075, "source": "Symmetric stack"},
      "layers_a_to_b": [{
        "thickness_m": 0.15,
        "conductivity_W_mK": 0.5,
        "density_kg_m3": 1200,
        "specific_heat_J_kgK": 800
      }],
      "faces": {
        "a": {
          "id": "wall-17-a",
          "area_m2": 2.0,
          "orientation": {"tilt": 90, "azimuth": 0},
          "heat_flow_direction": "horizontal",
          "construction_class": "class_d",
          "class_source": "Uniform uninsulated solid"
        },
        "b": {
          "id": "wall-17-b",
          "area_m2": 2.0,
          "orientation": {"tilt": 90, "azimuth": 180},
          "heat_flow_direction": "horizontal",
          "construction_class": "class_d",
          "class_source": "Uniform uninsulated solid"
        }
      }
    }]
  }
}
```

- Each physical patch must have exactly two faces, with unique IDs and matching net areas. Resolve openings and overlapping one-to-many pairs in the supplied geometry first. Use `heat_flow_direction` of `horizontal`, `upwards` or `downwards` for the room film. Optional face fields `source_id` and `room_id` carry input provenance.
- If a face replaces an existing lump, use `replaces_legacy_surface` with that surface's unique `name`. The full net area must match. Subdivide a legacy surface before mapping multiple replacement patches. Supply fresh full construction properties and ensure the `c_int_per_A_us` air/furniture factor excludes those assemblies. Unreferenced legacy lumps remain in the air budget.
- For a layered stack, supply properties in SI units and order from a to b. Choose a documented `depth` or use `mass_median` to cut at half cumulative dry mass. The latter is a modelling convention. For `class_based` capacity, provide `capacity_source`, `full_capacity_J_m2K` and `capacity_J_m2K` on each face. Use local construction classes for the cut-to-room portions. With no layers, the `class_based` route requires `cut.rule = "supplied_split"`, `full_resistance_m2K_W` and `resistance_m2K_W` per face. The ledger reports the model capacity and, where available, the layer-derived capacity.
- The option supports solid opaque branches with the five-node ISO conductance and capacity distribution. It requires a common nonnegative room longwave coefficient on all active faces. The defaults use 5.13 W/(m² K). Optional per-face film overrides use the existing internal coefficient field names. Custom `interior_solar_distribution` and multizone dispatch are unsupported.
- In explicit mode, hourly results include `Q_same_zone_internal_storage_W` and `Q_same_zone_internal_max_balance_residual_W`. The calculation exposes the assembly ledger, removed lumps, face-to-row mapping and radiant area in `hourly.attrs["same_zone_internal_elements"]`. Save these attributes separately when exporting to CSV.

Run the local synthetic reference cases with `python -m pytest tests/test_iso52016_same_zone_internal.py`. The [A4b report](PHASE_A4_REPORT.md) records the verified methods and Rome pairing gaps.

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
