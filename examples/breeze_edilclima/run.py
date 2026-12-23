"""CLI for the local-data BREEZE benchmark. Run with python -m examples.breeze_edilclima.run."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess

from .extract import HERE, database, extract_inputs, hourly_reference, source_file, source_manifest, unpack, write_json
from .mapping import map_building
from .report import generate_report
from .simulate import VARIANTS, simulate
from .weather import compare_climate, load_pvgis


def run(source, output, archive=None, variants=(), extract_only=False, legacy_mass=False):
    if archive:
        unpack(archive, source)
    output.mkdir(parents=True, exist_ok=True)
    model_path = source_file(source, "*Dinamico*.E0001")
    report_path = source_file(source, "*Dinamico*.RTF")
    climate_path = source_file(source, "tmy*.csv")
    with database(model_path) as connection:
        model = extract_inputs(connection, report_path)
        year = int(model["project"]["DataInizioCalcoloOrario"][:4])
        weather, metadata = load_pvgis(climate_path, year)
        weather_audit, weather_metrics = compare_climate(connection, weather, metadata)
    config, provenance = map_building(model, metadata, model_path.name, legacy_mass=legacy_mass)
    write_json(output / "building_description.json", model)
    write_json(output / "pybuildingenergy_input.json", config)
    write_json(output / "weather_metrics.json", weather_metrics)
    provenance.to_csv(output / "input_provenance.csv", index=False, encoding="utf-8-sig")
    weather_audit.to_csv(output / "weather_hourly_audit.csv", float_format="%.8f")
    git_dir = HERE.parents[1]
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=git_dir, text=True).strip()
        engine_revision = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "src"], cwd=git_dir,
                                                  text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = engine_revision = None
    write_json(output / "run_manifest.json", {
        "git_head": revision, "engine_source_revision": engine_revision, "python": platform.python_version(),
        "dependencies": {key: version(key) for key in ("numpy", "pandas", "scipy", "pvlib", "matplotlib", "holidays", "tqdm")},
        "source_files": source_manifest([model_path, report_path, climate_path]), "calendar_year": year,
        "benchmark_sources": source_manifest([HERE / name for name in (
            "extract.py", "mapping.py", "report.py", "report_inputs.json", "run.py", "simulate.py", "weather.py")]),
        "variants": {name: VARIANTS[name] for name in ("baseline", *variants)}, "legacy_mass_mapping": legacy_mass,
    })
    if extract_only:
        print(f"Extracted active zone {model['zone']['ID']} and {len(model['surfaces'])} surfaces into {output}")
        return

    baseline = simulate(weather, config)
    baseline.to_csv(output / "pybuildingenergy_hourly.csv", float_format="%.9f")
    print(f"Independent baseline total: {baseline['Q_H'].sum() / 1000:,.2f} kWh", flush=True)
    # Open the reference cache only after the independent baseline is complete.
    with database(model_path) as connection:
        reference = hourly_reference(connection, model["zone"]["ID"])
    if not reference.index.equals(baseline.index):
        raise ValueError("Reference and simulation timestamps differ")
    reference.to_csv(output / "edilclima_hourly_reference.csv", float_format="%.9f")
    print(f"Edilclima dynamic total: {reference['Carico'].clip(lower=0).sum() / 1000:,.2f} kWh", flush=True)
    alternatives = {}
    for name in variants:
        alternative = simulate(weather, config, name)
        directory = output / "variants" / name
        directory.mkdir(parents=True, exist_ok=True)
        alternative.to_csv(directory / "pybuildingenergy_hourly.csv", float_format="%.9f")
        alternatives[name] = alternative
        print(f"{name}: {alternative['Q_H'].sum() / 1000:,.2f} kWh", flush=True)
    generate_report(output, baseline, reference, config, weather_audit, weather_metrics, alternatives)
    return baseline, reference, config, model, weather_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="supplied ZIP archive to extract")
    parser.add_argument("--source", type=Path, default=HERE / "data" / "source", help="unpacked source directory")
    parser.add_argument("--output", type=Path, default=HERE / "output", help="directory for generated results")
    parser.add_argument("--variant", action="append", default=[], choices=[key for key in VARIANTS if key != "baseline"])
    parser.add_argument("--extract-only", action="store_true", help="write model, provenance and weather audit without simulation")
    parser.add_argument("--legacy-mass-mapping", action="store_true", help="reproduce the original Phase A mass mapping")
    options = parser.parse_args()
    run(options.source, options.output, options.archive, tuple(dict.fromkeys(options.variant)), options.extract_only,
        legacy_mass=options.legacy_mass_mapping)


if __name__ == "__main__":
    main()
