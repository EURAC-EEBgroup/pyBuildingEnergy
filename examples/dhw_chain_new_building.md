# DHW flow in `new_building.py`

This document describes the DHW flow introduced in `new_building.py`.

## Calculation sequence

1. The annual hourly domestic hot water need is computed with `DHW.py` to EN 12831-3.
2. If the user enables storage, the profile first goes through the storage calculation to EN 15316-5.
3. The load then goes through distribution to EN 15316-3.
4. The final result of distribution is the demand on the DHW generator.

## Single generator or separate generator

`INPUT_SYSTEM_HVAC` has the parameter:

- `same_generator_for_heating_and_dhw`

### If `True`

Heating and DHW are supplied by the same generator.
In this case the DHW calculation does not need a separate generator:

- the heating need is already computed by the main HVAC branch;
- the DHW need is computed with `DHW.py`;
- the DHW value after storage/distribution is added to the heating need to give the total generator load.

### If `False`

Heating and DHW are supplied by separate generators.
In this case the user must define the DHW generator parameters in:

- `dhw_generator_config`

In the separate branch the script does not add DHW to the heating load: the DHW need stays a separate demand on its generator.

## Optional storage

The parameter:

- `dhw_storage_enabled`

turns the EN 15316-5 step on or off.

### If `True`

- the hourly DHW need goes through the storage;
- the storage returns:
  - storage losses
  - auxiliaries
  - energy on the generator side of the storage
- the generator-side value of the storage is then passed to distribution.

### If `False`

- the DHW need goes directly to distribution;
- no storage losses are computed.

## Output files

The flow writes:

- `hvac_stage_results.csv`
- `dhw_storage_15316_5_hourly_results.csv` if storage is enabled
- `dhw_storage_15316_5_summary.csv` if storage is enabled
- `dhw_distribution_15316_3_hourly_results.csv`
- `dhw_distribution_15316_3_summary.csv`

## Main parameters

- `same_generator_for_heating_and_dhw`
- `dhw_storage_enabled`
- `dhw_storage_config`
- `dhw_generator_config`
- `distribution_15316_3_config.dhw`
