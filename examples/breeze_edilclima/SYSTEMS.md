# Phase B | Heating and domestic hot water

## Active configuration

The rooms in conditioned zone 2 reference heating circuit 12, hydronic plant 27 and included superplant 21. The zone's DHW link also points to superplant 21. The active gas boiler is generator 53 in the dynamic database. The importer follows these links and checks the `Unused` and plant backup flags, which exclude the heat-pump and boiler variants left in the model.

| Stage | EC700 input and report evidence | pyBuildingEnergy mapping and remaining input |
| --- | --- | --- |
| Emission | Radiators on uninsulated external walls, 10.424 kW terminal rating, 65 °C design supply, emission efficiency 92.33%, no reported terminal electric auxiliary | `EmissionSystemCalculator` implements EN 15316-2 and optionally ISO 52031. Map nominal capacity and emitter type. Confirm the equivalent-temperature increments and embedded losses used for a comparable run. |
| Control | Single-zone on/off, 93.0% regulatory control efficiency, 7 days/week | Use an explicit control increment in the chosen emission method after confirmation. The Phase A setpoint and useful need already include hourly room control. Avoid applying the same control effect twice. |
| Heating distribution | Simplified monthly method, 96.5% efficiency, floor-embedded monotube network, direct circuit and variable supply temperature | `DistributionSystemCalculator` implements EN 15316-3 and optional ISO 52032-1. Confirm pipe dimensions, insulation, location, pump duty and the operative supply/return curve. The scalar EC700 efficiencies can serve as stage reference checks. |
| Generation | Conventional modulating Beretta CIAO 24 CSI gas boiler. Fuel input 26 kW nominal, 11.2 kW minimum. Useful output 24.21 kW. Test efficiencies 93.1% nominal and 92.4% intermediate. | `BoilerGeneratorCalculator` implements EN 15316-4-1. Map test efficiencies, useful rating and temperature basis. Confirm how the measured flue/jacket/standby losses, minimum-load cycling and DHW duty translate to that method. |
| DHW | Combined boiler supplies DHW at 40 °C with inlet water 16.69 °C. Both reports print 138 L/day and about 1,366 kWh of annual useful DHW. The dynamic zone DB stores approximately 152.67 L/day before an apparent 0.9 factor. The analytical and simplified distribution flags differ by record scope. | Verify use of the factor and draw-profile selection. Map monthly useful DHW to a normalized draw time series only when the profile's activity and hours are known. `DHW.py` and `dhw_profiles.py` cover demand. `DistributionSystemCalculator` covers DHW distribution. |
| Storage and recirculation | Configuration has stored default temperatures, but the active plant recirculation flag is off and no active storage volume was established | Add `StorageSystemCalculator` (EN 15316-5) only when confirmed by the active boundaries. Confirm whether the instantaneous DHW heat exchanger has separately modelled recovery/loss terms. |
| Auxiliary electricity | Boiler burner 40 W rated and 24 W at minimum. Circulation pump 152 W rated in the analytical boiler record. The report lists 283 kWh space-heating and 11 kWh DHW generation auxiliaries in the dynamic case. | Preserve auxiliary powers and recovery factors, and compare integrated duty by stage. Keep gas and grid electricity as separate energy carriers. |
| Delivered, primary and CO₂ | Gas lower heating value 9.94 kWh/Nm³. Gas factors 1.05 non-renewable, 0 renewable, 0.21 kg CO₂/kWh. Grid factors 1.95 non-renewable, 0.47 renewable, 0.46 kg CO₂/kWh from project settings. | `PrimaryEnergyAccountingCalculator` uses these explicit factors. The comparison boundary includes heating and DHW only, with gas measured on a lower heating value basis. |

## Executed weighting-only comparison

The annual delivered carriers reported by EC700 were fed into the library accounting module. Gas consumption was converted from normal cubic metres to lower-heating-value kWh. This isolates weighting downstream of boilers and auxiliaries. The underlying reports show monthly system stage results even for the dynamic case. The generator calculation time step still needs confirmation.

| Case | Gas (Nm³) | Electricity (kWh) | EC700 primary (kWh) | Recomputed primary (kWh) | Difference (kWh) | CO₂ deviation (kg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dynamic | 1,966 | 294 | 21,226 | 21,230.62 | +4.62 | +1.07 |
| APE | 2,083 | 312 | 22,497 | 22,495.31 | −1.69 | −0.43 |

Differences are within the approximately 6.93 kWh primary and 2.27 kg CO₂ rounding envelopes implied by the carrier quantities and report totals printed as integers. Dynamic reported specific primary energy is 221.61 non-renewable, 1.45 renewable and 223.06 total kWh/m². APE values are 234.88, 1.54 and 236.42 kWh/m², respectively.

## Continue from the current state

1. Obtain the unrounded monthly stage balances and the activity/parameter confirmations in the assumptions register. Freeze equivalent service and metering boundaries, pipe and reset parameters, boiler test basis and DHW draw data.
2. Isolate the systems comparison by supplying the dynamic EC700 useful heating series and confirmed DHW demand to the downstream modules. Aggregate output at both monthly and annual resolution and compare emission/control, network losses, load and temperatures at generator boundaries, auxiliary electricity, useful boiler output and fuel input. Check simultaneous space heat/DHW allocation before computing totals.
3. Keep the system configuration fixed and repeat with the independently calculated baseline heating needs in `pybuildingenergy_hourly.csv`. Report the effect of envelope demand separately from subsystem and weighting differences.

The annual weighting step is reproducible with `python -m examples.breeze_edilclima.systems`. `systems_dynamic_source.json` and `systems_APE_source.json` retain the active input records. The mapping CSVs record directly supported values and information still required for the two full downstream runs.
