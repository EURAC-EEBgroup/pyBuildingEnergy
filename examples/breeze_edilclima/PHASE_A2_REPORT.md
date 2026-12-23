# BREEZE Rome benchmark | Phase A2

The dynamic report confirmed three opaque mass mappings that needed correction. Applying the reported classes and capacities gives **15,146.57 kWh** of annual heating, **2,172.25 kWh (+16.74%)** above EC700’s **12,974.32 kWh**. The preserved Phase A result is **15,104.37 kWh (+16.42%)**. The corrections increase the hourly RMSE from **587.04 W** to **761.71 W**. This phase also identified an asymmetric door conductance in the solver and an area conversion error in its storage reporting.

## 1. Construction audit and mapping corrections

| Construction | Report hourly class and capacity (kJ/m² K) | DB class code / `Km` | Original input class and capacity (kJ/m² K) | Layer R (m² K/W) | Report / DB `Uenergia` (W/m² K) | Original RC material R (m² K/W) |
| --- | --- | --- | --- | ---: | --- | ---: |
| M1 external wall | IE / 412.00 | 2 / 388.00 | D / 388.00 | 0.58806 | 1.278 / 1.34150 | 0.60999 |
| S1 ventilated roof | I / 351.84 | 3 / 0.00 | D / 318.24 | 0.32934 | 1.889 / 0.00000 | 0.38924 |
| P1 ground slab | E / 485.50 | 1 / 427.86 | I / 427.86 | 0.61497 | 1.212 / 0.95836 | 0.61356 |
| S2 intermediate floor, ceiling side | E / 539.50 | 1 / 539.50 | D / 269.75 | 0.50019 | 1.428 / 1.42818 | Lumped |
| P2 intermediate floor, floor side | I / 539.50 | 0 / 539.50 | D / 269.75 | 0.50019 | 1.190 / 1.19020 | Lumped |
| M2 partition | D / 72.08 | 3 / 72.08 | D / 36.04 | 0.25000 | 1.961 / 1.96078 | Lumped |

P1 class I came from interpreting database code `1` as class I. Both P1 and S2 pair code `1` with report class E. The other saved records run from code `0` for P2/I to `2` for M1/IE and `3` for M2/D. The roof’s code `3` appears beside a zero cached `Km` and differs from the explicit hourly report. The solver already supports ground class E and puts its construction capacity at node 3 as specified in ISO 52016-1 equation 50b. The benchmark now reads all six class and capacity declarations from the report. The existing lumped model still assigns half the full capacity to each same-zone face. The class for a lumped face is retained as provenance because that face has no explicit RC nodes.

Each solid layer resistance was calculated as thickness divided by conductivity. The report U-values reconcile with the layer sums and source films to their printed precision. M1 uses approximately 0.130 and 0.06442 m² K/W. Five S1 layers inside the strongly ventilated cavity give 0.32934 m² K/W. The 0.10 inner and 0.10 still-air outer films give 1.88913 W/(m² K), while using the printed generic outer film of 0.06442 would give about 2.025 W/(m² K). The tile contributes 33.60 kJ/(m² K) to the explicit hourly mass declaration. Its resistance is outside the effective roof series. [ISO 6946:2017, §6.9.4](https://previewnorm.com/iso/ISO%206946-2017%20PDF.pdf#page=22)

The legacy network subtracts its actual film resistances from the whole U before building links. Its inside `h_ci` is 5.0 for the upwards roof, 2.5 for vertical surfaces and 0.7 W/(m² K) for downward slab heat flow. `h_ri` is 5.13 on all modelled inside faces, with outdoor `h_ce = 20` and `h_re = 4.14`. This gives wall and roof `R_si` of 0.13106 and 0.09872 and outdoor `R_se` of 0.04143 m² K/W. The whole U is preserved. The implied material resistance is 0.02193 higher for M1 and 0.05989 higher for S1 than the layer sum. The window and door input U of 4.0 gives 0.07751 m² K/W of open-state core resistance. P1’s implied slab-only R differs from the layer sum by 0.00141 m² K/W. The slab network includes a separate fixed soil layer and virtual R. Its complete series reproduces 0.567 W/(m² K) with one ground correction. Active EC700 hourly surface coefficients remain unavailable, so the baseline retains the declared report U convention. The material-resistance sensitivity uses the M1/S1 layer values with the library films.

[Construction audit](output/phase_a2/construction_audit.csv) · [Layer audit](output/phase_a2/layer_audit.csv) · [Ground resistance audit](output/phase_a2/ground_resistance_audit.csv) · [Corrected solver input](output/phase_a2/corrected_pybuildingenergy_input.json)

## 2. Common heating hours and radiant response

The same **3,407 hours** were used for all three cases. EC700, the original pyBuildingEnergy run and the corrected run each supply more than 0.0001 W and stay at least 0.0001 W below the common 10,424 W cap. pyBuildingEnergy air and radiant temperatures come from the selected RC solution, with the radiant temperature calculated directly from interior node temperatures and face areas. EC700 operative temperature is calculated from its cached air and radiant temperatures.

| Common-hour mean | EC700 | Original | Corrected |
| --- | ---: | ---: | ---: |
| Air temperature (°C) | 20.361 | 20.839 | 20.854 |
| Mean radiant temperature (°C) | 19.639 | 19.161 | 19.146 |
| Operative temperature (°C) | 20.000 | 20.000 | 20.000 |
| Air minus mean radiant (K) | 0.722 | 1.679 | 1.708 |
| Heating load (W) | 3,749.3 | 4,223.7 | 4,327.8 |
| Outdoor temperature (°C) | 9.263 | 9.257 | 9.257 |
| Window solar gain (W) | 304.1 | 236.6 | 236.6 |

Maximum operative setpoint error was below 1e-10 K in both engines on these hours. The zone balance sends 40% of heating, 40% of internal gains and 10% of window solar gains into air. The remainder is spread over explicit inside faces in proportion to area. The reported RC equations also use those areas for the mean radiant temperature. The explicit radiant area is 322.38 m² and the air/lumped capacity is 40.94 MJ/K. In the baseline, 347.36 m² of same-zone faces contribute capacity to that air node and are absent from the area-weighted surface exchange. The separate insulated-midplane sensitivity includes those faces according to the form of ISO 52016-1 §6.5.6.3.6. It changes both the surface participation and the location of storage. The individual contribution of either effect is unresolved.

The control, zone-air, and node balances are in `utils.py` at the setpoint load interpolation around lines 3695 and 9940–9999, the gain and air-node equations around 9645–9726, and the surface balances around 9732–9909. The radiant and operative calculations implement the definitions in ISO 52016-1 §6.5.5.3, equations 35–36. The ISO defaults were checked against the repository copy. The Italian National Annex establishes national input and method choices. The active EC700 choices, including the edition and erratum used, still require confirmation. [UNI National Annex](https://conto.uni.com/uni-en-iso-52016-1-2018-na) · [UNI erratum](https://store.uni.com/ec-1-2026-uni-en-iso-52016-1-2018-na-2025)

[Common hours](output/phase_a2/common_hours.csv) · [Common-hour metrics](output/phase_a2/common_hour_metrics.csv) · [Corrected node temperatures](output/phase_a2/corrected_node_temperatures.csv) · [Node index and capacity](output/phase_a2/corrected_node_index.csv)

## 3. RC energy balance and reference boundaries

The benchmark probe captures the actual matrix right-hand side and selected state. It then independently replays heat flows in watts on the zone air and every surface node, including area-scaled fabric storage. Both pyBuildingEnergy runs have a maximum absolute assembled equation residual of **2e-10 W** and zone-air residual of **1e-10 W** at the CSV precision. The physically reciprocal replay also closes to **2e-10 W** when the door is open. The maximum corrected closed-door residual is **166.10 W**, present in **4,380** hours. Its signed annual integral is **316.98 kWh**. This is a closure residual. The heating effect of a corrected link requires a separate solver run.

- **Shutter link.** The dynamic-U branch around `utils.py:9858–9890` sets the outside face’s conductance using closed U while the inside equation continues to use the original conductance from `h_pli_eli`. The difference is 20.30 W/K for the 1.98 m² door. The replay uses the same conductance on both sides and its residual is fully explained by the asymmetric link. Compute each transparent element’s state-dependent link once per timestep and reuse it for both adjacent rows. Preserve static glazing and open-state behaviour in the regression case.
- **Storage output.** `utils.py:9273–9281` assigns J/(m² K) directly to the vector used in the W storage sum around 10023–10029. The RC solve itself uses per-area surface equations. Applying area when aggregating storage changes the corrected case’s storage output by **11.16 kW MAE** and **38.53 kW maximum**. Use `C_state[node] = area * kappa_pli_eli[node, element]` for surface nodes in the output calculation. Keep air capacity in J/K. Check the causal AHU path for the same reporting code before applying a general fix.
- **Ground helper.** The fixed 5.3 m² K/W assumption makes `Temp_calculation_of_ground` insensitive to the slab R input. The synthetic ground test changes the slab U while holding geometry and weather fixed. A future correction should accept or derive material-only resistance, apply the films and soil once, and verify that the virtual layer and the actual RC series reproduce the same steady U. See §4.

| Term | pyBuildingEnergy boundary or reference evidence |
| --- | --- |
| `Qtr_op`, `Qtr_fin` | `Q_tr_opaque` and `Q_tr_window` are inside-face heat inflows to the assembly. They include air convection, mean-radiant exchange and allocated radiant gains at the inside node. Their exterior flux differs because of storage and exterior solar/longwave. EC700’s cache does not identify a face or confirm whether `Qtr_op` includes the slab. The annual and monthly totals cannot be used for a closed attribution. |
| `Qtr_pt` | Both explicit bridge terms are zero. The library uses the zone air-to-outdoor temperature difference for this term. |
| `Qve` | Sensible ventilation out of the air node. EC700 `Qve/(T_air − T_out)` is 20.34054 W/K away from small temperature differences, matching the library conductance. |
| `Qint` | Zone sensible gains before the convective and radiant split. The two distributions of total hourly gain agree within 0.00002 W. |
| `Qsol_w` | Window solar gain into the zone in the library, before the gain split. EC700’s corresponding term is plausible at this boundary, with angular and shading definitions unresolved. |
| `Qsol_op` | Library opaque solar is absorbed at the **outside** node. EC700 has seven values above 50,000, including `512,850` on 11 May at 05:00 when supplied GHI is 140 W/m² and DNI 263 W/m². The same hour has `Qtr_op = −184,711` and independent outside solar absorption of 19.24 kW. The largest winter anomalies also coincide with zero EC700 heating at those hours. Ask for units, plane irradiance and cache diagnostics before interpreting this as a flux or a reference solver fault. |
| `Qh_r` | EC700 meaning and node remain unverified. Library exterior longwave is a separate outside-node flux. A defensible pairing requires the EC700 field definition. |
| Ground and storage | `Q_ground` is at the slab’s **inside** node and differs from `virtual_ground_into_W` behind the fixed and virtual layers. Use the replay’s `physical_storage_W` for the whole *pyBuildingEnergy* network. The EC700 cache does not identify a comparable storage term. |

[Original energy balance](output/phase_a2/original_energy_balance.csv) · [Corrected energy balance](output/phase_a2/corrected_energy_balance.csv) · [Per-node residuals](output/phase_a2/corrected_node_residuals.csv) · [EC700 opaque solar outliers](output/phase_a2/reference_high_opaque_solar_hours.csv)

## 4. Ground and exterior longwave

The 5.3 m² K/W value was an older fallback for a missing building floor-resistance field. Commit `ebb216ce` made it unconditional in the current helper. Repository history gives no physical derivation for that value. ISO 13370 uses a construction-dependent slab resistance, including relevant floor covering and insulation, in the equivalent thickness. The report layer sum is 0.61497 m² K/W, about one ninth of the hardcoded value. With the report’s 62.00 m², 32 m perimeter, 0.265 m wall and 2 W/(m K) soil, the calculation gives **0.56661 W/(m² K)**. The actual 62.69 m² active surface gives **0.56390 W/(m² K)** under the same geometry model. The native helper’s intermediate U is **0.15704 W/(m² K)**, while the independent slab conductances make its assembled series **0.59422 W/(m² K)**. The inconsistency also changes the virtual temperature calculation. Keep the report-based 0.567 W/(m² K) and stored 16.69167 °C boundary proxy until EC700 confirms the active seasonal boundary. [ISO 13370:2017, §7.1](https://previewnorm.com/iso/ISO%2013370-2017%20PDF.pdf#page=22)

The baseline implements the fixed-sky-deficit form in ISO 52016-1 §6.5.13.3, equation 70, with 11 K. The PVGIS sensitivity computes sky temperature from supplied horizontal longwave irradiance as `(IR/σ)^(1/4)`, on the kelvin scale. This implies a mean air-to-sky deficit of 13.46 K and a range of 0.28–27.56 K. The code uses the dynamic linearized radiation branch with sky view `(1 + cos β)/2` and complementary ground view at outdoor air temperature. That branch replaces the fixed-deficit term. The sensitivity therefore tests the physical longwave formulation as a unit, including its variable radiative coefficient.

## 5. Sensitivities

All cases retain the 20 °C operative control and original weather. The first three mass rows compare with Phase A. The five further diagnostics and the insulated-face case compare with the corrected reference. The convection-only case is a limiting test of radiant allocation. EC700 specifies a convective fraction of 0.4.

| Case | Annual heating (kWh) | Change versus stated comparison (kWh) | Difference versus EC700 (%) | Hourly RMSE (W) |
| --- | ---: | ---: | ---: | ---: |
| Original Phase A | 15,104.37 | 0.00 | +16.42 | 587.04 |
| Report classes only | 15,152.00 | +47.63 | +16.78 | 791.06 |
| Report capacities only | 15,105.29 | +0.92 | +16.42 | 598.10 |
| Corrected classes and capacities | 15,146.57 | +42.20 | +16.74 | 761.71 |
| Material R with Table 25 films | 16,056.96 | +910.39 | +23.76 | 885.12 |
| TARP interior convection | 14,280.73 | −865.84 | +10.07 | 676.84 |
| Fully convective heating limit | 13,051.60 | −2,094.98 | +0.60 | 662.22 |
| Native ground boundary | 15,836.73 | +690.16 | +22.06 | 837.29 |
| PVGIS dynamic longwave | 15,803.53 | +656.96 | +21.81 | 851.20 |
| Explicit same-zone faces | 14,238.70 | −907.87 | +9.75 | 488.27 |

The corrected monthly excess ranges from 211.97 kWh in April to 430.21 kWh in February. Both models have no heating May–October. The corrected run’s largest hourly residual is 9.34 kW at 11:00 on 1 November. Investigate the switch-on response separately from steady heating. Monthly results include the same normalizations and zero-reference conventions as Phase A.

[Annual and monthly metrics](output/phase_a2/sensitivity_metrics.csv) · [Hourly cases and residuals](output/phase_a2/sensitivity_hourly.csv) · [Phase A2 manifest](output/phase_a2/phase_a2_manifest.json)

## Ranked discrepancy register

1. **Plausible cause — inside-face participation and convective/radiant response.** The control equations and setpoint are verified. Explicit internal faces and TARP independently reduce annual heating by roughly 900 kWh. Confirm which room faces participate in EC700’s mean radiant temperature and how it treats the partition midplane, furniture capacity and heat delivery.
2. **Unresolved equivalent inputs — film resistance, exterior longwave and ground.** The isolated sensitivities move annual demand by 657–910 kWh. Some increase the discrepancy. The verified report U and source layer R do not determine EC700’s active hourly film and exterior boundary split.
3. **Confirmed mapping errors — hourly mass classes and capacities.** They account for a +42.20 kWh change and materially change hourly load timing. The corrected input is the default benchmark mapping.
4. **Confirmed engine issues — asymmetric movable-window link and storage aggregation.** The first creates a real physical imbalance in the legacy solve. The second affects reported balance terms. The native ground helper is a separate confirmed input-dependence issue and belongs to the ground formulation. The proposed corrections and isolated tests are available for a core change in a separate phase.
5. **Unresolved reference outputs — dawn solar anomalies, transmission convention and season start.** Preserve the cache for comparison. Attribute solar and opaque balance differences only after the receiving nodes, units, irradiances and initialisation are established.

## Questions for ENEA

- Which inner faces, areas and node temperatures contribute to the zone radiant temperature? Are same-zone walls and floors represented with insulated midplanes, and how are their capacities and radiant heating allocated?
- Can you export the active hourly exterior/interior surface coefficients and resistances for M1, S1 and P1, the selected Italian Annex options and the ground virtual resistance, temperature and soil capacity?
- What are the units, sign, reference node and storage/ground inclusion for `Qtr_op`, `Qtr_fin`, `Qh_r` and `Qsol_op`? Can you provide the plane irradiances and per-element terms around 11 May 05:00 and 24 February 07:00?
- What starting states and warm-up period were used, and were the 1 November operative-temperature control or capacity settings changed during start-up?
