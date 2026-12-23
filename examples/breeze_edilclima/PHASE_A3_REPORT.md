# BREEZE Rome benchmark | Phase A3 engine verification

The corrected engine with the preserved ground proxy uses **14,977.47 kWh/year** of useful heating, 169.10 kWh below the corrected Phase A2 input and 2,003.15 kWh (15.44%) above EC700. The maximum hourly physical energy balance residual is **2.00 × 10⁻¹⁰ W**. The ground-only run verifies the native slab correction independently. It uses 12.51 kWh less than the historical native ground case.

The dedicated branch `benchmark/breeze-phase-a3` starts at `ce30fce`. The EC700 reference (**12,974.32 kWh**), original Phase A (**15,104.37 kWh**), corrected Phase A2 (**15,146.57 kWh**) and their sensitivity outputs are preserved. All A3 runs use the same Phase A2 mapping, weather, warm-up, profiles, heating setpoint and capacity. The native cases use the same engine ground option as the Phase A2 native sensitivity. [Phase A manifest](output/phase_a_original/run_manifest.json) · [Phase A2 manifest](output/phase_a2/phase_a2_manifest.json)

## 1. Movable-shutter conductance

The dynamic opening's overall transmittance in each state is $U_s=(1/U_0+R_{sh,s})^{-1}$, with $R_{sh,s}=0$ for the open state. The RC link between the two surface nodes is $G_s=A/[1/U_s-R_{si,RC}-R_{se,RC}]$ in W/K. The solver already represents surface films on the two ends of the link. Both node equations now use the same $G_s$ once the state for that opening and hour is known. The two conductive terms $G_s(T_o-T_i)$ and $G_s(T_i-T_o)$ cancel exactly. The correction removes the closed-door conductance asymmetry in the Rome replay. The measured annual heating change is −169.10 kWh. The 316.98 kWh in Phase A2 is the integrated physical balance residual from its own solved states.

The legacy and causal AHU single-zone cores cache each link over the control solves within a timestep. The coupled multizone assembly uses the same method for both rows. Hybrid per-zone dispatch uses the corresponding single-zone solver. The prescribed-temperature partition reconstruction already had reciprocal static links. Its static opening treatment is a separate limitation. Regressions cover open, closed and solar-controlled alternating states, independent opening schedules and areas, static glazing, zero shutter resistance and the coupled matrix. The static and zero-resistance cases agree in hourly heating and temperature to numerical tolerance.

## 2. Thermal storage reporting

Each explicit surface node has areal capacity $\kappa_{i,j}$ in J/(m² K). The reported storage power is $[C_{air+furn}\Delta T_{air}+\sum_{i,j}A_i\kappa_{i,j}\Delta T_{i,j}]/\Delta t$. $C_{air+furn}$ is already in J/K and includes the pre-aggregated adiabatic contributions. The area conversion now applies only to explicit surface-node capacities. The solver's per-area surface equations and absolute air equation are the same. The causal AHU and legacy single-zone paths both report the corrected value. The coupled multizone matrix already assembles absolute node capacities and exposes no equivalent storage series.

The reporting field feeds annual thermal charge, discharge and net storage, need attribution and the zone Sankey. The controller and HVAC calculations do not use it as an input. An analytical test uses two unequal wall areas and an adiabatic lump in both single-zone modes. On the full Rome run, storage-only heating matches Phase A2 within $5.1\times10^{-10}$ W at every hour. Air, radiant and operative temperatures agree at the saved CSV precision. Correcting storage alone leaves the shutter imbalance visible in the independent replay.

## 3. Native slab-on-ground boundary

For a homogeneous slab, the ground surface input $U_{input}$ represents the room-air-to-slab path through its interior film and the construction. The material resistance is $R_f=1/U_{input}-R_{si,RC}$. The ISO 13370 §7.1 steady slab heat transfer uses the characteristic dimension $B'=2A/P$ and equivalent thickness $d_t=w+\lambda_g(R_{si,ISO}+R_f+R_{se,ISO})$. The standard calculation uses the conventional 0.17 and 0.04 m² K/W films. For $d_t<B'$, $U_{sog}=2\lambda_g\ln(1+\pi B'/d_t)/(\pi B'+d_t)$. Otherwise $U_{sog}=\lambda_g/(0.457B'+d_t)$. [ISO 13370:2017 §7.1](https://previewnorm.com/iso/ISO%2013370-2017%20PDF.pdf#page=22)

The hourly series contains the actual room-side film, construction, and the 0.5 m soil layer with $R_g=0.5/\lambda_g$ and an areal capacity of $10^6$ J/(m² K). Annex F.1 gives the remaining virtual resistance $R_{ve}=1/U_{sog}-1/U_{input}-R_g$. The conventional exterior film enters the equivalent thickness calculation and is not added again to the hourly series. The same soil conductivity drives the steady calculation and the soil link in both single-zone paths, the coupled multizone solve and the prescribed-temperature partition reconstruction. The optional construction key `soil_conductivity_W_mK` defaults to 2 W/(m K). The thermal bridge term remains a separate heat path. The Rome comparison has zero edge bridge. [ISO 13370:2017 Annex F](https://previewnorm.com/iso/ISO%2013370-2017%20PDF.pdf#page=48) · [ISO 52016-1:2017 §6.5.8.2](https://www.iso.org/standard/65696.html)

| Rome calculation | Slab area (m²) | Material resistance (m² K/W) | Steady U (W/(m² K)) |
| --- | ---: | ---: | ---: |
| Independent material layers and nominal geometry | 62.00 | 0.614966 | 0.566609 |
| Independent material layers and active geometry | 62.69 | 0.614966 | 0.563904 |
| Engine using unchanged mapped slab input and active geometry | 62.69 | 0.613556 | 0.564375 |
| Preserved report-based benchmark proxy | 62.69 | — | 0.567000 |

The independent calculation uses 32 m exposed perimeter, 0.265 m wall thickness and 2 W/(m K) soil conductivity. The nominal result rounds to the reported 0.567. In the native calculation the actual inside film is 0.171527 m² K/W and $R_{ve}$ is 0.736790 m² K/W. The old native helper used 5.3 m² K/W and computed 0.157040 W/(m² K) internally, while its assembled series gave 0.594222 W/(m² K). The independent values follow the layer and geometry inputs. The separate benchmark proxy uses the reported U with $R_{ve}=0.728586$ m² K/W and a constant 16.69167 °C boundary.

The virtual boundary temperature is a prescribed temperature behind the finite soil layer and virtual resistance. The native option still derives it from the existing monthly periodic heat-flow approximation using the updated steady and geometric terms. An explicit monthly ground profile still overrides it. The analytical and numerical checks verify the steady series and hourly conservation. Independent seasonal verification remains open for the assumed 3.2 m penetration depth, fixed annual phase and monthly representative internal temperatures. A bounded next check is to compute ISO 13370 Annex C periodic coefficients and Annex F.2 monthly boundary temperatures for one homogeneous, zero-edge-insulation slab using stated soil conductivity and volumetric heat capacity, with twelve synthetic internal and external monthly temperatures. First test zero seasonal amplitude against $A U_{sog}(\overline T_i-\overline T_e)$, then compare the nonzero-amplitude twelve-month heat flows and phase to an independent Annex C calculation. [ISO 13370:2017](https://www.iso.org/standard/65716.html)

Missing slab metadata and mixed slab resistances without per-floor geometry use the legacy 5.3 m² K/W fallback. If the fixed 0.5 m soil layer leaves insufficient resistance for a positive $R_{ve}$, the helper warns and uses the existing positive fallback. In that case the RC series cannot reproduce the steady U. A separate mixed-slab implementation would need per-slab exposed perimeter and geometry before partitioning the ground heat flow. Regression cases cover uninsulated, moderately and highly insulated floors, added insulation, different areas and perimeters, different conductivities and the full series. [Ground and RC tests](../../tests/test_breeze_edilclima_rc.py)

## 4. Rome simulations

The difference and hourly RMSE versus A2 use the corresponding ground option. All errors are based on the 8,760 matched calendar hours. The isolated shutter and storage runs use the ground proxy. Ground-only uses the native option with the previous shutter and storage implementations.

| Case | Heating (kWh) | Δ vs A2 (kWh) | Δ vs EC700 | Hourly MAE / RMSE vs EC700 (W) | Hourly RMSE / max absolute Δ vs A2 (W) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shutter only | 14,977.47 | −169.10 | +15.44% | 359.60 / 722.45 | 77.36 / 524.78 |
| Storage only | 15,146.57 | 0.00 | +16.74% | 386.70 / 761.71 | <10⁻⁸ / <10⁻⁸ |
| Ground only, native | 15,824.22 | −12.51 | +21.97% | 431.74 / 835.62 | 6.47 / 431.58 |
| Combined, proxy | 14,977.47 | −169.10 | +15.44% | 359.60 / 722.45 | 77.36 / 524.78 |
| Combined, native | 15,654.96 | −181.78 | +20.66% | 406.13 / 795.24 | 79.09 / 966.49 |

| Month | EC700 (kWh) | A2 proxy and storage only | Shutter only and combined proxy | A2 native | Ground only | Combined native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jan | 3,054.49 | 3,430.72 | 3,396.78 | 3,591.45 | 3,591.38 | 3,557.40 |
| Feb | 2,666.65 | 3,096.86 | 3,064.65 | 3,266.53 | 3,266.44 | 3,234.19 |
| Mar | 1,859.44 | 2,217.70 | 2,187.13 | 2,390.87 | 2,389.11 | 2,358.55 |
| Apr | 481.42 | 693.40 | 680.26 | 755.26 | 753.41 | 740.24 |
| May–Oct, each month | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Nov | 1,941.24 | 2,355.26 | 2,328.71 | 2,378.14 | 2,371.82 | 2,345.24 |
| Dec | 2,971.08 | 3,352.64 | 3,319.94 | 3,454.47 | 3,452.06 | 3,419.33 |

Common hours require EC700, the A3 case and its matching A2 comparison each to have positive heating below capacity. Each entry gives the mean air and mean radiant temperature in °C. For the native cases, the A2 temperatures come from an additional replay of the preserved input with `ce30fce` that reproduces the saved native heating series within $5.1\times10^{-10}$ W.

| Case | Common hours | EC700 air / radiant | Matched A2 air / radiant | Phase A3 air / radiant |
| --- | ---: | ---: | ---: | ---: |
| Shutter only and combined proxy | 3,406 | 20.361 / 19.639 | 20.854 / 19.146 | 20.843 / 19.157 |
| Storage only | 3,407 | 20.361 / 19.639 | 20.854 / 19.146 | 20.854 / 19.146 |
| Ground only | 3,445 | 20.358 / 19.642 | 20.926 / 19.074 | 20.925 / 19.075 |
| Combined native | 3,444 | 20.359 / 19.641 | 20.926 / 19.074 | 20.913 / 19.087 |

Mean operative temperature is 20.000 °C on all common hours. Across all unconstrained positive-heating hours in each A3 case the maximum setpoint error is $1.43\times10^{-14}$ K. EC700 and all model cases first hit the 10.424 kW peak at 00:00 on 1 November. EC700 has seven hours at capacity and all the pyBuildingEnergy cases have twelve. The lowest operative temperatures in those twelve hours are 15.90 °C in storage-only, 15.93 °C in shutter-only and the combined proxy, 16.01 °C in ground-only, and 16.05 °C in the combined native case. The largest hourly shutter-only changes relative to A2 are 0.052 K in air temperature, 0.072 K in radiant temperature and 0.061 K in operative temperature. The combined proxy reproduces the isolated shutter case at the saved load and temperature precision.

| Case | Maximum whole-network residual (W) | Mean absolute storage reporting error (W) |
| --- | ---: | ---: |
| Shutter only | 2.00 × 10⁻¹⁰ | 11,168.12 |
| Storage only | 166.097 | 1.06 × 10⁻¹² |
| Ground only | 166.273 | 11,159.16 |
| Combined proxy | 2.00 × 10⁻¹⁰ | 1.06 × 10⁻¹² |
| Combined native | 2.23 × 10⁻¹⁰ | 1.06 × 10⁻¹² |

The physical replay uses the air and face balances, reciprocal links and area-scaled storage independently of the reported storage series. The accompanying matrix, face and zone-air residuals allow numerical assembly errors to be distinguished from physical balance errors. Each case retains the source manifest, monthly and hourly heating comparisons, common-hour table, control and balance summaries, and full nodal temperatures and residuals. [Shutter only](output/phase_a3/shutter_only/) · [Storage only](output/phase_a3/storage_only/) · [Ground only](output/phase_a3/ground_only/) · [Combined proxy](output/phase_a3/combined/) · [Combined native](output/phase_a3/combined_native/) · [Reproduction commands](README.md#reproduce-phase-a3)

## 5. Regression and remaining interpretation

The three former strict expected failures pass normally. The native ground fix preserves the conductance method's calling pattern for subclasses and existing test doubles. The static and neutral-window annual reference tests pass with their existing expected loads and tolerances.

The simulations and tests used Python 3.14.5, NumPy 2.3.3, pandas 2.3.2 and SciPy 1.16.2. The test runner was pytest 9.0.1.

| Selection | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| ISO 52016-1, BESTEST, BREEZE, adaptive envelope and window group at `14ee25b` | 343 | 44 | 3 |
| Multizone, ventilation, HVAC and associated capacity at `07eea31` | 577 | 52 | 7 |
| Final focused benchmark and thermal-capacity selection | 63 | 0 | 0 |
| Adaptive-blind module rerun at `2c89420` | 7 | 0 | 0 |

The focused and targeted selections overlap the two broader groups. The three initial envelope failures were engine-generated expectations for the ASHRAE 140 Case 600 adaptive-blind fixture. The previous solver used the hourly blind U-value on the outside row and the static glazing conductance on the inside row. The same open and extended U-values (2.42 and 1.50 W/(m² K)) now drive a reciprocal link. A second independent RC replay measured a maximum conductance asymmetry of 33.99 W/K on `ce30fce` and zero on A3. The maximum physical residual fell from 669.12 W to 4.26 × 10⁻¹¹ W. The fixture's observed heating and cooling changed from 4,998.99 and 1,681.82 kWh to 4,197.53 and 1,764.82 kWh. This fixture blends lower transmitted solar gains with a lower window U-value in the extended state. With reciprocal conduction its adaptive window reduces heating relative to its 4,417.19 kWh fixed-window comparison. The adaptive expectations now reflect the conservation-verified result at the existing tolerance. The fixed, neutral and external reference expectations are unchanged. [Original replay](output/phase_a3/adaptive-pre.json) · [Corrected replay](output/phase_a3/adaptive-corrected.json) · [Adaptive tests](output/phase_a3/tests-adaptive-final.log)

The coupled group had six live weather failures in the default sandbox and one failure due to the absent `examples/FH_Poland_DC_multizone_ideal_envelope.json`. Those seven failures also reproduced using the pre-correction engine. The network-enabled retry passed the Climate Data for Buildings test. Five PVGIS weather tests received non-JSON responses. Several BESTEST and adaptive-envelope reference cases were skipped because their optional input or result files were unavailable. [Envelope tests](output/phase_a3/tests-envelope.log) · [Coupled tests](output/phase_a3/tests-coupled-final.log) · [Pre-correction comparison](output/phase_a3/tests-pre-engine.log) · [Weather retry](output/phase_a3/tests-live-weather.log)

The remaining proxy gap of 2,003.15 kWh is beyond the project's 5% investigation threshold. The common-hour air temperature is 0.482 K above EC700 and the radiant temperature is 0.482 K below it. The subsequent internal-surface investigation should start with conservation and geometry tests before revisiting software agreement. ENEA confirmation of the native ground boundary, hourly film and exterior longwave choices, output boundaries and cold-start settings is still required. [Phase A4 review](INTERNAL_SURFACES_REVIEW.md) · [Assumptions](ASSUMPTIONS.md) · [Progress](../../BENCHMARK_PROGRESS.md)
