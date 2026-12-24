# BREEZE Phase A4b | Explicit same-zone internal surfaces

The single-zone solver supports optional insulated-midplane branches for paired opaque walls and floors. The standard and causal AHU paths resolve these faces in the same air, radiant and sensible-gain balances as the envelope. The default is `legacy_lumped`. Configuration and limits are in the [benchmark README](README.md#explicit-same-zone-internal-elements).

## Implementation and evidence

| Functionality | Standard and provision | Implementation and evidence | Remaining dependency |
| --- | --- | --- | --- |
| Choice and insulated topology | EN ISO 52016-1:2017 §6.5.6.3.1, §6.5.6.3.6 Eq. (42), A.12/B.12 | An opt-in pair compiles to two insulated ends with no sky, weather, ground or mutual conduction at the cut. The default preserves library lumping. Both solver paths passed the same independent closed-zone check. | The national A.12 selection has not been verified. |
| Five-node opaque discretisation | §6.5.7.2 Eqs. (43)–(47b), A.13/A.14 | Direct per-branch material resistance gives reciprocal links. Each side declares its own mass class. The compiler reconciles total R and capacity and records ordered portions. Layer-derived budgets and declared class-based budgets are separate input choices. | The mass median is the implemented engineering estimate for the middle of mass. Side classes require a documented basis. |
| Films | EN ISO 52016-1:2017 §6.5.7.2 and ISO 13789:2017 §9.5 Table 8 | The local BS EN ISO 13789:2017 contains the exact dated reference. Its conventional room and outdoor coefficients agree with the established pyBuildingEnergy arrays. The implementation uses room films on exposed sides and zero exterior films at cuts. | Film choices other than the verified conventional values retain their existing library status. |
| Air capacity and room gains | §§6.5.5.3, 6.5.6.2–3, 6.5.11, 6.5.13, Eqs. (35)–(39), (63), (67)–(69) | One positive-node face set determines participating area, convection, longwave, source allocation and operative temperature. Explicitly identified lumps are removed from air before assembly. Storage uses actual J/K. | Caller certifies the air/furniture input excludes the resolved assemblies. A custom solar allocation is rejected in this option. |
| Longwave and physical balance | Eq. (39), area-scaled sum of Eqs. (38)–(42) | Validate a common internal coefficient before direction aggregation, including existing active envelope faces. The reciprocal operator and accepted-state replay close at roundoff on synthetic cases. The new hourly diagnostics isolate partition storage and branch balance. | Heterogeneous coefficients or another exchange law would require a separately verified method. |

These entries update the affected parts of the [Phase A4a traceability matrix](PHASE_A4_DESIGN_REVIEW.md). The British adoption of ISO 13789:2017 was published 31 August 2017, following EN ISO 13789:2017 of July 2017 and ISO 13789:2017 of June 2017. The collection also contains UNI EN ISO 13789:2001 (March 2001), adopting EN ISO 13789:1999 (September 1999). The older text was identified from its front matter. The dated reference in EN ISO 52016-1:2017 §2 and §6.5.7.2 supplies Table 8, so edition equivalence was unnecessary. ISO 13786 is a scientific reference for the future wall study, outside the Part 1 normative references for this feature. [ISO 13789:2017 catalogue](https://www.iso.org/standard/65713.html) · [Layer discretisation note](LAYER_DISCRETISATION_NEXT_STEPS.md)

The verified legacy defect was addressed independently in commit `406f6f6`. The classifier marked opaque `INTERNAL` and `INTERZONE` records as lumped, while allocation still supplied five rows. A class I record with 100 m² and 50 kJ/(m² K) was included in the air budget and also assigned 5 MJ/K to a spurious face. That face entered the radiant area while the normal opaque conductances were absent. Four end-to-end comparisons with the equivalent literal `ADIABATIC` input failed on the previous engine and passed after the fix. Maximum storage disagreement across the pre-fix comparisons was 491.36 W. The historical Rome input uses literal `ADIABATIC`. Coupled multizone classifications and interzone links remain in their original path.

## Independent numerical verification

The tests construct absolute conductances and capacities independently of the production per-area matrix. They compare every solved temperature in the two five-node insulated branches against a separate backward-Euler solve and compare with a connected nine-node slab on the same mesh. The connected comparator combines centre capacity exactly once.

- Isothermal rest, a 200 W air source and symmetric radiation agree with the independent model at the stated tolerances of $10^{-9}$ K and $10^{-8}$ W or better. Insulated cuts pass zero boundary power during dynamic exterior convection and longwave calculations. Under a one-sided 200 W pulse the connected comparator carries 21.8035 W across the centre during the first step. The insulated solution has independent cut temperatures and zero through-flow.
- The asymmetric mass median is 72.5 mm. The split preserves 0.2400 m² K/W and 108 kJ/(m² K), with side budgets 0.2125/0.0275 m² K/W and 58.5/49.5 kJ/(m² K). Reversal swaps the budgets. Separate checks cover declared class capacities, massless cuts, duplicated or missing faces, area mismatch, invalid properties and duplicate capacity ownership.
- An eight-hour comparison with a window and two internal faces uses 7 m² of radiant area and 288,000 J/K of resolved construction capacity. Alternating transmitted solar peaks at 47.25 W and the heating cap supplies 960 Wh. Both cores give peak absolute whole-network residual $9.72\times10^{-13}$ W, worst branch residual $5.12\times10^{-13}$ W and maximum net internal longwave $7.11\times10^{-14}$ W. Measured wall time with the short synthetic input and the replay probe was 0.12 s for standard and 0.15 s for causal AHU on the workspace host. These timings do not predict annual runtime.
- The suite also checks signed, uncapped cooling at the operative setpoint, area subdivision and ordering, unchanged default results, and explicit rejection in multizone entry points. Tests are synthetic and use local weather fixtures. Existing BESTEST validation has optional inputs and some exact-climate cases may be skipped. The implementation does not expand the performance claims of those cases to paired internal slabs.

The focused selection passed 57 tests, including all 25 new feature cases, both legacy single-zone paths and the A3 balance regressions. The wider offline selection of construction class, window area, BESTEST, ventilation, multizone partition and BREEZE regressions gave 173 passed and 8 skipped. The BESTEST skips depend on optional ISO reference values or exact-climate inputs. The archived benchmark expectations were retained.

## Rome geometry and benchmark status

I grouped active same-zone face records from the preserved building description, then used a targeted read-only lookup of `ID`, `IdCad`, `SubIdCad` and `StratoAggiuntivoKey` in the previously extracted `3-CompPrincipali` rows. The paired area is unresolved.

| Candidate surface group | Face count | Exposed net area (m²) | Material evidence |
| --- | ---: | ---: | --- |
| M2 partition, code 20 | 23 | 229.84 | Layer stack totals approximately 0.2500 m² K/W and 72.08 kJ/(m² K) |
| S2 ceiling side, code 14 | 4 | 62.69 | Catalogued slab stack totals approximately 0.50019 m² K/W and 539.50 kJ/(m² K) |
| P2 floor side, code 16 | 6 | 54.83 | Same listed layer sequence and totals as S2. Physical orientation still requires confirmation. |
| **Total candidate faces** | **33** | **347.36** | Exposed area only |

The wall rows group into ten shared CAD IDs with sub-ID zero. Four IDs give plausible equal-area opposing pairs (5016, 5023, 5025, 6330), covering 73.82 m² of faces. That supports candidate matches pending confirmation that they refer to the same net patches. Three groups have one face on one orientation and two on the opposite orientation. For example, 5013 has 16.91 m² versus 4.93 + 23.20 m² and 5022 has 10.59 m² versus 8.59 + 2.20 m². Other two-face groups have unequal areas, including 5018 with 7.04 versus 20.55 m². The ten slab records have distinct CAD IDs and the ceiling-side total exceeds the floor-side total by 7.86 m². The available component and façade tables provide room ownership but no verified overlap mapping. The three related acoustic adjacency tables contain no rows. Neither area halving nor proportional pairing reconciles these records.

Under the historical mapping the 33 faces contribute 39.984454 MJ/K of lumped capacity. The 0.951600 MJ/K air/furniture term gives 40.936054 MJ/K in the air node. These are legacy input ledgers. A future paired model must establish its own physical assembly totals. The legacy radiant area is 322.38 m² and 669.74 m² is the candidate area if all faces qualify. No explicit Rome run was made, so its annual and monthly loads, hourly errors, common-hour temperatures, resolved area and capacity, closure and runtime are unavailable.

The preserved proxy run is **14,977.47 kWh/year** versus **12,974.32 kWh/year** in EC700. Hourly bias, MAE and RMSE are 228.67, 359.60 and 722.45 W across 8,760 hours. In 3,406 common positive uncapped hours, air/radiant/operative means are 20.843/19.157/20.000 °C in pyBuildingEnergy and 20.361/19.639/20.000 °C in EC700. The maximum replay residual is $2.00\times10^{-10}$ W. Month-by-month totals and the retained settings are in the archived [Phase A3 report](PHASE_A3_REPORT.md#4-rome-simulations) and [comparison table](output/phase_a3/combined/heating_metrics.csv).

**Questions for ENEA**

1. Provide the physical occurrence ID or net overlap polygons for each pair, including floor/ceiling portions. Confirm how the one-to-many wall faces, openings, mismatched net areas and the 7.86 m² slab-side difference are accounted for.
2. Provide the side-to-stack orientation, actual cut and branch mass classification, especially for S2/P2. Confirm whether each reported capacity is for a whole assembly, branch or effective portion.
3. Confirm whether the 10,000 J/(m² K) air/furniture term contains internal construction mass, and which face areas, films and gains enter EC700 operative control.

## Outstanding normative sources

1. The applicable UNI EN ISO 52016-1 national annex and its corrigendum are essential for an Italian profile or compliance claim. Their absence does not prevent the generic option. [UNI National Annex](https://conto.uni.com/uni-en-iso-52016-1-2018-na) · [UNI erratum](https://store.uni.com/ec-1-2026-uni-en-iso-52016-1-2018-na-2025)
2. ISO 13786:2017 with its March 2018 correction is useful for future edition-specific harmonic cross-checks. The available older editions suffice for independent mathematical reference cases. [ISO 13786 catalogue](https://www.iso.org/standard/65711.html)

The licensed collection, paper and text extractions remain outside Git. Software comparison metrics are diagnostic. Physical conservation, declared method and independent references determine acceptance.
