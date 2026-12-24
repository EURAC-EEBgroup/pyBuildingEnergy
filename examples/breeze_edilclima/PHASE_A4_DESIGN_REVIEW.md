# BREEZE Phase A4a | Design review of same-zone walls and floors

**Decision.** Offer an opt-in insulated-cut model for verified two-sided opaque assemblies. Use two five-node branches, each with one room face and one insulated end. Retain the current lumped behaviour by default. Require a common internal longwave coefficient across the active enclosure for the first explicit implementation. Keep a connected wall as an independent physical comparator. A national implementation and the Rome mapping both need additional evidence.

This is a design review against repository revision `100649a`. It covers the hourly single-zone sensible balance. No production changes, benchmark runs, source extraction or changes to regression expectations were made. The [initial proposal](INTERNAL_SURFACES_REVIEW.md), [A2](PHASE_A2_REPORT.md), [A3](PHASE_A3_REPORT.md) and [progress record](../../BENCHMARK_PROGRESS.md) supply project history. The independent checks use synthetic inputs.

## 1. What the standard establishes

**Sources and limits.** I checked the relevant clauses of the local BS EN ISO 52016-1:2017, the UK publication of EN ISO 52016-1:2017, *Energy performance of buildings — Energy needs for heating and cooling, internal temperatures and sensible and latent heat loads — Part 1: Calculation procedures*. The European endorsement adopts the ISO text unchanged. This is the [2017 first edition](https://www.iso.org/standard/65696.html) underlying this review. The local issue lists no incorporated correction to these provisions and no separate Part 1 amendment or corrigendum was found locally. I also checked PD CEN ISO/TR 52016-2:2017, *Part 2: Explanation and justification of ISO 52016-1 and ISO 52017-1*, §§6.5.6.2.4–5 and 6.5.7.1.1, for explanatory context only. Both files were ignored by Git and untracked. No licensed extracts accompany this review.

### Requirements conditional on the selected method

- **Choice of scope.** §§6.3.7, 6.5.6.3.1 and Annex A §A.1 require recording choices using the normative template. A.12 allows specifying opaque partitions, ignoring them, or supplying default characteristics. Informative B.12 answers “No” to requiring specification and supplies no default construction. It neither prescribes a lumped mass nor defines its size. Ignoring a partition removes its explicit exchange and its separately assigned mass. Choosing default data requires a stated data set.
- **When represented explicitly.** §§6.5.6.3.1–2 and 6.5.6.3.6 (42) address two exposed surfaces in the same thermal zone. Model each side to the middle with an adiabatic boundary there. For asymmetry an estimated middle of mass is permitted. §6.5.6.3.7 refers coupled *different* zones to Annex D. Sharing an air node does not establish a cross-wall link under (42).
- **Input choices.** §§6.3.4 (Tables 13–14), 6.5.6.2, 6.5.7.2 and 6.5.11 distinguish the convective fractions (A.11), distribution class (A.13), capacity class/value (A.14) and air/furniture factor (A.17). B.11, B.13, B.14 and B.17 are informative defaults. For example B.11 gives 0.4 for heating, cooling and internal gains and 0.1 for solar. System-specific fractions may apply. B.17 gives 10,000 J/(m² K) of useful floor. Record the source of each selection.
- **Alternative methods.** A.10/B.10, §§6.5.5.2, 6.5.6.3.1, 6.5.7.1 and 7.3 distinguish the prescribed solution, nodal conversion and longwave model from alternatives. For alternatives in that scope specify the method, apply §7.2 and report deviations. B.10 selects the prescribed methods. This permission alone does not establish that replacing (42) with a connected assembly is a prescribed or nationally accepted alternative.
- **National choices pending.** UNI identifies [UNI EN ISO 52016-1:2018/NA:2025](https://conto.uni.com/uni-en-iso-52016-1-2018-na) and [EC 1-2026 of 28 September 2026](https://store.uni.com/ec-1-2026-uni-en-iso-52016-1-2018-na-2025). Only catalogue information was verified. The adopted Italian text, annex and correction were unavailable locally. No Italian selection, correction content, applicability to a particular assessment or EC700 setting is inferred.

## 2. Geometry and storage ownership

**Design convention.** Start from a physical opaque patch of net area $A$ in m², with a unique occurrence ID, two sides and one ordered stack. A construction type can be reused by many occurrences. Measure openings consistently on both sides and count each exposed opening once in its own area. For an equal-area pair the room sees $2A$, whereas the material volume of layer $\ell$ is $A d_\ell$. A ceiling and the floor above may be opposite faces of the same slab. Neither adds to useful floor area in the thermal balance.

Reconcile opposite sides by occurrence and adjacency or explicit geometric overlap. Split partial and one-to-many matches into non-overlapping paired patches. Reject duplicate sides, unexplained gaps, mismatched stack orientation, ambiguous ownership, invalid areas and residual unmatched patches in explicit mode. A genuinely one-sided boundary needs its own declared semantics. Never manufacture a mate from a construction code, double a face list or silently take the smaller area.

For Rome, **669.74 m²** is the candidate room-facing area ($322.38+347.36$). The 347.36 m² contribution would imply **173.68 m²** of physical constructions only if complete equal-area pairs are demonstrated. Neither figure changes the external envelope. The documented $95.16$ m² at the stated air/furniture factor gives **951,600 J/K** before any retained lumps. The A2 total of about 40.94 MJ/K already includes mapped internal mass.

**Capacity ledger.** Equation (63) uses $C_{af}=A_{use}\kappa_{af}$, with useful area per §6.4.3. §6.5.11 Note 2 discusses including directly accessible portions with negligible resistance in the air/furniture factor. It gives no general justification for moving all partition mass to air. The legacy model is a compatibility approximation. Require the basis of any enhanced factor and remove any overlapping contribution before resolving that mass. If the overlap is unknown, request an unbundled input for explicit mode.

$$
C_a=C_{af}+\sum_{\text{retained lumps }p} C_p,\qquad
C_{\text{resolved},p}=A_p\sum_{s=a,b}\sum_{n=1}^5\kappa_{psn}.
$$

Every material portion belongs to exactly one storage location. For each resolved occurrence check $C_{\text{resolved},p}=A_p K_p$ against the declared full areal budget $K_p$. No additional air lump, extra air-volume term on top of a combined factor, or duplicate cut mass. Rebuild from source data for each run. Reject an already-halved legacy value presented as a full assembly property.

## 3. From layers to two branches

**Physical accounting, proposed input derivation.** Use a common coordinate $x$ from face a to b, thickness $D$, and one cut $x_*$. For symmetric mirrored stacks take $D/2$. For asymmetric stacks record the adopted interpretation. A reproducible estimate of the middle of mass is the depth where cumulative dry mass per m² reaches half the total, $\int_0^{x_*}\rho(x)\,dx=\frac12\int_0^D\rho(x)\,dx$. This is an engineering convention. Equation (42) supplies no algorithm choosing mass median, centroid, half heat capacity or half resistance. Require a documented cut for an ambiguous gap or insufficient density data.

Intersect every layer with $[0,x_*]$ and $[x_*,D]$ to get thicknesses $d_{\ell s}$. Retain partial layers and reverse the appropriate stack so **both** branches run cut to room. For homogeneous solids in one-dimensional series conduction,

$$
R_s=\sum_\ell d_{\ell s}/\lambda_\ell,\qquad
K_s^{phys}=\sum_\ell \rho_\ell c_\ell d_{\ell s},\qquad
R_a+R_b=R_{core},\quad K_a^{phys}+K_b^{phys}=K^{phys}.
$$

Here $R_s$ is in m² K/W and $K_s$ in J/(m² K). Require finite positive branch resistance, valid thickness and conductivity and nonnegative storage. Treat discrete contact or cavity resistance once with a documented allocation. Do not divide by zero conductivity or infer a split for an unresolved cavity. A symmetric stack gives half of each total. Asymmetry generally gives neither. A full air-to-air $U$ is usable only with both original film conventions known, via $R_{core}=1/U-R_{si,a}-R_{si,b}$. It supplies no asymmetric split. Keep core resistance independent of changing room coefficients. No cut film, fictitious outdoor film, soil resistance or half-U rule.

**Prescribed discretisation.** For the opaque portion represented by each branch, §6.5.7.2 (43) gives four links per unit area, $(6,3,3,6)/R_s$. Their series resistance is $R_s$. Multiply by $A$ for W/K. Node 1 is the cut and node 5 the room face. Multiply the selected branch areal capacity $K_s$ by a unit-sum distribution vector to obtain nodal $\kappa_{sn}$. Equations (44)–(47b) place I at 5, E at 1, IE equally at 1 and 5, D with weights $(1,2,2,2,1)/8$ and M at 3. M appears in (47b) but lacks a row in the inspected A.13/B.13. Document its classification basis if used.

**Important distinction.** Classify each *cut portion* in its local orientation using the applicable specification. Insulation near the cut with mass near the room suggests I under B.13. Reversing a whole stack interchanges I and E, but cutting it can change the class itself. Mirrored halves should have identical local classes. The class model preserves an assigned total and approximates its spatial distribution. It does not resolve every material interface.

- For the prescribed class route, require traceable branch class and capacity assignments under A.13/A.14. Reconcile their sum with the declared model budget and report any discrepancy with the physical layer sum. Do not independently round each half to a default class and silently change the total.
- For a layer-derived route use $K_s=K_s^{phys}$ and check the physical total exactly. Combining these values with the five-node weights is a defensible engineering model. The reviewed text does not establish arbitrary layer sums, halved class values or any specific full-to-half class conversion as automatic A.14 inputs. Label the route accordingly unless supported by the applicable specification. A layer-resolved mesh would be a separate conversion method. If supplied budgets conflict, expose the discrepancy and require a declared basis before proceeding.

## 4. Verified balance and conservation

Let $F$ contain every active room-facing node exactly once, including windows and doors, existing envelope faces and both sides of each represented partition. Exclude cuts, buried nodes, exterior faces and unresolved lumps. Set $S=\sum_{i\in F} A_i>0$, $w_i=A_i/S$. Require positive finite areas. From §§6.5.5.3–5 (35)–(36) and 6.5.6 (37)–(39),

$$
T_r=\sum_i w_i T_i,\qquad T_{op}=(T_a+T_r)/2,\qquad
P_a=\sum_s f_{c,s}\Phi_s,\qquad P_i=w_i\sum_s(1-f_{c,s})\Phi_s .
$$

Use heating positive, cooling negative with its own fraction, sensible internal gains (§6.5.12) and transmitted solar entering the zone (§6.5.13.1–2, (67)–(69)). Apply each fraction in $[0,1]$ once. Each source closes independently since $\sum_i w_i=1$. The basic method assigns uniform radiant flux density. Zero external absorption at the cut leaves the room face eligible for its share. No additional transmitted power arises from internal faces. Keep absorbed outdoor shortwave on actual exterior nodes. Preserve separately declared convective-only inputs.

For each trial and final state, take all unmarked temperatures at the new time, $\Delta t$ in seconds, and all powers into the node in W. Let $H_i=A_i h_{ci}$ and $G_{ij}$ be reciprocal material conductances in W/K. Divide each absolute surface row, including its source, by its own area before insertion into the existing per-area matrix. The absolute balances equivalent to the per-area surface rows are

$$
C_a\frac{T_a-T_a^-}{\Delta t}
=\sum_i H_i(T_i-T_a)+P_a+Q_{\rm air,boundary},
$$
$$
A_i\kappa_{i5}\frac{T_i-T_i^-}{\Delta t}
=H_i(T_a-T_i)+G_{54,i}(T_{i4}-T_i)+Q_i^{lw}+P_i .
$$

The second equation shows a five-node branch. For other elements use the actual last node and its neighbour. The air boundary term retains ventilation, bridges and other applicable air-side terms. For interior nodes (40) use storage equal to the sum of heat flows from adjacent nodes. At the cut, §§6.5.6.3.2 and 6.5.6.3.6 replace (41) by the conditions in (42). The resulting end balance is

$$
A_i\kappa_{i1}\frac{T_{i1}-T_{i1}^-}{\Delta t}=G_{12,i}(T_{i2}-T_{i1}).
$$

Set external convection, external longwave, shortwave absorptance and sky forcing to zero structurally. There is no crossing link. Retain the inward link and storage. Only a massless cut with a finite link forces $T_{i1}=T_{i2}$. The cut temperatures of independent branches need not coincide.

### Longwave exchange and its domain

In (39) the receiving element's $h_{ri}$ multiplies the area average, including the element itself. The TR explains the approximate view factors. With a **common** finite $h_r\ge0$,

$$
Q_i^{lw}=A_i h_r(T_r-T_i)=\sum_j \frac{h_r A_i A_j}{S}(T_j-T_i).
$$

The pair coefficient is symmetric, so the sum vanishes for any number of positive-area faces, unequal sizes, either side of one assembly, and a single face. The self term cancels. Splitting an isothermal face into identical subfaces preserves all totals. The absolute matrix is $L=h_r[\mathrm{diag}(A)-AA^{\mathsf{T}}/S]$, where $A$ is the area column and $Q^{lw}=-LT$. Its row and column sums vanish and $T^{\mathsf{T}}LT=h_r\sum_i A_i(T_i-T_r)^2\ge0$. Check symmetry **after** multiplying per-area rows by their areas. This approximation permits mutual exchange between opposite sides of the same slab through the room average. It does not imply line of sight. Deleting those pairs changes (39). Renormalising each remaining row independently can break reciprocity.

With different $h_i$, the single-zone expression sums to $\sum_i A_i(\bar h-h_i)T_i$, where $\bar h=\sum_i w_i h_i$. This vanishes for *all* temperatures only if every active $h_i=\bar h$. Isothermal tests or zero row sums alone miss the defect. The coupled helper substitutes $\bar h$ for all faces. It conserves power but can even give a zero-coefficient face a nonzero exchange. Reject heterogeneous coefficients in the initial explicit option, before aggregation. Do not silently average them or change legacy behaviour.

A possible future reciprocal approximation is a massless radiant node with $b_i=A_i h_i$, $T_*=\sum b_iT_i/\sum b_i$ and $Q_i^{lw}=b_i(T_*-T_i)$. Its pair coefficient is $b_i b_j/\sum b_i$ and all-zero conductances give zero exchange. This is an alternative model subject to A.10 and §7.3. Keep (36) for control even then.

**Whole-network test.** Sum the air and every physical node equation. Convection, reciprocal conduction and internal longwave cancel. The rate $[C_a\Delta T_a+\sum_{i,n}A_i\kappa_{in}\Delta T_{in}]/\Delta t$ must equal net external boundary power plus admitted sources, each counted once. For an insulated branch the room-side net input equals its storage rate. It contributes no exterior loss. Recompute this identity from the accepted state and actual timestep coefficients, independently of the matrix residual.

## 5. When a connected construction agrees

A sufficient condition is reflection symmetry of properties, mesh, nodal capacities, initial profile, film laws and time histories of all boundary forcings. With a unique solution, reflection gives the same state and zero flux through the symmetry plane. In a discrete comparator join the two cut nodes, **sum** their capacities, and retain the mirrored links. Adding the two end equations proves equivalence. More generally the connected solution must satisfy the insulated balance on each side at every step with compatible cut states. A zero flux at a single instant is insufficient.

The same zone air temperature alone supplies no symmetry guarantee. Opposite floor and ceiling convection, different finishes, local irradiation, asymmetric layers or initial gradients can break it. Matching bulk resistance and capacity does not match dynamics. Two five-node halves correspond to a nine-node joined construction, whereas the usual five-node multizone wall has a different mesh. Compare like meshes or demonstrate convergence. The connected physical comparator permits redistribution even though neither model loses heat outdoors.

## 6. Code review and minimal implementation

Locations below refer to [utils.py](../../src/pybuildingenergy/source/utils.py) at the reviewed revision.

**A2 diagnostic.** The actual key is `explicit_inside_faces` in [phase_a2.py, lines 51–83](phase_a2.py#L51). It changes every matched `ADIABATIC` record to `EXTERNAL`, uses a dummy zone and sky view `1e-12` to avoid ground inference, zeros exterior coefficients and absorption, assigns directions by numeric code, and creates $U^*=1/(R_{full}/2+R_{si})$. Under fixed films with no aggregation distortion, subtracting the same inside film and zero outside resistance recovers $R_{full}/2$. This explains the diagnostic without establishing a valid general boundary type.

- [mapping.py, lines 78–80 and 152–162](mapping.py#L78) already halves the report capacity per face. The diagnostic inherits those halves and the full report classes. It checks neither paired area nor cut location, stack reversal or sided mass placement. S2/E and P2/I would put one branch's mass at its cut and the other's at its room face. That requires independent justification. A second halving would lose mass.
- The synthetic exterior path admits dynamic weather coefficients (9133–9193, 10723–10783), can misclassify a ceiling for solar distribution (1137–1156), and can report storage as opaque transmission (10130–10154, 11740–11764). A zero sky factor alone cannot enforce insulation. The effective U depends on a film convention and has no external transmission meaning.
- Aggregation (4809–5053) groups by direction, type, boundary, zones, class and other keys, then averages U, coefficients and areal capacity. This preserves summed capacity but generally loses distinct time responses and occurrence identity. The key does not encode the split stack. Avoid this path for new branches.

**Correction to the proposal.** The single-zone classifier (1915–1940) returns `AD` for both opaque `INTERNAL` and `ADIABATIC`. The node counter (4148–4160) checks raw type and boundary. An isolated call to the two current functions gave `AD/0` for `ADIABATIC` and **`AD/5`** for opaque `INTERNAL` and `INTERZONE`. The latter can enter the positive-node face mask while also receiving the AD lump, with no normal opaque links (4224–4225, 4274–4308). There is risk of spurious area, disconnected rows and, depending on class, duplicated storage. The A2 mapper uses literal `ADIABATIC`. This finding concerns raw inputs reaching the helpers, not evidence of such an error in Rome. Add a dedicated legacy regression and handle any behaviour-changing fix separately. Never infer topology from `AD` alone.

### Proposed input and execution contract

1. **Opt in explicitly.** Use an optional single-zone `same_zone_internal_elements` setting with `legacy_lumped` as the absent/default value and `explicit_midplane` as the initial new value. Record A.12 selection separately. An ignored assembly has neither branch nor lump. Default-supplied data must identify the data set. Keep generic adiabatic, interzone, exterior, ground and unconditioned boundaries distinct. No automatic promotion of old records or conversion to an Italian profile.
2. **One assembly record per patch.** Store occurrence ID, construction reference, zone ID, net m², two face IDs with side and optional room/source IDs, orientation, heat-flow direction and film overrides. Store ordered a-to-b layers with SI units, or documented per-side core $R_s$, $K_s$ and distribution class plus full totals. Include cut rule/depth, capacity basis, whether inputs are full or per side, source edition/profile and replaced legacy IDs. Require an unambiguous air/furniture basis. Reject unresolved pairs, conflicting representations and unsupported combinations before solving.
3. **Compile once in both cores.** Validate before direction aggregation, remove only identified replaced lumps, aggregate ordinary elements as before and append the new branches separately. Use an explicit boundary role independent of opaque material type. Reuse the opaque conductance and capacity formulas with direct core R. Supply a room film on node 5 and an insulated row on node 1. Exclude cut sides from weather, sky, ground, aperture, bridge and exterior reporting logic. Derive a single active-face list of row, area, side, $h_c$, $h_r$ and gain category. Use it for air links, radiation, gains, MRT, control and diagnostics. Validate nonempty area instead of the legacy denominator fallback.
4. **Reuse small pieces.** The coupled face maps (5878–5935), side-B coefficients (2201 ff.) and longwave helper (3789–3832) are useful patterns. The latter assembles absolute W/K rows and filters inputs. Validate first and divide by receiving area for the single-zone rows, or retain the existing equivalent common-coefficient loop. No dummy second zone, Annex D dispatch, hybrid iteration or prescribed-temperature reconstruction is needed. A connected comparator may reuse the idea of two endpoints belonging to the same face list.
5. **Preserve controls and accounting.** Cover standard and causal AHU cores, including external control dispatch (8746–8762), every trial column and accepted state. Preserve the A3 area-scaled storage vector. Keep internal exchange separately identifiable and out of exterior transmission. Existing optional `interior_solar_distribution` (1158–1201, 9656, 11241) applies losses before the split. If supported, use explicit face categories and verify $\sum_i A_i\,factor_i=1$ for retained radiant solar, recording lost power once. Otherwise reject this combination explicitly. Do not silently reinterpret custom solar or temperature-dependent films. In particular, the existing opaque flux reports read static convection arrays (10142, 11752), while the solve can use timestep values. Replay with the actual coefficients.
6. **Compatibility and cost.** No new required fields for old inputs, changed defaults, result keys, mass factors, reference tolerances or changes to multizone behaviour. Record resolved choices, face-to-row mapping, excluded lumps and capacity reconciliation in opt-in provenance. Each unmerged pair adds ten unknowns and two room faces versus lumping. With $N$ states and $m$ active faces the current dense solve scales as $O(N^3)$, matrix storage as $O(N^2)$ and longwave assembly as $O(m^2)$. Only merge branches proven identical in per-area operator, forcing, initial history and reporting ownership.

## 7. Independent verification

**Checks performed.** Small double-precision calculations used no benchmark data or engine solver. Only the classification probe above and the comparison with the coupled helper below used isolated existing functions.

**Radiation and gains.** For areas $(2,6)$ m², temperatures $(18,26)$ °C and air at 20 °C, $T_r=24$ °C and $T_{op}=22$ °C. A 100 W source with $f_c=0.4$ gives 40 W to air and $(15,45)$ W to surfaces. A separate 100 W solar source at 0.1 gives 10 W and $(22.5,67.5)$ W. With $h_c=(3,2)$ the convective powers into the faces are $(12,-72)$ W and the air receives 60 W.

| $h_i$ in W/(m² K) | Face powers from (39), W | Sum, W | Coupled helper, W |
|---|---:|---:|---:|
| 5, 5 | +60, −60 | 0 | +60, −60 |
| 4, 6 | +48, −72 | −24 | +66, −66 |
| 0, 6 | 0, −72 | −72 | +54, −54 |

**Transient comparison.** Start uniformly at 20 °C, no exterior links, one 3,600 s backward-Euler step, $C_a=36{,}000$ J/K. Each side has $A=2$ m², $R_s=0.15$ m² K/W, $K_s=72{,}000$ J/(m² K), class D, $h_c=3$, $h_r=5$ W/(m² K). In room-to-cut order the absolute links are $(80,40,40,80)$ W/K and capacities $(18,36,36,36,18)$ kJ/K. Air links are 6 W/K each and the longwave pair is 5 W/K. Solve $(\mathrm{diag}(C)/\Delta t+L_{all})\Delta T=P$ with the diagonal of $L_{all}$ equal to incident conductance sums and off-diagonals equal to negative link conductances. I assembled the independent branches link by link and the continuous chain by a difference matrix with one shared 36 kJ/K centre.

| Face input a, b (W) | Model | Air rise (K) | Room-face rises a, b (K) | Cut rises a, b (K) | Through cut a→b (W) |
|---|---|---:|---:|---:|---:|
| 100, 100 | Either | 2.098775 | 3.847755, 3.847755 | 1.345433, 1.345433 | 0 |
| 200, 0 | Insulated | 2.098775 | 6.394753, 1.300757 | 2.236034, 0.454832 | 0 |
| 200, 0 | Connected | 2.098775 | 6.200571, 1.494939 | 1.345433, 1.345433 | 21.803471 |

The symmetric node profiles differed by at most $1.34\times10^{-15}$ K. Each solve stored 720 kJ with power imbalance below $3\times10^{-14}$ W. The localised pulse is a stress test outside uniform gain allocation. Through-flow equals the a-side final-link input less that side's share of centre storage. The unchanged air rise conceals unequal face responses.

**Asymmetric layer check.** From a to b use $(d,\lambda,\rho,c)=(0.06,0.3,500,1200)$ then $(0.04,1,2000,900)$ in m, W/(m K), kg/m³ and J/(kg K), respectively. The 50 mm depth cut gives $(R_a,R_b)=(0.166667,0.073333)$ m² K/W and $(K_a,K_b)=(30,78)$ kJ/(m² K). The 72.5 mm mass median gives 55 kg/m² per side, $(0.2125,0.0275)$ m² K/W and $(58.5,49.5)$ kJ/(m² K). Both retain 0.24 m² K/W and 108 kJ/(m² K). A separate steady 40-interval, 2.5 mm conduction grid with fixed faces 30 and 18 °C reproduced $12/0.24=50$ W/m² within $8\times10^{-12}$ W/m² and 19.375 °C at the mass cut. Independent insulated branches instead equilibrate to their respective prescribed temperatures with zero flux.

### Acceptance checks for future implementation

- Verify isothermal rest, closed-zone impulses, massless cut and massive cut, class weights and series R. Check zero outdoor sensitivity of the isolated cut under changing weather and dynamic exterior models. Reverse the stack and swap side data. Check invariance to record order, equivalent area subdivisions and valid patch splits. Exercise the invalid inputs in §2.
- Run separate convective, radiant, mixed, signed cooling and solar pulses with openings and unequal areas. Include one face, zero common $h_r$, disparate $h_c$ and rejected mixed $h_r$. Check both control paths, free float, uncapped setpoint and saturation. Compare full profiles, received powers and stored energy. For these small well-conditioned examples target $10^{-9}$ K and $10^{-8}$ W against unrounded solutions, with scale-aware roundoff checks for larger systems. These are engineering tolerances.
- Require unchanged legacy and multizone regressions and A3 conservation tests. Verify warm-up for added mass under §6.5.5.2 (at least two preceding weeks and negligible initial-state influence). For §7.3 alternatives use all six entries in §7.2.3 Table 27 (600, 640, 900, 940, 600FF, 900FF, despite the prose count of four), report §7.2.4 outputs and deviations against Tables 28–34, including monthly/annual needs, monthly operative means and hourly results for 4 January and 27 July. Existing BESTEST coverage is partial evidence. These cases do not isolate a paired same-zone slab. Keep the synthetic tests even if those cases pass.

## 8. Normative traceability and open decisions

**E** denotes EN ISO 52016-1:2017 throughout. Line references are to `utils.py` unless stated. Tests are existing evidence or coverage identified by inspection, not rerun here. [Test sources](../../tests/) include `test_iso52016_thermal_capacity.py` (capacity), `test_iso52016_per_surface_construction_class.py` (classes), `test_breeze_edilclima_rc.py` (A3), `test_multizone_partition_symmetry.py` (partition), `test_general.py` (coupled radiation) and `test_iso52016_bestest.py` (BESTEST).

| Functionality | Standard, edition | Clause or equation | Existing location | Normative evidence | Prior evidence | Proposed change | Uncertainty |
|---|---|---|---|---|---|---|---|
| Partition scope and cut | E | §6.5.6.3.1–2, .6–7, (42), A/B.12 | 1915, 4135, 8970, 10560 | Direct | A2 sensitivity, capacity tests | Explicit paired branches | Pair IDs and cut basis |
| Core links and storage | E | §6.5.7.2 (43)–(47b), A/B.13–14 | 4174, 4357, 4809 | Direct for prescribed weights | Classes, partition tests | Direct R and local class | Half-class selection |
| Films | E, ISO 13789:2017 | §6.5.7.2 → §9.5 of 13789, E §7.2.2.10 Table 25 | 1756, 2124, 2201 | E direct, general films inherited | Partition tests | Room films only | General input basis pending |
| Air and furniture | E | §§6.4.3, 6.5.11 (63), Note 2, A/B.17 | 9071, 9224, 10661, 10814 | Direct, legacy lump approximate | Capacity and A3 tests | Exclusive ownership | Embedded allowances |
| MRT, control and gains | E | (35)–(39), §§6.5.12–13, A/B.11 | 9095, 9730–9833, 9971, 10685, 11315–11418, 11556 | Direct for basic split | A2 probe, BESTEST | Shared face list | Custom solar categories |
| Longwave | E | (39), A/B.10, §7.3 | 3789, 9900–9914, 11485–11499 | Direct, conservation conditional | Coupled radiation test | Common coefficient | Alternative validation |
| Storage and flux output | E | (38)–(42), derived sum | 9336, 10070, 10135, 10929, 11745 | Derived physical identity | A3 replay and tests | Separate internal storage | Output conventions |
| Alternatives | E | §§7.2–7.3 | 8730, 5878–5935 | Procedure direct | BESTEST, documented skips and 640 cooling gap | Report deviations | No new option tested |
| Italian profile | UNI EN ISO 52016-1:2018/NA:2025 + EC 1-2026 | Corresponding national selections pending | `mapping.py` 78–80, 152–188 | Catalogue only | A2 input provenance | Separate profile | Text and active edition |

**Missing sources in priority order**

1. The Italian National Annex and its correction, with the applicable UNI adoption, are essential before implementing or claiming an Italian profile. Verify the partition, conversion, film, mass, gain and air/furniture choices and any affected clauses. They do not block a generic opt-in design.
2. [ISO 13789:2017](https://www.iso.org/standard/65713.html), *Thermal performance of buildings — Transmission and ventilation heat transfer coefficients — Calculation method*, §9.5, is useful for additional verification of general surface coefficients and essential before changing their normative derivation. It was absent locally. E §6.5.8.1 specifically discusses external opaque area and resistance. It does not settle a same-zone cut algorithm. Retain the existing coefficient source provisionally. Table 25 is directly verified in the context of verification cases.

**Questions for ENEA.** Which edition, correction and national selections were active? Which wall/floor records form paired net patches, with what stack order and cut? Do the reported classes and capacities describe the whole assembly or a portion, and does the air/furniture input include partition mass? Which faces and films enter operative control, longwave exchange and each gain distribution? Are cut temperatures or per-face heat flows available to distinguish a connected wall from independent halves?

**Comparison impact.** The historical A2 change of −907.87 kWh and hourly RMSE shift from 761.71 to 488.27 W combine altered storage location, film coupling and participating area. They cannot select a cut, mass class or exchange law. No A4 effect on A3 or EC700 is known. A physically verified option remains acceptable if disagreement increases. The 5% trigger has no role in acceptance.
