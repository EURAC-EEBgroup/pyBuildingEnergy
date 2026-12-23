# Same-zone internal surfaces | Phase A4 review

The Rome input represents 347.36 m² of faces on partitions and floors between spaces assigned to one thermal zone. Phase A2 placed half the assembly's areal capacity on each mapped face and added these capacities to the air/furniture node. The actively resolved room faces total 322.38 m² before adding those internal faces. In the Phase A2 sensitivity, resolving the internal faces with insulated midplanes reduced heating by 907.87 kWh and hourly RMSE from 761.71 to 488.27 W. The active EC700 network still requires confirmation. [Phase A2 report](PHASE_A2_REPORT.md)

## Physical representation

ISO 52016-1:2017 §6.5.6.3.1 and Table A.12 allow internal partitions to be resolved, ignored or represented with default data. Informative Table B.12 defaults to omitting explicit partition data. The current benchmark's lumped capacity is a modelling choice. For explicitly resolved faces, §6.5.6.3.6, equation (42), uses the properties up to the middle of the construction and sets exterior convection, longwave exchange, shortwave absorption and sky forcing to zero at that cut. The internal face exchanges convection and longwave radiation with the room. For asymmetric constructions the standard permits estimating the cut at the middle of the mass. Confirm the project's adopted choices before selecting the model. Section 6.5.5.3 gives the area-weighted room surface temperature and §§6.5.7–6.5.8 specify nodal conductances, capacities and heat balances. [ISO 52016-1:2017](https://www.iso.org/standard/65696.html)

One physical assembly of area $A$ can expose two room faces of area $A$ each. Both contribute to the radiant area. Their combined capacity is $A\sum_\ell \rho_\ell c_\ell d_\ell$, in J/K. For insulated cuts in a symmetric assembly, each face gets half the construction resistance and half the mass. For asymmetric layers, derive each half from the actual layer depths on its side of the chosen cut, preserving layer order, $R_a+R_b=\sum_\ell d_\ell/\lambda_\ell$ and $C_a+C_b=A\sum_\ell \rho_\ell c_\ell d_\ell$. A full two-sided construction with one shared mass distribution is an independent comparator. It allows conduction across the cut when the face temperatures or forcing differ. For symmetric layers and identical forcing on both sides, the full assembly has zero midplane flux and gives the same solution as two independently insulated halves under the same discretisation.

## Zone equations

Let $i$ index exposed faces, including openings and both sides of same-zone assemblies, with surface temperature $T_i$. With $A_\Sigma=\sum_i A_i$, the basic ISO model uses the same face set for area-weighted mean radiant temperature and allocation of each radiant source.

$$
T_r=\frac{\sum_i A_i T_i}{A_\Sigma},\qquad
T_{op}=\frac{T_a+T_r}{2},\qquad
Q_{s,i}=\frac{A_i}{A_\Sigma}(1-f_{c,s})\Phi_s.
$$

Here $\Phi_s$ is sensible heating, internal or transmitted solar power in W, and $f_{c,s}$ is its convective fraction. The air receives $f_{c,s}\Phi_s$. At a face node, the implicit heat balance is

$$
\frac{A_i\kappa_i}{\Delta t}(T_i^t-T_i^{t-1}) =
A_i h_{ci}(T_a^t-T_i^t)
+ \sum_j G^r_{ij}(T_j^t-T_i^t)
+ \sum_k G_{ik}(T_k^t-T_i^t) + \sum_s Q_{s,i}.
$$

The $k$ sum represents construction links. An insulated cut has no crossing link. After multiplying surface equations by area, the air equation uses the same $A_i h_{ci}$ links with opposite sign, plus airflow, bridge terms where applicable and the convective source fractions. Use reciprocal conductive links $G_{ik}=G_{ki}$. With a common linearised $h_r$, the equivalent radiant exchange is $G^r_{ij}=h_r A_i A_j/A_\Sigma$. This matrix is symmetric, and its net zone exchange sums to zero. If distinct face coefficients are needed, verify reciprocity explicitly. The current coupled implementation uses an area-weighted equivalent $h_r$.

## Implementation and verification

- Both single-zone cores classify same-zone `INTERNAL` and `ADIABATIC` opaque surfaces as `AD` and assign no explicit nodes to them. They add $A\kappa$ to `C_int`. The resolved faces determine the radiant-temperature average and radiant source distribution. See `_single_zone_opaque_surface_iso_type`, `Number_of_nodes_element` and the two `C_int` assemblies. [utils.py](../../src/pybuildingenergy/source/utils.py)
- The coupled multizone solver resolves inter-zone partitions with two inside faces and one construction. Its per-zone `zone_rad_nodes` and `_add_zone_longwave_radiative_exchange` provide a reference for face indexing and conservation. The Phase A2 `explicit_internal_faces` variant emulates insulated cuts using the existing node machinery. [Coupled solver](../../src/pybuildingenergy/source/utils.py) · [Phase A2 variant](phase_a2.py)
- Verify a closed, isothermal zone with zero gains stays uniform, and check one-step energy conservation with fixed heating or an internal radiant pulse. Compare the node-by-node temperatures and stored energy to an independent implicit solve of a symmetric full slab and its two insulated halves.
- Use a layered asymmetric slab with different loads at each face to check layer orientation, resistance and total mass against an independent one-dimensional solution. Verify that only the shared assembly transfers heat across the midplane when its face forcings differ.
- Use two surfaces of unequal area with prescribed temperatures to verify the radiant average, individual gain allocations, convective links and symmetric radiant operator. Check face-order invariance and area splitting. Exercise pure radiant, pure convective and mixed sources, with both free-floating and capacity-limited control.
- Reconcile the physical assemblies and face areas from stable assembly or room-adjacency IDs before the Rome run. Include duplicate, missing, mismatched and partial-area pairs in mapping checks. Verify the total construction heat capacity from layer data and compare the selected representation against an independent implementation before interpreting EC700 residuals.
