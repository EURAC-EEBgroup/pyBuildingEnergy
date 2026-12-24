# BREEZE | Layer-dependent discretisation study

The source inspection found fixed opaque, ground and transparent construction meshes in the ISO 52016 engine. Per-surface classes move capacity between prescribed nodes. Related variable layer counts in the storage-system modules serve water tanks. Phase A4b retains cut-to-room material portions for internal walls and floors, and the face and cut roles use the first and last allocated rows. The node conductance and capacity arrays still have fixed widths. A future adapter can use the existing branch topology, area and energy accounting while returning a different set of node capacities and links.

## Candidate method

Mazzarella, Scoccia, Colombo and Motta (2020), §3.2.2, Eqs. (15)–(18) and Figures 4–5, compare the fixed ISO mesh with material-dependent storage nodes. For a solid layer $j$ of thickness $d_j$, conductivity $\lambda_j$, density $\rho_j$ and specific heat $c_j$, the paper uses $Fo_j=\lambda_j\Delta t/(\rho_j c_j d_j^2)$. It targets $Fo_{ref}=0.5$ for hourly calculations. The node count is essentially $\max(1,\lceil\sqrt{Fo_{ref}/Fo_j}\rceil)$. Preserve the paper's near-integer rounding convention if reproducing its examples. Put one capacity $\rho_j c_j d_j/N_j$ at each sublayer centre. Compute core links from the series resistance between centres, with half-cell distances at interfaces or the surface. The two boundary nodes have zero capacity in the solid-wall example. The paper's multilayer comparisons show smaller deviations against the harmonic solution for its walls, and its conclusions identify remaining timestep error that spatial refinement alone cannot remove. [Mazzarella et al., Energy and Buildings 210, 109758](https://doi.org/10.1016/j.enbuild.2020.109758)

Require the ordered layer thickness, conductivity, density and specific heat, with the input period and the timestep defined separately. First support plane homogeneous solid layers within an opaque assembly. Retain the A4b material sums, side order and insulation at the declared cut. Defer cavities, contact resistance, thermal bridges, variable properties and national presets. The candidate's required data exceed the full R, capacity and class sufficient for the fixed ISO mesh.

## Bounded verification

1. Implement a standalone branch mesh builder returning an ordered nodal capacity vector and positive link resistances. Compare summed capacity and resistance with material totals and verify the zero-frequency steady solution. Include a thin layer on either side of a thick layer and a layer split at the cut.
2. Derive a homogeneous adiabatic-slab reference from the one-dimensional harmonic heat equation. With angular frequency $\omega$ and $\gamma=\sqrt{i\omega\rho c/\lambda}$, the surface heat flux per unit imposed surface-temperature amplitude is $Y=\lambda\gamma\tanh(\gamma d)$ for an insulated back face. Compare amplitude and phase at 24 h and at a shorter period to exercise timestep sensitivity.
3. Use ordered complex transfer matrices for an asymmetric two-layer wall with fixed boundary temperatures or films, following the homogeneous-layer and assembled-element method in ISO 13786:2007 §§6.2–6.5. Compare complex surface admittances, transmitted flux, phase lag and mean flux. Reverse the stack, then test a mirrored connected assembly with symmetric forcing against two insulated halves on matching meshes. Solve the discrete harmonic system separately from a time-marched test to isolate spatial and temporal error.
4. Integrate with A4b only after the standalone checks pass. Use the same insulated and room boundary roles, capacity ownership and gain routing. Run the existing fixed-mesh regression and the applicable §7.2 cases for an EN ISO 52016-1 §7.3 alternative and report the deviations.

## Available references

| Local edition | Publication | Use |
| --- | --- | --- |
| DIN EN ISO 13786:1999-12 | DIN December 1999, adopting EN ISO 13786:1999 of September 1999 | Older harmonic method reference. Front matter and scope identified. |
| DIN EN ISO 13786:2008-04 | DIN April 2008, adopting EN ISO 13786:2007 of December 2007 | §§6.2–6.5 identify the plane-layer and assembly matrices for the proposed independent check. |
| UNI EN ISO 13786:2008 | UNI May 2008, effective 22 May, adopting the same December 2007 EN edition | Italian publication of the older reference, identified from front matter. |

ISO 13786:2017 (June 2017, corrected March 2018) is useful for settling any edition-specific harmonic result conventions before labelling comparisons to that edition. The available editions provide a basis for analytical testing. Their technical equivalence to the latest edition was not assumed. [ISO catalogue](https://www.iso.org/standard/65711.html)

The paper points to online supplementary material. No associated calculation workbook was found in the local standards listing. The older EPB Center spreadsheet is a possible later check for a specific result. The current Italian National Annex and corrigendum are needed before selecting or claiming a national method. The paper is independent scientific evidence for this candidate discretisation.
