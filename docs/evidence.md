# Data and evidence map

## Article identification

Caglar Uyulan, *Random Feature Methods for Meshfree PDE Solving*, Research Square, version 1, 1 December 2026. The version DOI is 10.21203/rs.3.rs-11919828/v1. The accessible publisher PDF has a cover page, then the manuscript. Its abstract and Sections 3–7 identify the square, arithmetic, variable-adjoint and L-duct results in this repository. [Research Square v1](https://www.researchsquare.com/article/rs-11919828/v1) · [Crossref version record](https://api.crossref.org/works/10.21203%2Frs.3.rs-11919828%2Fv1)

## Inputs and outputs

| Experiment | Input and mechanism | Recorded output |
| --- | --- | --- |
| Square comparisons, Sections 3–5 | [Frozen case, seed and cutoff settings](../revision_2/data/protocol.json) and [operator definitions](../revision_2/code/problems.py) | [Full structured record](../revision_2/results/study.json) and [trial-level CSV](../revision_2/results/trials.csv) |
| Square references, Section 4 | Independently assembled finite-difference operators, refined grid comparisons and a prescribed-load sine tail | [Reference grids](../revision_2/results/reference_grids.json) and [study readback](../revision_2/results/study_validation.json) |
| Support and sensitivity, Section 5 | Matched-information comparisons, continuous support diagnostic, declared hyperparameter variations and repeated fixed-dictionary updates | [Support](../revision_3/results/support_diagnostics.json), [sensitivity](../revision_2/results/sensitivity.json), [iterations](../revision_2/results/iterations.json) |
| Variable diffusion, Section 5.4 | Same 24 candidate pairs at the primary cutoff with five adjoint treatments | [Adjoint diagnostics](../revision_3/results/variable_adjoint.json) |
| Plane channel, Section 6 | [One-dimensional pressure-driven profile protocol](../revision_2/data/channel_protocol.json) | [Plane-channel results](../revision_2/results/channel.json) |
| L section, Section 7 | [Fixed-feature protocol](../revision_3/data/lshape_protocol.json) and [unrepresented manufactured case](../revision_3/data/lshape_extension.json) | [Certificates](../revision_3/results/lshape_certificate.json) and [manufactured extension](../revision_3/results/lshape_manufactured_extension.json) |
| Independent L reference, Section 7 | P1 triangulations with an equilibrated flux and exact integration of the published readout direction | [Refinement levels](../revision_3/results/lshape_reference.json), [P1 fields](../revision_3/results/lshape_reference_fields.npz), [continuum gain enclosure](../revision_3/results/lshape_reference_duct_gain.json) |
| Arithmetic audit, Section 3.2 | Reconstruction from the stored bits with independent interval operations and adversarial arithmetic probes | [Full independent replay](../revision_3/results/arithmetic_archive.json) and [edge and channel checks](../revision_3/results/arithmetic_edges.json) |

## Interpreting the records

- The square archive records the dictionary and both readouts for each case and seed. Hexadecimal strings determine the stored binary64 numbers. A certified step represents their exact affine combination. The cutoff table contains repeated decisions on the same pair.
- An accepted correction has a positive verified lower gain. The CSV includes several rules per cutoff. The 3,840 manufactured inequalities are comparisons across rules and cutoffs on 192 analytic pairs. The other 24 pairs have a prescribed load and a numerical reference.
- The L-reference NPZ stores coordinate arrays, the manufactured and duct solutions, and the duct flux potential. Array indices are ordered as $(y,x)$. NaNs mark grid points outside the L section. Its exact gain check reads the stored polynomial readouts independently.
- The field comparison against P1 is a numerical diagnostic. The continuum gain and flow bounds come from exact rational integrations and the complementary flux estimate. The reflected endpoint has a negative continuum gain. Two manufactured L cases remain abstentions under the tested bounds.
- Timings and environment fields describe the archived runs. They are useful for reproduction and workload comparison. The paper's observations apply to the selected operators, features, geometries and proof conditions.

The experiment draft's machine-readable [bibliography](references.json) records the sources used by the computations and technical explanations. The versioned preprint is the authoritative publication record.
