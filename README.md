# Random Feature Methods for Meshfree PDE Solving

Code and reproducibility data for Caglar Uyulan's Research Square preprint, version 1, posted 1 December 2026. [Read the preprint](https://www.researchsquare.com/article/rs-11919828/v1) · [Version DOI](https://doi.org/10.21203/rs.3.rs-11919828/v1)

The method tests whether a change in the readout of a fixed random-feature PDE approximation provably decreases its squared continuum error. It evaluates both residuals, bounds unobserved components, and chooses a certified blend of the incumbent and proposed fields. The predictor stays in the original feature space.

## Run a verification

The recorded experiments used CPython 3.9.12. Start from the cloned repository root. Create and activate a virtual environment on your platform, then install the pinned numerical requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py quick
```

In Windows PowerShell, activate with `./.venv/Scripts/Activate.ps1`. The standard-library command `python -B reproduce.py integrity` checks the archive without installing numerical packages. The quick check verifies one square seed across nine cases, adverse arithmetic fixtures, the recorded square decisions, and the independent L-duct gain enclosure. It writes its reports to a new folder under `reproduced/`.

| To run | Command |
| --- | --- |
| All archived square pairs, independent arithmetic | `python -B reproduce.py arithmetic` |
| Full square experiment from its frozen protocol | `python -B reproduce.py square --workers 4` |
| Sensitivity, repeated updates, plane channel, adjoint and L-section experiments | `python -B reproduce.py extensions` |
| Regenerate figures from archived results | `python -B reproduce.py figures` |

## Numerical evidence

| Study | Recorded result | Artifact |
| --- | --- | --- |
| Square-domain experiment | 216 seed–case pairs. At cutoff 8, the two-residual rule admitted 163 nonzero steps and certified a positive full-step gain for 126 pairs. | [Protocol](revision_2/data/protocol.json) · [Trial table](revision_2/results/trials.csv) |
| Independent dyadic replay | 864 cutoff records and 3,840 manufactured step-floor inequalities passed with zero comparison tolerance. | [Replay report](revision_3/results/arithmetic_archive.json) |
| Variable diffusion | Refining the adjoint recovered 18 of 19 initially oracle-positive abstentions on the same 24 readout pairs. | [Adjoint records](revision_3/results/variable_adjoint.json) |
| L-shaped duct | The relative field error against the independently refined P1 reference went from 69.22% to 26.09%. A separate exact enclosure verified positive continuum gain. | [Field comparison](revision_3/results/lshape_comparison.json) · [Gain enclosure](revision_3/results/lshape_reference_duct_gain.json) |

![Six panels showing the L-duct reference, incumbent and corrected velocity, signed errors, and flow comparison](revision_3/figures/duct.png)

The duct is a numerical model of fully developed flow. Its field error, continuum gain and volumetric flow are different quantities. At the prescribed pressure gradient the certified field predicts 2.496 mL/min, while the independent continuum-flow enclosure is approximately 3.20985–3.21231 mL/min.

## Where to look

- [Method and certificate](docs/method.md) explains the two residual balls, the finite weight search, the adjoint check and the nonconvex-domain construction.
- [Reproduction guide](docs/reproduction.md) gives the full command sequence, environment, outputs and comparison rules.
- [Data and evidence map](docs/evidence.md) identifies the protocols, result fields, figures and corresponding preprint sections.
- [Citation metadata](CITATION.cff) records the version-specific article DOI.

`code/` contains shared feature, integration and finite-difference routines. `revision_2/` contains the square and plane-channel studies. `revision_3/` contains the subsequent independent replay, refined adjoint and L-section studies. These directory names identify implementation stages.
