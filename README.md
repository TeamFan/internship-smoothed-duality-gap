# Smoothed duality gaps beyond convexity

[Internship report](report/main.pdf) · [Download PDF](https://github.com/TeamFan/internship-smoothed-duality-gap/raw/refs/heads/main/report/main.pdf) · [LaTeX](report/main.tex) · [References](report/references.bib) · [Experiments](experiments/) · [Citation](CITATION.cff)

What does a zero smoothed duality gap certify when the objective is
weakly convex? I studied this question during my M2 internship at Télécom
Paris, LTCI, supervised by Olivier Fercoq.

For a proper lower semicontinuous ρ-weakly convex objective with affine
equalities, the self-centered gap vanishes exactly at the KKT pairs when
βₓ > ρ and βᵧ > 0. Its two terms control infeasibility and a proximal
fixed-point residual.

![Feasibility and proximal terms of the self-centered gap](report/figures/sdg_decomposition_schematic.png)

The [pointwise threshold](report/sections/04_thresholds.tex) is the
least curvature at which a quadratic supports the Lagrangian globally at
the candidate. Below this threshold a local inner solve started at the
candidate can return a false zero. At a genuine KKT point, a feasible
perturbation followed by a constrained proximal step can exhibit a lower
objective value and rule out global optimality.

## Finding stationary points

The experiments compare three search objectives against complete analytic
catalogs. The choice depends on which points the search should find.

| Search objective | Affine roots found | Box roots found | Starts for a 95% chance of finding all eight box minima |
| --- | ---: | ---: | ---: |
| Self-centered gap | 15/15 | 27/27 | 160 |
| Proximal residual | 15/15 | 10/27 | 85 |
| KKT residual | 15/15 | 16/27 | 230 |

The [root counts](experiments/results/tables/branch_recovery_summary.csv)
use 160 affine starts and 256 box starts per method. The
[probabilities](experiments/results/tables/cover_time.csv) refer to a
uniform random order of those recorded starts. For example, the gap
search reached 101 accepted box endpoints representing all 27 branches.

## Reproduction

Run `latexmk -cd -pdf report/main.tex` from the repository root. The
report reads its numerical tables and figures from [experiments/results](experiments/results/).
The [experiment guide](experiments/README.md) gives the environment,
commands and acceptance tests. To draw the four explanatory figures
using that environment, run the following from the repository root.

```bash
cd report
python scripts/make_sdg_schematic.py
python scripts/make_affine_quartic_geometry.py
python scripts/make_threshold_diagnostics.py
python scripts/make_proximal_escape_schematic.py
```
