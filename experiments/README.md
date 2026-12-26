# Stationary point searches and proximal escape

[Section 6 of the report](https://teamfan.github.io/internship-smoothed-duality-gap/smoothed-duality-gaps.pdf) compares three objectives
from common starting points. The [configuration](config/report.json)
sets the master seed (20260709), dimensions, tolerances and reference
counts. The [implementation notes](IMPLEMENTATION.md) specify the random
streams, derivatives, proximal maps and endpoint tests.

## Running the experiments

Use Python 3.11 or later in a separate environment. From this directory,
install the package with its [pinned dependencies](pyproject.toml) and run
the tests.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

To reproduce Table 6.1 and Figures 6.1–6.3, run
`python -m sdg_report_experiments`. The solver starts each method at
160 Gaussian points in the affine problem and 256 scrambled Sobol points
in the box problem. Each endpoint is checked against an analytic catalog.
The standard run checks all six counts before writing the results.

The [recorded run](results/run_metadata.json) took 7.64 seconds on
Windows 11 with CPython 3.14. On macOS arm64 with CPython 3.11, affine
start 45 for the self-centered gap landed just inside the acceptance
tolerance, giving 160 accepted endpoints instead of 159. Both runs
recovered the same 15 affine roots and agreed on all 768 box endpoints.
Use `python -m sdg_report_experiments --no-strict` to record a comparison
in `results_local/` while preserving the archived run in `results/`.

## Working from the saved endpoints

The commands below read the archived results in `results/`. They can run
without repeating the optimization.

```bash
python -m sdg_report_experiments.reaudit
python src/coverage_budget.py
python src/cover_time.py
```

- [Box normalization](results/tables/box_normalization.csv) compares two
  residual scalings. The checks also reconstruct the starting points and
  store them with the problem matrices in [reported_inputs.npz](results/inputs/reported_inputs.npz).
- [Coverage by budget](results/tables/coverage_budget.csv) checks all
  1,248 endpoints and gives the expected number of distinct roots for
  each start budget in Table 6.2.
- [Cover times](results/tables/cover_time.csv) count subsets that reach
  every target in Table 6.3. Mean work weights each run's merit calls by
  the probability of reaching it in a random permutation. Blank time and
  cost fields mark target sets that the recorded runs cannot cover.
