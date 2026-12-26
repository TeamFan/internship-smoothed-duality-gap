"""Exact finite-population coverage curves from the common multistart design."""
from collections import Counter, defaultdict
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def residuals(x, y, inputs, config, family):
    """Independent vectorized residuals. Use bisection for the spectral equation."""
    c = config["constraint_rhs"]
    norm = lambda z: np.linalg.norm(z, axis=1)
    if family == "box_qp":
        q, r, beta = inputs["box_q"], inputs["box_r"], config["beta_x"]
        linear = r + y[:, None]*np.eye(len(q))[0]
        prox = np.clip((beta*x-linear)/(beta+q), 0, 1)
        hard = prox.copy()
        hard[:, 0] = c
        natural = x-np.clip(x-(q*x+linear), 0, 1)
        return np.maximum.reduce([abs(x[:, 0]-c)/(1+abs(c)), norm(natural)/(1+norm(x)),
                                  beta*norm(x-prox)/(1+beta*norm(x)),
                                  beta*norm(x-hard)/(1+beta*norm(x))])
    V, eig = inputs["V"], inputs["eigenvalues"]
    beta = config.get("beta_x", 5.)
    normal = V[:, 0]
    grad = norm(x)[:, None]**2*x-x @ inputs["M"]
    rhs = (beta*x-y[:, None]*normal) @ V
    lo = np.zeros(len(x))
    hi = norm(rhs/(beta-eig))**2
    for _ in range(90):
        mid = (lo+hi)/2
        u = rhs/(mid[:, None]+beta-eig)
        higher = norm(u)**2 > mid
        lo = np.where(higher, mid, lo)
        hi = np.where(higher, hi, mid)
    return np.maximum.reduce([abs(x @ normal-c)/(1+abs(c)),
                              norm(grad+y[:, None]*normal)/(1+norm(grad)+abs(y)),
                              beta*norm(x-u @ V.T)/(1+beta*norm(x)+abs(y))])


def point(row):
    return json.loads(row["x"])+[float(row["multiplier"])]


def main():
    config = json.loads((ROOT / "config/report.json").read_text())
    inputs = np.load(RESULTS / "inputs/reported_inputs.npz")
    summary = read("tables/branch_recovery_summary.csv")
    records = []
    for family in ("affine_rank_one", "box_qp"):
        rows = read(f"candidates/{family}_endpoints.csv")
        catalog = read(f"tables/{family}_catalog.csv")
        roots = np.array([point(r) for r in catalog])
        points = np.array([point(r) for r in rows])
        errors = residuals(points[:, :-1], points[:, -1], inputs, config[family], family)
        distances = np.linalg.norm(points[:, None]-roots, axis=2)
        groups = defaultdict(dict)
        starts = inputs[family+"_starts"]
        for row, err, d, z in zip(rows, errors, distances, points):
            i = int(row["start_id"])
            np.testing.assert_array_equal(starts[i], json.loads(row["initial"]))
            accepted = err <= 1e-7
            limit = 2e-5 if family == "box_qp" else 8e-5*(1+np.linalg.norm(z))
            match = accepted and d.min() <= limit
            key = catalog[d.argmin()]["oracle_id"] if match else "unmatched"
            assert accepted == (row["accepted"] == "True")
            assert match == (row["matched"] == "True") and key == row["oracle_id"]
            assert i not in groups[row["method"]]
            groups[row["method"]][i] = key
        for method, hits in groups.items():
            n = len(starts)
            assert set(hits) == set(range(n))
            counts = Counter(hits.values())
            counts.pop("unmatched", None)
            target = next(r for r in summary if r["family"] == rows[0]["family"] and r["method"] == method)
            assert len(counts) == int(target["distinct_roots"])
            assert sum(counts.values()) == int(target["accepted_endpoints"])
            for k in (16, 32, 64, 128, n):
                expected = sum(1-comb(n-h, k)/comb(n, k) for h in counts.values())
                records.append([family, method, n, k, f"{expected:.6f}", sum(h == 1 for h in counts.values())])
    with (RESULTS / "tables/coverage_budget.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["family", "method", "starts", "budget", "expected_roots", "singletons"])
        writer.writerows(records)


if __name__ == "__main__":
    main()
