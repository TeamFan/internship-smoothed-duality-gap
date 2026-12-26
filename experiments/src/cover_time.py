"""Finite-design probabilities and expected evaluation counts at first full coverage."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import comb
import csv

if __package__:
    from .coverage_budget import RESULTS, read
else:
    from coverage_budget import RESULTS, read


@lru_cache(maxsize=None)
def coverage(n, counts):
    """Coefficient of each subset size, normalized by its total number of subsets."""
    if any(h < 0 for h in counts) or sum(counts) > n:
        raise ValueError("hit counts must be nonnegative and disjoint")
    if 0 in counts:
        return (Fraction(0),)*(n+1)
    outside = n-sum(counts)
    poly = [comb(outside, k) for k in range(outside+1)]
    for h in counts:
        next_poly = [0]*(len(poly)+h)
        for j in range(1, h+1):
            mass = comb(h, j)
            for k, coef in enumerate(poly):
                next_poly[k+j] += mass*coef
        poly = next_poly
    return tuple(Fraction(a, comb(n, k)) for k, a in enumerate(poly))


def completion(hits, costs, targets):
    """Return the CDF of the stopping index, its expectation and work in objective calls."""
    if len(hits) != len(costs) or not hits or not targets:
        raise ValueError("a nonempty design, one cost per start and a target set are required")
    n = len(hits)
    freq = Counter(hits)
    counts = tuple(sorted(freq[k] for k in targets))
    cdf = coverage(n, counts)
    if cdf[-1] == 0:
        return cdf, None, None
    expected_starts = sum(1-p for p in cdf[:-1])
    by_class = Counter()
    for hit, cost in zip(hits, costs):
        by_class[freq[hit] if hit in targets else 0] += cost
    expected_calls = Fraction(0)
    for size, total in by_class.items():
        # A given start is used unless the preceding starts already cover every target.
        remaining = list(counts)
        if size:
            remaining.remove(size)
            remaining.append(size-1)
        earlier = coverage(n-1, tuple(sorted(remaining)))
        expected_calls += total * (1-sum(earlier)/n)
    return cdf, expected_starts, expected_calls


def main():
    fields = ["family", "method", "target", "branches", "starts", "calls",
              "p32", "p64", "p128", "p_full", "starts95", "mean_starts", "mean_calls"]
    with (RESULTS/"tables/cover_time.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        for family in ("affine_rank_one", "box_qp"):
            records = read(f"candidates/{family}_endpoints.csv")
            catalog = read(f"tables/{family}_catalog.csv")
            all_roots = {r["oracle_id"] for r in catalog}
            minima = {r["oracle_id"] for r in catalog if "minimum" in r["type"]}
            for method in dict.fromkeys(r["method"] for r in records):
                group = [r for r in records if r["method"] == method]
                hits = [r["oracle_id"] if r["matched"] == "True" else None for r in group]
                calls = [int(r["nfev"]) for r in group]
                for label, target in [("all", all_roots), ("minima", minima)]:
                    cdf, starts, work = completion(hits, calls, target)
                    q95 = next((k for k, p in enumerate(cdf) if p >= Fraction(95, 100)), "")
                    writer.writerow([family, method, label, len(target), len(hits), sum(calls),
                                     *[f"{float(cdf[i]):.10g}" for i in (32, 64, 128, -1)],
                                     q95, *["" if x is None else f"{float(x):.6f}"
                                            for x in (starts, work)]])


if __name__ == "__main__":
    main()
