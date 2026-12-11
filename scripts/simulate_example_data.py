"""Simulate the example dataset in input/dummy_mice_data.csv.

Each group's subjects are drawn from a multivariate normal distribution with that group's regional means, standard
deviations and inter-regional correlation matrix, all estimated from a template dataset (by default the original
dummy data, kept in tests/data/dummy_mice_data.csv). The two groups therefore really have different network
structures, without the few extreme subjects that dominate the template's correlations.

Usage:
    python scripts/simulate_example_data.py [--n-per-group 40] [--seed 2026] [--template ...] [--output ...]
"""

import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def simulate(template: pd.DataFrame, n_per_group: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group_col = template.columns[0]
    parts = []
    for group, rows in template.groupby(group_col, sort=False):
        x = rows.iloc[:, 1:].to_numpy(dtype=float)
        mean, sd, corr = x.mean(axis=0), x.std(axis=0, ddof=1), np.corrcoef(x.T)
        z = rng.multivariate_normal(np.zeros(len(mean)), corr, size=n_per_group)
        sim = pd.DataFrame(mean + sd * z, columns=template.columns[1:])
        sim.insert(0, group_col, group)
        parts.append(sim)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--template", default=os.path.join(ROOT, "tests", "data", "dummy_mice_data.csv"))
    parser.add_argument("--output", default=os.path.join(ROOT, "input", "dummy_mice_data.csv"))
    parser.add_argument("--n-per-group", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    data = simulate(pd.read_csv(args.template), args.n_per_group, args.seed)
    data.to_csv(args.output, index=False, float_format="%.6f")
    print(f"Wrote {args.output}: {len(data)} subjects, groups {data.iloc[:, 0].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
