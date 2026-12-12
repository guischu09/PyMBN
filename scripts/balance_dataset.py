"""Balance the groups of a PyMBN input CSV once, before the MS scheme (reproducible from --seed).

  --method adasyn      : synthetic subjects (ADASYN, He et al. 2008) for the groups smaller than --target, up to it
  --method undersample : random undersampling of the groups larger than --target, down to it

Groups on the other side of the target are left unchanged. Output has the input's format (group in the first column,
then one column per region). Synthetic subjects then count as real subjects in the bootstrap and permutation tests.

ADASYN is implemented here (numpy/scikit-learn) rather than imported: imbalanced-learn rounds the per-subject counts
independently, which generates nothing when few subjects must be added to a group of dozens (77 -> 100).
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def adasyn_group(X: np.ndarray, y: np.ndarray, group: str, n_new: int, k: int, rng) -> np.ndarray:
    """n_new synthetic subjects of `group`; more of them near subjects whose neighbours belong to other groups."""
    Xg = X[y == group]
    idx_all = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(Xg, return_distance=False)[:, 1:]
    hardness = (y[idx_all] != group).mean(axis=1)
    if hardness.sum() == 0:
        hardness = np.ones(len(Xg))
    share = hardness / hardness.sum() * n_new
    counts = np.floor(share).astype(int)
    order = np.argsort(-(share - counts))
    counts[order[: n_new - counts.sum()]] += 1  # largest remainder: exactly n_new in total
    idx_same = NearestNeighbors(n_neighbors=min(k, len(Xg) - 1) + 1).fit(Xg).kneighbors(Xg, return_distance=False)[:, 1:]
    new = []
    for i, c in enumerate(counts):
        for _ in range(c):
            j = rng.choice(idx_same[i])
            new.append(Xg[i] + rng.random() * (Xg[j] - Xg[i]))
    return np.asarray(new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["adasyn", "undersample"], required=True)
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--n-neighbors", type=int, default=5)
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    group_col = df.columns[0]
    y = df[group_col].astype(str).to_numpy()
    X = df.drop(columns=group_col).to_numpy(float)
    rng = np.random.default_rng(a.seed)
    groups = list(dict.fromkeys(y))  # order of first appearance
    print("before:", {g: int((y == g).sum()) for g in groups})

    keep, extra_X, extra_y = np.ones(len(y), bool), [], []
    for g in groups:
        n = int((y == g).sum())
        if a.method == "adasyn" and n < a.target:
            new = adasyn_group(X, y, g, a.target - n, a.n_neighbors, rng)
            extra_X.append(new)
            extra_y += [g] * len(new)
        elif a.method == "undersample" and n > a.target:
            rows = np.flatnonzero(y == g)
            drop = rng.choice(rows, size=n - a.target, replace=False)
            keep[drop] = False

    out = pd.concat(
        [df[keep], pd.DataFrame(np.vstack(extra_X), columns=df.columns[1:]).assign(**{group_col: extra_y})[df.columns]]
        if extra_X else [df[keep]],
        ignore_index=True,
    )
    out = pd.concat([out[out[group_col].astype(str) == g] for g in groups], ignore_index=True)  # keep group order
    out.to_csv(a.out, index=False)
    print("after: ", {g: int((out[group_col] == g).sum()) for g in groups})


if __name__ == "__main__":
    main()
