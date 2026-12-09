"""Graph analysis of the group networks: measures, within-group uncertainty, permutation tests, CSV output.

The method is described in docs/graph_measures.md ("Analysis and statistics").
"""

import itertools
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import delayed

from .base_classes import MeasuresConfig, NetworkBuild, Setup
from .console import parallel_map
from .data_importer import PetData
from .mbn_builder import build_group_network
from .mbn_measures import (
    MEASURES,
    NetworkMeasures,
    compute_network_measures,
    density_curve_measures,
    global_measures,
    nodal_measures,
)
from .mbn_statistics import adjust_pvalues

logger = logging.getLogger(__name__)

FAMILY_GLOBAL = "global"
FAMILY_AUC = "density_auc"
FAMILY_NODAL = "nodal"


@dataclass
class GraphAnalysisResult:
    groups: List[str]
    regions: List[str]
    observed: Dict[str, NetworkMeasures]  # group -> measures of its network
    samples: Dict[str, List[NetworkMeasures]]  # group -> measures of its sampled/bootstrap networks
    nulls: Dict[Tuple[str, str], List[Tuple[NetworkMeasures, NetworkMeasures]]]  # pair -> permuted (a, b) measures
    tables: Dict[str, pd.DataFrame]
    config: MeasuresConfig


def run_graph_analysis(
    data: PetData,
    build: NetworkBuild,
    regions: Sequence[str],
    setup: Setup,
    config: Optional[MeasuresConfig] = None,
    make_figures: bool = True,
) -> GraphAnalysisResult:
    """Compute all graph measures, compare the groups and write tables (and figures) to config.output_dir."""
    config = config or MeasuresConfig()
    groups = [str(name) for _, name in data]
    regions = [str(r) for r in regions]
    rng = np.random.default_rng(config.seed)

    logger.info("Computing graph measures of the group networks")
    observed = {
        g: compute_network_measures(build.networks[:, :, i], build.raw_networks[:, :, i], config, seed=config.seed)
        for i, g in enumerate(groups)
    }

    samples = _sample_distributions(data, build, groups, setup, config, rng)

    nulls = {}
    for a, b in itertools.combinations(range(len(groups)), 2):
        nulls[(groups[a], groups[b])] = _permutation_null(
            data[a][0], data[b][0], setup, config, rng, f"Permutations {groups[a]} vs {groups[b]}"
        )
        logger.info(f"Permutation test {groups[a]} vs {groups[b]} done ({config.n_permutations} permutations)")

    tables = make_tables(groups, regions, observed, samples, nulls, config)
    result = GraphAnalysisResult(groups, regions, observed, samples, nulls, tables, config)

    os.makedirs(config.output_dir, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(os.path.join(config.output_dir, f"{name}.csv"), index=False)
    logger.info(f"Graph measure tables written to {config.output_dir}")

    if make_figures:
        from .mbn_measures_plot import plot_graph_analysis

        plot_graph_analysis(result)
    return result


# --------------------------------------------------------------------------------------------------------------------
# Sampling distributions and permutation nulls
# --------------------------------------------------------------------------------------------------------------------
def _parallel(config: MeasuresConfig, tasks, description: str, total: int) -> list:
    return parallel_map(tasks, config.n_workers, description, total)


def _sample_distributions(data, build, groups, setup, config, rng) -> Dict[str, List[NetworkMeasures]]:
    samples = {}
    n_dist = config.n_distribution_samples
    for i, g in enumerate(groups):
        if build.samples is not None:
            n_avail = build.samples.shape[1]
            idx = rng.choice(n_avail, size=min(n_dist, n_avail), replace=False)
            n = build.networks.shape[0]
            seeds = rng.integers(2**31 - 1, size=len(idx))
            samples[g] = _parallel(
                config,
                (
                    delayed(compute_network_measures)(
                        build.samples[:, k, i].reshape(n, n), build.raw_samples[:, k, i].reshape(n, n), config, int(s)
                    )
                    for k, s in zip(idx, seeds)
                ),
                f"Measures of {len(idx)} MS networks of {g}",
                len(idx),
            )
        else:
            seeds = rng.integers(2**31 - 1, size=n_dist)
            samples[g] = _parallel(
                config,
                (delayed(_bootstrap_task)(data[i][0], setup, config, int(s)) for s in seeds),
                f"Measures of {n_dist} bootstrap networks of {g}",
                n_dist,
            )
    return samples


def _bootstrap_task(x, setup, config, seed) -> NetworkMeasures:
    rng = np.random.default_rng(seed)
    rows = rng.integers(x.shape[0], size=x.shape[0])
    network, raw = build_group_network(x[rows], setup, seed=int(rng.integers(2**31 - 1)))
    return compute_network_measures(network, raw, config, seed)


def _permutation_task(xa, xb, setup, config, seed) -> Tuple[NetworkMeasures, NetworkMeasures]:
    rng = np.random.default_rng(seed)
    pooled = np.vstack([xa, xb])
    perm = rng.permutation(pooled.shape[0])
    pa, pb = pooled[perm[: xa.shape[0]]], pooled[perm[xa.shape[0] :]]
    out = []
    for x in (pa, pb):
        network, raw = build_group_network(x, setup, seed=int(rng.integers(2**31 - 1)))
        out.append(compute_network_measures(network, raw, config, seed))
    return out[0], out[1]


def _permutation_null(xa, xb, setup, config, rng, description) -> List[Tuple[NetworkMeasures, NetworkMeasures]]:
    seeds = rng.integers(2**31 - 1, size=config.n_permutations)
    tasks = (delayed(_permutation_task)(xa, xb, setup, config, int(s)) for s in seeds)
    return _parallel(config, tasks, description, config.n_permutations)


# --------------------------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------------------------
def permutation_pvalue(observed_diff: float, null_diffs: np.ndarray) -> float:
    """Two-sided permutation p-value, (1 + #{|null| >= |observed|}) / (1 + #valid permutations)."""
    null_diffs = np.asarray(null_diffs, dtype=float)
    null_diffs = null_diffs[np.isfinite(null_diffs)]
    if not np.isfinite(observed_diff) or null_diffs.size == 0:
        return np.nan
    extreme = np.sum(np.abs(null_diffs) >= np.abs(observed_diff) - 1e-12)
    return float((1 + extreme) / (1 + null_diffs.size))


def _interval(values: np.ndarray, level: float) -> Tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return float(np.mean(values)), float(np.std(values, ddof=1)) if values.size > 1 else np.nan, float(lo), float(hi)


def _getters():
    """(family, measure, extractor) for every scalar or per-region quantity that is tested."""
    for m in global_measures():
        yield FAMILY_GLOBAL, m.name, (lambda nm, k=m.name: nm.global_values[k])
    for m in density_curve_measures():
        yield FAMILY_AUC, m.name, (lambda nm, k=m.name: nm.auc.get(k, np.nan))
    for m in nodal_measures():
        yield FAMILY_NODAL, m.name, (lambda nm, k=m.name: nm.nodal_values[k])


def make_tables(groups, regions, observed, samples, nulls, config) -> Dict[str, pd.DataFrame]:
    level = config.ci_level
    rows_global, rows_nodal, rows_samples, rows_curves = [], [], [], []

    for g in groups:
        for family, name, get in _getters():
            obs = np.atleast_1d(get(observed[g]))
            dist = np.array([np.atleast_1d(get(s)) for s in samples[g]]) if samples[g] else np.empty((0, obs.size))
            for r in range(obs.size):
                mean, sd, lo, hi = _interval(dist[:, r] if dist.size else [], level)
                row = {
                    "family": family,
                    "group": g,
                    "measure": name,
                    "label": MEASURES[name].label + (" AUC" if family == FAMILY_AUC else ""),
                    "kind": MEASURES[name].kind,
                    "value": float(obs[r]),
                    "sample_mean": mean,
                    "sample_sd": sd,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_samples": len(samples[g]),
                }
                if family == FAMILY_NODAL:
                    rows_nodal.append({**row, "region": regions[r]})
                else:
                    rows_global.append(row)
            if family != FAMILY_NODAL:
                for k, v in enumerate(dist[:, 0] if dist.size else []):
                    rows_samples.append({"family": family, "group": g, "sample": k, "measure": name, "value": v})

        for m in density_curve_measures():
            obs_curve = observed[g].curves.get(m.name)
            if obs_curve is None:
                continue
            dist = np.array([s.curves[m.name] for s in samples[g]]) if samples[g] else None
            for d_idx, d in enumerate(config.densities):
                mean, sd, lo, hi = _interval(dist[:, d_idx] if dist is not None else [], level)
                rows_curves.append(
                    {
                        "group": g,
                        "measure": m.name,
                        "label": m.label,
                        "density": d,
                        "value": obs_curve[d_idx],
                        "sample_mean": mean,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )

    rows_tests, rows_null = [], []
    for (a, b), perm in nulls.items():
        for family, name, get in _getters():
            va, vb = np.atleast_1d(get(observed[a])), np.atleast_1d(get(observed[b]))
            null = np.array([np.atleast_1d(get(pb)) - np.atleast_1d(get(pa)) for pa, pb in perm])
            for r in range(va.size):
                diff = float(vb[r] - va[r])
                nd = null[:, r] if null.size else np.array([])
                finite = nd[np.isfinite(nd)]
                null_mean = float(np.mean(finite)) if finite.size else np.nan
                null_sd = float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan
                z = (diff - null_mean) / null_sd if null_sd and np.isfinite(null_sd) and null_sd > 0 else np.nan
                rows_tests.append(
                    {
                        "family": family,
                        "measure": name,
                        "region": regions[r] if family == FAMILY_NODAL else "",
                        "group_a": a,
                        "group_b": b,
                        "value_a": float(va[r]),
                        "value_b": float(vb[r]),
                        "difference": diff,
                        "null_mean": null_mean,
                        "null_sd": null_sd,
                        "z": z,
                        "p_value": permutation_pvalue(diff, nd),
                        "n_permutations": int(finite.size),
                    }
                )
            if family != FAMILY_NODAL:
                for k, d in enumerate(null[:, 0] if null.size else []):
                    rows_null.append({"family": family, "group_a": a, "group_b": b, "permutation": k, "measure": name,
                                      "difference": d})

    tests = pd.DataFrame(rows_tests)
    if not tests.empty:
        # Correction families: all global measures; all AUCs; each nodal measure across regions (all group pairs).
        family_key = np.where(tests["family"] == FAMILY_NODAL, tests["family"] + ":" + tests["measure"], tests["family"])
        tests["q_value"] = np.nan
        for key in pd.unique(family_key):
            sel = (family_key == key) & np.isfinite(tests["p_value"].to_numpy())
            if sel.any():
                tests.loc[sel, "q_value"] = adjust_pvalues(tests.loc[sel, "p_value"].to_numpy(), config.correction_type)
        tests["significant"] = tests["q_value"] < config.alpha
        tests.insert(1, "label", [MEASURES[m].label for m in tests["measure"]])

    return {
        "global_measures": pd.DataFrame(rows_global),
        "nodal_measures": pd.DataFrame(rows_nodal),
        "density_curves": pd.DataFrame(rows_curves),
        "measure_samples": pd.DataFrame(rows_samples),
        "group_comparisons_global": tests[tests["family"] != FAMILY_NODAL].drop(columns="region")
        if not tests.empty
        else tests,
        "group_comparisons_nodal": tests[tests["family"] == FAMILY_NODAL] if not tests.empty else tests,
        "permutation_null": pd.DataFrame(rows_null),
    }
