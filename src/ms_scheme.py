from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from joblib import Parallel, delayed

from .ms_config import MSConfig, Representative, SamplingType
from .console import track
from .inputs import PetData
from .mbn_statistics import (
    compute_network_weights,
    multiple_comparison_correction,
    threshold_correction,
)


@dataclass
class MSComputations:
    """The sampled networks of every group: (n_vois**2, n_samples, n_groups) arrays."""

    weights_corrected: np.ndarray
    pval_corrected: np.ndarray
    weights_noncorrected: np.ndarray
    pval_noncorrected: np.ndarray


def compute_ms(data: PetData, setup: MSConfig) -> MSComputations:
    (
        weights_corrected,
        pval_corrected,
        weights_noncorrected,
        pval_noncorrected,
        prob_mat,
    ) = multiple_sampling_scheme(data, setup)

    n_classes = len(data)
    # Eq. 5: retain an edge only if its probability of occurrence exceeds theta
    binary_map = prob_mat > setup.theta

    # Apply threshold with probability map to all generated (corrected) matrices
    for n in range(n_classes):
        mask = binary_map[:, :, n].ravel()
        weights_corrected[~mask, :, n] = 0
        pval_corrected[~mask, :, n] = 1

    return MSComputations(weights_corrected, pval_corrected, weights_noncorrected, pval_noncorrected)


def multiple_sampling_scheme(
    data: PetData, setup: MSConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_classes = len(data)
    n_workers = int(getattr(setup, "n_workers", 1))

    # One seed per group drawn from the global RNG, so results are reproducible
    # regardless of whether groups are processed sequentially or in parallel workers.
    seeds = np.random.randint(0, 2**31 - 1, size=n_classes)

    # Per-sample progress bars only make sense when the groups run in this process.
    output = Parallel(n_jobs=n_workers)(
        delayed(sample_data)(data[c], setup, seed=int(seeds[c]), progress=n_workers == 1) for c in range(n_classes)
    )

    weights_corrected, pval_corrected, weights_noncorrected, pval_noncorrected, prob_mat = zip(*output)
    return (
        np.stack(weights_corrected, axis=-1),
        np.stack(pval_corrected, axis=-1),
        np.stack(weights_noncorrected, axis=-1),
        np.stack(pval_noncorrected, axis=-1),
        np.stack(prob_mat, axis=-1),
    )


def sample_data(
    data_group: tuple, setup: MSConfig, seed: Optional[int] = None, progress: bool = True, exact_pvalues: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate setup.n_samples networks for one group (Algorithm 1, lines 2-6, plus the Pmap of Eq. 3).

    Returns flattened (n_vois**2, n_samples) arrays of corrected/non-corrected weights and
    p-values, and the (n_vois, n_vois) probability map.

    With ``exact_pvalues=False`` the networks are the same, but p-values that cannot be significant are reported as
    1 (much faster; see mbn_statistics.pearson_correlation). For callers that only use the networks.
    """
    if seed is not None:
        np.random.seed(seed)

    n_vois = data_group[0].shape[1]

    acc_weights_corrected = np.zeros((n_vois**2, setup.n_samples))
    acc_pval_corrected = np.zeros((n_vois**2, setup.n_samples))
    acc_weights_noncorrected = np.zeros((n_vois**2, setup.n_samples))
    acc_pval_noncorrected = np.zeros((n_vois**2, setup.n_samples))
    prob_mat = np.zeros((n_vois, n_vois))

    x = data_group[0]
    n_rows = x.shape[0]

    # Draw every sample's subjects first (same random sequence as drawing them one at a time).
    rows = [gen_rows(setup, n_rows) for _ in range(setup.n_samples)]

    # Samples of equal size are processed together as a stack (bootstrap samples always are).
    batches = _batches(rows, BATCH_SIZE)
    description = f"{setup.n_samples} {setup.random_type} networks of {data_group[1]}"
    for idx in track(batches, description, disable=not progress):
        gen_data = x[np.stack([rows[k] for k in idx])]  # (batch, subjects, regions)

        # Compute network weights (e.g Pearson correlation), Eq. 1
        weights, pvalue = compute_network_weights(gen_data, setup, None if exact_pvalues else setup.alpha)

        # Apply multiple comparison correction (e.g. fdr, bonferroni)
        weights_corrected, pvalue_corrected = multiple_comparison_correction(weights, pvalue, setup)

        # Apply the absolute weight threshold defined in setup.threshold
        weights_corrected, pvalue_corrected = threshold_correction(weights_corrected, pvalue_corrected, setup)

        # Accumulate corrected weights for each sample
        acc_weights_corrected[:, idx] = weights_corrected.reshape(len(idx), -1).T
        acc_pval_corrected[:, idx] = pvalue_corrected.reshape(len(idx), -1).T

        # Accumulate non corrected weights (raw M^k used by the representative criteria)
        acc_weights_noncorrected[:, idx] = weights.reshape(len(idx), -1).T
        acc_pval_noncorrected[:, idx] = pvalue.reshape(len(idx), -1).T

        # Accumulate binary maps, Eq. 3
        prob_mat += (weights_corrected != 0).sum(axis=0)

    # Normalize prob_mat
    prob_mat = prob_mat / setup.n_samples
    return (
        acc_weights_corrected,
        acc_pval_corrected,
        acc_weights_noncorrected,
        acc_pval_noncorrected,
        prob_mat,
    )


def ms_group_network(
    x: np.ndarray, setup: MSConfig, seed: Optional[int] = None, progress: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One group's MS network, keeping only what the method needs (memory ~ n_regions**2 / 2 x n_samples floats).

    The same networks as compute_ms followed by the representative criterion, but each sample keeps only the upper
    triangle of its raw correlation matrix (for the representative criterion) and its edges (for the probability
    map). The representative sample is then rebuilt from its subjects. Returns the corrected network, the raw
    correlation matrix of the representative sample and the probability map.
    """
    from .representative import representative_index

    if seed is not None:
        np.random.seed(seed)
    n_rows, n = x.shape
    iu = np.triu_indices(n, 1)

    rows = [gen_rows(setup, n_rows) for _ in range(setup.n_samples)]  # same random sequence as sample_data
    on_gpu = _gpu_prob_map(x, rows, setup, n)
    if on_gpu is not None:
        prob_mat, k = on_gpu
        weights, corrected = _sample_networks(x[rows[k]][None], setup)
        return np.where(prob_mat > setup.theta, corrected[0], 0.0), weights[0], prob_mat
    raw_upper = np.empty((len(iu[0]), setup.n_samples))
    prob_mat = np.zeros((n, n))
    for idx in track(_batches(rows, BATCH_SIZE), f"{setup.n_samples} {setup.random_type} networks",
                     disable=not progress):
        weights, corrected = _sample_networks(x[np.stack([rows[k] for k in idx])], setup)
        prob_mat += (corrected != 0).sum(axis=0)
        raw_upper[:, idx] = weights[:, iu[0], iu[1]].T
    prob_mat /= setup.n_samples

    k = representative_index(raw_upper, setup.criteria_representation, n, upper=True)
    weights, corrected = _sample_networks(x[rows[k]][None], setup)
    network = np.where(prob_mat > setup.theta, corrected[0], 0.0)  # Eq. 5
    return network, weights[0], prob_mat


def _gpu_prob_map(x: np.ndarray, rows: List[np.ndarray], setup: MSConfig, n: int) -> Optional[Tuple[np.ndarray, int]]:
    """Probability map and representative sample computed on the GPU (see gpu.py), or None to use the CPU."""
    from . import gpu

    if not (gpu.requested() and gpu.supports(setup, n)):
        return None
    mean_criterion = setup.criteria_representation == Representative.MEAN
    out = gpu.ms_build(x, np.stack(rows), setup, want_raw=not mean_criterion)
    if out is None:
        return None
    prob_mat, k, raw_upper = out
    if not mean_criterion:
        from .representative import representative_index

        k = representative_index(raw_upper, setup.criteria_representation, n, upper=True)
    return prob_mat, k


def _sample_networks(stack: np.ndarray, setup: MSConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Raw and corrected (correction + |r| threshold) networks of a (samples, subjects, regions) stack."""
    # Only the networks are needed, so p-values that cannot be significant are skipped.
    weights, pvalue = compute_network_weights(stack, setup, setup.alpha)
    corrected, qvalue = multiple_comparison_correction(weights, pvalue, setup)
    corrected, _ = threshold_correction(corrected, qvalue, setup)
    return weights, corrected


BATCH_SIZE = 128  # samples per stack; bounds memory to about BATCH_SIZE * subjects * regions floats


def _batches(rows: List[np.ndarray], size: int) -> List[List[int]]:
    """Indices of the samples grouped into stacks of at most ``size`` samples with the same number of rows."""
    by_length: Dict[int, List[int]] = {}
    for k, r in enumerate(rows):
        by_length.setdefault(len(r), []).append(k)
    return [ks[i : i + size] for ks in by_length.values() for i in range(0, len(ks), size)]


def gen_rows(setup: MSConfig, n_rows: int) -> np.ndarray:
    if setup.random_type == SamplingType.BOOTSTRAP:
        # Bootstrap Indices (i.e. random select repeated indices within some interval)
        new_rows = np.random.randint(n_rows, size=n_rows)
    elif setup.random_type == SamplingType.SUBSAMPLING:
        min_remov = getattr(setup, "min_remov", 0.005)
        max_remov = getattr(setup, "max_remov", 0.10)
        # generate a random removal proportion between [min_remov, max_remov]
        prop = min_remov + (max_remov - min_remov) * np.random.rand()
        # generate the number of rows to remove
        n_remove = round(prop * n_rows)
        # generate the rows that will be used for sample the new data
        new_rows = np.random.permutation(n_rows)[: n_rows - n_remove]
    else:
        raise ValueError(f"Unknown random_type: {setup.random_type!r} (expected 'bootstrap' or 'subsampling')")
    return new_rows


def count_connections(data_matrix):
    row, _ = np.shape(data_matrix)
    connections = np.zeros(row)
    vicinity_graph = [[] for _ in range(row)]

    for u in range(row):
        connections[u] = np.count_nonzero(data_matrix[u, :]) - 1

        idc = np.where(data_matrix[u, :])[0]
        logic_vec = idc != u
        vicinity_graph[u] = idc[logic_vec].tolist()

    counts = connections
    return counts, vicinity_graph, data_matrix


def find_connecting_edges(vicinity_graph):
    n_nodes = len(vicinity_graph)
    edges = None

    for i in range(n_nodes):
        edges_i = [[i, j] for j in vicinity_graph[i]]
        edges = edges_i if edges is None else np.concatenate((edges, edges_i))

    edges = np.sort(edges, axis=1)
    _, idx, counts = np.unique(edges, axis=0, return_counts=True, return_index=True)
    edges = edges[np.sort(idx)]

    node_s = edges[:, 0]
    node_t = edges[:, 1]

    return node_s, node_t


def find_bins_degree_distribution(n_nonrep, n_nodes):
    # Allocate memory
    edge_combination1 = np.zeros((n_nonrep, 2))
    edge_combination2 = np.zeros((n_nonrep, 2))

    # Define bins
    cont2 = 0
    for n in range(1, n_nodes + 1):
        cont_aux = n + 1
        while cont_aux <= n_nodes:
            edge_combination1[cont2, :] = [n, cont_aux]
            edge_combination2[cont2, :] = [cont_aux, n]
            cont_aux += 1
            cont2 += 1

    return edge_combination1, edge_combination2
