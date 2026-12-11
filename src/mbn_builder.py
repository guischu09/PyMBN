"""Building each group's network: the MS scheme (memory-light form) or the conventional method."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from joblib import Parallel, delayed

from .conventional_method import compute_conventional
from .inputs import PetData
from .mbn_statistics import compute_network_weights
from .ms_config import MBNMethod, MSConfig
from .ms_scheme import MSComputations, ms_group_network
from .representative import representative_index


@dataclass
class NetworkBuild:
    """Each group's network and the raw correlation matrix it comes from: (n_vois, n_vois, n_groups) arrays.

    For the MS scheme the raw matrix is the uncorrected correlation of the representative sample.
    """

    networks: np.ndarray
    raw_networks: np.ndarray


def build_network_details(data: PetData, setup: MSConfig) -> NetworkBuild:
    """Build every group's network. With the MS scheme the groups use seeds drawn from numpy's global RNG."""
    if setup.mbn_method == MBNMethod.MS_SCHEME:
        # One seed per group drawn from the global RNG, so results are reproducible
        # regardless of whether groups are processed sequentially or in parallel workers.
        seeds = np.random.randint(0, 2**31 - 1, size=len(data))
        n_workers = int(setup.n_workers)
        out = Parallel(n_jobs=n_workers)(
            delayed(ms_group_network)(x, setup, seed=int(s), progress=n_workers == 1) for (x, _), s in zip(data, seeds)
        )
        return NetworkBuild(np.stack([o[0] for o in out], axis=-1), np.stack([o[1] for o in out], axis=-1))

    if setup.mbn_method == MBNMethod.CONVENTIONAL:
        networks, _ = compute_conventional(data, setup)
        raw_networks = np.stack([compute_network_weights(x, setup)[0] for x, _ in data], axis=-1)
        return NetworkBuild(networks, raw_networks)

    raise ValueError(f"Unknown mbn_method: {setup.mbn_method!r} (expected 'ms_scheme' or 'conventional')")


def build_group_network(x: np.ndarray, setup: MSConfig, seed=None) -> Tuple[np.ndarray, np.ndarray]:
    """Build one group's network from its (subjects x regions) data with the pipeline chosen in ``setup``.

    Returns the corrected network and the raw correlation matrix it comes from. Used to rebuild networks for
    permutation tests and bootstrap replicates; the same code as build_network_details.
    """
    if setup.mbn_method == MBNMethod.MS_SCHEME:
        network, raw, _ = ms_group_network(x, setup, seed=seed)
        return network, raw

    if setup.mbn_method == MBNMethod.CONVENTIONAL:
        from .conventional_method import build_convetional_mbn

        network, _ = build_convetional_mbn(x, setup)
        raw, _ = compute_network_weights(x, setup)
        return network, raw

    raise ValueError(f"Unknown mbn_method: {setup.mbn_method!r} (expected 'ms_scheme' or 'conventional')")


# ------------------------------------------------------------------------------- full-sample form (MSComputations)
def representative_indices(ms_data: MSComputations, setup: MSConfig) -> np.ndarray:
    """Index, per group, of the MS sample chosen as representative by setup.criteria_representation."""
    n_row, _, n_class = np.shape(ms_data.weights_noncorrected)
    n = int(np.sqrt(n_row))
    return np.array([representative_index(ms_data.weights_noncorrected[:, :, u], setup.criteria_representation, n,
                                          upper=False) for u in range(n_class)], dtype=int)


def compute_representative_mbn(ms_data: MSComputations, setup: MSConfig) -> Tuple[np.ndarray, np.ndarray]:
    """The corrected representative network (and its corrected p-values) of every group."""
    corr_index = representative_indices(ms_data, setup)
    n_row, _, n_class = np.shape(ms_data.weights_corrected)
    dim = int(np.sqrt(n_row))
    weights = np.stack([ms_data.weights_corrected[:, corr_index[u], u].reshape(dim, dim) for u in range(n_class)], -1)
    pvals = np.stack([ms_data.pval_corrected[:, corr_index[u], u].reshape(dim, dim) for u in range(n_class)], -1)
    return weights, pvals
