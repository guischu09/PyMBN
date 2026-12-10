"""Graph-theoretical measures of metabolic brain networks.

Every measure is a function registered with ``@measure``. Its docstring is its documentation:
``docs/graph_measures.md`` is generated from this registry (``python -m src.mbn_measures``), and a test checks
that the file is up to date and that every measure has a description, a formula and a reference.

Measures receive a :class:`Graph`, which prepares the weights once (sign handling, distances, modules, null
models) and caches everything that several measures share.
"""

import inspect
import os
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable, Dict, List, Optional

import bct
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from .graph_measures_config import EdgeSign, MeasuresConfig
from . import native
from .community import louvain
from .null_models import null_pair

GLOBAL = "global"
NODAL = "nodal"
BINARY = "binary"
WEIGHTED = "weighted"


@dataclass(frozen=True)
class Measure:
    name: str
    level: str  # GLOBAL or NODAL
    kind: str  # BINARY or WEIGHTED
    label: str  # short label for figures
    func: Callable[["Graph"], object]
    description: str  # what the measure is and how to read it (the function's docstring)
    formula: str  # LaTeX
    references: List[str]
    density_curve: bool = False  # also computed across densities (proportional thresholding) and integrated (AUC)


MEASURES: Dict[str, Measure] = {}


def measure(name, level, kind, label, formula, references, density_curve=False):
    def register(func):
        if name in MEASURES:
            raise ValueError(f"Measure {name!r} registered twice")
        MEASURES[name] = Measure(
            name=name,
            level=level,
            kind=kind,
            label=label,
            func=func,
            description=inspect.cleandoc(func.__doc__ or ""),
            formula=formula,
            references=list(references),
            density_curve=density_curve,
        )
        return func

    return register


def global_measures() -> List[Measure]:
    return [m for m in MEASURES.values() if m.level == GLOBAL]


def nodal_measures() -> List[Measure]:
    return [m for m in MEASURES.values() if m.level == NODAL]


def density_curve_measures() -> List[Measure]:
    return [m for m in MEASURES.values() if m.density_curve]


# --------------------------------------------------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------------------------------------------------
REF = {
    "rubinov2010": "Rubinov M, Sporns O (2010). Complex network measures of brain connectivity: uses and "
    "interpretations. NeuroImage 52:1059-1069.",
    "latora2001": "Latora V, Marchiori M (2001). Efficient behavior of small-world networks. "
    "Phys Rev Lett 87:198701.",
    "achard2007": "Achard S, Bullmore E (2007). Efficiency and cost of economical brain functional networks. "
    "PLoS Comput Biol 3:e17.",
    "wang2017": "Wang Y, Ghumare E, Vandenberghe R, Dupont P (2017). Comparison of different generalizations of "
    "clustering coefficient and local efficiency for weighted undirected graphs. Neural Comput 29:313-331.",
    "watts1998": "Watts DJ, Strogatz SH (1998). Collective dynamics of 'small-world' networks. Nature 393:440-442.",
    "onnela2005": "Onnela JP, Saramaki J, Kertesz J, Kaski K (2005). Intensity and coherence of motifs in weighted "
    "complex networks. Phys Rev E 71:065103.",
    "newman2003": "Newman MEJ (2003). The structure and function of complex networks. SIAM Rev 45:167-256.",
    "newman2002": "Newman MEJ (2002). Assortative mixing in networks. Phys Rev Lett 89:208701.",
    "leung2007": "Leung CC, Chau HF (2007). Weighted assortative and disassortative networks model. "
    "Physica A 378:591-602.",
    "barrat2004": "Barrat A, Barthelemy M, Pastor-Satorras R, Vespignani A (2004). The architecture of complex "
    "weighted networks. PNAS 101:3747-3752.",
    "blondel2008": "Blondel VD, Guillaume JL, Lambiotte R, Lefebvre E (2008). Fast unfolding of communities in "
    "large networks. J Stat Mech P10008.",
    "newman2006": "Newman MEJ (2006). Modularity and community structure in networks. PNAS 103:8577-8582.",
    "humphries2008": "Humphries MD, Gurney K (2008). Network 'small-world-ness': a quantitative method for "
    "determining canonical network equivalence. PLoS ONE 3:e0002051.",
    "telesford2011": "Telesford QK, Joyce KE, Hayasaka S, Burdette JH, Laurienti PJ (2011). The ubiquity of "
    "small-world networks. Brain Connect 1:367-375.",
    "maslov2002": "Maslov S, Sneppen K (2002). Specificity and stability in topology of protein networks. "
    "Science 296:910-913.",
    "sporns2004": "Sporns O, Zwi JD (2004). The small world of the cerebral cortex. Neuroinformatics 2:145-162.",
    "freeman1977": "Freeman LC (1977). A set of measures of centrality based on betweenness. Sociometry 40:35-41.",
    "brandes2001": "Brandes U (2001). A faster algorithm for betweenness centrality. J Math Sociol 25:163-177.",
    "bonacich1987": "Bonacich P (1987). Power and centrality: a family of measures. Am J Sociol 92:1170-1182.",
    "guimera2005": "Guimera R, Amaral LAN (2005). Functional cartography of complex metabolic networks. "
    "Nature 433:895-900.",
    "vandenheuvel2012": "van den Heuvel MP, Kahn RS, Goni J, Sporns O (2012). High-cost, high-capacity backbone "
    "for global brain communication. PNAS 109:11372-11377.",
    "bullmore2009": "Bullmore E, Sporns O (2009). Complex brain networks: graph theoretical analysis of structural "
    "and functional systems. Nat Rev Neurosci 10:186-198.",
    "ginestet2011": "Ginestet CE, Nichols TE, Bullmore ET, Simmons A (2011). Brain network analysis: separating "
    "cost from topology using cost-integration. PLoS ONE 6:e21570.",
    "vanwijk2010": "van Wijk BCM, Stam CJ, Daffertshofer A (2010). Comparing brain networks of different size and "
    "connectivity density using graph theory. PLoS ONE 5:e13701.",
    "fornito2016": "Fornito A, Zalesky A, Bullmore ET (2016). Fundamentals of Brain Network Analysis. "
    "Academic Press.",
}


def _refs(*keys: str) -> List[str]:
    return [REF[k] for k in keys]


# --------------------------------------------------------------------------------------------------------------------
# Graph: prepared weights plus cached quantities shared by several measures
# --------------------------------------------------------------------------------------------------------------------
def prepare_weights(network: np.ndarray, edge_sign: str) -> np.ndarray:
    """Symmetric, non-negative weight matrix with an empty diagonal."""
    W = np.array(network, dtype=float, copy=True)
    W[~np.isfinite(W)] = 0.0
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    if edge_sign == EdgeSign.ABSOLUTE:
        W = np.abs(W)
    elif edge_sign == EdgeSign.POSITIVE:
        W = np.where(W > 0, W, 0.0)
    else:
        raise ValueError(f"Unknown edge_sign: {edge_sign!r} (expected 'absolute' or 'positive')")
    return W


def proportional_threshold(network: np.ndarray, density: float, edge_sign: str) -> np.ndarray:
    """Binary network keeping the strongest ``density`` fraction of all possible edges."""
    W = prepare_weights(network, edge_sign)
    n = W.shape[0]
    iu = np.triu_indices(n, k=1)
    w = W[iu]
    n_keep = min(int(round(density * w.size)), int(np.count_nonzero(w)))
    keep = np.argsort(-w, kind="stable")[:n_keep]
    B = np.zeros_like(W)
    B[iu[0][keep], iu[1][keep]] = 1.0
    return B + B.T


def clustering_coef_bin(B: np.ndarray) -> np.ndarray:
    """Binary clustering coefficient of every node (as bct.clustering_coef_bu, vectorized): triangles through the
    node over the k(k-1)/2 pairs of its neighbours; 0 for nodes with fewer than two neighbours."""
    k = B.sum(axis=0)
    triangles2 = np.einsum("ij,ij->i", B @ B, B)  # twice the triangles through each node
    with np.errstate(divide="ignore", invalid="ignore"):
        c = triangles2 / (k * (k - 1))
    return np.where(k >= 2, c, 0.0)


def betweenness_wei(L: np.ndarray) -> np.ndarray:
    """Unnormalized weighted betweenness from connection lengths: bct.betweenness_wei, in C."""
    L = np.ascontiguousarray(L, dtype=float)
    bc = np.zeros(L.shape[0])
    if native.library().betweenness_wei(L.shape[0], L, bc) != 0:
        raise MemoryError("betweenness_wei: could not allocate memory")
    return bc


def local_efficiency_bin_nodes(B: np.ndarray) -> np.ndarray:
    """Binary local efficiency of every node: bct.efficiency_bin(local=True), in C."""
    A = np.ascontiguousarray(B != 0, dtype=np.uint8)
    E = np.zeros(A.shape[0])
    if native.library().local_efficiency_bin(A.shape[0], A, E) != 0:
        raise MemoryError("local_efficiency_bin: could not allocate memory")
    return E


def _cuberoot(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.abs(x) ** (1 / 3)  # as bct's cuberoot, so results agree to rounding


def local_efficiency_wei_nodes(W: np.ndarray) -> np.ndarray:
    """Weighted local efficiency of every node (Wang et al. 2017), as bct.efficiency_wei(local=True) for undirected
    networks, using compiled shortest paths:

    E_u = sum_{j != h in N(u)} (w_uj w_uh)^(1/3) / d_jh / (k_u (k_u - 1)),

    with d_jh the shortest path between neighbours j and h within N(u), with lengths w^(-1/3).
    """
    n = W.shape[0]
    cw = _cuberoot(W)
    lengths = np.zeros_like(W)
    lengths[W > 0] = _cuberoot(1.0 / W[W > 0])
    E = np.zeros(n)
    for u in range(n):
        nb = np.flatnonzero(W[u])
        k = nb.size
        if k < 2:
            continue
        D = shortest_path(csr_matrix(lengths[np.ix_(nb, nb)]), directed=False, method="D")
        E[u] = (cw[u, nb] @ _inverse_distances(D) @ cw[u, nb]) / (k * (k - 1))
    return E


def _char_path(D: np.ndarray) -> float:
    off = ~np.eye(D.shape[0], dtype=bool) & np.isfinite(D)
    return float(np.mean(D[off])) if off.any() else np.nan


def _inverse_distances(D: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        inv = 1.0 / D
    inv[~np.isfinite(inv)] = 0.0
    np.fill_diagonal(inv, 0.0)
    return inv


class Graph:
    """A network prepared for the measures: non-negative symmetric weights ``W`` and derived quantities."""

    def __init__(self, network: np.ndarray, config: Optional[MeasuresConfig] = None, seed: int = 0):
        self.config = config or MeasuresConfig()
        self.W = prepare_weights(network, self.config.edge_sign)
        self.n = self.W.shape[0]
        self.seed = seed

    @cached_property
    def B(self) -> np.ndarray:
        return (self.W > 0).astype(float)

    @cached_property
    def n_edges(self) -> int:
        return int(np.count_nonzero(np.triu(self.B, 1)))

    @cached_property
    def lengths(self) -> np.ndarray:
        """Connection lengths L_ij = 1 / w_ij: strong correlations are short connections."""
        L = np.zeros_like(self.W)
        L[self.W > 0] = 1.0 / self.W[self.W > 0]
        return L

    @cached_property
    def dist_bin(self) -> np.ndarray:
        return shortest_path(csr_matrix(self.B), directed=False, unweighted=True)

    @cached_property
    def dist_wei(self) -> np.ndarray:
        return shortest_path(csr_matrix(self.lengths), directed=False, method="D")

    @cached_property
    def degree(self) -> np.ndarray:
        return self.B.sum(axis=0)

    @cached_property
    def strength(self) -> np.ndarray:
        return self.W.sum(axis=0)

    @cached_property
    def clustering_bin(self) -> np.ndarray:
        return clustering_coef_bin(self.B)

    @cached_property
    def clustering_wei(self) -> np.ndarray:
        return np.nan_to_num(bct.clustering_coef_wu(self.W))

    @cached_property
    def local_efficiency_wei(self) -> np.ndarray:
        return local_efficiency_wei_nodes(self.W)

    @cached_property
    def nodal_efficiency_wei(self) -> np.ndarray:
        return _inverse_distances(self.dist_wei).sum(axis=1) / (self.n - 1)

    @cached_property
    def betweenness_wei(self) -> np.ndarray:
        """Weighted betweenness normalized to [0, 1] by (n-1)(n-2)."""
        if self.n_edges == 0:
            return np.zeros(self.n)
        return betweenness_wei(self.lengths) / ((self.n - 1) * (self.n - 2))

    @cached_property
    def modules(self):
        """Louvain partition with the highest modularity over ``n_louvain`` runs, and its modularity Q."""
        if self.n_edges == 0:
            return np.arange(1, self.n + 1), np.nan
        rng = np.random.default_rng(self.seed)
        best_ci, best_q = None, -np.inf
        for _ in range(max(1, self.config.n_louvain)):
            ci, q = louvain(self.W, seed=int(rng.integers(2**62)))
            if q > best_q:
                best_ci, best_q = ci, q
        return np.asarray(best_ci), float(best_q)

    @cached_property
    def null_stats(self) -> dict:
        """Mean clustering and path length of degree-preserving random networks, and clustering of lattices."""
        nan = {"C_rand": np.nan, "L_rand": np.nan, "C_latt": np.nan}
        if self.config.n_null_networks < 1 or not _can_rewire(self.B):
            return nan
        rng = np.random.default_rng(self.seed + 1)
        c_rand, l_rand, c_latt = [], [], []
        for _ in range(self.config.n_null_networks):
            R, lattice = null_pair(self.B, self.config.n_rewire, int(rng.integers(2**62)))
            c_rand.append(np.mean(clustering_coef_bin(R)))
            l_rand.append(_char_path(shortest_path(csr_matrix(R), directed=False, unweighted=True)))
            c_latt.append(np.mean(clustering_coef_bin(lattice)))
        return {"C_rand": np.nanmean(c_rand), "L_rand": np.nanmean(l_rand), "C_latt": np.nanmean(c_latt)}


def _can_rewire(B: np.ndarray) -> bool:
    """Whether two edges with four distinct end points exist, which edge swapping needs.

    Without them (a star or a triangle) no swap is possible, so no null network exists.
    A graph with more edges than nodes always has such a pair.
    """
    i, j = np.nonzero(np.triu(B, 1))
    if i.size < 2:
        return False
    if i.size > B.shape[0]:
        return True
    shared = (i[:, None] == i) | (i[:, None] == j) | (j[:, None] == i) | (j[:, None] == j)
    return bool((~shared).any())


def _safe_ratio(a: float, b: float) -> float:
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan


# --------------------------------------------------------------------------------------------------------------------
# Global measures
# --------------------------------------------------------------------------------------------------------------------
@measure(
    "density",
    GLOBAL,
    BINARY,
    "Density",
    r"\kappa = \frac{2E}{n(n-1)}",
    _refs("rubinov2010", "vanwijk2010"),
)
def density(g: Graph) -> float:
    """Fraction of all possible connections that are present in the network (also called wiring cost).

    In a metabolic brain network an edge exists when the inter-regional correlation of metabolism survives the
    statistical correction and threshold, so density summarizes how much coupled the regional metabolism is
    overall. Report it alongside every other measure: most topological measures change with density alone, so a
    group difference in, e.g., clustering may simply reflect a difference in the number of edges. The density
    curve analysis (measures at fixed densities) addresses that confound.
    """
    return 2.0 * g.n_edges / (g.n * (g.n - 1))


@measure("mean_degree", GLOBAL, BINARY, "Mean degree", r"\bar{k} = \frac{1}{n}\sum_i k_i,\quad k_i = \sum_j a_{ij}",
         _refs("rubinov2010"))
def mean_degree(g: Graph) -> float:
    """Average number of connections per region.

    Equivalent to density times (n - 1); given for readability, since it is expressed in number of connections.
    """
    return float(np.mean(g.degree))


@measure("mean_strength", GLOBAL, WEIGHTED, "Mean strength", r"\bar{s} = \frac{1}{n}\sum_i s_i,\quad s_i = \sum_j w_{ij}",
         _refs("barrat2004", "rubinov2010"))
def mean_strength(g: Graph) -> float:
    """Average sum of connection weights per region.

    The weighted counterpart of the mean degree: it grows both with the number of connections and with the size
    of the correlations. A group with the same number of edges but stronger metabolic coupling has a higher
    mean strength.
    """
    return float(np.mean(g.strength))


@measure("largest_component", GLOBAL, BINARY, "Largest component", r"\frac{|C_{\max}|}{n}",
         _refs("bullmore2009", "fornito2016"))
def largest_component(g: Graph) -> float:
    """Fraction of regions that belong to the largest connected component.

    A value of 1 means every region can reach every other one through some path. Sparse metabolic networks are
    often fragmented; when this value is low, path-based measures (path length, efficiency) describe only part
    of the network, so read them together with this measure.
    """
    _, labels = connected_components(csr_matrix(g.B), directed=False)
    return float(np.bincount(labels).max() / g.n)


@measure("char_path_length_bin", GLOBAL, BINARY, "Char. path length (bin)",
         r"L = \frac{1}{n(n-1)}\sum_{i \neq j} d_{ij}",
         _refs("watts1998", "rubinov2010"), density_curve=True)
def char_path_length_bin(g: Graph) -> float:
    """Average number of steps in the shortest path between two regions (characteristic path length).

    A classic measure of global integration: short paths mean information can travel between any two regions
    through few intermediate ones. Pairs of regions with no path between them (disconnected network) are left out
    of the average, so in fragmented networks prefer the global efficiency, which handles them naturally.
    """
    return _char_path(g.dist_bin)


@measure("char_path_length_wei", GLOBAL, WEIGHTED, "Char. path length (wei)",
         r"L^w = \frac{1}{n(n-1)}\sum_{i \neq j} d^w_{ij},\quad d^w_{ij} = \min_{\text{paths}} \sum 1/w_{uv}",
         _refs("rubinov2010"))
def char_path_length_wei(g: Graph) -> float:
    """Average weighted shortest-path length between two regions.

    The length of a connection is the inverse of its weight, so a path through strongly correlated regions is
    short. Disconnected pairs are left out of the average (see the binary version).
    """
    return _char_path(g.dist_wei)


@measure("global_efficiency_bin", GLOBAL, BINARY, "Global efficiency (bin)",
         r"E_{glob} = \frac{1}{n(n-1)}\sum_{i \neq j} \frac{1}{d_{ij}}",
         _refs("latora2001", "achard2007"), density_curve=True)
def global_efficiency_bin(g: Graph) -> float:
    """Average inverse shortest-path length over all pairs of regions.

    The most widely used measure of network integration: how efficiently, in principle, information can be
    exchanged across the whole network. Unlike the path length it is well defined for disconnected networks
    (an unreachable pair contributes 0). It ranges from 0 (no edges) to 1 (all regions directly connected).
    """
    return float(_inverse_distances(g.dist_bin).sum() / (g.n * (g.n - 1)))


@measure("global_efficiency_wei", GLOBAL, WEIGHTED, "Global efficiency (wei)",
         r"E^w_{glob} = \frac{1}{n(n-1)}\sum_{i \neq j} \frac{1}{d^w_{ij}}",
         _refs("latora2001", "rubinov2010"))
def global_efficiency_wei(g: Graph) -> float:
    """Weighted global efficiency: average inverse weighted shortest-path length.

    Same interpretation as the binary global efficiency, but strong correlations count as short connections, so
    it reflects both the topology and the strength of the metabolic coupling.
    """
    return float(_inverse_distances(g.dist_wei).sum() / (g.n * (g.n - 1)))


@measure("local_efficiency_bin", GLOBAL, BINARY, "Local efficiency (bin)",
         r"E_{loc} = \frac{1}{n}\sum_i E_{glob}(G_i)",
         _refs("latora2001", "achard2007"), density_curve=True)
def local_efficiency_bin(g: Graph) -> float:
    """Average, over regions, of the global efficiency of each region's neighbourhood with the region removed.

    A measure of segregation and fault tolerance: it tells how well the neighbours of a region stay
    connected if that region fails. High local efficiency indicates densely interconnected local clusters.
    """
    return float(np.mean(local_efficiency_bin_nodes(g.B)))


@measure("local_efficiency_wei", GLOBAL, WEIGHTED, "Local efficiency (wei)",
         r"E^w_{loc} = \frac{1}{n}\sum_i \frac{\sum_{j,h \neq i} (w_{ij} w_{ih} [d^w_{jh}(N_i)]^{-1})^{1/3}}{k_i(k_i-1)}",
         _refs("rubinov2010", "wang2017"))
def local_efficiency_wei(g: Graph) -> float:
    """Weighted local efficiency, averaged over regions.

    Weighted version of the local efficiency, using the generalization of Wang et al. (2017), which reduces to
    the binary measure when all weights are 1.
    """
    return float(np.mean(g.local_efficiency_wei))


@measure("clustering_bin", GLOBAL, BINARY, "Clustering (bin)",
         r"C = \frac{1}{n}\sum_i \frac{2 t_i}{k_i (k_i - 1)}",
         _refs("watts1998", "rubinov2010"), density_curve=True)
def clustering_bin(g: Graph) -> float:
    """Mean clustering coefficient: how often the neighbours of a region are also connected to each other.

    The classic measure of segregation: the fraction of possible triangles around each region that exist (t_i
    triangles around region i), averaged over regions. Regions with fewer than two neighbours count as 0.
    """
    return float(np.mean(g.clustering_bin))


@measure("clustering_wei", GLOBAL, WEIGHTED, "Clustering (wei)",
         r"C^w = \frac{1}{n}\sum_i \frac{\sum_{j,h} (\hat w_{ij} \hat w_{ih} \hat w_{jh})^{1/3}}{k_i(k_i-1)}",
         _refs("onnela2005", "rubinov2010"))
def clustering_wei(g: Graph) -> float:
    """Mean weighted clustering coefficient (Onnela et al. 2005).

    Each triangle counts with the geometric mean of its three weights (scaled by the largest weight), so
    triangles of strong correlations matter more than triangles of weak ones.
    """
    return float(np.mean(g.clustering_wei))


@measure("transitivity_bin", GLOBAL, BINARY, "Transitivity (bin)",
         r"T = \frac{\sum_i 2 t_i}{\sum_i k_i (k_i - 1)}",
         _refs("newman2003", "rubinov2010"), density_curve=True)
def transitivity_bin(g: Graph) -> float:
    """Ratio of triangles to connected triples over the whole network.

    A global variant of the clustering coefficient that is not dominated by low-degree regions (each triple
    counts once, instead of each region counting once).
    """
    if g.n_edges == 0:
        return np.nan
    return float(bct.transitivity_bu(g.B))


@measure("transitivity_wei", GLOBAL, WEIGHTED, "Transitivity (wei)",
         r"T^w = \frac{\sum_i \sum_{j,h} 2(\hat w_{ij} \hat w_{ih} \hat w_{jh})^{1/3}}{\sum_i k_i (k_i - 1)}",
         _refs("onnela2005", "rubinov2010"))
def transitivity_wei(g: Graph) -> float:
    """Weighted transitivity: triangles weighted by the geometric mean of their weights, over all triples."""
    if g.n_edges == 0:
        return np.nan
    return float(bct.transitivity_wu(g.W))


@measure("assortativity_bin", GLOBAL, BINARY, "Assortativity (bin)",
         r"r = \frac{\mathrm{cov}(k_i, k_j)}{\sigma_k^2}\ \text{over edges } (i,j)",
         _refs("newman2002", "rubinov2010"), density_curve=True)
def assortativity_bin(g: Graph) -> float:
    """Correlation between the degrees of the two regions at the ends of each connection.

    Positive values: highly connected regions tend to connect to each other (assortative, often interpreted as a
    resilient core). Negative values: hubs connect mostly to poorly connected regions (disassortative).
    """
    if g.n_edges < 2:
        return np.nan
    return float(bct.assortativity_bin(g.B, flag=0))


@measure("assortativity_wei", GLOBAL, WEIGHTED, "Assortativity (wei)",
         r"r^w = \frac{\mathrm{cov}_w(s_i, s_j)}{\sigma_{s,w}^2}\ \text{over edges } (i,j)",
         _refs("leung2007", "rubinov2010"))
def assortativity_wei(g: Graph) -> float:
    """Weighted assortativity: correlation between the strengths of connected regions, each edge counted by its
    weight. Same reading as the binary version."""
    if g.n_edges < 2:
        return np.nan
    return float(bct.assortativity_wei(g.W, flag=0))


@measure("modularity", GLOBAL, WEIGHTED, "Modularity Q",
         r"Q = \frac{1}{2m}\sum_{ij}\Big(w_{ij} - \frac{s_i s_j}{2m}\Big)\delta(c_i, c_j)",
         _refs("newman2006", "blondel2008"))
def modularity(g: Graph) -> float:
    """How well the network divides into modules: groups of regions densely connected among themselves and
    sparsely connected to the rest.

    Q compares the weight inside modules with what would be expected by chance given the regions' strengths.
    Modules are found with the Louvain algorithm; since it is stochastic, it is run ``n_louvain`` times and the
    partition with the highest Q is kept. Values above about 0.3 usually indicate clear modular structure.
    """
    return g.modules[1]


@measure("n_modules", GLOBAL, WEIGHTED, "Number of modules", r"\#\{c : |c| \geq 2\}",
         _refs("blondel2008", "fornito2016"))
def n_modules(g: Graph) -> float:
    """Number of modules with at least two regions in the partition used for the modularity.

    Isolated regions form single-region modules and are not counted.
    """
    if g.n_edges == 0:
        return 0.0
    _, sizes = np.unique(g.modules[0], return_counts=True)
    return float(np.sum(sizes >= 2))


@measure("normalized_clustering", GLOBAL, BINARY, "Norm. clustering γ", r"\gamma = C / \langle C_{rand} \rangle",
         _refs("maslov2002", "humphries2008"))
def normalized_clustering(g: Graph) -> float:
    """Clustering relative to random networks with the same number of regions, edges and degrees.

    The random networks are obtained by rewiring the edges while keeping every region's degree (Maslov-Sneppen).
    gamma > 1 means the network is more clustered than expected from its degrees alone. Normalizing by a null
    model removes much of the dependence of clustering on density and degree distribution.
    """
    return _safe_ratio(np.mean(g.clustering_bin), g.null_stats["C_rand"])


@measure("normalized_path_length", GLOBAL, BINARY, "Norm. path length λ", r"\lambda = L / \langle L_{rand} \rangle",
         _refs("maslov2002", "humphries2008"))
def normalized_path_length(g: Graph) -> float:
    """Characteristic path length relative to degree-preserving random networks.

    lambda close to 1 means paths are as short as in a random network with the same degrees, the second
    ingredient of a small-world network (together with gamma > 1).
    """
    return _safe_ratio(_char_path(g.dist_bin), g.null_stats["L_rand"])


@measure("small_world_sigma", GLOBAL, BINARY, "Small-worldness σ",
         r"\sigma = \frac{C / \langle C_{rand} \rangle}{L / \langle L_{rand} \rangle} = \gamma / \lambda",
         _refs("watts1998", "humphries2008"))
def small_world_sigma(g: Graph) -> float:
    """Small-world index sigma: normalized clustering divided by normalized path length.

    sigma > 1 indicates a small-world organization, the combination of high segregation (clustering) and high
    integration (short paths) typical of brain networks. Sigma grows with network size and is dominated by the
    clustering term, so compare it between groups of equal size and also look at omega.
    """
    return _safe_ratio(normalized_clustering(g), normalized_path_length(g))


@measure("small_world_omega", GLOBAL, BINARY, "Small-worldness ω",
         r"\omega = \frac{\langle L_{rand} \rangle}{L} - \frac{C}{\langle C_{latt} \rangle}",
         _refs("telesford2011", "sporns2004"))
def small_world_omega(g: Graph) -> float:
    """Small-world index omega: path length compared with a random network and clustering compared with a
    lattice with the same degrees.

    omega ranges from -1 (lattice-like) to +1 (random-like); values near 0 indicate a small world. Unlike sigma it
    places the network on a lattice-to-random continuum and depends less on network size.
    """
    ns = g.null_stats
    c = float(np.mean(g.clustering_bin))
    a = _safe_ratio(ns["L_rand"], _char_path(g.dist_bin))
    b = _safe_ratio(c, ns["C_latt"])
    return a - b if np.isfinite(a) and np.isfinite(b) else np.nan


# --------------------------------------------------------------------------------------------------------------------
# Nodal measures (one value per region)
# --------------------------------------------------------------------------------------------------------------------
@measure("nodal_degree", NODAL, BINARY, "Degree", r"k_i = \sum_j a_{ij}", _refs("rubinov2010"))
def nodal_degree(g: Graph) -> np.ndarray:
    """Number of connections of the region.

    The simplest centrality measure: regions with many metabolic correlations are candidate hubs.
    """
    return g.degree


@measure("nodal_strength", NODAL, WEIGHTED, "Strength", r"s_i = \sum_j w_{ij}", _refs("barrat2004", "rubinov2010"))
def nodal_strength(g: Graph) -> np.ndarray:
    """Sum of the weights of the region's connections: its total metabolic coupling with the rest of the brain."""
    return g.strength


@measure("nodal_efficiency", NODAL, WEIGHTED, "Nodal efficiency",
         r"E_i = \frac{1}{n-1}\sum_{j \neq i} \frac{1}{d^w_{ij}}", _refs("achard2007", "latora2001"))
def nodal_efficiency(g: Graph) -> np.ndarray:
    """Average inverse weighted shortest-path length from the region to all others.

    How well a region is integrated in the whole network (a closeness centrality that handles disconnected
    regions). The mean nodal efficiency equals the weighted global efficiency.
    """
    return g.nodal_efficiency_wei


@measure("nodal_local_efficiency", NODAL, WEIGHTED, "Local efficiency",
         r"E^w_{loc,i} = \frac{\sum_{j,h \neq i} (w_{ij} w_{ih} [d^w_{jh}(N_i)]^{-1})^{1/3}}{k_i(k_i-1)}",
         _refs("latora2001", "wang2017"))
def nodal_local_efficiency(g: Graph) -> np.ndarray:
    """Weighted efficiency of the region's neighbourhood when the region itself is removed.

    High values mean the region's neighbours would remain well connected without it (local fault tolerance).
    """
    return g.local_efficiency_wei


@measure("nodal_clustering", NODAL, WEIGHTED, "Clustering",
         r"C^w_i = \frac{\sum_{j,h} (\hat w_{ij} \hat w_{ih} \hat w_{jh})^{1/3}}{k_i(k_i-1)}",
         _refs("onnela2005", "rubinov2010"))
def nodal_clustering(g: Graph) -> np.ndarray:
    """Weighted clustering coefficient of the region (Onnela et al. 2005): how strongly its neighbours are
    correlated with each other."""
    return g.clustering_wei


@measure("nodal_betweenness", NODAL, WEIGHTED, "Betweenness",
         r"b_i = \frac{1}{(n-1)(n-2)}\sum_{h \neq i \neq j} \frac{\rho_{hj}(i)}{\rho_{hj}}",
         _refs("freeman1977", "brandes2001", "rubinov2010"))
def nodal_betweenness(g: Graph) -> np.ndarray:
    """Fraction of all weighted shortest paths in the network that pass through the region.

    Regions with high betweenness act as bridges or bottlenecks between parts of the network. Normalized to
    [0, 1] so that values are comparable between networks.
    """
    return g.betweenness_wei


@measure("nodal_eigenvector_centrality", NODAL, WEIGHTED, "Eigenvector centrality",
         r"\mathbf{x} = \frac{1}{\lambda_{\max}} W \mathbf{x}", _refs("bonacich1987", "rubinov2010"))
def nodal_eigenvector_centrality(g: Graph) -> np.ndarray:
    """Centrality of the region, counting not only its connections but how central its neighbours are.

    The entries of the leading eigenvector of the weight matrix (unit norm). A region is central if it is strongly
    connected to other central regions. In a disconnected network it is concentrated on the most strongly
    connected component and is 0 elsewhere.
    """
    if g.n_edges == 0:
        return np.zeros(g.n)
    _, vecs = np.linalg.eigh(g.W)
    return np.abs(vecs[:, -1])


@measure("nodal_participation", NODAL, WEIGHTED, "Participation coef.",
         r"P_i = 1 - \sum_{m} \Big(\frac{s_i(m)}{s_i}\Big)^2", _refs("guimera2005", "rubinov2010"))
def nodal_participation(g: Graph) -> np.ndarray:
    """How evenly the region's connections are spread across the network's modules.

    0: all its connections are inside its own module (a provincial region). Close to 1: its connections are spread
    over many modules (a connector region linking modules).
    """
    if g.n_edges == 0:
        return np.zeros(g.n)
    return np.nan_to_num(bct.participation_coef(g.W, g.modules[0]))


@measure("nodal_module_z", NODAL, WEIGHTED, "Within-module z",
         r"z_i = \frac{s_i(c_i) - \bar{s}(c_i)}{\sigma_{s(c_i)}}", _refs("guimera2005", "rubinov2010"))
def nodal_module_z(g: Graph) -> np.ndarray:
    """Within-module degree z-score: how strongly the region is connected inside its own module, relative to the
    other regions of that module.

    High values (above about 1) mark provincial hubs. Together with the participation coefficient it gives the
    functional role of a region (Guimera & Amaral 2005).
    """
    if g.n_edges == 0:
        return np.zeros(g.n)
    return np.nan_to_num(bct.module_degree_zscore(g.W, g.modules[0], flag=0))


@measure("nodal_hub_score", NODAL, WEIGHTED, "Hub score",
         r"h_i = [k_i \in \text{top}] + [b_i \in \text{top}] + [E_i \in \text{top}] + [C^w_i \in \text{bottom}]",
         _refs("vandenheuvel2012"))
def nodal_hub_score(g: Graph) -> np.ndarray:
    """Number of hub criteria (0 to 4) the region meets, following van den Heuvel et al. (2012).

    A point each for being in the top ``hub_fraction`` (default 20%) of regions by degree, by betweenness and by
    nodal efficiency, and in the bottom fraction by clustering. Regions scoring 2 or more are usually called hubs.
    """
    if g.n_edges == 0:
        return np.zeros(g.n)
    n_top = max(1, int(round(g.config.hub_fraction * g.n)))

    def top(x):
        # A region is in the top if its value reaches the n_top-th largest value (ties included).
        return (x >= np.sort(x)[-n_top]) & (x > 0)

    def bottom(x):
        return x <= np.sort(x)[n_top - 1]

    score = top(g.degree).astype(int) + top(g.betweenness_wei) + top(g.nodal_efficiency_wei)
    score += bottom(g.clustering_wei) & (g.degree > 0)
    return score.astype(float)


# --------------------------------------------------------------------------------------------------------------------
# Computing everything for one network
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class NetworkMeasures:
    global_values: Dict[str, float] = field(default_factory=dict)
    nodal_values: Dict[str, np.ndarray] = field(default_factory=dict)
    curves: Dict[str, np.ndarray] = field(default_factory=dict)  # measure -> value at each density
    auc: Dict[str, float] = field(default_factory=dict)  # measure -> area under its density curve


def _evaluate(m: Measure, g: Graph):
    try:
        return m.func(g)
    except Exception as e:  # a measure undefined for a degenerate network must not stop the analysis
        warnings.warn(f"{m.name} failed ({e}); recorded as NaN")
        return np.nan if m.level == GLOBAL else np.full(g.n, np.nan)


def compute_network_measures(
    network: np.ndarray,
    raw: Optional[np.ndarray] = None,
    config: Optional[MeasuresConfig] = None,
    seed: int = 0,
) -> NetworkMeasures:
    """All registered measures of one network.

    ``network`` is the corrected network. ``raw`` is the uncorrected correlation matrix it comes from; when given,
    the density-curve measures are also computed on it at each density of ``config.densities`` (proportional
    thresholding) and integrated into an area under the curve.
    """
    config = config or MeasuresConfig()
    out = NetworkMeasures()
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        g = Graph(network, config, seed)
        for m in global_measures():
            out.global_values[m.name] = float(_evaluate(m, g))
        for m in nodal_measures():
            out.nodal_values[m.name] = np.asarray(_evaluate(m, g), dtype=float)

        if raw is not None and len(config.densities):
            curves = {m.name: [] for m in density_curve_measures()}
            for d in config.densities:
                gd = Graph(proportional_threshold(raw, d, config.edge_sign), config, seed)
                for m in density_curve_measures():
                    curves[m.name].append(float(_evaluate(m, gd)))
            densities = np.asarray(config.densities, dtype=float)
            for name, values in curves.items():
                values = np.asarray(values)
                out.curves[name] = values
                out.auc[name] = float(np.trapezoid(values, densities)) if np.all(np.isfinite(values)) else np.nan
    return out


# --------------------------------------------------------------------------------------------------------------------
# Documentation
# --------------------------------------------------------------------------------------------------------------------
DOC_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "graph_measures.md")

_DOC_INTRO = """\
# Graph measures

<!-- Generated by `python -m src.mbn_measures` from the measure definitions in src/mbn_measures.py. Do not edit. -->

PyMBN quantifies each group's metabolic brain network with the graph measures below, compares groups with
permutation tests corrected for multiple comparisons, and writes the results as CSV tables and figures
(see [Analysis and statistics](#analysis-and-statistics)).

## Conventions

- **Weights.** A network's weights are the inter-regional correlations that survive the correction and threshold
  of the network-building step. Graph measures need non-negative weights, so the sign is handled by
  `MeasuresConfig.edge_sign`: `"absolute"` (default) uses |w|, `"positive"` drops negative correlations.
  The diagonal is ignored.
- **Binary measures** use only whether an edge exists (a_ij = 1 if w_ij != 0). **Weighted measures** also use its
  weight; weights are correlations, so they already lie in [0, 1].
- **Distances.** The length of an edge is 1 / w_ij (strong correlations are short connections). Shortest paths
  are computed with Dijkstra's algorithm (binary: number of edges).
- **Disconnected regions.** Unreachable pairs have infinite distance: they contribute 0 to efficiencies and are
  left out of path lengths.
- **Null models.** Normalized measures compare the network with `n_null_networks` random networks that keep each
  region's degree (Maslov-Sneppen rewiring, `n_rewire` iterations per edge) and, for omega, with lattices of the
  same degrees.
- **Density curves.** Measures marked *density curve* are also computed on the raw correlation matrix kept at a
  fixed density (the strongest `densities` fraction of edges, binarized) and integrated over the density range
  into an area under the curve (AUC). This compares topology independently of the number of edges, which
  otherwise differs between groups and drives most measures (van Wijk et al. 2010; Ginestet et al. 2011).

n: number of regions; E: number of edges; a_ij: adjacency; w_ij: weight; k_i: degree; s_i: strength;
d_ij: shortest-path length; N_i: neighbours of i; c_i: module of i; hat w: weights scaled by the maximum weight.
"""

_DOC_STATS = """\
## Analysis and statistics

`run_graph_analysis` (src/mbn_graph_analysis.py) does the following for the networks built by PyMBN:

1. **Observed values.** Every measure is computed on each group's network (the MS-scheme representative network,
   or the conventional network).
2. **Within-group uncertainty.** Each measure is also computed on `n_distribution_samples` bootstrap replicates per
   group: the group's subjects are resampled with replacement and its network is rebuilt with the full pipeline
   (for the MS scheme: sampling, probability map and representative network). Their percentile interval
   (`ci_level`, default 95%) is reported as the confidence interval, and their distribution is shown in the figures.
   The MS sampled networks are not used for this: they all pass through the group's probability map, built from
   those same samples, so they vary much less than networks built from different subjects would.
3. **Group comparisons.** A group-level network gives one value per group, so the usual subject-level tests do
   not apply. Differences are tested with a permutation test (Nichols & Holmes 2002): for every pair of groups,
   the subjects are randomly reassigned to the two groups `n_permutations` times, both networks are rebuilt with
   exactly the same pipeline (same method, correction and thresholds) and the measures recomputed. The two-sided
   p-value is the fraction of permutations whose absolute difference is at least as large as the observed one,
   computed as (1 + count) / (1 + permutations) so it is never 0 (Phipson & Smyth 2010). The z-score is the observed
   difference standardized by the permutation distribution.
4. **Multiple comparisons.** p-values are corrected with `correction_type` (default Benjamini-Hochberg FDR) within
   families of tests: all global measures over all group pairs; all density-curve AUCs over all group pairs; and,
   for each nodal measure, all regions over all group pairs. A difference is significant when q < `alpha`.

References for the statistics:

- Nichols TE, Holmes AP (2002). Nonparametric permutation tests for functional neuroimaging: a primer with
  examples. Hum Brain Mapp 15:1-25.
- Phipson B, Smyth GK (2010). Permutation p-values should never be zero. Stat Appl Genet Mol Biol 9:39.
- Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical and powerful approach to
  multiple testing. J R Stat Soc B 57:289-300.
- Efron B, Tibshirani RJ (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Yakushev I, Drzezga A, Habeck C (2017). Metabolic connectivity: methods and applications. Curr Opin Neurol
  30:677-685.
"""


def measures_documentation_markdown() -> str:
    parts = [_DOC_INTRO]
    sections = [("Global measures", global_measures()), ("Nodal measures", nodal_measures())]

    parts.append("## Contents\n")
    for title, items in sections:
        parts.append(f"**{title}:** " + ", ".join(f"[`{m.name}`](#{m.name})" for m in items) + "\n")
    parts.append("")

    for title, items in sections:
        parts.append(f"## {title}\n")
        if title == "Nodal measures":
            parts.append("One value per region. Group differences are tested region by region.\n")
        for m in items:
            tags = [m.kind]
            if m.density_curve:
                tags.append("density curve")
            parts.append(f"### {m.name}\n")
            parts.append(f"**{m.label}** · {', '.join(tags)}\n")
            parts.append(m.description + "\n")
            parts.append(f"$$\n{m.formula}\n$$\n")
            parts.append("References:\n\n" + "\n".join(f"- {r}" for r in m.references) + "\n")
    parts.append(_DOC_STATS)
    return "\n".join(parts)


def write_measures_documentation(path: str = DOC_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(measures_documentation_markdown())
    return path


if __name__ == "__main__":
    print(f"Wrote {write_measures_documentation()}")
