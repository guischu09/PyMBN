import os

import bct
import numpy as np
import pytest

from src.base_classes import (
    CorrectionType,
    DataBalance,
    EdgeSign,
    MBNMethod,
    MeasuresConfig,
    Representative,
    SamplingType,
    Setup,
    WeightType,
)
from src.mbn_builder import build_network_details
from src.mbn_graph_analysis import permutation_pvalue, run_graph_analysis
from src.mbn_measures import (
    DOC_PATH,
    GLOBAL,
    MEASURES,
    Graph,
    compute_network_measures,
    measures_documentation_markdown,
    prepare_weights,
    proportional_threshold,
)


def random_network(n=16, seed=0, threshold=0.25):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(40, n))
    x[:, 1:4] += x[:, [0]]
    r = np.corrcoef(x.T)
    w = np.where(np.abs(r) >= threshold, r, 0.0)
    np.fill_diagonal(w, 1.0)
    return w, r


def test_every_measure_is_documented():
    for m in MEASURES.values():
        assert len(m.description) > 40, m.name
        assert m.formula, m.name
        assert m.references, m.name
        assert m.label, m.name


def test_documentation_file_is_up_to_date():
    with open(DOC_PATH) as f:
        assert f.read() == measures_documentation_markdown(), "run: python main.py docs"


def test_measures_match_bct():
    w, _ = random_network()
    g = Graph(w)
    out = compute_network_measures(w, config=MeasuresConfig(n_null_networks=2))
    W = g.W
    assert np.isclose(out.global_values["global_efficiency_wei"], bct.efficiency_wei(W))
    assert np.isclose(out.global_values["global_efficiency_bin"], bct.efficiency_bin(g.B))
    D = bct.distance_wei(bct.weight_conversion(W, "lengths"))[0]
    assert np.isclose(out.global_values["char_path_length_wei"], bct.charpath(D, include_infinite=False)[0])
    assert np.isclose(out.global_values["clustering_wei"], np.mean(bct.clustering_coef_wu(W)))
    assert np.isclose(out.global_values["density"], bct.density_und(g.B)[0])
    assert np.allclose(out.nodal_values["nodal_strength"], bct.strengths_und(W))
    # The mean nodal efficiency is the global efficiency.
    assert np.isclose(np.mean(out.nodal_values["nodal_efficiency"]), out.global_values["global_efficiency_wei"])


def test_edge_sign():
    w = np.array([[1.0, -0.5, 0.4], [-0.5, 1.0, 0.0], [0.4, 0.0, 1.0]])
    assert prepare_weights(w, EdgeSign.ABSOLUTE)[0, 1] == 0.5
    assert prepare_weights(w, EdgeSign.POSITIVE)[0, 1] == 0.0
    assert np.all(np.diag(prepare_weights(w, EdgeSign.ABSOLUTE)) == 0)


def test_proportional_threshold_density():
    _, r = random_network(n=20)
    for d in (0.1, 0.25, 0.5):
        b = proportional_threshold(r, d, EdgeSign.ABSOLUTE)
        assert np.allclose(b, b.T)
        assert np.isclose(np.triu(b, 1).sum(), round(d * 20 * 19 / 2))


def test_empty_and_tiny_networks_do_not_fail():
    for w in (np.eye(10), np.zeros((10, 10))):
        out = compute_network_measures(w, w, MeasuresConfig(n_null_networks=2))
        assert out.global_values["density"] == 0
        assert set(out.global_values) == {m.name for m in MEASURES.values() if m.level == GLOBAL}


def test_permutation_pvalue():
    null = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, np.nan])
    assert permutation_pvalue(2.0, null) == pytest.approx((1 + 2) / (1 + 5))  # |-3| and |2|
    assert permutation_pvalue(10.0, null) == pytest.approx(1 / 6)  # never 0
    assert np.isnan(permutation_pvalue(np.nan, null))


def test_options_are_string_enums():
    assert MBNMethod.MS_SCHEME == "ms_scheme"
    assert {"fdr_bh": 1}[CorrectionType.FDR_BH] == 1
    assert str(Representative.MODE) == "mode"


def make_setup(method):
    return Setup(
        alpha=0.05,
        theta=0.95,
        threshold=0.3,
        weights=WeightType.PEARSON,
        correction_type=CorrectionType.FDR_BH,
        criteria_representation=Representative.MEAN,
        data_balance=DataBalance.IMBALANCED,
        n_samples_measures=5,
        plot_3d=False,
        brain_type="mice/rat",
        which_plot="all",
        output_format="png",
        mbn_method=method,
        n_samples=8,
        random_type=SamplingType.BOOTSTRAP,
        interactive=False,
        seed=1,
    )


@pytest.mark.parametrize("method", [MBNMethod.CONVENTIONAL, MBNMethod.MS_SCHEME])
def test_run_graph_analysis_end_to_end(tmp_path, method):
    rng = np.random.default_rng(0)
    data = []
    for name, coupling in (("A", 0.3), ("B", 1.5)):
        x = rng.normal(size=(20, 8))
        x[:, 1:5] += coupling * x[:, [0]]
        data.append((x, name))
    setup = make_setup(method)
    np.random.seed(setup.seed)
    build = build_network_details(data, setup)
    config = MeasuresConfig(
        n_permutations=10, n_distribution_samples=5, n_null_networks=2, n_louvain=2, output_dir=str(tmp_path),
        figure_formats=("png",),
    )
    result = run_graph_analysis(data, build, [f"R{i}" for i in range(8)], setup, config)

    for name in ("global_measures", "nodal_measures", "density_curves", "group_comparisons_global",
                 "group_comparisons_nodal", "permutation_null", "measure_samples"):
        assert os.path.exists(tmp_path / f"{name}.csv"), name
    for fig in ("global_measures", "density_curves", "nodal_profiles", "nodal_differences_A_vs_B"):
        assert os.path.exists(tmp_path / "figures" / f"{fig}.png"), fig

    cmp = result.tables["group_comparisons_global"]
    tested = cmp.dropna(subset=["p_value"])  # measures undefined for a network (e.g. path length with no edges)
    assert len(tested) > len(cmp) / 2
    assert ((tested["p_value"] > 0) & (tested["p_value"] <= 1)).all()
    assert (tested["q_value"] >= tested["p_value"] - 1e-12).all()
    assert len(result.tables["group_comparisons_nodal"]) == 8 * sum(m.level != GLOBAL for m in MEASURES.values())
