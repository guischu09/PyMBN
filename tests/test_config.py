import json

import pytest

from src.config_ui import BY_KEY, ConfigError, MethodConfig, from_dict, load_config, save_config, to_dict
from src.ms_config import MBNMethod, MSConfig


def test_paper_defaults():
    ms = MSConfig()
    assert (ms.mbn_method, ms.alpha, ms.theta, ms.n_samples, ms.threshold) == (MBNMethod.MS_SCHEME, 1e-4, 0.9999, 9300, 0)
    assert ms.criteria_representation == "mean" and ms.random_type == "bootstrap" and ms.correction_type == "fdr_bh"


def test_theta_follows_alpha_unless_set():
    cfg = MethodConfig.paper().set(BY_KEY["network.alpha"], 0.01)
    assert cfg.network.theta == pytest.approx(0.99)
    cfg = cfg.set(BY_KEY["network.theta"], 0.9).set(BY_KEY["network.alpha"], 0.05)
    assert cfg.network.theta == 0.9


def test_seed_is_shared():
    cfg = MethodConfig.paper().set(BY_KEY["general.seed"], 7)
    assert cfg.network.seed == cfg.measures.seed == 7


def test_round_trip(tmp_path):
    cfg = from_dict({"network": {"n_samples": 500, "alpha": 0.001}, "measures": {"n_permutations": 200}})
    path = save_config(cfg, str(tmp_path / "c.json"))
    assert json.load(open(path))["network"]["theta"] == "auto"
    again = load_config(path)
    assert to_dict(again) == to_dict(cfg)
    assert again.network.n_samples == 500 and again.network.theta == pytest.approx(0.999)


def test_bad_files_are_reported():
    with pytest.raises(ConfigError, match="Unknown settings: network.n_sample"):
        from_dict({"network": {"n_sample": 10}})
    with pytest.raises(ConfigError, match="not one of"):
        from_dict({"network": {"mbn_method": "ms"}})
    with pytest.raises(ConfigError, match="must be"):
        from_dict({"network": {"alpha": 2}})
