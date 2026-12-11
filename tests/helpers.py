"""Shared test settings."""

import dataclasses

from src.ms_config import MSConfig


def legacy_setup(**overrides) -> MSConfig:
    """The settings the regression fixtures were generated with (not the paper's defaults)."""
    setup = MSConfig(alpha=0.05, theta=0.95, threshold=0.3, n_samples=100, seed=13)
    return dataclasses.replace(setup, **overrides)
