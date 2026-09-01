"""Shared fixtures. Everything here is offline and CPU-only."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.models.model import build_model


@pytest.fixture(scope="session")
def endpoint():
    """A small offline endpoint with a real distribution shift (mw split)."""
    return synthetic(n=64, seed=0, split="mw")


@pytest.fixture(scope="session")
def endpoint_random():
    return synthetic(n=64, seed=0, split="random")


def build_fitted(
    task_name: str,
    endpoint,
    encoder: str = "mlp",
    hidden: int = 8,
    depth: int = 2,
    branch_depth: int = 0,
    seed: int = 0,
    double: bool = True,
    **task_kw,
):
    """A fitted aux task plus a tiny model wired to it.

    `hidden=8` keeps the trunk small enough that a float64 gradient is exactly reproducible, and
    `double=True` is what lets the identity tests assert at 1e-12 instead of 1e-6.
    """
    task = registry.get(task_name, **task_kw).fit(endpoint, encoder)
    model = build_model(
        encoder,
        [task],
        in_dim=endpoint.n_features,
        hidden=hidden,
        depth=depth,
        dropout=0.0,
        branch_depth=branch_depth,
        seed=seed,
    )
    if double:
        model = model.double()
    model.eval()
    return task, model


@pytest.fixture
def clogp_mlp(endpoint):
    return build_fitted("clogp", endpoint)


DTYPE = torch.float64


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)
