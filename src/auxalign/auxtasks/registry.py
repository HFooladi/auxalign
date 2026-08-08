"""Aux-task registry.

Adding a rung to the ladder is: subclass `AuxTask`, decorate with `@register`, done. No factory to
edit, no dispatch table — the same extend-by-decorator pattern `../xrm-molecules` uses.
"""

from __future__ import annotations

from .base import AuxTask

_REGISTRY: dict[str, type[AuxTask]] = {}

TIER_ORDER = ("A_computable", "B_structure", "C_ssl", "D_output", "probe", "control")

# A task barred from test time must say so in its own name. `oracle*` are the bracketing controls;
# `probe*` are the dissociation instruments, which move one alignment factor at a time and are read
# for mechanism, never quoted as TTT candidates. A probe that *is* computable at test time
# (`clogp_resid_y`) deliberately carries no prefix — the prefix marks non-deployability, not tier.
NON_DEPLOYABLE_PREFIXES = ("oracle", "probe")


def register(cls: type[AuxTask]) -> type[AuxTask]:
    """Class decorator: add an `AuxTask` subclass to the registry under its `name`."""
    name = cls.name
    if name in ("", "unnamed", None):
        raise ValueError(f"{cls.__name__} must set a `name` before registering")
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"aux task {name!r} already registered by {_REGISTRY[name].__name__}")
    if not cls.test_time_available and not name.startswith(NON_DEPLOYABLE_PREFIXES):
        # The scope rule's carve-outs must be visible in the name so no result table can quote a
        # non-deployable task without saying so.
        raise ValueError(
            f"{name!r} sets test_time_available=False but is not named with one of "
            f"{NON_DEPLOYABLE_PREFIXES}; an objective that needs labels at test time cannot be a "
            "TTT candidate."
        )
    _REGISTRY[name] = cls
    return cls


def get(name: str, **kwargs) -> AuxTask:
    """Instantiate a registered aux task."""
    _load_all()
    if name not in _REGISTRY:
        raise ValueError(f"unknown aux task {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def available(tier: str | None = None, modality: str | None = None) -> list[str]:
    """Registered task names, optionally filtered by tier and/or compatible modality."""
    _load_all()
    out = []
    for name, cls in _REGISTRY.items():
        if tier is not None and cls.tier != tier:
            continue
        if modality is not None and cls.modality not in ("both", modality):
            continue
        out.append(name)
    return sorted(out, key=lambda n: (TIER_ORDER.index(_REGISTRY[n].tier), n))


def spec(name: str) -> type[AuxTask]:
    """The registered class, for reading declarations without instantiating."""
    _load_all()
    return _REGISTRY[name]


def compatible(name: str, encoder: str, featurizer: str) -> tuple[bool, str]:
    """Whether `name` can run under this (encoder, featurizer), and why not if it cannot.

    Callers must record the reason rather than skipping silently: a hole in the ladder table has to
    be visible, or a task that never ran reads as a task that showed nothing.
    """
    from ..models.trunks import GRAPH_ENCODERS

    cls = spec(name)
    modality = "graph" if encoder in GRAPH_ENCODERS else "vector"
    if cls.modality not in ("both", modality):
        return False, f"task is {cls.modality}-only, encoder {encoder!r} provides {modality}"
    if featurizer in cls.forbidden_featurizers:
        return False, f"target leaks into featurizer {featurizer!r}"
    return True, ""


_LOADED = False


def _load_all() -> None:
    """Import the tier modules so their `@register` decorators run."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True  # set first: the tier modules import from this one
    from . import (  # noqa: F401
        controls,
        probes,
        tier_a_computable,
        tier_b_structure,
        tier_c_ssl,
        tier_d_output,
    )
