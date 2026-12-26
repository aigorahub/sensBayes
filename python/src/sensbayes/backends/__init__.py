"""Lazy loader and registry for optional Tier 2 MCMC backends.

Nothing in this package imports ``pymc``, ``pytensor``, ``nutpie``,
``numpyro``, ``jax``, or ``arviz`` at import time. Backends are loaded on
demand inside :func:`load_backend` with explicit installation instructions.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType

SUPPORTED_BACKENDS: tuple[str, ...] = ("pymc", "numpyro")

_GITHUB_SUBDIR = "git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"

_BACKEND_REQUIREMENTS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "pymc": (("pymc", "arviz"), "bayes-pymc", 'pip install "sensbayes[bayes-pymc]"'),
    "numpyro": (
        ("numpyro", "jax", "arviz"),
        "bayes-numpyro",
        'pip install "sensbayes[bayes-numpyro]"',
    ),
}


def load_backend(backend: str, *, sampler: str | None = None) -> ModuleType:
    """Lazily import and return the requested hierarchical backend module.

    Raises
    ------
    ValueError
        If ``backend`` is not one of ``"pymc"`` or ``"numpyro"``.
    ImportError
        If the required optional packages for the chosen backend/sampler are
        not installed, naming the exact ``pip install`` extra.
    """
    key = backend.strip().lower()
    sampler = None if sampler is None else sampler.strip().lower()
    if key not in _BACKEND_REQUIREMENTS:
        raise ValueError(
            f"Unknown backend {backend!r}. Supported backends: {SUPPORTED_BACKENDS}"
        )

    required_mods, extra_name, install_cmd = _BACKEND_REQUIREMENTS[key]
    extra_mods: list[str] = list(required_mods)
    if key == "pymc":
        if sampler in (None, "nutpie"):
            extra_mods.append("nutpie")
        elif sampler == "numpyro":
            extra_mods.extend(["numpyro", "jax"])
            extra_name = "bayes"
            install_cmd = 'pip install "sensbayes[bayes]"'

    missing = [m for m in extra_mods if importlib.util.find_spec(m) is None]
    if missing:
        gh_cmd = f'pip install "sensbayes[{extra_name}] @ {_GITHUB_SUBDIR}"'
        raise ImportError(
            f"Backend {key!r} (sampler={sampler!r}) requires missing optional "
            f"package(s): {', '.join(missing)}. Install with:\n"
            f"  {install_cmd}\n"
            f"or from GitHub:\n"
            f"  {gh_cmd}"
        )

    module_name = f"sensbayes.backends.{key}_backend"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Backend module {module_name!r} is unavailable. Install extras with:\n"
            f"  {install_cmd}"
        ) from exc
