"""Locate the Rust binaries this pipeline shells out to.

Resolution order per binary: environment variable, then the modular
layout (bridge crate in this repo, nnnoiseless crate in the sibling
`nnnoiseless` repo), then the old monorepo `target/release/...` path.
Defaults are anchored at this file's repo root, so callers may run from
any working directory.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def training_features_bin():
    return Path(os.environ.get(
        "NNNOISELESS_TRAINING_FEATURES", ROOT / "bridge/target/release/training_features"))


def vi_frame_cost_bin():
    return Path(os.environ.get(
        "NNNOISELESS_VI_FRAME_COST", ROOT / "bridge/target/release/vi_frame_cost"))


def nnnoiseless_crate_dir():
    return Path(os.environ.get("NNNOISELESS_CRATE_DIR", ROOT.parent / "nnnoiseless"))


def default_model():
    """The crate's built-in weights (formerly `src/weights.rnn` in the monorepo)."""
    return nnnoiseless_crate_dir() / "src" / "weights.rnn"


def nnnoiseless_bin():
    override = os.environ.get("NNNOISELESS_BIN")
    if override:
        return Path(override)
    sibling = nnnoiseless_crate_dir() / "target/release/nnnoiseless"
    if sibling.exists():
        return sibling
    return ROOT / "target/release/nnnoiseless"
