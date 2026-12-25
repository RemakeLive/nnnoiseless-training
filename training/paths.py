"""Locate the Rust binaries this pipeline shells out to.

Resolution order per binary: environment variable, then the modular
layout (bridge crate in this repo, nnnoiseless crate in the pinned
`nnnoiseless` repo), then the old monorepo `target/release/...` path.
Defaults are anchored at this file's repo root, so callers may run from
any working directory.
"""
import os
import json
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def training_features_bin():
    return Path(os.environ.get(
        "NNNOISELESS_TRAINING_FEATURES", ROOT / "bridge/target/release/training_features"))


def vi_frame_cost_bin():
    return Path(os.environ.get(
        "NNNOISELESS_VI_FRAME_COST", ROOT / "bridge/target/release/vi_frame_cost"))


@lru_cache(maxsize=1)
def pinned_crate_dir():
    metadata = subprocess.check_output([
        "cargo", "metadata", "--locked", "--format-version", "1",
        "--manifest-path", str(ROOT / "bridge/Cargo.toml"),
    ])
    return next(Path(pkg["manifest_path"]).parent for pkg in json.loads(metadata)["packages"]
                if pkg["name"] == "nnnoiseless")


def nnnoiseless_crate_dir():
    override = os.environ.get("NNNOISELESS_CRATE_DIR")
    return Path(override) if override else pinned_crate_dir()


def default_model():
    """The crate's built-in weights (formerly `src/weights.rnn` in the monorepo)."""
    return nnnoiseless_crate_dir() / "src" / "weights.rnn"


def nnnoiseless_bin():
    override = os.environ.get("NNNOISELESS_BIN")
    if override:
        return Path(override)
    pinned = nnnoiseless_crate_dir() / "target/release/nnnoiseless"
    if pinned.exists():
        return pinned
    return ROOT / "target/release/nnnoiseless"
