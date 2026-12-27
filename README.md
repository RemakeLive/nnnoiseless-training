# nnnoiseless-training

Python training and evaluation pipeline for the native RNNoise-style
models in the `nnnoiseless` crate. Split out of the former
monorepo.

- [Native training and reproduction](docs/training.md)
- [Model lineage, FastEnhancer distillation, datasets and licenses](docs/model-lineage.md)

The native `.rnn` candidates and the FastEnhancer ONNX students are separate families. The latter were trained using Inworld Voice Isolator as a teacher in [fastenhancer-students](https://github.com/nglmercer/fastenhancer-students/tree/training-code).

## Layout prerequisites

Cargo fetches the pinned Git revision. Build both Rust components:

```sh
cargo build --locked --release --manifest-path "$(python3 -c 'from training.paths import nnnoiseless_crate_dir; print(nnnoiseless_crate_dir())')/Cargo.toml" --bin nnnoiseless
cargo build --locked --release --manifest-path bridge/Cargo.toml
```

The bridge crate (`bridge/`) produces `training_features` and
`vi_frame_cost`, the small Rust binaries the Python pipeline shells out
to for feature extraction and frame-cost timing. Binary locations are
resolved in `training/paths.py` (env overrides:
`NNNOISELESS_BIN`, `NNNOISELESS_TRAINING_FEATURES`,
`NNNOISELESS_VI_FRAME_COST`, `NNNOISELESS_CRATE_DIR`).

## Contents

- `training/` — data preparation, model, training, evaluation and the
  Voice Isolator (VI) experiment scripts, plus their test suites.
- `training/results/` — frozen measured results (evidence, not inputs).
- `training/*.rnn` — candidate weights produced here. The three CLI
  presets shipped in the crate (`fast`, `balanced`, `best`) are copies
  kept under `nnnoiseless/src/presets/`; treat the crate copies as the
  deployed artifacts and this repo as their provenance.

Local data (`training/data/`, `training/cache/`, checkpoints, rendered
audio) is gitignored. Native weights trained here have no redistribution
license yet — see the [license map](docs/model-lineage.md#distribution-rules).

## Licensing

Training code is Apache-2.0 (see `LICENSE`, identical to
`training/LICENSE`); retain the root `NOTICE` for credit. This does not
license the weights produced. The upstream crate's BSD-3-Clause text
(`COPYING`) lives in the `nnnoiseless` repo.
