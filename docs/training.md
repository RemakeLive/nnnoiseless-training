# Training native RNNoise models

[Repository README](../README.md) · [Model lineage and distillation](model-lineage.md)

Use this guide to reproduce the original Tesla T4 fine-tune or the subsequent CPU-trained balanced candidate. See [model results](https://github.com/RemakeLive/nnnoiseless-apps/blob/main/docs/model-results.md) for the measurements, model hashes, and limitations. These candidates are optional. Training does not replace the built-in weights or change the inference API.

## Model compatibility

The Rust runtime expects 42 input features, 22 band gains, and one voice-activity (VAD) output. The built-in model uses this architecture:

| Layer | Inputs | Outputs | Activation |
|---|---:|---:|---|
| Input projection | 42 | 24 | tanh |
| Voice GRU | 24 | 24 | ReLU |
| Noise GRU | 90 | 48 | ReLU |
| Suppression GRU | 114 | 96 | ReLU |
| Gains | 96 | 22 | sigmoid |
| VAD | 24 | 1 | sigmoid |

The noise GRU receives the projection, voice GRU output, and original features. The suppression GRU receives the voice and noise GRU outputs plus the features. The update and reset gates use sigmoid. The candidate hidden state applies the reset gate **before** recurrent multiplication: `c = ReLU(… + (r * h) @ Uc)`; the new state is `z * h + (1 - z) * c`.

[The local PyTorch model](../training/model.py) mirrors [Rust inference](https://github.com/RemakeLive/nnnoiseless/blob/20d949d6ea34a265ed72dc2f0b03970623849e4b/src/rnn.rs) and exports six-layer NNNM v2 files. Weights and biases use signed 8-bit quantization at scale 1/256 in row-major order, with update, reset, and candidate gates in that order. Fine-tuning simulates quantization in the forward pass with straight-through gradients. Do not substitute PyTorch checkpoints, ONNX files, or current Xiph RNNoise model blobs for a native `.rnn` file. The [modern Xiph model](https://github.com/xiph/rnnoise/blob/main/torch/rnnoise/rnnoise.py) has a different topology and feature layout; its training-scale recommendations are not a requirement for this model.

## Data and redistribution

The original runs used three file-range subsets from [Xiph's RNNoise data](https://media.xiph.org/rnnoise/data/). Place the exact signed 16-bit little-endian, mono 48 kHz PCM inputs in `training/data/`:

| File | Size |
|---|---:|
| `speech_subset.sw` | 512 MiB |
| `background_noise_subset.sw` | 256 MiB |
| `foreground_noise_subset.sw` | 64 MiB |

The [input SHA-256 manifest](../training/results/inputs.sha256) identifies the exact bytes. The download offsets, source versions, and speaker and session identifiers were not recorded. Without the original inputs, this is a reproduction recipe, not a self-contained public dataset.

The [model lineage guide](model-lineage.md) covers native model ancestry and the separate teacher/student FastEnhancer work.

The crate uses [BSD-3-Clause](https://github.com/RemakeLive/nnnoiseless/blob/20d949d6ea34a265ed72dc2f0b03970623849e4b/COPYING). The [pinned Xiph recipe](https://github.com/xiph/rnnoise/tree/70f1d256acd4b34a572f999a05c87bf00b67730d) and [upstream source catalog](https://github.com/xiph/rnnoise/blob/70f1d256acd4b34a572f999a05c87bf00b67730d/datasets.txt) document general provenance, but do not identify the license of each exact input range or establish permission to redistribute these candidate weights. Verify source-level terms and document the resulting model's redistribution rights before distributing it as a release asset. The existence of checkpoint files in Git is not proof of redistribution rights. Source audio, generated PCM, feature caches, and optimizer checkpoints stay outside Git.

## Prepare the original cache

Run commands from the repository root using Bash. The crate is resolved from the pinned Git revision in the bridge manifest (or an explicit NNNOISELESS_CRATE_DIR override). The original environment used Python 3.10.12, NumPy 2.2.6, PyTorch 2.9.1+cu128, and rustc 1.100.0. The T4 used driver 580.196.07; the CPU follow-up also used SciPy 1.15.3. Activate your equivalent Python environment first. For the verification commands, install GNU coreutils; the paired benchmark also needs GNU time at `/usr/bin/time` and Linux CPU-affinity support.

```bash
crate="$(python3 -c 'from training.paths import nnnoiseless_crate_dir; print(nnnoiseless_crate_dir())')"
# The original manifest stores the base weight path relative to the old monorepo.
awk '$2 != "src/weights.rnn"' training/results/inputs.sha256 | sha256sum -c -
grep '  src/weights.rnn$' training/results/inputs.sha256 | (cd "$crate" && sha256sum -c -)
cargo build --locked --release --manifest-path "$crate/Cargo.toml" --bin nnnoiseless
cargo build --locked --release --manifest-path bridge/Cargo.toml
python training/prepare.py --train 1024
sha256sum -c training/results/cache.sha256
python training/test_model.py
python training/model.py "$crate/src/weights.rnn"
```

Preparation overwrites the feature cache. Its hashes were recorded on AVX2+FMA; SIMD rounding differences on a different CPU may prevent a byte-for-byte match. If hashes differ, report the difference and the hardware path rather than claiming exact reproduction.

- The script splits each source into complete 20-second blocks and shuffles them with seed 1729. It reserves separate groups of 10% (rounded down) for validation and test before generating mixtures. The 1,024 training mixtures reuse source blocks. Each 12-clip holdout uses 12 speech blocks, 12 background blocks, and only three foreground blocks; disjoint samples do not establish disjoint speakers or environments.
- Each 20-second sequence has 2,000 frames of 480 samples. Mixing includes RMS normalization, two speech pauses with fades, and foreground sound with probability 0.7 at scale 0.2–1.4. Training SNR is uniform from −5 to +20 dB except for 55 clean sequences. Validation and test each use two passes through −5, 0, 5, 10, 15, and 20 dB. The common peak limit is 31,000, and no reverberation is added.
- [Rust feature extraction](../bridge/src/bin/training_features.rs) applies the same high-pass filter and window to clean speech and mixture. Each row contains 42 mixed-audio features, 22 targets `min(1, sqrt(E_speech / E_mix))`, and one energy-based soft VAD target. Gains with mixed-band energy below 0.01 are masked; when the DSP skips a silent frame, the training loss excludes it and the recurrent state is retained. The VAD target is an energy proxy, not a human annotation.

## Reproduce the Tesla T4 fine-tune

The GPU run starts from the built-in weights. It uses Adam in FP32 at 0.00015, clips gradient norm to 1, and samples batches of 64 sequences without replacement within each batch. The recurrent state carries across 50-frame chunks with truncated gradients, then resets between batches. Each group performs 40 updates. The loss combines the mean of `e² + 10e⁴` over valid gains, where `e = sqrt(predicted) - sqrt(target)`, with 0.1 times the valid VAD mean squared error.

```bash
crate="$(python3 -c 'from training.paths import nnnoiseless_crate_dir; print(nnnoiseless_crate_dir())')"
python training/train.py smoke-repeat --groups 1
python training/train.py t4-repeat --groups 320 --every 16
python training/export.py training/checkpoints/t4-repeat training/cache/repeat.rnn
cmp training/cache/repeat.rnn training/checkpoints/t4-repeat/best.rnn
python training/model.py training/cache/repeat.rnn
python training/evaluate.py training/cache/repeat.rnn
cargo test --locked --all-targets --manifest-path "$crate/Cargo.toml"
```

Use fresh run names so existing checkpoints are not overwritten. The original selection was step 7,040, the minimum quantized CPU validation loss, without using test metrics. The commands that compare predictions and evaluate audio also run on CPU. To inspect the already frozen T4 candidate, run `model.py` and `evaluate.py` with `training/candidate.rnn` after preparing the cache.

## Reproduce the balanced candidate

The balanced candidate preserves the same model shape and i8 format. The original follow-up ran on one PyTorch CPU thread on a Xeon Platinum 8259CL.

1. [Spectral preparation](../training/spectral.py) estimates squared error from `|X · (B g) − S|²`: high-pass-filtered mixture `X`, clean reference `S`, and DSP band interpolation `B` applied to the 22 gains. It uses a 960-sample window, 480-sample hop, and 400 frequency bins. It stores the per-band quadratic terms, neighboring-band products, clean correlation, and clean energy.
2. [Fine-tuning](../training/balance.py) normalizes spectral error by the built-in model's mean error on each sequence. It approximates gain decay with the maximum of the predicted gain and 0.6 times the previous smoothed gain. It omits pitch filtering and overlap-add reconstruction. On silent skipped frames its approximate smoother decays, unlike the DSP, which retains the previous gain. Use end-to-end CLI metrics, not the approximation alone, to judge quality.
3. The selected `pauses` run weights digitally silent clean frames three times in the spectral term, adds 0.35 times the original feature loss and 0.20 times masked VAD MSE, and uses Adam at 0.00012. It starts from the built-in model, with seed 1729, gradient norm capped at 1, QAT, 64 sequences per batch, and a 50-frame gradient horizon. All 1,024 training mixtures remain in their original partition.
4. [Calibration](../training/calibrate.py) multiplies the quantized gain output layer's weights and biases by 1.2, then rounds and saturates them back to i8. It does not change the VAD output layer or add runtime processing. Step 960 was selected on validation and frozen before the final test.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
crate="$(python3 -c 'from training.paths import nnnoiseless_crate_dir; print(nnnoiseless_crate_dir())')"
# The original manifest stores the base weight path relative to the old monorepo.
awk '$2 != "src/weights.rnn"' training/results/inputs.sha256 | sha256sum -c -
grep '  src/weights.rnn$' training/results/inputs.sha256 | (cd "$crate" && sha256sum -c -)
sha256sum -c training/results/cache.sha256
cargo build --locked --release --manifest-path "$crate/Cargo.toml" --bin nnnoiseless
cargo build --locked --release --manifest-path bridge/Cargo.toml

work=$(mktemp -d training/cache/revision.XXXXXX)
run=$(basename "$work")
models=training/checkpoints/balance

# Optional: repeat the original comparison if the original T4 checkpoints exist.
# python training/waveform.py "$work/existing.jsonl" --checkpoints "$work/old"

# Reuse spectral files only if they came from the verified cache above.
test -f training/cache/balance-train.npy || python training/spectral.py
test -f training/cache/balance-reference.npy || python training/balance.py reference
python training/balance.py "$run" --groups 24 --pause 2 --feature 0.35
python training/waveform.py "$work/validation.jsonl" "$models/$run"/step-*.rnn
python training/calibrate.py "$work/cal" "$work/scales.jsonl" "$models/$run/step-960.rnn" --scales 1.2
model="$work/cal/$run-step-960-1.2.rnn"
cmp "$model" training/candidate-balanced.rnn
python training/robustness.py "$work/remix.jsonl" "$model"
python training/val_loss.py "$crate/src/weights.rnn" "$model"
python training/diagnose.py training/candidate.rnn "$model" > "$work/bands.json"
```

The [recorded arguments](../training/results/balance/training.json) cover all CPU sweeps; omitted `anchor` and `quiet` settings are zero. The original exploration ran up to 32 groups. The 24-group repeat reproduced all six checkpoints through step 960 and the calibrated model byte for byte on the recorded environment. Use the JSONL records and checkpoint filenames to reproduce the calibration sweeps. Do not use the held-out test to select another model.

## Verify the frozen model

Use the original cache and source files. Rust format and unit tests can run without the corpus. Prediction parity, the held-out test, and paired timing require the original cache or input files as shown above. The parity script checks all 23 outputs per frame using the Rust reference. The CLI harness checks output alignment and preserves the original split.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
crate="$(python3 -c 'from training.paths import nnnoiseless_crate_dir; print(nnnoiseless_crate_dir())')"
audit=$(mktemp -d training/cache/audit.XXXXXX)
model=training/candidate-balanced.rnn
sha256sum -c training/results/balance/selected.sha256
cargo build --locked --release --manifest-path "$crate/Cargo.toml" --bin nnnoiseless
cargo fmt --manifest-path "$crate/Cargo.toml" --all -- --check
cargo test --locked --all-targets --manifest-path "$crate/Cargo.toml"
python -m unittest discover -v -s training
mkdir "$audit/base" "$audit/new"
NNN_OUTPUT_DIR="$audit/base" python training/model.py "$crate/src/weights.rnn" > "$audit/base.json"
NNN_OUTPUT_DIR="$audit/new" python training/model.py "$model" > "$audit/new.json"
python training/audit.py test "$model" "$audit/test.json"
python training/pause_cost.py "$audit/test.json" > "$audit/pause-cost.json"
python training/audit.py benchmark "$model" "$audit/benchmark.json" --pairs 24
```

Before proposing a default replacement, use documented sources with speaker- and recording-disjoint splits. Measure speech preservation, residual pause noise, VAD errors, latency, and CPU cost; add blinded listening and genuinely new noise and reverberation conditions. More mixtures of the same source blocks do not add speakers.
