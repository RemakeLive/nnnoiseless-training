#!/usr/bin/env bash
# Run from the repository root. Never overwrite existing results.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export VI_REPO=${VI_REPO:-/home/ubuntu/repos/voice-isolator}
P=${PYTHON_RN:-/home/ubuntu/nnnoiseless-train-venv/bin/python}
V="$VI_REPO/.venv/bin/python"
D=$(mktemp -d)
echo "Scratch $D"
# The repro tree below is an isolated copy; point the Python pipeline and
# cargo at the pinned crate repo with an absolute path captured now,
# before cd-ing into the scratch tree.
export NNNOISELESS_CRATE_DIR="${NNNOISELESS_CRATE_DIR:-$("$P" -c 'from training.paths import nnnoiseless_crate_dir; print(nnnoiseless_crate_dir())')}"
R=training/results/vi
export PYTHONPATH=training

if [[ ${1:-check} == check ]]; then
    "$P" - "$D" <<'PY'
import json
from pathlib import Path
import sys
from calibrate import calibrate
from suite import digest
from vi_score import ROOT, read_log, table
from vi_final import VAL

tmp = Path(sys.argv[1])
for row in read_log(VAL[-1])[1:]:
    name = row["name"]
    path, = calibrate(tmp/name, [ROOT/f"{name}-unscaled.rnn"], [row["scale"]])
    if digest(path) != row["sha256"] or path.read_bytes() != Path(row["path"]).read_bytes():
        raise ValueError(name)
    print(name, digest(path))
for name, logs in (("validation", VAL), ("final", [ROOT/"final-rn.jsonl", ROOT/"final-vi.jsonl"])):
    path = tmp/f"{name}.csv"
    table(logs, path)
    if path.read_bytes() != (ROOT/path.name).read_bytes():
        raise ValueError(path)
    print(path.name, "OK")
for filename, expected in json.loads((ROOT/"frozen.json").read_text())["sha256"].items():
    if not filename.startswith("target/") and digest(Path(filename)) != expected:
        raise ValueError(filename)
PY
    exit
fi

[[ $1 == full ]]
# New tree with the tracked sources. Only link the existing local training inputs.
mkdir "$D/repro"
git archive HEAD -- . ':!training/results/vi' ':!training/candidate-vi*.rnn' \
    ':!training/candidate-control256.rnn' | tar -x -C "$D/repro"
ln -s "$PWD/training/data" "$D/repro/training/data"
mkdir "$D/repro/training/cache"
for f in train.f32 train.jsonl balance-train.npy; do
    ln -s "$PWD/training/cache/$f" "$D/repro/training/cache/$f"
done
cd "$D/repro"
mkdir -p "$R" "$D/archives"
sha256sum -c training/results/inputs.sha256
grep 'cache/train\.' training/results/cache.sha256 | sha256sum -c -
cargo build --locked --release --manifest-path "$NNNOISELESS_CRATE_DIR/Cargo.toml" --bin nnnoiseless
cargo build --locked --release --manifest-path bridge/Cargo.toml
"$P" training/vi_data.py "$D/val"
"$P" training/vi_oracle.py "$D/val"
"$P" training/vi_oracle.py "$D/val" --raw
"$P" training/vi_score.py "$D/val" "$R/val-base.jsonl" original fast balanced best oracle
"$P" training/vi_score.py "$D/val" "$R/val-raw.jsonl" raw-oracle
for mode in offline streaming; do
    "$V" training/vi_render.py "$D/val" "$mode"
    "$P" training/vi_score.py "$D/val" "$R/val-$mode.jsonl" "$mode"
done
"$P" training/vi_augment.py "$D/train"
"$P" training/vi_train.py "$D/train" normalize
"$V" training/vi_render.py "$D/train" offline --precision fp16
"$P" training/vi_train.py "$D/train" teacher
cp "$D"/train/{extra,teacher}.jsonl "$R/"
"$P" training/vi_train.py "$D/train" control
"$P" training/vi_select.py control256 "$D/val"
for w in 256 384 512; do
    "$P" training/vi_train.py "$D/train" train --width "$w"
    "$P" training/vi_select.py "vi$w" "$D/val"
done
"$P" training/vi_select.py verify
"$P" training/vi_final.py cost "$D"
"$P" training/vi_final.py freeze "$D"
curl -fsSL --retry 3 https://www.openslr.org/resources/12/test-clean.tar.gz -o "$D/archives/test-clean.tar.gz"
curl -fsSL --retry 3 https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/meta/esc50.csv -o "$D/archives/esc50.csv"
"$P" training/vi_final.py final "$D"
"$P" training/vi_summary.py
