"""Recombine validation blocks only, permuting pairings and SNRs across rounds."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from prepare import SEED, mixture, sources
from waveform import score, compare


def remixes(folder, rounds):
    rng = np.random.default_rng(SEED+1)
    inputs = list(sources())
    records = []
    for group in range(rounds):
        permuted = [(pcm, {"val": rng.permutation(parts["val"])}) for pcm, parts in inputs]
        for i in range(12*(group+1), 12*(group+2)):
            pair, info = mixture("val", i, permuted)
            records.append(info)
            for j, label in enumerate(("clean", "mix")):
                pair[:, j].tofile(folder / f"{i}-{label}.pcm")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, args.output.open("x") as log:
        folder = Path(tmp)
        records = remixes(folder, args.rounds)
        print(json.dumps(records), file=log)
        for path in [None, *args.models]:
            rows = score(folder, records, path)
            if path is None:
                base = rows
            summary = compare(base, rows)
            print(json.dumps(dict(path=str(path or "nnnoiseless/src/weights.rnn"), summary=summary,
                                  scores=rows), allow_nan=False), file=log, flush=True)
            print(path, *[f"{s['mean_change']:+.3f}/{s['median_change']:+.3f}"
                  f" {s['wins']}W {s['worst_gain']:+.3f}" for s in summary.values()], flush=True)
