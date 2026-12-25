"""Evaluate the deployed CLI on the held-out test partition, with its default DSP."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from paths import nnnoiseless_bin

CACHE = Path("training/cache")


def read(path):
    pcm = np.fromfile(path, "<i2").astype(np.float64)
    if len(pcm) != 2000*480:
        raise ValueError(f"Unexpected sample count for {path}")
    return pcm


def metrics(clean, estimate):
    s = clean - clean.mean()
    y = estimate - estimate.mean()
    alpha = (y*s).sum() / (s*s).sum()
    target = alpha*s
    si_sdr = 10*np.log10((target**2).sum() / ((y-target)**2).sum())
    snr = 10*np.log10((clean**2).sum() / ((estimate-clean)**2).sum())
    # Evaluate residual noise in complete 100 ms windows of digital silence.
    pauses = (clean.reshape(-1, 4800) == 0).all(axis=1)
    residual = estimate.reshape(-1, 4800)[pauses]
    pause_dbfs = 10*np.log10(max(np.mean(residual**2), 1e-12)/32768**2)
    return dict(si_sdr=si_sdr, snr=snr, pause_dbfs=pause_dbfs)


def evaluate(candidate):
    scores = []
    for line in (CACHE / "test.jsonl").read_text().splitlines():
        example = json.loads(line)
        i = example["index"]
        mix = CACHE / f"{i}-mix.pcm"
        clean = read(CACHE / f"{i}-clean.pcm")
        result = {"index": i, "mix": metrics(clean, read(mix))}
        for name, options in (("baseline", []), ("candidate", ["--model", candidate])):
            output = CACHE / f"{i}-{name}.pcm"
            subprocess.run([str(nnnoiseless_bin()), *options, mix, output], check=True)
            result[name] = metrics(clean, read(output))
        scores.append(result)
    means = {name: {key: np.mean([row[name][key] for row in scores])
                    for key in scores[0][name]} for name in ("mix", "baseline", "candidate")}
    print(json.dumps(dict(means=means, examples=scores), allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    evaluate(parser.parse_args().candidate)
