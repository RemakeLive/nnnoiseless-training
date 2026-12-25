"""Validation error by band and input SNR, using the same proxy as training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from balance import smooth
from model import Model, cache, predict
from paths import default_model
from prepare import mixture, sources
from spectral import quadratic
from waveform import manifest


def diagnose(paths):
    inputs = list(sources())
    records = manifest("val")
    data = torch.tensor(cache("val")).transpose(0, 1).contiguous()
    spec = np.stack([quadratic(mixture("val", i, inputs)[0]) for i in range(len(records))], axis=1)
    rows = {}
    for path in paths:
        pred = predict(Model(path), data)
        prev = torch.zeros_like(pred[0, :, :22])
        chunks = []
        for chunk in pred[..., :22].split(50):
            applied = smooth(chunk, prev)
            chunks.append(applied)
            prev = applied[-1]
        g = torch.cat(chunks).numpy()
        # Split the shared quadratic term equally over neighbouring bands.
        err = spec[..., :22]*g**2 - 2*spec[..., 43:65]*g
        shared = .5*spec[..., 22:43]*g[..., :-1]*g[..., 1:]
        err[..., 1:] += shared
        err[..., :-1] += shared
        if not rows:
            base = err
            norm = err.sum((0, 2)) + spec[..., -1].sum(0)
        relative = (err-base).sum(0)/norm[:, None]*100
        rows[str(path)] = {str(level): relative[i::6].mean(0).tolist()
                           for i, level in enumerate([-5, 0, 5, 10, 15, 20])}
    print(json.dumps(rows, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    torch.set_num_threads(1)
    diagnose([default_model(), *parser.parse_args().models])
