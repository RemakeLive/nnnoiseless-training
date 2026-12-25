"""Deterministic stratified evaluation. Only the frozen manifest can enter test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from evaluate import read
from model import BASE, Model, parity
from prepare import SAMPLES, SEED, rms, sources
from paths import default_model, training_features_bin
from waveform import CLI

FEATURES = training_features_bin()
FROZEN = Path("training/results/variants/frozen.json")
SNRS = (-5, 0, 5, 10, 15, 20)
LEVELS = (120, 1200, 5000)


def cases():
    for snr, fg, pause, level in product(SNRS, (0, 1), (False, True), LEVELS):
        yield "mixed", snr, fg, pause, level
    for pause, level in product((False, True), LEVELS):
        yield "clean", None, 0, pause, level
    for fg, level in product((0, 1), LEVELS):
        yield "noise", None, fg, False, level
    yield "silence", None, 0, False, 0


def generate(split, index, case, inputs):
    kind, snr, fg, pause, level = case
    rng = np.random.default_rng([SEED, 85, ("val", "test").index(split), index])
    channels, ids = [], []
    for pcm, parts in inputs:
        block = int(rng.choice(parts[split]))
        ids.append(block)
        x = pcm[block*SAMPLES:(block+1)*SAMPLES].astype("f")
        channels.append(x/max(rms(x), 1))
    speech, bg, front = channels
    if pause:
        for start in (2, 12):
            lo = int(rng.uniform(start, start+4)*48000)
            hi = lo + int(rng.uniform(0.4, 2)*48000)
            speech[lo:hi] = 0
            speech[lo-480:lo] *= np.linspace(1, 0, 480)
            speech[hi:hi+480] *= np.linspace(0, 1, 480)
    noise = bg + fg*front
    noise /= max(rms(noise), 1e-6)
    if kind == "mixed":
        noise *= rms(speech)*10**(-snr/20)
    elif kind == "clean":
        noise.fill(0)
    else:
        speech.fill(0)
    pair = np.stack((speech, speech+noise), axis=1)
    scale = min(level, 31000/max(abs(pair).max(), 1))
    pair = np.rint(pair*scale).astype("<i2")
    info = dict(index=index, kind=kind, snr_db=snr, foreground=fg, pauses=pause,
                level=level, scale=float(scale), blocks=ids,
                sha256=hashlib.sha256(pair.tobytes()).hexdigest())
    return pair, info


def prepare_suite(folder, split, pool):
    inputs = list(sources())
    grid = list(cases())
    rows = np.memmap(folder / f"{split}.f32", "<f4", "w+", shape=(len(grid), 2000, 65))

    def build(i):
        pair, info = generate(split, i, grid[i], inputs)
        for j, label in enumerate(("clean", "mix")):
            pair[:, j].tofile(folder / f"{i}-{label}.pcm")
        data = subprocess.run([FEATURES], input=pair.tobytes(), stdout=subprocess.PIPE, check=True)
        rows[i] = np.frombuffer(data.stdout, "<f4").reshape(2000, 65)
        return info

    records = list(pool.map(build, range(len(grid))))
    rows.flush()
    if not np.isfinite(rows).all():
        raise ValueError("Invalid features")
    return records, rows


def metrics(clean, estimate):
    # Same definitions as evaluate.metrics, with undefined values represented by null.
    result = dict(si_sdr=None, snr=None, pause_dbfs=None)
    if clean.any():
        s = clean - clean.mean()
        y = estimate - estimate.mean()
        target = ((y*s).sum() / (s*s).sum())*s
        result["si_sdr"] = 10*np.log10((target**2).sum() / ((y-target)**2).sum())
        result["snr"] = 10*np.log10((clean**2).sum() / ((estimate-clean)**2).sum())
    pauses = (clean.reshape(-1, 4800) == 0).all(axis=1)
    if pauses.any():
        residual = estimate.reshape(-1, 4800)[pauses]
        result["pause_dbfs"] = 10*np.log10(max(np.mean(residual**2), 1e-12)/32768**2)
    return result


def summarize(records, scores, base):
    def compare(key, ids):
        ids = [i for i in ids if scores[i][key] is not None]
        if not ids:
            return None
        a, b = [np.array([rows[i][key] for i in ids]) for rows in (base, scores)]
        gain = (b-a) * (-1 if key == "pause_dbfs" else 1)
        return dict(count=len(ids), mean=b.mean(), median=np.median(b), delta=(b-a).mean(),
                    wins=int((gain > 0).sum()), ties=int((gain == 0).sum()),
                    losses=int((gain < 0).sum()), worst_gain=gain.min(),
                    worst_index=ids[gain.argmin()])

    groups = {kind: [i for i, r in enumerate(records) if r["kind"] == kind]
              for kind in ("mixed", "clean", "noise", "silence")}
    for key in ("snr_db", "foreground", "pauses", "level"):
        for val in sorted({records[i][key] for i in groups["mixed"]}):
            groups[f"{key}={val}"] = [i for i in groups["mixed"] if records[i][key] == val]
    return {group: {key: compare(key, ids) for key in scores[0]} for group, ids in groups.items()}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(split, paths, output):
    torch.set_num_threads(1)
    hashes = {str(p): digest(p) for p in [CLI, FEATURES, *paths]}
    with output.open("x") as log, TemporaryDirectory() as tmp, ThreadPoolExecutor(5) as pool:
        folder = Path(tmp)
        records, rows = prepare_suite(folder, split, pool)
        print(json.dumps(dict(split=split, sha256=hashes, cases=records)), file=log, flush=True)
        comparisons = {}
        for path in paths:
            model = Model(path)
            copy = folder / "roundtrip.rnn"
            model.export(copy, legacy=path == BASE)
            if copy.read_bytes() != path.read_bytes():
                raise ValueError(f"Roundtrip mismatch: {path}")
            check = parity(path, split, rows, folder, folder)
            opts = [] if path == BASE else ["--model", path]

            def render(i):
                out = folder / f"{i}-out.pcm"
                subprocess.run([CLI, *opts, folder / f"{i}-mix.pcm", out], check=True)
                return metrics(read(folder / f"{i}-clean.pcm"), read(out))

            scores = list(pool.map(render, range(len(records))))
            if path in (BASE, Path("training/candidate-balanced.rnn")):
                comparisons[path.stem] = scores
            summaries = {k: summarize(records, scores, v) for k, v in comparisons.items()}
            macs = sum(p.numel() for p in model.parameters() if p.ndim == 2)
            result = dict(path=str(path), descriptors=model.descriptors, macs=macs,
                          bytes=path.stat().st_size, parity=check, vs=summaries, scores=scores)
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            print(path, check, summaries[BASE.stem]["mixed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="*", type=Path)
    args = parser.parse_args()
    if args.split == "test":
        frozen = json.loads(FROZEN.read_text())
        # Frozen manifest keys are monorepo-era paths; resolve the default
        # model into the sibling crate without altering the recorded evidence.
        raw = list(frozen["models"])
        models = [default_model() if p == "src/weights.rnn" else Path(p) for p in raw]
        if args.models or models[0] != BASE or any(digest(p) != frozen["models"][r] for p, r in zip(models, raw)):
            parser.error("Test requires the exact frozen models, without overrides")
    else:
        models = [BASE, *args.models]
    evaluate(args.split, models, args.output)
