"""Run from the repository root after building the bridge crate (bridge/)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np

from paths import training_features_bin

ROOT = Path("training")
CACHE = ROOT / "cache"
SAMPLES = 2000 * 480
SEED = 1729


def sources():
    rng = np.random.default_rng(SEED)
    for name in ("speech", "background_noise", "foreground_noise"):
        pcm = np.memmap(ROOT / "data" / f"{name}_subset.sw", "<i2", "r")
        blocks = rng.permutation(len(pcm) // SAMPLES)
        k = len(blocks) // 10
        if k < 1:
            raise ValueError(f"Insufficient data for {name}")
        yield pcm, {"val": blocks[:k], "test": blocks[k:2*k], "train": blocks[2*k:]}


def rms(x):
    return np.sqrt(np.mean(x*x, dtype=np.float64))


def mixture(split, i, inputs):
    rng = np.random.default_rng([SEED, ("train", "val", "test").index(split), i])
    channels, ids = [], []
    for pcm, partitions in inputs:
        blocks = partitions[split]
        b = int(rng.choice(blocks) if split == "train" else blocks[i % len(blocks)])
        ids.append(b)
        x = pcm[b*SAMPLES:(b+1)*SAMPLES].astype(np.float32)
        x /= max(rms(x), 1)
        channels.append(x)
    speech, bg, fg = channels
    # Two pauses with 10 ms fades. Keep a single scale for the entire mix.
    for start in (2, 12):
        lo = int(rng.uniform(start, start+4) * 48000)
        hi = lo + int(rng.uniform(0.4, 2) * 48000)
        speech[lo:hi] = 0
        speech[lo-480:lo] *= np.linspace(1, 0, 480)
        speech[hi:hi+480] *= np.linspace(0, 1, 480)
    fg_scale = rng.uniform(0.2, 1.4) if rng.random() < 0.7 else 0
    noise = bg + fg_scale * fg
    snr = rng.uniform(-5, 20) if split == "train" else (-5, 0, 5, 10, 15, 20)[i % 6]
    if split == "train" and rng.random() < 0.05:
        noise.fill(0)
        snr = None
    else:
        noise *= rms(speech) / max(rms(noise), 1e-6) * 10**(-snr/20)
    pair = np.stack((speech, speech + noise), axis=1)
    scale = min(10**rng.uniform(2.7, 3.7), 31000 / max(abs(pair).max(), 1))
    pair = np.rint(pair * scale).astype("<i2")
    return pair, dict(index=i, blocks=ids, snr_db=snr, fg_scale=fg_scale, scale=float(scale))


def prepare(split, count, inputs, workers):
    out = np.memmap(CACHE / f"{split}.f32", "<f4", "w+", shape=(count, 2000, 65))

    def generate(i):
        pair, record = mixture(split, i, inputs)
        if split == "test":
            for c, label in enumerate(("clean", "mix")):
                pair[:, c].tofile(CACHE / f"{i}-{label}.pcm")
        result = subprocess.run([str(training_features_bin())],
                                input=pair.tobytes(), stdout=subprocess.PIPE, check=True)
        rows = np.frombuffer(result.stdout, "<f4").reshape(2000, 65)
        if not np.isfinite(rows).all():
            raise ValueError(f"Non-finite features: {split} {i}")
        out[i] = rows
        return record

    with ThreadPoolExecutor(workers) as pool, (CACHE / f"{split}.jsonl").open("w") as f:
        # Bound the number of pending jobs even for large caches.
        for first in range(0, count, 64):
            for record in pool.map(generate, range(first, min(first+64, count))):
                print(json.dumps(record), file=f)
            print(split, min(first+64, count), flush=True)
    out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    inputs = list(sources())
    for split, n in (("val", 12), ("test", 12), ("train", args.train)):
        prepare(split, n, inputs, args.workers)
