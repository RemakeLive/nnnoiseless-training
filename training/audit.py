"""Independent CLI test or paired timing on validation audio after weights are frozen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from paths import default_model
from prepare import CACHE
from waveform import CLI, compare, manifest, score, validation

BASE = default_model()


def test(candidate):
    records = manifest("test")
    if len(records) != 12 or [r["index"] for r in records] != list(range(12)):
        raise ValueError("Unexpected test manifest")
    a = score(CACHE, records, None)
    b = score(CACHE, records, candidate)
    return dict(examples=[dict(index=r["index"], snr_db=r["snr_db"], baseline=x, candidate=y)
                          for r, x, y in zip(records, a, b)],
                baseline=compare(a, a), candidate=compare(a, b))


def paired(a, b):
    return dict(baseline=float(a), candidate=float(b), change_pct=float(100*(b/a-1)))


def benchmark(candidate, pairs):
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, [cpu])
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        validation(folder)
        audio = folder / "joined.pcm"
        with audio.open("wb") as dest:
            for i in range(12):
                dest.write((folder / f"{i}-mix.pcm").read_bytes())

        def run(path):
            opts = ["--model", path] if path else []
            start = time.perf_counter()
            proc = subprocess.run(["/usr/bin/time", "-f", "%M", CLI, *opts,
                                   audio, folder / "out.pcm"], stderr=subprocess.PIPE, check=True)
            elapsed = time.perf_counter() - start
            if (folder / "out.pcm").stat().st_size != audio.stat().st_size:
                raise ValueError("Unexpected output length")
            return dict(seconds=elapsed, rss_kib=int(proc.stderr))

        models = [("baseline", None), ("candidate", candidate)]
        for _, path in models:
            run(path)
        samples = [{key: run(path) for key, path in (models if i % 2 == 0 else models[::-1])}
                   for i in range(pairs)]
        result = dict(cpu=cpu, audio_seconds=audio.stat().st_size/96000, samples=samples,
                      bytes=paired(BASE.stat().st_size, candidate.stat().st_size))
        for key in ("seconds", "rss_kib"):
            a, b = [np.array([s[name][key] for s in samples]) for name, _ in models]
            result[key] = dict(mean=paired(a.mean(), b.mean()), median=paired(np.median(a), np.median(b)),
                               paired_median_pct=100*np.median(b/a - 1))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("test", "benchmark"))
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    with args.output.open("x") as log:
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (CLI, BASE, args.candidate)}
        result = test(args.candidate) if args.mode == "test" else benchmark(args.candidate, args.pairs)
        json.dump(dict(sha256=hashes, **result), log, indent=2, allow_nan=False)
        print({k: v for k, v in result.items() if k not in ("samples", "examples")})
