"""Score i8 models with the release CLI. Selection only uses validation audio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from evaluate import metrics, read
from paths import default_model, nnnoiseless_bin
from prepare import CACHE, mixture, sources

CLI = nnnoiseless_bin()
KEYS = ("si_sdr", "snr", "pause_dbfs")


def manifest(split):
    return [json.loads(line) for line in (CACHE / f"{split}.jsonl").read_text().splitlines()]


def validation(folder):
    inputs = list(sources())
    for i, record in enumerate(manifest("val")):
        pair, info = mixture("val", i, inputs)
        if info != record:
            raise ValueError(f"Different validation mix at {i}")
        for j, label in enumerate(("clean", "mix")):
            pair[:, j].tofile(folder / f"{i}-{label}.pcm")


def score(folder, records, path, workers=6):
    def render(record):
        i = record["index"]
        opts = ["--model", path] if path else []
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.pcm"
            subprocess.run([CLI, *opts, folder / f"{i}-mix.pcm", out], check=True)
            return metrics(read(folder / f"{i}-clean.pcm"), read(out))

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(render, records))


def compare(base, rows):
    summary = {}
    for key in KEYS:
        a, b = [np.array([row[key] for row in data]) for data in (base, rows)]
        delta = (b-a) * (-1 if key == "pause_dbfs" else 1)
        summary[key] = dict(mean=b.mean(), median=np.median(b), mean_change=(b-a).mean(),
                            median_change=np.median(b)-np.median(a),
                            wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                            losses=int((delta < 0).sum()), worst_gain=delta.min(),
                            worst_index=int(delta.argmin()))
    return summary


def sweep(paths, output):
    with TemporaryDirectory() as tmp, output.open("x") as log:
        folder = Path(tmp)
        validation(folder)
        records = manifest("val")
        for path in [None, *paths]:
            rows = score(folder, records, path)
            if path is None:
                base = rows
            summary = compare(base, rows)
            actual = path or default_model()
            name = str(actual)
            record = dict(path=name, sha256=hashlib.sha256(Path(actual).read_bytes()).hexdigest(),
                          summary=summary, scores=rows)
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(Path(name).stem, *[f"{s['mean_change']:+.3f}/{s['median_change']:+.3f}"
                  f" {s['wins']}W {s['worst_gain']:+.3f}" for s in summary.values()], flush=True)


def checkpoints(dest):
    import torch
    from model import Model

    dest.mkdir(parents=True)
    for run in ("smoke", "t4"):
        files = (Path("training/checkpoints") / run).glob("step-*.pt")
        for file in sorted(files, key=lambda p: int(p.stem.split("-")[1])):
            ckpt = torch.load(file, map_location="cpu", weights_only=True)
            model = Model(descriptors=ckpt.get("descriptors"))
            model.load_state_dict(ckpt["model"])
            path = dest / f"{run}-{ckpt['step']}.rnn"
            model.export(path)
            yield path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("models", type=Path, nargs="*")
    parser.add_argument("--checkpoints", type=Path)
    args = parser.parse_args()
    sweep(args.models + list(checkpoints(args.checkpoints) if args.checkpoints else []), args.output)
