"""Validation costs, hash lock and one external evaluation, as separate commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from paths import vi_frame_cost_bin
from suite import CLI, digest
from variant_cost import benchmark
from vi_external import ESC, LIBRI, METADATA, prepare
from vi_score import BASES, VI, ROOT, measure, read_log, table
from vi_select import RUNS

LOCK = ROOT/"frozen.json"
MODELS = {**BASES, **{name: Path(f"training/candidate-{name}.rnn") for name in RUNS}}
FRAME = vi_frame_cost_bin()
REPO = Path(os.environ.get("VI_REPO", "../voice-isolator"))
VENV = REPO/".venv/bin/python"
VAL = [ROOT/f"val-{n}.jsonl" for n in ("base", *VI, "raw", "candidates")]


def costs(folder):
    if json.loads((folder/"cases.json").read_text()) != read_log(VAL[0])[0]["cases"]:
        raise ValueError("Expected validation")
    raw = b"".join((folder/f"{i}-mix.pcm").read_bytes() for i in range(0, 72, 12))
    os.sched_setaffinity(0, [min(os.sched_getaffinity(0))])
    with (ROOT/"frames.jsonl").open("x") as log:
        for name, path in MODELS.items():
            ns = subprocess.check_output([FRAME, path], input=raw)
            ms = np.fromstring(ns.decode(), sep=" ")/1e6
            if len(ms) != 12000:
                raise ValueError("Frame count")
            row = dict(name=name, sha256=digest(path), n=len(ms), mean_ms=ms.mean(),
                       p50_ms=np.median(ms), p95_ms=np.percentile(ms, 95),
                       p99_ms=np.percentile(ms, 99), max_ms=ms.max(), over_10=int((ms >= 10).sum()))
            print(json.dumps(row), file=log, flush=True)
            print(row, flush=True)
    with (ROOT/"cost.json").open("x") as log:
        json.dump(benchmark(list(MODELS.values()), 5), log, indent=2)


def manifest():
    frames = read_log(ROOT/"frames.jsonl")
    if len(frames) != len(MODELS) or any(r["p99_ms"] > 1 or r["sha256"] != digest(MODELS[r["name"]])
                                         for r in frames):
        raise ValueError("CPU budget or model mismatch")
    candidates = read_log(VAL[-1])[1:]
    for row in candidates:
        if row["sha256"] != digest(MODELS[row["name"]]) or row["parity"]["max_error"] > 1e-3:
            raise ValueError("Validation mismatch")
    chosen = max(candidates, key=lambda r: r["rank"])
    files = [CLI, *MODELS.values(), *sorted(Path("training").glob("*.py")),
             *VAL, ROOT/"frames.jsonl", ROOT/"cost.json"]
    return dict(sha256={str(p): digest(p) for p in files}, libri=LIBRI, esc=ESC, metadata=METADATA,
                vi={mode: read_log(ROOT/f"val-{mode}.jsonl")[1]["sha256"] for mode in VI},
                vi_commit=subprocess.check_output(["git", "-C", REPO,
                                                   "rev-parse", "HEAD"], text=True).strip(),
                selected=chosen["name"], models={k: str(v) for k, v in MODELS.items()})


def final(scratch):
    if manifest() != json.loads(LOCK.read_text()):
        raise ValueError("Frozen inputs changed")
    folder = scratch/"final"
    if (ROOT/"final-rn.jsonl").exists() or (ROOT/"final-vi.jsonl").exists():
        raise FileExistsError("Final already run")
    prepare(scratch/"archives", folder)
    (folder/"started").touch(exist_ok=False)
    with ThreadPoolExecutor(1) as pool:
        cpu = pool.submit(measure, folder, ROOT/"final-rn.jsonl", MODELS)
        for mode in VI:
            subprocess.run([VENV, "-B", "training/vi_render.py", folder, mode],
                           env=dict(os.environ, HF_HUB_OFFLINE="1"), check=True)
        cpu.result()
    measure(folder, ROOT/"final-vi.jsonl", dict.fromkeys(VI))
    for row in read_log(ROOT/"final-vi.jsonl")[1:]:
        if row["sha256"] != json.loads(LOCK.read_text())["vi"][row["name"]]:
            raise ValueError("Voice Isolator mismatch")
    table([ROOT/"final-rn.jsonl", ROOT/"final-vi.jsonl"], ROOT/"final.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("cost", "freeze", "final"))
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    if args.action == "cost":
        costs(args.scratch/"val")
    elif args.action == "freeze":
        table(VAL, ROOT/"validation.csv")
        data = manifest()
        with LOCK.open("x") as f:
            json.dump(data, f, indent=2)
            print(file=f)
        print(data["selected"])
    else:
        final(args.scratch)
