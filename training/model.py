"""Local RnnModel layout. Matrices use [input, output] as in src/rnn.rs."""
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn

from paths import default_model

BASE = default_model()
HEADER = struct.pack("<4sHH", b"NNNM", 2, 6)
V2_LAYER = struct.Struct("<BBII")
KINDS = (0, 1, 1, 1, 0, 0)
ACTIVATIONS = (torch.tanh, torch.sigmoid, torch.relu)


def architecture(widths, activations=(0, 2, 2, 2, 1, 1)):
    d, v, n, s = widths
    inputs = (42, d, 42+d+v, 42+v+n, s, v)
    outputs = (d, v, n, s, 22, 1)
    if any(not isinstance(x, int) or not 1 <= x <= 4096 for x in inputs + outputs):
        raise ValueError("Invalid layer dimensions")
    if len(activations) != 6 or any(a not in range(3) for a in activations):
        raise ValueError("Invalid activation")
    return tuple(zip(KINDS, activations, inputs, outputs))


def shapes(kind, inputs, n):
    return ((inputs, 3*n), (n, 3*n), (3*n,)) if kind else ((inputs, n), (n,))


def decode(data):
    v2 = data.startswith(b"NNNM")
    if v2 and not data.startswith(HEADER):
        raise ValueError("Invalid version or layer count")
    pos = len(HEADER) if v2 else 0
    descriptors, arrays = [], []
    for kind in KINDS:
        if v2:
            if pos + V2_LAYER.size > len(data):
                raise ValueError("Truncated v2 layer")
            tag, act, inputs, n = V2_LAYER.unpack_from(data, pos)
            pos += V2_LAYER.size
            if tag != kind or not (1 <= inputs <= 4096 and 1 <= n <= 4096):
                raise ValueError("Invalid v2 layer")
        else:
            inputs, n, act = data[pos:pos+3]
            pos += 3
            if not (1 <= inputs <= 127 and 1 <= n <= 127):
                raise ValueError("Invalid legacy layer")
        descriptors.append((kind, act, inputs, n))
        layer = []
        for shape in shapes(kind, inputs, n):
            values = np.frombuffer(data, np.int8, int(np.prod(shape)), pos)
            pos += values.size
            layer.append(values.reshape(shape))
        arrays.append(layer)
    expected = architecture([desc[3] for desc in descriptors[:4]],
                            [desc[1] for desc in descriptors])
    if tuple(descriptors) != expected or pos != len(data):
        raise ValueError("Inconsistent dimensions or trailing data")
    return expected, arrays


def quantize(x):
    return (x * 256).round().clamp(-128, 127)


class Model(nn.Module):
    def __init__(self, path=BASE, *, descriptors=None):
        super().__init__()
        if descriptors is None:
            descriptors, arrays = decode(Path(path).read_bytes())
        else:
            arrays = None
        self.descriptors = descriptors
        self.state_sizes = tuple(desc[3] for desc in descriptors[1:4])
        self.layers = nn.ModuleList()
        for i, (kind, _, inputs, n) in enumerate(descriptors):
            layer = nn.ParameterList()
            for j, shape in enumerate(shapes(kind, inputs, n)):
                if arrays is None:
                    param = torch.zeros(shape)
                    if param.ndim == 2:
                        nn.init.xavier_uniform_(param)
                else:
                    param = torch.tensor(arrays[i][j], dtype=torch.float32) / 256
                layer.append(nn.Parameter(param))
            self.layers.append(layer)

    @classmethod
    def fresh(cls, widths, **kwargs):
        return cls(descriptors=architecture(widths, **kwargs))

    def export(self, path, *, legacy=False):
        if legacy and any(max(desc[2:]) > 127 for desc in self.descriptors):
            raise ValueError("Too wide for v1")
        with Path(path).open("wb") as f:
            if not legacy:
                f.write(HEADER)
            for desc, layer in zip(self.descriptors, self.layers):
                _, act, inputs, n = desc
                f.write(bytes((inputs, n, act)) if legacy else V2_LAYER.pack(*desc))
                for p in layer:
                    f.write(quantize(p.detach()).to(torch.int8).cpu().numpy().tobytes())

    def forward(self, x, valid, state=None, qat=False):
        # Time-major, batch second. Straight-through gradients for i8 rounding.
        def weights(layer):
            for p in layer:
                yield p + (quantize(p)/256 - p).detach() if qat else p

        if state is None:
            state = [x.new_zeros(x.shape[1], n) for n in self.state_sizes]
        dense, voice, noise, suppress, gains, vad = map(weights, self.layers)
        w, b = dense
        act = [ACTIVATIONS[desc[1]] for desc in self.descriptors]
        d = act[0](x @ w + b)
        v = gru(d, valid, state[0], *voice, act[1])
        n = gru(torch.cat((d, v, x), -1), valid, state[1], *noise, act[2])
        s = gru(torch.cat((v, n, x), -1), valid, state[2], *suppress, act[3])
        wg, bg = gains
        wv, bv = vad
        pred = torch.cat((act[4](s @ wg + bg), act[5](v @ wv + bv)), -1)
        return pred * valid, (v[-1], n[-1], s[-1])


def gru(x, valid, h, w, recurrent, bias, activation):
    n = h.shape[-1]
    gates, candidate = recurrent.split([2*n, n], -1)
    rows = []
    for xt, active in zip((x @ w + bias).unbind(), valid.unbind()):
        zr, c = xt.split([2*n, n], -1)
        z, r = (zr + h @ gates).sigmoid().chunk(2, -1)
        c = activation(c + (r * h) @ candidate)
        h = torch.where(active, z*h + (1-z)*c, h)
        rows.append(h)
    return torch.stack(rows)


def cache(split):
    base = Path("training/cache") / split
    rows = np.memmap(base.with_suffix(".f32"), "<f4", "r").reshape(-1, 2000, 65)
    # A preallocated memmap can have its full size after an interrupted build.
    with base.with_suffix(".jsonl").open() as manifest:
        if sum(1 for _ in manifest) != len(rows):
            raise ValueError(f"Incomplete cache: {split}")
    return rows


def loss(pred, target):
    g = target[..., :22]
    valid = g >= 0
    err2 = (pred[..., :22].clamp_min(1e-8).sqrt() - g.clamp_min(0).sqrt()).square()
    gain = ((err2 + 10*err2.square()) * valid).sum() / valid.sum().clamp_min(1)
    vad = target[..., 22]
    activity = ((pred[..., 22] - vad).square() * (vad >= 0)).sum() / (vad >= 0).sum().clamp_min(1)
    return gain + 0.1*activity


@torch.no_grad()
def predict(model, rows, qat=False):
    state = None
    predictions = []
    for block in rows.split(50):
        y, state = model(block[..., :42], block[..., 64:] >= 0, state, qat)
        predictions.append(y)
    return torch.cat(predictions)


def parity(path, split, rows, folder, output):
    """Check one split, with both Rust and PyTorch reading the same feature cache."""
    import os
    import subprocess
    import sys

    model = Model(path)
    from paths import nnnoiseless_crate_dir
    subprocess.run(["cargo", "test", "--locked", "--release", "--lib", "predict_cache",
                    "--", "--ignored"], cwd=str(nnnoiseless_crate_dir()),
                    env=dict(os.environ, NNN_MODEL=str(Path(path).resolve()),
                    NNN_SPLIT=split, NNN_CACHE_DIR=str(Path(folder).resolve()),
                    NNN_OUTPUT_DIR=str(Path(output).resolve())),
                    stdout=sys.stderr, check=True)
    rows = torch.tensor(rows).transpose(0, 1).contiguous()
    pred = predict(model, rows)
    ref = np.fromfile(output / f"{split}.pred", "<f4").reshape(-1, 2000, 23)
    ref = torch.from_numpy(ref).transpose(0, 1)
    diff = (pred-ref).abs()
    torch.testing.assert_close(pred, ref, atol=1e-3, rtol=0)
    active = rows[..., 64] >= 0
    vad_error = ref[..., 22] - rows[..., 64]
    return dict(rust_loss=loss(ref, rows[..., 42:]).item(),
                vad_mse=vad_error[active].square().mean().item(),
                mae=diff.mean().item(), max_error=diff.max().item())


if __name__ == "__main__":
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--split", choices=("val", "test"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path(os.getenv("NNN_OUTPUT_DIR", "training/cache"))
    splits = [args.split] if args.split else ["val", "test"]
    scores = {s: parity(args.path, s, cache(s), Path("training/cache"), output) for s in splits}
    print(json.dumps(scores, indent=2, allow_nan=False))
