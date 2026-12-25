"""Fine-tune the shipped model on CUDA, selecting checkpoints after i8 rounding."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import Model, cache, loss, predict
from paths import default_model

SEED = 1729
CHUNK = 50
STEPS = 2000 // CHUNK


def capture(model, batch, spectral_loss=None):
    # Only forward + backward are captured. Warmup never steps the optimizer.
    rows = torch.zeros(CHUNK, batch, 65 + (66 if spectral_loss else 0), device="cuda")
    state = [torch.zeros(batch, n, device="cuda") for n in model.state_sizes]

    if spectral_loss:
        state.append(torch.zeros(batch, 22, device="cuda"))

    def backward():
        model.zero_grad(set_to_none=True)
        pred, new = model(rows[..., :42], rows[..., 64:65] >= 0, state[:3], qat=True)
        if spectral_loss:
            value, previous = spectral_loss(pred, rows[..., 42:65], rows[..., 65:], state[3])
            new = (*new, previous)
        else:
            value = loss(pred, rows[..., 42:])
        value.backward()
        return value.detach(), [h.detach() for h in new]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        value, new = backward()

    def step(block, reset):
        rows.copy_(block)
        for h, next_h in zip(state, new):
            if reset:
                h.zero_()
            else:
                h.copy_(next_h)
        graph.replay()
        return value.clone()

    return step


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    data = cache("train")
    val = torch.tensor(cache("val")).transpose(0, 1).contiguous()
    check = Model.fresh(args.widths) if args.widths else Model(args.initial)
    model = copy.deepcopy(check).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True)
    out = Path("training/checkpoints") / args.run
    out.mkdir(parents=True)
    log = (out / "metrics.jsonl").open("w")

    def report(**record):
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        print(line, file=log, flush=True)

    def validation():
        check.load_state_dict(model.state_dict())
        return loss(predict(check, val, qat=True), val[..., 42:]).item()

    report(**vars(args), seed=SEED, gpu=torch.cuda.get_device_name(),
           torch=torch.__version__, cuda=torch.version.cuda, chunk=CHUNK,
           sequences=len(data), baseline=validation())
    step = capture(model, args.batch)
    best = float("inf")
    total = 0
    elapsed = 0
    losses = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for group in range(args.groups):
        ids = rng.choice(len(data), args.batch, replace=False)
        batch = torch.from_numpy(data[ids]).transpose(0, 1).contiguous().cuda()
        for i, block in enumerate(batch.split(CHUNK)):
            losses.append(step(block, i == 0))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for p in model.parameters():
                    p.clamp_(-128/256, 127/256)
            total += 1
        if (group+1) % args.every and group+1 < args.groups:
            continue
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        history = torch.stack(losses).tolist()
        score = validation()
        checkpoint = out / f"step-{total}.pt"
        torch.save(dict(model=model.state_dict(), descriptors=model.descriptors,
                        optimizer=optimizer.state_dict(),
                        step=total, rng=rng.bit_generator.state, args=vars(args),
                        validation=score), checkpoint)
        if score < best:
            best = score
            check.export(out / "best.rnn")
        report(step=total, train_mean=float(np.mean(history)), first=history[0],
               last=history[-1], validation=score, best=best, seconds=elapsed,
               steps_s=total/elapsed, chunks_s=total*args.batch/elapsed,
               sequences_s=total*args.batch/STEPS/elapsed,
               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        losses.clear()
        start = time.perf_counter()
    log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--groups", type=int, required=True, help="40 updates per group")
    parser.add_argument("--every", type=int, default=8, help="groups per checkpoint")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.00015)
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--initial", default=str(default_model()))
    init.add_argument("--widths", nargs=4, type=int, metavar=("DENSE", "VAD", "NOISE", "DENOISE"))
    train(parser.parse_args())
