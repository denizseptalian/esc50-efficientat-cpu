"""Mengukur waktu inferensi per klip (5 detik audio) di CPU, termasuk ekstraksi mel.

Contoh:
    python -m src.benchmark --threads 1 4
"""
import argparse
import json
import os
import platform
import time
import warnings

import numpy as np
import torch

from src.models import build_model, count_params
from src.train import make_mel

warnings.filterwarnings("ignore", category=UserWarning)


@torch.no_grad()
def time_model(name, threads, n_warmup=10, n_runs=100):
    torch.set_num_threads(threads)
    model = build_model(name).eval()
    mel = make_mel().eval()
    x = torch.randn(1, 160000)
    for _ in range(n_warmup):
        model(mel(x).unsqueeze(1))
    times = []
    for _ in range(n_runs):
        t = time.perf_counter()
        model(mel(x).unsqueeze(1))
        times.append((time.perf_counter() - t) * 1000)
    return dict(model=name, threads=threads, params=count_params(model),
                median_ms=float(np.median(times)), p90_ms=float(np.percentile(times, 90)),
                mean_ms=float(np.mean(times)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--out", default="results/benchmark_cpu.json")
    args = ap.parse_args()
    rows = []
    for th in args.threads:
        for name in ["mn04", "mn10", "cnn"]:
            r = time_model(name, th, n_runs=args.runs)
            print(r, flush=True)
            rows.append(r)
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(cpu=cpu, torch=torch.__version__, clip_seconds=5, batch_size=1, rows=rows), f, indent=2)


if __name__ == "__main__":
    main()
