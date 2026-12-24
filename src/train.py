"""Melatih satu model pada satu fold ESC-50 di CPU.

Contoh:
    python -m src.train --model mn10 --fold 5
"""
import argparse
import json
import math
import os
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from efficientat.preprocess import AugmentMelSTFT
from src.data import WaveDataset, load_cache, load_meta
from src.models import build_model, count_params

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULTS = {
    # model pretrained: fine-tune singkat dengan lr kecil
    "mn04": dict(epochs=20, lr=3e-4),
    "mn10": dict(epochs=20, lr=2e-4),
    # CNN dari nol: butuh epoch lebih banyak dan lr lebih besar
    "cnn": dict(epochs=40, lr=1e-3),
}


def make_mel():
    # parameter sama dengan resep ESC-50 EfficientAT (32 kHz, 128 mel, hop 10 ms)
    return AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320, n_fft=1024,
                          freqm=0, timem=0, fmin=0, fmax=None, fmin_aug_range=10, fmax_aug_range=2000)


def lr_lambda(epochs, warmup=2):
    def f(e):
        if e < warmup:
            return (e + 1) / warmup
        p = (e - warmup) / max(1, epochs - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))
    return f


@torch.no_grad()
def evaluate(model, mel, loader):
    model.eval(); mel.eval()
    ys, ps = [], []
    for x, y in loader:
        logits, _ = model(mel(x).unsqueeze(1))
        ys.append(y.numpy()); ps.append(logits.softmax(-1).numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mn04", "mn10", "cnn"], required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--mixup_alpha", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--esc_dir", default="data/ESC-50-master")
    ap.add_argument("--cache", default="data/esc50_32k.npy")
    ap.add_argument("--out_dir", default="results/runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = DEFAULTS[args.model]
    epochs = args.epochs or d["epochs"]
    lr = args.lr or d["lr"]

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    meta = load_meta(args.esc_dir)
    waves = load_cache(args.esc_dir, args.cache)
    tr = (meta.fold != args.fold).values
    te = ~tr
    train_ds = WaveDataset(waves[tr], meta.target.values[tr], train=True)
    test_ds = WaveDataset(waves[te], meta.target.values[te], train=False)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=64)

    mel = make_mel()
    model = build_model(args.model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4 if args.model == "cnn" else 0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(epochs))
    beta = torch.distributions.Beta(args.mixup_alpha, args.mixup_alpha)

    history = []
    t_start = time.time()
    for ep in range(epochs):
        model.train(); mel.train()
        t0, losses = time.time(), []
        for x, y in train_dl:
            with torch.no_grad():
                s = mel(x).unsqueeze(1)
            if args.mixup_alpha > 0:
                lam = beta.sample((s.size(0),))
                lam = torch.maximum(lam, 1 - lam)
                idx = torch.randperm(s.size(0))
                s = s * lam.view(-1, 1, 1, 1) + s[idx] * (1 - lam.view(-1, 1, 1, 1))
                logits, _ = model(s)
                loss = (F.cross_entropy(logits, y, reduction="none") * lam
                        + F.cross_entropy(logits, y[idx], reduction="none") * (1 - lam)).mean()
            else:
                logits, _ = model(s)
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        sched.step()
        ys, ps = evaluate(model, mel, test_dl)
        acc = float((ps.argmax(1) == ys).mean())
        history.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)), test_acc=acc,
                            epoch_sec=time.time() - t0))
        print(f"[{args.model} fold {args.fold}] epoch {ep+1}/{epochs} loss {np.mean(losses):.3f} "
              f"acc {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.model}_fold{args.fold}"
    np.savez(os.path.join(args.out_dir, f"{tag}_pred.npz"), y_true=ys, y_prob=ps)
    torch.save(model.state_dict(), os.path.join(args.out_dir, f"{tag}.pt"))
    with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as f:
        json.dump(dict(model=args.model, fold=args.fold, epochs=epochs, lr=lr, batch_size=args.batch_size,
                       mixup_alpha=args.mixup_alpha, params=count_params(model),
                       final_test_acc=history[-1]["test_acc"], train_minutes=(time.time() - t_start) / 60,
                       threads=args.threads, history=history), f, indent=2)


if __name__ == "__main__":
    main()
