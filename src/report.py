"""Merangkum hasil 5 fold: tabel akurasi, confusion matrix, dan kurva akurasi per epoch."""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from src.data import load_meta

NAMES = {"mn04": "EfficientAT mn04 (pretrained)", "mn10": "EfficientAT mn10 (pretrained)",
         "cnn": "CNN kecil (dari nol)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--esc_dir", default="data/ESC-50-master")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--out", default="results/summary.json")
    args = ap.parse_args()
    meta = load_meta(args.esc_dir)
    classes = meta.drop_duplicates("target").sort_values("target").category.tolist()
    os.makedirs(args.fig_dir, exist_ok=True)

    bench = {}
    if os.path.exists("results/benchmark_cpu.json"):
        for r in json.load(open("results/benchmark_cpu.json"))["rows"]:
            bench[(r["model"], r["threads"])] = r["median_ms"]

    summary = {}
    fig_curve, ax_curve = plt.subplots(figsize=(7, 4))
    for model in ["mn04", "mn10", "cnn"]:
        runs = sorted(glob.glob(os.path.join(args.runs, f"{model}_fold*.json")))
        if not runs:
            continue
        accs, ys, ps, mins, hist = {}, [], [], [], []
        for r in runs:
            j = json.load(open(r))
            accs[j["fold"]] = j["final_test_acc"]
            mins.append(j["train_minutes"])
            hist.append([h["test_acc"] for h in j["history"]])
            pred = np.load(r.replace(".json", "_pred.npz"))
            ys.append(pred["y_true"]); ps.append(pred["y_prob"].argmax(1))
        y, p = np.concatenate(ys), np.concatenate(ps)
        a = np.array(list(accs.values()))
        summary[model] = dict(name=NAMES[model], params=j["params"], epochs=j["epochs"], folds=sorted(accs),
                              acc_per_fold={int(k): v for k, v in sorted(accs.items())},
                              acc_mean=float(a.mean()), acc_std=float(a.std()),
                              macro_f1=float(f1_score(y, p, average="macro")),
                              train_minutes_per_fold=float(np.mean(mins)),
                              cpu_ms_per_clip_1thread=bench.get((model, 1)),
                              cpu_ms_per_clip_4threads=bench.get((model, 4)))
        h = np.array(hist).mean(0)
        ax_curve.plot(range(1, len(h) + 1), h * 100, label=NAMES[model])

        cm = confusion_matrix(y, p, labels=range(50))
        cmn = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(14, 12))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(50)); ax.set_yticks(range(50))
        ax.set_xticklabels(classes, rotation=90, fontsize=7); ax.set_yticklabels(classes, fontsize=7)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Label sebenarnya")
        ax.set_title(f"Confusion matrix ({NAMES[model]}, gabungan {len(accs)} fold, "
                     f"akurasi {a.mean()*100:.1f}%)")
        fig.colorbar(im, fraction=0.03)
        fig.tight_layout(); fig.savefig(os.path.join(args.fig_dir, f"confusion_{model}.png"), dpi=110)
        plt.close(fig)

        # pasangan kelas yang paling sering tertukar
        off = cm.copy(); np.fill_diagonal(off, 0)
        top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:5], off.shape))[0]
        summary[model]["top_confusions"] = [dict(true=classes[i], pred=classes[j], count=int(off[i, j])) for i, j in top]
        per_class = cmn.diagonal()
        order = np.argsort(per_class)
        summary[model]["hardest_classes"] = [dict(cls=classes[i], acc=float(per_class[i])) for i in order[:5]]

    ax_curve.set_xlabel("Epoch"); ax_curve.set_ylabel("Akurasi test rata-rata fold (%)")
    ax_curve.grid(alpha=0.3); ax_curve.legend()
    fig_curve.tight_layout(); fig_curve.savefig(os.path.join(args.fig_dir, "akurasi_per_epoch.png"), dpi=120)

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    for m, s in summary.items():
        print(f"{s['name']}: {s['acc_mean']*100:.2f} ± {s['acc_std']*100:.2f}% (fold {s['folds']}), "
              f"F1 {s['macro_f1']:.3f}, {s['params']/1e6:.2f} M param")


if __name__ == "__main__":
    main()
