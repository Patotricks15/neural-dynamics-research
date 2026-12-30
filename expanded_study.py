"""Multi-seed, subject-aware extension of the original HAR pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import HASHES, SEED, har
from study import SharedFieldNet

CONDITIONS = (("euler", 4), ("euler", 8), ("heun", 4))
NOISE = (0.0, 0.1, 0.2, 0.4, 0.8)
SEEDS = (2026, 2027, 2028, 2029, 2030)


def train_model(x, y, x_val, y_val, method, steps, seed, epochs):
    torch.manual_seed(seed)
    model = SharedFieldNet(x.shape[1], steps, method)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256,
        shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        model.eval()
        with torch.inference_mode():
            val_accuracy = (model(torch.from_numpy(x_val)).argmax(1).numpy() == y_val).mean()
        history.append({"epoch": epoch + 1, "train_loss": total_loss / len(y),
                        "validation_accuracy": float(val_accuracy)})
    print(f"{method}-{steps} seed={seed}: validation={val_accuracy:.4f}", flush=True)
    return model, history


def summarize(predictions, labels, subjects, replicates=2000, seed=441):
    """Window-weighted accuracy and paired seed-and-subject bootstrap intervals."""
    if (predictions.ndim != 4 or predictions.shape[1] < 2
            or predictions.shape[-1] != len(labels) or len(labels) != len(subjects)):
        raise ValueError("Predictions must have shape (seeds, conditions, noise, observations)")
    if predictions.shape[0] == 0 or len(labels) == 0 or replicates < 1:
        raise ValueError("Empty observations, seeds, or bootstrap")
    subject_ids, inverse, counts = np.unique(subjects, return_inverse=True, return_counts=True)
    correct = predictions == labels
    by_subject = np.stack([correct[..., inverse == i].sum(axis=-1)
                           for i in range(len(subject_ids))], axis=-1)
    accuracy = correct.mean(axis=-1)
    rng = np.random.default_rng(seed)
    boot = np.empty((replicates,) + accuracy.shape[1:], dtype=float)
    for i in range(replicates):
        seed_idx = rng.integers(0, len(accuracy), size=len(accuracy))
        subject_idx = rng.integers(0, len(subject_ids), size=len(subject_ids))
        # Select the same sampled seeds and subjects for all paired conditions.
        boot[i] = by_subject[seed_idx][..., subject_idx].sum(axis=-1).mean(axis=0) / counts[subject_idx].sum()
    difference = boot - boot[:, 1:2, :]
    subject_accuracy = by_subject / counts
    return {
        "accuracy_by_seed": accuracy.tolist(),
        "mean_accuracy": accuracy.mean(axis=0).tolist(),
        "accuracy_ci95": np.quantile(boot, [0.025, 0.975], axis=0).tolist(),
        "difference_vs_euler8": (accuracy - accuracy[:, 1:2, :]).mean(axis=0).tolist(),
        "difference_ci95": np.quantile(difference, [0.025, 0.975], axis=0).tolist(),
        "subject_ids": subject_ids.tolist(),
        "subject_window_counts": counts.tolist(),
        "subject_mean_accuracy": subject_accuracy.mean(axis=0).tolist(),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    }


def plot_results(summary, output):
    mean = np.asarray(summary["mean_accuracy"])
    ci = np.asarray(summary["accuracy_ci95"])
    diff = np.asarray(summary["difference_vs_euler8"])
    diff_ci = np.asarray(summary["difference_ci95"])
    subject_acc = np.asarray(summary["subject_mean_accuracy"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    colors = ("#2677a6", "#d17913", "#9d3f72")
    for i, (method, steps) in enumerate(CONDITIONS):
        label = f"{method.title()}-{steps} ({steps * (2 if method == 'heun' else 1)} evaluations)"
        axes[0].plot(NOISE, 100 * mean[i], "o-", label=label, color=colors[i])
        axes[0].fill_between(NOISE, 100 * ci[0, i], 100 * ci[1, i], color=colors[i], alpha=.13)
        if i != 1:
            axes[1].plot(NOISE, 100 * diff[i], "o-", label=label, color=colors[i])
            axes[1].fill_between(NOISE, 100 * diff_ci[0, i], 100 * diff_ci[1, i],
                                 color=colors[i], alpha=.13)
            axes[2].plot(summary["subject_ids"],
                         100 * (subject_acc[i, 3] - subject_acc[1, 3]),
                         "o-", label=label, color=colors[i])
    axes[0].set(xlabel="Gaussian noise SD (standardized features)", ylabel="Window accuracy (%)",
                title="Accuracy across noise levels")
    axes[1].set(xlabel="Gaussian noise SD (standardized features)",
                ylabel="Accuracy difference (percentage points)", title="Paired vs Euler-8")
    axes[2].set(xlabel="Test subject ID", ylabel="Accuracy difference (percentage points)",
                title="Per subject at noise SD 0.4")
    for ax in axes[1:]:
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("HAR: five paired training seeds; shaded bands: seed/subject bootstrap 95% intervals")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New, nonexistent output directory")
    parser.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    # Reserve the destination before any training; never clobber previous results.
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=args.threads):
        x, y, groups, x_test, y_test, test_groups = har()
        train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                                  .split(x, y, groups))
        subject_sets = [set(groups[train_idx]), set(groups[val_idx]), set(test_groups)]
        if any(subject_sets[i] & subject_sets[j] for i in range(3) for j in range(i)):
            raise ValueError("Subject overlap between splits")
        scaler = StandardScaler().fit(x[train_idx])
        x_train = scaler.transform(x[train_idx]).astype(np.float32)
        x_val = scaler.transform(x[val_idx]).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        noise = np.random.default_rng(SEED).normal(size=x_test.shape).astype(np.float32)
        predictions = np.empty((len(SEEDS), len(CONDITIONS), len(NOISE), len(y_test)), dtype=np.uint8)
        histories = []
        for seed_index, seed in enumerate(SEEDS):
            for condition_index, (method, steps) in enumerate(CONDITIONS):
                model, history = train_model(x_train, y[train_idx], x_val, y[val_idx],
                                             method, steps, seed, args.epochs)
                histories.append({"seed": seed, "method": method, "steps": steps, "epochs": history})
                with torch.inference_mode():
                    for noise_index, sigma in enumerate(NOISE):
                        inputs = torch.from_numpy(x_test + sigma * noise)
                        predictions[seed_index, condition_index, noise_index] = model(inputs).argmax(1).numpy()
        summary = summarize(predictions, y_test, test_groups)
        report = {
            "dataset": "UCI HAR", "data_sha256": HASHES["har.zip"],
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_source_sha256": hashlib.sha256(Path(__file__).with_name("study.py").read_bytes()).hexdigest(),
            "data_loader_source_sha256": hashlib.sha256(Path(__file__).with_name("common.py").read_bytes()).hexdigest(),
            "python": sys.version, "platform": platform.platform(),
            "versions": {"numpy": np.__version__, "torch": torch.__version__,
                         "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
            "threads": args.threads, "epochs": args.epochs, "seeds": SEEDS,
            "conditions": [{"method": m, "steps": s, "field_evaluations": s * (2 if m == "heun" else 1)}
                           for m, s in CONDITIONS],
            "noise_std": NOISE, "noise_seed": SEED, "split_seed": SEED,
            "subjects": {name: sorted(map(int, values)) for name, values in
                         zip(("train", "validation", "test"), subject_sets)},
            "windows": {"train": len(train_idx), "validation": len(val_idx), "test": len(y_test)},
            "history": histories, "summary": summary,
        }
        np.savez_compressed(args.output / "predictions.npz", predictions=predictions,
                            labels=y_test, subjects=test_groups)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        plot_results(summary, args.output / "figure.png")


if __name__ == "__main__":
    main()
