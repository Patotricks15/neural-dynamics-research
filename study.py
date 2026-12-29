"""Neural Networks as Dynamical Systems: reproducible research pilot."""
from __future__ import annotations
import argparse
import io
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from common import RESULTS, SEED, binary_metrics, checked_path, har, save_result


class SharedFieldNet(nn.Module):
    def __init__(self, features: int, steps: int, method: str) -> None:
        super().__init__()
        if steps < 1 or method not in {"euler", "heun"}:
            raise ValueError("Invalid integration method")
        self.encoder = nn.Linear(features, 32)
        self.field = nn.Linear(32, 32)
        self.head = nn.Linear(32, 6)
        self.steps = steps
        self.method = method

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x).tanh()
        dt = 1.0 / self.steps
        for _ in range(self.steps):
            first = self.field(z).tanh()
            if self.method == "heun":
                second = self.field(z + dt * first).tanh()
                z = z + dt * (first + second) / 2
            else:
                z = z + dt * first
        return self.head(z)


def train_ode(x: np.ndarray, y: np.ndarray, method: str, steps: int, epochs: int) -> SharedFieldNet:
    torch.manual_seed(SEED)
    model = SharedFieldNet(x.shape[1], steps, method)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
        print(f"{method} steps={steps} epoch={epoch + 1}/{epochs}", flush=True)
    return model.eval()


def plot_ode(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    baseline = {r["noise_std"]: r["test_accuracy"] for r in rows if r["method"] == "euler" and r["steps"] == 4}
    for method, steps in (("euler", 4), ("euler", 8), ("heun", 4)):
        group = [r for r in rows if r["method"] == method and r["steps"] == steps]
        x = [r["noise_std"] for r in group]
        y = [r["test_accuracy"] for r in group]
        label = f"{method}, {steps} steps ({group[0]['field_evaluations']} evals)"
        axes[0].plot(x, y, marker="o", label=label)
        if (method, steps) != ("euler", 4):
            axes[1].plot(x, [(r["test_accuracy"] - baseline[r["noise_std"]]) * 100 for r in group],
                         marker="o", label=label)
    axes[0].set(xlabel="Noise std (standardized features)", ylabel="Test accuracy",
                title="Absolute accuracy", ylim=(0, 1))
    axes[1].axhline(0, color="#777", linestyle="--")
    axes[1].set(xlabel="Noise std (standardized features)", ylabel="Difference in percentage points",
                title="Difference versus Euler, 4 steps")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Same test subjects and perturbations; one training seed")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_ode(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
            x_test: np.ndarray, y_test: np.ndarray, epochs: int, output: Path, subjects: dict) -> None:
    rows = []
    rng = np.random.default_rng(SEED)
    noise = rng.normal(size=x_test.shape).astype(np.float32)
    for method, steps in (("euler", 4), ("euler", 8), ("heun", 4)):
        model = train_ode(x_train, y_train, method, steps, epochs)
        with torch.inference_mode():
            val_acc = float((model(torch.from_numpy(x_val)).argmax(1).numpy() == y_val).mean())
            for sigma in (0.0, 0.1, 0.2, 0.4):
                perturbed = torch.from_numpy(x_test + sigma * noise)
                acc = float((model(perturbed).argmax(1).numpy() == y_test).mean())
                rows.append({"method": method, "steps": steps, "field_evaluations": steps * (2 if method == "heun" else 1),
                             "noise_std": sigma, "validation_accuracy": val_acc, "test_accuracy": acc})
    folder = save_result("07-neural-dynamics", {"dataset": "UCI HAR", "epochs": epochs, "seed": SEED,
        "subjects": subjects, "rows": rows,
        "notes": "Learned shared field, Euler and Heun; same epochs and initialization. Equal field evaluations do not imply equal wall time."}, output)
    plot_ode(rows, folder / "figure.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural Networks as Dynamical Systems")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("threads and epochs must be positive")
    folder = args.output / "07-neural-dynamics"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {folder}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):

        x, y, groups, x_test, y_test, test_groups = har()
        train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(x, y, groups))
        scaler = StandardScaler().fit(x[train_idx])
        x_train = scaler.transform(x[train_idx]).astype(np.float32)
        x_val = scaler.transform(x[val_idx]).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        subjects = {"train": len(np.unique(groups[train_idx])), "validation": len(np.unique(groups[val_idx])),
                    "test": len(np.unique(test_groups))}
        if (set(groups[train_idx]) & set(groups[val_idx])
                or set(groups[train_idx]) & set(test_groups)
                or set(groups[val_idx]) & set(test_groups)):
            raise ValueError("Subject overlap between train, validation or test")

        run_ode(x_train, y[train_idx], x_val, y[val_idx], x_test, y_test, args.epochs, args.output, subjects)


if __name__ == "__main__":
    main()
