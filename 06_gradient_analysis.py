"""
Experiment 06: Gradient Conflict Analysis
==========================================
Per-step logging of gradient alignment between L_CE and L_aux.
Tracks cosine similarity, relative magnitudes, and gradient conflict decomposition.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import time
import matplotlib.pyplot as plt
from collections import defaultdict

P = 97
EMBED_DIM = 128
HIDDEN_DIM = 512
EPOCHS = 50_000
LOG_FREQ = 100       # fine-grained gradient logging
METRIC_FREQ = 1000   # coarser accuracy/rank logging
SEEDS = [42, 137, 2024]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def make_data(seed):
    X = torch.cartesian_prod(torch.arange(P), torch.arange(P)).to(DEVICE)
    y = (X[:, 0] + X[:, 1]) % P
    torch.manual_seed(seed)
    idx = torch.randperm(len(X))
    s = len(X) // 2
    return X[idx[:s]], y[idx[:s]], X[idx[s:]], y[idx[s:]]


class ModularMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(P, EMBED_DIM)
        self.fc1 = nn.Linear(EMBED_DIM * 2, HIDDEN_DIM)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(HIDDEN_DIM, P)

    def forward(self, x):
        e = torch.cat([self.emb(x[:, 0]), self.emb(x[:, 1])], dim=-1)
        h = self.relu(self.fc1(e))
        logits = self.fc2(h)
        return logits, h


def proj_l2(h):
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)


def get_flat_grad(model):
    """Flatten all gradients into a single vector."""
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.data.reshape(-1))
        else:
            grads.append(torch.zeros(p.numel(), device=DEVICE))
    return torch.cat(grads)


def effective_rank(H):
    with torch.no_grad():
        S = torch.linalg.svdvals(H.float())
        S = S / (S.sum() + 1e-12)
        S = S[S > 1e-12]
        return (-(S * S.log()).sum()).exp().item()


def train_with_gradient_analysis(seed, lam=0.05):
    """Train aux model with detailed gradient telemetry."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_train, y_train, X_test, y_test = make_data(seed)

    model = ModularMLP().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    history = defaultdict(list)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits, h = model(X_train)

        # --- Compute CE gradients ---
        loss_ce = ce_fn(logits, y_train)
        loss_ce.backward(retain_graph=True)
        grad_ce = get_flat_grad(model).clone()
        model.zero_grad()

        # --- Compute Aux gradients ---
        loss_aux = mse_fn(h, proj_l2(h))
        (lam * loss_aux).backward()
        grad_aux = get_flat_grad(model).clone()
        model.zero_grad()

        # --- Combined step ---
        loss_total = loss_ce + lam * loss_aux
        # Recompute forward pass for clean gradients
        logits2, h2 = model(X_train)
        loss_ce2 = ce_fn(logits2, y_train)
        loss_aux2 = mse_fn(h2, proj_l2(h2))
        (loss_ce2 + lam * loss_aux2).backward()
        optimizer.step()

        if epoch % LOG_FREQ == 0:
            # Gradient metrics
            cos_sim = torch.nn.functional.cosine_similarity(
                grad_ce.unsqueeze(0), grad_aux.unsqueeze(0)
            ).item()
            norm_ce = grad_ce.norm().item()
            norm_aux = grad_aux.norm().item()
            ratio = norm_ce / (norm_aux + 1e-12)

            # Decompose aux gradient into CE-aligned and CE-orthogonal components
            proj_onto_ce = (grad_aux @ grad_ce) / (grad_ce @ grad_ce + 1e-12) * grad_ce
            orth_component = grad_aux - proj_onto_ce
            aligned_mag = proj_onto_ce.norm().item()
            orthog_mag = orth_component.norm().item()

            history["epoch_grad"].append(epoch)
            history["cos_sim"].append(cos_sim)
            history["norm_ce"].append(norm_ce)
            history["norm_aux"].append(norm_aux)
            history["norm_ratio"].append(ratio)
            history["aligned_mag"].append(aligned_mag)
            history["orthog_mag"].append(orthog_mag)

        if epoch % METRIC_FREQ == 0:
            model.eval()
            with torch.no_grad():
                train_acc = (torch.argmax(logits, 1) == y_train).float().mean().item()
                val_logits, val_h = model(X_test)
                val_acc = (torch.argmax(val_logits, 1) == y_test).float().mean().item()
                _, h_all = model(torch.cat([X_train, X_test], 0))
                erank = effective_rank(h_all)

            history["epoch_metric"].append(epoch)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(val_acc)
            history["eff_rank"].append(erank)

            if epoch % 5000 == 0:
                print(f"  [seed={seed}] Epoch {epoch:5d} | Test: {val_acc*100:.1f}% | "
                      f"Rank: {erank:.0f} | cos(CE,aux): {cos_sim:.4f}")

    return dict(history)


def main():
    print(f"Device: {DEVICE}")
    print("Gradient Conflict Analysis — Aux λ=0.05")
    print("=" * 60)

    all_results = {}
    t0 = time.time()

    for seed in SEEDS:
        print(f"\n>>> Seed {seed}")
        all_results[str(seed)] = train_with_gradient_analysis(seed, lam=0.05)

    results_file = os.path.join(RESULTS_DIR, "06_gradient_analysis.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    make_plots(all_results)
    print(f"Total time: {time.time() - t0:.0f}s")


def make_plots(all_results):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for seed_str, hist in all_results.items():
        epochs_g = hist["epoch_grad"]
        epochs_m = hist["epoch_metric"]

        # Row 1: Gradient metrics
        axes[0, 0].plot(epochs_g, hist["cos_sim"], alpha=0.7, label=f"seed={seed_str}")
        axes[0, 1].plot(epochs_g, hist["norm_ce"], alpha=0.7, label=f"||∇CE|| s={seed_str}")
        axes[0, 1].plot(epochs_g, hist["norm_aux"], alpha=0.7, linestyle="--", label=f"||∇aux|| s={seed_str}")
        axes[0, 2].plot(epochs_g, hist["norm_ratio"], alpha=0.7, label=f"seed={seed_str}")

        # Row 2: Decomposition + accuracy
        axes[1, 0].plot(epochs_g, hist["aligned_mag"], alpha=0.7, label=f"aligned s={seed_str}")
        axes[1, 0].plot(epochs_g, hist["orthog_mag"], alpha=0.7, linestyle="--", label=f"orthog s={seed_str}")
        axes[1, 1].plot(epochs_m, hist["test_acc"], alpha=0.7, label=f"seed={seed_str}")
        axes[1, 2].plot(epochs_m, hist["eff_rank"], alpha=0.7, label=f"seed={seed_str}")

    titles = [
        "Cosine Similarity cos(∇CE, ∇Aux)",
        "Gradient Norms",
        "||∇CE|| / ||∇Aux|| Ratio",
        "Gradient Decomposition (aligned vs orthogonal)",
        "Test Accuracy",
        "Effective Rank",
    ]
    for i, ax in enumerate(axes.flat):
        ax.set_title(titles[i])
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6)

    axes[0, 0].axhline(y=0, color="red", linestyle="--", alpha=0.5)
    axes[1, 1].set_ylim(-0.05, 1.05)

    plt.suptitle("Gradient Conflict Analysis (λ=0.05, 3 seeds)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "06_gradient_analysis.png"), dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
