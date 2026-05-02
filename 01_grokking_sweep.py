"""
Experiment 01: Comprehensive Grokking Sweep on Modular Addition (a + b mod 97)
==============================================================================
3 seeds × 7 variants × 50k epochs, log every 500 steps.
Tracks: train/test acc, effective rank, weight Frobenius norm, gradient norms.
Reports grokking onset (epoch at which test acc crosses 90%).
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

# ─── Config ──────────────────────────────────────────────────────────────────
P = 97
EMBED_DIM = 128
HIDDEN_DIM = 512
EPOCHS = 50_000
LOG_FREQ = 500
SEEDS = [42, 137, 2024]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─── Data ────────────────────────────────────────────────────────────────────
def make_data(seed):
    X = torch.cartesian_prod(torch.arange(P), torch.arange(P)).to(DEVICE)
    y = (X[:, 0] + X[:, 1]) % P
    torch.manual_seed(seed)
    indices = torch.randperm(len(X))
    split = len(X) // 2
    return (X[indices[:split]], y[indices[:split]],
            X[indices[split:]], y[indices[split:]])


# ─── Model ───────────────────────────────────────────────────────────────────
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
    """L2 normalization (project onto unit sphere)."""
    return h / (h.norm(dim=-1, keepdim=True) + 1e-8)


# ─── Metrics ─────────────────────────────────────────────────────────────────
def effective_rank(H):
    """Effective rank via entropy of normalized singular values."""
    with torch.no_grad():
        S = torch.linalg.svdvals(H.float())
        S = S / (S.sum() + 1e-12)
        S = S[S > 1e-12]
        ent = -(S * S.log()).sum()
        return ent.exp().item()


def weight_frobenius(model):
    """Total Frobenius norm of all parameters."""
    total = 0.0
    with torch.no_grad():
        for p in model.parameters():
            total += p.data.norm().item() ** 2
    return total ** 0.5


# ─── Training ────────────────────────────────────────────────────────────────
VARIANTS = {
    "baseline_wd1e-3":    {"wd": 1e-3, "lam": 0.0,  "detach": False},
    "aux_0.01":           {"wd": 1e-3, "lam": 0.01, "detach": False},
    "aux_0.02":           {"wd": 1e-3, "lam": 0.02, "detach": False},
    "aux_0.05":           {"wd": 1e-3, "lam": 0.05, "detach": False},
    "aux_0.10":           {"wd": 1e-3, "lam": 0.10, "detach": False},
    "detach_0.05":        {"wd": 1e-3, "lam": 0.05, "detach": True},
    "high_l2_wd5e-2":     {"wd": 5e-2, "lam": 0.0,  "detach": False},
}


def train_variant(variant_name, cfg, seed):
    """Train a single variant with a single seed. Returns history dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train, X_test, y_test = make_data(seed)
    model = ModularMLP().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()

    history = defaultdict(list)
    grok_epoch = None  # epoch when test acc first crosses 90%

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits, h = model(X_train)
        loss_ce = ce_loss_fn(logits, y_train)

        loss_aux = torch.tensor(0.0, device=DEVICE)
        if cfg["lam"] > 0:
            h_input = h.detach() if cfg["detach"] else h
            loss_aux = mse_loss_fn(h_input, proj_l2(h_input))

        loss_total = loss_ce + cfg["lam"] * loss_aux
        loss_total.backward()

        # Record gradient norms BEFORE optimizer step
        if epoch % LOG_FREQ == 0:
            grad_norm_total = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm_total += p.grad.data.norm().item() ** 2
            grad_norm_total = grad_norm_total ** 0.5

        optimizer.step()

        # Logging
        if epoch % LOG_FREQ == 0:
            model.eval()
            with torch.no_grad():
                train_preds = torch.argmax(logits, dim=1)
                train_acc = (train_preds == y_train).float().mean().item()

                val_logits, val_h = model(X_test)
                val_preds = torch.argmax(val_logits, dim=1)
                val_acc = (val_preds == y_test).float().mean().item()

                # Compute hidden representations for rank
                _, h_all = model(torch.cat([X_train, X_test], dim=0))
                erank = effective_rank(h_all)
                w_frob = weight_frobenius(model)

            history["epoch"].append(epoch)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(val_acc)
            history["eff_rank"].append(erank)
            history["w_frob"].append(w_frob)
            history["grad_norm"].append(grad_norm_total)
            history["loss_ce"].append(loss_ce.item())
            history["loss_aux"].append(loss_aux.item() if cfg["lam"] > 0 else 0.0)

            if grok_epoch is None and val_acc >= 0.90:
                grok_epoch = epoch

            if epoch % 5000 == 0:
                print(f"  [{variant_name}|seed={seed}] Epoch {epoch:5d} | "
                      f"Train: {train_acc*100:.1f}% | Test: {val_acc*100:.1f}% | "
                      f"Rank: {erank:.0f} | ||W||: {w_frob:.1f}")

    history["grok_epoch"] = grok_epoch
    return dict(history)


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    print(f"Variants: {len(VARIANTS)}, Seeds: {len(SEEDS)}, Epochs: {EPOCHS}")
    print(f"Total runs: {len(VARIANTS) * len(SEEDS)}")
    print("=" * 70)

    all_results = {}
    t0 = time.time()

    for vname, cfg in VARIANTS.items():
        all_results[vname] = {}
        for seed in SEEDS:
            print(f"\n>>> {vname} | seed={seed}")
            history = train_variant(vname, cfg, seed)
            all_results[vname][str(seed)] = history
            elapsed = time.time() - t0
            print(f"    Grok onset: {history['grok_epoch']} | Elapsed: {elapsed:.0f}s")

    # Save results
    results_file = os.path.join(RESULTS_DIR, "01_grokking_sweep.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    # ─── Plotting ────────────────────────────────────────────────────────
    make_plots(all_results)
    print(f"\nTotal time: {time.time() - t0:.0f}s")


def make_plots(all_results):
    """Generate publication-quality plots."""
    colors = {
        "baseline_wd1e-3":   "#7f8c8d",
        "aux_0.01":          "#3498db",
        "aux_0.02":          "#2ecc71",
        "aux_0.05":          "#e74c3c",
        "aux_0.10":          "#9b59b6",
        "detach_0.05":       "#e67e22",
        "high_l2_wd5e-2":    "#1abc9c",
    }

    # --- Plot 1: Test accuracy curves (mean ± std) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for vname, seed_data in all_results.items():
        epochs = None
        accs = []
        ranks = []
        frobs = []
        for seed, hist in seed_data.items():
            epochs = hist["epoch"]
            accs.append(hist["test_acc"])
            ranks.append(hist["eff_rank"])
            frobs.append(hist["w_frob"])

        accs = np.array(accs)
        ranks = np.array(ranks)
        frobs = np.array(frobs)

        mean_acc = accs.mean(axis=0)
        std_acc = accs.std(axis=0)
        mean_rank = ranks.mean(axis=0)
        std_rank = ranks.std(axis=0)
        mean_frob = frobs.mean(axis=0)
        std_frob = frobs.std(axis=0)

        c = colors.get(vname, "#333333")

        # Test accuracy
        axes[0].plot(epochs, mean_acc, color=c, linewidth=1.5, label=vname)
        axes[0].fill_between(epochs, mean_acc - std_acc, mean_acc + std_acc,
                             color=c, alpha=0.15)

        # Effective rank
        axes[1].plot(epochs, mean_rank, color=c, linewidth=1.5, label=vname)
        axes[1].fill_between(epochs, mean_rank - std_rank, mean_rank + std_rank,
                             color=c, alpha=0.15)

        # Weight norm
        axes[2].plot(epochs, mean_frob, color=c, linewidth=1.5, label=vname)
        axes[2].fill_between(epochs, mean_frob - std_frob, mean_frob + std_frob,
                             color=c, alpha=0.15)

    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Test Accuracy")
    axes[0].set_title("Grokking Curves (mean ± std, 3 seeds)")
    axes[0].set_ylim(-0.05, 1.05); axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Effective Rank")
    axes[1].set_title("Representation Rank Dynamics")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("||W||_F")
    axes[2].set_title("Weight Frobenius Norm")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "01_grokking_sweep.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # --- Plot 2: Grokking onset bar chart ---
    fig, ax = plt.subplots(figsize=(8, 4))
    vnames = []
    onsets_mean = []
    onsets_std = []
    for vname, seed_data in all_results.items():
        onsets = []
        for seed, hist in seed_data.items():
            g = hist["grok_epoch"]
            onsets.append(g if g is not None else EPOCHS + 1)
        vnames.append(vname)
        onsets_mean.append(np.mean(onsets))
        onsets_std.append(np.std(onsets))

    bars = ax.barh(vnames, onsets_mean, xerr=onsets_std,
                   color=[colors.get(v, "#333") for v in vnames], alpha=0.8)
    ax.set_xlabel("Epoch of 90% Test Accuracy")
    ax.set_title("Grokking Onset Comparison")
    ax.axvline(x=EPOCHS, color="red", linestyle="--", alpha=0.5, label="Max epochs")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "01_grokking_onset.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # --- Print summary table ---
    print("\n" + "=" * 90)
    print(f"{'Variant':<25} {'Grok Onset (mean±std)':<25} {'Final Test Acc':<20} {'Final Rank':<15}")
    print("=" * 90)
    for vname, seed_data in all_results.items():
        onsets, final_accs, final_ranks = [], [], []
        for seed, hist in seed_data.items():
            g = hist["grok_epoch"]
            onsets.append(g if g is not None else -1)
            final_accs.append(hist["test_acc"][-1])
            final_ranks.append(hist["eff_rank"][-1])
        onset_str = f"{np.mean([o for o in onsets if o > 0]):.0f}±{np.std([o for o in onsets if o > 0]):.0f}" if any(o > 0 for o in onsets) else "Never"
        print(f"{vname:<25} {onset_str:<25} {np.mean(final_accs)*100:.1f}±{np.std(final_accs)*100:.1f}%   {np.mean(final_ranks):.0f}±{np.std(final_ranks):.0f}")
    print("=" * 90)


if __name__ == "__main__":
    main()
