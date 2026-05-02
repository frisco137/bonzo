"""
Experiment 03: Activation Norm Controls
========================================
Critical control: Is the aux loss effect explained by simply constraining ||h|| → 1?
Compares:
  - aux_l2:       MSE(h, h/||h||)  (the original self-prediction loss)
  - norm_penalty: λ * (||h|| - 1)²  (explicit activation norm regularization)
  - layernorm:    LayerNorm applied to h before classification (no learnable params)
  - specnorm:     Spectral normalization on fc1 and fc2
  - batch_norm:   BatchNorm on h
"""

import torch
import torch.nn as nn
import torch.nn.utils.parametrizations as P_nn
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
LOG_FREQ = 500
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


def effective_rank(H):
    with torch.no_grad():
        S = torch.linalg.svdvals(H.float())
        S = S / (S.sum() + 1e-12)
        S = S[S > 1e-12]
        return (-(S * S.log()).sum()).exp().item()


# ─── Model Variants ──────────────────────────────────────────────────────────

class BaselineMLP(nn.Module):
    """Standard MLP (baseline and for aux/norm penalty variants)."""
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


class LayerNormMLP(nn.Module):
    """MLP with LayerNorm applied to hidden reps (no learnable affine)."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(P, EMBED_DIM)
        self.fc1 = nn.Linear(EMBED_DIM * 2, HIDDEN_DIM)
        self.relu = nn.ReLU()
        self.ln = nn.LayerNorm(HIDDEN_DIM, elementwise_affine=False)
        self.fc2 = nn.Linear(HIDDEN_DIM, P)

    def forward(self, x):
        e = torch.cat([self.emb(x[:, 0]), self.emb(x[:, 1])], dim=-1)
        h = self.relu(self.fc1(e))
        h_normed = self.ln(h)
        logits = self.fc2(h_normed)
        return logits, h


class BatchNormMLP(nn.Module):
    """MLP with BatchNorm applied to hidden reps."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(P, EMBED_DIM)
        self.fc1 = nn.Linear(EMBED_DIM * 2, HIDDEN_DIM)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(HIDDEN_DIM)
        self.fc2 = nn.Linear(HIDDEN_DIM, P)

    def forward(self, x):
        e = torch.cat([self.emb(x[:, 0]), self.emb(x[:, 1])], dim=-1)
        h = self.relu(self.fc1(e))
        h_normed = self.bn(h)
        logits = self.fc2(h_normed)
        return logits, h


class SpecNormMLP(nn.Module):
    """MLP with spectral normalization on linear layers."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(P, EMBED_DIM)
        self.fc1 = P_nn.spectral_norm(nn.Linear(EMBED_DIM * 2, HIDDEN_DIM))
        self.relu = nn.ReLU()
        self.fc2 = P_nn.spectral_norm(nn.Linear(HIDDEN_DIM, P))

    def forward(self, x):
        e = torch.cat([self.emb(x[:, 0]), self.emb(x[:, 1])], dim=-1)
        h = self.relu(self.fc1(e))
        logits = self.fc2(h)
        return logits, h


# ─── Variant Configs ─────────────────────────────────────────────────────────
VARIANTS = {
    "baseline": {
        "model_cls": BaselineMLP,
        "aux_type": None,
        "lam": 0.0,
    },
    "aux_l2_norm": {
        "model_cls": BaselineMLP,
        "aux_type": "self_prediction",
        "lam": 0.05,
    },
    "norm_penalty": {
        "model_cls": BaselineMLP,
        "aux_type": "norm_penalty",
        "lam": 0.05,
    },
    "layernorm": {
        "model_cls": LayerNormMLP,
        "aux_type": None,
        "lam": 0.0,
    },
    "batchnorm": {
        "model_cls": BatchNormMLP,
        "aux_type": None,
        "lam": 0.0,
    },
    "specnorm": {
        "model_cls": SpecNormMLP,
        "aux_type": None,
        "lam": 0.0,
    },
}


def train_variant(vname, cfg, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_train, y_train, X_test, y_test = make_data(seed)

    model = cfg["model_cls"]().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    history = defaultdict(list)
    grok_epoch = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits, h = model(X_train)
        loss_ce = ce_fn(logits, y_train)

        loss_aux = torch.tensor(0.0, device=DEVICE)
        if cfg["aux_type"] == "self_prediction":
            target = h / (h.norm(dim=-1, keepdim=True) + 1e-8)
            loss_aux = mse_fn(h, target)
        elif cfg["aux_type"] == "norm_penalty":
            # Penalize deviation of ||h|| from 1
            norms = h.norm(dim=-1)
            loss_aux = ((norms - 1.0) ** 2).mean()

        loss_total = loss_ce + cfg["lam"] * loss_aux
        loss_total.backward()
        optimizer.step()

        if epoch % LOG_FREQ == 0:
            model.eval()
            with torch.no_grad():
                train_acc = (torch.argmax(logits, 1) == y_train).float().mean().item()
                val_logits, _ = model(X_test)
                val_acc = (torch.argmax(val_logits, 1) == y_test).float().mean().item()
                _, h_all = model(torch.cat([X_train, X_test], 0))
                erank = effective_rank(h_all)

                # Track activation norms
                h_norms = h.norm(dim=-1)
                mean_norm = h_norms.mean().item()
                std_norm = h_norms.std().item()

            history["epoch"].append(epoch)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(val_acc)
            history["eff_rank"].append(erank)
            history["mean_h_norm"].append(mean_norm)
            history["std_h_norm"].append(std_norm)

            if grok_epoch is None and val_acc >= 0.90:
                grok_epoch = epoch

            if epoch % 10000 == 0:
                print(f"  [{vname}|s={seed}] Ep {epoch:5d} | "
                      f"Test: {val_acc*100:.1f}% | Rank: {erank:.0f} | "
                      f"||h||: {mean_norm:.2f}±{std_norm:.2f}")

    history["grok_epoch"] = grok_epoch
    return dict(history)


def main():
    print(f"Device: {DEVICE}")
    print("Activation Norm Controls — Is it just ||h|| → 1?")
    print("=" * 60)

    all_results = {}
    t0 = time.time()

    for vname, cfg in VARIANTS.items():
        all_results[vname] = {}
        for seed in SEEDS:
            print(f"\n>>> {vname} | seed={seed}")
            h = train_variant(vname, cfg, seed)
            all_results[vname][str(seed)] = h
            print(f"    Grok onset: {h['grok_epoch']}")

    results_file = os.path.join(RESULTS_DIR, "03_activation_norm_controls.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")
    make_plots(all_results)
    print(f"Total time: {time.time() - t0:.0f}s")


def make_plots(all_results):
    colors = {
        "baseline": "#7f8c8d",
        "aux_l2_norm": "#e74c3c",
        "norm_penalty": "#3498db",
        "layernorm": "#2ecc71",
        "batchnorm": "#9b59b6",
        "specnorm": "#e67e22",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for vname, seed_data in all_results.items():
        epochs = None
        accs, ranks, norms = [], [], []
        for seed, hist in seed_data.items():
            epochs = hist["epoch"]
            accs.append(hist["test_acc"])
            ranks.append(hist["eff_rank"])
            norms.append(hist["mean_h_norm"])
        accs = np.array(accs); ranks = np.array(ranks); norms = np.array(norms)
        c = colors.get(vname, "#333")

        axes[0, 0].plot(epochs, accs.mean(0), c=c, lw=1.5, label=vname)
        axes[0, 0].fill_between(epochs, accs.mean(0)-accs.std(0), accs.mean(0)+accs.std(0), color=c, alpha=0.1)

        axes[0, 1].plot(epochs, ranks.mean(0), c=c, lw=1.5, label=vname)

        axes[1, 0].plot(epochs, norms.mean(0), c=c, lw=1.5, label=vname)

    # Grokking onset bar chart
    vnames, onsets = [], []
    for vname, seed_data in all_results.items():
        ons = [seed_data[s]["grok_epoch"] or EPOCHS+1 for s in seed_data]
        vnames.append(vname)
        onsets.append(np.mean(ons))
    axes[1, 1].barh(vnames, onsets,
                     color=[colors.get(v, "#333") for v in vnames], alpha=0.8)
    axes[1, 1].axvline(x=EPOCHS, color="red", linestyle="--", alpha=0.5)

    axes[0, 0].set_title("Test Accuracy"); axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 1].set_title("Effective Rank")
    axes[1, 0].set_title("Mean ||h|| Over Training")
    axes[1, 1].set_title("Grokking Onset")

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    plt.suptitle("Activation Norm Controls (3 seeds)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "03_activation_norm_controls.png"), dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
