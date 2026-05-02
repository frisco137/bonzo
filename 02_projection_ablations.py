"""
Experiment 02: Projection Ablations
=====================================
Tests whether the grokking effect is specific to L2 normalization or generalizes
across projection functions. This is a critical scientific control.

Projections tested:
  - proj_l2:      h / ||h||  (current default)
  - proj_linear:  W @ h  (learnable linear map)
  - proj_lowrank: W2 @ W1 @ h  (learnable bottleneck, rank d//4)
  - proj_mlp:     MLP(h)  (2-layer nonlinear projection)
  - proj_standardize: (h - mean) / std  (feature standardization)
  - proj_softmax: softmax(h)  (probability simplex projection)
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


# ─── Projection Functions ────────────────────────────────────────────────────
def make_proj_l2():
    """L2 normalization (project onto unit sphere)."""
    def proj(h):
        return h / (h.norm(dim=-1, keepdim=True) + 1e-8)
    return proj, []  # no extra params

def make_proj_linear():
    """Learnable linear projection."""
    W = nn.Linear(HIDDEN_DIM, HIDDEN_DIM, bias=False).to(DEVICE)
    nn.init.orthogonal_(W.weight)
    def proj(h):
        return W(h)
    return proj, list(W.parameters())

def make_proj_lowrank(rank_ratio=4):
    """Learnable low-rank bottleneck projection."""
    r = HIDDEN_DIM // rank_ratio
    W1 = nn.Linear(HIDDEN_DIM, r, bias=False).to(DEVICE)
    W2 = nn.Linear(r, HIDDEN_DIM, bias=False).to(DEVICE)
    def proj(h):
        return W2(W1(h))
    return proj, list(W1.parameters()) + list(W2.parameters())

def make_proj_mlp():
    """Nonlinear MLP projection head."""
    net = nn.Sequential(
        nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
        nn.ReLU(),
        nn.Linear(HIDDEN_DIM // 2, HIDDEN_DIM),
    ).to(DEVICE)
    def proj(h):
        return net(h)
    return proj, list(net.parameters())

def make_proj_standardize():
    """Feature standardization (zero mean, unit variance per feature)."""
    def proj(h):
        mean = h.mean(dim=0, keepdim=True)
        std = h.std(dim=0, keepdim=True) + 1e-8
        return (h - mean) / std
    return proj, []

def make_proj_softmax():
    """Softmax projection (probability simplex)."""
    def proj(h):
        return torch.softmax(h, dim=-1)
    return proj, []


def effective_rank(H):
    with torch.no_grad():
        S = torch.linalg.svdvals(H.float())
        S = S / (S.sum() + 1e-12)
        S = S[S > 1e-12]
        return (-(S * S.log()).sum()).exp().item()


PROJ_FACTORIES = {
    "proj_l2": make_proj_l2,
    "proj_linear": make_proj_linear,
    "proj_lowrank": make_proj_lowrank,
    "proj_mlp": make_proj_mlp,
    "proj_standardize": make_proj_standardize,
    "proj_softmax": make_proj_softmax,
}


def train_variant(proj_name, seed, lam=0.05):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_train, y_train, X_test, y_test = make_data(seed)

    model = ModularMLP().to(DEVICE)
    proj_fn, proj_params = PROJ_FACTORIES[proj_name]()
    all_params = list(model.parameters()) + proj_params
    optimizer = optim.AdamW(all_params, lr=1e-3, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    history = defaultdict(list)
    grok_epoch = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        logits, h = model(X_train)
        loss_ce = ce_fn(logits, y_train)
        loss_aux = mse_fn(h, proj_fn(h))
        loss_total = loss_ce + lam * loss_aux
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

            history["epoch"].append(epoch)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(val_acc)
            history["eff_rank"].append(erank)
            history["loss_ce"].append(loss_ce.item())
            history["loss_aux"].append(loss_aux.item())

            if grok_epoch is None and val_acc >= 0.90:
                grok_epoch = epoch

            if epoch % 10000 == 0:
                print(f"  [{proj_name}|s={seed}] Ep {epoch:5d} | "
                      f"Test: {val_acc*100:.1f}% | Rank: {erank:.0f}")

    history["grok_epoch"] = grok_epoch
    return dict(history)


def main():
    print(f"Device: {DEVICE}")
    print(f"Projection Ablations — λ=0.05, {len(SEEDS)} seeds")
    print("=" * 60)

    all_results = {}
    t0 = time.time()

    for proj_name in PROJ_FACTORIES:
        all_results[proj_name] = {}
        for seed in SEEDS:
            print(f"\n>>> {proj_name} | seed={seed}")
            h = train_variant(proj_name, seed)
            all_results[proj_name][str(seed)] = h
            print(f"    Grok onset: {h['grok_epoch']}")

    results_file = os.path.join(RESULTS_DIR, "02_projection_ablations.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")
    make_plots(all_results)
    print(f"Total time: {time.time() - t0:.0f}s")


def make_plots(all_results):
    colors = {
        "proj_l2": "#e74c3c",
        "proj_linear": "#3498db",
        "proj_lowrank": "#2ecc71",
        "proj_mlp": "#9b59b6",
        "proj_standardize": "#e67e22",
        "proj_softmax": "#1abc9c",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for pname, seed_data in all_results.items():
        epochs = None
        accs, ranks = [], []
        for seed, hist in seed_data.items():
            epochs = hist["epoch"]
            accs.append(hist["test_acc"])
            ranks.append(hist["eff_rank"])
        accs = np.array(accs)
        ranks = np.array(ranks)
        c = colors.get(pname, "#333")

        axes[0].plot(epochs, accs.mean(0), color=c, linewidth=1.5, label=pname)
        axes[0].fill_between(epochs, accs.mean(0)-accs.std(0), accs.mean(0)+accs.std(0), color=c, alpha=0.15)

        axes[1].plot(epochs, ranks.mean(0), color=c, linewidth=1.5, label=pname)
        axes[1].fill_between(epochs, ranks.mean(0)-ranks.std(0), ranks.mean(0)+ranks.std(0), color=c, alpha=0.15)

    # Grokking onset bar chart
    pnames, onsets_mean, onsets_std = [], [], []
    for pname, seed_data in all_results.items():
        ons = [seed_data[s]["grok_epoch"] or EPOCHS+1 for s in seed_data]
        pnames.append(pname)
        onsets_mean.append(np.mean(ons))
        onsets_std.append(np.std(ons))

    axes[2].barh(pnames, onsets_mean, xerr=onsets_std,
                 color=[colors.get(p, "#333") for p in pnames], alpha=0.8)
    axes[2].axvline(x=EPOCHS, color="red", linestyle="--", alpha=0.5)

    axes[0].set_title("Test Accuracy by Projection Type")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Test Accuracy")
    axes[0].set_ylim(-0.05, 1.05); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=7)

    axes[1].set_title("Effective Rank by Projection Type")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Effective Rank")
    axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=7)

    axes[2].set_title("Grokking Onset by Projection")
    axes[2].set_xlabel("Epoch of 90% Test Acc")

    plt.suptitle("Projection Ablation (λ=0.05, 3 seeds)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_projection_ablations.png"), dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
