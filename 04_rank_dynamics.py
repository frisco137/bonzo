"""
Experiment 04: Representation Rank Dynamics
=============================================
Tracks singular value spectrum, effective rank, and participation ratio
of hidden representations over training for baseline vs aux models.
Also tracks per-layer SVD of weight matrices.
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
LOG_FREQ = 1000
SNAPSHOT_FREQ = 5000  # Full SVD spectrum saved at these epochs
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


def compute_rank_metrics(H):
    """Compute effective rank and participation ratio from hidden reps."""
    with torch.no_grad():
        S = torch.linalg.svdvals(H.float())
        # Effective rank (entropy-based)
        S_norm = S / (S.sum() + 1e-12)
        S_pos = S_norm[S_norm > 1e-12]
        eff_rank = (-(S_pos * S_pos.log()).sum()).exp().item()
        # Participation ratio
        part_ratio = (S.sum() ** 2) / ((S ** 2).sum() + 1e-12)
        part_ratio = part_ratio.item()
        # Condition number (top/bottom nonzero singular value)
        S_nonzero = S[S > 1e-8]
        cond_num = (S_nonzero[0] / S_nonzero[-1]).item() if len(S_nonzero) > 1 else 1.0
        return {
            "eff_rank": eff_rank,
            "part_ratio": part_ratio,
            "cond_num": cond_num,
            "spectrum": S.cpu().numpy().tolist(),
        }


def weight_svd(model):
    """Get top-20 singular values of each weight matrix."""
    result = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 2 and param.shape[0] > 1:
                S = torch.linalg.svdvals(param.float())
                result[name] = S[:20].cpu().numpy().tolist()
    return result


def train_variant(variant, seed, lam=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_train, y_train, X_test, y_test = make_data(seed)
    model = ModularMLP().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    history = defaultdict(list)
    spectra_snapshots = {}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits, h = model(X_train)
        loss_ce = ce_fn(logits, y_train)
        loss_aux = torch.tensor(0.0, device=DEVICE)
        if lam > 0:
            loss_aux = mse_fn(h, proj_l2(h))
        (loss_ce + lam * loss_aux).backward()
        optimizer.step()

        if epoch % LOG_FREQ == 0:
            model.eval()
            with torch.no_grad():
                train_acc = (torch.argmax(logits, 1) == y_train).float().mean().item()
                val_logits, _ = model(X_test)
                val_acc = (torch.argmax(val_logits, 1) == y_test).float().mean().item()
                _, h_all = model(torch.cat([X_train, X_test], 0))
                rm = compute_rank_metrics(h_all)

            history["epoch"].append(epoch)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(val_acc)
            history["eff_rank"].append(rm["eff_rank"])
            history["part_ratio"].append(rm["part_ratio"])
            history["cond_num"].append(rm["cond_num"])

            if epoch % SNAPSHOT_FREQ == 0:
                spectra_snapshots[str(epoch)] = {
                    "rep_spectrum": rm["spectrum"],
                    "weight_spectra": weight_svd(model),
                }
                print(f"  [{variant}|s={seed}] Ep {epoch:5d} | "
                      f"Test: {val_acc*100:.1f}% | Rank: {rm['eff_rank']:.0f} | "
                      f"PR: {rm['part_ratio']:.1f} | κ: {rm['cond_num']:.1f}")

    history["spectra_snapshots"] = spectra_snapshots
    return dict(history)


def main():
    print(f"Device: {DEVICE}")
    print("Rank Dynamics — Baseline vs Aux λ=0.05")
    print("=" * 60)

    all_results = {"baseline": {}, "aux_0.05": {}}
    t0 = time.time()

    for seed in SEEDS:
        print(f"\n>>> Baseline | seed={seed}")
        all_results["baseline"][str(seed)] = train_variant("baseline", seed, lam=0.0)
        print(f"\n>>> Aux 0.05 | seed={seed}")
        all_results["aux_0.05"][str(seed)] = train_variant("aux_0.05", seed, lam=0.05)

    results_file = os.path.join(RESULTS_DIR, "04_rank_dynamics.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")
    make_plots(all_results)
    print(f"Total time: {time.time() - t0:.0f}s")


def make_plots(all_results):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors = {"baseline": "#7f8c8d", "aux_0.05": "#e74c3c"}

    for vname, seed_data in all_results.items():
        c = colors[vname]
        for seed_str, hist in seed_data.items():
            epochs = hist["epoch"]
            axes[0, 0].plot(epochs, hist["test_acc"], c=c, alpha=0.5)
            axes[0, 1].plot(epochs, hist["eff_rank"], c=c, alpha=0.5)
            axes[0, 2].plot(epochs, hist["part_ratio"], c=c, alpha=0.5)
            axes[1, 0].plot(epochs, hist["cond_num"], c=c, alpha=0.5)

    # Plot singular value spectra at snapshot epochs
    for ax_idx, snap_epoch in enumerate(["5000", "25000", "50000"]):
        if ax_idx + 1 >= 3:
            break
        ax = axes[1, ax_idx + 1]
        for vname, seed_data in all_results.items():
            c = colors[vname]
            for seed_str, hist in seed_data.items():
                snaps = hist.get("spectra_snapshots", {})
                if snap_epoch in snaps:
                    spec = snaps[snap_epoch]["rep_spectrum"][:50]
                    ax.plot(spec, c=c, alpha=0.5, label=f"{vname}" if seed_str == "42" else "")
        ax.set_title(f"SV Spectrum at Epoch {snap_epoch}")
        ax.set_xlabel("Index"); ax.set_ylabel("σ_i")
        ax.set_yscale("log"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    import matplotlib.patches as mpatches
    axes[0, 0].set_title("Test Accuracy"); axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 1].set_title("Effective Rank")
    axes[0, 2].set_title("Participation Ratio")
    axes[1, 0].set_title("Condition Number (κ)")

    patches = [mpatches.Patch(color=c, label=v) for v, c in colors.items()]
    axes[0, 0].legend(handles=patches, fontsize=8)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Epoch")

    plt.suptitle("Representation Rank Dynamics (3 seeds)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "04_rank_dynamics.png"), dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
