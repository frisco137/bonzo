"""
Diagnostic: Rank Metric Comparison
====================================
Investigates why our effective rank numbers differ from the original report.
Tests multiple rank computation methods on the same model checkpoint.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os

P = 97
EMBED_DIM = 128
HIDDEN_DIM = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_data(seed=42):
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


def eff_rank_entropy(M):
    """Our method: entropy-based effective rank."""
    S = torch.linalg.svdvals(M.float())
    S_norm = S / (S.sum() + 1e-12)
    S_pos = S_norm[S_norm > 1e-12]
    return (-(S_pos * S_pos.log()).sum()).exp().item()

def eff_rank_threshold(M, threshold=0.01):
    """Threshold method: count singular values > threshold * sigma_max."""
    S = torch.linalg.svdvals(M.float())
    cutoff = threshold * S[0]
    return (S > cutoff).sum().item()

def eff_rank_99energy(M):
    """Energy method: min k such that sum(sigma_1..k)^2 / sum(all)^2 >= 0.99."""
    S = torch.linalg.svdvals(M.float())
    total = (S ** 2).sum()
    cumsum = (S ** 2).cumsum(0)
    return (cumsum >= 0.99 * total).to(torch.int).argmax().item() + 1

def numerical_rank(M, tol=1e-5):
    """NumPy-style: singular values > max(M.shape) * eps * sigma_max."""
    S = torch.linalg.svdvals(M.float())
    cutoff = max(M.shape) * torch.finfo(M.dtype).eps * S[0]
    return (S > cutoff).sum().item()


def analyze_rank(model, X_train, X_test, label):
    model.eval()
    with torch.no_grad():
        _, h_train = model(X_train)
        _, h_test = model(X_test)
        _, h_all = model(torch.cat([X_train, X_test], 0))

    print(f"\n{'='*70}")
    print(f"  RANK ANALYSIS: {label}")
    print(f"{'='*70}")
    print(f"  h_train shape: {h_train.shape}")
    print(f"  h_all shape:   {h_all.shape}")

    # Sparsity analysis (ReLU zeros)
    sparsity = (h_all == 0).float().mean().item()
    active_neurons = (h_all.sum(0) != 0).sum().item()
    print(f"\n  ReLU sparsity: {sparsity*100:.1f}% zeros")
    print(f"  Active neurons: {active_neurons}/{HIDDEN_DIM}")

    # Rank of hidden representations H (n x d)
    print(f"\n  --- Hidden Representations H (all data, {h_all.shape[0]}×{h_all.shape[1]}) ---")
    print(f"  Entropy-based eff rank:  {eff_rank_entropy(h_all):.1f}")
    print(f"  Threshold rank (1%):     {eff_rank_threshold(h_all, 0.01)}")
    print(f"  Threshold rank (5%):     {eff_rank_threshold(h_all, 0.05)}")
    print(f"  99% energy rank:         {eff_rank_99energy(h_all)}")
    print(f"  Numerical rank:          {numerical_rank(h_all)}")

    # Rank of WEIGHT matrices
    print(f"\n  --- Weight Matrix: fc1 ({model.fc1.weight.shape}) ---")
    W1 = model.fc1.weight
    print(f"  Entropy-based eff rank:  {eff_rank_entropy(W1):.1f}")
    print(f"  Threshold rank (1%):     {eff_rank_threshold(W1, 0.01)}")
    print(f"  Threshold rank (5%):     {eff_rank_threshold(W1, 0.05)}")
    print(f"  99% energy rank:         {eff_rank_99energy(W1)}")

    print(f"\n  --- Weight Matrix: fc2 ({model.fc2.weight.shape}) ---")
    W2 = model.fc2.weight
    print(f"  Entropy-based eff rank:  {eff_rank_entropy(W2):.1f}")
    print(f"  Threshold rank (1%):     {eff_rank_threshold(W2, 0.01)}")
    print(f"  Threshold rank (5%):     {eff_rank_threshold(W2, 0.05)}")
    print(f"  99% energy rank:         {eff_rank_99energy(W2)}")

    # Rank of the composed weight fc2 @ diag(mask) @ fc1 (effective linear map through ReLU)
    # Approximate by looking at effective weight: only active neurons matter
    print(f"\n  --- Composed Weight W2 @ W1 (post-ReLU active subspace) ---")
    # Which neurons are active for at least some inputs?
    active_mask = (h_all.sum(0) != 0)  # (512,) bool
    W1_active = W1[active_mask]  # (active, 256)
    W2_active = W2[:, active_mask]  # (97, active)
    composed = W2_active @ W1_active  # (97, 256)
    print(f"  Active subspace dim: {active_mask.sum().item()}")
    print(f"  Composed shape: {composed.shape}")
    print(f"  Entropy-based eff rank:  {eff_rank_entropy(composed):.1f}")
    print(f"  Threshold rank (1%):     {eff_rank_threshold(composed, 0.01)}")
    print(f"  99% energy rank:         {eff_rank_99energy(composed)}")

    # Print top-20 singular values of H
    S = torch.linalg.svdvals(h_all.float())
    print(f"\n  Top-20 singular values of H:")
    print(f"  {[f'{s:.1f}' for s in S[:20].tolist()]}")
    print(f"  ...")
    print(f"  Bottom-5: {[f'{s:.4f}' for s in S[-5:].tolist()]}")


def main():
    print(f"Device: {DEVICE}")
    print("Rank Metric Diagnostic — Training baseline and aux models")

    X_train, y_train, X_test, y_test = make_data(42)

    for variant_name, lam in [("BASELINE (wd=1e-3, λ=0)", 0.0), ("AUX (wd=1e-3, λ=0.05)", 0.05)]:
        torch.manual_seed(42)
        np.random.seed(42)
        model = ModularMLP().to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        ce_fn = nn.CrossEntropyLoss()
        mse_fn = nn.MSELoss()

        print(f"\n\n{'#'*70}")
        print(f"  Training: {variant_name}")
        print(f"{'#'*70}")

        for epoch in range(1, 50001):
            model.train()
            optimizer.zero_grad()
            logits, h = model(X_train)
            loss_ce = ce_fn(logits, y_train)
            loss_aux = torch.tensor(0.0, device=DEVICE)
            if lam > 0:
                loss_aux = mse_fn(h, proj_l2(h))
            (loss_ce + lam * loss_aux).backward()
            optimizer.step()

            if epoch % 10000 == 0:
                model.eval()
                with torch.no_grad():
                    val_logits, _ = model(X_test)
                    val_acc = (torch.argmax(val_logits, 1) == y_test).float().mean().item()
                print(f"  Epoch {epoch:5d} | Test Acc: {val_acc*100:.1f}%")

        analyze_rank(model, X_train, X_test, variant_name)

    print("\n\nDone.")


if __name__ == "__main__":
    main()
