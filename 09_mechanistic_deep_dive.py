"""
Experiment 09: Mechanistic Deep Dive
====================================
Rigorous validation of Phase 2 in the research plan:
1. Layer-wise gradient telemetry (Embedding, FC1, FC2).
2. Random noise control for gradient alignment.
3. Hessian Trace estimation (Hutchinson's method) for flatness analysis.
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
EPOCHS = 20_000      # Reduced epochs for deep dive to save time
LOG_FREQ = 100
SEEDS = [42]         # Single seed for deep dive initially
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

def get_layer_grads(model):
    """Return dictionary of flattened gradients per layer. Handle None grads."""
    def get_grad(p):
        return p.grad.data.reshape(-1).clone() if p.grad is not None else torch.zeros(p.numel(), device=DEVICE)

    layer_grads = {}
    layer_grads["emb"] = get_grad(model.emb.weight)
    layer_grads["fc1"] = torch.cat([get_grad(model.fc1.weight), get_grad(model.fc1.bias)])
    layer_grads["fc2"] = torch.cat([get_grad(model.fc2.weight), get_grad(model.fc2.bias)])
    layer_grads["total"] = torch.cat([v for v in layer_grads.values()])
    return layer_grads

def hutchinson_trace(model, loss, n_samples=10):
    """Estimate Hessian trace using Hutchinson's method."""
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, create_graph=True)
    flat_grad = torch.cat([g.reshape(-1) for g in grads])
    
    trace = 0
    for _ in range(n_samples):
        v = torch.randint_like(flat_grad, 0, 2) * 2 - 1  # Rademacher
        # Hessian-vector product
        hv = torch.autograd.grad(flat_grad, params, grad_outputs=v, retain_graph=True)
        flat_hv = torch.cat([g.reshape(-1) for g in hv])
        trace += (v * flat_hv).sum().item()
    
    return trace / n_samples

def deep_dive_train(seed, lam=0.05):
    torch.manual_seed(seed)
    X_train, y_train, X_test, y_test = make_data(seed)

    model = ModularMLP().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    history = defaultdict(list)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        # --- Compute CE gradients ---
        logits, h = model(X_train)
        loss_ce = ce_fn(logits, y_train)
        loss_ce.backward(retain_graph=True)
        grads_ce = get_layer_grads(model)
        model.zero_grad()

        # --- Compute Aux gradients ---
        loss_aux = mse_fn(h, proj_l2(h))
        (lam * loss_aux).backward()
        grads_aux = get_layer_grads(model)
        model.zero_grad()

        # --- Combined step ---
        # Re-eval for total loss to avoid graph issues
        logits_t, h_t = model(X_train)
        loss_total = ce_fn(logits_t, y_train) + lam * mse_fn(h_t, proj_l2(h_t))
        loss_total.backward()
        optimizer.step()

        if epoch % LOG_FREQ == 0:
            # 1. Layer-wise Cosine Similarity
            for layer in ["emb", "fc1", "fc2", "total"]:
                cos = torch.nn.functional.cosine_similarity(
                    grads_ce[layer].unsqueeze(0), grads_aux[layer].unsqueeze(0)
                ).item()
                history[f"cos_{layer}"].append(cos)

            # 2. Random Noise Control
            total_dim = grads_ce["total"].numel()
            random_vec = torch.randn(total_dim, device=DEVICE)
            random_vec = random_vec / random_vec.norm() * grads_ce["total"].norm()
            cos_noise = torch.nn.functional.cosine_similarity(
                grads_ce["total"].unsqueeze(0), random_vec.unsqueeze(0)
            ).item()
            history["cos_noise"].append(cos_noise)

            # 3. Hessian Trace (approx)
            # Only compute trace occasionally as it's slow
            if epoch % 500 == 0:
                # Re-eval for trace
                l_t, _ = model(X_train)
                trace = hutchinson_trace(model, ce_fn(l_t, y_train))
                history["hessian_trace"].append(trace)
                history["epoch_hessian"].append(epoch)

            history["epoch"].append(epoch)
            
            # Metrics
            with torch.no_grad():
                model.eval()
                test_acc = (torch.argmax(model(X_test)[0], 1) == y_test).float().mean().item()
                history["test_acc"].append(test_acc)
                model.train()

            if epoch % 1000 == 0:
                print(f"Epoch {epoch:5d} | Test: {test_acc*100:.1f}% | Cos(Total): {history['cos_total'][-1]:.4f}")

    return history

def main():
    print("Mechanistic Deep Dive — Starting Phase 2 Experiments")
    results = deep_dive_train(SEEDS[0])
    
    res_file = os.path.join(RESULTS_DIR, "09_mechanistic_deep_dive.json")
    with open(res_file, "w") as f:
        json.dump(results, f, indent=2)
    
    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Cosine Similarities
    axes[0].plot(results["epoch"], results["cos_total"], label="Total")
    axes[0].plot(results["epoch"], results["cos_emb"], label="Embedding", alpha=0.5)
    axes[0].plot(results["epoch"], results["cos_fc1"], label="FC1", alpha=0.5)
    axes[0].plot(results["epoch"], results["cos_fc2"], label="FC2", alpha=0.5)
    axes[0].plot(results["epoch"], results["cos_noise"], label="Random Control", linestyle="--", color="black")
    axes[0].set_title("Layer-wise Cosine Similarity")
    axes[0].legend()
    
    # Hessian Trace
    axes[1].plot(results["epoch_hessian"], results["hessian_trace"], marker='o')
    axes[1].set_title("Hessian Trace Tr(H_CE)")
    axes[1].set_yscale("log")
    
    # Accuracy
    axes[2].plot(results["epoch"], results["test_acc"])
    axes[2].set_title("Test Accuracy")
    
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "09_mechanistic_deep_dive.png"))
    print("Plots saved to plots/09_mechanistic_deep_dive.png")

if __name__ == "__main__":
    main()
