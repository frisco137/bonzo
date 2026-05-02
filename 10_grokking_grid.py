"""
Experiment 10: Grokking Grid (p, f_train)
========================================
Robustness sweep across prime p and training data fraction f_train.
Compares Baseline (WD=1e-3) vs Aux (lam=0.05).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import time
from collections import defaultdict

PRIMES = [97, 137, 211]
FRACTIONS = [0.3, 0.4, 0.5]
EMBED_DIM = 128
HIDDEN_DIM = 512
MAX_EPOCHS = 100_000
SEEDS = [42]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

class ModularMLP(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        self.emb = nn.Embedding(p, EMBED_DIM)
        self.fc1 = nn.Linear(EMBED_DIM * 2, HIDDEN_DIM)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(HIDDEN_DIM, p)

    def forward(self, x):
        e = torch.cat([self.emb(x[:, 0]), self.emb(x[:, 1])], dim=-1)
        h = self.relu(self.fc1(e))
        logits = self.fc2(h)
        return logits, h

def make_data(p, f_train, seed):
    X = torch.cartesian_prod(torch.arange(p), torch.arange(p)).to(DEVICE)
    y = (X[:, 0] + X[:, 1]) % p
    torch.manual_seed(seed)
    idx = torch.randperm(len(X))
    s = int(len(X) * f_train)
    return X[idx[:s]], y[idx[:s]], X[idx[s:]], y[idx[s:]]

def train_until_grok(p, f_train, mode="baseline", seed=42):
    torch.manual_seed(seed)
    X_train, y_train, X_test, y_test = make_data(p, f_train, seed)
    
    model = ModularMLP(p).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()
    lam = 0.05 if mode == "aux" else 0.0

    epochs_to_99 = None
    
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        
        logits, h = model(X_train)
        loss_ce = ce_fn(logits, y_train)
        
        if mode == "aux":
            proj_h = h / (h.norm(dim=-1, keepdim=True) + 1e-8)
            loss_aux = mse_fn(h, proj_h)
            loss = loss_ce + lam * loss_aux
        else:
            loss = loss_ce
            
        loss.backward()
        optimizer.step()
        
        if epoch % 500 == 0:
            model.eval()
            with torch.no_grad():
                val_logits, _ = model(X_test)
                val_acc = (torch.argmax(val_logits, 1) == y_test).float().mean().item()
            
            if val_acc >= 0.99:
                epochs_to_99 = epoch
                break
                
            if epoch % 10000 == 0:
                print(f"  [{mode} p={p} f={f_train}] Epoch {epoch} | Acc: {val_acc:.3f}")
    
    return epochs_to_99

def main():
    print("Starting Grokking Grid Sweep...")
    grid_results = []
    
    for p in PRIMES:
        for f in FRACTIONS:
            for mode in ["baseline", "aux"]:
                print(f"\n>>> Running p={p}, f={f}, mode={mode}")
                t0 = time.time()
                epochs = train_until_grok(p, f, mode=mode)
                dt = time.time() - t0
                
                res = {
                    "p": p,
                    "f_train": f,
                    "mode": mode,
                    "epochs_to_grok": epochs,
                    "time_s": dt
                }
                grid_results.append(res)
                print(f"Result: {epochs} epochs in {dt:.1f}s")

    with open(os.path.join(RESULTS_DIR, "10_grokking_grid.json"), "w") as f:
        json.dump(grid_results, f, indent=2)
    print("\nGrid results saved.")

if __name__ == "__main__":
    main()
