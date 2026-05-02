"""
Experiment 11: Aux vs SAM Baseline
==================================
Compares Antagonistic Regularization (Aux) against 
Sharpness-Aware Minimization (SAM).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
import time
from collections import defaultdict

P = 97
EMBED_DIM = 128
HIDDEN_DIM = 512
EPOCHS = 30_000
LOG_FREQ = 500
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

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

def make_data(seed):
    X = torch.cartesian_prod(torch.arange(P), torch.arange(P)).to(DEVICE)
    y = (X[:, 0] + X[:, 1]) % P
    torch.manual_seed(seed)
    idx = torch.randperm(len(X))
    s = len(X) // 2
    return X[idx[:s]], y[idx[:s]], X[idx[s:]], y[idx[s:]]

class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)  # climb to local maximum
                self.state[p]["e_w"] = e_w
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.sub_(self.state[p]["e_w"])  # get back to original params
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

def run_experiment(mode="baseline", seed=42):
    torch.manual_seed(seed)
    X_train, y_train, X_test, y_test = make_data(seed)
    model = ModularMLP().to(DEVICE)
    
    if mode == "sam":
        optimizer = SAM(model.parameters(), optim.AdamW, lr=1e-3, weight_decay=1e-3, rho=0.05)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()
    lam = 0.05 if mode == "aux" else 0.0
    
    history = defaultdict(list)
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        
        if mode == "sam":
            # SAM first step
            logits, h = model(X_train)
            loss = ce_fn(logits, y_train)
            loss.backward()
            optimizer.first_step(zero_grad=True)
            
            # SAM second step
            ce_fn(model(X_train)[0], y_train).backward()
            optimizer.second_step(zero_grad=True)
        else:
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
            
        if epoch % LOG_FREQ == 0:
            model.eval()
            with torch.no_grad():
                val_logits, _ = model(X_test)
                val_acc = (torch.argmax(val_logits, 1) == y_test).float().mean().item()
                history["epoch"].append(epoch)
                history["val_acc"].append(val_acc)
                print(f"[{mode}] Epoch {epoch:5d} | Val Acc: {val_acc*100:.1f}%")
                
    return history

def main():
    all_res = {}
    for mode in ["baseline", "aux", "sam"]:
        print(f"\n>>> Running Mode: {mode}")
        all_res[mode] = run_experiment(mode)
        
    res_file = os.path.join(RESULTS_DIR, "11_sam_comparison.json")
    with open(res_file, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nResults saved to {res_file}")

if __name__ == "__main__":
    main()
